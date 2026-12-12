//! Rewiring dispatcher edges and repairing the values the rewiring disturbs.
//!
//! # What a rewire disturbs
//!
//! A rewire replaces the path `from -> old ... -> dispatcher -> ... -> exit ->
//! new` with one edge `from -> new`. Every path of the rewired graph is a path
//! of the original with the bypassed blocks removed, so a block that dominated
//! another still does unless it is one of the bypassed blocks. The values the
//! rewiring can cut off from their reads are therefore exactly the values the
//! bypassed blocks define: the dispatcher's phis and whatever the chain and
//! dispatch machinery compute.
//!
//! # What the new edge carries
//!
//! Walking the old path from `from`, each bypassed phi takes the operand its
//! incoming edge carried, and each pure instruction whose value is read past
//! the bypass (along with what it reads in turn) is replayed at the end of the
//! edge under a derived variable. Because phis assign in parallel, any bypassed
//! value handed on is read by a copy at the end of the edge before the edge's
//! own definitions take effect.
//!
//! When `from` has other successors, the edge gets a dedicated split block so
//! other successors do not observe definitions meant for `new`.
//!
//! All rewires and [`SsaEditor::reconstruct_values`] run atomically inside one
//! [`PassEnv::edit`] session. If reconstruction or verification refuses the
//! edit, the session restores the function unchanged.

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;

use crate::{
    BitSet, Result,
    events::EventKind,
    facts::Derivation,
    ir::{
        block::SsaBlock,
        function::{SsaEditOptions, SsaEditor, SsaFunction, StorageSlots, ValueUpdate},
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp},
        variable::{DefSite, SsaVarId, VariableOrigin},
        varstore::VarSet,
    },
    passes::unflattening::resolve::{MAX_CHAIN_LEN, MAX_OVERFLOW_CHAIN, Rewire},
    scheduling::PassEnv,
    target::Target,
};

/// One rewire, planned against the function before any edit.
struct Plan<T: Target> {
    /// The edge being rewired.
    rewire: Rewire,
    /// Whether the edge needs a split block because `from` has other
    /// successors.
    split: bool,
    /// Operations replayed on the edge, in order: replayed pure instructions
    /// followed by copies of bypassed values handed on.
    replay: Vec<SsaOp<T>>,
    /// For each bypassed value live past the bypass, what the edge leaves it
    /// holding; values passed through unchanged are absent.
    holds: BTreeMap<SsaVarId, SsaVarId>,
    /// Operand each phi of `rewire.new` takes on the edge, by phi index.
    operands: Vec<(usize, SsaVarId)>,
}

/// Rewires the resolved edges past the dispatcher and repairs disturbed values
/// in one verified [`PassEnv::edit`] session.
///
/// An edge whose path cannot be replayed (a bypassed side-effecting instruction
/// read past the bypass, a phi missing an operand for the edge taken, or a
/// needed split block inside an exception clause) stays routed through the
/// dispatcher.
///
/// When no edge is replayable, returns `Ok(0)` without touching `ssa`.
///
/// # Errors
///
/// Returns an error, leaving `ssa` unchanged, when value reconstruction or
/// verification rejects the rewired function.
pub fn apply_rewires<T: Target>(
    ssa: &mut SsaFunction<T>,
    rewires: &[Rewire],
    dispatchers: &BTreeSet<usize>,
    env: &PassEnv<'_, T>,
) -> Result<usize> {
    // Converge on the replayable subset and its bypass liveness before opening
    // an edit session so a no-op leaves `ssa` completely untouched.
    let Some((accepted, bypass)) = select_replayable(ssa, rewires, dispatchers) else {
        return Ok(0);
    };

    let applied = env.edit(ssa, SsaEditOptions::new().with_verify(true), |editor| {
        let before = editor.function().clone();
        let mut fresh = |like: SsaVarId| fresh_like(editor, &before, like);
        let plans: Vec<Plan<T>> = accepted
            .iter()
            .filter_map(|(rewire, route)| replay(&before, *rewire, route, &bypass, &mut fresh))
            .collect();
        if plans.is_empty() {
            return Ok(0);
        }

        // State computations that only fed the removed dispatcher edges would
        // otherwise keep reading bypassed dispatcher values on paths that no
        // longer pass through it.
        for &(block_idx, instr_idx) in &bypass.dead {
            editor.nop_instruction(block_idx, instr_idx)?;
        }

        let applied = plans.len();
        let mut updates: BTreeMap<SsaVarId, Vec<(usize, SsaVarId)>> = BTreeMap::new();
        for plan in plans {
            let holds = plan.holds;
            let site = apply_plan(editor, plan.rewire, plan.split, plan.replay, plan.operands)?;
            for (value, held) in holds {
                updates.entry(value).or_default().push((site, held));
            }
        }

        // Phis retained in bypassed blocks still name edges that were redirected.
        let blocks = editor.function().block_count();
        let _ = editor.prune_phi_operands(&BitSet::full(blocks));
        let updates: Vec<ValueUpdate> = updates
            .into_iter()
            .map(|(value, definitions)| ValueUpdate { value, definitions })
            .collect();
        editor.reconstruct_values(&updates)?;
        editor.declare_repaired();

        env.record(EventKind::ControlFlowRestructured)
            .message(format!("rewired {applied} dispatcher edge(s)"));
        Ok(applied)
    })?;

    Ok(applied)
}

/// A resolved rewire paired with the sequence of blocks its old path traversed.
type RoutedRewire = (Rewire, Vec<usize>);

/// Filters `rewires` down to the maximal fixed-point subset whose paths are
/// mutually disjoint from bypassed blocks and replayable.
fn select_replayable<T: Target>(
    before: &SsaFunction<T>,
    rewires: &[Rewire],
    dispatchers: &BTreeSet<usize>,
) -> Option<(Vec<RoutedRewire>, Bypass)> {
    let routed: Vec<(Rewire, Vec<usize>)> = rewires
        .iter()
        .filter_map(|rewire| Some((*rewire, route(before, rewire, dispatchers)?)))
        .collect();
    let bypassed: BTreeSet<usize> = routed
        .iter()
        .flat_map(|(_, path)| path.iter().copied())
        .collect();
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut accepted: Vec<(Rewire, Vec<usize>)> = routed
        .into_iter()
        .filter(|(rewire, path)| {
            !bypassed.contains(&rewire.from)
                && !path.contains(&rewire.new)
                && edges.insert((rewire.from, rewire.old))
        })
        .collect();

    loop {
        if accepted.is_empty() {
            return None;
        }
        let bypass = Bypass::of(before, &accepted);
        let replayable: Vec<(Rewire, Vec<usize>)> = accepted
            .iter()
            .filter(|(rewire, path)| {
                replay(before, *rewire, path, &bypass, &mut |_| {
                    SsaVarId::PLACEHOLDER
                })
                .is_some()
            })
            .cloned()
            .collect();
        if replayable.len() == accepted.len() {
            return Some((accepted, bypass));
        }
        accepted = replayable;
    }
}

/// Summary of what a set of rewires bypasses and what remains live past it.
struct Bypass {
    /// Every value defined in a bypassed block.
    disturbed: VarSet,
    /// Bypassed values read by live code past the bypass.
    live_past: VarSet,
    /// Pure instructions outside the bypass left dead once the edges are
    /// rewired (the state computations cases prepared for the dispatcher).
    dead: Vec<(usize, usize)>,
    /// Slots the function reads as storage, whose definitions must never be
    /// dropped or skipped.
    slots: StorageSlots,
}

/// Where a value is defined in the unmodified function.
#[derive(Clone, Copy)]
enum Site {
    /// Defined by phi at `(block, phi)`.
    Phi(usize, usize),
    /// Defined by instruction at `(block, instruction)`.
    Instruction(usize, usize),
}

impl Bypass {
    /// Computes bypass liveness and newly dead state computations for
    /// `accepted`.
    fn of<T: Target>(before: &SsaFunction<T>, accepted: &[(Rewire, Vec<usize>)]) -> Self {
        let mut bypassed = BitSet::new(before.block_count());
        for (_, path) in accepted {
            for &b in path {
                if b < bypassed.len() {
                    bypassed.insert(b);
                }
            }
        }
        let in_bypass_block = |b: usize| b < bypassed.len() && bypassed.contains(b);

        // Edges removed by rewiring, as `(entered_block, predecessor)`.
        let vanishing: BTreeSet<(usize, usize)> = accepted
            .iter()
            .filter_map(|(rewire, path)| Some((*path.first()?, rewire.from)))
            .collect();
        // Internal edges between bypassed blocks walked during replay.
        let walked: BTreeSet<(usize, usize)> = accepted
            .iter()
            .flat_map(|(_, path)| {
                path.windows(2).filter_map(|pair| match pair {
                    &[from, to] => Some((to, from)),
                    _ => None,
                })
            })
            .collect();

        let var_bound = before.var_id_bound();
        let mut sites: FxHashMap<SsaVarId, Site> = FxHashMap::default();
        let mut disturbed = VarSet::new(var_bound);
        for (block_idx, block) in before.blocks().iter().enumerate() {
            let inside = in_bypass_block(block_idx);
            for (phi_idx, phi) in block.phi_nodes().iter().enumerate() {
                sites.insert(phi.result(), Site::Phi(block_idx, phi_idx));
                if inside {
                    disturbed.insert(phi.result());
                }
            }
            for (instr_idx, instr) in block.instructions().iter().enumerate() {
                for def in instr.op().defs() {
                    sites.insert(def, Site::Instruction(block_idx, instr_idx));
                    if inside {
                        disturbed.insert(def);
                    }
                }
            }
        }

        let slots = before.storage_slots();
        let writes_slot = |instr: &SsaInstruction<T>| slots.written_by(before, instr.op());
        let candidate = |block_idx: usize, instr: &SsaInstruction<T>| {
            !in_bypass_block(block_idx)
                && !instr.is_terminator()
                && !matches!(instr.op(), SsaOp::Nop)
                && instr.is_pure()
                && !writes_slot(instr)
        };

        let mut liveness = Liveness::new(var_bound);
        for (block_idx, block) in before.blocks().iter().enumerate() {
            let inside = in_bypass_block(block_idx);
            if !inside {
                for phi in block.phi_nodes() {
                    for operand in phi.operands() {
                        liveness.read(operand.value(), false, &disturbed);
                    }
                }
            }
            for instr in block.instructions() {
                let machinery =
                    inside && instr.is_pure() && !instr.is_terminator() && !writes_slot(instr);
                if candidate(block_idx, instr) || machinery {
                    continue;
                }
                for used in instr.op().uses() {
                    liveness.read(used, inside, &disturbed);
                }
            }
        }

        let mut live_instructions: BTreeSet<(usize, usize)> = BTreeSet::new();
        while let Some((value, reading)) = liveness.pending.pop() {
            let Some(&site) = sites.get(&value) else {
                continue;
            };
            match (site, reading) {
                (Site::Instruction(block_idx, instr_idx), _) => {
                    let Some(instr) = before
                        .block(block_idx)
                        .and_then(|block| block.instruction(instr_idx))
                    else {
                        continue;
                    };
                    let inside = in_bypass_block(block_idx);
                    if !inside {
                        live_instructions.insert((block_idx, instr_idx));
                    }
                    for used in instr.op().uses() {
                        let past = !inside || reading == Reading::Past;
                        liveness.read(used, !past, &disturbed);
                        if inside && reading == Reading::Past {
                            liveness.read(used, true, &disturbed);
                        }
                    }
                }
                (Site::Phi(block_idx, phi_idx), _) => {
                    let Some(phi) = before
                        .block(block_idx)
                        .and_then(|block| block.phi_nodes().get(phi_idx))
                    else {
                        continue;
                    };
                    if !in_bypass_block(block_idx) {
                        continue;
                    }
                    for operand in phi.operands() {
                        let edge = (block_idx, operand.predecessor());
                        let normal = !operand.is_exceptional();
                        let past = reading == Reading::Past;
                        if normal && vanishing.contains(&edge) {
                            if past {
                                liveness.read(operand.value(), false, &disturbed);
                            }
                            continue;
                        }
                        if past && normal && walked.contains(&edge) {
                            liveness.read(operand.value(), false, &disturbed);
                        }
                        liveness.read(operand.value(), true, &disturbed);
                    }
                }
            }
        }

        let dead = before
            .blocks()
            .iter()
            .enumerate()
            .flat_map(|(block_idx, block)| {
                block
                    .instructions()
                    .iter()
                    .enumerate()
                    .filter(move |(_, instr)| candidate(block_idx, instr))
                    .map(move |(instr_idx, _)| (block_idx, instr_idx))
            })
            .filter(|site| !live_instructions.contains(site))
            .collect();

        Self {
            disturbed,
            live_past: liveness.past,
            dead,
            slots,
        }
    }
}

/// Whether a read happens past the bypass or inside surviving dispatch blocks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reading {
    /// Read outside the bypass or by code past it.
    Past,
    /// Read inside dispatch machinery still reachable by unrewired edges.
    Inside,
}

/// Worklist tracking live values inside and past the bypass.
struct Liveness {
    /// Values read outside the bypass (or non-disturbed values).
    live_past: VarSet,
    /// Values read inside surviving dispatch machinery.
    live_inside: VarSet,
    /// Bypassed values read past the bypass.
    past: VarSet,
    /// Values marked and awaiting backward traversal.
    pending: Vec<(SsaVarId, Reading)>,
}

impl Liveness {
    /// Creates empty liveness sets sized for `var_bound`.
    fn new(var_bound: usize) -> Self {
        Self {
            live_past: VarSet::new(var_bound),
            live_inside: VarSet::new(var_bound),
            past: VarSet::new(var_bound),
            pending: Vec::new(),
        }
    }

    /// Records a read of `value` by a reader inside or outside the bypass.
    fn read(&mut self, value: SsaVarId, inside: bool, disturbed: &VarSet) {
        if disturbed.contains(value) && !inside {
            if self.past.insert(value) {
                self.pending.push((value, Reading::Past));
            }
            return;
        }
        let (set, reading) = if inside {
            (&mut self.live_inside, Reading::Inside)
        } else {
            (&mut self.live_past, Reading::Past)
        };
        if set.insert(value) {
            self.pending.push((value, reading));
        }
    }
}

/// Returns the blocks `rewire` bypasses in execution order: the jump chain from
/// `old` to the dispatcher, the dispatcher itself, and any overflow-check links
/// up to `exit`.
fn route<T: Target>(
    ssa: &SsaFunction<T>,
    rewire: &Rewire,
    dispatchers: &BTreeSet<usize>,
) -> Option<Vec<usize>> {
    let names_old = ssa
        .block(rewire.from)
        .and_then(SsaBlock::control_terminator)
        .is_some_and(|op| op.successors().contains(&rewire.old));
    if !names_old {
        return None;
    }

    let mut path = Vec::new();
    let mut current = rewire.old;
    while !dispatchers.contains(&current) {
        if path.len() >= MAX_CHAIN_LEN || path.contains(&current) {
            return None;
        }
        let Some(SsaOp::Jump { target }) = ssa.block(current).and_then(SsaBlock::last_op) else {
            return None;
        };
        path.push(current);
        current = *target;
    }
    let dispatcher = current;
    path.push(dispatcher);

    if rewire.exit != dispatcher {
        let Some(SsaOp::Switch { default, .. }) =
            ssa.block(dispatcher).and_then(SsaBlock::control_terminator)
        else {
            return None;
        };
        let mut link = *default;
        let mut walked = 0usize;
        loop {
            if walked >= MAX_OVERFLOW_CHAIN || path.contains(&link) {
                return None;
            }
            walked = walked.saturating_add(1);
            path.push(link);
            if link == rewire.exit {
                break;
            }
            let next = match ssa.block(link).and_then(SsaBlock::control_terminator) {
                Some(SsaOp::BranchCmp {
                    cmp: CmpKind::Eq,
                    false_target,
                    ..
                }) => *false_target,
                Some(SsaOp::BranchCmp {
                    cmp: CmpKind::Ne,
                    true_target,
                    ..
                }) => *true_target,
                _ => return None,
            };
            link = next;
        }
    }

    let exit_reaches_new = ssa
        .block(rewire.exit)
        .and_then(SsaBlock::control_terminator)
        .is_some_and(|op| op.successors().contains(&rewire.new));
    (path.last() == Some(&rewire.exit) && exit_reaches_new).then_some(path)
}

/// Plans how `path` is replayed for `rewire`: replayed operations, values left
/// held for bypassed variables, and phi operands supplied to `rewire.new`.
fn replay<T: Target>(
    before: &SsaFunction<T>,
    rewire: Rewire,
    path: &[usize],
    bypass: &Bypass,
    fresh: &mut dyn FnMut(SsaVarId) -> SsaVarId,
) -> Option<Plan<T>> {
    let disturbed = &bypass.disturbed;
    let needed = &bypass.live_past;
    let successors = before
        .block(rewire.from)?
        .control_terminator()?
        .successors();
    let split = successors.iter().any(|&successor| successor != rewire.old);
    if split && (in_any_clause(before, rewire.from) || in_any_clause(before, rewire.new)) {
        return None;
    }

    let mut renamed: BTreeMap<SsaVarId, SsaVarId> = BTreeMap::new();
    let mut replay_ops: Vec<SsaOp<T>> = Vec::new();
    let mut defined: Vec<SsaVarId> = Vec::new();
    let mut previous = rewire.from;

    for &block_idx in path {
        let block = before.block(block_idx)?;
        // A block's phis read their incoming operands in parallel.
        let mut entered: Vec<(SsaVarId, SsaVarId)> = Vec::new();
        for phi in block.phi_nodes() {
            let operand = phi
                .operands()
                .iter()
                .find(|operand| operand.predecessor() == previous && !operand.is_exceptional())?;
            let value = renamed
                .get(&operand.value())
                .copied()
                .unwrap_or(operand.value());
            entered.push((phi.result(), value));
        }
        for (result, value) in entered {
            renamed.insert(result, value);
            defined.push(result);
        }
        for instr in block.instructions() {
            if bypass.slots.written_by(before, instr.op()) {
                return None;
            }
            if instr.is_terminator() || !instr.op().defs().any(|def| needed.contains(def)) {
                continue;
            }
            if !instr.is_pure() {
                return None;
            }
            for def in instr.op().defs() {
                let next = fresh(def);
                renamed.insert(def, next);
                defined.push(def);
            }
            replay_ops.push(instr.op().remap_variables(|var| renamed.get(&var).copied()));
        }
        previous = block_idx;
    }

    // Any bypassed value handed on is copied at the end of the edge so parallel
    // phi reads observe the values reaching edge entry.
    let mut copies: BTreeMap<SsaVarId, SsaVarId> = BTreeMap::new();
    let mut hand_on = |value: SsaVarId, ops: &mut Vec<SsaOp<T>>| -> SsaVarId {
        if !disturbed.contains(value) {
            return value;
        }
        *copies.entry(value).or_insert_with(|| {
            let dest = fresh(value);
            ops.push(SsaOp::Copy { dest, src: value });
            dest
        })
    };

    let mut holds = BTreeMap::new();
    for value in defined {
        if !needed.contains(value) {
            continue;
        }
        let Some(&held) = renamed.get(&value) else {
            continue;
        };
        if held == value {
            continue;
        }
        holds.insert(value, hand_on(held, &mut replay_ops));
    }

    let mut operands = Vec::new();
    for (phi_idx, phi) in before.block(rewire.new)?.phi_nodes().iter().enumerate() {
        let operand = phi
            .operands()
            .iter()
            .find(|operand| operand.predecessor() == rewire.exit && !operand.is_exceptional())?;
        let value = renamed
            .get(&operand.value())
            .copied()
            .unwrap_or(operand.value());
        operands.push((phi_idx, hand_on(value, &mut replay_ops)));
    }

    Some(Plan {
        rewire,
        split,
        replay: replay_ops,
        holds,
        operands,
    })
}

/// Applies one planned rewire, returning the block where the edge's definitions
/// are placed (`from`, or the newly appended split block).
fn apply_plan<T: Target>(
    editor: &mut SsaEditor<'_, T>,
    rewire: Rewire,
    split: bool,
    replay_ops: Vec<SsaOp<T>>,
    operands: Vec<(usize, SsaVarId)>,
) -> Result<usize> {
    let site = if split {
        let site = editor.function().block_count();
        let mut block = SsaBlock::new(site);
        for replayed in replay_ops {
            block.add_instruction(SsaInstruction::synthetic(replayed));
        }
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump {
            target: rewire.new,
        }));
        editor.append_block(block)?;
        editor.redirect_terminator_target(rewire.from, rewire.old, site)?;
        site
    } else {
        for replayed in replay_ops {
            editor.insert_before_terminator(rewire.from, SsaInstruction::synthetic(replayed))?;
        }
        editor.redirect_terminator_target(rewire.from, rewire.old, rewire.new)?;
        rewire.from
    };
    for (phi_idx, value) in operands {
        editor.add_phi_operand(rewire.new, phi_idx, value, site)?;
    }
    Ok(site)
}

/// Derives a temporary variable typed like `like` for a replayed edge value,
/// carrying host [`VariableFacts`](crate::facts::VariableFacts) under
/// [`Derivation::Reconstruction`].
///
/// Uses [`VariableOrigin::Phi`] rather than `like`'s slot origin so lowering
/// does not assign a conflicting storage slot during parallel phi hand-off.
fn fresh_like<T: Target>(
    editor: &mut SsaEditor<'_, T>,
    before: &SsaFunction<T>,
    like: SsaVarId,
) -> SsaVarId {
    let var_type = before
        .variable(like)
        .map_or_else(T::unknown_type, |variable| variable.var_type().clone());
    editor.derive_variable(
        like,
        VariableOrigin::Phi,
        0,
        DefSite::entry(),
        var_type,
        Derivation::Reconstruction,
    )
}

/// Returns whether `block` lies in any part of any exception clause, where a
/// split block appended at the end of the function could not reside.
fn in_any_clause<T: Target>(ssa: &SsaFunction<T>, block: usize) -> bool {
    ssa.exception_handlers()
        .iter()
        .any(|handler| handler.parts().any(|(_, range)| range.contains(block)))
}

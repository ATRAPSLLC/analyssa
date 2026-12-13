//! Frame cells promoted to values across the blocks that read them.
//!
//! The memory pass forwards a stored value to a load the store dominates, and
//! a loaded value to a later load of the same version. A load at a merge - a
//! loop's header reading the counter its preheader and its latch both store,
//! the one `pop eax` several paths' `push -3` and `push -2` share - has
//! neither: what it reads is one of several stores, by the path taken. Where
//! every version of the cell that reaches its loads, through the merges memory
//! SSA places, is a store of exactly the cell, each load's value is the stored
//! value that reaches it, and a phi of the memory SSA's shape answers it. The
//! stores stay: whether anything still reads them is the frame's own liveness
//! to decide, which removes those nothing does.
//!
//! A cell's loads are answered only where, for every one of them:
//! - it reads a cell of the stack at a fixed place: of the function's own
//!   frame, or of the caller's memory above it, a stack argument the
//!   function reuses as a local, as MSVC reuses a parameter's slot for a loop
//!   counter ([`FrameAnchors::caller_cell`]);
//! - every version reaching it ([`MemorySsa::version_before_id`]), through
//!   the merges ([`MemorySsa::memory_phi`]), is a store of exactly the cell
//!   ([`MemorySsa::defined_at`]): no call, no store of overlapping bytes and
//!   no access through an escaped address reaches it, each of which memory
//!   SSA gives a version of its own. Nor does a value the function was
//!   entered with, but in a stack argument the callers pass
//!   ([`FunctionFacts::stack_arguments`]): there it is the parameter, which
//!   a load of the cell at entry reads. A load of that value that comes
//!   before every read of it answers them all, and where none does, the
//!   load is made at the top of the entry block, which cannot fault: the
//!   callers pass those bytes;
//! - the stores of the cell agree on the type of what they store
//!   ([`SsaFunction::agreed_type`]), of the width the load reads: a store
//!   writes the value's bits, and a load that reads them as another type of
//!   that width is the reinterpretation of what reaches it.
//!
//! A cell is judged by what reaches its loads, not by every write it has: the
//! cell an argument is pushed into for a call, which the call may write, holds
//! a value of the function's where a later push and its pop hand one through
//! it, and an address of the frame that left the function reaches only what
//! memory SSA says it may. But it is answered whole or not at all: one load a
//! call or an indexed store may reach keeps every load of the cell, so that a
//! variable is never a value at one read and memory at the next.

use std::{collections::BTreeMap, sync::Arc};

use rustc_hash::FxHashMap;

use crate::{
    FunctionFacts,
    analysis::{
        cfg::SsaCfg,
        frame::FrameAnchors,
        memory::{MemoryDefSite, MemoryLocation, MemoryOp, MemorySsa},
    },
    events::EventKind,
    facts::Derivation,
    graph::{NodeId, algorithms::DominatorTree},
    interrupt::{Interrupted, Probe},
    ir::{
        function::{SsaEditOptions, SsaFunction},
        instruction::SsaInstruction,
        ops::{AccessQualifiers, SsaOp},
        phi::{PhiEdge, PhiNode},
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    scheduling::PassEnv,
    target::Target,
};

/// What reaches a load of a promoted cell: a stored value, or a phi the
/// promotion places.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reaching {
    /// A value the function has.
    Value(SsaVarId),
    /// The phi placed at the given position of [`CellPromotion::phis`].
    Phi(usize),
    /// The parameter loaded at entry, at the given position of
    /// [`CellPromotion::entries`].
    Entry(usize),
}

/// A phi the promotion places.
#[derive(Debug, Clone)]
pub struct PromotedPhi<T: Target> {
    /// The block it goes in.
    pub block: usize,
    /// The type of the cell's value.
    pub value_type: T::Type,
    /// The origin the cell's loads name it by.
    pub origin: VariableOrigin,
    /// The cell's first load, which the phi stands for as each of them does:
    /// what the host knows of the cell's value, its storage among it, it knows
    /// of the phi.
    pub stands_for: SsaVarId,
    /// Its operands: the predecessor, the kind of edge, and what reaches it.
    pub operands: Vec<(usize, PhiEdge, Reaching)>,
}

/// A load of a parameter the promotion makes at the top of the entry block:
/// what a stack argument holds on entry, which no load before every read of
/// it already reads.
#[derive(Debug, Clone)]
pub struct PromotedEntry<T: Target> {
    /// The bytes off the entry stack pointer the argument begins at.
    pub offset: i64,
    /// The type of the cell's value.
    pub value_type: T::Type,
    /// How the cell's loads access it.
    pub access: AccessQualifiers,
    /// The origin the cell's loads name it by.
    pub origin: VariableOrigin,
    /// The cell's first load, which the loaded value stands for as each of
    /// them does.
    pub stands_for: SsaVarId,
}

/// A load a promotion answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromotedLoad<T: Target> {
    /// The block holding the load.
    pub block: usize,
    /// The load's position in it.
    pub instr: usize,
    /// The value the load defines.
    pub dest: SsaVarId,
    /// What reaches it.
    pub reaching: Reaching,
    /// The type the load reads, where it is not the stored values' type.
    pub read_type: Option<T::Type>,
}

/// The phis and answered loads that promote every cell that may be promoted.
#[derive(Debug, Clone)]
pub struct CellPromotion<T: Target> {
    /// The phis to place, in placement order.
    pub phis: Vec<PromotedPhi<T>>,
    /// The loads answered, in the order the walk of the dominator tree
    /// reaches them.
    pub loads: Vec<PromotedLoad<T>>,
    /// The parameters to load at entry, in insertion order.
    pub entries: Vec<PromotedEntry<T>>,
}

impl<T: Target> CellPromotion<T> {
    /// Plans the answer to every load of a cell of `ssa`'s stack, its own
    /// frame's or a stack argument, that only stores of exactly the cell
    /// reach, from `mem_ssa`, its memory SSA, and
    /// `anchors`, the values its frame is addressed from.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `mem_ssa` - Its memory SSA.
    /// * `anchors` - The values its frame is addressed from.
    /// * `probe` - What the plan asks, every so many versions and loads,
    ///   whether to stop.
    ///
    /// # Errors
    ///
    /// [`Interrupted`] where the probe stopped the plan: no plan is made of a
    /// walk that did not finish.
    pub fn plan(
        ssa: &SsaFunction<T>,
        mem_ssa: &MemorySsa<T>,
        anchors: &FrameAnchors,
        probe: Probe<'_>,
    ) -> Result<Self, Interrupted> {
        let mut steps = 0usize;
        let mut step = || {
            steps = steps.saturating_add(1);
            if probe.interrupted_at(steps) {
                Err(Interrupted)
            } else {
                Ok(())
            }
        };
        // The loads of each unindexed cell of the stack, the frame's or the
        // caller's, in function order.
        let mut loaded: BTreeMap<usize, Vec<&MemoryOp<T>>> = BTreeMap::new();
        for operation in mem_ssa.operations() {
            if let MemoryOp::Load { location, .. } = operation
                && let MemoryLocation::Indirect(cell) = location
                && cell.index.is_none()
                && (anchors.cell(location).is_some() || anchors.caller_cell(location).is_some())
                && let Some(id) = mem_ssa.location_id(location)
            {
                loaded.entry(id).or_default().push(operation);
            }
        }
        let by_position: FxHashMap<(usize, usize), &MemoryOp<T>> = mem_ssa
            .operations()
            .iter()
            .map(|operation| ((operation.block(), operation.instr()), operation))
            .collect();
        let type_of = |value: SsaVarId| ssa.variable(value).map(|variable| variable.var_type());
        // The stack arguments the callers pass, whose cells hold the
        // parameter on entry.
        let arguments = ssa.facts().stack_arguments().and_then(|area| area.bits());
        let entry_stack_pointer = ssa.entry_stack_pointer();
        // Which blocks dominate which, worked out where a parameter's value
        // is read.
        let mut dominators: Option<Arc<DominatorTree>> = None;
        let mut plan = Self {
            phis: Vec::new(),
            loads: Vec::new(),
            entries: Vec::new(),
        };
        'cell: for (id, loads) in loaded {
            let Some(location) = mem_ssa.location_by_id(id) else {
                continue;
            };
            let Some(MemoryOp::Load { dest: first, .. }) = loads.first().copied() else {
                continue;
            };
            let Some(origin) = ssa.variable(*first).map(|variable| variable.origin()) else {
                continue;
            };
            let passed = arguments
                .clone()
                .is_some_and(|bits| anchors.always_within(location, bits));
            // What holds each version of the cell, and the one type the
            // stores of exactly it agree on.
            let mut held: Vec<Held> = Vec::new();
            let mut stored_type: Option<T::Type> = None;
            let mut agreed = true;
            for site in mem_ssa.definition_sites(id) {
                step()?;
                held.push(match *site {
                    MemoryDefSite::Store { block, instr } => match by_position.get(&(block, instr))
                    {
                        Some(MemoryOp::Store {
                            location: stored,
                            value,
                            ..
                        }) if stored == location => {
                            match (type_of(*value), &stored_type) {
                                (None, _) => agreed = false,
                                (Some(held), None) => stored_type = Some(held.clone()),
                                (Some(held), Some(known)) => {
                                    match SsaFunction::<T>::agreed_type(known, held) {
                                        Some(both) => stored_type = Some(both),
                                        None => agreed = false,
                                    }
                                }
                            }
                            Held::Stored(*value)
                        }
                        _ => Held::Unknown,
                    },
                    MemoryDefSite::Phi { block } => Held::Merged(block),
                    MemoryDefSite::Entry if passed => Held::Entered,
                    MemoryDefSite::Entry
                    | MemoryDefSite::Image
                    | MemoryDefSite::ExceptionEntry { .. } => Held::Unknown,
                });
            }
            let Some(value_type) = stored_type.filter(|_| agreed) else {
                continue;
            };
            let Some(width) = T::bit_width(&value_type) else {
                continue;
            };
            // A version nothing but stores of the cell make, through every
            // merge it is made of. An unknown one makes every merge it is
            // part of unknown, from merge to merge.
            let mut unknown: Vec<bool> = held.iter().map(|held| *held == Held::Unknown).collect();
            let mut feeds: Vec<Vec<usize>> = vec![Vec::new(); held.len()];
            for (version, holder) in held.iter().enumerate() {
                let Held::Merged(block) = *holder else {
                    continue;
                };
                step()?;
                let phi = mem_ssa
                    .memory_phi(block, id)
                    .filter(|phi| usize::try_from(phi.result_version).ok() == Some(version));
                // A merge whose operands are not all versions of the cell.
                let mut incomplete = phi.is_none();
                for operand in phi.iter().flat_map(|phi| &phi.operands) {
                    let fed = usize::try_from(operand.version)
                        .ok()
                        .and_then(|operand| feeds.get_mut(operand));
                    match fed {
                        Some(fed) => fed.push(version),
                        None => incomplete = true,
                    }
                }
                if incomplete && let Some(merge) = unknown.get_mut(version) {
                    *merge = true;
                }
            }
            let mut spreading: Vec<usize> = unknown
                .iter()
                .enumerate()
                .filter_map(|(version, unknown)| unknown.then_some(version))
                .collect();
            while let Some(version) = spreading.pop() {
                step()?;
                for &merge in feeds.get(version).into_iter().flatten() {
                    if let Some(known) = unknown.get_mut(merge).filter(|unknown| !**unknown) {
                        *known = true;
                        spreading.push(merge);
                    }
                }
            }
            // Each load with the version reaching it and the type it reads,
            // where every load of the cell is one stores of exactly it reach:
            // a cell some load of which reads what else wrote it stays a cell
            // whole, its other loads with it, so that one variable is not a
            // value at one read and memory at the next.
            let mut answered: Vec<(&MemoryOp<T>, SsaVarId, &T::Type, usize)> = Vec::new();
            for load in loads {
                step()?;
                let MemoryOp::Load { dest, .. } = load else {
                    continue 'cell;
                };
                let Some(read) = type_of(*dest).filter(|read| T::bit_width(read) == Some(width))
                else {
                    continue 'cell;
                };
                let version = mem_ssa
                    .version_before_id(id, load.block(), load.instr())
                    .and_then(|version| usize::try_from(version).ok())
                    .filter(|version| unknown.get(*version) == Some(&false));
                let Some(version) = version else {
                    continue 'cell;
                };
                answered.push((load, *dest, read, version));
            }
            // The phi placed for each merge a load reaches, by its version,
            // and the merges in placement order. Undone where the cell is not
            // promoted after all.
            let placed_from = plan.phis.len();
            let mut placed: FxHashMap<usize, usize> = FxHashMap::default();
            let mut reached: Vec<usize> = Vec::new();
            for &(_, _, _, version) in &answered {
                let mut pending = vec![version];
                while let Some(version) = pending.pop() {
                    step()?;
                    let Some(&Held::Merged(block)) = held.get(version) else {
                        continue;
                    };
                    if placed.contains_key(&version) {
                        continue;
                    }
                    placed.insert(version, plan.phis.len());
                    plan.phis.push(PromotedPhi {
                        block,
                        value_type: value_type.clone(),
                        origin,
                        stands_for: *first,
                        operands: Vec::new(),
                    });
                    reached.push(version);
                    if let Some(phi) = mem_ssa.memory_phi(block, id) {
                        pending.extend(
                            phi.operands
                                .iter()
                                .filter_map(|operand| usize::try_from(operand.version).ok()),
                        );
                    }
                }
            }
            // The parameter, where a load or a merge reads the value the
            // cell was entered with: the first load of it every such read
            // comes after, else one made at entry.
            let entered = |version: u32| {
                usize::try_from(version)
                    .ok()
                    .and_then(|version| held.get(version))
                    == Some(&Held::Entered)
            };
            let mut reads: Vec<EntryRead> = answered
                .iter()
                .filter(|(_, _, _, version)| held.get(*version) == Some(&Held::Entered))
                .map(|(load, ..)| EntryRead::At(load.block(), load.instr()))
                .collect();
            for &merge in &reached {
                let Some(&Held::Merged(block)) = held.get(merge) else {
                    continue;
                };
                for operand in mem_ssa
                    .memory_phi(block, id)
                    .into_iter()
                    .flat_map(|phi| &phi.operands)
                    .filter(|operand| entered(operand.version))
                {
                    reads.push(if operand.exceptional {
                        EntryRead::Raised(operand.predecessor)
                    } else {
                        EntryRead::End(operand.predecessor)
                    });
                }
            }
            let parameter = if reads.is_empty() {
                None
            } else {
                let tree = dominators
                    .get_or_insert_with(|| SsaCfg::from_ssa(ssa).dominators())
                    .clone();
                let before = |(block, instr): (usize, usize), read: &EntryRead| match *read {
                    EntryRead::At(at, at_instr) => {
                        (block == at && instr <= at_instr)
                            || (block != at && tree.dominates(NodeId::new(block), NodeId::new(at)))
                    }
                    EntryRead::End(at) => {
                        block == at || tree.dominates(NodeId::new(block), NodeId::new(at))
                    }
                    EntryRead::Raised(at) => {
                        block != at && tree.dominates(NodeId::new(block), NodeId::new(at))
                    }
                };
                // Any answered load reads the cell's width, whatever sign its
                // type spells: the parameter's bits, which a merge takes as
                // its other operands' integer.
                let loaded = answered.iter().find(|(load, _, _, version)| {
                    held.get(*version) == Some(&Held::Entered)
                        && reads
                            .iter()
                            .all(|entry_read| before((load.block(), load.instr()), entry_read))
                });
                match loaded {
                    Some((_, dest, ..)) => Some(Reaching::Value(*dest)),
                    None => {
                        // At the top of the entry block, where nothing merges
                        // into the cell, through the entry stack pointer the
                        // cell is measured from, as the cell's loads access
                        // it.
                        let entry = DefSite::entry().block();
                        let offset = match location {
                            MemoryLocation::Indirect(cell) => cell
                                .base
                                .value()
                                .and_then(|anchor| anchors.canonical(anchor, cell.offset_bits))
                                .filter(|(root, _)| Some(*root) == entry_stack_pointer)
                                .and_then(|(_, bits)| {
                                    (bits.checked_rem(8) == Some(0)).then_some(bits / 8)
                                }),
                            _ => None,
                        };
                        let access = answered.first().and_then(|(load, ..)| {
                            match ssa.block(load.block())?.instruction(load.instr())?.op() {
                                SsaOp::LoadIndirect { access, .. } => Some(*access),
                                _ => None,
                            }
                        });
                        let made = offset
                            .zip(access)
                            .filter(|_| mem_ssa.memory_phi(entry, id).is_none())
                            .map(|(offset, access)| PromotedEntry {
                                offset,
                                value_type: value_type.clone(),
                                access,
                                origin,
                                stands_for: *first,
                            });
                        let Some(made) = made else {
                            plan.phis.truncate(placed_from);
                            continue 'cell;
                        };
                        plan.entries.push(made);
                        Some(Reaching::Entry(plan.entries.len().saturating_sub(1)))
                    }
                }
            };
            let reaching = |version: usize| match held.get(version) {
                Some(Held::Stored(value)) => Some(Reaching::Value(*value)),
                Some(Held::Merged(_)) => placed.get(&version).copied().map(Reaching::Phi),
                Some(Held::Entered) => parameter,
                Some(Held::Unknown) | None => None,
            };
            for merge in reached {
                let (Some(&Held::Merged(block)), Some(&position)) =
                    (held.get(merge), placed.get(&merge))
                else {
                    continue;
                };
                let Some(phi) = mem_ssa.memory_phi(block, id) else {
                    continue;
                };
                let operands = phi
                    .operands
                    .iter()
                    .filter_map(|operand| {
                        let edge = if operand.exceptional {
                            PhiEdge::Exceptional
                        } else {
                            PhiEdge::Normal
                        };
                        let value = usize::try_from(operand.version).ok().and_then(reaching)?;
                        Some((operand.predecessor, edge, value))
                    })
                    .collect();
                if let Some(promoted) = plan.phis.get_mut(position) {
                    promoted.operands = operands;
                }
            }
            for (load, dest, read, version) in answered {
                let Some(reaching) = reaching(version) else {
                    continue;
                };
                plan.loads.push(PromotedLoad {
                    block: load.block(),
                    instr: load.instr(),
                    dest,
                    reaching,
                    read_type: (*read != value_type).then(|| read.clone()),
                });
            }
        }
        Ok(plan)
    }

    /// Whether the plan promotes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.loads.is_empty()
    }

    /// Places the phis and answers the loads in one edit of `ssa`, returning
    /// whether it changed.
    ///
    /// Each parameter is loaded at the top of the entry block first, each
    /// through an address of its own off the entry stack pointer. Each
    /// answered load's readers read what reaches it, and the load goes,
    /// unless it also writes a slot the function reads as storage. A load
    /// whose readers cannot all be moved keeps them, and stays.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function the plan was made for, unchanged since.
    /// * `env` - The environment of the pass.
    pub fn apply(self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> bool {
        if self.is_empty() {
            return false;
        }
        let slots = ssa.storage_slots();
        let entry_stack_pointer = ssa.entry_stack_pointer();
        let entry = DefSite::entry().block();
        let mut promoted = 0usize;
        let report = env.edit(ssa, SsaEditOptions::new(), |editor| {
            // The parameters first, so that each is defined before what
            // reads it; the loads answered in the entry block move down past
            // them.
            let mut parameters: Vec<SsaVarId> = Vec::with_capacity(self.entries.len());
            let mut made = 0usize;
            for parameter in &self.entries {
                let Some(pointer) = entry_stack_pointer else {
                    break;
                };
                let pointer_type = editor
                    .function()
                    .variable(pointer)
                    .map_or_else(T::unknown_type, |variable| variable.var_type().clone());
                let address = editor.create_fresh_variable(
                    VariableOrigin::Phi,
                    0,
                    DefSite::instruction(entry, made),
                    pointer_type.clone(),
                );
                editor.insert_instruction(
                    entry,
                    made,
                    SsaInstruction::synthetic(SsaOp::PtrAdd {
                        dest: address,
                        base: pointer,
                        index: None,
                        stride: 0,
                        offset: parameter.offset,
                        result_type: pointer_type,
                    }),
                )?;
                made = made.saturating_add(1);
                let value = editor.derive_variable(
                    parameter.stands_for,
                    parameter.origin,
                    0,
                    DefSite::instruction(entry, made),
                    parameter.value_type.clone(),
                    Derivation::Rename,
                );
                editor.insert_instruction(
                    entry,
                    made,
                    SsaInstruction::synthetic(SsaOp::LoadIndirect {
                        dest: value,
                        addr: address,
                        value_type: parameter.value_type.clone(),
                        access: parameter.access,
                    }),
                )?;
                made = made.saturating_add(1);
                parameters.push(value);
            }
            let placed = |block: usize, instr: usize| {
                if block == entry {
                    (block, instr.saturating_add(made))
                } else {
                    (block, instr)
                }
            };
            let results: Vec<SsaVarId> = self
                .phis
                .iter()
                .map(|phi| {
                    editor.derive_variable(
                        phi.stands_for,
                        phi.origin,
                        0,
                        DefSite::phi(phi.block),
                        phi.value_type.clone(),
                        Derivation::Rename,
                    )
                })
                .collect();
            let resolve = |reaching: Reaching| match reaching {
                Reaching::Value(value) => Some(value),
                Reaching::Phi(position) => results.get(position).copied(),
                Reaching::Entry(position) => parameters.get(position).copied(),
            };
            for (phi, &result) in self.phis.iter().zip(&results) {
                let mut node = PhiNode::new(result, phi.origin);
                for &(predecessor, edge, reaching) in &phi.operands {
                    let Some(value) = resolve(reaching) else {
                        continue;
                    };
                    match edge {
                        PhiEdge::Normal => node.set_operand(predecessor, value),
                        PhiEdge::Exceptional => {
                            node.add_exceptional_operand(predecessor, value);
                        }
                    }
                }
                editor.add_phi(phi.block, node)?;
            }
            // A load answered by another answered load's value reads what
            // that one was answered with.
            let mut replaced: FxHashMap<SsaVarId, SsaVarId> = FxHashMap::default();
            let surviving = |replaced: &FxHashMap<SsaVarId, SsaVarId>, value: SsaVarId| {
                let mut source = value;
                for _ in 0..=replaced.len() {
                    match replaced.get(&source) {
                        Some(next) => source = *next,
                        None => break,
                    }
                }
                source
            };
            for load in &self.loads {
                let Some(value) = resolve(load.reaching) else {
                    continue;
                };
                let (block, instr) = placed(load.block, load.instr);
                let source = surviving(&replaced, value);
                if source == load.dest {
                    continue;
                }
                if let Some(read_type) = &load.read_type {
                    // The load becomes the reinterpretation of what reaches
                    // it, and its result keeps its readers and its type.
                    let held = editor
                        .function()
                        .variable(source)
                        .map(|variable| variable.var_type().clone())
                        .unwrap_or_else(T::unknown_type);
                    editor.replace_instruction_op(
                        block,
                        instr,
                        SsaOp::reinterpretation(load.dest, source, read_type.clone(), &held),
                    )?;
                    promoted = promoted.saturating_add(1);
                    continue;
                }
                if editor.replace_uses_checked(load.dest, source).is_complete() {
                    let writes_slot = editor
                        .function()
                        .block(block)
                        .and_then(|this| this.instruction(instr))
                        .is_some_and(|this| slots.written_by(editor.function(), this.op()));
                    if !writes_slot {
                        editor.nop_instruction(block, instr)?;
                    }
                    replaced.insert(load.dest, source);
                    promoted = promoted.saturating_add(1);
                }
            }
            Ok(())
        });
        if let Err(error) = report {
            env.declined("frame cell promotion", &error);
            return false;
        }
        if promoted > 0 {
            env.record(EventKind::LoadForwarded).message(format!(
                "answered {promoted} load(s) of frame cells with the stores reaching them"
            ));
        }
        promoted > 0
    }
}

/// A read of the value a stack argument's cell was entered with, which the
/// load answering it must come before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryRead {
    /// A load at the given block and position.
    At(usize, usize),
    /// A merge's operand on the normal edge out of the given block: read at
    /// its end.
    End(usize),
    /// A merge's operand on the exceptional edge out of the given block:
    /// read wherever in it an instruction raises.
    Raised(usize),
}

/// What holds one version of a cell considered for promotion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    /// A store of exactly the cell, of the given value.
    Stored(SsaVarId),
    /// The merge memory SSA places at the given block.
    Merged(usize),
    /// The value the cell was entered with, where the cell is a stack
    /// argument the callers pass: the parameter.
    Entered,
    /// Anything else: the value the function is entered with in a cell no
    /// caller passes, a call, a store of other bytes, an access through an
    /// escaped address.
    Unknown,
}

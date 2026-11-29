//! Scoped SSA reconstruction for the values one edit disturbs.
//!
//! A transform that adds a control-flow edge can make a value's definition stop
//! reaching some of its reads: control now arrives at a block without having
//! passed the definition. Re-placing the phis that answer for it is standard
//! SSA construction, but it does **not** need to be done for the whole
//! function. A renaming [`SsaFunction::construct_ssa`] is the whole-function
//! form, and it reconstructs by rename group - the set of SSA values that are versions of
//! one storage location - which only IR whose frontend states that grouping,
//! and keeps it complete through every pass, can use.
//!
//! This module is the other form: **name the values the edit disturbed and the
//! value each new edge carries, and reconstruct exactly those.** Nothing else
//! is touched, no grouping is consulted, and the answer is decided from the
//! graph as it stands after the edit.
//!
//! # What it does
//!
//! For one [`ValueUpdate`], the definitions of "the variable" are the block
//! defining `value` plus the tail of each new edge. Phis go at the iterated
//! dominance frontier of those blocks, pruned to where the variable is live, and
//! every read of `value` is rewritten to the definition that now reaches it. A
//! read the edit did not disturb resolves to `value` itself and is left alone.
//!
//! # What it refuses
//!
//! A phi needs a value on every incoming edge. When a predecessor has none -
//! the variable is not defined on any path reaching it - the reconstruction is
//! abandoned rather than invented, because the alternative is a read answered
//! by a value that never reached it. The caller's edit session then rolls back.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    Error, Result,
    analysis::cfg::SsaCfg,
    facts::Derivation,
    graph::{
        NodeId,
        algorithms::{
            DominanceFrontiers, DominatorTree, compute_dominance_frontiers, compute_dominators,
        },
    },
    ir::{
        function::SsaFunction,
        phi::{PhiEdge, PhiNode, PhiOperand},
        variable::{DefSite, SsaVarId},
    },
    target::Target,
};

/// One value to reconstruct, and where the variable it names is defined now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueUpdate {
    /// The value whose reads the edit may have cut off from their definition.
    ///
    /// Its own definition is one of the variable's definitions too, when the
    /// edit left it reachable. When the edit deleted it - a dispatcher's phi
    /// that unflattening removes - [`Self::definitions`] is the whole story.
    pub value: SsaVarId,
    /// `(block, value)`: at the end of `block`, the variable this reconstructs
    /// holds `value`.
    ///
    /// Per block rather than per edge, because that is what a definition is: a
    /// block that assigns the variable assigns it for every successor. An edit
    /// that reroutes a branch states the definitions its rerouting exposed -
    /// for a dispatcher, the values its cases write back.
    pub definitions: Vec<(usize, SsaVarId)>,
}

/// What a reconstruction changed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reconstruction {
    /// Phi nodes placed.
    pub phis: usize,
    /// Reads, instruction operands and phi operands, rewritten to the
    /// definition that now reaches them.
    pub rewritten: usize,
}

impl Reconstruction {
    /// Whether the reconstruction changed the function.
    #[must_use]
    pub const fn changed(&self) -> bool {
        self.phis > 0 || self.rewritten > 0
    }
}

/// The definition reaching a point: a value that already exists, or one of the
/// phis this reconstruction is about to place.
///
/// A phi cannot be named by id while the plan is being made - its result is
/// minted only once every placement is known, and a phi's own operands can name
/// another phi - so it is named by the block it goes in and resolved at the
/// end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Def {
    /// A value the function already has.
    Value(SsaVarId),
    /// The phi this reconstruction places in the given block.
    NewPhi(usize),
}

impl<T: Target> SsaFunction<T> {
    /// Reconstructs the values an edge-adding edit disturbed.
    ///
    /// Each update names one value and where the variable it stands for is
    /// defined now; the reconstruction places the phis those definitions call
    /// for and rewrites every read to the one that reaches it. A read the edit
    /// did not disturb still resolves to `value` and is left alone. Each update
    /// is reconstructed on its own, against the graph as it stands.
    ///
    /// # Arguments
    ///
    /// * `updates` - The values to reconstruct and the values the new edges
    ///   carry for them.
    ///
    /// # Returns
    ///
    /// The phis placed and the reads rewritten.
    ///
    /// # Errors
    ///
    /// Returns an error when a phi the reconstruction needs has a predecessor
    /// the variable does not reach, which is the case it refuses to invent a
    /// value for.
    pub fn reconstruct_values(&mut self, updates: &[ValueUpdate]) -> Result<Reconstruction> {
        if updates.is_empty() || self.blocks.is_empty() {
            return Ok(Reconstruction::default());
        }
        // One update per value: two naming one value state the definitions of
        // one variable, and planned apart they would each place a phi where the
        // other does.
        let mut merged: BTreeMap<SsaVarId, BTreeMap<usize, SsaVarId>> = BTreeMap::new();
        for update in updates {
            let definitions = merged.entry(update.value).or_default();
            for &(block, value) in &update.definitions {
                if definitions
                    .insert(block, value)
                    .is_some_and(|known| known != value)
                {
                    return Err(Error::new(format!(
                        "cannot reconstruct {:?}: B{block} is stated to end holding two values",
                        update.value
                    )));
                }
            }
        }
        // The plans read each value's definition and reads from its def site
        // and use list, exact once refreshed: inside an edit session they can
        // lag the session's edits, and a scan per value of the function would
        // make a reconstruction of many values cost as many functions.
        self.refresh_def_sites();
        self.recompute_uses();
        let placed = {
            let cfg = SsaCfg::from_ssa(self);
            let dominators = compute_dominators(&cfg, NodeId::new(0));
            let frontiers = compute_dominance_frontiers(&cfg, &dominators);
            let mut plans = Vec::new();
            for (value, definitions) in merged {
                plans.push(plan_update(
                    self,
                    &cfg,
                    &dominators,
                    &frontiers,
                    value,
                    &definitions,
                )?);
            }
            plans
        };
        // Each plan names existing phis and instructions by index, which
        // applying another plan leaves where they are: new phis are appended.
        let mut total = Reconstruction::default();
        for plan in placed {
            let applied = apply_plan(self, plan)?;
            total.phis = total.phis.saturating_add(applied.phis);
            total.rewritten = total.rewritten.saturating_add(applied.rewritten);
        }
        if total.changed() {
            self.refresh_def_sites();
            self.recompute_uses();
        }
        Ok(total)
    }
}

/// The operands of a phi a reconstruction places: for each, the predecessor,
/// the kind of edge, and what reaches its end.
type PlacedOperands = Vec<(usize, PhiEdge, Def)>;

/// One reconstruction, resolved against the pre-edit graph and ready to apply.
struct Plan {
    /// The value being reconstructed.
    value: SsaVarId,
    /// Each block that receives a new phi, in block order, with its operands.
    phis: Vec<(usize, PlacedOperands)>,
    /// Instruction reads to rewrite: `(block, instruction, replacement)`.
    reads: Vec<(usize, usize, Def)>,
    /// Phi operands to rewrite: `(block, phi index, operand index, replacement)`.
    operands: Vec<(usize, usize, usize, Def)>,
}

/// Where a value is defined and read, from its def site and use list.
struct Sites {
    /// The block defining the value, and the instruction defining it there,
    /// `None` for a phi; no block for a value the function is entered with
    /// or that nothing defines.
    definition: Option<(usize, Option<usize>)>,
    /// Instructions reading the value, `(block, instruction)`.
    reads: BTreeSet<(usize, usize)>,
    /// Phi operands naming the value: `(block, phi index, operand index)`,
    /// with the operand's predecessor and whether it is a throw's.
    operands: BTreeSet<(usize, usize, usize, usize, bool)>,
}

impl Sites {
    /// Where `value` is defined and read in `ssa`, whose def sites and use
    /// lists are exact.
    fn of<T: Target>(ssa: &SsaFunction<T>, value: SsaVarId) -> Self {
        let mut sites = Self {
            definition: None,
            reads: BTreeSet::new(),
            operands: BTreeSet::new(),
        };
        let Some(variable) = ssa.variable(value) else {
            return sites;
        };
        let site = variable.def_site();
        let block = site.block();
        sites.definition = ssa.block(block).and_then(|this| match site.index() {
            None => this
                .find_phi_defining(value)
                .is_some()
                .then_some((block, None)),
            Some(at) => this
                .instructions()
                .get(at)
                .is_some_and(|instr| instr.op().defs().any(|dest| dest == value))
                .then_some((block, Some(at))),
        });
        for used in variable.uses() {
            let Some(this) = ssa.block(used.block()) else {
                continue;
            };
            if used.is_phi_operand() {
                let Some(phi) = this.phi_nodes().get(used.index()) else {
                    continue;
                };
                for (index, operand) in phi.operands().iter().enumerate() {
                    if operand.value() == value {
                        sites.operands.insert((
                            used.block(),
                            used.index(),
                            index,
                            operand.predecessor(),
                            operand.is_exceptional(),
                        ));
                    }
                }
            } else if this
                .instructions()
                .get(used.index())
                .is_some_and(|instr| instr.op().uses_var(value))
            {
                sites.reads.insert((used.block(), used.index()));
            }
        }
        sites
    }

    /// Whether `block` reads the value, an instruction there or a throw out
    /// of it, which is what stops a definition it states from killing the
    /// variable above it: the read happens before the definition it states
    /// for its end.
    fn read_in(&self, block: usize) -> bool {
        self.reads
            .range((block, 0)..=(block, usize::MAX))
            .next()
            .is_some()
            || self
                .operands
                .iter()
                .any(|&(_, _, _, predecessor, exceptional)| exceptional && predecessor == block)
    }
}

/// What reaches each point of the function, for one variable: its
/// definitions are the value's own, those the caller stated for the end of
/// a block, and the phis placed; what reaches a block from above is what
/// reaches the end of its immediate dominator.
struct Reaching<'p> {
    /// The value reconstructed.
    value: SsaVarId,
    /// Dominance from the entry: what is reachable, and the tree climbed.
    dominators: &'p DominatorTree,
    /// The value's own definition ([`Sites::definition`]).
    own: Option<(usize, Option<usize>)>,
    /// The definitions the caller stated, by block.
    stated: &'p BTreeMap<usize, SsaVarId>,
    /// The blocks receiving a new phi.
    placed: &'p BTreeSet<usize>,
    /// What reaches the end of each block asked about.
    at_end: BTreeMap<usize, Option<Def>>,
}

impl Reaching<'_> {
    /// Whether `block` is reachable from the entry.
    fn reachable(&self, block: usize) -> bool {
        self.dominators.is_reachable(NodeId::new(block))
    }

    /// What `block` itself defines the variable as at its end, where it does.
    fn defined_at_end(&self, block: usize) -> Option<Def> {
        if let Some(stated) = self.stated.get(&block) {
            return Some(Def::Value(*stated));
        }
        if self.own.is_some_and(|(own, _)| own == block) {
            return Some(Def::Value(self.value));
        }
        self.placed.contains(&block).then_some(Def::NewPhi(block))
    }

    /// What reaches the end of `block`: climbs the dominator tree to the
    /// nearest block that defines the variable or one already answered, on a
    /// stack of its own, and keeps the answer of every block climbed.
    fn end(&mut self, block: usize) -> Option<Def> {
        let mut climbed = Vec::new();
        let mut at = block;
        let found = loop {
            if let Some(known) = self.at_end.get(&at) {
                break *known;
            }
            climbed.push(at);
            if let Some(defined) = self.defined_at_end(at) {
                break Some(defined);
            }
            match self.dominators.immediate_dominator(NodeId::new(at)) {
                Some(up) if up.index() != at => at = up.index(),
                _ => break None,
            }
        };
        for block in climbed {
            self.at_end.insert(block, found);
        }
        found
    }

    /// What reaches the top of `block`, ahead of every instruction there:
    /// the value's own phi, a phi placed here, or what reaches the end of
    /// its immediate dominator.
    fn entry(&mut self, block: usize) -> Option<Def> {
        if self.own == Some((block, None)) {
            return Some(Def::Value(self.value));
        }
        if self.placed.contains(&block) {
            return Some(Def::NewPhi(block));
        }
        let up = self.dominators.immediate_dominator(NodeId::new(block))?;
        if up.index() == block {
            return None;
        }
        self.end(up.index())
    }

    /// What the read of the instruction at `(block, at)` reads: what reaches
    /// the top of its block, unless the value's own instruction before it
    /// defined it.
    fn read(&mut self, block: usize, at: usize) -> Option<Def> {
        match self.own {
            Some((own, Some(defined))) if own == block && defined < at => {
                Some(Def::Value(self.value))
            }
            _ => self.entry(block),
        }
    }
}

/// Decides where the phis of the value `value`, whose variable `stated`
/// defines at the end of the blocks it names, go and what every read of it
/// resolves to: from the value's def site and use list, so a plan costs the
/// value's reads and the region it is live in, not the function.
fn plan_update<T: Target>(
    ssa: &SsaFunction<T>,
    cfg: &SsaCfg<'_, T>,
    dominators: &DominatorTree,
    frontiers: &DominanceFrontiers,
    value: SsaVarId,
    stated: &BTreeMap<usize, SsaVarId>,
) -> Result<Plan> {
    let block_count = ssa.blocks.len();
    let sites = Sites::of(ssa, value);
    let own_def = sites.definition.map(|(block, _)| block);
    let stated: BTreeMap<usize, SsaVarId> = stated
        .iter()
        .filter(|(block, _)| **block < block_count)
        .map(|(block, value)| (*block, *value))
        .collect();
    let mut def_blocks: BTreeSet<usize> = stated.keys().copied().collect();
    if let Some(block) = own_def {
        def_blocks.insert(block);
    }

    // A block that states a definition kills the variable for everything above
    // it, exactly as the value's own definition does - the definition holds
    // from the end of the block, so nothing before it needs the variable to
    // arrive. Without this a stated definition inside a loop header asks for a
    // phi *at* that header, whose operand on the entry edge is a value the
    // variable does not have there.
    //
    // A block that also *reads* the value is not a kill: the read happens
    // before the definition it states.
    let mut kills: BTreeSet<usize> = own_def.into_iter().collect();
    kills.extend(
        stated
            .keys()
            .copied()
            .filter(|block| !sites.read_in(*block)),
    );
    let live = live_blocks(&sites, cfg, &kills, block_count);
    let placed = phi_placement(&def_blocks, frontiers, &live);

    let mut reaching = Reaching {
        value,
        dominators,
        own: sites.definition,
        stated: &stated,
        placed: &placed,
        at_end: BTreeMap::new(),
    };
    let mut reads = Vec::new();
    for &(block, at) in &sites.reads {
        if !reaching.reachable(block) {
            continue;
        }
        if let Some(def) = reaching.read(block, at)
            && def != Def::Value(value)
        {
            reads.push((block, at, def));
        }
    }
    // An existing phi that reads the value on an edge now reads whatever
    // reaches the end of that edge's block instead. By operand index, not by
    // predecessor: one predecessor can supply a normal operand and several
    // exceptional ones, and each states a different thing about the same edge.
    let mut operands = Vec::new();
    for &(block, phi, index, predecessor, exceptional) in &sites.operands {
        if !reaching.reachable(predecessor) {
            continue;
        }
        // A throw is seen where it happened. One naming `value` in a block
        // that does not define it came while the block still held what it
        // was entered with - before any definition stated for the block's
        // end, which is what a transfer out of it carries instead.
        let edge = if exceptional {
            if own_def == Some(predecessor) {
                continue;
            }
            reaching.entry(predecessor)
        } else {
            reaching.end(predecessor)
        };
        if let Some(edge) = edge
            && edge != Def::Value(value)
        {
            operands.push((block, phi, index, edge));
        }
    }

    // Every new phi must have a value on every edge into its block. One that
    // does not is a path the variable never reached, and inventing an operand
    // there answers a read with a value that never arrived. One entry per
    // operand the phi needs, not per predecessor: an operand for a throw
    // states what a handler may see, which is a different claim from an
    // operand for a transfer a terminator names, and one predecessor can owe
    // both.
    let mut phis = Vec::with_capacity(placed.len());
    for &block in &placed {
        let mut edges = Vec::new();
        for &predecessor in cfg.block_predecessors(block) {
            if !reaching.reachable(predecessor) {
                continue;
            }
            let Some(carried) = reaching.end(predecessor) else {
                return Err(Error::new(format!(
                    "cannot reconstruct {value:?}: block B{block} is entered from \
                     B{predecessor}, which the value does not reach"
                )));
            };
            // A throw leaves its block from wherever it happened, so what
            // reaches the handler is every value the block held, not the one
            // it ends with. When the block defines the variable the two differ
            // and the operand set cannot be stated here, so the reconstruction
            // is refused rather than understated. When it does not define it,
            // the block held one value throughout and the end value is exactly
            // that one.
            let exceptional = cfg.is_exception_edge(predecessor, block);
            if exceptional && def_blocks.contains(&predecessor) {
                return Err(Error::new(format!(
                    "cannot reconstruct {value:?}: a throw in B{predecessor} reaches B{block} \
                     from part-way through a block that redefines the variable"
                )));
            }
            if cfg.terminator_successors(predecessor).contains(&block) {
                edges.push((predecessor, PhiEdge::Normal, carried));
            }
            if exceptional {
                edges.push((predecessor, PhiEdge::Exceptional, carried));
            }
        }
        edges.dedup();
        phis.push((block, edges));
    }

    Ok(Plan {
        value,
        phis,
        reads,
        operands,
    })
}

/// The blocks the variable is live *into*, so a phi is placed only where one is
/// read.
///
/// Backward from every block that reads the value - a phi operand counts at the
/// predecessor whose edge supplies it - and stopping at a block that defines
/// the variable, because nothing above such a block needs it to arrive.
fn live_blocks<T: Target>(
    sites: &Sites,
    cfg: &SsaCfg<'_, T>,
    kills: &BTreeSet<usize>,
    block_count: usize,
) -> BTreeSet<usize> {
    let mut live = BTreeSet::new();
    let mut pending: Vec<usize> = sites.reads.iter().map(|&(block, _)| block).collect();
    pending.extend(
        sites
            .operands
            .iter()
            .map(|&(_, _, _, predecessor, _)| predecessor),
    );
    while let Some(block_idx) = pending.pop() {
        if block_idx >= block_count || kills.contains(&block_idx) || !live.insert(block_idx) {
            continue;
        }
        pending.extend(cfg.block_predecessors(block_idx).iter().copied());
    }
    live
}

/// The blocks that receive a phi: the iterated dominance frontier of the
/// definitions, kept where the variable is live. Sets of the blocks the
/// variable reaches, not of every block: a reconstruction of many values
/// pays for each value's region, not for the function each time.
fn phi_placement(
    def_blocks: &BTreeSet<usize>,
    frontiers: &DominanceFrontiers,
    live: &BTreeSet<usize>,
) -> BTreeSet<usize> {
    let mut placed = BTreeSet::new();
    let mut pending: Vec<usize> = def_blocks.iter().copied().collect();
    let mut seen: BTreeSet<usize> = def_blocks.clone();
    while let Some(block_idx) = pending.pop() {
        for &target in frontiers.of(block_idx) {
            if !live.contains(&target) || !placed.insert(target) {
                continue;
            }
            if seen.insert(target) {
                pending.push(target);
            }
        }
    }
    placed
}

/// Creates the planned phis, fills every operand, and rewrites the reads.
fn apply_plan<T: Target>(ssa: &mut SsaFunction<T>, plan: Plan) -> Result<Reconstruction> {
    let Plan {
        value,
        phis,
        reads,
        operands,
    } = plan;
    if phis.is_empty() && reads.is_empty() && operands.is_empty() {
        return Ok(Reconstruction::default());
    }

    let (origin, var_type) = ssa
        .variable(value)
        .map(|var| (var.origin(), var.var_type().clone()))
        .ok_or_else(|| Error::new(format!("cannot reconstruct missing value {value:?}")))?;

    // Mint the results first, then resolve the placeholders the plan recorded:
    // a phi's own operands can name another phi, so no order of creation makes
    // every id known in advance.
    let mut results: BTreeMap<usize, SsaVarId> = BTreeMap::new();
    for (block_idx, _) in &phis {
        // Each result stands for `value` on a path that no longer reaches its
        // definition, so it starts from what the host knew about `value`; the
        // join over the operands runs once they are filled in, at the repair
        // boundary this edit ends at.
        let result = ssa.create_variable_derived(
            value,
            origin,
            0,
            DefSite::phi(*block_idx),
            var_type.clone(),
            Derivation::Reconstruction,
        );
        results.insert(*block_idx, result);
    }
    let resolve = |def: Def| -> Option<SsaVarId> {
        match def {
            Def::Value(var) => Some(var),
            Def::NewPhi(block) => results.get(&block).copied(),
        }
    };

    let placed = phis.len();
    for (block_idx, edges) in phis {
        let Some(result) = results.get(&block_idx).copied() else {
            continue;
        };
        let mut phi = PhiNode::new(result, origin);
        for (predecessor, edge, carried) in edges {
            let carried = resolve(carried).ok_or_else(|| {
                Error::new(format!(
                    "cannot reconstruct {value:?}: B{block_idx} is entered from \
                         B{predecessor}, which the value does not reach"
                ))
            })?;
            // Planning refused every throwing predecessor that redefines the
            // variable, so the one value reaching the end of this one is the
            // one it held throughout, and a single operand states it exactly.
            match edge {
                PhiEdge::Exceptional => {
                    phi.add_exceptional_operand(predecessor, carried);
                }
                PhiEdge::Normal => phi.add_operand(PhiOperand::new(carried, predecessor)),
            }
        }
        if let Some(block) = ssa.block_mut(block_idx) {
            block.add_phi(phi);
        }
    }

    let mut rewritten = 0usize;
    for (block_idx, instr_idx, replacement) in reads {
        let Some(replacement) = resolve(replacement) else {
            continue;
        };
        if let Some(block) = ssa.block_mut(block_idx)
            && let Some(instr) = block.instructions_mut().get_mut(instr_idx)
        {
            instr.op_mut().replace_uses(value, replacement);
            rewritten = rewritten.saturating_add(1);
        }
    }
    for (block_idx, phi_idx, operand_idx, replacement) in operands {
        let Some(replacement) = resolve(replacement) else {
            continue;
        };
        if let Some(block) = ssa.block_mut(block_idx)
            && let Some(phi) = block.phi_nodes_mut().get_mut(phi_idx)
            && let Some(operand) = phi.operands_mut().get_mut(operand_idx)
        {
            // In place, so the operand stays the kind of edge it was.
            operand.set_value(replacement);
            rewritten = rewritten.saturating_add(1);
        }
    }

    Ok(Reconstruction {
        phis: placed,
        rewritten,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            block::SsaBlock,
            exception::{BlockRange, SsaExceptionHandler},
            function::SsaEditOptions,
            instruction::SsaInstruction,
            ops::SsaOp,
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::VariableOrigin,
        },
        testing::{MockTarget, MockType},
    };

    /// An instruction with no recorded source position.
    fn instr(op: SsaOp<MockTarget>) -> SsaInstruction<MockTarget> {
        SsaInstruction::synthetic(op)
    }

    /// `b0 -> b1 -> b2`, with `b1` defining the value `b2` returns.
    ///
    /// Adding an edge `b0 -> b2` is then exactly the shape an edge-adding edit
    /// leaves behind: `b2`'s read is no longer reached by `b1`'s definition on
    /// every path.
    fn straight_line() -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let early = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let late = ssa.create_variable(
            VariableOrigin::Local(1),
            0,
            DefSite::instruction(1, 0),
            MockType::I32,
        );

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: early,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::Const {
            dest: late,
            value: ConstValue::I32(2),
        }));
        b1.add_instruction(instr(SsaOp::Jump { target: 2 }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::returns(Some(late))));
        ssa.add_block(b2);
        ssa.recompute_uses();
        (ssa, early, late)
    }

    /// A read the new edge cut off is answered by a phi that merges what each
    /// path brings, and the read is rewritten to it.
    /// **A reconstruction that only rewrites reads is a change.** `b1` now
    /// states `early` for the variable, so `b2`'s read is answered by it with
    /// no join to place; the session that asked must still see the function
    /// change and repair it at its boundary.
    #[test]
    fn a_reconstruction_rewriting_only_reads_changes_the_function() {
        let (mut ssa, early, late) = straight_line();
        let mut reconstructed = Reconstruction::default();
        let report = ssa
            .edit(SsaEditOptions::new(), |editor| {
                reconstructed = editor.reconstruct_values(&[ValueUpdate {
                    value: late,
                    definitions: vec![(1, early)],
                }])?;
                Ok(())
            })
            .expect("the definition reaches the read");
        assert_eq!(
            reconstructed,
            Reconstruction {
                phis: 0,
                rewritten: 1
            }
        );
        assert!(report.changed, "the read was rewritten");
        assert!(matches!(
            ssa.block(2).and_then(|block| block.control_terminator()),
            Some(SsaOp::Return { value: Some(value), .. }) if *value == early
        ));
    }

    #[test]
    fn a_read_the_new_edge_reaches_gets_a_phi_for_both_paths() {
        let (mut ssa, early, late) = straight_line();
        // The edit: `b0` now branches to `b2` as well, carrying `early`.
        if let Some(block) = ssa.block_mut(0)
            && let Some(terminator) = block.instructions_mut().last_mut()
        {
            terminator.set_op(SsaOp::Branch {
                condition: early,
                true_target: 1,
                false_target: 2,
            });
        }

        let placed = ssa
            .reconstruct_values(&[ValueUpdate {
                value: late,
                definitions: vec![(0, early), (1, late)],
            }])
            .expect("the value is defined on both paths");
        assert_eq!(placed.phis, 1, "one join, one phi");

        let phis = ssa.block(2).map(|block| block.phi_nodes().to_vec());
        let phi = phis
            .as_ref()
            .and_then(|phis| phis.first())
            .expect("a phi at the join");
        let mut operands: Vec<(usize, SsaVarId)> = phi
            .operands()
            .iter()
            .map(|operand| (operand.predecessor(), operand.value()))
            .collect();
        operands.sort_unstable();
        assert_eq!(
            operands,
            vec![(0, early), (1, late)],
            "each path brings its own definition"
        );
        assert_eq!(
            ssa.block(2)
                .and_then(|block| block.instructions().first())
                .map(|instr| instr.op().clone()),
            Some(SsaOp::returns(Some(phi.result()))),
            "the read is answered by the phi, not by the definition it lost"
        );
    }

    /// **Two updates of one value are one.** The update of the new-edge
    /// case asked twice, its definitions split between the two, places the
    /// one phi at the join a single update places; two updates stating two
    /// different values for one block's end are refused.
    #[test]
    fn two_updates_of_one_value_are_one() {
        let (mut ssa, early, late) = straight_line();
        if let Some(block) = ssa.block_mut(0)
            && let Some(terminator) = block.instructions_mut().last_mut()
        {
            terminator.set_op(SsaOp::Branch {
                condition: early,
                true_target: 1,
                false_target: 2,
            });
        }
        let mut contradicted = ssa.clone();
        let placed = ssa
            .reconstruct_values(&[
                ValueUpdate {
                    value: late,
                    definitions: vec![(0, early)],
                },
                ValueUpdate {
                    value: late,
                    definitions: vec![(1, late)],
                },
            ])
            .expect("the value is defined on both paths");
        assert_eq!(placed.phis, 1, "one join, one phi");
        assert_eq!(
            ssa.block(2).map(|block| block.phi_nodes().len()),
            Some(1),
            "one phi at the join"
        );
        assert!(
            contradicted
                .reconstruct_values(&[
                    ValueUpdate {
                        value: late,
                        definitions: vec![(0, early)],
                    },
                    ValueUpdate {
                        value: late,
                        definitions: vec![(0, late)],
                    },
                ])
                .is_err(),
            "a block cannot end holding two values"
        );
    }

    /// **A read in a phi's own block reads the phi.** The dispatcher `b1`
    /// joins `v = phi(c from b0, w from b2)` and branches on `v`; `b2` loops
    /// back and `b3` returns `v`. With `c` stated for `v` at the end of `b0`,
    /// the branch in `b1` and the return in `b3` still read the phi, which
    /// defines `v` at `b1`'s top, ahead of every instruction there: answered
    /// by what reaches from `b0`, the dispatcher would always take `c`'s case.
    #[test]
    fn a_read_in_a_phis_own_block_reads_the_phi() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 3);
        let variable = |ssa: &mut SsaFunction<MockTarget>, local, site| {
            ssa.create_variable(VariableOrigin::Local(local), 0, site, MockType::I32)
        };
        let c = variable(&mut ssa, 0, DefSite::instruction(0, 0));
        let v = variable(&mut ssa, 1, DefSite::phi(1));
        let w = variable(&mut ssa, 2, DefSite::instruction(2, 0));
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: c,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);
        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(v, VariableOrigin::Local(1));
        phi.add_operand(PhiOperand::new(c, 0));
        phi.add_operand(PhiOperand::new(w, 2));
        b1.add_phi(phi);
        b1.add_instruction(instr(SsaOp::Branch {
            condition: v,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);
        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: w,
            value: ConstValue::I32(1),
        }));
        b2.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b2);
        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(Some(v))));
        ssa.add_block(b3);
        ssa.recompute_uses();

        ssa.reconstruct_values(&[ValueUpdate {
            value: v,
            definitions: vec![(0, c)],
        }])
        .expect("the update applies");
        assert!(
            matches!(
                ssa.block(1).and_then(|block| block.control_terminator()),
                Some(SsaOp::Branch { condition, .. }) if *condition == v
            ),
            "the dispatcher branches on the phi"
        );
        assert!(
            matches!(
                ssa.block(3).and_then(|block| block.control_terminator()),
                Some(SsaOp::Return { value: Some(value), .. }) if *value == v
            ),
            "the exit returns the phi"
        );
    }

    /// A read the new edge does not reach is left exactly as it was.
    #[test]
    fn a_read_the_edit_did_not_disturb_is_untouched() {
        let (mut ssa, early, late) = straight_line();
        let before = ssa
            .block(2)
            .map(|block| format!("{:?}", block.instructions()));

        // No edge added, so nothing is cut off: the definition still reaches.
        let placed = ssa
            .reconstruct_values(&[ValueUpdate {
                value: late,
                definitions: vec![(1, late)],
            }])
            .expect("nothing to do");

        assert_eq!(placed, Reconstruction::default(), "no join, no rewrite");
        assert_eq!(
            ssa.block(2)
                .map(|block| format!("{:?}", block.instructions())),
            before,
            "the read still names the definition that reaches it"
        );
        assert_eq!(
            ssa.block(0)
                .and_then(|block| block.instructions().first())
                .map(|instr| instr.op().dest()),
            Some(Some(early)),
            "and nothing else moved"
        );
    }

    /// A join the value does not reach on every edge is refused, not invented.
    #[test]
    fn a_join_the_value_does_not_reach_is_refused() {
        let (mut ssa, early, late) = straight_line();
        if let Some(block) = ssa.block_mut(0)
            && let Some(terminator) = block.instructions_mut().last_mut()
        {
            terminator.set_op(SsaOp::Branch {
                condition: early,
                true_target: 1,
                false_target: 2,
            });
        }

        // `b0` is named as carrying nothing, so the join has an edge with no
        // value: the reconstruction must say so rather than pick one.
        let refused = ssa.reconstruct_values(&[ValueUpdate {
            value: late,
            definitions: vec![(1, late)],
        }]);
        assert!(
            refused.is_err(),
            "an edge with no value is a refusal, not a guess"
        );
    }

    /// B0: `outer = 7`; B1 (try): branch; B2 (try): `inner = 9`, then back to
    /// B2 along an edge an edit just added; B3: return; B4 handler.
    ///
    /// The handler sees `outer` for a throw in B2 before `inner` is assigned.
    /// Along the new edge that throw comes on a later round, when the local
    /// already holds `inner`: what it sees is what B2 is entered with, a phi
    /// at B2 - not what B2 ends with, which the throw came before.
    #[test]
    fn a_throw_part_way_through_a_block_reads_what_the_block_was_entered_with() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 1);
        let condition = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let outer = ssa.create_variable(
            VariableOrigin::Local(0),
            1,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let inner = ssa.create_variable(
            VariableOrigin::Local(0),
            2,
            DefSite::instruction(2, 0),
            MockType::I32,
        );
        let seen = ssa.create_variable(VariableOrigin::Local(0), 3, DefSite::phi(4), MockType::I32);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: outer,
            value: ConstValue::I32(7),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);
        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::Branch {
            condition,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);
        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: inner,
            value: ConstValue::I32(9),
        }));
        b2.add_instruction(instr(SsaOp::Jump { target: 2 }));
        ssa.add_block(b2);
        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b3);
        let mut b4 = SsaBlock::new(4);
        let mut phi = PhiNode::new(seen, VariableOrigin::Local(0));
        phi.add_operand(PhiOperand::exceptional(outer, 1));
        phi.add_operand(PhiOperand::exceptional(outer, 2));
        phi.add_operand(PhiOperand::exceptional(inner, 2));
        b4.add_phi(phi);
        b4.add_instruction(instr(SsaOp::returns(Some(seen))));
        ssa.add_block(b4);
        ssa.set_exception_handlers(vec![SsaExceptionHandler {
            flags: 0,
            try_offset: 0,
            try_length: 0,
            handler_offset: 0,
            handler_length: 0,
            class_token_or_filter: 0,
            protected_range: BlockRange::new(1, 3),
            handler_range: BlockRange::new(4, 5),
            filter_range: None,
            selector: None,
        }]);
        ssa.recompute_uses();

        let placed = ssa.reconstruct_values(&[ValueUpdate {
            value: outer,
            definitions: vec![(2, inner)],
        }]);
        assert_eq!(
            placed.ok().map(|placed| placed.phis),
            Some(1),
            "one phi, at B2's entry:\n{ssa:?}"
        );

        let entered = ssa
            .block(2)
            .and_then(|block| block.phi_nodes().first())
            .expect("B2 merges what it is entered with");
        assert_eq!(entered.operand_from(1).map(PhiOperand::value), Some(outer));
        assert_eq!(entered.operand_from(2).map(PhiOperand::value), Some(inner));

        let handler = ssa
            .block(4)
            .and_then(|block| block.phi_nodes().first())
            .expect("the handler keeps its phi");
        let from_b2: Vec<SsaVarId> = handler
            .exceptional_operands()
            .filter(|operand| operand.predecessor() == 2)
            .map(PhiOperand::value)
            .collect();
        assert_eq!(
            from_b2,
            vec![entered.result(), inner],
            "a throw before the assignment sees the entry merge, one after it the assignment"
        );
    }
}

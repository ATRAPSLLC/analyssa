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
//! dominance frontier of those blocks and at each handler a block defining
//! the variable throws to, pruned to where the variable is live, and every
//! read of `value` is rewritten to the definition that now reaches it. A read
//! the edit did not disturb resolves to `value` itself and is left alone.
//! Placement and the walk are the construction every SSA construction shares
//! (`ir::function::reaching`), each value walked as a key of its own.
//!
//! # What it refuses
//!
//! A phi needs a value on every incoming edge, and on every throw into its
//! block. When a predecessor has none - the variable is not defined on any
//! path reaching it - the reconstruction is abandoned rather than invented,
//! because the alternative is a read answered by a value that never reached
//! it. The caller's edit session then rolls back.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    Error, Result,
    analysis::liveness::GroupAccesses,
    facts::Derivation,
    interrupt::Probe,
    ir::{
        function::{
            SsaFunction,
            reaching::{Asked, Graph, Scope, Visitor},
        },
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
        let placed = plan_updates(self, merged)?;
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
        sites.definition = if let Some(recorded) = ssa.recorded_definition(value) {
            Some((recorded.block_index(), Some(recorded.instruction_index())))
        } else {
            let site = variable.def_site();
            let block = site.block();
            site.index()
                .is_none()
                .then(|| {
                    ssa.block(block)
                        .and_then(|this| this.find_phi_defining(value).map(|_| (block, None)))
                })
                .flatten()
        };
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
}

/// One value being reconstructed: the key it is walked as.
struct Update {
    /// The value.
    value: SsaVarId,
    /// Where it is defined and read.
    sites: Sites,
}

/// What one block does to the values being reconstructed, at an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    /// The instruction reads the value.
    Read,
    /// The instruction defines the value.
    Define(SsaVarId),
}

/// The walk's side of a reconstruction ([`plan_updates`]): each value's own
/// definition and reads, and the definitions stated for the ends of blocks.
#[derive(Default)]
struct Updates {
    /// Per block, the values a phi there defines, by key.
    held: BTreeMap<usize, Vec<(u32, SsaVarId)>>,
    /// Per block, each value's reads and its own definition, by instruction.
    events: BTreeMap<usize, Vec<(usize, Event, u32)>>,
    /// Per block, the values stated for its end, by key.
    stated: BTreeMap<usize, Vec<(u32, SsaVarId)>>,
    /// The definition reaching each read, as `(key, block, instruction)`.
    reads: Vec<(u32, usize, usize, Def)>,
}

impl Visitor for Updates {
    type Value = Def;

    fn phi(&mut self, block: usize, _key: u32) -> Def {
        Def::NewPhi(block)
    }

    fn enter(&mut self, block: usize, scope: &mut Scope<Def>) {
        for &(key, value) in self.held.get(&block).into_iter().flatten() {
            scope.hold(key, Def::Value(value));
        }
    }

    fn block(&mut self, block: usize, scope: &mut Scope<Def>) {
        for &(at, event, key) in self.events.get(&block).into_iter().flatten() {
            match event {
                Event::Read => {
                    if let Some(def) = scope.reaching(key) {
                        self.reads.push((key, block, at, def));
                    }
                }
                Event::Define(value) => scope.define(key, Def::Value(value)),
            }
        }
        // A definition stated for the block's end is a value the block holds
        // by then: the value may be defined part-way through the block, so a
        // throw out of it may see it as well as what came before.
        for &(key, value) in self.stated.get(&block).into_iter().flatten() {
            scope.define(key, Def::Value(value));
        }
    }
}

/// Decides, for every value at once, where its phis go and what each of its
/// reads and the phi operands naming it resolve to: one walk of the function,
/// each value a key of its own, read from its def site and use list.
///
/// A value's variable is defined by the value's own definition and by the
/// values stated for the ends of blocks. A block stating a definition kills
/// the variable above it, the definition holding from its end, unless the
/// block also reads the value first: without the kill a stated definition
/// inside a loop header asked for a phi *at* that header, whose operand on the
/// entry edge is a value the variable does not have there.
fn plan_updates<T: Target>(
    ssa: &SsaFunction<T>,
    merged: BTreeMap<SsaVarId, BTreeMap<usize, SsaVarId>>,
) -> Result<Vec<Plan>> {
    let block_count = ssa.blocks.len();
    let graph = Graph::of(ssa);
    let mut updates: Vec<Update> = Vec::new();
    let mut visitor = Updates::default();
    let mut defs: BTreeMap<u32, BTreeSet<usize>> = BTreeMap::new();
    let mut accesses: BTreeMap<u32, GroupAccesses> = BTreeMap::new();
    let mut asked = Asked::default();
    for (key, (value, stated)) in (0u32..).zip(merged) {
        let sites = Sites::of(ssa, value);
        let own = sites.definition.map(|(block, _)| block);
        let mut access = GroupAccesses::default();
        for (&block, &stated) in stated.range(..block_count) {
            access.written.insert(block);
            visitor.stated.entry(block).or_default().push((key, stated));
        }
        match sites.definition {
            Some((block, None)) => {
                access.written.insert(block);
                visitor.held.entry(block).or_default().push((key, value));
            }
            Some((block, Some(at))) => {
                access.written.insert(block);
                visitor
                    .events
                    .entry(block)
                    .or_default()
                    .push((at, Event::Define(value), key));
            }
            None => {}
        }
        for &(block, at) in &sites.reads {
            if own != Some(block) {
                access.exposed.insert(block);
            }
            visitor
                .events
                .entry(block)
                .or_default()
                .push((at, Event::Read, key));
        }
        // A phi operand reads what its edge carries: a transfer what its
        // block exits holding, a throw what its block was entered with.
        for &(_, _, _, predecessor, exceptional) in &sites.operands {
            if !exceptional {
                access.live_out.insert(predecessor);
                asked.exits.insert((predecessor, key));
            } else if own != Some(predecessor) {
                access.exposed.insert(predecessor);
                asked.entries.insert((predecessor, key));
            }
        }
        defs.insert(key, access.written.clone());
        accesses.insert(key, access);
        updates.push(Update { value, sites });
    }
    for events in visitor.events.values_mut() {
        events.sort_unstable();
    }

    let live_in = graph.liveness(accesses, |_| true);
    // Nothing interrupts a construction with no probe.
    let placements = graph
        .place(&defs, Some(&live_in), Probe::none())
        .unwrap_or_default();
    let walked = graph.walk(&placements, &asked, &mut visitor);

    let mut plans: Vec<Plan> = updates
        .iter()
        .map(|update| Plan {
            value: update.value,
            phis: Vec::new(),
            reads: Vec::new(),
            operands: Vec::new(),
        })
        .collect();
    // Every new phi must have a value on every edge into its block. One that
    // does not is a path the variable never reached, and inventing an operand
    // there answers a read with a value that never arrived. A throw is the
    // one exception: one before the variable's first definition in its block
    // brings nothing, so long as the block brings some value.
    for (&(block, key), operands) in placements.iter().zip(walked.phis) {
        let Some(plan) = usize::try_from(key)
            .ok()
            .and_then(|index| plans.get_mut(index))
        else {
            continue;
        };
        let value = plan.value;
        let mut edges: PlacedOperands = Vec::with_capacity(operands.len());
        let mut silent: BTreeSet<usize> = BTreeSet::new();
        for (predecessor, edge, carried) in operands {
            match (edge, carried) {
                (_, Some(carried)) => {
                    silent.remove(&predecessor);
                    edges.push((predecessor, edge, carried));
                }
                (PhiEdge::Exceptional, None) => {
                    silent.insert(predecessor);
                }
                (PhiEdge::Normal, None) => {
                    return Err(unreached(value, block, predecessor));
                }
            }
        }
        if let Some(predecessor) = silent.first() {
            return Err(unreached(value, block, *predecessor));
        }
        edges.dedup();
        plan.phis.push((block, edges));
    }
    for (key, block, at, def) in visitor.reads {
        if let Some(plan) = usize::try_from(key)
            .ok()
            .and_then(|index| plans.get_mut(index))
            && def != Def::Value(plan.value)
        {
            plan.reads.push((block, at, def));
        }
    }
    // An existing phi that reads the value on an edge now reads whatever the
    // edge carries. By operand index, not by predecessor: one predecessor can
    // supply a normal operand and several exceptional ones, and each states a
    // different thing about the same edge. A throw out of the block defining
    // the value names it as the block held it, and stays.
    for ((key, update), plan) in (0u32..).zip(&updates).zip(&mut plans) {
        let own = update.sites.definition.map(|(block, _)| block);
        for &(block, phi, index, predecessor, exceptional) in &update.sites.operands {
            let carried = if !exceptional {
                walked.exits.get(&(predecessor, key))
            } else if own != Some(predecessor) {
                walked.entries.get(&(predecessor, key))
            } else {
                None
            };
            if let Some(&carried) = carried
                && carried != Def::Value(update.value)
            {
                plan.operands.push((block, phi, index, carried));
            }
        }
    }
    Ok(plans)
}

/// The refusal of a phi whose block is entered from a predecessor the value
/// does not reach.
fn unreached(value: SsaVarId, block: usize, predecessor: usize) -> Error {
    Error::new(format!(
        "cannot reconstruct {value:?}: block B{block} is entered from \
         B{predecessor}, which the value does not reach"
    ))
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
            // A throw states one operand for each value its block may hold
            // when it throws.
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
            guards_itself: false,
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

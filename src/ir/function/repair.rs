//! Lightweight SSA repair for passes that do NOT modify the CFG structure.
//!
//! After instruction-only passes (constant propagation, copy propagation, DCE,
//! algebraic simplification), the SSA form needs minor cleanup but NOT full
//! reconstruction. The CFG topology, dominator tree, and phi placement are all
//! still valid - only instruction-level artifacts need attention.
//!
//! [`repair_ssa`](crate::ir::function::SsaFunction::repair_ssa) is the boundary repair for
//! edit sessions classified as `SsaEditScope::InstructionsOnly`.
//!
//! # What it does
//!
//! 1. **Nop stripping** - Removes `Nop` instructions, reindexes variable `DefSite`s
//! 2. **Trivial phi elimination** - Removes phis where all operands resolve to one value
//! 3. **Dead phi elimination** - Removes phis whose result has no consumers
//! 4. **Variable compaction** - Removes orphaned variables and reindexes IDs
//!
//! # What it does NOT do (saving significant overhead)
//!
//! - Recompute dominators or dominance frontiers
//! - Recompute liveness
//! - Re-place phi nodes
//! - Full variable renaming
//! - Orphan origin assignment
//!
//! # When to use vs. `reconstruct_values`
//!
//! | Pass type | Use |
//! |-----------|-----|
//! | Instruction-only (replace opcodes, substitute uses) | `repair_ssa` |
//! | CFG-modifying (add/remove blocks, change branches) | `reconstruct_values` for the disturbed values |

use std::{collections::BTreeMap, sync::Arc};

use log::debug;

use crate::{
    Error, Result,
    analysis::cfg::SsaCfg,
    facts::Derivation,
    graph::{NodeId, algorithms::DominatorTree},
    ir::{
        function::{
            SsaFunction, TrivialPhiOptions,
            blocklist::InstructionDefSites,
            transforms::{Cleanup, VariableCensus},
        },
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    target::Target,
};

impl<T: Target> SsaFunction<T> {
    /// Lightweight SSA repair for passes that don't modify CFG structure.
    ///
    /// The boundary repair for edits classified as `InstructionsOnly`. It
    /// assumes the CFG topology is unchanged and only cleans up
    /// instruction-level artifacts.
    ///
    /// # What this does
    ///
    /// 1. Strips Nop instructions and reindexes variable DefSites
    /// 2. Eliminates trivial phi nodes (all operands resolve to one value)
    /// 3. Eliminates dead phi nodes (result never used)
    /// 4. Compacts orphaned variables and reindexes IDs
    ///
    /// # When to use
    ///
    /// Use this when the pass only:
    /// - Replaces instruction opcodes/operands
    /// - Converts instructions to Nops (for DCE)
    /// - Substitutes variable uses (copy propagation, GVN)
    ///
    /// Do NOT use this if the pass:
    /// - Adds, removes, or reorders blocks
    /// - Changes branch targets (changes predecessor lists)
    /// - Converts branches to jumps (changes CFG edges)
    pub fn repair_ssa(&mut self) {
        if self.blocks.is_empty() {
            return;
        }

        self.strip_nops();
        // One walk both restores the definition sites and says which variables
        // are defined and read; it stays true until a phi is rewritten.
        let mut census = VariableCensus::refresh(self);
        let (_, trivial_changed) =
            self.eliminate_trivial_phis(&TrivialPhiOptions { reachable: None });
        let dead_changed = self.eliminate_dead_phis();
        if trivial_changed || dead_changed {
            census = VariableCensus::of(self);
        }
        census.compact(self);
        // An instruction-scope edit can leave a use naming a definition that
        // sits later in the same block. The rebuild path repairs exactly this
        // (Phases 17b/18b); without it here, `repair_ssa` returns IR the
        // transactional guard rejects as `IntraBlockCycle` and the pass is
        // rolled back with its work discarded.
        //
        // A use no dominating value can stand for is left as it is: the
        // verifier reports it as a use above its definition, which is the
        // honest outcome. Substituting a value minted at entry would verify
        // while reading something no caller supplies.
        if let Err(error) = self.repair_same_block_future_uses() {
            debug!("repair_ssa left a use unrepaired: {error}");
        }
        // Every phase above rewrites instructions or variables, and none of them
        // maintains the use index. Restoring it here is what lets a caller treat
        // `repair_ssa` as leaving a function it can analyse: the sparse analyses
        // revisit a value's consumers only through this index, so a stale entry
        // is a consumer that never re-runs and a fact that stays narrower than
        // the truth. Callers reach this directly (the scheduler does), not only
        // through an edit session, so the obligation cannot live with the caller.
        self.recompute_uses();
        // An instruction inserted by the pass that just ran arrived without an
        // identity: only the function's allocator issues those, and the raw
        // construction surface has no allocator in hand. Stamping here is what
        // makes "an instruction in a repaired function has an identity" hold
        // for every path into repair, the scheduler's included.
        self.assign_instr_ids();
        // A phi's result is the join of its operands', and an edit that changed
        // which values reach a phi changed that join - its type included, for a
        // phi the edit minted untyped.
        self.settle_phi_types();
        self.refresh_phi_facts();
        // An edit that removed the last address-taking operation makes a slot
        // an ordinary value again, and one that added one makes it memory.
        self.refresh_address_taken();
    }

    /// Rewrites instruction operands that reference a definition appearing later
    /// in the same block, restoring intra-block topological order.
    ///
    /// Reindexing and compaction can leave an instruction using a variable whose
    /// only definition sits below it in the same block - an intra-block
    /// use-before-def the verifier rejects. Each such use is redirected to the
    /// nearest prior definition of the same rename group
    /// in the block; if none precedes it, to a value of the group defined at a
    /// block boundary whose definition dominates the use, one per group.
    ///
    /// A variable in no rename group has no other version to read, so a use of
    /// it is left as it is and reported: substituting a value minted at entry
    /// would produce a function that verifies while reading a value no caller
    /// supplies.
    ///
    /// Definition sites come from a single instruction-definition scan, and
    /// the sweep reads each instruction's operands in place, so it allocates
    /// nothing per instruction.
    ///
    /// # Errors
    ///
    /// Returns an error naming the uses it could not repair; every other use is
    /// repaired regardless.
    pub fn repair_same_block_future_uses(&mut self) -> Result<()> {
        let mut future_uses: Vec<(usize, usize, SsaVarId)> = Vec::new();
        let mut repairs: Vec<(usize, usize, SsaVarId, SsaVarId)> = Vec::new();
        let mut unrepaired: Vec<(usize, usize, SsaVarId)> = Vec::new();
        let def_sites = InstructionDefSites::of(self.blocks(), self.var_id_bound());
        let mut stand_ins = StandIns::default();

        for block_idx in 0..self.block_count() {
            let Some(block) = self.block(block_idx) else {
                continue;
            };

            for (instr_idx, instr) in block.instructions().iter().enumerate() {
                instr.op().for_each_use(|used| {
                    let Some((def_block, def_instr)) = def_sites.get(used) else {
                        return;
                    };
                    if def_block != block_idx || def_instr < instr_idx {
                        return;
                    }
                    // A variable one instruction reads twice is repaired once.
                    let already = future_uses
                        .iter()
                        .rev()
                        .take_while(|&&(block, instr, _)| block == block_idx && instr == instr_idx)
                        .any(|&(_, _, var)| var == used);
                    if !already {
                        future_uses.push((block_idx, instr_idx, used));
                    }
                });
            }
        }

        for (block_idx, instr_idx, used) in future_uses {
            let replacement = self
                .nearest_prior_def_in_group(block_idx, instr_idx, used)
                .or_else(|| stand_ins.for_use(self, used, block_idx, &def_sites));
            match replacement {
                Some(replacement) if replacement != used => {
                    repairs.push((block_idx, instr_idx, used, replacement));
                }
                Some(_) => {}
                None => unrepaired.push((block_idx, instr_idx, used)),
            }
        }

        for (block_idx, instr_idx, old_var, new_var) in repairs {
            if let Some(block) = self.block_mut(block_idx)
                && let Some(instr) = block.instructions_mut().get_mut(instr_idx)
            {
                instr.op_mut().replace_uses(old_var, new_var);
            }
        }

        if unrepaired.is_empty() {
            return Ok(());
        }
        let sites = unrepaired
            .iter()
            .map(|(block, instr, var)| format!("{var} at B{block}:{instr}"))
            .collect::<Vec<_>>()
            .join(", ");
        Err(Error::new(format!(
            "no dominating value can stand for a use above its definition: {sites}"
        )))
    }

    /// Finds the closest definition of `var`'s rename group that precedes a
    /// given instruction within the same block.
    ///
    /// Used by [`Self::repair_same_block_future_uses`] to redirect a use that
    /// names a later definition to a value that actually dominates it. The scan
    /// walks instructions above `instr_idx` in reverse and, within each, checks
    /// definitions in reverse so the textually nearest reaching definition of
    /// the group wins. Returns `None` for an ungrouped variable or when no
    /// prior definition of the group exists in the block.
    ///
    /// # Arguments
    ///
    /// * `block_idx` - Block containing the use being repaired.
    /// * `instr_idx` - Position of the using instruction; only definitions
    ///   strictly before it are considered.
    /// * `var` - The used variable whose rename group is matched.
    ///
    /// # Returns
    ///
    /// The nearest prior same-group definition, or `None` if there is none.
    fn nearest_prior_def_in_group(
        &self,
        block_idx: usize,
        instr_idx: usize,
        var: SsaVarId,
    ) -> Option<SsaVarId> {
        let group = self.rename_group(var);
        if group == u32::MAX {
            return None;
        }
        let block = self.block(block_idx)?;
        for instr in block.instructions().iter().take(instr_idx).rev() {
            let defs = instr.defs().collect::<Vec<_>>();
            for candidate in defs.into_iter().rev() {
                if self.rename_group(candidate) == group {
                    return Some(candidate);
                }
            }
        }
        None
    }
}

/// The values that stand in for a use no earlier definition in its block
/// answers ([`SsaFunction::repair_same_block_future_uses`]): one per rename
/// group, defined at a block boundary - the entry, or a phi - where its
/// definition dominates the use.
#[derive(Default)]
struct StandIns {
    /// The stand-in chosen for each group, kept so one group yields one.
    chosen: BTreeMap<u32, SsaVarId>,
    /// Each group's members no instruction defines, with their blocks,
    /// indexed on first need: a scan of every variable once, where each
    /// group asked scanned them all.
    boundary_members: Option<BTreeMap<u32, Vec<(SsaVarId, usize)>>>,
    /// The function's dominator tree, built on first need.
    dominators: Option<Arc<DominatorTree>>,
}

impl StandIns {
    /// Returns a value of `var`'s rename group that no instruction defines and
    /// whose definition dominates `use_block`, minting an entry live-in if the
    /// group has none.
    ///
    /// The fallback when [`SsaFunction::nearest_prior_def_in_group`] finds
    /// nothing: the used value has no definition that dominates it, so a group
    /// member defined at a block boundary - the function entry, or a phi -
    /// stands in. Preference order is: the stand-in already chosen for this
    /// group, where it dominates this use, then an existing member with no
    /// instruction def site whose block dominates `use_block`, and only
    /// otherwise a new variable (`VariableOrigin::EntryLiveIn`,
    /// `DefSite::entry()`), the slot's value on entry.
    ///
    /// A phi result elsewhere in the function also has no instruction def site,
    /// but it holds its value only below its block: adopting one that does not
    /// dominate the use would read a value from a block that has not run.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function being repaired.
    /// * `var` - The undefined use whose group (and type) drives the replacement.
    /// * `use_block` - The block of the use being repaired.
    /// * `def_sites` - Instruction definition sites, used to confirm a candidate
    ///   is not itself defined at some instruction.
    ///
    /// # Returns
    ///
    /// The replacement variable, or `None` if `var` is in no rename group or is
    /// not a known variable.
    fn for_use<T: Target>(
        &mut self,
        ssa: &mut SsaFunction<T>,
        var: SsaVarId,
        use_block: usize,
        def_sites: &InstructionDefSites,
    ) -> Option<SsaVarId> {
        let group = ssa.rename_group(var);
        if group == u32::MAX {
            return None;
        }
        if let Some(replacement) = self.chosen.get(&group).copied()
            && let Some(site) = ssa.variable(replacement).map(|v| v.def_site())
            && self.dominates(ssa, site.block(), use_block)
        {
            return Some(replacement);
        }

        let members = self.boundary_members.get_or_insert_with(|| {
            let mut members: BTreeMap<u32, Vec<(SsaVarId, usize)>> = BTreeMap::new();
            for candidate in ssa.variables() {
                let candidate_group = ssa.rename_group(candidate.id());
                if candidate_group != u32::MAX
                    && candidate.def_site().index().is_none()
                    && def_sites.get(candidate.id()).is_none()
                {
                    members
                        .entry(candidate_group)
                        .or_default()
                        .push((candidate.id(), candidate.def_site().block()));
                }
            }
            members
        });
        let candidates = members.get(&group).cloned().unwrap_or_default();
        for (candidate, def_block) in candidates {
            if self.dominates(ssa, def_block, use_block) {
                self.chosen.insert(group, candidate);
                return Some(candidate);
            }
        }

        let source = ssa.variable(var)?;
        let var_type = source.var_type().clone();
        let replacement = ssa.create_variable_derived(
            var,
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            var_type,
            Derivation::EntryValue,
        );
        ssa.set_rename_group(replacement, group);
        self.chosen.insert(group, replacement);
        if let Some(members) = &mut self.boundary_members {
            members
                .entry(group)
                .or_default()
                .push((replacement, DefSite::entry().block()));
        }
        Some(replacement)
    }

    /// Returns whether a value defined at the top of `def_block` is available
    /// throughout `use_block`.
    ///
    /// The entry block and the use's own block need no tree; anything else asks
    /// the exception-aware dominator tree, built once on first need.
    fn dominates<T: Target>(
        &mut self,
        ssa: &SsaFunction<T>,
        def_block: usize,
        use_block: usize,
    ) -> bool {
        if def_block == 0 || def_block == use_block {
            return true;
        }
        let block_count = ssa.block_count();
        if def_block >= block_count || use_block >= block_count {
            return false;
        }
        let tree = self
            .dominators
            .get_or_insert_with(|| SsaCfg::from_ssa(ssa).dominators());
        tree.dominates(NodeId::new(def_block), NodeId::new(use_block))
    }
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use crate::{
        ir::{instruction::SsaInstruction, ops::SsaOp},
        testing,
    };

    /// `repair_ssa()` preserves Copy-on-Write sharing for unmodified blocks
    /// (both instructions and phi nodes) while a rollback snapshot clone is
    /// alive.
    #[test]
    fn repair_ssa_preserves_cow_sharing_on_untouched_blocks() {
        let mut ssa = testing::diamond_phi_fixture();
        ssa.repair_ssa();
        assert!(ssa.block_count() >= 2);

        // Take a rollback snapshot (as PassTransaction / SsaEditor do), then
        // run repair_ssa with no Nops or dirty phis: no block's instruction or
        // phi slice should be cloned.
        let snapshot = ssa.clone();
        let before_instrs: Vec<_> = (0..snapshot.block_count())
            .map(|i| snapshot.block(i).unwrap().instructions().as_ptr())
            .collect();
        let before_phis: Vec<_> = (0..snapshot.block_count())
            .map(|i| snapshot.block(i).unwrap().phi_nodes().as_ptr())
            .collect();
        let state_before = ssa.state();

        ssa.repair_ssa();

        for i in 0..ssa.block_count() {
            assert!(
                ptr::eq(
                    ssa.block(i).unwrap().instructions().as_ptr(),
                    before_instrs[i]
                ),
                "untouched B{i} instructions must keep COW sharing with snapshot"
            );
            assert!(
                ptr::eq(ssa.block(i).unwrap().phi_nodes().as_ptr(), before_phis[i]),
                "untouched B{i} phi_nodes must keep COW sharing with snapshot"
            );
        }
        assert_eq!(
            ssa.state(),
            state_before,
            "no-op repair_ssa must not bump function state stamps"
        );

        // Mutate only B0 (insert a Nop), then repair: every other block must
        // keep sharing its instruction and phi buffers with the snapshot.
        ssa.block_mut(0)
            .unwrap()
            .instructions_mut()
            .insert(0, SsaInstruction::synthetic(SsaOp::Nop));
        ssa.repair_ssa();

        for i in 1..ssa.block_count() {
            assert!(
                ptr::eq(
                    ssa.block(i).unwrap().instructions().as_ptr(),
                    before_instrs[i]
                ),
                "stripping a Nop in B0 must not COW-clone untouched B{i} instructions"
            );
            assert!(
                ptr::eq(ssa.block(i).unwrap().phi_nodes().as_ptr(), before_phis[i]),
                "stripping a Nop in B0 must not COW-clone untouched B{i} phis"
            );
        }
    }
}

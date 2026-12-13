//! Rewriting reads: replacing a variable's uses, checked against types and
//! dominance, and propagating copies.

use std::collections::BTreeMap;

use crate::{
    analysis::exceptions::EhDominance,
    error::Result,
    facts::Substitution,
    graph::{NodeId, algorithms::DominatedRegions},
    ir::{
        function::{
            CopyPropagationResult, Reconstruction, ValueUpdate,
            editor::{CheckedReplaceResult, Rewiring, SsaEditScope, SsaEditor},
            transforms::Cleanup,
        },
        variable::SsaVarId,
    },
    target::Target,
};

impl<'a, T: Target> SsaEditor<'a, T> {
    /// Replaces instruction uses after shared safety checks.
    ///
    /// The edit scope is widened to [`SsaEditScope::UsesOnly`] when at least
    /// one operand occurrence is replaced.
    ///
    /// # Arguments
    ///
    /// * `old_var` - The variable whose instruction uses are rewritten.
    /// * `new_var` - The variable substituted at each accepted use site.
    ///
    /// # Returns
    ///
    /// The replacement count and the use sites the safety checks skipped.
    pub fn replace_uses_checked(
        &mut self,
        old_var: SsaVarId,
        new_var: SsaVarId,
    ) -> CheckedReplaceResult {
        let result = self.ssa.replace_uses_checked(old_var, new_var);
        if result.replaced > 0 {
            self.mark_changed(SsaEditScope::UsesOnly);
        }
        result
    }

    /// Reconstructs the values an edge this session added cut off from their
    /// definition.
    ///
    /// See [`crate::ir::function::ValueUpdate`] and its module. A transform
    /// that reroutes an edge names the values it disturbed and what the new
    /// edge carries for each, and gets back the phis that answer for them,
    /// without a reconstruction of the whole function and without the rename
    /// groups one would need.
    ///
    /// # Arguments
    ///
    /// * `updates` - The values to reconstruct and the values the new edges
    ///   carry.
    ///
    /// # Returns
    ///
    /// The phis placed and the reads rewritten.
    ///
    /// # Errors
    ///
    /// Returns an error when a phi the reconstruction needs has a predecessor
    /// the value does not reach, and the session that asked is undone.
    pub fn reconstruct_values(&mut self, updates: &[ValueUpdate]) -> Result<Reconstruction> {
        let reconstruction = self.ssa.reconstruct_values(updates)?;
        if reconstruction.changed() {
            self.mark_changed(SsaEditScope::InstructionsOnly);
        }
        Ok(reconstruction)
    }

    /// Carries a rename group and the host's facts across a substitution; see
    /// [`SsaFunction::inherit_rename_group`](crate::ir::function::SsaFunction::inherit_rename_group).
    fn carry_rename_group(
        &mut self,
        old_var: SsaVarId,
        new_var: SsaVarId,
        took: bool,
        cause: Substitution,
    ) {
        self.ssa.inherit_rename_group(old_var, new_var, took, cause);
    }

    /// Replaces instruction uses of `old_var` with `new_var` against a
    /// caller-supplied dominance ([`EhDominance`]), skipping the per-call CFG
    /// and dominance construction that
    /// [`replace_uses_checked`](Self::replace_uses_checked) performs
    /// internally.
    ///
    /// Replacing instruction uses never rewrites a terminator, so a single
    /// dominance stays valid across an entire batch of replacements, what a
    /// throw in each block reaches included. A pass that rewrites many
    /// variables (e.g. GVN) should build it once from
    /// [`function`](Self::function) and reuse it here, turning a per-pair
    /// O(blocks) rebuild into one build for the whole batch.
    ///
    /// The edit scope is widened to [`SsaEditScope::UsesOnly`] when at least one
    /// operand occurrence is replaced.
    ///
    /// # Arguments
    ///
    /// * `old_var` - The variable whose instruction uses are rewritten.
    /// * `new_var` - The variable substituted at each accepted use site.
    /// * `dominance` - The function's dominance ([`EhDominance`]) reused
    ///   across the batch, or `None` to skip cross-block uses that would
    ///   require it.
    /// * `cause` - What substituted the value; [`Substitution::Host`] for a
    ///   host's own substitution. It reaches the host's facts, which is how a
    ///   host tells a value numbering apart from a copy it forwarded itself.
    ///
    /// # Returns
    ///
    /// The replacement count and the use sites the safety checks skipped.
    pub fn replace_uses_checked_with(
        &mut self,
        old_var: SsaVarId,
        new_var: SsaVarId,
        dominance: Option<&EhDominance>,
        cause: Substitution,
    ) -> CheckedReplaceResult {
        // One `recompute_uses` per edit session, then O(uses) per replacement.
        // The scanning form is O(function) *per call*, and callers such as GVN
        // and copy propagation invoke this once per candidate pair.
        if !self.uses_indexed {
            self.ssa.recompute_uses();
            self.uses_indexed = true;
        }
        let result = self
            .ssa
            .replace_uses_checked_indexed(old_var, dominance, &|_| Some(new_var));
        if result.replaced > 0 {
            self.mark_changed(SsaEditScope::UsesOnly);
            // `replace_uses_checked_indexed` moved the rewritten sites between
            // the two variables, so the lists are still exact.
            self.uses_indexed = true;
        }
        self.carry_rename_group(old_var, new_var, result.took(), cause);
        result
    }

    /// Replaces each use of `old_var` read past one of `regions`' blocks with
    /// that region's value, after the shared checks.
    ///
    /// A use is past a block where the block dominates the one it is read in:
    /// an instruction's own, and a phi operand's predecessor, on whose edge it
    /// is read. Where two regions hold a use, the first given decides.
    ///
    /// For a caller that knows two values are one only in part of the
    /// function: a branch on their equality decides they are on the edge it
    /// takes, and in every block that edge dominates. Uses elsewhere keep
    /// `old_var`, which therefore keeps its definition and its facts. The
    /// readers rewritten take in what they read of `old_var`
    /// ([`crate::ir::function::SsaFunction::substituted_facts`]), but no
    /// region's value takes anything of it, neither its host facts nor its
    /// rename group: the two are one value only past the region's block, and
    /// the region's value is live outside it, at the branch that decided the
    /// equality if nowhere else. Naming it after `old_var`'s storage would
    /// name it so where that storage holds another value.
    ///
    /// The region holding each use is found by a search
    /// ([`DominatedRegions`]), and `old_var`'s uses are walked once for every
    /// region: a value found equal to others past many branches costs its
    /// uses, not its uses once per branch.
    ///
    /// # Arguments
    ///
    /// * `old_var` - The variable whose uses past the regions are rewritten.
    /// * `regions` - Each region's block and the value read past it, in the
    ///   order that decides a use two regions hold.
    /// * `dominance` - The function's dominance ([`EhDominance`]), whose tree
    ///   places the regions and which checks the replacements.
    ///
    /// # Returns
    ///
    /// The replacement count and the use sites the safety checks skipped.
    pub fn replace_uses_past(
        &mut self,
        old_var: SsaVarId,
        regions: impl IntoIterator<Item = (usize, SsaVarId)>,
        dominance: &EhDominance,
    ) -> CheckedReplaceResult {
        if !self.uses_indexed {
            self.ssa.recompute_uses();
            self.uses_indexed = true;
        }
        let regions = DominatedRegions::new(
            dominance.tree(),
            regions
                .into_iter()
                .map(|(block, value)| (NodeId::new(block), value)),
        );
        let result = self
            .ssa
            .replace_uses_checked_indexed(old_var, Some(dominance), &|block| {
                regions.at(NodeId::new(block)).copied()
            });
        if result.replaced > 0 {
            self.mark_changed(SsaEditScope::UsesOnly);
            self.uses_indexed = true;
        }
        result
    }

    /// Propagates copy mappings through instruction operands.
    ///
    /// The edit scope is widened to [`SsaEditScope::UsesOnly`] when at least
    /// one operand occurrence is replaced.
    ///
    /// # Arguments
    ///
    /// * `copies` - Map from each copy destination to the source it should be
    ///   rewritten to.
    ///
    /// # Returns
    ///
    /// The total occurrences replaced plus the sets of fully and partially
    /// propagated copy destinations.
    pub fn propagate_copies(
        &mut self,
        copies: &BTreeMap<SsaVarId, SsaVarId>,
    ) -> CopyPropagationResult {
        let result = self.ssa.propagate_copies(copies);
        if result.total_replaced > 0 {
            self.mark_changed(SsaEditScope::UsesOnly);
        }
        result
    }
}

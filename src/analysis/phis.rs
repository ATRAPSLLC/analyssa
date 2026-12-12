//! PHI node analysis.
//!
//! This module provides utilities for PHI nodes in SSA form: analysis of
//! trivial PHIs and uniform constant detection. Where phis go is decided by
//! SSA construction, which every construction of the crate shares.
//!
//! # Analyses
//!
//! **Trivial PHI detection**: A PHI is trivial if all non-self-referencing operands
//! point to the same source variable. Such PHIs can be replaced with a simple copy
//! operation. A PHI that is fully self-referential (all operands are the result
//! itself) indicates unreachable code and can be removed entirely.
//!
//! **Uniform constant detection**: A PHI is uniform if all its operands resolve
//! to the same constant value. Such PHIs can be replaced with a constant assignment.
//!
//! # Complexity
//!
//! Phi analysis: O(P) per phi where P is the number of operands.
//!
//! # Example
//!
//! ```rust
//! use analyssa::{
//!     analysis::{ConstEvaluator, PhiAnalyzer},
//!     ir::{value::ConstValue, SsaVarId},
//!     testing,
//! };
//!
//! // Diamond CFG whose merge block holds `v3 = phi([1] v1, [2] v2)`,
//! // where block 1 defines `v1 = 10` and block 2 defines `v2 = 20`.
//! let mut ssa = testing::diamond_phi_fixture();
//! let left = SsaVarId::from_index(1);
//!
//! {
//!     let analyzer = PhiAnalyzer::new(&ssa);
//!     let phi = &ssa.block(3).unwrap().phi_nodes()[0];
//!
//!     // Two distinct sources: neither trivial nor a uniform constant.
//!     assert!(analyzer.is_trivial(phi).is_none());
//!
//!     let mut evaluator = ConstEvaluator::new(&ssa, testing::MACHINE);
//!     assert!(analyzer.uniform_constant(phi, &mut evaluator).is_none());
//! }
//!
//! // Point the block-2 operand at the same source as the block-1 operand.
//! ssa.block_mut(3).unwrap().phi_nodes_mut()[0].set_operand(2, left);
//!
//! let analyzer = PhiAnalyzer::new(&ssa);
//! let phi = &ssa.block(3).unwrap().phi_nodes()[0];
//!
//! // Now the PHI is trivial and can be replaced with a copy from `left`.
//! assert_eq!(analyzer.is_trivial(phi), Some(left));
//!
//! // ...and every operand resolves to the same constant.
//! let mut evaluator = ConstEvaluator::new(&ssa, testing::MACHINE);
//! assert_eq!(
//!     analyzer.uniform_constant(phi, &mut evaluator),
//!     Some(ConstValue::I32(10))
//! );
//! ```

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    analysis::consts::ConstEvaluator,
    ir::{
        function::SsaFunction,
        ops::SsaOp,
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::SsaVarId,
    },
    target::Target,
};

/// Analyzes PHI nodes for various patterns.
///
/// This struct provides methods for common PHI node analysis tasks:
/// - Detecting trivial PHIs that can be replaced with copies
/// - Finding PHIs where all operands resolve to the same constant
/// - Looking up PHI operands by predecessor block
/// - Finding the PHI node that defines a variable
pub struct PhiAnalyzer<'a, T: Target> {
    /// Reference to the SSA function being analyzed.
    ssa: &'a SsaFunction<T>,
}

impl<'a, T: Target> PhiAnalyzer<'a, T> {
    /// Creates a new PHI analyzer for the given SSA function.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function to analyze.
    #[must_use]
    pub fn new(ssa: &'a SsaFunction<T>) -> Self {
        Self { ssa }
    }

    /// Returns a reference to the SSA function being analyzed.
    #[must_use]
    pub fn ssa(&self) -> &SsaFunction<T> {
        self.ssa
    }

    /// Checks if a PHI is trivial (has a single unique non-self source).
    ///
    /// A trivial PHI can be replaced with a simple copy operation.
    /// This occurs when all non-self-referential operands point to the
    /// same source variable.
    ///
    /// # Arguments
    ///
    /// * `phi` - The PHI node to analyze.
    ///
    /// # Returns
    ///
    /// `Some(source)` if the PHI has exactly one unique non-self source,
    /// `None` otherwise.
    ///
    /// # Examples
    ///
    /// ```text
    /// // Trivial PHI (can be replaced with: result = v1)
    /// result = phi(v1, v1, result)  // Returns Some(v1)
    ///
    /// // Non-trivial PHI (multiple different sources)
    /// result = phi(v1, v2)  // Returns None
    ///
    /// // Non-trivial PHI (only self-references, unreachable)
    /// result = phi(result, result)  // Returns None
    /// ```
    #[must_use]
    pub fn is_trivial(&self, phi: &PhiNode) -> Option<SsaVarId> {
        let result = phi.result();

        // Collect non-self-referential operands
        let unique_sources: BTreeSet<SsaVarId> = phi
            .operands()
            .iter()
            .map(PhiOperand::value)
            .filter(|&v| v != result)
            .collect();

        // Trivial if exactly one unique non-self source
        if unique_sources.len() == 1 {
            let source = unique_sources.into_iter().next()?;

            // Check if replacing result with source would create a self-referential instruction.
            if self.ssa.would_create_self_reference(source, result) {
                return None;
            }

            Some(source)
        } else {
            None
        }
    }

    /// Checks if a PHI is fully self-referential (all operands reference the PHI's result).
    ///
    /// A fully self-referential PHI indicates unreachable code or undefined behavior,
    /// since there's no external value entering the PHI. Such PHIs can be safely removed.
    ///
    /// # Arguments
    ///
    /// * `phi` - The PHI node to analyze.
    ///
    /// # Returns
    ///
    /// `true` if all operands reference the PHI's own result variable, `false` otherwise.
    ///
    /// # Examples
    ///
    /// ```text
    /// // Fully self-referential (returns true)
    /// result = phi(result, result)
    ///
    /// // Not fully self-referential (returns false)
    /// result = phi(v1, result)
    /// result = phi(v1, v2)
    /// ```
    #[must_use]
    pub fn is_fully_self_referential(&self, phi: &PhiNode) -> bool {
        let result = phi.result();
        !phi.operands().is_empty() && phi.operands().iter().all(|op| op.value() == result)
    }

    /// Analyzes a PHI to determine its trivial status.
    ///
    /// This is the comprehensive analysis method that distinguishes between:
    /// - Trivial PHIs with a single replacement value
    /// - Fully self-referential PHIs that should be removed
    /// - Non-trivial PHIs that must be kept
    ///
    /// # Arguments
    ///
    /// * `phi` - The PHI node to analyze.
    ///
    /// # Returns
    ///
    /// - `Some(Some(var))` - PHI is trivial, can be replaced with `var`
    /// - `Some(None)` - PHI is fully self-referential, can be removed
    /// - `None` - PHI is not trivial, must be kept
    #[must_use]
    pub fn analyze_trivial(&self, phi: &PhiNode) -> Option<Option<SsaVarId>> {
        // Check if trivial with a replacement value
        if let Some(source) = self.is_trivial(phi) {
            return Some(Some(source));
        }

        // Check if fully self-referential (can be removed)
        if self.is_fully_self_referential(phi) {
            return Some(None);
        }

        // Not trivial
        None
    }

    /// Finds all trivial PHI nodes in the SSA function.
    ///
    /// Scans all reachable blocks for PHI nodes that are either:
    /// - Trivial with a single replacement value
    /// - Fully self-referential and can be removed
    ///
    /// # Arguments
    ///
    /// * `reachable` - Set of reachable block indices to scan.
    ///
    /// # Returns
    ///
    /// A vector of `(block_idx, phi_idx, replacement)` tuples where:
    /// - `replacement = Some(var)` - PHI can be replaced with `var`
    /// - `replacement = None` - PHI is fully self-referential and can be removed
    #[must_use]
    pub fn find_all_trivial(
        &self,
        reachable: &BTreeSet<usize>,
    ) -> Vec<(usize, usize, Option<SsaVarId>)> {
        let mut trivial = Vec::new();

        for &block_idx in reachable {
            if let Some(block) = self.ssa.block(block_idx) {
                for (phi_idx, phi) in block.phi_nodes().iter().enumerate() {
                    if let Some(replacement) = self.analyze_trivial(phi) {
                        // A replacement defined by a real instruction in the phi's
                        // own block sits *after* the block-top phi, so it cannot
                        // dominate the phi's uses; replacing the phi with it would
                        // create a use-before-def (`IntraBlockCycle`). This arises
                        // for a loop-carried phi that looks trivial once an
                        // unreachable predecessor operand is dropped - its lone
                        // remaining operand is the loop-body (back-edge) value.
                        // Skip such phis: leaving the phi in place is always sound.
                        let same_block_instr_def = match replacement {
                            Some(source) => self.ssa.variable(source).is_some_and(|var| {
                                let site = var.def_site();
                                site.block() == block_idx && site.index().is_some()
                            }),
                            None => false,
                        };
                        if same_block_instr_def {
                            continue;
                        }
                        trivial.push((block_idx, phi_idx, replacement));
                    }
                }
            }
        }

        trivial
    }

    /// Collects all copy-like operations in the SSA function.
    ///
    /// This method identifies all operations that are effectively copies:
    /// - Explicit `Copy` instructions: `dest = copy src`
    /// - Trivial phi nodes: `dest = phi(src, src, ...)` where all non-self operands are identical
    ///
    /// This is the unified entry point for copy detection, used by copy propagation
    /// and other optimizations that need to identify copy relationships.
    ///
    /// # Returns
    ///
    /// A map from each copy destination to its immediate source.
    ///
    /// # Example
    ///
    /// ```text
    /// // Given:
    /// v1 = copy v0           // Explicit copy
    /// v2 = phi(v0, v0)       // Trivial phi (all same source)
    /// v3 = phi(v0, v3)       // Trivial phi (self-ref excluded)
    /// v4 = phi(v0, v1)       // Non-trivial (different sources)
    ///
    /// // Returns: {v1 → v0, v2 → v0, v3 → v0}
    /// ```
    #[must_use]
    pub fn collect_all_copies(&self) -> BTreeMap<SsaVarId, SsaVarId> {
        let mut copies = BTreeMap::new();

        for block in self.ssa.blocks() {
            // Collect explicit copy instructions
            for instr in block.instructions() {
                if let SsaOp::Copy { dest, src } = instr.op() {
                    copies.insert(*dest, *src);
                }
            }

            // Collect trivial phi nodes (effectively copies)
            for phi in block.phi_nodes() {
                if let Some(source) = self.is_trivial(phi) {
                    copies.insert(phi.result(), source);
                }
            }
        }

        copies
    }

    /// Checks if all PHI operands resolve to the same constant.
    ///
    /// This is useful for detecting PHIs that always produce the same value,
    /// which can be replaced with a constant assignment.
    ///
    /// # Arguments
    ///
    /// * `phi` - The PHI node to analyze.
    /// * `evaluator` - A constant evaluator for resolving operand values.
    ///
    /// # Returns
    ///
    /// `Some(value)` if all operands evaluate to the same constant,
    /// `None` if operands differ, cannot be evaluated, or PHI is empty.
    ///
    /// # Examples
    ///
    /// ```text
    /// // Given: v1 = 42, v2 = 42
    /// result = phi(v1, v2)  // Returns Some(42)
    ///
    /// // Given: v1 = 42, v2 = 99
    /// result = phi(v1, v2)  // Returns None (values differ)
    ///
    /// // Given: v1 = 42, v2 = unknown
    /// result = phi(v1, v2)  // Returns None (v2 not constant)
    /// ```
    pub fn uniform_constant(
        &self,
        phi: &PhiNode,
        evaluator: &mut ConstEvaluator<'_, T>,
    ) -> Option<ConstValue<T>> {
        let operands = phi.operands();

        // Empty PHI has no uniform value
        if operands.is_empty() {
            return None;
        }

        // Get the first operand's constant value
        let first_value = evaluator.evaluate_var(operands.first()?.value())?;

        // Check that all other operands have the same value
        for operand in operands.iter().skip(1) {
            let value = evaluator.evaluate_var(operand.value())?;
            if value != first_value {
                return None;
            }
        }

        Some(first_value)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::{
        ir::{
            block::SsaBlock,
            function::SsaFunction,
            instruction::SsaInstruction,
            ops::SsaOp,
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::{DefSite, SsaVarId, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    /// A phi with a single non-self operand is trivial and reports that operand.
    #[test]
    fn trivial_phi_single_operand() {
        let ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let analyzer = PhiAnalyzer::new(&ssa);
        let result = SsaVarId::from_index(0);
        let v0 = SsaVarId::from_index(1);
        let mut phi = PhiNode::new(result, VariableOrigin::Local(0));
        phi.add_operand(PhiOperand::new(v0, 0));
        assert_eq!(analyzer.is_trivial(&phi), Some(v0));
    }

    /// Multiple operands that all name the same source collapse to one trivial
    /// source.
    #[test]
    fn trivial_phi_all_same_operands() {
        let ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let analyzer = PhiAnalyzer::new(&ssa);
        let result = SsaVarId::from_index(0);
        let v0 = SsaVarId::from_index(1);
        let mut phi = PhiNode::new(result, VariableOrigin::Local(0));
        phi.add_operand(PhiOperand::new(v0, 0));
        phi.add_operand(PhiOperand::new(v0, 1));
        phi.add_operand(PhiOperand::new(v0, 2));
        assert_eq!(analyzer.is_trivial(&phi), Some(v0));
    }

    /// Self-referential operands are excluded, so a phi with one other source is
    /// still trivial.
    #[test]
    fn trivial_phi_with_self_references() {
        // phi(self, v0, self) - self-references ignored, v0 is the trivial source.
        let ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let analyzer = PhiAnalyzer::new(&ssa);
        let result = SsaVarId::from_index(0);
        let v0 = SsaVarId::from_index(1);
        let mut phi = PhiNode::new(result, VariableOrigin::Local(0));
        phi.add_operand(PhiOperand::new(result, 0)); // self-ref
        phi.add_operand(PhiOperand::new(v0, 1));
        phi.add_operand(PhiOperand::new(result, 2)); // self-ref
        assert_eq!(analyzer.is_trivial(&phi), Some(v0));
    }

    /// Two distinct non-self sources leave the phi non-trivial.
    #[test]
    fn non_trivial_phi_different_operands() {
        let ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let analyzer = PhiAnalyzer::new(&ssa);
        let result = SsaVarId::from_index(0);
        let v0 = SsaVarId::from_index(1);
        let v1 = SsaVarId::from_index(2);
        let mut phi = PhiNode::new(result, VariableOrigin::Local(0));
        phi.add_operand(PhiOperand::new(v0, 0));
        phi.add_operand(PhiOperand::new(v1, 1));
        assert_eq!(analyzer.is_trivial(&phi), None);
    }

    /// A phi whose lone (trivial) operand is defined by an instruction in the
    /// phi's own block must NOT be reported by `find_all_trivial`: the source
    /// sits after the block-top phi, so replacing the phi with it would create a
    /// use-before-def (`IntraBlockCycle`). This is the loop-carried-phi case that
    /// surfaced after an unreachable predecessor operand was dropped.
    #[test]
    fn find_all_trivial_skips_same_block_instruction_replacement() {
        let make = |src_def: DefSite| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
            let phi_res = SsaVarId::from_index(0);
            ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(0), MockType::I32);
            let v_src = SsaVarId::from_index(1);
            ssa.create_variable(VariableOrigin::Local(1), 0, src_def, MockType::I32);

            let mut b0 = SsaBlock::new(0);
            b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                dest: v_src,
                value: ConstValue::I32(1),
            }));
            let mut phi = PhiNode::new(phi_res, VariableOrigin::Local(0));
            phi.add_operand(PhiOperand::new(v_src, 0));
            b0.add_phi(phi);
            b0.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(phi_res))));
            ssa.add_block(b0);
            ssa.recompute_uses();
            ssa
        };

        let reachable: BTreeSet<usize> = [0usize].into_iter().collect();

        // Same-block instruction def → skipped (would create an IntraBlockCycle).
        let ssa = make(DefSite::instruction(0, 0));
        assert!(
            PhiAnalyzer::new(&ssa)
                .find_all_trivial(&reachable)
                .is_empty(),
            "same-block-instruction replacement must not be reported trivial"
        );

        // Control: a def in another (dominating) block is a valid replacement.
        let ssa = make(DefSite::instruction(1, 0));
        assert_eq!(
            PhiAnalyzer::new(&ssa).find_all_trivial(&reachable).len(),
            1,
            "a replacement defined outside the phi's block stays trivial"
        );
    }

    /// A wholly self-referential phi is not trivial via `is_trivial`, but
    /// `analyze_trivial` classifies it as removable (`Some(None)`).
    #[test]
    fn trivial_phi_all_self_references() {
        // phi(self, self) → undefined / unreachable; reported via analyze_trivial as Some(None).
        let ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let analyzer = PhiAnalyzer::new(&ssa);
        let result = SsaVarId::from_index(0);
        let mut phi = PhiNode::new(result, VariableOrigin::Local(0));
        phi.add_operand(PhiOperand::new(result, 0));
        phi.add_operand(PhiOperand::new(result, 1));
        assert!(analyzer.is_trivial(&phi).is_none());
        assert_eq!(analyzer.analyze_trivial(&phi), Some(None));
    }
}

//! Pruning and simplifying phis reads each block's predecessors as the graph
//! holds them, and builds no set per block as wide as the function.
//!
//! A set of a bit per block, one per block, is the square of the block count:
//! for a chain of thirty thousand blocks, a hundred megabytes allocated and
//! cleared on every call, and a chain of trivial phis each walked to its end
//! afresh was the square of its length again. The measure is the bytes every
//! allocation of the work asks for together, at two sizes: doubling the
//! function may double them, not quadruple them.

use analyssa::{
    bitset::BitSet,
    ir::{
        block::SsaBlock,
        function::{SsaFunction, TrivialPhiOptions},
        instruction::SsaInstruction,
        ops::SsaOp,
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, VariableOrigin},
    },
    testing::{MockTarget, MockType},
};

use crate::measuring::{Allocations, measured};

/// Blocks in the smaller chain.
const BLOCKS: usize = 15_000;

/// Blocks in the larger chain, twice as many.
const LARGE_BLOCKS: usize = 30_000;

/// Asserts that `bytes(2n)` is at most two and a half times `bytes(n)`: the
/// work grows with the function, where the square of it grows four times.
fn assert_linear(what: &str, bytes: impl Fn(usize) -> usize) {
    let (small, large) = (bytes(BLOCKS), bytes(LARGE_BLOCKS));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{what}: {small} bytes for {BLOCKS} blocks, {large} for {LARGE_BLOCKS}"
    );
}

/// A chain of `blocks` blocks, each but the first holding a phi of the value
/// the block before computed, from that block, and of the first block's
/// constant from a block that is no predecessor, an operand pruning drops and
/// simplifying over the reachable blocks passes over.
fn chain(blocks: usize) -> SsaFunction<MockTarget> {
    let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
    let mut previous = None;
    let mut first = None;
    for index in 0..blocks {
        let mut block = SsaBlock::new(index);
        let value = if let Some(previous) = previous {
            let result =
                ssa.create_variable(VariableOrigin::Phi, 0, DefSite::phi(index), MockType::I32);
            let mut phi = PhiNode::new(result, VariableOrigin::Phi);
            phi.add_operand(PhiOperand::new(previous, index.saturating_sub(1)));
            if let Some(first) = first {
                // A block seven on, which is no predecessor of this one.
                let stale = index.saturating_add(7).checked_rem(blocks).unwrap_or(0);
                phi.add_operand(PhiOperand::new(first, stale));
            }
            block.add_phi(phi);
            result
        } else {
            let value = ssa.create_variable(
                VariableOrigin::Local(0),
                0,
                DefSite::instruction(0, 0),
                MockType::I32,
            );
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                dest: value,
                value: ConstValue::I32(1),
            }));
            first = Some(value);
            value
        };
        let next = index.saturating_add(1);
        block.add_instruction(SsaInstruction::synthetic(if next < blocks {
            SsaOp::Jump { target: next }
        } else {
            SsaOp::returns(Some(value))
        }));
        ssa.add_block(block);
        previous = Some(value);
    }
    ssa.recompute_uses();
    ssa
}

/// **Pruning phi operands allocates in proportion to the function.** Each
/// phi's operand from a block that is no predecessor goes.
#[test]
fn pruning_phis_allocates_in_proportion_to_the_function() {
    assert_linear("pruning", |blocks| {
        let mut ssa = chain(blocks);
        let reachable = BitSet::full(blocks);
        let (pruned, Allocations { total, .. }) = measured(|| ssa.prune_phi_operands(&reachable));
        assert_eq!(
            pruned,
            blocks.saturating_sub(1),
            "each phi's stale operand goes"
        );
        total
    });
}

/// **Simplifying phis over the reachable blocks allocates in proportion to the
/// function.** Every phi left with one operand is the value it joins, the
/// chain of them resolved once.
#[test]
fn simplifying_reachable_phis_allocates_in_proportion_to_the_function() {
    assert_linear("simplifying", |blocks| {
        let mut ssa = chain(blocks);
        let reachable = BitSet::full(blocks);
        let options = TrivialPhiOptions {
            reachable: Some(&reachable),
        };
        let ((eliminated, _), Allocations { total, .. }) =
            measured(|| ssa.eliminate_trivial_phis(&options));
        assert_eq!(
            eliminated,
            blocks.saturating_sub(1),
            "each phi joins one value from its one predecessor"
        );
        total
    });
}

//! Folding many branches in one session reads who enters each block once.
//!
//! Each fold whose dropped edge entered a block with phis asked whether the
//! block was still entered by reading every block's successors, a list
//! allocated for each, and the function's exception roots afresh: a session
//! folding as many branches as a function has diamonds was the square of the
//! function. The measure is the bytes every allocation of the session asks
//! for together, at two sizes: doubling the function and its folds may double
//! them, not quadruple them.

use analyssa::{
    ir::{
        block::SsaBlock,
        function::{SsaEditOptions, SsaFunction},
        instruction::SsaInstruction,
        ops::SsaOp,
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, VariableOrigin},
    },
    testing::{MockTarget, MockType},
};

use crate::measuring::{Allocations, measured};

/// Diamonds in the smaller chain.
const DIAMONDS: usize = 2_000;

/// Diamonds in the larger chain, twice as many.
const LARGE_DIAMONDS: usize = 4_000;

/// A chain of `diamonds` triangles: each head branches on its value to an
/// arm or straight to the join, which joins the arm's value and the head's in
/// a phi, and goes on to the next head.
fn triangles(diamonds: usize) -> SsaFunction<MockTarget> {
    let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
    let mut local = 0u16;
    let mut variable = |ssa: &mut SsaFunction<MockTarget>, site| {
        let id = ssa.create_variable(VariableOrigin::Local(local), 0, site, MockType::I32);
        local = local.wrapping_add(1);
        id
    };
    for index in 0..diamonds {
        let [head, arm, join] = [0, 1, 2].map(|part| index.saturating_mul(3).saturating_add(part));
        let value = variable(&mut ssa, DefSite::instruction(head, 0));
        let other = variable(&mut ssa, DefSite::instruction(arm, 0));
        let joined = variable(&mut ssa, DefSite::phi(join));
        let mut block = SsaBlock::new(head);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: value,
            value: ConstValue::I32(1),
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition: value,
            true_target: arm,
            false_target: join,
        }));
        ssa.add_block(block);
        let mut block = SsaBlock::new(arm);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: other,
            value: ConstValue::I32(2),
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: join }));
        ssa.add_block(block);
        let mut block = SsaBlock::new(join);
        let mut phi = PhiNode::new(joined, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(other, arm));
        phi.add_operand(PhiOperand::new(value, head));
        block.add_phi(phi);
        block.add_instruction(SsaInstruction::synthetic(
            if index.saturating_add(1) < diamonds {
                SsaOp::Jump {
                    target: join.saturating_add(1),
                }
            } else {
                SsaOp::returns(Some(joined))
            },
        ));
        ssa.add_block(block);
    }
    ssa.recompute_uses();
    ssa
}

/// **Folding a branch per triangle allocates in proportion to the
/// function.** Each head now jumps to its arm, and its join's phi drops the
/// head's operand.
#[test]
fn folding_a_branch_per_triangle_allocates_in_proportion_to_the_function() {
    let bytes = |diamonds: usize| {
        let mut ssa = triangles(diamonds);
        let (pruned, Allocations { total, .. }) = measured(|| {
            let mut pruned = 0usize;
            let outcome = ssa.edit(SsaEditOptions::new(), |editor| {
                for index in 0..diamonds {
                    pruned = pruned.saturating_add(editor.fold_terminator_pruning_phis(
                        index.saturating_mul(3),
                        SsaOp::Jump {
                            target: index.saturating_mul(3).saturating_add(1),
                        },
                    )?);
                }
                Ok(())
            });
            outcome.map(|_| pruned)
        });
        assert_eq!(
            pruned.ok(),
            Some(diamonds),
            "each join's phi drops the head's operand"
        );
        total
    };
    let (small, large) = (bytes(DIAMONDS), bytes(LARGE_DIAMONDS));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{small} bytes for {DIAMONDS} triangles, {large} for {LARGE_DIAMONDS}"
    );
}

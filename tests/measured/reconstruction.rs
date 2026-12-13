//! Reconstructing many values reads each value's own reads and the region
//! it is live in, not the whole function once per value.
//!
//! Each value planned was a scan of every block, phi and instruction for its
//! definition and reads, and a walk of the whole dominator tree recording
//! what reaches every block: a reconstruction of as many values as a
//! function has diamonds was the square of the function. The measure is the
//! bytes every allocation of the work asks for together, at two sizes:
//! doubling the function and its updates may double them, not quadruple
//! them.

use analyssa::{
    ir::{
        block::SsaBlock,
        function::{SsaFunction, ValueUpdate},
        instruction::SsaInstruction,
        ops::SsaOp,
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

/// A chain of `diamonds` diamonds, each a head defining a value and
/// branching on it to two arms that join, the join copying the value: with,
/// for each, the update an edit stating a definition of it at the end of
/// its left arm asks.
fn diamonds(diamonds: usize) -> (SsaFunction<MockTarget>, Vec<ValueUpdate>) {
    let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
    let mut updates = Vec::with_capacity(diamonds);
    let mut local = 0u16;
    let mut variable = |ssa: &mut SsaFunction<MockTarget>, site| {
        let id = ssa.create_variable(VariableOrigin::Local(local), 0, site, MockType::I32);
        local = local.wrapping_add(1);
        id
    };
    for index in 0..diamonds {
        let [head, left, right, join] =
            [0, 1, 2, 3].map(|part| index.saturating_mul(4).saturating_add(part));
        let value = variable(&mut ssa, DefSite::instruction(head, 0));
        let stated = variable(&mut ssa, DefSite::instruction(left, 0));
        let copy = variable(&mut ssa, DefSite::instruction(join, 0));
        let mut block = SsaBlock::new(head);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: value,
            value: ConstValue::I32(1),
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition: value,
            true_target: left,
            false_target: right,
        }));
        ssa.add_block(block);
        let mut block = SsaBlock::new(left);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: stated,
            value: ConstValue::I32(2),
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: join }));
        ssa.add_block(block);
        let mut block = SsaBlock::new(right);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: join }));
        ssa.add_block(block);
        let mut block = SsaBlock::new(join);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Copy {
            dest: copy,
            src: value,
        }));
        block.add_instruction(SsaInstruction::synthetic(
            if index.saturating_add(1) < diamonds {
                SsaOp::Jump {
                    target: join.saturating_add(1),
                }
            } else {
                SsaOp::returns(Some(copy))
            },
        ));
        ssa.add_block(block);
        updates.push(ValueUpdate {
            value,
            definitions: vec![(left, stated)],
        });
    }
    ssa.recompute_uses();
    (ssa, updates)
}

/// **Reconstructing a value per diamond allocates in proportion to the
/// function.** Each value gets the one phi at its own join, and its copy
/// reads it.
#[test]
fn reconstructing_a_value_per_diamond_allocates_in_proportion_to_the_function() {
    let bytes = |diamonds_in: usize| {
        let (mut ssa, updates) = diamonds(diamonds_in);
        let (placed, Allocations { total, .. }) = measured(|| ssa.reconstruct_values(&updates));
        let placed = placed.map(|placed| placed.phis);
        assert_eq!(placed.ok(), Some(diamonds_in), "a phi at each join");
        total
    };
    let (small, large) = (bytes(DIAMONDS), bytes(LARGE_DIAMONDS));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{small} bytes for {DIAMONDS} diamonds, {large} for {LARGE_DIAMONDS}"
    );
}

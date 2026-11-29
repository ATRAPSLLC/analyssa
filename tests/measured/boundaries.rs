//! Construction at block boundaries carries one state down the dominator
//! tree, not a copy of every group's value at every block.
//!
//! Every block took its immediate dominator's map of what each group holds
//! and kept it twice, on entry and on exit: blocks times groups entries for a
//! function whose entry writes many locations. The measure is the bytes every
//! allocation of the construction asks for together, at two sizes: doubling
//! the blocks and the groups may double them, not quadruple them.

use analyssa::{
    ir::{
        block::SsaBlock,
        function::{BlockBoundary, SsaFunction},
        instruction::SsaInstruction,
        ops::SsaOp,
        value::ConstValue,
        variable::{DefSite, VariableOrigin},
    },
    testing::{MockTarget, MockType},
};

use crate::measuring::{Allocations, measured};

/// Blocks and groups in the smaller function.
const SMALL: (usize, u32) = (4_000, 200);

/// Blocks and groups in the larger function, twice as many of each.
const LARGE: (usize, u32) = (8_000, 400);

/// A chain of `blocks` blocks whose entry writes `groups` locations, each
/// once, and whose last block reads the last one written.
fn chain(blocks: usize, groups: u32) -> (SsaFunction<MockTarget>, Vec<BlockBoundary>) {
    let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
    let mut boundaries = vec![BlockBoundary::default(); blocks];
    let mut entry = SsaBlock::new(0);
    let mut last = None;
    for group in 0..groups {
        let at = usize::try_from(group).unwrap_or(usize::MAX);
        let value = ssa.create_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(0, at),
            MockType::I32,
        );
        entry.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: value,
            value: ConstValue::I32(1),
        }));
        if let Some(boundary) = boundaries.first_mut() {
            boundary.writes.push((group, value));
        }
        last = Some((group, value));
    }
    entry.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
    ssa.add_block(entry);
    let read = ssa.create_variable(
        VariableOrigin::Phi,
        0,
        DefSite::instruction(blocks.saturating_sub(1), 0),
        MockType::I32,
    );
    for index in 1..blocks {
        let mut block = SsaBlock::new(index);
        let next = index.saturating_add(1);
        block.add_instruction(SsaInstruction::synthetic(if next < blocks {
            SsaOp::Jump { target: next }
        } else {
            SsaOp::returns(Some(read))
        }));
        ssa.add_block(block);
    }
    if let (Some((group, _)), Some(boundary)) = (last, boundaries.last_mut()) {
        boundary.reads.push((group, read));
    }
    ssa.recompute_uses();
    (ssa, boundaries)
}

/// **Constructing at the boundaries of a long chain under many written
/// locations allocates in proportion to the function.** The last block's
/// read is answered by the entry's write.
#[test]
fn constructing_at_boundaries_allocates_in_proportion_to_the_function() {
    let bytes = |(blocks, groups): (usize, u32)| {
        let (mut ssa, boundaries) = chain(blocks, groups);
        let (constructed, Allocations { total, .. }) =
            measured(|| ssa.construct_at_boundaries(&boundaries, |_| MockType::I32));
        assert_eq!(constructed.replacements.len(), 1, "the read is answered");
        total
    };
    let (small, large) = (bytes(SMALL), bytes(LARGE));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{small} bytes for {SMALL:?}, {large} for {LARGE:?}"
    );
}

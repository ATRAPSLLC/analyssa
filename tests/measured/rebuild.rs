//! Constructing SSA over many locals holds each local's blocks, not a bit
//! per block for every local.
//!
//! Each rename group's reads, writes, live-in blocks and phi blocks were each
//! a set of a bit per block: for a function of as many locals as blocks, the
//! square of the function allocated and cleared on every construction. The
//! measure is the bytes every allocation of the work asks for together, at
//! two sizes: doubling the function and its locals may double them, not
//! quadruple them.

use analyssa::{
    ir::{
        block::SsaBlock,
        function::{SsaConstructOptions, SsaFunction},
        instruction::SsaInstruction,
        ops::SsaOp,
        value::ConstValue,
        variable::{DefSite, VariableOrigin},
    },
    testing::{MockTarget, MockType},
};

use crate::measuring::{Allocations, measured};

/// Blocks, and locals, in the smaller function: as many that a bit per
/// block for every local outweighs the rest of the construction.
const BLOCKS: u16 = 12_000;

/// Blocks, and locals, in the larger function, twice as many.
const LARGE_BLOCKS: u16 = 24_000;

/// A chain of `blocks` blocks, each writing a local of its own and adding
/// the one the block before it wrote, read through a load: each local is
/// live into the one block after its write.
fn chain(blocks: u16) -> SsaFunction<MockTarget> {
    let count = usize::from(blocks);
    let mut ssa = SsaFunction::<MockTarget>::new(0, count);
    let mut previous = None;
    for index in 0..blocks {
        let at = usize::from(index);
        let written = ssa.create_variable(
            VariableOrigin::Local(index),
            0,
            DefSite::instruction(at, 0),
            MockType::I32,
        );
        // The local's rename group, as a front end states it.
        ssa.set_rename_group(written, u32::from(index));
        let mut block = SsaBlock::new(at);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: written,
            value: ConstValue::I32(1),
        }));
        if let Some(local) = previous {
            let read = ssa.create_variable(
                VariableOrigin::Phi,
                0,
                DefSite::instruction(at, 1),
                MockType::I32,
            );
            let sum = ssa.create_variable(
                VariableOrigin::Phi,
                0,
                DefSite::instruction(at, 2),
                MockType::I32,
            );
            block.add_instruction(SsaInstruction::synthetic(SsaOp::LoadLocal {
                dest: read,
                local_index: local,
            }));
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Add {
                dest: sum,
                left: read,
                right: written,
                flags: None,
            }));
        }
        let next = at.saturating_add(1);
        block.add_instruction(SsaInstruction::synthetic(if next < count {
            SsaOp::Jump { target: next }
        } else {
            SsaOp::returns(Some(written))
        }));
        ssa.add_block(block);
        previous = Some(index);
    }
    ssa.recompute_uses();
    ssa
}

/// **Constructing SSA over a local per block allocates in proportion to the
/// function.**
#[test]
fn constructing_ssa_over_a_local_per_block_allocates_in_proportion_to_the_function() {
    let bytes = |blocks: u16| {
        let mut ssa = chain(blocks);
        let (built, Allocations { total, .. }) = measured(|| {
            ssa.construct_ssa(&SsaConstructOptions::unverified())
                .is_ok()
        });
        assert!(built, "the chain constructs");
        total
    };
    let (small, large) = (bytes(BLOCKS), bytes(LARGE_BLOCKS));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{small} bytes for {BLOCKS} blocks, {large} for {LARGE_BLOCKS}"
    );
}

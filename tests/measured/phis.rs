//! Changing the phis of a block one at a time keeps where each stands.
//!
//! A block of many phis finds a node by the value it defines through a table
//! of positions, built the first time it is asked. A change to one node's
//! operands moves no node, and forgetting the table for it rebuilt the whole
//! table at the next lookup: filling in a loop header's phis one by one, as a
//! builder adds each back-edge operand, built it once per phi, the square of
//! the phis in bytes. The measure is the bytes every allocation of the work
//! asks for together, at two sizes: doubling the phis may double them, not
//! quadruple them.

use analyssa::{
    ir::{
        block::SsaBlock,
        phi::{PhiNode, PhiOperand},
        variable::{SsaVarId, VariableOrigin},
    },
    testing::MockTarget,
};

use crate::measuring::measured;

/// Phis in the smaller block.
const PHIS: usize = 4_000;

/// A block of `phis` phis whose operands are added one node at a time, each
/// found by the value it defines, and then each found once more.
fn filled(phis: usize) -> SsaBlock<MockTarget> {
    let mut block = SsaBlock::new(1);
    for index in 0..phis {
        block.add_phi(PhiNode::new(
            SsaVarId::from_index(index),
            VariableOrigin::Phi,
        ));
    }
    for (index, value) in (0..phis).zip(phis..) {
        if let Some(phi) = block.find_phi_defining_mut(SsaVarId::from_index(index)) {
            phi.add_operand(PhiOperand::new(SsaVarId::from_index(value), 0));
        }
    }
    block
}

/// **Adding each phi's operand through the lookup is linear in the phis.**
/// Each node of the block is found by the value it defines and given an
/// operand, and afterwards every node is found holding its own.
#[test]
fn filling_a_blocks_phis_one_by_one_is_linear_in_them() {
    let bytes = |phis: usize| measured(|| filled(phis)).1.total;
    let (small, large) = (bytes(PHIS), bytes(PHIS.saturating_mul(2)));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{small} bytes for {PHIS} phis, {large} for twice as many"
    );
    let block = filled(PHIS);
    for (index, value) in (0..PHIS).zip(PHIS..) {
        let operands = block
            .find_phi_defining(SsaVarId::from_index(index))
            .map(|phi| {
                phi.operands()
                    .iter()
                    .map(PhiOperand::value)
                    .collect::<Vec<_>>()
            });
        assert_eq!(
            operands,
            Some(vec![SsaVarId::from_index(value)]),
            "phi {index}"
        );
    }
}

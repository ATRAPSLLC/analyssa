//! Jump threading reads the phis a path names, not every phi of the
//! function, for each path it tries.
//!
//! The values a reroute must restate were found from a map of every phi in
//! the function, with its operands, built again for every prefix of every
//! edge into a test: for a dispatcher of many cases, whose merge of the next
//! state has an operand per case, the square of the dispatcher. The measure
//! is the bytes every allocation of the pass asks for together, at two
//! sizes: doubling the cases may double them, not quadruple them.

use analyssa::{
    analysis::AnalysisContext,
    events::NullListener,
    ir::{
        block::SsaBlock,
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp},
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    passes::JumpThreadingPass,
    scheduling::{FunctionPass, PassEnv},
    testing::{MACHINE, MockTarget, MockType},
};

use crate::measuring::{Allocations, measured};

/// Cases in the smaller dispatcher.
const CASES: usize = 200;

/// Cases in the larger dispatcher, twice as many.
const LARGE_CASES: usize = 400;

/// A dispatcher of `cases` cases: the head holds the state, merged from the
/// entry's 0 and from the cases' next states; a chain of tests sends state
/// `k` to case `k`, which sets the state to `k + 1` and goes back through
/// one merge; past the last test, the function returns.
fn dispatcher(cases: usize) -> SsaFunction<MockTarget> {
    let head = 1;
    let test = |k: usize| k.saturating_add(2);
    let case = |k: usize| cases.saturating_add(2).saturating_add(k);
    let merge = cases.saturating_mul(2).saturating_add(2);
    let exit = merge.saturating_add(1);
    let mut ssa = SsaFunction::<MockTarget>::new(0, 2);
    let constant = |ssa: &mut SsaFunction<MockTarget>, block: usize, at: usize| {
        ssa.create_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(block, at),
            MockType::I32,
        )
    };
    let value = |k: usize| ConstValue::I32(i32::try_from(k).unwrap_or(i32::MAX));

    let mut entry = SsaBlock::new(0);
    let tested: Vec<SsaVarId> = (0..cases).map(|k| constant(&mut ssa, 0, k)).collect();
    for (k, dest) in tested.iter().enumerate() {
        entry.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: *dest,
            value: value(k),
        }));
    }
    entry.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: head }));
    ssa.add_block(entry);

    let state = ssa.create_variable(
        VariableOrigin::Local(0),
        0,
        DefSite::phi(head),
        MockType::I32,
    );
    let next = ssa.create_variable(
        VariableOrigin::Local(0),
        0,
        DefSite::phi(merge),
        MockType::I32,
    );
    let mut head_block = SsaBlock::new(head);
    let mut state_phi = PhiNode::new(state, VariableOrigin::Local(0));
    if let Some(zero) = tested.first() {
        state_phi.add_operand(PhiOperand::new(*zero, 0));
    }
    state_phi.add_operand(PhiOperand::new(next, merge));
    head_block.add_phi(state_phi);
    head_block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: test(0) }));
    ssa.add_block(head_block);

    for (k, against) in tested.iter().enumerate() {
        let mut block = SsaBlock::new(test(k));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::BranchCmp {
            left: state,
            right: *against,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: case(k),
            false_target: if k.saturating_add(1) < cases {
                test(k.saturating_add(1))
            } else {
                exit
            },
        }));
        ssa.add_block(block);
    }

    let mut next_phi = PhiNode::new(next, VariableOrigin::Local(0));
    for k in 0..cases {
        let set = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(case(k), 0),
            MockType::I32,
        );
        let mut block = SsaBlock::new(case(k));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: set,
            value: value(k.saturating_add(1)),
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: merge }));
        ssa.add_block(block);
        next_phi.add_operand(PhiOperand::new(set, case(k)));
    }
    let mut merge_block = SsaBlock::new(merge);
    merge_block.add_phi(next_phi);
    merge_block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: head }));
    ssa.add_block(merge_block);

    let mut exit_block = SsaBlock::new(exit);
    exit_block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
    ssa.add_block(exit_block);
    ssa.recompute_uses();
    ssa
}

/// **Threading a dispatcher allocates in proportion to the dispatcher.**
#[test]
fn threading_a_dispatcher_allocates_in_proportion_to_its_cases() {
    let bytes = |cases: usize| {
        let mut ssa = dispatcher(cases);
        let (threaded, Allocations { total, .. }) = measured(|| {
            JumpThreadingPass::new().run(
                &mut ssa,
                &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
            )
        });
        assert_eq!(threaded, Ok(true), "the dispatcher is threaded");
        total
    };
    let (small, large) = (bytes(CASES), bytes(LARGE_CASES));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{small} bytes for {CASES} cases, {large} for {LARGE_CASES}"
    );
}

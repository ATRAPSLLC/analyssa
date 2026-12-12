//! Propagating equalities a value takes part in across many branches reads
//! each of its uses once.
//!
//! A branch on two values' equality makes them one past its edge, so the
//! later is rewritten to the earlier in the blocks the edge dominates. A value
//! compared with many others, each in its own branch, is rewritten once per
//! branch, and each rewrite copied and walked the value's whole use list to
//! find the few past its edge: the square of the branches in bytes. The
//! measure is the bytes every allocation of the pass asks for together, at
//! two sizes: doubling the branches may double them, not quadruple them.

use analyssa::{
    analysis::AnalysisContext,
    events::NullListener,
    ir::{
        block::SsaBlock,
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp},
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    passes::EqualityPropagationPass,
    scheduling::{FunctionPass, PassEnv},
    testing::{MACHINE, MockTarget, MockType},
};

use crate::measuring::measured;

/// Branches in the smaller function.
const BRANCHES: usize = 2_000;

/// A function testing one value, `later`, against `branches` earlier values
/// in turn, each test's equal edge reading `later` once: the value and the
/// reader past each edge.
fn compared(branches: usize) -> (SsaFunction<MockTarget>, SsaVarId, Vec<(SsaVarId, SsaVarId)>) {
    let mut ssa = SsaFunction::<MockTarget>::new(2, 0);
    let value = |ssa: &mut SsaFunction<MockTarget>, site: DefSite| {
        ssa.create_variable(VariableOrigin::Phi, 0, site, MockType::I32)
    };
    let mut entry = SsaBlock::new(0);
    let earlier: Vec<SsaVarId> = (0..branches)
        .map(|at| {
            let earlier = value(&mut ssa, DefSite::instruction(0, at));
            entry.add_instruction(SsaInstruction::synthetic(SsaOp::LoadArg {
                dest: earlier,
                arg_index: 0,
            }));
            earlier
        })
        .collect();
    let later = value(&mut ssa, DefSite::instruction(0, branches));
    entry.add_instruction(SsaInstruction::synthetic(SsaOp::LoadArg {
        dest: later,
        arg_index: 1,
    }));
    entry.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
    ssa.add_block(entry);
    let test = |at: usize| at.saturating_mul(2).saturating_add(1);
    let exit = test(branches);
    let mut readers = Vec::new();
    for (at, &earlier) in earlier.iter().enumerate() {
        let next = if at.saturating_add(1) < branches {
            test(at.saturating_add(1))
        } else {
            exit
        };
        let past = test(at).saturating_add(1);
        let mut branch = SsaBlock::new(test(at));
        branch.add_instruction(SsaInstruction::synthetic(SsaOp::BranchCmp {
            left: earlier,
            right: later,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: past,
            false_target: next,
        }));
        ssa.add_block(branch);
        let mut reading = SsaBlock::new(past);
        let read = value(&mut ssa, DefSite::instruction(past, 0));
        reading.add_instruction(SsaInstruction::synthetic(SsaOp::Add {
            dest: read,
            left: later,
            right: later,
            flags: None,
        }));
        reading.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: next }));
        ssa.add_block(reading);
        readers.push((read, earlier));
    }
    let mut last = SsaBlock::new(exit);
    last.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
    ssa.add_block(last);
    ssa.recompute_uses();
    (ssa, later, readers)
}

/// Runs the pass over `ssa`.
fn propagate(ssa: &mut SsaFunction<MockTarget>) {
    let pass = EqualityPropagationPass;
    pass.run(
        ssa,
        &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
    )
    .expect("the pass runs");
}

/// **A value compared in many branches is rewritten past each in work
/// linear in its uses.** One value tested against 2,000 and then 4,000
/// earlier values in turn, read once past each equal edge: the bytes the pass
/// allocates double, not quadruple. Past each edge the reader reads the
/// earlier value it was found equal to, and the tests keep reading `later`.
#[test]
fn a_value_compared_in_many_branches_is_rewritten_linearly() {
    let bytes = |branches: usize| {
        let (mut ssa, _, _) = compared(branches);
        measured(|| propagate(&mut ssa)).1.total
    };
    let (small, large) = (bytes(BRANCHES), bytes(BRANCHES.saturating_mul(2)));
    assert!(
        large.saturating_mul(2) <= small.saturating_mul(5),
        "{small} bytes for {BRANCHES} branches, {large} for twice as many"
    );
    let (mut ssa, later, readers) = compared(BRANCHES);
    propagate(&mut ssa);
    for (read, earlier) in readers {
        let op = ssa
            .blocks()
            .iter()
            .flat_map(|block| block.instructions())
            .find(|instruction| instruction.op().defs().any(|dest| dest == read))
            .map(|instruction| instruction.op().clone());
        assert_eq!(
            op,
            Some(SsaOp::Add {
                dest: read,
                left: earlier,
                right: earlier,
                flags: None,
            }),
            "{read} reads {earlier}"
        );
    }
    let tests_read_later = ssa.variable(later).map(|var| var.uses().len()).unwrap_or(0);
    assert_eq!(tests_read_later, BRANCHES, "every test still reads {later}");
}

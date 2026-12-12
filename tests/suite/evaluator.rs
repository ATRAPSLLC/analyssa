//! Concrete stepper and symbolic PHI evaluation tests.
//!
//! Covers [`ConcreteStepper`] (concrete arithmetic, comparisons, branches,
//! switches, loops, predecessor-sensitive and parallel-copy PHIs, bounded
//! execution, demand-driven `resolve_with_trace`, and trap halting),
//! [`ConstValue::relation`], and [`SymbolicEvaluator`] PHI resolution.

use analyssa::{
    PointerSize,
    analysis::{
        ConcreteStepper, ControlFlow, SsaVerifier, ValueResolver, VerifyLevel,
        symbolic::{SymbolicEvaluator, SymbolicExpr},
    },
    ir::{
        FloatBits, SwitchCases,
        block::SsaBlock,
        evaluation::Evaluation,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp},
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    testing::{MACHINE, MockTarget, MockType},
};

fn local(ssa: &mut SsaFunction<MockTarget>, idx: u16, block: usize, instr: usize) -> SsaVarId {
    ssa.create_variable(
        VariableOrigin::Local(idx),
        0,
        DefSite::instruction(block, instr),
        MockType::I32,
    )
}

fn phi_local(ssa: &mut SsaFunction<MockTarget>, idx: u16, block: usize) -> SsaVarId {
    ssa.create_variable(
        VariableOrigin::Local(idx),
        0,
        DefSite::phi(block),
        MockType::I32,
    )
}

fn instr(op: SsaOp<MockTarget>) -> SsaInstruction<MockTarget> {
    SsaInstruction::synthetic(op)
}

#[test]
fn stepper_resolves_simple_arithmetic_to_concrete() {
    let mut ssa = SsaFunction::new(0, 0);
    let a = local(&mut ssa, 0, 0, 0);
    let b = local(&mut ssa, 1, 0, 1);
    let sum = local(&mut ssa, 2, 0, 2);

    let mut block = SsaBlock::new(0);
    block.add_instruction(instr(SsaOp::Const {
        dest: a,
        value: ConstValue::I32(5),
    }));
    block.add_instruction(instr(SsaOp::Const {
        dest: b,
        value: ConstValue::I32(7),
    }));
    block.add_instruction(instr(SsaOp::Add {
        dest: sum,
        left: a,
        right: b,
        flags: None,
    }));
    block.add_instruction(instr(SsaOp::returns(Some(sum))));
    ssa.add_block(block);
    ssa.recompute_uses();

    let mut stepper = ConcreteStepper::new(&ssa, MACHINE);
    let trace = stepper.execute_from_entry(16);
    assert!(trace.is_complete());
    assert_eq!(trace.blocks(), &[0]);
    assert_eq!(stepper.get_concrete(sum), Some(&ConstValue::I32(12)));
}

#[test]
fn stepper_resolves_phis_by_predecessor_and_strict_mode() {
    let mut ssa = SsaFunction::new(0, 0);
    let a = local(&mut ssa, 0, 0, 0);
    let b = local(&mut ssa, 1, 1, 0);
    let merged = phi_local(&mut ssa, 2, 2);

    let mut b0 = SsaBlock::new(0);
    b0.add_instruction(instr(SsaOp::Const {
        dest: a,
        value: ConstValue::I32(10),
    }));
    b0.add_instruction(instr(SsaOp::Jump { target: 2 }));

    let mut b1 = SsaBlock::new(1);
    b1.add_instruction(instr(SsaOp::Const {
        dest: b,
        value: ConstValue::I32(20),
    }));
    b1.add_instruction(instr(SsaOp::Jump { target: 2 }));

    let mut b2 = SsaBlock::new(2);
    let mut phi = PhiNode::new(merged, VariableOrigin::Local(2));
    phi.add_operand(PhiOperand::new(a, 0));
    phi.add_operand(PhiOperand::new(b, 1));
    b2.add_phi(phi);
    b2.add_instruction(instr(SsaOp::returns(Some(merged))));

    ssa.add_block(b0);
    ssa.add_block(b1);
    ssa.add_block(b2);
    ssa.recompute_uses();

    let mut stepper = ConcreteStepper::new(&ssa, MACHINE);
    stepper.evaluate_block(0);
    stepper.evaluate_block(1);
    stepper.set_predecessor(Some(0));
    stepper.evaluate_phis(2);
    assert_eq!(stepper.get_concrete(merged), Some(&ConstValue::I32(10)));

    stepper.set_predecessor(Some(1));
    stepper.evaluate_phis(2);
    assert_eq!(stepper.get_concrete(merged), Some(&ConstValue::I32(20)));

    let mut strict = ConcreteStepper::new(&ssa, MACHINE).with_strict_phi(true);
    strict.evaluate_block(0);
    strict.evaluate_block(1);
    strict.evaluate_phis(2);
    assert!(strict.get_concrete(merged).is_none());
}

#[test]
fn stepper_executes_bounded_loop_with_parallel_phis() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.ensure_block(1);
    builder.ensure_block(2);

    let (init_i, init_sum, limit, one) = builder
        .in_block(0, |b| {
            let init_i = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(0))?;
            let init_sum = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(0))?;
            let limit = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(5))?;
            let one = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(1))?;
            b.jump(1)?;
            Ok((init_i, init_sum, limit, one))
        })
        .expect("block 0");

    let (phi_i, phi_sum, next_i, next_sum) = builder
        .in_block(1, |b| {
            let phi_i = b.phi(SsaDefSpec::tmp(MockType::I32), [(0, init_i)])?;
            let phi_sum = b.phi(SsaDefSpec::tmp(MockType::I32), [(0, init_sum)])?;
            let next_sum = b.add(SsaDefSpec::tmp(MockType::I32), phi_sum, phi_i)?;
            let next_i = b.add(SsaDefSpec::tmp(MockType::I32), phi_i, one)?;
            b.branch_cmp(next_i, limit, CmpKind::Lt, false, 1, 2)?;
            Ok((phi_i, phi_sum, next_i, next_sum))
        })
        .expect("block 1");

    builder
        .in_block(2, |b| b.ret(Some(next_sum)))
        .expect("block 2");
    builder
        .add_phi_operand(1, phi_i, 1, next_i)
        .expect("backedge i");
    builder
        .add_phi_operand(1, phi_sum, 1, next_sum)
        .expect("backedge sum");

    let ssa = builder.finish().expect("valid loop");
    assert!(SsaVerifier::new(&ssa).verify(VerifyLevel::Full).is_empty());

    let mut stepper = ConcreteStepper::new(&ssa, MACHINE);
    let trace = stepper.execute_from_entry(32);
    assert!(trace.is_complete());
    assert_eq!(trace.last_block(), Some(2));
    // 0 + 1 + 2 + 3 + 4 = 10
    assert_eq!(stepper.get_concrete(next_sum), Some(&ConstValue::I32(10)));
}

#[test]
fn stepper_resolves_switch_cases_and_default() {
    let mut ssa = SsaFunction::new(0, 0);
    let sel = local(&mut ssa, 0, 0, 0);
    let mut b0 = SsaBlock::new(0);
    b0.add_instruction(instr(SsaOp::Const {
        dest: sel,
        value: ConstValue::I32(2),
    }));
    b0.add_instruction(instr(SsaOp::Switch {
        value: sel,
        cases: SwitchCases::dense(vec![1, 2, 3]),
        default: 4,
    }));
    ssa.add_block(b0);
    for idx in 1..=4 {
        let mut b = SsaBlock::new(idx);
        b.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b);
    }
    ssa.recompute_uses();

    let mut stepper = ConcreteStepper::new(&ssa, MACHINE);
    stepper.evaluate_block(0);
    assert_eq!(stepper.next_block(0), ControlFlow::Continue(3));

    stepper.set_concrete(sel, ConstValue::I32(99));
    assert_eq!(stepper.next_block(0), ControlFlow::Continue(4));
}

#[test]
fn stepper_halts_on_division_by_zero_trap() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let (quot, after) = builder
        .in_block(0, |b| {
            let ten = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(10))?;
            let zero = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(0))?;
            let quot = b.div(SsaDefSpec::tmp(MockType::I32), ten, zero, false)?;
            let after = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(42))?;
            b.ret(Some(after))?;
            Ok((quot, after))
        })
        .expect("block 0");
    let ssa = builder.finish().expect("valid ssa");

    let mut stepper = ConcreteStepper::new(&ssa, MACHINE);
    let trace = stepper.execute_from_entry(8);
    assert!(!trace.is_complete());
    assert!(matches!(stepper.execution_outcome(), Evaluation::Trap(_)));
    assert!(stepper.get_concrete(quot).is_none());
    assert!(stepper.get_concrete(after).is_none());
}

#[test]
fn stepper_resolve_with_trace_and_resolver_negative_cache() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let (unknown_sum, known_sum) = builder
        .in_block(0, |b| {
            let arg = b.load_arg(SsaDefSpec::argument(0, MockType::I32), 0)?;
            let c1 = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(3))?;
            let c2 = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(4))?;
            let known_sum = b.add(SsaDefSpec::tmp(MockType::I32), c1, c2)?;
            let unknown_sum = b.add(SsaDefSpec::tmp(MockType::I32), arg, c1)?;
            b.ret(Some(unknown_sum))?;
            Ok((unknown_sum, known_sum))
        })
        .expect("block 0");
    let ssa = builder.finish().expect("valid ssa");

    let mut stepper = ConcreteStepper::new(&ssa, MACHINE);
    assert_eq!(
        stepper.resolve_with_trace(known_sum),
        Some(ConstValue::I32(7))
    );
    assert_eq!(stepper.resolve_with_trace(unknown_sum), None);

    // ValueResolver caches negative lookups and clears them when set_known is called.
    let arg = SsaVarId::from_index(0);
    let mut resolver = ValueResolver::new(&ssa, MACHINE).with_path_aware_fallback();
    assert_eq!(resolver.resolve(known_sum), Some(ConstValue::I32(7)));
    assert_eq!(resolver.resolve(unknown_sum), None);
    assert_eq!(resolver.resolve(unknown_sum), None);
    resolver.set_known(arg, ConstValue::I32(10));
    assert_eq!(resolver.resolve(unknown_sum), Some(ConstValue::I32(13)));
}

#[test]
fn evaluate_comparison_covers_signed_unsigned_and_float_nan() {
    let neg = ConstValue::<MockTarget>::I32(-1);
    let pos = ConstValue::<MockTarget>::I32(1);
    assert_eq!(
        ConcreteStepper::evaluate_comparison(&neg, &pos, CmpKind::Lt, false, PointerSize::Bit64),
        Some(true)
    );
    assert_eq!(
        ConcreteStepper::evaluate_comparison(&neg, &pos, CmpKind::Lt, true, PointerSize::Bit64),
        Some(false)
    );

    let nan = ConstValue::<MockTarget>::Float(FloatBits::from(f64::NAN));
    let one = ConstValue::<MockTarget>::Float(FloatBits::from(1.0));
    assert_eq!(
        ConcreteStepper::evaluate_comparison(&nan, &one, CmpKind::Lt, false, PointerSize::Bit64),
        Some(false)
    );
    assert_eq!(
        ConcreteStepper::evaluate_comparison(&nan, &one, CmpKind::Lt, true, PointerSize::Bit64),
        Some(true)
    );
}

#[test]
fn symbolic_evaluator_resolves_phis_along_block_sequence() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    builder.ensure_block(1);
    builder.ensure_block(2);
    builder.ensure_block(3);

    let (arg, ten) = builder
        .in_block(0, |b| {
            let arg = b.load_arg(SsaDefSpec::argument(0, MockType::I32), 0)?;
            let ten = b.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(10))?;
            b.branch(arg, 1, 2)?;
            Ok((arg, ten))
        })
        .expect("block 0");
    let plus = builder
        .in_block(1, |b| {
            let v = b.add(SsaDefSpec::tmp(MockType::I32), arg, ten)?;
            b.jump(3)?;
            Ok(v)
        })
        .expect("block 1");
    let minus = builder
        .in_block(2, |b| {
            let v = b.sub(SsaDefSpec::tmp(MockType::I32), arg, ten)?;
            b.jump(3)?;
            Ok(v)
        })
        .expect("block 2");
    let merged = builder
        .in_block(3, |b| {
            let phi = b.phi(SsaDefSpec::tmp(MockType::I32), [(1, plus), (2, minus)])?;
            b.ret(Some(phi))?;
            Ok(phi)
        })
        .expect("block 3");

    let ssa = builder.finish().expect("valid diamond");

    let mut left_eval = SymbolicEvaluator::with_machine(&ssa, MACHINE);
    left_eval.set_symbolic(arg, "x");
    left_eval.evaluate_blocks(&[0, 1, 3]);
    let left_expr = left_eval
        .get_expression(merged)
        .expect("merged expression on left path");
    assert_ne!(left_expr, &SymbolicExpr::variable(merged));

    let mut right_eval = SymbolicEvaluator::with_machine(&ssa, MACHINE);
    right_eval.set_symbolic(arg, "x");
    right_eval.evaluate_blocks(&[0, 2, 3]);
    let right_expr = right_eval
        .get_expression(merged)
        .expect("merged expression on right path");
    assert_ne!(left_expr, right_expr);
}

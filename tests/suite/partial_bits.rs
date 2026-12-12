//! Independent field-mask precision checks shared by integer analysis consumers.

use std::collections::BTreeMap;

use analyssa::{
    analysis::{
        Allowance, ConcreteStepper, ConstEvaluator, SsaVerifier, VerifyLevel, WorkBudget,
        bits::Reader,
        context::AnalysisContext,
        execution::{StaticExecution, Value},
    },
    ir::{
        ConstValue, SsaOp, SsaVarId,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        variable::{DefSite, VariableOrigin},
    },
    testing::{MACHINE, MockTarget, MockType},
};

/// Builds a field whose unrelated register bits are entirely unknown.
fn field_fixture(width: u32) -> (SsaFunction<MockTarget>, SsaVarId) {
    field_fixture_with_mask(width, 15)
}

/// Queries a configurable field while fixing only the original low four bits.
fn field_fixture_with_mask(width: u32, query_mask: u128) -> (SsaFunction<MockTarget>, SsaVarId) {
    let ty = match width {
        8 => MockType::U8,
        16 => MockType::U16,
        32 => MockType::U32,
        64 => MockType::U64,
        _ => MockType::U128,
    };
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let unknown = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        ty,
    );
    let mask = u128::MAX
        .checked_shr(128u32.saturating_sub(width))
        .unwrap_or(0);
    let constant = |bits| ConstValue::of_lane(width, bits).expect("the test fixture holds");
    let result = builder
        .in_block(0, |block| {
            let upper_mask = block.const_value(SsaDefSpec::tmp(ty), constant(mask & !15))?;
            let lower = block.const_value(SsaDefSpec::tmp(ty), constant(9))?;
            let field_mask = block.const_value(SsaDefSpec::tmp(ty), constant(query_mask))?;
            let upper = block.emit_def(SsaDefSpec::tmp(ty), |dest| SsaOp::And {
                dest,
                left: unknown,
                right: upper_mask,
                flags: None,
            })?;
            let combined = block.emit_def(SsaDefSpec::tmp(ty), |dest| SsaOp::Or {
                dest,
                left: upper,
                right: lower,
                flags: None,
            })?;
            let field = block.emit_def(SsaDefSpec::tmp(ty), |dest| SsaOp::And {
                dest,
                left: combined,
                right: field_mask,
                flags: None,
            })?;
            block.ret(Some(field))?;
            Ok(field)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    assert!(
        SsaVerifier::new(&ssa)
            .verify(VerifyLevel::Standard)
            .is_empty()
    );
    (ssa, result)
}

/// The independent bit analysis proves a low field without assigning its unknown upper bits.
#[test]
fn partial_bits_analysis_tracks_the_field() {
    for width in [8, 16, 32, 64] {
        let (ssa, result) = field_fixture(width);
        let constants = ssa
            .iter_instructions()
            .filter_map(|(_, _, instruction)| match instruction.op() {
                SsaOp::Const { dest, value } => Some((*dest, value.clone())),
                _ => None,
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            Reader::new(
                &ssa,
                &constants,
                &Allowance::new(WorkBudget::DEFAULT),
                MACHINE
            )
            .known_bits(result)
            .and_then(|bits| bits.value()),
            Some(9),
            "width={width}"
        );
    }
}

/// Execution retains known field bits through a masked merge at every scalar width.
#[test]
fn partial_bits_execution_tracks_the_field() {
    for width in [8, 16, 32, 64, 128] {
        let (ssa, _) = field_fixture(width);
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context).run();
        assert!(facts.is_complete());
        assert_eq!(
            facts
                .returned()
                .and_then(Value::constant)
                .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
                .map(|(bits, _)| bits),
            Some(9),
            "width={width}"
        );
    }
}

/// Recursive constant evaluation shares the field proof with straight-line execution.
#[test]
fn partial_bits_constant_evaluator_tracks_the_field() {
    for width in [8, 16, 32, 64, 128] {
        let (ssa, result) = field_fixture(width);
        assert_eq!(
            ConstEvaluator::new(&ssa, MACHINE)
                .evaluate_var(result)
                .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
                .map(|(bits, _)| bits),
            Some(9),
            "width={width}"
        );
    }
}

/// Concrete symbolic results retain the same field certainty.
#[test]
fn partial_bits_symbolic_evaluator_tracks_the_field() {
    for width in [8, 16, 32, 64, 128] {
        let (ssa, result) = field_fixture(width);
        let mut evaluator = ConcreteStepper::new(&ssa, MACHINE);
        evaluator.evaluate_block(0);
        assert_eq!(
            evaluator
                .get_concrete(result)
                .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
                .map(|(bits, _)| bits),
            Some(9),
            "width={width}"
        );
    }
}

/// Querying one additional runtime bit must not manufacture a complete field value.
#[test]
fn partial_bits_consumers_keep_unfixed_bits_unknown() {
    for width in [8, 16, 32, 64, 128] {
        let (ssa, result) = field_fixture_with_mask(width, 31);
        assert!(
            ConstEvaluator::new(&ssa, MACHINE)
                .evaluate_var(result)
                .is_none()
        );
        let mut symbolic = ConcreteStepper::new(&ssa, MACHINE);
        symbolic.evaluate_block(0);
        assert!(symbolic.get_concrete(result).is_none());
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context).run();
        assert!(facts.is_complete());
        assert!(facts.returned().and_then(Value::constant).is_none());
    }
}

/// Builds a masked field after one partial-bit transfer with literal expected results.
fn transfer_fixture(width: u32, kind: u8) -> (SsaFunction<MockTarget>, SsaVarId, Option<u128>) {
    let ty = match width {
        8 => MockType::U8,
        16 => MockType::U16,
        32 => MockType::U32,
        64 => MockType::U64,
        _ => MockType::U128,
    };
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
    let unknown = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        ty,
    );
    let condition = builder.function_mut().create_variable(
        VariableOrigin::Argument(1),
        0,
        DefSite::entry(),
        MockType::Bool,
    );
    let mask = u128::MAX
        .checked_shr(128u32.saturating_sub(width))
        .unwrap_or(0);
    let constant = |bits| ConstValue::of_lane(width, bits).expect("the test fixture holds");
    let output_ty = if kind == 6 {
        MockType::U8
    } else if kind == 7 {
        MockType::I8
    } else {
        ty
    };
    let expected = match kind {
        1 => Some(6),
        2 => Some(10),
        3 => Some(2),
        4 | 5 => Some(4),
        9 => None,
        _ => Some(9),
    };
    let result = builder
        .in_block(0, |block| {
            let upper_mask = block.const_value(SsaDefSpec::tmp(ty), constant(mask & !15))?;
            let low = block.const_value(SsaDefSpec::tmp(ty), constant(9))?;
            let upper = block.emit_def(SsaDefSpec::tmp(ty), |dest| SsaOp::And {
                dest,
                left: unknown,
                right: upper_mask,
                flags: None,
            })?;
            let combined = block.emit_def(SsaDefSpec::tmp(ty), |dest| SsaOp::Or {
                dest,
                left: upper,
                right: low,
                flags: None,
            })?;
            let amount = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(1))?;
            let other = block.const_value(
                SsaDefSpec::tmp(ty),
                constant(if kind == 8 { 64 } else { 3 }),
            )?;
            let alternate = block.emit_def(SsaDefSpec::tmp(ty), |dest| SsaOp::Or {
                dest,
                left: combined,
                right: other,
                flags: None,
            })?;
            let value = block.emit_def(SsaDefSpec::tmp(output_ty), |dest| match kind {
                1 => SsaOp::Not {
                    dest,
                    operand: combined,
                    flags: None,
                },
                2 => SsaOp::Xor {
                    dest,
                    left: combined,
                    right: other,
                    flags: None,
                },
                3 => SsaOp::Shl {
                    dest,
                    value: combined,
                    amount,
                    flags: None,
                },
                4 | 5 => SsaOp::Shr {
                    dest,
                    value: combined,
                    amount,
                    unsigned: kind == 4,
                    flags: None,
                },
                6 | 7 => SsaOp::IntConv {
                    dest,
                    operand: combined,
                    target: output_ty,
                    overflow_check: false,
                    unsigned: kind == 6,
                },
                8 => SsaOp::Select {
                    dest,
                    condition,
                    true_val: combined,
                    false_val: alternate,
                },
                9 => SsaOp::Shl {
                    dest,
                    value: combined,
                    amount: unknown,
                    flags: None,
                },
                _ => SsaOp::Copy {
                    dest,
                    src: combined,
                },
            })?;
            let field_mask = if matches!(kind, 4 | 5) { 7 } else { 15 };
            let field_mask = block.const_value(
                SsaDefSpec::tmp(output_ty),
                ConstValue::of_lane(if matches!(kind, 6 | 7) { 8 } else { width }, field_mask)
                    .expect("the test fixture holds"),
            )?;
            let result = block.emit_def(SsaDefSpec::tmp(output_ty), |dest| SsaOp::And {
                dest,
                left: value,
                right: field_mask,
                flags: None,
            })?;
            block.ret(Some(result))?;
            Ok(result)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    assert!(
        SsaVerifier::new(&ssa)
            .verify(VerifyLevel::Standard)
            .is_empty()
    );
    (ssa, result, expected)
}

/// Bitwise, shift, conversion, copy and select transfers agree across all three consumers.
#[test]
fn partial_bits_transfer_family_shared_consumers() {
    for width in [8, 16, 32, 64, 128] {
        for kind in 0..10 {
            let (ssa, result, expected) = transfer_fixture(width, kind);
            let pattern = |value: &ConstValue<MockTarget>| {
                value
                    .scalar_integer_pattern(MACHINE.ptr_size)
                    .map(|(bits, _)| bits)
            };
            let constant = ConstEvaluator::new(&ssa, MACHINE).evaluate_var(result);
            assert_eq!(
                constant.as_ref().and_then(pattern),
                expected,
                "constant width={width} kind={kind}"
            );
            let mut symbolic = ConcreteStepper::new(&ssa, MACHINE);
            symbolic.evaluate_block(0);
            assert_eq!(
                symbolic.get_concrete(result).and_then(pattern),
                expected,
                "symbolic width={width} kind={kind}"
            );
            let context = AnalysisContext::new(MACHINE);
            let facts = StaticExecution::new(&ssa, &context).run();
            assert!(facts.is_complete());
            assert_eq!(
                facts.returned().and_then(Value::constant).and_then(pattern),
                expected,
                "execution width={width} kind={kind}"
            );
        }
    }
}

/// Replacing an injected input invalidates complete dependent values at every width.
#[test]
fn constant_evaluator_updates_injected_context() {
    for width in [8, 16, 32, 64, 128] {
        let (ssa, result) = field_fixture_with_mask(width, 31);
        let input = SsaVarId::from_index(0);
        assert_eq!(
            ssa.variable(input).map(|var| var.origin()),
            Some(VariableOrigin::Argument(0))
        );
        let mut evaluator = ConstEvaluator::new(&ssa, MACHINE);
        evaluator.set_known(
            input,
            ConstValue::of_lane(width, 16).expect("the test fixture holds"),
        );
        assert_eq!(
            evaluator
                .evaluate_var(result)
                .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
                .map(|(bits, _)| bits),
            Some(25)
        );
        evaluator.set_known(
            input,
            ConstValue::of_lane(width, 0).expect("the test fixture holds"),
        );
        assert_eq!(
            evaluator
                .evaluate_var(result)
                .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
                .map(|(bits, _)| bits),
            Some(9),
            "width={width}"
        );
    }
}

/// A previously unknown field is recomputed after its missing input becomes known.
#[test]
fn constant_evaluator_injected_context_revisits_unknowns() {
    for width in [8, 16, 32, 64, 128] {
        let (ssa, result) = field_fixture_with_mask(width, 31);
        let mut evaluator = ConstEvaluator::new(&ssa, MACHINE);
        assert!(evaluator.evaluate_var(result).is_none());
        evaluator.set_known(
            SsaVarId::from_index(0),
            ConstValue::of_lane(width, 0).expect("the test fixture holds"),
        );
        assert_eq!(
            evaluator
                .evaluate_var(result)
                .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
                .map(|(bits, _)| bits),
            Some(9),
            "width={width}"
        );
    }
}

/// Builds two independent external bindings and one derived scalar sum.
fn binding_fixture() -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId, SsaVarId) {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
    let left = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::U32,
    );
    let right = builder.function_mut().create_variable(
        VariableOrigin::Argument(1),
        0,
        DefSite::entry(),
        MockType::U32,
    );
    let result = builder
        .in_block(0, |block| {
            let result = block.emit_def(SsaDefSpec::tmp(MockType::U32), |dest| SsaOp::Add {
                dest,
                left,
                right,
                flags: None,
            })?;
            block.ret(Some(result))?;
            Ok(result)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    assert!(
        SsaVerifier::new(&ssa)
            .verify(VerifyLevel::Standard)
            .is_empty()
    );
    (ssa, left, right, result)
}

/// Updating one assumption preserves other supplied bindings; a full reset drops all of them.
#[test]
fn constant_evaluator_injected_context_preserves_other_bindings() {
    let (ssa, left, right, result) = binding_fixture();
    let mut evaluator = ConstEvaluator::new(&ssa, MACHINE);
    evaluator.set_known(left, ConstValue::U32(3));
    evaluator.set_known(right, ConstValue::U32(4));
    assert_eq!(
        evaluator
            .evaluate_var(result)
            .and_then(|value| value.as_u64()),
        Some(7)
    );
    evaluator.set_known(left, ConstValue::U32(10));
    assert_eq!(
        evaluator
            .evaluate_var(result)
            .and_then(|value| value.as_u64()),
        Some(14)
    );
    evaluator.set_known(right, ConstValue::U32(20));
    assert_eq!(
        evaluator
            .evaluate_var(result)
            .and_then(|value| value.as_u64()),
        Some(30)
    );
    let facts = evaluator.into_results();
    assert_eq!(facts.get(&left).and_then(ConstValue::as_u64), Some(10));
    assert_eq!(facts.get(&right).and_then(ConstValue::as_u64), Some(20));
    assert_eq!(facts.get(&result).and_then(ConstValue::as_u64), Some(30));
    let mut evaluator = ConstEvaluator::new(&ssa, MACHINE);
    evaluator.set_known(left, ConstValue::U32(3));
    evaluator.set_known(right, ConstValue::U32(4));
    assert!(evaluator.evaluate_var(result).is_some());
    evaluator.clear_cache();
    assert!(evaluator.evaluate_var(result).is_none());
}

/// Valid SSA and the definitions needed to observe a transported low field across a phi.
struct PartialPhiFixture {
    /// The complete verified function.
    ssa: SsaFunction<MockTarget>,
    /// The low-field extraction whose independent oracle is nine.
    result: SsaVarId,
    /// The block containing the extraction.
    final_block: usize,
}

/// Builds an unknown upper register and a fixed low nibble across a phi boundary.
fn partial_phi_fixture(width: u32) -> PartialPhiFixture {
    let ty = match width {
        8 => MockType::U8,
        16 => MockType::U16,
        32 => MockType::U32,
        64 => MockType::U64,
        _ => MockType::U128,
    };
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    builder.ensure_block(1);
    let unknown = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        ty,
    );
    let mask = u128::MAX
        .checked_shr(128u32.saturating_sub(width))
        .unwrap_or(0);
    let constant = |value| ConstValue::of_lane(width, value).expect("the test fixture holds");
    let (partial, field_mask) = builder
        .in_block(0, |block| {
            let upper_mask = block.const_value(SsaDefSpec::tmp(ty), constant(mask & !15))?;
            let lower = block.const_value(SsaDefSpec::tmp(ty), constant(9))?;
            let field_mask = block.const_value(SsaDefSpec::tmp(ty), constant(15))?;
            let upper = block.and(SsaDefSpec::tmp(ty), unknown, upper_mask)?;
            let partial = block.or(SsaDefSpec::tmp(ty), upper, lower)?;
            block.jump(1)?;
            Ok((partial, field_mask))
        })
        .expect("the test fixture holds");
    let result = builder
        .in_block(1, |block| {
            let joined = block.phi(SsaDefSpec::tmp(ty), [(0, partial)])?;
            let result = block.and(SsaDefSpec::tmp(ty), joined, field_mask)?;
            block.ret(Some(result))?;
            Ok(result)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let errors = SsaVerifier::new(&ssa).verify(VerifyLevel::Standard);
    assert!(errors.is_empty(), "width={width}: {errors:?}");
    PartialPhiFixture {
        ssa,
        result,
        final_block: 1,
    }
}

/// Selected phis preserve low-field facts at every scalar width and reject absent edges.
#[test]
fn partial_bits_selected_phis_preserve_the_field() {
    let mut failures = Vec::new();
    for width in [8, 16, 32, 64, 128] {
        let fixture = partial_phi_fixture(width);
        let mut evaluator = ConcreteStepper::new(&fixture.ssa, MACHINE);
        evaluator.evaluate_block(0);
        evaluator.set_predecessor(Some(0));
        evaluator.evaluate_block(fixture.final_block);
        let actual = evaluator
            .get_concrete(fixture.result)
            .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
            .map(|(bits, _)| bits);
        if actual != Some(9) {
            failures.push((width, actual));
        }
        for predecessor in [None, Some(99)] {
            evaluator.set_predecessor(predecessor);
            evaluator.evaluate_block(fixture.final_block);
            assert!(
                evaluator.get_concrete(fixture.result).is_none(),
                "width={width}, predecessor={predecessor:?}"
            );
        }
    }
    assert!(failures.is_empty(), "lost selected phi facts: {failures:?}");
}

/// Loop phis read both partial operands before either assignment can overwrite a source.
#[test]
fn partial_bits_phis_swap_partial_values_simultaneously() {
    for width in [8, 16, 32, 64, 128] {
        let ty = match width {
            8 => MockType::U8,
            16 => MockType::U16,
            32 => MockType::U32,
            64 => MockType::U64,
            _ => MockType::U128,
        };
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        builder.ensure_block(1);
        let unknown = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            ty,
        );
        let constant = |bits| ConstValue::of_lane(width, bits).expect("the test fixture holds");
        let mask = u128::MAX
            .checked_shr(128u32.saturating_sub(width))
            .unwrap_or(0);
        let (nine, six, mask) = builder
            .in_block(0, |block| {
                let upper_mask = block.const_value(SsaDefSpec::tmp(ty), constant(mask & !15))?;
                let nine = block.const_value(SsaDefSpec::tmp(ty), constant(9))?;
                let six = block.const_value(SsaDefSpec::tmp(ty), constant(6))?;
                let mask = block.const_value(SsaDefSpec::tmp(ty), constant(15))?;
                let upper = block.and(SsaDefSpec::tmp(ty), unknown, upper_mask)?;
                let nine = block.or(SsaDefSpec::tmp(ty), upper, nine)?;
                let six = block.or(SsaDefSpec::tmp(ty), upper, six)?;
                block.jump(1)?;
                Ok((nine, six, mask))
            })
            .expect("the test fixture holds");
        let (left, right, left_field, right_field) = builder
            .in_block(1, |block| {
                let left = block.phi(SsaDefSpec::tmp(ty), [(0, nine)])?;
                let right = block.phi(SsaDefSpec::tmp(ty), [(0, six)])?;
                let left_field = block.and(SsaDefSpec::tmp(ty), left, mask)?;
                let right_field = block.and(SsaDefSpec::tmp(ty), right, mask)?;
                block.jump(1)?;
                Ok((left, right, left_field, right_field))
            })
            .expect("the test fixture holds");
        builder
            .add_phi_operand(1, left, 1, right)
            .expect("the test fixture holds");
        builder
            .add_phi_operand(1, right, 1, left)
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let errors = SsaVerifier::new(&ssa).verify(VerifyLevel::Standard);
        assert!(errors.is_empty(), "width={width}: {errors:?}");
        let fields = |evaluator: &ConcreteStepper<'_, MockTarget>| {
            [left_field, right_field].map(|var| {
                evaluator
                    .get_concrete(var)
                    .and_then(|value| value.scalar_integer_pattern(MACHINE.ptr_size))
                    .map(|(bits, _)| bits)
            })
        };
        let mut evaluator = ConcreteStepper::new(&ssa, MACHINE);
        evaluator.evaluate_block(0);
        evaluator.set_predecessor(Some(0));
        evaluator.evaluate_block(1);
        assert_eq!(fields(&evaluator), [Some(9), Some(6)]);
        evaluator.set_predecessor(Some(1));
        evaluator.evaluate_block(1);
        assert_eq!(fields(&evaluator), [Some(6), Some(9)]);
        evaluator.evaluate_block(1);
        assert_eq!(fields(&evaluator), [Some(9), Some(6)]);
    }
}

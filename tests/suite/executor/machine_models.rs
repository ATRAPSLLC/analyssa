//! A model's result reaches the registers its host states it leaves it in,
//! and no other output of its call.

use std::ptr;

use analyssa::{
    Error, Result,
    analysis::{
        VerifyLevel,
        context::AnalysisContext,
        execution::{
            CallModel, CallResolver, CallSite, CodeRelifter, Completion, MachineEffects,
            MachineOutput, MemoryRefusal, ModelCall, Placement, ProcessEnvironment,
            StaticExecution, Value,
        },
    },
    ir::{
        CallData, CallInputKey, CallOutput, Callee, CmpKind, ConstValue, SsaOp,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
    },
    target::Target,
    testing::{MACHINE, MockTarget, MockType},
};

const OTHER: CallInputKey = CallInputKey::new(100);
const RESULT: CallInputKey = CallInputKey::new(101);

struct Model {
    narrow: bool,
    alternatives: usize,
}
impl CallModel<MockTarget> for Model {
    fn call(&self, call: &mut ModelCall<'_, MockTarget>) {
        self.call_alternative(0, call);
    }
    fn alternatives(&self) -> usize {
        self.alternatives
    }
    fn call_alternative(&self, alternative: usize, call: &mut ModelCall<'_, MockTarget>) {
        call.return_value(Value::Const(if self.narrow {
            ConstValue::U32(42)
        } else {
            ConstValue::U64(42u64.saturating_add(alternative as u64))
        }));
    }
    fn tracks_all_memory_accesses(&self) -> bool {
        true
    }
    fn only_memory(&self) -> bool {
        true
    }
}
struct Host {
    model: Model,
    attested: bool,
    duplicate: bool,
    placement: Placement,
}
impl CallResolver<MockTarget> for Host {
    fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
        (*method == 2).then_some(&self.model)
    }

    fn model_machine_effects(
        &self,
        _: CallSite<'_, MockTarget>,
        method: &u32,
        model: &dyn CallModel<MockTarget>,
    ) -> MachineEffects {
        assert_eq!(*method, 2);
        assert!(ptr::addr_eq(model, &self.model));
        if !self.attested {
            return MachineEffects::default();
        }
        let Some(layout) = MockTarget::type_layout(&MockType::U64, MACHINE.ptr_size) else {
            return MachineEffects::default();
        };
        MachineEffects {
            outputs: vec![
                MachineOutput {
                    key: RESULT,
                    layout,
                    placement: self.placement,
                };
                if self.duplicate { 2 } else { 1 }
            ],
        }
    }
}

impl ProcessEnvironment<MockTarget> for Host {}

impl CodeRelifter<MockTarget> for Host {}
/// Hands the model 1 in [`RESULT`] and 7 in [`OTHER`], reads the call's
/// [`RESULT`] output, and [`OTHER`] where `read_other` says, and returns
/// their sum with the 1.
fn program(read_other: bool) -> Result<SsaFunction<MockTarget>> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    builder.in_block(0, |block| {
        let other = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(7))?;
        let before = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(1))?;
        block.emit_no_defs(
            CallData::new(None, Callee::Direct(2), vec![])
                .with_implicit_input(OTHER, other)
                .with_implicit_input(RESULT, before)
                .into(),
        )?;
        let actual = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| SsaOp::CallClobber {
            outputs: vec![dest],
            machine: Some(
                vec![CallOutput {
                    key: RESULT,
                    index: 0,
                }]
                .into_boxed_slice(),
            ),
            callee_defined: false,
        })?;
        let mut sum = block.add(SsaDefSpec::tmp(MockType::U64), actual, before)?;
        if read_other {
            let other =
                block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| SsaOp::CallClobber {
                    outputs: vec![dest],
                    machine: Some(
                        vec![CallOutput {
                            key: OTHER,
                            index: 0,
                        }]
                        .into_boxed_slice(),
                    ),
                    callee_defined: false,
                })?;
            sum = block.add(SsaDefSpec::tmp(MockType::U64), sum, other)?;
        }
        block.ret(Some(sum))
    })?;
    builder.finish_verified(VerifyLevel::Full)
}
/// The call's output reads the model's 42, and the 1 handed to it in the
/// same register is still the value it was.
#[test]
fn model_actual_result_reaches_its_output_and_keeps_prior_ssa_unchanged() -> Result<()> {
    let function = program(false)?;
    let host = Host {
        model: Model {
            narrow: false,
            alternatives: 1,
        },
        attested: true,
        duplicate: false,
        placement: Placement::Whole,
    };
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&function, &context)
        .with_host(&host)
        .with_method(1)
        .run();
    assert_eq!(facts.completion(), Completion::Complete);
    assert_eq!(facts.returned(), Some(&Value::Const(ConstValue::U64(43))));
    Ok(())
}
/// A result the host states no register for, a narrow result in a wide
/// register, and a register the model leaves nothing in read unknown, never
/// what the caller handed the call.
#[test]
fn model_unsupported_effects_and_narrow_results_cannot_reuse_old_bits() -> Result<()> {
    for (narrow, attested, other) in [
        (true, true, false),
        (false, false, false),
        (false, true, true),
    ] {
        let function = program(other)?;
        let host = Host {
            model: Model {
                narrow,
                alternatives: 1,
            },
            attested,
            duplicate: false,
            placement: Placement::Whole,
        };
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&function, &context)
            .with_host(&host)
            .with_method(1)
            .run();
        assert_eq!(facts.completion(), Completion::Complete);
        assert!(facts.returned().and_then(Value::constant).is_none());
    }
    Ok(())
}
#[test]
fn narrow_model_results_reach_wide_cells_under_their_placement() -> Result<()> {
    for (placement, expected) in [
        (
            Placement::Extended {
                bits: 32,
                signed: false,
            },
            Some(43),
        ),
        (Placement::Low { bits: 32 }, None),
    ] {
        let function = program(false)?;
        let host = Host {
            model: Model {
                narrow: true,
                alternatives: 1,
            },
            attested: true,
            duplicate: false,
            placement,
        };
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&function, &context)
            .with_host(&host)
            .with_method(1)
            .run();
        assert_eq!(facts.completion(), Completion::Complete);
        let returned = facts.returned().ok_or_else(|| Error::new("returned"))?;
        // Unstated upper bits make no constant of the wide cell.
        assert_eq!(returned.constant().and_then(ConstValue::as_u64), expected);
    }
    Ok(())
}
#[test]
fn model_alternatives_join_physical_results_without_cross_path_updates() -> Result<()> {
    let function = program(false)?;
    let host = Host {
        model: Model {
            narrow: false,
            alternatives: 2,
        },
        attested: true,
        duplicate: false,
        placement: Placement::Whole,
    };
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&function, &context)
        .with_host(&host)
        .with_method(1)
        .run();
    assert_eq!(facts.completion(), Completion::Complete);
    assert!(facts.returned().and_then(Value::constant).is_none());
    Ok(())
}
#[test]
fn duplicate_model_outputs_refuse_instead_of_overwriting_a_location() -> Result<()> {
    let function = program(false)?;
    let host = Host {
        model: Model {
            narrow: false,
            alternatives: 1,
        },
        attested: true,
        duplicate: true,
        placement: Placement::Whole,
    };
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&function, &context)
        .with_host(&host)
        .with_method(1)
        .run();
    assert_eq!(
        facts.completion(),
        Completion::Memory {
            block: 0,
            reason: MemoryRefusal::MachineState
        }
    );
    Ok(())
}

const FAILED: CallInputKey = CallInputKey::new(102);

/// A call that succeeds with zero or fails with 13, stating which.
struct Outcome;
impl CallModel<MockTarget> for Outcome {
    fn call(&self, call: &mut ModelCall<'_, MockTarget>) {
        self.call_alternative(0, call);
    }
    fn alternatives(&self) -> usize {
        2
    }
    fn call_alternative(&self, alternative: usize, call: &mut ModelCall<'_, MockTarget>) {
        let failed = alternative == 1;
        call.set_failed(failed);
        call.return_value(Value::Const(ConstValue::U64(if failed { 13 } else { 0 })));
    }
    fn tracks_all_memory_accesses(&self) -> bool {
        true
    }
    fn only_memory(&self) -> bool {
        true
    }
}

/// Leaves [`Outcome`]'s result in [`RESULT`] and, where `flagged`, its
/// failure in [`FAILED`], as a kernel reporting it apart does.
struct Flagged {
    model: Outcome,
    flagged: bool,
}
impl CallResolver<MockTarget> for Flagged {
    fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
        (*method == 2).then_some(&self.model)
    }

    fn model_machine_effects(
        &self,
        _: CallSite<'_, MockTarget>,
        _: &u32,
        _: &dyn CallModel<MockTarget>,
    ) -> MachineEffects {
        let Some(layout) = MockTarget::type_layout(&MockType::U64, MACHINE.ptr_size) else {
            return MachineEffects::default();
        };
        let mut outputs = vec![MachineOutput {
            key: RESULT,
            layout,
            placement: Placement::Whole,
        }];
        if self.flagged {
            outputs.push(MachineOutput {
                key: FAILED,
                layout,
                placement: Placement::Failure { bit: None },
            });
        }
        MachineEffects { outputs }
    }
}

impl ProcessEnvironment<MockTarget> for Flagged {}

impl CodeRelifter<MockTarget> for Flagged {}

/// **A path reads the outcome its call's model stated where the kernel
/// reports it.** The program calls [`Outcome`], branches on the call's
/// failure output, and on the branch it says succeeded copies the result.
/// Where the host states the failure output, only the alternative that
/// succeeded reaches that copy, which holds its zero. The control: without
/// it, the output is unknown, the failure reaches the copy too, and the copy
/// holds no one value.
#[test]
fn a_path_reads_the_outcome_its_model_stated() -> Result<()> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let result = builder.in_block(0, |block| {
        let result = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
            CallData::new(Some(dest), Callee::Direct(2), vec![]).into()
        })?;
        let failure =
            block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| SsaOp::CallClobber {
                outputs: vec![dest],
                machine: Some(
                    vec![CallOutput {
                        key: FAILED,
                        index: 0,
                    }]
                    .into_boxed_slice(),
                ),
                callee_defined: false,
            })?;
        let zero = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
        block.branch_cmp(failure, zero, CmpKind::Ne, true, 2, 1)?;
        Ok(result)
    })?;
    let copied = builder.in_block(1, |block| {
        let copied = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| SsaOp::Copy {
            dest,
            src: result,
        })?;
        block.ret(Some(copied))?;
        Ok(copied)
    })?;
    builder.in_block(2, |block| {
        let failed = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(99))?;
        block.ret(Some(failed))
    })?;
    let function = builder.finish_verified(VerifyLevel::Full)?;
    for flagged in [true, false] {
        let host = Flagged {
            model: Outcome,
            flagged,
        };
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&function, &context)
            .with_host(&host)
            .with_method(1)
            .run();
        assert_eq!(facts.completion(), Completion::Complete, "{flagged}");
        assert_eq!(
            facts.constant(copied).cloned(),
            flagged.then_some(ConstValue::U64(0)),
            "flagged={flagged}"
        );
    }
    Ok(())
}

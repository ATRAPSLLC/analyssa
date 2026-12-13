//! A callee is entered with the view of a register it reads.

use std::error::Error;

use analyssa::{
    analysis::{
        context::AnalysisContext,
        execution::{
            CallResolver, CodeRelifter, Completion, ProcessEnvironment, StaticExecution, Value,
        },
    },
    ir::{
        CallData, CallInput, CallInputKey, Callee, SsaOp,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        value::ConstValue,
        variable::{DefSite, VariableOrigin},
    },
    testing::{MACHINE, MockTarget, MockType},
};

/// The register both sides name: `rbx`, whose low half the callee reads as
/// `ebx`.
const RBX: CallInputKey = CallInputKey::new(3);

/// A host whose method 2 is `callee`.
struct Host {
    callee: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for Host {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        (*method == 2).then_some(&self.callee)
    }
}

impl ProcessEnvironment<MockTarget> for Host {}

impl CodeRelifter<MockTarget> for Host {}

/// A callee entered with [`RBX`] as a value of `entered`, returning the sum
/// of it with itself.
fn callee(entered: MockType) -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let entry = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        entered,
    );
    builder.in_block(0, |block| {
        let sum = block.emit_def(SsaDefSpec::tmp(entered), |dest| SsaOp::Add {
            dest,
            left: entry,
            right: entry,
            flags: None,
        })?;
        block.ret(Some(sum))
    })?;
    let mut callee = builder.finish()?;
    callee.set_machine_registers(
        Box::new([RBX]),
        Box::new([CallInput {
            key: RBX,
            value: entry,
        }]),
    );
    Ok(callee)
}

/// A root that holds `0x0000_0001_9800_00fe` in [`RBX`], hands it on to its
/// call of method 2 and returns what the call returns.
fn root(returned: MockType) -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.in_block(0, |block| {
        let held = block.const_value(
            SsaDefSpec::tmp(MockType::U64),
            ConstValue::U64(0x0000_0001_9800_00fe),
        )?;
        let result = block.emit_def(SsaDefSpec::tmp(returned), |dest| {
            let mut call = CallData::new(Some(dest), Callee::Direct(2), vec![]);
            call.implicit_inputs.push(CallInput {
                key: RBX,
                value: held,
            });
            SsaOp::from(call)
        })?;
        block.ret(Some(result))
    })?;
    let mut root = builder.finish()?;
    root.set_machine_registers(Box::new([RBX]), Box::new([]));
    Ok(root)
}

/// What the root returns, with its callee entered as `entered`.
fn returned(entered: MockType) -> Result<Option<Value<MockTarget>>, Box<dyn Error>> {
    let host = Host {
        callee: callee(entered)?,
    };
    let root = root(entered)?;
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context)
        .with_host(&host)
        .with_method(0)
        .run();
    assert_eq!(facts.completion(), Completion::Complete);
    Ok(facts.returned().cloned())
}

/// **A callee reading the low half of a register its caller holds whole is
/// entered with that half.** The caller holds a 64-bit value in `rbx` and
/// hands it on; the callee reads `ebx`, a 32-bit value, and doubles it.
/// Entered with the 64-bit value as its 32-bit entry, as UPX's bit reader
/// was with the bit buffer its caller kept, the sum read operands of the
/// wrong width and was no value. The control: a callee reading the whole
/// register is entered with all of it.
#[test]
fn a_callee_is_entered_with_the_view_of_a_register_it_reads() -> Result<(), Box<dyn Error>> {
    assert_eq!(
        returned(MockType::U32)?,
        Some(Value::Const(ConstValue::U32(0x3000_01fc))),
        "the low half, doubled"
    );
    assert_eq!(
        returned(MockType::U64)?,
        Some(Value::Const(ConstValue::U64(0x0000_0003_3000_01fc))),
        "the whole register, doubled"
    );
    Ok(())
}

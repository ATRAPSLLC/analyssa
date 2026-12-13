//! A call takes what its callee's return hands back beside its result.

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
        ops::CmpKind,
        value::ConstValue,
        variable::{DefSite, VariableOrigin},
    },
    testing::{MACHINE, MockTarget, MockType},
};

/// The key both sides name the value returned beside the result by: NSIS's
/// `GetIntFromParm` leaves the string's first character in `edx`.
const BESIDE: CallInputKey = CallInputKey::new(2);

/// A host whose method 2 is `callee`, and which knows no other.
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

/// A callee returning 17 and handing back 42 beside it, under `key`.
fn callee(key: CallInputKey) -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.in_block(0, |block| {
        let result = block.const_value(SsaDefSpec::tmp(MockType::U32), ConstValue::U32(17))?;
        let beside = block.const_value(SsaDefSpec::tmp(MockType::U32), ConstValue::U32(42))?;
        block.emit_no_defs(SsaOp::returns_results(
            Some(result),
            vec![CallInput { key, value: beside }],
        ))
    })?;
    Ok(builder.finish()?)
}

/// A root calling `method` and returning what the call returns beside its
/// result under [`BESIDE`].
fn root(method: u32) -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.in_block(0, |block| {
        let (_, beside) = block.emit_two_defs(
            SsaDefSpec::tmp(MockType::U32),
            SsaDefSpec::tmp(MockType::U32),
            |result, beside| {
                SsaOp::from(
                    CallData::new(Some(result), Callee::Direct(method), vec![])
                        .with_result(BESIDE, beside),
                )
            },
        )?;
        block.ret(Some(beside))
    })?;
    Ok(builder.finish()?)
}

/// What the root returns: what its call received beside the result.
fn returned(method: u32, key: CallInputKey) -> Result<Option<Value<MockTarget>>, Box<dyn Error>> {
    let host = Host {
        callee: callee(key)?,
    };
    let root = root(method)?;
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context)
        .with_host(&host)
        .with_method(0)
        .run();
    assert_eq!(facts.completion(), Completion::Complete);
    Ok(facts.returned().cloned())
}

/// **A call takes what its callee hands back under the key it receives it
/// by.** The callee returns 17 and hands back 42 under the key the call
/// receives a second value by: the call's second value is 42. Handed back
/// under another key, or by a call no body answers, it is an unknown value,
/// no constant.
#[test]
fn a_call_takes_what_its_callee_hands_back_beside_its_result() -> Result<(), Box<dyn Error>> {
    assert_eq!(
        returned(2, BESIDE)?,
        Some(Value::Const(ConstValue::U32(42))),
        "handed back under its key"
    );
    for (method, key, case) in [
        (2, CallInputKey::new(3), "handed back under another key"),
        (5, BESIDE, "a call no body answers"),
    ] {
        let value = returned(method, key)?;
        assert!(
            value.is_some() && value.as_ref().and_then(Value::constant).is_none(),
            "{case}: {value:?}"
        );
    }
    Ok(())
}

/// **A named root keeps its base's low bits once its activation returns.**
/// Method 2 rounds an address it cannot compute down to its page, as UPX's
/// loader does, `p - zext(trunc32(p) & 0xfff)`, and returns it; the root
/// returns 1 where the low twelve bits of what it returned are clear and 2
/// otherwise. The callee's activation has returned when the root tests
/// them, but the address names the root the callee's mask named, whose
/// base lies on a page: the test is decided, and the root returns 1.
#[test]
fn a_named_root_keeps_its_bases_low_bits_once_its_activation_returns() -> Result<(), Box<dyn Error>>
{
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let pointer = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    builder.in_block(0, |block| {
        let low = block.conv(
            SsaDefSpec::tmp(MockType::U32),
            pointer,
            MockType::U32,
            false,
            true,
        )?;
        let page = block.const_value(SsaDefSpec::tmp(MockType::U32), ConstValue::U32(0xfff))?;
        let offset = block.and(SsaDefSpec::tmp(MockType::U32), low, page)?;
        let wide = block.conv(
            SsaDefSpec::tmp(MockType::U64),
            offset,
            MockType::U64,
            false,
            true,
        )?;
        let start = block.sub(SsaDefSpec::tmp(MockType::U64), pointer, wide)?;
        block.ret(Some(start))
    })?;
    let callee = builder.finish()?;

    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.in_block(0, |block| {
        let start = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
            CallData::new(Some(dest), Callee::Direct(2), vec![]).into()
        })?;
        let page = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0xfff))?;
        let offset = block.and(SsaDefSpec::tmp(MockType::U64), start, page)?;
        let zero = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
        block.branch_cmp(offset, zero, CmpKind::Eq, false, 1, 2)
    })?;
    for (way, result) in [(1, 1), (2, 2)] {
        builder.in_block(way, |block| {
            let result =
                block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(result))?;
            block.ret(Some(result))
        })?;
    }
    let root = builder.finish()?;
    let host = Host { callee };
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context).with_host(&host).run();
    assert_eq!(facts.completion(), Completion::Complete);
    assert_eq!(
        facts.returned().cloned(),
        Some(Value::Const(ConstValue::U64(1)))
    );
    Ok(())
}

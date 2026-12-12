//! What a callee finds in the registers its caller's code names.

use std::error::Error;

use analyssa::{
    analysis::{
        context::AnalysisContext,
        execution::{
            CallResolver, CodeRelifter, Completion, ProcessEnvironment, StaticExecution, Value,
        },
    },
    ir::{
        CallData, CallInput, CallInputKey, Callee, ReturnTransfer, SsaInstruction, SsaOp,
        function::{MachinePoint, SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        ops::CmpKind,
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    testing::{MACHINE, MockTarget, MockType},
};

/// The register the root and the middle function both hand on.
const RBX: CallInputKey = CallInputKey::new(3);

/// The register the root states twice and the middle function names but
/// does not hand on.
const RCX: CallInputKey = CallInputKey::new(4);

/// A host whose method 2 is `middle` and method 3 is `inner`.
struct Host {
    middle: SsaFunction<MockTarget>,
    inner: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for Host {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        match method {
            2 => Some(&self.middle),
            3 => Some(&self.inner),
            _ => None,
        }
    }
}

impl ProcessEnvironment<MockTarget> for Host {}

impl CodeRelifter<MockTarget> for Host {}

/// A call of `method` stating `inputs`, in order, as the registers it hands
/// on.
fn call(dest: SsaVarId, method: u32, inputs: &[(CallInputKey, SsaVarId)]) -> SsaOp<MockTarget> {
    let mut call = CallData::new(Some(dest), Callee::Direct(method), vec![]);
    call.implicit_inputs
        .extend(inputs.iter().map(|(key, value)| CallInput {
            key: *key,
            value: *value,
        }));
    SsaOp::from(call)
}

/// A function naming [`RBX`] and [`RCX`], entered with a value of each, that
/// returns its [`RCX`] entry where `nested` is false, and otherwise calls
/// method 3 handing on [`RBX`] alone and returns what that call returns.
fn middle(nested: bool) -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let [bx, cx] = [0, 1].map(|index| {
        builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            index,
            DefSite::entry(),
            MockType::U64,
        )
    });
    builder.in_block(0, |block| {
        if nested {
            let result = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
                call(dest, 3, &[(RBX, bx)])
            })?;
            block.ret(Some(result))
        } else {
            block.ret(Some(cx))
        }
    })?;
    let mut middle = builder.finish()?;
    middle.set_machine_registers(
        Box::new([RCX, RBX]),
        Box::new([
            CallInput {
                key: RBX,
                value: bx,
            },
            CallInput {
                key: RCX,
                value: cx,
            },
        ]),
    );
    Ok(middle)
}

/// A function naming [`RCX`] alone that returns its entry value of it.
fn inner() -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let cx = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::U64,
    );
    builder.in_block(0, |block| block.ret(Some(cx)))?;
    let mut inner = builder.finish()?;
    inner.set_machine_registers(
        Box::new([RCX]),
        Box::new([CallInput {
            key: RCX,
            value: cx,
        }]),
    );
    Ok(inner)
}

/// A root naming [`RBX`] and [`RCX`] whose call of method 2 states
/// [`RBX`] as 5 and [`RCX`] first as 7 and then as 9, returning what the
/// call returns.
fn root() -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.in_block(0, |block| {
        let [five, seven, nine] = [5, 7, 9]
            .map(|value| block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value)));
        let (five, seven, nine) = (five?, seven?, nine?);
        let result = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
            call(dest, 2, &[(RBX, five), (RCX, seven), (RCX, nine)])
        })?;
        block.ret(Some(result))
    })?;
    let mut root = builder.finish()?;
    root.set_machine_registers(Box::new([RBX, RCX]), Box::new([]));
    Ok(root)
}

/// A root naming [`RBX`] and [`RCX`] with three calls of method 2, each
/// stating [`RCX`] its own way: in block 0 at instruction 3 as 7 and at 4
/// as 9, and in block 1 at instruction 3, as block 0's first, as 11; it
/// returns what the call `which` returns.
fn three_calls(which: usize) -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let (first, second) = builder.in_block(0, |block| {
        let [seven, nine, five] = [7, 9, 5]
            .map(|value| block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value)));
        let (seven, nine, five) = (seven?, nine?, five?);
        let first = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
            call(dest, 2, &[(RBX, five), (RCX, seven)])
        })?;
        let second = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
            call(dest, 2, &[(RBX, five), (RCX, nine)])
        })?;
        block.jump(1)?;
        Ok((first, second))
    })?;
    builder.in_block(1, |block| {
        let [eleven, five, filler] = [11, 5, 0]
            .map(|value| block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value)));
        let (eleven, five, _) = (eleven?, five?, filler?);
        let third = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
            call(dest, 2, &[(RBX, five), (RCX, eleven)])
        })?;
        block.ret([first, second, third].get(which).copied())
    })?;
    let mut root = builder.finish()?;
    root.set_machine_registers(Box::new([RBX, RCX]), Box::new([]));
    Ok(root)
}

/// A root naming [`RCX`] that defines 9 and goes one of two ways on an
/// argument nobody knows; where the ways meet it calls method 3, its record
/// stating that the call hands on [`RCX`] as the 9, and returns what the
/// call returns. No instruction reads the 9.
fn handed_after_meeting() -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let argument = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::U64,
    );
    let nine = builder.in_block(0, |block| {
        let nine = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(9))?;
        let zero = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
        block.branch_cmp(argument, zero, CmpKind::Eq, false, 1, 2)?;
        Ok(nine)
    })?;
    for way in [1, 2] {
        builder.in_block(way, |block| block.jump(3))?;
    }
    builder.in_block(3, |block| {
        let result = block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| call(dest, 3, &[]))?;
        block.ret(Some(result))
    })?;
    let mut root = builder.finish()?;
    root.set_machine_registers(Box::new([RCX]), Box::new([]));
    let at = root
        .block(3)
        .and_then(|block| block.instruction(0))
        .and_then(SsaInstruction::id)
        .ok_or("the call's identity")?;
    root.set_machine_state(
        at,
        MachinePoint::Handover,
        Box::new([CallInput {
            key: RCX,
            value: nine,
        }]),
    );
    Ok(root)
}

/// How a run ended and what its root returned.
type Returned = (Completion, Option<Value<MockTarget>>);

/// What the root returns, its callee calling on where `nested`.
fn returned(nested: bool) -> Result<Returned, Box<dyn Error>> {
    let host = Host {
        middle: middle(nested)?,
        inner: inner()?,
    };
    let root = root()?;
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context)
        .with_host(&host)
        .with_method(0)
        .run();
    Ok((facts.completion(), facts.returned().cloned()))
}

/// **A register a call states twice holds its last statement.** The root's
/// call states `rcx` as 7 and then as 9, as a call's own inputs follow the
/// state its record hands over; the callee returns its `rcx` entry, 9.
#[test]
fn a_register_stated_twice_holds_its_last_statement() -> Result<(), Box<dyn Error>> {
    let (completion, returned) = returned(false)?;
    assert_eq!(completion, Completion::Complete);
    assert_eq!(returned, Some(Value::Const(ConstValue::U64(9))));
    Ok(())
}

/// **A register the caller's code names but does not hand on holds nothing
/// known.** The middle function names `rcx` and was entered with 9 in it,
/// but its call of the inner function states `rbx` alone: what `rcx` holds
/// there is the middle function's code's to decide, and the call says
/// nothing of it, so the inner function's `rcx` entry is its own opaque
/// value, no constant the root's call left. The control: the middle
/// function's own `rcx` entry is 9
/// ([`a_register_stated_twice_holds_its_last_statement`]).
#[test]
fn a_named_register_a_call_does_not_hand_on_is_unknown() -> Result<(), Box<dyn Error>> {
    let (_, returned) = returned(true)?;
    assert!(!matches!(returned, Some(Value::Const(_))), "{returned:?}");
    Ok(())
}

/// **Each call hands on what it states itself.** Three calls of one
/// callee in one root state `rcx` as 7, 9 and 11: two in one block, and
/// one in another block at the same instruction as the first. The callee
/// returns its `rcx` entry, so each call returns its own statement, never
/// another point's of the same body.
#[test]
fn each_call_hands_on_what_it_states_itself() -> Result<(), Box<dyn Error>> {
    let host = Host {
        middle: middle(false)?,
        inner: inner()?,
    };
    let context = AnalysisContext::new(MACHINE);
    for (which, expected) in [7, 9, 11].into_iter().enumerate() {
        let root = three_calls(which)?;
        let facts = StaticExecution::new(&root, &context)
            .with_host(&host)
            .with_method(0)
            .run();
        assert_eq!(facts.completion(), Completion::Complete, "call {which}");
        assert_eq!(
            facts.returned(),
            Some(&Value::Const(ConstValue::U64(expected))),
            "call {which}"
        );
    }
    Ok(())
}

/// A host whose method 3 is `inner` and method 4 is `pick`.
struct Picking {
    inner: SsaFunction<MockTarget>,
    pick: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for Picking {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        match method {
            3 => Some(&self.inner),
            4 => Some(&self.pick),
            _ => None,
        }
    }
}

impl ProcessEnvironment<MockTarget> for Picking {}

impl CodeRelifter<MockTarget> for Picking {}

/// A function naming [`RBX`] and [`RCX`], entered with a value of [`RBX`],
/// that returns from block 1 where it is 0 and from block 2 otherwise, each
/// return handing back [`RCX`] as its own: 7 from block 1, 9 from block 2,
/// each return the second instruction of its block.
fn pick() -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let bx = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::U64,
    );
    builder.in_block(0, |block| {
        let zero = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
        let zeroed = block.ceq(SsaDefSpec::tmp(MockType::Bool), bx, zero)?;
        block.branch(zeroed, 1, 2)
    })?;
    for (index, value) in [(1, 7), (2, 9)] {
        builder.in_block(index, |block| {
            let held = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))?;
            block.emit_no_defs(SsaOp::Return {
                value: None,
                state: Box::default(),
                results: Default::default(),
                transfer: Some(Box::new(ReturnTransfer {
                    target: None,
                    stack: None,
                    handover: Box::new([CallInput {
                        key: RCX,
                        value: held,
                    }]),
                })),
            })
        })?;
    }
    let mut pick = builder.finish()?;
    pick.set_machine_registers(
        Box::new([RBX, RCX]),
        Box::new([CallInput {
            key: RBX,
            value: bx,
        }]),
    );
    Ok(pick)
}

/// **A register a call hands on after paths met holds what its record
/// states.** The root defines 9 and goes one of two ways on an argument
/// nobody knows; where the ways meet the run joins their states, and each
/// forgets what nothing reads of it again. There a call hands on [`RCX`] as
/// the 9, which no instruction reads: the record of what the call hands on
/// does, so the 9 stays, and the callee returning its entry value of
/// [`RCX`] returns 9. The oracle is the program.
#[test]
fn a_register_handed_on_after_paths_met_holds_what_was_stated() -> Result<(), Box<dyn Error>> {
    let host = Host {
        middle: middle(false)?,
        inner: inner()?,
    };
    let root = handed_after_meeting()?;
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context)
        .with_host(&host)
        .with_method(0)
        .run();
    assert_eq!(facts.completion(), Completion::Complete);
    assert_eq!(
        facts.returned().cloned(),
        Some(Value::Const(ConstValue::U64(9)))
    );
    Ok(())
}

/// **Each return hands back what it states itself.** A root naming
/// [`RBX`] alone calls `pick` twice in one run, with [`RBX`] 0 and then 1,
/// so `pick` returns once from each of its two blocks, each handing back
/// its own [`RCX`] at the same instruction of its block; after each the
/// root calls `inner`, which returns its [`RCX`] entry, the root's code
/// leaving [`RCX`] as the return left it. Each call of `inner` returns the
/// [`RCX`] the return before it handed back.
#[test]
fn each_return_hands_back_what_it_states_itself() -> Result<(), Box<dyn Error>> {
    let host = Picking {
        inner: inner()?,
        pick: pick()?,
    };
    let context = AnalysisContext::new(MACHINE);
    for (which, expected) in [7, 9].into_iter().enumerate() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder.in_block(0, |block| {
            let mut results = Vec::new();
            for selector in [0, 1] {
                let chosen =
                    block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(selector))?;
                block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| {
                    call(dest, 4, &[(RBX, chosen)])
                })?;
                results.push(
                    block.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| call(dest, 3, &[]))?,
                );
            }
            block.ret(results.get(which).copied())
        })?;
        let mut root = builder.finish()?;
        root.set_machine_registers(Box::new([RBX]), Box::new([]));
        let facts = StaticExecution::new(&root, &context)
            .with_host(&host)
            .with_method(0)
            .run();
        assert_eq!(facts.completion(), Completion::Complete, "return {which}");
        assert_eq!(
            facts.returned(),
            Some(&Value::Const(ConstValue::U64(expected))),
            "return {which}"
        );
    }
    Ok(())
}

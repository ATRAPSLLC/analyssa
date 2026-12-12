//! A call every visit sends to one method becomes a direct call to it: an
//! indirect call, and a direct one that entered another method than it names.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
};

use analyssa::{
    Error, PointerSize, Result,
    analysis::{
        SsaVerifier, VerifyLevel,
        budget::WorkBudget,
        context::AnalysisContext,
        execution::{
            Address, CallModel, CallResolver, CallSite, CodeMemory, CodeRelifter, CodeTransfer,
            ModelCall, ProcessEnvironment, Root, StaticExecution, Value, WriteSite,
        },
    },
    ir::{
        Callee, ConstValue, SsaOp,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        variable::{DefSite, VariableOrigin},
    },
    passes::residual::{ResidualRewrite, rewrite_static_facts},
    testing::{MACHINE, MockTarget, MockType},
};

/// Resolves code at 0x100 to method 7 and at 0x200 to method 8; nothing else.
/// A direct call naming method 5 enters method 7, as one naming code written
/// since enters the version recovered from it.
struct Host;

impl CallResolver<MockTarget> for Host {
    fn method_for_call(
        &self,
        _: CallSite<'_, MockTarget>,
        method: &u32,
        _: CodeMemory<'_>,
    ) -> Option<u32> {
        Some(if *method == 5 { 7 } else { *method })
    }

    fn method_at_call(
        &self,
        _: CallSite<'_, MockTarget>,
        address: Address,
        _: CodeMemory<'_>,
    ) -> Option<u32> {
        match address.image_address()? {
            0x100 => Some(7),
            0x200 => Some(8),
            _ => None,
        }
    }

    fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
        matches!(*method, 7 | 8).then_some(self)
    }
}

impl ProcessEnvironment<MockTarget> for Host {}

impl CodeRelifter<MockTarget> for Host {}

impl CallModel<MockTarget> for Host {
    fn call(&self, call: &mut ModelCall<'_, MockTarget>) {
        call.return_value(Value::Const(ConstValue::I64(42)));
    }
}

/// A root that picks its call target on an unknown argument - `first` on one
/// path, `second` on the other - and calls it through one indirect site.
fn root(first: u32, second: u32) -> Result<SsaFunction<MockTarget>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let condition = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I1,
    );
    builder.in_block(0, |block| block.branch(condition, 1, 2))?;
    let mut targets = Vec::new();
    for (index, address) in [(1, first), (2, second)] {
        let target = builder.in_block(index, |block| {
            let target =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(address))?;
            block.jump(3)?;
            Ok(target)
        })?;
        targets.push((index, target));
    }
    builder.in_block(3, |block| {
        let target = block.phi(SsaDefSpec::tmp(MockType::Ptr), targets)?;
        let result = block.call(
            SsaDefSpec::tmp(MockType::I64),
            Callee::Indirect {
                fptr: target,
                signature: 0,
            },
            Vec::new(),
        )?;
        block.ret(Some(result))
    })?;
    builder.finish_verified(VerifyLevel::Full)
}

/// A root that calls method `method` directly and returns what it returns.
fn direct_root(method: u32) -> Result<SsaFunction<MockTarget>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.in_block(0, |block| {
        let result = block.call(
            SsaDefSpec::tmp(MockType::I64),
            Callee::Direct(method),
            Vec::new(),
        )?;
        block.ret(Some(result))
    })?;
    builder.finish_verified(VerifyLevel::Full)
}

/// The callee the rewritten root's one call names, if it was rewritten.
fn rewritten_callee(first: u32, second: u32) -> Result<Option<Callee<MockTarget>>> {
    rewritten(&root(first, second)?)
}

/// The callee `function`'s one call names once rewritten, if it was.
fn rewritten(function: &SsaFunction<MockTarget>) -> Result<Option<Callee<MockTarget>>> {
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(function, &context)
        .with_host(&Host)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    match rewrite_static_facts(function, &facts, &WorkBudget::DEFAULT, &|| false)? {
        ResidualRewrite::Rewritten { function, .. } => {
            assert!(
                SsaVerifier::new(&function)
                    .verify(VerifyLevel::Full)
                    .is_empty()
            );
            Ok(function
                .iter_instructions()
                .find_map(|(_, _, instruction)| match instruction.op() {
                    SsaOp::Call(call) => Some(call.callee.clone()),
                    _ => None,
                }))
        }
        ResidualRewrite::Unchanged => Ok(None),
        ResidualRewrite::Refused(reason) => Err(Error::new(format!("refused: {reason:?}"))),
    }
}

/// Every visit reaching one method makes the call direct to it.
#[test]
fn one_executed_target_becomes_a_direct_call() -> Result<()> {
    assert_eq!(rewritten_callee(0x100, 0x100)?, Some(Callee::Direct(7)));
    Ok(())
}

/// **A direct call that entered another method than it names is stated as a
/// call to that method.** The code at the address it names was written
/// since, and what ran is the version recovered from it; a direct call that
/// entered the method it names is left as it is.
#[test]
fn a_direct_call_entering_another_method_names_it() -> Result<()> {
    assert_eq!(rewritten(&direct_root(5)?)?, Some(Callee::Direct(7)));
    assert!(
        rewritten(&direct_root(8)?)?.is_none_or(|callee| callee == Callee::Direct(8)),
        "the call entered what it names"
    );
    Ok(())
}

/// Visits reaching two methods, or one reaching nothing, leave it indirect.
#[test]
fn differing_or_unresolved_targets_stay_indirect() -> Result<()> {
    for (first, second) in [(0x100, 0x200), (0x100, 0x300)] {
        let callee = rewritten_callee(first, second)?;
        assert!(
            callee
                .as_ref()
                .is_none_or(|callee| matches!(callee, Callee::Indirect { .. })),
            "{first:#x}/{second:#x}: {callee:?}"
        );
    }
    Ok(())
}

/// Bodies for methods 7 and 8, each returning 42, and every transfer the
/// execution offers it, with whether its target was computed.
struct Bodies {
    callee: SsaFunction<MockTarget>,
    offered: RefCell<Vec<(u32, bool)>>,
}

impl CallResolver<MockTarget> for Bodies {
    fn method_at_call(
        &self,
        _: CallSite<'_, MockTarget>,
        address: Address,
        _: CodeMemory<'_>,
    ) -> Option<u32> {
        (address.image_address()? == 0x100).then_some(7)
    }

    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        matches!(*method, 7 | 8).then_some(&self.callee)
    }
}

impl ProcessEnvironment<MockTarget> for Bodies {}

impl CodeRelifter<MockTarget> for Bodies {
    fn observes_code_transfer(&self, _: Option<&u32>, to: &u32, computed: bool) -> bool {
        self.offered.borrow_mut().push((*to, computed));
        true
    }
}

/// **A transfer through a computed target is offered as computed; one the
/// call names is not.** The root calls method 8 directly, then method 7
/// through a pointer it computed.
#[test]
fn a_computed_call_target_is_offered_as_computed() -> Result<()> {
    let mut callee = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    callee.in_block(0, |block| {
        let value = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(42))?;
        block.ret(Some(value))
    })?;
    let mut root = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    root.in_block(0, |block| {
        block.call(
            SsaDefSpec::tmp(MockType::I64),
            Callee::Direct(8),
            Vec::new(),
        )?;
        let target =
            block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x100))?;
        let result = block.call(
            SsaDefSpec::tmp(MockType::I64),
            Callee::Indirect {
                fptr: target,
                signature: 0,
            },
            Vec::new(),
        )?;
        block.ret(Some(result))
    })?;
    let root = root.finish_verified(VerifyLevel::Full)?;
    let host = Bodies {
        callee: callee.finish_verified(VerifyLevel::Full)?,
        offered: RefCell::new(Vec::new()),
    };
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context)
        .with_host(&host)
        .with_code_transfers(8)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(*host.offered.borrow(), vec![(8, false), (7, true)]);
    assert_eq!(facts.code_transfers().len(), 2);
    // The path called method 8 first, then method 7.
    let [direct, computed] = facts.code_transfers() else {
        return Err(Error::new("two transfers"));
    };
    let entered = |transfer: &CodeTransfer| {
        facts
            .body_methods()
            .get(transfer.to_body)
            .copied()
            .flatten()
    };
    let (eight, seven) = if entered(direct) == Some(8) {
        (*direct, *computed)
    } else {
        (*computed, *direct)
    };
    let order = facts.code_transfer_order();
    assert_eq!(order.first, BTreeSet::from([eight]));
    assert_eq!(
        order.after,
        BTreeMap::from([(seven, BTreeSet::from([eight]))])
    );
    Ok(())
}

/// **Each transfer records the ones its paths took just before it.** The
/// root calls method 8 on one path and method 7 on the other, then method 8
/// where they meet: that call follows each, and each is a path's first.
#[test]
fn a_transfer_records_the_ones_each_path_took_before_it() -> Result<()> {
    let mut callee = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    callee.in_block(0, |block| {
        let value = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(42))?;
        block.ret(Some(value))
    })?;
    let mut root = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let condition = root.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I1,
    );
    root.in_block(0, |block| block.branch(condition, 1, 2))?;
    for (index, method) in [(1, 8), (2, 7)] {
        root.in_block(index, |block| {
            block.call(
                SsaDefSpec::tmp(MockType::I64),
                Callee::Direct(method),
                Vec::new(),
            )?;
            block.jump(3)
        })?;
    }
    root.in_block(3, |block| {
        let result = block.call(
            SsaDefSpec::tmp(MockType::I64),
            Callee::Direct(8),
            Vec::new(),
        )?;
        block.ret(Some(result))
    })?;
    let root = root.finish_verified(VerifyLevel::Full)?;
    let host = Bodies {
        callee: callee.finish_verified(VerifyLevel::Full)?,
        offered: RefCell::new(Vec::new()),
    };
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context)
        .with_host(&host)
        .with_code_transfers(8)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    let at = |block: usize| {
        facts
            .code_transfers()
            .iter()
            .copied()
            .find(|transfer| transfer.from_body == 0 && transfer.block == block)
            .ok_or_else(|| Error::new(format!("a transfer at block {block}")))
    };
    let (first, second, met) = (at(1)?, at(2)?, at(3)?);
    let order = facts.code_transfer_order();
    assert_eq!(order.first, BTreeSet::from([first, second]));
    assert_eq!(
        order.after,
        BTreeMap::from([(met, BTreeSet::from([first, second]))])
    );
    Ok(())
}

/// **A transfer after paths met is the first of a path that took none.**
/// The root calls method 7 on one way and nothing on the other, each way
/// defining its own number, then where they meet calls method 8 with the
/// number either brought: the paths join, and the call where they meet
/// follows the call of method 7 on one path, and is the first of the other
/// all the same, whichever way the run takes first.
#[test]
fn a_transfer_after_paths_met_is_the_first_of_one_that_took_none() -> Result<()> {
    for (taken_way, none_way) in [(1, 2), (2, 1)] {
        let mut callee = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        callee.in_block(0, |block| {
            let value = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(42))?;
            block.ret(Some(value))
        })?;
        let mut root = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let condition = root.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I1,
        );
        root.in_block(0, |block| block.branch(condition, 1, 2))?;
        let met = root.in_block(3, |block| block.empty_phi(SsaDefSpec::tmp(MockType::I64)))?;
        let one = root.in_block(taken_way, |block| {
            block.call(
                SsaDefSpec::tmp(MockType::I64),
                Callee::Direct(7),
                Vec::new(),
            )?;
            let one = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(1))?;
            block.jump(3)?;
            Ok(one)
        })?;
        let two = root.in_block(none_way, |block| {
            let two = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(2))?;
            block.jump(3)?;
            Ok(two)
        })?;
        root.add_phi_operand(3, met, taken_way, one)?;
        root.add_phi_operand(3, met, none_way, two)?;
        root.in_block(3, |block| {
            let result =
                block.call(SsaDefSpec::tmp(MockType::I64), Callee::Direct(8), vec![met])?;
            block.ret(Some(result))
        })?;
        let root = root.finish_verified(VerifyLevel::Full)?;
        let host = Bodies {
            callee: callee.finish_verified(VerifyLevel::Full)?,
            offered: RefCell::new(Vec::new()),
        };
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&root, &context)
            .with_host(&host)
            .with_code_transfers(8)
            .run();
        assert!(facts.is_complete(), "{:?}", facts.completion());
        let at = |block: usize| {
            facts
                .code_transfers()
                .iter()
                .copied()
                .find(|transfer| transfer.from_body == 0 && transfer.block == block)
                .ok_or_else(|| Error::new(format!("a transfer at block {block}")))
        };
        let (taken, met) = (at(taken_way)?, at(3)?);
        let order = facts.code_transfer_order();
        assert_eq!(order.first, BTreeSet::from([taken, met]));
        assert_eq!(
            order.after,
            BTreeMap::from([(met, BTreeSet::from([taken]))])
        );
    }
    Ok(())
}

/// Method 8's code lies at `0x500`, a byte the program writes.
struct Written {
    callee: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for Written {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        (*method == 8).then_some(&self.callee)
    }
}

impl ProcessEnvironment<MockTarget> for Written {}

impl CodeRelifter<MockTarget> for Written {
    fn observes_code_transfer(&self, _: Option<&u32>, _: &u32, _: bool) -> bool {
        true
    }

    fn code_spans(&self, method: &u32) -> Vec<(Address, usize)> {
        if *method == 8 {
            vec![(Address::new(Root::Symbol, 0x500, PointerSize::Bit64), 1)]
        } else {
            Vec::new()
        }
    }
}

/// **A transfer into written code names the instructions that wrote it.**
/// The root stores the byte method 8's code lies at, then calls it: the
/// call's transfer names that store. Code no instruction wrote names none.
#[test]
fn a_transfer_into_written_code_names_its_writers() -> Result<()> {
    for written in [true, false] {
        let mut callee = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        callee.in_block(0, |block| {
            let value = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(42))?;
            block.ret(Some(value))
        })?;
        let mut root = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        // The store is the block's third instruction, after its two
        // constants.
        let store = written.then_some(2);
        root.in_block(0, |block| {
            let at =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x500))?;
            let byte = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(0xc3))?;
            if written {
                block.store_indirect(at, byte, MockType::U8)?;
            }
            let result = block.call(
                SsaDefSpec::tmp(MockType::I64),
                Callee::Direct(8),
                Vec::new(),
            )?;
            block.ret(Some(result))
        })?;
        let root = root.finish_verified(VerifyLevel::Full)?;
        let host = Written {
            callee: callee.finish_verified(VerifyLevel::Full)?,
        };
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&root, &context)
            .with_host(&host)
            .with_code_transfers(8)
            .run();
        assert!(facts.is_complete(), "{:?}", facts.completion());
        let [transfer] = facts.code_transfers() else {
            return Err(Error::new("one transfer"));
        };
        let expected: BTreeMap<CodeTransfer, BTreeSet<WriteSite>> = store
            .map(|instruction| {
                (
                    *transfer,
                    BTreeSet::from([WriteSite {
                        body: 0,
                        block: 0,
                        instruction,
                    }]),
                )
            })
            .into_iter()
            .collect();
        assert_eq!(
            *facts.code_transfer_writers(),
            expected,
            "written={written}"
        );
    }
    Ok(())
}

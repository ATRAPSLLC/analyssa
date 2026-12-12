//! Source branches preserve physical state without introducing a language call.

use std::{cell::Cell, result::Result as StdResult, sync::Arc, thread};

use analyssa::{
    Result,
    analysis::{
        VerifyLevel,
        budget::{Budget, WorkBudget},
        context::AnalysisContext,
        execution::{
            BranchContinuation, BranchSite, CallModel, CallResolver, CallSite, CodeMemory,
            CodeRelifter, Completion, ContinuationBinding, MemoryRefusal, ModelCall,
            ProcessEnvironment, ReturnBinding, StaticExecution, Value,
        },
    },
    ir::{
        CallData, CallEffects, CallTermination, Callee, ConstValue, SsaOp, SsaVarId, VectorConst,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        variable::{DefSite, VariableOrigin, VariableRole},
    },
    target::Endianness,
    testing::{MACHINE, MockTarget, MockType},
};

type Function = SsaFunction<MockTarget>;

struct Allocate;

impl CallModel<MockTarget> for Allocate {
    fn call(&self, call: &mut ModelCall<'_, MockTarget>) {
        let address = call.allocate_block(Some(8), false, None);
        call.return_value(Value::Addr(address));
    }
}

fn input(builder: &mut SsaFunctionBuilder<MockTarget>, ty: MockType) -> SsaVarId {
    builder
        .function_mut()
        .create_variable(VariableOrigin::EntryLiveIn, 0, DefSite::entry(), ty)
}

fn stack(builder: &mut SsaFunctionBuilder<MockTarget>) -> Result<SsaVarId> {
    let id = input(builder, MockType::Ptr);
    builder
        .function_mut()
        .variable_mut(id)
        .expect("the test fixture holds")
        .set_role(VariableRole::EntryStackPointer);
    Ok(id)
}

struct First {
    function: Function,
    slot: SsaVarId,
    heap: SsaVarId,
    marker: SsaVarId,
}

fn first() -> Result<First> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let sp = stack(&mut builder)?;
    let (slot, heap, marker) = builder.in_block(0, |block| {
        let marker = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(40))?;
        let slot = block.emit_def(SsaDefSpec::tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
            dest,
            base: sp,
            index: None,
            stride: 1,
            offset: -8,
            result_type: MockType::Ptr,
        })?;
        block.store_indirect(slot, marker, MockType::I64)?;
        let heap = block.call(SsaDefSpec::tmp(MockType::Ptr), Callee::Direct(7), vec![])?;
        let one = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(1))?;
        block.store_indirect(heap, one, MockType::I64)?;
        let counter =
            block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
        let before = block.load_indirect(SsaDefSpec::tmp(MockType::I64), counter, MockType::I64)?;
        let next = block.add(SsaDefSpec::tmp(MockType::I64), before, one)?;
        block.store_indirect(counter, next, MockType::I64)?;
        let target = block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(200))?;
        block.emit_no_defs(SsaOp::IndirectBranch {
            target,
            resolved_targets: vec![],
            state: Box::default(),
        })?;
        Ok((slot, heap, marker))
    })?;
    Ok(First {
        function: builder.finish_verified(VerifyLevel::Full)?,
        slot,
        heap,
        marker,
    })
}

struct Next {
    function: Arc<Function>,
    slot: SsaVarId,
    heap: SsaVarId,
    float: SsaVarId,
}

fn next() -> Result<Next> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let slot = input(&mut builder, MockType::Ptr);
    let heap = input(&mut builder, MockType::Ptr);
    let float = input(&mut builder, MockType::F64);
    builder.in_block(0, |block| {
        let word = block.load_indirect(SsaDefSpec::tmp(MockType::I64), slot, MockType::I64)?;
        let another = block.call(SsaDefSpec::tmp(MockType::Ptr), Callee::Direct(7), vec![])?;
        let two = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(2))?;
        block.store_indirect(another, two, MockType::I64)?;
        let prior_heap =
            block.load_indirect(SsaDefSpec::tmp(MockType::I64), heap, MockType::I64)?;
        let counter =
            block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
        let count = block.load_indirect(SsaDefSpec::tmp(MockType::I64), counter, MockType::I64)?;
        let sum = block.add(SsaDefSpec::tmp(MockType::I64), word, prior_heap)?;
        let sum = block.add(SsaDefSpec::tmp(MockType::I64), sum, count)?;
        block.ret(Some(sum))
    })?;
    Ok(Next {
        function: Arc::new(builder.finish_verified(VerifyLevel::Full)?),
        slot,
        heap,
        float,
    })
}

fn next_with_missing_pointer() -> Result<Next> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let slot = input(&mut builder, MockType::Ptr);
    let heap = input(&mut builder, MockType::Ptr);
    let float = input(&mut builder, MockType::F64);
    let missing = input(&mut builder, MockType::Ptr);
    builder.in_block(0, |block| {
        let zero = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(0))?;
        block.store_indirect(missing, zero, MockType::I64)?;
        let word = block.load_indirect(SsaDefSpec::tmp(MockType::I64), slot, MockType::I64)?;
        block.ret(Some(word))
    })?;
    Ok(Next {
        function: Arc::new(builder.finish_verified(VerifyLevel::Full)?),
        slot,
        heap,
        float,
    })
}

struct Host {
    first: First,
    next: Next,
    allocate: Allocate,
    owned: bool,
    invalid: u8,
    requests: Cell<usize>,
    cancelled: Cell<bool>,
}

impl CallResolver<MockTarget> for Host {
    fn body(&self, method: &u32) -> Option<&Function> {
        match method {
            100 => Some(&self.first.function),
            200 if !self.owned => Some(&self.next.function),
            _ => None,
        }
    }

    fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
        (*method == 7).then_some(&self.allocate as &dyn CallModel<MockTarget>)
    }

    fn body_return_binding(
        &self,
        _: CallSite<'_, MockTarget>,
        _: &u32,
        _: &Function,
    ) -> ReturnBinding {
        ReturnBinding::Word(64)
    }
}

impl ProcessEnvironment<MockTarget> for Host {}

impl CodeRelifter<MockTarget> for Host {
    fn body_snapshot(
        &self,
        method: &u32,
        _: CodeMemory<'_>,
    ) -> StdResult<Option<Arc<Function>>, MemoryRefusal> {
        Ok((*method == 200 && self.owned).then(|| Arc::clone(&self.next.function)))
    }

    fn branch_continuation(
        &self,
        site: BranchSite<'_, MockTarget>,
        target: &Value<MockTarget>,
        _: CodeMemory<'_>,
    ) -> StdResult<Option<BranchContinuation<MockTarget>>, MemoryRefusal> {
        self.requests.set(self.requests.get().saturating_add(1));
        assert_eq!(site.method, Some(&100));
        assert_eq!(
            target.address().and_then(|address| address.image_address()),
            Some(200)
        );
        if self.invalid == 4 {
            return Err(MemoryRefusal::InstructionSource);
        }
        if self.invalid == 5 {
            self.cancelled.set(true);
        }
        let mut bindings = vec![
            ContinuationBinding {
                from: self.first.slot,
                into: self.next.slot,
                widened: None,
                bit_offset: 0,
            },
            ContinuationBinding {
                from: self.first.heap,
                into: self.next.heap,
                widened: None,
                bit_offset: 0,
            },
        ];
        match self.invalid {
            1 => {
                if let Some(binding) = bindings.first().copied() {
                    bindings.push(binding);
                }
            }
            2 => bindings.push(ContinuationBinding {
                from: self.first.marker,
                into: self.next.float,
                widened: None,
                bit_offset: 0,
            }),
            3 => bindings.push(ContinuationBinding {
                from: SsaVarId::from_index(10000),
                into: self.next.float,
                widened: None,
                bit_offset: 0,
            }),
            _ => {}
        }
        Ok(Some(BranchContinuation {
            method: 200,
            bindings,
            stack: None,
            frame: Vec::new(),
        }))
    }
}

fn host(owned: bool, invalid: u8) -> Result<Host> {
    Ok(Host {
        first: first()?,
        next: if invalid == 6 {
            next_with_missing_pointer()?
        } else {
            next()?
        },
        allocate: Allocate,
        owned,
        invalid,
        requests: Cell::new(0),
        cancelled: Cell::new(false),
    })
}

fn root() -> Result<Function> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    builder.in_block(0, |block| {
        let counter =
            block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
        let zero = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(0))?;
        block.store_indirect(counter, zero, MockType::I64)?;
        let returned = block.call(SsaDefSpec::tmp(MockType::I64), Callee::Direct(100), vec![])?;
        let one = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(1))?;
        let answer = block.add(SsaDefSpec::tmp(MockType::I64), returned, one)?;
        block.ret(Some(answer))
    })?;
    builder.finish_verified(VerifyLevel::Full)
}

#[test]
fn branch_continuations_keep_stack_heap_globals_return_and_depth_without_a_prefix_rerun()
-> Result<()> {
    for owned in [false, true] {
        let host = host(owned, 0)?;
        let weak = Arc::downgrade(&host.next.function);
        let root = root()?;
        let mut machine = MACHINE;
        machine.byte_order = Some(Endianness::Little);
        let context = AnalysisContext::new(machine)
            .with_budget(WorkBudget::DEFAULT.with_limit(Budget::ExecutionDepth, 2));
        let facts = StaticExecution::new(&root, &context)
            .with_host(&host)
            .with_call_observations(&[(0, 3)])
            .run();
        assert_eq!(facts.completion(), Completion::Complete, "owned={owned}");
        assert_eq!(
            facts
                .returned()
                .and_then(Value::constant)
                .and_then(ConstValue::as_i64),
            Some(43)
        );
        assert_eq!(host.requests.get(), 1);
        assert_eq!(
            facts.invocations().len(),
            1,
            "a source branch is not a call observation"
        );
        assert_eq!(
            facts
                .invocations()
                .first()
                .and_then(|call| call.facts.returned())
                .and_then(Value::constant)
                .and_then(ConstValue::as_i64),
            Some(42)
        );
        drop(facts);
        drop(host);
        assert!(weak.upgrade().is_none(), "source body owner released");
    }
    Ok(())
}

#[test]
fn malformed_source_bindings_and_refused_fetches_withhold_the_trial() -> Result<()> {
    for invalid in 1..=4 {
        let host = host(false, invalid)?;
        let root = root()?;
        let mut machine = MACHINE;
        machine.byte_order = Some(Endianness::Little);
        let context = AnalysisContext::new(machine);
        let facts = StaticExecution::new(&root, &context).with_host(&host).run();
        assert!(!facts.is_complete(), "invalid={invalid}");
        assert!(facts.returned().is_none(), "invalid={invalid}");
        assert!(facts.constants().is_empty(), "invalid={invalid}");
        assert!(matches!(
            facts.completion(),
            Completion::UnstableCode
                | Completion::Memory {
                    reason: MemoryRefusal::InstructionSource,
                    ..
                }
        ));
    }
    Ok(())
}

#[test]
fn cancellation_after_source_discovery_withholds_the_trial() -> Result<()> {
    let host = host(false, 5)?;
    let root = root()?;
    let mut machine = MACHINE;
    machine.byte_order = Some(Endianness::Little);
    let context = AnalysisContext::new(machine);
    let cancelled = || host.cancelled.get();
    let facts = StaticExecution::new(&root, &context)
        .with_host(&host)
        .with_cancellation(&cancelled)
        .run();
    assert_eq!(facts.completion(), Completion::Cancelled);
    assert!(facts.returned().is_none());
    Ok(())
}

struct Cycle(Function);

impl CallResolver<MockTarget> for Cycle {
    fn body(&self, _: &u32) -> Option<&Function> {
        Some(&self.0)
    }
}

impl ProcessEnvironment<MockTarget> for Cycle {}

impl CodeRelifter<MockTarget> for Cycle {
    fn branch_continuation(
        &self,
        _: BranchSite<'_, MockTarget>,
        _: &Value<MockTarget>,
        _: CodeMemory<'_>,
    ) -> StdResult<Option<BranchContinuation<MockTarget>>, MemoryRefusal> {
        Ok(Some(BranchContinuation {
            method: 100,
            bindings: vec![],
            stack: None,
            frame: Vec::new(),
        }))
    }
}

/// **A body that continues into itself comes back round at its entry.**
/// Each transfer continues the source at the same depth under a fresh run;
/// with nothing else changed, the path holds at the body's entry the state
/// it held there a transfer before, up to that run, and ends. A body that
/// counts in memory on every transfer never comes back to a state it held,
/// and runs on until the step limit stops it.
#[test]
fn repeated_source_transfers_end_where_their_state_recurs_without_growing_call_depth() -> Result<()>
{
    for counting in [false, true] {
        let mut builder = SsaFunctionBuilder::new(0, 0);
        builder.in_block(0, |block| {
            if counting {
                let counter = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                let count =
                    block.load_indirect(SsaDefSpec::tmp(MockType::I64), counter, MockType::I64)?;
                let one = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(1))?;
                let next = block.add(SsaDefSpec::tmp(MockType::I64), count, one)?;
                block.store_indirect(counter, next, MockType::I64)?;
            }
            let target =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(100))?;
            block.emit_no_defs(SsaOp::IndirectBranch {
                target,
                resolved_targets: vec![],
                state: Box::default(),
            })
        })?;
        let host = Cycle(builder.finish_verified(VerifyLevel::Full)?);
        let context = AnalysisContext::new(MACHINE).with_budget(
            WorkBudget::DEFAULT
                .with_limit(Budget::ExecutionSteps, 32)
                .with_limit(Budget::ExecutionDepth, 1),
        );
        let facts = StaticExecution::new(&host.0, &context)
            .with_method(100)
            .with_host(&host)
            .run();
        if counting {
            assert!(
                matches!(facts.completion(), Completion::Exhausted(exhaustion) if exhaustion.budget == Budget::ExecutionSteps),
                "{:?}",
                facts.completion()
            );
        } else {
            assert!(facts.is_complete(), "{:?}", facts.completion());
        }
        assert!(facts.returned().is_none());
    }
    Ok(())
}

#[test]
fn missing_machine_input_cannot_exclude_an_alias_with_the_preserved_private_stack() -> Result<()> {
    let host = host(false, 6)?;
    let root = root()?;
    let mut machine = MACHINE;
    machine.byte_order = Some(Endianness::Little);
    let context = AnalysisContext::new(machine);
    let facts = StaticExecution::new(&root, &context).with_host(&host).run();
    assert_eq!(facts.completion(), Completion::Complete);
    assert!(
        facts.returned().and_then(Value::constant).is_none(),
        "an omitted register may hold the stack pointer created by the prefix: {:?}",
        facts.returned()
    );
    Ok(())
}

/// A function whose one block calls `callee`, stated never to return, and
/// ends there.
fn never_returning_call(callee: u32) -> Result<Function> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    builder.in_block(0, |block| {
        let counter =
            block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
        let zero = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(0))?;
        block.store_indirect(counter, zero, MockType::I64)?;
        let mut effects = CallEffects::unknown();
        effects.termination = CallTermination::NeverReturns;
        block.emit_no_defs(
            CallData::new(None, Callee::Direct(callee), vec![])
                .with_effects(effects)
                .into(),
        )?;
        block.emit_no_defs(SsaOp::Unreachable)
    })?;
    builder.finish_verified(VerifyLevel::Full)
}

/// A linkage stub's shape: a tail call through the cell 0x20 into the table
/// its caller hands it, which the execution cannot place, as an i386 PIC PLT
/// entry's `jmp *0x20(%ebx)` is.
fn table_stub() -> Result<Function> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let table = input(&mut builder, MockType::Ptr);
    builder.in_block(0, |block| {
        let offset = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(0x20))?;
        let cell = block.add(SsaDefSpec::tmp(MockType::Ptr), table, offset)?;
        let target = block.load_indirect(SsaDefSpec::tmp(MockType::Ptr), cell, MockType::Ptr)?;
        let mut call = CallData::new(
            None,
            Callee::Indirect {
                fptr: target,
                signature: 0,
            },
            vec![],
        );
        call.tail = true;
        block.emit_no_defs(call.into())?;
        block.ret(None)
    })?;
    builder.finish_verified(VerifyLevel::Full)
}

/// A function whose one block calls `callee`, with no statement of how it
/// returns, and returns.
fn ordinary_call(callee: u32) -> Result<Function> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    builder.in_block(0, |block| {
        block.emit_no_defs(CallData::new(None, Callee::Direct(callee), vec![]).into())?;
        block.ret(None)
    })?;
    builder.finish_verified(VerifyLevel::Full)
}

/// The branch-continuation host, with a stub at 400 whose only way out is a
/// never-returning call to the jumping body at 100, an `exit`-like wrapper at
/// 300 whose only way out is a never-returning call to 301, whose code the
/// execution does not know, and a linkage stub at 500 ([`table_stub`]).
struct Stubs {
    inner: Host,
    chain: Function,
    wrapper: Function,
    stub: Function,
}

impl Stubs {
    fn new() -> Result<Self> {
        Ok(Self {
            inner: host(false, 0)?,
            chain: never_returning_call(100)?,
            wrapper: never_returning_call(301)?,
            stub: table_stub()?,
        })
    }
}

impl CallResolver<MockTarget> for Stubs {
    fn body(&self, method: &u32) -> Option<&Function> {
        match method {
            300 => Some(&self.wrapper),
            400 => Some(&self.chain),
            500 => Some(&self.stub),
            _ => self.inner.body(method),
        }
    }

    fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
        self.inner.model(method)
    }

    fn admit_unevaluated_call(&self, _: CallSite<'_, MockTarget>) -> bool {
        false
    }

    fn body_return_binding(
        &self,
        site: CallSite<'_, MockTarget>,
        method: &u32,
        body: &Function,
    ) -> ReturnBinding {
        self.inner.body_return_binding(site, method, body)
    }
}

impl ProcessEnvironment<MockTarget> for Stubs {}

impl CodeRelifter<MockTarget> for Stubs {
    fn body_snapshot(
        &self,
        method: &u32,
        memory: CodeMemory<'_>,
    ) -> StdResult<Option<Arc<Function>>, MemoryRefusal> {
        self.inner.body_snapshot(method, memory)
    }

    fn branch_continuation(
        &self,
        site: BranchSite<'_, MockTarget>,
        target: &Value<MockTarget>,
        memory: CodeMemory<'_>,
    ) -> StdResult<Option<BranchContinuation<MockTarget>>, MemoryRefusal> {
        self.inner.branch_continuation(site, target, memory)
    }
}

/// **A call stated never to return runs its callee where the callee leaves
/// by a jump.** An unpacking stub never returns: it jumps on into the code
/// it wrote. The body at 100 leaves by an indirect branch the host continues
/// at 200, and a call to it, or to the stub at 400 whose only way out is a
/// never-returning call to 100, runs into that branch. The control: an
/// `exit`-like wrapper at 300, whose only way out is a never-returning call
/// to code the execution does not know, still ends the path at the call on
/// its admitted body. Run, its call to 301 would have only the host's word,
/// which this host refuses.
#[test]
fn a_never_returning_call_runs_a_callee_that_leaves_by_a_jump() -> Result<()> {
    for (callee, branches) in [(100, 1), (400, 1), (300, 0)] {
        let host = Stubs::new()?;
        let root = never_returning_call(callee)?;
        let mut machine = MACHINE;
        machine.byte_order = Some(Endianness::Little);
        let context = AnalysisContext::new(machine);
        let facts = StaticExecution::new(&root, &context).with_host(&host).run();
        assert_eq!(facts.completion(), Completion::Complete, "callee={callee}");
        assert_eq!(host.inner.requests.get(), branches, "callee={callee}");
    }
    Ok(())
}

/// **A callee a never-returning call runs leaves as the call was stated to.**
/// A linkage stub's tail call through a cell the execution cannot place goes
/// where the run cannot follow; reached from a call stated never to return,
/// that call's statement still stands on the stub, whose code was admitted as
/// it was entered, so the path ends there as at `exit`. The control: the same
/// stub reached by a call stated nothing of how it returns has only the
/// host's word for its unfollowed tail call, which this host refuses.
#[test]
fn a_tail_call_out_of_a_never_returning_callee_ends_the_path() -> Result<()> {
    for (root, completion) in [
        (never_returning_call(500)?, Completion::Complete),
        (ordinary_call(500)?, Completion::UnevaluatedEffects),
    ] {
        let host = Stubs::new()?;
        let mut machine = MACHINE;
        machine.byte_order = Some(Endianness::Little);
        let context = AnalysisContext::new(machine);
        let facts = StaticExecution::new(&root, &context).with_host(&host).run();
        assert_eq!(facts.completion(), completion);
        assert_eq!(host.inner.requests.get(), 0);
    }
    Ok(())
}

/// A chain of `exit`-like callees, each a never-returning call to the next:
/// one body the host knows at every method below `length`, which
/// [`ExecutionHost::method_for_call`] binds to the method after its caller,
/// the last ending at a call to code the execution does not know. It counts
/// the reads of its bodies' current code.
struct Chain {
    body: Function,
    length: u32,
    snapshots: Cell<usize>,
}

impl CallResolver<MockTarget> for Chain {
    fn body(&self, method: &u32) -> Option<&Function> {
        (*method < self.length).then_some(&self.body)
    }

    fn method_for_call(
        &self,
        site: CallSite<'_, MockTarget>,
        method: &u32,
        _: CodeMemory<'_>,
    ) -> Option<u32> {
        Some(
            site.caller_method
                .map_or(*method, |caller| caller.saturating_add(1)),
        )
    }
}

impl ProcessEnvironment<MockTarget> for Chain {}

impl CodeRelifter<MockTarget> for Chain {
    fn body_snapshot(
        &self,
        _: &u32,
        _: CodeMemory<'_>,
    ) -> StdResult<Option<Arc<Function>>, MemoryRefusal> {
        self.snapshots.set(self.snapshots.get().saturating_add(1));
        Ok(None)
    }
}

/// **Whether a never-returning callee leaves by a jump is read once per
/// callee.** A root calls the same `exit`-like wrapper on both of its paths:
/// the second call reuses the answer the first read from the host's code,
/// and reads the callee's code only to admit the statement that it never
/// returns. A chain of 100,000 such wrappers, each ending at the next, is
/// walked without recursion on a 256 KiB thread, and its root still ends at
/// its first call.
#[test]
fn a_never_returning_callee_is_inspected_once() -> Result<()> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let condition = input(&mut builder, MockType::Bool);
    builder.in_block(0, |block| block.branch(condition, 1, 2))?;
    for path in [1, 2] {
        builder.in_block(path, |block| {
            let mut effects = CallEffects::unknown();
            effects.termination = CallTermination::NeverReturns;
            block.emit_no_defs(
                CallData::new(None, Callee::Direct(0), vec![])
                    .with_effects(effects)
                    .into(),
            )?;
            block.emit_no_defs(SsaOp::Unreachable)
        })?;
    }
    let root = builder.finish_verified(VerifyLevel::Full)?;
    let host = Chain {
        body: never_returning_call(0)?,
        length: 1,
        snapshots: Cell::new(0),
    };
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&root, &context).with_host(&host).run();
    assert_eq!(facts.completion(), Completion::Complete);
    // The first call reads the wrapper's code and its callee's to decide,
    // and the wrapper's again to admit it; the second only to admit it.
    assert_eq!(host.snapshots.get(), 4);

    let chain = thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| -> Result<(Completion, usize)> {
            let host = Chain {
                body: never_returning_call(0)?,
                length: 100_000,
                snapshots: Cell::new(0),
            };
            let root = never_returning_call(0)?;
            let context = AnalysisContext::new(MACHINE);
            let facts = StaticExecution::new(&root, &context).with_host(&host).run();
            Ok((facts.completion(), host.snapshots.get()))
        })
        .expect("the test thread starts")
        .join()
        .expect("the test thread finishes")?;
    assert_eq!(chain.0, Completion::Complete);
    // Every wrapper of the chain and the code past its end is read once, and
    // the first wrapper once more to admit its statement.
    assert_eq!(chain.1, 100_002);
    Ok(())
}

/// A source that leaves `<2, 40>` in one 128-bit register and continues at
/// 200, where the code enters each 64-bit half as a value of its own.
struct Halves {
    first: Function,
    next: Function,
    register: SsaVarId,
    low: SsaVarId,
    high: SsaVarId,
    high_offset: u32,
}

impl CallResolver<MockTarget> for Halves {
    fn body(&self, method: &u32) -> Option<&Function> {
        match method {
            100 => Some(&self.first),
            200 => Some(&self.next),
            _ => None,
        }
    }

    fn body_return_binding(
        &self,
        _: CallSite<'_, MockTarget>,
        _: &u32,
        _: &Function,
    ) -> ReturnBinding {
        ReturnBinding::Word(64)
    }
}

impl ProcessEnvironment<MockTarget> for Halves {}

impl CodeRelifter<MockTarget> for Halves {
    fn branch_continuation(
        &self,
        _: BranchSite<'_, MockTarget>,
        _: &Value<MockTarget>,
        _: CodeMemory<'_>,
    ) -> StdResult<Option<BranchContinuation<MockTarget>>, MemoryRefusal> {
        Ok(Some(BranchContinuation {
            method: 200,
            bindings: vec![
                ContinuationBinding {
                    from: self.register,
                    into: self.low,
                    widened: None,
                    bit_offset: 0,
                },
                ContinuationBinding {
                    from: self.register,
                    into: self.high,
                    widened: None,
                    bit_offset: self.high_offset,
                },
            ],
            stack: None,
            frame: Vec::new(),
        }))
    }
}

fn halves(high_offset: u32) -> Result<Halves> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let register = builder.in_block(0, |block| {
        let register = block.const_value(
            SsaDefSpec::tmp(MockType::V2I64),
            ConstValue::Vector(
                VectorConst::from_lanes(64, vec![2, 40]).expect("the test fixture holds"),
            ),
        )?;
        let target = block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(200))?;
        block.emit_no_defs(SsaOp::IndirectBranch {
            target,
            resolved_targets: vec![],
            state: Box::default(),
        })?;
        Ok(register)
    })?;
    let first = builder.finish_verified(VerifyLevel::Full)?;
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let low = input(&mut builder, MockType::I64);
    let high = input(&mut builder, MockType::I64);
    builder.in_block(0, |block| {
        let sum = block.add(SsaDefSpec::tmp(MockType::I64), low, high)?;
        block.ret(Some(sum))
    })?;
    Ok(Halves {
        first,
        next: builder.finish_verified(VerifyLevel::Full)?,
        register,
        low,
        high,
        high_offset,
    })
}

/// **A continuation reads each view of a register at the bits it begins
/// at.** The code before holds `<2, 40>` in one 128-bit register; the code
/// it continues in enters the low half at bit 0 and the high half at bit 64,
/// and returns their sum, 42. A view stated at an offset no lane begins at,
/// or past the register's end, is no value the code there enters with.
#[test]
fn a_continuation_reads_each_view_of_a_register_at_its_offset() -> Result<()> {
    let mut machine = MACHINE;
    machine.byte_order = Some(Endianness::Little);
    let context = AnalysisContext::new(machine);
    let mut builder = SsaFunctionBuilder::new(0, 0);
    builder.in_block(0, |block| {
        let returned = block.call(SsaDefSpec::tmp(MockType::I64), Callee::Direct(100), vec![])?;
        block.ret(Some(returned))
    })?;
    let root = builder.finish_verified(VerifyLevel::Full)?;
    let host = halves(64)?;
    let facts = StaticExecution::new(&root, &context).with_host(&host).run();
    assert_eq!(facts.completion(), Completion::Complete);
    assert_eq!(
        facts
            .returned()
            .and_then(Value::constant)
            .and_then(ConstValue::as_i64),
        Some(42)
    );
    for offset in [32, 128] {
        let host = halves(offset)?;
        let facts = StaticExecution::new(&root, &context).with_host(&host).run();
        assert_eq!(facts.completion(), Completion::UnstableCode, "at {offset}");
    }
    Ok(())
}

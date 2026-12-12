//! Context-sensitive specialization worklist and block stepper.
//!
//! Drives the partial evaluation of a function (and optionally inlined callees)
//! by maintaining a deterministic worklist of `(SpecKey, residual_block)` pairs.
//! Static operations fold away using [`Scalar`], [`Branches`], and [`Access`];
//! dynamic operations are emitted into [`ResidualBuilder`] with operands
//! remapped and private-stack dynamic values forwarded through [`HybridMemory`].

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    marker::PhantomData,
    mem, ptr,
};

use rustc_hash::FxHashMap;

use crate::{
    analysis::{
        budget::Budget,
        cache::FunctionAnalyses,
        context::AnalysisContext,
        defuse::DefUseIndex,
        execution::{
            Address, CallSite, CodeMemory, ExecutionHost, ParameterBindings, Placement,
            ReturnBinding, Root, Value,
            access::Access,
            body::{ExecutorCodeMemory, SourceBody},
            branch::{Branches, Decision},
            host::{CallBinding, ExecutorParameters, ParameterSource},
            inputs::InputIndex,
            memory::Memory,
            scalar::Scalar,
            specialize::{
                SpecializationConfig, SpecializationMetrics, SpecializationRefusal,
                context::{
                    CallFrameKey, Demoted, GeneralizeTarget, GeneralizeTier, SpecKey, ValueTracker,
                },
                domain::{
                    CellKey, HybridMemory, PendingStatic, ResidualCell, SpecValue, StaticAtom,
                },
                emit::{BlockPhis, EmitError, ResidualBuilder},
            },
            types::{OperationLayout, TypeLayouts},
        },
    },
    bitset::BitSet,
    interrupt::{Interrupt, Probe},
    ir::{
        CallData,
        block::SsaBlock,
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{AccessQualifiers, Callee, SsaEffectKind, SsaOp},
        value::ConstValue,
        variable::{SsaVarId, SsaVariable, VariableOrigin},
    },
    pointer::PointerSize,
    target::Target,
};

/// Verified payload produced when a specialization attempt completes.
pub struct DoneOutcome<T: Target> {
    /// The verified residual function.
    pub function: SsaFunction<T>,
    /// Mapping from kept source entry inputs to residual entry inputs.
    pub kept_inputs: Vec<(SsaVarId, SsaVarId)>,
    /// Structural metrics comparing source and residual graphs.
    pub metrics: SpecializationMetrics,
    /// Source bodies entered during specialization.
    pub entered_bodies: Vec<Option<T::MethodRef>>,
}

/// Inputs supplied to one transactional specialization attempt.
pub struct DriverInput<'a, 'c, T: Target> {
    /// Root function being specialized.
    pub root: &'a SsaFunction<T>,
    /// Optional host identity for `root`.
    pub method: Option<T::MethodRef>,
    /// Analysis context carrying machine semantics, image, budgets, and interrupt.
    pub context: &'a AnalysisContext<'a>,
    /// Host supplying callees, ABI bindings, and stability checks.
    pub host: &'a dyn ExecutionHost<T>,
    /// Specialization policy configuration.
    pub config: SpecializationConfig,
    /// Entry-argument static bindings.
    pub entry_bindings: &'a BTreeMap<SsaVarId, Value<T>>,
    /// Initial pre-seeded static memory.
    pub initial_memory: Memory,
    /// Pre-seeded symbolic constants for `Root::Symbol` addresses.
    pub symbol_constants: &'a BTreeMap<Address, (ConstValue<T>, T::Type)>,
    /// Locations demoted from static to dynamic by prior rounds.
    pub demoted: &'c Demoted,
    /// Cumulative steps already charged across generalization restarts.
    pub prior_steps: usize,
    /// Precomputed body analyses reused across generalization restarts.
    pub body_cache: &'c mut BodyCache<'a, T>,
}

/// Persistent cache of precomputed [`BodyInfo`] entries reused across
/// generalization restarts for the same specialization invocation.
pub struct BodyCache<'a, T: Target> {
    bodies: Vec<BodyInfo<'a, T>>,
}

impl<'a, T: Target> Default for BodyCache<'a, T> {
    fn default() -> Self {
        Self { bodies: Vec::new() }
    }
}

/// Result of one transactional specialization attempt (before a possible
/// generalization restart).
pub enum AttemptOutcome<T: Target> {
    /// Specialization finished and passed full SSA verification.
    Done(Box<DoneOutcome<T>>),
    /// A source block exceeded `Budget::SpecContextsPerBlock`; restart with
    /// this newly generalized location added to [`Demoted`].
    Generalize {
        /// Source body index.
        body: usize,
        /// Source block index.
        block: usize,
        /// Variable or memory cell to demote from static to dynamic.
        target: GeneralizeTarget,
        /// Steps consumed so far across restarts.
        steps: usize,
    },
    /// Specialization stopped and rolled back cleanly.
    Refused(SpecializationRefusal),
}

/// Stack-slot coordinate relative to either the unaligned entry stack pointer
/// or a power-of-two realigned frame base (`and rsp, -16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StackSlotBase {
    /// Offset directly relative to `Root::Stack` or `Root::StackFrame(_)`.
    Unaligned,
    /// Offset relative to `Root::StackAligned { at, bits, .. }`.
    Aligned {
        /// Stack offset before alignment.
        at: i64,
        /// Number of cleared low alignment bits.
        bits: u8,
    },
}

/// Precomputed per-body facts shared across every specialized context of that body.
struct BodyInfo<'a, T: Target> {
    /// Immutable SSA body.
    body: SourceBody<'a, T>,
    /// Host method identity, if known.
    method: Option<T::MethodRef>,
    /// Cached numeric type layouts.
    layouts: TypeLayouts<'a, T>,
    /// Exact SSA variables live-in at each source block (excluding the block's
    /// own phi results).
    live_in: Vec<BTreeSet<SsaVarId>>,
    /// SSA variables that feed a control dispatcher (`Switch`, `IndirectBranch`,
    /// indirect `Call`), generalized only as a last resort.
    dispatch_vars: BTreeSet<SsaVarId>,
    /// SSA variables that feed memory address arithmetic (e.g. VM `sp`),
    /// generalized after pure data variables.
    address_vars: BTreeSet<SsaVarId>,
    /// Private stack slots loaded into `dispatch_vars` (e.g. `-O0` `pc` slot).
    dispatch_stack_slots: BTreeSet<(StackSlotBase, i64)>,
    /// Private stack slots loaded into `address_vars` (e.g. `-O0` `sp` slot).
    address_stack_slots: BTreeSet<(StackSlotBase, i64)>,
}

impl<'a, T: Target> BodyInfo<'a, T> {
    /// Builds cached layouts, SSA variable liveness, and generalization tiers
    /// for `body`.
    fn new(
        body: SourceBody<'a, T>,
        method: Option<T::MethodRef>,
        context: &AnalysisContext<'_>,
    ) -> Result<Self, SpecializationRefusal> {
        let probe = Probe::of(context.interrupt());
        let live_in = compute_ssa_live_in(&body, probe)?;
        let layouts = TypeLayouts::of_body(body.clone(), context.machine().ptr_size);
        let (dispatch_vars, address_vars, dispatch_stack_slots, address_stack_slots) =
            classify_generalize_tiers(&body, probe)?;
        Ok(Self {
            body,
            method,
            layouts,
            live_in,
            dispatch_vars,
            address_vars,
            dispatch_stack_slots,
            address_stack_slots,
        })
    }

    /// Returns the generalization priority tier for `target` within this body.
    fn tier_of(&self, target: &GeneralizeTarget) -> GeneralizeTier {
        match target {
            GeneralizeTarget::Var(var) => {
                if self.dispatch_vars.contains(var) {
                    GeneralizeTier::Dispatch
                } else if self.address_vars.contains(var) {
                    GeneralizeTier::Address
                } else {
                    GeneralizeTier::Data
                }
            }
            GeneralizeTarget::Mem(cell) => {
                let base = match cell.address.root() {
                    Root::Stack | Root::StackFrame(_) => Some(StackSlotBase::Unaligned),
                    Root::StackAligned { at, bits, .. } => {
                        Some(StackSlotBase::Aligned { at, bits })
                    }
                    _ => None,
                };
                if let Some(base) = base {
                    let slot = (base, cell.address.offset());
                    if self.dispatch_stack_slots.contains(&slot) {
                        return GeneralizeTier::Dispatch;
                    }
                    if self.address_stack_slots.contains(&slot) {
                        return GeneralizeTier::Address;
                    }
                }
                GeneralizeTier::Data
            }
        }
    }
}

/// One suspended caller activation on the inline-specialization call stack.
#[derive(Debug, Clone)]
struct ActiveFrame<T: Target> {
    /// Call-site identity included in `SpecKey::call_stack`.
    key: CallFrameKey,
    /// Block in the caller to resume after the callee returns.
    resume_block: usize,
    /// Instruction index immediately following the call in `resume_block`.
    resume_instr: usize,
    /// Call destination variable in the caller, if any.
    call_dest: Option<SsaVarId>,
    /// Return contract governing how the callee's return maps into `call_dest`.
    return_binding: ReturnBinding,
    /// Monotonic stack-frame identifier allocated for this inlined call's
    /// private `Root::StackFrame(id)`, purged from hybrid memory on return.
    frame_id: Option<u32>,
    /// Caller's live SSA variable environment at the call site.
    caller_env: BTreeMap<SsaVarId, SpecValue<T>>,
}

/// One queued residual block awaiting interpretation.
struct WorkItem<T: Target> {
    /// Residual block id already allocated in `builder`.
    res_block: usize,
    /// Source body index.
    body: usize,
    /// Source block index.
    block: usize,
    /// Starting instruction index inside `block` (0 on normal block entry,
    /// non-zero when resuming after an inlined call).
    start_instr: usize,
    /// Suspended caller activations above this activation.
    frames: Vec<ActiveFrame<T>>,
    /// Current SSA variable environment for `body`.
    env: BTreeMap<SsaVarId, SpecValue<T>>,
    /// Current hybrid memory state.
    memory: HybridMemory<T>,
}

/// One prepared outgoing transition to a target `(body, block)`.
struct PreparedEdge<T: Target> {
    /// Residual block id of the target context.
    target_res_block: usize,
    /// Residual block id that actually transfers to `target_res_block` (either
    /// the source block or a freshly created edge block if edge-local
    /// materializations were required).
    edge_block: usize,
    /// Incoming phi values for `target_res_block`'s dynamic variables.
    incoming_vars: Vec<SsaVarId>,
    /// Incoming phi values for `target_res_block`'s dynamic memory cells.
    incoming_cells: Vec<SsaVarId>,
    /// Residual block phi descriptors of `target_res_block`.
    target_phis: BlockPhis,
    /// Marker to tie generic parameter cleanly.
    _marker: PhantomData<T>,
}

/// Executes one transactional specialization pass under `demoted`.
pub struct Driver<'a, 'c, T: Target> {
    /// Context supplying machine semantics, image, budgets, and interrupt.
    context: &'a AnalysisContext<'a>,
    /// Host supplying callee bodies, models, address resolution, and ABI bindings.
    host: &'a dyn ExecutionHost<T>,
    /// Specialization configuration.
    config: SpecializationConfig,
    /// Locations demoted from static to dynamic by prior generalization rounds.
    demoted: &'c Demoted,
    /// Cached source bodies (index 0 is always the root function).
    bodies: &'c mut Vec<BodyInfo<'a, T>>,
    /// Transactional residual SSA builder.
    builder: ResidualBuilder<'a, T>,
    /// Structural map from `SpecKey` to its allocated residual block phis.
    contexts: FxHashMap<SpecKey<T>, BlockPhis>,
    /// Deterministic FIFO queue of residual blocks to step.
    worklist: VecDeque<WorkItem<T>>,
    /// Per-block finite value-set tracker for generalization.
    tracker: ValueTracker<T>,
    /// Cumulative abstract steps executed.
    steps: usize,
    /// Monotonic counter allocating unique `Root::StackFrame` ids per inlined call.
    next_frame_id: u32,
    /// Original metrics snapshot.
    original_blocks: usize,
    /// Original instruction count.
    original_ops: usize,
    /// Original dispatch count.
    original_dispatches: usize,
}

impl<'a, 'c, T: Target> Driver<'a, 'c, T> {
    /// Runs one specialization attempt from `input`.
    pub fn run(input: DriverInput<'a, 'c, T>) -> AttemptOutcome<T> {
        let DriverInput {
            root,
            method,
            context,
            host,
            config,
            entry_bindings,
            initial_memory,
            symbol_constants,
            demoted,
            prior_steps,
            body_cache,
        } = input;
        if root.block_count() == 0 {
            return AttemptOutcome::Refused(SpecializationRefusal::EmptyFunction);
        }
        if root.has_exception_handlers() && !config.allow_exception_handlers {
            return AttemptOutcome::Refused(SpecializationRefusal::UnsupportedExceptionHandlers);
        }
        if !host.code_is_stable(root, method.as_ref()) {
            return AttemptOutcome::Refused(SpecializationRefusal::UnstableCode);
        }

        let budget = context.budget();
        let original_blocks = root.block_count();
        let original_ops = count_ops(root);
        let original_dispatches = count_dispatches(root, context);

        if body_cache.bodies.is_empty() {
            match BodyInfo::new(SourceBody::Borrowed(root), method, context) {
                Ok(root_info) => body_cache.bodies.push(root_info),
                Err(refusal) => return AttemptOutcome::Refused(refusal),
            }
        }
        let mut builder = ResidualBuilder::new(root, context);
        for (&addr, (constant, ty)) in symbol_constants {
            builder.record_symbol(addr, constant.clone(), ty.clone());
        }
        let per_block_limit = budget.limit(Budget::SpecContextsPerBlock).max(1);

        let mut driver = Self {
            context,
            host,
            config,
            demoted,
            bodies: &mut body_cache.bodies,
            builder,
            contexts: FxHashMap::default(),
            worklist: VecDeque::new(),
            tracker: ValueTracker::new(per_block_limit),
            steps: prior_steps,
            next_frame_id: 1,
            original_blocks,
            original_ops,
            original_dispatches,
        };

        if let Err(outcome) = driver.seed_entry(entry_bindings, initial_memory) {
            return outcome;
        }

        while let Some(item) = driver.worklist.pop_front() {
            if driver.context.interrupt().interrupted() {
                return AttemptOutcome::Refused(SpecializationRefusal::Cancelled);
            }
            if let Err(outcome) = driver.step_work_item(item) {
                return outcome;
            }
        }

        let contexts_created = driver.contexts.len();
        let steps = driver.steps;
        let entered_bodies: Vec<Option<T::MethodRef>> =
            driver.bodies.iter().map(|b| b.method.clone()).collect();
        let kept_inputs = driver.builder.kept_inputs().to_vec();
        let generalizations = driver.demoted.count();
        let original_blocks = driver.original_blocks;
        let original_ops = driver.original_ops;
        let original_dispatches = driver.original_dispatches;

        match driver.builder.finish() {
            Ok(Ok(function)) => {
                let metrics = SpecializationMetrics {
                    original_blocks,
                    original_ops,
                    original_dispatches,
                    residual_blocks: function.block_count(),
                    residual_ops: count_ops(&function),
                    residual_dispatches: count_dispatches(&function, driver.context),
                    contexts_created,
                    generalizations,
                    steps,
                };
                AttemptOutcome::Done(Box::new(DoneOutcome {
                    function,
                    kept_inputs,
                    metrics,
                    entered_bodies,
                }))
            }
            Ok(Err(())) => AttemptOutcome::Refused(SpecializationRefusal::VerificationFailed),
            Err(err) => AttemptOutcome::Refused(refusal_from_emit(err)),
        }
    }

    /// Creates the predecessor-free residual entry block `R_0`, populates entry
    /// inputs (keeping dynamic parameters and stack pointer while binding static
    /// inputs), and queues the initial context for source block 0.
    fn seed_entry(
        &mut self,
        entry_bindings: &BTreeMap<SsaVarId, Value<T>>,
        initial_memory: Memory,
    ) -> Result<(), AttemptOutcome<T>> {
        let entry_pre = self
            .builder
            .alloc_block()
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;

        let root_body = self.bodies.first().ok_or(AttemptOutcome::Refused(
            SpecializationRefusal::EmptyFunction,
        ))?;
        let root_fn = root_body.body.clone();
        let entry_sp = root_fn.entry_stack_pointer();

        // Collect host-attested root entry values (e.g. loader GP register).
        let mut combined_bindings = entry_bindings.clone();
        for (var, val) in self
            .host
            .root_entry_values(&root_fn, root_body.method.as_ref())
        {
            combined_bindings.entry(var).or_insert(val);
        }

        let mut env: BTreeMap<SsaVarId, SpecValue<T>> = BTreeMap::new();
        for variable in root_fn.variables() {
            if !is_entry_definition(&root_fn, variable) {
                continue;
            }
            let var_id = variable.id();
            let is_sp = entry_sp == Some(var_id);
            if is_sp {
                let res_sp = self
                    .builder
                    .add_entry_input(&root_fn, var_id, true)
                    .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                let sp_addr = Address::new(Root::Stack, 0, self.context.machine().ptr_size);
                env.insert(
                    var_id,
                    SpecValue::static_with_residual(Value::Addr(sp_addr), res_sp),
                );
                continue;
            }
            if let Some(bound) = combined_bindings.get(&var_id)
                && StaticAtom::from_value(bound).is_some()
            {
                env.insert(var_id, SpecValue::static_value(bound.clone()));
                continue;
            }
            let res_var = self
                .builder
                .add_entry_input(&root_fn, var_id, false)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            let refined = combined_bindings
                .get(&var_id)
                .cloned()
                .unwrap_or(Value::Unknown);
            env.insert(var_id, SpecValue::dynamic_refined(res_var, refined));
        }

        let mut memory = HybridMemory::new(initial_memory);
        let prepared =
            self.prepare_transition(entry_pre, 0, 0, None, &[], &env, &mut memory, false)?;
        self.builder
            .wire_phi_edge(
                prepared.edge_block,
                &prepared.target_phis,
                &prepared.incoming_vars,
                &prepared.incoming_cells,
            )
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        self.builder
            .emit_jump(
                prepared.edge_block,
                prepared.target_res_block,
                T::synthetic_instruction(),
            )
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        Ok(())
    }

    /// Executes one queued residual block up to its terminator or inlined call.
    fn step_work_item(&mut self, mut item: WorkItem<T>) -> Result<(), AttemptOutcome<T>> {
        loop {
            let body_idx = item.body;
            let block_idx = item.block;
            let source_fn = self
                .bodies
                .get(body_idx)
                .ok_or(AttemptOutcome::Refused(
                    SpecializationRefusal::EmptyFunction,
                ))?
                .body
                .clone();
            let block = source_fn.block(block_idx).ok_or(AttemptOutcome::Refused(
                SpecializationRefusal::EmptyFunction,
            ))?;
            let instrs = block.instructions();
            let term_index = block
                .control_terminator()
                .and_then(|_| instrs.len().checked_sub(1));

            let mut resumed_inlined_call = false;
            let mut idx = item.start_instr;
            while idx < instrs.len() {
                if Some(idx) == term_index {
                    break;
                }
                self.charge_step()?;
                let Some(instr) = instrs.get(idx) else {
                    break;
                };

                if let Some(call_data) = instr.op().as_call()
                    && !call_data.tail
                {
                    if let Some(next_item) =
                        self.try_inline_call(&source_fn, &mut item, idx, instr, call_data)?
                    {
                        item = next_item;
                        resumed_inlined_call = true;
                        break;
                    }
                    self.emit_non_inlined_call(&source_fn, &mut item, instr, call_data)?;
                    idx = idx.saturating_add(1);
                    continue;
                }

                self.step_instruction(&source_fn, &mut item, idx, instr)?;
                idx = idx.saturating_add(1);
            }

            if resumed_inlined_call {
                continue;
            }

            // Now handle the block's terminator (or fallthrough if none).
            self.charge_step()?;
            if let Some(next_item) = self.step_terminator(&source_fn, block, &mut item)? {
                item = next_item;
                continue;
            }
            return Ok(());
        }
    }

    /// Interprets one non-call, non-terminator instruction in `item`.
    fn step_instruction(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &mut WorkItem<T>,
        instr_idx: usize,
        instr: &SsaInstruction<T>,
    ) -> Result<(), AttemptOutcome<T>> {
        let op = instr.op();
        match op {
            SsaOp::Nop => Ok(()),
            SsaOp::Const { dest, value } => {
                let val = if let ConstValue::Symbol(symbol) = value
                    && let Some(addr) =
                        T::execution_address(symbol, self.context.machine().ptr_size)
                {
                    if let Some(var_info) = source_fn.variable(*dest) {
                        self.builder.record_symbol(
                            addr,
                            value.clone(),
                            var_info.var_type().clone(),
                        );
                    }
                    Value::Addr(addr)
                } else {
                    Value::Const(value.clone())
                };
                item.env.insert(*dest, SpecValue::static_value(val));
                Ok(())
            }
            SsaOp::Copy { dest, src } => {
                if let Some(val) = item.env.get(src).cloned() {
                    item.env.insert(*dest, val);
                } else {
                    self.emit_generic_op(source_fn, item, instr)?;
                }
                Ok(())
            }
            SsaOp::LoadIndirect {
                dest,
                addr,
                value_type,
                access: qualifiers,
            } => self.step_load(
                source_fn,
                item,
                instr,
                *dest,
                *addr,
                value_type,
                *qualifiers,
            ),
            SsaOp::StoreIndirect {
                addr,
                value,
                value_type,
                access: qualifiers,
            } => self.step_store(
                source_fn,
                item,
                instr,
                *addr,
                *value,
                value_type,
                *qualifiers,
            ),
            _ => {
                let effects = op.effects();
                if matches!(effects.kind, SsaEffectKind::Pure) {
                    return self.step_pure(source_fn, item, instr_idx, instr);
                }
                if effects.writes_memory() || matches!(effects.kind, SsaEffectKind::Opaque) {
                    let flushes = item.memory.invalidate_aliasing(None);
                    self.builder
                        .emit_flushes(item.res_block, flushes)
                        .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                }
                self.emit_generic_op(source_fn, item, instr)
            }
        }
    }

    /// Evaluates a pure instruction with [`Scalar`], folding it away when all
    /// outputs are statically concrete, or emitting it with refined dynamic
    /// results otherwise.
    fn step_pure(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &mut WorkItem<T>,
        instr_idx: usize,
        instr: &SsaInstruction<T>,
    ) -> Result<(), AttemptOutcome<T>> {
        let op = instr.op();
        let body_info = self.bodies.get(item.body).ok_or(AttemptOutcome::Refused(
            SpecializationRefusal::EmptyFunction,
        ))?;
        let layouts = &body_info.layouts;
        let op_layout_query = || layouts.operation(item.block, instr_idx);
        let scalar = Scalar::new(self.context.machine())
            .with_image(self.context.image())
            .with_operation(OperationLayout::new(&op_layout_query));
        let value_of = |var: SsaVarId| {
            item.env
                .get(&var)
                .map_or(Value::Unknown, SpecValue::as_value)
        };
        let layout_of = |var: SsaVarId| layouts.operand(var);

        let evaluated: Vec<(SsaVarId, Value<T>)> =
            if let Some(results) = scalar.evaluate_results(op, value_of, layout_of) {
                results
            } else {
                let mut results = Vec::new();
                let primary = op.dest();
                if let Some(dest) = primary {
                    let never_null = |addr: Address| item.memory.base().never_null(addr);
                    let val = scalar
                        .with_never_null(&never_null)
                        .evaluate_with_operand_layouts(
                            op,
                            layouts.destination(op),
                            value_of,
                            layout_of,
                        );
                    results.push((dest, val));
                }
                let flags_val = op.flags_dest().and_then(|flags| {
                    let width = layout_of(flags).scalar_integer()?.bits();
                    let word = scalar.flags_word(op, flags, width, value_of, layout_of)?;
                    Some((flags, word))
                });
                for def in op.defs() {
                    if Some(def) == primary {
                        continue;
                    }
                    let val = match &flags_val {
                        Some((f, w)) if *f == def => w.clone(),
                        _ => Value::Unknown,
                    };
                    results.push((def, val));
                }
                results
            };

        let all_concrete = !evaluated.is_empty()
            && evaluated
                .iter()
                .all(|(_, val)| matches!(val, Value::Const(_) | Value::Addr(_)));

        if all_concrete {
            for (def, val) in evaluated {
                item.env.insert(def, SpecValue::static_value(val));
            }
            return Ok(());
        }

        // Dynamic (or partially known): emit the original typed op with
        // remapped operands and preserve any partial refinements on its defs.
        let defs = self.emit_generic_op_returning_defs(source_fn, item, instr)?;
        for (orig_def, res_def) in defs {
            let refined = evaluated
                .iter()
                .find(|(d, _)| *d == orig_def)
                .map_or(Value::Unknown, |(_, v)| v.clone());
            // Keep exact static outputs backed by their emitted residual var if
            // another output of the same multi-def op was dynamic.
            if matches!(refined, Value::Const(_) | Value::Addr(_)) {
                item.env
                    .insert(orig_def, SpecValue::static_with_residual(refined, res_def));
            } else {
                item.env
                    .insert(orig_def, SpecValue::dynamic_refined(res_def, refined));
            }
        }
        Ok(())
    }

    /// Evaluates or emits a `LoadIndirect`, strictly honoring `volatile` and
    /// atomic qualifiers while forwarding matching non-volatile cells.
    #[allow(clippy::too_many_arguments)]
    fn step_load(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &mut WorkItem<T>,
        instr: &SsaInstruction<T>,
        dest: SsaVarId,
        addr_var: SsaVarId,
        value_type: &T::Type,
        qualifiers: AccessQualifiers,
    ) -> Result<(), AttemptOutcome<T>> {
        // Volatile loads are never forwarded or elided.
        if qualifiers.volatile {
            let flushes = item.memory.flush_all_buffered();
            self.builder
                .emit_flushes(item.res_block, flushes)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            return self.emit_generic_op(source_fn, item, instr);
        }

        let access = Access::new(self.context);
        let addr_val = item
            .env
            .get(&addr_var)
            .map_or(Value::Unknown, SpecValue::as_value);
        let addr_opt = access.address_of(&addr_val, qualifiers.address_space);
        let layout_opt = access.type_layout::<T>(value_type);
        let width_opt = layout_opt.and_then(|l| l.storage_bytes(self.context.machine().ptr_size));
        let endian = self.context.machine().byte_order;

        if let (Some(address), Some(layout), Some(width)) = (addr_opt, layout_opt, width_opt) {
            // 1. Exact forwarded dynamic residual cell match (with matching type).
            if let Some(cell) = item.memory.load_cell(address, width, endian)
                && cell.ty == *value_type
            {
                item.env.insert(dest, SpecValue::dynamic(cell.var));
                return Ok(());
            }

            // 2. Static byte/image load when no live dynamic cell overlaps.
            let has_dynamic_overlap = item
                .memory
                .cells()
                .keys()
                .any(|key| key.overlaps(address, width));
            if !has_dynamic_overlap
                && let Ok(loaded) = access.load_layout::<T>(item.memory.base(), address, layout)
                && matches!(loaded, Value::Const(_) | Value::Addr(_))
            {
                item.env.insert(dest, SpecValue::static_value(loaded));
                return Ok(());
            }

            // 3. Partial overlap or unknown backing: flush overlapping buffered
            //    stores before emitting the residual load.
            let flushes = item.memory.flush_for_read(address, width);
            self.builder
                .emit_flushes(item.res_block, flushes)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            return self.emit_generic_op(source_fn, item, instr);
        }

        // Unresolved address: flush all buffered stores that could alias.
        let flushes = if addr_val.may_reference_stack() || matches!(addr_val, Value::Unknown) {
            item.memory.flush_all_buffered()
        } else {
            Vec::new()
        };
        self.builder
            .emit_flushes(item.res_block, flushes)
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        self.emit_generic_op(source_fn, item, instr)
    }

    /// Evaluates or emits a `StoreIndirect`, buffering private-stack stores,
    /// immediately emitting observable non-private stores, and strictly
    /// honoring `volatile` and atomic qualifiers.
    #[allow(clippy::too_many_arguments)]
    fn step_store(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &mut WorkItem<T>,
        instr: &SsaInstruction<T>,
        addr_var: SsaVarId,
        val_var: SsaVarId,
        value_type: &T::Type,
        qualifiers: AccessQualifiers,
    ) -> Result<(), AttemptOutcome<T>> {
        // Volatile stores are never buffered or elided.
        if qualifiers.volatile {
            let flushes = item.memory.invalidate_aliasing(None);
            self.builder
                .emit_flushes(item.res_block, flushes)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            return self.emit_generic_op(source_fn, item, instr);
        }

        let access = Access::new(self.context);
        let addr_spec = item
            .env
            .get(&addr_var)
            .cloned()
            .unwrap_or_else(|| SpecValue::static_value(Value::Unknown));
        let val_spec = item
            .env
            .get(&val_var)
            .cloned()
            .unwrap_or_else(|| SpecValue::static_value(Value::Unknown));
        let addr_val = addr_spec.as_value();
        let val_val = val_spec.as_value();

        let addr_opt = access.address_of(&addr_val, qualifiers.address_space);
        let layout_opt = access.type_layout::<T>(value_type);
        let width_opt = layout_opt.and_then(|l| l.storage_bytes(self.context.machine().ptr_size));

        // Storing a private stack pointer into non-private memory escapes stack.
        let target_is_private = addr_opt.is_some_and(|a| item.memory.is_private_stack(a));
        if !target_is_private && val_val.may_reference_stack() {
            let flushes = item.memory.escape_stack();
            self.builder
                .emit_flushes(item.res_block, flushes)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        }

        if let (Some(address), Some(layout), Some(width)) = (addr_opt, layout_opt, width_opt) {
            let is_private = item.memory.is_private_stack(address);
            let endian = self.context.machine().byte_order;

            // Static concrete value store.
            if matches!(val_val, Value::Const(_) | Value::Addr(_)) && val_spec.is_static() {
                let pending = Some(PendingStatic {
                    value: val_val.clone(),
                    ty: value_type.clone(),
                    materialized: !is_private,
                    addr_residual: addr_spec.residual_var(),
                    access: qualifiers,
                    original: instr.original().clone(),
                });
                let flushes = item.memory.store_static(address, width, pending);
                self.builder
                    .emit_flushes(item.res_block, flushes)
                    .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                let ptr_val = Value::Addr(address);
                if let Err(exhausted) = access.store_layout(
                    item.memory.base_mut(),
                    &ptr_val,
                    &val_val,
                    layout,
                    qualifiers.address_space,
                ) {
                    return Err(AttemptOutcome::Refused(SpecializationRefusal::Exhausted(
                        exhausted,
                    )));
                }
                if !is_private {
                    // Observable write: emit residual store immediately.
                    self.emit_generic_op(source_fn, item, instr)?;
                }
                return Ok(());
            }

            // Dynamic value store: keep live in HybridMemory for load forwarding.
            let res_val = self.resolve_use_var(source_fn, item, val_var, instr)?;
            let cell = ResidualCell {
                var: res_val,
                ty: value_type.clone(),
                endian,
                materialized: !is_private,
                addr_residual: addr_spec.residual_var(),
                access: qualifiers,
                original: instr.original().clone(),
            };
            let flushes = item.memory.store_dynamic(address, width, cell);
            self.builder
                .emit_flushes(item.res_block, flushes)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            if !is_private {
                self.emit_generic_op(source_fn, item, instr)?;
            }
            return Ok(());
        }

        // Unresolved store address: flush and invalidate aliasing cells, emit verbatim.
        let root = addr_val.address().map(Address::root);
        let flushes = item.memory.invalidate_aliasing(root);
        self.builder
            .emit_flushes(item.res_block, flushes)
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        self.emit_generic_op(source_fn, item, instr)
    }

    /// Attempts to inline-specialize a call when the callee body is available,
    /// stable, non-EH, and within `Budget::SpecCallDepth`.
    fn try_inline_call(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &mut WorkItem<T>,
        instr_idx: usize,
        instr: &SsaInstruction<T>,
        call_data: &CallData<T>,
    ) -> Result<Option<WorkItem<T>>, AttemptOutcome<T>> {
        if !self.config.allow_call_inlining {
            return Ok(None);
        }
        let depth_limit = self.context.budget().limit(Budget::SpecCallDepth);
        if item.frames.len() >= depth_limit {
            return Ok(None);
        }

        let resolved_method = self.resolve_call_method(item, call_data);
        let Some(method) = resolved_method else {
            return Ok(None);
        };
        let Some(callee_body_ref) = self.host.body(&method) else {
            return Ok(None);
        };
        if callee_body_ref.block_count() == 0
            || callee_body_ref.has_exception_handlers()
            || !self.host.code_is_stable(callee_body_ref, Some(&method))
            || callee_uses_caller_frame(callee_body_ref)
        {
            return Ok(None);
        }

        let caller_method = self.bodies.get(item.body).and_then(|b| b.method.as_ref());
        let site = CallSite {
            caller: source_fn,
            caller_method,
            block: item.block,
            instruction: instr_idx,
        };
        let return_binding = self
            .host
            .body_return_binding(site, &method, callee_body_ref);
        let ptr_size = self.context.machine().ptr_size;
        let return_compatible = match return_binding {
            ReturnBinding::Identity
            | ReturnBinding::Word(_)
            | ReturnBinding::Float(_)
            | ReturnBinding::Vector { .. }
            | ReturnBinding::Boolean => match call_data.dest {
                None => true,
                Some(dest) => {
                    let dest_ty = source_fn.variable(dest).map(|v| v.var_type());
                    dest_ty.is_some_and(|expected_ty| {
                        callee_returns_compatible(callee_body_ref, expected_ty, false, ptr_size)
                    })
                }
            },
            ReturnBinding::Low { .. } => match call_data.dest {
                None => true,
                Some(dest) => source_fn.variable(dest).is_some_and(|v| {
                    callee_returns_compatible(callee_body_ref, v.var_type(), true, ptr_size)
                }),
            },
            ReturnBinding::Placed { placement, .. } => match (call_data.dest, placement) {
                (None, _) => true,
                (Some(dest), Placement::Whole | Placement::Extended { .. }) => {
                    source_fn.variable(dest).is_some_and(|v| {
                        callee_returns_compatible(callee_body_ref, v.var_type(), true, ptr_size)
                    })
                }
                (Some(dest), Placement::Low { bits }) => {
                    caller_only_reads_low_bits(source_fn, dest, bits, ptr_size)
                        && source_fn.variable(dest).is_some_and(|v| {
                            callee_returns_compatible(callee_body_ref, v.var_type(), true, ptr_size)
                        })
                }
                (Some(_), Placement::Failure { .. }) => false,
            },
            ReturnBinding::Discard => call_data.dest.is_none(),
            ReturnBinding::Unknown => false,
        };
        if !return_compatible {
            return Ok(None);
        }

        // Avoid recursive infinite inlining of the exact same call site.
        let frame_key = CallFrameKey {
            caller_body: item.body,
            block: item.block,
            instruction: instr_idx,
        };
        if item.frames.iter().any(|f| f.key == frame_key) {
            return Ok(None);
        }

        // Bind caller arguments to callee inputs using ExecutionHost::parameters.
        let arg_specs: Vec<SpecValue<T>> = call_data
            .args
            .iter()
            .map(|&arg| {
                item.env
                    .get(&arg)
                    .cloned()
                    .unwrap_or_else(|| SpecValue::static_value(Value::Unknown))
            })
            .collect();
        let arg_values: Vec<Value<T>> = arg_specs.iter().map(SpecValue::as_value).collect();
        let implicit_specs: Vec<SpecValue<T>> = call_data
            .implicit_inputs
            .iter()
            .map(|input| {
                item.env
                    .get(&input.value)
                    .cloned()
                    .unwrap_or_else(|| SpecValue::static_value(Value::Unknown))
            })
            .collect();
        let implicit_values: Vec<Value<T>> =
            implicit_specs.iter().map(SpecValue::as_value).collect();
        let implicit_index = (!call_data.implicit_inputs.is_empty())
            .then(|| InputIndex::new(&call_data.implicit_inputs));
        let mut param_bindings = ParameterBindings::of_call(CallBinding {
            arguments: &arg_values,
            implicit: implicit_index
                .as_ref()
                .map(|index| (implicit_values.as_slice(), index)),
            stack: None,
        });
        self.host
            .parameters(site, &method, callee_body_ref, &mut param_bindings);

        // Build callee entry environment, validating all bindings before
        // emitting any narrowing conversions into the current residual block.
        enum PendingBinding<T: Target> {
            Direct(SpecValue<T>),
            Convert(SsaVarId, T::Type),
        }
        let mut pending_bindings: Vec<(SsaVarId, PendingBinding<T>)> = Vec::new();
        let mut bound_vars: BTreeSet<SsaVarId> = BTreeSet::new();
        let callee_sp = callee_body_ref.entry_stack_pointer();
        for (callee_var, bound_val, source) in param_bindings.finish_with_sources() {
            let Some(callee_ty) = callee_body_ref
                .variable(callee_var)
                .map(|v| v.var_type().clone())
            else {
                return Ok(None);
            };
            if StaticAtom::from_value(&bound_val).is_some() {
                bound_vars.insert(callee_var);
                pending_bindings.push((
                    callee_var,
                    PendingBinding::Direct(SpecValue::static_value(bound_val)),
                ));
                continue;
            }
            let caller_spec = match source {
                ParameterSource::Argument(idx) => arg_specs.get(idx),
                ParameterSource::Implicit(idx) => implicit_specs.get(idx),
                ParameterSource::Other => None,
            };
            let Some(res_var) = caller_spec.and_then(SpecValue::residual_var) else {
                return Ok(None);
            };
            let Some(res_ty) = self.builder.var_type(res_var).cloned() else {
                return Ok(None);
            };
            if res_ty == callee_ty {
                bound_vars.insert(callee_var);
                pending_bindings.push((
                    callee_var,
                    PendingBinding::Direct(SpecValue::dynamic(res_var)),
                ));
            } else {
                let caller_bits = T::type_layout(&res_ty, ptr_size)
                    .filter(|l| l.is_integer())
                    .and_then(|l| l.bit_width());
                let callee_bits = T::type_layout(&callee_ty, ptr_size)
                    .filter(|l| l.is_integer())
                    .and_then(|l| l.bit_width());
                match (caller_bits, callee_bits) {
                    (Some(src_bits), Some(dst_bits)) if dst_bits <= src_bits => {
                        bound_vars.insert(callee_var);
                        pending_bindings
                            .push((callee_var, PendingBinding::Convert(res_var, callee_ty)));
                    }
                    _ => return Ok(None),
                }
            }
        }
        if let Some(sp_var) = callee_sp {
            bound_vars.insert(sp_var);
        }

        // Ensure every live (used) entry definition of the callee has a binding.
        // Dead entry registers (such as unused link registers or frame pointers)
        // are never read by the callee body and need not block inlining.
        for variable in callee_body_ref.variables() {
            if !variable.uses().is_empty()
                && is_entry_definition(callee_body_ref, variable)
                && !bound_vars.contains(&variable.id())
            {
                // Cannot soundly inline if a used entry parameter is unbound.
                return Ok(None);
            }
        }

        let synthetic = T::synthetic_instruction();
        let mut callee_env: BTreeMap<SsaVarId, SpecValue<T>> = BTreeMap::new();
        for (callee_var, pending) in pending_bindings {
            match pending {
                PendingBinding::Direct(spec) => {
                    callee_env.insert(callee_var, spec);
                }
                PendingBinding::Convert(res_var, callee_ty) => {
                    let conv_var = self
                        .builder
                        .emit_int_conv(item.res_block, res_var, callee_ty, true, synthetic.clone())
                        .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                    callee_env.insert(callee_var, SpecValue::dynamic(conv_var));
                }
            }
        }
        let frame_id = if let Some(sp_var) = callee_sp {
            let id = self.next_frame_id;
            self.next_frame_id =
                self.next_frame_id
                    .checked_add(1)
                    .ok_or(AttemptOutcome::Refused(
                        SpecializationRefusal::Unmaterializable,
                    ))?;
            let frame_addr = Address::new(Root::StackFrame(id), 0, self.context.machine().ptr_size);
            callee_env
                .entry(sp_var)
                .or_insert_with(|| SpecValue::static_value(Value::Addr(frame_addr)));
            Some(id)
        } else {
            None
        };

        let callee_body_idx = self.intern_body(callee_body_ref, Some(method))?;
        let mut frames = mem::take(&mut item.frames);
        frames.push(ActiveFrame {
            key: frame_key,
            resume_block: item.block,
            resume_instr: instr_idx.saturating_add(1),
            call_dest: call_data.dest,
            return_binding,
            frame_id,
            caller_env: mem::take(&mut item.env),
        });
        let memory = mem::replace(&mut item.memory, HybridMemory::new(Memory::default()));

        let _ = instr;
        Ok(Some(WorkItem {
            res_block: item.res_block,
            body: callee_body_idx,
            block: 0,
            start_instr: 0,
            frames,
            env: callee_env,
            memory,
        }))
    }

    /// Emits a non-inlined residual call, upgrading a statically resolved
    /// indirect target to a direct call and flushing escaping/aliasing memory.
    fn emit_non_inlined_call(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &mut WorkItem<T>,
        instr: &SsaInstruction<T>,
        call_data: &CallData<T>,
    ) -> Result<(), AttemptOutcome<T>> {
        let pure_call = matches!(instr.op().effects().kind, SsaEffectKind::Pure);
        if !pure_call {
            let stack_arg = call_data.args.iter().any(|arg| {
                item.env
                    .get(arg)
                    .is_some_and(|v| v.as_value().may_reference_stack())
            });
            let flushes = if stack_arg {
                item.memory.escape_stack()
            } else {
                item.memory.invalidate_aliasing(None)
            };
            self.builder
                .emit_flushes(item.res_block, flushes)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            if stack_arg {
                let extra = item.memory.invalidate_aliasing(None);
                self.builder
                    .emit_flushes(item.res_block, extra)
                    .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            }
        }

        // Upgrade indirect call to direct call if target address resolved statically.
        if let Callee::Indirect { .. } = &call_data.callee
            && let Some(resolved) = self.resolve_call_method(item, call_data)
        {
            let mut upgraded = instr.duplicated();
            if let Some(call_mut) = upgraded.op_mut().as_call_mut() {
                call_mut.callee = Callee::Direct(resolved);
            }
            return self.emit_generic_op(source_fn, item, &upgraded);
        }

        self.emit_generic_op(source_fn, item, instr)
    }

    /// Resolves a direct or statically-known indirect call target to a `MethodRef`.
    fn resolve_call_method(
        &self,
        item: &WorkItem<T>,
        call_data: &CallData<T>,
    ) -> Option<T::MethodRef> {
        match &call_data.callee {
            Callee::Direct(method) => Some(method.clone()),
            Callee::Indirect { fptr, .. } => {
                let val = item.env.get(fptr)?.as_value();
                let addr = Access::new(self.context).address_of(&val, None)?;
                let code_mem = CodeMemory::new(item.memory.base(), self.context);
                self.host.method_at_address(addr, code_mem)
            }
            Callee::Virtual(_) | Callee::Constrained { .. } => None,
        }
    }

    /// Interprets the terminator of `source_block`, returning `Some(next_item)`
    /// when an inlined callee returns and resumes its caller in `item.res_block`.
    fn step_terminator(
        &mut self,
        source_fn: &SsaFunction<T>,
        source_block: &SsaBlock<T>,
        item: &mut WorkItem<T>,
    ) -> Result<Option<WorkItem<T>>, AttemptOutcome<T>> {
        let body_info = self.bodies.get(item.body).ok_or(AttemptOutcome::Refused(
            SpecializationRefusal::EmptyFunction,
        ))?;
        let branches = Branches::new(source_fn, self.context.machine().ptr_size)
            .with_float_rules(self.context.machine().float)
            .with_layouts(&body_info.layouts)
            .with_memory(item.memory.base());

        let decision = branches.decide(source_block, |var| {
            item.env
                .get(&var)
                .map_or(Value::Unknown, SpecValue::as_value)
        });

        let term_instr = source_block.last_instruction();
        let term_origin =
            term_instr.map_or_else(T::synthetic_instruction, |i| i.original().clone());

        match decision {
            Decision::Goto(target_src) => {
                let prepared = self.prepare_transition(
                    item.res_block,
                    item.body,
                    target_src,
                    Some(item.block),
                    &item.frames,
                    &item.env,
                    &mut item.memory,
                    false,
                )?;
                self.builder
                    .wire_phi_edge(
                        prepared.edge_block,
                        &prepared.target_phis,
                        &prepared.incoming_vars,
                        &prepared.incoming_cells,
                    )
                    .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                self.builder
                    .emit_jump(prepared.edge_block, prepared.target_res_block, term_origin)
                    .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                Ok(None)
            }
            Decision::Return => {
                if let Some(frame) = item.frames.pop() {
                    let ret_var_and_spec = term_instr.and_then(|i| match i.op() {
                        SsaOp::Return { value: Some(v), .. } => {
                            let spec = item.env.get(v)?.clone();
                            let ret_ty = source_fn.variable(*v)?.var_type().clone();
                            Some((ret_ty, spec))
                        }
                        _ => None,
                    });
                    let mut caller_env = frame.caller_env;
                    if let Some(dest) = frame.call_dest {
                        if let Some((ret_ty, val)) = ret_var_and_spec {
                            let caller_dest_ty = self
                                .bodies
                                .get(frame.key.caller_body)
                                .and_then(|b| b.body.variable(dest))
                                .map(|v| v.var_type().clone());
                            let bound = match caller_dest_ty {
                                Some(dest_ty) if dest_ty != ret_ty => self.coerce_return_spec(
                                    item.res_block,
                                    val,
                                    &ret_ty,
                                    &dest_ty,
                                    frame.return_binding,
                                    term_origin,
                                )?,
                                _ => val,
                            };
                            caller_env.insert(dest, bound);
                        } else {
                            return Err(AttemptOutcome::Refused(
                                SpecializationRefusal::Unmaterializable,
                            ));
                        }
                    }
                    if let Some(frame_id) = frame.frame_id {
                        item.memory.purge_root(Root::StackFrame(frame_id));
                    }
                    let frames = mem::take(&mut item.frames);
                    let memory =
                        mem::replace(&mut item.memory, HybridMemory::new(Memory::default()));
                    return Ok(Some(WorkItem {
                        res_block: item.res_block,
                        body: frame.key.caller_body,
                        block: frame.resume_block,
                        start_instr: frame.resume_instr,
                        frames,
                        env: caller_env,
                        memory,
                    }));
                }

                // Root return: emit remapped Return (private stack dies here).
                if let Some(instr) = term_instr {
                    self.emit_generic_op(source_fn, item, instr)?;
                }
                Ok(None)
            }
            Decision::Either(targets) => {
                let Some(instr) = term_instr else {
                    return Err(AttemptOutcome::Refused(
                        SpecializationRefusal::EmptyFunction,
                    ));
                };
                // Prepare each distinct successor target deterministically.
                let mut distinct: Vec<usize> = Vec::new();
                for target in targets {
                    if !distinct.contains(&target) {
                        distinct.push(target);
                    }
                }

                // Determine whether we need separate edge blocks (always safe
                // when multiple distinct source targets could collide on the
                // same residual target or emit edge-local materializations).
                let need_edge_blocks = distinct.len() > 1;
                let mut target_map: BTreeMap<usize, usize> = BTreeMap::new();
                for src_target in distinct {
                    let mut arm_memory = item.memory.clone();
                    let prepared = self.prepare_transition(
                        item.res_block,
                        item.body,
                        src_target,
                        Some(item.block),
                        &item.frames,
                        &item.env,
                        &mut arm_memory,
                        need_edge_blocks,
                    )?;
                    self.builder
                        .wire_phi_edge(
                            prepared.edge_block,
                            &prepared.target_phis,
                            &prepared.incoming_vars,
                            &prepared.incoming_cells,
                        )
                        .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                    if prepared.edge_block != item.res_block {
                        self.builder
                            .emit_jump(
                                prepared.edge_block,
                                prepared.target_res_block,
                                term_origin.clone(),
                            )
                            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                        target_map.insert(src_target, prepared.edge_block);
                    } else {
                        target_map.insert(src_target, prepared.target_res_block);
                    }
                }

                // Remap the terminator's operands and update its target block ids.
                let mut cloned = instr.duplicated();
                cloned
                    .op_mut()
                    .remap_branch_targets(|target| target_map.get(&target).copied());
                self.emit_generic_op(source_fn, item, &cloned)?;
                Ok(None)
            }
            Decision::Halt | Decision::Stuck => {
                let flushes = item.memory.flush_all_buffered();
                self.builder
                    .emit_flushes(item.res_block, flushes)
                    .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
                if let Some(instr) = term_instr {
                    self.emit_generic_op(source_fn, item, instr)?;
                }
                Ok(None)
            }
        }
    }

    /// Evaluates incoming phis of `(body_idx, target_block)`, applies
    /// generalization demotions, constructs the structural [`SpecKey`], looks
    /// up or allocates its residual block, and returns the prepared edge.
    #[allow(clippy::too_many_arguments)]
    fn prepare_transition(
        &mut self,
        from_res_block: usize,
        body_idx: usize,
        target_block: usize,
        from_src_block: Option<usize>,
        frames: &[ActiveFrame<T>],
        outgoing_env: &BTreeMap<SsaVarId, SpecValue<T>>,
        memory: &mut HybridMemory<T>,
        force_edge_block: bool,
    ) -> Result<PreparedEdge<T>, AttemptOutcome<T>> {
        let edge_block = if force_edge_block {
            self.builder
                .alloc_block()
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?
        } else {
            from_res_block
        };

        // Flush any memory cells demoted at `(body_idx, target_block)`.
        if let Some(demoted_mem) = self.demoted.mem_demoted(body_idx, target_block) {
            let flushes = memory.flush_demoted(demoted_mem);
            self.builder
                .emit_flushes(edge_block, flushes)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        }

        let body_info = self.bodies.get(body_idx).ok_or(AttemptOutcome::Refused(
            SpecializationRefusal::EmptyFunction,
        ))?;
        let source_fn = body_info.body.clone();
        let target_src = source_fn
            .block(target_block)
            .ok_or(AttemptOutcome::Refused(
                SpecializationRefusal::EmptyFunction,
            ))?;
        let live_in = body_info
            .live_in
            .get(target_block)
            .cloned()
            .unwrap_or_default();

        // Build the exact incoming environment at `target_block`.
        let mut entry_env: BTreeMap<SsaVarId, SpecValue<T>> = BTreeMap::new();
        for &var in &live_in {
            if let Some(spec) = outgoing_env.get(&var) {
                entry_env.insert(var, spec.clone());
            }
        }
        if let Some(pred_src) = from_src_block {
            for phi in target_src.phi_nodes() {
                if let Some(op) = phi.operand_from(pred_src)
                    && let Some(spec) = outgoing_env.get(&op.value())
                {
                    entry_env.insert(phi.result(), spec.clone());
                }
            }
        }

        // Partition incoming variables into static (key) and dynamic (phis).
        let mut static_vars: Vec<(SsaVarId, StaticAtom<T>)> = Vec::new();
        let mut dynamic_vars: Vec<SsaVarId> = Vec::new();
        let mut dynamic_var_meta: Vec<(SsaVarId, VariableOrigin, T::Type)> = Vec::new();
        let mut incoming_vars: Vec<SsaVarId> = Vec::new();
        let synthetic = T::synthetic_instruction();

        for (var_id, spec) in &entry_env {
            let demoted_var = self.demoted.is_var_demoted(body_idx, target_block, *var_id);
            if !demoted_var && let Some(atom) = spec.static_atom() {
                static_vars.push((*var_id, atom));
                continue;
            }
            let var_info = source_fn.variable(*var_id).ok_or(AttemptOutcome::Refused(
                SpecializationRefusal::EmptyFunction,
            ))?;
            let res_val = self
                .builder
                .materialize_spec(edge_block, spec, var_info.var_type(), &synthetic)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            dynamic_vars.push(*var_id);
            dynamic_var_meta.push((*var_id, var_info.origin(), var_info.var_type().clone()));
            incoming_vars.push(res_val);
        }

        let static_mem = memory.static_key_entries();
        let dynamic_cells = memory.dynamic_cell_keys();
        let dynamic_cell_meta: Vec<(CellKey, T::Type)> = memory
            .cells()
            .iter()
            .map(|(&key, cell)| (key, cell.ty.clone()))
            .collect();
        let incoming_cells: Vec<SsaVarId> = memory.cells().values().map(|cell| cell.var).collect();

        let key = SpecKey {
            body: body_idx,
            block: target_block,
            call_stack: frames.iter().map(|f| f.key).collect(),
            static_vars,
            dynamic_vars,
            static_mem,
            dynamic_cells,
            clobbered_roots: memory.clobbered_roots(),
            stack_escaped: memory.stack_escaped(),
        };

        let target_phis = if let Some(existing) = self.contexts.get(&key).cloned() {
            existing
        } else {
            // Check per-block generalization limit first.
            let bodies = &self.bodies;
            let tier_of = |b_idx: usize, target: &GeneralizeTarget| {
                bodies
                    .get(b_idx)
                    .map_or(GeneralizeTier::Data, |info| info.tier_of(target))
            };
            if let Some(target) = self.tracker.record(&key, tier_of) {
                return Err(AttemptOutcome::Generalize {
                    body: body_idx,
                    block: target_block,
                    target,
                    steps: self.steps,
                });
            }
            // Check global context budget; if tripped, try generalizing the
            // highest-priority diverging location before giving up.
            let next_contexts = self.contexts.len().saturating_add(1);
            if let Some(exhausted) = self
                .context
                .budget()
                .check(Budget::SpecContexts, next_contexts)
            {
                if let Some((g_body, g_block, target)) = self.tracker.pick_global_diverging(tier_of)
                {
                    return Err(AttemptOutcome::Generalize {
                        body: g_body,
                        block: g_block,
                        target,
                        steps: self.steps,
                    });
                }
                return Err(AttemptOutcome::Refused(SpecializationRefusal::Exhausted(
                    exhausted,
                )));
            }

            let phis = self
                .builder
                .alloc_context_block(&dynamic_var_meta, &dynamic_cell_meta)
                .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
            self.contexts.insert(key.clone(), phis.clone());

            // Construct the fresh environment & memory inside the newly created
            // residual block using its allocated phi result variables.
            let mut next_env: BTreeMap<SsaVarId, SpecValue<T>> = BTreeMap::new();
            for (var, atom) in &key.static_vars {
                // Preserve any existing residual backing for non-const stack/symbol
                // roots only when we didn't split across phis.
                let val = atom.to_value();
                if let Value::Addr(addr) = &val
                    && addr.root() == Root::Stack
                    && addr.offset() == 0
                    && let Some(sp) = self.builder.entry_sp()
                {
                    next_env.insert(*var, SpecValue::static_with_residual(val, sp));
                } else {
                    next_env.insert(*var, SpecValue::static_value(val));
                }
            }
            for &(orig_var, phi_var) in &phis.var_phis {
                next_env.insert(orig_var, SpecValue::dynamic(phi_var));
            }

            let mut next_memory = memory.clone();
            for &(cell_key, phi_var) in &phis.cell_phis {
                if let Some(cell) = next_memory.cells_mut().get_mut(&cell_key) {
                    cell.var = phi_var;
                }
            }

            self.worklist.push_back(WorkItem {
                res_block: phis.block,
                body: body_idx,
                block: target_block,
                start_instr: 0,
                frames: frames.to_vec(),
                env: next_env,
                memory: next_memory,
            });
            phis
        };

        Ok(PreparedEdge {
            target_res_block: target_phis.block,
            edge_block,
            incoming_vars,
            incoming_cells,
            target_phis,
            _marker: PhantomData,
        })
    }

    /// Emits `instr` with remapped operands and binds all defined outputs to
    /// fresh `SpecValue::Dynamic` entries in `item.env`.
    fn emit_generic_op(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &mut WorkItem<T>,
        instr: &SsaInstruction<T>,
    ) -> Result<(), AttemptOutcome<T>> {
        let defs = self.emit_generic_op_returning_defs(source_fn, item, instr)?;
        for (orig_def, res_def) in defs {
            item.env.insert(orig_def, SpecValue::dynamic(res_def));
        }
        Ok(())
    }

    /// Emits `instr` with remapped operands, returning `(orig_def, res_def)` pairs.
    fn emit_generic_op_returning_defs(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &WorkItem<T>,
        instr: &SsaInstruction<T>,
    ) -> Result<Vec<(SsaVarId, SsaVarId)>, AttemptOutcome<T>> {
        let env = &item.env;
        let orig = instr.original();
        self.builder
            .emit_remapped(item.res_block, source_fn, instr, |builder, used| {
                let spec = env.get(&used).ok_or(EmitError::MalformedSource)?;
                let var_info = source_fn.variable(used).ok_or(EmitError::MalformedSource)?;
                builder.materialize_spec(item.res_block, spec, var_info.var_type(), orig)
            })
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))
    }

    /// Materializes one used variable `var` into a live residual `SsaVarId`.
    fn resolve_use_var(
        &mut self,
        source_fn: &SsaFunction<T>,
        item: &WorkItem<T>,
        var: SsaVarId,
        instr: &SsaInstruction<T>,
    ) -> Result<SsaVarId, AttemptOutcome<T>> {
        let spec = item.env.get(&var).ok_or(AttemptOutcome::Refused(
            SpecializationRefusal::Unmaterializable,
        ))?;
        let var_info = source_fn.variable(var).ok_or(AttemptOutcome::Refused(
            SpecializationRefusal::EmptyFunction,
        ))?;
        self.builder
            .materialize_spec(item.res_block, spec, var_info.var_type(), instr.original())
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))
    }

    /// Interns a callee body into `self.bodies`, reusing its index if present.
    fn intern_body(
        &mut self,
        body: &'a SsaFunction<T>,
        method: Option<T::MethodRef>,
    ) -> Result<usize, AttemptOutcome<T>> {
        if let Some(pos) = self
            .bodies
            .iter()
            .position(|existing| ptr::eq(&*existing.body, body))
        {
            return Ok(pos);
        }
        let idx = self.bodies.len();
        let info = BodyInfo::new(SourceBody::Borrowed(body), method, self.context)
            .map_err(AttemptOutcome::Refused)?;
        self.bodies.push(info);
        Ok(idx)
    }

    /// Coerces an inlined callee return value from `ret_ty` to the caller's
    /// `dest_ty` according to `binding`.
    fn coerce_return_spec(
        &mut self,
        res_block: usize,
        spec: SpecValue<T>,
        ret_ty: &T::Type,
        dest_ty: &T::Type,
        binding: ReturnBinding,
        original: T::OriginalInstruction,
    ) -> Result<SpecValue<T>, AttemptOutcome<T>> {
        let ptr_size = self.context.machine().ptr_size;
        let unsigned = !matches!(
            binding,
            ReturnBinding::Placed {
                placement: Placement::Extended { signed: true, .. },
                ..
            }
        );
        let Some((dest_bits, dest_signed)) = T::type_layout(dest_ty, ptr_size)
            .filter(|layout| layout.is_integer())
            .and_then(|layout| Some((layout.bit_width()?, layout.is_signed())))
        else {
            return Err(AttemptOutcome::Refused(
                SpecializationRefusal::Unmaterializable,
            ));
        };

        if let SpecValue::Static {
            value: Value::Const(ref constant),
            ..
        } = spec
            && let Some((raw_bits, src_bits)) = constant.conversion_integer_pattern(ptr_size)
        {
            let extended = if unsigned {
                let mask = if src_bits == 0 {
                    0
                } else if src_bits >= 64 {
                    u64::MAX
                } else {
                    u64::MAX >> 64u32.saturating_sub(src_bits)
                };
                (raw_bits as u64 & mask).cast_signed()
            } else {
                let shift = 64u32.saturating_sub(src_bits);
                ((raw_bits as u64).cast_signed() << shift) >> shift
            };
            if let Some(coerced) = ConstValue::integer(dest_bits, dest_signed, extended) {
                return Ok(SpecValue::static_value(Value::Const(coerced)));
            }
        }

        let src_var = self
            .builder
            .materialize_spec(res_block, &spec, ret_ty, &original)
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        let conv_var = self
            .builder
            .emit_int_conv(res_block, src_var, dest_ty.clone(), unsigned, original)
            .map_err(|e| AttemptOutcome::Refused(refusal_from_emit(e)))?;
        Ok(SpecValue::dynamic(conv_var))
    }

    /// Increments the step counter and checks `Budget::SpecSteps` and `Interrupt`.
    fn charge_step(&mut self) -> Result<(), AttemptOutcome<T>> {
        if self.steps.is_multiple_of(128) && self.context.interrupt().interrupted() {
            return Err(AttemptOutcome::Refused(SpecializationRefusal::Cancelled));
        }
        self.steps = self.steps.saturating_add(1);
        if let Some(exhausted) = self.context.budget().check(Budget::SpecSteps, self.steps) {
            return Err(AttemptOutcome::Refused(SpecializationRefusal::Exhausted(
                exhausted,
            )));
        }
        Ok(())
    }
}

/// Checks whether every `Return` in `callee` produces a value compatible with
/// `expected_ty` (exact type match, equal-width integer signedness match, or
/// arbitrary integer-to-integer when `allow_int_coerce`).
fn callee_returns_compatible<T: Target>(
    callee: &SsaFunction<T>,
    expected_ty: &T::Type,
    allow_int_coerce: bool,
    ptr_size: PointerSize,
) -> bool {
    let expected_int_bits = T::type_layout(expected_ty, ptr_size)
        .filter(|l| l.is_integer())
        .and_then(|l| l.bit_width());
    callee
        .iter_instructions()
        .all(|(_, _, ins)| match ins.op() {
            SsaOp::Return { value: Some(v), .. } => callee.variable(*v).is_some_and(|rv| {
                let rv_ty = rv.var_type();
                if rv_ty == expected_ty {
                    return true;
                }
                let rv_int_bits = T::type_layout(rv_ty, ptr_size)
                    .filter(|l| l.is_integer())
                    .and_then(|l| l.bit_width());
                match (expected_int_bits, rv_int_bits) {
                    (Some(exp_bits), Some(src_bits)) => allow_int_coerce || exp_bits == src_bits,
                    _ => false,
                }
            }),
            SsaOp::Return { value: None, .. } => false,
            _ => true,
        })
}

/// Checks whether every use of `var` in `caller` observes only the low `bits`
/// (e.g., narrowing `IntConv` to `<= bits` or `Copy` feeding only such uses).
fn caller_only_reads_low_bits<T: Target>(
    caller: &SsaFunction<T>,
    var: SsaVarId,
    bits: u32,
    ptr_size: PointerSize,
) -> bool {
    let index = DefUseIndex::build(caller);
    let mut work = vec![var];
    let mut seen = BTreeSet::new();
    while let Some(current) = work.pop() {
        if !seen.insert(current) {
            continue;
        }
        for site in index.uses_of(current).unwrap_or(&[]) {
            let Some(block) = caller.block(site.block()) else {
                return false;
            };
            if site.is_phi_operand() {
                let Some(phi) = block.phi_nodes().get(site.index()) else {
                    return false;
                };
                work.push(phi.result());
                continue;
            }
            let Some(instr) = block.instruction(site.index()) else {
                return false;
            };
            match instr.op() {
                SsaOp::Copy { dest, src } if *src == current => work.push(*dest),
                SsaOp::IntConv {
                    operand, target, ..
                } if *operand == current => {
                    let narrow = T::type_layout(target, ptr_size)
                        .filter(|l| l.is_integer())
                        .and_then(|l| l.bit_width())
                        .is_some_and(|w| w <= bits);
                    if !narrow {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

/// Returns whether `body` reads or writes caller-frame offsets (`>= 0` relative
/// to its `entry_stack_pointer`, such as Win64 home-space spills or unpromoted
/// stack arguments), which cannot be materialized into a synthetic detached
/// inline frame (`Root::StackFrame(_)`).
fn callee_uses_caller_frame<T: Target>(body: &SsaFunction<T>) -> bool {
    let Some(entry_sp) = body.entry_stack_pointer() else {
        return false;
    };
    if body
        .variable(entry_sp)
        .is_none_or(|var| var.uses().is_empty())
    {
        return false;
    }
    let stack_slots = compute_stack_slots(body, entry_sp);
    for block in body.blocks() {
        for instr in block.instructions() {
            let addr = match instr.op() {
                SsaOp::LoadIndirect { addr, .. } | SsaOp::StoreIndirect { addr, .. } => *addr,
                _ => continue,
            };
            if let Some(&(base, off)) = stack_slots.get(&addr) {
                let effective = match base {
                    StackSlotBase::Unaligned => off,
                    StackSlotBase::Aligned { at, .. } => at.saturating_add(off),
                };
                if effective >= 0 {
                    return true;
                }
            }
        }
    }
    false
}

/// Propagates constant stack-slot coordinates from `entry_sp` across `body`.
fn compute_stack_slots<T: Target>(
    body: &SsaFunction<T>,
    entry_sp: SsaVarId,
) -> BTreeMap<SsaVarId, (StackSlotBase, i64)> {
    let mut stack_slots: BTreeMap<SsaVarId, (StackSlotBase, i64)> = BTreeMap::new();
    stack_slots.insert(entry_sp, (StackSlotBase::Unaligned, 0));

    for _ in 0..8 {
        let mut changed = false;
        for block in body.blocks() {
            for instr in block.instructions() {
                match instr.op() {
                    SsaOp::Copy { dest, src }
                    | SsaOp::IntToPtr {
                        dest, operand: src, ..
                    }
                    | SsaOp::PtrToInt {
                        dest, operand: src, ..
                    } => {
                        if let Some(&slot) = stack_slots.get(src)
                            && stack_slots.insert(*dest, slot).is_none()
                        {
                            changed = true;
                        }
                    }
                    SsaOp::PtrAdd {
                        dest,
                        base,
                        index: None,
                        offset,
                        ..
                    } => {
                        if let Some(&(sbase, off)) = stack_slots.get(base)
                            && let Some(sum) = off.checked_add(*offset)
                            && stack_slots.insert(*dest, (sbase, sum)).is_none()
                        {
                            changed = true;
                        }
                    }
                    SsaOp::Sub {
                        dest, left, right, ..
                    } => {
                        if let Some(&(sbase, off)) = stack_slots.get(left)
                            && let Some(c) =
                                body.get_var_constant(*right).and_then(ConstValue::as_i64)
                            && let Some(diff) = off.checked_sub(c)
                            && stack_slots.insert(*dest, (sbase, diff)).is_none()
                        {
                            changed = true;
                        }
                    }
                    SsaOp::Add {
                        dest, left, right, ..
                    } => {
                        let pair = stack_slots
                            .get(left)
                            .copied()
                            .zip(body.get_var_constant(*right).and_then(ConstValue::as_i64))
                            .or_else(|| {
                                stack_slots
                                    .get(right)
                                    .copied()
                                    .zip(body.get_var_constant(*left).and_then(ConstValue::as_i64))
                            });
                        if let Some(((sbase, off), c)) = pair
                            && let Some(sum) = off.checked_add(c)
                            && stack_slots.insert(*dest, (sbase, sum)).is_none()
                        {
                            changed = true;
                        }
                    }
                    SsaOp::And {
                        dest, left, right, ..
                    } => {
                        let pair = stack_slots
                            .get(left)
                            .copied()
                            .zip(body.get_var_constant(*right).and_then(ConstValue::as_i64))
                            .or_else(|| {
                                stack_slots
                                    .get(right)
                                    .copied()
                                    .zip(body.get_var_constant(*left).and_then(ConstValue::as_i64))
                            });
                        if let Some(((StackSlotBase::Unaligned, off), mask)) = pair
                            && mask < 0
                        {
                            let bits = mask.trailing_zeros();
                            if (1..64).contains(&bits)
                                && mask == (!0i64).wrapping_shl(bits)
                                && let Ok(bits_u8) = u8::try_from(bits)
                                && stack_slots
                                    .insert(
                                        *dest,
                                        (
                                            StackSlotBase::Aligned {
                                                at: off,
                                                bits: bits_u8,
                                            },
                                            0,
                                        ),
                                    )
                                    .is_none()
                            {
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    stack_slots
}

/// Classifies SSA variables and entry-stack slots of `body` into dispatch
/// vs. address tiers for generalization priority.
#[allow(clippy::type_complexity)]
fn classify_generalize_tiers<T: Target>(
    body: &SsaFunction<T>,
    probe: Probe<'_>,
) -> Result<
    (
        BTreeSet<SsaVarId>,
        BTreeSet<SsaVarId>,
        BTreeSet<(StackSlotBase, i64)>,
        BTreeSet<(StackSlotBase, i64)>,
    ),
    SpecializationRefusal,
> {
    if probe.interrupted() {
        return Err(SpecializationRefusal::Cancelled);
    }
    let mut dispatch_seeds: Vec<SsaVarId> = Vec::new();
    let mut address_seeds: Vec<SsaVarId> = Vec::new();
    let stack_slots = body
        .entry_stack_pointer()
        .map_or_else(BTreeMap::new, |sp| compute_stack_slots(body, sp));

    // Map each SSA variable to the variables used to define it (including phis),
    // and track entry-stack slot loads/stores (including power-of-two realigned
    // frames such as `and rsp, -16`) so `-O0` stack-backed `pc`/`sp` are
    // classified alongside SSA-register `pc`/`sp`.
    let mut backward: BTreeMap<SsaVarId, Vec<SsaVarId>> = BTreeMap::new();
    let mut slot_of_load_dest: BTreeMap<SsaVarId, (StackSlotBase, i64)> = BTreeMap::new();

    let mut slot_store_vals: BTreeMap<(StackSlotBase, i64), Vec<SsaVarId>> = BTreeMap::new();
    for (block_idx, block) in body.blocks().iter().enumerate() {
        if probe.interrupted_at(block_idx) {
            return Err(SpecializationRefusal::Cancelled);
        }
        for phi in block.phi_nodes() {
            let entry = backward.entry(phi.result()).or_default();
            for op in phi.operands() {
                entry.push(op.value());
            }
        }
        for instr in block.instructions() {
            let op = instr.op();
            let uses: Vec<SsaVarId> = op.uses().into_iter().collect();
            for def in op.defs() {
                backward
                    .entry(def)
                    .or_default()
                    .extend(uses.iter().copied());
            }
            match op {
                SsaOp::Switch { value, .. } => dispatch_seeds.push(*value),
                SsaOp::IndirectBranch { target, .. } => dispatch_seeds.push(*target),
                SsaOp::Call(call) => {
                    if let Callee::Indirect { fptr, .. } = &call.callee {
                        dispatch_seeds.push(*fptr);
                    }
                }
                SsaOp::LoadIndirect { dest, addr, .. } => {
                    address_seeds.push(*addr);
                    if let Some(&slot) = stack_slots.get(addr) {
                        slot_of_load_dest.insert(*dest, slot);
                    }
                }
                SsaOp::StoreIndirect { addr, value, .. } => {
                    address_seeds.push(*addr);
                    if let Some(&slot) = stack_slots.get(addr) {
                        slot_store_vals.entry(slot).or_default().push(*value);
                    }
                }
                SsaOp::PtrAdd { base, index, .. } => {
                    address_seeds.push(*base);
                    if let Some(idx) = index {
                        address_seeds.push(*idx);
                    }
                }
                _ => {}
            }
        }
    }

    let walk = |seeds: Vec<SsaVarId>| -> Result<
        (BTreeSet<SsaVarId>, BTreeSet<(StackSlotBase, i64)>),
        SpecializationRefusal,
    > {
        let mut vars = BTreeSet::new();
        let mut slots = BTreeSet::new();
        let mut work = seeds;
        let mut steps = 0usize;
        while let Some(v) = work.pop() {
            if probe.interrupted_at(steps) {
                return Err(SpecializationRefusal::Cancelled);
            }
            steps = steps.saturating_add(1);
            if !vars.insert(v) {
                continue;
            }
            if let Some(&slot) = slot_of_load_dest.get(&v)
                && slots.insert(slot)
                && let Some(stored) = slot_store_vals.get(&slot)
            {
                work.extend(stored.iter().copied());
            }
            if let Some(srcs) = backward.get(&v) {
                work.extend(srcs.iter().copied());
            }
        }
        Ok((vars, slots))
    };

    let (dispatch_vars, dispatch_slots) = walk(dispatch_seeds)?;
    let (address_vars, address_slots) = walk(address_seeds)?;
    Ok((dispatch_vars, address_vars, dispatch_slots, address_slots))
}

/// Converts an internal [`EmitError`] into a public [`SpecializationRefusal`].
const fn refusal_from_emit(error: EmitError) -> SpecializationRefusal {
    match error {
        EmitError::Exhausted(exhaustion) => SpecializationRefusal::Exhausted(exhaustion),
        EmitError::Unmaterializable => SpecializationRefusal::Unmaterializable,
        EmitError::MalformedSource => SpecializationRefusal::MalformedSource,
    }
}

/// Returns whether `variable` is an entry definition of `body` (defined at
/// entry before any instruction, and not a block-0 phi node).
fn is_entry_definition<T: Target>(body: &SsaFunction<T>, variable: &SsaVariable<T>) -> bool {
    variable.is_entry_definition()
        && body
            .block(0)
            .is_none_or(|entry| entry.find_phi_defining(variable.id()).is_none())
}

/// Computes exact live-in SSA variables for every block of `ssa` (excluding
/// each block's own phi results, which are evaluated separately on entry).
fn compute_ssa_live_in<T: Target>(
    ssa: &SsaFunction<T>,
    probe: Probe<'_>,
) -> Result<Vec<BTreeSet<SsaVarId>>, SpecializationRefusal> {
    let n = ssa.block_count();
    let var_bound = ssa.var_id_bound();
    let mut use_before_def: Vec<BitSet> = (0..n).map(|_| BitSet::new(var_bound)).collect();
    let mut def_in_block: Vec<BitSet> = (0..n).map(|_| BitSet::new(var_bound)).collect();
    let mut phi_uses_on_edge: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (b, block) in ssa.blocks().iter().enumerate() {
        let Some(defs) = def_in_block.get_mut(b) else {
            continue;
        };
        for phi in block.phi_nodes() {
            defs.insert(phi.result().index());
            for op in phi.operands() {
                let pred = op.predecessor();
                if let Some(edge_uses) = phi_uses_on_edge.get_mut(pred) {
                    edge_uses.push(op.value().index());
                }
            }
        }
        let Some(uses) = use_before_def.get_mut(b) else {
            continue;
        };
        for instr in block.instructions() {
            instr.op().for_each_use(|used| {
                let idx = used.index();
                if !defs.contains(idx) {
                    uses.insert(idx);
                }
            });
            for defined in instr.op().defs() {
                defs.insert(defined.index());
            }
        }
        if let Some(s) = succs.get_mut(b) {
            *s = block.successors().into_iter().collect();
        }
    }

    let mut live_in: Vec<BitSet> = use_before_def;
    let mut out = BitSet::new(var_bound);
    let mut changed = true;
    let mut rounds = 0usize;
    while changed {
        if probe.interrupted_at(rounds) {
            return Err(SpecializationRefusal::Cancelled);
        }
        rounds = rounds.saturating_add(1);
        changed = false;
        for b in (0..n).rev() {
            out.clear();
            if let Some(s_list) = succs.get(b) {
                for &succ in s_list {
                    if let Some(succ_in) = live_in.get(succ) {
                        out.union_with(succ_in);
                    }
                }
            }
            if let Some(edge_uses) = phi_uses_on_edge.get(b) {
                for &val_idx in edge_uses {
                    out.insert(val_idx);
                }
            }
            let Some(defs) = def_in_block.get(b) else {
                continue;
            };
            let Some(in_set) = live_in.get_mut(b) else {
                continue;
            };
            for var_idx in out.iter() {
                if !defs.contains(var_idx) && !in_set.contains(var_idx) {
                    in_set.insert(var_idx);
                    changed = true;
                }
            }
        }
    }

    Ok(live_in
        .into_iter()
        .map(|bits| bits.iter().map(SsaVarId::from_index).collect())
        .collect())
}

/// Counts total instructions plus phi nodes in `ssa`.
pub fn count_ops<T: Target>(ssa: &SsaFunction<T>) -> usize {
    ssa.blocks().iter().fold(0usize, |acc, block| {
        acc.saturating_add(block.instruction_count())
            .saturating_add(block.phi_count())
    })
}

/// Counts dispatcher-like structures in `ssa`: multi-way switches, indirect
/// jumps/calls, and natural loop headers.
pub fn count_dispatches<T: Target>(ssa: &SsaFunction<T>, context: &AnalysisContext<'_>) -> usize {
    let mut count = FunctionAnalyses::new(ssa, context).loops().len();
    for block in ssa.blocks() {
        for instr in block.instructions() {
            match instr.op() {
                SsaOp::Switch { .. } | SsaOp::IndirectBranch { .. } => {
                    count = count.saturating_add(1);
                }
                SsaOp::Call(call) if matches!(call.callee, Callee::Indirect { .. }) => {
                    count = count.saturating_add(1);
                }
                _ => {}
            }
        }
    }
    count
}

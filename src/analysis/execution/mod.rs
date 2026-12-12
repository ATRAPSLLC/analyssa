//! Static execution: running a function on what the program alone fixes.
//!
//! The values the program's input cannot change - constants, read-only image
//! bytes, and everything computed from them - are evaluated ahead of time, and
//! everything else is carried as unknown. What an execution establishes on
//! every path it explores is a fact about the program, and a pass may replace
//! the computation that produced it with its result.
//!
//! # Examples
//!
//! ```rust
//! use analyssa::{
//!     analysis::{context::AnalysisContext, execution::StaticExecution},
//!     testing,
//! };
//!
//! let ssa = testing::const_i32_return(42);
//! let context = AnalysisContext::new(testing::MACHINE);
//! let facts = StaticExecution::new(&ssa, &context).run();
//! assert!(facts.is_complete());
//! ```

mod access;
mod alignment;
mod allocation;
mod arguments;
mod arrivals;
mod atomic;
mod bank;
mod body;
mod branch;
mod continuation;
mod control;
mod datawrites;
mod dependence;
mod edges;
mod edgescalar;
mod escapes;
mod explore;
mod facts;
mod findings;
mod frame;
mod handover;
mod host;
mod inputs;
mod integer;
mod marks;
mod memory;
mod models;
mod observation;
mod provenance;
mod reads;
mod refine;
mod regions;
mod register;
mod renaming;
mod retention;
mod returning;
mod scalar;
mod shape;
mod span;
mod specialize;
mod state;
mod step;
mod thrown;
mod trace;
mod types;
mod uses;
mod value;
mod vectorreads;
mod vectorwrites;
mod writeguard;

use std::borrow::Cow;

pub use self::{
    alignment::{RealignedExtent, RootCongruence},
    allocation::{
        AllocatedProtection, Allocation, AllocationFlags, Condition, Conditions, Deallocation,
        Delivery, Duplication, FixedPlacement, FreeResult, LengthPrefix, Limit, NullSource,
        Operand, Pages, Reallocation, Test,
    },
    arguments::ArgumentBindings,
    bank::{MachineEffects, MachineOutput, Placement},
    body::{CodeMemory, CodeRefusal},
    continuation::{
        BranchContinuation, BranchSite, ContinuationBinding, EnteredCode, EntrySite, FrameWrite,
    },
    control::{ReturnAddressStorage, ReturnContract},
    datawrites::{ArgumentSet, DataWrites, printf_writes},
    dependence::{COUNTED, Dependence, LaunchShift},
    edges::{
        EdgeByteRequest, EdgeBytes, EdgeObservation, EdgeObservationPlan, EdgeRequestLimits,
        EdgeScalar, EdgeScalarRequest, EdgeSite,
    },
    facts::{
        ArgumentBytes, ByteBound, CallFacts, CallObservation, CallTargets, CodeTransfer,
        CodeTransferKind, Completion, ExecutionUsage, ExtentSource, HandOff, HandOffReason,
        LoopEffect, ObjectKind, ObservationSizeRefusal, ReadFootprint, ReplacementProof,
        StaticFacts, StorageObject, TransferOrder, UseBound, WholeValue, WrittenRanges,
    },
    findings::{
        Decision, Decisions, Ending, Finding, FindingKind, Findings, FoundObject, ReleaseFault,
        Witness,
    },
    host::{
        BitOp32Kind, CallModel, CallResolver, CallSite, CallStack, CellVariation, CodeRelifter,
        Computation, ExecutionHost, FlagTests, KernelError, Launch, LaunchCell, LibraryModel,
        MathUnaryKind, ModelControl, ModelValue, ObjectExtents, ParameterBindings,
        ProcessEnvironment, ProtectionResult, RoutineFacts, SliceKind, StringBound, StringResult,
        TextEncoding, TrimKind, ValuePredicate,
    },
    inputs::CallValues,
    integer::PartialInteger,
    marks::{Marks, UnwrittenUseKind},
    memory::{
        Allocator, AllocatorFamily, BlockSize, FreeOutcome, ImageWrite, LaunchByte, Launched,
        Lifetime, MemoryRefusal, Storing, StringScan, StringUnit, Through, Transfer, WriteSite,
        Writing,
    },
    provenance::Pointer,
    retention::{Retention, SAMPLE_STEPS, Tally},
    returning::ReturnBinding,
    span::Span,
    specialize::{
        SpecializationConfig, SpecializationMetrics, SpecializationOutcome, SpecializationRefusal,
        SpecializedFunction, Specializer,
    },
    thrown::{Exceptions, Thrown},
    value::{Address, Root, Value},
    writeguard::{
        InForce, InstructionPermissions, InstructionSourceId, InstructionSources, MemoryWriteGuard,
        ProtectionEncoding, WritePath, WriteReach,
    },
};
use crate::{
    analysis::{
        budget::{Budget, Exhaustion},
        context::AnalysisContext,
        execution::{
            access::Access, explore::Explorer, inputs::InputIndex, observation::CallSelection,
            state::State, trace::Trace,
        },
    },
    ir::{
        CallInputKey, FloatFormat, PointeeExtent, PointerReach, function::SsaFunction,
        integer::IntegerType, value::ConstValue,
    },
    pointer::PointerSize,
    target::{Endianness, Target, TypeLayout},
};

/// Evaluates a pure [`CallModel`] on concrete constant arguments in an isolated
/// execution frame and returns the computed [`ConstValue`] when the model
/// finishes normally without reading unwritten state or mutating memory.
///
/// Useful for folding pure modelled calls whose operands are already SSA
/// constants even inside blocks behind unknown branches that concrete path
/// execution does not enter.
#[must_use]
pub fn evaluate_pure_call<T: Target>(
    model: &dyn CallModel<T>,
    arguments: Vec<Value<T>>,
    context: &AnalysisContext<'_>,
    host: Option<&dyn ExecutionHost<T>>,
) -> Option<ConstValue<T>> {
    if !model.only_memory() || !model.tracks_all_memory_accesses() {
        return None;
    }
    let access = Access::new(context);
    let ptr_size = access.ptr_size();
    let dummy_ssa = SsaFunction::<T>::new(0, 0);
    let frame = frame::Frame::enter_at(
        &dummy_ssa,
        0,
        0,
        Address::new(Root::Stack, 0, ptr_size),
        Vec::new(),
        ptr_size,
    );
    let mut state = State::new(frame);
    let mut trace = Trace::new();
    let mut call = ModelCall::new(arguments, &mut state, &mut trace, access);
    if let Some(host) = host {
        call = call.with_host(host);
    }
    model.call(&mut call);
    if !matches!(call.control, ModelControl::Return) || call.read_unwritten {
        return None;
    }
    match call.returned? {
        Value::Const(value) => Some(value),
        _ => None,
    }
}

/// A static execution of one function, ready to run.
pub struct StaticExecution<'a, T: Target> {
    /// Optional host cancellation probe.
    cancelled: Option<&'a dyn Fn() -> bool>,
    /// The function.
    ssa: &'a SsaFunction<T>,
    /// The image, the target, and the budgets.
    context: &'a AnalysisContext<'a>,
    /// What the host says about calls.
    host: &'a dyn ExecutionHost<T>,
    /// The method the function is, when the host names it.
    method: Option<T::MethodRef>,
    /// Actual entered bodies selected for bounded separate observations.
    call_selection: CallSelection<'a>,
    /// Validated source requests, without adding execution trials.
    edge_plan: Option<&'a EdgeObservationPlan<'a, T>>,
    /// Owner-supplied retained edge payload reservation for this trial.
    edge_bytes: usize,
    /// Maximum distinct host-selected code transfers, when requested.
    code_transfer_limit: Option<usize>,
}

impl<'a, T: Target> StaticExecution<'a, T> {
    /// An execution of `ssa` against `context`, whose calls are all opaque.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `context` - The pointer width, the image and the budgets.
    #[must_use]
    pub fn new(ssa: &'a SsaFunction<T>, context: &'a AnalysisContext<'a>) -> Self {
        Self {
            ssa,
            context,
            host: &(),
            method: None,
            cancelled: None,
            call_selection: CallSelection::Sites(&[]),
            edge_plan: None,
            edge_bytes: 0,
            code_transfer_limit: None,
        }
    }

    /// Consults `cancelled` during execution and withholds facts when it fires.
    #[must_use]
    pub fn with_cancellation(mut self, cancelled: &'a dyn Fn() -> bool) -> Self {
        self.cancelled = Some(cancelled);
        self
    }

    /// Returns this execution answering calls through `host`.
    #[must_use]
    pub fn with_host(mut self, host: &'a dyn ExecutionHost<T>) -> Self {
        self.host = host;
        self
    }

    /// Returns this execution of the function the host knows as `method`, so
    /// a call it makes names its caller ([`CallSite::caller_method`]).
    #[must_use]
    pub fn with_method(mut self, method: T::MethodRef) -> Self {
        self.method = Some(method);
        self
    }

    /// Observes actual body entries at selected root call sites in separate SSA domains.
    ///
    /// Positions are `(block, instruction)` in this immutable root body.
    /// Duplicate or unreachable positions produce no duplicate records, and
    /// opaque or modelled calls have no entered body to observe. Execution
    /// still follows every admitted path and preserves preceding memory effects.
    /// A failed enclosing run withholds all records, including completed calls.
    /// This selects explicit sites instead of observing every root call and adds no trials.
    #[must_use]
    pub fn with_call_observations(mut self, sites: &'a [(usize, usize)]) -> Self {
        self.call_selection = CallSelection::Sites(sites);
        self
    }

    /// Observes at most `maximum` distinct actual root call-site and body pairs.
    ///
    /// Admission follows actual body entries in execution order. Repeated visits
    /// intersect an existing record without consuming another slot. Unreachable,
    /// opaque and modelled calls consume none. Execution continues after the
    /// observation limit, so its semantics and usage are unchanged; complete
    /// facts report omitted actual entries through
    /// [`StaticFacts::call_observations_truncated`].
    /// This replaces explicit site selection from [`Self::with_call_observations`].
    #[must_use]
    pub const fn with_root_call_observations(mut self, maximum: usize) -> Self {
        self.call_selection = CallSelection::Roots(maximum);
        self
    }

    /// Observes at most `maximum` distinct structural calls throughout this execution.
    ///
    /// Each record names its immediate retained parent, caller body and local
    /// call site. Ancestors consume the same bound, even without a payload;
    /// omitted ancestors never leave orphan descendants. Repeat visits meet
    /// inputs and observations in one record. Tail calls retain both their
    /// own SSA domain and the retired callers' normal-return obligations.
    /// Execution continues after observation admission stops, and incomplete
    /// enclosing executions withhold every record. This replaces root-only
    /// selection from the other call-observation builders.
    #[must_use]
    pub const fn with_transitive_call_observations(mut self, maximum: usize) -> Self {
        self.call_selection = CallSelection::Descendants(maximum);
        self
    }

    /// Observes requested normal target edges inside already-admitted invocation contexts.
    ///
    /// `maximum_bytes` reserves retained edge payload for this whole trial, across
    /// root and selected calls. Overflow does not stop execution; the result exposes
    /// [`StaticFacts::edge_output_exhausted`] for the owner's publication decision.
    /// Final aggregate output admission must count all channels without subtracting
    /// this reservation twice. Requests never add trials or grant source admission.
    #[must_use]
    pub const fn with_edge_observations(
        mut self,
        plan: &'a EdgeObservationPlan<'a, T>,
        maximum_bytes: usize,
    ) -> Self {
        self.edge_plan = Some(plan);
        self.edge_bytes = maximum_bytes;
        self
    }

    /// Requests bounded observations of the source transfers selected by the host.
    #[must_use]
    pub const fn with_code_transfers(mut self, maximum: usize) -> Self {
        self.code_transfer_limit = Some(maximum);
        self
    }

    /// Explores every path of the function and returns what they established.
    #[must_use]
    pub fn run(self) -> StaticFacts<T> {
        let width = self.context.machine().ptr_size;
        let mut ranges = self.host.disjoint_numeric_ranges();
        ranges.retain(|range| {
            range.start < range.end
                && width.mask_unsigned(range.start) == range.start
                && width.mask_unsigned(range.end.saturating_sub(1)) == range.end.saturating_sub(1)
        });
        let context = (*self.context).with_disjoint_numeric(&ranges);
        Explorer::new(self.ssa, self.method, &context, self.host)
            .with_cancellation(self.cancelled)
            .with_call_selection(self.call_selection)
            .with_edge_observations(self.edge_plan, self.edge_bytes)
            .with_code_transfers(self.code_transfer_limit)
            .run()
    }
}

/// One call, as a [`CallModel`] sees it.
///
/// Actual values are captured before the call transfers control, including
/// before a tail call releases its caller's storage. [`Self::argument`],
/// [`Self::address`] and [`Self::integer`] use ordinary argument indices;
/// [`Self::implicit_input`] reads a separate host-defined semantic key.
///
/// Memory operations act on the current execution state. Return a known value
/// through [`Self::return_value`] and set exceptional or nonreturning control
/// through [`Self::set_control`]. An omitted or explicitly unknown normal
/// return retains possible private-stack aliases from either input domain.
///
/// The executor owns configured call and data limits. Every byte a memory
/// operation reads, writes or inspects costs one step of
/// [`Budget::ExecutionSteps`],
/// as the loop the model stands for would, charged when the model returns: a
/// model that copies a buffer costs what copying it a byte at a time does. Incomplete executions withhold every fact,
/// including modeled results.
pub struct ModelCall<'a, T: Target> {
    /// Ordinary arguments followed by separately keyed implicit values.
    arguments: Vec<Value<T>>,
    /// Length of the ordinary prefix; implicit values never increase language arity.
    ordinary_count: usize,
    /// Borrowed immutable lookup shared by the model's alternatives.
    input_index: Option<&'a InputIndex>,
    /// The start of the object each ordinary argument is a pointer into,
    /// in argument order.
    objects: &'a [Option<Address>],
    /// How far the routine reaches through its arguments, by position,
    /// where a declaration bounds it.
    reaches: &'a [PointerReach],
    /// The bytes each of `reaches` whose count memory holds reaches, by its
    /// position there, read where the call begins: `None` for every other
    /// reach, and for one whose count the run does not know.
    held_counts: Vec<Option<u64>>,
    /// The path the call runs on.
    state: &'a mut State<T>,
    /// The path's trace, where writes are recorded.
    trace: &'a mut Trace,
    /// Loads and stores.
    access: Access<'a>,
    /// Optional host environment for string-pool lookup and coercion policy.
    host: Option<&'a dyn ExecutionHost<T>>,
    /// What the call returns, once the model says.
    returned: Option<Value<T>>,
    /// The numbers what the call returns may be beyond what its value says,
    /// where the model states them ([`Self::return_value_in`]).
    returned_span: Option<Span>,
    /// How this alternative transfers control.
    control: ModelControl,
    /// Steps the memory operations have cost: one per byte each spans.
    work: usize,
    /// Whether the model read bytes no write had reached.
    read_unwritten: bool,
    /// Whether this alternative is the call's failure, where the model says.
    failed: Option<bool>,
}

impl<'a, T: Target> ModelCall<'a, T> {
    /// Opens a call for a model.
    const fn new(
        arguments: Vec<Value<T>>,
        state: &'a mut State<T>,
        trace: &'a mut Trace,
        access: Access<'a>,
    ) -> Self {
        Self {
            ordinary_count: arguments.len(),
            input_index: None,
            objects: &[],
            reaches: &[],
            held_counts: Vec::new(),
            arguments,
            state,
            trace,
            access,
            host: None,
            returned: None,
            returned_span: None,
            control: ModelControl::Return,
            work: 0,
            read_unwritten: false,
            failed: None,
        }
    }

    /// Returns the steps the model's memory operations have cost.
    const fn work(&self) -> usize {
        self.work
    }

    /// Charges the `bytes` one memory operation spans.
    const fn charge(&mut self, bytes: usize) {
        self.work = self.work.saturating_add(bytes);
    }

    /// Sets the ordinary argument boundary and the separately keyed suffix.
    const fn with_implicit_inputs(mut self, ordinary_count: usize, index: &'a InputIndex) -> Self {
        self.ordinary_count = ordinary_count;
        self.input_index = Some(index);
        self
    }

    /// Attaches the execution host for string-pool lookups and coercion policy.
    #[must_use]
    pub const fn with_host(mut self, host: &'a dyn ExecutionHost<T>) -> Self {
        self.host = Some(host);
        self
    }

    /// States the start of the object each ordinary argument is a pointer
    /// into, in argument order, which the model's accesses through it are
    /// judged against ([`Self::pointer`]).
    #[must_use]
    pub const fn with_objects(mut self, objects: &'a [Option<Address>]) -> Self {
        self.objects = objects;
        self
    }

    /// States how far the routine reaches through its arguments, by
    /// position, where a declaration bounds it ([`Self::reach`]).
    ///
    /// A count memory holds is read here, where the call begins, as the
    /// routine reads it before it writes anything: `accept` reads `*addrlen`
    /// and then writes back what it used. A count the call cannot read, a
    /// cell the argument names nowhere or bytes nobody knows, bounds nothing;
    /// a routine handed a bad pointer for it reports that, and the run is not
    /// refused for it. Stated after the objects the arguments point into
    /// ([`Self::with_objects`]), which the read is judged against.
    #[must_use]
    pub fn with_reaches(mut self, reaches: &'a [PointerReach]) -> Self {
        self.reaches = reaches;
        self.held_counts = reaches
            .iter()
            .map(|reach| match reach.extent {
                PointeeExtent::ThroughArgument {
                    index,
                    count_bytes,
                    element_bytes,
                } => self
                    .load_cell(usize::try_from(index).ok()?, usize::from(count_bytes))?
                    .ok()?
                    .native_count(self.ptr_size())
                    .and_then(|count| u64::try_from(count).ok())?
                    .checked_mul(u64::from(element_bytes)),
                _ => None,
            })
            .collect();
        self
    }

    /// States the objects the access the model makes next goes through.
    fn through(&mut self, through: Through) {
        self.state.memory_mut().set_through(through);
    }

    /// Takes the model's result, retaining possible input-derived stack aliases.
    ///
    /// An absent or unknown result can contain bits supplied through ordinary arguments, implicit inputs or staged stack
    /// candidates. Carrying that provenance prevents subsequent unknown
    /// stores from treating the result as disjoint from private stack storage.
    /// Refusal leaves the invocation stopped and publishes no partial result.
    fn take_returned(&mut self) -> Option<Value<T>> {
        if self.control == ModelControl::Return
            && self
                .returned
                .as_ref()
                .is_none_or(|value| matches!(value, Value::Unknown))
            && self.stack_input()
        {
            return Some(Value::StackDerived);
        }
        self.returned.take()
    }

    /// Checks every possible input for private-stack bits under the shared limits.
    fn stack_input(&self) -> bool {
        for value in &self.arguments {
            if value.may_reference_stack() {
                return true;
            }
        }
        false
    }

    /// How many ordinary arguments the call passes: those
    /// [`Self::argument`] indexes, without the implicit inputs.
    #[must_use]
    pub const fn argument_count(&self) -> usize {
        self.ordinary_count
    }

    /// Returns the control outcome set by the model.
    #[must_use]
    pub const fn control(&self) -> ModelControl {
        self.control
    }

    /// States whether this alternative is the call's failure, which a
    /// location a kernel reports failure in apart from the result holds
    /// ([`Placement::Failure`]).
    pub const fn set_failed(&mut self, failed: bool) {
        self.failed = Some(failed);
    }

    /// Whether this alternative is the call's failure, where the model said.
    #[must_use]
    pub const fn failed(&self) -> Option<bool> {
        self.failed
    }

    /// Establishes how this alternative transfers control.
    ///
    /// Non-returning and trapping calls remain observable and prevent loop
    /// replacement. `Unsupported` withholds the whole execution's facts.
    /// Configured exhaustion is latched: subsequent model decisions cannot resume
    /// effects or publish a normal return.
    pub fn set_control(&mut self, control: ModelControl) {
        if matches!(self.control, ModelControl::Exhausted(_)) {
            return;
        }
        self.control = control;
        if control != ModelControl::Return {
            self.trace.taint();
        }
    }

    /// Returns ordinary argument `index`, excluding implicit and staged inputs.
    #[must_use]
    pub fn argument(&self, index: usize) -> Option<&Value<T>> {
        self.arguments.get(..self.ordinary_count)?.get(index)
    }

    /// The C++ exceptions the run has thrown and not yet finished handling.
    #[must_use]
    pub fn exceptions(&self) -> &Exceptions<T> {
        self.state.exceptions()
    }

    /// The C++ exceptions, for a model that throws, catches or finishes with
    /// one.
    pub fn exceptions_mut(&mut self) -> &mut Exceptions<T> {
        self.trace.taint();
        self.state.exceptions_mut()
    }

    /// Returns the last value supplied for the host-defined semantic input `key`.
    ///
    /// Key interpretation belongs to the same host contract as the call's ABI.
    /// An absent key returns `None`.
    /// Ordinary argument indices never address this keyed domain.
    #[must_use]
    pub fn implicit_input(&self, key: CallInputKey) -> Option<&Value<T>> {
        let position = self.input_index?.get(key)?;
        self.arguments
            .get(self.ordinary_count.checked_add(position)?)
    }

    /// Returns argument `index` as an address, when it names one.
    #[must_use]
    pub fn address(&self, index: usize) -> Option<Address> {
        self.access.address_of(self.argument(index)?, None)
    }

    /// Returns argument `index` as a pointer the model reaches memory
    /// through, when it names an address: with the object the caller formed
    /// it into, which every access through it is judged against.
    #[must_use]
    pub fn pointer(&self, index: usize) -> Option<Pointer> {
        let object = self.objects.get(index).copied().flatten();
        Some(Pointer::new(self.address(index)?, object))
    }

    /// The most bytes the routine reaches through argument `index`, as its
    /// declaration bounds it ([`Self::with_reaches`]): the tightest of the
    /// bounds stated, where one an argument counts is read from that
    /// argument as a known count (`read(fd, buf, 1024)` reaches 1,024 bytes
    /// of `buf`), and one an argument points at from the memory there when
    /// the call began (`accept`'s `*addrlen`, [`Self::with_reaches`]). `None`
    /// where nothing bounds it, a count nobody knows included.
    #[must_use]
    pub fn reach(&self, index: usize) -> Option<u64> {
        self.reaches
            .iter()
            .zip(self.held_counts.iter().copied())
            .filter(|(reach, _)| usize::try_from(reach.arg).is_ok_and(|arg| arg == index))
            .filter_map(|(reach, held)| match reach.extent {
                PointeeExtent::Bytes(bytes) | PointeeExtent::Object { bytes } => Some(bytes),
                PointeeExtent::InArgument {
                    index,
                    element_bytes,
                } => u64::try_from(self.count(usize::try_from(index).ok()?)?)
                    .ok()?
                    .checked_mul(u64::from(element_bytes)),
                PointeeExtent::ThroughArgument { .. } => held,
                PointeeExtent::Unbounded => None,
            })
            .min()
    }

    /// Returns argument `index` as an integer, when it is a known one.
    #[must_use]
    pub fn integer(&self, index: usize) -> Option<i64> {
        self.argument(index)?.integer()
    }

    /// Resolves a [`Value`] holding a string literal (`ConstValue::String` via the
    /// host string pool or `ConstValue::DecryptedString`) to its UTF-8 text.
    #[must_use]
    pub fn resolve_string_value<'b>(&'b self, value: &'b Value<T>) -> Option<Cow<'b, str>> {
        match value.constant()? {
            ConstValue::DecryptedString(text) => Some(Cow::Borrowed(text.as_ref())),
            ConstValue::String(id) => self.host?.resolve_string(*id).map(Cow::Borrowed),
            _ => None,
        }
    }

    /// Returns argument `index` as a string, resolving interned string-pool IDs.
    #[must_use]
    pub fn string_arg(&self, index: usize) -> Option<Cow<'_, str>> {
        self.resolve_string_value(self.argument(index)?)
    }

    /// Returns argument `index` coerced to its string representation (strings
    /// verbatim, numbers/booleans formatted canonically, bytes hex-formatted).
    #[must_use]
    pub fn coerced_string_arg(&self, index: usize) -> Option<Cow<'_, str>> {
        let value = self.argument(index)?;
        if let Some(text) = self.resolve_string_value(value) {
            return Some(text);
        }
        if let Some(bytes) = self.bytes_arg(index) {
            let mut out = String::with_capacity(bytes.len().saturating_mul(2).saturating_add(2));
            out.push_str("0x");
            for byte in bytes {
                let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{byte:02X}"));
            }
            return Some(Cow::Owned(out));
        }
        match value.constant()? {
            ConstValue::True => Some(Cow::Borrowed("True")),
            ConstValue::False => Some(Cow::Borrowed("False")),
            ConstValue::I8(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::I16(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::I32(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::I64(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::U8(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::U16(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::U32(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::U64(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::NativeInt(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::NativeUInt(v) => Some(Cow::Owned(v.to_string())),
            ConstValue::Float(v) => Some(Cow::Owned(v.decimal())),
            _ => None,
        }
    }

    /// Returns argument `index` as raw bytes when it holds a managed byte buffer
    /// or byte-element [`ConstValue::DecryptedArray`].
    #[must_use]
    pub fn bytes_arg(&self, index: usize) -> Option<&[u8]> {
        let value = self.argument(index)?;
        if let Some(address) = value.address()
            && let Some(bytes) = self.state.managed_bytes(address)
        {
            return Some(bytes);
        }
        value.constant()?.as_bytes()
    }

    /// Returns argument `index` as a signed 64-bit integer, including numeric
    /// string coercion (decimal and `0x` hex prefixes) when `coerce_strings`
    /// is enabled or the host enables numeric-string coercion.
    #[must_use]
    pub fn integer_coerced(&self, index: usize, coerce_strings: bool) -> Option<i64> {
        let value = self.argument(index)?;
        if let Some(int) = value.integer() {
            return Some(int);
        }
        match value.constant()? {
            ConstValue::True => Some(1),
            ConstValue::False => Some(0),
            ConstValue::Float(v) => v.to_integer().and_then(|n| i64::try_from(n).ok()),
            ConstValue::DecryptedString(_) | ConstValue::String(_)
                if coerce_strings
                    || self
                        .host
                        .is_some_and(ProcessEnvironment::coerces_numeric_strings) =>
            {
                let text = self.resolve_string_value(value)?;
                parse_coerced_i64(text.as_ref())
            }
            _ => None,
        }
    }

    /// Returns argument `index` as a finite `f64`, coercing integers, booleans,
    /// and (when permitted) numeric strings.
    #[must_use]
    pub fn float_coerced(&self, index: usize, coerce_strings: bool) -> Option<f64> {
        let value = self.argument(index)?;
        match value.constant()? {
            ConstValue::Float(v) => match v.format() {
                FloatFormat::Double => u64::try_from(v.bits()).ok().map(f64::from_bits),
                FloatFormat::Single => u32::try_from(v.bits())
                    .ok()
                    .map(|bits| f64::from(f32::from_bits(bits))),
                _ => v.decimal().parse::<f64>().ok(),
            },
            ConstValue::True => Some(1.0),
            ConstValue::False => Some(0.0),
            ConstValue::DecryptedString(_) | ConstValue::String(_)
                if coerce_strings
                    || self
                        .host
                        .is_some_and(ProcessEnvironment::coerces_numeric_strings) =>
            {
                let text = self.resolve_string_value(value)?;
                parse_coerced_f64(text.as_ref())
            }
            _ =>
            {
                #[allow(clippy::cast_precision_loss)]
                value.integer().map(|v| v as f64)
            }
        }
    }

    /// Returns a freshly computed string value, enforcing `Budget::ExecutionBufferBytes`.
    pub fn return_string(&mut self, text: String) {
        let limit = self.access.buffer_limit();
        if text.len() > limit {
            self.set_control(ModelControl::Exhausted(Exhaustion {
                budget: Budget::ExecutionBufferBytes,
                limit,
                demand: text.len(),
            }));
            return;
        }
        self.charge(1.max(text.len() / 1024));
        self.return_value(Value::Const(ConstValue::DecryptedString(
            text.into_boxed_str(),
        )));
    }

    /// Returns a freshly computed byte buffer, enforcing `Budget::ExecutionBufferBytes`.
    pub fn return_bytes(&mut self, bytes: Vec<u8>) {
        let limit = self.access.buffer_limit();
        if bytes.len() > limit {
            self.set_control(ModelControl::Exhausted(Exhaustion {
                budget: Budget::ExecutionBufferBytes,
                limit,
                demand: bytes.len(),
            }));
            return;
        }
        self.charge(1.max(bytes.len() / 1024));
        if let Some(address) = self.state.allocate_managed_bytes(bytes) {
            self.return_value(Value::Addr(address));
        }
    }

    /// Allocates a managed array pre-populated with `elements`, enforcing
    /// `Budget::ExecutionBufferBytes`.
    pub fn allocate_managed_array(&mut self, elements: Vec<Value<T>>) -> Option<Address> {
        let limit = self.access.buffer_limit();
        if elements.len() > limit {
            self.set_control(ModelControl::Exhausted(Exhaustion {
                budget: Budget::ExecutionBufferBytes,
                limit,
                demand: elements.len(),
            }));
            return None;
        }
        self.charge(elements.len());
        self.state.allocate_managed_array_with(elements)
    }

    /// Returns the elements of a managed array passed in argument `index`, when known.
    #[must_use]
    pub fn managed_array_elements(&self, index: usize) -> Option<&[Value<T>]> {
        let address = self.argument(index)?.address()?;
        self.state.managed_array_elements(address)
    }

    /// Reads a static/global field from the current execution state.
    #[must_use]
    pub fn read_static_field(&self, field: &T::FieldRef) -> Value<T> {
        self.state.static_field(field)
    }

    /// Writes a static/global field in the current execution state.
    pub fn write_static_field(&mut self, field: T::FieldRef, value: Value<T>) {
        self.state.set_static_field(field, value);
    }

    /// Returns the configured buffer byte limit for synthesized values.
    #[must_use]
    pub fn buffer_limit(&self) -> usize {
        self.access.buffer_limit()
    }

    /// Returns argument `index` as an unsigned count at the pointer width,
    /// when it is a known integer ([`Value::native_count`]).
    #[must_use]
    pub fn count(&self, index: usize) -> Option<u128> {
        self.argument(index)?.native_count(self.ptr_size())
    }

    /// Returns the pointer-width value held in the cell argument `index`
    /// points at, as memory holds it: a count, or an address a call wrote
    /// there (`NtAllocateVirtualMemory`'s `BaseAddress` and `RegionSize`).
    /// `None` where the argument names no cell, or memory refuses the read,
    /// which it records.
    #[must_use]
    pub fn cell(&mut self, index: usize) -> Option<Value<T>> {
        match self.load_cell(index, self.ptr_size().bytes())? {
            Ok(value) => Some(value),
            Err(reason) => {
                self.state.memory_mut().refuse(reason);
                self.trace.taint();
                None
            }
        }
    }

    /// Loads the unsigned integer, `bytes` wide, held in the cell argument
    /// `index` points at, charged and traced as the call's read of it: what
    /// memory answers, a refusal included, for the caller to judge. `None`
    /// where the argument names no cell or no integer is that wide.
    fn load_cell(&mut self, index: usize, bytes: usize) -> Option<Result<Value<T>, MemoryRefusal>> {
        let cell = self.pointer(index)?;
        let bits = u32::try_from(bytes.checked_mul(8)?).ok()?;
        let layout = TypeLayout::integer(IntegerType::new(bits, false)?);
        self.through(Through {
            reads: cell.object(),
            writes: None,
            storing: None,
        });
        self.charge(bytes);
        if let Some(uses) = &self.trace.uses {
            uses.access(cell.address(), bytes);
        }
        Some(
            self.access
                .load_layout::<T>(self.state.memory(), cell.address(), layout),
        )
    }

    /// Writes `value` as an unsigned count at the pointer width where
    /// `pointer` points, in the target's byte order; unknown bytes where the
    /// order is not stated.
    pub fn write_count(&mut self, pointer: impl Into<Pointer>, value: u64) {
        self.write_integer(pointer, value, self.ptr_size().bytes());
    }

    /// Writes the low `len` bytes of `value`, at most eight, where `pointer`
    /// points, in the target's byte order; unknown bytes where the order is
    /// not stated or `len` is wider.
    pub fn write_integer(&mut self, pointer: impl Into<Pointer>, value: u64, len: usize) {
        let pointer = pointer.into();
        let Some(order) = self.access.byte_order() else {
            self.write_unknown(pointer, len);
            return;
        };
        let bytes = match order {
            Endianness::Little => value.to_le_bytes(),
            Endianness::Big => value.to_be_bytes(),
        };
        let start = match order {
            Endianness::Little => 0,
            Endianness::Big => bytes.len().saturating_sub(len),
        };
        match bytes.get(start..start.saturating_add(len)) {
            Some(cell) => self.write(pointer, cell),
            None => self.write_unknown(pointer, len),
        }
    }

    /// Returns the pointer width.
    #[must_use]
    pub fn ptr_size(&self) -> PointerSize {
        self.access.ptr_size()
    }

    /// Returns the bytes `pointer` points at through the first equal to
    /// `stop`, at most `len` of them, as `memccpy` reads them: those through
    /// the stop byte where it lies among them, all `len` where none does.
    /// Only the bytes read are admitted, charged and recorded.
    ///
    /// `None` where a byte before either end is unknown, or memory refuses
    /// one of those read.
    #[must_use]
    pub fn read_through(
        &mut self,
        pointer: impl Into<Pointer>,
        stop: u8,
        len: usize,
    ) -> Option<Vec<u8>> {
        let pointer = pointer.into();
        let address = pointer.address();
        self.through(Through {
            reads: pointer.object(),
            writes: None,
            storing: None,
        });
        let run = self.access.known_run(
            self.state.memory(),
            address,
            len.min(self.access.buffer_limit()),
        );
        let read = match run.iter().position(|byte| *byte == stop) {
            Some(at) => at.saturating_add(1),
            None if run.len() == len => len,
            None => {
                self.trace.taint();
                if let Some(uses) = &self.trace.uses {
                    uses.unresolved();
                }
                return None;
            }
        };
        self.charge(read);
        if let Some(uses) = &self.trace.uses {
            uses.access(address, read);
        }
        if let Some(reason) = self.state.memory().admit(address, read, Transfer::Read) {
            self.state.memory_mut().refuse(reason);
            self.trace.taint();
            return None;
        }
        self.inspect(address, read);
        self.state.memory().note_read(address, read);
        run.get(..read).map(<[u8]>::to_vec)
    }

    /// Returns the `len` bytes `pointer` points at, when all of them are
    /// known.
    #[must_use]
    pub fn read(&mut self, pointer: impl Into<Pointer>, len: usize) -> Option<Vec<u8>> {
        let pointer = pointer.into();
        let address = pointer.address();
        self.through(Through {
            reads: pointer.object(),
            writes: None,
            storing: None,
        });
        if len > self.access.buffer_limit() {
            self.trace.taint();
            if let Some(uses) = &self.trace.uses {
                uses.unresolved();
            }
            return None;
        }
        self.charge(len);
        if let Some(uses) = &self.trace.uses {
            uses.access(address, len);
        }
        if let Some(reason) = self.state.memory().admit(address, len, Transfer::Read) {
            self.state.memory_mut().refuse(reason);
            self.trace.taint();
            return None;
        }
        self.inspect(address, len);
        self.state.memory().note_read(address, len);
        let run = self.access.known_run(self.state.memory(), address, len);
        if run.len() != len {
            self.trace.taint();
            return None;
        }
        Some(run)
    }

    /// Returns the bytes of a string's units before its terminator when it
    /// occurs within `limit` units.
    ///
    /// The configured string bound further limits `limit`. Unknown data or a
    /// missing terminator return `None` and prevent loop replacement. Invalid
    /// object lifetimes or extents withhold the execution's facts.
    #[must_use]
    pub fn read_string(
        &mut self,
        pointer: impl Into<Pointer>,
        unit: StringUnit,
        limit: usize,
    ) -> Option<Vec<u8>> {
        let pointer = pointer.into();
        let address = pointer.address();
        self.through(Through {
            reads: pointer.object(),
            writes: None,
            storing: None,
        });
        let scan = self
            .access
            .read_string(self.state.memory(), address, unit, limit);
        if let Ok(scan) = &scan {
            self.inspect(address, scan.inspected);
        }
        match scan {
            Ok(StringScan {
                string: Some(bytes),
                inspected,
                ..
            }) => {
                self.charge(inspected);
                if let Some(uses) = &self.trace.uses {
                    uses.access(address, bytes.len().saturating_add(unit.bytes()));
                }
                Some(bytes)
            }
            Ok(StringScan {
                string: None,
                inspected,
                ..
            }) => {
                self.charge(inspected);
                self.trace.taint();
                if let Some(uses) = &self.trace.uses {
                    uses.unresolved();
                }
                None
            }
            Err(reason) => {
                self.trace.taint();
                self.state.memory_mut().refuse(reason);
                None
            }
        }
    }

    /// Returns a string's units read through `pointer` up to `bound` units,
    /// as a routine bounded by that many reads them: the bytes before its
    /// terminator and `true` where one lies within `bound` units, or the
    /// `bound` units' bytes and `false` where none of them is one (`strnlen`,
    /// `strncpy`).
    ///
    /// `None` where a byte it needs is unknown, or where the configured
    /// string and buffer bounds stop the read short of `bound` units; invalid
    /// object lifetimes or extents
    /// withhold the execution's facts, as [`Self::read_string`]'s do.
    #[must_use]
    pub fn read_bounded_string(
        &mut self,
        pointer: impl Into<Pointer>,
        unit: StringUnit,
        bound: usize,
    ) -> Option<(Vec<u8>, bool)> {
        let pointer = pointer.into();
        let address = pointer.address();
        self.through(Through {
            reads: pointer.object(),
            writes: None,
            storing: None,
        });
        let scan = self
            .access
            .read_units(self.state.memory(), address, unit, bound);
        if let Ok(scan) = &scan {
            self.inspect(address, scan.inspected);
        }
        let whole = bound <= self.access.string_units(unit);
        match scan {
            Ok(StringScan {
                string: Some(bytes),
                inspected,
                filled,
            }) if !filled || whole => {
                self.charge(inspected);
                if let Some(uses) = &self.trace.uses {
                    uses.access(address, inspected);
                }
                Some((bytes, !filled))
            }
            Ok(StringScan { inspected, .. }) => {
                self.charge(inspected);
                self.trace.taint();
                if let Some(uses) = &self.trace.uses {
                    uses.unresolved();
                }
                None
            }
            Err(reason) => {
                self.trace.taint();
                self.state.memory_mut().refuse(reason);
                None
            }
        }
    }

    /// Returns the number of units before a terminator found within `limit`
    /// units.
    ///
    /// Uses the configured string bound and the same address and lifetime
    /// checks as [`Self::read_string`] while retaining no byte buffer. The
    /// terminator counts toward `limit`, but not the returned length. Unknown
    /// data or a missing bounded terminator return `None` and prevent loop
    /// replacement. Invalid lifetimes or extents withhold the execution's facts.
    ///
    /// # Examples
    ///
    /// A model callback can inspect an argument's bounded length without
    /// allocating a copy of its contents.
    ///
    /// ```rust
    /// use analyssa::{
    ///     analysis::execution::{ModelCall, StringUnit},
    ///     target::Target,
    /// };
    ///
    /// fn argument_length<T: Target>(call: &mut ModelCall<'_, T>, limit: usize) -> Option<usize> {
    ///     let pointer = call.pointer(0)?;
    ///     call.string_length(pointer, StringUnit::Byte, limit)
    /// }
    /// ```
    #[must_use]
    pub fn string_length(
        &mut self,
        pointer: impl Into<Pointer>,
        unit: StringUnit,
        limit: usize,
    ) -> Option<usize> {
        let pointer = pointer.into();
        let address = pointer.address();
        self.through(Through {
            reads: pointer.object(),
            writes: None,
            storing: None,
        });
        let scan = self
            .access
            .string_length(self.state.memory(), address, unit, limit);
        if let Ok(scan) = &scan {
            self.inspect(address, scan.inspected);
        }
        match scan {
            Ok(StringScan {
                string: Some(length),
                inspected,
                ..
            }) => {
                self.charge(inspected);
                if let Some(uses) = &self.trace.uses {
                    uses.access(
                        address,
                        unit.span(length.saturating_add(1)).unwrap_or(usize::MAX),
                    );
                }
                Some(length)
            }
            Ok(StringScan {
                string: None,
                inspected,
                ..
            }) => {
                self.charge(inspected);
                self.trace.taint();
                if let Some(uses) = &self.trace.uses {
                    uses.unresolved();
                }
                None
            }
            Err(reason) => {
                self.trace.taint();
                self.state.memory_mut().refuse(reason);
                None
            }
        }
    }

    /// Whether a model may write `len` bytes byte by byte: at most the
    /// buffer limit
    /// ([`Budget::ExecutionBufferBytes`]).
    /// A longer write makes
    /// its bytes unknown instead ([`Self::write_unknown`]), as a write of
    /// bytes nobody knows would, which forgets a span at once.
    pub fn writes_exactly(&self, len: usize) -> bool {
        len <= self.access.buffer_limit()
    }

    /// Writes `bytes` where `pointer` points.
    pub fn write(&mut self, pointer: impl Into<Pointer>, bytes: &[u8]) {
        let pointer = pointer.into();
        let address = pointer.address();
        if !self.writes_exactly(bytes.len()) {
            self.write_unknown(pointer, bytes.len());
            return;
        }
        self.through(Through {
            reads: None,
            writes: pointer.object(),
            storing: None,
        });
        self.charge(bytes.len());
        self.access
            .record_write(self.state, self.trace, address, bytes.len(), None);
        self.access
            .write_bytes(self.state.memory_mut(), address, bytes);
    }

    /// Fills `len` bytes with `byte`.
    ///
    /// Records loop writes and checks the whole object span before writing.
    /// The repeated byte is streamed without allocating an intermediate buffer.
    pub fn fill(&mut self, pointer: impl Into<Pointer>, byte: u8, len: usize) {
        let pointer = pointer.into();
        let address = pointer.address();
        if !self.writes_exactly(len) {
            self.write_unknown(pointer, len);
            return;
        }
        self.through(Through {
            reads: None,
            writes: pointer.object(),
            storing: None,
        });
        self.charge(len);
        self.access
            .record_write(self.state, self.trace, address, len, None);
        self.access
            .fill_byte(self.state.memory_mut(), address, byte, len);
    }

    /// Copies the `len` bytes the pointer argument `source` points at to
    /// where `destination` points, as they are before the call, unknown
    /// bytes included; an unknown source forgets what the destination held.
    /// The source's bytes are judged against the object the caller formed
    /// the argument into. A copy longer than a model writes byte by byte
    /// ([`Self::writes_exactly`]) makes the destination's bytes unknown.
    pub fn copy(&mut self, destination: impl Into<Pointer>, source: usize, len: usize) {
        let destination = destination.into();
        if !self.writes_exactly(len) {
            self.write_unknown(destination, len);
            return;
        }
        let source_object = self.objects.get(source).copied().flatten();
        let source = self.argument(source).cloned().unwrap_or(Value::Unknown);
        self.through(Through {
            reads: source_object,
            writes: destination.object(),
            storing: None,
        });
        let destination = destination.address();
        self.charge(len);
        if let Some(uses) = &self.trace.uses {
            if let Some(address) = self.access.address_of(&source, None) {
                uses.access(address, len);
            } else {
                uses.unresolved();
            }
        }
        if self
            .access
            .copy_model(self.state.memory_mut(), destination, &source, len)
        {
            self.access
                .record_write(self.state, self.trace, destination, len, None);
        } else {
            self.trace.taint();
        }
    }

    /// Writes the pointer `value` where `pointer` points.
    pub fn write_address(&mut self, pointer: impl Into<Pointer>, value: Address) {
        let pointer = pointer.into();
        let address = pointer.address();
        self.through(Through {
            reads: None,
            writes: pointer.object(),
            storing: None,
        });
        let len = self.ptr_size().bytes();
        self.charge(len);
        self.access
            .record_write(self.state, self.trace, address, len, None);
        self.access
            .write_address(self.state.memory_mut(), address, value);
    }

    /// Writes `len` bytes nobody knows where `pointer` points.
    pub fn write_unknown(&mut self, pointer: impl Into<Pointer>, len: usize) {
        let pointer = pointer.into();
        let address = pointer.address();
        self.through(Through {
            reads: None,
            writes: pointer.object(),
            storing: None,
        });
        // Forgetting a span costs what it held, not its length: charged at
        // most as a write the model makes byte by byte.
        self.charge(len.min(self.access.buffer_limit()));
        self.access
            .record_write(self.state, self.trace, address, len, None);
        self.access
            .write_unknown(self.state.memory_mut(), address, len);
    }

    /// Places fresh pages over the `len` bytes at `address` under
    /// `permissions`, as the kernel does mapping there: zeros where `zeroed`
    /// (`mmap` with `MAP_FIXED`), nothing a read takes otherwise (`munmap`
    /// with no access, or a file's bytes). The bytes lie in the image's
    /// addresses or in a live block a mapping made, from its start up to the
    /// most it may hold. What they held goes, code among it: a byte no write
    /// reached since reads zero, or nothing.
    ///
    /// Returns whether it placed them. A span in neither, or one that wraps,
    /// is none the call maps, and leaves the call unmodeled. Pages the host
    /// cannot follow a change of are placed nowhere, and the path hands
    /// control on there ([`ModelControl::HandOff`]); a protection it refuses
    /// over them stops the execution as a refused protection change does.
    pub fn replace_pages(
        &mut self,
        address: Address,
        len: usize,
        permissions: InstructionPermissions,
        zeroed: bool,
    ) -> bool {
        let placeable = len != 0
            && address.pointer_size() == self.ptr_size()
            && matches!(address.root(), Root::Symbol | Root::Heap(_))
            && address.linear_prefix_len(len) == len
            && address
                .offset_at(len.saturating_sub(1))
                .is_some_and(|last| last >= address.offset() && last < i64::MAX);
        if !placeable {
            self.set_control(ModelControl::Unsupported);
            return false;
        }
        if self
            .access
            .admit_mapping(self.state.memory_mut(), address, len)
            .is_err()
        {
            self.set_control(ModelControl::HandOff);
            return false;
        }
        // Mapping costs what a write of unknown bytes over the span does.
        self.charge(len.min(self.access.buffer_limit()));
        self.access
            .record_write(self.state, self.trace, address, len, None);
        if !self.state.memory_mut().replace_pages(address, len, zeroed) {
            self.set_control(ModelControl::Unsupported);
            return false;
        }
        self.protect_code(address, len, permissions).is_some()
    }

    /// Places fresh pages somewhere in the live block `root` a mapping made,
    /// at an offset nobody knows ([`Value::Within`]), as a mapping placed
    /// there does: every byte of the block, and every byte another root may
    /// name of it, may now be one of them, so none is known, and what any
    /// protection change left in force there no longer is, the change
    /// covering all of it ([`InstructionSources::forget_permissions`]).
    ///
    /// Returns whether it placed them. Another root leaves the call
    /// unmodeled; pages the host cannot follow a change of, as code may lie
    /// there, are placed nowhere, and the path hands control on there
    /// ([`ModelControl::HandOff`]).
    pub fn replace_pages_within(&mut self, root: Root) -> bool {
        if !matches!(root, Root::Heap(_)) || self.state.memory().made_by(root).is_none() {
            self.set_control(ModelControl::Unsupported);
            return false;
        }
        if let Some(uses) = &self.trace.uses {
            uses.unresolved();
        }
        if self
            .access
            .unresolved_write_refusal(self.state.memory_mut(), WriteReach::Within(root), None)
            .is_some()
        {
            self.set_control(ModelControl::HandOff);
            return false;
        }
        self.trace.taint();
        let width = self.ptr_size();
        let memory = self.state.memory_mut();
        memory.instruction_sources_mut().dirty_fetch();
        memory.store_unknown_within(root);
        memory
            .instruction_sources_mut()
            .forget_permissions(root, width);
        true
    }

    /// Applies one attested instruction-storage permission change, returning
    /// the permissions the extent held before it where the host establishes
    /// them, or `None` where the change was refused.
    ///
    /// The extent must be nonempty and linear. A protection change reads and
    /// writes no byte, so no object's extent or lifetime judges it: a page's
    /// protection reaches past the object it holds. The host guard
    /// establishes the backing and change authority. A missing contract
    /// stops the execution without supplying a modeled call result.
    pub fn protect_code(
        &mut self,
        address: Address,
        len: usize,
        permissions: InstructionPermissions,
    ) -> Option<Option<InstructionPermissions>> {
        let result = if len == 0
            || address.pointer_size() != self.ptr_size()
            || address.linear_prefix_len(len) != len
        {
            Err(MemoryRefusal::AddressRange)
        } else if let Some(reason) = self.state.memory().access_refusal(address, len) {
            Err(reason)
        } else if let Some(guard) = self.access.write_guard() {
            let stack_owner = if matches!(address.root(), Root::Stack | Root::StackFrame(_)) {
                self.state.stack_owner(address, len)
            } else {
                None
            };
            guard.change_instruction_permissions(
                self.state.memory_mut().instruction_sources_mut(),
                address,
                len,
                stack_owner,
                permissions,
            )
        } else {
            Err(MemoryRefusal::InstructionSource)
        };
        match result {
            Ok(held) => {
                self.trace.taint();
                Some(held)
            }
            Err(reason) => {
                self.state.memory_mut().refuse(reason);
                None
            }
        }
    }

    /// Returns a fresh allocation identity without an established usable extent.
    ///
    /// Use [`Self::allocate_block`] when the model establishes accessible bytes.
    #[must_use]
    pub fn allocate(&mut self) -> Address {
        self.allocate_block(BlockSize::UNSTATED, false, None)
    }

    /// Allocates a live object of `size` made by allocator `family`,
    /// optionally initialized to zero ([`BlockSize`]: the bytes it holds on
    /// every path and the most it may hold). A size of `None` is one the call
    /// does not state: no byte is known to belong to the object, and no
    /// access is found past it.
    ///
    /// Initial zero bytes are represented lazily, independent of object size.
    /// The caller models only the successful alternative with this method;
    /// failure must be a separate call alternative.
    #[must_use]
    pub fn allocate_block(
        &mut self,
        size: impl Into<BlockSize>,
        zeroed: bool,
        allocator: impl Into<Allocator>,
    ) -> Address {
        let Some(identity) = self.state.fresh_heap() else {
            return Address::new(Root::Heap(u32::MAX), 0, self.ptr_size());
        };
        let block = Address::new(identity.root(), 0, self.ptr_size());

        self.state
            .memory_mut()
            .allocate(block.root(), size, zeroed.then_some(0), allocator);
        if let Some(site) = self.site() {
            self.state.memory_mut().locate(block.root(), site);
        }
        block
    }

    /// Returns the bytes the live allocation `address` starts is known to
    /// hold, and the allocator that made it where every path agrees on one.
    #[must_use]
    pub fn object(&self, address: Address) -> Option<(u64, Option<AllocatorFamily>)> {
        (address.offset() == 0)
            .then(|| self.state.memory().object(address.root()))
            .flatten()
    }

    /// Returns the allocator that made the live allocation `address` starts:
    /// its family and heap, each where every path agrees on it.
    #[must_use]
    pub fn made_by(&self, address: Address) -> Option<Allocator> {
        (address.offset() == 0)
            .then(|| self.state.memory().made_by(address.root()))
            .flatten()
    }

    /// Deallocates `address` by allocator `family` where one is stated, and
    /// says what it named: only the start of a live allocation of that
    /// family ends ([`FreeOutcome::Released`]), and anything else changes
    /// nothing and is classified by what the address named.
    pub fn free(&mut self, address: Address, allocator: impl Into<Allocator>) -> FreeOutcome {
        self.trace.taint();
        let site = self.site();
        self.state.memory_mut().free(address, allocator, site)
    }

    /// Ends every live block made in the heap `handle` names, as destroying
    /// the heap does; a handle that names no block of this run may be any
    /// heap's, so every live block's lifetime becomes unknown.
    pub fn destroy_heap(&mut self, handle: Option<Address>) {
        self.trace.taint();
        let site = self.site();
        let heap = handle
            .filter(|handle| matches!(handle.root(), Root::Heap(_)))
            .map(|handle| handle.root());
        self.state.memory_mut().destroy_heap(heap, site);
    }

    /// Deallocates the object that begins `header` bytes before the pointer
    /// argument `index` by allocator `family` where one is stated:
    /// [`FreeOutcome::Null`] for a null pointer, which changes nothing,
    /// [`FreeOutcome::Unknown`] for a value that names no address, and
    /// otherwise what [`Self::free`] says.
    pub fn deallocate(
        &mut self,
        index: usize,
        header: u64,
        allocator: impl Into<Allocator>,
    ) -> FreeOutcome {
        if self
            .argument(index)
            .and_then(Value::constant)
            .is_some_and(ConstValue::is_zero)
        {
            return FreeOutcome::Null;
        }
        match self.address(index).and_then(|address| {
            address.displaced(i128::from(header).wrapping_neg(), self.ptr_size())
        }) {
            Some(address) => self.free(address, allocator),
            None => FreeOutcome::Unknown,
        }
    }

    /// Notes whether the `len` bytes at `address` the model inspects hold
    /// bits no write had reached: a model that reads them uses them.
    fn inspect(&mut self, address: Address, len: usize) {
        if !self.read_unwritten && len != 0 {
            self.read_unwritten = self.state.memory().unwritten_bits(address, len).is_some();
        }
    }

    /// Whether the model inspected bytes no write had reached: read them,
    /// or scanned them for a string. A copy is not an inspection.
    #[must_use]
    pub const fn read_unwritten(&self) -> bool {
        self.read_unwritten
    }

    /// The call of the outermost activation, `(block, instruction)`: the call
    /// whose execution the running model is part of.
    fn site(&self) -> Option<(usize, usize)> {
        self.state
            .frames()
            .first()
            .map(|frame| frame.position())
            .map(|position| (position.block, position.next))
    }

    /// Invalidates lifetimes a call may end through an unknown pointer.
    pub fn invalidate_lifetimes(&mut self) {
        self.trace.taint();
        if let Some(uses) = &self.trace.uses {
            uses.unresolved();
        }
        // The routine is handed its arguments: a heap object one is an
        // address into is its to end, and what that object holds with it.
        let handed: Vec<Root> = self.arguments.iter().filter_map(Value::heap_root).collect();
        let memory = self.state.memory_mut();
        for root in handed {
            memory.escape_heap(root);
        }
        memory.invalidate_lifetimes();
    }

    /// Says the call returns `value`.
    pub fn return_value(&mut self, value: Value<T>) {
        self.returned = Some(value);
        self.returned_span = None;
    }

    /// Says the call returns `value`, one of the numbers `span` holds: a
    /// kernel's failure, an `errno` from 1 to 4095 its bits alone do not
    /// bound ([`KernelError::span`]).
    pub fn return_value_in(&mut self, value: Value<T>, span: Span) {
        self.returned = Some(value);
        self.returned_span = Some(span);
    }

    /// The numbers the call's result may be beyond what its value says
    /// ([`Self::return_value_in`]).
    const fn returned_span(&self) -> Option<Span> {
        self.returned_span
    }

    /// Invalidates memory a callee can reach, including both domains of pointer inputs.
    ///
    /// A private stack pointer in either domain escapes before clobbering.
    /// A configured write policy can refuse the unresolved footprint before
    /// memory or pointer-escape state changes.
    pub fn clobber(&mut self) {
        if let Some(uses) = &self.trace.uses {
            uses.unresolved();
        }
        if matches!(self.control, ModelControl::Exhausted(_))
            || self.state.memory().refusal().is_some()
        {
            return;
        }
        if !self
            .access
            .admit_unresolved_write(self.state.memory_mut(), WriteReach::Anywhere, None)
        {
            return;
        }
        self.trace.taint();
        let stack_input = self.stack_input();
        if stack_input {
            self.state.memory_mut().escape_stack();
        }
        self.state.memory_mut().clobber();
    }

    /// Forgets what a write of `len` bytes, where that is known, through
    /// argument `index`, which names no exact address, may change: under one
    /// root, at an offset nobody knows or as a number computed from numbers
    /// alone, what lies under that root and what may name it, admitted as one
    /// element of a live
    /// allocation's bytes where it lies in one; anywhere else, what
    /// [`Self::clobber`] forgets.
    pub fn clobber_through(&mut self, index: usize, len: Option<usize>) {
        let access = self.access;
        let Some(pointer) = self
            .argument(index)
            .filter(|pointer| access.confines(pointer, None))
            .cloned()
        else {
            self.clobber();
            return;
        };
        if let Some(uses) = &self.trace.uses {
            uses.unresolved();
        }
        if matches!(self.control, ModelControl::Exhausted(_))
            || self.state.memory().refusal().is_some()
        {
            return;
        }
        self.trace.taint();
        self.access
            .write_unplaced(self.state.memory_mut(), &pointer, None, len, &[]);
    }

    /// Forgets what the call may have written through argument `index`, a
    /// pointer it was handed: as many bytes from it as its declaration
    /// bounds the call to reach there ([`Self::reach`], [`Self::forget_span`]),
    /// and where nothing bounds it, what a write of a length nobody knows
    /// may change ([`Self::forget_from`]). A null pointer, the constant zero,
    /// reaches nothing: a write through it faults, and the call returned;
    /// nor does another known integer naming no address.
    ///
    /// An argument under one root, an address under it at an offset nobody
    /// knows ([`Value::Within`]) or a number computed from numbers alone,
    /// which lies under the root numbers name, reaches only what lies under
    /// that root and what may name it
    /// ([`Self::clobber_through`]). An argument whose value
    /// nobody knows reaches what nobody can say: a write that may reach
    /// anything, code included ([`Self::clobber`]), unless `typed`: a pointer
    /// the routine declares to an object of a type that holds no code (a
    /// `FILE *`), which can only be data the program let escape, for
    /// [`Self::forget_escaped_data`] to forget.
    pub fn forget_through(&mut self, index: usize, typed: bool) {
        if matches!(self.control, ModelControl::Exhausted(_))
            || self.state.memory().refusal().is_some()
            || self.integer(index) == Some(0)
        {
            return;
        }
        let reach = self.reach(index).and_then(|len| usize::try_from(len).ok());
        if let Some(pointer) = self.pointer(index) {
            match reach {
                Some(len) => self.forget_span(pointer, len),
                None => self.forget_from(pointer, typed),
            }
        } else if self
            .argument(index)
            .is_some_and(|argument| self.access.confines(argument, None))
        {
            self.clobber_through(index, reach);
        } else if !typed
            && self
                .argument(index)
                .is_some_and(|value| !matches!(value, Value::Const(_)))
        {
            self.clobber();
        }
    }

    /// Forgets what a write of a length nobody knows from `pointer` may
    /// change: every byte from where it points to the end of the object it
    /// points into, where something bounds that end, judged by the
    /// configured policy as any write is, so a write into code that ran is a
    /// change to that code. Memory the program can never write keeps its
    /// bytes: a write there faults, and the call returned.
    ///
    /// Where nothing bounds that object (a frame, an object nobody can
    /// place), what of it the write reaches nobody can say. Into an object of
    /// a type that holds no code (`typed`), that is data the program let
    /// escape: a frame escapes, for [`Self::forget_escaped_data`] to forget.
    /// Otherwise it is a write whose footprint is unresolved
    /// ([`MemoryWriteGuard::check_unresolved_write`]): in the stack or an
    /// allocation, which a policy admits only where no code lies, it forgets
    /// that storage and nothing else, all of the stack from a frame; anywhere
    /// else it may reach anything, code included.
    pub fn forget_from(&mut self, pointer: impl Into<Pointer>, typed: bool) {
        let pointer = pointer.into();
        if matches!(self.control, ModelControl::Exhausted(_))
            || self.state.memory().refusal().is_some()
        {
            return;
        }
        let address = pointer.address();
        let root = address.root();
        let bounded = if root.is_stack_storage() {
            None
        } else {
            self.access.rest_of_object(self.state.memory(), address)
        };
        let Some(len) = bounded else {
            if !typed {
                if let Some(uses) = &self.trace.uses {
                    uses.unresolved();
                }
                if !self.access.admit_unresolved_write(
                    self.state.memory_mut(),
                    WriteReach::From(address),
                    None,
                ) {
                    return;
                }
                self.trace.taint();
            }
            if root.is_stack_storage() {
                self.state.memory_mut().escape_stack();
            }
            if !typed {
                if root.is_stack_storage() || matches!(root, Root::Heap(_)) {
                    self.state.memory_mut().clobber_storage(root);
                } else {
                    self.state.memory_mut().clobber();
                }
            }
            return;
        };
        self.forget_span(pointer, len);
    }

    /// Forgets the `len` bytes from `pointer` the call may have written,
    /// judged by the configured policy as any write is, so a write into code
    /// that ran is a change to that code. Memory the program can never write
    /// keeps its bytes: a write there faults, and the call returned.
    pub fn forget_span(&mut self, pointer: impl Into<Pointer>, len: usize) {
        let pointer = pointer.into();
        let address = pointer.address();
        if matches!(self.control, ModelControl::Exhausted(_))
            || self.state.memory().refusal().is_some()
            || len == 0
            || self
                .access
                .read_only_image(self.state.memory(), address, len)
        {
            return;
        }
        self.through(Through {
            reads: None,
            writes: pointer.object(),
            storing: None,
        });
        self.trace.taint();
        self.access
            .record_write(self.state, self.trace, address, len, None);
        self.access
            .write_unknown(self.state.memory_mut(), address, len);
    }

    /// Forgets the data a routine that writes no code may write without the
    /// program naming where: anything the program let escape, the stack
    /// included once a pointer into it escaped. The instructions every
    /// running body was checked against stay vouched for, by the routine's
    /// own statement. The configured policy judges the unresolved footprint
    /// ([`MemoryWriteGuard::check_unresolved_data_write`]).
    pub fn forget_escaped_data(&mut self) {
        if let Some(uses) = &self.trace.uses {
            uses.unresolved();
        }
        if matches!(self.control, ModelControl::Exhausted(_))
            || self.state.memory().refusal().is_some()
        {
            return;
        }
        if !self
            .access
            .admit_unresolved_data_write(self.state.memory_mut())
        {
            return;
        }
        self.trace.taint();
        self.state.memory_mut().clobber_data();
    }
}

/// Parses a dynamically-typed string's leading numeric value as a signed 64-bit
/// integer (supporting leading whitespace, optional sign, `0x` hexadecimal,
/// decimal integers, and decimal floats truncated toward zero; non-numeric
/// strings coerce to `0`).
fn parse_coerced_i64(text: &str) -> Option<i64> {
    let trimmed = text.trim_start();
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    if let Some(hex_rest) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        let end = hex_rest.bytes().take_while(u8::is_ascii_hexdigit).count();
        if end == 0 {
            return Some(0);
        }
        let hex_digits = hex_rest.get(..end)?;
        let val = u64::from_str_radix(hex_digits, 16).ok()?;
        let signed = val.cast_signed();
        return Some(if neg { signed.wrapping_neg() } else { signed });
    }
    let bytes = rest.as_bytes();
    let int_len = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    let has_dot = bytes.get(int_len) == Some(&b'.');
    let frac_len = if has_dot {
        bytes
            .get(int_len.saturating_add(1)..)
            .map_or(0, |s| s.iter().take_while(|b| b.is_ascii_digit()).count())
    } else {
        0
    };
    if int_len == 0 && frac_len == 0 {
        return Some(0);
    }
    let mut end = if has_dot {
        int_len.saturating_add(1).saturating_add(frac_len)
    } else {
        int_len
    };
    let mut has_exp = false;
    if matches!(bytes.get(end), Some(b'e' | b'E')) {
        let mut exp_pos = end.saturating_add(1);
        if matches!(bytes.get(exp_pos), Some(b'+' | b'-')) {
            exp_pos = exp_pos.saturating_add(1);
        }
        let exp_digits = bytes
            .get(exp_pos..)
            .map_or(0, |s| s.iter().take_while(|b| b.is_ascii_digit()).count());
        if exp_digits > 0 {
            end = exp_pos.saturating_add(exp_digits);
            has_exp = true;
        }
    }
    let slice = rest.get(..end)?;
    if !has_dot && !has_exp {
        let val = slice.parse::<u64>().ok()?;
        let signed = val.cast_signed();
        return Some(if neg { signed.wrapping_neg() } else { signed });
    }
    let f = slice.parse::<f64>().ok()?;
    if !f.is_finite() {
        return None;
    }
    let signed_f = if neg { -f } else { f };
    #[allow(clippy::cast_possible_truncation)]
    Some(signed_f as i64)
}

/// Parses a dynamically-typed string's leading numeric value as a finite `f64`
/// (supporting `0x` hex, decimal integers, decimal floats, and scientific
/// notation; non-numeric strings coerce to `0.0`).
fn parse_coerced_f64(text: &str) -> Option<f64> {
    let trimmed = text.trim_start();
    let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (false, r)
    } else {
        (false, trimmed)
    };
    if rest.starts_with("0x") || rest.starts_with("0X") {
        #[allow(clippy::cast_precision_loss)]
        return parse_coerced_i64(text).map(|v| v as f64);
    }
    let bytes = rest.as_bytes();
    let int_len = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    let has_dot = bytes.get(int_len) == Some(&b'.');
    let frac_len = if has_dot {
        bytes
            .get(int_len.saturating_add(1)..)
            .map_or(0, |s| s.iter().take_while(|b| b.is_ascii_digit()).count())
    } else {
        0
    };
    if int_len == 0 && frac_len == 0 {
        return Some(0.0);
    }
    let mut end = if has_dot {
        int_len.saturating_add(1).saturating_add(frac_len)
    } else {
        int_len
    };
    if matches!(bytes.get(end), Some(b'e' | b'E')) {
        let mut exp_pos = end.saturating_add(1);
        if matches!(bytes.get(exp_pos), Some(b'+' | b'-')) {
            exp_pos = exp_pos.saturating_add(1);
        }
        let exp_digits = bytes
            .get(exp_pos..)
            .map_or(0, |s| s.iter().take_while(|b| b.is_ascii_digit()).count());
        if exp_digits > 0 {
            end = exp_pos.saturating_add(exp_digits);
        }
    }
    let slice = rest.get(..end)?;
    let f = slice.parse::<f64>().ok()?;
    f.is_finite().then_some(if neg { -f } else { f })
}

#[cfg(test)]
mod tests {
    use crate::analysis::execution::{CallResolver, CodeRelifter, ProcessEnvironment};
    mod inactive;

    use std::{cell::Cell, process};

    use super::*;
    use crate::{
        analysis::{
            Machine,
            budget::{Budget, WorkBudget},
            image::Mutability,
        },
        ir::{
            CallData, CallEffects, Callee, CmpKind, SsaOp,
            function::{SsaBlockBuilder, SsaDefSpec, SsaFunctionBuilder},
            value::ConstValue,
            variable::{DefSite, SsaVarId, VariableOrigin, VariableRole},
        },
        testing::{self, BytesImage, MACHINE, MockTarget, MockType},
    };

    /// Read-only storage at `0x1000..0x1010`.
    fn protection() -> BytesImage {
        BytesImage::new().with_unread_span(0x1000, 0x10, Mutability::ReadOnly)
    }

    /// Exercises each public model write path through the real explorer.
    struct Writes {
        kind: usize,
        len: usize,
    }
    impl CallModel<MockTarget> for Writes {
        fn call(&self, call: &mut ModelCall<'_, MockTarget>) {
            let address = Address::new(Root::Symbol, 0x1000, PointerSize::Bit64);
            match self.kind {
                0 => call.write(address, &[1; 8][..self.len]),
                1 => call.fill(address, 1, self.len),
                2 => call.write_unknown(address, self.len),
                _ => unreachable!(),
            }
            if self.len > 4 {
                // A model cannot erase owner exhaustion or resume effects after it.
                call.set_control(ModelControl::Return);
                call.fill(address, 0, 1);
            }
        }
    }
    impl CallResolver<MockTarget> for Writes {
        fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
            (*method == 1).then_some(self)
        }
    }

    impl ProcessEnvironment<MockTarget> for Writes {}

    impl CodeRelifter<MockTarget> for Writes {}

    /// **Model writes honor protection at any length before publishing any
    /// prefix observation.** A write into read-only storage withholds the
    /// run's facts, whether it is as short as a model writes byte by byte or
    /// longer, which makes its bytes unknown instead: the length never ends
    /// the run before the storage is judged.
    #[test]
    fn model_writes_withhold_facts_for_readonly_storage_at_any_length() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |block| {
                let before =
                    block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(42))?;
                block.call_void(crate::ir::Callee::Direct(1), vec![])?;
                block.ret(Some(before))
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        for excess in [false, true] {
            let image = protection();
            let context = AnalysisContext::new(MACHINE)
                .with_image(&image)
                .with_budget(WorkBudget::DEFAULT.with_limit(Budget::ExecutionBufferBytes, 4));
            for kind in 0..3 {
                let len = if !excess {
                    4
                } else if kind == 0 {
                    8
                } else {
                    usize::MAX
                };
                let host = Writes { kind, len };
                let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
                assert_eq!(
                    facts.completion(),
                    Completion::Memory {
                        block: 0,
                        reason: MemoryRefusal::ReadOnlyImage,
                    },
                    "kind {kind} len {len}"
                );
                assert!(facts.constants().is_empty());
                assert!(facts.calls().is_empty());
                assert!(facts.image_writes().is_empty());
            }
        }
    }

    /// Admits every write and every change of protection.
    #[derive(Debug)]
    struct Admitting;
    impl MemoryWriteGuard for Admitting {
        fn check_write(
            &self,
            _: &mut InstructionSources,
            _: Address,
            _: usize,
        ) -> Result<(), MemoryRefusal> {
            Ok(())
        }

        fn change_instruction_permissions(
            &self,
            sources: &mut InstructionSources,
            address: Address,
            len: usize,
            _: Option<u32>,
            permissions: InstructionPermissions,
        ) -> Result<Option<InstructionPermissions>, MemoryRefusal> {
            let held = sources.held_permissions(address, u64::try_from(len).unwrap_or(u64::MAX))?;
            sources.set_permissions(address, u64::try_from(len).unwrap_or(u64::MAX), permissions);
            Ok(held)
        }
    }

    /// Runs one library model in place of the routine method `1` names,
    /// admits every write, and skips no call's effects.
    struct Modelled(LibraryModel);
    impl CallResolver<MockTarget> for Modelled {
        fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
            (*method == 1).then_some(&self.0)
        }

        fn admit_unevaluated_call(&self, _: CallSite<'_, MockTarget>) -> bool {
            false
        }
    }

    impl ProcessEnvironment<MockTarget> for Modelled {}

    impl CodeRelifter<MockTarget> for Modelled {
        fn write_guard(&self) -> Option<&dyn MemoryWriteGuard> {
            Some(&Admitting)
        }
    }

    /// Runs `inner` with the tests of its flags left unstated.
    struct Untested(LibraryModel);
    impl CallModel<MockTarget> for Untested {
        fn call(&self, call: &mut ModelCall<'_, MockTarget>) {
            self.0.call(call);
        }

        fn alternatives(&self) -> usize {
            CallModel::<MockTarget>::alternatives(&self.0)
        }

        fn call_alternative(&self, alternative: usize, call: &mut ModelCall<'_, MockTarget>) {
            self.0.call_alternative(alternative, call);
        }
    }
    impl CallResolver<MockTarget> for Untested {
        fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
            (*method == 1).then_some(self)
        }

        fn admit_unevaluated_call(&self, _: CallSite<'_, MockTarget>) -> bool {
            false
        }
    }

    impl ProcessEnvironment<MockTarget> for Untested {}

    impl CodeRelifter<MockTarget> for Untested {
        fn write_guard(&self) -> Option<&dyn MemoryWriteGuard> {
            Some(&Admitting)
        }
    }

    /// **A mapping runs each way flags it partly knows may place it.** UPX's
    /// stage two maps the program interpreter's pages with `MAP_FIXED` where
    /// the interpreter's header, which a `read` of a file nobody knows
    /// filled, says so: its flags hold `MAP_PRIVATE | MAP_ANONYMOUS` and
    /// whatever the header gave `MAP_FIXED`. The run maps the block both
    /// ways: placed over the page at `0x3000`, whose byte stored before then
    /// reads zero, and where the kernel chooses, which leaves the byte; the
    /// byte the program reads back is one of the two. The control: a model stating no tests
    /// of its flags cannot read them, and the run, which skips no call's
    /// effects, ends there.
    #[test]
    fn a_mapping_runs_each_way_flags_it_partly_knows_may_place_it() {
        const FIXED: u64 = 0x10;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        let image = BytesImage::new()
            .with_unread_span(0x3000, 0x1000, Mutability::Writable)
            .with_number_offset(0);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let pages = Pages {
            size: 0x1000,
            exact: true,
        };
        let mapping = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: 0,
                unmodeled: !(PRIVATE_ANONYMOUS | FIXED),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: 0,
                }),
            }),
            delivery: Delivery::Kernel(KernelError::Negated),
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: Some(pages),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        });
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let header = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U64,
        );
        builder
            .in_block(0, |block| {
                let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
                    block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
                };
                let page = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                let stored = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(7))?;
                block.store_indirect(page, stored, MockType::U8)?;
                let fixed = word(block, FIXED)?;
                let chosen = block.and(SsaDefSpec::tmp(MockType::U64), header, fixed)?;
                let private = word(block, PRIVATE_ANONYMOUS)?;
                let flags = block.or(SsaDefSpec::tmp(MockType::U64), chosen, private)?;
                let address = word(block, 0x3000)?;
                let length = word(block, 16)?;
                let protection = word(block, 3)?;
                let descriptor = word(block, u64::MAX)?;
                let offset = word(block, 0)?;
                block.call(
                    SsaDefSpec::tmp(MockType::U64),
                    Callee::Direct(1),
                    vec![address, length, protection, flags, descriptor, offset],
                )?;
                let byte =
                    block.load_indirect(SsaDefSpec::tmp(MockType::U8), page, MockType::U8)?;
                block.ret(Some(byte))
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));

        let host = Modelled(mapping);
        let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
        assert_eq!(facts.completion(), Completion::Complete);
        let returned = facts.returned();
        assert!(
            returned.is_some_and(|value| value.constant().is_none()),
            "{returned:?}"
        );

        let untested = Untested(mapping);
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&untested)
            .run();
        assert_eq!(facts.completion(), Completion::UnevaluatedEffects);
    }

    /// **A call's stated bound holds where a model runs it.** `read(buf, 2)`,
    /// whose operation states that it writes no further into `buf` than its
    /// count, leaves the byte stored at `buf + 3` before it as it was, and
    /// the run returns it. The control: the same call stating no bound
    /// forgets the rest of the object `buf` points into, that byte included.
    #[test]
    fn a_calls_stated_bound_holds_where_a_model_runs_it() {
        let image = BytesImage::new().with_unread_span(0x3000, 8, Mutability::Writable);
        let context = AnalysisContext::new(MACHINE).with_image(&image);
        let host = Modelled(LibraryModel::WritesData(DataWrites {
            read_only: ArgumentSet::EMPTY.with(1),
            confined: true,
            ..DataWrites::default()
        }));
        for stated in [true, false] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
            builder
                .in_block(0, |block| {
                    let buf = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                    let count =
                        block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(2))?;
                    let past = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3003))?;
                    let nine =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
                    block.store_indirect(past, nine, MockType::U8)?;
                    let mut effects = CallEffects::unknown();
                    if stated {
                        effects = effects.with_reach(
                            0,
                            PointeeExtent::InArgument {
                                index: 1,
                                element_bytes: 1,
                            },
                        );
                    }
                    block.emit_no_defs(SsaOp::Call(Box::new(CallData {
                        effects: Some(effects),
                        ..CallData::new(None, Callee::Direct(1), vec![buf, count])
                    })))?;
                    let byte =
                        block.load_indirect(SsaDefSpec::tmp(MockType::U8), past, MockType::U8)?;
                    block.ret(Some(byte))
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
            assert_eq!(facts.completion(), Completion::Complete, "stated {stated}");
            assert_eq!(
                facts.returned().and_then(Value::constant) == Some(&ConstValue::U8(9)),
                stated,
                "stated {stated}"
            );
        }
    }

    /// **A count a call reads through an argument bounds it where the run
    /// knows the count.** `accept(fd, buf, &len)` writes no further into
    /// `buf` than the `socklen_t` its third argument points at says: with
    /// `len` holding 2 the byte stored at `buf + 3` before the call is still
    /// there after it, and so it is where the routine writes through `&len`
    /// before `buf`, as the count is what `len` held when the call began.
    /// With 4, or a count the run does not know, or one at an address
    /// nothing maps, which bounds nothing and refuses nothing, or no bound
    /// stated, the call may have written it.
    #[test]
    fn a_count_read_through_an_argument_bounds_the_call_where_known() {
        const MAPPED: u32 = 0x3010;
        const UNMAPPED: u32 = 0x9000;
        let image = BytesImage::new().with_unread_span(0x3000, 0x20, Mutability::Writable);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        for (count, at, counter_first, stated, kept) in [
            (Some(2), MAPPED, false, true, true),
            (Some(2), MAPPED, true, true, true),
            (Some(4), MAPPED, false, true, false),
            (None, MAPPED, false, true, false),
            (Some(2), UNMAPPED, false, true, false),
            (Some(2), MAPPED, false, false, false),
        ] {
            // The buffer and its count, in the order the call takes them,
            // and the routine writes through both.
            let (buffer, counter) = if counter_first { (1, 0) } else { (0, 1) };
            let host = Modelled(LibraryModel::WritesData(DataWrites {
                confined: true,
                ..DataWrites::default()
            }));
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
            builder
                .in_block(0, |block| {
                    let buf = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                    let len = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(at))?;
                    if let Some(count) = count.filter(|_| at == MAPPED) {
                        let count = block
                            .const_value(SsaDefSpec::tmp(MockType::U32), ConstValue::U32(count))?;
                        block.store_indirect(len, count, MockType::U32)?;
                    }
                    let past = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3003))?;
                    let nine =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
                    block.store_indirect(past, nine, MockType::U8)?;
                    let mut effects = CallEffects::unknown()
                        .with_reach(counter, PointeeExtent::Object { bytes: 4 });
                    if stated {
                        effects = effects.with_reach(
                            buffer,
                            PointeeExtent::ThroughArgument {
                                index: counter,
                                count_bytes: 4,
                                element_bytes: 1,
                            },
                        );
                    }
                    let args = if counter_first {
                        vec![len, buf]
                    } else {
                        vec![buf, len]
                    };
                    block.emit_no_defs(SsaOp::Call(Box::new(CallData {
                        effects: Some(effects),
                        ..CallData::new(None, Callee::Direct(1), args)
                    })))?;
                    let byte =
                        block.load_indirect(SsaDefSpec::tmp(MockType::U8), past, MockType::U8)?;
                    block.ret(Some(byte))
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
            let case = format!("{count:?} at {at:#x}, counter first {counter_first}, {stated}");
            assert_eq!(facts.completion(), Completion::Complete, "{case}");
            assert_eq!(
                facts.returned().and_then(Value::constant) == Some(&ConstValue::U8(9)),
                kept,
                "{case}"
            );
        }
    }

    /// **A side of a fork over flags knows them decided.** UPX maps each
    /// segment of the program interpreter with the same flags, `MAP_FIXED`
    /// decided once from a header nobody knows. Of two mappings, at `0x3000`
    /// and at `0x4000`, of one such flags value, the first runs each way the
    /// flags may place it, each of which succeeds or fails: four paths. On
    /// each, the flags are decided, so the second mapping runs one way, and
    /// only succeeds or fails: eight paths, seven more than the one the run
    /// began with. The control: a first mapping whose sides know nothing of
    /// the flags leaves the second to run both ways again, 15 more.
    #[test]
    fn a_side_of_a_fork_over_flags_knows_them_decided() {
        const FIXED: u64 = 0x10;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        let image = BytesImage::new()
            .with_unread_span(0x3000, 0x2000, Mutability::Writable)
            .with_number_offset(0);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let mapping = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: 0,
                unmodeled: !(PRIVATE_ANONYMOUS | FIXED),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: 0,
                }),
            }),
            delivery: Delivery::Kernel(KernelError::Negated),
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: Some(Pages {
                size: 0x1000,
                exact: true,
            }),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        });
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let header = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U64,
        );
        builder
            .in_block(0, |block| {
                let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
                    block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
                };
                let first = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                let second = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x4000))?;
                let stored = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(7))?;
                block.store_indirect(first, stored, MockType::U8)?;
                block.store_indirect(second, stored, MockType::U8)?;
                let fixed = word(block, FIXED)?;
                let chosen = block.and(SsaDefSpec::tmp(MockType::U64), header, fixed)?;
                let private = word(block, PRIVATE_ANONYMOUS)?;
                let flags = block.or(SsaDefSpec::tmp(MockType::U64), chosen, private)?;
                let length = word(block, 16)?;
                let protection = word(block, 3)?;
                let descriptor = word(block, u64::MAX)?;
                let offset = word(block, 0)?;
                for at in [0x3000, 0x4000] {
                    let address = word(block, at)?;
                    block.call(
                        SsaDefSpec::tmp(MockType::U64),
                        Callee::Direct(1),
                        vec![address, length, protection, flags, descriptor, offset],
                    )?;
                }
                let left =
                    block.load_indirect(SsaDefSpec::tmp(MockType::U8), first, MockType::U8)?;
                let right =
                    block.load_indirect(SsaDefSpec::tmp(MockType::U8), second, MockType::U8)?;
                let agree = block.ceq(SsaDefSpec::tmp(MockType::Bool), left, right)?;
                block.ret(Some(agree))
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&Modelled(mapping))
            .run();
        assert_eq!(facts.completion(), Completion::Complete);
        assert_eq!(facts.usage().paths, 7, "{:?}", facts.usage());
    }

    /// **A way of the flags a path's conditions rule out is no path.** A
    /// branch on whether flags holding `MAP_PRIVATE | MAP_ANONYMOUS` and
    /// whatever a header gave `MAP_FIXED` equal `MAP_PRIVATE |
    /// MAP_ANONYMOUS` alone leaves, on its side where they do not, the flags
    /// excluding that number. A mapping there runs the way the flags place
    /// its block, and not the way they leave it to the kernel, which would
    /// make them that number: that way's success and its failure are two
    /// sides no input reaches. On the other side
    /// the flags are that number whole, and the mapping does not fork over
    /// them. The control: a mapping whose sides learn nothing of the flags
    /// runs the way the condition ruled out.
    #[test]
    fn a_way_of_the_flags_a_paths_conditions_rule_out_is_no_path() {
        const FIXED: u64 = 0x10;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        let image = BytesImage::new()
            .with_unread_span(0x3000, 0x1000, Mutability::Writable)
            .with_number_offset(0);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let mapping = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: 0,
                unmodeled: !(PRIVATE_ANONYMOUS | FIXED),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: 0,
                }),
            }),
            delivery: Delivery::Kernel(KernelError::Negated),
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: Some(Pages {
                size: 0x1000,
                exact: true,
            }),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        });
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let header = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U64,
        );
        let mut flags = None;
        builder
            .in_block(0, |block| {
                let fixed =
                    block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(FIXED))?;
                let chosen = block.and(SsaDefSpec::tmp(MockType::U64), header, fixed)?;
                let private = block.const_value(
                    SsaDefSpec::tmp(MockType::U64),
                    ConstValue::U64(PRIVATE_ANONYMOUS),
                )?;
                let held = block.or(SsaDefSpec::tmp(MockType::U64), chosen, private)?;
                flags = Some(held);
                block.branch_cmp(held, private, CmpKind::Eq, true, 1, 1 + 1)
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let flags = flags.unwrap_or_else(|| panic!("the flags"));
        for target in [1, 2] {
            builder
                .in_block(target, |block| {
                    let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
                        block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
                    };
                    let address = word(block, 0x3000)?;
                    let length = word(block, 16)?;
                    let protection = word(block, 3)?;
                    let descriptor = word(block, u64::MAX)?;
                    let offset = word(block, 0)?;
                    let mapped = block.call(
                        SsaDefSpec::tmp(MockType::U64),
                        Callee::Direct(1),
                        vec![address, length, protection, flags, descriptor, offset],
                    )?;
                    block.ret(Some(mapped))
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
        }
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&Modelled(mapping))
            .run();
        assert_eq!(facts.completion(), Completion::Complete);
        assert_eq!(facts.usage().infeasible_paths, 2, "{:?}", facts.usage());
    }

    /// **A failed mapping is never the page it was asked for.** UPX maps
    /// the program interpreter's segment at its header's address rounded
    /// down to its page, `x - (x & 0xfff)`, `MAP_FIXED`, and checks the
    /// result is that page. The success places the block at an address
    /// nobody knows, and hands control on; the failure returns a negated
    /// `errno`, -4095 to -1, which no page-aligned address is: the check
    /// takes the unequal side alone, and the run returns 1 only. The
    /// control: an address rounded to no page, `x - (x & 0xffe)`, may be
    /// -4095 ... -1 (bit 0 of it is unknown), and the check goes both ways.
    #[test]
    fn a_failed_mapping_is_never_the_page_it_was_asked_for() {
        const FIXED: u64 = 0x10;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let mapping = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: 0,
                unmodeled: !(PRIVATE_ANONYMOUS | FIXED),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: 0,
                }),
            }),
            delivery: Delivery::Kernel(KernelError::Negated),
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: Some(Pages {
                size: 0x1000,
                exact: true,
            }),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        });
        for (mask, decided) in [(0xfff, true), (0xffe, false)] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
            let header = builder.function_mut().create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::U64,
            );
            builder
                .in_block(0, |block| {
                    let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
                        block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
                    };
                    let low = block.conv(
                        SsaDefSpec::tmp(MockType::U32),
                        header,
                        MockType::U32,
                        false,
                        true,
                    )?;
                    let page =
                        block.const_value(SsaDefSpec::tmp(MockType::U32), ConstValue::U32(mask))?;
                    let offset = block.and(SsaDefSpec::tmp(MockType::U32), low, page)?;
                    let wide = block.conv(
                        SsaDefSpec::tmp(MockType::U64),
                        offset,
                        MockType::U64,
                        false,
                        true,
                    )?;
                    let aligned = block.sub(SsaDefSpec::tmp(MockType::U64), header, wide)?;
                    let length = word(block, 16)?;
                    let protection = word(block, 3)?;
                    let flags = word(block, PRIVATE_ANONYMOUS | FIXED)?;
                    let descriptor = word(block, u64::MAX)?;
                    let start = word(block, 0)?;
                    let mapped = block.call(
                        SsaDefSpec::tmp(MockType::U64),
                        Callee::Direct(1),
                        vec![aligned, length, protection, flags, descriptor, start],
                    )?;
                    block.branch_cmp(mapped, aligned, CmpKind::Ne, true, 1, 2)
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            for (target, returned) in [(1, 1), (2, 2)] {
                builder
                    .in_block(target, |block| {
                        let value = block.const_value(
                            SsaDefSpec::tmp(MockType::U64),
                            ConstValue::U64(returned),
                        )?;
                        block.ret(Some(value))
                    })
                    .unwrap_or_else(|error| panic!("{error:?}"));
            }
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let facts = StaticExecution::new(&ssa, &context)
                .with_host(&Modelled(mapping))
                .run();
            assert_eq!(
                facts.returned().and_then(Value::constant) == Some(&ConstValue::U64(1)),
                decided,
                "mask {mask:#x}: {:?} {:?}",
                facts.completion(),
                facts.returned()
            );
        }
    }

    /// Runs the mapping model in place of method `1`, and bodies for the
    /// methods `2` and `3`.
    struct Wrapped {
        /// The mapping.
        mapping: LibraryModel,
        /// A routine that maps as its caller asks and returns what the
        /// mapping returned.
        wrapper: SsaFunction<MockTarget>,
        /// A routine returning 1 where its two arguments differ, 2 where
        /// they are equal.
        checker: SsaFunction<MockTarget>,
    }
    impl CallResolver<MockTarget> for Wrapped {
        fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
            (*method == 1).then_some(&self.mapping)
        }

        fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
            match method {
                2 => Some(&self.wrapper),
                3 => Some(&self.checker),
                _ => None,
            }
        }

        fn admit_unevaluated_call(&self, _: CallSite<'_, MockTarget>) -> bool {
            false
        }
    }

    impl ProcessEnvironment<MockTarget> for Wrapped {}

    impl CodeRelifter<MockTarget> for Wrapped {
        fn write_guard(&self) -> Option<&dyn MemoryWriteGuard> {
            Some(&Admitting)
        }
    }

    /// The mapping UPX makes of a segment: `MAP_FIXED` at the address its
    /// caller gives, failing with a negated `errno`.
    fn fixed_mapping() -> LibraryModel {
        const FIXED: u64 = 0x10;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: 0,
                unmodeled: !(PRIVATE_ANONYMOUS | FIXED),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: 0,
                }),
            }),
            delivery: Delivery::Kernel(KernelError::Negated),
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: Some(Pages {
                size: 0x1000,
                exact: true,
            }),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        })
    }

    /// **A block starts where its allocator places it.** A page
    /// allocator's block starts on a page, and an aligned allocator's at its
    /// alignment: the low bits of its address are zero, and masked out they
    /// are no number but zero. The bits above the alignment, and every bit of
    /// a block an allocator states nothing of the start of, are the
    /// allocator's to choose.
    #[test]
    fn a_block_starts_where_its_allocator_places_it() {
        for (pages, alignment, mask, decided) in [
            (Some(0x1000), None, 0xfff, true),
            (Some(0x1000), None, 0x1fff, false),
            (None, Some(0), 0x3f, true),
            (None, Some(0), 0x7f, false),
            (None, None, 0xf, false),
        ] {
            let model = LibraryModel::Allocate(Allocation {
                family: AllocatorFamily(2),
                size: Operand::Argument(1),
                count: None,
                alignment,
                zeroed: false,
                flags: None,
                delivery: Delivery::ReturnedOrEnds,
                requires: Conditions::NONE,
                fails_unless: Conditions::NONE,
                pages: pages.map(|size| Pages { size, exact: true }),
                protection: None,
                heap: None,
            });
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
            builder
                .in_block(0, |block| {
                    let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
                        block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
                    };
                    let aligned = word(block, 64)?;
                    let size = word(block, 100)?;
                    let block_start = block.call(
                        SsaDefSpec::tmp(MockType::U64),
                        Callee::Direct(1),
                        vec![aligned, size],
                    )?;
                    let mask = word(block, mask)?;
                    let low = block.and(SsaDefSpec::tmp(MockType::U64), block_start, mask)?;
                    let zero = word(block, 0)?;
                    block.branch_cmp(low, zero, CmpKind::Eq, true, 1, 2)
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            for (target, returned) in [(1, 1), (2, 2)] {
                builder
                    .in_block(target, |block| {
                        let value = block.const_value(
                            SsaDefSpec::tmp(MockType::U64),
                            ConstValue::U64(returned),
                        )?;
                        block.ret(Some(value))
                    })
                    .unwrap_or_else(|error| panic!("{error:?}"));
            }
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let context = AnalysisContext::new(MACHINE);
            let facts = StaticExecution::new(&ssa, &context)
                .with_host(&Modelled(model))
                .run();
            assert_eq!(
                facts.returned().and_then(Value::constant) == Some(&ConstValue::U64(1)),
                decided,
                "{pages:?} {alignment:?} {mask:#x}: {:?} {:?}",
                facts.completion(),
                facts.returned()
            );
        }
    }

    /// **A failure's numbers cross calls.** The failed mapping's result,
    /// -4095 to -1, is no page-aligned address wherever it is compared with
    /// one: returned by a routine that made the mapping, to the caller that
    /// compares it, and handed as an argument to a routine that compares it
    /// with the page, also handed. Each run returns 1 only.
    #[test]
    fn a_failures_numbers_cross_calls() {
        const FIXED: u64 = 0x10;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
            block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
        };
        let mut wrapper = SsaFunctionBuilder::<MockTarget>::new(1, 6);
        let arguments: Vec<SsaVarId> = (0..6)
            .map(|index| {
                wrapper.function_mut().create_variable(
                    VariableOrigin::Argument(index),
                    0,
                    DefSite::entry(),
                    MockType::U64,
                )
            })
            .collect();
        wrapper
            .in_block(0, |block| {
                let mapped =
                    block.call(SsaDefSpec::tmp(MockType::U64), Callee::Direct(1), arguments)?;
                block.ret(Some(mapped))
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let mut checker = SsaFunctionBuilder::<MockTarget>::new(3, 2);
        let (mapped, page) = {
            let ssa = checker.function_mut();
            let mut argument = |index| {
                ssa.create_variable(
                    VariableOrigin::Argument(index),
                    0,
                    DefSite::entry(),
                    MockType::U64,
                )
            };
            (argument(0), argument(1))
        };
        checker
            .in_block(0, |block| {
                block.branch_cmp(mapped, page, CmpKind::Ne, true, 1, 2)
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        for (target, returned) in [(1, 1), (2, 2)] {
            checker
                .in_block(target, |block| {
                    let value = word(block, returned)?;
                    block.ret(Some(value))
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
        }
        let host = Wrapped {
            mapping: fixed_mapping(),
            wrapper: wrapper.finish().unwrap_or_else(|error| panic!("{error:?}")),
            checker: checker.finish().unwrap_or_else(|error| panic!("{error:?}")),
        };
        for argument in [false, true] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 1);
            let header = builder.function_mut().create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::U64,
            );
            builder
                .in_block(0, |block| {
                    let page = word(block, 0xfff)?;
                    let offset = block.and(SsaDefSpec::tmp(MockType::U64), header, page)?;
                    let aligned = block.sub(SsaDefSpec::tmp(MockType::U64), header, offset)?;
                    let mut mapping = vec![aligned];
                    for value in [16, 3, PRIVATE_ANONYMOUS | FIXED, u64::MAX, 0] {
                        mapping.push(word(block, value)?);
                    }
                    if argument {
                        let mapped = block.call(
                            SsaDefSpec::tmp(MockType::U64),
                            Callee::Direct(1),
                            mapping,
                        )?;
                        let checked = block.call(
                            SsaDefSpec::tmp(MockType::U64),
                            Callee::Direct(3),
                            vec![mapped, aligned],
                        )?;
                        block.ret(Some(checked))
                    } else {
                        let mapped = block.call(
                            SsaDefSpec::tmp(MockType::U64),
                            Callee::Direct(2),
                            mapping,
                        )?;
                        block.branch_cmp(mapped, aligned, CmpKind::Ne, true, 1, 2)
                    }
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            if !argument {
                for (target, returned) in [(1, 1), (2, 2)] {
                    builder
                        .in_block(target, |block| {
                            let value = word(block, returned)?;
                            block.ret(Some(value))
                        })
                        .unwrap_or_else(|error| panic!("{error:?}"));
                }
            }
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
            assert_eq!(
                facts.returned().and_then(Value::constant),
                Some(&ConstValue::U64(1)),
                "argument {argument}: {:?}",
                facts.completion()
            );
        }
    }

    /// **A transfer to code the execution cannot know, after which nothing
    /// comes back, hands control on.** A branch, and a tail call, of the
    /// root through an argument nobody knows go to code the run cannot name,
    /// and nothing returns past the root: each path ends there as at an
    /// exit, the run completes, the byte it stored at `0x3000` before is
    /// what it leaves written, and the hand-off is recorded where it was
    /// made. The controls: an ordinary call through the same argument may
    /// come back to the code after it, so it hands nothing on and stays a
    /// call the run does not follow, which this host refuses; and a branch
    /// to a number names an address, and the run, which knows no code
    /// there, is stuck.
    #[test]
    fn a_transfer_to_code_the_execution_cannot_know_hands_control_on() {
        let image = BytesImage::new()
            .with_unread_span(0x3000, 0x100, Mutability::Writable)
            .with_number_offset(0);
        let context = AnalysisContext::new(MACHINE).with_image(&image);
        let host = Modelled(LibraryModel::NoWrites);
        for (call, tail, known) in [
            (false, false, false),
            (true, true, false),
            (true, false, false),
            (false, false, true),
        ] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
            let argument = builder.function_mut().create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            builder
                .in_block(0, |block| {
                    let page = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                    let nine =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
                    block.store_indirect(page, nine, MockType::U8)?;
                    let target = if known {
                        block.const_value(
                            SsaDefSpec::tmp(MockType::Ptr),
                            ConstValue::NativeUInt(0x5000),
                        )?
                    } else {
                        argument
                    };
                    if call {
                        block.emit_no_defs(SsaOp::Call(Box::new(CallData {
                            dest: None,
                            callee: Callee::Indirect {
                                fptr: target,
                                signature: 0,
                            },
                            args: Vec::new(),
                            effects: None,
                            tail,
                            implicit_inputs: Default::default(),
                            results: Default::default(),
                            staged: Vec::new(),
                        })))?;
                        block.ret(None)
                    } else {
                        block.emit_no_defs(SsaOp::IndirectBranch {
                            target,
                            resolved_targets: Vec::new(),
                            state: Box::default(),
                        })
                    }
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
            let at = ssa.block(0).map_or(0, |block| {
                block
                    .instructions()
                    .len()
                    .saturating_sub(1 + usize::from(call))
            });
            if known || (call && !tail) {
                // Stuck at a number it knows no code at, or at a call it
                // does not follow, the run stops: its path hands control on
                // where it stood, the byte it stored is what it leaves, and
                // nothing it observed value by value is published.
                if known {
                    assert!(
                        matches!(facts.completion(), Completion::Stuck { .. }),
                        "{:?}",
                        facts.completion()
                    );
                } else {
                    assert!(!facts.is_complete(), "{:?}", facts.completion());
                }
                assert!(facts.is_stopped(), "call {call} known {known}");
                let stopped = facts.hand_offs();
                assert_eq!(stopped.len(), 1, "call {call} known {known}");
                assert_eq!(stopped[0].reason, HandOffReason::Stopped);
                assert_eq!(stopped[0].instruction, at, "call {call} known {known}");
                assert_eq!(facts.image_writes(), [(0x3000, vec![9])]);
                continue;
            }
            assert!(!facts.is_stopped());
            assert_eq!(facts.completion(), Completion::Complete, "call {call}");
            assert_eq!(
                facts.hand_offs(),
                [HandOff {
                    body: 0,
                    block: 0,
                    instruction: at,
                    target: None,
                    reason: HandOffReason::UnknownTarget,
                }],
                "call {call}"
            );
            assert_eq!(facts.image_writes(), [(0x3000, vec![9])], "call {call}");
        }
    }

    /// **A run that stops hands every live path on.** The root stores 9 at
    /// `0x3000`, then goes one of two ways on an argument nobody knows; each
    /// way stores its own byte at `0x3001` and makes a call through that
    /// argument, which this host does not follow. The first way to reach its
    /// call stops the run there; the other, still waiting at the start of
    /// its way, hands control on where it stands too. The image the run
    /// leaves is what both paths agree on, the 9 alone, and each path's
    /// hand-off is recorded.
    #[test]
    fn a_run_that_stops_hands_every_live_path_on() {
        let image = BytesImage::new()
            .with_unread_span(0x3000, 0x100, Mutability::Writable)
            .with_number_offset(0);
        let context = AnalysisContext::new(MACHINE).with_image(&image);
        let host = Modelled(LibraryModel::NoWrites);
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let argument = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        builder
            .in_block(0, |block| {
                let page = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                let nine = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
                block.store_indirect(page, nine, MockType::U8)?;
                let zero =
                    block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::NativeUInt(0))?;
                block.branch_cmp(argument, zero, CmpKind::Eq, true, 1, 2)
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        for (way, byte) in [(1, 1u8), (2, 2)] {
            builder
                .in_block(way, |block| {
                    let next = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3001))?;
                    let byte =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(byte))?;
                    block.store_indirect(next, byte, MockType::U8)?;
                    block.emit_no_defs(SsaOp::Call(Box::new(CallData {
                        dest: None,
                        callee: Callee::Indirect {
                            fptr: argument,
                            signature: 0,
                        },
                        args: Vec::new(),
                        effects: None,
                        tail: false,
                        implicit_inputs: Default::default(),
                        results: Default::default(),
                        staged: Vec::new(),
                    })))?;
                    block.ret(None)
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
        }
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
        assert!(!facts.is_complete(), "{:?}", facts.completion());
        assert!(facts.is_stopped());
        let handed = facts.hand_offs();
        assert_eq!(handed.len(), 2, "{handed:?}");
        assert!(
            handed
                .iter()
                .all(|hand_off| hand_off.reason == HandOffReason::Stopped)
        );
        assert_eq!(facts.image_writes(), [(0x3000, vec![9])]);
    }

    /// **A mapping the run cannot place hands control on.** The root stores
    /// 9 at `0x3000`, maps a page with `MAP_FIXED` at an address its argument
    /// holds, as a loader maps an interpreter's segment where the file says,
    /// then stores 7 there and returns. The pages may replace any code the
    /// run would execute next, so the path ends at the call as at an exit:
    /// the run completes, leaving the 9, and the hand-off is recorded at the
    /// call. A mapping that fails ends the program. The control: at an
    /// address the run knows, the image's own page, the mapping runs, and the
    /// 7 is what the run leaves, with no hand-off.
    #[test]
    fn a_mapping_the_run_cannot_place_hands_control_on() {
        const FIXED: u64 = 0x10;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        let image = BytesImage::new()
            .with_unread_span(0x3000, 0x1000, Mutability::Writable)
            .with_number_offset(0);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let mapping = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: 0,
                unmodeled: !(PRIVATE_ANONYMOUS | FIXED),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: 0,
                }),
            }),
            delivery: Delivery::ReturnedOrEnds,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: Some(Pages {
                size: 0x1000,
                exact: true,
            }),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        });
        for known in [false, true] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
            let argument = builder.function_mut().create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            builder
                .in_block(0, |block| {
                    let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
                        block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
                    };
                    let page = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                    let nine =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
                    block.store_indirect(page, nine, MockType::U8)?;
                    let address = if known { page } else { argument };
                    let length = word(block, 0x1000)?;
                    let protection = word(block, 3)?;
                    let flags = word(block, PRIVATE_ANONYMOUS | FIXED)?;
                    let descriptor = word(block, u64::MAX)?;
                    let offset = word(block, 0)?;
                    block.call(
                        SsaDefSpec::tmp(MockType::Ptr),
                        Callee::Direct(1),
                        vec![address, length, protection, flags, descriptor, offset],
                    )?;
                    let seven =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(7))?;
                    block.store_indirect(page, seven, MockType::U8)?;
                    block.ret(None)
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let site = ssa.block(0).map_or(0, |block| {
                block
                    .instructions()
                    .iter()
                    .position(|instruction| instruction.op().as_call().is_some())
                    .unwrap_or(0)
            });
            let facts = StaticExecution::new(&ssa, &context)
                .with_host(&Modelled(mapping))
                .run();
            assert_eq!(facts.completion(), Completion::Complete, "known {known}");
            if known {
                assert!(facts.hand_offs().is_empty());
                assert_eq!(facts.image_writes(), [(0x3000, vec![7])]);
                continue;
            }
            assert_eq!(
                facts.hand_offs(),
                [HandOff {
                    body: 0,
                    block: 0,
                    instruction: site,
                    target: None,
                    reason: HandOffReason::UnplacedMapping,
                }]
            );
            assert_eq!(facts.image_writes(), [(0x3000, vec![9])]);
        }
    }

    /// **A protection change the run cannot place hands control on.** The
    /// root stores 9 at `0x3000`, calls `mprotect` at an address its
    /// argument holds for a page, as UPX's loader protects a segment it
    /// mapped where the file said, then stores 7 at `0x3001` and returns.
    /// The change may take away or grant the access the code the run
    /// executes next needs, so the path that succeeded ends at the call as
    /// at an exit, leaving the 9; the one that failed returns. The run
    /// completes, leaving what both left, the 9, and the hand-off is
    /// recorded at the call. The control: at an address the run knows, the
    /// image's own page, the change runs, and both bytes are what the run
    /// leaves, with no hand-off.
    #[test]
    fn a_protection_change_the_run_cannot_place_hands_control_on() {
        let image = BytesImage::new()
            .with_unread_span(0x3000, 0x1000, Mutability::Writable)
            .with_number_offset(0);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let protection = LibraryModel::ProtectCode {
            address: Operand::Argument(0),
            size: Operand::Argument(1),
            protection: 2,
            encoding: ProtectionEncoding::Posix,
            result: ProtectionResult::Kernel(KernelError::Negated),
            previous: None,
            requires: Conditions::NONE,
            pages: None,
        };
        for known in [false, true] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
            let argument = builder.function_mut().create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            builder
                .in_block(0, |block| {
                    let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: u64| {
                        block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(value))
                    };
                    let page = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
                    let next = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3001))?;
                    let nine =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
                    block.store_indirect(page, nine, MockType::U8)?;
                    let address = if known { page } else { argument };
                    let length = word(block, 0x1000)?;
                    let access = word(block, 3)?;
                    block.call(
                        SsaDefSpec::tmp(MockType::U64),
                        Callee::Direct(1),
                        vec![address, length, access],
                    )?;
                    let seven =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(7))?;
                    block.store_indirect(next, seven, MockType::U8)?;
                    block.ret(None)
                })
                .unwrap_or_else(|error| panic!("{error:?}"));
            let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
            let site = ssa.block(0).map_or(0, |block| {
                block
                    .instructions()
                    .iter()
                    .position(|instruction| instruction.op().as_call().is_some())
                    .unwrap_or(0)
            });
            let facts = StaticExecution::new(&ssa, &context)
                .with_host(&Modelled(protection))
                .run();
            assert_eq!(facts.completion(), Completion::Complete, "known {known}");
            if known {
                assert!(facts.hand_offs().is_empty());
                assert_eq!(facts.image_writes(), [(0x3000, vec![9, 7])]);
                continue;
            }
            assert_eq!(
                facts.hand_offs(),
                [HandOff {
                    body: 0,
                    block: 0,
                    instruction: site,
                    target: None,
                    reason: HandOffReason::UnplacedMapping,
                }]
            );
            assert_eq!(facts.image_writes(), [(0x3000, vec![9])]);
        }
    }

    /// A root a launch starts, with an argument count of two in the word its
    /// entry stack pointer addresses, calling method 5, `callee`, which
    /// receives the call's arguments in order.
    struct Launching {
        /// The body of method 5.
        callee: Option<SsaFunction<MockTarget>>,
    }
    impl CallResolver<MockTarget> for Launching {
        fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
            self.callee.as_ref().filter(|_| *method == 5)
        }

        fn parameters(
            &self,
            _: CallSite<'_, MockTarget>,
            _: &u32,
            body: &SsaFunction<MockTarget>,
            bindings: &mut ParameterBindings<'_, MockTarget>,
        ) {
            for variable in body.variables() {
                if let VariableOrigin::Argument(index) = variable.origin()
                    && variable.version() == 0
                {
                    bindings.bind(variable.id(), usize::from(index));
                }
            }
        }
    }

    impl ProcessEnvironment<MockTarget> for Launching {
        fn launch(&self, _: &SsaFunction<MockTarget>, _: Option<&u32>) -> Option<Launch> {
            Some(Launch {
                cells: vec![(
                    0,
                    LaunchCell::Bytes(vec![2, 0, 0, 0, 0, 0, 0, 0]),
                    CellVariation::Count(0),
                )],
                vectors: std::iter::once(8..24).collect(),
            })
        }
    }

    impl CodeRelifter<MockTarget> for Launching {}

    /// A root whose entry stack pointer addresses its launch: the builder
    /// and the pointer.
    fn launched_root() -> (SsaFunctionBuilder<MockTarget>, SsaVarId) {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = builder.function_mut().variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        (builder, stack)
    }

    /// Writable image storage at `0x3000..0x3100`, numbers naming it.
    fn launch_image() -> BytesImage {
        BytesImage::new()
            .with_unread_span(0x3000, 0x100, Mutability::Writable)
            .with_number_offset(0)
    }

    /// **What the launch decides is no byte the program leaves.** The root
    /// stores 7 at `0x3000`, the argument count it reads from its launch at
    /// `0x3008`, and branches on the count: either side stores its own byte
    /// at `0x3002`, and where the sides meet it stores 4 at `0x3003`. The
    /// image the run leaves holds the 7 and the 4, which every launch writes;
    /// the count's bytes hold one launch's, and the byte at `0x3002` holds
    /// what the side this launch took wrote, which another launch's side
    /// writes otherwise. The facts hold that image and not the count the run
    /// observed. The oracle is the program: the count is the launch's, and
    /// the branch on it is.
    #[test]
    fn what_the_launch_decides_is_no_byte_the_program_leaves() {
        let (mut builder, stack) = launched_root();
        let mut loaded = None;
        builder
            .in_block(0, |block| {
                let count =
                    block.load_indirect(SsaDefSpec::tmp(MockType::U64), stack, MockType::U64)?;
                loaded = Some(count);
                let at = |block: &mut SsaBlockBuilder<'_, MockTarget>, address: u32| {
                    block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(address))
                };
                let first = at(block, 0x3000)?;
                let seven = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(7))?;
                block.store_indirect(first, seven, MockType::U8)?;
                let counted = at(block, 0x3008)?;
                block.store_indirect(counted, count, MockType::U64)?;
                let two = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(2))?;
                block.branch_cmp(count, two, CmpKind::Eq, false, 1, 2)
            })
            .and_then(|()| {
                builder.in_block(1, |block| {
                    let side = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3002))?;
                    let five =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(5))?;
                    block.store_indirect(side, five, MockType::U8)?;
                    block.jump(3)
                })
            })
            .and_then(|()| {
                builder.in_block(2, |block| {
                    let side = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3002))?;
                    let six =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(6))?;
                    block.store_indirect(side, six, MockType::U8)?;
                    block.jump(3)
                })
            })
            .and_then(|()| {
                builder.in_block(3, |block| {
                    let last = block
                        .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3003))?;
                    let four =
                        block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(4))?;
                    block.store_indirect(last, four, MockType::U8)?;
                    block.ret(None)
                })
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let image = launch_image();
        let context = AnalysisContext::new(MACHINE).with_image(&image);
        let host = Launching { callee: None };
        let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
        assert!(facts.is_complete(), "{:?}", facts.completion());
        assert!(facts.launch_read());
        assert_eq!(facts.image_writes(), [(0x3000, vec![7]), (0x3003, vec![4])]);
        let count = loaded.unwrap_or_else(|| panic!("no count"));
        assert_eq!(
            facts.value(count).and_then(Value::constant),
            None,
            "the count is the launch's"
        );
    }

    /// **A call hands the launch on argument by argument.** The root calls
    /// a body with its launch's argument count and with 9, and stores what
    /// the body returns at `0x3010`; the body stores its second argument at
    /// `0x3004` and returns its first. The image the run leaves holds the 9,
    /// which no launch decides, and not the count the body handed back. The
    /// oracle is the program: the count is the launch's, the 9 the
    /// program's.
    #[test]
    fn a_call_hands_the_launch_on_argument_by_argument() {
        let mut callee = SsaFunctionBuilder::<MockTarget>::new(2, 0);
        let count = callee.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U64,
        );
        let nine = callee.function_mut().create_variable(
            VariableOrigin::Argument(1),
            0,
            DefSite::entry(),
            MockType::U8,
        );
        callee
            .in_block(0, |block| {
                let at = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3004))?;
                block.store_indirect(at, nine, MockType::U8)?;
                block.ret(Some(count))
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let host = Launching {
            callee: Some(callee.finish().unwrap_or_else(|error| panic!("{error:?}"))),
        };
        let (mut builder, stack) = launched_root();
        builder
            .in_block(0, |block| {
                let count =
                    block.load_indirect(SsaDefSpec::tmp(MockType::U64), stack, MockType::U64)?;
                let nine = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
                let returned = block.call(
                    SsaDefSpec::tmp(MockType::U64),
                    Callee::Direct(5),
                    vec![count, nine],
                )?;
                let at = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3010))?;
                block.store_indirect(at, returned, MockType::U64)?;
                block.ret(None)
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let image = launch_image();
        let context = AnalysisContext::new(MACHINE).with_image(&image);
        let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
        assert!(facts.is_complete(), "{:?}", facts.completion());
        assert_eq!(facts.image_writes(), [(0x3004, vec![9])]);
    }

    /// Enables cancellation only after execution reaches its first modeled call.
    struct Arm(Cell<bool>);
    impl CallModel<MockTarget> for Arm {
        fn call(&self, _: &mut ModelCall<'_, MockTarget>) {
            self.0.set(true);
        }
    }
    impl CallResolver<MockTarget> for Arm {
        fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
            (*method == 1).then_some(self)
        }
    }

    impl ProcessEnvironment<MockTarget> for Arm {}

    impl CodeRelifter<MockTarget> for Arm {}

    /// Cancellation withholds even values established earlier in the same block.
    #[test]
    fn cancellation_inside_a_long_block_withholds_facts() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |block| {
                for value in 0..32 {
                    block.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(value))?;
                }
                block.call_void(crate::ir::Callee::Direct(1), vec![])?;
                for value in 0..1024 {
                    block.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(value))?;
                }
                block.ret(None)
            })
            .unwrap_or_else(|_| process::abort());
        let ssa = builder.finish().unwrap_or_else(|_| process::abort());
        let arm = Arm(Cell::new(false));
        let cancelled = || arm.0.get();
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context)
            .with_cancellation(&cancelled)
            .with_host(&arm)
            .run();
        assert_eq!(facts.completion(), Completion::Cancelled);
        assert!(facts.constants().is_empty());
        assert!(facts.calls().is_empty());
        assert!(facts.image_writes().is_empty());
        assert!(facts.usage().steps > 8 && facts.usage().steps < 1024);
    }

    /// A probe that remains clear preserves the ordinary execution result.
    #[test]
    fn a_clear_cancellation_probe_preserves_execution() {
        let ssa = testing::const_i32_return(42);
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context)
            .with_cancellation(&|| false)
            .run();
        assert!(facts.is_complete());
        assert_eq!(facts.constants().len(), 1);
    }

    /// A scripting-style host with a string pool, CP1252/string `Computes` models,
    /// numeric-string coercion, and symbolic indirect call resolution.
    struct ScriptHost {
        strings: std::collections::BTreeMap<u32, String>,
        bodies: std::collections::BTreeMap<u32, SsaFunction<MockTarget>>,
        models: std::collections::BTreeMap<u32, LibraryModel>,
        symbols: std::collections::BTreeMap<u32, u32>,
    }

    impl CallResolver<MockTarget> for ScriptHost {
        fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
            self.bodies.get(method)
        }

        fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
            self.models
                .get(method)
                .map(|m| m as &dyn CallModel<MockTarget>)
        }

        fn method_at(&self, address: u64) -> Option<u32> {
            u32::try_from(address)
                .ok()
                .and_then(|sym| self.symbols.get(&sym).copied())
        }

        fn method_for_symbol(&self, symbol: &u32) -> Option<u32> {
            self.symbols.get(symbol).copied()
        }

        fn parameters(
            &self,
            _: CallSite<'_, MockTarget>,
            _: &u32,
            body: &SsaFunction<MockTarget>,
            bindings: &mut ParameterBindings<'_, MockTarget>,
        ) {
            for variable in body.variables() {
                if variable.version() == 0
                    && let crate::ir::variable::VariableOrigin::Argument(index) = variable.origin()
                {
                    bindings.bind(variable.id(), usize::from(index));
                }
            }
        }
    }

    impl ProcessEnvironment<MockTarget> for ScriptHost {
        fn resolve_string(&self, id: u32) -> Option<&str> {
            self.strings.get(&id).map(String::as_str)
        }

        fn coerces_numeric_strings(&self) -> bool {
            true
        }
    }

    impl CodeRelifter<MockTarget> for ScriptHost {}

    /// Verifies Windows-1252 `CodeFromChar`/`CharFromCode`, numeric-string
    /// subtraction (`"191" - "84" == 107`), `Mod`, `StringConcat`, `StringSplit`,
    /// `StringReverse`, and Base64/Hex `Computes` models end to end.
    #[test]
    fn computes_cp1252_numeric_string_coercion_and_string_models() {
        const M_ASC: u32 = 1;
        const M_CHR: u32 = 2;
        const M_TO_STR: u32 = 3;
        const M_MOD: u32 = 4;
        const M_CONCAT: u32 = 5;
        const M_REV: u32 = 6;
        const M_SPLIT: u32 = 7;
        const M_B64_DEC: u32 = 8;
        const M_BYTES_TO_STR: u32 = 9;

        let mut strings = std::collections::BTreeMap::new();
        // '¿' (CP1252 0xBF = 191), 'T' (0x54 = 84) -> 191 - 84 = 107 = 'k'
        // 'ž' (CP1252 0x9E = 158), '2' (0x32 = 50) -> 158 - 50 = 108 = 'l'
        // 'Š' (CP1252 0x8A = 138), 'W' (0x57 = 87) -> 138 - 87 = 51  = '3'
        strings.insert(1, "\u{00BF}".to_owned());
        strings.insert(2, "T".to_owned());
        strings.insert(3, "\u{017E}".to_owned());
        strings.insert(4, "2".to_owned());
        strings.insert(5, "\u{0160}".to_owned());
        strings.insert(6, "W".to_owned());
        strings.insert(7, "a,b,c".to_owned());
        strings.insert(8, ",".to_owned());
        strings.insert(9, "aGVsbG8=".to_owned());

        let mut models = std::collections::BTreeMap::new();
        models.insert(
            M_ASC,
            LibraryModel::Computes(Computation::CodeFromChar {
                encoding: TextEncoding::Windows1252,
            }),
        );
        models.insert(
            M_CHR,
            LibraryModel::Computes(Computation::CharFromCode {
                encoding: TextEncoding::Windows1252,
            }),
        );
        models.insert(M_TO_STR, LibraryModel::Computes(Computation::ToString));
        models.insert(M_MOD, LibraryModel::Computes(Computation::Mod));
        models.insert(M_CONCAT, LibraryModel::Computes(Computation::StringConcat));
        models.insert(M_REV, LibraryModel::Computes(Computation::StringReverse));
        models.insert(
            M_SPLIT,
            LibraryModel::Computes(Computation::StringSplit { count_header: true }),
        );
        models.insert(M_B64_DEC, LibraryModel::Computes(Computation::Base64Decode));
        models.insert(
            M_BYTES_TO_STR,
            LibraryModel::Computes(Computation::BytesToString {
                encoding: TextEncoding::Utf8,
            }),
        );

        let host = ScriptHost {
            strings,
            bodies: std::collections::BTreeMap::new(),
            models,
            symbols: std::collections::BTreeMap::new(),
        };

        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let (k_ch, l_ch, three_ch, split_elem, b64_str) = builder
            .in_block(0, |b| {
                // Decimal string subtraction like real AutoIt Vigenere malware:
                // Chr(Mod(ToString(Asc("¿")) - ToString(Asc("T")), 256)) == "k"
                let s1 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(1))?;
                let s2 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(2))?;
                let a1 = b.call(
                    SsaDefSpec::tmp(MockType::I64),
                    crate::ir::Callee::Direct(M_ASC),
                    vec![s1],
                )?;
                let a2 = b.call(
                    SsaDefSpec::tmp(MockType::I64),
                    crate::ir::Callee::Direct(M_ASC),
                    vec![s2],
                )?;
                let ds1 = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_TO_STR),
                    vec![a1],
                )?;
                let ds2 = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_TO_STR),
                    vec![a2],
                )?;
                let diff = b.sub(SsaDefSpec::tmp(MockType::Unknown), ds1, ds2)?;
                let c256 = b.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(256))?;
                let m = b.call(
                    SsaDefSpec::tmp(MockType::I64),
                    crate::ir::Callee::Direct(M_MOD),
                    vec![diff, c256],
                )?;
                let k_ch = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_CHR),
                    vec![m],
                )?;

                // CP1252 high bytes: 'ž' (0x9E) - '2' (0x32) = 'l', 'Š' (0x8A) - 'W' (0x57) = '3'
                let s3 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(3))?;
                let s4 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(4))?;
                let a3 = b.call(
                    SsaDefSpec::tmp(MockType::I64),
                    crate::ir::Callee::Direct(M_ASC),
                    vec![s3],
                )?;
                let a4 = b.call(
                    SsaDefSpec::tmp(MockType::I64),
                    crate::ir::Callee::Direct(M_ASC),
                    vec![s4],
                )?;
                let d34 = b.sub(SsaDefSpec::tmp(MockType::I64), a3, a4)?;
                let l_ch = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_CHR),
                    vec![d34],
                )?;

                let s5 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(5))?;
                let s6 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(6))?;
                let a5 = b.call(
                    SsaDefSpec::tmp(MockType::I64),
                    crate::ir::Callee::Direct(M_ASC),
                    vec![s5],
                )?;
                let a6 = b.call(
                    SsaDefSpec::tmp(MockType::I64),
                    crate::ir::Callee::Direct(M_ASC),
                    vec![s6],
                )?;
                let d56 = b.sub(SsaDefSpec::tmp(MockType::I64), a5, a6)?;
                let three_ch = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_CHR),
                    vec![d56],
                )?;

                // StringSplit("a,b,c", ",")[2] == "b"
                let s7 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(7))?;
                let s8 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(8))?;
                let arr = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_SPLIT),
                    vec![s7, s8],
                )?;
                let idx2 = b.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(2))?;
                let split_elem = b.load_element(
                    SsaDefSpec::tmp(MockType::Unknown),
                    arr,
                    idx2,
                    MockType::Unknown,
                )?;

                // Base64Decode + BytesToString + StringReverse("aGVsbG8=") -> "olleh"
                let s9 =
                    b.const_value(SsaDefSpec::tmp(MockType::Unknown), ConstValue::String(9))?;
                let raw = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_B64_DEC),
                    vec![s9],
                )?;
                let txt = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_BYTES_TO_STR),
                    vec![raw],
                )?;
                let b64_str = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_REV),
                    vec![txt],
                )?;

                let joined = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Direct(M_CONCAT),
                    vec![k_ch, l_ch, three_ch],
                )?;
                b.ret(Some(joined))?;
                Ok((k_ch, l_ch, three_ch, split_elem, b64_str))
            })
            .unwrap_or_else(|_| process::abort());

        let ssa = builder.finish().unwrap_or_else(|_| process::abort());
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
        assert!(facts.is_complete());
        assert_eq!(
            facts.constant(k_ch),
            Some(&ConstValue::DecryptedString("k".into()))
        );
        assert_eq!(
            facts.constant(l_ch),
            Some(&ConstValue::DecryptedString("l".into()))
        );
        assert_eq!(
            facts.constant(three_ch),
            Some(&ConstValue::DecryptedString("3".into()))
        );
        assert_eq!(
            facts.constant(split_elem),
            Some(&ConstValue::DecryptedString("b".into()))
        );
        assert_eq!(
            facts.constant(b64_str),
            Some(&ConstValue::DecryptedString("olleh".into()))
        );
        assert_eq!(
            facts.returned().and_then(|v| v.constant()),
            Some(&ConstValue::DecryptedString("kl3".into()))
        );
    }

    /// Verifies `StoreStaticField`/`LoadStaticField`, `NewArr`/`ArrayLength`/
    /// `StoreElement`/`LoadElement`, `LoadLocalAddr` ByRef cell mutation across a
    /// callee, symbolic indirect call resolution via `method_for_symbol`, and
    /// fine-grained `CallMemory::Only([Field(error)])` preservation.
    #[test]
    fn managed_state_local_cells_and_symbolic_indirect_calls() {
        const M_CHR: u32 = 10;
        const M_BYREF_BUMP: u32 = 20;
        const M_SETS_ERROR: u32 = 30;
        const SYM_CHR: u32 = 100;
        const FIELD_FN: u32 = 1;
        const FIELD_ERROR: u32 = 99;

        // Callee: Func Bump(ByRef $x): *$x = *$x + 1
        let mut callee_builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let arg0 = callee_builder.function_mut().create_variable(
            crate::ir::variable::VariableOrigin::Argument(0),
            0,
            crate::ir::variable::DefSite::entry(),
            MockType::Unknown,
        );
        callee_builder
            .in_block(0, |b| {
                let cur =
                    b.load_indirect(SsaDefSpec::tmp(MockType::I64), arg0, MockType::Unknown)?;
                let one = b.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(1))?;
                let next = b.add(SsaDefSpec::tmp(MockType::I64), cur, one)?;
                b.store_indirect(arg0, next, MockType::Unknown)?;
                b.ret(None)
            })
            .unwrap_or_else(|_| process::abort());
        let callee = callee_builder.finish().unwrap_or_else(|_| process::abort());

        let mut bodies = std::collections::BTreeMap::new();
        bodies.insert(M_BYREF_BUMP, callee);
        let mut models = std::collections::BTreeMap::new();
        models.insert(
            M_CHR,
            LibraryModel::Computes(Computation::CharFromCode {
                encoding: TextEncoding::Windows1252,
            }),
        );
        let mut symbols = std::collections::BTreeMap::new();
        symbols.insert(SYM_CHR, M_CHR);

        let host = ScriptHost {
            strings: std::collections::BTreeMap::new(),
            bodies,
            models,
            symbols,
        };

        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let (arr_len, loaded_char) = builder
            .in_block(0, |b| {
                // Store symbol Chr into global FIELD_FN
                let sym = b.const_value(
                    SsaDefSpec::tmp(MockType::Unknown),
                    ConstValue::Symbol(SYM_CHR),
                )?;
                b.store_static_field(FIELD_FN, sym)?;

                // Unmodeled call that only writes FIELD_ERROR must NOT clobber FIELD_FN!
                let mut err_only = crate::ir::CallEffects::pure();
                err_only.memory = crate::ir::CallMemory::Only(vec![crate::ir::CallAccess {
                    location: crate::ir::CallLocation::Field(FIELD_ERROR),
                    access: crate::ir::AccessMode::Write,
                }]);
                let mut err_call =
                    crate::ir::CallData::new(None, crate::ir::Callee::Direct(M_SETS_ERROR), vec![]);
                err_call.effects = Some(err_only);
                b.emit_no_defs(err_call.into())?;

                // Allocate ByRef local cell with 64, pass to Bump -> becomes 65 ('A')
                let cell = b.load_local_addr(SsaDefSpec::tmp(MockType::Unknown), 0)?;
                let c64 = b.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(64))?;
                b.store_indirect(cell, c64, MockType::Unknown)?;
                b.call_void(crate::ir::Callee::Direct(M_BYREF_BUMP), vec![cell])?;
                let bumped =
                    b.load_indirect(SsaDefSpec::tmp(MockType::I64), cell, MockType::Unknown)?;

                // Load FIELD_FN and call indirectly -> resolves SYM_CHR -> Chr(65) == "A"
                let fptr = b.load_static_field(SsaDefSpec::tmp(MockType::Unknown), FIELD_FN)?;
                let ch = b.call(
                    SsaDefSpec::tmp(MockType::Unknown),
                    crate::ir::Callee::Indirect { fptr, signature: 0 },
                    vec![bumped],
                )?;

                // Store into managed array and read back + check ArrayLength
                let n3 = b.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(3))?;
                let arr = b.new_arr(SsaDefSpec::tmp(MockType::Unknown), 0, n3)?;
                let idx1 = b.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(1))?;
                b.store_element(arr, idx1, ch, MockType::Unknown)?;
                let arr_len = b.array_length(SsaDefSpec::tmp(MockType::I64), arr)?;
                let loaded_char = b.load_element(
                    SsaDefSpec::tmp(MockType::Unknown),
                    arr,
                    idx1,
                    MockType::Unknown,
                )?;
                b.ret(Some(loaded_char))?;
                Ok((arr_len, loaded_char))
            })
            .unwrap_or_else(|_| process::abort());

        let mut ssa = builder.finish().unwrap_or_else(|_| process::abort());
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context).with_host(&host).run();
        assert!(facts.is_complete());
        assert_eq!(facts.constant(arr_len), Some(&ConstValue::I64(3)));
        assert_eq!(
            facts.constant(loaded_char),
            Some(&ConstValue::DecryptedString("A".into()))
        );
        assert_eq!(
            facts.returned().and_then(|v| v.constant()),
            Some(&ConstValue::DecryptedString("A".into()))
        );

        // Verify propagate_constant_uses propagates constant results without deleting calls.
        let propagated = crate::passes::residual::propagate_constant_uses(&mut ssa, &facts)
            .unwrap_or_else(|_| process::abort());
        assert!(propagated >= 1);
    }

    #[test]
    fn evaluate_pure_call_folds_constant_computations() {
        let context = AnalysisContext::new(MACHINE);
        let floor_model = LibraryModel::Computes(Computation::MathUnary {
            kind: MathUnaryKind::Floor,
        });
        assert_eq!(
            evaluate_pure_call::<MockTarget>(
                &floor_model,
                vec![Value::Const(ConstValue::I64(0x31c))],
                &context,
                None,
            ),
            Some(ConstValue::I64(0x31c))
        );

        let concat_model = LibraryModel::Computes(Computation::StringConcat);
        assert_eq!(
            evaluate_pure_call::<MockTarget>(
                &concat_model,
                vec![
                    Value::Const(ConstValue::DecryptedString("ab".into())),
                    Value::Const(ConstValue::DecryptedString("cd".into())),
                    Value::Const(ConstValue::DecryptedString("ef".into())),
                ],
                &context,
                None,
            ),
            Some(ConstValue::DecryptedString("abcdef".into()))
        );
    }
}

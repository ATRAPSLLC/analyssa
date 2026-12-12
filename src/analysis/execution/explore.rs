//! Exploring every path of a function.
//!
//! A path runs concretely while the program decides where it goes, and forks
//! at a branch it cannot decide. Paths advance lowest reverse-postorder first,
//! so the alternatives of one branch reach the block where they meet before
//! either runs past it, and [`Arrivals`] joins them there.

use std::{
    cell::{Cell, RefCell},
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
    mem,
    ops::Range,
    ptr,
    rc::Rc,
    sync::Arc,
};

use rustc_hash::{FxHashMap, FxHashSet};

use self::control::CallControlEntry;
use crate::{
    analysis::{
        budget::Budget,
        context::AnalysisContext,
        execution::{
            ArgumentBindings, BranchContinuation, BranchSite, CodeMemory, CodeRefusal,
            CodeTransfer, CodeTransferKind, ContinuationBinding, EnteredCode, EntrySite, InForce,
            InstructionSources, MachineEffects, ReturnBinding,
            access::{Access, Numbers},
            alignment::{CongruenceLookup, RootCongruences},
            arguments::ExecutorArguments,
            arrivals::{Arrivals, Path, Recurrence},
            body::{ExecutorCodeMemory, SourceBody},
            branch::{Branches, Decision},
            dependence::{COUNTED, Carried, Dependence, LaunchShift},
            edges::{EdgeAllowance, EdgeObservationPlan},
            facts::{
                ArgumentBytes, CallFacts, CallTargets, Completion, ExecutionUsage, HandOff,
                HandOffReason, Observations, StaticFacts, TransferOrder,
            },
            findings::{Finding, FindingKind, Findings},
            frame::{CallScope, Entry, Frame, Governed, HeldRegister, Registers, Resumption},
            handover::Handover,
            host::{
                CallBinding, CallModel, CallSite, CellVariation, ExecutionHost, ExecutorParameters,
                Launch, LaunchCell, ModelControl, ParameterBindings,
            },
            inputs::CallInputs,
            marks::{Marker, UnwrittenUseKind},
            memory::{Launched, MemoryRefusal, Through, WriteSite, Writing},
            observation::{CallLimits, CallSelection},
            provenance::{Origin, Provenance},
            reads::{Read, Reads},
            refine::{Conditions, Taken},
            regions::{self, LaunchLayout, Region, Walk},
            register,
            retention::{Retention, SAMPLE_STEPS, Tally},
            shape::Shape,
            span::Span,
            state::{Passed, State},
            step::{Stepper, Stop},
            trace::{LoopVisit, Trace},
            types::TypeLayouts,
            uses::{UseSite, Uses},
            value::{Address, Root, Value},
        },
    },
    ir::{
        CallInputKey, Callee,
        function::{SsaFunction, StatedRegister},
        instruction::SsaInstruction,
        integer::IntegerType,
        ops::{CallEffects, CallTermination, Capture, SsaOp},
        value::ConstValue,
        variable::{SsaVarId, VariableRole},
    },
    pointer::PointerSize,
    target::{Endianness, Target, TypeLayout},
};

mod control;

/// Immutable logical and physical return contracts for one selected model.
struct ModelBoundary {
    /// Identity-only logical destination requirement.
    binding: ReturnBinding,
    /// Selected model's actual physical effects.
    machine: MachineEffects,
    /// Whether the call is stated never to return: a model's normal return
    /// then resumes nothing, and the path ends there.
    never_returns: bool,
}

/// What one alternative of a model said of its call.
struct Modelled<T: Target> {
    /// What the call returns.
    returned: Value<T>,
    /// The numbers it may be beyond what its value says
    /// ([`ModelCall::return_value_in`](crate::analysis::execution::ModelCall::return_value_in)).
    span: Option<Span>,
    /// How the call transfers control.
    control: ModelControl,
    /// Whether the model read never-written bits through a pointer it was
    /// handed.
    read: bool,
    /// Whether this alternative is the call's failure, where the model said.
    failed: Option<bool>,
}

/// Exact structural identity of one retained call domain.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct CallKey {
    /// Immediate retained parent, or the original root.
    parent: Option<usize>,
    /// Actual caller identity in the enclosing body-method table.
    caller: usize,
    /// Call position local to that caller.
    site: (usize, usize),
    /// Actual entered body-method identity.
    body: usize,
}

/// One selected structural call and its callee-local observation domain.
struct CallRecord<T: Target> {
    /// Immediate parent record, or the original root body.
    parent: Option<usize>,
    /// Actual caller in the shared body-method table.
    caller_body: usize,
    /// Retired caller continuation, linked through earlier bounded records.
    returns: Option<usize>,
    /// Mapping from this retired observation to its next retired observation.
    returns_binding: ReturnBinding,
    /// Call position in the immediate caller body.
    site: (usize, usize),
    /// Actual entered target, indexed by body and method identity.
    body: usize,
    /// Entry bindings intersected across every visit, including omitted pairings.
    entries: Option<FxHashMap<SsaVarId, Value<T>>>,
    /// Facts intersected across visits to this site and target.
    observed: Observations<T>,
}

/// How a call enters the body it activates.
#[derive(Debug, Clone, Copy)]
struct EnteredBy {
    /// The call replaces the caller's activation.
    tail: bool,
    /// The call's target was a value the execution computed.
    computed: bool,
    /// The call is stated never to return, or is a tail call out of an
    /// activation one such entered.
    never_returns: bool,
    /// The code the call enters was read from bytes that depend on the
    /// launch: another launch runs other code there.
    varying_code: bool,
}

impl<T: Target> CallRecord<T> {
    /// Intersects supplied inputs independently from conditional body definitions.
    fn enter(&mut self, frame: &Frame<T>, inputs: Vec<SsaVarId>) {
        let current: FxHashMap<_, _> = inputs
            .into_iter()
            .filter_map(|value| {
                let held = frame.held_value(value)?;
                // An entry value depending on the launch is no fact of the
                // program.
                let held = if frame.dependence(value) == Dependence::Fixed {
                    held.clone()
                } else {
                    Value::Unknown
                };
                Some((value, held))
            })
            .collect();
        let Some(entries) = &mut self.entries else {
            self.entries = Some(current);
            return;
        };
        for (value, known) in entries.iter_mut() {
            *known = known.join(current.get(value).unwrap_or(&Value::Unknown));
        }
        for value in current.keys() {
            // An input first supplied after another visit was unknown on that visit.
            entries.entry(*value).or_insert(Value::Unknown);
        }
    }

    /// Merges the entry meet into definitions only when sealing this source domain.
    fn into_facts(
        mut self,
        completion: Completion,
        sources: Option<Arc<InstructionSources>>,
    ) -> CallFacts<T> {
        for (value, held) in self.entries.into_iter().flatten() {
            self.observed.value(value, &held);
        }
        CallFacts {
            parent: self.parent,
            caller_body: self.caller_body,
            block: self.site.0,
            instruction: self.site.1,
            body: self.body,
            facts: self
                .observed
                .into_facts(completion)
                .in_call_context()
                .with_instruction_sources(sources),
        }
    }
}

/// One argument as one way of a call's flags reads it
/// ([`Explorer::flag_ways`]): the constant the model reads, and the bits of
/// the value the call passes that the way decides set and clear.
struct FlagWay<T: Target> {
    /// The argument.
    argument: usize,
    /// What the model reads it as.
    value: Value<T>,
    /// Its bits the way decides set.
    ones: u128,
    /// Its bits the way decides clear.
    zeros: u128,
}

/// One exploration of one function.
pub struct Explorer<'a, T: Target> {
    /// Optional host cancellation probe.
    cancelled: Option<&'a dyn Fn() -> bool>,
    /// The image, the target, and the budgets.
    context: &'a AnalysisContext<'a>,
    /// What the host says about calls.
    host: &'a dyn ExecutionHost<T>,
    /// The function explored.
    root_ssa: &'a SsaFunction<T>,
    /// The root's method identity, moved into its body record.
    root_method: Option<T::MethodRef>,
    /// Every function the exploration runs, the explored one first.
    bodies: Vec<SourceBody<'a, T>>,
    /// The indices of each body, by its address: one body entered as several
    /// methods has an entry per method.
    body_indices: FxHashMap<*const SsaFunction<T>, Vec<usize>>,
    /// The method each body was entered as, by the same index.
    methods: Vec<Option<T::MethodRef>>,
    /// Each body's order and loops, by the same index.
    shapes: Vec<Shape>,
    /// Variable layouts shared across the paths of each body.
    layouts: Vec<TypeLayouts<'a, T>>,
    /// What the transfer at each point hands on of the registers its body
    /// names, by body, block and instruction, made the first time a path
    /// passes it ([`Explorer::handover`]).
    handovers: FxHashMap<(usize, usize, usize), Arc<Handover>>,
    /// What each body's forks are refined through, by the same index.
    conditions: Vec<Conditions<T>>,
    /// What each body's activations may still read, by the same index.
    reads: Vec<Reads>,
    /// Paths waiting to run, by their order key and then their number.
    queue: BinaryHeap<Reverse<(Vec<usize>, u64)>>,
    /// The waiting paths, by number.
    waiting: FxHashMap<u64, Path<T>>,
    /// Whether the run stopped with the path that could not go on handed on
    /// where it stood ([`Self::stop`]), so every waiting path is too.
    stopped: bool,
    /// How many waiting paths hold each activation in their frames.
    holders: FxHashMap<u32, usize>,
    /// How many waiting paths will give their next activation each number:
    /// the least is the lowest activation a waiting path can still enter.
    entering: BTreeMap<u64, usize>,
    /// The next path number.
    next_path: u64,
    /// Where paths have arrived.
    arrivals: Arrivals<T>,
    /// What the visits observed.
    observed: Observations<T>,
    /// Access coverage shares unions across paths without retaining executed instructions.
    uses: Rc<RefCell<Uses>>,
    /// Finite source events collected when a path completes or is abandoned.
    instruction_sources: InstructionSources,
    /// Selected actual body entries and their retained-record bound.
    call_selection: CallSelection<'a>,
    /// Immutable requested edge sites, compiled under owner request-count bounds.
    edge_plan: Option<&'a EdgeObservationPlan<'a, T>>,
    /// Single trial reservation, separate from execution work and completion.
    edge_allowance: EdgeAllowance,
    /// What the run found wrong with the program.
    findings: Findings,
    /// Maximum distinct selected code transfers, when the owner requested them.
    code_transfer_limit: Option<usize>,
    /// Complete admitted body transfers before the owner limit is reached.
    code_transfers: BTreeSet<CodeTransfer>,
    /// Whether a distinct selected transfer exceeded the limit.
    code_transfers_exhausted: bool,
    /// How the recorded transfers follow one another along the paths.
    code_transfer_order: TransferOrder,
    /// The instructions whose writes the code each recorded transfer entered
    /// held, as it entered.
    code_transfer_writers: BTreeMap<CodeTransfer, BTreeSet<WriteSite>>,
    /// Every visited indirect call site's resolution, recorded on every visit.
    call_targets: CallTargets<T::MethodRef>,
    /// Whether each callee a never-returning call names leaves by a jump
    /// ([`Self::leaves_by_jump`]), for the callees whose answer read only code
    /// the host knows, which no run changes.
    jump_exits: FxHashMap<T::MethodRef, bool>,
    /// Indexed explicit root sites, built once for logarithmic membership.
    call_sites: BTreeSet<(usize, usize)>,
    /// Whether an actual selected entry could not retain a new observation domain.
    calls_truncated: bool,
    /// Stable records keyed by ancestry, caller body, local site and entered body.
    call_indices: BTreeMap<CallKey, usize>,
    /// Separately scoped observations for calls that actually entered a body.
    call_records: Vec<CallRecord<T>>,
    /// Instructions run so far.
    steps: usize,
    /// Proven trapping instructions encountered across paths.
    traps: usize,
    /// The process launch the root began in, where its host states one,
    /// which notes the paths' reads of it ([`ProcessEnvironment::launch`](crate::analysis::execution::ProcessEnvironment::launch)).
    launch: Option<Launched>,
    /// Where the launch lays its vectors out, where the root began in one.
    launch_layout: Option<LaunchLayout>,
    /// The regions of the launch's decisions met so far, by body and region
    /// ([`Region`]).
    regions: FxHashMap<(usize, Governed), Arc<Region>>,
    /// Paths begun so far.
    paths: usize,
    /// State copies created for independent alternatives.
    alternative_snapshots: usize,
    /// Sides of forks no input satisfies.
    infeasible_paths: usize,
    /// The most of each kind the execution held at once, as sampled
    /// ([`Self::sample`]).
    retention: Retention,
    /// The step count at which the next sample is taken.
    next_sample: usize,
    /// How the exploration ended, once it has.
    ended: Option<Completion>,
}

impl<'a, T: Target> Explorer<'a, T> {
    /// An exploration of `ssa`.
    pub fn new(
        ssa: &'a SsaFunction<T>,
        method: Option<T::MethodRef>,
        context: &'a AnalysisContext<'a>,
        host: &'a dyn ExecutionHost<T>,
    ) -> Self {
        Self {
            context,
            host,
            cancelled: None,
            root_ssa: ssa,
            root_method: method,
            bodies: Vec::new(),
            body_indices: FxHashMap::default(),
            methods: Vec::new(),
            shapes: Vec::new(),
            layouts: Vec::new(),
            handovers: FxHashMap::default(),
            conditions: Vec::new(),
            reads: Vec::new(),
            queue: BinaryHeap::new(),
            waiting: FxHashMap::default(),
            stopped: false,
            holders: FxHashMap::default(),
            entering: BTreeMap::new(),
            next_path: 0,
            arrivals: Arrivals::default(),
            observed: Observations::default(),
            uses: Rc::default(),
            instruction_sources: InstructionSources::default(),
            call_selection: CallSelection::Sites(&[]),
            edge_plan: None,
            edge_allowance: EdgeAllowance::default(),
            findings: Findings::default(),
            code_transfer_limit: None,
            code_transfers: BTreeSet::new(),
            code_transfer_order: TransferOrder::default(),
            code_transfer_writers: BTreeMap::new(),
            code_transfers_exhausted: false,
            call_targets: CallTargets::default(),
            jump_exits: FxHashMap::default(),
            call_sites: BTreeSet::new(),
            calls_truncated: false,
            call_indices: BTreeMap::new(),
            call_records: Vec::new(),
            steps: 0,
            traps: 0,
            launch: None,
            launch_layout: None,
            regions: FxHashMap::default(),
            paths: 0,
            alternative_snapshots: 0,
            infeasible_paths: 0,
            retention: Retention::default(),
            next_sample: 0,
            ended: None,
        }
    }

    /// Installs the host's cancellation probe.
    pub fn with_cancellation(mut self, cancelled: Option<&'a dyn Fn() -> bool>) -> Self {
        self.cancelled = cancelled;
        self
    }

    /// Selects actual body entries without allocating records for unvisited calls.
    pub fn with_call_selection(mut self, selection: CallSelection<'a>) -> Self {
        self.call_selection = selection;
        if let CallSelection::Sites(sites) = selection {
            self.call_sites.extend(sites.iter().copied());
        }
        self
    }

    /// Installs source-bound requests and one enclosing-trial payload reservation.
    pub fn with_edge_observations(
        mut self,
        plan: Option<&'a EdgeObservationPlan<'a, T>>,
        maximum_bytes: usize,
    ) -> Self {
        self.edge_plan = plan;
        self.edge_allowance = EdgeAllowance::new(maximum_bytes);
        self
    }

    /// Installs the owner's bound for selected source transfers.
    pub const fn with_code_transfers(mut self, maximum: Option<usize>) -> Self {
        self.code_transfer_limit = maximum;
        self
    }

    /// Retains a distinct selected transfer only after the body actually
    /// enters; `computed` when its target came from a computed value.
    fn record_code_transfer(&mut self, path: &mut Path<T>, transfer: CodeTransfer, computed: bool) {
        let Some(maximum) = self.code_transfer_limit else {
            return;
        };
        if self.code_transfers_exhausted {
            return;
        }
        let from = self
            .methods
            .get(transfer.from_body)
            .and_then(Option::as_ref);
        let Some(to) = self.methods.get(transfer.to_body).and_then(Option::as_ref) else {
            return;
        };
        if !self.host.observes_code_transfer(from, to, computed) {
            return;
        }
        if !self.code_transfers.contains(&transfer) {
            if self.code_transfers.len() == maximum {
                self.code_transfers_exhausted = true;
                return;
            }
            self.code_transfers.insert(transfer);
        }
        // Who wrote the code the path enters, as it enters it.
        let written: BTreeSet<WriteSite> = self
            .host
            .code_spans(to)
            .into_iter()
            .flat_map(|(address, len)| path.state.memory().write_sites(address, len))
            .collect();
        if !written.is_empty() {
            self.code_transfer_writers
                .entry(transfer)
                .or_default()
                .extend(written);
        }
        // Where the path came from, among the transfers it recorded.
        let (first, before) = path.trace.take_transfer(transfer);
        if first {
            self.code_transfer_order.first.insert(transfer);
        }
        if !before.is_empty() {
            self.code_transfer_order
                .after
                .entry(transfer)
                .or_default()
                .extend(before);
        }
    }

    /// Records an actual admitted transfer after phis, before any arrival-state join.
    fn observe_edge(&mut self, path: &Path<T>, from: usize, to: usize) {
        let Some(plan) = self.edge_plan else {
            return;
        };
        let Some(frame) = path.state.frame() else {
            return;
        };
        let Some(body) = self.body(frame.body()) else {
            return;
        };
        let observed = if path.is_root() {
            &mut self.observed
        } else {
            let Some(slot) = frame.observation().and_then(|scope| scope.body) else {
                return;
            };
            let Some(record) = self
                .call_records
                .get_mut(slot)
                .filter(|record| record.body == frame.body())
            else {
                return;
            };
            &mut record.observed
        };
        observed.edges.observe(
            plan,
            &body,
            (from, to),
            (&path.state, self.host),
            self.context,
            &mut self.edge_allowance,
        );
    }

    /// Finds the observation domain of the currently executing source body.
    fn observation(&mut self, path: &Path<T>) -> Option<&mut Observations<T>> {
        if path.is_root() {
            return Some(&mut self.observed);
        }
        let frame = path.state.frame()?;
        let slot = frame.observation()?.body?;
        let record = self.call_records.get_mut(slot)?;
        (frame.body() == record.body).then_some(&mut record.observed)
    }

    /// Stops at an execution boundary when the host cancels this invocation.
    fn check_cancelled(&mut self) -> bool {
        if self.context.interrupted() || self.cancelled.is_some_and(|probe| probe()) {
            self.end(Completion::Cancelled);
            true
        } else {
            false
        }
    }

    /// Stops before a synchronous resolution's reported code refusal can
    /// become fallback: a code limit exhausts the trial, and code that cannot
    /// be fetched refuses it at `block`.
    fn check_code_refusal(&mut self, refusals: &Cell<Option<CodeRefusal>>, block: usize) -> bool {
        match refusals.get() {
            None => false,
            Some(CodeRefusal::Limit(exhaustion)) => {
                self.end(Completion::Exhausted(exhaustion));
                true
            }
            Some(CodeRefusal::Fetch(reason)) => {
                self.end(Completion::Memory { block, reason });
                true
            }
        }
    }

    /// Whether a code request found the code a transfer reaches in storage
    /// the path leaves without execute permission
    /// ([`MemoryRefusal::NotExecutable`]), as the host reported it to the
    /// request's memory or returned it.
    fn fetch_faults(
        refusals: &Cell<Option<CodeRefusal>>,
        returned: Option<&MemoryRefusal>,
    ) -> bool {
        refusals.get() == Some(CodeRefusal::Fetch(MemoryRefusal::NotExecutable))
            || refusals.get().is_none() && returned == Some(&MemoryRefusal::NotExecutable)
    }

    /// The bytes over which a code request found the code a transfer reaches
    /// held in force apart by paths that met, so that it is fetched on some
    /// ways and not on others ([`MemoryRefusal::UndecidedProtection`]), as
    /// the host reported it to the request's memory or returned it.
    fn fetch_undecided(
        refusals: &Cell<Option<CodeRefusal>>,
        returned: Option<&MemoryRefusal>,
    ) -> Option<(Address, u64)> {
        let reason = match refusals.get() {
            Some(CodeRefusal::Fetch(reason)) => Some(reason),
            Some(CodeRefusal::Limit(_)) => None,
            None => returned.copied(),
        };
        match reason {
            Some(MemoryRefusal::UndecidedProtection { address, len }) => Some((address, len)),
            _ => None,
        }
    }

    /// Splits `path`, standing before the access at `site` of its running
    /// activation, into one path for each way the permissions paths that met
    /// left over the `len` bytes from `address` may be in force, each holding
    /// that way alone over the range they were left over, to run the access
    /// again ([`MemoryRefusal::UndecidedProtection`]).
    fn split(&mut self, path: Path<T>, site: (usize, usize), (address, len): (Address, u64)) {
        // The first piece of the bytes more than one way holds over: a way
        // taken there holds over the whole range paths that met left holding
        // them, and the access, run again, splits on the next such range
        // where it fares apart there too.
        let Some((address, _, held)) = path
            .state
            .memory()
            .instruction_sources()
            .permissions_over(address, len)
            .into_iter()
            .find(|(_, _, in_force)| in_force.definite().is_none())
        else {
            self.end(Completion::Memory {
                block: site.0,
                reason: MemoryRefusal::UndecidedProtection { address, len },
            });
            self.stop(&path);
            return;
        };
        let ways: Vec<InForce> = held.each().collect();
        let Some(body) = path.state.frame().map(Frame::body) else {
            return;
        };
        if !self.begin_paths(ways.len().saturating_sub(1)) {
            self.stop(&path);
            return;
        }
        for way in ways {
            let mut fork = path.clone();
            fork.state
                .memory_mut()
                .instruction_sources_mut()
                .narrow_permissions(address, way);
            fork.trace.split(body, site, way);
            self.push(fork);
        }
    }

    /// Faults `path` at the transfer at `site`, whose code lies in storage
    /// the path leaves without execute permission: the machine faults the
    /// fetch, found as [`FindingKind::UnexecutableFetch`], and the path goes
    /// on only where a handler receives the raise, as the transfer leaves it
    /// (the code it reaches never ran).
    fn fault_fetch(&mut self, path: Path<T>, site: (usize, usize)) {
        if let Some(frame) = path.state.frame()
            && !self
                .findings
                .has(frame.body(), site.0, site.1, FindingKind::UnexecutableFetch)
        {
            self.findings.record(Finding {
                body: frame.body(),
                block: site.0,
                instruction: site.1,
                kind: FindingKind::UnexecutableFetch,
                access: None,
                object: None,
                witness: path.trace.decisions().witness(),
            });
        }
        self.traps = self.traps.saturating_add(1);
        self.raise(path, site);
    }

    /// Withholds this invocation after a path's semantic failure.
    fn check_path(&mut self, path: &Path<T>, block: usize) -> bool {
        if self.ended.is_some() || self.check_cancelled() {
            return false;
        }
        if path.state.identity_exhausted() {
            self.end(Completion::IdentityExhausted);
            return false;
        }
        if path
            .state
            .frame()
            .and_then(|frame| self.layouts.get(frame.body()))
            .is_some_and(TypeLayouts::is_unsupported)
        {
            self.end(Completion::UnsupportedType);
            return false;
        }
        if let Some(reason) = path.state.memory().refusal() {
            self.end(Completion::Memory { block, reason });
            self.stop(path);
            return false;
        }
        // A write the program's own store did not make (a model's, which may
        // hand the storage to the kernel and fail rather than fault) into
        // storage that may not be written leaves no way on the execution
        // can state.
        if let Some((reason, ..)) = path.state.memory().fault() {
            self.end(Completion::Memory { block, reason });
            self.stop(path);
            return false;
        }
        true
    }

    /// The order key of `path`: each activation's block, by its rank in its
    /// function, outermost first.
    fn order(&self, path: &Path<T>) -> Vec<usize> {
        path.state
            .frames()
            .iter()
            .map(|frame| {
                self.shapes
                    .get(frame.body())
                    .map_or(usize::MAX, |shape| shape.rank(frame.position().block))
            })
            .collect()
    }

    /// Queues `path` to run.
    fn push(&mut self, path: Path<T>) {
        let number = self.next_path;
        let Some(next) = self.next_path.checked_add(1) else {
            self.end(Completion::IdentityExhausted);
            return;
        };
        self.next_path = next;
        for frame in path.state.frames() {
            let holders = self.holders.entry(frame.activation()).or_default();
            *holders = holders.saturating_add(1);
        }
        let entering = self
            .entering
            .entry(path.state.next_activation())
            .or_default();
        *entering = entering.saturating_add(1);
        self.queue.push(Reverse((self.order(&path), number)));
        self.waiting.insert(number, path);
    }

    /// Takes the path that runs next.
    fn pop(&mut self) -> Option<Path<T>> {
        let Reverse((_, number)) = self.queue.pop()?;
        let path = self.waiting.remove(&number)?;
        for frame in path.state.frames() {
            if let Some(holders) = self.holders.get_mut(&frame.activation()) {
                *holders = holders.saturating_sub(1);
                if *holders == 0 {
                    self.holders.remove(&frame.activation());
                    self.arrivals.unheld(frame.activation());
                }
            }
        }
        let next = path.state.next_activation();
        if let Some(entering) = self.entering.get_mut(&next) {
            *entering = entering.saturating_sub(1);
            if *entering == 0 {
                self.entering.remove(&next);
            }
        }
        Some(path)
    }

    /// Begins `more` paths beside the running one, and charges the paths
    /// then alive, those waiting to run, the running one and these, against
    /// the path budget ([`Budget::ExecutionPaths`]): paths that met or ended
    /// hold nothing more, and the steps they run are the step budget's.
    /// Returns whether the exploration may go on.
    fn begin_paths(&mut self, more: usize) -> bool {
        self.paths = self.paths.saturating_add(more);
        let alive = self.waiting.len().saturating_add(1).saturating_add(more);
        self.check_limit(Budget::ExecutionPaths, alive)
    }

    /// Charges `demand` against `budget`, ending the exploration when it is
    /// over. Returns whether the exploration may go on.
    fn check_limit(&mut self, budget: Budget, demand: usize) -> bool {
        if let Some(exhaustion) = self.context.budget().check(budget, demand) {
            self.end(Completion::Exhausted(exhaustion));
            return false;
        }
        true
    }

    /// Ends the exploration as `completion`, unless it has already ended.
    fn end(&mut self, completion: Completion) {
        if self.ended.is_none() {
            self.ended = Some(completion);
        }
    }

    /// Where the run has just ended because `path` could not go on (a
    /// refused memory access, a call it does not follow, a spent budget, a
    /// transfer it cannot place), hands `path` on where it stands, as a
    /// transfer to code the run cannot know is ([`HandOffReason::Stopped`]),
    /// so the run stops with what its paths left rather than withholding
    /// it; every waiting path is handed on with it when the run returns. A
    /// run that ended otherwise (cancelled, unsound to go on) is left as it
    /// ended.
    fn stop(&mut self, path: &Path<T>) {
        if self.stopped
            || !matches!(
                self.ended,
                Some(
                    Completion::Memory { .. }
                        | Completion::Exhausted(_)
                        | Completion::UnevaluatedEffects
                        | Completion::Stuck { .. }
                )
            )
        {
            return;
        }
        let Some(position) = path.state.frame().map(Frame::position) else {
            return;
        };
        self.stopped = true;
        self.hand_off(
            path,
            (position.block, position.next),
            None,
            HandOffReason::Stopped,
        );
    }

    /// The body with number `body`.
    fn body(&self, body: usize) -> Option<SourceBody<'a, T>> {
        self.bodies.get(body).cloned()
    }

    /// Lets the running activation of `path`, standing before instruction
    /// `index` of `block` with its phis run, forget what it knows of values
    /// neither its instructions nor the execution read there or later
    /// ([`Reads`]). An activation about to resume in other code is read
    /// whole as it goes there, and forgets nothing.
    fn forget_unread(&self, path: &mut Path<T>, (block, index): (usize, usize)) {
        let Some(frame) = path.state.frame() else {
            return;
        };
        let body = frame.body();
        if frame.resuming().is_some() {
            return;
        }
        let Some((reads, ssa)) = self.reads.get(body).zip(self.bodies.get(body)) else {
            return;
        };
        let besides = || self.reads_besides(body, ssa);
        if let Some(unread) = reads.at(ssa, (block, index), self.context, besides) {
            path.state.forget_unread(&unread);
        }
    }

    /// What the execution reads of an activation of `ssa`, the body
    /// `body`, that its instructions do not show ([`Read`]): what the edge
    /// plan observes as control leaves a block; the registers a transfer
    /// hands on, at the transfer, and those a run resumes with after an
    /// instruction whose write changed the code, after it; and in a run of
    /// a launch, where each walk of a loop began, which a region of the
    /// launch's decision reads as it closes anywhere in the loop or past it
    /// ([`Walk`], [`regions::reach`]).
    fn reads_besides(&self, body: usize, ssa: &SsaFunction<T>) -> Vec<Read> {
        let mut reads: Vec<Read> = self
            .edge_plan
            .map(|plan| plan.reads(ssa))
            .unwrap_or_default()
            .into_iter()
            .map(|(from, value)| Read::OnExit(from, value))
            .collect();
        reads.extend(
            ssa.machine_reads()
                .into_iter()
                .map(|(at, value)| Read::At(at, value)),
        );
        let shape = self.shapes.get(body);
        let definitions = self
            .conditions
            .get(body)
            .map(|conditions| conditions.definitions(ssa));
        if self.launch_layout.is_some()
            && let (Some(shape), Some(definitions)) = (shape, definitions)
        {
            let pointer = self.context.machine().ptr_size;
            for header in (0..ssa.block_count()).filter(|block| shape.is_header(*block)) {
                for phi in ssa
                    .block(header)
                    .into_iter()
                    .flat_map(|block| block.phi_nodes())
                {
                    let Some(induction) =
                        regions::Induction::of(ssa, definitions, shape, phi.result(), pointer)
                    else {
                        continue;
                    };
                    for latch in shape.latches(header) {
                        reads.push(Read::OnExit(latch, induction.entry));
                    }
                }
            }
        }
        reads
    }

    /// Records what the outermost activation's `values` hold on this visit.
    fn observe(&mut self, path: &Path<T>, values: impl IntoIterator<Item = SsaVarId>) {
        let Some(observed) = self.observation(path) else {
            return;
        };
        for value in values {
            let held =
                Self::observable(Some(&path.state.value(value)), path.state.dependence(value))
                    .unwrap_or(Value::Unknown);
            observed.value(value, &held);
        }
    }

    /// What an observation of `held`, depending on the launch as
    /// `dependence` states, records: the value where it is the same in every
    /// launch, unknown where it is not, which no other visit's value joins
    /// to a fact.
    fn observable(held: Option<&Value<T>>, dependence: Dependence) -> Option<Value<T>> {
        held.map(|held| {
            if dependence == Dependence::Fixed {
                held.clone()
            } else {
                Value::Unknown
            }
        })
    }

    /// Whether the bytes `bytes` an observation saw are the same in every
    /// launch, read through their fixed address.
    fn fixed_bytes(path: &Path<T>, bytes: &ArgumentBytes) -> bool {
        path.state
            .memory()
            .launch_read(bytes.address, bytes.bytes.len(), Dependence::Fixed)
            == Dependence::Fixed
    }

    /// Records the known argument runs before the call retires or changes
    /// any memory, each within the tightest extent proven for it: the call's
    /// stated use, the object it lies in.
    fn observe_call(
        &mut self,
        path: &Path<T>,
        site: (usize, usize),
        operation: &SsaOp<T>,
        inputs: &CallInputs<T>,
        model: Option<&dyn CallModel<T>>,
    ) -> Option<()> {
        self.observation(path)?;
        let arguments = inputs.ordinary();
        // Source operand indices do not name the host's logical ABI positions.
        let limits = if inputs.is_projected() {
            CallLimits::unstated()
        } else {
            CallLimits::of(operation, arguments)
        };
        let limits = match model {
            Some(model) => limits.with_model(model, arguments, self.context.machine().ptr_size),
            None => limits,
        };
        let mut seen = Vec::new();
        if !limits.no_memory() {
            let access = Access::new(self.context).with_write_guard(self.host.write_guard());
            let carried = inputs.ordinary_carried();
            for (argument, value) in arguments.iter().enumerate() {
                // A pointer depending on the launch names no bytes of the
                // program's.
                if carried
                    .get(argument)
                    .is_some_and(|held| held.dependence != Dependence::Fixed)
                {
                    continue;
                }
                let limit = limits.prefix(
                    argument,
                    self.context.budget().limit(Budget::ExecutionArgumentBytes),
                );
                if limit == 0 {
                    continue;
                }
                // A pointer naming code shows the program's code, no data.
                let Some(address) = access
                    .address_of(value, None)
                    .filter(|address| !self.host.names_code(*address))
                else {
                    continue;
                };
                let (bytes, bound) = access.bounded_run(
                    path.state.memory(),
                    address,
                    limit,
                    limits.use_bound(argument),
                    path.state.proven_object(address),
                );
                let observed = ArgumentBytes {
                    argument,
                    address,
                    written: path.state.memory().written(address, bytes.len()),
                    bytes,
                    bound,
                    allocated_at: path.state.memory().allocation_site(address.root()),
                };
                if !observed.bytes.is_empty() && Self::fixed_bytes(path, &observed) {
                    seen.push(observed);
                }
            }
        }
        if let Some(observed) = self.observation(path) {
            observed.call(site, seen);
        }
        Some(())
    }

    /// Runs `path`'s running activation to its block's terminator, answering
    /// every call on the way. Returns `None` when the exploration has ended.
    fn run_block(&mut self, mut path: Path<T>) -> Option<Path<T>> {
        loop {
            // Each stop is itself a call or a control transfer. Charge it
            // before execution, including blocks with no value instructions.

            let demand = self.steps.saturating_add(1);
            if !self.check_limit(Budget::ExecutionSteps, demand) {
                self.stop(&path);
                return None;
            }
            self.steps = demand;
            // A finding the block makes carries the decisions of this path.
            let decisions = path.trace.decisions().clone();
            path.state.memory_mut().set_decisions(decisions);
            let frame = path.state.frame()?;
            let ssa = self.body(frame.body())?;
            let position = frame.position();
            let allowance = self
                .context
                .budget()
                .limit(Budget::ExecutionSteps)
                .saturating_sub(self.steps);
            let root = path.is_root();
            let layouts = self.layouts.get(frame.body())?;
            let big_endian = self
                .context
                .machine()
                .byte_order
                .map(|order| order == Endianness::Big);
            // Where a handler may receive a raise, every instruction that may
            // raise leaves the path before it, to raise from.
            let raises = RefCell::new(Vec::new());
            let stepper = Stepper::new(&ssa, self.context)
                .with_host(self.host)
                .with_write_guard(self.host.write_guard())
                .with_layouts(layouts)
                .with_marker(Marker::new(&ssa, big_endian, &self.findings));
            let stepper = if self.raise_reaches_handler(&path) {
                stepper.with_raises(&raises)
            } else {
                stepper
            };
            let (stop, ran) = stepper.run_observed(
                &mut path.state,
                &mut path.trace,
                allowance,
                if root { Some(&mut self.observed) } else { None },
            );
            let raises = raises.into_inner();
            let raised_before = raises.last().map(|raised| raised.at);
            for raised in raises {
                let at = (position.block, raised.at);
                self.raise(
                    Path {
                        state: raised.state,
                        trace: raised.trace,
                        recurrence: Recurrence::default(),
                    },
                    at,
                );
                if self.ended.is_some() {
                    return None;
                }
            }
            self.steps = self.steps.saturating_add(ran.steps);
            if !self.check_limit(Budget::ExecutionSteps, self.steps) {
                self.stop(&path);
                return None;
            }
            let instructions = ssa
                .block(position.block)
                .map_or(&[][..], |block| block.instructions());
            match stop {
                Stop::IdentityExhausted => {
                    self.end(Completion::IdentityExhausted);
                    return None;
                }
                Stop::UnsupportedType => {
                    self.end(Completion::UnsupportedType);
                    return None;
                }
                Stop::Exhausted(exhaustion) => {
                    self.end(Completion::Exhausted(exhaustion));
                    self.stop(&path);
                    return None;
                }
                Stop::Trap => {
                    self.traps = self.traps.saturating_add(1);
                    self.observe_instructions(
                        &path,
                        instructions,
                        position.next,
                        ran.instructions.saturating_sub(1),
                    );
                    // The instruction that trapped is the one before where the
                    // activation stands.
                    let at = path
                        .state
                        .frame()
                        .map_or(0, |frame| frame.position().next.saturating_sub(1));
                    self.raise(path, (position.block, at));
                    return None;
                }
                Stop::Faulted => {
                    self.traps = self.traps.saturating_add(1);
                    self.observe_instructions(
                        &path,
                        instructions,
                        position.next,
                        ran.instructions.saturating_sub(1),
                    );
                    // The machine faults the store. Where a handler may
                    // receive the raise, the path before the store raised
                    // above; the path the store ran on goes no further. A
                    // store the stepper could not tell faults before it ran
                    // (a stream that runs into storage it may not write)
                    // raised from no state the execution holds.
                    let at = path
                        .state
                        .frame()
                        .map_or(0, |frame| frame.position().next.saturating_sub(1));
                    if self.raise_reaches_handler(&path) && raised_before != Some(at) {
                        let reason = path
                            .state
                            .memory()
                            .fault()
                            .map_or(MemoryRefusal::ReadOnlyImage, |(reason, ..)| reason);
                        self.end(Completion::Memory {
                            block: position.block,
                            reason,
                        });
                        self.stop(&path);
                    } else {
                        self.abandon(path);
                    }
                    return None;
                }
                Stop::Refused(reason) => {
                    self.end(Completion::Memory {
                        block: position.block,
                        reason,
                    });
                    self.stop(&path);
                    return None;
                }
                Stop::Split { address, len } => {
                    self.observe_instructions(
                        &path,
                        instructions,
                        position.next,
                        ran.instructions.saturating_sub(1),
                    );
                    let at = path.state.frame().map_or(0, |frame| frame.position().next);
                    self.split(path, (position.block, at), (address, len));
                    return None;
                }
                Stop::Limited => {
                    self.check_limit(Budget::ExecutionSteps, self.steps.saturating_add(1));
                    self.stop(&path);
                    return None;
                }
                Stop::Cancelled => {
                    self.end(Completion::Cancelled);
                    return None;
                }
                Stop::Terminator => {
                    self.observe_instructions(&path, instructions, position.next, ran.instructions);
                    return Some(path);
                }
                Stop::CodeChanged(index) => {
                    self.observe_instructions(&path, instructions, position.next, ran.instructions);
                    path = self.code_changed(path, (position.block, index))?;
                }
                Stop::Resume(_) => {
                    self.observe_instructions(&path, instructions, position.next, ran.instructions);
                    path = self.resume(path)?;
                }
                Stop::Call(index) => {
                    self.observe_instructions(&path, instructions, position.next, ran.instructions);
                    let op = ssa
                        .block(position.block)
                        .and_then(|block| block.instruction(index))
                        .map(|instruction| instruction.op())?;
                    path = self.call(path, (position.block, index), op)?;
                }
            }
        }
    }

    /// Observes executed definitions directly from their operand stream.
    fn observe_instructions(
        &mut self,
        path: &Path<T>,
        instructions: &[SsaInstruction<T>],
        start: usize,
        count: usize,
    ) {
        if self.observation(path).is_none() {
            return;
        }
        for instruction in instructions.iter().skip(start).take(count) {
            instruction
                .op()
                .for_each_def(|value| self.observe(path, [value]));
        }
    }

    /// Executes a call, suspending its caller or transferring the caller's continuation.
    ///
    /// Tail calls retire stack contents and open loop proofs before the callee
    /// executes. Returns `None` when this path finishes or exploration stops.
    fn call(&mut self, mut path: Path<T>, site: (usize, usize), op: &SsaOp<T>) -> Option<Path<T>> {
        if !self.check_path(&path, site.0) {
            return None;
        }
        let (dest, arguments, implicit, staged, tail) =
            op.as_call()
                .map_or((None, &[][..], &[][..], &[][..], false), |call| {
                    (
                        call.dest,
                        call.args.as_slice(),
                        call.implicit_inputs.as_slice(),
                        call.staged.as_slice(),
                        call.tail,
                    )
                });
        let caller = path.state.frame()?;
        let caller_body = caller.body();
        let source = self.body(caller_body)?;
        // A pointer handed to a call as an argument is a pointer into the
        // object it was formed into, or the one it lands in.
        let provenance = Provenance::new(&source, Access::new(self.context));
        let objects = arguments
            .iter()
            .map(|argument| provenance.argument(&path.state, *argument))
            .collect();
        // How far the callee reaches through its arguments, where the call's
        // declaration bounds it.
        let reaches = op
            .stated_call_effects()
            .map(|effects| effects.reaches.clone())
            .unwrap_or_default();
        let mut inputs = CallInputs::capture(arguments, implicit, staged, &path.state)?
            .with_objects(objects)
            .with_reaches(reaches);
        // A routine the run models or does not follow is the call's
        // operation: what it writes and returns is derived from the launch
        // where the call's inputs are, or what it reads is.
        path.state.begin_call(op);
        let stated = op
            .stated_call_effects()
            .is_some_and(|effects| effects.termination == CallTermination::NeverReturns);
        // A tail call out of an activation a call stated never to return
        // entered leaves it as that call was stated to: it never comes back.
        let inherited = !stated
            && tail
            && path
                .state
                .frame()
                .is_some_and(Frame::entered_never_returning);
        let never_returns = stated || inherited;
        // A call to code the run cannot know hands control on only where
        // nothing comes back after it: one stated never to return, or a tail
        // call out of an activation nothing returns past. Any other may come
        // back to code the run would then not have run.
        let ends = never_returns || (tail && !path.state.returns_to_caller());
        // Resolve one implementation while the caller and its memory are live.
        // A body owns its behavior even when the host also offers a model.
        let refusals = Cell::new(None);
        let method = self.callee(op, &path, &inputs, site, &refusals);
        let computed = op
            .as_call()
            .is_some_and(|call| matches!(call.callee, Callee::Indirect { .. }));
        // What the call entered on this visit: a computed target's method,
        // or a direct call's, which is not the one it names where the code
        // there was written since. A target depending on the launch is no
        // fact of the program.
        let fixed_target = op
            .as_call()
            .and_then(|call| call.callee.fptr())
            .is_none_or(|fptr| path.state.dependence(fptr) == Dependence::Fixed);
        self.call_targets
            .record(caller_body, site, method.as_ref().filter(|_| fixed_target));
        if self.check_cancelled() {
            return None;
        }
        if let Some(piece) = Self::fetch_undecided(&refusals, None) {
            self.split(path, site, piece);
            return None;
        }
        if Self::fetch_faults(&refusals, None) {
            self.fault_fetch(path, site);
            return None;
        }
        if ends && refusals.get() == Some(CodeRefusal::Fetch(MemoryRefusal::UnknownCode)) {
            // Where the code goes is no fact of the program where the launch
            // decided it.
            let launched = op
                .as_call()
                .and_then(|call| call.callee.fptr())
                .is_some_and(|fptr| path.state.dependence(fptr) != Dependence::Fixed);
            let target = self.call_target(op, &path).filter(|_| !launched);
            self.hand_off(&path, site, target, HandOffReason::UnknownCode);
            return None;
        }
        if self.check_code_refusal(&refusals, site.0) {
            self.stop(&path);
            return None;
        }
        // A call stated never to return enters no body where it ends there,
        // as `exit` does: the statement already decides that its continuation
        // is never reached. The host's model of it still runs, as it states
        // how the call leaves: a throw raises into the handlers, `exit` ends
        // the path. A callee that leaves by a jump goes on in code the run can
        // follow, as an unpacking stub does, and runs.
        let entered = !never_returns || self.leaves_by_jump(&path, method.as_ref());
        let body = match method.as_ref().filter(|_| entered) {
            Some(method) => self.source_body(&path, method, site, ends)?,
            None => None,
        };
        // A call deeper than the run follows enters no body: it is a call to
        // code the run does not follow, as a recursion with no known base
        // makes, which the host admits or not. Where it does not, the depth
        // is why the run ends.
        let deeper = (!tail)
            .then(|| {
                self.context
                    .budget()
                    .check(Budget::ExecutionDepth, path.state.depth().saturating_add(1))
            })
            .flatten();
        let body = match (body, deeper) {
            (Some(_), Some(exhaustion)) => {
                if !self.host_admits_unevaluated_call(&path, site)? {
                    self.end(Completion::Exhausted(exhaustion));
                    self.stop(&path);
                    return None;
                }
                None
            }
            (body, _) => body,
        };
        let model = if body.is_none() {
            method.as_ref().and_then(|method| self.host.model(method))
        } else {
            None
        };
        let caller = path.state.frame()?;
        let caller_source = self.body(caller.body())?;
        let call_site = CallSite {
            caller: &caller_source,
            caller_method: self.methods.get(caller.body()).and_then(Option::as_ref),
            block: site.0,
            instruction: site.1,
        };
        let mut arguments = ArgumentBindings::new(
            &inputs,
            staged,
            &mut path.state,
            Access::new(self.context).with_write_guard(self.host.write_guard()),
            self.context.machine(),
        );
        if body.is_some() || model.is_some() {
            self.host.arguments(
                call_site,
                method.as_ref(),
                body.as_deref(),
                model,
                &mut arguments,
            );
        }
        let projection = arguments.finish();
        if let Some(exhaustion) = projection.exhaustion {
            self.end(Completion::Exhausted(exhaustion));
            self.stop(&path);
            return None;
        }
        if let Some(uses) = &path.trace.uses {
            for &(address, bytes) in &projection.accesses {
                uses.access(address, bytes);
            }
            if projection.unresolved {
                uses.unresolved();
            }
        }
        if self.check_cancelled() {
            return None;
        }
        if let Some(reason) = path.state.memory().refusal() {
            self.end(Completion::Memory {
                block: site.0,
                reason,
            });
            self.stop(&path);
            return None;
        }
        inputs.project(projection);
        if body.is_none()
            && model.is_none()
            && let Some(uses) = &path.trace.uses
        {
            uses.unresolved();
        }
        let use_site = UseSite {
            owner: path
                .state
                .frame()
                .and_then(|frame| frame.observation())
                .and_then(|scope| scope.body),
            position: site,
        };
        let use_inputs = self.observe_call(&path, site, op, &inputs, model);
        if body.is_none() && model.is_none() && use_inputs.is_some() {
            self.uses.borrow_mut().unresolved(use_site);
        }

        if tail {
            self.retire_loops(&mut path)?;
            if !self.retire_source(&mut path) {
                self.end(Completion::UnstableCode);
                return None;
            }
            path.state.release_stack()?;
        }
        if never_returns && body.is_none() && model.is_none() {
            // What the callee did before not returning is seen only where a
            // handler catches its raise. Elsewhere the path ends there, as at
            // `exit`, where the statement stands on the callee's code; one a
            // tail call inherits stood on the code the activation runs, which
            // was admitted as it was entered, wherever the call goes.
            if self.raise_reaches_handler(&path)
                || !(inherited || self.never_returns_stands(&mut path, method.as_ref(), site)?)
            {
                self.admit_unevaluated_call(&path, site)?;
            }
            path.trace.taint();
            // A call that never returns may raise, as a throw does.
            self.raise_from_call(path, site, tail);
            return None;
        }
        let unresolved = method.is_none();
        if let Some(ref method) = method {
            if let Some(body) = body {
                if !self.machine_matches(&body, Some(method)) {
                    self.end(Completion::IncompatibleMachine);
                    return None;
                }
                if !self.host.admit_code_source(
                    &body,
                    Some(method),
                    path.state.memory_mut().instruction_sources_mut(),
                ) {
                    self.end(Completion::UnstableCode);
                    return None;
                }
                // What the call read since it began is the code it enters.
                let varying_code = path.state.memory().operation_read() != Dependence::Fixed;
                return self.enter(
                    path,
                    site,
                    method,
                    body,
                    &inputs,
                    EnteredBy {
                        tail,
                        computed,
                        never_returns,
                        varying_code,
                    },
                );
            }
            if let Some(model) = model {
                let caller = path.state.frame()?;
                let caller_method = self.methods.get(caller.body()).cloned().flatten();
                let call_site = CallSite {
                    caller: &caller_source,
                    caller_method: caller_method.as_ref(),
                    block: site.0,
                    instruction: site.1,
                };
                let binding = self.host.model_return_binding(call_site, method, model);
                let machine = self.host.model_machine_effects(call_site, method, model);
                self.record_argument_use(&path, site, op);
                return self.modelled(
                    path,
                    site,
                    dest,
                    model,
                    inputs,
                    ModelBoundary {
                        binding,
                        machine,
                        never_returns,
                    },
                );
            }
        }
        if self.check_cancelled() {
            return None;
        }
        // A computed call to no code the execution could know, after which
        // nothing comes back, hands control on: nothing after it is the
        // run's.
        if ends && computed && unresolved && self.call_target(op, &path).is_none() {
            self.hand_off(&path, site, None, HandOffReason::UnknownTarget);
            return None;
        }
        self.admit_unevaluated_call(&path, site)?;
        path.state.clear_machine();
        self.record_argument_use(&path, site, op);
        let returned = self.unanswered(&mut path, op, method.as_ref(), inputs.all());
        // A call the execution does not follow may raise.
        if self.raise_reaches_handler(&path) {
            self.raise_from_call(path.clone(), site, tail);
            if self.ended.is_some() {
                return None;
            }
        }
        let dependence = path.state.memory().opaque_result();
        self.resumed(path, site, dest, Some(returned), dependence.into())
    }

    /// Whether the callee `method` of a call stated never to return leaves
    /// by a jump: its code, or the code of a call at which a path through it
    /// ends ([`SsaFunction::terminal_direct_calls`]), leaves by a computed
    /// transfer ([`SsaFunction::leaves_by_computed_transfer`]). A callee
    /// whose paths end only at calls to code the execution does not know, or
    /// that leave no other way, ends where `exit` does. Each body is read as
    /// the code holds it on `path`; one the host cannot read is not followed.
    /// An answer read only from bodies the host knows, not from code a run
    /// wrote, holds for every call and is kept: a callee that does not leave
    /// by a jump, and none of those it ends at either.
    fn leaves_by_jump(&mut self, path: &Path<T>, method: Option<&T::MethodRef>) -> bool {
        let Some(method) = method else {
            return false;
        };
        if let Some(&known) = self.jump_exits.get(method) {
            return known;
        }
        let mut pending = vec![method.clone()];
        let mut seen = FxHashSet::default();
        let mut stable = true;
        let mut found = false;
        while let Some(method) = pending.pop() {
            if !seen.insert(method.clone()) {
                continue;
            }
            if let Some(&known) = self.jump_exits.get(&method) {
                found = known;
                if found {
                    break;
                }
                continue;
            }
            let memory = || {
                CodeMemory::new(path.state.memory(), self.context).with_stack_owners(&path.state)
            };
            let snapshot = match self.host.body_snapshot(&method, memory()) {
                Ok(snapshot) => snapshot,
                Err(_) => {
                    stable = false;
                    continue;
                }
            };
            stable &= snapshot.is_none();
            let body = match snapshot.as_deref() {
                Some(body) => body,
                None => match self.host.body(&method) {
                    Some(body) => body,
                    None => continue,
                },
            };
            if body.leaves_by_computed_transfer() {
                found = true;
                break;
            }
            for (block, instruction, callee) in body.terminal_direct_calls() {
                let site = CallSite {
                    caller: body,
                    caller_method: Some(&method),
                    block,
                    instruction,
                };
                if let Some(callee) = self.host.method_for_call(site, callee, memory()) {
                    pending.push(callee);
                }
            }
        }
        if stable {
            if found {
                self.jump_exits.insert(method.clone(), true);
            } else {
                // Each body the walk read ends only where the first does.
                self.jump_exits
                    .extend(seen.into_iter().map(|method| (method, false)));
            }
        }
        found
    }

    /// The body `method` runs as on `path`: what the code there holds now,
    /// where the host snapshots it, else the body the host knows. `None`
    /// where the execution ended, refusing the code or the memory it read.
    ///
    /// A call after which nothing comes back (`ends`) to bytes nobody knows
    /// hands control on; any other ends the run, refused the code.
    fn source_body(
        &mut self,
        path: &Path<T>,
        method: &T::MethodRef,
        site: (usize, usize),
        ends: bool,
    ) -> Option<Option<SourceBody<'a, T>>> {
        let refusals = Cell::new(None);
        let snapshot = self.host.body_snapshot(
            method,
            CodeMemory::new(path.state.memory(), self.context)
                .with_stack_owners(&path.state)
                .with_uses(path.trace.uses.as_ref())
                .with_code_refusals(&refusals),
        );
        if ends
            && (refusals.get() == Some(CodeRefusal::Fetch(MemoryRefusal::UnknownCode))
                || matches!(snapshot, Err(MemoryRefusal::UnknownCode)))
        {
            self.hand_off(path, site, None, HandOffReason::UnknownCode);
            return None;
        }
        if let Some(piece) = Self::fetch_undecided(&refusals, snapshot.as_ref().err()) {
            self.split(path.clone(), site, piece);
            return None;
        }
        if self.check_cancelled() || self.check_code_refusal(&refusals, site.0) {
            self.stop(path);
            return None;
        }
        match snapshot {
            Ok(Some(body)) => Some(Some(SourceBody::Owned(body))),
            Ok(None) => Some(self.host.body(method).map(SourceBody::Borrowed)),
            Err(reason) => {
                self.end(Completion::Memory {
                    block: site.0,
                    reason,
                });
                self.stop(path);
                None
            }
        }
    }

    /// Whether the statement that the call at `site` never returns stands on
    /// the code its callee `method` holds now: the callee's body admits as
    /// the source it was lifted from ([`CodeRelifter::admit_code_source`](crate::analysis::execution::CodeRelifter::admit_code_source)),
    /// so the termination the host read in that body holds, whatever the
    /// body writes before it. A call to no body the execution knows has only
    /// the host's word. `None` where the execution ended.
    fn never_returns_stands(
        &mut self,
        path: &mut Path<T>,
        method: Option<&T::MethodRef>,
        site: (usize, usize),
    ) -> Option<bool> {
        let Some(method) = method else {
            return Some(false);
        };
        let Some(body) = self.source_body(path, method, site, true)? else {
            return Some(false);
        };
        Some(
            self.machine_matches(&body, Some(method))
                && self.host.admit_code_source(
                    &body,
                    Some(method),
                    path.state.memory_mut().instruction_sources_mut(),
                ),
        )
    }

    /// Records a use of never-written bits where the call `op` at `site`
    /// hands any to a model or to a function the execution cannot follow,
    /// either of which may read them. A body run in place is handed them,
    /// and uses them only where it does.
    fn record_argument_use(&self, path: &Path<T>, site: (usize, usize), op: &SsaOp<T>) {
        let Some(body) = path.state.frame().map(Frame::body) else {
            return;
        };
        let kind = FindingKind::Unwritten(UnwrittenUseKind::Argument);
        if !self.findings.has(body, site.0, site.1, kind)
            && op
                .uses()
                .iter()
                .any(|used| path.state.marks(*used).is_some())
        {
            self.findings.record(Finding {
                body,
                block: site.0,
                instruction: site.1,
                kind,
                access: None,
                object: None,
                witness: path.trace.decisions().witness(),
            });
        }
    }

    /// Whether the host admits skipping the effects of the call at `site`.
    fn host_admits_unevaluated_call(&self, path: &Path<T>, site: (usize, usize)) -> Option<bool> {
        let caller = path.state.frame()?;
        let caller_source = self.body(caller.body())?;
        Some(self.host.admit_unevaluated_call(CallSite {
            caller: &caller_source,
            caller_method: self.methods.get(caller.body()).and_then(Option::as_ref),
            block: site.0,
            instruction: site.1,
        }))
    }

    /// Checks the configured policy before skipping call effects.
    fn admit_unevaluated_call(&mut self, path: &Path<T>, site: (usize, usize)) -> Option<()> {
        if self.host_admits_unevaluated_call(path, site)? {
            Some(())
        } else {
            self.end(Completion::UnevaluatedEffects);
            self.stop(path);
            None
        }
    }

    /// Resolves the method a call reaches: the one a direct call names, the one the
    /// host resolves a virtual call's receiver to, or for a call through a
    /// pointer, the one the host places at the image address it holds. A
    /// constrained call uses a separate host lookup for its type-selected
    /// implementation, preserving the original receiver-address shape.
    /// Dispatch borrows the argument snapshot captured before a tail transfer,
    /// avoiding a second read or payload copy from caller state.
    fn callee(
        &self,
        op: &SsaOp<T>,
        path: &Path<T>,
        inputs: &CallInputs<T>,
        site: (usize, usize),
        refusals: &Cell<Option<CodeRefusal>>,
    ) -> Option<T::MethodRef> {
        let call = op.as_call()?;
        match &call.callee {
            Callee::Direct(method) => {
                let frame = path.state.frame()?;
                let caller = self.body(frame.body())?;
                self.host.method_for_call_with_inputs(
                    CallSite {
                        caller: &caller,
                        caller_method: self.methods.get(frame.body()).and_then(Option::as_ref),
                        block: site.0,
                        instruction: site.1,
                    },
                    method,
                    inputs.view(),
                    CodeMemory::new(path.state.memory(), self.context)
                        .with_stack_owners(&path.state)
                        .with_uses(path.trace.uses.as_ref())
                        .with_code_refusals(refusals),
                )
            }
            Callee::Virtual(method) => self.host.dispatch(method, inputs.ordinary().first()?),
            Callee::Constrained {
                method,
                constraint_type,
                instance,
            } => {
                let receiver = if *instance {
                    Some(inputs.ordinary().first()?)
                } else {
                    None
                };
                self.host
                    .dispatch_constrained(method, constraint_type, receiver)
            }
            Callee::Indirect { fptr, .. } => {
                let held = path.state.value(*fptr);
                if let Some(ConstValue::Symbol(symbol)) = held.constant() {
                    return self.host.method_for_symbol(symbol);
                }
                let target = Access::new(self.context)
                    .with_write_guard(self.host.write_guard())
                    .address_of(&held, None)?;
                let frame = path.state.frame()?;
                let caller = self.body(frame.body())?;
                self.host.method_at_call(
                    CallSite {
                        caller: &caller,
                        caller_method: self.methods.get(frame.body()).and_then(Option::as_ref),
                        block: site.0,
                        instruction: site.1,
                    },
                    target,
                    CodeMemory::new(path.state.memory(), self.context)
                        .with_stack_owners(&path.state)
                        .with_uses(path.trace.uses.as_ref())
                        .with_code_refusals(refusals),
                )
            }
        }
    }

    /// Enters a body using the caller's actual values and its enclosing
    /// continuation, by the call `by` describes.
    ///
    /// A tail caller's stack and loop proofs are already retired. Its values stay
    /// available for ABI binding until the callee replaces the frame;
    /// ordinary calls append a frame. A memory refusal withholds the
    /// execution's facts.
    fn enter(
        &mut self,
        mut path: Path<T>,
        site: (usize, usize),
        method: &T::MethodRef,
        source: SourceBody<'a, T>,
        inputs: &CallInputs<T>,
        by: EnteredBy,
    ) -> Option<Path<T>> {
        let EnteredBy {
            tail,
            computed,
            never_returns,
            varying_code,
        } = by;
        // A body's operations are its own: the call's makes nothing of the
        // launch for what the explorer writes entering it.
        path.state.memory_mut().begin_operation(Writing::default());
        let body = &*source;
        let caller = path.state.frame()?;
        let caller_body = caller.body();
        let caller_activation = caller.activation();
        let parent = caller.observation().and_then(|scope| scope.body);
        let inherited = if tail {
            caller
                .observation()
                .and_then(|scope| scope.body.or(scope.returns))
        } else {
            None
        };
        let caller_continuation = caller.return_binding();
        let caller_observation = caller.observation();
        let mut selected = self.call_selection.selects(
            path.is_root(),
            parent.is_some(),
            self.call_sites.contains(&site),
        );
        let caller_source = self.body(caller_body)?;
        let caller_method = self.methods.get(caller_body).cloned().flatten();
        // The launch decides the callee runs where it decides the caller
        // runs the call, within the caller's region; and where it names the
        // code the call enters, or wrote it, the callee's whole body is a
        // region of its own.
        let within_caller = caller.governed().is_some();
        let own = varying_code
            || caller_source
                .block(site.0)
                .and_then(|block| block.instruction(site.1))
                .and_then(|instruction| instruction.op().as_call())
                .is_some_and(|call| match &call.callee {
                    Callee::Indirect { fptr, .. } => caller.dependence(*fptr) != Dependence::Fixed,
                    _ => false,
                });
        let governed = (own || within_caller).then_some(Governed {
            end: None,
            decision: None,
            inherited: !own,
        });
        let site = CallSite {
            caller: &caller_source,
            caller_method: caller_method.as_ref(),
            block: site.0,
            instruction: site.1,
        };

        let binding = self.host.body_return_binding(site, method, body);
        let continuation = if tail {
            caller_continuation.meet(binding)
        } else {
            binding
        };
        let inherited_binding = if tail {
            caller_observation.map_or(ReturnBinding::Identity, |scope| {
                if scope.body.is_some() {
                    binding
                } else {
                    scope.returns_binding.meet(binding)
                }
            })
        } else {
            ReturnBinding::Identity
        };
        path.state.set_reservation_possible(true);
        let Some(activation) = path.state.fresh_activation() else {
            self.end(Completion::IdentityExhausted);
            return None;
        };
        let caller = path.state.frame()?;
        let shared_entry = match self.host.call_stack(site) {
            Some(stack) => stack
                .stack_pointer
                .map_or(Some(caller.entry_stack_address()), |pointer| {
                    caller.value(pointer).address()
                })
                .and_then(|pointer| {
                    pointer
                        .root()
                        .may_reference_stack()
                        .then(|| pointer.moved(stack.adjustment, self.context.machine().ptr_size))
                        .flatten()
                }),
            None => self
                .host
                .call_stack_from_entry(site)
                .and_then(|adjustment| {
                    caller
                        .entry_stack_address()
                        .moved(adjustment, self.context.machine().ptr_size)
                }),
        };
        let entry = shared_entry.unwrap_or_else(|| {
            Address::new(
                Root::StackFrame(activation),
                0,
                self.context.machine().ptr_size,
            )
        });
        // The callee runs on the stack pointer its caller actually passes, with
        // the low bits the path established for that root. Its convention's
        // entry alignment is not consulted: a compiler that sees every caller
        // of a local function may enter it below that alignment.
        let stack_congruence = path.state.root_congruence(entry.root());
        let entered = self.enter_control(
            &mut path,
            CallControlEntry {
                body,
                method,
                site,
                entry,
                activation,
                tail,
            },
        )?;
        let position = (site.block, site.instruction);
        let index = self.body_index(source.clone(), method);
        let key = CallKey {
            parent,
            caller: caller_body,
            site: position,
            body: index,
        };
        if selected
            && !self.call_indices.contains_key(&key)
            && self
                .call_selection
                .maximum()
                .is_some_and(|maximum| self.call_records.len() >= maximum)
        {
            self.calls_truncated = true;
            selected = false;
        }
        if let Some(observed) = self.observation(&path) {
            let use_site = UseSite {
                owner: parent,
                position,
            };
            let arguments = observed.call_pointers(position);
            if let Some(uses) = &mut path.trace.uses {
                uses.enter(
                    use_site,
                    path.state.depth().saturating_add(usize::from(!tail)),
                    &arguments,
                );
            }
        }
        let (implicit, input_index) = inputs.implicit();
        let bindings = ParameterBindings::of_call(CallBinding {
            arguments: inputs.ordinary(),
            implicit: Some((implicit, input_index)),
            stack: Some((
                path.state.memory_mut(),
                shared_entry,
                Access::new(self.context).with_write_guard(self.host.write_guard()),
            )),
        });
        let mut bindings = bindings
            .with_physical(inputs.physical())
            .with_uses(path.trace.uses.as_ref())
            .with_carried(inputs.ordinary_carried(), inputs.implicit_carried());
        let site = CallSite {
            caller: &caller_source,
            caller_method: caller_method.as_ref(),
            block: position.0,
            instruction: position.1,
        };
        self.host.parameters(site, method, body, &mut bindings);
        let exhaustion = bindings.exhaustion();
        let mut dependence = bindings.dependence().to_vec();
        let mut spans = bindings.spans().to_vec();
        let mut bound = bindings.finish();
        if let Some(exhaustion) = exhaustion {
            self.end(Completion::Exhausted(exhaustion));
            self.stop(&path);
            return None;
        }
        if let Some(reason) = path.state.memory().refusal() {
            self.end(Completion::Memory {
                block: site.block,
                reason,
            });
            self.stop(&path);
            return None;
        }
        let active = if selected {
            let next = self.call_records.len();
            let slot = *self.call_indices.entry(key).or_insert(next);
            if slot == next {
                self.call_records.push(CallRecord {
                    parent,
                    caller_body,
                    returns: inherited,
                    returns_binding: inherited_binding,
                    site: position,
                    body: index,
                    entries: None,
                    observed: Observations::default(),
                });
            }
            if let Some(record) = self.call_records.get_mut(slot) {
                record.returns_binding = record.returns_binding.meet(inherited_binding);
            }
            Some(slot)
        } else {
            None
        };
        let returns_since = match caller_observation {
            Some(scope) if tail && scope.body.is_some() => caller_activation,
            Some(scope) if tail => scope.returns_since,
            _ => 0,
        };
        let observation = (active.is_some() || inherited.is_some()).then_some(CallScope {
            body: active,
            returns: inherited,
            returns_binding: inherited_binding,
            returns_since,
        });
        let observed_inputs: Vec<_> = if selected {
            bound
                .iter()
                .filter_map(|(value, _)| body.variable(*value).map(|_| *value))
                .collect()
        } else {
            Vec::new()
        };
        // A body leaves its caller its result alone: what models left in
        // registers is not the callee's to read.
        path.state.clear_machine();
        // The callee finds the caller's registers as the call leaves them:
        // those the caller's code names as its call hands them on, the rest
        // as the caller found them.
        let mut registers = Registers::default();
        if let Some(caller) = path.state.frame() {
            let call = caller_source
                .block(position.0)
                .and_then(|block| block.instruction(position.1));
            let handover = self.handover(caller_body, &caller_source, position, || {
                let mut handover = call
                    .and_then(SsaInstruction::id)
                    .map(|at| caller_source.handover_state(at))
                    .unwrap_or_default();
                // What the call states as its inputs it hands on as they are.
                handover.extend(
                    call.and_then(|call| call.op().as_call())
                        .map_or(&[][..], |call| call.implicit_inputs.as_slice())
                        .iter()
                        .copied()
                        .map(StatedRegister::from),
                );
                handover
            });
            registers = handover.overlay(
                caller,
                self.layouts.get(caller.body()),
                self.context.machine(),
            );
        }
        // A link register nothing else states receives the address the
        // callee returns to.
        if let Some(entered) = &entered
            && let Some(Some(key)) = entered.link
            && registers.get(&key).is_none()
        {
            registers.insert(
                key,
                HeldRegister {
                    value: entered.expected.clone(),
                    layout: None,
                    dependence: Dependence::Fixed,
                    span: None,
                },
            );
        }
        if let Some(entered) = &entered
            && let Some(entry) = entered.entry
            && bound.iter().all(|(value, _)| *value != entry)
        {
            bound.push((entry, entered.expected.clone()));
        }
        // A register the callee reads that its call binds nothing to holds
        // what the caller left there, read at the view the callee reads it
        // through ([`register::entered`]): a callee that reads `ebx` of the
        // `rbx` its caller holds is entered with its low 32 bits, and one
        // that reads it through no view of it with nothing. Its stack
        // pointer is the one it is entered on.
        for input in body.register_entries() {
            if body.entry_stack_pointer() != Some(input.value)
                && bound.iter().all(|(value, _)| *value != input.value)
                && let Some(held) = registers.get(&input.key)
            {
                let reads = self
                    .layouts
                    .get(index)
                    .and_then(|layouts| layouts.get(input.value));
                let entered = match (held.layout, body.variable(input.value)) {
                    (Some(layout), Some(entry)) => register::entered(
                        &held.value,
                        Some(layout),
                        reads,
                        entry.var_type(),
                        0,
                        self.context.machine(),
                    )
                    .map(|value| {
                        (
                            value,
                            held.span.and_then(|span| {
                                span.viewed(
                                    layout.integer_conversion_type().map(IntegerType::bits),
                                    reads
                                        .and_then(TypeLayout::integer_conversion_type)
                                        .map(IntegerType::bits),
                                )
                            }),
                        )
                    }),
                    _ => Some((held.value.clone(), held.span)),
                };
                if let Some((value, span)) = entered {
                    if held.dependence != Dependence::Fixed {
                        dependence.push((input.value, held.dependence));
                    }
                    if let Some(span) = span {
                        spans.push((input.value, span));
                    }
                    bound.push((input.value, value));
                }
            }
        }
        // The callee's copy of a pointer argument is formed into its object;
        // its own stack pointer is a pointer into no object.
        let formed: Vec<(SsaVarId, Address)> = bound
            .iter()
            .filter(|(value, _)| {
                body.variable(*value)
                    .is_none_or(|variable| variable.role() != Some(VariableRole::EntryStackPointer))
            })
            .filter_map(|(value, held)| Some((*value, inputs.object_of(held)?)))
            .collect();
        let mut frame = Frame::enter_at(
            body,
            index,
            activation,
            entry,
            bound,
            self.context.machine().ptr_size,
        )
        .with_return_binding(continuation)
        .with_stack_congruence(stack_congruence)
        .with_stack_extent(self.host.stack_extent(body, Some(method)))
        .with_realigned_extent(self.host.realigned_stack_extent(body, Some(method)))
        .with_stack_input_aliases(inputs.may_reference_stack())
        .with_observation(observation)
        .with_never_returning(never_returns)
        .with_dependence(dependence, governed);
        frame.set_registers(registers);
        for (value, span) in spans {
            frame.set_span(value, Some(span));
        }
        frame.set_expected_return(entered.map(|entered| entered.expected));
        // The callee's code is checked as it is now, on entry.
        frame.set_code_generation(path.state.memory().instruction_sources().generation());
        for (value, object) in formed {
            frame.set_formed(value, Some(Origin::Object(object)));
        }
        if selected && let Some(record) = active.and_then(|slot| self.call_records.get_mut(slot)) {
            record.enter(&frame, observed_inputs);
        }
        if tail {
            path.state.tail_call(frame)?;
        } else {
            // Where paths may meet, the caller waits on the call knowing only
            // what is read of it after the call: no state of the callee's
            // paths is compared on anything else.
            if self.paths != 0 {
                self.forget_unread(&mut path, (position.0, position.1.saturating_add(1)));
            }
            path.state.call(frame);
        }
        self.record_code_transfer(
            &mut path,
            CodeTransfer {
                from_body: caller_body,
                block: position.0,
                instruction: position.1,
                to_body: index,
                kind: if tail {
                    CodeTransferKind::TailCall
                } else {
                    CodeTransferKind::Call
                },
            },
            computed,
        );
        Some(path)
    }

    /// Continues an unresolved indirect branch without adding or retiring a physical frame.
    fn continue_branch(
        &mut self,
        path: Path<T>,
        site: (usize, usize),
        target: SsaVarId,
    ) -> Option<Path<T>> {
        if self.check_cancelled() || !self.check_path(&path, site.0) {
            return None;
        }
        let caller = path.state.frame()?;
        let caller_index = caller.body();
        let caller_body = self.body(caller_index)?;
        let caller = path.state.frame()?;
        let at = BranchSite {
            body: &caller_body,
            method: self.methods.get(caller_index).and_then(Option::as_ref),
            block: site.0,
            instruction: site.1,
        };
        // Where the code goes is no fact of the program where the launch
        // decided it.
        let launched = caller.dependence(target) != Dependence::Fixed;
        let target = caller.value(target);
        let refusals = Cell::new(None);
        let memory = CodeMemory::new(path.state.memory(), self.context)
            .with_stack_owners(&path.state)
            .with_uses(path.trace.uses.as_ref())
            .with_code_refusals(&refusals);
        let request = self.host.branch_continuation(at, &target, memory);
        if self.check_cancelled() {
            return None;
        }
        if let Some(piece) = Self::fetch_undecided(&refusals, request.as_ref().err()) {
            self.split(path, site, piece);
            return None;
        }
        if Self::fetch_faults(&refusals, request.as_ref().err()) {
            self.fault_fetch(path, site);
            return None;
        }
        let named = self.transfer_target(&target).filter(|_| !launched);
        // A branch to code the run cannot know hands control on only where
        // nothing returns past it.
        let ends = !path.state.returns_to_caller();
        if ends
            && (refusals.get() == Some(CodeRefusal::Fetch(MemoryRefusal::UnknownCode))
                || matches!(request, Err(MemoryRefusal::UnknownCode)))
        {
            self.hand_off(&path, site, named, HandOffReason::UnknownCode);
            return None;
        }
        if self.check_code_refusal(&refusals, site.0) {
            self.stop(&path);
            return None;
        }
        let plan = match request {
            Ok(Some(plan)) => plan,
            // A branch to no code the execution could know hands control on.
            Ok(None) if ends && named.is_none() => {
                self.hand_off(&path, site, None, HandOffReason::UnknownTarget);
                return None;
            }
            Ok(None) => {
                self.end(Completion::Stuck { block: site.0 });
                self.stop(&path);
                return None;
            }
            Err(reason) => {
                self.end(Completion::Memory {
                    block: site.0,
                    reason,
                });
                self.stop(&path);
                return None;
            }
        };
        // The branch hands on the registers it states, read by the branch.
        let handed = caller_body
            .block(site.0)
            .and_then(|block| block.instruction(site.1))
            .map(|instruction| match instruction.op() {
                SsaOp::IndirectBranch { state, .. } => {
                    state.iter().copied().map(StatedRegister::from).collect()
                }
                _ => Vec::new(),
            })
            .unwrap_or_default();
        self.continue_source(
            path,
            site,
            plan,
            (CodeTransferKind::Branch, launched),
            handed,
        )
    }

    /// Checks after `site`, the instruction whose write changed code an
    /// activation had entered, or the call during which a callee did,
    /// whether the code the running activation executes before its block
    /// transfers changed: where it did, the activation finishes `site`'s
    /// source instruction and goes on in a lift of what the code holds now
    /// ([`Self::resume`]); otherwise it goes on in the lift it runs, and the
    /// write is met where control enters code it changed
    /// ([`Self::entered_change`]).
    fn code_changed(&mut self, mut path: Path<T>, site: (usize, usize)) -> Option<Path<T>> {
        let frame = path.state.frame()?;
        if frame.resuming().is_some() {
            return Some(path);
        }
        let index = frame.body();
        let since = frame.code_generation();
        let body = self.body(index)?;
        let method = self.methods.get(index).and_then(Option::as_ref);
        let at = BranchSite {
            body: &body,
            method,
            block: site.0,
            instruction: site.1,
        };
        if self
            .host
            .code_changed(at, path.state.memory().instruction_sources(), since)
        {
            path.state
                .frame_mut()?
                .set_resuming(Some(Resumption::After(site.0, site.1)));
        }
        Some(path)
    }

    /// Checks, as control enters `to` from `from` in the running activation,
    /// whether a write since its lift changed the code it runs on the way:
    /// where one did, the activation goes on in a lift of what the code holds
    /// now, from the host block the host names, once it has run the pure
    /// instructions `to` begins with ([`Resumption::Entry`]). Returns `false`
    /// where the trial ended.
    fn entered_change(&mut self, path: &mut Path<T>, from: usize, edge: bool, to: usize) -> bool {
        let Some(frame) = path.state.frame() else {
            return true;
        };
        let since = frame.code_generation();
        if since == path.state.memory().instruction_sources().generation() {
            return true;
        }
        let index = frame.body();
        let Some(body) = self.body(index) else {
            return true;
        };
        let site = EntrySite {
            body: &body,
            method: self.methods.get(index).and_then(Option::as_ref),
            from,
            edge,
            to,
        };
        let host = match self.host.entered_code_change(
            site,
            path.state.memory().instruction_sources(),
            since,
        ) {
            EnteredCode::Unchanged => return true,
            EnteredCode::Changed(Some(host)) => host,
            EnteredCode::Changed(None) => {
                self.end(Completion::UnstableCode);
                return false;
            }
        };
        if let Some(frame) = path.state.frame_mut() {
            frame.set_resuming(Some(Resumption::Entry {
                from,
                edge,
                block: to,
                host,
            }));
        }
        true
    }

    /// Goes on in a lift of the code as it is now, after the source
    /// instruction whose write changed the running activation's code
    /// ([`CodeRelifter::resume_continuation`](crate::analysis::execution::CodeRelifter::resume_continuation)).
    fn resume(&mut self, path: Path<T>) -> Option<Path<T>> {
        let frame = path.state.frame()?;
        let (block, instruction) = match frame.resuming()? {
            Resumption::After(block, instruction) => (block, instruction),
            Resumption::Entry {
                from,
                edge,
                block,
                host,
            } => return self.resume_at_entry(path, (from, edge), block, host),
        };
        let site = (block, instruction);
        let index = frame.body();
        let body = self.body(index)?;
        let method = self.methods.get(index).and_then(Option::as_ref);
        let at = BranchSite {
            body: &body,
            method,
            block: site.0,
            instruction: site.1,
        };
        let refusals = Cell::new(None);
        let memory = CodeMemory::new(path.state.memory(), self.context)
            .with_stack_owners(&path.state)
            .with_uses(path.trace.uses.as_ref())
            .with_code_refusals(&refusals);
        let request = self.host.resume_continuation(at, memory);
        if self.check_cancelled() {
            return None;
        }
        if let Some(piece) = Self::fetch_undecided(&refusals, request.as_ref().err()) {
            self.split(path, site, piece);
            return None;
        }
        if Self::fetch_faults(&refusals, request.as_ref().err()) {
            self.fault_fetch(path, site);
            return None;
        }
        if self.check_code_refusal(&refusals, site.0) {
            self.stop(&path);
            return None;
        }
        let plan = match request {
            Ok(Some(plan)) => plan,
            Ok(None) => {
                self.end(Completion::UnstableCode);
                return None;
            }
            Err(reason) => {
                self.end(Completion::Memory {
                    block: site.0,
                    reason,
                });
                self.stop(&path);
                return None;
            }
        };
        // The registers as the source instruction that wrote leaves them.
        let handed = body
            .block(site.0)
            .and_then(|block| block.instruction(site.1))
            .and_then(SsaInstruction::id)
            .map(|at| body.resume_state(at))
            .unwrap_or_default();
        self.continue_source(
            path,
            site,
            plan,
            (CodeTransferKind::Rewritten, false),
            handed,
        )
    }

    /// Goes on in a lift of the code as it is now, from where a run of the
    /// host block `host` begins, control having entered `block` from `from`
    /// on its way there ([`CodeRelifter::entry_continuation`](crate::analysis::execution::CodeRelifter::entry_continuation)), with the
    /// registers the body states there.
    fn resume_at_entry(
        &mut self,
        path: Path<T>,
        (from, edge): (usize, bool),
        block: usize,
        host: u64,
    ) -> Option<Path<T>> {
        let frame = path.state.frame()?;
        let index = frame.body();
        let next = frame.position().next;
        let body = self.body(index)?;
        let site = EntrySite {
            body: &body,
            method: self.methods.get(index).and_then(Option::as_ref),
            from,
            edge,
            to: block,
        };
        let refusals = Cell::new(None);
        let memory = CodeMemory::new(path.state.memory(), self.context)
            .with_stack_owners(&path.state)
            .with_uses(path.trace.uses.as_ref())
            .with_code_refusals(&refusals);
        let request = self.host.entry_continuation(site, host, memory);
        if self.check_cancelled() {
            return None;
        }
        if let Some(piece) = Self::fetch_undecided(&refusals, request.as_ref().err()) {
            self.split(path, (block, next), piece);
            return None;
        }
        if Self::fetch_faults(&refusals, request.as_ref().err()) {
            self.fault_fetch(path, (block, next));
            return None;
        }
        if self.check_code_refusal(&refusals, block) {
            self.stop(&path);
            return None;
        }
        let plan = match request {
            Ok(Some(plan)) => plan,
            Ok(None) => {
                self.end(Completion::UnstableCode);
                return None;
            }
            Err(reason) => {
                self.end(Completion::Memory { block, reason });
                self.stop(&path);
                return None;
            }
        };
        let handed = body.host_entry_state(host);
        self.continue_source(
            path,
            (block, next),
            plan,
            (CodeTransferKind::Rewritten, false),
            handed,
        )
    }

    /// What the transfer at `at` in the body `body`, `source` being its code,
    /// hands on of the registers that code names ([`Handover`]), made once
    /// for the point: `state` gives what the transfer states, asked the
    /// first time only.
    fn handover(
        &mut self,
        body: usize,
        source: &SsaFunction<T>,
        at: (usize, usize),
        state: impl FnOnce() -> Vec<StatedRegister>,
    ) -> Arc<Handover> {
        Arc::clone(
            self.handovers
                .entry((body, at.0, at.1))
                .or_insert_with(|| Arc::new(Handover::of(source.named_registers(), &state()))),
        )
    }

    /// Transfers the current physical activation into a validated source
    /// namespace, the registers the code there finds being `handed` (the
    /// transfer's statement of the registers it names) over what the
    /// activation held.
    fn continue_source(
        &mut self,
        mut path: Path<T>,
        site: (usize, usize),
        plan: BranchContinuation<T>,
        (kind, governs): (CodeTransferKind, bool),
        handed: Vec<StatedRegister>,
    ) -> Option<Path<T>> {
        let caller_index = path.state.frame()?.body();
        let caller_body = self.body(caller_index)?;
        let refusals = Cell::new(None);
        // What the lift reads from here on is the code the activation goes
        // on in.
        path.state.memory().begin_fetch();
        let memory = CodeMemory::new(path.state.memory(), self.context)
            .with_stack_owners(&path.state)
            .with_uses(path.trace.uses.as_ref())
            .with_code_refusals(&refusals);
        if !self.check_limit(
            Budget::ExecutionBufferBytes,
            plan.bindings
                .len()
                .saturating_mul(mem::size_of::<ContinuationBinding>()),
        ) || self.check_cancelled()
        {
            self.stop(&path);
            return None;
        }
        let snapshot = self.host.body_snapshot(&plan.method, memory);
        let governs = governs || path.state.memory().operation_read() != Dependence::Fixed;
        if let Some(piece) = Self::fetch_undecided(&refusals, snapshot.as_ref().err()) {
            self.split(path, site, piece);
            return None;
        }
        if self.check_cancelled() || self.check_code_refusal(&refusals, site.0) {
            self.stop(&path);
            return None;
        }
        let source = match snapshot {
            Ok(Some(body)) => SourceBody::Owned(body),
            Ok(None) => match self.host.body(&plan.method) {
                Some(body) => SourceBody::Borrowed(body),
                None => {
                    self.end(Completion::Stuck { block: site.0 });
                    self.stop(&path);
                    return None;
                }
            },
            Err(reason) => {
                self.end(Completion::Memory {
                    block: site.0,
                    reason,
                });
                self.stop(&path);
                return None;
            }
        };
        if !self.machine_matches(&source, Some(&plan.method)) {
            self.end(Completion::IncompatibleMachine);
            return None;
        }
        let index = self.body_index(source.clone(), &plan.method);
        let caller = path.state.frame()?;
        let stack = match plan.stack {
            Some(stack) => stack
                .stack_pointer
                .map_or(Some(caller.entry_stack_address()), |pointer| {
                    caller.value(pointer).address()
                })
                .and_then(|address| {
                    address.moved(stack.adjustment, self.context.machine().ptr_size)
                }),
            None => Some(caller.entry_stack_address()),
        };
        let Some(stack) = stack.filter(|stack| {
            stack.root() == caller.stack_root()
                && stack.pointer_size() == self.context.machine().ptr_size
        }) else {
            self.end(Completion::Memory {
                block: site.0,
                reason: MemoryRefusal::AddressRange,
            });
            self.stop(&path);
            return None;
        };
        let mut destinations = BTreeSet::new();
        let mut bound = Vec::with_capacity(plan.bindings.len());
        // The values the code there enters with that depend on the launch,
        // with how, and those with a span, with the span.
        let mut dependence = Vec::new();
        let mut spans = Vec::new();
        for binding in &plan.bindings {
            let held = caller_body.variable(binding.from).is_some_and(|from| {
                from.is_entry_definition() || caller.held_value(binding.from).is_some()
            });
            // A resume point's value the activation has not defined (a pass
            // moved its definition past the point) leaves that register
            // unknown; a branch's state is read by the branch, so defined.
            if !held && kind == CodeTransferKind::Rewritten {
                continue;
            }
            let valid = held
                && source
                    .variable(binding.into)
                    .is_some_and(|into| into.is_entry_definition())
                && destinations.insert(binding.into);
            let from = self
                .layouts
                .get(caller_index)
                .and_then(|layout| layout.get(binding.from));
            let into = self
                .layouts
                .get(index)
                .and_then(|layout| layout.get(binding.into));
            if !valid {
                self.end(Completion::UnstableCode);
                return None;
            }
            // A value narrower than the register it stands for fills it as
            // the state says it does; one no integer of that width holds
            // leaves the register unknown.
            let (carried, from, span) = match binding.widened {
                None => (caller.value(binding.from), from, caller.span(binding.from)),
                Some(widening) => match register::widen(
                    &caller.value(binding.from),
                    from,
                    widening,
                    self.context.machine(),
                ) {
                    Some((value, layout)) => (
                        value,
                        Some(layout),
                        caller
                            .span(binding.from)
                            .and_then(|span| span.widened(widening)),
                    ),
                    None => continue,
                },
            };
            // Read through a view of its low bits, the value spans what the
            // span holds at the view's width; through one past them, nothing.
            let span = match (source.variable(binding.into), binding.bit_offset) {
                (Some(_), 0) => span.and_then(|span| {
                    span.viewed(
                        from.and_then(TypeLayout::integer_conversion_type)
                            .map(IntegerType::bits),
                        into.and_then(TypeLayout::integer_conversion_type)
                            .map(IntegerType::bits),
                    )
                }),
                (Some(_), _) => None,
                (None, _) => span,
            };
            // A register's value the entry reads through another view of the
            // register, or through a view past its low bits, is that view's
            // bits of it; a representation no view of the register reads is
            // no unchanged value the code there enters with.
            let value = match source.variable(binding.into) {
                Some(entry) => {
                    match register::entered(
                        &carried,
                        from,
                        into,
                        entry.var_type(),
                        binding.bit_offset,
                        self.context.machine(),
                    ) {
                        Some(value) => value,
                        None => {
                            self.end(Completion::UnstableCode);
                            return None;
                        }
                    }
                }
                None => carried,
            };
            if source.entry_stack_pointer() == Some(binding.into) && value.address() != Some(stack)
            {
                self.end(Completion::UnstableCode);
                return None;
            }
            let held = caller.dependence(binding.from);
            if held != Dependence::Fixed {
                dependence.push((binding.into, held));
            }
            if let Some(span) = span {
                spans.push((binding.into, span));
            }
            bound.push((binding.into, value));
        }
        // The code there finds the registers as the code before left them:
        // those it names as the transfer states them, the rest as the
        // activation held them.
        let registers = Handover::of(caller_body.named_registers(), &handed).overlay(
            caller,
            self.layouts.get(caller.body()),
            self.context.machine(),
        );
        for input in source.register_entries() {
            if source.entry_stack_pointer() != Some(input.value)
                && bound.iter().all(|(value, _)| *value != input.value)
                && let Some(held) = registers.get(&input.key)
            {
                if held.dependence != Dependence::Fixed {
                    dependence.push((input.value, held.dependence));
                }
                if let Some(span) = held.span {
                    spans.push((input.value, span));
                }
                bound.push((input.value, held.value.clone()));
            }
        }
        // The frame takes what the code before held in SSA alone.
        let pointer = self.context.machine().ptr_size;
        let entry = Address::new(caller.stack_root(), caller.release_entry_stack(), pointer);
        let writes: Vec<(Address, Value<T>, TypeLayout, Dependence)> = plan
            .frame
            .iter()
            .filter_map(|write| {
                let held = caller.held_value(write.from)?;
                let layout = self.layouts.get(caller_index)?.get(write.from)?;
                let (value, layout) = match write.widened {
                    None => (held.clone(), layout),
                    Some(widening) => {
                        register::widen(held, Some(layout), widening, self.context.machine())?
                    }
                };
                let held = caller.dependence(write.from);
                Some((entry.moved(write.offset, pointer)?, value, layout, held))
            })
            .collect();
        for (address, value, layout, held) in writes {
            // The slot holds what the value stored holds of the launch.
            path.state
                .memory_mut()
                .begin_operation(Writing::storing(held));
            let stored = Access::new(self.context)
                .with_write_guard(self.host.write_guard())
                .store_layout(
                    path.state.memory_mut(),
                    &Value::Addr(address),
                    &value,
                    layout,
                    None,
                );
            path.state.memory_mut().begin_operation(Writing::default());
            if let Err(exhaustion) = stored {
                self.end(Completion::Exhausted(exhaustion));
                self.stop(&path);
                return None;
            }
        }
        path.state.clear_machine();
        if !self.check_path(&path, site.0) || self.check_cancelled() {
            return None;
        }
        self.retire_loops(&mut path)?;
        if !self.retire_source(&mut path)
            || !self.host.admit_code_source(
                &source,
                Some(&plan.method),
                path.state.memory_mut().instruction_sources_mut(),
            )
        {
            self.end(Completion::UnstableCode);
            return None;
        }
        if path
            .state
            .continue_source(&source, index, stack, bound)
            .is_none()
        {
            self.end(Completion::IdentityExhausted);
            return None;
        }
        let frame = path.state.frame_mut()?;
        frame.set_registers(registers);
        for (value, held) in dependence {
            frame.set_dependence(value, held);
        }
        for (value, span) in spans {
            frame.set_span(value, Some(span));
        }
        // Code the launch names or wrote runs in this launch alone: all of
        // it is the region of the launch's decision.
        if governs {
            frame.govern_body();
        }
        self.record_code_transfer(
            &mut path,
            CodeTransfer {
                from_body: caller_index,
                block: site.0,
                instruction: site.1,
                to_body: index,
                kind,
            },
            matches!(kind, CodeTransferKind::Branch | CodeTransferKind::Rewritten),
        );
        // The lift entered is of the code as it is now.
        let generation = path.state.memory().instruction_sources().generation();
        path.state.frame_mut()?.set_code_generation(generation);
        // A path that continues into a body comes back round there, as one
        // does at an edge back to an earlier block: holding a state it held
        // before, up to the run the continuation takes, it does again what
        // it did since, and ends.
        if path.recurrence.returns(&path.state) {
            self.abandon(path);
            return None;
        }
        Some(path)
    }

    /// The number of `body` in the table of bodies, adding it when new.
    fn body_index(&mut self, body: SourceBody<'a, T>, method: &T::MethodRef) -> usize {
        let key = ptr::from_ref(&*body);
        for &index in self.body_indices.get(&key).map_or(&[][..], Vec::as_slice) {
            if self
                .methods
                .get(index)
                .and_then(Option::as_ref)
                .is_some_and(|known| known == method)
            {
                return index;
            }
        }
        self.register(body, Some(method.clone()))
    }

    /// Adds `body`, entered as `method`, to the table of bodies with what
    /// every body keeps beside it there, and returns its number.
    fn register(&mut self, body: SourceBody<'a, T>, method: Option<T::MethodRef>) -> usize {
        let index = self.bodies.len();
        self.body_indices
            .entry(ptr::from_ref(&*body))
            .or_default()
            .push(index);
        self.shapes.push(Shape::of(&body));
        self.layouts.push(TypeLayouts::of_body(
            body.clone(),
            self.context.machine().ptr_size,
        ));
        self.conditions.push(Conditions::default());
        self.reads.push(Reads::default());
        self.methods.push(method);
        self.bodies.push(body);
        index
    }

    /// Explores every model alternative before resuming the caller.
    fn modelled(
        &mut self,
        path: Path<T>,
        site: (usize, usize),
        dest: Option<SsaVarId>,
        model: &dyn CallModel<T>,
        inputs: CallInputs<T>,
        boundary: ModelBoundary,
    ) -> Option<Path<T>> {
        let mut path = path;
        // Where paths that met hold different permissions somewhere, a
        // model's access the ways in force fare differently under splits the
        // path as it stands at the call, to make the call again.
        let before = path
            .state
            .memory()
            .instruction_sources()
            .undecided_permissions()
            .then(|| path.clone());
        let undecided = |path: &Path<T>| match path.state.memory().refusal() {
            Some(MemoryRefusal::UndecidedProtection { address, len }) => Some((address, len)),
            _ => None,
        };
        if !self.check_limit(
            Budget::ExecutionBufferBytes,
            mem::size_of_val(boundary.machine.outputs.as_slice()),
        ) {
            self.stop(&path);
            return None;
        }
        // A model leaves its call's outputs alone: nothing earlier is its to
        // keep, a register it preserves being no output of the call.
        path.state.clear_machine();
        if !model.tracks_all_memory_accesses() {
            if let Some(uses) = &path.trace.uses {
                uses.unresolved();
            }
            let owner = path
                .state
                .frame()
                .and_then(|frame| frame.observation())
                .and_then(|scope| scope.body);
            self.uses.borrow_mut().unresolved(UseSite {
                owner,
                position: site,
            });
        }
        let owner = path
            .state
            .frame()
            .and_then(|frame| frame.observation())
            .and_then(|scope| scope.body);
        if let Some(observed) = self.observation(&path) {
            let pointers = observed.call_pointers(site);
            if let Some(uses) = &mut path.trace.uses {
                uses.enter(
                    UseSite {
                        owner,
                        position: site,
                    },
                    path.state.depth().saturating_add(1),
                    &pointers,
                );
            }
        }
        let each = model.alternatives();
        if each == 0 {
            self.end(Completion::Stuck { block: site.0 });
            self.stop(&path);
            return None;
        }
        // Each way the flags the model tests may read, each of the model's
        // alternatives.
        let ways = Self::flag_ways(model, &inputs, self.context.machine().ptr_size);
        let alternatives = each.saturating_mul(ways.len());
        if !self.begin_paths(alternatives.saturating_sub(1)) {
            self.stop(&path);
            return None;
        }
        let way = |alternative: usize| {
            alternative
                .checked_div(each)
                .and_then(|index| ways.get(index))
                .map_or(&[][..], Vec::as_slice)
        };
        if alternatives == 1 {
            let mut path = path;
            let modelled = self.model(&mut path, model, (0, way(0)), &inputs);
            if let (Some(piece), Some(before)) = (undecided(&path), before) {
                self.split(before, site, piece);
                return None;
            }
            self.record_model_read(&path, site, modelled.read);
            return self.after_model(path, site, dest, modelled, &boundary);
        }
        // Every alternative runs its model before any takes effect: one
        // whose access the ways in force fare differently under makes the
        // call again on each way, every alternative with it.
        let mut made = Vec::with_capacity(alternatives);
        for alternative in 0..alternatives {
            let mut fork = path.clone();
            self.alternative_snapshots = self.alternative_snapshots.saturating_add(1);
            let body = fork.state.frame().map(Frame::body).unwrap_or_default();
            fork.trace.fork_call(body, site, alternative);
            // The way the flags read on this side is what the side knows of
            // them from here on; a way no input reads is no path.
            if !self.decide_flags(&mut fork, site, &inputs, way(alternative)) {
                self.infeasible_paths = self.infeasible_paths.saturating_add(1);
                continue;
            }

            let modelled = self.model(
                &mut fork,
                model,
                (alternative.checked_rem(each).unwrap_or(0), way(alternative)),
                &inputs,
            );
            if let (Some(piece), Some(before)) = (undecided(&fork), &before) {
                // The alternatives counted above are made again on each way.
                self.paths = self.paths.saturating_sub(alternatives.saturating_sub(1));
                self.split(before.clone(), site, piece);
                return None;
            }
            made.push((fork, modelled));
        }
        for (fork, modelled) in made {
            self.record_model_read(&fork, site, modelled.read);
            if let Some(fork) = self.after_model(fork, site, dest, modelled, &boundary) {
                self.push(fork);
            }
            if self.ended.is_some() {
                break;
            }
        }
        None
    }

    /// Applies a model's control outcome without inventing a normal return.
    fn after_model(
        &mut self,
        mut path: Path<T>,
        site: (usize, usize),
        dest: Option<SsaVarId>,
        Modelled {
            returned,
            span,
            control,
            read: _,
            failed,
        }: Modelled<T>,
        boundary: &ModelBoundary,
    ) -> Option<Path<T>> {
        if !self.check_path(&path, site.0) {
            return None;
        }
        if let Some(reason) = path.state.memory().refusal() {
            self.end(Completion::Memory {
                block: site.0,
                reason,
            });
            self.stop(&path);
            return None;
        }
        if !self.check_limit(Budget::ExecutionBufferBytes, returned.owned_bytes()) {
            self.stop(&path);
            return None;
        }
        if control == ModelControl::Return && boundary.never_returns {
            // A call stated never to return resumes nothing, whatever the
            // model's normal outcome: there is no return to validate.
            self.abandon(path);
            return None;
        }
        if let Some(uses) = &mut path.trace.uses {
            uses.returned(path.state.depth().saturating_add(1));
        }
        match control {
            ModelControl::Return => {
                let mut keys = BTreeSet::new();
                for output in &boundary.machine.outputs {
                    if !keys.insert(output.key) {
                        self.end(Completion::Memory {
                            block: site.0,
                            reason: MemoryRefusal::MachineState,
                        });
                        self.stop(&path);
                        return None;
                    }
                    if !path.state.has_machine(output.key)
                        && !self.check_limit(
                            Budget::ExecutionBufferBytes,
                            path.state.machine_storage_bytes(1),
                        )
                    {
                        self.stop(&path);
                        return None;
                    }
                    let pointer = self.context.machine().ptr_size;
                    let dependence = path.state.memory().opaque_result();
                    path.state.publish_machine(
                        output.key,
                        output.value(returned.clone(), failed, pointer),
                        output.layout,
                        pointer,
                        Carried {
                            dependence,
                            span: output.placement.span(span),
                        },
                    );
                }
                let returned = self.bind_returned(boundary.binding, Some(returned));
                let carried = Carried {
                    dependence: path.state.memory().opaque_result(),
                    span: boundary.binding.span(span),
                };
                self.resumed(path, site, dest, returned, carried)
            }
            ModelControl::NoReturn => {
                self.abandon(path);
                None
            }
            ModelControl::Trap => {
                self.traps = self.traps.saturating_add(1);
                self.raise(path, site);
                None
            }
            // A model that cannot state what this call does (an argument
            // it needs that the run does not know, a case each library
            // decides for itself) leaves it a call the run does not follow:
            // the host admits it or not as any other, and it may write
            // anything and end any block.
            ModelControl::Unsupported => {
                self.admit_unevaluated_call(&path, site)?;
                let returned = self.unanswered_at(&mut path, site);
                let dependence = path.state.memory().opaque_result();
                self.resumed(path, site, dest, Some(returned), dependence.into())
            }
            ModelControl::HandOff => {
                self.hand_off(&path, site, None, HandOffReason::UnplacedMapping);
                None
            }
            ModelControl::Exhausted(exhaustion) => {
                self.end(Completion::Exhausted(exhaustion));
                self.stop(&path);
                None
            }
        }
    }

    /// Runs `model` on `inputs`. A model whose effect is not only memory
    /// spoils the loops the path is in: removing them would remove the call.
    /// The steps its memory operations cost are charged to the run, and a run
    /// they exhaust ends there.
    /// The ways the arguments a model reads only through tests of their bits
    /// ([`CallModel::flag_tests`]) may read where the run does not know a
    /// test's outcome: for each way, each such argument as a constant whose
    /// bits give every test one outcome its known bits leave possible, a
    /// group with a set bit set, one with every bit known clear clear, and
    /// one with neither its lowest unknown bit set or clear; every bit no
    /// test reads clear. One way, replacing nothing, where every outcome is
    /// known or every such argument is a constant. An argument holding an
    /// address is no flags the model reads, and is left as it is.
    fn flag_ways(
        model: &dyn CallModel<T>,
        inputs: &CallInputs<T>,
        ptr_size: PointerSize,
    ) -> Vec<Vec<FlagWay<T>>> {
        // Each way: the argument, the bits the model reads, and the bits of
        // the value passed that the way decides set and clear.
        let mut ways: Vec<Vec<(usize, u64, u128, u128)>> = vec![Vec::new()];
        for tests in model.flag_tests() {
            let Some(value) = inputs.ordinary().get(tests.argument) else {
                continue;
            };
            let (ones, known) = match value {
                Value::Const(_) => continue,
                Value::Integer(_) => match value.integer_bits() {
                    Some(bits) => (bits.ones(), bits.ones() | bits.zeros()),
                    None => (0, 0),
                },
                Value::Unknown | Value::StackDerived => (0, 0),
                _ => continue,
            };
            // The outcomes of each test: the bits that give it, and the bits
            // of the value it decides set and clear. A group left clear is
            // clear whole; one set decides a bit only where it has one bit
            // unknown, which is then the bit set.
            let lowest = |bits: u128| u64::try_from(bits & bits.wrapping_neg()).unwrap_or(0);
            let mut outcomes: Vec<Vec<(u64, u128, u128)>> = Vec::new();
            for group in tests.groups {
                let group = u128::from(group);
                let set = group & ones;
                let unknown = group & !known;
                outcomes.push(if set != 0 {
                    vec![(lowest(set), 0, 0)]
                } else if unknown == 0 {
                    vec![(0, 0, 0)]
                } else {
                    let forced = if unknown.count_ones() == 1 {
                        unknown
                    } else {
                        0
                    };
                    vec![(0, 0, unknown), (lowest(unknown), forced, 0)]
                });
            }
            let mut next = Vec::new();
            for way in &ways {
                let mut reads = vec![(0_u64, 0_u128, 0_u128)];
                for outcome in &outcomes {
                    reads = reads
                        .iter()
                        .flat_map(|&(bits, set, clear)| {
                            outcome.iter().map(move |&(bit, ones, zeros)| {
                                (bits | bit, set | ones, clear | zeros)
                            })
                        })
                        .collect();
                }
                next.extend(reads.into_iter().map(|(bits, set, clear)| {
                    let mut way = way.clone();
                    way.push((tests.argument, bits, set, clear));
                    way
                }));
            }
            ways = next;
        }
        ways.into_iter()
            .map(|way| {
                way.into_iter()
                    .map(|(argument, bits, ones, zeros)| FlagWay {
                        argument,
                        value: Value::Const(ConstValue::native(ptr_size, bits.cast_signed())),
                        ones,
                        zeros,
                    })
                    .collect()
            })
            .collect()
    }

    /// Refines `path` by what `way` decides of the flags the call at `site`
    /// passes ([`Self::flag_ways`]): each operand an argument of the way
    /// views holds the bits it decides set and clear, so a later test of
    /// that value, or of one it undoes to, reads them decided. `false` when
    /// what the path holds of one has them otherwise.
    fn decide_flags(
        &self,
        path: &mut Path<T>,
        site: (usize, usize),
        inputs: &CallInputs<T>,
        way: &[FlagWay<T>],
    ) -> bool {
        if way.iter().all(|flags| flags.ones == 0 && flags.zeros == 0) {
            return true;
        }
        let Some(body) = path.state.frame().map(Frame::body) else {
            return true;
        };
        let Some(ssa) = self.body(body) else {
            return true;
        };
        let Some(args) = ssa
            .block(site.0)
            .and_then(|block| block.instruction(site.1))
            .and_then(|instruction| instruction.op().as_call())
            .map(|call| call.args.clone())
        else {
            return true;
        };
        let (Some(definitions), Some(layouts)) = (
            self.conditions
                .get(body)
                .map(|conditions| conditions.definitions(&ssa)),
            self.layouts.get(body),
        ) else {
            return true;
        };
        let taken = Taken::new(&ssa, definitions, layouts, self.context.machine());
        way.iter().all(|flags| {
            inputs
                .operand(flags.argument)
                .and_then(|operand| args.get(operand))
                .is_none_or(|value| taken.fix(*value, flags.ones, flags.zeros, &mut path.state))
        })
    }

    fn model(
        &mut self,
        path: &mut Path<T>,
        model: &dyn CallModel<T>,
        (alternative, flags): (usize, &[FlagWay<T>]),
        inputs: &CallInputs<T>,
    ) -> Modelled<T> {
        if self.check_cancelled() {
            return Modelled {
                returned: Value::Unknown,
                span: None,
                control: ModelControl::Unsupported,
                read: false,
                failed: None,
            };
        }
        if !model.only_memory() {
            path.trace.taint();
        }
        path.state.set_reservation_possible(true);
        // A finding the model makes carries the decisions of this alternative.
        let decisions = path.trace.decisions().clone();
        path.state.memory_mut().set_decisions(decisions);
        let mut call = inputs
            .model_call(
                &mut path.state,
                &mut path.trace,
                Access::new(self.context).with_write_guard(self.host.write_guard()),
                &flags
                    .iter()
                    .map(|flags| (flags.argument, flags.value.clone()))
                    .collect::<Vec<_>>(),
            )
            .with_host(self.host);
        model.call_alternative(alternative, &mut call);
        let read_unwritten = call.read_unwritten();
        let work = call.work();
        let control = call.control();
        let failed = call.failed();
        let span = call.returned_span();
        let returned = call.take_returned();
        path.state.memory_mut().settle_operation();
        // The objects the model's last access went through describe no
        // access after it.
        path.state.memory_mut().set_through(Through::default());
        self.steps = self.steps.saturating_add(work);
        if let Some(exhaustion) = self
            .context
            .budget()
            .check(Budget::ExecutionSteps, self.steps)
        {
            return Modelled {
                returned: Value::Unknown,
                span: None,
                control: ModelControl::Exhausted(exhaustion),
                read: read_unwritten,
                failed,
            };
        }
        Modelled {
            returned: returned.unwrap_or(Value::Unknown),
            span,
            control,
            read: read_unwritten,
            failed,
        }
    }

    /// Records the use a model at `site` made of never-written bits it read
    /// through a pointer it was handed, where `read` says it did.
    fn record_model_read(&self, path: &Path<T>, site: (usize, usize), read: bool) {
        let kind = FindingKind::Unwritten(UnwrittenUseKind::Argument);
        if read
            && let Some(body) = path.state.frame().map(Frame::body)
            && !self.findings.has(body, site.0, site.1, kind)
        {
            self.findings.record(Finding {
                body,
                block: site.0,
                instruction: site.1,
                kind,
                access: None,
                object: None,
                witness: path.trace.decisions().witness(),
            });
        }
    }

    /// Resumes an ordinary call or completes a tail model's inherited return.
    ///
    /// A tail return never defines the retired caller's result or executes its
    /// remaining instructions. Body tail calls already replaced that frame.
    fn resumed(
        &mut self,
        mut path: Path<T>,
        site: (usize, usize),
        dest: Option<SsaVarId>,
        returned: Option<Value<T>>,
        carried: Carried,
    ) -> Option<Path<T>> {
        let tail = path
            .state
            .frame()
            .and_then(|frame| self.body(frame.body()))
            .is_some_and(|body| {
                body.block(site.0)
                    .and_then(|block| block.instruction(site.1))
                    .and_then(|instruction| instruction.op().as_call())
                    .is_some_and(|call| call.tail)
            });
        if tail {
            self.finish(path, (returned, carried), false, None);
            return None;
        }
        self.resume_after(
            &mut path,
            site,
            dest,
            (returned.unwrap_or(Value::Unknown), carried),
        );
        if !self.check_path(&path, site.0) {
            return None;
        }
        // A callee may have written the code its caller goes on with.
        if path.state.frame().is_some_and(|frame| {
            frame.code_generation() != path.state.memory().instruction_sources().generation()
        }) {
            path = self.code_changed(path, site)?;
        }

        if let Some(dest) = dest {
            self.observe(&path, [dest]);
        }
        Some(path)
    }

    /// Applies an unanswered call's complete purity promise or conservative effects.
    ///
    /// A pure call preserves memory and allocation lifetimes. Its unknown result
    /// can still return stack-derived argument or target bits; keeping that
    /// provenance prevents a later store from treating a private-stack alias as
    /// an unrelated opaque value. Other unanswered calls retain their effects.
    fn unanswered(
        &self,
        path: &mut Path<T>,
        operation: &SsaOp<T>,
        resolved: Option<&T::MethodRef>,
        arguments: &[Value<T>],
    ) -> Value<T> {
        let mut stack_bits = false;
        for argument in arguments {
            stack_bits |= argument.may_reference_stack();
        }
        if let Some(fptr) = operation.as_call().and_then(|call| call.callee.fptr()) {
            stack_bits |= path.state.value(fptr).may_reference_stack();
        }
        // A heap object an argument is an address into is the routine's to
        // reach: it may end it, write it, or hand its address back as a value
        // the run cannot follow, a pure one included.
        for argument in arguments {
            if let Some(root) = argument.heap_root() {
                path.state.memory_mut().escape_heap(root);
            }
        }
        let resolved_effects = if operation.stated_call_effects().is_none() {
            resolved.and_then(|method| self.host.call_effects(method))
        } else {
            None
        };
        let stated_effects = operation
            .stated_call_effects()
            .or(resolved_effects.as_ref());
        if stated_effects.is_some_and(CallEffects::is_pure) {
            return if stack_bits {
                Value::StackDerived
            } else {
                Value::Unknown
            };
        }
        path.trace.taint();
        let captures = stated_effects.is_none_or(|effects| effects.captures != Capture::Nothing);
        if stack_bits && captures {
            path.state.memory_mut().escape_stack();
        }
        let stated_memory = stated_effects.map(|effects| &effects.memory);
        if path
            .state
            .clobber_managed_for_call(stated_memory, arguments)
        {
            return if stack_bits {
                Value::StackDerived
            } else {
                Value::Unknown
            };
        }
        if stack_bits {
            path.state.memory_mut().escape_stack();
        }
        path.state.memory_mut().invalidate_lifetimes();
        path.state.memory_mut().clobber();
        Value::Unknown
    }

    /// What the call at `site` of the running activation does where the run
    /// does not follow it ([`Self::unanswered`]), read from the call and the
    /// values its arguments hold.
    fn unanswered_at(&self, path: &mut Path<T>, site: (usize, usize)) -> Value<T> {
        let Some(body) = path.state.frame().and_then(|frame| self.body(frame.body())) else {
            return Value::Unknown;
        };
        let Some(op) = body
            .block(site.0)
            .and_then(|block| block.instruction(site.1))
            .map(|instruction| instruction.op())
        else {
            return Value::Unknown;
        };
        let mut arguments = Vec::new();
        let resolved = op.as_call().and_then(|call| {
            arguments.extend(call.args.iter().map(|argument| path.state.value(*argument)));
            match &call.callee {
                Callee::Direct(method) => Some(method),
                _ => None,
            }
        });
        self.unanswered(path, op, resolved, &arguments)
    }

    /// Moves the running activation past the call at `site`, defining its
    /// result as `returned`, depending on the process launch as
    /// `dependence` states.
    fn resume_after(
        &self,
        path: &mut Path<T>,
        site: (usize, usize),
        dest: Option<SsaVarId>,
        (returned, carried): (Value<T>, Carried),
    ) {
        if let Some(dest) = dest {
            path.state.define(dest, returned);
            path.state.bind_returned(dest);
            path.state.set_carried(dest, carried);
        }
        // Each value the call returns beside its result is what the return
        // handed back under its key, and unknown where it handed back none.
        let handed = path.state.take_handed();
        let results: Vec<(CallInputKey, SsaVarId)> = path
            .state
            .frame()
            .and_then(|frame| self.body(frame.body()))
            .and_then(|body| {
                let call = body.block(site.0)?.instruction(site.1)?.op().as_call()?;
                Some(
                    call.results
                        .iter()
                        .map(|result| (result.key, result.value))
                        .collect(),
                )
            })
            .unwrap_or_default();
        for (key, value) in results {
            let passed = handed.iter().find(|(handed_key, _)| *handed_key == key);
            path.state.define(
                value,
                passed.map_or(Value::Unknown, |(_, passed)| passed.value.clone()),
            );
            path.state.bind_returned(value);
            if let Some((_, passed)) = passed {
                path.state.set_carried(value, passed.carried);
            }
        }
        // The call's operation ends here: what runs next makes nothing of
        // the launch from it.
        path.state.memory_mut().begin_operation(Writing::default());
        if let Some(frame) = path.state.frame_mut() {
            let mut position = frame.position();
            position.next = site.1.saturating_add(1);
            frame.move_to(position);
        }
    }
    /// Carries `path` into `to` in its running activation, by `entry` (an
    /// edge, or a raise dispatching to a handler), and admits it there.
    /// Returns the path to run on, or `None` when what it could do has
    /// already been explored.
    fn transfer(
        &mut self,
        mut path: Path<T>,
        entry: Entry,
        to: usize,
        join_states: bool,
    ) -> Option<Path<T>> {
        let from = entry.from();
        let frame = path.state.frame()?;
        let (body, activation) = (frame.body(), frame.activation());
        let ssa = self.body(body)?;
        let enters = {
            let shape = self.shapes.get(body)?;
            shape.is_header(to) && !shape.in_loop(to, from)
        };
        loop {
            let shape = self.shapes.get(body)?;
            let Some(visit) = path.trace.pop_loop(|visit| {
                visit.activation == activation && !shape.in_loop(visit.header, to)
            }) else {
                break;
            };
            self.close_visit(&path, &visit, Some((from, to)));
        }
        let phi_count = ssa.block(to).map_or(0, |block| block.phi_count());
        let demand = self.steps.saturating_add(phi_count);
        if !self.check_limit(Budget::ExecutionSteps, demand) {
            self.stop(&path);
            return None;
        }
        self.steps = demand;
        let closed = path
            .state
            .frame_mut()
            .and_then(|frame| frame.arrive(&ssa, to, entry));
        if let Some(region) = closed {
            self.close_region(&mut path, region, Some(from));
        }

        if !self.check_path(&path, from) {
            return None;
        }
        // Code a write changed since the lift is met as control gets there,
        // the values the block enters with defined.
        if !self.entered_change(&mut path, from, matches!(entry, Entry::Edge(_)), to) {
            return None;
        }
        // Every cycle of a function's blocks takes an edge back to a block
        // no later in reverse postorder. A path that comes back round with a
        // state it held before does again what it did since, without end:
        // it ends here, as a halt does.
        let returns = self
            .shapes
            .get(body)
            .is_some_and(|shape| shape.rank(to) <= shape.rank(from));
        if returns && path.recurrence.returns(&path.state) {
            self.abandon(path);
            return None;
        }
        if returns {
            path.trace.come_round(to, activation);
        }
        if enters {
            path.trace.enter_loop(to, activation);
        }
        let phis = ssa
            .block(to)
            .into_iter()
            .flat_map(|block| block.phi_nodes())
            .map(|phi| phi.result());
        self.observe(&path, phis);
        // A raise enters from the middle of its block, by no edge: what it
        // holds is no value on an edge of the function.
        if let Entry::Edge(_) = entry {
            self.observe_edge(&path, from, to);
        }
        // Paths meet where a block has more than its one edge into it, or
        // where a raise enters it: a path anywhere else came through the block
        // its edge leaves, where whatever it could meet stood with it before,
        // so a record there would hold a state no path joins.
        let meets = !matches!(entry, Entry::Edge(_))
            || self.shapes.get(body).is_none_or(|shape| shape.meets(to));
        // Where paths meet and their states join, a path's state is compared
        // with what another path held: once what it holds here is observed,
        // it knows only what may still be read of it.
        if meets && join_states {
            self.forget_unread(&mut path, (to, 0));
        }
        if join_states && !meets {
            Some(path)
        } else if join_states {
            let thresholds = self.shapes.get(body).map_or(&[][..], Shape::thresholds);
            self.arrivals
                .admit(path, Numbers::new(self.context).with_thresholds(thresholds))
        } else {
            // This execution has never admitted alternatives. Exact loops can
            // advance owned state without cloning growing memory on each byte.
            // Once alternatives exist, retain history even when another path
            // has returned: separate loop headers still need those joins.
            self.arrivals.clear();
            Some(path)
        }
    }

    /// Records the end of `visit` in the outermost activation: its effect when
    /// it left by `exit` as one clean run, and a spoiled loop otherwise.
    fn close_visit(&mut self, path: &Path<T>, visit: &LoopVisit, exit: Option<(usize, usize)>) {
        if !path.is_root() {
            return;
        }
        let effect = exit.filter(|_| visit.clean).and_then(|exit| {
            let ssa = self.body(0)?;
            let shape = self.shapes.first()?;
            let mut values = BTreeMap::new();
            // Each value the activation still holds: one it forgot is read
            // nowhere past the loop.
            let mut append = |value| {
                let Some(held) = path.state.frame().and_then(|frame| frame.held_value(value))
                else {
                    return Some(());
                };
                values.insert(value, held.clone()).is_none().then_some(())
            };
            for block in 0..ssa.block_count() {
                if !shape.in_loop(visit.header, block) {
                    continue;
                }
                let Some(block) = ssa.block(block) else {
                    continue;
                };
                for phi in block.phi_nodes() {
                    append(phi.result())?;
                }
                for instruction in block.instructions() {
                    instruction
                        .op()
                        .try_for_each_def(|value| append(value).ok_or(()))
                        .ok()?;
                }
            }

            let mut exit_values = Vec::with_capacity(values.len());
            for value in values {
                exit_values.push(value);
            }
            visit.effect(
                exit,
                path.state.memory(),
                exit_values,
                self.context.machine().byte_order,
            )
        });
        self.observed.loop_visit(visit.header, effect);
    }

    /// Checks every host-declared machine rule against the one used by all frames.
    fn machine_matches(&self, body: &SsaFunction<T>, method: Option<&T::MethodRef>) -> bool {
        self.host
            .body_machine(body, method)
            .is_none_or(|mut declared| {
                declared.byte_order = declared
                    .byte_order
                    .or_else(|| self.context.image().map(|image| image.endianness()));
                declared.executes_like(&self.context.machine())
            })
    }

    /// Explores every path from the root under the configured executor limits.
    pub fn run(mut self) -> StaticFacts<T> {
        if self
            .edge_plan
            .is_some_and(|plan| plan.pointer_size() != self.context.machine().ptr_size)
        {
            return self.facts(Completion::IncompatibleMachine);
        }
        if self.check_cancelled() {
            return self.facts(Completion::Cancelled);
        }
        let ssa = self.root_ssa;
        if !self.machine_matches(ssa, self.root_method.as_ref()) {
            return self.facts(Completion::IncompatibleMachine);
        }
        let mut sources = InstructionSources::default();
        if !self
            .host
            .admit_code_source(ssa, self.root_method.as_ref(), &mut sources)
        {
            return self.facts(Completion::UnstableCode);
        }
        let method = self.root_method.take();
        self.register(SourceBody::Borrowed(ssa), method);
        let ptr_size = self.context.machine().ptr_size;
        let root_stack = Address::new(Root::Stack, 0, ptr_size);
        let stack_congruence = match self
            .host
            .entry_stack_congruence(ssa, self.methods.first().and_then(Option::as_ref))
        {
            Some(entry) => match entry.at_root(root_stack) {
                Some(root) => Some(root),
                None => {
                    return self.facts(Completion::Memory {
                        block: 0,
                        reason: MemoryRefusal::StackAlignment,
                    });
                }
            },
            None => None,
        };
        let entered = self
            .host
            .root_entry_values(ssa, self.methods.first().and_then(Option::as_ref));
        let mut destinations = BTreeSet::new();
        if entered.iter().any(|(value, _)| {
            !destinations.insert(*value)
                || ssa
                    .variable(*value)
                    .is_none_or(|variable| !variable.is_entry_definition())
        }) {
            return self.facts(Completion::Memory {
                block: 0,
                reason: MemoryRefusal::MachineState,
            });
        }
        let entry = Frame::enter_at(ssa, 0, 0, root_stack, entered, ptr_size)
            .with_stack_congruence(stack_congruence)
            .with_stack_extent(
                self.host
                    .stack_extent(ssa, self.methods.first().and_then(Option::as_ref)),
            )
            .with_realigned_extent(
                self.host
                    .realigned_stack_extent(ssa, self.methods.first().and_then(Option::as_ref)),
            );
        let mut state = State::new(entry);
        for (field, value) in self
            .host
            .root_static_fields(ssa, self.methods.first().and_then(Option::as_ref))
        {
            state.set_static_field(field, value);
        }
        state
            .memory_mut()
            .set_disjoint_numeric(self.context.disjoint_numeric().to_vec(), ptr_size);
        state.memory_mut().set_findings(self.findings.clone());
        if let Some(extents) = self
            .host
            .object_extents(ssa, self.methods.first().and_then(Option::as_ref))
        {
            state.memory_mut().set_object_extents(extents);
        }
        // The root's frame below the stack pointer it was entered with is
        // its own, and nothing has written it yet.
        state
            .memory_mut()
            .begin_frame(root_stack.root(), root_stack.offset());
        *state.memory_mut().instruction_sources_mut() = sources;
        let mut path = Path {
            state,
            trace: Trace::new().with_uses(self.uses.clone()),
            recurrence: Recurrence::default(),
        };
        // The root's code is checked against the memory it starts in, as a
        // callee's is on entry.
        if let Some(method) = self.methods.first().cloned().flatten() {
            let refusals = Cell::new(None);
            let memory = CodeMemory::new(path.state.memory(), self.context)
                .with_stack_owners(&path.state)
                .with_code_refusals(&refusals);
            if let Err(reason) = self.host.body_snapshot(&method, memory) {
                return self.facts(Completion::Memory { block: 0, reason });
            }
        }
        if !self.initialize_root_control(&mut path, ssa) {
            let completion = self.ended.unwrap_or(Completion::Memory {
                block: 0,
                reason: MemoryRefusal::ReturnControl,
            });
            return self.facts(completion);
        }
        // The launch goes in after the root's control: the word a call would
        // have left its return address in is the launch's argument count.
        if let Some(launch) = self
            .host
            .launch(ssa, self.methods.first().and_then(Option::as_ref))
        {
            self.begin_launch(&mut path, root_stack, launch);
        }
        self.push(path);
        while self.ended.is_none() {
            if self.check_cancelled() {
                break;
            }
            let Some(path) = self.pop() else {
                break;
            };
            self.advance(path);
            // No path runs between blocks: an activation no waiting path
            // holds, and none can still enter, can never be stood in again.
            let holders = &self.holders;
            let lowest = self.entering.first_key_value().map(|(next, _)| *next);
            self.arrivals
                .release(|activation| holders.contains_key(&activation), lowest);
            if self.steps >= self.next_sample {
                self.sample();
                self.next_sample = self.steps.saturating_add(SAMPLE_STEPS);
            }
        }
        self.sample();
        // A run that stopped hands every path still waiting on where it
        // stands, as it did the one that could not go on.
        if self.stopped {
            let mut waiting: Vec<(u64, Path<T>)> = self.waiting.drain().collect();
            waiting.sort_unstable_by_key(|(number, _)| *number);
            for (_, path) in waiting {
                if let Some(position) = path.state.frame().map(Frame::position) {
                    self.hand_off(
                        &path,
                        (position.block, position.next),
                        None,
                        HandOffReason::Stopped,
                    );
                }
            }
        }
        let completion = self.ended.unwrap_or_else(|| {
            if self.layouts.iter().any(TypeLayouts::is_unsupported) {
                Completion::UnsupportedType
            } else {
                Completion::Complete
            }
        });
        self.facts(completion)
    }

    /// Accounts, where the region `governed` of the launch's decision ends,
    /// for what another launch's way through it may have changed
    /// ([`Region`]): each value the region defines varies, but where the
    /// region is a walk over one of the launch's vectors ending by the edge
    /// from `from` ([`Walk`]); each byte its stores may reach varies, as far
    /// as a stepped store reaches ([`regions::reach`]), and all of memory
    /// where it writes what it names no address of.
    fn close_region(&mut self, path: &mut Path<T>, governed: Governed, from: Option<usize>) {
        let Some(frame) = path.state.frame() else {
            return;
        };
        let body = frame.body();
        let (Some(ssa), Some(shape)) = (self.body(body), self.shapes.get(body)) else {
            return;
        };
        let region = Arc::clone(
            self.regions
                .entry((body, governed))
                .or_insert_with(|| Arc::new(Region::of(&ssa, shape, governed))),
        );
        let definitions = self
            .conditions
            .get(body)
            .map(|conditions| conditions.definitions(&ssa));
        let pointer = self.context.machine().ptr_size;
        let walk = match (definitions, self.launch_layout.as_ref(), from, governed.end) {
            (Some(definitions), Some(layout), Some(from), Some(end)) => Walk::of(
                &ssa,
                definitions,
                shape,
                &region,
                frame,
                layout,
                (from, end),
                pointer,
            ),
            _ => None,
        };
        let defined: Vec<(SsaVarId, Dependence)> = region
            .defined()
            .iter()
            .filter(|value| frame.holds(**value))
            .map(|value| {
                (
                    *value,
                    walk.as_ref()
                        .and_then(|walk| walk.resolved(*value))
                        .unwrap_or(Dependence::Varies),
                )
            })
            .collect();
        // Where another launch's way may write.
        let mut everything = region.anywhere();
        let mut exact = Vec::new();
        let mut reached = Vec::new();
        for (address, bytes) in region.stores() {
            if everything {
                break;
            }
            // An address every launch's way computes alike: a fixed offset
            // from a constant, or from a value the region does not define.
            let placed = definitions.and_then(|definitions| {
                let (base, offset) =
                    regions::Induction::offset_from(definitions, *address, pointer, None)?;
                let block = ssa.variable(base)?.def_site().block();
                let held = if region.contains(block) {
                    match definitions.get_definition(base)? {
                        SsaOp::Const {
                            value: ConstValue::Symbol(symbol),
                            ..
                        } => Value::Addr(T::execution_address(symbol, pointer)?),
                        SsaOp::Const { value, .. } => Value::Const(value.clone()),
                        _ => return None,
                    }
                } else {
                    // A base the activation forgot places nothing.
                    let held = frame.known(&ssa, base)?;
                    if frame.dependence(base) == Dependence::Varies {
                        return None;
                    }
                    held
                };
                Access::new(self.context)
                    .address_of(&held, None)?
                    .moved(offset, pointer)
            });
            if let Some(at) = placed {
                exact.push((at, (*bytes).max(1)));
                continue;
            }
            match definitions.and_then(|definitions| {
                regions::reach(
                    &ssa,
                    definitions,
                    shape,
                    frame,
                    walk.as_ref(),
                    (*address, *bytes),
                    pointer,
                )
            }) {
                Some(reach) => reached.push(reach),
                None => everything = true,
            }
        }
        let counts = self
            .launch_layout
            .as_ref()
            .map_or([0; COUNTED], LaunchLayout::counts);
        for (value, dependence) in defined {
            path.state.set_dependence(value, dependence);
        }
        let memory = path.state.memory_mut();
        if everything {
            memory.vary_everything();
            return;
        }
        for (at, bytes) in exact {
            memory
                .launch_bytes_mut()
                .write(at, bytes, Dependence::Varies, Dependence::Varies);
        }
        for (root, low, high) in reached {
            memory
                .launch_bytes_mut()
                .vary_reach(root, low, high, &counts);
        }
    }

    /// Writes the cells of `launch` above `entry`, the root's entry stack
    /// pointer, into the root path's memory, and hands it the launch's bytes,
    /// whose reads it notes from here on. Each cell sits where the vectors
    /// before it put it ([`LaunchLayout::position`]) and holds what its
    /// variation states ([`CellVariation`]).
    fn begin_launch(&mut self, path: &mut Path<T>, entry: Address, launch: Launch) {
        let width = self.context.machine().ptr_size;
        let layout = LaunchLayout::new(entry, &launch.vectors, width);
        let mut placed = Vec::with_capacity(launch.cells.len());
        let mut bytes: Option<Range<i64>> = None;
        path.state.memory_mut().begin_operation(Writing::default());
        for (offset, cell, variation) in launch.cells {
            let Some(at) = entry.moved(offset, width) else {
                continue;
            };
            let len = match &cell {
                LaunchCell::Bytes(stated) => stated.len(),
                LaunchCell::Address(_) => width.bytes(),
                LaunchCell::Unknown(len) => *len,
            };
            match cell {
                LaunchCell::Bytes(stated) => path.state.memory_mut().store_bytes(at, &stated),
                LaunchCell::Address(value) => {
                    let Ok(word) = u8::try_from(width.bytes()) else {
                        continue;
                    };
                    path.state.memory_mut().store_address(at, value, word);
                }
                LaunchCell::Unknown(len) => path.state.memory_mut().store_unknown(at, len),
            }
            let Some(end) = i64::try_from(len)
                .ok()
                .and_then(|len| at.offset().checked_add(len))
            else {
                continue;
            };
            bytes = Some(match bytes {
                Some(held) => held.start.min(at.offset())..held.end.max(end),
                None => at.offset()..end,
            });
            let content = match variation {
                CellVariation::Same => Dependence::Fixed,
                CellVariation::Count(vector) => {
                    LaunchShift::per_entry(vector, 1).map_or(Dependence::Varies, Dependence::moving)
                }
                CellVariation::Varies => Dependence::Varies,
            };
            placed.push((at, len, layout.position(offset), content));
        }
        if let Some(bytes) = bytes {
            let launched = Launched::new(entry.root(), bytes);
            path.state.memory_mut().set_launch(launched.clone());
            self.launch = Some(launched);
            for (at, len, position, content) in placed {
                path.state
                    .memory_mut()
                    .place_launch(at, len, position, content);
            }
            self.launch_layout = Some(layout);
        }
    }

    /// Seals observations with the same counters on every completion path.
    fn facts(mut self, completion: Completion) -> StaticFacts<T> {
        if completion == Completion::Complete {
            let uses = self.uses.borrow();
            self.observed.bound_call_uses(None, &uses);
            for (slot, record) in self.call_records.iter_mut().enumerate() {
                record.observed.bound_call_uses(Some(slot), &uses);
            }
        }
        let edge_output_exhausted = self.edge_allowance.exhausted;
        // A run that publishes, completed or stopped, keeps the code it ran,
        // so its host can check what it left is a fact of that code.
        let sources = if (completion == Completion::Complete || self.stopped)
            && !self.instruction_sources.is_empty()
        {
            Some(Arc::new(self.instruction_sources))
        } else {
            None
        };

        let launch_read = self.launch.as_ref().is_some_and(Launched::was_read);
        let invocations = if completion == Completion::Complete {
            let mut records = self.call_records;
            // Structural admission is parent-first. Root-only selection retains
            // its local-site ordering and has no parent indices to remap.
            if !matches!(self.call_selection, CallSelection::Descendants(_)) {
                records.sort_unstable_by_key(|record| (record.site, record.body));
            }
            records
                .into_iter()
                .map(|record| {
                    let mut record = record.into_facts(completion, sources.clone());
                    record.facts = record
                        .facts
                        .with_edge_output_limit(edge_output_exhausted)
                        .with_launch_read(launch_read);
                    record
                })
                .collect()
        } else {
            Vec::new()
        };
        let observed = if self.stopped {
            self.observed.into_stopped_facts(completion)
        } else {
            self.observed.into_facts(completion)
        };
        observed
            .with_body_methods(self.methods)
            .with_code_transfers(self.code_transfers, self.code_transfers_exhausted)
            .with_code_transfer_order(self.code_transfer_order)
            .with_code_transfer_writers(self.code_transfer_writers)
            .with_call_targets(self.call_targets)
            .with_instruction_sources(sources)
            .with_invocations(invocations, self.calls_truncated)
            .with_edge_output_limit(edge_output_exhausted)
            .with_launch_read(launch_read)
            .with_usage(ExecutionUsage {
                steps: self.steps,
                paths: self.paths,
                traps: self.traps,
                state_snapshots: self
                    .alternative_snapshots
                    .saturating_add(self.arrivals.snapshots()),
                infeasible_paths: self.infeasible_paths,
                retention: self.retention,
            })
            .with_findings(self.findings.all())
    }

    /// Counts what the execution holds between blocks, its waiting paths and
    /// the records of where paths arrived, each shared part once ([`Tally`]),
    /// and keeps the most of each it has held ([`Retention`]).
    fn sample(&mut self) {
        let mut tally = Tally::default();
        tally.held.paths = self.waiting.len();
        for path in self.waiting.values() {
            path.tally(&mut tally);
        }
        self.arrivals.tally(&mut tally);
        tally.held.reads = self.observed.loop_read_records();
        self.retention = self.retention.peak(tally.held);
    }

    /// Runs `path` through its block and sends it on wherever the block's end
    /// sends it.
    fn advance(&mut self, path: Path<T>) {
        let Some(mut path) = self.run_block(path) else {
            return;
        };
        let Some(frame) = path.state.frame() else {
            return;
        };
        let (body, block) = (frame.body(), frame.position().block);
        let Some(ssa) = self.body(body) else {
            return;
        };
        let Some(ending) = ssa.block(block) else {
            self.end(Completion::Stuck { block });
            self.stop(&path);
            return;
        };
        // A branch a value depending on the launch decides runs one way of
        // another launch's: what the activation does until its ways meet
        // again varies with the launch ([`Frame::governed`]). A comparison of
        // two values moving alike decides alike in every launch.
        if let Some(terminator) = ending.control_terminator()
            && !matches!(terminator, SsaOp::Return { .. })
            && path.state.memory().has_launch()
            && let Some(frame) = path.state.frame()
            && Dependence::of_result(
                terminator,
                |used| frame.dependence(used),
                |used| Dependence::integer(&frame.value(used)),
            ) != Dependence::Fixed
        {
            let end = self.shapes.get(body).and_then(|shape| shape.end_of(block));
            if let Some(frame) = path.state.frame_mut() {
                frame.govern(block, end);
            }
        }
        let Some(frame) = path.state.frame() else {
            return;
        };
        if let Some(SsaOp::IndirectBranch {
            target,
            resolved_targets,
            ..
        }) = ending.control_terminator()
            && resolved_targets.is_empty()
        {
            let site = (block, frame.position().next);
            if let Some(path) = self.continue_branch(path, site, *target) {
                self.push(path);
            }
            return;
        }
        let Some(layouts) = self.layouts.get(body) else {
            return;
        };
        // A decision on never-written bits uses them, and so does the root's
        // return of them; a callee's return hands them on.
        if let Some(terminator) = ending.control_terminator() {
            let kind = match terminator {
                SsaOp::Return { .. } => {
                    (path.state.depth() == 1).then_some(UnwrittenUseKind::Return)
                }
                _ => Some(UnwrittenUseKind::Branch),
            };
            if let Some(kind) = kind {
                let finding_kind = FindingKind::Unwritten(kind);
                let instruction = frame.position().next;
                if !self.findings.has(body, block, instruction, finding_kind)
                    && terminator
                        .uses()
                        .iter()
                        .any(|used| path.state.marks(*used).is_some())
                {
                    self.findings.record(Finding {
                        body,
                        block,
                        instruction,
                        kind: finding_kind,
                        access: None,
                        object: None,
                        witness: path.trace.decisions().witness(),
                    });
                }
            }
        }
        let spans = |value| path.state.frame().and_then(|frame| frame.span(value));
        let decision = Branches::new(&ssa, self.context.machine().ptr_size)
            .with_memory(path.state.memory())
            .with_float_rules(self.context.machine().float)
            .with_layouts(layouts)
            .with_spans(&spans)
            .with_congruences(CongruenceLookup(&path.state))
            .decide(ending, |value| path.state.value(value));
        if !self.check_path(&path, block) {
            return;
        }
        match decision {
            Decision::Goto(target) => {
                if let Some(path) = self.transfer(path, Entry::Edge(block), target, self.paths != 0)
                {
                    self.push(path);
                }
            }
            Decision::Either(targets) => {
                // Each side is refined by the condition it took; a side no
                // input satisfies is no path.
                let definitions = self
                    .conditions
                    .get(body)
                    .map(|conditions| conditions.definitions(&ssa));
                let layouts = self.layouts.get(body);
                let mut forks = Vec::with_capacity(targets.len());
                for target in targets {
                    let mut fork = path.clone();
                    let feasible =
                        match (definitions, layouts, ending.control_terminator()) {
                            (Some(definitions), Some(layouts), Some(terminator)) => {
                                Taken::new(&ssa, definitions, layouts, self.context.machine())
                                    .refine(terminator, target, &mut fork.state)
                            }
                            _ => true,
                        };
                    if feasible {
                        forks.push((target, fork));
                    } else {
                        self.infeasible_paths = self.infeasible_paths.saturating_add(1);
                    }
                }
                if !self.begin_paths(forks.len().saturating_sub(1)) {
                    self.stop(&path);
                    return;
                }
                let activation = path.state.frame().map(Frame::activation);
                let targets: Vec<usize> = forks.iter().map(|(target, _)| *target).collect();
                // The branch may decide another round only of the loops of
                // this activation it may leave, or that nothing leaves.
                let decided: Vec<usize> = activation
                    .zip(self.shapes.get(body))
                    .map(|(activation, shape)| {
                        path.trace
                            .headers_in(activation)
                            .filter(|header| shape.decides_rounds(*header, &targets))
                            .collect()
                    })
                    .unwrap_or_default();
                for (target, mut fork) in forks {
                    self.alternative_snapshots = self.alternative_snapshots.saturating_add(1);
                    let body = fork.state.frame().map(Frame::body).unwrap_or_default();
                    fork.trace.fork(body, block, target);
                    fork.trace.undecided(|header, visit| {
                        Some(visit) == activation && decided.contains(&header)
                    });
                    if let Some(fork) = self.transfer(fork, Entry::Edge(block), target, true) {
                        self.push(fork);
                    }
                }
            }
            Decision::Return => {
                let (target, stack) = match ending.control_terminator() {
                    Some(SsaOp::Return {
                        transfer: Some(transfer),
                        ..
                    }) => (transfer.target, transfer.stack),
                    _ => (None, None),
                };
                let Some(ended) = self.validate_return_control(&path, &ssa, target, stack, block)
                else {
                    return;
                };
                // What an activation the launch decided runs hands back
                // varies with the launch; anything else depends on it as the
                // value handed back does. The region the launch decided ends
                // as the activation returns.
                let governed = path.state.frame_mut().and_then(Frame::end_governed);
                if let Some(region) = governed.filter(|region| !region.inherited) {
                    self.close_region(&mut path, region, None);
                }
                let governed = governed.is_some();
                let held = |value: SsaVarId| {
                    let carried = path.state.carried(value);
                    if governed {
                        Carried {
                            dependence: Dependence::Varies,
                            ..carried
                        }
                    } else {
                        carried
                    }
                };
                let (returned, carried) = match ending.control_terminator() {
                    Some(SsaOp::Return {
                        value: Some(value), ..
                    }) => (Some(path.state.value(*value)), held(*value)),
                    _ => (
                        None,
                        if governed {
                            Dependence::Varies
                        } else {
                            Dependence::Fixed
                        }
                        .into(),
                    ),
                };
                // What it hands back beside the result, for the call it
                // returns to: a tail call's caller receives it as its own.
                let handed = match ending.control_terminator() {
                    Some(SsaOp::Return { results, .. }) => results
                        .iter()
                        .map(|result| {
                            (
                                result.key,
                                Passed {
                                    value: path.state.value(result.value),
                                    carried: held(result.value),
                                },
                            )
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                path.state.hand_back(handed);
                // The caller finds the registers as the callee leaves them.
                let at = (block, ending.instructions().len().saturating_sub(1));
                let handover = self.handover(body, &ssa, at, || {
                    let mut handover = ending
                        .instructions()
                        .last()
                        .and_then(SsaInstruction::id)
                        .map(|at| ssa.handover_state(at))
                        .unwrap_or_default();
                    // What the return states it hands back as it is.
                    if let Some(SsaOp::Return {
                        transfer: Some(stated),
                        ..
                    }) = ending.control_terminator()
                    {
                        handover.extend(stated.handover.iter().copied().map(StatedRegister::from));
                    }
                    handover
                });
                let exit = path.state.frame().map(|frame| {
                    let mut registers = handover.overlay(
                        frame,
                        self.layouts.get(frame.body()),
                        self.context.machine(),
                    );
                    if governed {
                        for held in registers.values_mut() {
                            held.dependence = Dependence::Varies;
                        }
                    }
                    registers
                });
                // A return back past enclosing activations ends each of them
                // between before the last returns to its caller.
                for _ in 1..ended {
                    if !self.retire_activation(&mut path, (&returned, carried.dependence)) {
                        return;
                    }
                }
                self.finish(path, (returned, carried), true, exit);
            }
            Decision::Halt => self.abandon(path),
            Decision::Stuck => {
                self.end(Completion::Stuck { block });
                self.stop(&path);
            }
        }
    }

    /// Whether a raise on `path` may reach a handler: whether a clause
    /// protects where one of its activations stands, the running one in its
    /// block or a caller at its call.
    fn raise_reaches_handler(&self, path: &Path<T>) -> bool {
        path.state.frames().iter().any(|frame| {
            self.shapes
                .get(frame.body())
                .and_then(|shape| shape.dispatch(frame.position().block))
                .is_some()
        })
    }

    /// Raises on `path` from the call at `site`, which may raise rather than
    /// return. A tail call raises in its caller's caller: the activation it
    /// replaces is retired already.
    fn raise_from_call(&mut self, mut path: Path<T>, mut site: (usize, usize), tail: bool) {
        if !self.raise_reaches_handler(&path) {
            self.abandon(path);
            return;
        }
        if tail {
            if path.state.depth() <= 1 || path.state.return_from(&[]).is_none() {
                self.abandon(path);
                return;
            }
            let Some(caller) = path.state.frame() else {
                return;
            };
            site = (caller.position().block, caller.position().next);
        }
        self.raise(path, site);
    }

    /// Raises on `path` at the instruction `site` of its running activation,
    /// as it stands before the instruction completes.
    ///
    /// The raise enters every handler a clause protecting the instruction's
    /// block names, each a path of its own whose handler phis take the
    /// values the raise brings ([`Entry::Raise`]); a handler that resumes the
    /// function after one that ran elsewhere is entered past that handler's
    /// effects, which the execution does not follow. Since a handler may
    /// decline the raise, it then goes on outward: the activation unwinds and
    /// the raise is its caller's, at its call. Where no activation left
    /// stands where a clause protects it, the raise ends the path, as a trap
    /// does. A clause whose handler runs elsewhere and names
    /// no place the function resumes at may resume it where the execution
    /// cannot say, and ends the run.
    fn raise(&mut self, mut path: Path<T>, mut site: (usize, usize)) {
        loop {
            if self.ended.is_some() {
                return;
            }
            if !self.raise_reaches_handler(&path) {
                self.abandon(path);
                return;
            }
            let Some(body) = path.state.frame().map(Frame::body) else {
                return;
            };
            let dispatch = self
                .shapes
                .get(body)
                .and_then(|shape| shape.dispatch(site.0))
                .cloned();
            if let Some(dispatch) = dispatch {
                if dispatch.is_unresolved() {
                    self.end(Completion::Stuck { block: site.0 });
                    self.stop(&path);
                    return;
                }
                let Some(unwound) = self.unwind_call(&mut path, site) else {
                    return;
                };
                site = unwound;
                // An exception the run threw is dispatched as the runtime's
                // personality chooses: each entry it may enter, handed the
                // selector of the clause it chose.
                let personality = path
                    .state
                    .exceptions()
                    .in_flight()
                    .and_then(|thrown| dispatch.chosen(thrown));
                let chooses = personality.is_some();
                if let Some((chosen, onward)) = personality {
                    for chosen in chosen {
                        if !self.begin_paths(1) {
                            self.stop(&path);
                            return;
                        }
                        let mut fork = path.clone();
                        fork.trace.raise(body, site, chosen.entry);
                        fork.state.exceptions_mut().deliver(Some(chosen.selector));
                        let raised = Entry::Raise {
                            block: site.0,
                            at: site.1,
                        };
                        if let Some(fork) = self.transfer(fork, raised, chosen.entry, true) {
                            self.push(fork);
                        }
                    }
                    if !onward {
                        self.abandon(path);
                        return;
                    }
                }
                for &(entry, resumes) in dispatch.entries().iter().filter(|_| !chooses) {
                    if !self.begin_paths(1) {
                        self.stop(&path);
                        return;
                    }
                    let mut fork = path.clone();
                    fork.trace.raise(body, site, entry);
                    // No personality chose this entry: it is handed no
                    // selector.
                    fork.state.exceptions_mut().deliver(None);
                    if resumes {
                        // The handler ran elsewhere, on this activation's frame.
                        if self.admit_unevaluated_call(&fork, site).is_none() {
                            return;
                        }
                        fork.trace.taint();
                        // The handler uses what the frame holds, a heap
                        // object's address included.
                        let named: Vec<Root> = fork
                            .state
                            .frame()
                            .map(|frame| frame.heap_roots().map(|(_, root)| root).collect())
                            .unwrap_or_default();
                        let memory = fork.state.memory_mut();
                        memory.escape_stack();
                        for root in named {
                            memory.escape_heap(root);
                        }
                        memory.invalidate_lifetimes();
                        memory.clobber();
                    }
                    let raised = Entry::Raise {
                        block: site.0,
                        at: site.1,
                    };
                    if let Some(fork) = self.transfer(fork, raised, entry, true) {
                        self.push(fork);
                    }
                }
            }
            if path.state.depth() <= 1 {
                self.abandon(path);
                return;
            }
            if !self.retire_source(&mut path) {
                self.end(Completion::UnstableCode);
                return;
            }
            if self.retire_loops(&mut path).is_none() {
                return;
            }
            if let Some(uses) = &mut path.trace.uses {
                uses.returned(path.state.depth());
            }
            if path.state.return_from(&[]).is_none() {
                return;
            }
            let Some(caller) = path.state.frame() else {
                return;
            };
            site = (caller.position().block, caller.position().next);
        }
    }

    /// Completes the call at `site` of `path`'s running activation as the
    /// unwinder leaves it where the call raises into a handler of this
    /// activation, and returns the site the raise then stands at.
    ///
    /// The unwinder restores what the call's convention preserves to its
    /// value at the call, the stack pointer to where the call leaves it, and
    /// hands the handler the rest as the callee left it: what a return
    /// leaves, without the value returned. A source body states that as the
    /// call's outputs ([`SsaOp::CallClobber`]), read from the machine cells;
    /// the cells are therefore published again from the values the call took
    /// (whatever a callee or a model did to them since) and the outputs read
    /// from them, and the raise stands past them, so a handler reading them
    /// reads the restored state. The value the call returns stays undefined:
    /// a call that raises returns none. A raise that is no call's, or a call
    /// with no outputs, stands where it is.
    ///
    /// `None` where the outputs cannot be read, which ends the run.
    fn unwind_call(&mut self, path: &mut Path<T>, site: (usize, usize)) -> Option<(usize, usize)> {
        let body = path.state.frame()?.body();
        let source = self.body(body)?;
        let instructions = source.block(site.0)?.instructions();
        if instructions
            .get(site.1)
            .and_then(|instruction| instruction.op().as_call())
            .is_none()
        {
            return Some(site);
        }
        let clobber = site.1.checked_add(1)?;
        let Some(SsaOp::CallClobber {
            outputs, machine, ..
        }) = instructions.get(clobber).map(SsaInstruction::op)
        else {
            return Some(site);
        };
        let layouts = self.layouts.get(body);
        if let Err(reason) = path.state.define_call_outputs(
            outputs,
            machine.as_deref(),
            |output| layouts.and_then(|layouts| layouts.get(output)),
            self.context.machine().ptr_size,
        ) {
            self.end(Completion::Memory {
                block: site.0,
                reason,
            });
            self.stop(path);
            return None;
        }
        Some((site.0, clobber))
    }

    /// Spoils unfinished root loop proofs when their activation terminates.
    fn retire_loops(&mut self, path: &mut Path<T>) -> Option<()> {
        let activation = path.state.frame()?.activation();
        while let Some(visit) = path.trace.pop_loop(|visit| visit.activation == activation) {
            self.close_visit(path, &visit, None);
        }
        Some(())
    }

    /// Records what the running activation leaves, as it returns
    /// `returned`, in the call records observing it: its own and those a
    /// tail chain retired through it.
    fn observe_exit(
        &mut self,
        path: &mut Path<T>,
        returned: &Option<Value<T>>,
        dependence: Dependence,
    ) {
        if let Some(uses) = &mut path.trace.uses {
            uses.returned(path.state.depth());
        }
        // A value depending on the launch is no fact of the program.
        let observed = Self::observable(returned.as_ref(), dependence);
        let returned = &observed;
        let Some(frame) = path.state.frame() else {
            return;
        };
        let Some(scope) = frame.observation() else {
            return;
        };
        // A record's own writes are those of the activation that entered
        // it and the ones it ran. A record retired by a deeper tail chain
        // takes the first retired one's activation, which is no earlier
        // than its own: it can omit writes it made before its tail call,
        // never claim its caller's.
        if let Some(record) = scope.body.and_then(|slot| self.call_records.get_mut(slot)) {
            record
                .observed
                .exit(path.state.memory(), returned.clone(), frame.activation());
        }
        let mut pending = scope.returns;
        let mut binding = scope.returns_binding;
        let mut inherited = returned.clone();
        while let Some(slot) = pending {
            if self.call_records.get(slot).is_none() {
                break;
            }
            inherited = self.bind_returned(binding, inherited);
            let Some(record) = self.call_records.get_mut(slot) else {
                break;
            };
            record
                .observed
                .exit(path.state.memory(), inherited.clone(), scope.returns_since);
            pending = record.returns;
            binding = record.returns_binding;
        }
    }

    /// Ends the running activation without resuming its caller, a return
    /// back past it having ended it ([`Self::validate_return_control`]): its
    /// code retired, its call records closed with `returned`, its loops
    /// spoiled and its frame released. The caller, and every activation
    /// still to end, stands at its call. `false` where the run ended.
    fn retire_activation(
        &mut self,
        path: &mut Path<T>,
        (returned, dependence): (&Option<Value<T>>, Dependence),
    ) -> bool {
        if !self.retire_source(path) {
            self.end(Completion::UnstableCode);
            return false;
        }
        self.observe_exit(path, returned, dependence);
        self.retire_loops(path).is_some()
            && path
                .state
                .return_from(&returned.iter().collect::<Vec<_>>())
                .is_some()
    }

    /// Ends `path` at a return of its running activation, leaving its caller
    /// `exit`, where one is given: the machine registers as it returned them, where it
    /// states them: the caller's registers its code does not name hold them,
    /// and the registers its call destroyed take them.
    fn finish(
        &mut self,
        mut path: Path<T>,
        (returned, carried): (Option<Value<T>>, Carried),
        source_live: bool,
        exit: Option<Registers<T>>,
    ) {
        if source_live && !self.retire_source(&mut path) {
            self.end(Completion::UnstableCode);
            return;
        }
        let dependence = carried.dependence;
        self.observe_exit(&mut path, &returned, dependence);
        let (returned, carried) = match path.state.frame() {
            Some(frame) => (
                self.bind_returned(frame.return_binding(), returned),
                Carried {
                    dependence,
                    span: frame.return_binding().span(carried.span),
                },
            ),
            None => (returned, carried),
        };
        if path.state.depth() == 1 {
            // The bytes the run wrote behind a returned pointer, as a caller
            // receives them ([`StaticFacts::returned_bytes`]), where neither
            // they nor the pointer depend on the launch.
            let returned = Self::observable(returned.as_ref(), dependence);
            let bytes = returned
                .as_ref()
                .and_then(|value| {
                    Access::new(self.context).written_prefix(
                        path.state.memory(),
                        value,
                        |address| path.state.proven_object(address),
                    )
                })
                // A pointer naming code shows the program's code, no data.
                .filter(|(address, _, _)| !self.host.names_code(*address))
                .map(|(address, bytes, bound)| ArgumentBytes {
                    argument: 0,
                    address,
                    written: path.state.memory().written(address, bytes.len()),
                    bytes,
                    bound,
                    allocated_at: path.state.memory().allocation_site(address.root()),
                })
                .filter(|bytes| Self::fixed_bytes(&path, bytes));
            self.observed.returned_pointer(bytes);
            // Every write of a root's run is the root's own.
            self.observed.exit(path.state.memory(), returned, 0);
            self.observed.launch_end(path.state.memory());
            self.abandon(path);
            return;
        }
        if self.retire_loops(&mut path).is_none() {
            return;
        }
        let handed_back: Vec<&Value<T>> = returned
            .iter()
            .chain(
                exit.iter()
                    .flat_map(|exit| exit.iter().map(|(_, held)| &held.value)),
            )
            .collect();
        if path.state.return_from(&handed_back).is_none() {
            return;
        }
        let handed = exit.is_some();
        if let Some(exit) = exit {
            let pointer = self.context.machine().ptr_size;
            for (key, held) in exit.iter() {
                if let Some(layout) = held.layout {
                    path.state.publish_machine(
                        *key,
                        held.value.clone(),
                        layout,
                        pointer,
                        Carried {
                            dependence: held.dependence,
                            span: held.span,
                        },
                    );
                }
            }
            if let Some(frame) = path.state.frame_mut() {
                frame.set_registers(exit);
            }
        }
        let Some(caller) = path.state.frame() else {
            return;
        };
        let site = (caller.position().block, caller.position().next);
        let caller_body = self.body(caller.body());
        let dest = caller_body.as_ref().and_then(|ssa| {
            ssa.block(site.0)
                .and_then(|block| block.instruction(site.1))
                .and_then(|instruction| instruction.op().as_call()?.dest)
        });
        // The call's result is what the callee left in the register its
        // convention returns one in, where the callee states it.
        let (returned, carried) = match (caller_body.as_ref(), dest) {
            (Some(ssa), Some(dest)) if handed => {
                let key = self.host.call_result_register(CallSite {
                    caller: ssa,
                    caller_method: self.methods.get(caller.body()).and_then(Option::as_ref),
                    block: site.0,
                    instruction: site.1,
                });
                match (
                    key.and_then(|key| caller.registers().get(&key)),
                    ssa.variable(dest),
                ) {
                    (Some(held), Some(variable)) => (
                        Some(register::read(
                            &held.value,
                            held.layout,
                            variable.var_type(),
                            self.context.machine(),
                        )),
                        Carried {
                            dependence: held.dependence,
                            span: held.span,
                        }
                        .viewed(
                            held.layout
                                .and_then(TypeLayout::integer_conversion_type)
                                .map(IntegerType::bits),
                            T::type_layout(variable.var_type(), self.context.machine().ptr_size)
                                .and_then(TypeLayout::integer_conversion_type)
                                .map(IntegerType::bits),
                        ),
                    ),
                    _ => (returned, carried),
                }
            }
            _ => (returned, carried),
        };
        if let Some(path) = self.resumed(path, site, dest, returned, carried) {
            self.push(path);
        }
    }

    /// Applies a call's result contract to what the callee returned
    /// ([`ReturnBinding::apply`]), reading an address result's bits through
    /// the image first where the contract takes its low bits.
    fn bind_returned(
        &self,
        binding: ReturnBinding,
        returned: Option<Value<T>>,
    ) -> Option<Value<T>> {
        let pointer = self.context.machine().ptr_size;
        let returned = match (binding, returned) {
            (ReturnBinding::Low { .. }, Some(Value::Addr(address))) => Some(
                Access::new(self.context)
                    .physical_address_bits(address)
                    .and_then(|bits| ConstValue::of_lane(pointer.bits(), u128::from(bits)))
                    .map_or(Value::Unknown, Value::Const),
            ),
            (_, returned) => returned,
        };
        binding.apply(returned, pointer)
    }

    /// Retires exactly the running activation while preserving suspended callers.
    fn retire_source(&self, path: &mut Path<T>) -> bool {
        let Some(index) = path.state.frame().map(Frame::body) else {
            return false;
        };
        let Some(body) = self.body(index) else {
            return false;
        };
        let method = self.methods.get(index).and_then(Option::as_ref);
        self.host.retire_code_source(
            &body,
            method,
            path.state.memory_mut().instruction_sources_mut(),
        )
    }

    /// The address a transfer's target `value` names, where it names one the
    /// execution could know code at: none for a value naming no address, or
    /// for an address under a root nothing places (an opaque value's, a
    /// stack-derived one's).
    fn transfer_target(&self, value: &Value<T>) -> Option<Address> {
        Access::new(self.context)
            .address_of(value, None)
            .filter(|address| {
                !matches!(
                    address.root(),
                    Root::Opaque { .. } | Root::StackDerived { .. }
                )
            })
    }

    /// The address the computed call `op` goes to on `path`
    /// ([`Self::transfer_target`]); none for a direct call, which names a
    /// method rather than an address.
    fn call_target(&self, op: &SsaOp<T>, path: &Path<T>) -> Option<Address> {
        match &op.as_call()?.callee {
            Callee::Indirect { fptr, .. } => self.transfer_target(&path.state.value(*fptr)),
            _ => None,
        }
    }

    /// Ends `path` where its transfer at `site` passes control to code the
    /// execution cannot know, for `reason`, as at an exit ([`HandOff`]): what
    /// memory holds then is part of what the run leaves, the hand-off is
    /// recorded, and nothing after it is the run's. The loop visits still
    /// open are spoiled, as at any end.
    fn hand_off(
        &mut self,
        path: &Path<T>,
        site: (usize, usize),
        target: Option<Address>,
        reason: HandOffReason,
    ) {
        let Some(body) = path.state.frame().map(Frame::body) else {
            return;
        };
        self.observed.hand_off(
            path.state.memory(),
            HandOff {
                body,
                block: site.0,
                instruction: site.1,
                target,
                reason,
            },
        );
        self.abandon(path.clone());
    }

    /// Spoils all loop visits still open when the path terminates.
    fn abandon(&mut self, mut path: Path<T>) {
        self.instruction_sources
            .merge(path.state.memory().instruction_sources());
        while let Some(visit) = path.trace.pop_loop(|_| true) {
            self.close_visit(&path, &visit, None);
        }
    }
}

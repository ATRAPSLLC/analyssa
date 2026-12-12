//! Event logging for the SSA optimization pipeline.
//!
//! Passes record events through an [`EventListener<T>`]; hosts that don't care
//! pass [`NullListener`] to opt out without changing the call site. Hosts that
//! do care use [`EventLog<T>`], a thread-safe append-only collection that
//! itself impls `EventListener<T>`.
//!
//! # Architecture
//!
//! - [`EventKind`] - non-generic enum of event categories.
//! - [`Event<T>`] - a recorded event, parameterized over the host's
//!   `T::MethodRef` so each event can name the method it occurred in.
//! - [`EventListener<T>`] - sink trait; `push` accepts a fully-formed event.
//!   The default `record` method returns an [`EventBuilder`] for the fluent
//!   `events.record(kind).at(...).message(...)` API.
//! - [`NullListener`] - discards every event. Useful when running passes
//!   without observation (unit tests, CI, callers that don't need an event
//!   trace).
//! - [`EventLog<T>`] - concrete listener storing events for later inspection,
//!   summary, and filtering.
//!
//! # Example (analyssa-side, MockTarget)
//!
//! ```rust
//! use analyssa::{events::{EventKind, EventLog, EventListener}, MockTarget};
//!
//! let log: EventLog<MockTarget> = EventLog::new();
//! let method: u32 = 0x06000001;
//!
//! log.record(EventKind::ConstantFolded)
//!     .at(method, 0x42)
//!     .message("42 + 0 = 42");
//!
//! assert!(log.has(EventKind::ConstantFolded));
//! ```

use std::{
    fmt, mem,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use boxcar::{Iter as BoxcarIter, Vec as BoxcarVec};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    budget::{Budget, Exhaustion, WorkBudget},
    target::Target,
};

/// Categories of events that can be logged. Target-agnostic - labels are
/// purely descriptive and carry no host types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventKind {
    /// A string was decrypted and inlined.
    StringDecrypted,
    /// A constant value was decrypted via emulation of a decryptor method.
    ConstantDecrypted,
    /// A constant value was folded/propagated.
    ConstantFolded,
    /// A conditional branch was simplified to unconditional.
    BranchSimplified,
    /// An instruction was removed.
    InstructionRemoved,
    /// A basic block was removed.
    BlockRemoved,
    /// A method call was inlined.
    MethodInlined,
    /// A phi node was simplified.
    PhiSimplified,
    /// An unknown value was resolved to a constant.
    ValueResolved,
    /// A method was marked as dead (unreachable).
    MethodMarkedDead,
    /// Control flow was restructured (e.g., unflattening).
    ControlFlowRestructured,
    /// An opaque predicate was identified and removed.
    OpaquePredicateRemoved,
    /// A copy operation was propagated away.
    CopyPropagated,
    /// An array was decrypted.
    ArrayDecrypted,
    /// An expensive operation was strength-reduced.
    StrengthReduced,
    /// Orphaned variables were removed from the variable table.
    VariablesCompacted,
    /// An encrypted method body was decrypted (anti-tamper).
    MethodBodyDecrypted,
    /// An encrypted resource was decrypted and re-injected (e.g. .NET Reactor
    /// resource encryption).
    ResourceDecrypted,
    /// Anti-tamper protection was removed.
    AntiTamperRemoved,
    /// An obfuscation artifact was removed (method, type, metadata).
    ArtifactRemoved,
    /// Code regeneration completed.
    CodeRegenerated,
    /// A load was replaced by a value already available in memory - forwarded
    /// from a dominating store, or from an earlier redundant load.
    LoadForwarded,
    /// A store was removed because a later store to the same location
    /// overwrote it before any intervening read.
    DeadStoreRemoved,
    /// A load was replaced by the constant the image holds at its address: the
    /// host reports the region read-only, so every read sees the image's bytes.
    ImageLoadFolded,
    /// An analysis ran out of a work budget and answered conservatively. The
    /// message names the budget; the precision lost is recorded rather than
    /// silent.
    BudgetExhausted,
    /// A lowering refused the code it generated for a function, which keeps
    /// its original body. The message says why.
    CodegenRefused,
    /// A pass failed on a function and its change was rolled back: the
    /// function is as it was before the pass. The message says why.
    PassFailed,
    /// A rewrite a pass found could not be applied and was undone: the
    /// function is as it was before that edit, and the pass went on with the
    /// rest. The message names the rewrite and why it was refused.
    EditDeclined,
    /// A loop counter every use of which added one constant was rebased by
    /// it, so its uses read it as themselves.
    InductionRebased,
    /// An output nothing read was removed from an instruction that stays:
    /// the flags beside a value the function still reads.
    OutputRemoved,
}

impl EventKind {
    /// Every kind, in declaration order: [`Self::index`] is a kind's
    /// position here.
    pub const ALL: [Self; 30] = [
        Self::StringDecrypted,
        Self::ConstantDecrypted,
        Self::ConstantFolded,
        Self::BranchSimplified,
        Self::InstructionRemoved,
        Self::BlockRemoved,
        Self::MethodInlined,
        Self::PhiSimplified,
        Self::ValueResolved,
        Self::MethodMarkedDead,
        Self::ControlFlowRestructured,
        Self::OpaquePredicateRemoved,
        Self::CopyPropagated,
        Self::ArrayDecrypted,
        Self::StrengthReduced,
        Self::VariablesCompacted,
        Self::MethodBodyDecrypted,
        Self::ResourceDecrypted,
        Self::AntiTamperRemoved,
        Self::ArtifactRemoved,
        Self::CodeRegenerated,
        Self::LoadForwarded,
        Self::DeadStoreRemoved,
        Self::ImageLoadFolded,
        Self::BudgetExhausted,
        Self::CodegenRefused,
        Self::PassFailed,
        Self::EditDeclined,
        Self::InductionRebased,
        Self::OutputRemoved,
    ];

    /// Returns the kind's position in [`Self::ALL`].
    ///
    /// A kind added to the enum takes the next position here, and its place
    /// at the end of [`Self::ALL`]: the counts an event log keeps by kind
    /// have a place for each kind listed there.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::StringDecrypted => 0,
            Self::ConstantDecrypted => 1,
            Self::ConstantFolded => 2,
            Self::BranchSimplified => 3,
            Self::InstructionRemoved => 4,
            Self::BlockRemoved => 5,
            Self::MethodInlined => 6,
            Self::PhiSimplified => 7,
            Self::ValueResolved => 8,
            Self::MethodMarkedDead => 9,
            Self::ControlFlowRestructured => 10,
            Self::OpaquePredicateRemoved => 11,
            Self::CopyPropagated => 12,
            Self::ArrayDecrypted => 13,
            Self::StrengthReduced => 14,
            Self::VariablesCompacted => 15,
            Self::MethodBodyDecrypted => 16,
            Self::ResourceDecrypted => 17,
            Self::AntiTamperRemoved => 18,
            Self::ArtifactRemoved => 19,
            Self::CodeRegenerated => 20,
            Self::LoadForwarded => 21,
            Self::DeadStoreRemoved => 22,
            Self::ImageLoadFolded => 23,
            Self::BudgetExhausted => 24,
            Self::CodegenRefused => 25,
            Self::PassFailed => 26,
            Self::EditDeclined => 27,
            Self::InductionRebased => 28,
            Self::OutputRemoved => 29,
        }
    }

    /// Returns a human-readable description of this event kind.
    #[must_use]
    pub fn description(&self) -> &'static str {
        match self {
            Self::LoadForwarded => "load forwarded",
            Self::DeadStoreRemoved => "dead store removed",
            Self::ImageLoadFolded => "image load folded",
            Self::BudgetExhausted => "budget exhausted",
            Self::CodegenRefused => "codegen refused",
            Self::PassFailed => "pass failed",
            Self::EditDeclined => "edit declined",
            Self::InductionRebased => "induction rebased",
            Self::OutputRemoved => "output removed",
            Self::StringDecrypted => "string decrypted",
            Self::ConstantDecrypted => "constant decrypted",
            Self::ConstantFolded => "constant folded",
            Self::BranchSimplified => "branch simplified",
            Self::InstructionRemoved => "instruction removed",
            Self::BlockRemoved => "block removed",
            Self::MethodInlined => "method inlined",
            Self::PhiSimplified => "phi simplified",
            Self::ValueResolved => "value resolved",
            Self::MethodMarkedDead => "method marked dead",
            Self::ControlFlowRestructured => "control flow restructured",
            Self::OpaquePredicateRemoved => "opaque predicate removed",
            Self::CopyPropagated => "copy propagated",
            Self::ArrayDecrypted => "array decrypted",
            Self::StrengthReduced => "strength reduced",
            Self::VariablesCompacted => "variables compacted",
            Self::MethodBodyDecrypted => "method body decrypted",
            Self::ResourceDecrypted => "resource decrypted",
            Self::AntiTamperRemoved => "anti-tamper removed",
            Self::ArtifactRemoved => "artifact removed",
            Self::CodeRegenerated => "code regenerated",
        }
    }

    /// Returns `true` if this event represents an actual code transformation.
    ///
    /// Every kind counts as a transformation except [`Self::CodeRegenerated`],
    /// which merely records that output was re-emitted rather than that the IR
    /// changed, and [`Self::CodegenRefused`], [`Self::PassFailed`] and
    /// [`Self::EditDeclined`], which record that something did not happen. Summaries and transformation
    /// counts exclude them so a pure re-serialization is not reported as an
    /// optimization.
    #[must_use]
    pub fn is_transformation(&self) -> bool {
        !matches!(
            self,
            Self::CodeRegenerated | Self::CodegenRefused | Self::PassFailed | Self::EditDeclined
        )
    }
}

impl fmt::Display for EventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.description())
    }
}

/// A single logged event.
#[derive(Debug, Clone)]
pub struct Event<T: Target> {
    /// The type of event.
    pub kind: EventKind,
    /// The method where the event occurred (if applicable).
    pub method: Option<T::MethodRef>,
    /// Location within the method (offset or block ID).
    pub location: Option<usize>,
    /// Human-readable description.
    pub message: String,
    /// Associated pass name (if from a pass).
    pub pass: Option<String>,
}

impl<T: Target> Event<T> {
    /// The event saying an analysis or a rewriting loop ran out of a work
    /// budget, and stopped with the conservative answer.
    ///
    /// # Arguments
    ///
    /// * `method` - The method it ran on, or `None` for a loop over the whole
    ///   program, such as a scheduler's rounds.
    /// * `exhaustion` - Which budget ran out, and by how much.
    #[must_use]
    pub fn exhausted(method: Option<&T::MethodRef>, exhaustion: Exhaustion) -> Self {
        Self {
            kind: EventKind::BudgetExhausted,
            method: method.cloned(),
            location: None,
            message: exhaustion.to_string(),
            pass: None,
        }
    }
}

impl<T: Target> fmt::Display for Event<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.kind, self.message)
    }
}

/// Sink for events recorded by passes. The `push` method accepts a
/// fully-formed event; the default `record` method opens a fluent
/// [`EventBuilder`] that calls `push` on drop.
///
/// `Self: Sized` is required for `record` so trait objects (`&dyn
/// EventListener<T>`) can still receive events via `push` - they just can't
/// open a builder. Concrete listeners use the builder.
pub trait EventListener<T: Target> {
    /// Append an event to this listener.
    fn push(&self, event: Event<T>);

    /// Returns `true` if this listener actually records events.
    ///
    /// Defaults to `true`. Sinks that discard everything (e.g.
    /// [`NullListener`]) override this to `false` so the [`EventBuilder`] can
    /// skip constructing the event and its default message entirely - avoiding
    /// per-event allocation on the hot logging path when no one is observing.
    fn is_enabled(&self) -> bool {
        true
    }

    /// Counts every event recorded so far, by kind.
    ///
    /// Two counts taken around some work tell what it recorded
    /// ([`EventCounts::since`]). Defaults to nothing for sinks that keep no
    /// history: callers treat an empty count as "no detail available" rather
    /// than "nothing happened".
    fn counts(&self) -> EventCounts {
        EventCounts::default()
    }

    /// Open a fluent builder for an event of `kind`. The event is appended
    /// when the builder is dropped, mirroring the legacy `EventLog::record`
    /// API.
    fn record(&self, kind: EventKind) -> EventBuilder<'_, T, Self>
    where
        Self: Sized,
    {
        EventBuilder::new(self, kind)
    }
}

/// No-op listener: every event is silently discarded.
///
/// Used when callers want to run a pass without observation - e.g. unit
/// tests that only check the resulting SSA, or production hosts that don't
/// surface event traces.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullListener;

impl<T: Target> EventListener<T> for NullListener {
    fn push(&self, _event: Event<T>) {}

    fn is_enabled(&self) -> bool {
        false
    }
}

/// Builder for creating events with a fluent API. Created via
/// [`EventListener::record`]. The event is automatically appended to the
/// owning listener when the builder is dropped.
pub struct EventBuilder<'a, T: Target, L: EventListener<T> + ?Sized> {
    listener: &'a L,
    kind: EventKind,
    method: Option<T::MethodRef>,
    location: Option<usize>,
    message: Option<String>,
    pass: Option<String>,
}

impl<'a, T: Target, L: EventListener<T> + ?Sized> EventBuilder<'a, T, L> {
    /// Opens an event of `kind` that is appended to `listener` when the
    /// builder is dropped.
    ///
    /// [`EventListener::record`] opens one on a listener of a known type;
    /// this opens one on any listener, a `&dyn EventListener<T>` included.
    #[must_use]
    pub fn new(listener: &'a L, kind: EventKind) -> Self {
        Self {
            listener,
            kind,
            method: None,
            location: None,
            message: None,
            pass: None,
        }
    }

    /// Sets the method and location where the event occurred. Accepts
    /// anything convertible into `T::MethodRef` so hosts whose metadata uses
    /// a richer wrapper type can pass the underlying ID directly.
    pub fn at(mut self, method: impl Into<T::MethodRef>, location: usize) -> Self {
        self.method = Some(method.into());
        self.location = Some(location);
        self
    }

    /// Sets only the method (for method-level events without specific location).
    pub fn method(mut self, method: impl Into<T::MethodRef>) -> Self {
        self.method = Some(method.into());
        self
    }

    /// Sets the location (for when method is already set or not applicable).
    pub fn location(mut self, location: usize) -> Self {
        self.location = Some(location);
        self
    }

    /// Sets a custom message describing the event.
    pub fn message(mut self, msg: impl Into<String>) -> Self {
        self.message = Some(msg.into());
        self
    }

    /// Associates this event with a specific pass.
    pub fn pass(mut self, pass_name: impl Into<String>) -> Self {
        self.pass = Some(pass_name.into());
        self
    }
}

impl<T: Target, L: EventListener<T> + ?Sized> Drop for EventBuilder<'_, T, L> {
    fn drop(&mut self) {
        // Skip building the event (and its default-message allocation) entirely
        // when the sink discards everything.
        if !self.listener.is_enabled() {
            return;
        }

        let message = self
            .message
            .take()
            .unwrap_or_else(|| self.kind.description().to_string());

        let event = Event {
            kind: self.kind,
            method: self.method.take(),
            location: self.location.take(),
            message,
            pass: self.pass.take(),
        };

        self.listener.push(event);
    }
}

/// How many events of each kind were recorded.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EventCounts {
    /// The events of each kind, by [`EventKind::index`].
    by_kind: [usize; EventKind::ALL.len()],
}

impl EventCounts {
    /// Returns how many events of `kind` were recorded.
    #[must_use]
    pub fn of(&self, kind: EventKind) -> usize {
        self.by_kind.get(kind.index()).copied().unwrap_or(0)
    }

    /// Returns whether no event was recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_kind.iter().all(|count| *count == 0)
    }

    /// Returns the events recorded since `earlier` was counted, by kind.
    #[must_use]
    pub fn since(&self, earlier: &Self) -> Self {
        let mut by_kind = self.by_kind;
        for (count, before) in by_kind.iter_mut().zip(earlier.by_kind) {
            *count = count.saturating_sub(before);
        }
        Self { by_kind }
    }

    /// Returns each kind with at least one event, and its count, in
    /// [`EventKind::ALL`] order.
    pub fn iter(&self) -> impl Iterator<Item = (EventKind, usize)> + '_ {
        EventKind::ALL
            .into_iter()
            .zip(self.by_kind)
            .filter(|(_, count)| *count > 0)
    }
}

/// Concrete event sink storing events for later inspection, summary, and
/// filtering. Thread-safe append: events can be recorded concurrently from
/// multiple threads using shared references (`&self`) thanks to
/// [`boxcar::Vec`].
///
/// The log keeps the events its [`Budget::RetainedEvents`] limit allows, and
/// counts every event, kept or not, by kind: the counts, and the methods
/// events name, stay exact however long the log runs, where only the events
/// themselves stop being kept ([`Self::exhaustion`] says when).
pub struct EventLog<T: Target> {
    /// The events kept, in the order they were given their slots.
    events: BoxcarVec<Event<T>>,
    /// The most events kept.
    retained: usize,
    /// The slots handed out to events pushed: one past `retained` is an
    /// event not kept.
    slots: AtomicUsize,
    /// Every event pushed, by [`EventKind::index`].
    by_kind: [AtomicUsize; EventKind::ALL.len()],
    /// The methods named by events not kept.
    unkept_methods: Mutex<FxHashSet<T::MethodRef>>,
}

impl<T: Target> Default for EventLog<T> {
    fn default() -> Self {
        Self::within(&WorkBudget::DEFAULT)
    }
}

impl<T: Target> fmt::Debug for EventLog<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventLog")
            .field("len", &self.len())
            .field("kept", &self.events.count())
            .finish()
    }
}

impl<T: Target> Clone for EventLog<T> {
    fn clone(&self) -> Self {
        let events = BoxcarVec::new();
        for (_, event) in &self.events {
            events.push(event.clone());
        }
        Self {
            events,
            retained: self.retained,
            slots: AtomicUsize::new(self.slots.load(Ordering::Relaxed)),
            by_kind: self
                .by_kind
                .each_ref()
                .map(|count| AtomicUsize::new(count.load(Ordering::Relaxed))),
            unkept_methods: Mutex::new(self.unkept_methods_now()),
        }
    }
}

impl<T: Target> EventListener<T> for EventLog<T> {
    fn push(&self, event: Event<T>) {
        if let Some(count) = self.by_kind.get(event.kind.index()) {
            count.fetch_add(1, Ordering::Relaxed);
        }
        let slot = self.slots.fetch_add(1, Ordering::Relaxed);
        if slot < self.retained {
            self.events.push(event);
        } else if let Some(method) = event.method {
            self.unkept_methods
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(method);
        }
    }

    fn counts(&self) -> EventCounts {
        Self::counts(self)
    }
}

impl<T: Target> EventLog<T> {
    /// Creates an empty event log, keeping as many events as the default
    /// budget's [`Budget::RetainedEvents`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty event log, keeping as many events as `budget`'s
    /// [`Budget::RetainedEvents`].
    #[must_use]
    pub fn within(budget: &WorkBudget) -> Self {
        Self::keeping(budget.limit(Budget::RetainedEvents))
    }

    /// An empty log keeping at most `retained` events.
    fn keeping(retained: usize) -> Self {
        Self {
            events: BoxcarVec::new(),
            retained,
            slots: AtomicUsize::new(0),
            by_kind: [const { AtomicUsize::new(0) }; EventKind::ALL.len()],
            unkept_methods: Mutex::new(FxHashSet::default()),
        }
    }

    /// Open a fluent builder for an event of `kind`. Mirrors
    /// [`EventListener::record`] as an inherent method so callers don't have
    /// to import the trait. The event is appended when the builder is
    /// dropped.
    pub fn record(&self, kind: EventKind) -> EventBuilder<'_, T, Self> {
        EventBuilder::new(self, kind)
    }

    /// Returns true if no events have been logged.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the total number of events logged, kept or not.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_kind.iter().fold(0usize, |total, count| {
            total.saturating_add(count.load(Ordering::Relaxed))
        })
    }

    /// Returns the [`Budget::RetainedEvents`] exhaustion once an event was
    /// logged and not kept: the events kept as its limit, and the events
    /// logged as its demand.
    #[must_use]
    pub fn exhaustion(&self) -> Option<Exhaustion> {
        let exhaustion = Exhaustion {
            budget: Budget::RetainedEvents,
            limit: self.events.count(),
            demand: self.len(),
        };
        exhaustion.is_exhausted().then_some(exhaustion)
    }

    /// Moves every event of `other` into this log, counted, and kept as far
    /// as this log keeps events.
    ///
    /// The events `other` counted but did not keep are counted here too,
    /// with the methods they named.
    pub fn merge(&self, other: EventLog<T>) {
        let EventLog {
            events,
            by_kind,
            unkept_methods,
            ..
        } = other;
        // What `other` counted and did not keep, by kind: its counts less
        // the events it kept.
        let mut unkept = by_kind.map(AtomicUsize::into_inner);
        for event in events {
            if let Some(count) = unkept.get_mut(event.kind.index()) {
                *count = count.saturating_sub(1);
            }
            self.push(event);
        }
        for (count, more) in self.by_kind.iter().zip(unkept) {
            count.fetch_add(more, Ordering::Relaxed);
        }
        let unkept_methods = unkept_methods
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if !unkept_methods.is_empty() {
            self.unkept_methods
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend(unkept_methods);
        }
    }

    /// Returns true if any event of the given kind was logged.
    #[must_use]
    pub fn has(&self, kind: EventKind) -> bool {
        self.count_kind(kind) > 0
    }

    /// Returns true if any event of the given kinds was logged.
    #[must_use]
    pub fn has_any(&self, kinds: &[EventKind]) -> bool {
        kinds.iter().any(|kind| self.has(*kind))
    }

    /// Counts the events of the given kind logged, kept or not.
    #[must_use]
    pub fn count_kind(&self, kind: EventKind) -> usize {
        self.by_kind
            .get(kind.index())
            .map_or(0, |count| count.load(Ordering::Relaxed))
    }

    /// Counts every event logged, kept or not, by kind.
    #[must_use]
    pub fn counts(&self) -> EventCounts {
        EventCounts {
            by_kind: self
                .by_kind
                .each_ref()
                .map(|count| count.load(Ordering::Relaxed)),
        }
    }

    /// Returns an iterator over the events kept.
    pub fn iter(&self) -> impl Iterator<Item = &Event<T>> {
        self.events.iter().map(|(_, e)| e)
    }

    /// Returns an iterator over the events kept of a specific kind.
    pub fn filter_kind(&self, kind: EventKind) -> impl Iterator<Item = &Event<T>> + '_ {
        self.events
            .iter()
            .filter_map(move |(_, e)| if e.kind == kind { Some(e) } else { None })
    }

    /// Takes every event out of this log, leaving it empty, with its limit.
    #[must_use]
    pub fn take(&mut self) -> EventLog<T> {
        mem::replace(self, Self::keeping(self.retained))
    }

    /// Consumes the log and returns the events it kept, moving them out
    /// instead of cloning.
    #[must_use]
    pub fn into_events(self) -> Vec<Event<T>> {
        self.events.into_iter().collect()
    }

    /// Returns an iterator over the events kept for a specific method.
    pub fn filter_method<'a>(
        &'a self,
        method: &'a T::MethodRef,
    ) -> impl Iterator<Item = &'a Event<T>> + 'a {
        self.events.iter().filter_map(move |(_, e)| {
            if e.method.as_ref() == Some(method) {
                Some(e)
            } else {
                None
            }
        })
    }

    /// Returns an iterator over the transformation events kept.
    pub fn transformations(&self) -> impl Iterator<Item = &Event<T>> + '_ {
        self.events.iter().filter_map(|(_, e)| {
            if e.kind.is_transformation() {
                Some(e)
            } else {
                None
            }
        })
    }

    /// Counts every event logged, kept or not, grouped by kind.
    #[must_use]
    pub fn count_by_kind(&self) -> FxHashMap<EventKind, usize> {
        self.counts().iter().collect()
    }

    /// Returns the number of transformation events logged, kept or not.
    #[must_use]
    pub fn transformation_count(&self) -> usize {
        self.counts()
            .iter()
            .filter(|(kind, _)| kind.is_transformation())
            .fold(0usize, |total, (_, count)| total.saturating_add(count))
    }

    /// Returns the number of distinct methods events named, kept or not.
    #[must_use]
    pub fn methods_affected(&self) -> usize {
        let mut methods = self.unkept_methods_now();
        methods.extend(self.events.iter().filter_map(|(_, e)| e.method.clone()));
        methods.len()
    }

    /// The methods named by events not kept, as they stand.
    fn unkept_methods_now(&self) -> FxHashSet<T::MethodRef> {
        self.unkept_methods
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Generates a human-readable summary of all events.
    ///
    /// Reports `"no events"` for an empty log; otherwise joins one
    /// `"<count> <description>"` fragment per transformation kind, sorted for a
    /// stable ordering. A log containing only non-transformation events (e.g.
    /// [`EventKind::CodeRegenerated`]) collapses to `"<n> events"`.
    ///
    /// # Returns
    ///
    /// A single-line, comma-separated summary of the transformation events.
    #[must_use]
    pub fn summary(&self) -> String {
        if self.is_empty() {
            return "no events".to_string();
        }

        let counts = self.count_by_kind();

        let mut parts: Vec<String> = counts
            .iter()
            .filter(|(k, _)| k.is_transformation())
            .map(|(kind, count)| format!("{} {}", count, kind.description()))
            .collect();

        if parts.is_empty() {
            return format!("{} events", self.len());
        }

        parts.sort();
        parts.join(", ")
    }
}

/// Iterator wrapper for [`EventLog`] that yields `&Event<T>`.
pub struct EventLogIter<'a, T: Target> {
    inner: BoxcarIter<'a, Event<T>>,
}

impl<'a, T: Target> Iterator for EventLogIter<'a, T> {
    type Item = &'a Event<T>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|(_, e)| e)
    }
}

impl<'a, T: Target> IntoIterator for &'a EventLog<T> {
    type Item = &'a Event<T>;
    type IntoIter = EventLogIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        EventLogIter {
            inner: self.events.iter(),
        }
    }
}

impl<T: Target> Extend<Event<T>> for EventLog<T> {
    fn extend<I: IntoIterator<Item = Event<T>>>(&mut self, iter: I) {
        for event in iter {
            self.push(event);
        }
    }
}

impl<T: Target> FromIterator<Event<T>> for EventLog<T> {
    fn from_iter<I: IntoIterator<Item = Event<T>>>(iter: I) -> Self {
        let log = Self::new();
        for event in iter {
            log.push(event);
        }
        log
    }
}

/// Statistics derived from an [`EventLog`]. Counts are by [`EventKind`] and
/// independent of `T`, so this struct is not generic.
#[derive(Debug, Clone, Default)]
pub struct DerivedStats {
    /// Number of methods that had any transformations.
    pub methods_transformed: usize,
    /// Number of strings decrypted.
    pub strings_decrypted: usize,
    /// Number of arrays decrypted.
    pub arrays_decrypted: usize,
    /// Number of constants folded.
    pub constants_folded: usize,
    /// Number of constants decrypted.
    pub constants_decrypted: usize,
    /// Number of instructions removed.
    pub instructions_removed: usize,
    /// Number of blocks removed.
    pub blocks_removed: usize,
    /// Number of branches simplified.
    pub branches_simplified: usize,
    /// Number of opaque predicates removed.
    pub opaque_predicates_removed: usize,
    /// Number of methods inlined.
    pub methods_inlined: usize,
    /// Number of methods marked dead.
    pub methods_marked_dead: usize,
    /// Number of methods with code regenerated.
    pub methods_regenerated: usize,
    /// Number of artifacts removed (methods, types, metadata).
    pub artifacts_removed: usize,
    /// Number of loads replaced by an already-available value.
    pub loads_forwarded: usize,
    /// Number of dead stores removed.
    pub dead_stores_removed: usize,
    /// Number of loads folded to the constant the image holds.
    pub image_loads_folded: usize,
    /// Number of times an analysis ran out of a work budget.
    pub budgets_exhausted: usize,
    /// Number of pass iterations.
    pub iterations: usize,
    /// Processing time.
    pub total_time: Duration,
}

impl DerivedStats {
    /// Computes statistics from an event log.
    ///
    /// Tallies the log once via [`EventLog::count_by_kind`] and maps each
    /// [`EventKind`] onto its named counter, plus [`EventLog::methods_affected`]
    /// for the distinct-method count. Timing and iteration count cannot be
    /// derived from events, so they are left zero here and filled in by the
    /// caller through [`Self::with_time`] and [`Self::with_iterations`].
    ///
    /// # Arguments
    ///
    /// * `log` - The event log to summarize.
    ///
    /// # Returns
    ///
    /// A [`DerivedStats`] with per-kind counters populated and timing and
    /// iterations left at their defaults.
    #[must_use]
    pub fn from_log<T: Target>(log: &EventLog<T>) -> Self {
        let counts = log.count_by_kind();
        let get = |kind: EventKind| counts.get(&kind).copied().unwrap_or(0);

        Self {
            methods_transformed: log.methods_affected(),
            strings_decrypted: get(EventKind::StringDecrypted),
            arrays_decrypted: get(EventKind::ArrayDecrypted),
            constants_folded: get(EventKind::ConstantFolded),
            constants_decrypted: get(EventKind::ConstantDecrypted),
            instructions_removed: get(EventKind::InstructionRemoved),
            blocks_removed: get(EventKind::BlockRemoved),
            branches_simplified: get(EventKind::BranchSimplified),
            opaque_predicates_removed: get(EventKind::OpaquePredicateRemoved),
            methods_inlined: get(EventKind::MethodInlined),
            methods_marked_dead: get(EventKind::MethodMarkedDead),
            methods_regenerated: get(EventKind::CodeRegenerated),
            artifacts_removed: get(EventKind::ArtifactRemoved),
            loads_forwarded: get(EventKind::LoadForwarded),
            dead_stores_removed: get(EventKind::DeadStoreRemoved),
            image_loads_folded: get(EventKind::ImageLoadFolded),
            budgets_exhausted: get(EventKind::BudgetExhausted),
            iterations: 0,
            total_time: Duration::ZERO,
        }
    }

    /// Sets the total processing time.
    #[must_use]
    pub fn with_time(mut self, time: Duration) -> Self {
        self.total_time = time;
        self
    }

    /// Sets the number of iterations.
    #[must_use]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Generates a human-readable summary of these statistics.
    ///
    /// Emits one comma-separated fragment per non-zero counter (zero counters
    /// are omitted so the line stays terse), falling back to
    /// `"no transformations"` when every counter is zero. When timing was
    /// recorded, the elapsed duration and iteration count are appended.
    ///
    /// # Returns
    ///
    /// A single-line description such as `"3 methods, 2 strings decrypted"`,
    /// optionally suffixed with timing.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();

        if self.methods_transformed > 0 {
            parts.push(format!("{} methods", self.methods_transformed));
        }

        if self.strings_decrypted > 0 {
            parts.push(format!("{} strings decrypted", self.strings_decrypted));
        }
        if self.arrays_decrypted > 0 {
            parts.push(format!("{} arrays decrypted", self.arrays_decrypted));
        }
        if self.constants_decrypted > 0 {
            parts.push(format!("{} constants decrypted", self.constants_decrypted));
        }

        if self.constants_folded > 0 {
            parts.push(format!("{} constants folded", self.constants_folded));
        }
        if self.instructions_removed > 0 {
            parts.push(format!(
                "{} instructions removed",
                self.instructions_removed
            ));
        }
        if self.blocks_removed > 0 {
            parts.push(format!("{} blocks removed", self.blocks_removed));
        }
        if self.branches_simplified > 0 {
            parts.push(format!("{} branches simplified", self.branches_simplified));
        }
        if self.methods_inlined > 0 {
            parts.push(format!("{} inlined", self.methods_inlined));
        }
        if self.opaque_predicates_removed > 0 {
            parts.push(format!(
                "{} opaque predicates",
                self.opaque_predicates_removed
            ));
        }

        if self.methods_marked_dead > 0 {
            parts.push(format!("{} dead methods", self.methods_marked_dead));
        }
        if self.methods_regenerated > 0 {
            parts.push(format!("{} regenerated", self.methods_regenerated));
        }
        if self.artifacts_removed > 0 {
            parts.push(format!("{} artifacts removed", self.artifacts_removed));
        }

        let stats = if parts.is_empty() {
            "no transformations".to_string()
        } else {
            parts.join(", ")
        };

        if self.total_time.as_millis() > 0 {
            format!(
                "{} in {:?} ({} iterations)",
                stats, self.total_time, self.iterations
            )
        } else {
            stats
        }
    }
}

impl fmt::Display for DerivedStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary())
    }
}

/// Truncates a string for display, adding an ellipsis if it exceeds `max_len`.
///
/// Strings within the limit are returned unchanged. Longer strings are cut to
/// leave room for a trailing `"..."` (three bytes of the budget are reserved),
/// and the cut is snapped back to the nearest UTF-8 character boundary so a
/// multi-byte character is never split. The result therefore stays within
/// `max_len` bytes whenever `max_len` is at least 3.
///
/// # Arguments
///
/// * `s` - The string to truncate.
/// * `max_len` - Maximum byte length of the returned string.
///
/// # Returns
///
/// `s` unchanged when it fits, otherwise a truncated copy ending in `"..."`.
#[must_use]
pub fn truncate_string(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        let end = max_len.saturating_sub(3);
        let split = s
            .char_indices()
            .map(|(i, _)| i)
            .take_while(|&i| i <= end)
            .last()
            .unwrap_or(0);
        format!("{}...", &s[..split])
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, thread};

    use super::*;
    use crate::{target::TargetTypes, testing::MockTarget};

    type Method = <MockTarget as TargetTypes>::MethodRef;

    fn method(id: u32) -> Method {
        id
    }

    /// A fresh log reports empty, zero length, and no recorded kinds.
    #[test]
    fn empty_log() {
        let log: EventLog<MockTarget> = EventLog::new();
        assert!(log.is_empty());
        assert_eq!(log.len(), 0);
        assert!(!log.has(EventKind::StringDecrypted));
    }

    /// A recorded event preserves its kind, method, location, and message.
    #[test]
    fn record_event() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::StringDecrypted)
            .at(m, 0x10)
            .message("decrypted: \"hello\"");

        assert!(!log.is_empty());
        assert_eq!(log.len(), 1);
        assert!(log.has(EventKind::StringDecrypted));

        let event = log.iter().next().unwrap();
        assert_eq!(event.method, Some(m));
        assert_eq!(event.location, Some(0x10));
        assert_eq!(event.message, "decrypted: \"hello\"");
    }

    /// Recording through a `NullListener` neither panics nor observes anything.
    #[test]
    fn null_listener_discards() {
        let listener = NullListener;
        let m = method(0x06000001);

        EventListener::<MockTarget>::record(&listener, EventKind::StringDecrypted)
            .at(m, 0x10)
            .message("dropped on the floor");

        // No public observation surface - the test is that nothing panics
        // and the listener compiles.
    }

    /// Independent events accumulate and each recorded kind is queryable.
    #[test]
    fn multiple_events() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::StringDecrypted)
            .at(m, 0x10)
            .message("first");
        log.record(EventKind::ConstantFolded)
            .at(m, 0x20)
            .message("second");

        assert_eq!(log.len(), 2);
        assert!(log.has(EventKind::StringDecrypted));
        assert!(log.has(EventKind::ConstantFolded));
        assert!(!log.has(EventKind::BlockRemoved));
    }

    /// `has_any` matches when any of the queried kinds is present.
    #[test]
    fn has_any() {
        let log: EventLog<MockTarget> = EventLog::new();
        log.record(EventKind::StringDecrypted)
            .at(method(0x06000001), 0x10);

        assert!(log.has_any(&[EventKind::StringDecrypted, EventKind::ArrayDecrypted]));
        assert!(!log.has_any(&[EventKind::BlockRemoved, EventKind::MethodInlined]));
    }

    /// `merge` appends another log's events into this one.
    #[test]
    fn merge() {
        let log1: EventLog<MockTarget> = EventLog::new();
        let log2: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log1.record(EventKind::StringDecrypted).at(m, 0x10);
        log2.record(EventKind::ConstantFolded).at(m, 0x20);

        log1.merge(log2);

        assert_eq!(log1.len(), 2);
        assert!(log1.has(EventKind::StringDecrypted));
        assert!(log1.has(EventKind::ConstantFolded));
    }

    /// `summary` counts and pluralizes each transformation kind.
    #[test]
    fn summary() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::StringDecrypted).at(m, 0x10);
        log.record(EventKind::StringDecrypted).at(m, 0x20);
        log.record(EventKind::ConstantFolded).at(m, 0x30);

        let summary = log.summary();
        assert!(summary.contains("2 string decrypted"));
        assert!(summary.contains("1 constant folded"));
    }

    /// `count_by_kind` tallies events per kind and omits absent kinds.
    #[test]
    fn count_by_kind() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::StringDecrypted).at(m, 0x10);
        log.record(EventKind::StringDecrypted).at(m, 0x20);
        log.record(EventKind::ConstantFolded).at(m, 0x30);

        let counts = log.count_by_kind();
        assert_eq!(counts.get(&EventKind::StringDecrypted), Some(&2));
        assert_eq!(counts.get(&EventKind::ConstantFolded), Some(&1));
        assert_eq!(counts.get(&EventKind::BlockRemoved), None);
    }

    /// **Two counts tell what was logged between them.**
    #[test]
    fn counts_since_an_earlier_count_are_what_was_logged_between() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::StringDecrypted).at(m, 0x10);
        log.record(EventKind::StringDecrypted).at(m, 0x20);

        let before = log.counts();

        log.record(EventKind::ConstantFolded).at(m, 0x30);
        log.record(EventKind::ConstantFolded).at(m, 0x40);
        log.record(EventKind::StringDecrypted).at(m, 0x50);

        let between = log.counts().since(&before);
        assert_eq!(between.of(EventKind::ConstantFolded), 2);
        assert_eq!(between.of(EventKind::StringDecrypted), 1);
        assert_eq!(between.of(EventKind::BlockRemoved), 0);
        assert_eq!(
            between.iter().collect::<Vec<_>>(),
            [
                (EventKind::StringDecrypted, 1),
                (EventKind::ConstantFolded, 2)
            ]
        );

        let all = log.counts().since(&EventCounts::default());
        assert_eq!(all.of(EventKind::StringDecrypted), 3);
        assert_eq!(all.of(EventKind::ConstantFolded), 2);
    }

    /// **A log past what it keeps still counts every event by kind, and the
    /// methods they name.** Of five events across three methods, a log
    /// keeping two keeps the first two, and says it ran out.
    #[test]
    fn a_log_past_what_it_keeps_counts_every_event_by_kind() {
        let budget = WorkBudget::DEFAULT.with_limit(Budget::RetainedEvents, 2);
        let log: EventLog<MockTarget> = EventLog::within(&budget);
        log.record(EventKind::StringDecrypted).at(method(1), 0x10);
        log.record(EventKind::ConstantFolded).at(method(1), 0x20);
        log.record(EventKind::ConstantFolded).at(method(2), 0x30);
        log.record(EventKind::BlockRemoved).at(method(3), 0x40);
        log.record(EventKind::ConstantFolded).at(method(2), 0x50);

        assert_eq!(log.len(), 5);
        assert_eq!(log.iter().count(), 2, "the first two are kept");
        assert_eq!(log.count_kind(EventKind::ConstantFolded), 3);
        assert_eq!(log.count_kind(EventKind::BlockRemoved), 1);
        assert_eq!(log.transformation_count(), 5);
        assert_eq!(log.methods_affected(), 3);
        assert_eq!(
            log.exhaustion(),
            Some(Exhaustion {
                budget: Budget::RetainedEvents,
                limit: 2,
                demand: 5,
            })
        );
        let stats = DerivedStats::from_log(&log);
        assert_eq!(stats.constants_folded, 3);
        assert_eq!(stats.methods_transformed, 3);
    }

    /// **A log within what it keeps has run out of nothing.**
    #[test]
    fn a_log_within_what_it_keeps_has_no_exhaustion() {
        let log: EventLog<MockTarget> = EventLog::new();
        log.record(EventKind::StringDecrypted).at(method(1), 0x10);
        assert_eq!(log.exhaustion(), None);
        assert_eq!(log.iter().count(), 1);
    }

    /// **Merging a log that kept only part of its events carries what it
    /// counted.** The two it kept are moved, the one it did not is counted
    /// with the method it named.
    #[test]
    fn merging_a_log_that_kept_part_carries_what_it_counted() {
        let budget = WorkBudget::DEFAULT.with_limit(Budget::RetainedEvents, 2);
        let partial: EventLog<MockTarget> = EventLog::within(&budget);
        partial
            .record(EventKind::StringDecrypted)
            .at(method(1), 0x10);
        partial
            .record(EventKind::ConstantFolded)
            .at(method(1), 0x20);
        partial
            .record(EventKind::ConstantFolded)
            .at(method(7), 0x30);

        let log: EventLog<MockTarget> = EventLog::new();
        log.record(EventKind::BlockRemoved).at(method(2), 0x40);
        log.merge(partial);

        assert_eq!(log.len(), 4);
        assert_eq!(log.iter().count(), 3);
        assert_eq!(log.count_kind(EventKind::ConstantFolded), 2);
        assert_eq!(log.count_kind(EventKind::StringDecrypted), 1);
        assert_eq!(log.methods_affected(), 3);
    }

    /// **Taking a log's events leaves it empty, keeping as many as before.**
    #[test]
    fn taking_the_events_leaves_the_log_empty_with_its_limit() {
        let budget = WorkBudget::DEFAULT.with_limit(Budget::RetainedEvents, 1);
        let mut log: EventLog<MockTarget> = EventLog::within(&budget);
        log.record(EventKind::StringDecrypted).at(method(1), 0x10);
        log.record(EventKind::StringDecrypted).at(method(1), 0x20);

        let taken = log.take();
        assert_eq!(taken.len(), 2);
        assert_eq!(taken.iter().count(), 1);
        assert!(log.is_empty());
        assert_eq!(log.methods_affected(), 0);

        log.record(EventKind::ConstantFolded).at(method(2), 0x30);
        log.record(EventKind::ConstantFolded).at(method(2), 0x40);
        assert_eq!(log.iter().count(), 1, "the limit stays");
        assert_eq!(log.len(), 2);
    }

    /// **Each kind's index is its position among all kinds.**
    #[test]
    fn each_kind_is_indexed_by_its_position() {
        for (position, kind) in EventKind::ALL.into_iter().enumerate() {
            assert_eq!(kind.index(), position, "{kind:?}");
        }
    }

    /// `DerivedStats::from_log` counts distinct methods and per-kind totals.
    #[test]
    fn derived_stats() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m1 = method(0x06000001);
        let m2 = method(0x06000002);

        log.record(EventKind::StringDecrypted).at(m1, 0x10);
        log.record(EventKind::StringDecrypted).at(m2, 0x20);
        log.record(EventKind::ConstantFolded).at(m1, 0x30);

        let stats = DerivedStats::from_log(&log);
        assert_eq!(stats.methods_transformed, 2);
        assert_eq!(stats.strings_decrypted, 2);
        assert_eq!(stats.constants_folded, 1);
    }

    /// `filter_method` yields only events for the given method.
    #[test]
    fn filter_methods() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m1 = method(0x06000001);
        let m2 = method(0x06000002);

        log.record(EventKind::StringDecrypted).at(m1, 0x10);
        log.record(EventKind::ConstantFolded).at(m2, 0x20);
        log.record(EventKind::BlockRemoved).at(m1, 0x30);

        let m1_events: Vec<_> = log.filter_method(&m1).collect();
        assert_eq!(m1_events.len(), 2);
    }

    /// `transformations` yields the transformation events, skipping the rest.
    #[test]
    fn transformations_filter() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::StringDecrypted).at(m, 0x10);
        log.record(EventKind::BlockRemoved).at(m, 0x20);

        let transformations: Vec<_> = log.transformations().collect();
        assert_eq!(transformations.len(), 2);
    }

    /// The builder records an associated pass name on the event.
    #[test]
    fn event_with_pass() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::ConstantFolded)
            .at(m, 0x10)
            .pass("ConstantFolding")
            .message("42 + 0 → 42");

        let event = log.iter().next().unwrap();
        assert_eq!(event.pass.as_deref(), Some("ConstantFolding"));
    }

    /// An event with no explicit message falls back to the kind description.
    #[test]
    fn default_message() {
        let log: EventLog<MockTarget> = EventLog::new();
        let m = method(0x06000001);

        log.record(EventKind::StringDecrypted).at(m, 0x10);

        let event = log.iter().next().unwrap();
        assert_eq!(event.message, "string decrypted");
    }

    /// Concurrent recording from multiple threads loses no events.
    #[test]
    fn thread_safe_append() {
        let log: Arc<EventLog<MockTarget>> = Arc::new(EventLog::new());
        let mut handles = vec![];

        for i in 0..4u32 {
            let log_clone = Arc::clone(&log);
            handles.push(thread::spawn(move || {
                for j in 0..100u32 {
                    let m = method(
                        0x06000000u32
                            .saturating_add(i.saturating_mul(100))
                            .saturating_add(j),
                    );
                    log_clone
                        .record(EventKind::StringDecrypted)
                        .at(m, j as usize)
                        .message(format!("thread {i} event {j}"));
                }
            }));
        }

        for handle in handles {
            handle.join().unwrap();
        }

        assert_eq!(log.len(), 400);
    }

    /// `into_events` moves events out by value, preserving their order.
    #[test]
    fn into_events_moves_without_cloning() {
        let log: EventLog<MockTarget> = EventLog::new();
        log.record(EventKind::StringDecrypted)
            .at(method(0x0600_0001), 0)
            .message("a");
        log.record(EventKind::ConstantFolded)
            .at(method(0x0600_0002), 1)
            .message("b");
        let events = log.into_events();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].kind, EventKind::StringDecrypted);
        assert_eq!(events[1].kind, EventKind::ConstantFolded);
    }

    /// `NullListener` reports disabled and drops records without panicking.
    #[test]
    fn null_listener_is_disabled() {
        let null = NullListener;
        assert!(!EventListener::<MockTarget>::is_enabled(&null));
        // Recording through a disabled listener must not panic and yields nothing.
        EventListener::<MockTarget>::record(&null, EventKind::StringDecrypted)
            .at(method(0x0600_0003), 0)
            .message("ignored");
    }

    /// Strings within the limit pass through `truncate_string` unchanged.
    #[test]
    fn truncate_string_short() {
        assert_eq!(truncate_string("hi", 10), "hi");
    }

    /// Over-length strings are truncated with an ellipsis, staying within budget.
    #[test]
    fn truncate_string_long() {
        let result = truncate_string("hello world", 8);
        assert!(result.ends_with("..."));
        assert!(result.len() <= 8);
    }
}

//! The analyses a function keeps between questions.
//!
//! Every derived fact of a function lives in the one [`AnalysisStore`] the
//! function owns and shares with its copies. An [`Analysis`] states what it
//! keeps (one answer, or a table it fills question by question), what
//! besides the function its answers depend on (its key), and which parts of
//! the function it reads ([`PartSet`]): its answers are kept under the
//! stamps of those parts and its key, and hold while both stand, whatever
//! happens to the function's other parts.
//!
//! The store keeps, for each analysis, the answers of one state of the parts
//! it reads, under as many keys as are asked of that state: asked of another
//! state, it starts over. A function's copies share the store, so a copy at
//! the same state reads what the function found, and the function what the
//! copy did.
//!
//! A large answer a reader uses for a while (a points-to relation, a memory
//! SSA) is shared, not owned: a reader that wants it for longer than one
//! question, a pass environment for its run, holds it ([`Held`]), and the
//! store shares it while some holder does ([`AnalysisStore::shared`]). A
//! holder that lets an answer go takes the store's entry with it where no
//! other holder holds the answer, so every reader shares the one answer,
//! none outlives its use, and nothing of it stays behind in the function.
//!
//! A structural answer every pass of a run reads again (the edges between the
//! blocks, the dominator tree) is kept while a run over the function is open
//! ([`AnalysisStore::run`]), and let go when the last run ends: a function
//! waiting for its next run keeps none of it.

use std::{
    any::{Any, TypeId},
    fmt, mem,
    sync::{
        Arc, Mutex, PoisonError, RwLock, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

use rustc_hash::FxHashMap;

use crate::ir::function::{FunctionState, PartSet, ReadState};

/// An analysis a function keeps: what it keeps, under what key, and which
/// parts of the function its answers read.
///
/// Implemented by a marker type per analysis; the store tells analyses
/// apart by that type.
pub trait Analysis: 'static {
    /// What the function keeps of the analysis: one answer, or a table of
    /// answers filled question by question.
    type Kept: Default + Send + 'static;
    /// What besides the function the answers depend on: the pointer width
    /// addresses are read at, the machine, the context's key, or, for
    /// answers that hold whatever the function is, all they depend on.
    type Key: PartialEq + Send + 'static;
    /// The parts of the function the answers read.
    const READS: PartSet;
    /// Whether the answers are kept only while a run over the function is
    /// open ([`AnalysisStore::run`]): a large structural answer every pass of
    /// a run reads again, which a function waiting for its next run keeps
    /// none of.
    const DURING_RUNS: bool = false;

    /// Whether `kept` still answers: an answer the store shares only while
    /// some holder holds it ([`AnalysisStore::shared`]) answers nothing once
    /// none does, and the store lets it go.
    fn holds(kept: &Self::Kept) -> bool {
        let _ = kept;
        true
    }
}

/// The analyses one function keeps, shared by the function and its copies
/// ([`Clone`]).
#[derive(Clone, Default)]
pub struct AnalysisStore {
    /// The slots and the runs open over the function, shared by its copies.
    inner: Arc<Inner>,
}

/// What the function and its copies share ([`AnalysisStore`]).
#[derive(Default)]
struct Inner {
    /// Each analysis's slot, by its marker type. Read-locked on the hot lookup
    /// path; write-locked only when registering or removing a slot.
    slots: RwLock<Slots>,
    /// How many runs over the function are open ([`AnalysisStore::run`]).
    runs: AtomicUsize,
}

/// The slots of a store, and which of them are kept during runs only.
#[derive(Default)]
struct Slots {
    /// Each analysis's slot, by its marker type.
    by_kind: FxHashMap<TypeId, Arc<dyn Any + Send + Sync>>,
    /// The analyses kept during runs only that have a slot.
    during_runs: Vec<RunKept>,
}

/// An analysis kept during runs only ([`Analysis::DURING_RUNS`]) that has a
/// slot, and what lets its answers go when the last run ends.
struct RunKept {
    /// The analysis's marker type.
    kind: TypeId,
    /// Lets its answers go ([`AnalysisStore::end_run`]).
    end: fn(&AnalysisStore),
}

/// A run over a function, its passes one after another
/// ([`AnalysisStore::run`]): while one is open, the analyses kept during
/// runs ([`Analysis::DURING_RUNS`]) are kept, and when the last one ends
/// they are let go.
#[must_use = "the run ends when this is dropped"]
pub struct Run {
    /// The store of the function the run is over.
    store: AnalysisStore,
}

impl Drop for Run {
    fn drop(&mut self) {
        if self.store.inner.runs.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.store.end_runs();
        }
    }
}

impl fmt::Debug for Run {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Run").finish_non_exhaustive()
    }
}

/// One analysis's answers ([`Answers`]), behind the lock its readers take.
///
/// Keeps a 2-slot LRU (`[most_recent, previous]`) so a speculative edit that
/// evaluates an analysis and then rolls back to its pre-edit snapshot does not
/// evict the snapshot's cached answers.
struct Slot<A: Analysis> {
    /// The answers of up to two recent states, most recent at index 0.
    kept: Mutex<[Option<Answers<A>>; 2]>,
}

/// The answers an analysis keeps of one state of the parts it reads.
struct Answers<A: Analysis> {
    /// The state of the parts read.
    state: ReadState,
    /// The answers under each key asked.
    by_key: Vec<(A::Key, A::Kept)>,
}

impl AnalysisStore {
    /// `read` over the answers `A` keeps of `state` under `key`: those kept
    /// where the parts `A` reads are as they were and `key` was asked
    /// before, else answers started from nothing and kept from here on.
    ///
    /// The analysis's slot is held while `read` runs, so `read` may ask
    /// other analyses of the store but not `A` again. Where a reader of the
    /// slot failed holding it, nothing kept is trusted: `read` runs over
    /// answers started from nothing, and nothing it finds is kept.
    pub fn read<A: Analysis, R>(
        &self,
        state: FunctionState,
        key: A::Key,
        read: impl FnOnce(&mut A::Kept) -> R,
    ) -> R {
        if !self.keeps::<A>() {
            return read(&mut A::Kept::default());
        }
        let Some(slot) = self.slot::<A>() else {
            return read(&mut A::Kept::default());
        };
        let Ok(mut kept) = slot.kept.lock() else {
            return read(&mut A::Kept::default());
        };
        // Asked again under the slot's lock: the end of the last run lets
        // the slot go under the same lock ([`Self::end_run`]).
        if !self.keeps::<A>() {
            *kept = [None, None];
            return read(&mut A::Kept::default());
        }
        let at = state.read(A::READS);
        // Locate `at` in the 2-slot LRU and promote it to `most_recent`, or
        // shift `most_recent` -> `previous` and allocate a fresh `Answers`.
        let [most_recent, previous] = &mut *kept;
        if most_recent.as_ref().is_some_and(|held| held.state == at) {
            // Already most recent.
        } else if previous.as_ref().is_some_and(|held| held.state == at) {
            mem::swap(most_recent, previous);
        } else {
            *previous = most_recent.take();
            *most_recent = Some(Answers {
                state: at,
                by_key: Vec::new(),
            });
        }
        let answers = match most_recent.as_mut() {
            Some(entry) => &mut entry.by_key,
            None => return read(&mut A::Kept::default()),
        };
        answers.retain(|(_, kept)| A::holds(kept));
        let index = answers
            .iter()
            .position(|(asked, _)| *asked == key)
            .unwrap_or_else(|| {
                answers.push((key, A::Kept::default()));
                answers.len().saturating_sub(1)
            });
        match answers.get_mut(index) {
            Some((_, kept)) => read(kept),
            None => read(&mut A::Kept::default()),
        }
    }

    /// The one answer `A` keeps of `state` under `key`, built by `build`
    /// where none is kept, and kept where `keeps` says the answer may be: an
    /// answer the host's interrupt stopped is no answer of the function's.
    ///
    /// `build` runs holding nothing of the store, so it may ask any analysis,
    /// `A` included.
    pub fn answer<A, V>(
        &self,
        state: FunctionState,
        key: A::Key,
        build: impl FnOnce() -> Arc<V>,
        keeps: impl FnOnce(&V) -> bool,
    ) -> Arc<V>
    where
        A: Analysis<Kept = Option<Arc<V>>>,
        A::Key: Clone,
        V: ?Sized,
    {
        if let Some(kept) = self.find::<A, _>(state, &key, Clone::clone) {
            return kept;
        }
        let answer = build();
        if keeps(&answer) {
            self.read::<A, _>(state, key, |kept| {
                kept.get_or_insert_with(|| Arc::clone(&answer));
            });
        }
        answer
    }

    /// What `find` reads of the answer `A` keeps of `state` under `key`,
    /// where one is kept: a look that keeps nothing, not even the question,
    /// where none is. Where a reader of the slot failed holding it, nothing
    /// is found.
    pub fn find<A: Analysis, R>(
        &self,
        state: FunctionState,
        key: &A::Key,
        find: impl FnOnce(&A::Kept) -> Option<R>,
    ) -> Option<R> {
        if !self.keeps::<A>() {
            return None;
        }
        let slot = self.existing::<A>()?;
        let kept = slot.kept.lock().ok()?;
        let target = state.read(A::READS);
        let answers = kept
            .iter()
            .flatten()
            .find(|answers| answers.state == target)?;
        let (_, kept) = answers.by_key.iter().find(|(asked, _)| asked == key)?;
        find(kept)
    }

    /// The one answer `A` shares of `state` under `key` while some holder
    /// holds it, else built by `build`; `holder`, where there is one, holds
    /// the answer from here on, and the store shares a built one while it
    /// does where `keeps` says the answer may be shared: an answer the
    /// host's interrupt stopped is no answer of the function's. Without a
    /// holder nothing is shared: an answer no one holds would be gone before
    /// another reader asked.
    ///
    /// `build` runs holding nothing of the store, so it may ask any analysis,
    /// `A` included.
    pub fn shared<A, V>(
        &self,
        holder: Option<&Held>,
        state: FunctionState,
        key: &A::Key,
        build: impl FnOnce() -> Arc<V>,
        keeps: impl FnOnce(&V) -> bool,
    ) -> Arc<V>
    where
        A: Analysis<Kept = Option<Weak<V>>>,
        A::Key: Clone,
        V: Any + Send + Sync,
    {
        if let Some(held) = self.find::<A, _>(state, key, |kept| kept.as_ref()?.upgrade()) {
            if let Some(holder) = holder {
                self.share::<A, V>(holder, state, key, &held, |_| {});
            }
            return held;
        }
        let answer = build();
        if let Some(holder) = holder
            && keeps(&answer)
        {
            self.share::<A, V>(holder, state, key, &answer, |kept| {
                if !A::holds(kept) {
                    *kept = Some(Arc::downgrade(&answer));
                }
            });
        }
        answer
    }

    /// Holds `answer` for `holder` as the latest of `A`, recorded by
    /// `record` among the answers `A` shares of `state` under `key` (an
    /// answer found there already is recorded as it is): the store shares
    /// it while `holder` or another holder does, and the holder that lets it
    /// go last takes its entry with it ([`Held`]). The way every shared
    /// answer is recorded, whatever its kind keeps beside it.
    pub fn share<A: Analysis, V: Any + Send + Sync>(
        &self,
        holder: &Held,
        state: FunctionState,
        key: &A::Key,
        answer: &Arc<V>,
        record: impl FnOnce(&mut A::Kept),
    ) where
        A::Key: Clone,
    {
        self.read::<A, _>(state, key.clone(), record);
        holder.hold::<A, V>(self, answer);
    }

    /// How many keys `A` holds answers under, for the tests of what the
    /// store lets go.
    #[cfg(test)]
    pub fn kept_keys<A: Analysis>(&self) -> usize {
        self.existing::<A>()
            .and_then(|slot| {
                slot.kept.lock().ok().map(|kept| {
                    kept.iter()
                        .flatten()
                        .map(|answers| answers.by_key.len())
                        .sum()
                })
            })
            .unwrap_or(0)
    }

    /// `A`'s slot, made where the store has none yet; `None` where a reader
    /// of the store failed holding it.
    fn slot<A: Analysis>(&self) -> Option<Arc<Slot<A>>> {
        if let Some(existing) = self.existing::<A>() {
            return Some(existing);
        }
        let mut slots = self.inner.slots.write().ok()?;
        let Slots {
            by_kind,
            during_runs,
        } = &mut *slots;
        let slot = by_kind.entry(TypeId::of::<A>()).or_insert_with(|| {
            if A::DURING_RUNS {
                during_runs.push(RunKept {
                    kind: TypeId::of::<A>(),
                    end: Self::end_run::<A>,
                });
            }
            Arc::new(Slot::<A> {
                kept: Mutex::new([None, None]),
            })
        });
        Arc::clone(slot).downcast::<Slot<A>>().ok()
    }

    /// `A`'s slot where the store has one.
    fn existing<A: Analysis>(&self) -> Option<Arc<Slot<A>>> {
        let slots = self.inner.slots.read().ok()?;
        Arc::clone(slots.by_kind.get(&TypeId::of::<A>())?)
            .downcast::<Slot<A>>()
            .ok()
    }

    /// Whether the store keeps answers of `A` now: always, or, for an
    /// analysis kept during runs only, while a run is open.
    fn keeps<A: Analysis>(&self) -> bool {
        !A::DURING_RUNS || self.inner.runs.load(Ordering::SeqCst) > 0
    }

    /// Opens a run over the function ([`Run`]): until it ends, the analyses
    /// kept during runs are kept, for every pass of the run to read again.
    pub fn run(&self) -> Run {
        self.inner.runs.fetch_add(1, Ordering::SeqCst);
        Run {
            store: self.clone(),
        }
    }

    /// Lets go of every analysis kept during runs only: the last run ended.
    fn end_runs(&self) {
        let ends: Vec<fn(&Self)> = self
            .inner
            .slots
            .read()
            .map(|slots| slots.during_runs.iter().map(|kept| kept.end).collect())
            .unwrap_or_default();
        for end in ends {
            end(self);
        }
    }

    /// Lets go of `A`'s answers, kept during runs only, unless a run opened
    /// again since the last one ended; and of its slot where nothing holds
    /// it.
    fn end_run<A: Analysis>(&self) {
        if let Some(slot) = self.existing::<A>()
            && let Ok(mut kept) = slot.kept.lock()
            && !self.keeps::<A>()
        {
            *kept = [None, None];
        }
        self.forget_if_empty::<A>();
    }

    /// Lets go of the answers of `A` that no longer hold ([`Analysis::holds`]),
    /// and of `A`'s slot where it keeps nothing then: what a holder that let
    /// an answer of `A` go leaves behind.
    fn let_go<A: Analysis>(&self) {
        let Some(slot) = self.existing::<A>() else {
            return;
        };
        if let Ok(mut kept) = slot.kept.lock() {
            for entry in kept.iter_mut() {
                if let Some(answers) = entry.as_mut() {
                    answers.by_key.retain(|(_, kept)| A::holds(kept));
                    if answers.by_key.is_empty() {
                        *entry = None;
                    }
                }
            }
        }
        drop(slot);
        self.forget_if_empty::<A>();
    }

    /// Forgets `A`'s slot where it keeps nothing and no reader holds it.
    fn forget_if_empty<A: Analysis>(&self) {
        let Ok(mut slots) = self.inner.slots.write() else {
            return;
        };
        let kind = TypeId::of::<A>();
        // A slot is handed out under this lock only, so one the map alone
        // holds is in no reader's hands: its own lock is free to take here.
        let empty = slots.by_kind.get(&kind).is_some_and(|slot| {
            Arc::strong_count(slot) == 1
                && Arc::clone(slot).downcast::<Slot<A>>().is_ok_and(|slot| {
                    slot.kept
                        .lock()
                        .is_ok_and(|kept| kept.iter().all(Option::is_none))
                })
        });
        if empty {
            slots.by_kind.remove(&kind);
            slots.during_runs.retain(|kept| kept.kind != kind);
            if slots.by_kind.is_empty() {
                *slots = Slots::default();
            }
        }
    }
}

/// The answers one reader holds for itself, the latest of each analysis it
/// asked ([`AnalysisStore::shared`]): the function's store shares an answer
/// only while some holder holds it, and a reader that asks again over a
/// while, a pass environment across the passes of its run, holds what it
/// asked here. Letting an answer go, in place of a newer one or when the
/// holder is dropped, takes the store's entry of it with it where no other
/// holder holds it.
#[derive(Default)]
pub struct Held {
    /// The latest answer of each analysis, one per marker type: a holder
    /// holds a few.
    latest: Mutex<Vec<Holding>>,
}

/// One answer a holder holds, and the store that shares it.
struct Holding {
    /// The analysis's marker type.
    analysis: TypeId,
    /// The answer.
    answer: Arc<dyn Any + Send + Sync>,
    /// The store of the function the answer describes.
    from: AnalysisStore,
    /// Lets the store go of its entries of the answer's analysis no holder
    /// holds ([`AnalysisStore::let_go`]).
    let_go: fn(&AnalysisStore),
}

impl Holding {
    /// Lets the answer go, then the store's entries no holder holds any
    /// longer, this answer's where it was the last.
    fn release(self) {
        let Self {
            analysis: _,
            answer,
            from,
            let_go,
        } = self;
        drop(answer);
        let_go(&from);
    }
}

impl Held {
    /// A holder holding nothing yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            latest: Mutex::new(Vec::new()),
        }
    }

    /// Holds `answer`, which `from` shares, as the latest of `A`, in place of
    /// the one held before, which is let go.
    fn hold<A: Analysis, V: Any + Send + Sync>(&self, from: &AnalysisStore, answer: &Arc<V>) {
        let holding = Holding {
            analysis: TypeId::of::<A>(),
            answer: Arc::<V>::clone(answer),
            from: from.clone(),
            let_go: AnalysisStore::let_go::<A>,
        };
        let before = {
            let mut latest = self.latest.lock().unwrap_or_else(PoisonError::into_inner);
            match latest
                .iter_mut()
                .find(|held| held.analysis == holding.analysis)
            {
                Some(held) => Some(mem::replace(held, holding)),
                None => {
                    latest.push(holding);
                    None
                }
            }
        };
        if let Some(before) = before {
            before.release();
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let latest = mem::take(
            self.latest
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        for holding in latest {
            holding.release();
        }
    }
}

impl fmt::Debug for Held {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let held = self.latest.lock().map_or(0, |latest| latest.len());
        f.debug_struct("Held").field("analyses", &held).finish()
    }
}

impl fmt::Debug for AnalysisStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let analyses = self
            .inner
            .slots
            .read()
            .map_or(0, |slots| slots.by_kind.len());
        f.debug_struct("AnalysisStore")
            .field("analyses", &analyses)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        sync::{Arc, Weak},
    };

    use super::{Analysis, AnalysisStore, Held};
    use crate::ir::function::{FunctionState, Part, PartSet, Stamp};

    /// A table of answers filled question by question, read off the blocks
    /// and the variable table.
    struct Table;

    impl Analysis for Table {
        type Kept = BTreeMap<u32, u32>;
        type Key = u8;
        const READS: PartSet = PartSet::of(&[Part::Blocks, Part::Variables]);
    }

    /// A table read off everything the function computes.
    struct Code;

    impl Analysis for Code {
        type Kept = BTreeMap<u32, u32>;
        type Key = ();
        const READS: PartSet = PartSet::COMPUTATION;
    }

    /// One answer, read off the blocks alone.
    struct Whole;

    impl Analysis for Whole {
        type Kept = Option<Arc<u64>>;
        type Key = ();
        const READS: PartSet = PartSet::of(&[Part::Blocks]);
    }

    /// One answer that carries all it depends on in its key.
    struct Keyed;

    impl Analysis for Keyed {
        type Kept = Option<Arc<u64>>;
        type Key = Vec<u32>;
        const READS: PartSet = PartSet::NONE;
    }

    /// One answer the store shares while a reader holds it.
    struct Shared;

    impl Analysis for Shared {
        type Kept = Option<Weak<u64>>;
        type Key = u8;
        const READS: PartSet = PartSet::ALL;

        fn holds(kept: &Self::Kept) -> bool {
            kept.as_ref()
                .is_some_and(|shared| shared.strong_count() > 0)
        }
    }

    /// An answer of another analysis the store shares.
    struct Other;

    impl Analysis for Other {
        type Kept = Option<Weak<u64>>;
        type Key = ();
        const READS: PartSet = PartSet::ALL;

        fn holds(kept: &Self::Kept) -> bool {
            kept.as_ref()
                .is_some_and(|shared| shared.strong_count() > 0)
        }
    }

    /// One answer kept while a run over the function is open.
    struct During;

    impl Analysis for During {
        type Kept = Option<Arc<u64>>;
        type Key = ();
        const READS: PartSet = PartSet::ALL;
        const DURING_RUNS: bool = true;
    }

    /// Fresh stamps for every part.
    fn fresh() -> [Stamp; Part::COUNT] {
        [(); Part::COUNT].map(|()| Stamp::fresh())
    }

    /// `stamps` with a fresh stamp in `part`.
    fn renewed(mut stamps: [Stamp; Part::COUNT], part: Part) -> [Stamp; Part::COUNT] {
        if let Some(stamp) = stamps.get_mut(part as usize) {
            *stamp = Stamp::fresh();
        }
        stamps
    }

    /// **An analysis's answers hold while the parts it reads stand.** A
    /// table filled under one state answers again of that state and of a
    /// state that changed only a part it does not read; a write to a part it
    /// reads starts it over. Each key keeps its own answers.
    #[test]
    fn answers_hold_while_the_parts_read_stand() {
        let store = AnalysisStore::default();
        let stamps = fresh();
        let state = FunctionState::of(stamps);
        store.read::<Table, _>(state, 1, |table| table.insert(7, 70));
        store.read::<Table, _>(state, 2, |table| table.insert(7, 71));
        let found = |at: FunctionState, key: u8| {
            store.read::<Table, _>(at, key, |table| table.get(&7).copied())
        };
        assert_eq!(found(state, 1), Some(70));
        assert_eq!(found(state, 2), Some(71), "each key its own answers");
        let facts = FunctionState::of(renewed(stamps, Part::Facts));
        assert_eq!(found(facts, 1), Some(70), "a part it does not read");
        let variables = FunctionState::of(renewed(stamps, Part::Variables));
        assert_eq!(found(variables, 1), None, "a part it reads");
        assert_eq!(
            found(state, 1),
            Some(70),
            "previous state survives a single speculative edit (rollback hit)"
        );
        let third = FunctionState::of(renewed(stamps, Part::Variables));
        let fourth = FunctionState::of(renewed(stamps, Part::Variables));
        assert_eq!(found(third, 1), None);
        assert_eq!(found(fourth, 1), None);
        assert_eq!(found(state, 1), None, "two newer states evict the oldest");
    }

    /// **An analysis of the computation holds while values' facts change.**
    /// A table read under [`PartSet::COMPUTATION`] answers again of a state
    /// that changed only what the host knows about the values, and starts
    /// over when the variables change.
    #[test]
    fn answers_of_the_computation_hold_while_value_facts_change() {
        let store = AnalysisStore::default();
        let stamps = fresh();
        let state = FunctionState::of(stamps);
        store.read::<Code, _>(state, (), |table| table.insert(1, 10));
        let found =
            |at: FunctionState| store.read::<Code, _>(at, (), |table| table.get(&1).copied());
        let facts = FunctionState::of(renewed(stamps, Part::VariableFacts));
        assert_eq!(found(facts), Some(10), "values' facts are not read");
        let variables = FunctionState::of(renewed(stamps, Part::Variables));
        assert_eq!(found(variables), None, "the variables are");
    }

    /// **One answer is built once per state, outside the store.** The second
    /// question takes the kept answer; the build may ask the store itself;
    /// an answer `keeps` turns away is handed back and not kept.
    #[test]
    fn one_answer_is_built_once_per_state() {
        let store = AnalysisStore::default();
        let state = FunctionState::of(fresh());
        let first = store.answer::<Whole, _>(state, (), || Arc::new(1), |_| true);
        let again = store.answer::<Whole, _>(state, (), || unreachable!("kept"), |_| true);
        assert!(Arc::ptr_eq(&first, &again));
        let other = FunctionState::of(fresh());
        let nested = store.answer::<Whole, _>(
            other,
            (),
            || store.answer::<Keyed, _>(other, vec![1], || Arc::new(2), |_| true),
            |_| true,
        );
        assert_eq!(*nested, 2, "a build asks another analysis of the store");
        let stopped = FunctionState::of(fresh());
        let turned = store.answer::<Whole, _>(stopped, (), || Arc::new(3), |_| false);
        assert_eq!(*turned, 3);
        let rebuilt = store.answer::<Whole, _>(stopped, (), || Arc::new(4), |_| true);
        assert_eq!(*rebuilt, 4, "an answer turned away is not kept");
    }

    /// **An answer that reads no part holds whatever the function is, and a
    /// copy of the store is the store.** Keyed by all it depends on, it is
    /// answered again in any state; a clone reads and fills the same
    /// answers.
    #[test]
    fn an_answer_reading_no_part_holds_in_every_state() {
        let store = AnalysisStore::default();
        let copy = store.clone();
        let kept = store.answer::<Keyed, _>(
            FunctionState::of(fresh()),
            vec![1, 2],
            || Arc::new(12),
            |_| true,
        );
        let again = copy.answer::<Keyed, _>(
            FunctionState::of(fresh()),
            vec![1, 2],
            || unreachable!("kept whatever the state"),
            |_| true,
        );
        assert!(Arc::ptr_eq(&kept, &again));
        let other = copy.answer::<Keyed, _>(
            FunctionState::of(fresh()),
            vec![3],
            || Arc::new(3),
            |_| true,
        );
        assert_eq!(*other, 3, "another key is its own answer");
    }

    /// How many analyses `store` has slots for.
    fn slots(store: &AnalysisStore) -> usize {
        store
            .inner
            .slots
            .read()
            .map_or(0, |slots| slots.by_kind.len())
    }

    /// **A shared answer lives while a holder holds it, and no longer.**
    /// Held, it answers every reader of its state, one without a holder
    /// too; built for no holder it is shared with no one; the latest answer
    /// of an analysis a holder takes lets the one before it go; an answer
    /// `keeps` turns away is not shared.
    #[test]
    fn a_shared_answer_lives_while_a_holder_holds_it() {
        let store = AnalysisStore::default();
        let state = FunctionState::of(fresh());
        let holder = Held::default();
        let first = store.shared::<Shared, _>(Some(&holder), state, &0, || Arc::new(1), |_| true);
        let again = store.shared::<Shared, _>(None, state, &0, || unreachable!("held"), |_| true);
        assert!(Arc::ptr_eq(&first, &again));
        let watched = Arc::downgrade(&first);
        drop((first, again));
        assert_eq!(
            *store.shared::<Shared, _>(None, state, &0, || unreachable!("held"), |_| true),
            1,
            "the holder keeps it shared"
        );
        let unheld = store.shared::<Other, _>(None, state, &(), || Arc::new(3), |_| true);
        let rebuilt = store.shared::<Other, _>(None, state, &(), || Arc::new(4), |_| true);
        assert_eq!(
            (*unheld, *rebuilt),
            (3, 4),
            "built for no holder: not shared"
        );
        let later = FunctionState::of(fresh());
        let newer = store.shared::<Shared, _>(Some(&holder), later, &0, || Arc::new(5), |_| true);
        assert!(
            watched.upgrade().is_none(),
            "the latest of an analysis replaces it"
        );
        assert_eq!(*newer, 5);
        let stopped = FunctionState::of(fresh());
        let turned =
            store.shared::<Shared, _>(Some(&holder), stopped, &0, || Arc::new(6), |_| false);
        let built = store.shared::<Shared, _>(None, stopped, &0, || Arc::new(7), |_| true);
        assert_eq!(
            (*turned, *built),
            (6, 7),
            "an answer turned away is not shared"
        );
    }

    /// **The holder that lets a shared answer go last takes its entry, and
    /// an emptied slot, with it.** While another holder holds the answer,
    /// its entry stays; when the last lets it go, dropped or holding a newer
    /// answer, the entry goes, and the analysis's slot with its last entry.
    #[test]
    fn the_last_holder_takes_the_entry_with_it() {
        let store = AnalysisStore::default();
        let state = FunctionState::of(fresh());
        let (one, two) = (Held::default(), Held::default());
        let answer = store.shared::<Shared, _>(Some(&one), state, &1, || Arc::new(1), |_| true);
        let found =
            store.shared::<Shared, _>(Some(&two), state, &1, || unreachable!("held"), |_| true);
        assert!(Arc::ptr_eq(&answer, &found));
        drop((answer, found));
        drop(one);
        assert_eq!(store.kept_keys::<Shared>(), 1, "another holder holds it");
        let other = store.shared::<Shared, _>(Some(&two), state, &2, || Arc::new(2), |_| true);
        assert_eq!(
            store.kept_keys::<Shared>(),
            1,
            "a newer answer in its place"
        );
        assert_eq!(*other, 2);
        drop(other);
        drop(two);
        assert_eq!(store.kept_keys::<Shared>(), 0, "the last holder took it");
        assert_eq!(slots(&store), 0, "and the emptied slot");
    }

    /// **An analysis kept during runs is kept while one is open, and let go
    /// with the last.** Asked with no run open, nothing is kept; while two
    /// runs are open, the end of one keeps the answer for the other; the end
    /// of the last lets it go, its slot with it, and an analysis kept outright
    /// stays.
    #[test]
    fn an_analysis_kept_during_runs_goes_with_the_last_run() {
        let store = AnalysisStore::default();
        let state = FunctionState::of(fresh());
        let unkept = store.answer::<During, _>(state, (), || Arc::new(1), |_| true);
        let rebuilt = store.answer::<During, _>(state, (), || Arc::new(2), |_| true);
        assert_eq!((*unkept, *rebuilt), (1, 2), "no run open: nothing kept");
        assert_eq!(slots(&store), 0, "nor a slot");
        let outer = store.run();
        let inner = store.run();
        let kept = store.answer::<During, _>(state, (), || Arc::new(3), |_| true);
        let whole = store.answer::<Whole, _>(state, (), || Arc::new(4), |_| true);
        drop(inner);
        let again = store.answer::<During, _>(state, (), || unreachable!("kept"), |_| true);
        assert!(Arc::ptr_eq(&kept, &again), "another run still open");
        drop(outer);
        assert_eq!(
            store.kept_keys::<During>(),
            0,
            "the last run's end lets it go"
        );
        assert_eq!(
            slots(&store),
            1,
            "its slot with it; the other analysis stays"
        );
        let stays = store.answer::<Whole, _>(state, (), || unreachable!("kept"), |_| true);
        assert!(Arc::ptr_eq(&whole, &stays));
    }

    /// **A look keeps nothing.** Finding no answer leaves no question and no
    /// slot behind, and an answer turned away leaves no entry.
    #[test]
    fn a_look_keeps_nothing() {
        let store = AnalysisStore::default();
        let state = FunctionState::of(fresh());
        assert_eq!(store.find::<Shared, _>(state, &9, |_| Some(())), None);
        assert_eq!(slots(&store), 0, "no slot for a look");
        let turned = store.answer::<Keyed, _>(state, vec![1], || Arc::new(1), |_| false);
        assert_eq!(*turned, 1);
        assert_eq!(
            store.kept_keys::<Keyed>(),
            0,
            "no entry for an answer turned away"
        );
    }
}

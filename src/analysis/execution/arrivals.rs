//! Paths, and what happens when one arrives at a block.
//!
//! Every arrival is recorded by where it stands: each activation's function,
//! number and position, the edge it came in by included. A later arrival at
//! the same place either continues the recorded path - it has the same
//! lineage, so it is that path coming round again - or is an alternative to
//! it, and is joined into it. Two paths that disagree on what the
//! conditions they took establish of a value still read there stand apart,
//! and are not joined; nor is one behind the recorded path in a loop both
//! are in, unless what the recorded one holds covers it.

use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    hash::{Hash, Hasher},
    mem,
    ops::Range,
    sync::Arc,
};

use rustc_hash::FxHasher;

use crate::{
    analysis::execution::{
        access::Numbers,
        alignment::RealignedExtent,
        frame::{CallScope, Position, Resumption},
        refine::Facts,
        retention::Tally,
        returning::ReturnBinding,
        state::State,
        trace::{Lineage, Trace},
    },
    ir::variable::SsaVarId,
    model::address::Root,
    pointer::PointerSize,
    target::Target,
};

/// Where one activation stands.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Standing {
    /// Its function, as the explorer numbers bodies.
    body: usize,
    /// Its number.
    activation: u32,
    /// Fresh default definition run for inputs in this activation.
    entry_run: u32,
    /// Entry coordinate owning the physical stack lifetime across continuations.
    release_entry_stack: i64,
    /// Target pointer width for this activation's coordinates.
    ptr_size: PointerSize,
    /// Object holding this activation's stack storage.
    stack_root: Root,
    /// Writable backing promised by the host relative to the entry stack.
    stack_extent: Option<Range<i64>>,
    /// Writable backing promised by the host below a realigned base.
    realigned_extent: Option<RealignedExtent>,
    /// The stack offset the activation was entered with.
    entry_stack: i64,
    /// Where it is in its function.
    position: Position,
    /// Where the activation resumes in a lift of changed code, if anywhere.
    resuming: Option<Resumption>,
    /// Whether a call stated never to return entered this activation.
    entered_never_returning: bool,
    /// The call observation it continues, if any.
    observation: Option<CallScope>,
    /// How its result maps to the continuation it returns to.
    return_binding: ReturnBinding,
    /// What the conditions its path took establish of its values.
    refinements: Vec<(SsaVarId, Facts)>,
}

/// An exact position key with a fixed-width lookup fingerprint.
#[derive(Debug, Clone)]
struct Stand {
    /// The exact semantic position, never replaced by its fingerprint.
    frames: Vec<Standing>,
    /// O(1) scalar summary of `InstructionSources::joins` (exact equality required to join).
    sources_summary: (bool, u64, u64, usize, usize, usize),
    /// Number of uncollected return-handed values (exact equality required to join).
    handed_len: usize,
    /// A lookup accelerator; collisions require checked frame comparisons.
    fingerprint: u64,
}

impl Stand {
    /// Compares exact frame positions and join-partition summaries after fingerprint lookup.
    fn matches(&self, other: &Self) -> bool {
        self.sources_summary == other.sources_summary
            && self.handed_len == other.handed_len
            && self.frames == other.frames
    }

    /// Returns the innermost position entry.
    fn last(&self) -> Option<&Standing> {
        self.frames.last()
    }
}

/// A retained position and its mutually incompatible execution records.
type StandEntry<T> = Box<(Stand, Vec<Arrival<T>>)>;

/// Collision storage with a cheap singleton and bounded tree-node insertion.
///
/// Growing a bucket moves fixed-size handles inside tree nodes; it never
/// reallocates a vector containing all previously retained execution records.
#[derive(Debug)]
enum Bucket<T: Target> {
    /// A fingerprint naming exactly one position.
    One(StandEntry<T>),
    /// Distinct positions sharing a fingerprint, ordered by insertion ordinal.
    Many(BTreeMap<usize, StandEntry<T>>),
}

impl<T: Target> Bucket<T> {
    /// Inserts one admitted record without moving any prior execution storage.
    fn insert(&mut self, entry: StandEntry<T>) {
        let prior = mem::replace(self, Self::Many(BTreeMap::new()));
        let mut entries = match prior {
            Self::One(first) => BTreeMap::from([(0, first)]),
            Self::Many(entries) => entries,
        };
        // After the last ordinal held: a removal leaves gaps, never reused.
        let ordinal = entries
            .last_key_value()
            .map_or(0, |(ordinal, _)| ordinal.saturating_add(1));
        entries.insert(ordinal, entry);
        *self = Self::Many(entries);
    }

    /// Drops the records `drops` says to; `true` where none is left.
    fn retain(&mut self, mut drops: impl FnMut(&Stand) -> bool) -> bool {
        match self {
            Self::One(entry) => drops(&entry.0),
            Self::Many(entries) => {
                entries.retain(|_, entry| !drops(&entry.0));
                entries.is_empty()
            }
        }
    }

    /// Visits exact keys without hiding scans behind a filtered iterator.
    fn entries_mut(&mut self) -> impl Iterator<Item = &mut (Stand, Vec<Arrival<T>>)> {
        let (one, many) = match self {
            Self::One(entry) => (Some(entry.as_mut()), None),
            Self::Many(entries) => (None, Some(entries)),
        };
        one.into_iter().chain(
            many.into_iter()
                .flat_map(|entries| entries.values_mut().map(|entry| entry.as_mut())),
        )
    }

    /// Visits the records in place.
    fn entries(&self) -> impl Iterator<Item = &(Stand, Vec<Arrival<T>>)> {
        let (one, many) = match self {
            Self::One(entry) => (Some(entry.as_ref()), None),
            Self::Many(entries) => (None, Some(entries)),
        };
        one.into_iter().chain(
            many.into_iter()
                .flat_map(|entries| entries.values().map(|entry| entry.as_ref())),
        )
    }

    /// Returns the fixture record count.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries().map(|(_, records)| records.len()).sum()
    }
}

/// Retained arrivals behind fixed-width lookup keys and checked collision buckets.
///
/// Ordered fingerprint lookup avoids an input-controlled vector hash or equality
/// scan inside the container. Fixed-width keys bound each tree comparison;
/// exact comparisons resolve every fingerprint collision.
#[derive(Debug)]
struct StandMap<T: Target> {
    /// Each bucket retains exact position keys, including colliding fingerprints.
    buckets: BTreeMap<u64, Bucket<T>>,
    /// The fingerprints of the records whose innermost activation is each.
    activations: BTreeMap<u32, BTreeSet<u64>>,
    /// The activations with records that may have become ones no path holds
    /// since the last release: given their first record, or let go by the
    /// last waiting path that held them ([`Self::unheld`]).
    unchecked: Vec<u32>,
    /// The activations with records no path held at a release, kept because a
    /// path could still enter them, until the lowest number a path will give
    /// its next activation passes them.
    deferred: BTreeSet<u32>,
}

impl<T: Target> Default for StandMap<T> {
    fn default() -> Self {
        Self {
            buckets: BTreeMap::new(),
            activations: BTreeMap::new(),
            unchecked: Vec::new(),
            deferred: BTreeSet::new(),
        }
    }
}

impl<T: Target> StandMap<T> {
    /// Clears all retained records.
    fn clear(&mut self) {
        self.buckets.clear();
        self.activations.clear();
        self.unchecked.clear();
        self.deferred.clear();
    }

    /// Notes that the last waiting path holding `activation` let it go.
    fn unheld(&mut self, activation: u32) {
        if self.activations.contains_key(&activation) {
            self.unchecked.push(activation);
        }
    }

    /// Drops every record standing innermost in an activation no path holds
    /// (`holds` says which a waiting path does) and none can still enter, its
    /// number being below `lowest`, the least a path will give its next
    /// activation (none where no path waits). Only the activations that may
    /// have changed are looked at ([`Self::unheld`]): one a path holds is let
    /// go when its last holder lets it go, and one a path could still enter
    /// once the lowest number passes it.
    fn release(&mut self, holds: impl Fn(u32) -> bool, lowest: Option<u64>) {
        let below = |activation: u32| lowest.is_none_or(|lowest| u64::from(activation) < lowest);
        let mut gone = Vec::new();
        for activation in mem::take(&mut self.unchecked) {
            if !self.activations.contains_key(&activation) || holds(activation) {
                continue;
            }
            if below(activation) {
                gone.push(activation);
            } else {
                self.deferred.insert(activation);
            }
        }
        let passed: Vec<u32> = match lowest.map(u32::try_from) {
            Some(Ok(lowest)) => self.deferred.range(..lowest).copied().collect(),
            Some(Err(_)) | None => self.deferred.iter().copied().collect(),
        };
        for activation in passed {
            self.deferred.remove(&activation);
            if !holds(activation) {
                gone.push(activation);
            }
        }
        for activation in gone {
            let Some(fingerprints) = self.activations.remove(&activation) else {
                continue;
            };
            for fingerprint in fingerprints {
                let Some(bucket) = self.buckets.get_mut(&fingerprint) else {
                    continue;
                };
                let emptied = bucket.retain(|stand| {
                    stand
                        .last()
                        .is_some_and(|standing| standing.activation == activation)
                });
                if emptied {
                    self.buckets.remove(&fingerprint);
                }
            }
        }
    }

    /// Finds the exact position, resolving fingerprint collisions by frame identity.
    fn get_mut(&mut self, key: &Stand) -> Option<&mut Vec<Arrival<T>>> {
        let bucket = self.buckets.get_mut(&key.fingerprint)?;
        for (stand, records) in bucket.entries_mut() {
            if stand.matches(key) {
                return Some(records);
            }
        }
        None
    }

    /// Installs a record without moving prior execution states.
    fn insert(&mut self, key: Stand, record: Arrival<T>) {
        let fingerprint = key.fingerprint;
        if let Some(standing) = key.last() {
            let fingerprints = self.activations.entry(standing.activation).or_default();
            if fingerprints.is_empty() {
                self.unchecked.push(standing.activation);
            }
            fingerprints.insert(fingerprint);
        }
        let entry = Box::new((key, vec![record]));
        match self.buckets.entry(fingerprint) {
            Entry::Vacant(bucket) => {
                bucket.insert(Bucket::One(entry));
            }
            Entry::Occupied(mut bucket) => bucket.get_mut().insert(entry),
        }
    }

    /// Finds a fixture record through the same exact position comparison.
    #[cfg(test)]
    fn get(&self, key: &Stand) -> Option<&Arrival<T>> {
        self.buckets
            .get(&key.fingerprint)?
            .entries()
            .find_map(|(stand, records)| (stand.matches(key)).then(|| records.first()).flatten())
    }

    /// Counts retained fixture records, including fingerprint collisions.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.buckets.values().map(Bucket::len).sum()
    }

    /// Returns whether no fixture records remain.
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }
}

/// One path: what it knows and how it got there.
#[derive(Debug, Clone)]
pub struct Path<T: Target> {
    /// What it knows.
    pub state: State<T>,
    /// How it got there.
    pub trace: Trace,
    /// The states it came back round with, watched for one it held before.
    pub recurrence: Recurrence<T>,
}

/// The states a path comes back round with, watched for one it held before.
///
/// What a path does next is decided by its state alone, so a path that comes
/// back round with a state it held before does again what it did since then,
/// and never ends. Each time it comes back round, its state is compared with
/// one it held earlier, the mark; when as many returns have passed as the
/// mark's span without meeting it, the state becomes the new mark and the
/// span doubles (Brent's cycle finding). A cycle of any length is met within
/// a bounded number of returns after it begins, and a run of `n` returns
/// takes about `log2 n` marks.
#[derive(Debug, Clone)]
pub struct Recurrence<T: Target> {
    /// The state held at the mark, shared with the copies of this path.
    mark: Option<Arc<State<T>>>,
    /// Returns since the mark was taken.
    since: u64,
    /// Returns after which the mark moves.
    span: u64,
}

impl<T: Target> Default for Recurrence<T> {
    fn default() -> Self {
        Self {
            mark: None,
            since: 0,
            span: 1,
        }
    }
}

impl<T: Target> Recurrence<T> {
    /// Whether `state`, a state the path comes back round with, is the one
    /// it held at the mark. A state that is not counts as one more return,
    /// and becomes the mark once the span has passed.
    pub fn returns(&mut self, state: &State<T>) -> bool {
        if self.mark.as_deref().is_some_and(|mark| {
            mark.depth() == state.depth()
                && mark.frames().iter().zip(state.frames()).all(|(held, now)| {
                    held.body() == now.body() && held.position() == now.position()
                })
                && state.recurs_as(mark)
        }) {
            return true;
        }
        self.since = self.since.saturating_add(1);
        if self.since >= self.span {
            self.mark = Some(Arc::new(state.clone()));
            self.span = self.span.saturating_mul(2);
            self.since = 0;
        }
        false
    }
}

impl<T: Target> Path<T> {
    /// Counts what this path holds ([`Tally`]): its state, its trace, and
    /// the state it keeps to find that it came back round to one it held
    /// before, each shared part once.
    pub fn tally(&self, tally: &mut Tally) {
        self.state.tally(tally);
        self.trace.tally(tally);
        if let Some(mark) = &self.recurrence.mark
            && tally.first(Arc::as_ptr(mark))
        {
            mark.tally(tally);
        }
    }

    /// Where the path stands: every activation's function, number and
    /// position, outermost first, with what the conditions it took establish
    /// of each value it holds, all of which it may still read where it is
    /// compared ([`State::forget_unread`]).
    fn stand(&self) -> Stand {
        let mut stand = Vec::with_capacity(self.state.depth());
        let mut hash = FxHasher::default();
        for frame in self.state.frames() {
            let entry = Standing {
                body: frame.body(),
                activation: frame.activation(),
                entry_run: frame.entry_run(),
                release_entry_stack: frame.release_entry_stack(),
                ptr_size: frame.ptr_size(),
                stack_root: frame.stack_root(),
                stack_extent: frame.stack_extent(),
                realigned_extent: frame.realigned_extent(),
                entry_stack: frame.entry_stack(),
                position: frame.position(),
                resuming: frame.resuming(),
                entered_never_returning: frame.entered_never_returning(),
                observation: frame.observation(),
                return_binding: frame.return_binding(),
                refinements: frame.refinements(),
            };
            entry.hash(&mut hash);
            stand.push(entry);
        }
        let sources_summary = self.state.memory().instruction_sources().join_summary();
        let handed_len = self.state.handed_len();
        sources_summary.hash(&mut hash);
        handed_len.hash(&mut hash);
        Stand {
            frames: stand,
            sources_summary,
            handed_len,
            fingerprint: hash.finish(),
        }
    }

    /// Identifies the original entry activation, even when a tail callee occupies its depth.
    #[must_use]
    pub fn is_root(&self) -> bool {
        self.state
            .frame()
            .is_some_and(|frame| frame.activation() == 0 && frame.body() == 0)
    }
}

/// The path last recorded at one place.
#[derive(Debug)]
struct Arrival<T: Target> {
    /// Its lineage.
    lineage: Lineage,
    /// What it knew.
    state: State<T>,
    /// How it got there.
    trace: Trace,
    /// How many joins have been made here.
    generation: u32,
}

impl<T: Target> Arrival<T> {
    /// Records `path`, which runs on from here, in place of what was
    /// recorded.
    fn replace(&mut self, path: &Path<T>) {
        let copied = path.clone();
        self.lineage = copied.trace.lineage();
        self.state = copied.state;
        self.trace = copied.trace;
    }
}

/// Every place a path has arrived at, with the path last recorded there.
#[derive(Debug)]
pub struct Arrivals<T: Target> {
    /// The records, by where they stand.
    records: StandMap<T>,
    /// State snapshots created over this execution.
    snapshots: usize,
}

impl<T: Target> Default for Arrivals<T> {
    fn default() -> Self {
        Self {
            records: StandMap::default(),
            snapshots: 0,
        }
    }
}

impl<T: Target> Arrivals<T> {
    /// Counts the records held and what their states and traces hold
    /// ([`Tally`]), each shared part once.
    pub fn tally(&self, tally: &mut Tally) {
        for bucket in self.records.buckets.values() {
            for (_, records) in bucket.entries() {
                for record in records {
                    tally.held.arrivals = tally.held.arrivals.saturating_add(1);
                    record.state.tally(tally);
                    record.trace.tally(tally);
                }
            }
        }
    }

    /// Drops historical arrivals when no independent execution path remains.
    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// Drops the arrivals in every activation no path can stand in again:
    /// one no waiting path holds (`holds` says which one does), and that no
    /// path can still enter, its number being below `lowest`, the least
    /// number a path will give its next activation. Each path numbers its
    /// activations itself, so two paths forked before a call enter the callee
    /// under one number, and the second stands where the first stood after
    /// the first returned. Only activations that may have changed since the
    /// last release are looked at: those given their first arrival, those
    /// the last waiting path holding them let go ([`Self::unheld`]), and
    /// those `lowest` has passed.
    pub fn release(&mut self, holds: impl Fn(u32) -> bool, lowest: Option<u64>) {
        self.records.release(holds, lowest);
    }

    /// Notes that the last waiting path holding `activation` let it go, so
    /// the next release looks at its arrivals.
    pub fn unheld(&mut self, activation: u32) {
        self.records.unheld(activation);
    }

    /// How many arrivals are kept.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns the total number of state snapshots created for arrivals.
    pub const fn snapshots(&self) -> usize {
        self.snapshots
    }

    /// Admits `path`, which has just arrived where it stands: returns the path
    /// to run on from here, or `None` when what it could do has already been
    /// explored.
    ///
    /// The recorded path coming round again runs on, recorded in its place.
    /// An alternative whose state the record covers stops: what it could do
    /// has been explored. One whose state cannot join the record's
    /// ([`State::join`], as the program's `numbers` lie) runs on apart. In a
    /// loop both are in ([`Trace::rounds_against`]), an alternative behind
    /// the recorded path holds what the loop moves as of a round the record
    /// has left, and runs on apart until it meets the record at its own
    /// round. At a header, one ahead that came round through an undecided
    /// way that may decide another round ([`Trace::forked_at`]) is one of the
    /// rounds the loop may make, and joins the record, which widens what the
    /// loop moves, as a loop of unknown bound needs to end; any other path
    /// ahead, not covered, is recorded in the record's place, and one at the
    /// same rounds joins it.
    pub fn admit(&mut self, mut path: Path<T>, numbers: Numbers<'_>) -> Option<Path<T>> {
        let stand = path.stand();
        // Where the path stands: its innermost activation's block, a header
        // where the path's innermost loop visit is to it.
        let place = stand
            .last()
            .map(|standing| (standing.position.block, standing.activation));
        let pass = |path: &mut Path<T>| {
            if let Some((block, activation)) = place {
                path.trace.pass(block, activation);
            }
        };
        let Some(records) = self.records.get_mut(&stand) else {
            pass(&mut path);
            let copied = path.clone();
            self.records.insert(
                stand,
                Arrival {
                    lineage: copied.trace.lineage(),
                    state: copied.state,
                    trace: copied.trace,
                    generation: 0,
                },
            );
            self.snapshots = self.snapshots.saturating_add(1);
            return Some(path);
        };
        if let Some(record) = records
            .iter_mut()
            .find(|record| record.lineage == path.trace.lineage())
        {
            pass(&mut path);
            record.replace(&path);
            self.snapshots = self.snapshots.saturating_add(1);
            return Some(path);
        }
        let forked =
            place.is_some_and(|(block, activation)| path.trace.forked_at(block, activation));
        for record in records.iter_mut() {
            // A record that took in a meeting before widens what this one would
            // grow again, so the paths a loop sends round settle.
            let widened = numbers.widening(record.generation > 0);
            let rounds = path.trace.rounds_against(&record.trace);
            // Behind the recorded path in a loop both are in, the path holds
            // what the loop moves (a pointer it walks, a count) as of a round
            // the recorded one has left: joined, each would be lost to any
            // value either round holds. Unless the record covers it, it runs
            // apart, to be joined where it meets the record at its own round.
            // A path the record covers has done nothing the record's has not,
            // unless it came by transfers the record's did not take, which its
            // next transfer records.
            if rounds.is_lt() {
                if !record.state.can_join(&path.state, widened) {
                    continue;
                }
                let held = record.trace.holds_transfers(&path.trace);
                return (!held || !record.state.covers(&path.state, widened)).then_some(path);
            }
            // Ahead of it, at the loop's header, a path that came round through
            // an undecided way that may decide another round is one of the
            // rounds the loop may make, which the join widens. Any other path
            // ahead holds the loop's state of a later round than the record,
            // which its own earlier round, another visit or another path left:
            // it takes the record's place, so the paths at its round meet it
            // here. Check this before running a full state join so deterministic
            // loop rounds avoid allocating and discarding a joined state.
            if rounds.is_gt() && !forked {
                if !record.state.can_join(&path.state, widened) {
                    continue;
                }
                if record.trace.holds_transfers(&path.trace)
                    && record.state.covers(&path.state, widened)
                {
                    return None;
                }
                pass(&mut path);
                record.replace(&path);
                self.snapshots = self.snapshots.saturating_add(1);
                return Some(path);
            }
            let Some(joined) = record.state.join(&path.state, widened) else {
                continue;
            };
            if joined == record.state && record.trace.holds_transfers(&path.trace) {
                return None;
            }
            let Some(position) = stand.last().map(|standing| standing.position) else {
                return Some(path);
            };
            let generation = record.generation.saturating_add(1);
            let trace = record.trace.join(&path.trace, position.block, generation);
            let mut joined = Path {
                state: joined,
                trace,
                recurrence: Recurrence::default(),
            };
            pass(&mut joined);
            let copied = joined.clone();
            record.state = copied.state;
            record.lineage = copied.trace.lineage();
            record.trace = copied.trace;
            record.generation = generation;
            self.snapshots = self.snapshots.saturating_add(1);
            return Some(joined);
        }
        // None of the arrivals recorded here can join this path (distinct
        // instruction-source histories, exceptions, handed values or
        // pointer-versus-reserved disagreements): keep its own record so its
        // later rounds and alternatives still meet and widen here.
        pass(&mut path);
        let copied = path.clone();
        records.push(Arrival {
            lineage: copied.trace.lineage(),
            state: copied.state,
            trace: copied.trace,
            generation: 0,
        });
        self.snapshots = self.snapshots.saturating_add(1);
        Some(path)
    }
}

#[cfg(test)]
mod tests {
    use std::process;

    use super::*;
    use crate::{
        analysis::{
            context::AnalysisContext,
            execution::{frame::Frame, value::Value},
        },
        ir::{function::SsaFunction, integer::IntegerBits, value::ConstValue, variable::SsaVarId},
        pointer::PointerSize,
        testing::{MACHINE, MockTarget},
    };

    /// A program with no image and no numbers reserved.
    const PLAIN: AnalysisContext<'static> = AnalysisContext::new(MACHINE);

    /// A path at block 1, from block 0, holding `held` in value 0.
    fn path(held: i32, trace: Trace) -> Path<MockTarget> {
        let ssa = SsaFunction::<MockTarget>::new(0, 0);
        let mut frame = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        frame.move_to(Position { block: 1, next: 0 });
        let mut state = State::new(frame);
        state.define(SsaVarId::from_index(0), Value::Const(ConstValue::I32(held)));
        Path {
            state,
            trace,
            recurrence: Recurrence::default(),
        }
    }

    /// A path at `block`, from block 0, in `activation`.
    fn standing_in(activation: u32, block: usize, trace: Trace) -> Path<MockTarget> {
        let ssa = SsaFunction::<MockTarget>::new(0, 0);
        let mut frame = Frame::enter(&ssa, 0, activation, 0, vec![], PointerSize::Bit64);
        frame.move_to(Position { block, next: 0 });
        Path {
            state: State::new(frame),
            trace,
            recurrence: Recurrence::default(),
        }
    }

    /// **The arrivals in an activation no path holds any more are let go.**
    /// Records in activations 1 and 2 are kept while both are held; once 1's
    /// last holder lets it go and only 2 is held, 1's go and 2's stay; once
    /// 2 is let go too, its records stay while a path could still enter it,
    /// and go once the lowest number a path will give its next activation
    /// passes it. A path arriving again where a dropped record stood starts a
    /// record anew.
    #[test]
    fn arrivals_go_with_their_activation() {
        let mut arrivals = Arrivals::default();
        for (activation, block) in [(1, 1), (1, 2), (2, 1)] {
            assert!(
                arrivals
                    .admit(
                        standing_in(activation, block, forked(block)),
                        Numbers::new(&PLAIN)
                    )
                    .is_some()
            );
        }
        assert_eq!(arrivals.len(), 3);
        arrivals.release(|activation| activation == 1 || activation == 2, None);
        assert_eq!(arrivals.len(), 3);
        arrivals.unheld(1);
        arrivals.release(|activation| activation == 2, None);
        assert_eq!(arrivals.len(), 1);
        // One a path could still enter stays until the lowest number passes.
        arrivals.unheld(2);
        arrivals.release(|_| false, Some(2));
        assert_eq!(arrivals.len(), 1);
        arrivals.release(|_| false, Some(3));
        assert_eq!(arrivals.len(), 0);
        assert!(arrivals.records.is_empty());
        assert!(
            arrivals
                .admit(standing_in(1, 1, forked(4)), Numbers::new(&PLAIN))
                .is_some()
        );
        assert_eq!(arrivals.len(), 1);
    }

    /// Records sharing a fingerprint keep their own ordinals across a
    /// removal: a record inserted after one is dropped replaces none.
    #[test]
    fn a_bucket_keeps_every_record_across_a_removal() {
        let entry = |activation, block| {
            let path = standing_in(activation, block, Trace::new());
            Box::new((
                path.stand(),
                vec![Arrival {
                    lineage: path.trace.lineage(),
                    state: path.state,
                    trace: path.trace,
                    generation: 0,
                }],
            ))
        };
        let mut bucket = Bucket::One(entry(1, 1));
        bucket.insert(entry(2, 1));
        assert!(!bucket.retain(|stand| stand.last().is_some_and(|last| last.activation == 1)));
        bucket.insert(entry(3, 1));
        assert_eq!(bucket.len(), 2);
    }

    fn forked(successor: usize) -> Trace {
        let mut trace = Trace::new();
        trace.fork(0, 0, successor);
        trace
    }

    /// The same lineage coming round again runs on, whatever it now holds.
    #[test]
    fn an_iteration_runs_on() {
        let mut arrivals = Arrivals::default();
        assert!(
            arrivals
                .admit(path(0, Trace::new()), Numbers::new(&PLAIN))
                .is_some()
        );
        assert!(
            arrivals
                .admit(path(1, Trace::new()), Numbers::new(&PLAIN))
                .is_some()
        );
        assert!(
            arrivals
                .admit(path(2, Trace::new()), Numbers::new(&PLAIN))
                .is_some()
        );
    }

    /// An alternative is joined in, keeping the bits both hold; one the
    /// record already covers stops, and one it does not runs on.
    #[test]
    fn alternatives_join_and_stop_once_covered() {
        let mut arrivals = Arrivals::default();
        arrivals.admit(path(0, forked(1)), Numbers::new(&PLAIN));
        let joined = arrivals
            .admit(path(1, forked(2)), Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_eq!(
            joined.state.value(SsaVarId::from_index(0)),
            Value::numeric_integer(
                IntegerBits::new(32, 0xffff_fffe, 0).unwrap_or_else(|| process::abort())
            )
        );
        assert!(
            arrivals
                .admit(path(1, forked(3)), Numbers::new(&PLAIN))
                .is_none()
        );
        assert!(
            arrivals
                .admit(path(5, forked(4)), Numbers::new(&PLAIN))
                .is_some()
        );
    }

    /// A trace forked to `successor`, in the loop at block 1, come back round
    /// to it `rounds` times.
    fn looping(successor: usize, rounds: u32) -> Trace {
        let mut trace = forked(successor);
        trace.enter_loop(1, 0);
        for _ in 0..rounds {
            trace.come_round(1, 0);
        }
        trace
    }

    /// **At a loop's header, an alternative is joined only at the recorded
    /// path's round, or as the rounds the loop may make after it.** A path
    /// two rounds behind the recorded one, holding what the loop moves as of
    /// its own round, runs apart with what it holds and leaves the record as
    /// it was; one at the recorded round joins it, and one whose state the
    /// record covers stops at any round. Ahead of the record, a path come
    /// round deciding everything itself (the recorded path's next round, its
    /// lineage new from a join on the way, or a later round another path
    /// left) takes the record's place with what it holds; one come round
    /// through an undecided branch joins it, widening what the loop moves.
    #[test]
    fn an_alternative_is_joined_at_the_recorded_round_or_as_its_later_rounds() {
        let value = |path: &Path<MockTarget>| path.state.value(SsaVarId::from_index(0));
        let held = |path: &Path<MockTarget>, value: i32| {
            let mut path = path.clone();
            path.state.define(
                SsaVarId::from_index(0),
                Value::Const(ConstValue::I32(value)),
            );
            path
        };
        let mut arrivals = Arrivals::default();
        let recorded = arrivals
            .admit(path(16, looping(1, 2)), Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        let apart = arrivals
            .admit(path(0, looping(2, 0)), Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_eq!(value(&apart), Value::Const(ConstValue::I32(0)));
        assert_eq!(apart.trace.lineage(), looping(2, 0).lineage());
        assert!(
            arrivals
                .admit(path(16, looping(3, 0)), Numbers::new(&PLAIN))
                .is_none(),
            "covered at another round"
        );

        // The recorded path's next round, decided by the program alone,
        // joined on the way with an alternative that stood in the loop at
        // its round: its lineage is new, but it took no undecided branch
        // that may decide another round.
        let mut next = held(&recorded, 32);
        next.trace = next.trace.join(&looping(9, 2), 2, 1);
        assert_ne!(next.trace.lineage(), recorded.trace.lineage());
        next.trace.come_round(1, 0);
        let next = arrivals
            .admit(next, Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_eq!(value(&next), Value::Const(ConstValue::I32(32)));
        assert_eq!(next.trace.rounds_in(0).collect::<Vec<_>>(), [(1, 3)]);
        assert!(
            arrivals
                .admit(path(32, looping(7, 3)), Numbers::new(&PLAIN))
                .is_none(),
            "the record holds the next round"
        );

        // Its next round in turn, reached through an undecided branch.
        let mut forked = held(&next, 48);
        forked.trace.fork(0, 1, 2);
        forked.trace.undecided(|_, _| true);
        forked.trace.come_round(1, 0);
        let widened = arrivals
            .admit(forked, Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_ne!(value(&widened), Value::Const(ConstValue::I32(48)));
        assert_ne!(value(&widened), Value::Const(ConstValue::I32(32)));

        // At the round the record now stands at, an alternative joins it.
        let joined = arrivals
            .admit(path(0, looping(4, 4)), Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_ne!(value(&joined), Value::Const(ConstValue::I32(0)));
        assert_eq!(joined.trace.rounds_in(0).collect::<Vec<_>>(), [(1, 4)]);

        // A later round another path left, deciding its rounds itself: it
        // takes the record's place.
        let mut arrivals = Arrivals::default();
        arrivals.admit(path(16, looping(1, 2)), Numbers::new(&PLAIN));
        assert!(
            arrivals
                .admit(path(-100, looping(6, 5)), Numbers::new(&PLAIN))
                .is_some_and(|path| value(&path) == Value::Const(ConstValue::I32(-100)))
        );
        assert!(
            arrivals
                .admit(path(-100, looping(8, 5)), Numbers::new(&PLAIN))
                .is_none(),
            "the record holds the later round"
        );
    }

    /// An alternative that agrees with the record adds nothing.
    #[test]
    fn an_agreeing_alternative_stops() {
        let mut arrivals = Arrivals::default();
        arrivals.admit(path(4, forked(1)), Numbers::new(&PLAIN));
        assert!(
            arrivals
                .admit(path(4, forked(2)), Numbers::new(&PLAIN))
                .is_none()
        );
    }

    /// Distinct selected call continuations keep separate arrivals after a tail transfer.
    #[test]
    fn selected_call_continuations_are_distinct_arrival_positions() {
        let scopes = [
            None,
            Some(CallScope {
                body: Some(1),
                returns: None,
                returns_binding: ReturnBinding::Identity,
                returns_since: 0,
            }),
            Some(CallScope {
                body: Some(1),
                returns: Some(2),
                returns_binding: ReturnBinding::Identity,
                returns_since: 0,
            }),
            Some(CallScope {
                body: Some(1),
                returns: Some(3),
                returns_binding: ReturnBinding::Identity,
                returns_since: 0,
            }),
            Some(CallScope {
                body: None,
                returns: Some(2),
                returns_binding: ReturnBinding::Identity,
                returns_since: 0,
            }),
        ];
        let mut arrivals = Arrivals::default();
        let baseline = path(4, forked(1));
        let mut states = Vec::new();
        for (index, scope) in scopes.into_iter().enumerate() {
            let mut candidate = path(4, forked(index.saturating_add(1)));
            let frame = baseline
                .state
                .frame()
                .unwrap()
                .clone()
                .with_observation(scope);
            candidate.state = State::new(frame);
            for state in &states {
                assert_ne!(&candidate.state, state);
                assert!(candidate.state.join(state, Numbers::new(&PLAIN)).is_none());
            }
            states.push(candidate.state.clone());
            assert!(arrivals.admit(candidate, Numbers::new(&PLAIN)).is_some());
        }
        assert_eq!(arrivals.records.len(), scopes.len());
    }

    /// Fingerprint collisions retain distinct positions and lookup remains interruptible.
    #[test]
    fn arrival_fingerprints_never_replace_exact_position_identity() {
        let first_path = path(0, Trace::new());
        let mut second_path = path(1, Trace::new());
        second_path
            .state
            .frame_mut()
            .unwrap()
            .move_to(Position { block: 2, next: 0 });
        let first = first_path.stand();
        let mut second = second_path.stand();
        second.fingerprint = first.fingerprint;
        let mut records = StandMap::default();
        records.insert(
            first.clone(),
            Arrival {
                lineage: Lineage::ENTRY,
                state: first_path.state,
                trace: first_path.trace,
                generation: 0,
            },
        );
        records.insert(
            second.clone(),
            Arrival {
                lineage: Lineage::ENTRY,
                state: second_path.state,
                trace: second_path.trace,
                generation: 0,
            },
        );
        assert_eq!(records.len(), 2);

        assert_eq!(
            records
                .get(&first)
                .unwrap()
                .state
                .value(SsaVarId::from_index(0))
                .integer(),
            Some(0)
        );
        assert_eq!(
            records
                .get(&second)
                .unwrap()
                .state
                .value(SsaVarId::from_index(0))
                .integer(),
            Some(1)
        );

        let record = records.get_mut(&second).unwrap();
        assert_eq!(
            record[0].state.value(SsaVarId::from_index(0)).integer(),
            Some(1)
        );
    }

    /// Exact-key comparison checks long frame prefixes instead of a vector equality.
    #[test]
    fn stand_comparisons_check_each_frame_before_accepting_an_arrival() {
        let ssa = SsaFunction::<MockTarget>::new(0, 0);
        let mut path = path(0, Trace::new());
        for activation in 1..1024 {
            path.state.call(Frame::enter(
                &ssa,
                0,
                activation,
                0,
                vec![],
                PointerSize::Bit64,
            ));
        }
        let key = path.stand();
        let other = path.stand();

        assert!(key.matches(&other));
    }

    /// Promoting and growing one colliding bucket preserves exact keys and checked lookup.
    #[test]
    fn crowded_arrival_buckets_preserve_all_records_and_bound_lookup() {
        let mut records = StandMap::default();
        let mut keys = Vec::new();
        for index in 0..1024 {
            let mut path = path(index as i32, Trace::new());
            path.state.frame_mut().unwrap().move_to(Position {
                block: index + 1,
                next: 0,
            });
            let mut stand = path.stand();
            stand.fingerprint = 0;
            keys.push(stand.clone());
            records.insert(
                stand,
                Arrival {
                    lineage: Lineage::ENTRY,
                    state: path.state,
                    trace: path.trace,
                    generation: 0,
                },
            );
        }
        assert_eq!(records.len(), 1024);
        for index in [0, 1, 511, 1023] {
            assert_eq!(
                records
                    .get(&keys[index])
                    .unwrap()
                    .state
                    .value(SsaVarId::from_index(0))
                    .integer(),
                Some(index as i64)
            );
        }

        assert_eq!(records.len(), 1024);

        let last = records.get_mut(&keys[1023]).unwrap();
        assert_eq!(
            last[0].state.value(SsaVarId::from_index(0)).integer(),
            Some(1023)
        );

        records.clear();
        assert!(records.is_empty());
    }

    /// Live and retired-segment bindings participate in exact arrival identity.
    #[test]
    fn return_binding_contracts_keep_separate_arrival_records() {
        let scope = CallScope {
            body: None,
            returns: Some(2),
            returns_binding: ReturnBinding::Word(32),
            returns_since: 0,
        };
        let contracts = [
            (ReturnBinding::Word(32), None),
            (ReturnBinding::Unknown, None),
            (ReturnBinding::Unknown, Some(scope)),
            (
                ReturnBinding::Unknown,
                Some(CallScope {
                    returns_binding: ReturnBinding::Unknown,
                    ..scope
                }),
            ),
        ];
        let baseline = path(4, forked(1));
        let mut arrivals = Arrivals::default();
        let mut retained: Vec<Path<MockTarget>> = Vec::new();
        for (index, (binding, observation)) in contracts.into_iter().enumerate() {
            let mut candidate = path(4, forked(index.saturating_add(1)));
            let frame = baseline
                .state
                .frame()
                .unwrap_or_else(|| process::abort())
                .clone()
                .with_return_binding(binding)
                .with_observation(observation);
            candidate.state = State::new(frame);
            for previous in &retained {
                assert_ne!(candidate.stand().frames, previous.stand().frames);
            }
            retained.push(candidate.clone());
            assert!(arrivals.admit(candidate, Numbers::new(&PLAIN)).is_some());
        }
        assert_eq!(arrivals.records.len(), contracts.len());
        // Identical bindings still use ordinary covered-state admission. This
        // rejects a broken fix that simply disables joins for every new field.
        for (index, mut candidate) in retained.into_iter().enumerate() {
            candidate.trace = forked(index.saturating_add(10));
            assert!(arrivals.admit(candidate, Numbers::new(&PLAIN)).is_none());
        }
        assert_eq!(arrivals.records.len(), contracts.len());
    }

    /// **Paths that cannot join the recorded arrival at a loop header keep
    /// their own record and still widen and settle.** A path whose instruction
    /// fetch became unsynchronized cannot join the synchronized record at the
    /// header; keeping its own record lets its next forked round join, widen
    /// and then stop once covered, instead of looping unboundedly apart.
    #[test]
    fn incompatible_instruction_sources_keep_separate_records_and_settle() {
        let mut arrivals = Arrivals::default();
        let mut synchronized = path(0, looping(1, 0));
        synchronized
            .state
            .memory_mut()
            .instruction_sources_mut()
            .synchronize_fetch();
        assert!(arrivals.admit(synchronized, Numbers::new(&PLAIN)).is_some());
        assert_eq!(arrivals.len(), 1);

        let dirty = |value: i32, successor: usize, rounds: u32, undecided: bool| {
            let mut candidate = path(value, looping(successor, rounds));
            candidate
                .state
                .memory_mut()
                .instruction_sources_mut()
                .dirty_fetch();
            if undecided {
                candidate.trace.fork(0, 1, successor);
                candidate.trace.undecided(|_, _| true);
            }
            candidate
        };

        // First dirty arrival cannot join the synchronized record and gets its
        // own record at the same stand.
        let first_dirty = arrivals
            .admit(dirty(1, 2, 1, true), Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_eq!(arrivals.len(), 2);
        assert_eq!(
            first_dirty.state.value(SsaVarId::from_index(0)),
            Value::Const(ConstValue::I32(1))
        );

        // Next dirty forked round joins the dirty record (not the synchronized
        // one) and widens; a subsequent covered dirty arrival stops.
        let second_dirty = arrivals
            .admit(dirty(2, 3, 2, true), Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_eq!(arrivals.len(), 2);
        assert_ne!(
            second_dirty.state.value(SsaVarId::from_index(0)),
            Value::Const(ConstValue::I32(2))
        );
        assert!(
            arrivals
                .admit(dirty(1, 4, 2, true), Numbers::new(&PLAIN))
                .is_none(),
            "covered by the dirty partition's record"
        );
    }
}

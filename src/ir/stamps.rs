//! Which write a part of a function was last changed by.
//!
//! An analysis kept across the passes of a pipeline describes the function it
//! was computed on. Every mutable part of a function carries a [`Stamp`]
//! taken fresh on every write to it, unique among every stamp any write takes,
//! and a function's [`FunctionState`] is the stamps of its
//! parts: two equal states are one state of the function. A restore from a
//! snapshot brings back the stamps with the contents they were taken with, so
//! it brings back the state the snapshot was, and an analysis of that state
//! describes it again.

use std::{
    cell::Cell,
    collections::BTreeMap,
    fmt,
    ops::{Deref, DerefMut},
    sync::atomic::{AtomicU64, Ordering},
};

/// How many stamps a thread takes from the shared counter at a time, so that
/// a write touches the shared counter once in this many.
const RANGE: u64 = 1 << 16;

/// The next range of stamps a thread takes.
static NEXT_RANGE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The next stamp this thread takes, and the end of its range.
    static RANGE_LEFT: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// A write to a part of a function: unique among every stamp any write takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stamp(u64);

impl Stamp {
    /// The stamp a part an analysis does not read carries in its read state
    /// ([`FunctionState::read`]): no write takes it, as the counter would
    /// have to pass every other stamp first.
    const UNREAD: Self = Self(u64::MAX);

    /// A stamp no write has taken.
    #[must_use]
    pub fn fresh() -> Self {
        RANGE_LEFT.with(|left| {
            let (next, end) = left.get();
            let (next, end) = if next < end {
                (next, end)
            } else {
                let start = NEXT_RANGE.fetch_add(RANGE, Ordering::Relaxed);
                (start, start.saturating_add(RANGE))
            };
            left.set((next.saturating_add(1), end));
            Self(next)
        })
    }
}

/// A state of a function: the stamps of its parts. Two equal states are one
/// state of the function, and every write to it makes a state no other write
/// has made, so an analysis that records the state it was computed on knows
/// whether the function it is asked about is still that one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FunctionState([Stamp; Part::COUNT]);

impl FunctionState {
    /// The state of a function whose parts carry `stamps`, in the order of
    /// [`Part`].
    #[must_use]
    pub const fn of(stamps: [Stamp; Part::COUNT]) -> Self {
        Self(stamps)
    }

    /// The state of the parts `reads` names, the others left out: two states
    /// the same in every part an analysis reads are one state to it.
    #[must_use]
    pub fn read(&self, reads: PartSet) -> ReadState {
        let mut stamps = [Stamp::UNREAD; Part::COUNT];
        for (index, (read, stamp)) in stamps.iter_mut().zip(self.0).enumerate() {
            if reads.contains_index(index) {
                *read = stamp;
            }
        }
        ReadState(stamps)
    }
}

/// A stamped part of a function, in the order [`FunctionState::of`] takes
/// their stamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Part {
    /// The blocks and their instructions.
    Blocks,
    /// The variable table.
    Variables,
    /// The variable id allocator.
    VariableAllocator,
    /// The instruction id allocator.
    InstructionAllocator,
    /// What the host knows about the function.
    Facts,
    /// Where each instruction came from.
    Provenance,
    /// The machine the function computes on.
    Machine,
    /// The versions of each origin.
    OriginVersions,
    /// The type of each origin.
    OriginTypes,
    /// How many arguments it takes.
    ArgumentCount,
    /// How many locals it has.
    LocalCount,
    /// How many locals it had as lifted.
    OriginalLocalCount,
    /// The types its locals had as lifted.
    OriginalLocalTypes,
    /// Its exception handlers.
    ExceptionHandlers,
    /// Which values were renamed together.
    RenameGroups,
    /// What kind of function it is.
    Kind,
    /// What the host knows about each value ([`crate::facts::VariableFacts`]),
    /// stamped apart from the rest of the variable table: an analysis that
    /// reads no value's facts holds while they change.
    VariableFacts,
}

impl Part {
    /// How many parts a function has.
    pub const COUNT: usize = Self::VariableFacts as usize + 1;
}

/// The parts of a function an analysis reads: its answers hold while those
/// parts stand, whatever happens to the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartSet(u32);

impl PartSet {
    /// Every part: answers that hold only while the whole function stands.
    pub const ALL: Self = Self((1 << Part::COUNT) - 1);
    /// No part: answers that hold whatever the function is, because they
    /// carry what they depend on in their own key.
    pub const NONE: Self = Self(0);
    /// The parts a function's control flow is read off: its blocks, whose
    /// terminators transfer control, and its exception handlers, whose
    /// regions a throw leaves for. The edges between the blocks, their
    /// dominators and the function's entry points read nothing else.
    pub const CONTROL_FLOW: Self = Self::of(&[Part::Blocks, Part::ExceptionHandlers]);
    /// Every part but what the host knows about each value
    /// ([`Part::VariableFacts`]): what the function computes. An analysis of
    /// the code - its def-use, memory, points-to, ranges, frame - reads no
    /// value's facts, so it holds while the host records them.
    pub const COMPUTATION: Self = Self::ALL.without(Part::VariableFacts);

    /// The set of `parts`.
    #[must_use]
    pub const fn of(parts: &[Part]) -> Self {
        let mut bits = 0u32;
        let mut rest = parts;
        while let [part, tail @ ..] = rest {
            bits |= 1 << *part as u32;
            rest = tail;
        }
        Self(bits)
    }

    /// Whether `part` is in the set.
    #[must_use]
    pub const fn contains(self, part: Part) -> bool {
        self.0 & (1 << part as u32) != 0
    }

    /// The set without `part`.
    #[must_use]
    pub const fn without(self, part: Part) -> Self {
        Self(self.0 & !(1 << part as u32))
    }

    /// Whether the part at `index`, in the order of [`Part`], is in the set.
    const fn contains_index(self, index: usize) -> bool {
        index < Part::COUNT && self.0 & (1 << index) != 0
    }
}

/// A function's state as an analysis reads it: the stamps of the parts it
/// reads ([`FunctionState::read`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReadState([Stamp; Part::COUNT]);

/// A part of a function with the stamp of the write that last changed it:
/// reading it is a plain borrow, writing it takes a fresh stamp, and a clone
/// keeps the stamp with the contents.
pub struct Stamped<V> {
    /// The part.
    value: V,
    /// The write that last changed it.
    stamp: Stamp,
}

impl<V> Stamped<V> {
    /// Holds `value`, as a write that just made it.
    pub fn new(value: V) -> Self {
        Self {
            value,
            stamp: Stamp::fresh(),
        }
    }

    /// The write that last changed the part.
    #[must_use]
    pub const fn stamp(&self) -> Stamp {
        self.stamp
    }

    /// The part, borrowed: what reading it through [`Deref`] gives, where a
    /// `const` reader cannot.
    #[must_use]
    pub const fn part(&self) -> &V {
        &self.value
    }

    /// Writes the part with `write`, which says whether it changed it, and
    /// takes a fresh stamp only where it did: a write that changes nothing is
    /// no change.
    ///
    /// # Returns
    ///
    /// What `write` returned.
    pub fn modify(&mut self, write: impl FnOnce(&mut V) -> bool) -> bool {
        let changed = write(&mut self.value);
        if changed {
            self.stamp = Stamp::fresh();
        }
        changed
    }

    /// Releases the capacity the part holds past its contents
    /// ([`Reclaim`]). What it holds is unchanged, so it keeps its stamp.
    pub fn reclaim(&mut self)
    where
        V: Reclaim,
    {
        self.value.reclaim();
    }

    /// The part, read by value.
    #[must_use]
    pub const fn held(&self) -> V
    where
        V: Copy,
    {
        self.value
    }
}

/// A part that can release the capacity it holds past its contents. What it
/// holds is the same afterwards, so releasing it is no write
/// ([`Stamped::reclaim`]).
pub trait Reclaim {
    /// Releases the capacity held past the contents.
    fn reclaim(&mut self);
}

impl<X> Reclaim for Vec<X> {
    fn reclaim(&mut self) {
        self.shrink_to_fit();
    }
}

impl<K, V: Reclaim> Reclaim for BTreeMap<K, V> {
    fn reclaim(&mut self) {
        self.values_mut().for_each(Reclaim::reclaim);
    }
}

impl<V: Clone> Clone for Stamped<V> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            stamp: self.stamp,
        }
    }
}

impl<V: Copy> Copy for Stamped<V> {}

impl<V: Default> Default for Stamped<V> {
    fn default() -> Self {
        Self::new(V::default())
    }
}

impl<V> Deref for Stamped<V> {
    type Target = V;

    fn deref(&self) -> &V {
        &self.value
    }
}

impl<V> DerefMut for Stamped<V> {
    fn deref_mut(&mut self) -> &mut V {
        self.stamp = Stamp::fresh();
        &mut self.value
    }
}

impl<V: fmt::Debug> fmt::Debug for Stamped<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.value.fmt(f)
    }
}

#[cfg(feature = "serde")]
impl<V: serde::Serialize> serde::Serialize for Stamped<V> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.value.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, V: serde::Deserialize<'de>> serde::Deserialize<'de> for Stamped<V> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        V::deserialize(deserializer).map(Self::new)
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::{Stamp, Stamped};

    /// **A write takes a stamp no other write has, and a clone keeps it.**
    /// Stamps drawn on two threads differ, a write to a part changes its
    /// stamp, a read does not, and a clone carries the stamp with the
    /// contents, so a restore from it is the state it was.
    #[test]
    fn a_write_takes_a_stamp_of_its_own_and_a_clone_keeps_it() {
        let here: Vec<Stamp> = (0..4).map(|_| Stamp::fresh()).collect();
        let there = thread::spawn(|| (0..4).map(|_| Stamp::fresh()).collect::<Vec<_>>())
            .join()
            .unwrap_or_default();
        for stamp in &here {
            assert!(!there.contains(stamp));
        }
        let mut part = Stamped::new(vec![1]);
        let made = part.stamp();
        let _ = part.len();
        assert_eq!(part.stamp(), made, "a read is no write");
        let snapshot = part.clone();
        part.push(2);
        assert_ne!(part.stamp(), made, "a write takes a fresh stamp");
        assert_eq!(snapshot.stamp(), made, "a clone keeps its stamp");
    }
}

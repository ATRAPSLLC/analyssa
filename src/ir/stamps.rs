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
    fmt,
    ops::{Deref, DerefMut},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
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
pub struct FunctionState([Stamp; 16]);

impl FunctionState {
    /// The state of a function whose parts carry `stamps`.
    #[must_use]
    pub const fn of(stamps: [Stamp; 16]) -> Self {
        Self(stamps)
    }
}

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

    /// The part, read by value.
    #[must_use]
    pub const fn held(&self) -> V
    where
        V: Copy,
    {
        self.value
    }
}

impl<V: Clone> Clone for Stamped<V> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            stamp: self.stamp,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.value.clone_from(&source.value);
        self.stamp = source.stamp;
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

/// Answers an analysis keeps with a function between questions, as of the
/// key they were found under: the function's [`FunctionState`], and
/// whatever else they depend on. A question under another key starts them
/// over, so an answer kept is the answer for the function as it stands.
///
/// One store serves a function and every copy of it ([`Clone`]): a copy at
/// the same state reads what the function found, and the function what the
/// copy did. Where another reader failed holding the store, nothing kept is
/// trusted: a question then starts from nothing, and nothing it finds is
/// kept.
pub struct Kept<K, V> {
    /// The answers and the key they were found under.
    kept: Arc<Mutex<Option<(K, V)>>>,
}

impl<K: PartialEq, V: Default> Kept<K, V> {
    /// `read` over the answers kept under `key`, started over where those
    /// kept are another key's.
    pub fn read<R>(&self, key: K, read: impl FnOnce(&mut V) -> R) -> R {
        let Ok(mut kept) = self.kept.lock() else {
            return read(&mut V::default());
        };
        if !kept.as_ref().is_some_and(|(at, _)| *at == key) {
            *kept = None;
        }
        let (_, answers) = kept.get_or_insert_with(|| (key, V::default()));
        read(answers)
    }
}

impl<K, V> Default for Kept<K, V> {
    fn default() -> Self {
        Self {
            kept: Arc::new(Mutex::new(None)),
        }
    }
}

impl<K, V> Clone for Kept<K, V> {
    /// The same store.
    fn clone(&self) -> Self {
        Self {
            kept: Arc::clone(&self.kept),
        }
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

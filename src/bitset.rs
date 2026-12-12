//! A bit vector for efficient set operations.
//!
//! This module provides a compact bit set implementation optimized for
//! set operations commonly used in data flow analysis and other algorithms
//! that track sets of entities identified by small integers.
//!
//! # Features
//!
//! - Efficient storage: 64 elements per word
//! - Set operations: union, intersection, difference
//! - Iteration over set elements
//! - Clone-on-write friendly design
//!
//! # Example
//!
//! ```rust
//! use analyssa::BitSet;
//!
//! let mut set = BitSet::new(100);
//! set.insert(0);
//! set.insert(50);
//! set.insert(99);
//!
//! assert!(set.contains(50));
//! assert_eq!(set.count(), 3);
//!
//! for idx in set.iter() {
//!     println!("Set contains: {}", idx);
//! }
//! ```

use std::{
    fmt,
    hash::{Hash, Hasher},
};

/// A bit vector for efficient set operations.
///
/// This is commonly used for analyses that track sets of definitions,
/// variables, or other entities identified by small integers.
#[derive(Clone, Default)]
pub struct BitSet {
    /// The bits, stored as a vector of words.
    ///
    /// May be shorter than `len.div_ceil(64)` - empty, in particular, for a set
    /// built by [`BitSet::lazy`] that has not been written to. Every absent word
    /// reads as zero. Because the same set therefore has more than one possible
    /// representation, `PartialEq`, `Eq` and `Hash` are implemented by hand over
    /// the *logical* contents rather than derived over these fields.
    words: Vec<u64>,
    /// The number of bits in the set.
    len: usize,
}

impl PartialEq for BitSet {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let words = self.len.div_ceil(64);
        (0..words).all(|i| {
            self.words.get(i).copied().unwrap_or(0) == other.words.get(i).copied().unwrap_or(0)
        })
    }
}

impl Eq for BitSet {}

impl Hash for BitSet {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len.hash(state);
        for i in 0..self.len.div_ceil(64) {
            self.words.get(i).copied().unwrap_or(0).hash(state);
        }
    }
}

impl BitSet {
    /// Creates a new empty bit set with the given capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let num_words = capacity.div_ceil(64);
        Self {
            words: vec![0; num_words],
            len: capacity,
        }
    }

    /// Creates a bit set of `capacity` bits whose backing words are not
    /// allocated until the first write.
    ///
    /// Reads are indistinguishable from [`new`](Self::new): every bit is clear,
    /// [`len`](Self::len) is `capacity`, and [`contains`](Self::contains) has
    /// the same bounds behaviour. The difference is that an all-clear set costs
    /// one `Vec` header instead of `capacity / 8` zeroed bytes.
    ///
    /// Use this where many sets are created and most stay empty: a set per
    /// graph node, where most nodes' sets stay empty, would otherwise be
    /// `O(V²)` bytes of memset to hold almost nothing.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use analyssa::bitset::BitSet;
    ///
    /// let mut set = BitSet::lazy(1024);
    /// assert_eq!(set.len(), 1024);
    /// assert!(!set.contains(500));
    /// assert!(set.is_empty());
    ///
    /// set.insert(500);
    /// assert!(set.contains(500));
    /// ```
    #[must_use]
    pub const fn lazy(capacity: usize) -> Self {
        Self {
            words: Vec::new(),
            len: capacity,
        }
    }

    /// Grows the set so `index` is representable, if it is not already.
    ///
    /// Used by containers keyed on SSA variable ids, which are sized from
    /// `var_id_bound()` but can be handed a larger id by malformed IR. Growing
    /// is the only option that neither loses the write (silently, so the value
    /// reads back as absent - "dead", for a liveness set) nor aborts the process
    /// on input the crate is specifically expected to survive.
    pub fn ensure_capacity(&mut self, index: usize) {
        let Some(required) = index.checked_add(1) else {
            return;
        };
        if required <= self.len {
            return;
        }
        self.len = required;
        if !self.words.is_empty() {
            self.words.resize(required.div_ceil(64), 0);
        }
    }

    /// Allocates the backing words if this set was created by
    /// [`lazy`](Self::lazy) and has not been written to yet.
    ///
    /// A set built by [`new`](Self::new) or [`full`](Self::full) always has its
    /// words allocated when `len > 0`, so this is a no-op for those.
    fn materialize(&mut self) {
        if self.words.is_empty() && self.len > 0 {
            self.words = vec![0; self.len.div_ceil(64)];
        }
    }

    /// Creates a new bit set with all bits set.
    #[must_use]
    pub fn full(capacity: usize) -> Self {
        let num_words = capacity.div_ceil(64);
        let mut words = vec![u64::MAX; num_words];

        // Clear the excess bits in the last word
        if !capacity.is_multiple_of(64)
            && let Some(last) = words.last_mut()
        {
            *last = (1u64 << (capacity % 64)).saturating_sub(1);
        }

        Self {
            words,
            len: capacity,
        }
    }

    /// Returns the capacity of this bit set.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the bit set has no bits set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// Sets the bit at the given index.
    ///
    /// Returns `true` if the bit was newly set (was previously unset). An
    /// index at or past [`Self::len`] names no bit of the set: nothing is set
    /// and the answer is `false`. An index can come from data that names a
    /// position outside the set (a terminator naming a block never
    /// recovered), or have been minted after the set was sized; neither is
    /// the set's to panic on.
    pub fn insert(&mut self, index: usize) -> bool {
        if index >= self.len {
            return false;
        }
        self.materialize();
        let word = index / 64;
        let bit = index % 64;
        let mask = 1u64 << bit;
        let Some(slot) = self.words.get_mut(word) else {
            return false;
        };
        let was_set = *slot & mask != 0;
        *slot |= mask;
        !was_set
    }

    /// Clears the bit at the given index; an index at or past [`Self::len`]
    /// names no bit, and nothing changes.
    pub fn remove(&mut self, index: usize) {
        let word = index / 64;
        let bit = index % 64;
        if let Some(slot) = self.words.get_mut(word) {
            *slot &= !(1u64 << bit);
        }
    }

    /// Returns `true` if the bit at the given index is set; an index at or
    /// past [`Self::len`] names no bit, and is not in the set.
    #[must_use]
    pub fn contains(&self, index: usize) -> bool {
        if index >= self.len {
            return false;
        }
        let word = index / 64;
        let bit = index % 64;
        self.words
            .get(word)
            .is_some_and(|w| (w & (1u64 << bit)) != 0)
    }

    /// Returns the number of bits set.
    #[must_use]
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Returns `true` if every bit in `0..len()` is set.
    ///
    /// Short-circuits on the first non-full word instead of popcounting the
    /// whole set, which is cheaper than comparing [`count`](Self::count) to
    /// [`len`](Self::len) for the common "is this a full set" lattice check.
    #[must_use]
    pub fn is_full(&self) -> bool {
        let full_words = self.len / 64;
        let rem = self.len % 64;
        for i in 0..full_words {
            match self.words.get(i) {
                Some(&w) if w == u64::MAX => {}
                _ => return false,
            }
        }
        if rem != 0 {
            // Low `rem` bits set, computed without subtraction.
            let mask = !(u64::MAX << rem);
            match self.words.get(full_words) {
                Some(&w) if (w & mask) == mask => {}
                _ => return false,
            }
        }
        true
    }

    /// Clears all bits.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Sets all bits.
    pub fn fill(&mut self) {
        self.materialize();
        self.words.fill(u64::MAX);
        // Clear excess bits in last word
        if !self.len.is_multiple_of(64)
            && let Some(last) = self.words.last_mut()
        {
            *last = (1u64 << (self.len % 64)).saturating_sub(1);
        }
    }

    /// Computes the union with another bit set (in place). When `other` has a
    /// set bit at or past this set's length, this set grows to `other.len()`
    /// first so every member of `other` is included.
    ///
    /// Returns `true` if `self` changed. When `false` is returned, neither
    /// `self.len()` nor its backing allocation is modified.
    pub fn union_with(&mut self, other: &Self) -> bool {
        let Some(last_nonzero) = other.words.iter().rposition(|&w| w != 0) else {
            // `other` is empty (lazy or eager): the union is a no-op, and
            // growing or materializing `self` for it would defeat laziness and
            // alter `self.len()`.
            return false;
        };
        let highest_word = other.words.get(last_nonzero).copied().unwrap_or(0);
        let highest_bit = last_nonzero
            .saturating_mul(64)
            .saturating_add(63usize.saturating_sub(highest_word.leading_zeros() as usize));
        if highest_bit >= self.len {
            self.ensure_capacity(other.len.saturating_sub(1));
        }
        self.materialize();
        let mut changed = false;
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            let old = *a;
            *a |= *b;
            changed |= old != *a;
        }
        changed
    }

    /// Computes the intersection with another bit set (in place). An index
    /// past `other`'s length is in no intersection with it.
    ///
    /// Returns `true` if `self` changed.
    pub fn intersect_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let mut others = other.words.iter();
        // A lazy `other` holds no word, and every word of `self` meets none.
        for a in &mut self.words {
            let old = *a;
            *a &= others.next().copied().unwrap_or(0);
            changed |= old != *a;
        }
        changed
    }

    /// Computes the difference with another bit set (in place).
    ///
    /// Removes all bits that are set in `other` from `self`; an index past
    /// either set's length is in only one of them, and stays as it is.
    /// Returns `true` if `self` changed.
    pub fn difference_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (a, b) in self.words.iter_mut().zip(other.words.iter()) {
            let old = *a;
            *a &= !*b;
            changed |= old != *a;
        }
        changed
    }

    /// Returns an iterator over the indices of set bits.
    pub fn iter(&self) -> BitSetIter<'_> {
        BitSetIter {
            set: self,
            word_idx: 0,
            bit_idx: 0,
        }
    }
}

impl fmt::Debug for BitSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{")?;
        let mut first = true;
        for i in self.iter() {
            if !first {
                write!(f, ", ")?;
            }
            write!(f, "{i}")?;
            first = false;
        }
        write!(f, "}}")
    }
}

/// Iterator over the set bits in a `BitSet`.
pub struct BitSetIter<'a> {
    set: &'a BitSet,
    word_idx: usize,
    bit_idx: usize,
}

impl Iterator for BitSetIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        while self.word_idx < self.set.words.len() {
            let word = *self.set.words.get(self.word_idx)?;
            // Mask off the bits we have already consumed in this word, then
            // jump straight to the next set bit. This makes iteration cost
            // O(set bits + words) instead of O(capacity): all-zero words and
            // long runs of zero bits are skipped in a single step.
            let masked = if self.bit_idx >= 64 {
                0
            } else {
                word & (u64::MAX << self.bit_idx)
            };
            if masked == 0 {
                self.word_idx = self.word_idx.saturating_add(1);
                self.bit_idx = 0;
                continue;
            }
            let bit = masked.trailing_zeros() as usize;
            let idx = self
                .word_idx
                .checked_mul(64)
                .and_then(|v| v.checked_add(bit))?;
            if idx >= self.set.len {
                return None;
            }
            self.bit_idx = bit.saturating_add(1);
            return Some(idx);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::hash::{BuildHasher, RandomState};

    use super::*;

    #[test]
    fn test_bitset_basic() {
        let mut bs = BitSet::new(100);
        assert!(bs.is_empty());
        assert_eq!(bs.count(), 0);

        bs.insert(0);
        bs.insert(50);
        bs.insert(99);

        assert!(!bs.is_empty());
        assert_eq!(bs.count(), 3);
        assert!(bs.contains(0));
        assert!(bs.contains(50));
        assert!(bs.contains(99));
        assert!(!bs.contains(1));
    }

    /// An index at or past the length names no bit: it is in no set, an
    /// insert of it sets nothing, and a removal of it changes nothing, one
    /// past the end, in the last word's spare bits and far past alike.
    #[test]
    fn an_index_past_the_length_names_no_bit() {
        let mut bs = BitSet::new(60);
        assert!(bs.insert(0), "newly set bit reports true");
        assert!(!bs.insert(0), "already-set bit reports false");
        assert!(bs.contains(0));
        assert!(!bs.contains(1));

        for index in [60, 63, 64, 1 << 20, usize::MAX] {
            assert!(!bs.contains(index), "{index} is in no set");
            assert!(!bs.insert(index), "{index} sets nothing");
            bs.remove(index);
        }
        assert_eq!(bs.count(), 1, "nothing out of range grew the set");
        assert_eq!(bs.len(), 60);
        assert!(!bs.is_full());
        bs.fill();
        assert_eq!(bs.count(), 60, "the spare bits stay clear");
    }

    /// Sets of different lengths combine as their members do: a union holds
    /// every member of both, growing to the longer; an intersection holds
    /// what both hold, nothing past the shorter; a difference takes away
    /// what the other holds and keeps what it cannot hold.
    #[test]
    fn sets_of_different_lengths_combine_by_their_members() {
        let of = |len: usize, members: &[usize]| {
            let mut set = BitSet::new(len);
            for &member in members {
                assert!(set.insert(member));
            }
            set
        };
        let members = |set: &BitSet| set.iter().collect::<Vec<_>>();

        let mut short = of(10, &[1, 9]);
        assert!(short.union_with(&of(200, &[9, 150])));
        assert_eq!(members(&short), vec![1, 9, 150]);
        assert!(short.len() > 150);
        let mut long = of(200, &[1, 150]);
        assert!(long.union_with(&of(10, &[2])));
        assert_eq!(members(&long), vec![1, 2, 150]);
        let before = long.clone();
        assert!(
            !long.union_with(&BitSet::lazy(500)),
            "a lazy empty set adds nothing"
        );
        assert_eq!(long, before);
        assert!(
            !long.union_with(&BitSet::new(500)),
            "an eager empty set adds nothing and preserves length"
        );
        assert_eq!(long, before);
        assert!(
            !long.union_with(&of(500, &[1, 150])),
            "a longer set whose bits are already present adds nothing and preserves length"
        );
        assert_eq!(long, before);

        let mut lazy = BitSet::lazy(16);
        lazy.ensure_capacity(200);
        assert_eq!(lazy.len(), 201);
        assert!(lazy.words.is_empty(), "ensure_capacity preserves laziness");
        assert_eq!(lazy, BitSet::new(201));

        let mut long = of(200, &[1, 9, 150]);
        assert!(long.intersect_with(&of(10, &[9])));
        assert_eq!(members(&long), vec![9]);
        let mut short = of(10, &[1, 9]);
        assert!(short.intersect_with(&of(200, &[1, 150])));
        assert_eq!(members(&short), vec![1]);
        let mut held = of(200, &[150]);
        assert!(
            held.intersect_with(&BitSet::new(10)),
            "a lazy empty set meets nothing"
        );
        assert!(held.is_empty());

        let mut long = of(200, &[1, 9, 150]);
        assert!(long.difference_with(&of(10, &[9])));
        assert_eq!(members(&long), vec![1, 150]);
        let mut short = of(10, &[1, 9]);
        assert!(short.difference_with(&of(200, &[1, 150])));
        assert_eq!(members(&short), vec![9]);
    }

    #[test]
    fn test_bitset_remove() {
        let mut bs = BitSet::new(100);
        bs.insert(42);
        assert!(bs.contains(42));

        bs.remove(42);
        assert!(!bs.contains(42));
    }

    #[test]
    fn test_bitset_full() {
        let bs = BitSet::full(100);
        assert_eq!(bs.count(), 100);
        for i in 0..100 {
            assert!(bs.contains(i), "bit {i} should be set");
        }
    }

    #[test]
    fn test_bitset_is_full() {
        // Empty capacity is vacuously full.
        assert!(BitSet::new(0).is_full());
        // Exercise both word-aligned and partial-word capacities.
        for cap in [1usize, 63, 64, 65, 100, 128, 129] {
            let full = BitSet::full(cap);
            assert!(full.is_full(), "full({cap}) should be full");
            assert_eq!(full.is_full(), full.count() == full.len());

            let mut almost = BitSet::full(cap);
            almost.remove(cap.saturating_sub(1));
            assert!(!almost.is_full(), "full({cap}) minus a bit is not full");

            assert!(!BitSet::new(cap).is_full() || cap == 0);
        }
    }

    /// A lazily-allocated set must be observationally identical to an eager one.
    /// It is used for the dominance-frontier rows, where most sets stay empty
    /// but any of them may be read, unioned, or intersected.
    #[test]
    fn lazy_sets_behave_exactly_like_eager_ones() {
        let eager = BitSet::new(200);
        let lazy = BitSet::lazy(200);

        assert_eq!(lazy.len(), eager.len());
        assert_eq!(lazy.is_empty(), eager.is_empty());
        assert_eq!(lazy.count(), eager.count());
        assert_eq!(lazy.is_full(), eager.is_full());
        assert_eq!(lazy.contains(0), eager.contains(0));
        assert_eq!(lazy.contains(199), eager.contains(199));
        assert_eq!(lazy.iter().count(), eager.iter().count());
        assert_eq!(lazy, eager, "an untouched lazy set equals an eager one");
    }

    /// `BitSet` is `Hash`, so the two representations of one set must hash
    /// alike or a lazy set and an eager set would land in different buckets.
    #[test]
    fn equal_sets_hash_equally_regardless_of_representation() {
        let hasher = RandomState::new();
        let mut lazy = BitSet::lazy(200);
        let mut eager = BitSet::new(200);

        assert_eq!(lazy, eager);
        assert_eq!(hasher.hash_one(&lazy), hasher.hash_one(&eager));

        lazy.insert(3);
        lazy.insert(150);
        eager.insert(3);
        eager.insert(150);
        assert_eq!(lazy, eager);
        assert_eq!(hasher.hash_one(&lazy), hasher.hash_one(&eager));

        // Different capacities are different sets even when both are empty.
        assert_ne!(BitSet::lazy(64), BitSet::lazy(128));
    }

    #[test]
    fn writing_to_a_lazy_set_allocates_it() {
        let mut set = BitSet::lazy(200);
        assert!(
            set.insert(64),
            "first insert must report the bit as newly set"
        );
        assert!(set.contains(64));
        assert!(!set.contains(63));
        assert_eq!(set.count(), 1);
        assert!(!set.is_empty());
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![64]);

        let mut eager = BitSet::new(200);
        eager.insert(64);
        assert_eq!(set, eager);
    }

    #[test]
    fn lazy_set_fill_and_is_full() {
        let mut set = BitSet::lazy(130);
        assert!(!set.is_full(), "an unallocated set is not full");
        set.fill();
        assert!(set.is_full());
        assert_eq!(set.count(), 130);
    }

    #[test]
    fn set_operations_against_a_lazy_operand() {
        // union with an all-clear lazy set changes nothing
        let mut a = BitSet::new(128);
        a.insert(1);
        a.insert(100);
        let lazy = BitSet::lazy(128);
        assert!(!a.union_with(&lazy));
        assert_eq!(a.count(), 2);

        // intersect with an all-clear lazy set empties the receiver
        let mut b = BitSet::new(128);
        b.insert(1);
        b.insert(100);
        assert!(
            b.intersect_with(&lazy),
            "intersection with the empty set changes b"
        );
        assert!(
            b.is_empty(),
            "intersecting with an all-clear set must clear b"
        );

        // difference against an all-clear lazy set changes nothing
        let mut c = BitSet::new(128);
        c.insert(7);
        assert!(!c.difference_with(&lazy));
        assert!(c.contains(7));

        // a lazy receiver is materialized by a union that has something to add
        let mut d = BitSet::lazy(128);
        let mut src = BitSet::new(128);
        src.insert(42);
        assert!(d.union_with(&src));
        assert!(d.contains(42));
        assert_eq!(d.count(), 1);
    }

    #[test]
    fn test_bitset_union() {
        let mut a = BitSet::new(100);
        let mut b = BitSet::new(100);

        a.insert(0);
        a.insert(1);
        b.insert(1);
        b.insert(2);

        let changed = a.union_with(&b);
        assert!(changed);
        assert!(a.contains(0));
        assert!(a.contains(1));
        assert!(a.contains(2));
        assert_eq!(a.count(), 3);
    }

    #[test]
    fn test_bitset_intersect() {
        let mut a = BitSet::new(100);
        let mut b = BitSet::new(100);

        a.insert(0);
        a.insert(1);
        a.insert(2);
        b.insert(1);
        b.insert(2);
        b.insert(3);

        let changed = a.intersect_with(&b);
        assert!(changed);
        assert!(!a.contains(0));
        assert!(a.contains(1));
        assert!(a.contains(2));
        assert!(!a.contains(3));
        assert_eq!(a.count(), 2);
    }

    #[test]
    fn test_bitset_difference() {
        let mut a = BitSet::new(100);
        let mut b = BitSet::new(100);

        a.insert(0);
        a.insert(1);
        a.insert(2);
        b.insert(1);

        let changed = a.difference_with(&b);
        assert!(changed);
        assert!(a.contains(0));
        assert!(!a.contains(1));
        assert!(a.contains(2));
        assert_eq!(a.count(), 2);
    }

    #[test]
    fn test_bitset_iter() {
        let mut bs = BitSet::new(100);
        bs.insert(5);
        bs.insert(42);
        bs.insert(99);

        let bits: Vec<_> = bs.iter().collect();
        assert_eq!(bits, vec![5, 42, 99]);
    }

    #[test]
    fn test_bitset_clear_fill() {
        let mut bs = BitSet::new(100);
        bs.insert(50);
        assert_eq!(bs.count(), 1);

        bs.clear();
        assert!(bs.is_empty());

        bs.fill();
        assert_eq!(bs.count(), 100);
    }
}

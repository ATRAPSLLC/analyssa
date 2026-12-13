//! Dense storage keyed by [`SsaVarId`].
//!
//! [`SsaVarId`] is a dense per-function index, so the natural storage for
//! "a value per variable" or "a set of variables" is a flat array - not a hash
//! map. [`VarSet`] and [`VarMap`] provide that, and encapsulate the two rules
//! that make it safe.
//!
//! # Why these exist
//!
//! The first rule is that [`SsaVarId::PLACEHOLDER`] is **not a variable**. It is
//! a sentinel meaning "no id assigned yet", used while phi placement runs before
//! renaming fills the real results in. Its `index()` is `u32::MAX - 1`, which
//! sits in the same numeric space as real indices, so code that treats an id as
//! an array subscript has to know to exclude it. Two failure modes follow when
//! it does not:
//!
//! - Sizing an allocation from "max id seen" yields ~4.29 billion entries. A
//!   `BitSet` that big is 512 MB, and the passes build eleven of them; a
//!   `Vec<Option<T>>` that big is tens of gigabytes and simply aborts.
//! - Inserting a placeholder into a set sized for real variables trips
//!   [`BitSet::insert`]'s bounds assertion.
//!
//! The second is that **a far id is not a reason to size anything**. Malformed
//! or deserialized IR can name any 32-bit id, and a container that grows to hold
//! it asks for gigabytes the way the placeholder does. Both containers size
//! their dense part by the count they are made for and hold an id at or above
//! it in an ordered part, one entry each.
//!
//! Both were reachable in practice. Rather than repeat the checks at every call
//! site - where a new site silently reintroduces the bug - the rules live here:
//! a placeholder is ignored on write and never present on read, and a far id
//! costs one entry. Callers pass [`SsaVarId`] values directly and cannot forget.
//!
//! Sizes come from
//! [`SsaFunction::var_id_bound`](crate::ir::function::SsaFunction::var_id_bound),
//! the allocator's high-water mark, which a malformed id cannot inflate.

use std::{
    array,
    collections::{BTreeMap, BTreeSet, btree_map},
    iter::Enumerate,
    slice,
    sync::Arc,
    vec,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{BitSet, ir::variable::SsaVarId};

/// A set of [`SsaVarId`]s: a [`BitSet`] over the ids below the count it was made
/// for, and an ordered set for the ids at or above it.
///
/// Replaces the `BitSet::new(ssa.var_id_capacity())` /
/// `set.insert(var.index())` pairing, which required every call site to
/// remember that [`SsaVarId::PLACEHOLDER`] must not be inserted and sized the
/// bits by the largest id the function names. Membership of a placeholder is
/// always `false`, and inserting one is a no-op.
///
/// An id at or above the count is malformed or deserialized IR that a scan has
/// to tolerate, not size an allocation for: it is held in the ordered set and
/// costs one entry. Either way it is held, so a write is never lost and the
/// variable never reads back as absent. Iteration is in ascending id order
/// across both parts, and two sets holding the same ids compare equal however
/// each was sized; a [`Default`] set holds every id in the ordered set.
#[derive(Debug, Clone)]
pub struct VarSet {
    /// One bit per variable index below the count the set was made for.
    bits: BitSet,
    /// The ids at or above [`Self::bits`]'s capacity.
    beyond: BTreeSet<SsaVarId>,
}

impl VarSet {
    /// Creates an empty set with a bit for each id below `count`.
    ///
    /// Size it from
    /// [`SsaFunction::var_id_bound`](crate::ir::function::SsaFunction::var_id_bound).
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            bits: BitSet::new(count),
            beyond: BTreeSet::new(),
        }
    }

    /// Adds `var` to the set, returning `true` if it was not already present.
    ///
    /// Returns `false` for [`SsaVarId::PLACEHOLDER`], which is not a variable
    /// this set can describe.
    ///
    /// An id at or above the set's count is held beyond the bits rather than
    /// dropped. These sets are sized from `var_id_bound()`, but malformed IR -
    /// an op naming a variable the allocator never issued - can carry a larger
    /// id. Silently ignoring such a write makes the variable read back as
    /// *absent*, and for a liveness or used-variable set absent means "dead", so
    /// the value would be dropped by the very pass that should have kept it.
    ///
    /// Holding it beyond the bits is also why this does not grow them: the
    /// crate's inputs are attacker-controlled binaries, and an id of three
    /// billion would otherwise size the bits by hundreds of megabytes.
    pub fn insert(&mut self, var: SsaVarId) -> bool {
        if var.is_placeholder() {
            return false;
        }
        let index = var.index();
        if index < self.bits.len() {
            self.bits.insert(index)
        } else {
            self.beyond.insert(var)
        }
    }

    /// Returns `true` when `var` is in the set.
    #[must_use]
    pub fn contains(&self, var: SsaVarId) -> bool {
        if var.is_placeholder() {
            return false;
        }
        let index = var.index();
        if index < self.bits.len() {
            self.bits.contains(index)
        } else {
            self.beyond.contains(&var)
        }
    }

    /// Removes `var` from the set, returning `true` if it was present.
    pub fn remove(&mut self, var: SsaVarId) -> bool {
        if !self.contains(var) {
            return false;
        }
        let index = var.index();
        if index < self.bits.len() {
            self.bits.remove(index);
            true
        } else {
            self.beyond.remove(&var)
        }
    }

    /// Returns the number of variables in the set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bits.count().saturating_add(self.beyond.len())
    }

    /// Returns `true` when the set holds no variables.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.beyond.is_empty() && self.bits.is_empty()
    }

    /// Iterates the set's variables in ascending index order.
    pub fn iter(&self) -> impl Iterator<Item = SsaVarId> + '_ {
        self.bits
            .iter()
            .map(SsaVarId::from_index)
            .chain(self.beyond.iter().copied())
    }
}

impl Default for VarSet {
    fn default() -> Self {
        Self::new(0)
    }
}

impl PartialEq for VarSet {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl Eq for VarSet {}

/// A map from [`SsaVarId`] to `T`, held in a slot per variable.
///
/// The dense counterpart to a `HashMap<SsaVarId, T>` or a `BTreeMap`.
/// `SsaVarId` is an index, so hashing it is pure overhead - the default
/// `RandomState` runs SipHash on every insert and lookup - and a tree holds its
/// entries in nodes that are partly empty and carry their own bookkeeping,
/// which for small entries is most of what they cost. A slot per id costs the
/// entry and the slots of the ids between, and finds it without a search.
///
/// # Dense and beyond
///
/// The ids below the count the map was made for index a vector of slots. The
/// vector ends at the highest of them held and grows by exactly what an id
/// needs, so no slack outlives a growth. An id at or above the count is
/// malformed or deserialized IR that a scan has to tolerate, not size an
/// allocation for: it is held in an ordered map and costs one entry. Either way
/// it is held, and a write is never lost.
///
/// Iteration is in ascending id order across both parts, as an ordered map
/// iterates, and two maps holding the same entries compare equal however each
/// was made.
///
/// A map made without a count has none to size by. One collected from entries
/// or deserialized keeps the ids below twice its entry count in the vector,
/// which holds dense ids and sends a far one to the ordered map; a [`Default`]
/// map holds everything in the ordered map.
///
/// Follows the same placeholder rule as [`VarSet`]: writing under
/// [`SsaVarId::PLACEHOLDER`] is a no-op and reading it yields `None`.
#[derive(Debug, Clone)]
pub struct VarMap<T> {
    /// The entry of variable `i` at slot `i`, for the ids below [`Self::dense`];
    /// ends at the highest id held.
    slots: Vec<Option<T>>,
    /// The ids below this index the slots; the ones at or above it are in
    /// [`Self::beyond`].
    dense: usize,
    /// The entries of the ids at or above [`Self::dense`].
    beyond: BTreeMap<SsaVarId, T>,
    /// How many entries are held.
    len: usize,
}

impl<T> VarMap<T> {
    /// Creates an empty map for the ids below `count`.
    ///
    /// Size it from
    /// [`SsaFunction::var_id_bound`](crate::ir::function::SsaFunction::var_id_bound).
    /// Room for `count` slots is reserved exactly, so a map that fills up does
    /// not grow.
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            slots: Vec::with_capacity(count),
            dense: count,
            beyond: BTreeMap::new(),
            len: 0,
        }
    }

    /// Reserves an empty union's dense span without promoting far ids to slots.
    ///
    /// The smaller dense bound keeps every overflow id in overflow storage.
    /// Dense capacity covers the existing spans under that bound, so ordered
    /// insertion initializes holes without repeated reallocation.
    pub fn empty_union(&self, other: &Self) -> Self {
        let dense = self.dense.min(other.dense);
        let capacity = self.slots.len().max(other.slots.len()).min(dense);

        Self {
            slots: Vec::with_capacity(capacity),
            dense,
            beyond: BTreeMap::new(),
            len: 0,
        }
    }

    /// Returns the number of entries held.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no entry is held.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the entry for `var`, or `None` if it has none.
    #[must_use]
    pub fn get(&self, var: SsaVarId) -> Option<&T> {
        if var.is_placeholder() {
            return None;
        }
        let index = var.index();
        if index >= self.dense {
            return self.beyond.get(&var);
        }
        self.slots.get(index).and_then(Option::as_ref)
    }

    /// Returns a mutable reference to `var`'s entry, or `None` if it has none.
    ///
    /// Follows the same rules as [`Self::get`]: [`SsaVarId::PLACEHOLDER`] has no
    /// entry.
    pub fn get_mut(&mut self, var: SsaVarId) -> Option<&mut T> {
        if var.is_placeholder() {
            return None;
        }
        let index = var.index();
        if index >= self.dense {
            return self.beyond.get_mut(&var);
        }
        self.slots.get_mut(index).and_then(Option::as_mut)
    }

    /// Returns `true` when `var` has an entry.
    #[must_use]
    pub fn contains(&self, var: SsaVarId) -> bool {
        self.get(var).is_some()
    }

    /// Inserts `value` for `var`, returning the entry it replaces.
    ///
    /// Ignores [`SsaVarId::PLACEHOLDER`], which is not a variable: the value is
    /// dropped and nothing is replaced. An id at or above the map's count is
    /// held beyond the slots, not dropped.
    pub fn insert(&mut self, var: SsaVarId, value: T) -> Option<T> {
        if var.is_placeholder() {
            return None;
        }
        let index = var.index();
        let replaced = if index >= self.dense {
            self.beyond.insert(var, value)
        } else {
            let wanted = index.saturating_add(1);
            if wanted > self.slots.len() {
                self.slots
                    .reserve_exact(wanted.saturating_sub(self.slots.len()));
                self.slots.resize_with(wanted, || None);
            }
            self.slots.get_mut(index)?.replace(value)
        };
        if replaced.is_none() {
            self.len = self.len.saturating_add(1);
        }
        replaced
    }

    /// Returns `var`'s entry, creating it from `make` when it has none.
    ///
    /// `None` only for [`SsaVarId::PLACEHOLDER`], which is not a variable and
    /// takes no entry; `make` is then not called.
    pub fn get_or_insert_with(
        &mut self,
        var: SsaVarId,
        make: impl FnOnce() -> T,
    ) -> Option<&mut T> {
        if var.is_placeholder() {
            return None;
        }
        if !self.contains(var) {
            self.insert(var, make());
        }
        self.get_mut(var)
    }

    /// Inserts `value` only when `var` has no entry yet.
    pub fn or_insert(&mut self, var: SsaVarId, value: T) {
        if !self.contains(var) {
            self.insert(var, value);
        }
    }

    /// Removes the entry for `var`, returning it.
    pub fn remove(&mut self, var: SsaVarId) -> Option<T> {
        if var.is_placeholder() {
            return None;
        }
        let index = var.index();
        let removed = if index >= self.dense {
            self.beyond.remove(&var)
        } else {
            self.slots.get_mut(index)?.take()
        };
        if removed.is_some() {
            self.len = self.len.saturating_sub(1);
        }
        removed
    }

    /// Keeps the entries `keep` answers `true` for, visiting them in ascending
    /// id order.
    pub fn retain(&mut self, mut keep: impl FnMut(SsaVarId, &mut T) -> bool) {
        let mut dropped = 0usize;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if let Some(entry) = slot
                && !keep(SsaVarId::from_index(index), entry)
            {
                *slot = None;
                dropped = dropped.saturating_add(1);
            }
        }
        let held = self.beyond.len();
        self.beyond.retain(|var, entry| keep(*var, entry));
        dropped = dropped.saturating_add(held.saturating_sub(self.beyond.len()));
        self.len = self.len.saturating_sub(dropped);
    }

    /// Returns the entries with their ids, in ascending id order.
    pub fn iter(&self) -> VarMapIter<'_, T> {
        VarMapIter {
            slots: self.slots.iter().enumerate(),
            beyond: self.beyond.iter(),
        }
    }

    /// Returns the ids of the entries held, in ascending order.
    pub fn keys(&self) -> impl DoubleEndedIterator<Item = SsaVarId> + '_ {
        self.iter().map(|(var, _)| var)
    }

    /// Returns these entries transformed by `convert`, each under the id it was
    /// held under.
    ///
    /// The slots carry over as they are, and the result holds no more than they
    /// need.
    #[must_use]
    pub fn map<U>(self, mut convert: impl FnMut(SsaVarId, T) -> U) -> VarMap<U> {
        let mut slots: Vec<Option<U>> = self
            .slots
            .into_iter()
            .enumerate()
            .map(|(index, slot)| slot.map(|entry| convert(SsaVarId::from_index(index), entry)))
            .collect();
        slots.shrink_to_fit();
        VarMap {
            slots,
            dense: self.dense,
            beyond: self
                .beyond
                .into_iter()
                .map(|(var, entry)| (var, convert(var, entry)))
                .collect(),
            len: self.len,
        }
    }
}

impl<T> Default for VarMap<T> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<T: PartialEq> PartialEq for VarMap<T> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

impl<T: Eq> Eq for VarMap<T> {}

/// The entries of a [`VarMap`] with their ids, borrowed.
pub struct VarMapIter<'a, T> {
    /// The slots not yet visited, numbered by id.
    slots: Enumerate<slice::Iter<'a, Option<T>>>,
    /// The entries beyond the slots not yet visited.
    beyond: btree_map::Iter<'a, SsaVarId, T>,
}

impl<'a, T> Iterator for VarMapIter<'a, T> {
    type Item = (SsaVarId, &'a T);

    fn next(&mut self) -> Option<Self::Item> {
        self.slots
            .find_map(|(index, slot)| Some((SsaVarId::from_index(index), slot.as_ref()?)))
            .or_else(|| self.beyond.next().map(|(var, entry)| (*var, entry)))
    }
}

impl<T> DoubleEndedIterator for VarMapIter<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if let Some((var, entry)) = self.beyond.next_back() {
            return Some((*var, entry));
        }
        loop {
            let (index, slot) = self.slots.next_back()?;
            if let Some(entry) = slot {
                return Some((SsaVarId::from_index(index), entry));
            }
        }
    }
}

impl<'a, T> IntoIterator for &'a VarMap<T> {
    type Item = (SsaVarId, &'a T);
    type IntoIter = VarMapIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The entries of a [`VarMap`] with their ids, owned.
pub struct VarMapIntoIter<T> {
    /// The slots not yet visited, numbered by id.
    slots: Enumerate<vec::IntoIter<Option<T>>>,
    /// The entries beyond the slots not yet visited.
    beyond: btree_map::IntoIter<SsaVarId, T>,
}

impl<T> Iterator for VarMapIntoIter<T> {
    type Item = (SsaVarId, T);

    fn next(&mut self) -> Option<Self::Item> {
        self.slots
            .find_map(|(index, slot)| Some((SsaVarId::from_index(index), slot?)))
            .or_else(|| self.beyond.next())
    }
}

impl<T> IntoIterator for VarMap<T> {
    type Item = (SsaVarId, T);
    type IntoIter = VarMapIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        VarMapIntoIter {
            slots: self.slots.into_iter().enumerate(),
            beyond: self.beyond.into_iter(),
        }
    }
}

impl<T> FromIterator<(SsaVarId, T)> for VarMap<T> {
    /// Collects the entries, the last of two under one id winning.
    ///
    /// The ids below twice the number of entries take slots, sized to the
    /// highest of them; a far id, which has no count to be measured against, is
    /// held beyond them.
    fn from_iter<I: IntoIterator<Item = (SsaVarId, T)>>(entries: I) -> Self {
        let entries: Vec<(SsaVarId, T)> = entries
            .into_iter()
            .filter(|(var, _)| !var.is_placeholder())
            .collect();
        let dense = entries.len().saturating_mul(2);
        let top = entries
            .iter()
            .map(|(var, _)| var.index().saturating_add(1))
            .filter(|&wanted| wanted <= dense)
            .max()
            .unwrap_or(0);
        let mut map = Self::new(top);
        map.dense = dense;
        map.extend(entries);
        map
    }
}

impl<T> Extend<(SsaVarId, T)> for VarMap<T> {
    fn extend<I: IntoIterator<Item = (SsaVarId, T)>>(&mut self, entries: I) {
        for (var, entry) in entries {
            self.insert(var, entry);
        }
    }
}

#[cfg(feature = "serde")]
impl<T: Serialize> Serialize for VarMap<T> {
    /// Serializes as the map from id to entry, as an ordered map does.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.iter())
    }
}

#[cfg(feature = "serde")]
impl<'de, T: Deserialize<'de>> Deserialize<'de> for VarMap<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(BTreeMap::<SsaVarId, T>::deserialize(deserializer)?
            .into_iter()
            .collect())
    }
}

/// Low id bits that select a slot inside one [`SharedVarMap`] page.
const SHARED_PAGE_BITS: u32 = 4;

/// Slots one [`SharedVarMap`] page holds.
const SHARED_PAGE_SLOTS: usize = 1_usize.wrapping_shl(SHARED_PAGE_BITS);

/// The low id bits that select a slot inside one page.
const SHARED_PAGE_MASK: usize = SHARED_PAGE_SLOTS.wrapping_sub(1);

/// The slots of one [`SharedVarMap`] page: consecutive ids from a multiple of
/// [`SHARED_PAGE_SLOTS`].
type SharedPage<T> = [Option<T>; SHARED_PAGE_SLOTS];

/// A map from [`SsaVarId`] to `T` whose copies share their storage until one
/// of them writes.
///
/// A [`VarMap`] holds a slot per id, so copying one costs every slot up to the
/// highest id held. A map that is copied far more often than it is written -
/// one activation's values in an execution state that is snapshot at every
/// block a path reaches - pays that on each copy. This map keeps its slots in
/// pages of 16 ids behind a shared page table: a clone shares the table and
/// every page, and the first write after it copies the table and the one
/// page it lands in, small enough that a write copies little beside the slot
/// it writes. A read finds its entry by two indexes.
///
/// The rules are [`VarMap`]'s. The ids below the count the map was made for
/// are paged, and a page is made only when an id in it is written; an id at or
/// above the count is held in an ordered part, one entry each. Writing under
/// [`SsaVarId::PLACEHOLDER`] is a no-op and reading it yields `None`.
/// Iteration is in ascending id order, and two maps holding the same entries
/// compare equal however each was made.
#[derive(Debug, Clone)]
pub struct SharedVarMap<T> {
    /// The pages by number, `id >> SHARED_PAGE_BITS`, for the ids below
    /// [`Self::dense`]; ends at the highest page written.
    pages: Arc<Vec<Option<Arc<SharedPage<T>>>>>,
    /// The ids below this index are paged; the ones at or above it are in
    /// [`Self::beyond`].
    dense: usize,
    /// The entries of the ids at or above [`Self::dense`].
    beyond: Arc<BTreeMap<SsaVarId, T>>,
    /// How many entries are held.
    len: usize,
}

impl<T: Clone> SharedVarMap<T> {
    /// Creates an empty map for the ids below `count`.
    ///
    /// Size it from
    /// [`SsaFunction::var_id_bound`](crate::ir::function::SsaFunction::var_id_bound).
    /// Nothing is allocated until an entry is written.
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            pages: Arc::new(Vec::new()),
            dense: count,
            beyond: Arc::new(BTreeMap::new()),
            len: 0,
        }
    }

    /// Returns an empty map for the entries of this map and `other` together.
    ///
    /// The smaller count bounds the paged ids, so an id either map holds
    /// beyond its count stays in the ordered part.
    #[must_use]
    pub fn empty_union(&self, other: &Self) -> Self {
        Self::new(self.dense.min(other.dense))
    }

    /// Returns the number of entries held.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no entry is held.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the entry for `var`, or `None` if it has none.
    #[must_use]
    pub fn get(&self, var: SsaVarId) -> Option<&T> {
        if var.is_placeholder() {
            return None;
        }
        let index = var.index();
        if index >= self.dense {
            return self.beyond.get(&var);
        }
        self.pages
            .get(index >> SHARED_PAGE_BITS)?
            .as_ref()?
            .get(index & SHARED_PAGE_MASK)?
            .as_ref()
    }

    /// Inserts `value` for `var`, returning the entry it replaces.
    ///
    /// Copies the page table and the page `var` lands in when another map
    /// shares them. Ignores [`SsaVarId::PLACEHOLDER`], which is not a variable:
    /// the value is dropped and nothing is replaced. An id at or above the
    /// map's count is held in the ordered part, not dropped.
    pub fn insert(&mut self, var: SsaVarId, value: T) -> Option<T> {
        if var.is_placeholder() {
            return None;
        }
        let index = var.index();
        let replaced = if index >= self.dense {
            Arc::make_mut(&mut self.beyond).insert(var, value)
        } else {
            let number = index >> SHARED_PAGE_BITS;
            let pages = Arc::make_mut(&mut self.pages);
            if number >= pages.len() {
                pages.resize_with(number.saturating_add(1), || None);
            }
            let page = pages
                .get_mut(number)?
                .get_or_insert_with(|| Arc::new(array::from_fn(|_| None)));
            Arc::make_mut(page)
                .get_mut(index & SHARED_PAGE_MASK)?
                .replace(value)
        };
        if replaced.is_none() {
            self.len = self.len.saturating_add(1);
        }
        replaced
    }

    /// Iterates the entries in ascending id order.
    pub fn iter(&self) -> impl Iterator<Item = (SsaVarId, &T)> + '_ {
        self.pages
            .iter()
            .enumerate()
            .filter_map(|(number, page)| {
                Some((number.wrapping_shl(SHARED_PAGE_BITS), page.as_ref()?))
            })
            .flat_map(|(first, page)| {
                page.iter().enumerate().filter_map(move |(slot, entry)| {
                    Some((SsaVarId::from_index(first | slot), entry.as_ref()?))
                })
            })
            .chain(self.beyond.iter().map(|(var, entry)| (*var, entry)))
    }

    /// Visits every entry mutably, in ascending id order, copying the page
    /// table, each page holding an entry and the ordered part where another
    /// map shares them.
    pub fn for_each_mut(&mut self, mut visit: impl FnMut(&mut T)) {
        if self.len == 0 {
            return;
        }
        for page in Arc::make_mut(&mut self.pages).iter_mut().flatten() {
            for entry in Arc::make_mut(page).iter_mut().flatten() {
                visit(entry);
            }
        }
        if !self.beyond.is_empty() {
            for entry in Arc::make_mut(&mut self.beyond).values_mut() {
                visit(entry);
            }
        }
    }

    /// Drops the entries whose ids `keep` refuses, asking it once of each id
    /// held, and returns whether any was dropped.
    ///
    /// Copies the page table, each page an entry is dropped from and the
    /// ordered part only where an entry leaves it: a map that keeps every
    /// entry still shares all it shared. A page left with no entry is let go.
    pub fn retain(&mut self, mut keep: impl FnMut(SsaVarId) -> bool) -> bool {
        let held = self.len;
        for number in 0..self.pages.len() {
            let Some(page) = self.pages.get(number).and_then(Option::as_ref) else {
                continue;
            };
            let first = number.wrapping_shl(SHARED_PAGE_BITS);
            // The slots of the page whose entries leave, one bit each.
            let leaving = page
                .iter()
                .enumerate()
                .filter(|(slot, entry)| {
                    entry.is_some() && !keep(SsaVarId::from_index(first | slot))
                })
                .fold(0_u32, |leaving, (slot, _)| {
                    leaving | 1_u32.wrapping_shl(u32::try_from(slot).unwrap_or(0))
                });
            if leaving == 0 {
                continue;
            }
            let Some(entry) = Arc::make_mut(&mut self.pages).get_mut(number) else {
                continue;
            };
            if let Some(page) = entry {
                let slots = Arc::make_mut(page);
                for (slot, held) in slots.iter_mut().enumerate() {
                    if leaving & 1_u32.wrapping_shl(u32::try_from(slot).unwrap_or(0)) != 0 {
                        *held = None;
                    }
                }
                if slots.iter().all(Option::is_none) {
                    *entry = None;
                }
            }
            let left = usize::try_from(leaving.count_ones()).unwrap_or(0);
            self.len = self.len.saturating_sub(left);
        }
        let leaving: Vec<SsaVarId> = self
            .beyond
            .keys()
            .copied()
            .filter(|var| !keep(*var))
            .collect();
        if !leaving.is_empty() {
            let beyond = Arc::make_mut(&mut self.beyond);
            for var in &leaving {
                beyond.remove(var);
            }
            self.len = self.len.saturating_sub(leaving.len());
        }
        self.len != held
    }

    /// Whether this map and `other` share every page and their ordered part:
    /// one is an unwritten copy of the other, and they hold the same entries.
    #[must_use]
    pub fn shares(&self, other: &Self) -> bool {
        self.dense == other.dense
            && Arc::ptr_eq(&self.pages, &other.pages)
            && Arc::ptr_eq(&self.beyond, &other.beyond)
    }

    /// Whether `each` accepts every id this map or `other` holds outside the
    /// pages and the ordered part the two share, visiting them in ascending
    /// id order and stopping at the first it refuses. Nothing is allocated,
    /// and an id held in both maps may be visited twice.
    ///
    /// A page both maps share holds the same entries in each, so a test
    /// that accepts any id two maps hold alike accepts it unread, as
    /// [`Self::union_with`] shares such a page unread.
    pub fn all_unshared(&self, other: &Self, mut each: impl FnMut(SsaVarId) -> bool) -> bool {
        if self.shares(other) {
            return true;
        }
        if self.dense != other.dense {
            return self.iter().chain(other.iter()).all(|(var, _)| each(var));
        }
        let count = self.pages.len().max(other.pages.len());
        for number in 0..count {
            let left = self.pages.get(number).and_then(Option::as_ref);
            let right = other.pages.get(number).and_then(Option::as_ref);
            if let (Some(left), Some(right)) = (left, right)
                && Arc::ptr_eq(left, right)
            {
                continue;
            }
            let held = |side: Option<&Arc<SharedPage<T>>>, slot: usize| {
                side.and_then(|page| page.get(slot))
                    .is_some_and(Option::is_some)
            };
            let first = number.wrapping_shl(SHARED_PAGE_BITS);
            for slot in 0..SHARED_PAGE_SLOTS {
                if (held(left, slot) || held(right, slot))
                    && !each(SsaVarId::from_index(first | slot))
                {
                    return false;
                }
            }
        }
        Arc::ptr_eq(&self.beyond, &other.beyond)
            || self
                .beyond
                .keys()
                .chain(other.beyond.keys())
                .all(|var| each(*var))
    }

    /// Returns the map holding, for every id this map or `other` holds, the
    /// entry `combine` gives it from the entries the two maps hold of it, or
    /// `None` as soon as `combine` gives none.
    ///
    /// An id both maps hold equal keeps that entry, `combine` not asked: a
    /// page both maps still share, and an ordered part they share, is shared
    /// by the result without being read, so joining a map with a copy of
    /// itself passes over its page table and makes no page. A page whose every
    /// entry `combine` gives as one map's page holds it is that page, shared,
    /// and where every page is one map's and the two share their ordered
    /// part, so is the page table: the union shares with that map
    /// ([`Self::shares`]) and the next union with it reads nothing.
    pub fn union_with(
        &self,
        other: &Self,
        mut combine: impl FnMut(SsaVarId, Option<&T>, Option<&T>) -> Option<T>,
    ) -> Option<Self>
    where
        T: PartialEq,
    {
        if self.shares(other) {
            return Some(self.clone());
        }
        let mut joined = self.empty_union(other);
        if self.dense != other.dense {
            for (var, _) in self.iter().chain(other.iter()) {
                if joined.get(var).is_none() {
                    let entry = match (self.get(var), other.get(var)) {
                        (Some(left), Some(right)) if left == right => left.clone(),
                        (left, right) => combine(var, left, right)?,
                    };
                    joined.insert(var, entry);
                }
            }
            return Some(joined);
        }
        let count = self.pages.len().max(other.pages.len());
        let mut pages = Vec::with_capacity(count);
        // Whether every page so far is this map's, or `other`'s.
        let (mut mine, mut theirs) = (true, true);
        for number in 0..count {
            let left = self.pages.get(number).and_then(Option::as_ref);
            let right = other.pages.get(number).and_then(Option::as_ref);
            let page = match (left, right) {
                (Some(left), Some(right)) if Arc::ptr_eq(left, right) => Some(Arc::clone(left)),
                (None, None) => None,
                _ => {
                    let first = number.wrapping_shl(SHARED_PAGE_BITS);
                    let mut page: SharedPage<T> = array::from_fn(|_| None);
                    // Whether every entry is the one this page or the other holds.
                    let (mut as_left, mut as_right) = (left.is_some(), right.is_some());
                    for (slot, entry) in page.iter_mut().enumerate() {
                        let held = left
                            .and_then(|page| page.get(slot))
                            .and_then(Option::as_ref);
                        let theirs = right
                            .and_then(|page| page.get(slot))
                            .and_then(Option::as_ref);
                        match (held, theirs) {
                            (Some(left), Some(right)) if left == right => {
                                *entry = Some(left.clone());
                            }
                            (None, None) => {}
                            _ => {
                                let combined =
                                    combine(SsaVarId::from_index(first | slot), held, theirs)?;
                                as_left &= held == Some(&combined);
                                as_right &= theirs == Some(&combined);
                                *entry = Some(combined);
                            }
                        }
                    }
                    match (left, right) {
                        (Some(left), _) if as_left => Some(Arc::clone(left)),
                        (_, Some(right)) if as_right => Some(Arc::clone(right)),
                        _ => page.iter().any(Option::is_some).then(|| Arc::new(page)),
                    }
                }
            };
            let same = |side: &Self| match (side.pages.get(number).and_then(Option::as_ref), &page)
            {
                (Some(held), Some(page)) => Arc::ptr_eq(held, page),
                (None, None) => true,
                _ => false,
            };
            mine &= same(self);
            theirs &= same(other);
            if let Some(page) = &page {
                joined.len = joined
                    .len
                    .saturating_add(page.iter().filter(|entry| entry.is_some()).count());
            }
            pages.push(page);
        }
        let shared_beyond = Arc::ptr_eq(&self.beyond, &other.beyond);
        // Every page one map's, and the ordered part shared: the union is
        // that map.
        if shared_beyond && mine && self.pages.len() == count {
            return Some(self.clone());
        }
        if shared_beyond && theirs && other.pages.len() == count {
            return Some(other.clone());
        }
        joined.pages = Arc::new(pages);
        if shared_beyond {
            joined.len = joined.len.saturating_add(self.beyond.len());
            joined.beyond = Arc::clone(&self.beyond);
        } else {
            for var in self.beyond.keys().chain(other.beyond.keys()) {
                if joined.get(*var).is_none() {
                    let entry = match (self.beyond.get(var), other.beyond.get(var)) {
                        (Some(left), Some(right)) if left == right => left.clone(),
                        (left, right) => combine(*var, left, right)?,
                    };
                    joined.insert(*var, entry);
                }
            }
        }
        Some(joined)
    }
}

impl<T: Clone> Default for SharedVarMap<T> {
    fn default() -> Self {
        Self::new(0)
    }
}

impl<T: Clone + PartialEq> PartialEq for SharedVarMap<T> {
    /// Maps made for the same count hold each id in the same page or the
    /// same ordered part, so they compare page by page, and a page or part
    /// both still share is equal without reading it.
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        if self.dense != other.dense {
            return self.iter().eq(other.iter());
        }
        if !Arc::ptr_eq(&self.beyond, &other.beyond) && self.beyond != other.beyond {
            return false;
        }
        if Arc::ptr_eq(&self.pages, &other.pages) {
            return true;
        }
        let count = self.pages.len().max(other.pages.len());
        (0..count).all(|number| {
            let left = self.pages.get(number).and_then(Option::as_ref);
            let right = other.pages.get(number).and_then(Option::as_ref);
            match (left, right) {
                (Some(left), Some(right)) => Arc::ptr_eq(left, right) || left == right,
                (Some(page), None) | (None, Some(page)) => page.iter().all(Option::is_none),
                (None, None) => true,
            }
        })
    }
}

impl<T: Clone> SharedVarMap<T> {
    /// Returns `true` when both maps hold the same keys and `predicate` holds
    /// for every pair of values on pages not already shared by pointer.
    ///
    /// Pages shared by [`Arc::ptr_eq`] are assumed reflexive under `predicate`
    /// and skipped in constant time.
    pub fn all_entries_match(
        &self,
        other: &Self,
        mut predicate: impl FnMut(&T, &T) -> bool,
    ) -> bool {
        if self.len != other.len {
            return false;
        }
        if self.dense != other.dense {
            return self
                .iter()
                .zip(other.iter())
                .all(|((lk, lv), (rk, rv))| lk == rk && predicate(lv, rv));
        }
        if !Arc::ptr_eq(&self.beyond, &other.beyond) {
            if self.beyond.len() != other.beyond.len() {
                return false;
            }
            if !self
                .beyond
                .iter()
                .zip(other.beyond.iter())
                .all(|((lk, lv), (rk, rv))| lk == rk && predicate(lv, rv))
            {
                return false;
            }
        }
        if Arc::ptr_eq(&self.pages, &other.pages) {
            return true;
        }
        let count = self.pages.len().max(other.pages.len());
        (0..count).all(|number| {
            let left = self.pages.get(number).and_then(Option::as_ref);
            let right = other.pages.get(number).and_then(Option::as_ref);
            match (left, right) {
                (Some(left), Some(right)) => {
                    Arc::ptr_eq(left, right)
                        || left.iter().zip(right.iter()).all(|pair| match pair {
                            (Some(lv), Some(rv)) => predicate(lv, rv),
                            (None, None) => true,
                            _ => false,
                        })
                }
                (Some(page), None) | (None, Some(page)) => page.iter().all(Option::is_none),
                (None, None) => true,
            }
        })
    }
}

impl<T: Clone + Eq> Eq for SharedVarMap<T> {}

/// Resolves chained `(old, new)` substitutions into their terminal targets.
///
/// A key on a cycle maps to nothing, since substituting along it would only
/// move its value round the cycle, and a key whose chain enters one resolves
/// to the key it enters at.
///
/// # Arguments
///
/// * `pairs` - `(old, new)` pairs, possibly chained.
///
/// # Returns
///
/// Each `old` not on a cycle with the end of its chain.
#[must_use]
pub fn resolve_chains<K>(pairs: &[(K, K)]) -> BTreeMap<K, K>
where
    K: Copy + Ord,
{
    /// How far the resolution has come with a key.
    enum Walked<K> {
        /// On the walk being made, at this position of it.
        Open(usize),
        /// Its chain ends at this, not on a cycle.
        Ends(K),
        /// It lies on a cycle.
        Cycle,
    }
    let direct: BTreeMap<K, K> = pairs.iter().copied().collect();
    let mut walked: BTreeMap<K, Walked<K>> = BTreeMap::new();
    let mut path: Vec<K> = Vec::new();
    for &start in direct.keys() {
        if walked.contains_key(&start) {
            continue;
        }
        path.clear();
        let mut at = start;
        // Where the keys on the walk end, and from which position on the walk
        // they lie on a cycle instead.
        let (end, cycle_from) = loop {
            match walked.get(&at) {
                Some(Walked::Ends(end)) => break (*end, path.len()),
                Some(Walked::Cycle) => break (at, path.len()),
                Some(Walked::Open(position)) => break (at, *position),
                None => {}
            }
            let Some(&next) = direct.get(&at) else {
                break (at, path.len());
            };
            walked.insert(at, Walked::Open(path.len()));
            path.push(at);
            at = next;
        };
        for (position, key) in path.iter().enumerate() {
            let state = if position < cycle_from {
                Walked::Ends(end)
            } else {
                Walked::Cycle
            };
            walked.insert(*key, state);
        }
    }
    walked
        .into_iter()
        .filter_map(|(key, state)| match state {
            Walked::Ends(end) => Some((key, end)),
            Walked::Open(_) | Walked::Cycle => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::process;

    use super::*;

    /// The placeholder sentinel is not a variable: it is silently ignored on
    /// write and absent on read, in both containers. Without this rule its
    /// index (`u32::MAX - 1`) either trips `BitSet`'s bounds assertion or sizes
    /// a multi-hundred-megabyte allocation.
    #[test]
    fn placeholder_is_not_a_variable() {
        let mut set = VarSet::new(8);
        assert!(!set.insert(SsaVarId::PLACEHOLDER));
        assert!(!set.contains(SsaVarId::PLACEHOLDER));
        assert!(set.is_empty());

        let mut map: VarMap<u32> = VarMap::new(8);
        map.insert(SsaVarId::PLACEHOLDER, 7);
        assert_eq!(map.get(SsaVarId::PLACEHOLDER), None);
        assert!(!map.contains(SsaVarId::PLACEHOLDER));
    }

    /// The placeholder is ignored by a small set and map as well.
    #[test]
    fn placeholder_ids_are_ignored() {
        let mut set = VarSet::new(4);
        assert!(!set.insert(SsaVarId::PLACEHOLDER));
        assert!(!set.contains(SsaVarId::PLACEHOLDER));

        let mut map: VarMap<u32> = VarMap::new(4);
        map.insert(SsaVarId::PLACEHOLDER, 1);
        assert_eq!(map.get(SsaVarId::PLACEHOLDER), None);
    }

    /// Reading an out-of-range id is tolerated - a query about a variable the
    /// container does not hold answers "absent". Writing one to a [`VarSet`]
    /// holds it; see [`VarSet::insert`].
    #[test]
    fn out_of_range_reads_are_tolerated() {
        let set = VarSet::new(4);
        assert!(!set.contains(SsaVarId::from_index(9)));

        let map: VarMap<u32> = VarMap::new(4);
        assert_eq!(map.get(SsaVarId::from_index(9)), None);
    }

    /// A set sized from `var_id_bound()` cannot give a larger id a bit, and
    /// malformed IR can carry one. Dropping the write would make the variable
    /// read back as absent - "dead", for a liveness or used-variable set - so
    /// the id is held beyond the bits instead.
    #[test]
    fn inserting_an_out_of_range_id_holds_it() {
        let mut set = VarSet::new(4);
        assert!(set.insert(SsaVarId::from_index(9)));
        assert!(
            set.contains(SsaVarId::from_index(9)),
            "the write must not be silently lost"
        );
        assert_eq!(set.len(), 1);

        // Existing entries survive, and iteration is ascending across both parts.
        let mut set = VarSet::new(4);
        assert!(set.insert(SsaVarId::from_index(300)));
        assert!(set.insert(SsaVarId::from_index(1)));
        assert!(!set.insert(SsaVarId::from_index(300)));
        assert!(set.contains(SsaVarId::from_index(1)));
        assert!(set.contains(SsaVarId::from_index(300)));
        assert_eq!(set.len(), 2);
        assert_eq!(
            set.iter().collect::<Vec<_>>(),
            vec![SsaVarId::from_index(1), SsaVarId::from_index(300)]
        );
        assert!(set.remove(SsaVarId::from_index(300)));
        assert!(!set.remove(SsaVarId::from_index(300)));
        assert!(!set.contains(SsaVarId::from_index(300)));
        assert_eq!(set.len(), 1);
    }

    /// Two sets holding the same ids are equal whatever count each was made
    /// for, the default's ordered part included; a set holding another id is
    /// not.
    #[test]
    fn sets_compare_by_their_ids() {
        let mut small = VarSet::new(2);
        let mut large = VarSet::new(64);
        let mut default = VarSet::default();
        for index in [1, 5, 40] {
            small.insert(SsaVarId::from_index(index));
            large.insert(SsaVarId::from_index(index));
            default.insert(SsaVarId::from_index(index));
        }
        assert_eq!(small, large);
        assert_eq!(large, default);
        assert_eq!(VarSet::new(8), VarSet::default());
        large.insert(SsaVarId::from_index(6));
        assert_ne!(small, large);
        small.insert(SsaVarId::from_index(7));
        assert_ne!(small, large, "as many ids, not the same ones");
    }

    /// Ordinary ids round-trip through both containers.
    #[test]
    fn real_ids_round_trip() {
        let mut set = VarSet::new(8);
        assert!(set.insert(SsaVarId::from_index(3)));
        assert!(!set.insert(SsaVarId::from_index(3)));
        assert!(set.contains(SsaVarId::from_index(3)));
        assert_eq!(set.len(), 1);
        assert_eq!(
            set.iter().collect::<Vec<_>>(),
            vec![SsaVarId::from_index(3)]
        );
        assert!(set.remove(SsaVarId::from_index(3)));
        assert!(set.is_empty());

        let mut map: VarMap<&str> = VarMap::new(8);
        map.insert(SsaVarId::from_index(2), "a");
        map.or_insert(SsaVarId::from_index(2), "b");
        assert_eq!(map.get(SsaVarId::from_index(2)), Some(&"a"));
        map.insert(SsaVarId::from_index(2), "c");
        assert_eq!(map.get(SsaVarId::from_index(2)), Some(&"c"));
    }

    /// An id far above any variable count a test builds.
    const FAR: usize = 3_000_000_000;

    /// The map and the ordered map it stands in for, held side by side.
    fn same(map: &VarMap<u32>, model: &BTreeMap<SsaVarId, u32>) -> bool {
        map.len() == model.len()
            && map.is_empty() == model.is_empty()
            && map
                .iter()
                .map(|(var, entry)| (var, *entry))
                .eq(model.iter().map(|(var, entry)| (*var, *entry)))
            && map.keys().rev().eq(model.keys().rev().copied())
    }

    /// The placeholder has no entry in any operation: writes drop it, reads
    /// miss it, and a real id beside it is held as usual.
    #[test]
    fn a_map_ignores_the_placeholder_everywhere() {
        let placeholder = SsaVarId::PLACEHOLDER;
        let mut map: VarMap<u32> = VarMap::new(4);
        assert_eq!(map.insert(placeholder, 1), None);
        map.or_insert(placeholder, 2);
        map.extend([(placeholder, 3), (SsaVarId::from_index(1), 4)]);
        assert_eq!(map.len(), 1, "only the real id was written");
        assert_eq!(map.get(placeholder), None);
        assert!(map.get_mut(placeholder).is_none());
        assert!(!map.contains(placeholder));
        assert_eq!(map.remove(placeholder), None);
        assert_eq!(
            map.keys().collect::<Vec<_>>(),
            vec![SsaVarId::from_index(1)]
        );

        let collected: VarMap<u32> = [(placeholder, 5), (SsaVarId::from_index(0), 6)]
            .into_iter()
            .collect();
        assert_eq!(collected.len(), 1);
        assert_eq!(collected.get(placeholder), None);
        assert_eq!(collected.get(SsaVarId::from_index(0)), Some(&6));
    }

    /// Any run of inserts, removals and retains over dense, far and placeholder
    /// ids leaves the map holding what an ordered map holds, in the order it
    /// iterates.
    #[test]
    fn a_map_holds_what_an_ordered_map_holds() {
        let mut map = VarMap::new(16);
        let mut model = BTreeMap::new();
        let mut state = 0x2545_f491_u32;
        for step in 0..6000_u32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let var = match state % 11 {
                0 => SsaVarId::PLACEHOLDER,
                1 | 2 => SsaVarId::from_index(FAR + (state >> 8) as usize % 5),
                _ => SsaVarId::from_index((state >> 4) as usize % 40),
            };
            match state % 7 {
                0..=2 => {
                    let replaced = map.insert(var, step);
                    let expected = if var.is_placeholder() {
                        None
                    } else {
                        model.insert(var, step)
                    };
                    assert_eq!(replaced, expected);
                }
                3 | 4 => assert_eq!(
                    map.remove(var),
                    if var.is_placeholder() {
                        None
                    } else {
                        model.remove(&var)
                    }
                ),
                5 => {
                    let modulus = state % 5 + 2;
                    map.retain(|_, entry| *entry % modulus != 0);
                    model.retain(|_, entry| *entry % modulus != 0);
                }
                _ => assert_eq!(map.get(var), model.get(&var)),
            }
            assert!(same(&map, &model), "diverged at step {step}");
        }
        assert!(!model.is_empty(), "the run ends holding entries");
    }

    /// The comparison above notices a map that differs from the model, so a
    /// passing run means the two agreed.
    #[test]
    fn the_comparison_notices_a_difference() {
        let mut map: VarMap<u32> = [(SsaVarId::from_index(3), 1), (SsaVarId::from_index(FAR), 2)]
            .into_iter()
            .collect();
        let model: BTreeMap<SsaVarId, u32> =
            [(SsaVarId::from_index(3), 1), (SsaVarId::from_index(FAR), 2)]
                .into_iter()
                .collect();
        assert!(same(&map, &model));
        map.insert(SsaVarId::from_index(FAR), 3);
        assert!(!same(&map, &model));
        map.insert(SsaVarId::from_index(FAR), 2);
        map.insert(SsaVarId::from_index(4), 0);
        assert!(!same(&map, &model));
    }

    /// **An entry asked for is made once.** A far id's entry is made by the
    /// first ask and held beyond the slots, a second ask finds it without
    /// making another, and the placeholder takes none.
    #[test]
    fn an_entry_asked_for_is_made_once() {
        let far = SsaVarId::from_index(3_000_000_000);
        let mut map: VarMap<u32> = VarMap::new(4);
        if let Some(entry) = map.get_or_insert_with(far, || 7) {
            *entry += 1;
        }
        assert_eq!(
            map.get_or_insert_with(far, || unreachable!("made once"))
                .copied(),
            Some(8)
        );
        assert_eq!(map.len(), 1);
        assert!(map.slots.is_empty(), "a far id sizes no slots");
        assert!(
            map.get_or_insert_with(SsaVarId::PLACEHOLDER, || unreachable!("no entry"))
                .is_none()
        );
        assert_eq!(
            map.get_or_insert_with(SsaVarId::from_index(2), || 3)
                .copied(),
            Some(3)
        );
        assert_eq!(map.len(), 2);
    }

    /// An id at or above the count is held beyond the slots, one entry each,
    /// and the slots are not sized by it. The control is an id inside the
    /// count, which takes a slot.
    #[test]
    fn a_far_id_is_held_beyond_the_slots() {
        let mut map: VarMap<u32> = VarMap::new(4);
        map.insert(SsaVarId::from_index(FAR), 7);
        map.insert(SsaVarId::from_index(4), 8);
        assert_eq!(map.get(SsaVarId::from_index(FAR)), Some(&7));
        assert_eq!(map.get(SsaVarId::from_index(4)), Some(&8));
        assert_eq!(map.slots.len(), 0, "no slot was made for either");
        assert_eq!(map.beyond.len(), 2);

        map.insert(SsaVarId::from_index(2), 9);
        assert_eq!(map.slots.len(), 3, "an id inside the count takes a slot");
        assert_eq!(map.beyond.len(), 2);
        assert_eq!(map.remove(SsaVarId::from_index(FAR)), Some(7));
        assert_eq!(map.get(SsaVarId::from_index(FAR)), None);
        assert_eq!(map.len(), 2);
    }

    /// Slots grow by what an id needs and no more. The control is a map made
    /// for a count, which holds room for all of them from the start.
    #[test]
    fn slots_grow_exactly() {
        let mut map: VarMap<u32> = VarMap::new(0);
        map.dense = 100;
        for index in 0..30 {
            map.insert(SsaVarId::from_index(index), 1);
            assert_eq!(map.slots.capacity(), map.slots.len());
        }
        let mut mapped = map.map(|_, entry| u64::from(entry));
        assert_eq!(mapped.slots.capacity(), mapped.slots.len());
        mapped.insert(SsaVarId::from_index(50), 2);
        assert_eq!(mapped.slots.len(), 51);
        assert_eq!(mapped.slots.capacity(), 51);

        let mut sized: VarMap<u32> = VarMap::new(100);
        sized.insert(SsaVarId::from_index(3), 1);
        assert_eq!(sized.slots.len(), 4);
        assert!(sized.slots.capacity() >= 100, "room was reserved up front");
    }

    /// A map collected from entries keeps the dense ids in slots and a far one
    /// beyond, and equals a map holding the same entries made another way.
    #[test]
    fn a_collected_map_sizes_by_its_entries() {
        let collected: VarMap<u32> = [
            (SsaVarId::from_index(2), 7),
            (SsaVarId::from_index(5), 8),
            (SsaVarId::from_index(FAR), 9),
        ]
        .into_iter()
        .collect();
        assert_eq!(collected.slots.len(), 6);
        assert_eq!(collected.beyond.len(), 1);
        assert_eq!(collected.len(), 3);

        let mut built: VarMap<u32> = VarMap::new(40);
        built.insert(SsaVarId::from_index(FAR), 9);
        built.insert(SsaVarId::from_index(5), 8);
        built.insert(SsaVarId::from_index(2), 7);
        built.insert(SsaVarId::from_index(30), 1);
        built.remove(SsaVarId::from_index(30));
        assert_eq!(built, collected);
        built.insert(SsaVarId::from_index(30), 1);
        assert_ne!(built, collected);

        let repeated: VarMap<u32> = [(SsaVarId::from_index(1), 1), (SsaVarId::from_index(1), 2)]
            .into_iter()
            .collect();
        assert_eq!(
            repeated.get(SsaVarId::from_index(1)),
            Some(&2),
            "the last entry wins"
        );
        assert_eq!(repeated.len(), 1);
    }

    /// Entries come out in ascending id order across the slots and the far
    /// ids, forwards and backwards, borrowed and owned.
    #[test]
    fn iteration_is_ascending_across_both_parts() {
        let mut map: VarMap<usize> = VarMap::new(8);
        for index in [FAR + 1, 6, FAR, 1, 9, 3] {
            map.insert(SsaVarId::from_index(index), index);
        }
        let ascending = [1, 3, 6, 9, FAR, FAR + 1].map(SsaVarId::from_index);
        assert_eq!(map.keys().collect::<Vec<_>>(), ascending);
        assert_eq!(
            map.keys().rev().collect::<Vec<_>>(),
            ascending.into_iter().rev().collect::<Vec<_>>()
        );
        assert_eq!(
            map.clone()
                .into_iter()
                .map(|(var, _)| var)
                .collect::<Vec<_>>(),
            ascending
        );
        let converted = map.map(|var, entry| (var.index(), entry));
        assert_eq!(converted.get(SsaVarId::from_index(FAR)), Some(&(FAR, FAR)));
        assert_eq!(converted.get(SsaVarId::from_index(6)), Some(&(6, 6)));
        assert_eq!(converted.len(), 6);
    }

    /// Entry comparisons preserve dense holes and far keys and propagate predicate failures.
    #[test]
    fn entry_comparison_preserves_dense_and_sparse_storage() {
        let mut source = VarMap::new(4096);
        let high = SsaVarId::from_index(4095);
        source.insert(high, 17u32);
        source.remove(high);
        source.insert(SsaVarId::from_index(0), 9);
        source.insert(SsaVarId::from_index(FAR), 23);
        let copy = source.clone();
        assert_eq!(copy, source);
        assert_eq!(copy.slots.len(), source.slots.len());
        assert_eq!(copy.beyond.len(), source.beyond.len());
        assert_eq!(source, copy);
        let mut different = copy;
        different.insert(SsaVarId::from_index(4096), 5);
        assert_ne!(source, different);
    }

    /// A copy of a shared map shares its page table and pages; a write to the
    /// copy copies the table and the one page it lands in, and the original
    /// keeps what it held. The control is a page the write does not touch,
    /// which both still share.
    #[test]
    fn a_shared_map_copies_only_the_page_a_write_lands_in() {
        let mut map: SharedVarMap<u32> = SharedVarMap::new(1024);
        for index in [0, 31, 32, 700] {
            map.insert(SsaVarId::from_index(index), 1);
        }
        let mut copy = map.clone();
        assert!(
            Arc::ptr_eq(&map.pages, &copy.pages),
            "a copy shares the table"
        );

        assert_eq!(copy.insert(SsaVarId::from_index(33), 2), None);
        assert!(
            !Arc::ptr_eq(&map.pages, &copy.pages),
            "a write copies the table"
        );
        // The page the id `index` lies in.
        let page = |of: &SharedVarMap<u32>, index: usize| {
            of.pages
                .get(index >> SHARED_PAGE_BITS)
                .and_then(Option::clone)
                .unwrap_or_else(|| process::abort())
        };
        assert!(Arc::ptr_eq(&page(&map, 0), &page(&copy, 0)));
        assert!(Arc::ptr_eq(&page(&map, 700), &page(&copy, 700)));
        assert!(!Arc::ptr_eq(&page(&map, 32), &page(&copy, 32)));
        assert_eq!(map.get(SsaVarId::from_index(33)), None);
        assert_eq!(copy.get(SsaVarId::from_index(33)), Some(&2));
        assert_eq!(copy.get(SsaVarId::from_index(32)), Some(&1));
        assert_eq!((map.len(), copy.len()), (4, 5));
    }

    /// **A map drops what it no longer keeps, copying only the pages an
    /// entry leaves.** A map refusing nothing still shares its table with
    /// its copy. Dropping one entry of a page copies that page, a page left
    /// empty is let go, an untouched page is still shared, and an id in the
    /// ordered part leaves it. The oracle: the map then equals one made with
    /// only the kept entries.
    #[test]
    fn a_retained_map_copies_only_the_pages_an_entry_leaves() {
        let mut map: SharedVarMap<u32> = SharedVarMap::new(1024);
        for index in [0, 1, 40, 700, 4096] {
            map.insert(SsaVarId::from_index(index), 1);
        }
        let mut copy = map.clone();
        let mut asked = Vec::new();
        assert!(!copy.retain(|var| {
            asked.push(var.index());
            true
        }));
        assert_eq!(asked, [0, 1, 40, 700, 4096], "each id is asked once");
        assert!(copy.shares(&map), "keeping every entry copies nothing");

        assert!(copy.retain(|var| ![1, 40, 4096].contains(&var.index())));
        // The page the id `index` lies in, where one is held.
        let page = |of: &SharedVarMap<u32>, index: usize| {
            of.pages
                .get(index >> SHARED_PAGE_BITS)
                .and_then(Option::clone)
        };
        let (kept, untouched) = (
            page(&copy, 0).unwrap_or_else(|| process::abort()),
            page(&copy, 700).unwrap_or_else(|| process::abort()),
        );
        assert!(!Arc::ptr_eq(
            &kept,
            &page(&map, 0).unwrap_or_else(|| process::abort())
        ));
        assert!(Arc::ptr_eq(
            &untouched,
            &page(&map, 700).unwrap_or_else(|| process::abort())
        ));
        assert!(page(&copy, 40).is_none(), "an emptied page is let go");
        let mut only: SharedVarMap<u32> = SharedVarMap::new(1024);
        for index in [0, 700] {
            only.insert(SsaVarId::from_index(index), 1);
        }
        assert_eq!(copy, only);
        assert_eq!(copy.len(), 2);
        assert_eq!(map.len(), 5, "the original keeps what it held");
    }

    /// **A union is the map it joins to, page by page.** Two maps share
    /// one page and differ on two others. Where `combine` gives every entry
    /// of a page as one map holds it, the union holds that map's page, not a
    /// copy, and a page `combine` changes is made anew. Where every page is
    /// one map's, the union is that map ([`SharedVarMap::shares`]), which
    /// the next union reads nothing of. The oracle: the entries the union
    /// holds are what `combine` gives either way.
    #[test]
    fn a_union_is_the_map_it_joins_to_page_by_page() {
        let mut left: SharedVarMap<u32> = SharedVarMap::new(1024);
        for index in [0, 40, 80] {
            left.insert(SsaVarId::from_index(index), 1);
        }
        let mut right = left.clone();
        right.insert(SsaVarId::from_index(40), 2);
        right.insert(SsaVarId::from_index(80), 3);
        right.insert(SsaVarId::from_index(81), 3);
        // The page the id `index` lies in.
        let page = |of: &SharedVarMap<u32>, index: usize| {
            of.pages
                .get(index >> SHARED_PAGE_BITS)
                .and_then(Option::clone)
                .unwrap_or_else(|| process::abort())
        };
        // The larger entry: the page of 40 joins to the right's 2, that of 80
        // to its 3s.
        let larger = |_, mine: Option<&u32>, theirs: Option<&u32>| mine.max(theirs).copied();
        let union = left
            .union_with(&right, larger)
            .unwrap_or_else(|| process::abort());
        assert!(union.shares(&right), "every page the right's");
        assert!(union.all_unshared(&right, |_| false));
        assert_eq!(union, right);
        // Every entry the left's: the union is the left map.
        let mut altered = left.clone();
        altered.insert(SsaVarId::from_index(40), 9);
        let union = left
            .union_with(&altered, |_, mine, _| mine.copied())
            .unwrap_or_else(|| process::abort());
        assert!(union.shares(&left), "every page the left's");
        assert_eq!(union, left);
        // The smaller held entry: the page of 40 joins to the left's 1; that
        // of 80 holds the left's 1 and the right's lone 3, which neither
        // page holds both.
        let smaller = |_, mine: Option<&u32>, theirs: Option<&u32>| match (mine, theirs) {
            (Some(mine), Some(theirs)) => Some(*mine.min(theirs)),
            (mine, theirs) => mine.or(theirs).copied(),
        };
        let union = left
            .union_with(&right, smaller)
            .unwrap_or_else(|| process::abort());
        assert!(!union.shares(&left) && !union.shares(&right));
        assert!(Arc::ptr_eq(&page(&union, 0), &page(&left, 0)));
        assert!(Arc::ptr_eq(&page(&union, 40), &page(&left, 40)));
        assert!(!Arc::ptr_eq(&page(&union, 80), &page(&left, 80)));
        assert!(!Arc::ptr_eq(&page(&union, 80), &page(&right, 80)));
        let expected: Vec<(usize, u32)> = vec![(0, 1), (40, 1), (80, 1), (81, 3)];
        assert_eq!(
            union
                .iter()
                .map(|(var, entry)| (var.index(), *entry))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(union.len(), 4);
    }

    /// **A union keeps an entry both maps hold equal without asking.** Two
    /// maps made apart hold one id on a page and a far id in the ordered
    /// part equal, another id apart, one the second alone, and a far one
    /// the first alone; made for the
    /// same count and for two counts, `combine` is asked only of the ids
    /// they hold apart, each with the entries the two hold of it, and the
    /// union holds the equal entries as they are.
    #[test]
    fn a_union_keeps_equal_entries_without_asking() {
        for (mine, theirs) in [(1024, 1024), (1024, 16)] {
            let (mut left, mut right): (SharedVarMap<u32>, SharedVarMap<u32>) =
                (SharedVarMap::new(mine), SharedVarMap::new(theirs));
            for map in [&mut left, &mut right] {
                map.insert(SsaVarId::from_index(3), 7);
                map.insert(SsaVarId::from_index(FAR), 9);
            }
            left.insert(SsaVarId::from_index(4), 1);
            right.insert(SsaVarId::from_index(4), 2);
            right.insert(SsaVarId::from_index(5), 6);
            left.insert(SsaVarId::from_index(FAR + 1), 8);
            let mut asked = Vec::new();
            let union = left
                .union_with(&right, |var, held, other| {
                    asked.push((var.index(), held.copied(), other.copied()));
                    Some(0)
                })
                .unwrap_or_else(|| process::abort());
            asked.sort_unstable();
            assert_eq!(
                asked,
                vec![
                    (4, Some(1), Some(2)),
                    (5, None, Some(6)),
                    (FAR + 1, Some(8), None)
                ],
                "{mine} {theirs}"
            );
            assert_eq!(union.get(SsaVarId::from_index(3)), Some(&7));
            assert_eq!(union.get(SsaVarId::from_index(FAR)), Some(&9));
            assert_eq!(union.get(SsaVarId::from_index(4)), Some(&0));
        }
    }

    /// **A union reads only the pages its maps do not share.** The union of
    /// a map with an altered copy shares every page the copy did not write,
    /// and holds, for every id either map holds, what `combine` gives: the
    /// sum where both hold one, as an entry-by-entry union computes. A
    /// `combine` that gives nothing gives no union, and maps made for other
    /// counts unite entry by entry. The control: the copy's written page is
    /// read and made anew.
    #[test]
    fn a_union_reads_only_the_pages_its_maps_do_not_share() {
        let mut map: SharedVarMap<u32> = SharedVarMap::new(1024);
        for index in [0, 31, 32, 700] {
            map.insert(SsaVarId::from_index(index), 1);
        }
        map.insert(SsaVarId::from_index(FAR), 4);
        let mut copy = map.clone();
        copy.insert(SsaVarId::from_index(33), 2);
        copy.insert(SsaVarId::from_index(32), 5);
        let mut reads = Vec::new();
        let sum = |var: SsaVarId, reads: &mut Vec<usize>| {
            reads.push(var.index());
            Some(map.get(var).copied().unwrap_or(0) + copy.get(var).copied().unwrap_or(0))
        };
        let union = map
            .union_with(&copy, |var, _, _| sum(var, &mut reads))
            .unwrap_or_else(|| process::abort());
        assert_eq!(reads, vec![32, 33], "only the written page is read");
        // The page the id `index` lies in.
        let page = |of: &SharedVarMap<u32>, index: usize| {
            of.pages
                .get(index >> SHARED_PAGE_BITS)
                .and_then(Option::clone)
                .unwrap_or_else(|| process::abort())
        };
        assert!(Arc::ptr_eq(&page(&map, 0), &page(&union, 0)));
        assert!(Arc::ptr_eq(&page(&map, 700), &page(&union, 700)));
        assert!(!Arc::ptr_eq(&page(&copy, 32), &page(&union, 32)));
        assert!(Arc::ptr_eq(&map.beyond, &union.beyond));
        let mut expected: SharedVarMap<u32> = SharedVarMap::new(1024);
        for (var, _) in map.iter().chain(copy.iter()) {
            let left = map.get(var).copied().unwrap_or(0);
            let right = copy.get(var).copied().unwrap_or(0);
            // A shared entry is given back as it is, not summed.
            let entry = if left == right { left } else { left + right };
            expected.insert(var, entry);
        }
        assert_eq!(union, expected);
        assert_eq!(union.len(), 6);
        assert!(map.union_with(&copy, |_, _, _| None).is_none());
        assert!(
            map.union_with(&map.clone(), |_, _, _| None).is_some(),
            "nothing read"
        );
        let other: SharedVarMap<u32> = SharedVarMap::new(16);
        let unequal = map
            .union_with(&other, |_, held, _| held.copied())
            .unwrap_or_else(|| process::abort());
        assert_eq!(
            unequal.iter().collect::<Vec<_>>(),
            map.iter().collect::<Vec<_>>()
        );
    }

    /// A shared map keeps [`VarMap`]'s rules: the placeholder is never held,
    /// an id at or above the count is held beyond the pages without sizing
    /// them, iteration is in ascending id order, and maps holding the same
    /// entries compare equal however each was made.
    #[test]
    fn a_shared_map_keeps_the_var_map_rules() {
        let mut map: SharedVarMap<u32> = SharedVarMap::new(64);
        assert_eq!(map.insert(SsaVarId::PLACEHOLDER, 9), None);
        assert_eq!(map.get(SsaVarId::PLACEHOLDER), None);
        assert!(map.is_empty());

        map.insert(SsaVarId::from_index(FAR), 7);
        assert!(map.pages.is_empty(), "a far id makes no page");
        for index in [40, 3, 63, 0] {
            map.insert(
                SsaVarId::from_index(index),
                u32::try_from(index).unwrap_or(0),
            );
        }
        assert_eq!(map.insert(SsaVarId::from_index(3), 4), Some(3));
        let ids: Vec<usize> = map.iter().map(|(var, _)| var.index()).collect();
        assert_eq!(ids, [0, 3, 40, 63, FAR]);
        assert_eq!(map.len(), 5);

        let mut other: SharedVarMap<u32> = SharedVarMap::new(64);
        for index in [63, 40, 0] {
            other.insert(
                SsaVarId::from_index(index),
                u32::try_from(index).unwrap_or(0),
            );
        }
        other.insert(SsaVarId::from_index(FAR), 7);
        assert_ne!(map, other);
        other.insert(SsaVarId::from_index(3), 4);
        assert_eq!(map, other);
    }

    /// A test over two maps reads only what they do not share: a page both
    /// still share is passed over unread, and the first id refused ends it.
    #[test]
    fn a_test_over_two_maps_reads_only_the_entries_they_do_not_share() {
        let mut first = SharedVarMap::new(128);
        for index in [1, 40, 70] {
            first.insert(SsaVarId::from_index(index), index);
        }
        let mut second = first.clone();
        second.insert(SsaVarId::from_index(41), 41);
        second.insert(SsaVarId::from_index(500), 500);
        let mut visited = Vec::new();
        assert!(first.all_unshared(&second, |var| {
            visited.push(var.index());
            true
        }));
        // The pages of 1 and 70 are shared and unread; 40 and 41 are in a
        // page only one map wrote since, and 500 is in the ordered part.
        assert_eq!(visited, [40, 41, 500]);
        let mut stopped = Vec::new();
        assert!(!first.all_unshared(&second, |var| {
            stopped.push(var.index());
            var.index() != 41
        }));
        assert_eq!(stopped, [40, 41]);
        assert!(first.all_unshared(&first.clone(), |_| false));
    }

    /// Maps of one count compare page by page: a copy differs only by what
    /// the pages it wrote hold, and maps of different counts compare by their
    /// entries.
    #[test]
    fn shared_maps_compare_by_their_entries_page_by_page() {
        let mut map: SharedVarMap<u32> = SharedVarMap::new(256);
        for index in [1, 40, 200, FAR] {
            map.insert(SsaVarId::from_index(index), 1);
        }
        let mut copy = map.clone();
        assert_eq!(map, copy);
        copy.insert(SsaVarId::from_index(40), 2);
        assert_ne!(map, copy);
        copy.insert(SsaVarId::from_index(40), 1);
        assert_eq!(map, copy, "a page written back to what it held");
        copy.insert(SsaVarId::from_index(FAR), 2);
        assert_ne!(map, copy, "the ordered part differs");

        let mut narrow: SharedVarMap<u32> = SharedVarMap::new(64);
        for index in [FAR, 200, 40, 1] {
            narrow.insert(SsaVarId::from_index(index), 1);
        }
        assert_eq!(map, narrow);
        narrow.insert(SsaVarId::from_index(200), 3);
        assert_ne!(map, narrow);
    }
}

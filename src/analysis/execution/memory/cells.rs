//! Ordered execution cells with shared snapshots and copy-on-write pages.
//!
//! Roots share a page index until mutation. A write copies only its page's
//! cells, at most 128. Snapshots share the index and its immutable pages until
//! mutation makes the index and the affected page unique.
//!
//! A page holds its plain bytes inline, one byte a slot, and the few cells of
//! other kinds (a piece of a pointer, a word of stack bits) apart: memory a
//! run writes is almost all plain bytes (code it unpacks, data it decodes), so
//! a page of them is a fixed array and two masks, copied whole when a
//! snapshot's write makes it unique.

use std::{
    collections::{BTreeMap, btree_map},
    hash::{Hash, Hasher},
    iter, mem,
    ops::{Bound, RangeBounds},
    sync::Arc,
};

use crate::analysis::execution::{
    memory::Cell,
    renaming::{Rename, Renaming},
    retention::Tally,
    value::Root,
};

/// An ordered memory coordinate.
type Key = (Root, i64);
/// A root and its signed page index.
type PageKey = (Root, i64);
/// The pages of up to 64 consecutive page numbers of one root, by page.
#[derive(Debug, Clone, Default)]
struct Chunk {
    /// The pages, by page.
    pages: BTreeMap<PageKey, Arc<Page>>,
    /// The pages holding the first byte of a stack address, one bit a
    /// page by the low [`CHUNK_BITS`] bits of its number: the chunks and
    /// pages [`Cells::stack_addresses`] visits.
    stack: u64,
    /// The pages holding any cell that may reference the stack or name a heap
    /// root, one bit a page by the low [`CHUNK_BITS`] bits of its number: a
    /// chunk absent from the other side of a join with `refs == 0` and no
    /// backing or unwritten overlap can be skipped whole.
    refs: u64,
}

impl Rename for Chunk {
    fn rename(&mut self, renaming: &mut Renaming) {
        // Renaming renumbers roots, never pages: the same pages hold stack
        // references. Pure-byte pages (`others.is_empty()`) hold no roots, so
        // keep their shared `Arc<Page>` intact instead of breaking COW.
        let mut keys_changed = false;
        let mut any_others = false;
        for (&key, page) in &self.pages {
            let mut probe = key;
            probe.rename(renaming);
            if probe != key {
                keys_changed = true;
            }
            if !page.others.is_empty() {
                any_others = true;
            }
        }
        if !keys_changed && !any_others {
            return;
        }
        if !keys_changed {
            for page in self.pages.values_mut() {
                if !page.others.is_empty() {
                    Arc::make_mut(page).rename(renaming);
                }
            }
            return;
        }
        let held = mem::take(&mut self.pages);
        for (mut key, mut page) in held {
            key.rename(renaming);
            if !page.others.is_empty() {
                Arc::make_mut(&mut page).rename(renaming);
            }
            self.pages.insert(key, page);
        }
    }
}

impl Chunk {
    /// The bit of the page `key`.
    const fn bit(key: PageKey) -> u64 {
        1 << (key.1 & 63)
    }
}

/// Low page-number bits held inside one chunk.
const CHUNK_BITS: u32 = 6;

/// Low coordinate bits held inside one page.
const PAGE_BITS: u32 = 7;

/// The cells of one fixed range of 128 coordinates: each slot's plain byte
/// inline, and each cell of another kind apart.
#[derive(Debug, Clone)]
struct Page {
    /// The slots holding a cell, one bit a slot.
    held: u128,
    /// The slots holding a cell that is no plain byte: a subset of
    /// [`Self::held`], whose cells [`Self::others`] holds.
    other: u128,
    /// The slots holding the first byte of an address under a stack root
    /// ([`Cell::starts_stack_address`]): a subset of [`Self::other`], the
    /// cells [`Cells::stack_addresses`] visits.
    stack: u128,
    /// The slots holding a byte of a value one store wrote whole, as it
    /// wrote it: a subset of [`Self::held`] ([`Cells::recorded`]). It says
    /// how the bytes were written, not what they hold: what meets them is
    /// read as wide, which holds of them however they were written, so two
    /// stores compare equal and hash alike whatever it is.
    whole: u128,
    /// The slots of [`Self::whole`] holding a byte of the same value as the
    /// slot before, the first slot continuing the last of the page before.
    continued: u128,
    /// The plain byte each slot holds, where it holds one.
    bytes: [u8; 128],
    /// The cells that are no plain byte, by slot.
    others: BTreeMap<u8, Cell>,
    /// How many slots hold a cell with [`Cell::may_reference_stack`].
    stack_refs: u8,
    /// How many slots hold a cell with [`Cell::heap_root`].
    heap_refs: u8,
}

impl Default for Page {
    fn default() -> Self {
        Self {
            held: 0,
            other: 0,
            stack: 0,
            whole: 0,
            continued: 0,
            bytes: [0; 128],
            others: BTreeMap::new(),
            stack_refs: 0,
            heap_refs: 0,
        }
    }
}

impl Rename for Page {
    fn rename(&mut self, renaming: &mut Renaming) {
        // A plain byte names no root. Renaming renumbers roots and keeps
        // their kinds, so the first bytes of stack addresses stay the ones
        // they were ([`Self::stack`]).
        self.others.rename(renaming);
    }
}

impl Page {
    /// The bit of `slot`.
    const fn bit(slot: u8) -> u128 {
        1 << (slot & 127)
    }

    /// How many slots hold a cell.
    const fn len(&self) -> usize {
        self.held.count_ones() as usize
    }

    /// The cell `slot` holds.
    fn get(&self, slot: u8) -> Option<Cell> {
        let bit = Self::bit(slot);
        if self.held & bit == 0 {
            None
        } else if self.other & bit == 0 {
            self.bytes
                .get(usize::from(slot & 127))
                .copied()
                .map(Cell::Byte)
        } else {
            self.others.get(&slot).copied()
        }
    }

    /// Records `cell`'s stack- and heap-reference counts on insertion.
    const fn count_added(&mut self, cell: Cell) {
        if cell.may_reference_stack() {
            self.stack_refs = self.stack_refs.saturating_add(1);
        }
        if cell.heap_root().is_some() {
            self.heap_refs = self.heap_refs.saturating_add(1);
        }
    }

    /// Drops `cell`'s stack- and heap-reference counts on removal.
    const fn count_removed(&mut self, cell: Cell) {
        if cell.may_reference_stack() {
            self.stack_refs = self.stack_refs.saturating_sub(1);
        }
        if cell.heap_root().is_some() {
            self.heap_refs = self.heap_refs.saturating_sub(1);
        }
    }

    /// Whether any cell on this page may reference the stack or name a heap
    /// root, so a one-sided join cannot ignore it.
    const fn has_refs(&self) -> bool {
        self.stack_refs != 0 || self.heap_refs != 0
    }

    /// Puts `cell` in `slot`; `true` where the slot held none.
    fn insert(&mut self, slot: u8, cell: Cell) -> bool {
        let bit = Self::bit(slot);
        let new = self.held & bit == 0;
        self.held |= bit;
        if let Cell::Byte(byte) = cell {
            if let Some(held) = self.bytes.get_mut(usize::from(slot & 127)) {
                *held = byte;
            }
            if self.other & bit != 0 {
                self.other &= !bit;
                self.stack &= !bit;
                if let Some(previous) = self.others.remove(&slot) {
                    self.count_removed(previous);
                }
            }
        } else {
            self.other |= bit;
            if cell.starts_stack_address() {
                self.stack |= bit;
            } else {
                self.stack &= !bit;
            }
            if let Some(previous) = self.others.insert(slot, cell) {
                self.count_removed(previous);
            }
            self.count_added(cell);
        }
        new
    }

    /// Empties `slot`.
    fn remove(&mut self, slot: u8) {
        let bit = Self::bit(slot);
        self.held &= !bit;
        self.forget_layout(bit);
        if self.other & bit != 0 {
            self.other &= !bit;
            self.stack &= !bit;
            if let Some(previous) = self.others.remove(&slot) {
                self.count_removed(previous);
            }
        }
    }

    /// The lowest and the highest slot holding a cell.
    fn limits(&self) -> Option<(u8, u8)> {
        (self.held != 0).then(|| {
            (
                self.held.trailing_zeros() as u8,
                127_u32.saturating_sub(self.held.leading_zeros()) as u8,
            )
        })
    }

    /// Empties every slot `mask` holds a bit of; how many held a cell.
    fn clear(&mut self, mask: u128) -> usize {
        let removed = self.held & mask;
        self.held &= !mask;
        self.forget_layout(mask);
        if self.other & mask != 0 {
            self.other &= !mask;
            self.stack &= !mask;
            let mut stack_removed = 0_u8;
            let mut heap_removed = 0_u8;
            self.others.retain(|slot, cell| {
                let keep = Self::bit(*slot) & mask == 0;
                if !keep {
                    if cell.may_reference_stack() {
                        stack_removed = stack_removed.saturating_add(1);
                    }
                    if cell.heap_root().is_some() {
                        heap_removed = heap_removed.saturating_add(1);
                    }
                }
                keep
            });
            self.stack_refs = self.stack_refs.saturating_sub(stack_removed);
            self.heap_refs = self.heap_refs.saturating_sub(heap_removed);
        }
        removed.count_ones() as usize
    }

    /// Forgets which values stored whole the slots `mask` holds a bit of
    /// hold bytes of.
    const fn forget_layout(&mut self, mask: u128) {
        self.whole &= !mask;
        self.continued &= !mask;
    }

    /// Whether `slot` holds a byte of a value stored whole, and whether it
    /// continues the value of the slot before.
    const fn layout(&self, slot: u8) -> (bool, bool) {
        let bit = Self::bit(slot);
        (self.whole & bit != 0, self.continued & bit != 0)
    }

    /// The slots between `first` and `last`, as bits.
    fn span(first: u8, last: u8) -> u128 {
        let high = u128::MAX
            .checked_shr(u32::from(127_u8.saturating_sub(last)))
            .unwrap_or(0);
        let low = u128::MAX.checked_shl(u32::from(first)).unwrap_or(0);
        high & low
    }

    /// The slots holding a cell, lowest first.
    fn slots(&self) -> impl Iterator<Item = u8> {
        let mut rest = self.held;
        iter::from_fn(move || {
            if rest == 0 {
                return None;
            }
            let slot = rest.trailing_zeros() as u8;
            rest &= rest.wrapping_sub(1);
            Some(slot)
        })
    }

    /// The slots holding a cell, lowest first, each with its cell.
    fn iter(&self) -> PageIter<'_> {
        PageIter {
            page: self,
            remaining: self.held,
            others: self.others.iter(),
        }
    }

    /// Whether this page holds the exact same cells as `other` (ignoring
    /// whole-value storage layout).
    fn cells_eq(&self, other: &Self) -> bool {
        if self.held != other.held || self.other != other.other || self.others != other.others {
            return false;
        }
        let mut plain = self.held & !self.other;
        while plain != 0 {
            let slot = plain.trailing_zeros() as usize;
            plain &= plain.wrapping_sub(1);
            if self.bytes.get(slot) != other.bytes.get(slot) {
                return false;
            }
        }
        true
    }
}

/// Visits a [`Page`]'s populated slots in order without per-slot map lookups.
struct PageIter<'a> {
    /// The page being read.
    page: &'a Page,
    /// Unvisited populated slots as a bitmask.
    remaining: u128,
    /// Unvisited non-byte cells in slot order, matching `remaining & page.other`.
    others: btree_map::Iter<'a, u8, Cell>,
}

impl Iterator for PageIter<'_> {
    type Item = (u8, Cell);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let slot = self.remaining.trailing_zeros() as u8;
        let bit = Page::bit(slot);
        self.remaining &= !bit;
        if self.page.other & bit == 0 {
            self.page
                .bytes
                .get(usize::from(slot & 127))
                .copied()
                .map(|byte| (slot, Cell::Byte(byte)))
        } else {
            self.others.next().map(|(&at, &cell)| (at, cell))
        }
    }
}

impl DoubleEndedIterator for PageIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let slot = 127_u32.saturating_sub(self.remaining.leading_zeros()) as u8;
        let bit = Page::bit(slot);
        self.remaining &= !bit;
        if self.page.other & bit == 0 {
            self.page
                .bytes
                .get(usize::from(slot & 127))
                .copied()
                .map(|byte| (slot, Cell::Byte(byte)))
        } else {
            self.others.next_back().map(|(&at, &cell)| (at, cell))
        }
    }
}

/// The pages of a store in complete signed-coordinate order, by chunk of 64
/// consecutive page numbers of one root: a write copies this index of chunks
/// and the one chunk its page lies in, and shares every other chunk with the
/// stores this one was copied from.
#[derive(Debug, Clone, Default)]
struct Index {
    /// The chunks, by root and page number without its low
    /// [`CHUNK_BITS`] bits.
    chunks: BTreeMap<PageKey, Arc<Chunk>>,
    /// How many pages the chunks hold.
    pages: usize,
}

impl Rename for Index {
    fn rename(&mut self, renaming: &mut Renaming) {
        // Every page inside a chunk shares that chunk's `Root`. When a chunk's
        // root is unchanged and none of its pages hold non-byte cells, feeding
        // the chunk's root to `renaming` already records its `kept` watermark
        // without cloning the `Arc<Chunk>` or any `Arc<Page>`.
        let mut keys_changed = false;
        let mut any_needs_inner = false;
        for (&key, chunk) in &self.chunks {
            let mut probe = key;
            probe.rename(renaming);
            if probe != key {
                keys_changed = true;
            }
            if probe != key || chunk.pages.values().any(|page| !page.others.is_empty()) {
                any_needs_inner = true;
            }
        }
        if !keys_changed && !any_needs_inner {
            return;
        }
        if !keys_changed {
            for chunk in self.chunks.values_mut() {
                if chunk.pages.values().any(|page| !page.others.is_empty()) {
                    Arc::make_mut(chunk).rename(renaming);
                }
            }
            return;
        }
        let held = mem::take(&mut self.chunks);
        for (mut key, mut chunk) in held {
            let old_key = key;
            key.rename(renaming);
            if key != old_key || chunk.pages.values().any(|page| !page.others.is_empty()) {
                Arc::make_mut(&mut chunk).rename(renaming);
            }
            self.chunks.insert(key, chunk);
        }
    }
}

impl Index {
    /// The chunk the page `key` lies in.
    const fn chunk(key: PageKey) -> PageKey {
        (key.0, key.1 >> CHUNK_BITS)
    }

    /// The page `key`.
    fn get(&self, key: &PageKey) -> Option<&Arc<Page>> {
        self.chunks.get(&Self::chunk(*key))?.pages.get(key)
    }

    /// The pages in order.
    fn iter(&self) -> impl DoubleEndedIterator<Item = (&PageKey, &Arc<Page>)> {
        self.chunks.values().flat_map(|chunk| chunk.pages.iter())
    }

    /// The pages between `lower` and `upper`, in order.
    fn range(
        &self,
        lower: Bound<PageKey>,
        upper: Bound<PageKey>,
    ) -> impl DoubleEndedIterator<Item = (&PageKey, &Arc<Page>)> {
        let widen = |bound: Bound<PageKey>| match bound {
            Bound::Included(key) | Bound::Excluded(key) => Bound::Included(Self::chunk(key)),
            Bound::Unbounded => Bound::Unbounded,
        };
        self.chunks
            .range((widen(lower), widen(upper)))
            .flat_map(move |(_, chunk)| chunk.pages.range((lower, upper)))
    }

    /// Writes the page `key`, made this index's own, empty where it was
    /// absent, by `write`; its chunk then says whether it holds a stack
    /// reference.
    fn update<R>(&mut self, key: PageKey, write: impl FnOnce(&mut Page) -> R) -> R {
        let chunk = Arc::make_mut(self.chunks.entry(Self::chunk(key)).or_default());
        let pages = &mut self.pages;
        let page = chunk.pages.entry(key).or_insert_with(|| {
            *pages = pages.saturating_add(1);
            Arc::default()
        });
        let written = write(Arc::make_mut(page));
        if page.stack == 0 {
            chunk.stack &= !Chunk::bit(key);
        } else {
            chunk.stack |= Chunk::bit(key);
        }
        if page.has_refs() {
            chunk.refs |= Chunk::bit(key);
        } else {
            chunk.refs &= !Chunk::bit(key);
        }
        written
    }

    /// Puts the page `key` in place of any it held.
    fn put(&mut self, key: PageKey, page: Arc<Page>) {
        let chunk = Arc::make_mut(self.chunks.entry(Self::chunk(key)).or_default());
        if page.stack == 0 {
            chunk.stack &= !Chunk::bit(key);
        } else {
            chunk.stack |= Chunk::bit(key);
        }
        if page.has_refs() {
            chunk.refs |= Chunk::bit(key);
        } else {
            chunk.refs &= !Chunk::bit(key);
        }
        if chunk.pages.insert(key, page).is_none() {
            self.pages = self.pages.saturating_add(1);
        }
    }

    /// Drops the page `key`.
    fn remove(&mut self, key: PageKey) {
        let at = Self::chunk(key);
        let Some(chunk) = self.chunks.get_mut(&at) else {
            return;
        };
        let chunk = Arc::make_mut(chunk);
        chunk.stack &= !Chunk::bit(key);
        chunk.refs &= !Chunk::bit(key);
        if chunk.pages.remove(&key).is_some() {
            self.pages = self.pages.saturating_sub(1);
        }
        if chunk.pages.is_empty() {
            self.chunks.remove(&at);
        }
    }
}

impl FromIterator<(PageKey, Arc<Page>)> for Index {
    fn from_iter<I: IntoIterator<Item = (PageKey, Arc<Page>)>>(pages: I) -> Self {
        let mut index = Self::default();
        for (key, page) in pages {
            index.put(key, page);
        }
        index
    }
}

/// Snapshot storage whose clones share cells and whose mutations preserve isolation.
#[derive(Debug, Clone, Default)]
pub struct Cells {
    /// No allocation is needed for an empty memory.
    pages: Option<Arc<Index>>,
    /// Populated cells, independently of page occupancy.
    len: usize,
}

impl Rename for Cells {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self { pages, len: _ } = self;
        pages.rename(renaming);
    }
}

impl Cells {
    /// Counts the page index and the pages this store holds, each once
    /// however many stores share it ([`Tally`]).
    pub fn tally(&self, tally: &mut Tally) {
        let Some(index) = &self.pages else {
            return;
        };
        if !tally.first(Arc::as_ptr(index)) {
            return;
        }
        tally.held.page_indexes = tally.held.page_indexes.saturating_add(1);
        for chunk in index.chunks.values() {
            if !tally.first(Arc::as_ptr(chunk)) {
                continue;
            }
            tally.held.page_chunks = tally.held.page_chunks.saturating_add(1);
            for page in chunk.pages.values() {
                if tally.first(Arc::as_ptr(page)) {
                    tally.held.pages = tally.held.pages.saturating_add(1);
                    tally.held.cells = tally.held.cells.saturating_add(page.len());
                }
            }
        }
    }

    /// Returns whether equal-sized memories share their exact cell storage.
    pub fn shares(&self, other: &Self) -> bool {
        self.len == other.len
            && match (&self.pages, &other.pages) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            }
    }

    /// Shares only the pages belonging to one root, excluding unrelated storage.
    pub fn for_root(&self, root: Root) -> Self {
        let pages: Index = self
            .pages
            .iter()
            .flat_map(|pages| {
                pages.range(
                    Bound::Included((root, i64::MIN)),
                    Bound::Included((root, i64::MAX)),
                )
            })
            .map(|(key, page)| (*key, Arc::clone(page)))
            .collect();
        let len = pages
            .iter()
            .fold(0usize, |count, (_, page)| count.saturating_add(page.len()));
        Self {
            pages: (pages.pages != 0).then(|| Arc::new(pages)),
            len,
        }
    }

    /// Enumerates page identities without hiding scans of shared pages.
    pub fn page_keys(&self) -> impl Iterator<Item = PageKey> {
        self.pages
            .iter()
            .flat_map(|pages| pages.iter().map(|(key, _)| *key))
    }

    /// Returns whether a page is present.
    pub fn contains_page(&self, key: PageKey) -> bool {
        self.pages
            .as_ref()
            .is_some_and(|pages| pages.get(&key).is_some())
    }

    /// Returns whether both memories retain the same immutable leaf.
    pub fn shares_page(&self, other: &Self, key: PageKey) -> bool {
        match (
            self.pages.as_ref().and_then(|pages| pages.get(&key)),
            other.pages.as_ref().and_then(|pages| pages.get(&key)),
        ) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }

    /// A reader of this store's cells one after another, which finds each
    /// page once for a run of reads in it ([`CellCursor`]).
    #[must_use]
    pub const fn cursor(&self) -> CellCursor<'_> {
        CellCursor {
            cells: self,
            page: None,
        }
    }

    /// Returns the smallest and largest explicit coordinates in one bounded leaf.
    pub fn page_limits(&self, key: PageKey) -> Option<(i64, i64)> {
        let (first, last) = self.pages.as_ref()?.get(&key)?.limits()?;
        let base = key.1.wrapping_shl(PAGE_BITS);
        Some((
            base.saturating_add(i64::from(first)),
            base.saturating_add(i64::from(last)),
        ))
    }

    /// Returns whether a page holds any cell with [`Cell::heap_root`].
    pub fn page_has_heap_refs(&self, key: PageKey) -> bool {
        self.pages
            .as_ref()
            .and_then(|pages| pages.get(&key))
            .is_some_and(|page| page.heap_refs != 0)
    }

    /// Joins one page `page` from `self` (the initial state of `joined`) and
    /// `other`, invoking `combine` for every populated slot on either side.
    ///
    /// Looks up each memory's page once, skips identical pages when
    /// `all_accessible` holds, mutates a single cloned [`Page`] lazily when
    /// any slot changes, and writes or drops the page in `joined` at most once.
    /// `combine` receives `(offset, left_cell, right_cell, left_whole, right_whole)`
    /// and returns the joined cell, if any.
    pub fn join_page(
        &self,
        other: &Self,
        joined: &mut Self,
        page: PageKey,
        all_accessible: bool,
        mut combine: impl FnMut(i64, Option<Cell>, Option<Cell>, bool, bool) -> Option<Cell>,
    ) {
        let left_arc = self.pages.as_ref().and_then(|pages| pages.get(&page));
        let right_arc = other.pages.as_ref().and_then(|pages| pages.get(&page));
        let (left_page, right_page) = (left_arc.map(Arc::as_ref), right_arc.map(Arc::as_ref));
        if let (Some(lp), Some(rp)) = (left_arc, right_arc)
            && all_accessible
            && (Arc::ptr_eq(lp, rp) || lp.cells_eq(rp))
        {
            if !Arc::ptr_eq(lp, rp)
                && lp.whole != 0
                && (lp.whole != rp.whole
                    || lp.continued != rp.continued
                    || (lp.continued & 1) != 0
                    || (lp.whole & Page::bit(127)) != 0)
            {
                joined.keep_recorded_alike(other, page);
            }
            return;
        }
        let left_held = left_page.map_or(0, |p| p.held);
        let right_held = right_page.map_or(0, |p| p.held);
        let mut union = left_held | right_held;
        if union == 0 {
            return;
        }
        let base = page.1.wrapping_shl(PAGE_BITS);
        let mut left_others = left_page.map(|p| p.others.iter());
        let mut right_others = right_page.map(|p| p.others.iter());
        let mut updated: Option<Page> = None;
        let mut changed_whole: u128 = 0;
        let left_other = left_page.map_or(0, |p| p.other);
        let right_other = right_page.map_or(0, |p| p.other);
        let left_whole_mask = left_page.map_or(0, |p| p.whole);
        let right_whole_mask = right_page.map_or(0, |p| p.whole);
        while union != 0 {
            let slot = union.trailing_zeros() as u8;
            let bit = Page::bit(slot);
            union &= !bit;
            let left_cell = if left_held & bit == 0 {
                None
            } else if left_other & bit == 0 {
                left_page
                    .and_then(|p| p.bytes.get(usize::from(slot & 127)))
                    .copied()
                    .map(Cell::Byte)
            } else {
                left_others
                    .as_mut()
                    .and_then(Iterator::next)
                    .map(|(_, &cell)| cell)
            };
            let right_cell = if right_held & bit == 0 {
                None
            } else if right_other & bit == 0 {
                right_page
                    .and_then(|p| p.bytes.get(usize::from(slot & 127)))
                    .copied()
                    .map(Cell::Byte)
            } else {
                right_others
                    .as_mut()
                    .and_then(Iterator::next)
                    .map(|(_, &cell)| cell)
            };
            let offset = base.saturating_add(i64::from(slot));
            let cell = combine(
                offset,
                left_cell,
                right_cell,
                left_whole_mask & bit != 0,
                right_whole_mask & bit != 0,
            );
            if cell != left_cell {
                if left_whole_mask & bit != 0 {
                    changed_whole |= bit;
                }
                let page_mut =
                    updated.get_or_insert_with(|| left_page.cloned().unwrap_or_default());
                if let Some(cell) = cell {
                    page_mut.insert(slot, cell);
                } else {
                    page_mut.remove(slot);
                }
            }
        }
        let mut spilled_layouts: Vec<(i64, i64)> = Vec::new();
        if changed_whole != 0 {
            let (p_first, p_last) = Self::page_bounds(page);
            let mut rest = changed_whole;
            while rest != 0 {
                let slot = rest.trailing_zeros() as u8;
                rest &= rest.wrapping_sub(1);
                let at = (page.0, base.saturating_add(i64::from(slot)));
                if let Some((first, last)) = self.value_at(at) {
                    if let Some(page_mut) = updated.as_mut() {
                        let local_first = first.max(p_first);
                        let local_last = last.min(p_last);
                        if local_first <= local_last {
                            let s0 = Self::coordinate((page.0, local_first)).1;
                            let s1 = Self::coordinate((page.0, local_last)).1;
                            page_mut.forget_layout(Page::span(s0, s1));
                        }
                    }
                    if first < p_first || last > p_last {
                        spilled_layouts.push((first, last));
                    }
                }
            }
        }
        if let Some(updated) = updated {
            let old_len = left_page.map_or(0, Page::len);
            let new_len = updated.len();
            joined.len = joined.len.saturating_sub(old_len).saturating_add(new_len);
            if updated.held == 0 {
                let pages = joined.writable_pages();
                pages.remove(page);
                if pages.pages == 0 {
                    joined.pages = None;
                }
            } else {
                joined.writable_pages().put(page, Arc::new(updated));
            }
        }
        for (first, last) in spilled_layouts {
            joined.forget_layout_span(page.0, first, last);
        }
        if joined
            .pages
            .as_ref()
            .and_then(|pages| pages.get(&page))
            .is_some_and(|p| p.whole != 0)
        {
            joined.keep_recorded_alike(other, page);
        }
    }

    /// Returns whether a page holds any cell that may reference the stack or
    /// name a heap root.
    pub fn page_has_refs(&self, key: PageKey) -> bool {
        self.pages
            .as_ref()
            .and_then(|pages| pages.get(&key))
            .is_some_and(|page| page.has_refs())
    }

    /// Returns the inclusive coordinate range covered by `key`.
    pub const fn page_bounds(key: PageKey) -> (i64, i64) {
        let base = key.1.wrapping_shl(PAGE_BITS);
        (base, base.saturating_add(127))
    }

    /// Drops every cell on `key` (and forgets any cross-page whole-value
    /// layout touching it) in O(1) when the page is removed whole.
    pub fn remove_page(&mut self, key: PageKey) {
        let (first, last) = Self::page_bounds(key);
        self.erase(key.0, first, last);
    }

    /// Enumerates pages present in `other` and absent from `self` that a join
    /// must still inspect: pages holding a stack or heap reference, or whose
    /// root/bounds `needs_root` / `needs_page` says carry backing or unwritten
    /// state. Whole 64-page chunks with no references and no root overlap are
    /// skipped in O(1).
    pub fn other_only_pages_for_join<'a>(
        &'a self,
        other: &'a Self,
        needs_root: impl Fn(Root) -> bool + 'a,
        needs_page: impl Fn(PageKey) -> bool + 'a,
    ) -> impl Iterator<Item = PageKey> + 'a {
        other
            .pages
            .iter()
            .flat_map(|pages| pages.chunks.iter())
            .filter(move |(chunk_key, chunk)| chunk.refs != 0 || needs_root(chunk_key.0))
            .flat_map(|(_, chunk)| chunk.pages.iter())
            .filter(move |(page_key, page)| {
                !self.contains_page(**page_key) && (page.has_refs() || needs_page(**page_key))
            })
            .map(|(page_key, _)| *page_key)
    }

    /// Enumerates explicit coordinates in one bounded leaf without per-slot
    /// map lookups.
    pub fn keys_on_page(&self, key: PageKey) -> impl Iterator<Item = Key> {
        let base = key.1.wrapping_shl(PAGE_BITS);
        self.pages
            .iter()
            .filter_map(move |pages| pages.get(&key))
            .flat_map(move |page| {
                page.slots()
                    .map(move |slot| (key.0, base.saturating_add(i64::from(slot))))
            })
    }

    /// Divides a signed coordinate into its page and byte slot.
    fn coordinate(key: Key) -> (PageKey, u8) {
        (
            (key.0, key.1 >> PAGE_BITS),
            (key.1.cast_unsigned() & 127) as u8,
        )
    }

    /// Reads one explicit cell.
    pub fn get(&self, key: &Key) -> Option<Cell> {
        let (page, slot) = Self::coordinate(*key);
        self.pages.as_ref()?.get(&page)?.get(slot)
    }

    /// Returns whether a coordinate is populated.
    pub fn contains_key(&self, key: &Key) -> bool {
        self.get(key).is_some()
    }

    /// Makes the page index unique while retaining shared chunks and
    /// immutable leaves.
    fn writable_pages(&mut self) -> &mut Index {
        Arc::make_mut(self.pages.get_or_insert_with(|| Arc::new(Index::default())))
    }

    /// Stores a cell without changing any prior snapshot.
    pub fn insert(&mut self, key: Key, cell: Cell) {
        if self
            .pages
            .as_ref()
            .is_some_and(|pages| Arc::strong_count(pages) > 1)
            && self.get(&key) == Some(cell)
        {
            return;
        }
        let (page, slot) = Self::coordinate(key);
        let (new, rewritten) = self.writable_pages().update(page, |page| {
            let rewritten = page.layout(slot).0 && page.get(slot) != Some(cell);
            (page.insert(slot, cell), rewritten)
        });
        if new {
            self.len = self.len.saturating_add(1);
        }
        if rewritten {
            self.forget_layout(key.0, key.1, key.1);
        }
    }

    /// Removes a coordinate without changing any prior snapshot.
    pub fn remove(&mut self, key: &Key) {
        if self.get(key).is_none() {
            return;
        }
        if self.layout(*key).0 {
            self.forget_layout(key.0, key.1, key.1);
        }
        let (key, slot) = Self::coordinate(*key);
        let pages = self.writable_pages();
        if pages.get(&key).is_some_and(|page| page.len() == 1) {
            pages.remove(key);
        } else {
            pages.update(key, |page| page.remove(slot));
        }
        let empty = pages.pages == 0;
        self.len = self.len.saturating_sub(1);
        if empty {
            self.pages = None;
        }
    }

    /// Enumerates a page's full coordinates with its cells.
    fn page_entries<'a>(
        (key, page): (&'a PageKey, &'a Arc<Page>),
    ) -> impl DoubleEndedIterator<Item = (Key, Cell)> + 'a {
        let root = key.0;
        let base = key.1.wrapping_shl(PAGE_BITS);
        page.iter()
            .map(move |(slot, cell)| ((root, base.saturating_add(i64::from(slot))), cell))
    }

    /// The cells between `bounds` that are no plain byte (a piece of a
    /// pointer, stack bits, a piece of a numeral), in order: the only cells
    /// that can name another root or the stack, visited without the plain
    /// bytes around them.
    pub fn others<R: RangeBounds<Key>>(&self, bounds: R) -> impl Iterator<Item = (Key, Cell)> {
        let lower = match bounds.start_bound() {
            Bound::Included(key) | Bound::Excluded(key) => {
                Bound::Included(Self::coordinate(*key).0)
            }
            Bound::Unbounded => Bound::Unbounded,
        };
        let upper = match bounds.end_bound() {
            Bound::Included(key) | Bound::Excluded(key) => {
                Bound::Included(Self::coordinate(*key).0)
            }
            Bound::Unbounded => Bound::Unbounded,
        };
        self.pages
            .iter()
            .flat_map(move |pages| pages.range(lower, upper))
            .flat_map(|(key, page)| {
                let root = key.0;
                let base = key.1.wrapping_shl(PAGE_BITS);
                page.others
                    .iter()
                    .map(move |(slot, cell)| ((root, base.saturating_add(i64::from(*slot))), *cell))
            })
            .filter(move |(key, _)| bounds.contains(key))
    }

    /// The first byte of each address under a stack root memory holds
    /// ([`Cell::starts_stack_address`]), in order: where a pointer that may
    /// point into the stack lies. Only these slots are visited, and only in
    /// the chunks and pages holding one.
    pub fn stack_addresses(&self) -> impl Iterator<Item = (Key, Cell)> + '_ {
        self.pages
            .iter()
            .flat_map(|pages| pages.chunks.values())
            .filter(|chunk| chunk.stack != 0)
            .flat_map(|chunk| chunk.pages.iter())
            .filter(|(_, page)| page.stack != 0)
            .flat_map(|(key, page)| {
                let root = key.0;
                let base = key.1.wrapping_shl(PAGE_BITS);
                let slots = iter::successors(Some(page.stack), |rest| {
                    Some(rest & rest.wrapping_sub(1)).filter(|rest| *rest != 0)
                });
                slots.filter_map(move |rest| {
                    let slot = rest.trailing_zeros() as u8;
                    let cell = page.others.get(&slot).copied()?;
                    Some(((root, base.saturating_add(i64::from(slot))), cell))
                })
            })
    }

    /// Removes every cell of `root` from `start` through `end`: a page the
    /// span covers whole is dropped, a page it covers in part loses those
    /// slots, and a span holding no cell changes nothing, so no shared page
    /// or index is copied for it.
    pub fn erase(&mut self, root: Root, start: i64, end: i64) {
        if start > end {
            return;
        }
        // A value stored whole that the span reaches in part is no longer
        // what memory holds there; the slots it covers lose their layout
        // with their cells.
        self.forget_layout(root, start, start);
        self.forget_layout(root, end, end);
        let (first, last, mask) = Self::covered((root, start), (root, end));
        let reached: Vec<PageKey> = self
            .pages
            .iter()
            .flat_map(|pages| pages.range(Bound::Included(first), Bound::Included(last)))
            .filter(|(key, page)| page.held & mask(**key) != 0)
            .map(|(key, _)| *key)
            .collect();
        if reached.is_empty() {
            return;
        }
        let pages = self.writable_pages();
        let mut removed = 0usize;
        for key in reached {
            let covered = mask(key);
            if pages
                .get(&key)
                .is_some_and(|page| page.held & !covered == 0)
            {
                removed = removed.saturating_add(pages.get(&key).map_or(0, |page| page.len()));
                pages.remove(key);
            } else {
                removed = removed.saturating_add(pages.update(key, |page| page.clear(covered)));
            }
        }
        let empty = pages.pages == 0;
        self.len = self.len.saturating_sub(removed);
        if empty {
            self.pages = None;
        }
    }

    /// The pages from `first` through `last`, the two of one root, with the
    /// slots of each the span covers as bits.
    fn covered(first: Key, last: Key) -> (PageKey, PageKey, impl Fn(PageKey) -> u128) {
        let (first, first_slot) = Self::coordinate(first);
        let (last, last_slot) = Self::coordinate(last);
        let mask = move |key: PageKey| {
            Page::span(
                if key == first { first_slot } else { 0 },
                if key == last { last_slot } else { 127 },
            )
        };
        (first, last, mask)
    }

    /// Whether `key` holds a byte of a value stored whole, and whether it
    /// continues the value of the coordinate before.
    fn layout(&self, key: Key) -> (bool, bool) {
        let (page, slot) = Self::coordinate(key);
        self.pages
            .as_ref()
            .and_then(|pages| pages.get(&page))
            .map_or((false, false), |page| page.layout(slot))
    }

    /// The first and the last coordinate of the value stored whole that
    /// `key` holds a byte of.
    fn value_at(&self, key: Key) -> Option<(i64, i64)> {
        let (whole, mut continued) = self.layout(key);
        if !whole {
            return None;
        }
        let (root, mut first) = key;
        while continued {
            first = first.checked_sub(1)?;
            continued = self.layout((root, first)).1;
        }
        let mut last = key.1;
        while let Some(next) = last.checked_add(1)
            && self.layout((root, next)).1
        {
            last = next;
        }
        Some((first, last))
    }

    /// Forgets the layout bits over the exact inclusive span `first..=last`
    /// under `root` without expanding through [`Self::value_at`].
    fn forget_layout_span(&mut self, root: Root, first: i64, last: i64) {
        if first > last {
            return;
        }
        let (first, last, mask) = Self::covered((root, first), (root, last));
        let reached: Vec<PageKey> = self
            .pages
            .iter()
            .flat_map(|pages| pages.range(Bound::Included(first), Bound::Included(last)))
            .filter(|(key, page)| page.whole & mask(**key) != 0)
            .map(|(key, _)| *key)
            .collect();
        if reached.is_empty() {
            return;
        }
        let pages = self.writable_pages();
        for key in reached {
            pages.update(key, |page| page.forget_layout(mask(key)));
        }
    }

    /// Forgets the layout of each value stored whole that holds a byte from
    /// `first` through `last` of `root`, its bytes beyond them included.
    fn forget_layout(&mut self, root: Root, first: i64, last: i64) {
        let first = self
            .value_at((root, first))
            .map_or(first, |(start, _)| start);
        let last = self.value_at((root, last)).map_or(last, |(_, end)| end);
        self.forget_layout_span(root, first, last);
    }

    /// Records that the `width` bytes from `start` of `root`, each holding a
    /// cell, hold one value a store wrote whole, in place of the layout of
    /// any value they held a byte of: where paths that stored different
    /// values there meet, each side's value is read at it
    /// ([`Self::recorded`]). Bytes holding no cell record nothing.
    pub fn record(&mut self, root: Root, start: i64, width: usize) {
        let Some(end) = i64::try_from(width)
            .ok()
            .and_then(|width| width.checked_sub(1))
            .and_then(|last| start.checked_add(last))
        else {
            return;
        };
        let (first, last, mask) = Self::covered((root, start), (root, end));
        let held = |pages: &Index| {
            let mut page = first;
            loop {
                if pages
                    .get(&page)
                    .is_none_or(|held| held.held & mask(page) != mask(page))
                {
                    return false;
                }
                if page == last {
                    return true;
                }
                let Some(next) = page.1.checked_add(1) else {
                    return false;
                };
                page = (root, next);
            }
        };
        if !self.pages.as_deref().is_some_and(held) {
            return;
        }
        self.forget_layout(root, start, end);
        let begins = Page::bit(Self::coordinate((root, start)).1);
        let pages = self.writable_pages();
        let mut page = first;
        loop {
            let slots = mask(page);
            pages.update(page, |held| {
                held.whole |= slots;
                held.continued |= if page == first {
                    slots & !begins
                } else {
                    slots
                };
            });
            if page == last {
                break;
            }
            let Some(next) = page.1.checked_add(1) else {
                break;
            };
            page = (root, next);
        }
    }

    /// The value stored whole that `key` holds a byte of, as one store
    /// wrote it, where memory still holds it so: its first coordinate and
    /// how many bytes it takes ([`Self::record`]).
    #[must_use]
    pub fn recorded(&self, key: Key) -> Option<(i64, usize)> {
        let (first, last) = self.value_at(key)?;
        let width = usize::try_from(last.checked_sub(first)?.checked_add(1)?).ok()?;
        Some((first, width))
    }

    /// Forgets the layout of each value stored whole with a byte on the page
    /// `key` that `other` does not record alike: where paths meet, a value
    /// is stored whole as both stored it.
    pub fn keep_recorded_alike(&mut self, other: &Self, key: PageKey) {
        let Some(page) = self.pages.as_ref().and_then(|pages| pages.get(&key)) else {
            return;
        };
        let base = key.1.wrapping_shl(PAGE_BITS);
        // Each value begins on the page, or continues onto it at its first
        // slot from the page before.
        let mut starts = (page.whole & !page.continued) | (page.continued & 1);
        let mut apart = Vec::new();
        while starts != 0 {
            let slot = starts.trailing_zeros();
            starts &= starts.wrapping_sub(1);
            let at = (key.0, base.saturating_add(i64::from(slot)));
            let mine = self.value_at(at);
            if let Some((first, last)) = mine
                && other.value_at(at) != mine
            {
                apart.push((first, last));
            }
        }
        for (first, last) in apart {
            self.forget_layout(key.0, first, last);
        }
    }

    /// Forgets the layout of each value stored whole that `other` does not
    /// record alike, on every page the two do not share
    /// ([`Self::keep_recorded_alike`]).
    pub fn keep_layout_alike(&mut self, other: &Self) {
        let pages: Vec<PageKey> = self
            .page_keys()
            .filter(|page| !self.shares_page(other, *page))
            .collect();
        for page in pages {
            self.keep_recorded_alike(other, page);
        }
    }

    /// Iterates populated cells in the exact order of a flat ordered map.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (Key, Cell)> {
        self.pages
            .iter()
            .flat_map(|pages| pages.iter())
            .flat_map(Self::page_entries)
    }

    /// Returns the first populated coordinate and its cell.
    pub fn first_key_value(&self) -> Option<(Key, Cell)> {
        self.iter().next()
    }

    /// Visits a bounded coordinate range without scanning unrelated pages.
    pub fn range<R: RangeBounds<Key>>(
        &self,
        bounds: R,
    ) -> impl DoubleEndedIterator<Item = (Key, Cell)> {
        let lower = match bounds.start_bound() {
            Bound::Included(key) | Bound::Excluded(key) => {
                Bound::Included(Self::coordinate(*key).0)
            }
            Bound::Unbounded => Bound::Unbounded,
        };
        let upper = match bounds.end_bound() {
            Bound::Included(key) | Bound::Excluded(key) => {
                Bound::Included(Self::coordinate(*key).0)
            }
            Bound::Unbounded => Bound::Unbounded,
        };
        self.pages
            .iter()
            .flat_map(move |pages| pages.range(lower, upper))
            .flat_map(Self::page_entries)
            .filter(move |(key, _)| bounds.contains(key))
    }
}

/// Reads a store's cells one after another: the page the last read found
/// is kept, so a run of reads finds each page it crosses once rather than
/// once a coordinate. What it reads is what [`Cells::get`] reads.
pub struct CellCursor<'c> {
    /// The store read.
    cells: &'c Cells,
    /// The page the last read looked up, and what the store holds there.
    page: Option<(PageKey, Option<&'c Arc<Page>>)>,
}

impl<'c> CellCursor<'c> {
    /// The page `key` lies in, looked up only where the last read was in
    /// another.
    fn page(&mut self, key: PageKey) -> Option<&'c Arc<Page>> {
        match self.page {
            Some((at, found)) if at == key => found,
            _ => {
                let found = self.cells.pages.as_ref().and_then(|pages| pages.get(&key));
                self.page = Some((key, found));
                found
            }
        }
    }

    /// Reads one explicit cell ([`Cells::get`]).
    pub fn get(&mut self, key: Key) -> Option<Cell> {
        let (page, slot) = Cells::coordinate(key);
        self.page(page)?.get(slot)
    }

    /// How many coordinates from `key` on, up to `limit` of them, hold no
    /// cell: a page the store holds none of is passed over whole.
    pub fn vacant_run(&mut self, key: Key, limit: usize) -> usize {
        let mut run = 0usize;
        let (mut page, mut slot) = Cells::coordinate(key);
        while run < limit {
            let rest = 1_u32
                .wrapping_shl(PAGE_BITS)
                .saturating_sub(u32::from(slot));
            let vacant = self
                .page(page)
                .map_or(rest, |held| (!held.held >> slot).trailing_ones().min(rest));
            run = run.saturating_add(vacant as usize);
            let Some(next) = page.1.checked_add(1) else {
                break;
            };
            if vacant < rest {
                break;
            }
            page = (page.0, next);
            slot = 0;
        }
        run.min(limit)
    }
}

impl PartialEq for Cells {
    fn eq(&self, other: &Self) -> bool {
        if self.shares(other) {
            return true;
        }
        if self.len != other.len {
            return false;
        }
        if self.len == 0 {
            return true;
        }
        let (Some(left), Some(right)) = (&self.pages, &other.pages) else {
            return false;
        };
        if left.pages != right.pages {
            return false;
        }
        for ((key, page), (other_key, other_page)) in left.iter().zip(right.iter()) {
            if key != other_key {
                return false;
            }
            if Arc::ptr_eq(page, other_page) {
                continue;
            }
            if !page.cells_eq(other_page) {
                return false;
            }
        }
        true
    }
}

impl Eq for Cells {}

impl Hash for Cells {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len.hash(state);
        for (key, cell) in self.iter() {
            key.hash(state);
            cell.hash(state);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{hash::DefaultHasher, mem};

    use super::*;
    use crate::{analysis::execution::value::Address, pointer::PointerSize};

    /// Builds a coordinate oracle independently of the page representation.
    fn fixture() -> BTreeMap<Key, Cell> {
        let mut cells = BTreeMap::new();
        for root in [Root::Symbol, Root::Number, Root::Stack, Root::StackFrame(3)] {
            for offset in [
                i64::MIN,
                i64::MIN + 1,
                -129,
                -128,
                -127,
                -1,
                0,
                1,
                127,
                128,
                i64::MAX - 1,
                i64::MAX,
            ] {
                cells.insert((root, offset), Cell::Byte(offset as u8));
            }
        }
        cells
    }

    /// Signed boundaries, root transitions and excluded bounds match a flat map.
    #[test]
    fn coordinate_order_and_ranges_match_independent_flat_map() {
        let expected = fixture();
        let mut cells = Cells::default();
        for (key, cell) in &expected {
            cells.insert(*key, *cell);
        }
        let pairs = |(key, cell): (&Key, &Cell)| (*key, *cell);
        assert_eq!(
            cells.iter().collect::<Vec<_>>(),
            expected.iter().map(pairs).collect::<Vec<_>>()
        );
        let keys: Vec<_> = expected.keys().copied().collect();
        for (index, start) in keys.iter().enumerate() {
            for end in &keys[index..] {
                for lower in [
                    Bound::Unbounded,
                    Bound::Included(*start),
                    Bound::Excluded(*start),
                ] {
                    for upper in [
                        Bound::Unbounded,
                        Bound::Included(*end),
                        Bound::Excluded(*end),
                    ] {
                        if lower == Bound::Excluded(*end) && upper == Bound::Excluded(*end) {
                            continue;
                        }
                        let bounds = (lower, upper);
                        let expected: Vec<_> = expected.range(bounds).map(pairs).collect();
                        assert_eq!(cells.range(bounds).collect::<Vec<_>>(), expected);
                        assert_eq!(
                            cells.range(bounds).rev().collect::<Vec<_>>(),
                            expected.into_iter().rev().collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }

    /// **A cursor reads what the store holds, whichever page it read last.**
    /// Reads walk up and down across page edges, between roots and into
    /// pages nothing holds, all through one cursor; each reads what the flat
    /// oracle holds.
    #[test]
    fn a_cursor_reads_what_the_store_holds_across_pages() {
        let expected = fixture();
        let mut cells = Cells::default();
        for (key, cell) in &expected {
            cells.insert(*key, *cell);
        }
        let mut walk: Vec<Key> = Vec::new();
        for root in [Root::Symbol, Root::Stack, Root::Number, Root::Stack] {
            for offset in (-300..300).chain((-300..300).rev()) {
                walk.push((root, offset));
            }
            walk.extend([(root, i64::MAX), (root, i64::MIN), (root, 0), (root, 128)]);
        }
        let mut cursor = cells.cursor();
        for key in &walk {
            assert_eq!(cursor.get(*key), expected.get(key).copied(), "{key:?}");
        }
    }

    /// Mutations through several snapshots preserve all previous logical contents.
    #[test]
    fn writes_and_removals_preserve_snapshot_isolation_and_logical_hash() {
        let expected = fixture();
        let mut cells = Cells::default();
        for (key, cell) in &expected {
            cells.insert(*key, *cell);
        }
        let snapshot = cells.clone();
        let mut second = cells.clone();
        let mut independent = Cells::default();
        for (key, cell) in &expected {
            independent.insert(*key, *cell);
        }
        assert!(!cells.shares(&independent));
        let hash = |cells: &Cells| {
            let mut hasher = DefaultHasher::new();
            cells.hash(&mut hasher);
            hasher.finish()
        };
        assert_eq!(hash(&cells), hash(&independent));
        for (index, key) in expected.keys().enumerate() {
            if index % 2 == 0 {
                cells.remove(key);
            } else {
                cells.insert(*key, Cell::StackBits);
            }
            second.insert(*key, Cell::Byte(0x77));
        }
        assert_eq!(snapshot, independent);
        assert!(snapshot.shares(&snapshot.clone()));
        assert_eq!(cells.len, expected.len() / 2);
        assert_eq!(second.len, expected.len());
        for (index, key) in expected.keys().enumerate() {
            assert_eq!(
                cells.get(key),
                if index % 2 == 0 {
                    None
                } else {
                    Some(Cell::StackBits)
                }
            );
            assert_eq!(second.get(key), Some(Cell::Byte(0x77)));
        }
        for key in expected.keys() {
            cells.remove(key);
            second.remove(key);
        }

        assert_eq!(second, Cells::default());
        assert_eq!(snapshot, independent);
    }

    /// **Erasing a span and visiting the cells that are no plain byte match
    /// a flat map.** Over cells at every signed and page boundary of four
    /// roots, one in three of them stack bits, erasing each span between
    /// two of the coordinates leaves what removing them from a flat map
    /// leaves, a snapshot taken before keeps every cell, and the cells that
    /// are no plain byte between any two coordinates are the flat map's
    /// cells of those kinds there, in order. The oracle is the flat map.
    #[test]
    fn erasing_and_visiting_other_cells_match_a_flat_map() {
        let mut expected = fixture();
        for (index, cell) in expected.values_mut().enumerate() {
            if index % 3 == 0 {
                *cell = Cell::StackBits;
            }
        }
        let mut cells = Cells::default();
        for (key, cell) in &expected {
            cells.insert(*key, *cell);
        }
        let keys: Vec<Key> = expected.keys().copied().collect();
        for (index, start) in keys.iter().enumerate() {
            for end in &keys[index..] {
                let others: Vec<(Key, Cell)> = expected
                    .range(*start..=*end)
                    .filter(|(_, cell)| !matches!(cell, Cell::Byte(_)))
                    .map(|(key, cell)| (*key, *cell))
                    .collect();
                assert_eq!(cells.others(*start..=*end).collect::<Vec<_>>(), others);
                if start.0 != end.0 {
                    continue;
                }
                let snapshot = cells.clone();
                let mut erased = cells.clone();
                erased.erase(start.0, start.1, end.1);
                let mut left = expected.clone();
                left.retain(|key, _| !(key >= start && key <= end));
                assert_eq!(
                    erased.iter().collect::<Vec<_>>(),
                    left.into_iter().collect::<Vec<_>>()
                );
                assert_eq!(erased.len, erased.iter().count());
                assert_eq!(snapshot, cells);
            }
        }
        let mut emptied = cells.clone();
        for root in [Root::Symbol, Root::Number, Root::Stack, Root::StackFrame(3)] {
            emptied.erase(root, i64::MIN, i64::MAX);
        }
        assert_eq!(emptied, Cells::default());
        assert!(emptied.pages.is_none());
    }

    /// **A page holds plain bytes inline.** 128 plain bytes fill one page
    /// with no cell kept apart, and the page is a fixed size of a few hundred
    /// bytes whatever it holds; a cell of another kind is kept apart until a
    /// plain byte replaces it, and an emptied slot reads empty. The oracle is
    /// the page's own accessors against what was put in.
    #[test]
    fn a_page_holds_plain_bytes_inline() {
        let mut page = Page::default();
        for slot in 0..128_u8 {
            assert!(page.insert(slot, Cell::Byte(slot)));
        }
        assert_eq!(page.len(), 128);
        assert!(page.others.is_empty());
        assert!(size_of::<Page>() <= 240, "{}", size_of::<Page>());
        assert!(!page.has_refs());
        assert!(!page.insert(7, Cell::StackBits));
        assert_eq!(page.get(7), Some(Cell::StackBits));
        assert_eq!(page.others.len(), 1);
        assert!(page.has_refs());
        page.insert(7, Cell::Byte(9));
        assert_eq!(page.get(7), Some(Cell::Byte(9)));
        assert!(page.others.is_empty());
        assert!(!page.has_refs());
        page.remove(7);
        assert_eq!((page.get(7), page.len()), (None, 127));
        assert_eq!(page.limits(), Some((0, 127)));
    }

    /// **The stack addresses are the first bytes of every address under a
    /// stack root memory holds.** Cells of every kind are put, overwritten,
    /// removed and erased at random across pages, chunks and roots, a copy
    /// taken and renamed on the way; after each step the cells
    /// [`Cells::stack_addresses`] visits, of the store and of one root's
    /// part of it ([`Cells::for_root`]), are those of an independent map of
    /// what was put in that begin a stack address, in order, and each
    /// page's and chunk's mask says exactly which of its slots and pages
    /// hold one.
    #[test]
    fn stack_addresses_are_the_first_bytes_of_stored_stack_addresses() {
        let roots = [
            Root::Symbol,
            Root::Stack,
            Root::StackFrame(2),
            Root::Heap(1),
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let mut cells = Cells::default();
        let mut model: BTreeMap<Key, Cell> = BTreeMap::new();
        let mut renames = 0;
        for step in 0..4000 {
            let root = roots[next(4) as usize];
            let offset = if next(3) == 0 {
                next(40_000) as i64 - 20_000
            } else {
                next(512) as i64 - 256
            };
            match next(10) {
                0..=5 => {
                    let target = roots[next(4) as usize];
                    let address = Address::new(target, offset, PointerSize::Bit64);
                    let cell = match next(6) {
                        0 => Cell::Byte(step as u8),
                        1 => Cell::StackBits,
                        2 => Cell::Numeral {
                            byte: 1,
                            index: 0,
                            width: 8,
                        },
                        3 => Cell::Within {
                            root: target,
                            pointer: PointerSize::Bit64,
                            index: 0,
                            width: 8,
                        },
                        _ => Cell::Piece {
                            address,
                            index: next(8) as u8,
                            width: 8,
                        },
                    };
                    cells.insert((root, offset), cell);
                    model.insert((root, offset), cell);
                }
                6..=7 => {
                    cells.remove(&(root, offset));
                    model.remove(&(root, offset));
                }
                8 => {
                    let end = offset.saturating_add(next(200) as i64);
                    cells.erase(root, offset, end);
                    model.retain(|key, _| !(key.0 == root && key.1 >= offset && key.1 <= end));
                }
                _ => {
                    // Only a renaming that keeps every number apart is ever
                    // applied ([`Renaming::holds`]).
                    let since = || Renaming::since([1, 1, 1], [2, 2, 2]);
                    let mut renaming = since();
                    let mut renamed = cells.clone();
                    renamed.rename(&mut renaming);
                    if renaming.holds() {
                        let before: Vec<(Key, Cell)> = cells.stack_addresses().collect();
                        let snapshot = mem::replace(&mut cells, renamed);
                        assert_eq!(snapshot.stack_addresses().collect::<Vec<_>>(), before);
                        model = model
                            .into_iter()
                            .map(|((mut root, offset), mut cell)| {
                                root.rename(&mut since());
                                cell.rename(&mut since());
                                ((root, offset), cell)
                            })
                            .collect();
                        renames += 1;
                    }
                }
            }
            let expected: Vec<(Key, Cell)> = model
                .iter()
                .filter(|(_, cell)| cell.starts_stack_address())
                .map(|(key, cell)| (*key, *cell))
                .collect();
            let part = cells.for_root(root);
            for (cells, expected) in [
                (&cells, expected.clone()),
                (
                    &part,
                    expected
                        .iter()
                        .filter(|(key, _)| key.0 == root)
                        .copied()
                        .collect(),
                ),
            ] {
                // Each chunk's mask is exactly its pages holding a stack
                // address, and each page's its slots that
                // begin a stack address, none left behind by a removed cell.
                for chunk in cells.pages.iter().flat_map(|pages| pages.chunks.values()) {
                    let exact = chunk
                        .pages
                        .iter()
                        .filter(|(_, page)| page.stack != 0)
                        .fold(0, |mask, (key, _)| mask | Chunk::bit(*key));
                    assert_eq!(chunk.stack, exact, "step {step}");
                    for page in chunk.pages.values() {
                        let exact = page
                            .others
                            .iter()
                            .filter(|(_, cell)| cell.starts_stack_address())
                            .fold(0, |mask, (slot, _)| mask | Page::bit(*slot));
                        assert_eq!(page.stack, exact, "step {step}");
                    }
                }
                assert_eq!(
                    cells.stack_addresses().collect::<Vec<_>>(),
                    expected,
                    "step {step}"
                );
            }
        }
        assert!(renames > 0, "a renaming was applied");
    }

    /// A mutation copies its page while retaining the neighboring shared page.
    #[test]
    fn leaf_mutation_preserves_neighboring_shared_storage() {
        let mut original = Cells::default();
        for slot in 0..256i64 {
            original.insert((Root::Stack, slot), Cell::Byte(slot as u8));
        }
        let mut changed = original.clone();
        changed.insert((Root::Stack, 42), Cell::StackBits);
        assert!(!changed.shares_page(&original, (Root::Stack, 0)));
        assert!(changed.shares_page(&original, (Root::Stack, 1)));
        assert_eq!(changed.get(&(Root::Stack, 42)), Some(Cell::StackBits));
        assert_eq!(original.get(&(Root::Stack, 42)), Some(Cell::Byte(42)));
    }

    /// Restoring a changed byte restores agreement without changing snapshot storage.
    #[test]
    fn agreement_reuses_shared_pages_and_checks_the_changed_leaf() {
        let mut original = Cells::default();
        for slot in 0..8192i64 {
            original.insert((Root::Stack, slot), Cell::Byte(slot as u8));
        }
        let mut changed = original.clone();
        changed.insert((Root::Stack, 0), Cell::StackBits);
        changed.insert((Root::Stack, 0), Cell::Byte(0));
        assert!(!changed.shares(&original));
        assert_eq!(original, changed);
        changed.insert((Root::Stack, 8191), Cell::StackBits);
        assert_ne!(original, changed);
        assert_eq!(original.get(&(Root::Stack, 8191)), Some(Cell::Byte(255)));
    }

    /// **A value stored whole keeps its layout while its bytes stay.** Four
    /// bytes recorded as one value read back as one from any of their
    /// bytes, across a page boundary as within a page; bytes holding no
    /// cell record nothing. Rewriting one byte with another value, removing
    /// one or erasing part of the value forgets the whole value's layout,
    /// a value beside it keeping its own; rewriting a byte with what it
    /// holds changes nothing. A copy shares the layout until it changes,
    /// two stores that differ only in layout compare equal, and a meeting
    /// keeps the values both sides record alike. The oracle is the stores made.
    #[test]
    fn a_value_stored_whole_keeps_its_layout_while_its_bytes_stay() {
        let filled = |start: i64, len: i64| {
            let mut cells = Cells::default();
            for offset in start..start + len {
                cells.insert((Root::Stack, offset), Cell::Byte(offset as u8));
            }
            cells
        };
        for start in [0, 126, -130] {
            let mut cells = filled(start, 8);
            cells.record(Root::Stack, start, 4);
            cells.record(Root::Stack, start + 4, 2);
            for offset in start..start + 4 {
                assert_eq!(cells.recorded((Root::Stack, offset)), Some((start, 4)));
            }
            assert_eq!(
                cells.recorded((Root::Stack, start + 5)),
                Some((start + 4, 2))
            );
            assert_eq!(cells.recorded((Root::Stack, start + 6)), None);

            let copy = cells.clone();
            let mut same = cells.clone();
            same.insert((Root::Stack, start + 2), Cell::Byte((start + 2) as u8));
            assert_eq!(same.recorded((Root::Stack, start)), Some((start, 4)));
            let mut rewritten = cells.clone();
            rewritten.insert((Root::Stack, start + 3), Cell::Byte(0xEE));
            assert_eq!(rewritten.recorded((Root::Stack, start)), None);
            assert_eq!(
                rewritten.recorded((Root::Stack, start + 4)),
                Some((start + 4, 2))
            );
            let mut removed = cells.clone();
            removed.remove(&(Root::Stack, start + 1));
            assert_eq!(removed.recorded((Root::Stack, start + 3)), None);
            let mut erased = cells.clone();
            erased.erase(Root::Stack, start + 3, start + 4);
            assert_eq!(erased.recorded((Root::Stack, start)), None);
            assert_eq!(erased.recorded((Root::Stack, start + 5)), None);
            assert_eq!(copy.recorded((Root::Stack, start + 3)), Some((start, 4)));

            let mut bytewise = filled(start, 8);
            for offset in start..start + 4 {
                bytewise.record(Root::Stack, offset, 1);
            }
            bytewise.record(Root::Stack, start + 4, 2);
            assert_eq!(bytewise, cells);
            assert_eq!(bytewise.recorded((Root::Stack, start)), Some((start, 1)));
            let mut met = cells.clone();
            for page in [start >> PAGE_BITS, (start + 7) >> PAGE_BITS] {
                met.keep_recorded_alike(&bytewise, (Root::Stack, page));
            }
            assert_eq!(met.recorded((Root::Stack, start)), None);
            assert_eq!(met.recorded((Root::Stack, start + 4)), Some((start + 4, 2)));
        }
        let mut sparse = filled(0, 2);
        sparse.record(Root::Stack, 0, 4);
        assert_eq!(sparse.recorded((Root::Stack, 0)), None);
    }

    /// **Page reference tracking and lockstep iteration agree with the stored
    /// cells across inserts, overwrites, removals and erases.** A page holding
    /// only plain bytes and numerals reports no stack/heap references, so
    /// `other_only_pages_for_join` skips its whole chunk; adding stack bits or
    /// a heap piece marks the page and chunk until overwritten or cleared, and
    /// `PageIter` yields the exact cells in both directions even when
    /// interleaved.
    #[test]
    fn page_refs_and_lockstep_iter_track_mutations() {
        let mut page = Page::default();
        let numeral = Cell::Numeral {
            byte: 0x42,
            index: 0,
            width: 4,
        };
        let heap_piece = Cell::Piece {
            address: crate::analysis::execution::value::Address::new(
                Root::Heap(1),
                0,
                crate::pointer::PointerSize::Bit64,
            ),
            index: 0,
            width: 8,
        };
        page.insert(2, Cell::Byte(0x11));
        page.insert(5, numeral);
        page.insert(9, Cell::StackBits);
        page.insert(14, heap_piece);
        page.insert(120, Cell::Byte(0xee));
        let forward: Vec<(u8, Cell)> = page.iter().collect();
        let expected = vec![
            (2, Cell::Byte(0x11)),
            (5, numeral),
            (9, Cell::StackBits),
            (14, heap_piece),
            (120, Cell::Byte(0xee)),
        ];
        assert_eq!(forward, expected);
        assert_eq!(
            page.iter().rev().collect::<Vec<_>>(),
            expected.iter().copied().rev().collect::<Vec<_>>()
        );
        let mut both = page.iter();
        assert_eq!(both.next(), Some(expected[0]));
        assert_eq!(both.next_back(), Some(expected[4]));
        assert_eq!(both.next(), Some(expected[1]));
        assert_eq!(both.next_back(), Some(expected[3]));
        assert_eq!(both.next(), Some(expected[2]));
        assert_eq!(both.next_back(), None);
        assert_eq!(both.next(), None);

        assert_eq!((page.stack_refs, page.heap_refs), (1, 1));
        page.insert(9, numeral);
        assert_eq!((page.stack_refs, page.heap_refs), (0, 1));
        page.clear(Page::span(10, 20));
        assert_eq!((page.stack_refs, page.heap_refs), (0, 0));
        assert!(!page.has_refs());

        let empty = Cells::default();
        let mut other = Cells::default();
        for page_index in 0..4_i64 {
            other.insert((Root::Symbol, page_index * 128 + 3), numeral);
        }
        assert_eq!(
            empty
                .other_only_pages_for_join(&other, |_| false, |_| false)
                .count(),
            0,
            "numerals alone carry no stack or heap refs"
        );
        other.insert((Root::Symbol, 2 * 128 + 5), heap_piece);
        assert_eq!(
            empty
                .other_only_pages_for_join(&other, |_| false, |_| false)
                .collect::<Vec<_>>(),
            vec![(Root::Symbol, 2)]
        );
        other.insert((Root::Symbol, 2 * 128 + 5), Cell::Byte(0));
        assert_eq!(
            empty
                .other_only_pages_for_join(&other, |_| false, |_| false)
                .count(),
            0
        );
    }
}

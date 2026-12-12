//! Which write last stored each image byte, so an observation can keep only the
//! bytes its own execution wrote and name the instruction that wrote them.
//!
//! A static execution's memory at a function's return holds every image byte
//! the run has written so far, including bytes the caller wrote before the call
//! and bytes several writes left side by side. [`ImageWriters`] records, per
//! image byte, the activation and the instruction of the write that produced
//! it. An observation scoped to one activation keeps the bytes whose writer is
//! that activation or one it entered ([`ImageWriters::owned_since`]), and splits
//! them where the writing instruction changes.

use std::{
    collections::BTreeMap,
    hash::{Hash, Hasher},
    sync::Arc,
};

use crate::analysis::execution::{
    Address, Root,
    renaming::{Rename, Renaming},
};

/// The instruction that performed a write, in the enclosing execution's body
/// table.
///
/// A library model's write is attributed to the call instruction that ran the
/// model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WriteSite {
    /// Body index in the execution's body-method table.
    pub body: usize,
    /// Block of the writing instruction in that body.
    pub block: usize,
    /// Index of the writing instruction within its block.
    pub instruction: usize,
}

/// The write that produced a byte: the activation that ran it, and the
/// instruction, unless paths that agree on the byte wrote it at different
/// instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Writer {
    /// The writing activation; after a join, the lowest of the joined ones.
    pub activation: u32,
    /// The writing instruction; `None` when joined paths wrote the byte at
    /// different instructions.
    pub site: Option<WriteSite>,
}

impl Rename for Writer {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            activation,
            site: _,
        } = self;
        renaming.activation(activation);
    }
}

impl Rename for CurrentWriter {
    fn rename(&mut self, renaming: &mut Renaming) {
        self.0.rename(renaming);
    }
}

impl Rename for Ranges {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self { chunks } = self;
        chunks.rename(renaming);
    }
}

impl Rename for ImageWriters {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self { ranges } = self;
        ranges.rename(renaming);
    }
}

impl Rename for StorageWriters {
    fn rename(&mut self, renaming: &mut Renaming) {
        self.0.rename(renaming);
    }
}

impl Writer {
    /// The writer of a byte both of two paths hold: the same writer when they
    /// agree, otherwise the lower activation and no single site.
    fn join(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self {
                activation: self.activation.min(other.activation),
                site: None,
            }
        }
    }
}

/// The write the running instruction performs, which every store records.
///
/// It describes the instruction executing now, not what memory holds, so two
/// memories compare equal and hash alike whatever their current writer is.
#[derive(Debug, Clone, Copy, Default)]
pub struct CurrentWriter(pub Option<Writer>);

impl PartialEq for CurrentWriter {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for CurrentWriter {}

impl Hash for CurrentWriter {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

/// Low offset bits that select a place inside one page of [`Ranges`].
const PAGE_BITS: u32 = 8;

/// Low page-number bits that select a page inside one chunk of [`Ranges`].
const CHUNK_BITS: u32 = 8;

/// One page of [`Ranges`]: the ranges that start in it, by start, each with
/// its inclusive end, which may lie in a later page.
type Page = BTreeMap<i64, (i64, Writer)>;

/// One chunk of [`Ranges`]: its pages that hold a range, by page number.
type Chunk = BTreeMap<i64, Arc<Page>>;

/// Disjoint inclusive ranges of signed offsets, each with its writer, whose
/// copies share their storage until one of them writes.
///
/// A range is kept in the page its start lies in, a page being 256 offsets,
/// and pages in chunks of 256 pages, behind a shared chunk table: a copy
/// shares the table, every chunk and every page, and the first write after it
/// copies the table, the chunk and the page it changes. A path's state is
/// copied wherever it arrives, so what a copy that then writes holds apart
/// from the original is the table (a chunk for every 65,536 offsets that hold
/// a range), one chunk and one page, however many ranges the set holds. An
/// emptied page or chunk is removed, so two sets holding the same ranges
/// compare equal however each was made.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
struct Ranges {
    /// The chunks by number, `start >> (PAGE_BITS + CHUNK_BITS)`.
    chunks: Arc<BTreeMap<i64, Arc<Chunk>>>,
}

impl Ranges {
    /// The page `start` lies in.
    const fn page(start: i64) -> i64 {
        start >> PAGE_BITS
    }

    /// The chunk page `page` lies in.
    const fn chunk(page: i64) -> i64 {
        page >> CHUNK_BITS
    }

    /// The ranges starting in page `page`.
    fn ranges_in(&self, page: i64) -> Option<&Page> {
        self.chunks
            .get(&Self::chunk(page))?
            .get(&page)
            .map(|ranges| &**ranges)
    }

    /// Every page holding a range from page `first` to page `last`, in order.
    fn pages(&self, first: i64, last: i64) -> impl Iterator<Item = &Page> {
        self.chunks
            .range(Self::chunk(first)..=Self::chunk(last))
            .flat_map(move |(_, pages)| pages.range(first..=last).map(|(_, ranges)| &**ranges))
    }

    /// The range starting at `start`.
    fn get(&self, start: i64) -> Option<(i64, Writer)> {
        self.ranges_in(Self::page(start))?.get(&start).copied()
    }

    /// The last range starting before `start`.
    fn before(&self, start: i64) -> Option<(i64, (i64, Writer))> {
        let page = Self::page(start);
        if let Some(found) = self
            .ranges_in(page)
            .and_then(|ranges| ranges.range(..start).next_back())
        {
            return Some((*found.0, *found.1));
        }
        // No page or chunk is empty, so the last one before holds the range.
        let chunk = Self::chunk(page);
        self.chunks
            .get(&chunk)
            .and_then(|pages| pages.range(..page).next_back())
            .or_else(|| {
                self.chunks
                    .range(..chunk)
                    .next_back()
                    .and_then(|(_, pages)| pages.iter().next_back())
            })
            .and_then(|(_, ranges)| ranges.iter().next_back())
            .map(|(at, range)| (*at, *range))
    }

    /// The last range starting at or before `offset`.
    fn reaching(&self, offset: i64) -> Option<(i64, (i64, Writer))> {
        self.get(offset)
            .map(|range| (offset, range))
            .or_else(|| self.before(offset))
    }

    /// The starts of the ranges that start in `start..=end`, in order.
    fn starting_within(&self, start: i64, end: i64) -> Vec<i64> {
        self.pages(Self::page(start), Self::page(end))
            .flat_map(|ranges| ranges.range(start..=end).map(|(at, _)| *at))
            .collect()
    }

    /// The starts of this set's ranges that lie in a page `other` does not
    /// hold alike, shared or equal, in order: every other range is `other`'s
    /// too.
    fn unshared_starts(&self, other: &Self) -> Vec<i64> {
        let mut starts = Vec::new();
        if Arc::ptr_eq(&self.chunks, &other.chunks) {
            return starts;
        }
        for (number, pages) in self.chunks.iter() {
            let theirs = other.chunks.get(number);
            if theirs.is_some_and(|theirs| Arc::ptr_eq(pages, theirs) || pages == theirs) {
                continue;
            }
            for (page, ranges) in pages.iter() {
                if theirs
                    .and_then(|theirs| theirs.get(page))
                    .is_some_and(|theirs| Arc::ptr_eq(ranges, theirs) || ranges == theirs)
                {
                    continue;
                }
                starts.extend(ranges.keys().copied());
            }
        }
        starts
    }

    /// The ranges `keep` accepts, sharing every page whose ranges it all
    /// accepts and every chunk whose pages it all keeps whole.
    fn filtered(&self, keep: impl Fn(&(i64, Writer)) -> bool) -> Self {
        let mut chunks = BTreeMap::new();
        let mut whole = true;
        for (number, pages) in self.chunks.iter() {
            let mut kept = Chunk::new();
            let mut chunk_whole = true;
            for (page, ranges) in pages.iter() {
                if ranges.values().all(&keep) {
                    kept.insert(*page, Arc::clone(ranges));
                    continue;
                }
                chunk_whole = false;
                let accepted: Page = ranges
                    .iter()
                    .filter(|(_, range)| keep(range))
                    .map(|(start, range)| (*start, *range))
                    .collect();
                if !accepted.is_empty() {
                    kept.insert(*page, Arc::new(accepted));
                }
            }
            whole &= chunk_whole;
            if chunk_whole {
                chunks.insert(*number, Arc::clone(pages));
            } else if !kept.is_empty() {
                chunks.insert(*number, Arc::new(kept));
            }
        }
        if whole {
            return self.clone();
        }
        Self {
            chunks: Arc::new(chunks),
        }
    }

    /// Sets the range starting at `start`.
    fn insert(&mut self, start: i64, range: (i64, Writer)) {
        let page = Self::page(start);
        let pages = Arc::make_mut(&mut self.chunks)
            .entry(Self::chunk(page))
            .or_default();
        let ranges = Arc::make_mut(pages).entry(page).or_default();
        Arc::make_mut(ranges).insert(start, range);
    }

    /// Removes the range starting at `start`, returning it.
    fn remove(&mut self, start: i64) -> Option<(i64, Writer)> {
        let page = Self::page(start);
        let chunk = Self::chunk(page);
        if !self
            .ranges_in(page)
            .is_some_and(|ranges| ranges.contains_key(&start))
        {
            return None;
        }
        let chunks = Arc::make_mut(&mut self.chunks);
        let pages = Arc::make_mut(chunks.get_mut(&chunk)?);
        let ranges = pages.get_mut(&page)?;
        let removed = Arc::make_mut(ranges).remove(&start);
        if ranges.is_empty() {
            pages.remove(&page);
        }
        if pages.is_empty() {
            chunks.remove(&chunk);
        }
        removed
    }
}

/// The writer of every image byte a path has written, as disjoint inclusive
/// ranges of the signed offsets image cells are keyed by.
///
/// Adjacent ranges with one writer are coalesced, so two paths that wrote the
/// same bytes with the same writers compare equal however their writes were
/// split. Copies share their ranges until one of them writes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct ImageWriters {
    /// Range start to (inclusive end, writer).
    ranges: Ranges,
}

impl ImageWriters {
    /// Whether no byte holds a recorded writer.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.chunks.is_empty()
    }

    /// Records `writer` for the `len` image bytes at `address`, or forgets their
    /// writer when there is none. Writes under other roots are ignored.
    pub fn write(&mut self, address: Address, len: usize, writer: Option<Writer>) {
        if address.root() == Root::Symbol {
            self.record(address, len, writer);
        }
    }

    /// Records `writer` for the `len` bytes at `address`, whatever its root.
    fn record(&mut self, address: Address, len: usize, writer: Option<Writer>) {
        if len == 0 {
            return;
        }
        let start = address.offset();
        let end = address.offset_at(len.saturating_sub(1));
        match end {
            Some(end) if !address.covers_space(len) && start <= end => {
                self.assign(start, end, writer);
            }
            Some(end) if !address.covers_space(len) => {
                self.assign(start, i64::MAX, writer);
                self.assign(i64::MIN, end, writer);
            }
            _ => self.assign(i64::MIN, i64::MAX, writer),
        }
    }

    /// Whether every byte from `start` to `end`, both included, has a writer.
    #[must_use]
    pub fn writes_all(&self, start: i64, end: i64) -> bool {
        let mut at = start;
        while let Some((_, (reach, _))) = self.ranges.reaching(at)
            && reach >= at
        {
            match reach.checked_add(1) {
                Some(next) if reach < end => at = next,
                _ => return true,
            }
        }
        false
    }

    /// The writer of the image byte at `offset`.
    pub fn writer(&self, offset: i64) -> Option<Writer> {
        self.ranges
            .reaching(offset)
            .filter(|(_, (end, _))| offset <= *end)
            .map(|(_, (_, writer))| writer)
    }

    /// The bytes whose writer is activation `since` or a later one: on one path
    /// the activations entered after `since` are the ones it ran, so these are
    /// the bytes that activation's own execution wrote. A page every range
    /// of which is owned stays shared with this set.
    #[must_use]
    pub fn owned_since(&self, since: u32) -> Self {
        Self {
            ranges: self
                .ranges
                .filtered(|(_, writer)| writer.activation >= since),
        }
    }

    /// The writers of the bytes both paths wrote. A byte only one path wrote has
    /// no writer here: on the other path it holds what was there before.
    ///
    /// A page both paths hold alike, shared or equal, holds the same ranges
    /// on each, which the join keeps as they are, this path's: only the
    /// ranges starting in a page the two hold apart are joined anew. A range
    /// of the other path's that overlaps one of them starts in such a page
    /// too, as the ranges of one path are disjoint and one starting in a
    /// page held alike is this path's as well.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        let mut joined = self.clone();
        let mine: Vec<(i64, (i64, Writer))> = self
            .ranges
            .unshared_starts(&other.ranges)
            .into_iter()
            .filter_map(|start| Some((start, self.ranges.get(start)?)))
            .collect();
        for (start, _) in &mine {
            joined.ranges.remove(*start);
        }
        for (start, (end, writer)) in mine {
            let reaching = other
                .ranges
                .before(start)
                .filter(|(_, (other_end, _))| *other_end >= start);
            let within = other
                .ranges
                .starting_within(start, end)
                .into_iter()
                .filter_map(|at| Some((at, other.ranges.get(at)?)));
            for (other_start, (other_end, other_writer)) in reaching.into_iter().chain(within) {
                joined.assign(
                    start.max(other_start),
                    end.min(other_end),
                    Some(writer.join(other_writer)),
                );
            }
        }
        joined
    }

    /// Sets the writer of the inclusive range `start..=end`, splitting the
    /// ranges it overlaps and coalescing equal neighbours.
    fn assign(&mut self, start: i64, end: i64, writer: Option<Writer>) {
        // Split a range that begins before `start` and reaches into it.
        if let Some((before, (before_end, before_writer))) = self.ranges.before(start)
            && before_end >= start
        {
            self.ranges
                .insert(before, (start.saturating_sub(1), before_writer));
            if before_end > end {
                self.ranges
                    .insert(end.saturating_add(1), (before_end, before_writer));
            }
        }
        // Remove or trim every range that begins inside `start..=end`.
        for at in self.ranges.starting_within(start, end) {
            if let Some((range_end, range_writer)) = self.ranges.remove(at)
                && range_end > end
            {
                self.ranges
                    .insert(end.saturating_add(1), (range_end, range_writer));
            }
        }
        let Some(writer) = writer else {
            return;
        };
        let (mut start, mut end) = (start, end);
        if let Some((before, (before_end, before_writer))) = self.ranges.before(start)
            && before_writer == writer
            && before_end.checked_add(1) == Some(start)
        {
            self.ranges.remove(before);
            start = before;
        }
        if let Some(after) = end.checked_add(1)
            && let Some((after_end, after_writer)) = self.ranges.get(after)
            && after_writer == writer
        {
            self.ranges.remove(after);
            end = after_end;
        }
        self.ranges.insert(start, (end, writer));
    }
}

/// The writer of every byte a path wrote under a root other than the
/// image's: its stacks, its allocations and storage at numeric addresses,
/// by root ([`ImageWriters`] holds the image's).
///
/// It says how bytes got where they are, not what they are: two paths
/// compare equal whatever writers they carry, and a join keeps a writer only
/// where both paths wrote the byte at the same instruction. Copies share the
/// roots until one of them writes.
#[derive(Debug, Clone, Default)]
pub struct StorageWriters(Arc<BTreeMap<Root, ImageWriters>>);

impl StorageWriters {
    /// Records `writer` for the `len` bytes at `address`, or forgets their
    /// writer when there is none. Writes into the image are ignored.
    pub fn write(&mut self, address: Address, len: usize, writer: Option<Writer>) {
        let root = address.root();
        if root == Root::Symbol || len == 0 {
            return;
        }
        if writer.is_none() && !self.0.contains_key(&root) {
            return;
        }
        let map = Arc::make_mut(&mut self.0);
        if let Some(entry) = map.get_mut(&root) {
            entry.record(address, len, writer);
            if entry.is_empty() {
                map.remove(&root);
            }
        } else if writer.is_some() {
            let mut entry = ImageWriters::default();
            entry.record(address, len, writer);
            if !entry.is_empty() {
                map.insert(root, entry);
            }
        }
    }

    /// Forgets every recorded writer in `start..=end` under `root`, dropping
    /// `root` whole when the entire root or its last range is cleared.
    pub fn erase(&mut self, root: Root, start: i64, end: i64) {
        if root == Root::Symbol || start > end || !self.0.contains_key(&root) {
            return;
        }
        let map = Arc::make_mut(&mut self.0);
        if start == i64::MIN && end == i64::MAX {
            map.remove(&root);
            return;
        }
        if let Some(entry) = map.get_mut(&root) {
            entry.assign(start, end, None);
            if entry.is_empty() {
                map.remove(&root);
            }
        }
    }

    /// The writer of the byte at `offset` under `root`.
    pub fn writer(&self, root: Root, offset: i64) -> Option<Writer> {
        self.0.get(&root)?.writer(offset)
    }

    /// The writers of the bytes both paths wrote; roots both share are
    /// shared unread.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        if Arc::ptr_eq(&self.0, &other.0) {
            return self.clone();
        }
        if self.0.is_empty() || other.0.is_empty() {
            return Self::default();
        }
        Self(Arc::new(
            self.0
                .iter()
                .filter_map(|(root, mine)| {
                    let joined = mine.join(other.0.get(root)?);
                    (!joined.is_empty()).then_some((*root, joined))
                })
                .collect(),
        ))
    }
}

impl PartialEq for StorageWriters {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for StorageWriters {}

impl Hash for StorageWriters {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointerSize;

    fn at(offset: i64) -> Address {
        Address::new(Root::Symbol, offset, PointerSize::Bit64)
    }

    fn writer(activation: u32, instruction: usize) -> Writer {
        Writer {
            activation,
            site: Some(WriteSite {
                body: 0,
                block: 0,
                instruction,
            }),
        }
    }

    /// A later write takes over the bytes it covers and leaves the rest to the
    /// earlier one: 33 bytes, then 31 over their start, leave two of the first.
    #[test]
    fn an_overlapping_write_keeps_the_tail_of_the_earlier_one() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x100), 33, Some(writer(1, 4)));
        writers.write(at(0x100), 31, Some(writer(2, 9)));
        assert_eq!(writers.writer(0x100), Some(writer(2, 9)));
        assert_eq!(writers.writer(0x11e), Some(writer(2, 9)));
        assert_eq!(writers.writer(0x11f), Some(writer(1, 4)));
        assert_eq!(writers.writer(0x120), Some(writer(1, 4)));
        assert_eq!(writers.writer(0x121), None);
    }

    /// Writes split differently but with the same writers compare equal, so
    /// joined states that agree are recognised as the same state.
    #[test]
    fn equal_writers_coalesce_however_the_writes_were_split() {
        let mut bytewise = ImageWriters::default();
        for offset in 0..8 {
            bytewise.write(at(0x200 + offset), 1, Some(writer(3, 7)));
        }
        let mut whole = ImageWriters::default();
        whole.write(at(0x200), 8, Some(writer(3, 7)));
        assert_eq!(bytewise, whole);
    }

    /// Only the bytes an activation or one it entered wrote are its own.
    #[test]
    fn owned_bytes_are_written_by_the_activation_or_a_later_one() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x300), 4, Some(writer(1, 0)));
        writers.write(at(0x304), 4, Some(writer(5, 1)));
        writers.write(at(0x308), 4, Some(writer(6, 2)));
        let own = writers.owned_since(5);
        assert_eq!(own.writer(0x300), None);
        assert_eq!(own.writer(0x304), Some(writer(5, 1)));
        assert_eq!(own.writer(0x308), Some(writer(6, 2)));
    }

    /// A join keeps a byte's writer only where both paths wrote it: a byte
    /// one path did not write holds what was there before the activation.
    /// Different sites keep the lower activation and no site.
    #[test]
    fn a_join_keeps_bytes_both_paths_wrote() {
        let mut left = ImageWriters::default();
        left.write(at(0x400), 8, Some(writer(4, 1)));
        let mut right = ImageWriters::default();
        right.write(at(0x404), 8, Some(writer(6, 2)));
        let joined = left.join(&right);
        assert_eq!(joined.writer(0x403), None);
        assert_eq!(
            joined.writer(0x404),
            Some(Writer {
                activation: 4,
                site: None
            })
        );
        assert_eq!(joined.writer(0x408), None);
        assert_eq!(left.join(&left), left);
    }

    /// **A join reads only the pages two paths do not share, and agrees
    /// byte by byte with what both wrote.** Two copies of one set of writes
    /// over many pages and two chunks each write on: one overwrites and
    /// forgets bytes, the other writes across pages with another writer and
    /// forgets bytes the first wrote.
    /// Every byte of the join has the join of its two writers where both
    /// paths have one and none otherwise, the join equals the set written
    /// byte by byte with those writers, and a page neither copy wrote stays
    /// the first copy's own.
    #[test]
    fn a_join_reads_only_the_pages_the_paths_do_not_share() {
        let mut base = ImageWriters::default();
        for page in 0..12_i64 {
            base.write(at(page * 0x100), 0x40, Some(writer(1, 1)));
            base.write(at(page * 0x100 + 0x40), 0x80, Some(writer(2, 2)));
        }
        base.write(at(0x1_0000), 0x300, Some(writer(1, 3)));
        let mut left = base.clone();
        left.write(at(0x230), 0x20, Some(writer(5, 4)));
        left.write(at(0x500), 0x10, None);
        left.write(at(0x1_0100), 0x8, Some(writer(6, 5)));
        let mut right = base.clone();
        right.write(at(0x220), 0x180, Some(writer(7, 6)));
        right.write(at(0x240), 0x10, None);
        right.write(at(0x1_0104), 0x8, Some(writer(6, 5)));
        let joined = left.join(&right);
        let mut expected = ImageWriters::default();
        for offset in 0..0x1_0400 {
            let both = left
                .writer(offset)
                .zip(right.writer(offset))
                .map(|(mine, theirs)| mine.join(theirs));
            assert_eq!(joined.writer(offset), both, "offset {offset:#x}");
            if both.is_some() {
                expected.write(at(offset), 1, both);
            }
        }
        assert_eq!(joined, expected);
        let page = |of: &ImageWriters, number: i64| {
            of.ranges
                .chunks
                .get(&Ranges::chunk(number))
                .and_then(|pages| pages.get(&number))
                .cloned()
        };
        assert!(matches!(
            (page(&left, 9), page(&joined, 9)),
            (Some(mine), Some(kept)) if Arc::ptr_eq(&mine, &kept)
        ));
    }

    /// **The bytes an activation owns share every page it owns whole.**
    /// Owned from the first activation, the set is itself; from a later one,
    /// a page only older activations wrote goes, a page only it wrote stays
    /// shared, and a page both wrote holds just its ranges. Every range is
    /// owned exactly where its writer is that activation or a later one.
    #[test]
    fn owned_bytes_share_the_pages_owned_whole() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x000), 0x10, Some(writer(1, 1)));
        writers.write(at(0x100), 0x10, Some(writer(5, 2)));
        writers.write(at(0x200), 0x10, Some(writer(1, 3)));
        writers.write(at(0x210), 0x10, Some(writer(6, 4)));
        writers.write(at(0x2_0000), 0x10, Some(writer(7, 5)));
        assert_eq!(writers.owned_since(0), writers);
        assert!(Arc::ptr_eq(
            &writers.owned_since(0).ranges.chunks,
            &writers.ranges.chunks
        ));
        let owned = writers.owned_since(5);
        let mut expected = ImageWriters::default();
        expected.write(at(0x100), 0x10, Some(writer(5, 2)));
        expected.write(at(0x210), 0x10, Some(writer(6, 4)));
        expected.write(at(0x2_0000), 0x10, Some(writer(7, 5)));
        assert_eq!(owned, expected);
        let page = |of: &ImageWriters, number: i64| {
            of.ranges
                .chunks
                .get(&Ranges::chunk(number))
                .and_then(|pages| pages.get(&number))
                .cloned()
        };
        assert!(page(&owned, 0).is_none());
        assert!(matches!(
            (page(&writers, 1), page(&owned, 1)),
            (Some(mine), Some(kept)) if Arc::ptr_eq(&mine, &kept)
        ));
        assert!(matches!(
            (page(&writers, 2), page(&owned, 2)),
            (Some(mine), Some(kept)) if !Arc::ptr_eq(&mine, &kept)
        ));
        let chunk = |of: &ImageWriters, number: i64| of.ranges.chunks.get(&number).cloned();
        assert!(matches!(
            (chunk(&writers, 2), chunk(&owned, 2)),
            (Some(mine), Some(kept)) if Arc::ptr_eq(&mine, &kept)
        ));
    }

    /// **Whether a span is written whole reads across the ranges it
    /// meets.** Two touching ranges with different writers write their span
    /// whole; a gap between them, a span reaching past the last, or one
    /// starting before the first does not.
    #[test]
    fn a_span_is_written_whole_across_touching_ranges() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x100), 0x10, Some(writer(1, 1)));
        writers.write(at(0x110), 0x10, Some(writer(2, 2)));
        writers.write(at(0x130), 0x10, Some(writer(2, 3)));
        assert!(writers.writes_all(0x100, 0x11f));
        assert!(writers.writes_all(0x108, 0x108));
        assert!(!writers.writes_all(0x100, 0x120));
        assert!(!writers.writes_all(0xff, 0x10f));
        assert!(!writers.writes_all(0x118, 0x135));
        assert!(writers.writes_all(0x130, 0x13f));
    }

    /// **Pages two paths hold alike without sharing them join to this
    /// path's own.** Two sets built apart write the same ranges over many
    /// pages; one also writes one page apart. Every byte of the join has the
    /// join of its two writers, and every page but that one is the first
    /// set's own.
    #[test]
    fn pages_held_alike_apart_join_to_this_paths_own() {
        let built = || {
            let mut writers = ImageWriters::default();
            for page in 0..6_i64 {
                writers.write(at(page * 0x100), 0x30, Some(writer(1, 1)));
                writers.write(at(page * 0x100 + 0x30), 0x90, Some(writer(2, 2)));
            }
            writers
        };
        let left = built();
        let mut right = built();
        right.write(at(0x310), 0x40, Some(writer(3, 3)));
        let joined = left.join(&right);
        for offset in 0..0x600 {
            let both = left
                .writer(offset)
                .zip(right.writer(offset))
                .map(|(mine, theirs)| mine.join(theirs));
            assert_eq!(joined.writer(offset), both, "offset {offset:#x}");
        }
        let page = |of: &ImageWriters, number: i64| {
            of.ranges
                .chunks
                .get(&Ranges::chunk(number))
                .and_then(|pages| pages.get(&number))
                .cloned()
        };
        for number in 0..6 {
            let kept = matches!(
                (page(&left, number), page(&joined, number)),
                (Some(mine), Some(joined)) if Arc::ptr_eq(&mine, &joined)
            );
            assert_eq!(kept, number != 3, "page {number}");
        }
        assert_eq!(left.join(&built()), left);
    }

    /// Forgetting a writer splits the range around the forgotten bytes.
    #[test]
    fn forgetting_a_writer_splits_its_range() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x500), 8, Some(writer(1, 1)));
        writers.write(at(0x502), 2, None);
        assert_eq!(writers.writer(0x501), Some(writer(1, 1)));
        assert_eq!(writers.writer(0x502), None);
        assert_eq!(writers.writer(0x503), None);
        assert_eq!(writers.writer(0x504), Some(writer(1, 1)));
    }

    /// A range is kept in the page its start lies in and found from the
    /// pages after it; writes split and coalesce across page boundaries as
    /// within one.
    #[test]
    fn ranges_cross_page_boundaries() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x1f0), 0x240, Some(writer(1, 1)));
        assert_eq!(writers.writer(0x3ff), Some(writer(1, 1)));
        assert_eq!(writers.writer(0x42f), Some(writer(1, 1)));
        assert_eq!(writers.writer(0x430), None);
        writers.write(at(0x2fe), 4, Some(writer(2, 2)));
        assert_eq!(writers.writer(0x2fd), Some(writer(1, 1)));
        assert_eq!(writers.writer(0x300), Some(writer(2, 2)));
        assert_eq!(writers.writer(0x302), Some(writer(1, 1)));

        let mut bytewise = ImageWriters::default();
        for offset in -4..4 {
            bytewise.write(at(0x600 + offset), 1, Some(writer(3, 7)));
        }
        let mut whole = ImageWriters::default();
        whole.write(at(0x5fc), 8, Some(writer(3, 7)));
        assert_eq!(bytewise, whole);
        bytewise.write(at(0x5fc), 8, None);
        assert_eq!(bytewise, ImageWriters::default(), "emptied pages go");
    }

    /// A range starting in one chunk is found from the chunks after it, and
    /// writes split and coalesce across chunk boundaries as across pages.
    #[test]
    fn ranges_cross_chunk_boundaries() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x10), 4, Some(writer(1, 1)));
        writers.write(at(0xfff0), 0x2_0020, Some(writer(2, 2)));
        assert_eq!(writers.writer(0x13), Some(writer(1, 1)));
        assert_eq!(writers.writer(0x14), None);
        assert_eq!(writers.writer(0x1_8000), Some(writer(2, 2)));
        assert_eq!(writers.writer(0x3_000f), Some(writer(2, 2)));
        assert_eq!(writers.writer(0x3_0010), None);
        assert_eq!(writers.writer(0x5_0000), None);
        writers.write(at(0x2_0000), 1, Some(writer(3, 3)));
        assert_eq!(writers.writer(0x1_ffff), Some(writer(2, 2)));
        assert_eq!(writers.writer(0x2_0000), Some(writer(3, 3)));
        assert_eq!(writers.writer(0x2_0001), Some(writer(2, 2)));

        let mut bytewise = ImageWriters::default();
        for offset in -4..4 {
            bytewise.write(at(0x1_0000 + offset), 1, Some(writer(4, 7)));
        }
        let mut whole = ImageWriters::default();
        whole.write(at(0xfffc), 8, Some(writer(4, 7)));
        assert_eq!(bytewise, whole);
        bytewise.write(at(0xfffc), 8, None);
        assert_eq!(bytewise, ImageWriters::default(), "emptied chunks go");
    }

    /// A copy shares every chunk and page; a write to it copies only the
    /// chunk and page it lands in and leaves the original as it was.
    #[test]
    fn a_copy_shares_the_chunks_it_does_not_write() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x100), 4, Some(writer(1, 1)));
        writers.write(at(0x2_0000), 4, Some(writer(1, 2)));
        let mut copy = writers.clone();
        copy.write(at(0x2_0000), 2, Some(writer(2, 3)));
        assert_eq!(writers.writer(0x2_0000), Some(writer(1, 2)));
        assert_eq!(copy.writer(0x2_0000), Some(writer(2, 3)));
        let chunk = |of: &ImageWriters, number: i64| of.ranges.chunks.get(&number).cloned();
        assert!(matches!(
            (chunk(&writers, 0), chunk(&copy, 0)),
            (Some(left), Some(right)) if Arc::ptr_eq(&left, &right)
        ));
        assert!(matches!(
            (chunk(&writers, 2), chunk(&copy, 2)),
            (Some(left), Some(right)) if !Arc::ptr_eq(&left, &right)
        ));
    }

    /// A copy shares every page; a write to it copies only the page it
    /// lands in and leaves the original as it was.
    #[test]
    fn a_copy_shares_the_pages_it_does_not_write() {
        let mut writers = ImageWriters::default();
        writers.write(at(0x100), 4, Some(writer(1, 1)));
        writers.write(at(0x900), 4, Some(writer(1, 2)));
        let mut copy = writers.clone();
        copy.write(at(0x900), 2, Some(writer(2, 3)));
        assert_eq!(writers.writer(0x900), Some(writer(1, 2)));
        assert_eq!(copy.writer(0x900), Some(writer(2, 3)));
        let page = |of: &ImageWriters, number: i64| {
            of.ranges
                .chunks
                .get(&Ranges::chunk(number))
                .and_then(|pages| pages.get(&number))
                .cloned()
        };
        assert!(matches!(
            (page(&writers, 1), page(&copy, 1)),
            (Some(left), Some(right)) if Arc::ptr_eq(&left, &right)
        ));
        assert!(matches!(
            (page(&writers, 9), page(&copy, 9)),
            (Some(left), Some(right)) if !Arc::ptr_eq(&left, &right)
        ));
    }

    /// Non-image roots carry no writer.
    #[test]
    fn writes_outside_the_image_are_ignored() {
        let mut writers = ImageWriters::default();
        writers.write(
            Address::new(Root::Stack, -16, PointerSize::Bit64),
            8,
            Some(writer(1, 1)),
        );
        assert_eq!(writers, ImageWriters::default());
    }

    /// Erasing a root or its last range evicts it from [`StorageWriters`] so
    /// dead stack frames and freed heap allocations do not accumulate.
    #[test]
    fn erasing_a_storage_root_evicts_it() {
        let mut writers = StorageWriters::default();
        let frame = Root::StackFrame(7);
        let heap = Root::Heap(3);
        writers.write(
            Address::new(frame, -8, PointerSize::Bit64),
            4,
            Some(writer(7, 1)),
        );
        writers.write(
            Address::new(heap, 0, PointerSize::Bit64),
            8,
            Some(writer(7, 2)),
        );
        assert_eq!(writers.0.len(), 2);

        writers.erase(frame, i64::MIN, i64::MAX);
        assert_eq!(writers.writer(frame, -8), None);
        assert_eq!(writers.0.len(), 1);

        writers.erase(heap, 0, 3);
        assert_eq!(writers.writer(heap, 0), None);
        assert_eq!(writers.writer(heap, 4), Some(writer(7, 2)));
        writers.erase(heap, 4, 7);
        assert!(writers.0.is_empty());
    }
}

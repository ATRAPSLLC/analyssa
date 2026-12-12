//! What each byte of memory holds of the process launch.
//!
//! A run that begins in a launch reads one launch of the many the program
//! may be started with ([`super::launched`]). A byte of memory sits at a
//! position and holds a content, and either may depend on the launch
//! ([`Dependence`]): the launch's own words sit where its vectors' entry
//! counts put them, and a copy of them made through a pointer that moves with
//! the launch sits where that pointer moves. A byte at a position that moves
//! with the launch, holding a content the same in every launch, is read the
//! same through a pointer that moves alike, and as another launch's byte
//! through any other. Bytes neither of whose sides depends on the launch
//! carry no record; the rest are kept as runs, per root.
//!
//! A byte holding part of a value that moves with the launch (a spilled
//! pointer into the launch, an argument count) records which part of how
//! wide a value it is, so that reading the whole value back moves alike.
//!
//! A byte two joined paths hold differently varies.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use crate::analysis::execution::{
    dependence::{COUNTED, Dependence, LaunchShift},
    renaming::{Rename, Renaming},
    value::{Address, Root},
};

/// What one byte holds of the launch, where it holds anything of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaunchByte {
    /// The byte sits at a position moving by `at` and holds a content
    /// moving by `holds`: where `holds` is not zero, byte `part` of a value
    /// `width` bytes wide, its parts in address order.
    Placed {
        /// How the byte's position moves.
        at: LaunchShift,
        /// How the value it holds part of moves.
        holds: LaunchShift,
        /// Which byte of that value it is; zero where `holds` is.
        part: u8,
        /// How wide that value is; zero where `holds` is.
        width: u8,
    },
    /// Another launch may hold anything else here.
    Varies,
}

impl LaunchByte {
    /// The record of a byte at a position moving by `at` holding a content
    /// that moves by `holds` as `part` of `width` bytes; `None` where neither
    /// moves.
    fn placed(at: LaunchShift, holds: LaunchShift, part: u8, width: u8) -> Option<Self> {
        if holds.is_zero() {
            (!at.is_zero()).then_some(Self::Placed {
                at,
                holds,
                part: 0,
                width: 0,
            })
        } else {
            Some(Self::Placed {
                at,
                holds,
                part,
                width,
            })
        }
    }

    /// The record of the byte `skip` bytes into a run whose first byte this
    /// is.
    fn advanced(self, skip: i64) -> Self {
        match self {
            Self::Placed {
                at,
                holds,
                part,
                width,
            } if !holds.is_zero() => Self::Placed {
                at,
                holds,
                part: u8::try_from(i64::from(part).saturating_add(skip)).unwrap_or(u8::MAX),
                width,
            },
            other => other,
        }
    }

    /// The record a byte copied by an operation reading through an address
    /// moving as `read` and writing through one moving as `written` holds,
    /// where the source byte held `self` (`None` for nothing of the
    /// launch): it sits where the writing address moves where it sat where
    /// the reading one does, and varies otherwise.
    #[must_use]
    pub fn moved(byte: Option<Self>, read: Dependence, written: Dependence) -> Option<Self> {
        let (Some(read), Some(written)) = (read.shift(), written.shift()) else {
            return Some(Self::Varies);
        };
        match byte {
            None if read.is_zero() => Self::placed(written, LaunchShift::ZERO, 0, 0),
            Some(Self::Placed {
                at,
                holds,
                part,
                width,
            }) if at == read => Self::placed(written, holds, part, width),
            _ => Some(Self::Varies),
        }
    }
}

/// How what the running operation writes depends on the launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Writing {
    /// How the addresses the operation reads through move.
    pub reads_at: Dependence,
    /// How the addresses it writes through move.
    pub writes_at: Dependence,
    /// What a value it stores holds of the launch. A copy moves what it
    /// copies byte by byte instead, unless this varies.
    pub content: Dependence,
    /// Whether what it stores is computed from what it reads as well (an
    /// atomic update): fixed only where both are.
    pub combines: bool,
    /// Whether the operation is opaque: a routine the run models, whose
    /// accesses the run does not see one by one. A read of anything of the
    /// launch makes what it writes from then on vary.
    pub opaque: bool,
}

impl Writing {
    /// An opaque operation, whose inputs are fixed or not as `fixed` says
    /// ([`Self::opaque`]).
    #[must_use]
    pub const fn opaque(fixed: bool) -> Self {
        Self {
            reads_at: Dependence::Fixed,
            writes_at: Dependence::Fixed,
            content: if fixed {
                Dependence::Fixed
            } else {
                Dependence::Varies
            },
            combines: false,
            opaque: true,
        }
    }

    /// An operation storing a value holding `content` through fixed
    /// addresses.
    #[must_use]
    pub const fn storing(content: Dependence) -> Self {
        Self {
            reads_at: Dependence::Fixed,
            writes_at: Dependence::Fixed,
            content,
            combines: false,
            opaque: false,
        }
    }
}

/// One run of bytes holding the same record of the launch: its end, and the
/// record of its first byte.
type Run = (i64, LaunchByte);

/// What the bytes of one root hold of the launch, as runs by their start.
type Runs = BTreeMap<i64, Run>;

/// What the bytes of memory hold of the launch, per root, shared with the
/// memories this one was copied from until a store changes them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct LaunchBytes(Option<Arc<BTreeMap<Root, Runs>>>);

/// A record of the launch names no number a path takes.
impl Rename for LaunchByte {
    fn rename(&mut self, _: &mut Renaming) {}
}

impl Rename for LaunchBytes {
    fn rename(&mut self, renaming: &mut Renaming) {
        self.0.rename(renaming);
    }
}

impl LaunchBytes {
    /// The offsets `len` bytes at `address` span, where they end within the
    /// coordinate range.
    fn span(address: Address, len: usize) -> Option<Range<i64>> {
        let start = address.offset();
        let end = i64::try_from(len)
            .ok()
            .and_then(|len| start.checked_add(len))?;
        (end > start).then_some(start..end)
    }

    /// The runs of `root`, where any byte of it holds anything of the
    /// launch.
    fn runs(&self, root: Root) -> Option<&Runs> {
        self.0.as_ref().and_then(|roots| roots.get(&root))
    }

    /// The pieces of `span` in `root`, each with the record of its first
    /// byte, `None` for bytes holding nothing of the launch, in order.
    fn pieces(&self, root: Root, span: Range<i64>) -> Vec<(Range<i64>, Option<LaunchByte>)> {
        let mut pieces = Vec::new();
        let mut at = span.start;
        if let Some(runs) = self.runs(root) {
            let first = runs
                .range(..=span.start)
                .next_back()
                .filter(|(_, (end, _))| *end > span.start)
                .map(|(start, _)| *start)
                .unwrap_or(span.start);
            for (run, (end, byte)) in runs.range(first..span.end) {
                let start = (*run).max(span.start);
                let end = (*end).min(span.end);
                if start >= end {
                    continue;
                }
                if at < start {
                    pieces.push((at..start, None));
                }
                pieces.push((start..end, Some(byte.advanced(start.saturating_sub(*run)))));
                at = end;
            }
        }
        if at < span.end {
            pieces.push((at..span.end, None));
        }
        pieces
    }

    /// States that `span` of `root` holds `byte` from its first byte on,
    /// `None` for nothing of the launch, over whatever it held.
    fn set(&mut self, root: Root, span: Range<i64>, byte: Option<LaunchByte>) {
        if byte.is_none()
            && self.runs(root).is_none_or(|runs| {
                runs.range(..span.end)
                    .next_back()
                    .is_none_or(|(_, (end, _))| *end <= span.start)
            })
        {
            return;
        }
        let roots = Arc::make_mut(self.0.get_or_insert_with(Arc::default));
        let runs = roots.entry(root).or_default();
        // Cut the runs the span overlaps at its edges, keeping what lies
        // outside it.
        let overlapping: Vec<i64> = runs
            .range(..span.end)
            .rev()
            .take_while(|(_, (end, _))| *end > span.start)
            .map(|(start, _)| *start)
            .collect();
        for start in overlapping {
            let Some((end, held)) = runs.remove(&start) else {
                continue;
            };
            if start < span.start {
                runs.insert(start, (span.start, held));
            }
            if end > span.end {
                runs.insert(
                    span.end,
                    (end, held.advanced(span.end.saturating_sub(start))),
                );
            }
        }
        if let Some(byte) = byte {
            runs.insert(span.start, (span.end, byte));
            Self::coalesce(runs, span.start);
            Self::coalesce(runs, span.end);
        }
        if runs.is_empty() {
            roots.remove(&root);
            if roots.is_empty() {
                self.0 = None;
            }
        }
    }

    /// Merges the run starting at `start` into the one before it, where the
    /// two hold one record and meet.
    fn coalesce(runs: &mut Runs, start: i64) {
        let Some((end, byte)) = runs.get(&start).copied() else {
            return;
        };
        let Some((&before, &(before_end, before_byte))) = runs.range(..start).next_back() else {
            return;
        };
        if before_end == start && before_byte.advanced(start.saturating_sub(before)) == byte {
            runs.remove(&start);
            runs.insert(before, (end, before_byte));
        }
    }

    /// States that the `len` bytes at `address` hold, as a store just wrote
    /// them through an address `at` moving so, a value whose content is
    /// `content`.
    pub fn write(&mut self, address: Address, len: usize, at: Dependence, content: Dependence) {
        let Some(span) = Self::span(address, len) else {
            return;
        };
        let byte = match (at.shift(), content.shift()) {
            (Some(at), Some(holds)) if holds.is_zero() => LaunchByte::placed(at, holds, 0, 0),
            (Some(at), Some(holds)) => u8::try_from(len)
                .ok()
                .and_then(|width| LaunchByte::placed(at, holds, 0, width))
                .or(Some(LaunchByte::Varies)),
            _ => Some(LaunchByte::Varies),
        };
        self.set(address.root(), span, byte);
    }

    /// What the byte at `offset` of `root` holds of the launch, `None` for
    /// nothing.
    #[must_use]
    pub fn byte(&self, root: Root, offset: i64) -> Option<LaunchByte> {
        let (start, (end, byte)) = self.runs(root)?.range(..=offset).next_back()?;
        (*end > offset).then(|| byte.advanced(offset.saturating_sub(*start)))
    }

    /// States what the byte at `offset` of `root` holds of the launch.
    pub fn set_byte(&mut self, root: Root, offset: i64, byte: Option<LaunchByte>) {
        if let Some(end) = offset.checked_add(1) {
            self.set(root, offset..end, byte);
        }
    }

    /// How the value the `len` bytes at `address` hold, read through an
    /// address moving as `at`, depends on the launch: fixed where every byte
    /// sits where the address moves and holds a fixed content, moving where
    /// they are the whole of one moving value, varying otherwise.
    #[must_use]
    pub fn read(&self, address: Address, len: usize, at: Dependence) -> Dependence {
        let Some(shift) = at.shift() else {
            return Dependence::Varies;
        };
        let Some(span) = Self::span(address, len) else {
            return at;
        };
        let mut moving = None;
        for (piece, byte) in self.pieces(address.root(), span.clone()) {
            match byte {
                None if shift.is_zero() => {}
                Some(LaunchByte::Placed {
                    at,
                    holds,
                    part,
                    width,
                }) if at == shift => {
                    if holds.is_zero() {
                        continue;
                    }
                    // The bytes must be the whole value, each part where
                    // its index puts it.
                    let index = piece.start.saturating_sub(span.start);
                    if i64::from(part) != index
                        || usize::from(width) != len
                        || moving.is_some_and(|moving| moving != holds)
                    {
                        return Dependence::Varies;
                    }
                    moving = Some(holds);
                }
                _ => return Dependence::Varies,
            }
        }
        // A moving value read whole has every part; a read with a part
        // missing saw a fixed byte among them and varies.
        match moving {
            None => Dependence::Fixed,
            Some(holds) => {
                let whole = self
                    .pieces(address.root(), span.clone())
                    .iter()
                    .all(|(_, byte)| matches!(byte, Some(LaunchByte::Placed { holds: held, .. }) if *held == holds));
                if whole {
                    Dependence::moving(holds)
                } else {
                    Dependence::Varies
                }
            }
        }
    }

    /// Marks as varying every byte of `root` another launch may write
    /// between `low` and `high`, each an offset in this launch and how it
    /// moves, `None` for no bound that way; a launch holds `counts` entries
    /// per vector. A byte at a fixed position varies where any launch's
    /// range may reach it; a byte at a moving position stays where it lies
    /// below the range, or above it, in every launch.
    pub fn vary_reach(
        &mut self,
        root: Root,
        low: Option<(i64, LaunchShift)>,
        high: Option<(i64, LaunchShift)>,
        counts: &[i64; COUNTED],
    ) {
        // The lowest the range starts and the highest it ends in any launch:
        // a term growing with a vector without bound leaves no bound.
        let extreme = |bound: Option<(i64, LaunchShift)>, upward: bool| -> Option<i64> {
            let (offset, shift) = bound?;
            let mut extreme = offset;
            for (term, count) in shift.terms().iter().zip(counts) {
                let term = i64::from(*term);
                if (term > 0) == upward && term != 0 {
                    return None;
                }
                // The other way the bound reaches farthest where the vector
                // is empty.
                extreme = extreme.checked_sub(term.checked_mul(*count)?)?;
            }
            Some(extreme)
        };
        let lowest = extreme(low, false).unwrap_or(i64::MIN);
        let highest = extreme(high, true).unwrap_or(i64::MAX);
        // Whether a byte at `offset` moving by `at` lies on one side of a
        // bound in every launch: the difference is linear in the counts and
        // least where every vector it grows with is empty.
        let beyond = |offset: i64, at: LaunchShift, (from, by): (i64, LaunchShift), above: bool| {
            let (gap, terms) = if above {
                (offset.checked_sub(from), at.checked_sub(by))
            } else {
                (from.checked_sub(offset), by.checked_sub(at))
            };
            let (Some(gap), Some(terms)) = (gap, terms) else {
                return false;
            };
            terms.never_falls()
                && terms
                    .moved(counts, &[0; COUNTED])
                    .and_then(|moved| gap.checked_add(moved))
                    .is_some_and(|least| if above { least >= 0 } else { least > 0 })
        };
        let placed: Vec<(Range<i64>, LaunchShift)> = self
            .held(root)
            .filter_map(|(range, byte)| match byte {
                LaunchByte::Placed { at, .. } if !at.is_zero() => Some((range, at)),
                _ => None,
            })
            .collect();
        // Bytes at fixed positions within any launch's range vary, the
        // moving ones there kept to be judged on their own.
        if lowest < highest {
            let kept: Vec<(Range<i64>, Option<LaunchByte>)> = placed
                .iter()
                .flat_map(|(range, _)| self.pieces(root, range.clone()))
                .collect();
            self.set(root, lowest..highest, Some(LaunchByte::Varies));
            for (range, byte) in kept {
                self.set(root, range, byte);
            }
        }
        for (range, at) in placed {
            let last = range.end.saturating_sub(1);
            let below = low.is_some_and(|low| beyond(last, at, low, false));
            let above = high.is_some_and(|high| beyond(range.start, at, high, true));
            if !(below || above) {
                self.set(root, range, Some(LaunchByte::Varies));
            }
        }
    }

    /// Marks every byte of every root `roots` names as varying.
    pub fn vary_roots(&mut self, roots: impl IntoIterator<Item = Root>) {
        for root in roots {
            self.set(root, i64::MIN..i64::MAX, Some(LaunchByte::Varies));
        }
    }

    /// The runs of `root` that hold anything of the launch, with what their
    /// first byte holds.
    pub fn held(&self, root: Root) -> impl Iterator<Item = (Range<i64>, LaunchByte)> + '_ {
        self.runs(root).into_iter().flat_map(|runs| {
            runs.iter()
                .map(|(start, (end, byte))| (*start..*end, *byte))
        })
    }

    /// The roots holding anything of the launch.
    pub fn roots(&self) -> impl Iterator<Item = Root> + '_ {
        self.0.iter().flat_map(|roots| roots.keys().copied())
    }

    /// What either of two memories holds of the launch: a byte both hold
    /// alike keeps its record, and one they hold apart varies.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        match (&self.0, &other.0) {
            (None, None) => self.clone(),
            (Some(left), Some(right)) if Arc::ptr_eq(left, right) => self.clone(),
            _ => {
                let mut joined = self.clone();
                let roots: Vec<Root> = self.roots().chain(other.roots()).collect();
                for root in roots {
                    let mut edges: Vec<i64> = self
                        .held(root)
                        .chain(other.held(root))
                        .flat_map(|(range, _)| [range.start, range.end])
                        .collect();
                    edges.sort_unstable();
                    edges.dedup();
                    for pair in edges.windows(2) {
                        let &[start, end] = pair else {
                            continue;
                        };
                        let span = start..end;
                        let own = self.pieces(root, span.clone());
                        let theirs = other.pieces(root, span.clone());
                        let same = own.len() == 1 && theirs.len() == 1 && own == theirs;
                        if !same {
                            joined.set(root, span, Some(LaunchByte::Varies));
                        }
                    }
                }
                joined
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pointer::PointerSize;

    fn at(root: Root, offset: i64) -> Address {
        Address::new(root, offset, PointerSize::Bit64)
    }

    /// Whether the byte at `offset` of `root` holds anything of the launch.
    fn holds(bytes: &LaunchBytes, root: Root, offset: i64) -> bool {
        bytes.held(root).any(|(range, _)| range.contains(&offset))
    }

    fn moving(by: i64) -> Dependence {
        Dependence::moving(LaunchShift::per_entry(0, by).expect("a shift"))
    }

    /// **A byte placed where the launch moves reads fixed through a pointer
    /// moving alike, and as another launch's through any other.** A fixed
    /// word stored through a pointer moving a word per argument reads fixed
    /// through such a pointer, varies through a fixed one and through one
    /// moving otherwise; overwritten through a fixed pointer it reads fixed
    /// there again.
    #[test]
    fn a_placed_byte_reads_fixed_through_a_pointer_moving_alike() {
        let mut bytes = LaunchBytes::default();
        let word = at(Root::Stack, 0x40);
        bytes.write(word, 8, moving(8), Dependence::Fixed);
        assert_eq!(bytes.read(word, 8, moving(8)), Dependence::Fixed);
        assert_eq!(bytes.read(word, 4, moving(8)), Dependence::Fixed);
        assert_eq!(bytes.read(word, 8, Dependence::Fixed), Dependence::Varies);
        assert_eq!(bytes.read(word, 8, moving(16)), Dependence::Varies);
        assert_eq!(
            bytes.read(at(Root::Stack, 0x48), 8, Dependence::Fixed),
            Dependence::Fixed,
            "the next word holds nothing of the launch"
        );
        bytes.write(word, 8, Dependence::Fixed, Dependence::Fixed);
        assert_eq!(bytes.read(word, 8, Dependence::Fixed), Dependence::Fixed);
        assert_eq!(
            bytes,
            LaunchBytes::default(),
            "nothing of the launch is left"
        );
    }

    /// Copies the `len` bytes at `from` to `to` byte by byte, as a copying
    /// operation reading through an address moving as `read` and writing
    /// through one moving as `written` does ([`LaunchByte::moved`]).
    fn copied(
        bytes: &mut LaunchBytes,
        (from, to): (Address, Address),
        len: i64,
        (read, written): (Dependence, Dependence),
    ) {
        for index in 0..len {
            let byte = bytes.byte(from.root(), from.offset() + index);
            bytes.set_byte(
                to.root(),
                to.offset() + index,
                LaunchByte::moved(byte, read, written),
            );
        }
    }

    /// **A moving value spilled whole reads back moving; any part of it, or
    /// a read across it, varies.**
    #[test]
    fn a_spilled_moving_value_reads_back_whole() {
        let mut bytes = LaunchBytes::default();
        let slot = at(Root::Stack, -0x20);
        bytes.write(slot, 8, Dependence::Fixed, moving(8));
        assert_eq!(bytes.read(slot, 8, Dependence::Fixed), moving(8));
        assert_eq!(bytes.read(slot, 4, Dependence::Fixed), Dependence::Varies);
        assert_eq!(
            bytes.read(at(Root::Stack, -0x1c), 8, Dependence::Fixed),
            Dependence::Varies
        );
        let mut moved = bytes.clone();
        let copy = at(Root::Stack, -0x40);
        copied(
            &mut moved,
            (slot, copy),
            8,
            (Dependence::Fixed, Dependence::Fixed),
        );
        assert_eq!(
            moved.read(copy, 8, Dependence::Fixed),
            moving(8),
            "a copy of the whole value, byte by byte, moves alike"
        );
    }

    /// **A copy through moving pointers moves what it copies.** The
    /// launch's fixed word at a position moving a word per argument, copied
    /// through that moving pointer to a fixed buffer through a pointer
    /// moving two words per argument, reads fixed through the destination
    /// pointer's motion; read through the source pointer's motion it varies,
    /// and copied through a fixed pointer it varies.
    #[test]
    fn a_copy_through_moving_pointers_moves_what_it_copies() {
        let mut bytes = LaunchBytes::default();
        let source = at(Root::Stack, 0x20);
        bytes.write(source, 8, moving(8), Dependence::Fixed);
        let target = at(Root::Stack, -0x800);
        let mut moved = bytes.clone();
        copied(&mut moved, (source, target), 8, (moving(8), moving(16)));
        assert_eq!(moved.read(target, 8, moving(16)), Dependence::Fixed);
        assert_eq!(moved.read(target, 8, moving(8)), Dependence::Varies);
        let mut through_fixed = bytes.clone();
        copied(
            &mut through_fixed,
            (source, target),
            8,
            (Dependence::Fixed, Dependence::Fixed),
        );
        assert_eq!(
            through_fixed.read(target, 8, Dependence::Fixed),
            Dependence::Varies,
            "read through a fixed pointer, the moving word is another launch's"
        );
    }

    /// **Two paths keep a byte they hold alike, and one they hold apart
    /// varies.**
    #[test]
    fn joined_paths_keep_what_they_hold_alike() {
        let mut left = LaunchBytes::default();
        left.write(at(Root::Stack, 0), 8, moving(8), Dependence::Fixed);
        let mut right = left.clone();
        right.write(at(Root::Stack, 4), 2, Dependence::Varies, Dependence::Fixed);
        let joined = left.join(&right);
        assert_eq!(
            joined.read(at(Root::Stack, 0), 4, moving(8)),
            Dependence::Fixed
        );
        assert_eq!(
            joined.read(at(Root::Stack, 4), 2, moving(8)),
            Dependence::Varies
        );
        assert_eq!(
            joined.read(at(Root::Stack, 6), 2, moving(8)),
            Dependence::Fixed
        );
        assert!(!holds(&joined, Root::Symbol, 0));
    }

    /// **What another launch's rounds may write varies; what lies beyond
    /// them in every launch stays.** A copy loop started at a fixed buffer
    /// at `-0x800` stepping up, ended where a walk over the environment
    /// ended, a word per environment entry further on in every launch:
    /// fixed bytes from the buffer on vary in some launch, those below it
    /// stay; a launch word moving a word per argument and per entry, far
    /// above, stays above the range in every launch; one moving by
    /// arguments alone below the range's end varies.
    #[test]
    fn what_other_rounds_may_write_varies() {
        let per = |vector: usize| LaunchShift::per_entry(vector, 8).expect("a shift");
        let both = per(0).checked_add(per(1)).expect("a shift");
        let mut bytes = LaunchBytes::default();
        bytes.write(
            at(Root::Stack, 0x40),
            8,
            Dependence::moving(both),
            Dependence::Fixed,
        );
        bytes.write(
            at(Root::Stack, -0x7f0),
            8,
            Dependence::moving(per(0)),
            Dependence::Fixed,
        );
        let counts = [1, 0, 0, 0];
        bytes.vary_reach(
            Root::Stack,
            Some((-0x800, LaunchShift::ZERO)),
            Some((-0x7f8, per(1))),
            &counts,
        );
        assert!(holds(&bytes, Root::Stack, -0x800) && holds(&bytes, Root::Stack, 0x100));
        assert!(
            !holds(&bytes, Root::Stack, -0x801),
            "below the buffer stays"
        );
        assert_eq!(
            bytes.read(at(Root::Stack, 0x40), 8, Dependence::moving(both)),
            Dependence::Fixed,
            "the launch's word stays above every launch's range"
        );
        assert_eq!(
            bytes.read(at(Root::Stack, -0x7f0), 8, Dependence::moving(per(0))),
            Dependence::Varies,
            "a word another launch's rounds may reach varies"
        );
    }
}

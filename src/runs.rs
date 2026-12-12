//! Coordinates held as the fewest half-open runs that cover them.
//!
//! A [`Runs`] answers which coordinates of an ordered space some writes,
//! reads or marks reached, at a cost that follows the number of runs rather
//! than the number of coordinates: covering a range merges every run it
//! overlaps or touches, and uncovering one cuts the runs it reaches. The runs
//! are kept disjoint and apart, so two sets covering the same coordinates
//! are equal however each was built.
//!
//! # Example
//!
//! ```rust
//! use analyssa::Runs;
//!
//! let mut runs = Runs::default();
//! runs.insert(0..4);
//! runs.insert(8..12);
//! runs.insert(4..8);
//! assert_eq!(runs.iter().collect::<Vec<_>>(), [0..12]);
//! runs.remove(2..10);
//! assert_eq!(runs.iter().collect::<Vec<_>>(), [0..2, 10..12]);
//! let cut: Runs<u32> = [11..20].into_iter().collect();
//! assert_eq!(runs.difference(&cut).iter().collect::<Vec<_>>(), [0..2, 10..11]);
//! assert!(runs.contains(11) && !runs.contains(5));
//! ```

use std::{collections::BTreeMap, ops::Range};

/// The coordinates some half-open runs cover, as runs that neither overlap
/// nor touch.
///
/// A coordinate may lead with the space it lies in, a tuple such as
/// `(space, offset)`: runs of different spaces never merge, provided each
/// run's start and end name the same space.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Runs<T> {
    /// Each run's end, by its start.
    ends: BTreeMap<T, T>,
}

impl<T> Runs<T> {
    /// Nothing covered.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ends: BTreeMap::new(),
        }
    }
}

impl<T> Default for Runs<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord + Copy> Runs<T> {
    /// Covers `run`, merging every run it overlaps or touches; an empty run
    /// covers nothing.
    pub fn insert(&mut self, run: Range<T>) {
        let Range { mut start, mut end } = run;
        if end <= start {
            return;
        }
        if let Some((&before, &reach)) = self.ends.range(..=start).next_back()
            && reach >= start
        {
            // A run already covered changes nothing.
            if reach >= end {
                return;
            }
            start = before;
            end = end.max(reach);
            self.ends.remove(&before);
        }
        while let Some((&next, &reach)) = self.ends.range(start..=end).next() {
            end = end.max(reach);
            self.ends.remove(&next);
        }
        self.ends.insert(start, end);
    }

    /// Uncovers `run`, cutting every run it reaches; an empty run uncovers
    /// nothing, and cuts nothing in two.
    pub fn remove(&mut self, run: Range<T>) {
        let Range { start, end } = run;
        if end <= start {
            return;
        }
        // The runs are disjoint, so those reaching past `start` are the last
        // ones starting before `end`; a cut piece left before `start` ends
        // the walk.
        while let Some((&first, &reach)) = self.ends.range(..end).next_back()
            && reach > start
        {
            self.ends.remove(&first);
            if reach > end {
                self.ends.insert(end, reach);
            }
            if first < start {
                self.ends.insert(first, start);
            }
        }
    }

    /// Uncovers everything.
    pub fn clear(&mut self) {
        self.ends.clear();
    }

    /// Whether `at` is covered.
    #[must_use]
    pub fn contains(&self, at: T) -> bool {
        self.ends
            .range(..=at)
            .next_back()
            .is_some_and(|(_, reach)| at < *reach)
    }

    /// Whether any coordinate of `run` is covered.
    #[must_use]
    pub fn overlaps(&self, run: Range<T>) -> bool {
        run.start < run.end
            && self
                .ends
                .range(..run.end)
                .next_back()
                .is_some_and(|(_, reach)| *reach > run.start)
    }

    /// The coordinates both cover, in one pass over the runs of each.
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        let mut both = Self::default();
        let (mut mine, mut theirs) = (self.iter().peekable(), other.iter().peekable());
        while let (Some(left), Some(right)) = (mine.peek(), theirs.peek()) {
            let (start, end) = (left.start.max(right.start), left.end.min(right.end));
            if start < end {
                // Overlapping runs of one set are apart, so the intersection
                // pieces are too: each is a run of its own.
                both.ends.insert(start, end);
            }
            if left.end <= right.end {
                mine.next();
            } else {
                theirs.next();
            }
        }
        both
    }

    /// The coordinates this covers and `other` does not, in one pass over the
    /// runs of each.
    #[must_use]
    pub fn difference(&self, other: &Self) -> Self {
        let mut left = Self::default();
        let mut cuts = other.iter().peekable();
        for run in self.iter() {
            let mut start = run.start;
            while let Some(cut) = cuts.peek() {
                if cut.end <= start {
                    cuts.next();
                    continue;
                }
                if cut.start >= run.end {
                    break;
                }
                // The pieces of one run lie between cuts, and the runs lie
                // apart: each piece is a run of its own.
                if cut.start > start {
                    left.ends.insert(start, cut.start);
                }
                if cut.end >= run.end {
                    // The cut may reach the next run too: it stays.
                    start = run.end;
                    break;
                }
                start = cut.end;
                cuts.next();
            }
            if start < run.end {
                left.ends.insert(start, run.end);
            }
        }
        left
    }

    /// The runs that cover `at` or lie past it, in order.
    pub fn onward(&self, at: T) -> impl Iterator<Item = Range<T>> + '_ {
        let first = self
            .ends
            .range(..=at)
            .next_back()
            .filter(|(_, reach)| **reach > at)
            .map_or(at, |(start, _)| *start);
        self.ends.range(first..).map(|(&start, &end)| start..end)
    }

    /// The runs, in order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = Range<T>> + '_ {
        self.ends.iter().map(|(&start, &end)| start..end)
    }

    /// How many runs cover the coordinates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether nothing is covered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }
}

impl<T: Ord + Copy> Extend<Range<T>> for Runs<T> {
    fn extend<I: IntoIterator<Item = Range<T>>>(&mut self, runs: I) {
        for run in runs {
            self.insert(run);
        }
    }
}

impl<T: Ord + Copy> FromIterator<Range<T>> for Runs<T> {
    fn from_iter<I: IntoIterator<Item = Range<T>>>(runs: I) -> Self {
        let mut covered = Self::default();
        covered.extend(runs);
        covered
    }
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::*;

    /// Every coordinate below `limit` `runs` covers, one by one.
    fn covered(runs: &Runs<u8>, limit: u8) -> Vec<u8> {
        (0..limit).filter(|&at| runs.contains(at)).collect()
    }

    /// **The runs are the fewest that cover the coordinates.** Overlapping
    /// and touching runs merge in any insertion order, runs apart stay apart,
    /// and two sets covering the same coordinates are equal.
    #[test]
    fn runs_merge_what_they_overlap_or_touch_in_any_order() {
        let pieces = [10..14, 20..24, 14..16, 12..21, 30..31];
        let forward: Runs<u8> = pieces.iter().cloned().collect();
        let backward: Runs<u8> = pieces.iter().rev().cloned().collect();
        assert_eq!(forward, backward);
        assert_eq!(forward.iter().collect::<Vec<_>>(), [10..24, 30..31]);
        assert_eq!(forward.len(), 2);
        let mut empty = forward.clone();
        empty.insert(5..5);
        empty.insert(Range { start: 7, end: 3 });
        assert_eq!(empty, forward);
    }

    /// **Uncovering cuts exactly what it reaches.** A cut inside a run
    /// splits it, a cut over several trims the outer two and drops the rest,
    /// and every coordinate answers as a byte-by-byte model does.
    #[test]
    fn removing_a_run_uncovers_exactly_its_coordinates() {
        let mut runs: Runs<u8> = [0..10, 20..30, 40..50].into_iter().collect();
        let mut model: Vec<u8> = covered(&runs, 64);
        for cut in [4..6, 8..45, 0..1, 49..60, 3..3] {
            runs.remove(cut.clone());
            model.retain(|at| !cut.contains(at));
            assert_eq!(covered(&runs, 64), model, "after removing {cut:?}");
        }
        assert_eq!(runs.iter().collect::<Vec<_>>(), [1..4, 6..8, 45..49]);
        runs.clear();
        assert!(runs.is_empty());
    }

    /// **Overlap and intersection agree with the coordinates.** Each is
    /// checked against the covered coordinates of both sets.
    #[test]
    fn overlap_and_intersection_answer_by_coordinate() {
        let left: Runs<u8> = [0..10, 20..30, 40..41].into_iter().collect();
        let right: Runs<u8> = [5..25, 29..45].into_iter().collect();
        let both = left.intersection(&right);
        let model: Vec<u8> = covered(&left, 64)
            .into_iter()
            .filter(|&at| right.contains(at))
            .collect();
        assert_eq!(covered(&both, 64), model);
        assert_eq!(
            both.iter().collect::<Vec<_>>(),
            [5..10, 20..25, 29..30, 40..41]
        );
        assert_eq!(both, right.intersection(&left));
        assert!(left.overlaps(9..12) && left.overlaps(15..21) && left.overlaps(40..41));
        assert!(!left.overlaps(10..20) && !left.overlaps(30..40) && !left.overlaps(5..5));
    }

    /// **A difference keeps exactly the coordinates the other set does not
    /// cover**: a cut inside a run splits it, one cut reaching over two runs
    /// trims both, and with the intersection it makes the whole set again.
    /// Each case is checked coordinate by coordinate against the two sets.
    #[test]
    fn a_difference_keeps_what_the_other_does_not_cover() {
        let left: Runs<u8> = [0..10, 20..30, 40..50, 60..61].into_iter().collect();
        let rights: [Runs<u8>; 6] = [
            iter::once(4..6).collect(),
            iter::once(8..45).collect(),
            [0..10, 20..30].into_iter().collect(),
            [25..26, 28..42, 49..64].into_iter().collect(),
            Runs::new(),
            iter::once(50..60).collect(),
        ];
        for right in rights {
            let cuts: Vec<_> = right.iter().collect();
            let rest = left.difference(&right);
            let model: Vec<u8> = covered(&left, 64)
                .into_iter()
                .filter(|&at| !right.contains(at))
                .collect();
            assert_eq!(covered(&rest, 64), model, "less {cuts:?}");
            let rebuilt: Runs<u8> = rest
                .iter()
                .chain(left.intersection(&right).iter())
                .collect();
            assert_eq!(rebuilt, left, "less {cuts:?}, with what it took");
        }
        let split = left.difference(&iter::once(4..6).collect());
        assert_eq!(
            split.iter().collect::<Vec<_>>(),
            [0..4, 6..10, 20..30, 40..50, 60..61]
        );
    }

    /// **The runs onward from a coordinate are the one covering it and every
    /// one past it.** Each answer is checked against the runs in order.
    #[test]
    fn runs_onward_start_at_the_run_covering_the_coordinate() {
        let runs: Runs<u8> = [2..5, 8..9, 12..20].into_iter().collect();
        for at in 0..24 {
            let model: Vec<_> = runs.iter().filter(|run| run.end > at).collect();
            assert_eq!(runs.onward(at).collect::<Vec<_>>(), model, "from {at}");
        }
    }

    /// **Runs of different spaces never merge.** A coordinate leading with
    /// its space keeps each space's runs apart even where their offsets meet.
    #[test]
    fn runs_of_different_spaces_stay_apart() {
        let mut runs: Runs<(u8, i64)> = Runs::default();
        runs.insert((1, 0)..(1, 8));
        runs.insert((2, 8)..(2, 16));
        runs.insert((1, 8)..(1, 12));
        assert_eq!(
            runs.iter().collect::<Vec<_>>(),
            [(1, 0)..(1, 12), (2, 8)..(2, 16)]
        );
        runs.remove((1, 4)..(1, i64::MAX));
        assert!(runs.contains((2, 8)) && !runs.contains((1, 4)));
    }
}

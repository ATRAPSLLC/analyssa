//! Sequencing a parallel copy into ordered assignments.
//!
//! A join's phis read every operand on entry, before any of their results
//! exists, so the copies one predecessor needs when SSA is taken apart take
//! effect together. Code that writes one variable at a time has no parallel
//! assignment. Written in phi order, a copy whose source reads another copy's
//! destination reads the value that copy has just stored - the swap
//! `r1 = phi(.., r2)`, `r2 = phi(.., r1)` becomes `r1 = r2; r2 = r1` and both
//! end up holding `r2`.
//!
//! The order that is correct writes a destination only once no copy still to
//! come reads it. When every remaining destination is still read, the copies
//! form a cycle; reading one source into a temporary first breaks it, and that
//! copy's destination is then written from the temporary once nothing else
//! needs its old value.
//!
//! The destinations and sources are the caller's own: a destination `D` is
//! whatever it writes (a local's id), a source `S` whatever it reads from
//! (a local, a constant, a folded expression), and each copy states which
//! destinations its source reads.

use std::{collections::BTreeSet, hash::Hash, mem};

use rustc_hash::FxHashMap;

/// One predecessor's copies, which take effect together.
#[derive(Debug, Clone)]
pub struct ParallelCopy<D, S> {
    /// The copies not yet ordered, in the order they were given.
    pending: Vec<Assignment<D, S>>,
}

/// One copy: its destination, its source, and the destinations its source
/// reads.
#[derive(Debug, Clone)]
struct Assignment<D, S> {
    /// What is written.
    dest: D,
    /// What is written to it.
    src: S,
    /// Every destination `src` reads - through a memory operand's base or
    /// index, inside a folded computation, or as itself.
    reads: Vec<D>,
}

impl<D: Copy + Eq + Hash, S> ParallelCopy<D, S> {
    /// Gathers copies that take effect together.
    ///
    /// # Arguments
    ///
    /// * `copies` - `(destination, source, destinations the source reads)`,
    ///   one per phi. Every destination is distinct.
    pub fn new(copies: impl IntoIterator<Item = (D, S, Vec<D>)>) -> Self {
        Self {
            pending: copies
                .into_iter()
                .map(|(dest, src, reads)| Assignment { dest, src, reads })
                .collect(),
        }
    }

    /// Orders the copies so that no source reads a destination an earlier copy
    /// wrote.
    ///
    /// Among the copies that may go next, the first given goes first, so copies
    /// that do not depend on one another keep their order. Each copy counts
    /// the reads of its destination by copies still to come, so the order
    /// costs a step per copy and per destination read: a copy is
    /// written when its count falls to zero. Where every copy left is still
    /// read, the copies form a cycle; one copy on it, and never a copy merely
    /// hanging off it, is read into a temporary, so a cycle costs one
    /// temporary and one copy more.
    ///
    /// # Arguments
    ///
    /// * `fresh` - Allocates a destination no copy names, for breaking a cycle.
    /// * `read` - The source that reads a destination back, for writing a
    ///   cycle's copy out of its temporary.
    ///
    /// # Returns
    ///
    /// `(destination, source)` assignments in the order to write them.
    pub fn sequence(self, mut fresh: impl FnMut() -> D, read: impl Fn(D) -> S) -> Vec<(D, S)> {
        let mut pending: Vec<Option<Assignment<D, S>>> =
            self.pending.into_iter().map(Some).collect();
        let by_dest: FxHashMap<D, usize> = pending
            .iter()
            .enumerate()
            .filter_map(|(index, copy)| copy.as_ref().map(|copy| (copy.dest, index)))
            .collect();
        // For each copy, the copies whose destinations its source reads (other
        // than its own), and the copies that read its destination; a copy's
        // count is how many of those readers are still to be written.
        let mut feeds: Vec<Vec<usize>> = vec![Vec::new(); pending.len()];
        let mut readers: Vec<Vec<usize>> = vec![Vec::new(); pending.len()];
        for (index, copy) in pending.iter().enumerate() {
            let Some(copy) = copy else { continue };
            for read in &copy.reads {
                if let Some(&fed) = by_dest.get(read)
                    && fed != index
                    && feeds
                        .get(index)
                        .is_some_and(|feeding| !feeding.contains(&fed))
                    && let (Some(feeding), Some(reading)) =
                        (feeds.get_mut(index), readers.get_mut(fed))
                {
                    feeding.push(fed);
                    reading.push(index);
                }
            }
        }
        let mut count: Vec<usize> = readers.iter().map(Vec::len).collect();
        let mut broken: Vec<bool> = vec![false; pending.len()];
        let mut ready: BTreeSet<usize> = count
            .iter()
            .enumerate()
            .filter_map(|(index, readers)| (*readers == 0).then_some(index))
            .collect();
        let mut left = pending.len();
        let mut ordered: Vec<(D, S)> = Vec::with_capacity(left.saturating_add(1));
        // Releases the destinations `copy` read: they wait for one reader fewer.
        let mut release = |copy: usize, count: &mut Vec<usize>, ready: &mut BTreeSet<usize>| {
            for &fed in feeds.get(copy).map(Vec::as_slice).unwrap_or_default() {
                if let Some(waiting) = count.get_mut(fed) {
                    *waiting = waiting.saturating_sub(1);
                    if *waiting == 0 {
                        ready.insert(fed);
                    }
                }
            }
            if let Some(feeding) = feeds.get_mut(copy) {
                feeding.clear();
            }
        };
        while left > 0 {
            if let Some(index) = ready.pop_first() {
                let Some(copy) = pending.get_mut(index).and_then(Option::take) else {
                    continue;
                };
                left = left.saturating_sub(1);
                ordered.push((copy.dest, copy.src));
                release(index, &mut count, &mut ready);
                continue;
            }
            // Every copy left is read by another left: following, from the
            // first, a reader still to come must come round to a copy met
            // before, which lies on a cycle. Its source is read into a
            // temporary now, while all of its inputs are intact; its
            // destination is written from the temporary once the copies that
            // still need its old value are.
            let Some(start) = pending.iter().position(Option::is_some) else {
                break;
            };
            let mut met = vec![false; pending.len()];
            let mut at = start;
            while let Some(seen) = met.get_mut(at)
                && !*seen
            {
                *seen = true;
                // Only follow unbroken readers: a copy whose source was already
                // moved into a temporary no longer reads any pending
                // destination, even while its own destination still waits on
                // other readers.
                let Some(&next) = readers.get(at).and_then(|readers| {
                    readers.iter().find(|&&reader| {
                        pending.get(reader).is_some_and(Option::is_some)
                            && !broken.get(reader).copied().unwrap_or(true)
                    })
                }) else {
                    break;
                };
                at = next;
            }
            if let Some(flag) = broken.get_mut(at) {
                if *flag {
                    break;
                }
                *flag = true;
            }
            let Some(copy) = pending.get_mut(at).and_then(Option::as_mut) else {
                break;
            };
            let temporary = fresh();
            let src = mem::replace(&mut copy.src, read(temporary));
            copy.reads = vec![temporary];
            ordered.push((temporary, src));
            release(at, &mut count, &mut ready);
        }
        ordered
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// Runs `assignments` one after another over `initial` and returns the
    /// final value of every variable, where a value is the variable whose
    /// initial content it holds.
    fn run(initial: &[u32], assignments: &[(u32, u32)]) -> BTreeMap<u32, u32> {
        let mut state: BTreeMap<u32, u32> = initial.iter().map(|id| (*id, *id)).collect();
        for (dest, src) in assignments {
            let value = state.get(src).copied().unwrap_or(*src);
            state.insert(*dest, value);
        }
        state
    }

    /// What the copies mean: every destination receives its source's value
    /// from before any of them ran.
    fn simultaneous(initial: &[u32], copies: &[(u32, u32)]) -> BTreeMap<u32, u32> {
        let mut state: BTreeMap<u32, u32> = initial.iter().map(|id| (*id, *id)).collect();
        for (dest, src) in copies {
            state.insert(*dest, *src);
        }
        state
    }

    /// Sequences `copies` over variables `initial`, allocating temporaries
    /// from 100 up, and checks the result against the simultaneous meaning.
    fn assert_sequenced_correctly(initial: &[u32], copies: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut next = 100;
        let sequenced =
            ParallelCopy::new(copies.iter().map(|(dest, src)| (*dest, *src, vec![*src]))).sequence(
                || {
                    next += 1;
                    next
                },
                |temporary| temporary,
            );
        let mut after = run(initial, &sequenced);
        after.retain(|id, _| *id < 100);
        assert_eq!(after, simultaneous(initial, copies), "{sequenced:?}");
        sequenced
    }

    /// Copies that read nothing another writes keep the order they were given.
    #[test]
    fn independent_copies_keep_their_order() {
        let sequenced = assert_sequenced_correctly(&[1, 2, 3, 4], &[(1, 3), (2, 4)]);
        assert_eq!(sequenced, vec![(1, 3), (2, 4)]);
    }

    /// A copy whose destination another reads waits for that copy.
    #[test]
    fn a_read_destination_is_written_after_its_reader() {
        let sequenced = assert_sequenced_correctly(&[1, 2, 3], &[(2, 3), (1, 2)]);
        assert_eq!(sequenced, vec![(1, 2), (2, 3)]);
    }

    /// A swap is a cycle, and one temporary breaks it.
    #[test]
    fn a_swap_goes_through_one_temporary() {
        let sequenced = assert_sequenced_correctly(&[1, 2], &[(1, 2), (2, 1)]);
        assert_eq!(sequenced.len(), 3, "{sequenced:?}");
    }

    /// A rotation of three is one cycle too, and a copy hanging off it is
    /// ordered around it.
    #[test]
    fn a_rotation_with_a_tail_is_sequenced() {
        assert_sequenced_correctly(&[1, 2, 3, 4], &[(1, 2), (2, 3), (3, 1), (4, 1)]);
    }

    /// **Ten thousand copies chained back to front are ordered without a
    /// temporary, and a rotation of as many with one.** Each copy reads the
    /// next one's destination, given last first, so the copy that may go first
    /// is the last given; a search for it among the copies still to come at
    /// every step made the order cubic in their number. Joined into a
    /// rotation, they form one cycle, broken once.
    #[test]
    fn long_chains_and_rotations_are_ordered_in_one_pass() {
        let ids: Vec<u32> = (1..=10_000).collect();
        // Sequences `copies` with temporaries above every id, and checks the
        // ids against the simultaneous meaning.
        let sequenced = |copies: &[(u32, u32)]| {
            let mut next = 20_000;
            let sequenced =
                ParallelCopy::new(copies.iter().map(|(dest, src)| (*dest, *src, vec![*src])))
                    .sequence(
                        || {
                            next += 1;
                            next
                        },
                        |temporary| temporary,
                    );
            let mut after = run(&ids, &sequenced);
            after.retain(|id, _| *id <= 10_000);
            assert_eq!(after, simultaneous(&ids, copies));
            sequenced.len()
        };
        let chain: Vec<(u32, u32)> = ids
            .windows(2)
            .rev()
            .map(|pair| (pair[0], pair[1]))
            .collect();
        assert_eq!(sequenced(&chain), chain.len(), "no temporary");
        let mut rotation = chain.clone();
        rotation.push((10_000, 1));
        assert_eq!(sequenced(&rotation), rotation.len() + 1, "one temporary");
    }

    /// **A cycle is broken at a copy on it, not at one hanging off it.** `4`
    /// reads nothing a copy writes, but the cycle `1 <- 2`, `2 <- 1` reads it
    /// (`1`'s source is `2 + 4`) and it is given first: broken there, the
    /// cycle still needed a second temporary of its own.
    #[test]
    fn a_cycle_is_broken_on_the_cycle() {
        let mut next = 100;
        let sequenced =
            ParallelCopy::new([(4u32, 9u32, vec![]), (1, 2, vec![2, 4]), (2, 1, vec![1])])
                .sequence(
                    || {
                        next += 1;
                        next
                    },
                    |temporary| temporary,
                );
        let temporaries = sequenced.iter().filter(|(dest, _)| *dest > 100).count();
        assert_eq!(temporaries, 1, "{sequenced:?}");
        // The order: what reads 1 and 4 goes before they are written.
        let position = |dest: u32| sequenced.iter().position(|(written, _)| *written == dest);
        assert!(position(101) < position(2) && position(2) < position(1));
        assert!(position(101) < position(4));
    }

    /// A copy may read its own destination: `x = x` reads before it writes, and
    /// is not a cycle.
    #[test]
    fn a_copy_reading_its_own_destination_needs_no_temporary() {
        let sequenced = assert_sequenced_correctly(&[1, 2], &[(1, 1), (2, 1)]);
        assert_eq!(sequenced.len(), 2, "{sequenced:?}");
    }

    /// **Overlapping cycles that share a destination terminate and break each
    /// cycle once.** `1` reads `2`, `2` reads both `1` and `3` (as a folded
    /// expression does), and `3` reads `2`. Breaking `1` leaves `2` still read
    /// by `3`, so the next break must step into `3`'s cycle rather than
    /// re-breaking `1` forever.
    #[test]
    fn overlapping_cycles_terminate_and_preserve_order() {
        let mut next = 100u32;
        let sequenced = ParallelCopy::new([
            (1u32, 10u32, vec![2]),
            (2u32, 20u32, vec![1, 3, 3]),
            (3u32, 30u32, vec![2]),
        ])
        .sequence(
            || {
                next += 1;
                next
            },
            |temporary| temporary,
        );
        // Every destination is written exactly once, and at most two
        // temporaries break the two overlapping cycles.
        let temporaries = sequenced.iter().filter(|(dest, _)| *dest > 100).count();
        assert!(
            (1..=2).contains(&temporaries),
            "expected 1 or 2 temporaries, got {sequenced:?}"
        );
        let pos = |dest: u32| sequenced.iter().position(|(d, _)| *d == dest).unwrap();
        let src_read_pos = |src: u32| sequenced.iter().position(|(_, s)| *s == src).unwrap();
        // Original sources (10 reads 2, 20 reads 1 & 3, 30 reads 2) are all
        // evaluated before any destination they depend on is overwritten.
        assert!(src_read_pos(10) < pos(2), "{sequenced:?}");
        assert!(src_read_pos(20) < pos(1), "{sequenced:?}");
        assert!(src_read_pos(20) < pos(3), "{sequenced:?}");
        assert!(src_read_pos(30) < pos(2), "{sequenced:?}");
    }
}

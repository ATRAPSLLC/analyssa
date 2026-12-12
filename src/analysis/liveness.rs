//! Where a variable group is live, for pruned phi placement.
//!
//! A group is live into a block when the block reads it before writing it,
//! or when a successor it is live into is reached through the block without
//! the block writing it. A phi only goes where its group is live, so a
//! join nothing reads past never gets one.
//!
//! The reads are exact: a block that writes a group and then reads it reads
//! its own write, and is not live-in for that read. Treating every block
//! that reads a group as live-in, whatever came first, made a loop whose
//! body writes a local before reading it on every iteration live at the
//! loop's head, and placed a phi there whose entry operand names a value the
//! local does not have on entry.
//!
//! Each group's sets are as large as its accesses, and liveness is solved a
//! group at a time, from the blocks the group is read in, so a function of
//! many groups pays for each group's region, not for a bit per block for
//! every group.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::Adjacency;

/// Where one variable group is accessed, by block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupAccesses {
    /// The blocks that read the group before any write of it there: live
    /// into by their own read. A throw out of a block reads what the block
    /// was entered with, so a block throwing to a handler the group is live
    /// into is one too.
    pub exposed: BTreeSet<usize>,
    /// The blocks that write the group.
    pub written: BTreeSet<usize>,
    /// The blocks whose end the group must reach: the predecessor of each
    /// phi operand naming one of its values.
    pub live_out: BTreeSet<usize>,
}

impl GroupAccesses {
    /// Returns the blocks the group is live into: those reading it before
    /// writing it, those whose end it must reach without their writing it, and every
    /// block from which one of those is reached without a write of the group
    /// on the way.
    ///
    /// # Arguments
    ///
    /// * `predecessors` - Each block's predecessors; a block past them has
    ///   none.
    #[must_use]
    pub fn live_in(&self, predecessors: &Adjacency) -> BTreeSet<usize> {
        let mut live: BTreeSet<usize> = BTreeSet::new();
        let mut pending: Vec<usize> = self.exposed.iter().copied().collect();
        pending.extend(
            self.live_out
                .iter()
                .copied()
                .filter(|block| !self.written.contains(block)),
        );
        while let Some(block) = pending.pop() {
            if !live.insert(block) {
                continue;
            }
            for &predecessor in predecessors.row(block) {
                if !self.written.contains(&predecessor) && !live.contains(&predecessor) {
                    pending.push(predecessor);
                }
            }
        }
        live
    }
}

/// Every rename group's accesses, and the blocks each is live into.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Liveness {
    /// Each group's accesses.
    accesses: BTreeMap<u32, GroupAccesses>,
    /// The blocks each solved group is live into.
    live_in: BTreeMap<u32, BTreeSet<usize>>,
}

impl Liveness {
    /// Solves where each group in `accesses` that `solved` admits is live;
    /// a group it does not admit is live nowhere.
    ///
    /// # Arguments
    ///
    /// * `accesses` - Each group's accesses.
    /// * `predecessors` - Each block's predecessors.
    /// * `solved` - Whether a group's liveness is asked.
    #[must_use]
    pub fn solve(
        accesses: BTreeMap<u32, GroupAccesses>,
        predecessors: &Adjacency,
        solved: impl Fn(u32) -> bool,
    ) -> Self {
        let live_in = accesses
            .iter()
            .filter(|(group, _)| solved(**group))
            .map(|(group, accesses)| (*group, accesses.live_in(predecessors)))
            .collect();
        Self { accesses, live_in }
    }

    /// Returns the blocks each solved group is live into.
    #[must_use]
    pub const fn live_in(&self) -> &BTreeMap<u32, BTreeSet<usize>> {
        &self.live_in
    }

    /// Returns the blocks each solved group is live into, consuming the
    /// solution.
    #[must_use]
    pub fn into_live_in(self) -> BTreeMap<u32, BTreeSet<usize>> {
        self.live_in
    }

    /// Makes each group live into a handler live into every block that
    /// throws to it, and returns how many times a group was solved again.
    ///
    /// A throw can happen anywhere in its block, before the block's own
    /// writes included, so it reads what the block was entered with: each
    /// throwing block reads the group before writing it. Repeated until
    /// nothing grows, since a block made live can itself lie in another
    /// handler's region; each round solves again only the groups it made
    /// read in another block.
    ///
    /// # Arguments
    ///
    /// * `throws` - Each handler entry, with the blocks that throw to it.
    /// * `predecessors` - Each block's predecessors.
    pub fn through_throws(
        &mut self,
        throws: &[(usize, Vec<usize>)],
        predecessors: &Adjacency,
    ) -> usize {
        let mut solved = 0usize;
        loop {
            let mut grown: BTreeSet<u32> = BTreeSet::new();
            for (handler, sources) in throws {
                for (group, live) in &self.live_in {
                    if !live.contains(handler) {
                        continue;
                    }
                    let accesses = self.accesses.entry(*group).or_default();
                    for &source in sources {
                        if accesses.exposed.insert(source) {
                            grown.insert(*group);
                        }
                    }
                }
            }
            if grown.is_empty() {
                return solved;
            }
            for group in grown {
                if let Some(accesses) = self.accesses.get(&group) {
                    self.live_in.insert(group, accesses.live_in(predecessors));
                    solved = solved.saturating_add(1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{GroupAccesses, Liveness};
    use crate::graph::Adjacency;

    /// The predecessor table whose row `b` is `rows[b]`.
    fn table(rows: &[&[usize]]) -> Adjacency {
        Adjacency::from_rows(rows.len(), |block, row| {
            row.extend_from_slice(rows.get(block).copied().unwrap_or_default());
        })
    }

    /// The accesses `exposed`, `written` and `live_out` name.
    fn accesses(exposed: &[usize], written: &[usize], live_out: &[usize]) -> GroupAccesses {
        GroupAccesses {
            exposed: exposed.iter().copied().collect(),
            written: written.iter().copied().collect(),
            live_out: live_out.iter().copied().collect(),
        }
    }

    /// **A read at a join is live through both arms back to the write.**
    /// `0 -> 1, 2 -> 3`, written in 0 and read in 3: live into 1, 2 and 3,
    /// not into 0, whose write it reads.
    #[test]
    fn a_read_at_a_join_is_live_through_both_arms() {
        let predecessors = table(&[&[], &[0], &[0], &[1, 2]]);
        assert_eq!(
            accesses(&[3], &[0], &[]).live_in(&predecessors),
            BTreeSet::from([1, 2, 3])
        );
    }

    /// **A loop that writes a local before reading it is not live at its
    /// head.** `0 -> 1 -> 2 -> 1, 2 -> 3`: the body 2 writes and then reads
    /// the local, so the read is its own write's, and nothing above the body
    /// needs the local. The control reads it before writing it, and the
    /// local is live at the head and on entry.
    #[test]
    fn a_loop_writing_before_reading_is_not_live_at_its_head() {
        let predecessors = table(&[&[], &[0, 2], &[1], &[2]]);
        assert_eq!(
            accesses(&[], &[2], &[]).live_in(&predecessors),
            BTreeSet::new()
        );
        assert_eq!(
            accesses(&[2], &[2], &[]).live_in(&predecessors),
            BTreeSet::from([0, 1, 2])
        );
    }

    /// **A round through throws solves again only the groups it grew.** Of
    /// three groups only group 1 is live into the handler 3, which block 1
    /// throws to: block 1 now reads it on entry, so group 1 alone is solved
    /// again, now live into 0 and 1 as well. Groups 0 and 2 keep what they
    /// had.
    #[test]
    fn a_round_through_throws_solves_again_only_the_groups_it_grew() {
        // 0 -> 1 -> 2 -> 3; the handler 3 is also entered by a throw from 1.
        let predecessors = table(&[&[], &[0], &[1], &[2]]);
        let accesses = BTreeMap::from([
            (0, accesses(&[2], &[0], &[])),
            (1, accesses(&[3], &[2], &[])),
            (2, accesses(&[], &[2], &[])),
        ]);
        let mut liveness = Liveness::solve(accesses, &predecessors, |_| true);
        let unthrown = liveness.live_in().clone();
        assert_eq!(unthrown.get(&1), Some(&BTreeSet::from([3])));
        let solved = liveness.through_throws(&[(3, vec![1])], &predecessors);
        assert_eq!(solved, 1, "only the group live into the handler");
        assert_eq!(liveness.live_in().get(&1), Some(&BTreeSet::from([0, 1, 3])));
        assert_eq!(liveness.live_in().get(&0), unthrown.get(&0));
        assert_eq!(liveness.live_in().get(&2), unthrown.get(&2));
    }

    /// **A throw makes a group live into a block that writes it first.**
    /// Block 1 writes group 0 and throws to the handler 2, which reads it:
    /// the throw may come before the write, so group 0 is live into 1, where
    /// the edge alone made it live into the handler only.
    #[test]
    fn a_throw_makes_a_group_live_into_a_block_that_writes_it_first() {
        // 0 -> 1 -> 2; 2 is the handler, also entered by a throw from 1.
        let predecessors = table(&[&[], &[0], &[1]]);
        let accesses = BTreeMap::from([(0, accesses(&[2], &[0, 1], &[]))]);
        let mut liveness = Liveness::solve(accesses, &predecessors, |_| true);
        assert_eq!(liveness.live_in().get(&0), Some(&BTreeSet::from([2])));
        let solved = liveness.through_throws(&[(2, vec![1])], &predecessors);
        assert_eq!(solved, 1);
        assert_eq!(liveness.live_in().get(&0), Some(&BTreeSet::from([1, 2])));
    }

    /// **A phi operand needs the group at the end of its edge.** Read only
    /// by the phi of block 2 on the edge from 1: live into 1 and up to the
    /// write in 0; written in 1 itself, live nowhere.
    #[test]
    fn a_phi_operand_needs_the_group_at_the_end_of_its_edge() {
        let predecessors = table(&[&[], &[0], &[1, 0]]);
        assert_eq!(
            accesses(&[], &[0], &[1]).live_in(&predecessors),
            BTreeSet::from([1])
        );
        assert_eq!(
            accesses(&[], &[0, 1], &[1]).live_in(&predecessors),
            BTreeSet::new()
        );
    }
}

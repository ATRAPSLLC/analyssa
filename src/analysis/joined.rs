//! Values one variable with another: joined whole by a phi or a copy.
//!
//! A phi's result is each of its operands on the edge it takes it from, and a
//! copy's destination is its source; neither computes anything, so the values
//! they join hold one quantity under several names. What one of them is (a
//! pointer to a record, the list a walk steps through) the others are too.
//!
//! The joins are kept with their direction, from the value joined to the value
//! it becomes, so a walk can follow a value only where it flows (what an entry
//! value becomes) or both ways (every name of one variable). A caller adds the
//! joins it knows besides (a step by a constant) and the groups it knows are
//! one variable (the members of one storage web), leaves out the phi operands
//! it knows are another value on their edge (one a branch proves null), and
//! says which values a walk may enter.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    ir::{SsaFunction, SsaVarId, ops::SsaOp, phi::PhiOperand},
    target::Target,
};

/// Which way a walk over [`JoinedValues`] follows a join.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinDirection {
    /// From a value to what it is joined into: a phi's result from an
    /// operand, a copy's destination from its source.
    Into,
    /// Both ways: every value one variable with another.
    Both,
}

/// The joins of one function's values, each from the value joined to the
/// value it becomes, and the groups of values that are one variable.
#[derive(Debug, Clone, Default)]
pub struct JoinedValues {
    /// Each value's joins forward: the values it becomes.
    into: FxHashMap<SsaVarId, Vec<SsaVarId>>,
    /// Each value's joins backward: the values it is joined from.
    from: FxHashMap<SsaVarId, Vec<SsaVarId>>,
    /// The groups of values one variable ([`Self::join_group`]).
    groups: Vec<Vec<SsaVarId>>,
    /// The groups each value is a member of, by index into
    /// [`Self::groups`].
    member_of: FxHashMap<SsaVarId, Vec<usize>>,
}

impl JoinedValues {
    /// The joins `ssa`'s phis and copies make, block by block, a block's phis
    /// before its instructions.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `keeps` - Whether the phi defining `result` is joined to `operand`;
    ///   an operand the caller knows is another value on its edge is left out.
    pub fn of<T: Target>(
        ssa: &SsaFunction<T>,
        mut keeps: impl FnMut(SsaVarId, &PhiOperand) -> bool,
    ) -> Self {
        let mut joined = Self::default();
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                for operand in phi.operands() {
                    if keeps(phi.result(), operand) {
                        joined.join(operand.value(), phi.result());
                    }
                }
            }
            for instruction in block.instructions() {
                if let SsaOp::Copy { dest, src } = instruction.op() {
                    joined.join(*src, *dest);
                }
            }
        }
        joined
    }

    /// Joins `source` into `joined`: the caller knows the two are one
    /// variable.
    ///
    /// # Arguments
    ///
    /// * `source` - The value joined.
    /// * `joined` - The value it becomes.
    pub fn join(&mut self, source: SsaVarId, joined: SsaVarId) {
        self.into.entry(source).or_default().push(joined);
        self.from.entry(joined).or_default().push(source);
    }

    /// Joins `values` into one group: the caller knows they are one
    /// variable, and none of them is joined from another (the members of one
    /// storage web).
    ///
    /// A walk that enters any member reaches every other one, whichever way
    /// it goes and whichever members it refuses: joined pairwise around one
    /// member, the others would be parted wherever the walk refuses that one,
    /// and which member that is would be the caller's choice, not the
    /// program's.
    ///
    /// # Arguments
    ///
    /// * `values` - The values that are one variable.
    pub fn join_group(&mut self, values: impl IntoIterator<Item = SsaVarId>) {
        let group: Vec<SsaVarId> = values.into_iter().collect();
        if group.len() < 2 {
            return;
        }
        let index = self.groups.len();
        for member in &group {
            self.member_of.entry(*member).or_default().push(index);
        }
        self.groups.push(group);
    }

    /// The values a walk from `starts` reaches, each once, in the order it
    /// enters them, the starts left out: the walk follows each join
    /// `direction` names, and enters a value only where `enters` admits it,
    /// going on from there. A value `enters` refuses is not asked again.
    ///
    /// # Arguments
    ///
    /// * `starts` - Where the walk starts.
    /// * `direction` - Which way it follows a join.
    /// * `enters` - Whether the walk enters a value it reaches.
    pub fn reached(
        &self,
        starts: impl IntoIterator<Item = SsaVarId>,
        direction: JoinDirection,
        mut enters: impl FnMut(SsaVarId) -> bool,
    ) -> Vec<SsaVarId> {
        let mut seen: FxHashSet<SsaVarId> = FxHashSet::default();
        let mut pending: Vec<SsaVarId> = Vec::new();
        for start in starts {
            if seen.insert(start) {
                self.push_neighbours(start, direction, &mut pending);
            }
        }
        let mut reached = Vec::new();
        while let Some(value) = pending.pop() {
            if !seen.insert(value) || !enters(value) {
                continue;
            }
            reached.push(value);
            self.push_neighbours(value, direction, &mut pending);
        }
        reached
    }

    /// Pushes the values `value` is joined to, the way `direction` names,
    /// and the other members of its groups, which have no direction.
    fn push_neighbours(
        &self,
        value: SsaVarId,
        direction: JoinDirection,
        pending: &mut Vec<SsaVarId>,
    ) {
        pending.extend(self.into.get(&value).into_iter().flatten());
        if direction == JoinDirection::Both {
            pending.extend(self.from.get(&value).into_iter().flatten());
        }
        for group in self.member_of.get(&value).into_iter().flatten() {
            pending.extend(
                self.groups
                    .get(*group)
                    .into_iter()
                    .flatten()
                    .filter(|member| **member != value),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        analysis::joined::{JoinDirection, JoinedValues},
        ir::{
            block::SsaBlock,
            function::SsaFunction,
            instruction::SsaInstruction,
            ops::SsaOp,
            phi::{PhiNode, PhiOperand},
            variable::{DefSite, SsaVarId, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    /// `entry` and `other` enter blocks 1 and 2, joined at 3 by
    /// `merged = phi(entry, other)`, which `copy` copies; and in block 4,
    /// which no edge reaches, `left` and `right` copy each other.
    fn joins() -> (SsaFunction<MockTarget>, [SsaVarId; 6]) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let mut value = |site: DefSite, at: u16| {
            ssa.create_variable(VariableOrigin::Local(at), 0, site, MockType::I32)
        };
        let entry = value(DefSite::entry(), 0);
        let other = value(DefSite::entry(), 1);
        let merged = value(DefSite::phi(3), 2);
        let copy = value(DefSite::instruction(3, 0), 3);
        let left = value(DefSite::instruction(4, 0), 4);
        let right = value(DefSite::instruction(4, 1), 5);
        let mut head = SsaBlock::new(0);
        head.add_instruction(SsaInstruction::new((), SsaOp::Jump { target: 1 }));
        ssa.add_block(head);
        for (index, target) in [(1, 3), (2, 3)] {
            let mut arm = SsaBlock::new(index);
            arm.add_instruction(SsaInstruction::new((), SsaOp::Jump { target }));
            ssa.add_block(arm);
        }
        let mut join = SsaBlock::new(3);
        let mut phi = PhiNode::new(merged, VariableOrigin::Local(2));
        phi.add_operand(PhiOperand::new(entry, 1));
        phi.add_operand(PhiOperand::new(other, 2));
        join.add_phi(phi);
        join.add_instruction(SsaInstruction::new(
            (),
            SsaOp::Copy {
                dest: copy,
                src: merged,
            },
        ));
        join.add_instruction(SsaInstruction::new((), SsaOp::returns(Some(copy))));
        ssa.add_block(join);
        let mut unreached = SsaBlock::new(4);
        unreached.add_instruction(SsaInstruction::new(
            (),
            SsaOp::Copy {
                dest: left,
                src: right,
            },
        ));
        unreached.add_instruction(SsaInstruction::new(
            (),
            SsaOp::Copy {
                dest: right,
                src: left,
            },
        ));
        unreached.add_instruction(SsaInstruction::new((), SsaOp::returns(None)));
        ssa.add_block(unreached);
        (ssa, [entry, other, merged, copy, left, right])
    }

    /// **A walk into follows a value where it flows, both ways every name of
    /// it.** `entry` flows into the phi and its copy, never into `other`,
    /// which the phi joins it with; both ways, `other` is one variable with it
    /// too. The copies of each other end.
    #[test]
    fn a_walk_into_follows_flow_and_both_ways_every_name() {
        let (ssa, [entry, other, merged, copy, left, right]) = joins();
        let joined = JoinedValues::of(&ssa, |_, _| true);
        let mut into = joined.reached([entry], JoinDirection::Into, |_| true);
        into.sort_unstable();
        assert_eq!(into, vec![merged, copy]);
        let mut both = joined.reached([entry], JoinDirection::Both, |_| true);
        both.sort_unstable();
        assert_eq!(both, vec![other, merged, copy]);
        assert_eq!(
            joined.reached([left], JoinDirection::Both, |_| true),
            vec![right]
        );
    }

    /// **A phi operand left out and a value refused part the variable.**
    /// Leaving out the operand from block 2 keeps `other` apart from `entry`;
    /// refusing the phi's result leaves the walk short of it and of the copy
    /// beyond it. A join the caller adds is walked as the function's are.
    #[test]
    fn a_left_out_operand_and_a_refused_value_part_the_variable() {
        let (ssa, [entry, other, merged, copy, left, _]) = joins();
        let mut kept = JoinedValues::of(&ssa, |_, operand| operand.predecessor() != 2);
        let mut both = kept.reached([entry], JoinDirection::Both, |_| true);
        both.sort_unstable();
        assert_eq!(both, vec![merged, copy]);
        let refused =
            JoinedValues::of(&ssa, |_, _| true)
                .reached([entry], JoinDirection::Both, |value| value != merged);
        assert!(refused.is_empty(), "{refused:?}");
        kept.join(copy, left);
        assert!(
            kept.reached([other], JoinDirection::Both, |_| true)
                .is_empty()
        );
        assert!(
            kept.reached([entry], JoinDirection::Into, |_| true)
                .contains(&left)
        );
    }
    /// **A group's members reach each other past any member refused.** The
    /// four values `0..4` are one variable and the walk refuses `1`: from
    /// `0` it reaches `2` and `3`, whichever member the group was listed
    /// from, and the same both ways and into. The control joins them pairwise
    /// around `1`, the first listed: the refusal parts them.
    #[test]
    fn a_groups_members_reach_each_other_past_a_refused_one() {
        let values = [0, 1, 2, 3].map(SsaVarId::from_index);
        let [first, refused, third, fourth] = values;
        for listed in [values, [refused, first, fourth, third]] {
            let mut joined = JoinedValues::default();
            joined.join_group(listed);
            for direction in [JoinDirection::Both, JoinDirection::Into] {
                let mut reached = joined.reached([first], direction, |value| value != refused);
                reached.sort_unstable();
                assert_eq!(reached, vec![third, fourth], "{listed:?} {direction:?}");
            }
        }
        let mut pairwise = JoinedValues::default();
        for member in [first, third, fourth] {
            pairwise.join(refused, member);
        }
        assert!(
            pairwise
                .reached([first], JoinDirection::Both, |value| value != refused)
                .is_empty()
        );
    }
}

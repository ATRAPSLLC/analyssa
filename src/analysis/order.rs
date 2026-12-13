//! Where each value of a function is defined, as an order of the program.
//!
//! [`DefinitionOrder`] ranks a function's values by the point that defines
//! them. A consumer that offers values one at a time to a first-fit choice -
//! which web a value joins, which of a slot's variables opens first - and
//! offers them in this order decides the same whatever the function's values
//! are numbered: a lowering that creates them in another order, or a pass that
//! renumbers them, changes the ids and not the program.

use rustc_hash::FxHashMap;

use crate::{
    analysis::cfg::SsaCfg,
    graph::RootedGraph,
    ir::{InstrId, function::SsaFunction, variable::SsaVarId, varstore::VarMap},
    target::Target,
};

/// Each value of a function ranked by the point that defines it, and each
/// instruction by where it stands.
///
/// The blocks are taken in reverse postorder of the control flow from the
/// entry, two arms in the order the terminator names them ([`SsaCfg`]), and
/// then the blocks the entry does not reach in their own order. Within a block
/// its phis come first, then its instructions, each instruction before its
/// results and its results in order. A value the function is given at entry
/// ranks before all of them, by the first phi or instruction that reads it
/// and its place among that one's operands, for it is made where it is first
/// read; one nothing defines ranks after them all. A value nothing in the
/// program places, given and never read or neither defined nor read, ranks
/// by what it is a version of and which version it is
/// ([`SsaVariable::origin`](crate::ir::variable::SsaVariable::origin)), a
/// register or a local the function names whatever its values are numbered;
/// only two of those alike are told apart by their ids.
///
/// The reverse postorder and the positions within a block are the program's,
/// so two numberings of one function rank its values alike, and its
/// instructions, whose ids ([`InstrId`]) are the order they were made in.
#[derive(Debug, Clone, Default)]
pub struct DefinitionOrder {
    /// The rank of each value placed, by id.
    ranks: VarMap<usize>,
    /// The rank of each instruction that has an id, in the order the values
    /// are ranked in.
    sites: FxHashMap<InstrId, usize>,
}

impl DefinitionOrder {
    /// Ranks the values of `ssa`.
    #[must_use]
    pub fn of<T: Target>(ssa: &SsaFunction<T>) -> Self {
        let count = ssa.block_count();
        let mut blocks: Vec<usize> = if count == 0 {
            Vec::new()
        } else {
            Self::blocks(&SsaCfg::from_ssa(ssa))
        };
        let mut reached = vec![false; count];
        for block in &blocks {
            if let Some(flag) = reached.get_mut(*block) {
                *flag = true;
            }
        }
        blocks.extend((0..count).filter(|block| !reached.get(*block).copied().unwrap_or(true)));
        let blocks: Vec<_> = blocks
            .into_iter()
            .filter_map(|index| ssa.block(index))
            .collect();
        // What the function is given has no point of its own that defines
        // it, and is made where it is first read: ranked by the first phi or
        // instruction that reads it, and among one's operands by their order.
        let mut first_read: FxHashMap<SsaVarId, (usize, usize)> = FxHashMap::default();
        let mut point = 0usize;
        for block in &blocks {
            for phi in block.phi_nodes() {
                for (at, operand) in phi.operands().iter().enumerate() {
                    first_read.entry(operand.value()).or_insert((point, at));
                }
                point = point.saturating_add(1);
            }
            for instruction in block.instructions() {
                for (at, value) in instruction.uses().into_iter().enumerate() {
                    first_read.entry(value).or_insert((point, at));
                }
                point = point.saturating_add(1);
            }
        }
        let mut given: Vec<SsaVarId> = ssa
            .variables()
            .iter()
            .filter(|variable| variable.is_entry_definition())
            .map(|variable| variable.id())
            .collect();
        // What a value is a version of, which names it where nothing in the
        // program places it.
        let named = |value: SsaVarId| {
            ssa.variable(value)
                .map(|variable| (variable.origin(), variable.version()))
        };
        given.sort_unstable_by_key(|value| {
            (
                first_read
                    .get(value)
                    .copied()
                    .unwrap_or((usize::MAX, usize::MAX)),
                named(*value),
                *value,
            )
        });
        let mut ranks: VarMap<usize> = VarMap::new(ssa.var_id_bound());
        let mut sites: FxHashMap<InstrId, usize> = FxHashMap::default();
        let mut next = 0usize;
        let mut take = || {
            let rank = next;
            next = next.saturating_add(1);
            rank
        };
        let place = |ranks: &mut VarMap<usize>, value: SsaVarId, rank: usize| {
            if ranks.get(value).is_none() {
                ranks.insert(value, rank);
            }
        };
        for value in given {
            place(&mut ranks, value, take());
        }
        for block in blocks {
            for phi in block.phi_nodes() {
                place(&mut ranks, phi.result(), take());
            }
            for instruction in block.instructions() {
                let site = take();
                if let Some(id) = instruction.id() {
                    sites.entry(id).or_insert(site);
                }
                for value in instruction.defs() {
                    place(&mut ranks, value, take());
                }
            }
        }
        let mut undefined: Vec<SsaVarId> = ssa
            .variables()
            .iter()
            .map(|variable| variable.id())
            .filter(|value| ranks.get(*value).is_none())
            .collect();
        undefined.sort_unstable_by_key(|value| (named(*value), *value));
        for value in undefined {
            place(&mut ranks, value, take());
        }
        Self { ranks, sites }
    }

    /// The blocks `cfg`'s entry reaches, in reverse postorder of a walk that
    /// takes each block's successors last to first: a block before every
    /// block it reaches but by a back edge, and of two arms the one the
    /// terminator names first first. A walk that took them first to first
    /// would finish the first arm last and put the second before it, the
    /// `else` before the `then`.
    fn blocks<T: Target>(cfg: &SsaCfg<'_, T>) -> Vec<usize> {
        let count = cfg.block_count();
        let mut seen = vec![false; count];
        let mut finished = Vec::with_capacity(count);
        let entry = cfg.entry().index();
        if let Some(flag) = seen.get_mut(entry) {
            *flag = true;
        }
        // Each block on the walk with how many of its successors, counted
        // from the last, it has taken.
        let mut path: Vec<(usize, usize)> = vec![(entry, 0)];
        while let Some(&(block, taken)) = path.last() {
            let successors = cfg.block_successors(block);
            let next = successors
                .len()
                .checked_sub(taken.saturating_add(1))
                .and_then(|at| successors.get(at))
                .copied();
            match next {
                Some(successor) => {
                    if let Some(top) = path.last_mut() {
                        top.1 = taken.saturating_add(1);
                    }
                    if let Some(flag) = seen.get_mut(successor)
                        && !*flag
                    {
                        *flag = true;
                        path.push((successor, 0));
                    }
                }
                None => {
                    finished.push(block);
                    path.pop();
                }
            }
        }
        finished.reverse();
        finished
    }

    /// The rank of `value`: where it is defined, earlier first. A value the
    /// function does not hold ranks after every one it does, by its id.
    #[must_use]
    pub fn rank(&self, value: SsaVarId) -> (usize, usize) {
        match self.ranks.get(value) {
            Some(rank) => (0, *rank),
            None => (1, value.index()),
        }
    }

    /// The rank of the instruction `site`, in the order of [`Self::rank`]: a
    /// store between two definitions ranks between them. An instruction the
    /// function does not hold ranks after every one it does, by its id.
    #[must_use]
    pub fn site(&self, site: InstrId) -> (usize, usize) {
        match self.sites.get(&site) {
            Some(rank) => (0, *rank),
            None => (1, usize::try_from(site.get()).unwrap_or(usize::MAX)),
        }
    }

    /// Sorts `values`, given by index ([`SsaVarId::index`]), by
    /// [`Self::rank`].
    pub fn sort(&self, values: &mut [usize]) {
        values.sort_by_key(|value| self.rank(SsaVarId::from_index(*value)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            block::SsaBlock,
            instruction::SsaInstruction,
            ops::SsaOp,
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    /// A loop counted down from a given value: the entry gives `n`, block 0
    /// defines `one`, the loop header joins `i = phi(n, next)` and defines
    /// `next = i - one` and branches back while it is not zero, block 2
    /// returns. The values are created in the order `order` names their
    /// roles `n`, `one`, `i`, `next`; the function and the value of each
    /// role.
    fn countdown(order: [usize; 4]) -> (SsaFunction<MockTarget>, [SsaVarId; 4]) {
        let mut ssa = SsaFunction::<MockTarget>::new(1, 0);
        let mut values = [SsaVarId::from_index(0); 4];
        for role in order {
            let (origin, site) = match role {
                0 => (VariableOrigin::Argument(0), DefSite::entry()),
                1 => (VariableOrigin::Local(0), DefSite::instruction(0, 0)),
                2 => (VariableOrigin::Phi, DefSite::phi(1)),
                _ => (VariableOrigin::Local(1), DefSite::instruction(1, 0)),
            };
            if let Some(slot) = values.get_mut(role) {
                *slot = ssa.create_variable(origin, 0, site, MockType::I32);
            }
        }
        let [n, one, i, next] = values;
        let mut entry = SsaBlock::new(0);
        entry.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        entry.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        let mut header = SsaBlock::new(1);
        let mut phi = PhiNode::new(i, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(n, 0));
        phi.add_operand(PhiOperand::new(next, 1));
        header.add_phi(phi);
        header.add_instruction(SsaInstruction::synthetic(SsaOp::Sub {
            dest: next,
            left: i,
            right: one,
            flags: None,
        }));
        header.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition: next,
            true_target: 1,
            false_target: 2,
        }));
        let mut exit = SsaBlock::new(2);
        exit.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        for block in [entry, header, exit] {
            ssa.add_block(block);
        }
        ssa.recompute_uses();
        ssa.assign_instr_ids();
        (ssa, values)
    }

    /// **The order is the program's, whatever its values are numbered.**
    /// Created in four orders, the countdown's values rank alike: the value
    /// the entry gives, the constant block 0 defines, the loop's phi and the
    /// decrement after it. Sorted by their ids, the second numbering put the
    /// decrement first.
    #[test]
    fn the_order_is_the_programs_whatever_its_values_are_numbered() {
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 3, 0, 1], [1, 3, 0, 2]] {
            let (ssa, roles) = countdown(order);
            let definitions = DefinitionOrder::of(&ssa);
            let mut sorted: Vec<usize> = roles.iter().map(|value| value.index()).collect();
            definitions.sort(&mut sorted);
            let expected: Vec<usize> = roles.iter().map(|value| value.index()).collect();
            assert_eq!(sorted, expected, "{order:?}");
            // The decrement's instruction stands after the phi and before
            // the value it defines; the entry's jump after the constant.
            let site = |block: usize, at: usize| {
                ssa.block(block)
                    .and_then(|block| block.instructions().get(at))
                    .and_then(SsaInstruction::id)
                    .map(|id| definitions.site(id))
            };
            let [_, one, i, next] = roles.map(|value| definitions.rank(value));
            assert!(
                site(0, 1).is_some_and(|jump| one < jump && jump < i),
                "{order:?}"
            );
            assert!(
                site(1, 0).is_some_and(|sub| i < sub && sub < next),
                "{order:?}"
            );
        }
    }
    /// **What the function is given ranks where it is first read.** Two
    /// arguments, the function reading the second before the first: made in
    /// either order, the second ranks first. Ranked by their ids, the order
    /// they were made in decided.
    #[test]
    fn what_the_function_is_given_ranks_where_it_is_first_read() {
        for second_first in [false, true] {
            let mut ssa = SsaFunction::<MockTarget>::new(2, 0);
            let argument = |ssa: &mut SsaFunction<MockTarget>, index: u16| {
                ssa.create_variable(
                    VariableOrigin::Argument(index),
                    0,
                    DefSite::entry(),
                    MockType::I32,
                )
            };
            let (first, second) = if second_first {
                let second = argument(&mut ssa, 1);
                (argument(&mut ssa, 0), second)
            } else {
                let first = argument(&mut ssa, 0);
                (first, argument(&mut ssa, 1))
            };
            let difference = ssa.create_variable(
                VariableOrigin::Local(0),
                0,
                DefSite::instruction(0, 0),
                MockType::I32,
            );
            let mut block = SsaBlock::new(0);
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Sub {
                dest: difference,
                left: second,
                right: first,
                flags: None,
            }));
            block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(difference))));
            ssa.add_block(block);
            ssa.recompute_uses();
            let definitions = DefinitionOrder::of(&ssa);
            assert!(
                definitions.rank(second) < definitions.rank(first),
                "made second first: {second_first}"
            );
            assert!(definitions.rank(first) < definitions.rank(difference));
        }
    }

    /// **What nothing in the program places ranks by what it is.** Two
    /// arguments the function never reads and a local nothing defines or
    /// reads: made in either order, the first argument ranks before the
    /// second and both before the local, as their origins have it. Ranked by
    /// their ids, the order they were made in decided.
    #[test]
    fn what_nothing_places_ranks_by_what_it_is() {
        for backwards in [false, true] {
            let mut ssa = SsaFunction::<MockTarget>::new(2, 1);
            let mut make = |origin: VariableOrigin, site: DefSite| {
                ssa.create_variable(origin, 0, site, MockType::I32)
            };
            let mut made = [
                (VariableOrigin::Argument(0), DefSite::entry()),
                (VariableOrigin::Argument(1), DefSite::entry()),
                (VariableOrigin::Local(0), DefSite::instruction(0, 5)),
            ]
            .map(|(origin, site)| (origin, site, SsaVarId::from_index(0)));
            let order: [usize; 3] = if backwards { [2, 1, 0] } else { [0, 1, 2] };
            for at in order {
                if let Some((origin, site, value)) = made.get_mut(at) {
                    *value = make(*origin, *site);
                }
            }
            let mut block = SsaBlock::new(0);
            block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
            ssa.add_block(block);
            ssa.recompute_uses();
            let definitions = DefinitionOrder::of(&ssa);
            let [first, second, local] = made.map(|(_, _, value)| definitions.rank(value));
            assert!(
                first < second && second < local,
                "made backwards: {backwards}"
            );
        }
    }

    /// **Of two arms the one the branch names first ranks first.** A branch
    /// to `then` (block 1) or `else` (block 2), both joining at block 3: the
    /// value `then` defines ranks before the one `else` defines, and both
    /// before the join's phi. A reverse postorder that walked the successors
    /// first to first finished `then` last and ranked `else` before it.
    #[test]
    fn of_two_arms_the_one_the_branch_names_first_ranks_first() {
        let mut ssa = SsaFunction::<MockTarget>::new(1, 0);
        let condition = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let local = |ssa: &mut SsaFunction<MockTarget>, index: u16, block: usize| {
            ssa.create_variable(
                VariableOrigin::Local(index),
                0,
                DefSite::instruction(block, 0),
                MockType::I32,
            )
        };
        let otherwise = local(&mut ssa, 1, 2);
        let then = local(&mut ssa, 0, 1);
        let joined = ssa.create_variable(VariableOrigin::Phi, 0, DefSite::phi(3), MockType::I32);
        let mut entry = SsaBlock::new(0);
        entry.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition,
            true_target: 1,
            false_target: 2,
        }));
        let arm = |index: usize, dest: SsaVarId, value: i32| {
            let mut arm = SsaBlock::new(index);
            arm.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                dest,
                value: ConstValue::I32(value),
            }));
            arm.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 3 }));
            arm
        };
        let mut join = SsaBlock::new(3);
        let mut phi = PhiNode::new(joined, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(then, 1));
        phi.add_operand(PhiOperand::new(otherwise, 2));
        join.add_phi(phi);
        join.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(joined))));
        for block in [entry, arm(1, then, 1), arm(2, otherwise, 2), join] {
            ssa.add_block(block);
        }
        ssa.recompute_uses();
        let definitions = DefinitionOrder::of(&ssa);
        let [then, otherwise, joined] =
            [then, otherwise, joined].map(|value| definitions.rank(value));
        assert!(then < otherwise, "then before else");
        assert!(otherwise < joined, "both arms before the join");
    }
}

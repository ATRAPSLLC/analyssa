//! Value numbers: when two computations are one value.
//!
//! [`ValueKey`] is what an operation computes, apart from the value it
//! defines: two operations with one key over the same operands compute one
//! value. Global value numbering
//! ([`GlobalValueNumberingPass`](crate::passes::GlobalValueNumberingPass))
//! keys each pure computation and forwards a later one to the first where
//! that first is available.
//!
//! [`ConstantNumbers`] numbers what constant expressions compute, wherever
//! they sit: a constant, a pure computation over constant expressions, and a
//! join of one constant expression's copies. Two values with one number hold
//! one value at every point, whether or not either definition dominates the
//! other. A loop keeps the constant an address computation needs at each
//! test that reads it, and two such tests compare against one address.

use rustc_hash::FxHashMap;

use crate::{
    ir::{
        function::SsaFunction,
        ops::{BinaryOpKind, OperandRole, SsaOp, UnaryOpKind},
        value::ConstValue,
        variable::SsaVarId,
        varstore::VarMap,
    },
    target::Target,
};

/// A hashable key representing an operation's value for value numbering.
///
/// Captures the semantics of an expression - the operation kind and
/// operands, not the destination. Two operations with the same key compute
/// the same value and are candidates for elimination.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ValueKey<T: Target> {
    /// A binary operation.
    ///
    /// Fields: `(kind, unsigned_flag, left_operand, right_operand)`.
    /// The unsigned flag is included for operations where signedness affects
    /// semantics (`Div`, `Rem`, `Shr`, `Clt`, `Cgt`). For other operations
    /// it is normalized to `false`. Commutative operations are normalized
    /// so that `(Add, false, a, b)` and `(Add, false, b, a)` produce the
    /// same hash.
    Binary(BinaryOpKind, bool, SsaVarId, SsaVarId),
    /// A unary operation.
    ///
    /// Fields: `(kind, operand)`. Not normalized for commutativity (unary
    /// operations are non-commutative by definition).
    Unary(UnaryOpKind, SsaVarId),
    /// Load of a method argument.
    ///
    /// Two loads of the same argument produce the same value only while the
    /// slot is not written, so [`GlobalValueNumberingPass`](crate::passes::GlobalValueNumberingPass) drops this key for any argument the
    /// function may write . The field is the
    /// zero-based argument index.
    LoadArg(usize),
    /// Any other pure, single-result operation.
    ///
    /// The key is the operation itself with its definitions normalized to a
    /// fixed sentinel, compared structurally via the op's derived `Eq`/`Hash`.
    /// Two ops are equal iff they have the same opcode, the same immediate
    /// fields, and the same use operands - i.e. they compute the same value.
    /// Because equality is derived, every field participates automatically, so
    /// this arm covers all pure ops (vector compute, conversions, bit
    /// manipulation, `Select`, …) - current and future - with no per-op code.
    Generic(Box<SsaOp<T>>),
}

impl<T: Target> ValueKey<T> {
    /// Builds a normalized value key from an SSA operation.
    ///
    /// Dispatches to a curated fast path for the common shapes - binary ops
    /// (normalized for commutativity and signedness), unary ops, and
    /// `LoadArg` - then falls back to a [`ValueKey::Generic`] key for any remaining
    /// pure, single-result op, with its definition operands rewritten to a
    /// placeholder ([`SsaVarId::PLACEHOLDER`]) so the destination name does
    /// not distinguish two otherwise-identical computations. Ops that are not a pure function of
    /// their SSA operands are rejected here rather than by each reader: the
    /// may-throw arithmetic and carry-coupled rotates that `as_binary_op`/
    /// `as_unary_op` expose, plus the pure-but-not-operand-determined `Const`,
    /// `CallClobber`, and `Phi`. Multi-result ops are dropped
    /// by the single-def gate, since GVN cannot remap their secondary
    /// definitions.
    ///
    /// # Arguments
    ///
    /// * `op` - The operation to key.
    ///
    /// # Returns
    ///
    /// `Some((key, dest))` pairing the value key with the operation's single
    /// result, or `None` for operations that must not be value-numbered.
    #[must_use]
    pub fn from_op(op: &SsaOp<T>) -> Option<(Self, SsaVarId)> {
        if let Some(info) = op.as_binary_op() {
            // Skip overflow-checked operations: they may throw.
            if matches!(
                info.kind,
                BinaryOpKind::AddOvf | BinaryOpKind::SubOvf | BinaryOpKind::MulOvf
            ) {
                return None;
            }
            let normalized = info.normalized();
            let (kind, unsigned, left, right) = normalized.value_key();
            return Some((Self::Binary(kind, unsigned, left, right), normalized.dest));
        }

        if let Some(info) = op.as_unary_op() {
            // Skip Ckfinite (it may throw).
            if info.kind == UnaryOpKind::Ckfinite {
                return None;
            }
            return Some((Self::Unary(info.kind, info.operand), info.dest));
        }

        if let SsaOp::LoadArg { dest, arg_index } = op {
            return Some((Self::LoadArg(*arg_index as usize), *dest));
        }

        // Generic fallback: any op whose one result is a function of its
        // operands ([`SsaOp::computes_from_operands`]): pure, so it touches no
        // memory and cannot throw, single-result, since GVN cannot remap a
        // secondary definition, and none of `Const` (folded by constant
        // propagation; an operand that is one is keyed as its first copy, see
        // `run`), `CallClobber` (every clobber's operands are definitions,
        // which would all key alike) and `Phi` (the key omits its block).
        //
        // Note this gate is *not* what protects flag-producing ops: the binary
        // fast path above returns before reaching it, so a flag-setting `Add`
        // does get value-numbered. That is deliberate and sound - its `dest` is
        // the same function of the same operands whether or not it also writes
        // flags - but it makes a reader that removes the instruction responsible for
        // checking every definition before deleting an instruction.
        if !op.computes_from_operands() {
            return None;
        }
        let dest = op.defs().next()?;
        let mut normalized = op.clone();
        normalized.visit_operands_mut(|role, var| {
            if matches!(role, OperandRole::Def | OperandRole::FlagsDef) {
                *var = DEFINITION_SENTINEL;
            }
        });
        Some((Self::Generic(Box::new(normalized)), dest))
    }
}

/// Sentinel SSA id substituted for an operation's definition when building a
/// [`ValueKey::Generic`] key, so the destination name does not distinguish two
/// otherwise-identical computations.
///
/// Uses [`SsaVarId::PLACEHOLDER`] rather than a real index: `from_index(0)` is a
/// live variable id, so a key built from it is indistinguishable from one whose
/// destination genuinely is `v0`.
const DEFINITION_SENTINEL: SsaVarId = SsaVarId::PLACEHOLDER;

/// What a number stands for ([`ConstantNumbers`]): a constant, by its value,
/// or a computation over values already numbered, keyed over the first value
/// given each operand's number.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Numbered<T: Target> {
    /// A constant.
    Constant(ConstValue<T>),
    /// A pure computation over constant expressions.
    Computed(ValueKey<T>),
}

/// Where the numbering of one value stands ([`ConstantNumbers::number`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numbering {
    /// Its operands are being numbered.
    Open,
    /// Numbered, or found to be no constant expression.
    Closed(Option<u32>),
}

/// The values constant expressions compute in one function, numbered so that
/// two computing one value share a number ([`Self::same`]).
///
/// A constant is numbered by its value ([`ConstValue`]'s equality: one arm,
/// the same bits). A pure computation of one result from its operands alone
/// ([`ValueKey`]) whose operands are all numbered is numbered by its key over
/// the first value given each operand's number, so `add(sym, 129)` stated in
/// two loops is one number. A join whose ways in all bring one number, apart
/// from a way that brings the join back to itself, holds that number; a join
/// on a cycle of joins is not numbered. Nothing else is numbered: an input, a
/// load, a call's result, and a computation with no operand, which may read
/// more than its operands (an argument's slot).
///
/// Values are numbered as they are asked ([`Self::number`]), each once, and
/// what asking one numbers is kept for the next; [`Self::of`] numbers every
/// value of a function. The numbers hold while the function's values keep
/// their definitions: an edit that moves an instruction keeps them, one that
/// redefines a value does not.
#[derive(Debug, Clone)]
pub struct ConstantNumbers<T: Target> {
    /// Where each value asked so far, and each it reads, stands.
    state: VarMap<Numbering>,
    /// Each number, by what it stands for.
    keys: FxHashMap<Numbered<T>, u32>,
    /// The first value given each number, by the number: the operand a
    /// computation is keyed over.
    first: Vec<SsaVarId>,
}

impl<T: Target> Default for ConstantNumbers<T> {
    fn default() -> Self {
        Self {
            state: VarMap::default(),
            keys: FxHashMap::default(),
            first: Vec::new(),
        }
    }
}

impl<T: Target> ConstantNumbers<T> {
    /// Numbers every constant expression of `ssa`.
    #[must_use]
    pub fn of(ssa: &SsaFunction<T>) -> Self {
        let bound = ssa.var_id_bound();
        let mut numbers = Self {
            state: VarMap::new(bound),
            ..Self::default()
        };
        for index in 0..bound {
            numbers.number(ssa, SsaVarId::from_index(index));
        }
        numbers
    }

    /// The number of the constant expression computing `value` in `ssa`,
    /// where one does, numbering what it reads first.
    pub fn number(&mut self, ssa: &SsaFunction<T>, value: SsaVarId) -> Option<u32> {
        // Operands first, from an explicit stack: a chain of computations is
        // as deep as the function makes it.
        let mut stack = vec![(value, false)];
        while let Some((next, operands_done)) = stack.pop() {
            if operands_done {
                let number = self.close(ssa, next);
                self.state.insert(next, Numbering::Closed(number));
                continue;
            }
            if self.state.get(next).is_some() {
                continue;
            }
            let (join, reads) = Self::reads(ssa, next);
            if reads.is_empty() {
                let number = match ssa.get_definition(next) {
                    Some(SsaOp::Const {
                        value: constant, ..
                    }) => self.numbered(Numbered::Constant(constant.clone()), next),
                    _ => None,
                };
                self.state.insert(next, Numbering::Closed(number));
                continue;
            }
            // A computation reading a value already found to be no constant
            // expression is none either; a join may still be one through a
            // way that brings it back to itself.
            if !join
                && reads
                    .iter()
                    .any(|read| self.state.get(*read) == Some(&Numbering::Closed(None)))
            {
                self.state.insert(next, Numbering::Closed(None));
                continue;
            }
            self.state.insert(next, Numbering::Open);
            stack.push((next, true));
            stack.extend(
                reads
                    .into_iter()
                    .filter(|read| self.state.get(*read).is_none())
                    .map(|read| (read, false)),
            );
        }
        self.get(value)
    }

    /// Whether `value` is a join, and the values its number depends on: a
    /// join's ways in, or the operands of a computation that may be a
    /// constant expression. None for a constant, and none for anything that is
    /// no constant expression.
    fn reads(ssa: &SsaFunction<T>, value: SsaVarId) -> (bool, Vec<SsaVarId>) {
        if let Some((_, phi)) = ssa.find_phi_defining(value) {
            let ways = phi
                .operands()
                .iter()
                .map(|operand| operand.value())
                .collect();
            return (true, ways);
        }
        let operands = match ssa.get_definition(value) {
            Some(op) if op.computes_from_operands() => op.uses().into_iter().collect(),
            _ => Vec::new(),
        };
        (false, operands)
    }

    /// The number of `value`, whose operands are numbered where they can be.
    fn close(&mut self, ssa: &SsaFunction<T>, value: SsaVarId) -> Option<u32> {
        if let Some((_, phi)) = ssa.find_phi_defining(value) {
            // A way bringing the join back to itself holds what the others
            // bring. A way through another join still being numbered is
            // taken for no constant: what that join holds is not known yet.
            let mut held = None;
            for operand in phi.operands() {
                let way = operand.value();
                if way == value {
                    continue;
                }
                let number = self.get(way)?;
                if *held.get_or_insert(number) != number {
                    return None;
                }
            }
            return held;
        }
        let op = ssa.get_definition(value)?;
        // Most computations read a value that is no constant expression:
        // they are found none before anything is copied.
        let mut constant = true;
        op.for_each_use(|operand| constant &= self.get(operand).is_some());
        if !constant {
            return None;
        }
        let mut keyed = op.clone();
        let mut every = true;
        keyed.visit_operands_mut(|role, operand| {
            if role == OperandRole::Use {
                match self
                    .get(*operand)
                    .and_then(|number| usize::try_from(number).ok())
                    .and_then(|number| self.first.get(number))
                {
                    Some(first) => *operand = *first,
                    None => every = false,
                }
            }
        });
        if !every {
            return None;
        }
        let (key, dest) = ValueKey::from_op(&keyed)?;
        if dest != value {
            return None;
        }
        self.numbered(Numbered::Computed(key), value)
    }

    /// The number of `numbered`, `value` being the first given it where it
    /// is new.
    fn numbered(&mut self, numbered: Numbered<T>, value: SsaVarId) -> Option<u32> {
        if let Some(number) = self.keys.get(&numbered) {
            return Some(*number);
        }
        let number = u32::try_from(self.first.len()).ok()?;
        self.first.push(value);
        self.keys.insert(numbered, number);
        Some(number)
    }

    /// The number of the constant expression `value` computes, where one does
    /// and it has been numbered ([`Self::number`]).
    #[must_use]
    pub fn get(&self, value: SsaVarId) -> Option<u32> {
        match self.state.get(value) {
            Some(Numbering::Closed(number)) => *number,
            Some(Numbering::Open) | None => None,
        }
    }

    /// Whether `a` and `b` are constant expressions computing one value, as
    /// far as they have been numbered ([`Self::number`]).
    #[must_use]
    pub fn same(&self, a: SsaVarId, b: SsaVarId) -> bool {
        matches!((self.get(a), self.get(b)), (Some(x), Some(y)) if x == y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            block::SsaBlock,
            instruction::SsaInstruction,
            phi::{PhiNode, PhiOperand},
            variable::{DefSite, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    /// A value of `ssa` defined at `site`.
    fn value(ssa: &mut SsaFunction<MockTarget>, site: DefSite) -> SsaVarId {
        ssa.create_variable(VariableOrigin::Phi, 0, site, MockType::I32)
    }

    /// `dest = value` as an instruction.
    fn constant(dest: SsaVarId, value: ConstValue<MockTarget>) -> SsaInstruction<MockTarget> {
        SsaInstruction::synthetic(SsaOp::Const { dest, value })
    }

    /// `dest = left + right` as an instruction.
    fn sum(dest: SsaVarId, left: SsaVarId, right: SsaVarId) -> SsaInstruction<MockTarget> {
        SsaInstruction::synthetic(SsaOp::Add {
            dest,
            left,
            right,
            flags: None,
        })
    }

    /// **A sum of one symbol and one offset stated twice is one value.** Two
    /// blocks each state `sym + 129` with constants of their own, a third
    /// states `129 + sym`: one number. A sum over another symbol, and one
    /// over the argument, are not that number, and the argument and the sum
    /// over it are no constant expression at all.
    #[test]
    fn one_sum_stated_twice_is_one_number() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 0);
        let mut sums = Vec::new();
        for (block, symbol, swapped) in [(0, 7, false), (1, 7, false), (2, 7, true), (3, 8, false)]
        {
            let base = value(&mut ssa, DefSite::instruction(block, 0));
            let offset = value(&mut ssa, DefSite::instruction(block, 1));
            let dest = value(&mut ssa, DefSite::instruction(block, 2));
            let mut statement = SsaBlock::new(block);
            statement.add_instruction(constant(base, ConstValue::Symbol(symbol)));
            statement.add_instruction(constant(offset, ConstValue::I32(129)));
            statement.add_instruction(if swapped {
                sum(dest, offset, base)
            } else {
                sum(dest, base, offset)
            });
            statement.add_instruction(SsaInstruction::synthetic(SsaOp::Jump {
                target: block.saturating_add(1),
            }));
            ssa.add_block(statement);
            sums.push(dest);
        }
        let argument = value(&mut ssa, DefSite::instruction(4, 0));
        let offset = value(&mut ssa, DefSite::instruction(4, 1));
        let over_argument = value(&mut ssa, DefSite::instruction(4, 2));
        let mut last = SsaBlock::new(4);
        last.add_instruction(SsaInstruction::synthetic(SsaOp::LoadArg {
            dest: argument,
            arg_index: 0,
        }));
        last.add_instruction(constant(offset, ConstValue::I32(129)));
        last.add_instruction(sum(over_argument, argument, offset));
        last.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(last);
        ssa.recompute_uses();

        let numbers = ConstantNumbers::of(&ssa);
        let [first, again, swapped, other] = sums[..] else {
            panic!("four sums: {sums:?}");
        };
        assert!(numbers.same(first, again), "{numbers:?}");
        assert!(numbers.same(first, swapped), "{numbers:?}");
        assert!(!numbers.same(first, other), "{numbers:?}");
        assert!(numbers.get(other).is_some());
        assert_eq!(numbers.get(argument), None);
        assert_eq!(numbers.get(over_argument), None);
    }

    /// A function whose block 3 joins `first`, set in block 1, with
    /// `second`, set in block 2, as `joined`, and joins `first` with itself
    /// round block 3's own loop as `looped`.
    fn joins(first: i32, second: i32) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId, SsaVarId) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let set_first = value(&mut ssa, DefSite::instruction(1, 0));
        let set_second = value(&mut ssa, DefSite::instruction(2, 0));
        let joined = value(&mut ssa, DefSite::phi(3));
        let looped = value(&mut ssa, DefSite::phi(3));
        let mut entry = SsaBlock::new(0);
        entry.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(entry);
        for (index, dest, number) in [(1, set_first, first), (2, set_second, second)] {
            let mut block = SsaBlock::new(index);
            block.add_instruction(constant(dest, ConstValue::I32(number)));
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 3 }));
            ssa.add_block(block);
        }
        let mut join = SsaBlock::new(3);
        let mut both = PhiNode::new(joined, VariableOrigin::Phi);
        both.add_operand(PhiOperand::new(set_first, 1));
        both.add_operand(PhiOperand::new(set_second, 2));
        join.add_phi(both);
        let mut round = PhiNode::new(looped, VariableOrigin::Phi);
        round.add_operand(PhiOperand::new(set_first, 1));
        round.add_operand(PhiOperand::new(looped, 3));
        join.add_phi(round);
        join.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(join);
        ssa.recompute_uses();
        (ssa, set_first, joined, looped)
    }

    /// **A join of one constant's copies holds that constant.** Two ways
    /// bring their own `5`: the join is `5`, and so is a join of `5` and
    /// itself round a loop. Two ways bringing `5` and `6` hold neither.
    #[test]
    fn a_join_of_one_constants_copies_holds_it() {
        let (ssa, first, joined, looped) = joins(5, 5);
        let numbers = ConstantNumbers::of(&ssa);
        assert!(numbers.same(first, joined), "{numbers:?}");
        assert!(numbers.same(first, looped), "{numbers:?}");

        let (ssa, first, joined, looped) = joins(5, 6);
        let numbers = ConstantNumbers::of(&ssa);
        assert_eq!(numbers.get(joined), None, "{numbers:?}");
        assert!(numbers.same(first, looped), "{numbers:?}");
    }

    /// **A join on a cycle of joins holds no number.** `outer` joins `6`
    /// with `inner`, and `inner` joins `outer` with `5`: `inner` may hold
    /// the `6` `outer` brings, so it is not `5`, whichever of the two is
    /// asked first.
    #[test]
    fn a_join_on_a_cycle_of_joins_holds_no_number() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 0);
        let six = value(&mut ssa, DefSite::instruction(0, 0));
        let five = value(&mut ssa, DefSite::instruction(0, 1));
        let outer = value(&mut ssa, DefSite::phi(1));
        let inner = value(&mut ssa, DefSite::phi(2));
        let mut entry = SsaBlock::new(0);
        entry.add_instruction(constant(six, ConstValue::I32(6)));
        entry.add_instruction(constant(five, ConstValue::I32(5)));
        entry.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(entry);
        let mut header = SsaBlock::new(1);
        let mut outer_phi = PhiNode::new(outer, VariableOrigin::Phi);
        outer_phi.add_operand(PhiOperand::new(six, 0));
        outer_phi.add_operand(PhiOperand::new(inner, 2));
        header.add_phi(outer_phi);
        header.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 2 }));
        ssa.add_block(header);
        let mut latch = SsaBlock::new(2);
        let mut inner_phi = PhiNode::new(inner, VariableOrigin::Phi);
        inner_phi.add_operand(PhiOperand::new(outer, 1));
        inner_phi.add_operand(PhiOperand::new(five, 2));
        latch.add_phi(inner_phi);
        latch.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(latch);
        ssa.recompute_uses();

        for asked in [[outer, inner], [inner, outer]] {
            let mut numbers = ConstantNumbers::default();
            for value in asked {
                numbers.number(&ssa, value);
            }
            assert_eq!(numbers.get(inner), None, "{numbers:?}");
            assert_eq!(numbers.get(outer), None, "{numbers:?}");
        }
    }
}

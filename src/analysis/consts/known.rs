//! Bits known of a value whose operands are known only in part.

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    iter,
};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    analysis::{
        budget::{Allowance, Budget},
        consts::Machine,
        reshape,
    },
    ir::{
        float::FloatRounding,
        function::SsaFunction,
        integer::BitWidth,
        lanes::VectorConst,
        ops::{SsaOp, VectorElement, VectorShuffleSelector, VectorTernaryKind},
        value::ConstValue,
        variable::SsaVarId,
    },
    target::Target,
};

/// The bits of values that are known though the values are not constants,
/// by the rules [`Machine::fold_known_bits`] states, each value's bits
/// answered once.
///
/// The definitions are followed back to the constants the bits come from on
/// a stack of their own: a lane through a lowered register merge is a
/// handful of reshapes, a permute and a mask deep. Each question is answered
/// once, and one fold answers at most [`Budget::KnownBitsQuestions`] of
/// them: a pass asks a fold of every operation it looks at, and past them
/// the rest are unknown, which the fold's [`Allowance`] records.
pub struct KnownBitsFold<'a, T: Target> {
    /// The machine the operations compute as.
    machine: Machine,
    /// The function, for the definitions.
    ssa: &'a SsaFunction<T>,
    /// Known constant values.
    constants: &'a BTreeMap<SsaVarId, ConstValue<T>>,
    /// Each value's bits answered so far, by value, first bit and width.
    memo: RefCell<KnownAnswers>,
    /// The questions the fold may answer, and what it was refused.
    allowance: &'a Allowance,
    /// The questions answered so far.
    asked: Cell<usize>,
    /// Whether the fold has answered every question it may.
    spent: Cell<bool>,
}

/// A question [`KnownBitsFold`] answers: the bits of a value, from a first bit,
/// so many wide.
pub type BitsAsked = (SsaVarId, u32, u32);

/// The bits [`KnownBitsFold`] has answered, by the question.
pub type KnownAnswers = FxHashMap<BitsAsked, Option<u128>>;

impl<'a, T: Target> KnownBitsFold<'a, T> {
    /// The known bits of `ssa`'s values as `machine` computes them,
    /// `constants` known, within `allowance`.
    pub fn new(
        machine: Machine,
        ssa: &'a SsaFunction<T>,
        constants: &'a BTreeMap<SsaVarId, ConstValue<T>>,
        allowance: &'a Allowance,
    ) -> Self {
        Self {
            machine,
            ssa,
            constants,
            memo: RefCell::default(),
            allowance,
            asked: Cell::new(0),
            spent: Cell::new(false),
        }
    }

    /// Takes one more question of the fold's [`Budget::KnownBitsQuestions`],
    /// returning whether one is left.
    fn ask(&self) -> bool {
        if self.spent.get() {
            return false;
        }
        let asked = self.asked.get().saturating_add(1);
        self.asked.set(asked);
        if !self.allowance.admits(Budget::KnownBitsQuestions, asked) {
            self.spent.set(true);
            return false;
        }
        true
    }

    /// The `width` bits of `var` from bit `start`, when they are known: each
    /// question the definitions ask answered once, on a stack of the
    /// answer's own, a question asked of itself, which no well-formed
    /// function holds, answered as knowing nothing.
    fn bits(&self, var: SsaVarId, start: u32, width: u32) -> Option<u128> {
        let asked = (var, start, width);
        if let Some(known) = self.known(asked, &RefCell::default()) {
            return known;
        }
        let mut open: Vec<BitsAsked> = vec![asked];
        let mut waiting: FxHashSet<BitsAsked> = FxHashSet::default();
        while let Some(&next) = open.last() {
            if self.memo.borrow().contains_key(&next) {
                open.pop();
                continue;
            }
            // Only charge the budget once per unique question, not a second
            // time when revisiting `next` after its sub-questions settle.
            if !waiting.contains(&next) && !self.ask() {
                self.memo.borrow_mut().insert(next, None);
                break;
            }
            let missing = RefCell::new(Vec::new());
            let answer = self.ssa.get_definition(next.0).and_then(|op| {
                self.evaluated(op, next.1, next.2, &|var, start, width| {
                    self.known((var, start, width), &missing).flatten()
                })
            });
            let missing = missing.into_inner();
            if missing.is_empty() || missing.iter().any(|asked| waiting.contains(asked)) {
                let answer = if missing.is_empty() { answer } else { None };
                self.memo.borrow_mut().insert(next, answer);
                waiting.remove(&next);
                open.pop();
            } else {
                waiting.insert(next);
                open.extend(missing);
            }
        }
        self.memo.borrow().get(&asked).copied().flatten()
    }

    /// The answer to `asked` where it is known without reading a definition:
    /// a constant's bits, or one answered before. `None` otherwise, the
    /// question added to `missing`.
    fn known(&self, asked: BitsAsked, missing: &RefCell<Vec<BitsAsked>>) -> Option<Option<u128>> {
        let (var, start, width) = asked;
        if let Some(constant) = self.constants.get(&var) {
            return Some(
                constant
                    .as_lanes(self.machine.ptr_size)
                    .map(|lanes| lanes.bits_at(start, width)),
            );
        }
        if let Some(known) = self.memo.borrow().get(&asked) {
            return Some(*known);
        }
        missing.borrow_mut().push(asked);
        None
    }

    /// The `width` bits from bit `start` of the result `op` computes from
    /// known bits, each question it asks of its operands answered on a stack
    /// of its own ([`Self::bits`]).
    pub fn defined(&self, op: &SsaOp<T>, start: u32, width: u32) -> Option<u128> {
        loop {
            let missing = RefCell::new(Vec::new());
            let answer = self.evaluated(op, start, width, &|var, start, width| {
                self.known((var, start, width), &missing).flatten()
            });
            let missing = missing.into_inner();
            if missing.is_empty() {
                return answer;
            }
            if self.spent.get() {
                return None;
            }
            for (var, start, width) in missing {
                self.bits(var, start, width);
            }
        }
    }

    /// The `width` bits from bit `start` of the result `op` computes, the
    /// bits of its operands as `known` says them.
    fn evaluated(
        &self,
        op: &SsaOp<T>,
        start: u32,
        width: u32,
        known: &dyn Fn(SsaVarId, u32, u32) -> Option<u128>,
    ) -> Option<u128> {
        let ssa = self.ssa;
        let mask = BitWidth::new(width).checked_mask_u128()?;
        // The lane holding the bits, of lanes `lane_bits` wide, and their
        // first bit in it.
        let lane_of = |lane_bits: u32| -> Option<(u32, u32)> {
            let (lane, offset) = (start.checked_div(lane_bits)?, start.checked_rem(lane_bits)?);
            (offset.checked_add(width)? <= lane_bits).then_some((lane, offset))
        };
        // The width a lane-wise operation computes in: its element's, or its
        // operand's lanes' where the element states none.
        let lanes = |element: &VectorElement, operand: SsaVarId| -> Option<u32> {
            match element.bits {
                0 => {
                    T::vector_shape(ssa.variable(operand)?.var_type()).map(|shape| shape.lane_bits)
                }
                bits => Some(bits),
            }
        };
        let one = |bits: u128, lane_bits: u32| VectorConst::from_lanes(lane_bits, [bits]);
        // The mode an operation rounding by the environment rounds by: its
        // mode operand's where every bit of it is known.
        let rounding = match op.environment() {
            Some(mode) => match ssa
                .bit_width(mode)
                .and_then(|bits| known(mode, 0, bits.min(64)))
            {
                Some(mode) => FloatRounding::of_environment(u64::try_from(mode).ok()?)?.into(),
                None => T::environment_rounding(),
            },
            None => T::environment_rounding(),
        };
        let rules = self.machine.float;
        // A lane-wise operation's bits: its first operand's above lane zero of
        // a scalar operation, a bitwise one's of its operands' same bits, and
        // otherwise those of the lane computed of its operands' lane.
        let lane_wise = |element: &VectorElement,
                         bitwise: bool,
                         first: SsaVarId,
                         compute: &dyn Fn(&[VectorConst], VectorElement) -> Option<VectorConst>,
                         operands: &[SsaVarId]|
         -> Option<u128> {
            let lane_bits = lanes(element, first)?;
            if element.scalar && start >= lane_bits {
                return known(first, start, width);
            }
            let (lane_start, lane_bits, offset) =
                if bitwise && (!element.scalar || start.checked_add(width)? <= lane_bits) {
                    (start, width, 0)
                } else {
                    let (lane, offset) = lane_of(lane_bits)?;
                    (lane.checked_mul(lane_bits)?, lane_bits, offset)
                };
            let operands = operands
                .iter()
                .map(|operand| one(known(*operand, lane_start, lane_bits)?, lane_bits))
                .collect::<Option<Vec<_>>>()?;
            let element = VectorElement {
                scalar: false,
                bits: lane_bits,
                ..*element
            };
            Some(compute(&operands, element)?.lane(0).checked_shr(offset)? & mask)
        };
        match op {
            SsaOp::Const { value, .. } => {
                Some(value.as_lanes(self.machine.ptr_size)?.bits_at(start, width))
            }
            SsaOp::VectorBinary {
                left,
                right,
                kind,
                element,
                ..
            } => lane_wise(
                element,
                kind.is_bitwise(),
                *left,
                &|operands, element| match operands {
                    [left, right] => left.binary(right, *kind, element, rounding, rules),
                    _ => None,
                },
                &[*left, *right],
            ),
            SsaOp::VectorUnary {
                value,
                kind,
                element,
                ..
            } => lane_wise(
                element,
                kind.is_bitwise(),
                *value,
                &|operands, element| match operands {
                    [value] => value.unary(*kind, element, rounding, rules),
                    _ => None,
                },
                &[*value],
            ),
            // The lane of the second operand where the mask lane's top bit
            // is set, else of the first.
            SsaOp::VectorTernary {
                first,
                second,
                third,
                kind: VectorTernaryKind::Select,
                element,
                ..
            } if !element.scalar => {
                let lane_bits = lanes(element, *first)?;
                let (lane, _) = lane_of(lane_bits)?;
                let top = lane
                    .checked_mul(lane_bits)?
                    .checked_add(lane_bits.checked_sub(1)?)?;
                let chosen = if known(*third, top, 1)? == 1 {
                    *second
                } else {
                    *first
                };
                known(chosen, start, width)
            }
            SsaOp::VectorTernary {
                first,
                second,
                third,
                kind,
                element,
                ..
            } => lane_wise(
                element,
                false,
                *first,
                &|operands, element| match operands {
                    [first, second, third] => {
                        first.ternary(second, third, *kind, element, rounding, rules)
                    }
                    _ => None,
                },
                &[*first, *second, *third],
            ),
            // The inputs laid end to end at the left's lane width, each result
            // lane the one its index lane selects.
            SsaOp::VectorShuffle {
                left,
                right,
                selector: VectorShuffleSelector::Index(index),
                ..
            } => {
                let tables: Vec<SsaVarId> = iter::once(*left).chain(*right).collect();
                let lane_bits = T::vector_shape(ssa.variable(*left)?.var_type())?.lane_bits;
                let index_bits = T::vector_shape(ssa.variable(*index)?.var_type())?.lane_bits;
                let (lane, offset) = lane_of(lane_bits)?;
                let mut select =
                    u32::try_from(known(*index, lane.checked_mul(index_bits)?, index_bits)?)
                        .ok()?;
                for table in tables {
                    let count = ssa.bit_width(table)?.checked_div(lane_bits)?;
                    if select < count {
                        return known(
                            table,
                            select.checked_mul(lane_bits)?.checked_add(offset)?,
                            width,
                        );
                    }
                    select = select.checked_sub(count)?;
                }
                None
            }
            _ => reshape::known_slice(ssa, op, start, width, known, self.allowance),
        }
    }
}

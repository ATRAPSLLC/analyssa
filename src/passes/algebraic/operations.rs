//! Rules for an operation that states what it reads: a flag, a rounding mode, a
//! shuffle index, a count, a lane control. Each rewrites the operation to read
//! what is known of the input in its place.

use std::collections::BTreeMap;

use crate::{
    analysis::{
        algebraic::executing_nothing,
        bits::Reader,
        budget::Allowance,
        consts::{Machine, OperandLayout},
        convert::{exact_widening_source, narrow_extended_comparison, peel_equality},
    },
    ir::{
        float::FloatRounding,
        function::SsaFunction,
        ops::{SsaOp, VectorShuffleSelector, kinds::CmpKind},
        value::ConstValue,
        variable::SsaVarId,
    },
    passes::algebraic::{Simplification, SimplificationCandidate, site::Site},
    target::{Target, VectorShuffleMask},
};

/// The double-width arithmetic, the exact float functions of several
/// results and the computations of several define each over constant
/// operands: one `Const` each, where every result folds, since the
/// replacement defines no other.
pub fn results<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa,
        op,
        constants,
        machine,
        ..
    } = *site;
    if let Some(results) = machine.evaluate_results_with_operand_layouts(
        op,
        |var| constants.get(&var).cloned(),
        |var| OperandLayout::of(ssa, var),
    ) && results.len() == op.defs().count()
        && let Some(&(dest, _)) = results.first()
    {
        return Some(
            site.candidate(
                dest,
                Simplification::Results(
                    results
                        .into_iter()
                        .map(|(dest, value)| SsaOp::Const { dest, value })
                        .collect(),
                ),
                "const fold of every result",
            ),
        );
    }
    None
}

/// A computation over lanes that executes no element changes nothing and
/// touches nothing: each result is what it leaves.
pub fn idle_lanes<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa, op, constants, ..
    } = *site;
    if let Some(results) = executing_nothing(op, constants, |var| {
        ssa.variable(var)
            .map(|variable| variable.var_type().clone())
    }) && let Some(dest) = op.defs().next().or_else(|| op.first_use())
    {
        return Some(site.candidate(
            dest,
            Simplification::Results(results),
            "lane computation executing no element",
        ));
    }
    None
}

/// A block operation whose direction flag is known clear walks upward, as
/// one that reads no flag does: the flag, and its reader, go.
pub fn clear_direction<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site { op, constants, .. } = *site;
    if let Some(flag) = op.direction_flag()
        && constants.get(&flag).and_then(ConstValue::as_bool) == Some(false)
    {
        let mut upward = op.clone();
        if let Some(backward) = upward.direction_flag_mut() {
            *backward = None;
        }
        return Some(site.candidate(
            flag,
            Simplification::Rewrite(Box::new(upward)),
            "block operation with a clear direction flag walks upward",
        ));
    }
    None
}

/// An operation rounding by the environment's mode, the mode known, rounds
/// by that mode as one stating it does: the mode operand, and its reader,
/// go. So does the operation a raise is of.
pub fn known_mode<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site { op, constants, .. } = *site;
    let mut computed = op;
    while let SsaOp::FloatRaise { op: inner, .. } = computed {
        computed = inner;
    }
    if let Some(mode) = computed.environment()
        && let Some(rounding) = constants
            .get(&mode)
            .and_then(ConstValue::as_u64)
            .and_then(FloatRounding::of_environment)
    {
        let mut rounded = op.clone();
        let mut target = &mut rounded;
        while let SsaOp::FloatRaise { op: inner, .. } = target {
            target = inner.as_mut();
        }
        *target = target.clone().rounded_by(rounding);
        return Some(site.candidate(
            mode,
            Simplification::Rewrite(Box::new(rounded)),
            "an operation rounding by a known mode states it",
        ));
    }
    None
}

/// A shuffle by a known index vector selects what a fixed mask does: the
/// index, and its reader, go (`pshufb` by a constant control).
pub fn known_shuffle<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa, op, constants, ..
    } = *site;
    if let SsaOp::VectorShuffle {
        dest,
        left,
        right,
        selector: VectorShuffleSelector::Index(index),
    } = op
        && let Some(ConstValue::Vector(indices)) = constants.get(index)
        && let Some(index_shape) = ssa.vector_shape(*index)
        && let Some(left_shape) = ssa.vector_shape(*left)
        && let Some(right_lanes) = match right {
            Some(right) => ssa.vector_shape(*right).map(|right| Some(right.lane_count)),
            None => Some(None),
        }
        && let Some(indices) = indices.relaned(index_shape.lane_bits)
        && let Some(mask) =
            VectorShuffleMask::of_indices(indices.lane_values(), left_shape.lane_count, right_lanes)
    {
        return Some(site.candidate(
            *index,
            Simplification::Rewrite(Box::new(SsaOp::VectorShuffle {
                dest: *dest,
                left: *left,
                right: *right,
                selector: VectorShuffleSelector::Mask(mask),
            })),
            "a shuffle by a known index selects by mask",
        ));
    }
    None
}

/// Two stores of a double-width value's halves to one cell's two words are
/// the store of the value, where the byte order says which word is which.
pub fn store_pair<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        op,
        block_idx,
        instr_idx,
        ..
    } = *site;
    if let SsaOp::StoreIndirect { value, .. } = op
        && let Some(pair) = site.doubleword().store_pair(block_idx, instr_idx)
    {
        return Some(site.candidate(
            *value,
            Simplification::StorePair(pair),
            "a double-width value stored as its halves",
        ));
    }
    None
}

/// A comparison of values extended from one narrower width is the
/// comparison of the values extended. See [`narrow_extended_comparison`]:
/// a machine without narrow comparisons compares its narrow values' whole
/// registers, and a reader would see the extensions where the values are.
/// A branch defines nothing, and its first operand stands for what it
/// rewrites.
pub fn narrowed_comparison<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa, op, machine, ..
    } = *site;
    let ptr_size = machine.ptr_size;
    if let Some(narrowed) = narrow_extended_comparison(ssa, op, ptr_size)
        && let Some(dest) = op.defs().next().or_else(|| op.first_use())
    {
        return Some(site.candidate(
            dest,
            if narrowed.inserted.is_empty() {
                Simplification::Rewrite(Box::new(narrowed.op))
            } else {
                Simplification::Narrowed(Box::new(narrowed.op), narrowed.inserted, narrowed.ty)
            },
            "comparison of extended values compares them at the narrow width",
        ));
    }
    None
}

/// An equality with a constant is the equality of what the other operand
/// was computed from by steps the constant can take back, as far as nothing
/// else reads them. See [`peel_equality`]: `(b ^ 1) + 2 == 2` is `b == 1`,
/// the test a flattened dispatcher makes of the state its branch chose. A branch defines nothing,
/// and its first operand stands for what it rewrites.
pub fn peeled_equality<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa,
        op,
        constants,
        uses,
        machine,
        ..
    } = *site;
    if let Some(peeled) = peel_equality(ssa, op, constants, machine.ptr_size, |value| {
        uses.get(&value) == Some(&1)
    }) && let Some(dest) = op.defs().next().or_else(|| op.first_use())
    {
        return Some(site.candidate(
            dest,
            Simplification::Narrowed(Box::new(peeled.op), peeled.inserted, peeled.ty),
            "an equality with a constant reads what the steps it takes back started from",
        ));
    }
    None
}

/// A comparison of two floats each exactly widened from one format compares
/// the two values it widened ([`exact_widening_source`]): `fld qword; fcomp
/// qword` compares the two `double`s.
///
/// Widening is exact, so every ordered relation and the unordered one come
/// out alike. The status the comparison raises can differ only for a
/// signalling NaN, which a quiet comparison of the source sees raw and raises
/// invalid for where the widened, quiet one did not; but the widening raised
/// invalid for it first, and the flag is sticky, so the status either leaves
/// is the same. Operands widened from two different formats are left as
/// they are.
pub fn widened_comparison<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site { ssa, op, .. } = *site;
    let (left, right) = match op {
        SsaOp::FloatCompareFlags { left, right, .. }
        | SsaOp::Ceq { left, right, .. }
        | SsaOp::Clt { left, right, .. }
        | SsaOp::Cgt { left, right, .. }
        | SsaOp::BranchCmp { left, right, .. } => (*left, *right),
        _ => return None,
    };
    let (left_source, left_format) = exact_widening_source(ssa, left)?;
    let (right_source, right_format) = exact_widening_source(ssa, right)?;
    if left_format != right_format {
        return None;
    }
    let mut compared = op.clone();
    compared.replace_uses(left, left_source);
    if right != left {
        compared.replace_uses(right, right_source);
    }
    let dest = op.defs().next().or_else(|| op.first_use())?;
    Some(site.candidate(
        dest,
        Simplification::Rewrite(Box::new(compared)),
        "a comparison of exact widenings compares what they widened",
    ))
}

/// A relation a three-way comparison's conditions test of its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Relation {
    /// `left < right`.
    Less,
    /// `left > right`.
    Greater,
    /// `left == right`.
    Equal,
}

/// How a pair of values compares: one outcome holds for each pair, the
/// unordered one only for floats, where a NaN is in the pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    /// The left is less.
    Less,
    /// The two are equal.
    Equal,
    /// The left is greater.
    Greater,
    /// The pair is unordered: a NaN is in it.
    Unordered,
}

impl Relation {
    /// The relation `op` is of `(left, right)`, ordered: a float relation
    /// that holds unordered as well, or a signalling one, is none.
    fn of<T: Target>(op: &SsaOp<T>, floats: bool) -> Option<(Self, SsaVarId, SsaVarId, bool)> {
        match op {
            SsaOp::Clt {
                left,
                right,
                unsigned,
                signaling: false,
                ..
            } if !(floats && *unsigned) => Some((Self::Less, *left, *right, *unsigned)),
            SsaOp::Cgt {
                left,
                right,
                unsigned,
                signaling: false,
                ..
            } if !(floats && *unsigned) => Some((Self::Greater, *left, *right, *unsigned)),
            SsaOp::Ceq {
                left,
                right,
                signaling: false,
                ..
            } => Some((Self::Equal, *left, *right, false)),
            _ => None,
        }
    }

    /// Whether this relation holds where the pair compares as `outcome`.
    fn holds(self, outcome: Outcome) -> bool {
        matches!(
            (self, outcome),
            (Self::Less, Outcome::Less)
                | (Self::Greater, Outcome::Greater)
                | (Self::Equal, Outcome::Equal)
        )
    }
}

/// A three-way comparison of two values: the JVM's `lcmp`, `fcmpl` and
/// `fcmpg`, Dalvik's `cmp-long`, `cmpl-float` and `cmpg-double`, lifted as a
/// choice between constants by two of the values' relations,
/// `left < right ? -1 : left > right ? 1 : 0`, and for floats with the pair a
/// NaN is in taking the last arm.
struct ThreeWay {
    /// The values compared.
    left: SsaVarId,
    /// See `left`.
    right: SsaVarId,
    /// Whether they are floats, which a NaN leaves unordered.
    floats: bool,
    /// Whether integers are compared unsigned.
    unsigned: bool,
    /// The outer choice's relation, its condition and its value.
    outer: (Relation, SsaVarId, (u64, u32)),
    /// The inner choice's relation, its condition and its value.
    inner: (Relation, SsaVarId, (u64, u32)),
    /// The value where neither relation holds.
    otherwise: (u64, u32),
}

impl ThreeWay {
    /// The three-way comparison `value` is, where it is one.
    fn of<T: Target>(
        ssa: &SsaFunction<T>,
        constants: &BTreeMap<SsaVarId, ConstValue<T>>,
        machine: Machine,
        value: SsaVarId,
    ) -> Option<Self> {
        let pattern = |value: &SsaVarId| constants.get(value)?.integer_pattern(machine.ptr_size);
        let SsaOp::Select {
            condition: outer,
            true_val: outer_value,
            false_val: rest,
            ..
        } = ssa.get_definition(value)?
        else {
            return None;
        };
        let SsaOp::Select {
            condition: inner,
            true_val: inner_value,
            false_val: otherwise,
            ..
        } = ssa.get_definition(*rest)?
        else {
            return None;
        };
        // The relation a condition tests, of which values, and whether
        // unsigned.
        let compared = |condition: &SsaVarId| {
            let op = ssa.get_definition(*condition)?;
            let (SsaOp::Clt { left, .. } | SsaOp::Cgt { left, .. } | SsaOp::Ceq { left, .. }) = op
            else {
                return None;
            };
            Relation::of(op, T::is_floating(ssa.variable(*left)?.var_type()))
        };
        let (outer_relation, left, right, outer_unsigned) = compared(outer)?;
        let (inner_relation, inner_left, inner_right, inner_unsigned) = compared(inner)?;
        if (inner_left, inner_right) != (left, right) || inner_relation == outer_relation {
            return None;
        }
        let floats = T::is_floating(ssa.variable(left)?.var_type());
        // An equality reads no sign, and the two orders read the same.
        let unsigned = match (outer_relation, inner_relation) {
            (Relation::Equal, _) => inner_unsigned,
            (_, Relation::Equal) => outer_unsigned,
            _ if outer_unsigned == inner_unsigned => outer_unsigned,
            _ => return None,
        };
        Some(Self {
            left,
            right,
            floats,
            unsigned,
            outer: (outer_relation, *outer, pattern(outer_value)?),
            inner: (inner_relation, *inner, pattern(inner_value)?),
            otherwise: pattern(otherwise)?,
        })
    }

    /// The value the comparison gives where the pair compares as `outcome`.
    fn value(&self, outcome: Outcome) -> (u64, u32) {
        if self.outer.0.holds(outcome) {
            self.outer.2
        } else if self.inner.0.holds(outcome) {
            self.inner.2
        } else {
            self.otherwise
        }
    }

    /// The condition of this comparison's that tests `relation`, where one
    /// does.
    fn condition(&self, relation: Relation) -> Option<SsaVarId> {
        [self.outer, self.inner]
            .into_iter()
            .find(|(tested, _, _)| *tested == relation)
            .map(|(_, condition, _)| condition)
    }
}

/// A comparison of a three-way comparison's value with a constant is the
/// relation of the values compared it tests ([`ThreeWay`]): `cmp(a, b) < 0`
/// is `a < b`, and `cmp(a, b) != 0` is `a != b`.
///
/// Which relation is read from the outcomes the test holds for. For floats
/// the unordered outcome is the one `fcmpl` gives `-1` and `fcmpg` gives
/// `1`, and the relation includes it where the test does: `fcmpl(a, b) <= 0`
/// holds for a NaN, and is `!(a > b)`, `a <= b` unordered or, which C's
/// `a <= b` is not. A branch states any of them; a value is a comparison of
/// the two, or the negation of a condition the three-way comparison has.
/// One the constant decides, holding for every outcome or none, is the
/// constant passes'.
pub fn three_way_comparison<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa,
        op,
        constants,
        machine,
        ..
    } = *site;
    let (left, right, cmp, unsigned) = match op {
        SsaOp::BranchCmp {
            left,
            right,
            cmp,
            unsigned,
            ..
        } => (*left, *right, *cmp, *unsigned),
        SsaOp::Ceq { left, right, .. } => (*left, *right, CmpKind::Eq, false),
        SsaOp::Clt {
            left,
            right,
            unsigned,
            ..
        } => (*left, *right, CmpKind::Lt, *unsigned),
        SsaOp::Cgt {
            left,
            right,
            unsigned,
            ..
        } => (*left, *right, CmpKind::Gt, *unsigned),
        _ => return None,
    };
    let (value, constant, cmp) = if constants.contains_key(&right) {
        (left, right, cmp)
    } else if constants.contains_key(&left) {
        (right, left, cmp.swapped())
    } else {
        return None;
    };
    let three = ThreeWay::of(ssa, constants, machine, value)?;
    let compared = constants
        .get(&constant)?
        .integer_pattern(machine.ptr_size)?;
    // Whether the test holds where the three-way comparison gives `value`,
    // read signed or unsigned as the test reads both.
    let holds = |value: (u64, u32)| {
        let read = |(bits, width): (u64, u32)| {
            let whole = i128::from(bits);
            if unsigned || width == 0 || width > 64 || (bits >> width.saturating_sub(1)) & 1 == 0 {
                whole
            } else {
                whole.saturating_sub(1_i128 << width)
            }
        };
        let (value, compared) = (read(value), read(compared));
        match cmp {
            CmpKind::Eq => value == compared,
            CmpKind::Ne => value != compared,
            CmpKind::Lt => value < compared,
            CmpKind::Le => value <= compared,
            CmpKind::Gt => value > compared,
            CmpKind::Ge => value >= compared,
        }
    };
    let outcomes = [
        Outcome::Less,
        Outcome::Equal,
        Outcome::Greater,
        Outcome::Unordered,
    ]
    .map(|outcome| (outcome != Outcome::Unordered || three.floats) && holds(three.value(outcome)));
    let [less, equal, greater, unordered] = outcomes;
    // The relation of the values compared that holds for those outcomes, and
    // for floats whether it is the unordered-or one.
    let (relation, unordered) = match (less, equal, greater) {
        (true, false, false) => (CmpKind::Lt, unordered),
        (false, false, true) => (CmpKind::Gt, unordered),
        (false, true, false) if !unordered => (CmpKind::Eq, false),
        (true, true, false) => (CmpKind::Le, unordered),
        (false, true, true) => (CmpKind::Ge, unordered),
        (true, false, true) if unordered || !three.floats => (CmpKind::Ne, false),
        _ => return None,
    };
    // On integers the flag is the comparison's sign; on floats, whether the
    // relation holds unordered as well.
    let flag = if three.floats {
        unordered
    } else {
        three.unsigned
    };
    let rewritten = match op {
        SsaOp::BranchCmp {
            true_target,
            false_target,
            ..
        } => SsaOp::BranchCmp {
            left: three.left,
            right: three.right,
            cmp: relation,
            unsigned: flag,
            true_target: *true_target,
            false_target: *false_target,
        },
        _ => {
            let dest = op.dest()?;
            match relation {
                CmpKind::Lt => SsaOp::Clt {
                    dest,
                    left: three.left,
                    right: three.right,
                    unsigned: flag,
                    signaling: false,
                },
                CmpKind::Gt => SsaOp::Cgt {
                    dest,
                    left: three.left,
                    right: three.right,
                    unsigned: flag,
                    signaling: false,
                },
                CmpKind::Eq => SsaOp::Ceq {
                    dest,
                    left: three.left,
                    right: three.right,
                    signaling: false,
                },
                // The rest negate a relation: `a <= b` is `!(a > b)`, for
                // floats the ordered one negated where unordered values are
                // in, which only a condition the comparison has states.
                CmpKind::Le | CmpKind::Ge | CmpKind::Ne => {
                    let negated = match relation {
                        CmpKind::Le => Relation::Greater,
                        CmpKind::Ge => Relation::Less,
                        _ => Relation::Equal,
                    };
                    if three.floats && !unordered && negated != Relation::Equal {
                        return None;
                    }
                    let condition = three.condition(negated)?;
                    if ssa.variable(dest).map(|variable| variable.var_type())
                        != ssa.variable(condition).map(|variable| variable.var_type())
                    {
                        return None;
                    }
                    SsaOp::BoolNot {
                        dest,
                        value: condition,
                    }
                }
            }
        }
    };
    let dest = op.defs().next().or_else(|| op.first_use())?;
    Some(site.candidate(
        dest,
        Simplification::Rewrite(Box::new(rewritten)),
        "a three-way comparison tested against a constant tests the relation it gives",
    ))
}

/// An equality of a choice between two different constants with a constant
/// is the choice's condition, or its negation: `(c ? 1 : 0) != 0` is `c` and
/// `(c ? 1 : 0) == 0` is `!c`, the boolean a compiler materialised (`setge`)
/// and then tested. A branch on it branches on the condition, its arms
/// swapped for the negation; an equality whose result is of the condition's
/// type is the condition or its negation. One the constant decides, matching
/// neither arm or both, is the constant passes'.
pub fn chosen_equality<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa,
        op,
        constants,
        machine,
        ..
    } = *site;
    let (left, right, equal) = match op {
        SsaOp::Ceq { left, right, .. } => (*left, *right, true),
        SsaOp::BranchCmp {
            left,
            right,
            cmp: cmp @ (CmpKind::Eq | CmpKind::Ne),
            ..
        } => (*left, *right, *cmp == CmpKind::Eq),
        _ => return None,
    };
    let (chosen, constant) = if constants.contains_key(&right) {
        (left, right)
    } else if constants.contains_key(&left) {
        (right, left)
    } else {
        return None;
    };
    let SsaOp::Select {
        condition,
        true_val,
        false_val,
        ..
    } = ssa.get_definition(chosen)?
    else {
        return None;
    };
    let bits = |value: SsaVarId| {
        constants
            .get(&value)?
            .integer_pattern(machine.ptr_size)
            .map(|(bits, _)| bits)
    };
    let (compared, when_true, when_false) = (bits(constant)?, bits(*true_val)?, bits(*false_val)?);
    // Whether the comparison holds where the condition is true, and where it
    // is false.
    let holds = (
        (compared == when_true) == equal,
        (compared == when_false) == equal,
    );
    let negated = match holds {
        (true, false) => false,
        (false, true) => true,
        _ => return None,
    };
    let rewritten = match op {
        SsaOp::BranchCmp {
            true_target,
            false_target,
            ..
        } => {
            let (true_target, false_target) = if negated {
                (*false_target, *true_target)
            } else {
                (*true_target, *false_target)
            };
            Simplification::Rewrite(Box::new(SsaOp::Branch {
                condition: *condition,
                true_target,
                false_target,
            }))
        }
        SsaOp::Ceq { dest, .. }
            if ssa.variable(*dest).map(|variable| variable.var_type())
                == ssa.variable(*condition).map(|variable| variable.var_type()) =>
        {
            if negated {
                Simplification::Rewrite(Box::new(SsaOp::BoolNot {
                    dest: *dest,
                    value: *condition,
                }))
            } else {
                Simplification::Copy(*condition)
            }
        }
        _ => return None,
    };
    let dest = op.defs().next().or_else(|| op.first_use())?;
    Some(site.candidate(
        dest,
        rewritten,
        "an equality of a choice between two constants tests its condition",
    ))
}

/// A repeated compare, scan or load whose count is never zero is never
/// empty, so what an empty run would leave is read by nothing.
pub fn never_empty<T: Target>(site: &Site<'_, T>) -> Option<SimplificationCandidate<T>> {
    let Site {
        ssa, op, constants, ..
    } = *site;
    if let Some(nonempty) = nonempty_run(ssa, op, constants, site.allowance, site.machine) {
        return Some(site.candidate(
            op.dest()?,
            Simplification::Rewrite(Box::new(nonempty)),
            "a repeated block operation whose count is never zero",
        ));
    }
    None
}

/// `op`, a repeated compare, scan or load (`rep cmps`, `repne scas`, `rep
/// lods`), without the input an empty run leaves, where its count is never
/// zero: a constant other than zero, or a value with a bit known set
/// ([`KnownBits::never_zero`](crate::analysis::bits::KnownBits::never_zero)).
/// x86's `strlen` idiom scans with a count of `-1` (`or ecx, -1; repne
/// scasb`), and the flags it would leave when empty were whatever an earlier
/// compare left, a computation no reader needed. `None` for any other op, and
/// for one that states no such input already.
fn nonempty_run<T: Target>(
    ssa: &SsaFunction<T>,
    op: &SsaOp<T>,
    constants: &BTreeMap<SsaVarId, ConstValue<T>>,
    allowance: &Allowance,
    machine: Machine,
) -> Option<SsaOp<T>> {
    let never_zero = |count: SsaVarId| {
        constants
            .get(&count)
            .and_then(ConstValue::as_u64_bits)
            .is_some_and(|bits| bits != 0)
            || Reader::new(ssa, constants, allowance, machine)
                .known_bits(count)
                .is_some_and(|known| known.never_zero())
    };
    match op {
        SsaOp::ScanBlk {
            count,
            flags_in: Some(_),
            ..
        } if never_zero(*count) => {
            let mut nonempty = op.clone();
            if let SsaOp::ScanBlk { flags_in, .. } = &mut nonempty {
                *flags_in = None;
            }
            Some(nonempty)
        }
        SsaOp::CompareBlk(data) if data.flags_in.is_some() && never_zero(data.count) => {
            let mut data = data.clone();
            data.flags_in = None;
            Some(SsaOp::CompareBlk(data))
        }
        SsaOp::LoadBlk {
            count,
            value_in: Some(_),
            ..
        } if never_zero(*count) => {
            let mut nonempty = op.clone();
            if let SsaOp::LoadBlk { value_in, .. } = &mut nonempty {
                *value_in = None;
            }
            Some(nonempty)
        }
        _ => None,
    }
}

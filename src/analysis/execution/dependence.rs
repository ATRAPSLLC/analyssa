//! How what a run holds depends on the process launch it began in.
//!
//! A run that begins in a launch ([`Launch`]) runs one launch of the many the
//! program may be started with. A value it computes is the same in every
//! launch, varies with the launch, or moves with it: a launch lays its
//! vectors (the arguments, the environment) out one after another, so where
//! the environment begins, where the auxiliary vector lies, and an address a
//! walk over them reaches move by a word with every further entry a vector
//! before them holds, while what they hold stays the same. Such a value is
//! linear in the vectors' entry counts ([`LaunchShift`]): another launch
//! holds this launch's value plus, per vector, its shift times how many more
//! entries that launch's vector holds. The difference of two values that
//! move alike, and how they compare, is then the same in every launch.
//!
//! A launch's positions and counts never wrap their integer width: a vector
//! holds fewer entries than an integer of half the address width counts,
//! and its words lie within the stack, so the comparisons and extensions of
//! a moving value keep what they say of this launch's.
//!
//! [`Launch`]: crate::analysis::execution::Launch

use crate::{
    analysis::execution::{span::Span, value::Value},
    ir::{SsaOp, variable::SsaVarId},
    target::Target,
};

/// The most vectors a launch lays out whose entry counts a value moves
/// with.
pub const COUNTED: usize = 4;

/// How a value moves with the entry counts of a launch's vectors: per
/// vector, what each further entry it holds adds to the value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LaunchShift([i16; COUNTED]);

impl LaunchShift {
    /// The shift of a value the same in every launch.
    pub const ZERO: Self = Self([0; COUNTED]);

    /// The shift of a value that moves `by` per entry of vector `vector`
    /// alone; `None` for a vector past [`COUNTED`] or a step past the
    /// coefficients' range.
    #[must_use]
    pub fn per_entry(vector: usize, by: i64) -> Option<Self> {
        let mut terms = [0; COUNTED];
        *terms.get_mut(vector)? = i16::try_from(by).ok()?;
        Some(Self(terms))
    }

    /// Whether the value is the same in every launch.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self == Self::ZERO
    }

    /// What one more entry of each vector adds, by vector.
    #[must_use]
    pub const fn terms(self) -> [i16; COUNTED] {
        self.0
    }

    /// The shift of a sum of two values; `None` past the coefficients'
    /// range.
    #[must_use]
    pub fn checked_add(self, other: Self) -> Option<Self> {
        self.combine(other, i16::checked_add)
    }

    /// The shift of a difference of two values; `None` past the
    /// coefficients' range.
    #[must_use]
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        self.combine(other, i16::checked_sub)
    }

    /// The shift of the value times `factor`; `None` past the coefficients'
    /// range.
    #[must_use]
    pub fn checked_mul(self, factor: i128) -> Option<Self> {
        let factor = i16::try_from(factor).ok()?;
        let mut terms = [0; COUNTED];
        for (term, own) in terms.iter_mut().zip(self.0) {
            *term = own.checked_mul(factor)?;
        }
        Some(Self(terms))
    }

    /// The shift of the value divided by `divisor`, where each term divides
    /// exactly; `None` otherwise.
    #[must_use]
    pub fn checked_div_exact(self, divisor: i64) -> Option<Self> {
        let divisor = i16::try_from(divisor)
            .ok()
            .filter(|divisor| *divisor != 0)?;
        let mut terms = [0; COUNTED];
        for (term, own) in terms.iter_mut().zip(self.0) {
            if own.checked_rem(divisor)? != 0 {
                return None;
            }
            *term = own.checked_div(divisor)?;
        }
        Some(Self(terms))
    }

    /// What the value adds where the launch holds `counts` entries per
    /// vector rather than this launch's `own`: the sum of each term times
    /// the difference. `None` past the integer range.
    #[must_use]
    pub fn moved(self, own: &[i64; COUNTED], counts: &[i64; COUNTED]) -> Option<i64> {
        let mut sum = 0_i64;
        for ((term, own), count) in self.0.iter().zip(own).zip(counts) {
            let difference = count.checked_sub(*own)?;
            sum = sum.checked_add(i64::from(*term).checked_mul(difference)?)?;
        }
        Some(sum)
    }

    /// Whether no term is negative: the value never falls as a vector
    /// grows.
    #[must_use]
    pub fn never_falls(self) -> bool {
        self.0.iter().all(|term| *term >= 0)
    }

    /// The terms of two shifts combined one by one with `combine`.
    fn combine(self, other: Self, combine: fn(i16, i16) -> Option<i16>) -> Option<Self> {
        let mut terms = [0; COUNTED];
        for ((term, own), theirs) in terms.iter_mut().zip(self.0).zip(other.0) {
            *term = combine(own, theirs)?;
        }
        Some(Self(terms))
    }
}

/// How a value, or the content of a byte, depends on the process launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Dependence {
    /// The same in every launch.
    #[default]
    Fixed,
    /// Linear in the launch's entry counts by a shift that is not zero.
    Moves(LaunchShift),
    /// Another launch may hold anything else.
    Varies,
}

impl Dependence {
    /// A value moving by `shift`: fixed where the shift is zero.
    #[must_use]
    pub fn moving(shift: LaunchShift) -> Self {
        if shift.is_zero() {
            Self::Fixed
        } else {
            Self::Moves(shift)
        }
    }

    /// The shift the value moves by, zero for a fixed one; `None` where it
    /// varies.
    #[must_use]
    pub const fn shift(self) -> Option<LaunchShift> {
        match self {
            Self::Fixed => Some(LaunchShift::ZERO),
            Self::Moves(shift) => Some(shift),
            Self::Varies => None,
        }
    }

    /// Whether the value is the same in every launch.
    #[must_use]
    pub const fn is_fixed(self) -> bool {
        matches!(self, Self::Fixed)
    }

    /// What a value holds where two paths meet, one holding each: one way
    /// where both do, varying otherwise.
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        if self == other { self } else { Self::Varies }
    }

    /// The dependence of `self` combined with `other` by `combine` on their
    /// shifts; varying where either varies or the shifts leave their range.
    fn combined(
        self,
        other: Self,
        combine: impl FnOnce(LaunchShift, LaunchShift) -> Option<LaunchShift>,
    ) -> Self {
        self.shift()
            .zip(other.shift())
            .and_then(|(own, theirs)| combine(own, theirs))
            .map_or(Self::Varies, Self::moving)
    }

    /// The dependence of a sum.
    #[must_use]
    pub fn plus(self, other: Self) -> Self {
        self.combined(other, LaunchShift::checked_add)
    }

    /// The dependence of a difference.
    #[must_use]
    pub fn minus(self, other: Self) -> Self {
        self.combined(other, LaunchShift::checked_sub)
    }

    /// The dependence of the value times `factor`.
    #[must_use]
    pub fn scaled(self, factor: i128) -> Self {
        self.shift()
            .and_then(|shift| shift.checked_mul(factor))
            .map_or(Self::Varies, Self::moving)
    }

    /// The dependence of how two values compare: fixed where they move
    /// alike, as their difference is then the same in every launch.
    #[must_use]
    pub fn compared(self, other: Self) -> Self {
        match (self, other) {
            (Self::Varies, _) | (_, Self::Varies) => Self::Varies,
            _ if self == other => Self::Fixed,
            _ => Self::Varies,
        }
    }

    /// The dependence of what `op` defines as its result, from the
    /// dependence of each value it uses (`used`) and the integer a value
    /// holds where it holds one (`constant`). An operation that reads memory
    /// takes what it read separately; this is what its operands make of it.
    ///
    /// Every input fixed makes a fixed result, and one that varies a varying
    /// one. Between, the result moves where the operation is linear in its
    /// moving inputs: a sum, a difference, a negation, a product or a left
    /// shift by a fixed number, a conversion, a copy. A comparison of two
    /// values moving alike is fixed; anything else of a moving value varies.
    pub fn of_result<T: Target>(
        op: &SsaOp<T>,
        used: impl Fn(SsaVarId) -> Self,
        constant: impl Fn(SsaVarId) -> Option<i128>,
    ) -> Self {
        let mut any_moving = false;
        let mut any_varying = false;
        op.for_each_use(|value| match used(value) {
            Self::Fixed => {}
            Self::Moves(_) => any_moving = true,
            Self::Varies => any_varying = true,
        });
        if any_varying {
            return Self::Varies;
        }
        if !any_moving {
            return Self::Fixed;
        }
        match op {
            SsaOp::Add { left, right, .. } | SsaOp::AddOvf { left, right, .. } => {
                used(*left).plus(used(*right))
            }
            SsaOp::Sub { left, right, .. } | SsaOp::SubOvf { left, right, .. } => {
                used(*left).minus(used(*right))
            }
            SsaOp::Neg { operand, .. } => Self::Fixed.minus(used(*operand)),
            SsaOp::Mul { left, right, .. } => match (constant(*left), constant(*right)) {
                (_, Some(factor)) if used(*right).is_fixed() => used(*left).scaled(factor),
                (Some(factor), _) if used(*left).is_fixed() => used(*right).scaled(factor),
                _ => Self::Varies,
            },
            SsaOp::Shl { value, amount, .. } => match constant(*amount) {
                Some(bits) if used(*amount).is_fixed() && (0..15).contains(&bits) => {
                    used(*value).scaled(1_i128 << bits)
                }
                _ => Self::Varies,
            },
            // A right shift of a value that every launch holds a multiple
            // of the divisor, as this one does and each term of its shift
            // is, divides it exactly.
            SsaOp::Shr { value, amount, .. } => {
                match (constant(*value), constant(*amount), used(*value).shift()) {
                    (Some(held), Some(bits), Some(shift))
                        if used(*amount).is_fixed() && (0..15).contains(&bits) =>
                    {
                        let divisor = 1_i64 << bits;
                        let exact = i64::try_from(held)
                            .ok()
                            .and_then(|held| held.checked_rem(divisor))
                            == Some(0);
                        shift
                            .checked_div_exact(divisor)
                            .filter(|_| exact)
                            .map_or(Self::Varies, Self::moving)
                    }
                    _ => Self::Varies,
                }
            }
            SsaOp::PtrAdd {
                base,
                index,
                stride,
                ..
            } => match index {
                None => used(*base),
                Some(index) => used(*base).plus(used(*index).scaled(i128::from(*stride))),
            },
            SsaOp::IntConv { operand, .. }
            | SsaOp::IntToPtr { operand, .. }
            | SsaOp::PtrToInt { operand, .. }
            | SsaOp::Bitcast { operand, .. }
            | SsaOp::Copy { src: operand, .. } => used(*operand),
            SsaOp::Ceq { left, right, .. }
            | SsaOp::Clt { left, right, .. }
            | SsaOp::Cgt { left, right, .. }
            | SsaOp::BranchCmp { left, right, .. } => used(*left).compared(used(*right)),
            SsaOp::Select {
                condition,
                true_val,
                false_val,
                ..
            } if used(*condition).is_fixed() => used(*true_val).join(used(*false_val)),
            _ => Self::Varies,
        }
    }

    /// The dependence of the flags `op` sets beside its result `result`:
    /// fixed where the result is, as they say only what the result is and
    /// how the operation reached it; varying where it moves, as a moving
    /// value's sign and zero test differ between launches.
    #[must_use]
    pub const fn of_flags(result: Self) -> Self {
        match result {
            Self::Fixed => Self::Fixed,
            Self::Moves(_) | Self::Varies => Self::Varies,
        }
    }

    /// The integer `value` holds where it holds one, for
    /// [`Self::of_result`].
    pub fn integer<T: Target>(value: &Value<T>) -> Option<i128> {
        match value {
            Value::Const(constant) => constant.as_i64().map(i128::from),
            _ => None,
        }
    }
}

/// What is known of a value beside what it holds, carried with it from one
/// activation into another: how it depends on the process launch, and the
/// numbers, or the offsets under one root, it may be ([`Span`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Carried {
    /// How the value depends on the launch.
    pub dependence: Dependence,
    /// Its span, `None` for none beyond what the value says.
    pub span: Option<Span>,
}

/// A value depending on the launch as stated, with no span.
impl From<Dependence> for Carried {
    fn from(dependence: Dependence) -> Self {
        Self {
            dependence,
            span: None,
        }
    }
}

impl Carried {
    /// These facts of a value read through a view `to` bits wide of a
    /// location `from` bits wide ([`Span::viewed`]).
    #[must_use]
    pub fn viewed(self, from: Option<u32>, to: Option<u32>) -> Self {
        Self {
            dependence: self.dependence,
            span: self.span.and_then(|span| span.viewed(from, to)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::MockTarget;

    fn shift(terms: [i16; COUNTED]) -> LaunchShift {
        LaunchShift(terms)
    }

    /// **A value moving with the launch keeps its shift through linear
    /// arithmetic, and two values moving alike differ and compare the same
    /// in every launch.** The oracle is the launch's layout: an address
    /// moving a word per argument plus a fixed offset moves the same; two of
    /// them subtracted are fixed; scaled by four they move four words per
    /// argument; one that varies makes the result vary; values moving apart
    /// compare differently in another launch.
    #[test]
    fn a_moving_value_keeps_its_shift_through_linear_arithmetic() {
        let word = Dependence::moving(shift([8, 0, 0, 0]));
        let both = Dependence::moving(shift([8, 8, 0, 0]));
        assert_eq!(word.plus(Dependence::Fixed), word);
        assert_eq!(word.minus(word), Dependence::Fixed);
        assert_eq!(both.minus(word), Dependence::moving(shift([0, 8, 0, 0])));
        assert_eq!(word.scaled(4), Dependence::moving(shift([32, 0, 0, 0])));
        assert_eq!(word.plus(Dependence::Varies), Dependence::Varies);
        assert_eq!(word.compared(word), Dependence::Fixed);
        assert_eq!(word.compared(both), Dependence::Varies);
        assert_eq!(word.compared(Dependence::Fixed), Dependence::Varies);
        assert_eq!(word.join(word), word);
        assert_eq!(word.join(Dependence::Fixed), Dependence::Varies);
        assert_eq!(Dependence::moving(LaunchShift::ZERO), Dependence::Fixed);
        assert_eq!(
            LaunchShift::per_entry(1, 8),
            Some(shift([0, 8, 0, 0])),
            "a word per environment entry"
        );
        assert_eq!(LaunchShift::per_entry(COUNTED, 8), None);
        assert_eq!(
            shift([8, 8, 0, 0]).checked_div_exact(8),
            Some(shift([1, 1, 0, 0]))
        );
        assert_eq!(shift([8, 4, 0, 0]).checked_div_exact(8), None);
        assert_eq!(
            shift([8, 8, 0, 0]).moved(&[1, 0, 0, 0], &[0, 0, 0, 0]),
            Some(-8),
            "the launch with no argument holds the value a word lower"
        );
    }

    /// **An operation's result moves only where it is linear in its moving
    /// inputs.** A sum of a moving address and a fixed offset moves with it;
    /// the difference of two moving alike is fixed, and so is their
    /// comparison; masking a moving address varies, as its low bits depend
    /// on how many words the launch holds; a product by a fixed four moves
    /// four times as far; flags of a moving result vary.
    #[test]
    fn an_operation_moves_only_where_it_is_linear_in_its_inputs() {
        let [a, b, c, d] = [0, 1, 2, 3].map(SsaVarId::from_index);
        let moving = Dependence::moving(shift([8, 0, 0, 0]));
        let used = |value: SsaVarId| {
            if value == a || value == b {
                moving
            } else {
                Dependence::Fixed
            }
        };
        let constant = |value: SsaVarId| (value == c).then_some(4);
        let sum = SsaOp::<MockTarget>::Add {
            dest: d,
            left: a,
            right: c,
            flags: None,
        };
        assert_eq!(Dependence::of_result(&sum, used, constant), moving);
        let difference = SsaOp::<MockTarget>::Sub {
            dest: d,
            left: a,
            right: b,
            flags: None,
        };
        assert_eq!(
            Dependence::of_result(&difference, used, constant),
            Dependence::Fixed
        );
        let compared = SsaOp::<MockTarget>::Clt {
            dest: d,
            left: a,
            right: b,
            unsigned: true,
            signaling: false,
        };
        assert_eq!(
            Dependence::of_result(&compared, used, constant),
            Dependence::Fixed
        );
        let masked = SsaOp::<MockTarget>::And {
            dest: d,
            left: a,
            right: c,
            flags: None,
        };
        assert_eq!(
            Dependence::of_result(&masked, used, constant),
            Dependence::Varies
        );
        let product = SsaOp::<MockTarget>::Mul {
            dest: d,
            left: a,
            right: c,
            flags: None,
        };
        assert_eq!(
            Dependence::of_result(&product, used, constant),
            Dependence::moving(shift([32, 0, 0, 0]))
        );
        let halved = SsaOp::<MockTarget>::Shr {
            dest: d,
            value: a,
            amount: c,
            unsigned: true,
            flags: None,
        };
        let held = |value: SsaVarId| {
            if value == a {
                Some(352)
            } else {
                constant(value)
            }
        };
        assert_eq!(
            Dependence::of_result(&halved, used, |value| (value == c)
                .then_some(3)
                .or(held(value))),
            Dependence::moving(shift([1, 0, 0, 0])),
            "a word count of a moving length"
        );
        assert_eq!(
            Dependence::of_result(&halved, used, |value| if value == a {
                Some(353)
            } else {
                (value == c).then_some(3)
            }),
            Dependence::Varies,
            "a length that is no multiple of the divisor"
        );
        assert_eq!(Dependence::of_flags(moving), Dependence::Varies);
        assert_eq!(Dependence::of_flags(Dependence::Fixed), Dependence::Fixed);
    }
}

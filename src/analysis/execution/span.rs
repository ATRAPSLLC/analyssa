//! The numbers a value may be, or the offsets under one root an address may
//! lie at, where paths that held different ones met.
//!
//! A join keeps what both paths agree on: two different numbers join to the
//! bits they share, two addresses under one root to an address within it at
//! an offset nobody knows. What lies between them is lost, and with it every
//! use the run could judge at each place it may be: a loop's counter, joined
//! at its header, says nothing of which byte of a buffer the loop reads.
//!
//! A [`Span`] keeps that interval beside the value: the numbers it may be,
//! or the offsets under its root, from the lowest to the highest. Spans grow
//! by hull where paths meet once, widen where a meeting would grow them
//! again (a loop's next round), follow the arithmetic that keeps their
//! order (adding a known number, scaling by one, stepping a pointer), and
//! narrow where a path takes a comparison with a known number. A span says
//! only that the value is one of its numbers; the value is what holds.

use crate::{
    analysis::{
        execution::{
            renaming::{Rename, Renaming},
            value::{Root, Value},
        },
        range::IntervalRange,
    },
    ir::{CmpKind, function::Widening, integer::IntegerBits, value::ConstValue},
    pointer::PointerSize,
    target::Target,
};

/// The numbers a value may be, or the offsets under one root an address may
/// lie at: those of the interval between the lowest and the highest, open
/// where a bound is not known, that lie a whole number of strides from
/// them, as a pointer a loop steps by an element's size does.
///
/// A known bound is always one of them, so a stride is anchored at either:
/// none is known of a span with both bounds open, and a span of one number
/// has a stride of zero. Each span has one form, so two spans of the same
/// numbers are equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    /// The root the value's addresses lie under, `None` for numbers.
    root: Option<Root>,
    /// The numbers, or the offsets under the root.
    range: IntervalRange,
    /// How far apart they lie: every two a multiple of it, zero for one
    /// number and one where nothing more is known.
    stride: u64,
}

impl Rename for Span {
    fn rename(&mut self, renaming: &mut Renaming) {
        if let Some(root) = &mut self.root {
            root.rename(renaming);
        }
    }
}

impl Span {
    /// Where a widened bound may move to ([`Self::widen`]): each of `points`
    /// and the numbers either side of it, ascending. A loop tests a value a
    /// step from the one it carries round (the next index against the end, a
    /// pointer one element on against the end it holds), so a bound the
    /// carried value widens to lies short of the end as well; moved into the
    /// span's stride, a neighbour is the end a whole step back, where the
    /// loop's test closes it.
    #[must_use]
    pub fn thresholds(points: impl IntoIterator<Item = i64>) -> Vec<i64> {
        let mut thresholds: Vec<i64> = points
            .into_iter()
            .flat_map(|point| [point.checked_sub(1), Some(point), point.checked_add(1)])
            .flatten()
            .collect();
        thresholds.sort_unstable();
        thresholds.dedup();
        thresholds
    }

    /// This span of a value read through a view `to` bits wide of a
    /// location `from` bits wide: itself where the two widths agree, and
    /// otherwise as [`Self::converted`] says; none at a view of no known
    /// width.
    #[must_use]
    pub fn viewed(&self, from: Option<u32>, to: Option<u32>) -> Option<Self> {
        match (from, to) {
            (Some(from), Some(to)) if from == to => Some(*self),
            (_, Some(to)) => self.converted(to),
            (_, None) => None,
        }
    }

    /// This span of a value widened as `widening` states: itself where it is
    /// sign-extended, which keeps every number, and as [`Self::converted`]
    /// says where it is zero-extended.
    #[must_use]
    pub fn widened(&self, widening: Widening) -> Option<Self> {
        if widening.signed {
            Some(*self)
        } else {
            self.converted(widening.bits)
        }
    }

    /// The numbers `range` holds.
    #[must_use]
    pub const fn numbers(range: IntervalRange) -> Self {
        Self::whole(None, range)
    }

    /// The offsets under `root` `range` holds.
    #[must_use]
    pub const fn offsets(root: Root, range: IntervalRange) -> Self {
        Self::whole(Some(root), range)
    }

    /// Every number or offset under `root` that `range` holds.
    const fn whole(root: Option<Root>, range: IntervalRange) -> Self {
        let stride = match (range.min, range.max) {
            (Some(low), Some(high)) if low == high => 0,
            _ => 1,
        };
        Self {
            root,
            range,
            stride,
        }
    }

    /// The span under `root` of the numbers within `range` a whole number of
    /// `stride`s from `anchor`, its bounds moved in to the nearest of them;
    /// `None` where none lies within.
    fn classed(root: Option<Root>, range: IntervalRange, stride: u64, anchor: i64) -> Option<Self> {
        let (min, max) = if stride == 0 {
            if range.min.is_some_and(|low| low > anchor)
                || range.max.is_some_and(|high| high < anchor)
            {
                return None;
            }
            (Some(anchor), Some(anchor))
        } else {
            let step = i128::from(stride);
            let past = |bound: i64| {
                i128::from(bound)
                    .checked_sub(i128::from(anchor))?
                    .checked_rem_euclid(step)
            };
            let up = |low: i64| {
                let past = past(low)?;
                let up = if past == 0 {
                    0
                } else {
                    step.checked_sub(past)?
                };
                i64::try_from(i128::from(low).checked_add(up)?).ok()
            };
            let down = |high: i64| i64::try_from(i128::from(high).checked_sub(past(high)?)?).ok();
            let min = match range.min {
                Some(low) => Some(up(low)?),
                None => None,
            };
            let max = match range.max {
                Some(high) => Some(down(high)?),
                None => None,
            };
            (min, max)
        };
        if let (Some(low), Some(high)) = (min, max)
            && low > high
        {
            return None;
        }
        let stride = match (min, max) {
            (Some(low), Some(high)) if low == high => 0,
            (None, None) => 1,
            _ => stride.max(1),
        };
        Some(Self {
            root,
            range: IntervalRange::new(min, max),
            stride,
        })
    }

    /// The bound a stride is anchored at: the lowest, or the highest where
    /// only it is known.
    const fn anchor(&self) -> Option<i64> {
        match self.range.min {
            Some(low) => Some(low),
            None => self.range.max,
        }
    }

    /// The largest number of which both `left` and `right` are multiples,
    /// zero for two zeros.
    const fn common(mut left: u64, mut right: u64) -> u64 {
        while let Some(rest) = left.checked_rem(right) {
            left = right;
            right = rest;
        }
        left
    }

    /// The stride of a span holding the numbers of `self` and of `other`:
    /// one both strides divide, and the distance between their anchors.
    fn shared_stride(&self, other: &Self) -> u64 {
        match (self.anchor(), other.anchor()) {
            (Some(mine), Some(theirs)) => {
                let apart = i128::from(mine)
                    .checked_sub(i128::from(theirs))
                    .map(i128::unsigned_abs)
                    .and_then(|apart| u64::try_from(apart).ok());
                apart.map_or(1, |apart| {
                    Self::common(Self::common(self.stride, other.stride), apart)
                })
            }
            _ => 1,
        }
    }

    /// The root the value's addresses lie under, `None` for numbers.
    #[must_use]
    pub const fn root(&self) -> Option<Root> {
        self.root
    }

    /// The numbers, or the offsets under the root.
    #[must_use]
    pub const fn range(&self) -> IntervalRange {
        self.range
    }

    /// Whether two values are known to differ: the known bits of one admit
    /// no number the other spans ([`Self::admits`]), each side its known
    /// bits and its span, where it has them.
    #[must_use]
    pub fn apart(
        left: (Option<IntegerBits>, Option<Self>),
        right: (Option<IntegerBits>, Option<Self>),
    ) -> bool {
        let apart = |(bits, _): (Option<IntegerBits>, Option<Self>),
                     (_, span): (Option<IntegerBits>, Option<Self>)| {
            bits.zip(span)
                .is_some_and(|(bits, span)| !span.admits(bits))
        };
        apart(left, right) || apart(right, left)
    }

    /// Whether a number this span holds is one `bits` admit, each number
    /// read in the bits' width as two's complement does: where the span
    /// holds offsets under a root, or a bound is open, it says nothing of
    /// the bits, and admits them.
    ///
    /// Read in a width, the numbers from the lowest to the highest are one
    /// run of patterns, or two where the run passes the width's last pattern
    /// and goes on from zero.
    #[must_use]
    pub fn admits(&self, bits: IntegerBits) -> bool {
        let Some((low, high)) = self.bounds().filter(|_| self.root.is_none()) else {
            return true;
        };
        let mask = bits.mask();
        // How many numbers less one: at most 2^64 - 1.
        let rest = i128::from(high)
            .saturating_sub(i128::from(low))
            .cast_unsigned();
        if rest >= mask {
            return true;
        }
        let start = i128::from(low).cast_unsigned() & mask;
        match start.checked_add(rest) {
            Some(end) if end <= mask => bits.admits_between(start, end),
            _ => {
                bits.admits_between(start, mask)
                    || bits.admits_between(0, start.wrapping_add(rest) & mask)
            }
        }
    }

    /// The lowest and the highest, where both are known.
    #[must_use]
    pub const fn bounds(&self) -> Option<(i64, i64)> {
        match (self.range.min, self.range.max) {
            (Some(low), Some(high)) => Some((low, high)),
            _ => None,
        }
    }

    /// The span a value holds exactly: an address's own offset, a number's
    /// own value, read at the pointer width `width`; none for anything else.
    #[must_use]
    pub fn of<T: Target>(value: &Value<T>, width: PointerSize) -> Option<Self> {
        match value {
            Value::Addr(address) => Some(Self::offsets(
                address.root(),
                IntervalRange::constant(address.offset()),
            )),
            Value::Const(constant) => Self::number(constant, width),
            Value::Within { .. } | Value::Integer(_) | Value::StackDerived | Value::Unknown => None,
        }
    }

    /// The span of the integer `constant`, read as a signed number no wider
    /// than `width`.
    fn number<T: Target>(constant: &ConstValue<T>, width: PointerSize) -> Option<Self> {
        let bits = constant.bit_width(width)?;
        let pattern = constant.scalar_pattern_at_width(bits, width)?;
        let shift = 128u32.checked_sub(bits)?;
        let signed = pattern
            .checked_shl(shift)?
            .cast_signed()
            .checked_shr(shift)?;
        let number = i64::try_from(signed).ok()?;
        Some(Self::numbers(IntervalRange::constant(number)))
    }

    /// What either of two spans holds: their hull, where both are numbers or
    /// both offsets under one root.
    #[must_use]
    pub fn join(&self, other: &Self) -> Option<Self> {
        if self.root != other.root {
            return None;
        }
        // Each known bound is one of its span's numbers, so the hull's are
        // of the joined stride already.
        let range = self.range.join(&other.range);
        Self::classed(
            self.root,
            range,
            self.shared_stride(other),
            range.min.or(range.max).unwrap_or(0),
        )
    }

    /// What a meeting after an earlier one keeps: this span, a bound that
    /// `other` would push out moved to the nearest of `thresholds` beyond it
    /// (ascending: the constants the function names), or opened where none
    /// lies beyond, then in to the nearest number of both spans' stride.
    /// Bounds move a finite number of times, so a loop settles, and one
    /// moved to a loop's bound is closed again by the loop's test.
    #[must_use]
    pub fn widen(&self, other: &Self, thresholds: &[i64]) -> Option<Self> {
        if self.root != other.root {
            return None;
        }
        let min = match (self.range.min, other.range.min) {
            (Some(mine), Some(theirs)) if theirs < mine => thresholds
                .iter()
                .rev()
                .find(|threshold| **threshold <= theirs)
                .copied(),
            (Some(mine), Some(_)) => Some(mine),
            _ => None,
        };
        let max = match (self.range.max, other.range.max) {
            (Some(mine), Some(theirs)) if theirs > mine => thresholds
                .iter()
                .find(|threshold| **threshold >= theirs)
                .copied(),
            (Some(mine), Some(_)) => Some(mine),
            _ => None,
        };
        // A bound moved out stays past the number it was moved for, which
        // is of the stride, so moved in to the stride it still holds it.
        let anchor = self.anchor().or(other.anchor()).unwrap_or(0);
        Self::classed(
            self.root,
            IntervalRange::new(min, max),
            self.shared_stride(other),
            anchor,
        )
    }

    /// This span narrowed to `range`, its bounds moved in to its stride,
    /// `None` where none of it remains.
    #[must_use]
    pub fn meet(&self, range: &IntervalRange) -> Option<Self> {
        Self::classed(
            self.root,
            self.range.meet(range)?,
            self.stride,
            self.anchor().unwrap_or(0),
        )
    }

    /// What an address in `self`, stepped `stride` times one of the numbers
    /// `index` holds and moved by `offset`, may be: a pointer a load reads
    /// through. `None` where `self` is no address's span or `index` no
    /// number's.
    #[must_use]
    pub fn stepped(&self, index: Option<&Self>, stride: u64, offset: i64) -> Option<Self> {
        let root = self.root?;
        let mut range = self.range.add(&IntervalRange::constant(offset));
        let mut apart = self.stride;
        if let Some(index) = index {
            if index.root.is_some() {
                return None;
            }
            apart = Self::common(apart, index.stride.checked_mul(stride).unwrap_or(1));
            let stride = i64::try_from(stride).ok()?;
            range = range.add(&index.range.mul(&IntervalRange::constant(stride)));
        }
        // A bound of a sum is the sum of bounds, each of its own stride.
        Self::classed(
            Some(root),
            range,
            apart,
            range.min.or(range.max).unwrap_or(0),
        )
    }

    /// What the sum of a value in `self` and one in `other` may be: numbers
    /// and numbers, or an address and numbers. `None` for two addresses.
    #[must_use]
    pub fn plus(&self, other: &Self) -> Option<Self> {
        let root = match (self.root, other.root) {
            (Some(_), Some(_)) => return None,
            (root, None) | (None, root) => root,
        };
        let range = self.range.add(&other.range);
        Self::classed(
            root,
            range,
            Self::common(self.stride, other.stride),
            range.min.or(range.max).unwrap_or(0),
        )
    }

    /// What a value in `self` less a number in `other` may be. `None` where
    /// `other` is an address's span.
    #[must_use]
    pub fn minus(&self, other: &Self) -> Option<Self> {
        if other.root.is_some() {
            return None;
        }
        let range = self.range.sub(&other.range);
        Self::classed(
            self.root,
            range,
            Self::common(self.stride, other.stride),
            range.min.or(range.max).unwrap_or(0),
        )
    }

    /// This span on a path that took `value cmp bound` for its value, the
    /// bound a pattern of an integer `width` bits wide, compared `unsigned`
    /// or signed: narrowed to the numbers that satisfy it ([`Self::bounded_by`]).
    /// Only a span of numbers narrows by a number.
    #[must_use]
    pub fn compared(&self, cmp: CmpKind, unsigned: bool, bound: u128, width: u32) -> Option<Self> {
        if self.root.is_some() {
            return Some(*self);
        }
        let shift = 128u32.checked_sub(width)?;
        // The bound as the signed number a span holds of a pattern this
        // wide, and whether its top bit is set: compared unsigned, such a
        // bound lies above every number a span holds as non-negative, an
        // order no interval of signed numbers keeps; only an equality, or
        // its denial, says which number it is.
        let signed =
            i64::try_from(bound.checked_shl(shift)?.cast_signed().checked_shr(shift)?).ok();
        let top = width
            .checked_sub(1)
            .and_then(|top| bound.checked_shr(top))
            .is_some_and(|high| high & 1 == 1);
        match signed {
            Some(bound) if !(unsigned && top) => self.bounded_by(cmp, bound, unsigned),
            Some(bound) if matches!(cmp, CmpKind::Eq | CmpKind::Ne) => {
                self.bounded_by(cmp, bound, false)
            }
            _ => Some(*self),
        }
    }

    /// This span as the value an operation `bits` wide defined: itself where
    /// it is a span of offsets, or of numbers each of which such an integer
    /// holds signed; `None` where a bound is open or past them, the
    /// operation having wrapped, or being able to, at its width.
    #[must_use]
    pub fn within(&self, bits: u32) -> Option<Self> {
        if self.root.is_some() {
            return Some(*self);
        }
        let (low, high) = self.bounds()?;
        let top = bits.checked_sub(1)?;
        let (least, most) = match 1i128.checked_shl(top) {
            Some(limit) if top < 127 => (limit.checked_neg()?, limit.checked_sub(1)?),
            _ => (i128::MIN, i128::MAX),
        };
        (least <= i128::from(low) && i128::from(high) <= most).then_some(*self)
    }

    /// This span on a path that took `value cmp bound`, `bound` one of its
    /// numbers or offsets, compared `unsigned` or signed: narrowed to what
    /// satisfies it, itself where the comparison says nothing it can keep,
    /// and `None` where none of it does, so no such path runs.
    #[must_use]
    pub fn bounded_by(&self, cmp: CmpKind, bound: i64, unsigned: bool) -> Option<Self> {
        // Compared unsigned, a negative number is above every bound; where
        // the span may hold one, only an upper bound narrows, to the
        // non-negative numbers up to it.
        let negatives = self.range.min.is_none_or(|low| low < 0);
        let lowest = if unsigned { Some(0) } else { None };
        let range = match cmp {
            CmpKind::Eq => IntervalRange::constant(bound),
            CmpKind::Lt => IntervalRange::new(lowest, bound.checked_sub(1)),
            CmpKind::Le => IntervalRange::new(lowest, Some(bound)),
            CmpKind::Gt if !(unsigned && negatives) => {
                IntervalRange::new(bound.checked_add(1), None)
            }
            CmpKind::Ge if !(unsigned && negatives) => IntervalRange::new(Some(bound), None),
            // A number denied at an end leaves the next of the stride.
            CmpKind::Ne => {
                return match self.bounds() {
                    Some((low, high)) if low == bound && high == bound => None,
                    Some((low, high)) if low == bound => self.meet(&IntervalRange::new(
                        low.checked_add_unsigned(self.stride),
                        Some(high),
                    )),
                    Some((low, high)) if high == bound => self.meet(&IntervalRange::new(
                        Some(low),
                        high.checked_sub_unsigned(self.stride),
                    )),
                    _ => Some(*self),
                };
            }
            CmpKind::Gt | CmpKind::Ge => return Some(*self),
        };
        self.meet(&range)
    }

    /// This span read as an integer `bits` wide: itself where every number
    /// it holds is one such an integer keeps, signed or not, and `None`
    /// otherwise.
    #[must_use]
    pub fn converted(&self, bits: u32) -> Option<Self> {
        let (low, high) = self.bounds()?;
        // The least number the integer cannot hold signed, 2^(bits - 1), as
        // an unsigned number: the numbers held are none below zero, and the
        // limit is past every `i64` from 65 bits up.
        let limit = 1u128.checked_shl(bits.checked_sub(1)?).unwrap_or(u128::MAX);
        let high = u128::try_from(high).ok()?;
        (self.root.is_none() && low >= 0 && high < limit).then_some(*self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analysis::execution::value::Address, testing::MockTarget};

    /// **A span admits known bits where one of its numbers has them.**
    /// Every pattern of known bits at six bits wide against every span of
    /// numbers from -70 to 70 of up to 70 numbers: the span admits the bits
    /// exactly where a number in it, read in six bits, agrees with every
    /// known one. The kernel's failure, -4095 to -1, admits no page-aligned
    /// 64-bit number.
    #[test]
    fn a_span_admits_known_bits_where_one_of_its_numbers_has_them() {
        let admitted = |zeros: u128, ones: u128, number: i64| {
            let pattern = i128::from(number).cast_unsigned() & 63;
            pattern & zeros == 0 && pattern & ones == ones
        };
        for zeros in 0..64_u128 {
            for ones in (0..64_u128).filter(|ones| ones & zeros == 0).step_by(3) {
                let Some(bits) = IntegerBits::new(6, zeros, ones) else {
                    panic!("{zeros:#b} {ones:#b}");
                };
                for low in -70..70_i64 {
                    for high in low..(low + 70).min(70) {
                        let span = Span::numbers(IntervalRange::new(Some(low), Some(high)));
                        let held = (low..=high).any(|number| admitted(zeros, ones, number));
                        assert_eq!(span.admits(bits), held, "{zeros:#b} {ones:#b} {low} {high}");
                    }
                }
            }
        }
        let failure = Span::numbers(IntervalRange::new(Some(-4095), Some(-1)));
        let aligned = IntegerBits::new(64, 0xfff, 0).unwrap_or_else(|| panic!("aligned"));
        assert!(!failure.admits(aligned));
        let open = Span::numbers(IntervalRange::new(None, Some(-1)));
        assert!(open.admits(aligned));
    }

    /// **A span keeps the stride its numbers lie apart by.** A pointer a
    /// loop steps by four from -32 joins to offsets four apart; widened to
    /// the end the loop holds, -8, less one, it stops a whole step short at
    /// -12, so the pointer a step on spans -28 to -8 and the loop's test
    /// denying -8 leaves -28 to -12. A narrowing moves its bounds in to the
    /// stride, a stepped index's stride scales with its element, and two
    /// spans of the same numbers are one.
    #[test]
    fn a_span_keeps_the_stride_its_numbers_lie_apart_by() {
        let width = PointerSize::Bit64;
        let at = |offset| {
            Span::of(
                &Value::<MockTarget>::Addr(Address::new(Root::Stack, offset, width)),
                width,
            )
            .expect("an address's span")
        };
        let bounds = |span: Option<Span>| span.and_then(|span| span.bounds());
        let walked = at(-32).join(&at(-28)).expect("one root");
        assert_eq!(walked.bounds(), Some((-32, -28)));
        let widened = walked
            .widen(&at(-24), &Span::thresholds([-8]))
            .expect("one root");
        assert_eq!(widened.bounds(), Some((-32, -12)));
        let next = widened
            .plus(&Span::numbers(IntervalRange::constant(4)))
            .expect("an address and a number");
        assert_eq!(next.bounds(), Some((-28, -8)));
        assert_eq!(
            bounds(next.bounded_by(CmpKind::Ne, -8, false)),
            Some((-28, -12))
        );
        assert_eq!(
            bounds(next.bounded_by(CmpKind::Ne, -28, false)),
            Some((-24, -8))
        );
        assert_eq!(
            bounds(next.bounded_by(CmpKind::Ne, -20, false)),
            Some((-28, -8))
        );
        assert_eq!(
            bounds(next.meet(&IntervalRange::new(Some(-27), Some(-13)))),
            Some((-24, -16))
        );
        assert_eq!(next.meet(&IntervalRange::new(Some(-27), Some(-25))), None);
        assert_eq!(next.bounded_by(CmpKind::Eq, -26, false), None);
        assert_eq!(
            next.meet(&IntervalRange::new(Some(-40), Some(0))),
            Some(next)
        );
        // An index two apart scaled by an element of eight steps by sixteen.
        let counted = Span::numbers(IntervalRange::constant(0))
            .join(&Span::numbers(IntervalRange::constant(2)))
            .expect("numbers");
        let stepped = at(-32).stepped(Some(&counted), 8, 0);
        assert_eq!(bounds(stepped), Some((-32, -16)));
        assert_eq!(
            bounds(stepped.and_then(|span| span.bounded_by(CmpKind::Ne, -16, false))),
            Some((-32, -32))
        );
        // Open above, the stride is anchored at the lowest.
        let open = walked.widen(&at(-24), &[]).expect("one root");
        assert_eq!(open.range().max, None);
        assert_eq!(
            bounds(open.meet(&IntervalRange::new(None, Some(-13)))),
            Some((-32, -16))
        );
        // Numbers apart by one know no more than any interval.
        let counter = Span::numbers(IntervalRange::constant(0))
            .join(&Span::numbers(IntervalRange::constant(1)))
            .expect("numbers");
        assert_eq!(counter, Span::numbers(IntervalRange::new(Some(0), Some(1))));
    }

    /// **Spans hull where paths meet and widen where they would grow
    /// again.** Numbers 0 and 1 meet as 0 through 1; a later meeting with 2
    /// keeps the lower bound, which did not move, and opens the upper one.
    /// Offsets under the stack and numbers do not meet: what the one holds
    /// says nothing of the other. The oracle is interval arithmetic.
    #[test]
    fn spans_hull_where_paths_meet_and_widen_where_they_would_grow_again() {
        // A widened bound may stop at a point or a number either side of it.
        assert_eq!(Span::thresholds([10, -2]), [-3, -2, -1, 9, 10, 11]);
        assert_eq!(Span::thresholds([i64::MAX]), [i64::MAX - 1, i64::MAX]);
        let width = PointerSize::Bit64;
        let number = |n: i64| Span::of(&Value::<MockTarget>::Const(ConstValue::I64(n)), width);
        let (zero, one, two) = (number(0), number(1), number(2));
        let joined = zero.zip(one).and_then(|(zero, one)| zero.join(&one));
        assert_eq!(joined.and_then(|span| span.bounds()), Some((0, 1)));
        let widened = joined
            .zip(two)
            .and_then(|(joined, two)| joined.widen(&two, &[]));
        assert_eq!(
            widened,
            Some(Span::numbers(IntervalRange::new(Some(0), None)))
        );
        let stack = Span::of(
            &Value::<MockTarget>::Addr(Address::new(Root::Stack, -8, width)),
            width,
        );
        assert_eq!(
            stack.zip(one).and_then(|(stack, one)| stack.join(&one)),
            None
        );
    }

    /// **A pointer stepped by a counted index lies within the counted
    /// offsets.** Seven bytes from `Stack-7`, one byte a step, for an index
    /// of 0 through 6, lie at `Stack-7` through `Stack-1`; four bytes a step
    /// from `Stack-80` at offsets -80 through -56. The oracle is the address
    /// arithmetic a load performs.
    #[test]
    fn a_pointer_stepped_by_a_counted_index_lies_within_the_counted_offsets() {
        let index = Span::numbers(IntervalRange::bounded(0, 6));
        let base = |offset| Span::offsets(Root::Stack, IntervalRange::constant(offset));
        assert_eq!(
            base(-7)
                .stepped(Some(&index), 1, 0)
                .and_then(|span| span.bounds()),
            Some((-7, -1))
        );
        assert_eq!(
            base(-80)
                .stepped(Some(&index), 4, 0)
                .and_then(|span| span.bounds()),
            Some((-80, -56))
        );
        assert_eq!(index.stepped(Some(&index), 1, 0), None);
        assert_eq!(base(-80).stepped(Some(&base(0)), 1, 0), None);
    }

    /// **A span converts to every width that holds each of its numbers.**
    /// Numbers 0 through 200 read the same as 64 bits as they did, and as
    /// 128 or 9; as 8 bits, 200 is a number a signed byte does not hold, so
    /// the conversion keeps no span. A span of offsets is no number's. The
    /// oracle is the signed range of each width.
    #[test]
    fn a_span_converts_to_every_width_that_holds_each_of_its_numbers() {
        let span = Span::numbers(IntervalRange::new(Some(0), Some(200)));
        for bits in [9, 32, 64, 128] {
            assert_eq!(span.converted(bits), Some(span), "{bits}");
        }
        assert_eq!(span.converted(8), None);
        assert_eq!(span.converted(0), None);
        let most = Span::numbers(IntervalRange::new(Some(0), Some(i64::MAX)));
        assert_eq!(most.converted(64), Some(most));
        assert_eq!(most.converted(63), None);
        let offsets = Span::offsets(Root::Stack, IntervalRange::new(Some(0), Some(1)));
        assert_eq!(offsets.converted(64), None);
    }

    /// **A span keeps only what an operation's width holds.** Numbers -128
    /// through 127 are what an 8-bit operation defines; 128, or an open
    /// bound, is what wrapping makes it no longer say; at 64 bits every
    /// closed span of numbers fits; offsets wrap with no width. The oracle
    /// is two's-complement range.
    #[test]
    fn a_span_keeps_only_what_an_operations_width_holds() {
        let numbers = |low, high| Span::numbers(IntervalRange::new(low, high));
        assert!(numbers(Some(-128), Some(127)).within(8).is_some());
        assert!(numbers(Some(0), Some(128)).within(8).is_none());
        assert!(numbers(Some(-129), Some(0)).within(8).is_none());
        assert!(numbers(Some(0), None).within(32).is_none());
        assert!(numbers(Some(i64::MIN), Some(i64::MAX)).within(64).is_some());
        let offsets = Span::offsets(Root::Stack, IntervalRange::new(Some(-8), None));
        assert_eq!(offsets.within(8), Some(offsets));
    }

    /// **An unsigned bound with its top bit set narrows only by equality.**
    /// A 32-bit value of -2 or -1, compared unsigned, is 0xfffffffe or
    /// 0xffffffff: it equals 0xffffffff where it is -1, and is at most
    /// 0xfffffffe where it is -2, which no interval of signed numbers says;
    /// below a bound of 7 it lies at 0 through 6. The oracle is the
    /// unsigned comparison of each number's pattern.
    #[test]
    fn an_unsigned_bound_with_its_top_bit_set_narrows_only_by_equality() {
        let span = Span::numbers(IntervalRange::new(Some(-2), Some(-1)));
        assert_eq!(
            span.compared(CmpKind::Eq, true, 0xffff_ffff, 32),
            Some(Span::numbers(IntervalRange::constant(-1)))
        );
        assert_eq!(
            span.compared(CmpKind::Le, true, 0xffff_fffe, 32),
            Some(span)
        );
        assert_eq!(
            span.compared(CmpKind::Ne, true, 0xffff_fffe, 32),
            Some(Span::numbers(IntervalRange::constant(-1)))
        );
        let counted = Span::numbers(IntervalRange::new(Some(0), Some(9)));
        assert_eq!(
            counted.compared(CmpKind::Lt, true, 7, 32),
            Some(Span::numbers(IntervalRange::new(Some(0), Some(6))))
        );
    }
}

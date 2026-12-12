//! Vector constants: the bits of a vector value and the lanes they make.
//!
//! A [`VectorConst`] is a vector value by its bits, lane 0 lowest, together
//! with the lane width it is laid out in. The bits are what a register holds;
//! the lanes are how the operation that produced the value reads them. An
//! operation that reads the value at another lane width reshapes it
//! ([`VectorConst::resized`]): a reinterpret is free.
//!
//! The lane semantics of the vector operations are methods here, one per
//! operation family: the lane-wise integer and float arithmetic
//! ([`VectorConst::binary`], [`VectorConst::unary`]), compares, selects,
//! shuffles and permutes, casts, reductions, saturating narrows and the
//! gathered lane bits. Integer lanes compute exactly at their width, up to
//! 128 bits; float lanes compute as [`FloatBits`] does, in round-to-nearest-even
//! and never on a NaN.

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, de, de::SeqAccess, de::Visitor};

use crate::{
    encoder::{ContentWriter, Emit},
    heap::HeapBytes,
    ir::{
        content::ContentSink,
        float::{FloatBits, FloatFormat},
        integer::BitWidth,
        ops::VectorElement,
    },
    target::Target,
};

mod conversions;
mod lanewise;
mod products;
mod reductions;
mod selection;

/// The widest vector a constant holds, in bits: a 16-bit lane index for each
/// byte of an 8192-bit matrix register (an AMX tile, SME's ZA at a 256-bit
/// streaming vector length), which selects lanes of the register.
pub const MAX_VECTOR_BITS: u32 = 16384;

/// The words a constant's bits take at most ([`MAX_VECTOR_BITS`]), the
/// bound a serialized constant's storage is read within.
#[cfg(feature = "serde")]
const MAX_VECTOR_WORDS: usize = MAX_VECTOR_BITS.div_ceil(64) as usize;

/// The widest lane the lane-wise operations compute on, in bits. A vector
/// may be laid out in wider lanes - a whole register typed as one lane - which
/// move, reshape and combine bit by bit, but compute nothing lane by lane.
pub const MAX_LANE_BITS: u32 = 128;

/// A vector constant: `lanes` lanes of `lane_bits` bits each, lane 0 in the
/// lowest bits.
///
/// Equality and hashing are by shape and bits: two constants of one bit
/// pattern laid out in different lanes differ, as the values two different
/// vector types hold do.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct VectorConst {
    /// The shape, then the bits: word 0 holds the lane width in its low 32
    /// bits and the lane count in its high 32, and the words after it the
    /// bits, the lowest first, those above the vector clear. One allocation
    /// keeps a vector [`crate::ir::ConstValue`] as small as a scalar one.
    #[cfg_attr(feature = "serde", serde(deserialize_with = "deserialize_words"))]
    words: Box<[u64]>,
}

impl HeapBytes for VectorConst {
    fn heap_bytes(&self) -> usize {
        let Self { words } = self;
        words.heap_bytes()
    }
}

/// Reads only the shape's exact bounded storage, rejecting noncanonical bits.
#[cfg(feature = "serde")]
fn deserialize_words<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Box<[u64]>, D::Error> {
    deserializer.deserialize_seq(VectorWords)
}

/// A fixed-size decoding buffer; no serialized length can reserve heap storage.
#[cfg(feature = "serde")]
struct VectorWords;

#[cfg(feature = "serde")]
impl<'de> Visitor<'de> for VectorWords {
    type Value = Box<[u64]>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a shape word and its exact vector bits, at most {MAX_VECTOR_BITS} bits"
        )
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut source: A) -> Result<Self::Value, A::Error> {
        let header: u64 = source
            .next_element()?
            .ok_or_else(|| de::Error::custom("missing vector shape"))?;
        let lane_bits = u32::try_from(header & u64::from(u32::MAX)).unwrap_or(0);
        let lanes = u32::try_from(header >> 32).unwrap_or(0);
        let bits = lane_bits
            .checked_mul(lanes)
            .filter(|bits| *bits != 0 && *bits <= MAX_VECTOR_BITS)
            .ok_or_else(|| de::Error::custom("invalid vector shape"))?;
        let count = usize::try_from(bits.div_ceil(64))
            .ok()
            .and_then(|limbs| limbs.checked_add(1))
            .ok_or_else(|| de::Error::custom("invalid vector storage length"))?;
        // One shape word and at most the bound's data words, independent of
        // a size hint.
        let mut storage = [0u64; MAX_VECTOR_WORDS + 1];
        let words = storage
            .get_mut(..count)
            .ok_or_else(|| de::Error::custom("vector storage exceeds its bound"))?;
        for (index, word) in words.iter_mut().enumerate() {
            *word = if index == 0 {
                header
            } else {
                source
                    .next_element()?
                    .ok_or_else(|| de::Error::custom("incomplete vector storage"))?
            };
        }
        if source.next_element::<u64>()?.is_some() {
            return Err(de::Error::custom("excess vector storage"));
        }
        let used = bits % 64;
        if used != 0 && words.last().is_some_and(|last| last >> used != 0) {
            return Err(de::Error::custom("nonzero unused vector bits"));
        }
        Ok(Box::from(words as &[u64]))
    }
}

/// The two's-complement reading of the low `bits` of `value`, `bits` from 1
/// to 128.
const fn signed_of(value: u128, bits: u32) -> i128 {
    let shift = 128u32.saturating_sub(bits);
    (value << shift).cast_signed() >> shift
}

/// The least and greatest values a lane `bits` wide holds, read signed or
/// unsigned, `bits` from 1 to 127.
fn lane_range(bits: u32, signed: bool) -> Option<(i128, i128)> {
    let half = 1i128.checked_shl(bits.checked_sub(1)?)?;
    Some(if signed {
        (half.wrapping_neg(), half.wrapping_sub(1))
    } else {
        (0, half.checked_mul(2)?.wrapping_sub(1))
    })
}

impl VectorConst {
    /// Whether the lanes an operation of `element` computes on are each a
    /// number, finite and not a NaN, read as its floats: lane 0 alone of a
    /// scalar element, which keeps the others as they are.
    fn numbers_as(&self, element: VectorElement) -> bool {
        let bits = if element.bits == 0 {
            self.lane_bits()
        } else {
            element.bits
        };
        let Some((format, vector)) = element.kind.float_format(bits).zip(self.relaned(bits)) else {
            return false;
        };
        let lanes = if element.scalar { 1 } else { vector.lanes() };
        (0..lanes).all(|index| Self::number_as_format(format, vector.lane(index)))
    }

    /// Whether `bits` of `format` is a number, finite and not a NaN.
    fn number_as_format(format: FloatFormat, bits: u128) -> bool {
        FloatBits::new(format, bits).is_some_and(FloatBits::is_finite)
    }

    /// Returns the vector of `lanes` zero lanes `lane_bits` wide; `None` for no
    /// lanes, a lane narrower than a bit, or a vector wider than
    /// [`MAX_VECTOR_BITS`].
    #[must_use]
    pub fn zeroed(lane_bits: u32, lanes: u32) -> Option<Self> {
        let bits = lane_bits.checked_mul(lanes)?;
        if lane_bits == 0 || lanes == 0 || bits > MAX_VECTOR_BITS {
            return None;
        }
        let limbs = usize::try_from(bits.div_ceil(64)).ok()?;
        let mut words = vec![0; limbs.checked_add(1)?];
        if let Some(header) = words.first_mut() {
            *header = u64::from(lane_bits) | u64::from(lanes) << 32;
        }
        Some(Self {
            words: words.into_boxed_slice(),
        })
    }

    /// Returns the vector of the lanes `values` gives, lane 0 first, each
    /// `lane_bits` wide and cut to that width; `None` where [`Self::zeroed`]
    /// gives none for their count. Reads at most one lane beyond the widest
    /// admitted shape; size hints cannot reserve an unbounded temporary buffer.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use analyssa::ir::lanes::VectorConst;
    ///
    /// let vector = VectorConst::from_lanes(16, [1, 2, 0x1_0003]).unwrap();
    /// assert_eq!(vector.lane(2), 3);
    /// assert_eq!(vector.bits(), 48);
    /// ```
    pub fn from_lanes(lane_bits: u32, values: impl IntoIterator<Item = u128>) -> Option<Self> {
        let maximum = usize::try_from(MAX_VECTOR_BITS.checked_div(lane_bits)?).ok()?;
        if maximum == 0 {
            return None;
        }
        // One excess lane establishes refusal without consuming an unbounded source.
        let values: Vec<u128> = values.into_iter().take(maximum.saturating_add(1)).collect();
        let mut vector = Self::zeroed(lane_bits, u32::try_from(values.len()).ok()?)?;
        for (index, value) in (0u32..).zip(values) {
            vector.set_lane(index, value);
        }
        Some(vector)
    }

    /// Returns `lanes` lanes `lane_bits` wide, each `value` cut to that width.
    #[must_use]
    pub fn splat(lane_bits: u32, lanes: u32, value: u128) -> Option<Self> {
        let mut vector = Self::zeroed(lane_bits, lanes)?;
        for index in 0..lanes {
            vector.set_lane(index, value);
        }
        Some(vector)
    }

    /// Returns the shape word.
    fn header(&self) -> u64 {
        self.words.first().copied().unwrap_or(0)
    }

    /// Returns the bits, in limbs, the lowest first.
    fn limbs(&self) -> &[u64] {
        self.words.get(1..).unwrap_or_default()
    }

    /// Returns the bits, in limbs, for writing.
    fn limbs_mut(&mut self) -> &mut [u64] {
        self.words.get_mut(1..).unwrap_or_default()
    }

    /// Returns the width of one lane, in bits.
    #[must_use]
    pub fn lane_bits(&self) -> u32 {
        u32::try_from(self.header() & u64::from(u32::MAX)).unwrap_or(0)
    }

    /// Returns the number of lanes.
    #[must_use]
    pub fn lanes(&self) -> u32 {
        u32::try_from(self.header() >> 32).unwrap_or(0)
    }

    /// Returns the width of the vector, in bits.
    #[must_use]
    pub fn bits(&self) -> u32 {
        self.lane_bits().saturating_mul(self.lanes())
    }

    /// Returns the vector where its lanes are narrow enough to compute on
    /// ([`MAX_LANE_BITS`]).
    fn computable(&self) -> Option<&Self> {
        (self.lane_bits() <= MAX_LANE_BITS).then_some(self)
    }

    /// Returns the `width` bits starting at bit `start`, `width` up to 128; the
    /// bits above the vector read as zero.
    #[must_use]
    pub fn bits_at(&self, start: u32, width: u32) -> u128 {
        let limb = |index: u32| -> u128 {
            usize::try_from(index)
                .ok()
                .and_then(|index| self.limbs().get(index))
                .map_or(0, |limb| u128::from(*limb))
        };
        let (first, offset) = (start / 64, start % 64);
        // Three limbs cover any 128 bits that start inside the first.
        let window = limb(first) | limb(first.saturating_add(1)) << 64;
        let high = limb(first.saturating_add(2));
        let value =
            (window >> offset) | high.checked_shl(128u32.saturating_sub(offset)).unwrap_or(0);
        BitWidth::new(width).low_bits_u128(value)
    }

    /// Writes the low `width` bits of `value` at bit `start`, `width` up to
    /// 128; bits past the vector are dropped.
    fn set_bits(&mut self, start: u32, width: u32, value: u128) {
        let value = BitWidth::new(width).low_bits_u128(value);
        for bit in 0..width.min(128) {
            let at = start.saturating_add(bit);
            if at >= self.bits() {
                break;
            }
            let (Ok(limb), offset) = (usize::try_from(at / 64), at % 64) else {
                break;
            };
            if let Some(limb) = self.limbs_mut().get_mut(limb) {
                let mask = 1u64 << offset;
                if (value >> bit) & 1 == 1 {
                    *limb |= mask;
                } else {
                    *limb &= !mask;
                }
            }
        }
    }

    /// Returns lane `index`, unsigned; zero for a lane past the vector, and
    /// the low [`MAX_LANE_BITS`] of a wider lane.
    #[must_use]
    pub fn lane(&self, index: u32) -> u128 {
        if index >= self.lanes() {
            return 0;
        }
        self.bits_at(index.saturating_mul(self.lane_bits()), self.lane_bits())
    }

    /// Returns lane `index` read as a two's-complement integer.
    #[must_use]
    pub fn signed_lane(&self, index: u32) -> i128 {
        signed_of(self.lane(index), self.lane_bits())
    }

    /// Returns lane `index` read signed or unsigned, as `signed` says; `None`
    /// for an unsigned lane 128 bits wide past what an `i128` holds.
    fn read_lane(&self, index: u32, signed: bool) -> Option<i128> {
        if signed {
            Some(self.signed_lane(index))
        } else {
            i128::try_from(self.lane(index)).ok()
        }
    }

    /// Returns lane `index` as a float of `format`, `None` where the lanes are
    /// not that wide.
    fn float_lane(&self, index: u32, format: FloatFormat) -> Option<FloatBits> {
        (format.bits() == self.lane_bits())
            .then(|| FloatBits::new(format, self.lane(index)))
            .flatten()
    }

    /// Sets lane `index` to the low lane bits of `value`.
    fn set_lane(&mut self, index: u32, value: u128) {
        if index < self.lanes() {
            self.set_bits(
                index.saturating_mul(self.lane_bits()),
                self.lane_bits(),
                value,
            );
        }
    }

    /// Returns the vector with lane `index` replaced by `value`; `None` for a
    /// lane past the vector.
    #[must_use]
    pub fn with_lane(&self, index: u32, value: u128) -> Option<Self> {
        if index >= self.computable()?.lanes() {
            return None;
        }
        let mut vector = self.clone();
        vector.set_lane(index, value);
        Some(vector)
    }

    /// Returns the lanes, lane 0 first.
    pub fn lane_values(&self) -> impl Iterator<Item = u128> + '_ {
        (0..self.lanes()).map(|index| self.lane(index))
    }

    /// Returns the same bits laid out as `lanes` lanes `lane_bits` wide: cut
    /// where the new shape is narrower, zero above the old bits where it is
    /// wider.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use analyssa::ir::lanes::VectorConst;
    ///
    /// let words = VectorConst::from_lanes(32, [0x0403_0201, 0x0807_0605]).unwrap();
    /// let bytes = words.resized(8, 8).unwrap();
    /// assert_eq!(bytes.lane(5), 6);
    /// ```
    #[must_use]
    pub fn resized(&self, lane_bits: u32, lanes: u32) -> Option<Self> {
        let mut vector = Self::zeroed(lane_bits, lanes)?;
        let copied = vector.bits().min(self.bits());
        let mut start = 0u32;
        while start < copied {
            let width = copied.saturating_sub(start).min(64);
            vector.set_bits(start, width, self.bits_at(start, width));
            start = start.saturating_add(64);
        }
        Some(vector)
    }

    /// Returns a bit slice in the requested lane layout, zeroing bits outside
    /// the source. The offset is unsigned and measured in bits.
    ///
    /// Returns `None` for an invalid or oversized destination shape.
    #[must_use]
    pub fn slice_bits(&self, offset: u64, lane_bits: u32, lanes: u32) -> Option<Self> {
        let mut result = Self::zeroed(lane_bits, lanes)?;
        for at in (0..result.bits()).step_by(128) {
            let value = offset
                .checked_add(u64::from(at))
                .and_then(|start| u32::try_from(start).ok())
                .map_or(0, |start| self.bits_at(start, 128));
            result.set_bits(at, 128, value);
        }
        Some(result)
    }

    /// Returns these bits with `value` inserted at the unsigned bit offset.
    ///
    /// Bits outside this vector are discarded, and every other bit and the
    /// original lane layout are preserved.
    #[must_use]
    pub fn insert_bits(&self, offset: u64, value: &Self) -> Self {
        let mut result = self.clone();
        let Ok(offset) = u32::try_from(offset) else {
            return result;
        };
        for at in (0..value.bits()).step_by(128) {
            let Some(start) = offset.checked_add(at).filter(|start| *start < self.bits()) else {
                break;
            };
            let width = value.bits().saturating_sub(at).min(128);
            result.set_bits(start, width, value.bits_at(at, width));
        }
        result
    }

    /// Returns the concatenated parts in the requested lane layout, with the
    /// first part in the low bits.
    ///
    /// Returns `None` for no parts, an invalid destination shape, or a result
    /// width different from the sum of the part widths.
    #[must_use]
    pub fn concatenate(parts: &[Self], lane_bits: u32, lanes: u32) -> Option<Self> {
        if parts.is_empty() {
            return None;
        }
        let bits = parts
            .iter()
            .try_fold(0u32, |sum, part| sum.checked_add(part.bits()))?;
        let mut result = Self::zeroed(lane_bits, lanes)?;
        if result.bits() != bits {
            return None;
        }
        let mut offset = 0u32;
        for part in parts {
            for at in (0..part.bits()).step_by(128) {
                let width = part.bits().saturating_sub(at).min(128);
                result.set_bits(offset.saturating_add(at), width, part.bits_at(at, width));
            }
            offset = offset.checked_add(part.bits())?;
        }
        Some(result)
    }

    /// Returns the same bits laid out in lanes `lane_bits` wide, `None` where
    /// the vector is no whole number of them.
    #[must_use]
    pub fn relaned(&self, lane_bits: u32) -> Option<Self> {
        if lane_bits == 0 || !self.bits().is_multiple_of(lane_bits) {
            return None;
        }
        self.resized(lane_bits, self.bits().checked_div(lane_bits)?)
    }

    /// Returns whether every bit is clear.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.limbs().iter().all(|limb| *limb == 0)
    }

    /// Returns whether every bit is set.
    #[must_use]
    pub fn is_all_ones(&self) -> bool {
        let bits = self.bits();
        self.limbs().iter().enumerate().all(|(at, limb)| {
            let used =
                bits.saturating_sub(u32::try_from(at).unwrap_or(u32::MAX).saturating_mul(64));
            let ones = BitWidth::new(used).mask();
            *limb == ones
        })
    }

    /// Returns the lanes `f` maps each lane to, the lane width unchanged; `None`
    /// where `f` gives none for a lane.
    fn map(&self, f: impl Fn(u128) -> Option<u128>) -> Option<Self> {
        let lanes = self.lane_values().map(f).collect::<Option<Vec<_>>>()?;
        Self::from_lanes(self.lane_bits(), lanes)
    }

    /// Returns the bits `f` combines the bits of `self` and `other` into,
    /// limb by limb; `None` where the two differ in width.
    fn bitwise(&self, other: &Self, f: impl Fn(u64, u64) -> u64) -> Option<Self> {
        if self.bits() != other.bits() {
            return None;
        }
        let mut vector = self.clone();
        for (limb, other) in vector.limbs_mut().iter_mut().zip(other.limbs().iter()) {
            *limb = f(*limb, *other);
        }
        vector.clear_above();
        Some(vector)
    }

    /// Clears the bits of the last limb above the vector.
    fn clear_above(&mut self) {
        let used = self.bits() % 64;
        if used != 0
            && let Some(last) = self.limbs_mut().last_mut()
        {
            *last &= BitWidth::new(used).mask();
        }
    }

    /// Returns the bitwise and of two vectors of one width.
    #[must_use]
    pub fn and(&self, other: &Self) -> Option<Self> {
        self.bitwise(other, |a, b| a & b)
    }

    /// Returns the bitwise or of two vectors of one width.
    #[must_use]
    pub fn or(&self, other: &Self) -> Option<Self> {
        self.bitwise(other, |a, b| a | b)
    }

    /// Returns the bitwise exclusive or of two vectors of one width.
    #[must_use]
    pub fn xor(&self, other: &Self) -> Option<Self> {
        self.bitwise(other, |a, b| a ^ b)
    }

    /// Returns every bit inverted.
    #[must_use]
    pub fn not(&self) -> Self {
        let mut vector = self.clone();
        for limb in vector.limbs_mut().iter_mut() {
            *limb = !*limb;
        }
        vector.clear_above();
        vector
    }
}

/// The lanes in order, lane 0 first: `<1, 2, 3, 4>` for four lanes.
impl fmt::Display for VectorConst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<")?;
        for (index, lane) in self.lane_values().enumerate() {
            if index > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{lane:#x}")?;
        }
        write!(f, ">")
    }
}

/// The shape and the lanes: `VectorConst(32x4 <0x1, 0x2, 0x3, 0x4>)`.
impl fmt::Debug for VectorConst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VectorConst({}x{} {self})",
            self.lane_bits(),
            self.lanes()
        )
    }
}

impl<T: Target> Emit<T> for VectorConst {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self { words } = self;
        Emit::emit(words, writer)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;

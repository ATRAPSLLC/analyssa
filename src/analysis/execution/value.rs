//! What static execution knows about one value.
//!
//! A value is a constant, an address, partial scalar integer bits, or unknown.
//! Partial bits retain their declared width and possible stack provenance;
//! signedness comes from the register layout when a result becomes concrete.
//! An address is a [`Root`] plus
//! a byte offset, and the root says which space the offset is measured in: two
//! addresses under one root are equal exactly when their offsets are, and two
//! under different roots are compared by what the roots may share.
//!
//! A value the execution cannot compute but can still *name* - a parameter, a
//! register live on entry, what an unmodelled call returns - is an address
//! under an [`Root::Opaque`] root of its own. It may be an integer or a
//! pointer; either way `p + 1` stays one byte past `p`, and a store through `p`
//! lands somewhere the execution can name even though it cannot say where that
//! is. [`Value::Unknown`] is what is left when even that identity is lost, such
//! as the join of two different values.

use std::ops::RangeInclusive;

pub use crate::model::{Address, Root};
use crate::{
    analysis::{
        consts::{Machine, OperandLayout},
        execution::{
            integer::PartialInteger,
            renaming::{Rename, Renaming},
        },
    },
    ir::{integer::IntegerBits, value::ConstValue},
    pointer::PointerSize,
    target::Target,
};

/// What the execution knows about one value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value<T: Target> {
    /// A constant.
    Const(ConstValue<T>),
    /// An address - which is also what a value the execution names but cannot
    /// compute is, rooted at itself.
    Addr(Address),
    /// An address under this root at an offset the execution does not know:
    /// two paths held addresses under it that differ, or one such address
    /// and null, or numbers as wide as a pointer, which as addresses lie
    /// under the root the program's numbers name.
    ///
    /// It names no identity, so two such values are not known equal, and
    /// every use answers what it would of the root at every offset, the one
    /// at null included: a store through it may write any byte under the
    /// root, and none under a root the root cannot alias, or fault.
    Within {
        /// The root every address it may be lies under.
        root: Root,
        /// Target width governing arithmetic under the root.
        width: PointerSize,
    },
    /// Unknown bits derived from a stack address.
    ///
    /// Publication or use as a pointer may expose private stack storage even
    /// when arithmetic lost its exact offset or pointer-width conversion.
    StackDerived,
    /// Partial scalar integer facts, preserving width and possible stack provenance.
    ///
    /// The register layout supplies signedness when these facts become concrete.
    /// Common masks use inline windows; wider patterns share immutable storage.
    Integer(PartialInteger),
    /// Nothing, not even an identity.
    Unknown,
}

impl<T: Target> Value<T> {
    /// Constructs partial integer facts with their declared width and stack provenance.
    ///
    /// Known positions spanning at most 64 bits use an inline window. Other
    /// patterns use shared immutable storage, with no loss of known positions.
    /// Even fully known bits remain [`Self::Integer`]: creating a typed constant
    /// also requires the register's signed representation.
    ///
    /// # Arguments
    ///
    /// * `bits` - Validated zero and one masks with a width from one through 128.
    /// * `stack_derived` - Whether these bits may derive from private stack storage.
    ///   Set this when an operation loses a stack address's exact identity; known
    ///   bits alone do not prove that the value cannot expose that storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use analyssa::{analysis::execution::Value, ir::integer::IntegerBits, testing::MockTarget};
    /// let bits = IntegerBits::new(8, 0xf0, 1).unwrap();
    /// let value = Value::<MockTarget>::partial_integer(bits, false);
    /// assert_eq!(value.integer_bits(), Some(bits));
    /// assert!(value.constant().is_none());
    /// let stack_value = Value::<MockTarget>::partial_integer(bits, true);
    /// assert!(stack_value.may_reference_stack());
    /// ```
    #[must_use]
    pub fn partial_integer(bits: IntegerBits, stack_derived: bool) -> Self {
        PartialInteger::new(bits, stack_derived).map_or(Self::Unknown, Self::Integer)
    }

    /// Constructs the partial facts of a number computed from numbers alone
    /// ([`PartialInteger::of_numbers`]): used as an address, it lies under
    /// the root the program's numbers name, as a constant does.
    ///
    /// # Examples
    ///
    /// ```
    /// use analyssa::{analysis::execution::Value, ir::integer::IntegerBits, testing::MockTarget};
    /// let bits = IntegerBits::new(64, 0xffff_ffff_ffff_0000, 0x2000).unwrap();
    /// let value = Value::<MockTarget>::numeric_integer(bits);
    /// assert!(value.of_numbers_alone());
    /// assert!(!Value::<MockTarget>::partial_integer(bits, false).of_numbers_alone());
    /// ```
    #[must_use]
    pub fn numeric_integer(bits: IntegerBits) -> Self {
        PartialInteger::of_numbers(bits).map_or(Self::Unknown, Self::Integer)
    }

    /// Constructs partial facts `bits` of what `source` holds, with its
    /// provenance: the stack's where it may hold a stack address, numbers
    /// alone where it is a number computed from them.
    #[must_use]
    pub fn integer_like(bits: IntegerBits, source: &Self) -> Self {
        if source.of_numbers_alone() {
            Self::numeric_integer(bits)
        } else {
            Self::partial_integer(bits, source.may_reference_stack())
        }
    }

    /// Whether every number this value may be was computed from numbers
    /// alone: a constant, or partial facts of one ([`Self::numeric_integer`]).
    #[must_use]
    pub const fn of_numbers_alone(&self) -> bool {
        match self {
            Self::Const(_) => true,
            Self::Integer(bits) => bits.of_numbers_alone(),
            Self::Addr(_) | Self::Within { .. } | Self::StackDerived | Self::Unknown => false,
        }
    }

    /// Returns partial integer facts without allocating or resolving host types.
    ///
    /// Constants and addresses return `None`; reading their bits requires an
    /// attested numeric layout and the machine's pointer width.
    #[must_use]
    pub fn integer_bits(&self) -> Option<IntegerBits> {
        match self {
            Self::Integer(bits) => bits.bits(),
            _ => None,
        }
    }

    /// What is known of this value's bits read at `layout`: a number's known
    /// bits, a constant's whole, and an address's low bits where its root's
    /// alignment fixes them, as `low_bits` reads them at a width.
    #[must_use]
    pub fn known_bits(
        &self,
        layout: OperandLayout,
        machine: Machine,
        low_bits: impl Fn(Address, u32) -> Option<IntegerBits>,
    ) -> Option<IntegerBits> {
        match self {
            Self::Integer(_) => self.integer_bits(),
            Self::Const(constant) => machine.constant_integer_bits(constant, layout),
            Self::Addr(address) => low_bits(
                *address,
                layout
                    .scalar_integer()
                    .map_or(address.pointer_size().bits(), |integer| integer.bits()),
            ),
            _ => None,
        }
    }

    /// Returns owned constant payload bytes copied with this value.
    pub fn owned_bytes(&self) -> usize {
        match self {
            Self::Const(value) => value.payload_bytes(),
            _ => 0,
        }
    }

    /// Moves the constant out of this value without cloning its payload.
    #[must_use]
    pub fn into_constant(self) -> Option<ConstValue<T>> {
        match self {
            Self::Const(value) => Some(value),
            _ => None,
        }
    }

    /// Returns the constant, when this is one.
    #[must_use]
    pub const fn constant(&self) -> Option<&ConstValue<T>> {
        match self {
            Self::Const(value) => Some(value),
            Self::Addr(_)
            | Self::Within { .. }
            | Self::Integer(_)
            | Self::StackDerived
            | Self::Unknown => None,
        }
    }

    /// Returns the address, when this is one.
    #[must_use]
    pub const fn address(&self) -> Option<Address> {
        match self {
            Self::Addr(address) => Some(*address),
            Self::Const(_)
            | Self::Within { .. }
            | Self::Integer(_)
            | Self::StackDerived
            | Self::Unknown => None,
        }
    }

    /// Returns the constant as a signed integer, when it is an integer.
    #[must_use]
    pub fn integer(&self) -> Option<i64> {
        self.constant().and_then(ConstValue::as_i64)
    }

    /// Returns the constant as an unsigned count at `ptr_size`, when it is an
    /// integer: a signed one reads as its two's-complement bits at that width.
    #[must_use]
    pub fn native_count(&self, ptr_size: PointerSize) -> Option<u128> {
        let value = self.constant()?;
        let bits = if value.is_signed() {
            value.as_i64().map(|value| value as u128)?
        } else {
            value.as_u64().map(u128::from)?
        };
        Some(ptr_size.mask_unsigned_128(bits))
    }

    /// Returns whether these bits may identify private stack storage.
    #[must_use]
    pub const fn may_reference_stack(&self) -> bool {
        matches!(self, Self::StackDerived)
            || matches!(self, Self::Integer(bits) if bits.may_reference_stack())
            || matches!(self, Self::Addr(address) if address.root().may_reference_stack())
            || matches!(self, Self::Within { root, .. } if root.may_reference_stack())
    }

    /// The heap object every address this value may be lies in, where it is
    /// an address under a heap root.
    #[must_use]
    pub fn heap_root(&self) -> Option<Root> {
        self.region()
            .map(|(root, _)| root)
            .filter(|root| matches!(root, Root::Heap(_)))
    }

    /// Whether this value is null at the pointer width `width`: the integer
    /// constant zero as wide as a pointer of that width.
    #[must_use]
    pub fn is_null_at(&self, width: PointerSize) -> bool {
        matches!(self, Self::Const(constant)
            if constant.is_zero() && constant.bit_width(width) == Some(width.bits()))
    }

    /// The root every address this value may be lies under, and the width
    /// governing arithmetic under it, where one does.
    #[must_use]
    pub const fn region(&self) -> Option<(Root, PointerSize)> {
        match self {
            Self::Addr(address) => Some((address.root(), address.pointer_size())),
            Self::Within { root, width } => Some((*root, *width)),
            Self::Const(_) | Self::Integer(_) | Self::StackDerived | Self::Unknown => None,
        }
    }

    /// The least and the greatest number this value may be at the pointer
    /// width `ptr_size`: an integer constant's own, and the span the known
    /// bits of a pointer-wide partial integer allow. `None` for anything
    /// else, and for bits that may be a stack address's.
    #[must_use]
    pub fn numeric_span(&self, ptr_size: PointerSize) -> Option<(u64, u64)> {
        match self {
            Self::Const(constant) if constant.is_integer() => {
                let number =
                    u64::try_from(constant.scalar_pattern_at_width(ptr_size.bits(), ptr_size)?)
                        .ok()?;
                Some((number, number))
            }
            Self::Integer(_) if !self.may_reference_stack() => {
                let bits = self
                    .integer_bits()
                    .filter(|bits| bits.width() == ptr_size.bits())?;
                Some((
                    u64::try_from(bits.ones()).ok()?,
                    u64::try_from(bits.possibly_set()).ok()?,
                ))
            }
            _ => None,
        }
    }

    /// Whether every number this value may be at the pointer width
    /// `ptr_size` ([`Self::numeric_span`]) lies in one of `ranges`.
    #[must_use]
    pub fn lies_within(&self, ranges: &[RangeInclusive<u64>], ptr_size: PointerSize) -> bool {
        self.numeric_span(ptr_size)
            .is_some_and(|(least, greatest)| {
                ranges
                    .iter()
                    .any(|range| *range.start() <= least && greatest <= *range.end())
            })
    }

    /// Returns `true` when nothing is known.
    #[must_use]
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Returns facts that hold on both paths.
    ///
    /// Equal constants and addresses retain their value. Addresses under one
    /// root at one width that differ, or one of them and null at that width
    /// (a pointer a path left null and another set), become that root at an
    /// unknown offset ([`Self::Within`]), which may be the one at null. Partial scalar integers retain the zero and one
    /// positions shared at the same width. Other disagreements become
    /// [`Self::StackDerived`] when either path may contain a private stack
    /// address, or [`Self::Unknown`] otherwise.
    ///
    /// # Arguments
    ///
    /// * `other` - The value on the other path.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        if let (Some(left), Some(right)) = (self.integer_bits(), other.integer_bits())
            && let Some(bits) = left.join(right)
        {
            if left == right {
                // The bits of either, with the provenance neither excludes:
                // the stack's where either may hold it, numbers alone only
                // where both are.
                let source = if self.may_reference_stack() || !self.of_numbers_alone() {
                    self
                } else {
                    other
                };
                return source.clone();
            }
            if self.of_numbers_alone() && other.of_numbers_alone() {
                return Self::numeric_integer(bits);
            }
            return Self::partial_integer(
                bits,
                self.may_reference_stack() || other.may_reference_stack(),
            );
        }
        if self == other {
            self.clone()
        } else if let Some((root, width)) = self
            .region()
            .filter(|region| other.region() == Some(*region) || other.is_null_at(region.1))
            .or_else(|| other.region().filter(|region| self.is_null_at(region.1)))
        {
            Self::Within { root, width }
        } else if self.may_reference_stack() || other.may_reference_stack() {
            Self::StackDerived
        } else {
            Self::Unknown
        }
    }

    /// Returns whether the byte count performs no memory access.
    #[must_use]
    pub fn is_zero_count(&self) -> bool {
        self.constant().and_then(ConstValue::as_u64) == Some(0)
    }

    /// Returns a condition's truth when its bits or a successful allocation establish it.
    #[must_use]
    pub fn truth(&self) -> Option<bool> {
        match self {
            Value::Const(constant) => constant.as_bool(),
            Value::Addr(address) => address.never_null().then_some(true),
            // A bit known set makes it true; one known whole is a constant.
            Value::Integer(_) => self
                .integer_bits()
                .and_then(|bits| (bits.ones() != 0).then_some(true)),
            // An offset the execution does not know may be the one at null.
            Value::Within { .. } | Value::StackDerived | Value::Unknown => None,
        }
    }

    /// The least and greatest unsigned values an integer's known bits allow,
    /// where its sign bit is known clear: an offset that cannot be negative.
    #[must_use]
    pub fn non_negative_bounds(&self) -> Option<(u64, u64)> {
        let bits = self.integer_bits()?;
        let sign = 1u128.checked_shl(bits.width().checked_sub(1)?)?;
        if bits.possibly_set() & sign != 0 {
            return None;
        }
        Some((
            u64::try_from(bits.ones()).ok()?,
            u64::try_from(bits.possibly_set()).ok()?,
        ))
    }
}

impl Rename for Root {
    fn rename(&mut self, renaming: &mut Renaming) {
        match self {
            Self::Symbol | Self::Number | Self::Stack => {}
            Self::StackFrame(activation) => renaming.activation(activation),
            Self::Heap(block) => renaming.heap(block),
            Self::StackDerived {
                activation,
                value: _,
                run,
            }
            | Self::Opaque {
                activation,
                value: _,
                run,
            } => {
                // Run zero, a value no instruction defines, is older than
                // every mark, so no renamed run lands on it.
                renaming.activation(activation);
                renaming.run(run);
            }
            Self::StackAligned {
                frame,
                at: _,
                bits: _,
            } => {
                if let Some(activation) = frame {
                    renaming.activation(activation);
                }
            }
        }
    }
}

impl Rename for Address {
    fn rename(&mut self, renaming: &mut Renaming) {
        let mut root = self.root();
        root.rename(renaming);
        *self = Self::new(root, self.offset(), self.pointer_size());
    }
}

impl<T: Target> Value<T> {
    /// Returns `true` when `self` and `other` agree on every part that a
    /// renaming of roots leaves unchanged (variant, constant/integer payload,
    /// address offset and width, or `Within` width).
    #[must_use]
    pub fn same_renaming_shape(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Addr(left), Self::Addr(right)) => {
                left.offset() == right.offset() && left.pointer_size() == right.pointer_size()
            }
            (Self::Within { width: left, .. }, Self::Within { width: right, .. }) => left == right,
            (Self::Const(left), Self::Const(right)) => left == right,
            (Self::StackDerived, Self::StackDerived) | (Self::Unknown, Self::Unknown) => true,
            (Self::Integer(left), Self::Integer(right)) => left == right,
            _ => false,
        }
    }
}

impl<T: Target> Rename for Value<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        match self {
            Self::Addr(address) => address.rename(renaming),
            Self::Within { root, width: _ } => root.rename(renaming),
            Self::Const(_) | Self::StackDerived | Self::Integer(_) | Self::Unknown => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{value::DecryptedArrayData, variable::SsaVarId},
        testing::MockTarget,
    };

    fn owned_payloads() -> Vec<Value<MockTarget>> {
        vec![
            Value::Const(ConstValue::DecryptedString("x".repeat(4096).into())),
            Value::Const(ConstValue::DecryptedString("aé中𐍈".repeat(512).into())),
            Value::Const(ConstValue::DecryptedArray(Box::new(DecryptedArrayData {
                data: (0..4096).map(|index| index as u8).collect(),
                element_type_ref: 17,
                element_size: 4,
            }))),
        ]
    }

    /// Array metadata and every byte take part in agreement; different kinds disagree.
    #[test]
    fn payload_agreement_checks_metadata_lengths_and_tail_bytes() {
        for value in owned_payloads() {
            assert_ne!(value, Value::Unknown);
            let mut different = value.clone();
            match &mut different {
                Value::Const(ConstValue::DecryptedString(text)) => {
                    *text = format!("{text}!").into()
                }
                Value::Const(ConstValue::DecryptedArray(array)) => {
                    *array.data.last_mut().unwrap() ^= 1
                }
                _ => unreachable!(),
            }
            assert_ne!(value, different);
            assert!(value.join(&different).is_unknown());
        }
        let array =
            Value::<MockTarget>::Const(ConstValue::DecryptedArray(Box::new(DecryptedArrayData {
                data: vec![1, 2, 3],
                element_type_ref: 17,
                element_size: 1,
            })));
        for metadata in 0..2 {
            let mut changed = array.clone();
            if let Value::Const(ConstValue::DecryptedArray(value)) = &mut changed {
                if metadata == 0 {
                    value.element_type_ref = 18;
                } else {
                    value.element_size = 2;
                }
            }
            assert_ne!(array, changed);
        }
    }

    /// Every coordinate uses the target width while retaining its signedness.
    #[test]
    fn every_address_uses_the_target_width() {
        let top = Address::new(Root::Symbol, 0xffff_ffff, PointerSize::Bit32);
        assert_eq!(
            top.moved(1, PointerSize::Bit32).map(Address::offset),
            Some(0)
        );
        let stack = Address::new(Root::Stack, 0, PointerSize::Bit32);
        assert_eq!(
            stack.moved(-8, PointerSize::Bit32).map(Address::offset),
            Some(-8)
        );
    }

    /// A distance is only defined under one root.
    #[test]
    fn distance_needs_one_root() {
        let p = Address::new(Root::Stack, -40, PointerSize::Bit64);
        let q = p.moved(12, PointerSize::Bit64).unwrap_or(p);
        assert_eq!(q.distance_from(p), Some(12));
        let image = Address::new(Root::Symbol, -28, PointerSize::Bit64);
        assert_eq!(image.distance_from(p), None);
    }

    /// Two paths agree only on a value both hold.
    #[test]
    fn join_keeps_only_agreement() {
        let one = Value::<MockTarget>::Const(ConstValue::I32(1));
        let two = Value::<MockTarget>::Const(ConstValue::I32(2));
        assert_eq!(one.join(&one), one);
        assert_eq!(one.join(&two), Value::Unknown);
        assert_eq!(one.join(&Value::Unknown), Value::Unknown);
    }

    /// Two addresses under one root at one width join as that root at an
    /// offset nobody knows, under every root, and stay so joined with
    /// either; under different roots or widths they keep only the stack
    /// provenance either may carry.
    #[test]
    fn addresses_under_one_root_join_within_it() {
        let named = SsaVarId::from_index(3);
        let roots = [
            Root::Symbol,
            Root::Number,
            Root::Stack,
            Root::StackFrame(2),
            Root::Heap(0),
            Root::StackDerived {
                activation: 0,
                value: named,
                run: 1,
            },
            Root::StackAligned {
                frame: None,
                at: -16,
                bits: 4,
            },
            Root::Opaque {
                activation: 0,
                value: named,
                run: 1,
            },
        ];
        let width = PointerSize::Bit64;
        let at = |root, offset| Value::<MockTarget>::Addr(Address::new(root, offset, width));
        for root in roots {
            let within = Value::Within { root, width };
            assert_eq!(at(root, 8).join(&at(root, 24)), within, "{root:?}");
            assert_eq!(within.join(&at(root, 40)), within, "{root:?}");
            assert_eq!(at(root, 40).join(&within), within, "{root:?}");
            assert_eq!(within.join(&within), within, "{root:?}");
            assert_eq!(within.may_reference_stack(), root.may_reference_stack());
            assert_eq!(within.address(), None);
            assert_eq!(within.truth(), None);
            assert_eq!(within.region(), Some((root, width)));
            let narrow = Value::<MockTarget>::Addr(Address::new(root, 8, PointerSize::Bit32));
            for other in [
                Value::Addr(Address::new(Root::Heap(1), 8, width)),
                narrow,
                Value::Unknown,
                Value::Const(ConstValue::I64(8)),
            ] {
                let expected = if root.may_reference_stack() || other.may_reference_stack() {
                    Value::StackDerived
                } else {
                    Value::Unknown
                };
                assert_eq!(within.join(&other), expected, "{root:?} {other:?}");
                assert_eq!(at(root, 8).join(&other), expected, "{root:?} {other:?}");
            }
        }
    }

    /// **A pointer one path left null and another set is an address under
    /// the root it was set under.** Null joined with an address, or with an
    /// unknown offset under its root, in either order, is that root at an
    /// offset nobody knows, the one at null included, under every root. A
    /// zero narrower than the pointer is no null at its width, and keeps
    /// only the stack provenance either may carry.
    #[test]
    fn null_and_an_address_under_one_root_join_within_it() {
        let width = PointerSize::Bit64;
        let null = Value::<MockTarget>::Const(ConstValue::U64(0));
        let native = Value::<MockTarget>::Const(ConstValue::NativeUInt(0));
        let narrow = Value::<MockTarget>::Const(ConstValue::U32(0));
        for root in [Root::Symbol, Root::Number, Root::Stack, Root::Heap(0)] {
            let address = Value::<MockTarget>::Addr(Address::new(root, 8, width));
            let within = Value::Within { root, width };
            for zero in [&null, &native] {
                assert_eq!(address.join(zero), within, "{root:?} {zero:?}");
                assert_eq!(zero.join(&address), within, "{root:?} {zero:?}");
                assert_eq!(within.join(zero), within, "{root:?} {zero:?}");
                assert_eq!(zero.join(&within), within, "{root:?} {zero:?}");
            }
            let expected = if root.may_reference_stack() {
                Value::StackDerived
            } else {
                Value::Unknown
            };
            assert_eq!(address.join(&narrow), expected, "{root:?}");
            assert_eq!(narrow.join(&within), expected, "{root:?}");
        }
        assert!(null.is_null_at(width));
        assert!(!null.is_null_at(PointerSize::Bit32));
        assert!(!Value::<MockTarget>::Const(ConstValue::U64(8)).is_null_at(width));
    }

    /// Small target spaces use signed stack coordinates and unsigned object offsets.
    #[test]
    fn coordinates_and_distances_keep_each_roots_target_modulus() {
        for width in [PointerSize::Bit8, PointerSize::Bit16, PointerSize::Bit32] {
            let period = 1i64 << width.bits();
            for root in [
                Root::Symbol,
                Root::Number,
                Root::Heap(1),
                Root::Stack,
                Root::StackFrame(2),
                Root::Opaque {
                    activation: 0,
                    value: SsaVarId::from_index(0),
                    run: 0,
                },
            ] {
                let zero = Address::new(root, 0, width);
                assert_eq!(zero.moved(period, width), Some(zero));
                let last = Address::new(root, period - 1, width);
                assert_eq!(last.moved(1, width), Some(zero));
                assert_eq!(last.distance_from(zero), Some(-1));
                assert_eq!(zero.distance_from(last), Some(1));
            }
        }
        assert_eq!(
            Address::new(Root::Stack, 255, PointerSize::Bit8).offset(),
            -1
        );
        assert_eq!(
            Address::new(Root::Heap(1), -1, PointerSize::Bit8).offset(),
            255
        );
        assert_eq!(
            Address::new(Root::Number, -1, PointerSize::Bit128).moved(1, PointerSize::Bit128),
            None
        );
        assert_eq!(
            Address::new(Root::Stack, i64::MAX, PointerSize::Bit128).moved(1, PointerSize::Bit128),
            None
        );
        assert_eq!(
            Address::new(Root::Number, 0, PointerSize::Bit128).moved(-1, PointerSize::Bit128),
            None
        );
    }

    /// Linear publication is bounded by each root's signedness and target domain.
    #[test]
    fn linear_address_order_and_extents_do_not_wrap() {
        for width in [
            PointerSize::Bit8,
            PointerSize::Bit16,
            PointerSize::Bit32,
            PointerSize::Bit64,
            PointerSize::Bit128,
        ] {
            let bits = width.bits().min(64);
            let top = u64::MAX >> (64 - bits);
            for root in [Root::Symbol, Root::Number, Root::Heap(1)] {
                let first = Address::new(root, 0, width);
                let last = Address::new(root, top.cast_signed(), width);
                assert!(first < last);
                assert_eq!(last.pointer_size(), width);
                assert_eq!(last.linear_prefix_len(32), 1);
                assert!(!first.follows(last, 1));
                if bits == 64 {
                    let before = Address::new(root, i64::MAX, width);
                    let after = Address::new(root, i64::MIN, width);
                    assert!(before < after);
                    assert!(after.follows(before, 1));
                }
            }
            for root in [
                Root::Stack,
                Root::StackFrame(1),
                Root::Opaque {
                    activation: 0,
                    value: SsaVarId::from_index(0),
                    run: 0,
                },
                Root::StackDerived {
                    activation: 0,
                    value: SsaVarId::from_index(0),
                    run: 0,
                },
            ] {
                let top = ((1i128 << (bits - 1)) - 1) as i64;
                let last = Address::new(root, top, width);
                let wrapped = Address::new(root, -top - 1, width);
                assert!(wrapped < last);
                assert_eq!(last.linear_prefix_len(32), 1);
                assert!(!wrapped.follows(last, 1));
                let negative = Address::new(root, -1, width);
                let zero = Address::new(root, 0, width);
                assert!(negative < zero);
                assert!(zero.follows(negative, 1));
                assert_eq!(zero.linear_prefix_len(0), 0);
                assert!(!zero.follows(negative, usize::MAX));
            }
        }
        let start = Address::new(Root::Symbol, 0, PointerSize::Bit8);
        assert_eq!(start.linear_prefix_len(1000), 256);
        for (root, offset) in [(Root::Symbol, -1), (Root::Stack, -129)] {
            let invalid = Address::from_raw_parts(root, offset, PointerSize::Bit8);
            assert_eq!(invalid.linear_prefix_len(32), 0);
        }
        assert!(!Address::of_root(Root::Symbol).follows(start, 0));
        assert!(!Address::new(Root::Number, 0, PointerSize::Bit8).follows(start, 0));
    }

    /// Joins retain common bits and stack provenance.
    #[test]
    fn partial_integer_joins_preserve_stack_aliases() {
        let left =
            Value::<MockTarget>::partial_integer(IntegerBits::new(8, 0xf0, 1).unwrap(), true);
        let right = Value::partial_integer(IntegerBits::new(8, 0xf0, 2).unwrap(), false);
        let joined = left.join(&right);
        assert!(joined.may_reference_stack());
        assert!(
            joined
                .integer_bits()
                .is_some_and(|bits| bits.zeros() == 0xf0 && bits.ones() == 0)
        );
        /// Measures the complete constant/address/unknown domain, including its tag.
        enum IdentityValue {
            /// A concrete value with its normal carrier.
            Const(ConstValue<MockTarget>),
            /// A root-relative address and its coordinate width.
            Addr(Address),
            /// Unknown bits that may refer to a private stack.
            StackDerived,
            /// An unnamed runtime value.
            Unknown,
        }
        for value in [
            IdentityValue::Const(ConstValue::U8(0)),
            IdentityValue::Addr(Address::new(Root::Symbol, 0, PointerSize::Bit64)),
            IdentityValue::StackDerived,
            IdentityValue::Unknown,
        ] {
            match value {
                IdentityValue::Const(value) => assert_eq!(value.as_u64(), Some(0)),
                IdentityValue::Addr(address) => assert_eq!(address.root(), Root::Symbol),
                IdentityValue::StackDerived | IdentityValue::Unknown => {}
            }
        }
        assert!(
            size_of::<Value<MockTarget>>() <= size_of::<IdentityValue>(),
            "Value={} ConstValue={} Address={} IntegerBits={} value_align={} identity_domain={}",
            size_of::<Value<MockTarget>>(),
            size_of::<ConstValue<MockTarget>>(),
            size_of::<Address>(),
            size_of::<IntegerBits>(),
            align_of::<Value<MockTarget>>(),
            size_of::<IdentityValue>()
        );
    }

    /// Wide intersections retain every common bit and possible private-stack aliases.
    #[test]
    fn partial_integer_shared_joins_preserve_common_patterns() {
        let ends = 1u128 | (1u128 << 127);
        let left_bits = IntegerBits::new(128, ends, 1 << 8).unwrap();
        let right_bits = IntegerBits::new(128, ends, 1 << 9).unwrap();
        let left = Value::<MockTarget>::partial_integer(left_bits, true);
        let same = Value::partial_integer(left_bits, false);
        let joined = left.join(&same);
        assert_eq!(joined.integer_bits(), Some(left_bits));
        assert!(joined.may_reference_stack());
        let joined = left.join(&Value::partial_integer(right_bits, false));
        assert_eq!(joined.integer_bits(), IntegerBits::new(128, ends, 0));
        assert!(joined.may_reference_stack());
    }
}

//! Comparisons of constants: equality and the signed and unsigned orderings.

use std::cmp::Ordering;

use crate::{
    PointerSize,
    ir::{integer::BitWidth, ops::CmpKind, value::ConstValue},
    target::Target,
};

impl<T: Target> ConstValue<T> {
    /// Whether `self cmp other` holds of two symbols, compared as the
    /// addresses [`TargetSymbols::symbol_address`](crate::target::TargetSymbols::symbol_address) gives them; `None` unless both
    /// are symbols with addresses.
    ///
    /// Two addresses of one image move together wherever it lands: equal
    /// where their addresses are, and ordered as them unsigned, since no load
    /// base puts one past the other. Signed, a base may straddle the sign,
    /// and the order is no constant's. A symbol the target gives no address
    /// (an import the loader binds, a metadata token) is an opaque identity,
    /// compared by nothing here. `ldr r0, =__TMC_END__` twice loads one
    /// address, equal to itself, as the same number twice was.
    #[must_use]
    pub fn symbol_relation(&self, other: &Self, cmp: CmpKind, unsigned: bool) -> Option<bool> {
        let (Self::Symbol(left), Self::Symbol(right)) = (self, other) else {
            return None;
        };
        let (left, right) = (T::symbol_address(left)?, T::symbol_address(right)?);
        match cmp {
            CmpKind::Eq => Some(left == right),
            CmpKind::Ne => Some(left != right),
            _ if !unsigned => None,
            CmpKind::Lt => Some(left < right),
            CmpKind::Gt => Some(left > right),
            CmpKind::Le => Some(left <= right),
            CmpKind::Ge => Some(left >= right),
        }
    }

    /// Returns whether `self cmp other` holds. `None` where the operands do
    /// not decide the relation.
    ///
    /// Two floats of one format compare as IEEE 754 orders them: a NaN is
    /// unordered, so every ordered comparison of it is false and every
    /// unordered one (`unsigned`) true; equality is false and inequality true
    /// either way. Floats of two formats are not compared. Other constants
    /// compare as their own operations compare them (`ceq_at`, `clt`, `cgt`
    /// and their unsigned forms), totally ordered, so `<=` is the negation of
    /// `>` and `>=` of `<`.
    #[must_use]
    pub fn relation(
        &self,
        other: &Self,
        cmp: CmpKind,
        unsigned: bool,
        ptr_size: PointerSize,
    ) -> Option<bool> {
        if let (Self::Float(left), Self::Float(right)) = (self, other) {
            if left.format() != right.format() {
                return None;
            }
            let order = left.compare(*right);
            return Some(match cmp {
                CmpKind::Eq => order == Some(Ordering::Equal),
                CmpKind::Ne => order != Some(Ordering::Equal),
                _ if order.is_none() => unsigned,
                CmpKind::Lt => order == Some(Ordering::Less),
                CmpKind::Le => order != Some(Ordering::Greater),
                CmpKind::Gt => order == Some(Ordering::Greater),
                CmpKind::Ge => order != Some(Ordering::Less),
            });
        }
        let holds = |value: Option<Self>| value.and_then(|value| value.as_bool());
        let less = || {
            holds(if unsigned {
                self.clt_un(other, ptr_size)
            } else {
                self.clt(other, ptr_size)
            })
        };
        let greater = || {
            holds(if unsigned {
                self.cgt_un(other, ptr_size)
            } else {
                self.cgt(other, ptr_size)
            })
        };
        match cmp {
            CmpKind::Eq => holds(self.ceq_at(other, ptr_size)),
            CmpKind::Ne => holds(self.ceq_at(other, ptr_size)).map(|equal| !equal),
            CmpKind::Lt => less(),
            CmpKind::Gt => greater(),
            CmpKind::Le => greater().map(|greater| !greater),
            CmpKind::Ge => less().map(|less| !less),
        }
    }

    /// Compares equality using 64-bit native registers.
    ///
    /// Uses [`Self::ceq_at`] for the comparison rules. Target-aware callers
    /// supply their native width to that method directly.
    #[must_use]
    pub fn ceq(&self, other: &Self) -> Option<Self> {
        self.ceq_at(other, PointerSize::Bit64)
    }

    /// Compares integers as the order comparisons read them, and floats by IEEE
    /// equality.
    ///
    /// Two integers are equal where they are one number read both ways the
    /// order comparisons read them ([`Self::clt`], [`Self::clt_un`]): each at
    /// its own width, signed and unsigned. Equal both ways they are equal,
    /// unequal both ways unequal; where the two readings disagree (`I8(-1)`
    /// and `I32(-1)`: the same signed, not unsigned) equality is unknown, so
    /// no pair is both equal and ordered. Integers of one width are one number
    /// read either way. Native payloads are read at `ptr_size`. Multi-lane
    /// vectors compare as whole bit sequences. Null and booleans compare
    /// within their own classes; unrelated classes remain unknown.
    ///
    /// # Arguments
    ///
    /// * `other` - The value to compare.
    /// * `ptr_size` - The target's native register width.
    #[must_use]
    pub fn ceq_at(&self, other: &Self, ptr_size: PointerSize) -> Option<Self> {
        if let (Self::Symbol(_), Self::Symbol(_)) = (self, other) {
            return self
                .symbol_relation(other, CmpKind::Eq, true)
                .map(Self::from_bool);
        }
        if let (Self::Vector(a), Self::Vector(b)) = (self, other)
            && (a.lanes() != 1 || b.lanes() != 1 || a.lane_bits() > 128 || b.lane_bits() > 128)
        {
            return Some(Self::from_bool(
                a.relaned(b.lane_bits()).as_ref() == Some(b),
            ));
        }
        match (self, other) {
            (Self::I8(a), Self::I8(b)) => Some(Self::from_bool(a == b)),
            (Self::I16(a), Self::I16(b)) => Some(Self::from_bool(a == b)),
            (Self::I32(a), Self::I32(b)) => Some(Self::from_bool(a == b)),
            (Self::I64(a), Self::I64(b)) => Some(Self::from_bool(a == b)),
            (Self::U8(a), Self::U8(b)) => Some(Self::from_bool(a == b)),
            (Self::U16(a), Self::U16(b)) => Some(Self::from_bool(a == b)),
            (Self::U32(a), Self::U32(b)) => Some(Self::from_bool(a == b)),
            (Self::U64(a), Self::U64(b)) => Some(Self::from_bool(a == b)),
            (Self::NativeInt(a), Self::NativeInt(b)) => Some(Self::from_bool(
                ptr_size.mask_signed(*a) == ptr_size.mask_signed(*b),
            )),
            (Self::NativeUInt(a), Self::NativeUInt(b)) => Some(Self::from_bool(
                ptr_size.mask_unsigned(*a) == ptr_size.mask_unsigned(*b),
            )),
            (Self::Float(a), Self::Float(b)) if a.format() == b.format() => {
                Some(Self::from_bool(a.compare(*b) == Some(Ordering::Equal)))
            }
            (Self::Null, Self::Null) | (Self::True, Self::True) | (Self::False, Self::False) => {
                Some(Self::True)
            }
            (Self::True, Self::False) | (Self::False, Self::True) => Some(Self::False),
            _ => {
                let same = |unsigned: bool| {
                    Some(
                        self.wide_order_key(unsigned, ptr_size)?
                            == other.wide_order_key(unsigned, ptr_size)?,
                    )
                };
                match (same(false)?, same(true)?) {
                    (true, true) => Some(Self::True),
                    (false, false) => Some(Self::False),
                    _ => None,
                }
            }
        }
    }

    /// Compares two constants for less-than, signed: each integer read as a
    /// signed integer of its own width, whatever its variant, as CIL's `clt`
    /// and a native signed compare read their operands; floats ordered (false
    /// on NaN).
    ///
    /// # Arguments
    ///
    /// * `other` - The right operand.
    /// * `ptr_size` - The width of the native variants.
    ///
    /// # Returns
    ///
    /// The boolean, or `None` for constants with no such order.
    #[must_use]
    pub fn clt(&self, other: &Self, ptr_size: PointerSize) -> Option<Self> {
        self.order_compare(other, false, false, ptr_size)
    }

    /// Compares two constants for less-than, unsigned: each integer read as an
    /// unsigned integer of its own width (`clt.un`); floats unordered or less
    /// (true on NaN).
    ///
    /// # Arguments
    ///
    /// * `other` - The right operand.
    /// * `ptr_size` - The width of the native variants.
    ///
    /// # Returns
    ///
    /// The boolean, or `None` for constants with no such order.
    #[must_use]
    pub fn clt_un(&self, other: &Self, ptr_size: PointerSize) -> Option<Self> {
        self.order_compare(other, true, false, ptr_size)
    }

    /// Compares two constants for greater-than, signed; see [`Self::clt`].
    ///
    /// # Arguments
    ///
    /// * `other` - The right operand.
    /// * `ptr_size` - The width of the native variants.
    ///
    /// # Returns
    ///
    /// The boolean, or `None` for constants with no such order.
    #[must_use]
    pub fn cgt(&self, other: &Self, ptr_size: PointerSize) -> Option<Self> {
        self.order_compare(other, false, true, ptr_size)
    }

    /// Compares two constants for greater-than, unsigned; see
    /// [`Self::clt_un`].
    ///
    /// # Arguments
    ///
    /// * `other` - The right operand.
    /// * `ptr_size` - The width of the native variants.
    ///
    /// # Returns
    ///
    /// The boolean, or `None` for constants with no such order.
    #[must_use]
    pub fn cgt_un(&self, other: &Self, ptr_size: PointerSize) -> Option<Self> {
        self.order_compare(other, true, true, ptr_size)
    }

    /// The order comparisons' one rule: `self < other`, or `self > other` when
    /// `greater`, with the integers read at their own widths as unsigned or
    /// signed integers - a narrower one extended as the reading says - and the
    /// floats compared ordered or, `unsigned`, unordered-or-related. Scalar
    /// lanes retain their integer width; multi-lane vectors have no scalar order.
    fn order_compare(
        &self,
        other: &Self,
        unsigned: bool,
        greater: bool,
        ptr_size: PointerSize,
    ) -> Option<Self> {
        if let (Self::Symbol(_), Self::Symbol(_)) = (self, other) {
            let cmp = if greater { CmpKind::Gt } else { CmpKind::Lt };
            return self
                .symbol_relation(other, cmp, unsigned)
                .map(Self::from_bool);
        }
        if self.is_wide_native(ptr_size)
            || other.is_wide_native(ptr_size)
            || matches!((self, other), (Self::Vector(_), _) | (_, Self::Vector(_)))
        {
            let (left, right) = (
                self.wide_order_key(unsigned, ptr_size)?,
                other.wide_order_key(unsigned, ptr_size)?,
            );
            return Some(Self::from_bool(if greater {
                left > right
            } else {
                left < right
            }));
        }
        match (self, other) {
            (Self::Float(a), Self::Float(b)) if a.format() == b.format() => {
                let wanted = if greater {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
                return Some(Self::from_bool(match a.compare(*b) {
                    Some(order) => order == wanted,
                    None => unsigned,
                }));
            }
            _ => {}
        }
        if let (Some(a), Some(b)) = (
            self.integer_reading(unsigned, ptr_size),
            other.integer_reading(unsigned, ptr_size),
        ) {
            return Some(Self::from_bool(if greater { a > b } else { a < b }));
        }
        // A constant that is not an integer of a width (a boolean) compares by
        // its number.
        if unsigned {
            self.as_unsigned_pair(other)
                .map(|(a, b)| Self::from_bool(if greater { a > b } else { a < b }))
        } else {
            self.as_signed_pair(other)
                .map(|(a, b)| Self::from_bool(if greater { a > b } else { a < b }))
        }
    }

    /// Returns an order-preserving key for a complete scalar register pattern.
    ///
    /// Signed patterns extend from their own width to 128 bits, then flip the
    /// sign bit so unsigned key ordering follows signed integer ordering.
    fn wide_order_key(&self, unsigned: bool, ptr_size: PointerSize) -> Option<u128> {
        let (bits, width) = self.scalar_integer_pattern(ptr_size)?;
        if unsigned {
            return Some(bits);
        }
        let shift = 128u32.checked_sub(width)?;
        let extended = ((bits << shift).cast_signed() >> shift).cast_unsigned();
        Some(extended ^ (1u128 << 127))
    }

    /// The integer `self` holds read at its own width, as an unsigned or a
    /// signed integer; `None` for a constant that is not an integer of a width.
    fn integer_reading(&self, unsigned: bool, ptr_size: PointerSize) -> Option<i128> {
        let (bits, width) = self.integer_extended(ptr_size)?;
        let raw = BitWidth::new(width).low_bits(bits);
        Some(if unsigned {
            i128::from(raw)
        } else {
            i128::from(Self::sign_extend(raw, width))
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::{PointerSize, ir::value::ConstValue, testing::MockTarget};

    /// **No pair of integers is both equal and ordered.** For every pair of
    /// integer carriers of widths 8 to 64, signed and unsigned, holding the
    /// edges of their ranges: the order comparisons read each operand at its
    /// own width as the reference does (signed or unsigned), and equality is
    /// decided only where both readings agree on it, so wherever `==` holds
    /// neither `<` nor `>` does.
    #[test]
    fn no_pair_of_integers_is_both_equal_and_ordered() {
        type V = ConstValue<MockTarget>;
        let width = PointerSize::Bit64;
        // (value, bits, the carrier's number)
        let values: Vec<(V, u32, i128)> = vec![
            (V::I8(-1), 8, -1),
            (V::I8(i8::MIN), 8, i128::from(i8::MIN)),
            (V::I8(5), 8, 5),
            (V::U8(u8::MAX), 8, i128::from(u8::MAX)),
            (V::U8(5), 8, 5),
            (V::I16(-1), 16, -1),
            (V::U16(u16::MAX), 16, i128::from(u16::MAX)),
            (V::I32(-1), 32, -1),
            (V::I32(i32::MIN), 32, i128::from(i32::MIN)),
            (V::U32(u32::MAX), 32, i128::from(u32::MAX)),
            (V::I64(-1), 64, -1),
            (V::I64(5), 64, 5),
            (V::U64(u64::MAX), 64, i128::from(u64::MAX)),
        ];
        let reading = |number: i128, bits: u32, unsigned: bool| -> i128 {
            let pattern = number.rem_euclid(1i128 << bits);
            if unsigned || pattern < 1i128 << (bits - 1) {
                pattern
            } else {
                pattern - (1i128 << bits)
            }
        };
        for (left, left_bits, left_number) in &values {
            for (right, right_bits, right_number) in &values {
                let both = [false, true].map(|unsigned| {
                    reading(*left_number, *left_bits, unsigned)
                        == reading(*right_number, *right_bits, unsigned)
                });
                let equal = left.ceq_at(right, width).and_then(|value| value.as_bool());
                let context = format!("{left:?} vs {right:?}");
                assert_eq!(
                    equal,
                    match both {
                        [true, true] => Some(true),
                        [false, false] => Some(false),
                        _ => None,
                    },
                    "equality, {context}"
                );
                for unsigned in [false, true] {
                    let a = reading(*left_number, *left_bits, unsigned);
                    let b = reading(*right_number, *right_bits, unsigned);
                    let (less, greater) = if unsigned {
                        (left.clt_un(right, width), left.cgt_un(right, width))
                    } else {
                        (left.clt(right, width), left.cgt(right, width))
                    };
                    let less = less.and_then(|value| value.as_bool());
                    let greater = greater.and_then(|value| value.as_bool());
                    assert_eq!(less, Some(a < b), "less, {context} unsigned={unsigned}");
                    assert_eq!(
                        greater,
                        Some(a > b),
                        "greater, {context} unsigned={unsigned}"
                    );
                    if equal == Some(true) {
                        assert_eq!((less, greater), (Some(false), Some(false)), "{context}");
                    }
                }
            }
        }
    }
}

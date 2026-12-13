//! Identity-only result contracts, composed across retired tail activations.

use crate::{
    analysis::execution::{bank::Placement, span::Span, value::Value},
    ir::{float::FloatFormat, integer::IntegerBits, value::ConstValue},
    pointer::PointerSize,
    target::{Target, TypeLayout},
};

/// A host's justified interpretation of one selected implementation's return.
///
/// This contract admits an unchanged value, withholds it, or places a narrow
/// integer result in the register its convention extends it to
/// ([`Self::Placed`]). It performs no other arithmetic, widening, bitcast or
/// register selection. A native host must establish the physical return
/// correspondence before admitting a typed view.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ReturnBinding {
    /// Forwards the semantic result under the host's exact calling contract.
    #[default]
    Identity,
    /// Admits an unchanged scalar word or address of this exact width.
    Word(u32),
    /// Admits a floating constant in this exact format.
    Float(FloatFormat),
    /// Admits a vector with this exact lane geometry.
    Vector {
        /// Bits in each lane.
        lane_bits: u32,
        /// Number of lanes.
        lanes: u32,
    },
    /// Admits a canonical logical Boolean.
    Boolean,
    /// Places a narrow integer result in the whole register its convention
    /// writes it to ([`Placement::place`]): RV64 holds an `int` result
    /// sign-extended in its 64-bit register.
    Placed {
        /// Where the result sits in the register.
        placement: Placement,
        /// The register's complete layout.
        layout: TypeLayout,
    },
    /// Admits the result's low `bits`, as a read of its register's narrow
    /// view takes them: a pointer a model returns, read through an `int`
    /// declaration as its low 32 bits. An address result is first its bits
    /// (the explorer reads them through the image); a result of no known bits
    /// is unknown.
    Low {
        /// Width of the bits the destination receives.
        bits: u32,
    },
    /// Withholds exact result knowledge while retaining possible stack aliases.
    Unknown,
    /// Discards a result the enclosing function does not return.
    Discard,
}

impl ReturnBinding {
    /// The span of a result spanning `span` once this contract applies to it
    /// ([`Self::apply`]): kept where the result passes as it is, placed as
    /// its placement says ([`Placement::span`]), read at the low bits a
    /// narrow view takes, and none where the contract withholds the result
    /// or reads it as no integer.
    #[must_use]
    pub fn span(self, span: Option<Span>) -> Option<Span> {
        match self {
            Self::Identity | Self::Word(_) => span,
            Self::Placed { placement, .. } => placement.span(span),
            Self::Low { bits } => span.and_then(|span| span.converted(bits)),
            Self::Float(_)
            | Self::Vector { .. }
            | Self::Boolean
            | Self::Unknown
            | Self::Discard => None,
        }
    }

    /// Returns the exact fixed representation a caller already expects.
    ///
    /// Unknown, scalable and unsupported layouts withhold result knowledge.
    /// Pointer widths follow the target's machine-width pointer contract.
    #[must_use]
    pub fn for_layout(layout: TypeLayout, ptr_size: PointerSize) -> Self {
        if layout.is_unknown() || layout.is_runtime_sized() {
            return Self::Unknown;
        }
        if let Some(shape) = layout.vector_shape() {
            return Self::Vector {
                lane_bits: shape.lane_bits,
                lanes: shape.lane_count,
            };
        }
        if let Some(format) = layout.float_format() {
            return Self::Float(format);
        }
        if layout.is_boolean() {
            return Self::Boolean;
        }
        if layout.is_integer() || layout.is_pointer() || layout.is_reference() {
            let bits = layout
                .bit_width()
                .or_else(|| layout.is_pointer().then_some(ptr_size.bits()));
            return bits
                .filter(|bits| *bits > 0)
                .map_or(Self::Unknown, Self::Word);
        }
        Self::Unknown
    }

    /// Combines identity-only requirements without retaining retired frames.
    pub fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Discard, _) | (_, Self::Discard) => Self::Discard,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Identity, binding) | (binding, Self::Identity) => binding,
            (left, right) if left == right => left,
            _ => Self::Unknown,
        }
    }

    /// Applies a result contract before caller definitions and observations.
    pub fn apply<T: Target>(
        self,
        returned: Option<Value<T>>,
        ptr_size: PointerSize,
    ) -> Option<Value<T>> {
        if self == Self::Discard {
            return None;
        }
        if let Self::Placed { placement, layout } = self {
            return returned.map(|value| placement.place(value, layout, ptr_size));
        }
        if let Self::Low { bits } = self {
            return returned.map(|value| {
                let stack = value.may_reference_stack();
                let known = match &value {
                    Value::Const(constant) => constant
                        .conversion_integer_pattern(ptr_size)
                        .and_then(|(pattern, width)| IntegerBits::constant(width, pattern)),
                    Value::Integer(_) => value.integer_bits(),
                    _ => None,
                };
                known
                    .filter(|known| known.width() >= bits)
                    .and_then(|known| known.converted(bits, true))
                    .map_or(
                        if stack {
                            Value::StackDerived
                        } else {
                            Value::Unknown
                        },
                        |low| {
                            low.value()
                                .and_then(|pattern| ConstValue::of_lane(bits, pattern))
                                .map_or_else(|| Value::integer_like(low, &value), Value::Const)
                        },
                    )
            });
        }
        returned.map(|value| {
            let admit = match self {
                Self::Identity => true,
                Self::Unknown | Self::Discard => false,
                binding => compatible(&value, binding, ptr_size),
            };
            if admit {
                value
            } else {
                value.join(&Value::Unknown)
            }
        })
    }
}

/// Checks an existing representation without converting its bits or kind.
fn compatible<T: Target>(value: &Value<T>, binding: ReturnBinding, ptr_size: PointerSize) -> bool {
    if matches!(value, Value::Unknown | Value::StackDerived) {
        return true;
    }
    match (binding, value) {
        (ReturnBinding::Word(bits), Value::Addr(address)) => address.pointer_size().bits() == bits,
        (ReturnBinding::Word(bits), Value::Within { width, .. }) => width.bits() == bits,
        (ReturnBinding::Word(bits), Value::Integer(partial)) => {
            partial.bits().is_some_and(|value| value.width() == bits)
        }
        (ReturnBinding::Word(bits), Value::Const(value)) => {
            value.bit_width(ptr_size) == Some(bits)
                || matches!(value, ConstValue::Vector(vector) if bits > 64 && vector.lanes() == 1 && vector.bits() == bits)
        }
        (ReturnBinding::Float(format), Value::Const(ConstValue::Float(value))) => {
            value.format() == format
        }
        (ReturnBinding::Vector { lane_bits, lanes }, Value::Const(ConstValue::Vector(value))) => {
            value.lane_bits() == lane_bits && value.lanes() == lanes
        }
        (ReturnBinding::Boolean, Value::Const(value)) => value.is_bool(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        analysis::{
            execution::{bank::Placement, returning::ReturnBinding, span::Span, value::Value},
            range::IntervalRange,
        },
        ir::{function::Widening, value::ConstValue},
        target::Target,
        testing::{MACHINE, MockTarget, MockType},
    };

    /// **A result's span holds of what its register holds.** Each 32-bit
    /// result from -6 to 6 placed in a 64-bit register as each placement
    /// places it, the register read as a 64-bit signed number: where a
    /// placement keeps the span of the results, every register number lies
    /// in it. A sign extension keeps every span, a zero extension those of
    /// no negative number, and a low part or a failure flag none. A return
    /// contract keeps the span of a result passed whole, places it as its
    /// placement says, and keeps none of a result it withholds.
    #[test]
    fn a_results_span_holds_of_what_its_register_holds() {
        let layout = MockTarget::type_layout(&MockType::I64, MACHINE.ptr_size).unwrap();
        let placements = [
            (Placement::Whole, true),
            (
                Placement::Extended {
                    bits: 32,
                    signed: true,
                },
                true,
            ),
            (
                Placement::Extended {
                    bits: 32,
                    signed: false,
                },
                false,
            ),
            (Placement::Low { bits: 32 }, false),
            (Placement::Failure { bit: None }, false),
        ];
        for (low, high) in [(-6, -1), (0, 6), (-3, 3)] {
            let span = Span::numbers(IntervalRange::new(Some(low), Some(high)));
            for (placement, negatives) in placements {
                let kept = placement.span(Some(span));
                let expected =
                    !matches!(placement, Placement::Low { .. } | Placement::Failure { .. })
                        && (negatives || low >= 0);
                assert_eq!(kept.is_some(), expected, "{placement:?} {low}..{high}");
                assert_eq!(
                    ReturnBinding::Placed { placement, layout }.span(Some(span)),
                    kept
                );
                let Some(kept) = kept else { continue };
                for number in low..=high {
                    let result = if placement == Placement::Whole {
                        ConstValue::I64(number)
                    } else {
                        ConstValue::I32(i32::try_from(number).unwrap_or(0))
                    };
                    let placed = placement.place(
                        Value::<MockTarget>::Const(result),
                        layout,
                        MACHINE.ptr_size,
                    );
                    let held = placed
                        .constant()
                        .and_then(|constant| constant.scalar_integer_pattern(MACHINE.ptr_size))
                        .map(|(pattern, _)| i64::from_ne_bytes((pattern as u64).to_ne_bytes()));
                    let (Some(lowest), Some(highest)) = (kept.range().min, kept.range().max) else {
                        panic!("{kept:?}");
                    };
                    assert!(
                        held.is_some_and(|held| (lowest..=highest).contains(&held)),
                        "{placement:?} {number}: {placed:?}"
                    );
                }
            }
            assert_eq!(ReturnBinding::Identity.span(Some(span)), Some(span));
            assert_eq!(ReturnBinding::Word(64).span(Some(span)), Some(span));
            for withheld in [
                ReturnBinding::Unknown,
                ReturnBinding::Discard,
                ReturnBinding::Boolean,
            ] {
                assert_eq!(withheld.span(Some(span)), None);
            }
        }
    }

    /// **A span read through a view holds where both widths keep its
    /// numbers.** Read at the width it was published at, a span holds
    /// whatever its numbers; through a narrower or wider view, or a zero
    /// extension, only a span of no negative number that fits the view;
    /// through a sign extension, every span.
    #[test]
    fn a_span_read_through_a_view_holds_where_both_widths_keep_its_numbers() {
        let negative = Span::numbers(IntervalRange::new(Some(-6), Some(-1)));
        let positive = Span::numbers(IntervalRange::new(Some(0), Some(6)));
        assert_eq!(negative.viewed(Some(64), Some(64)), Some(negative));
        assert_eq!(negative.viewed(Some(64), Some(32)), None);
        assert_eq!(positive.viewed(Some(64), Some(32)), Some(positive));
        assert_eq!(positive.viewed(Some(64), None), None);
        let widening = |signed| Widening { bits: 64, signed };
        assert_eq!(negative.widened(widening(true)), Some(negative));
        assert_eq!(negative.widened(widening(false)), None);
        assert_eq!(positive.widened(widening(false)), Some(positive));
    }

    /// A placed binding extends a narrow result into its register; an exact
    /// word binding admits only its own width.
    #[test]
    fn placed_results_extend_where_word_results_must_match() {
        let layout = MockTarget::type_layout(&MockType::I64, MACHINE.ptr_size).unwrap();
        let result = Some(Value::<MockTarget>::Const(ConstValue::I32(-1)));
        let placed = ReturnBinding::Placed {
            placement: Placement::Extended {
                bits: 32,
                signed: true,
            },
            layout,
        };
        assert_eq!(
            placed.apply(result.clone(), MACHINE.ptr_size),
            Some(Value::Const(ConstValue::I64(-1)))
        );
        assert_eq!(
            ReturnBinding::Word(64).apply(result, MACHINE.ptr_size),
            Some(Value::Unknown)
        );
        assert_eq!(placed.meet(placed), placed);
        assert_eq!(placed.meet(ReturnBinding::Word(64)), ReturnBinding::Unknown);
    }
}

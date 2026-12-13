//! Typed low-part reads of host-attested physical register arguments.

use crate::{
    analysis::{
        Machine,
        consts::{Destination, OperandLayout},
        execution::{returning::ReturnBinding, scalar::Scalar, value::Value},
    },
    ir::{
        function::Widening,
        integer::IntegerType,
        ops::{SsaOp, VectorShuffleSelector},
        value::ConstValue,
        variable::SsaVarId,
    },
    target::{
        Target, TypeLayout, VectorLaneKind, VectorShape, VectorShuffleLane, VectorShuffleMask,
    },
};

/// What code entered at `into`, a value of type `target`, reads of a
/// register holding `value` as `from` lays it out, `bit_offset` bits past its
/// lowest: the value itself where the two read the register alike, and
/// otherwise the view of it the code reads ([`view`]), a callee that reads
/// `ebx` of the `rbx` its caller holds the low 32 bits. `None` where no view
/// of the register reads `target` there.
pub fn entered<T: Target>(
    value: &Value<T>,
    from: Option<TypeLayout>,
    into: Option<TypeLayout>,
    target: &T::Type,
    bit_offset: u32,
    machine: Machine,
) -> Option<Value<T>> {
    let same = bit_offset == 0
        && from.zip(into).is_some_and(|(from, into)| {
            let from = ReturnBinding::for_layout(from, machine.ptr_size);
            from != ReturnBinding::Unknown
                && from == ReturnBinding::for_layout(into, machine.ptr_size)
        });
    if same {
        Some(value.clone())
    } else {
        view(value, from, target, bit_offset, machine)
    }
}

/// Reads a justified register view, preserving stack provenance on unsupported views.
pub fn read<T: Target>(
    value: &Value<T>,
    source: Option<TypeLayout>,
    target: &T::Type,
    machine: Machine,
) -> Value<T> {
    view(value, source, target, 0, machine).unwrap_or_else(|| value.join(&Value::Unknown))
}

/// Reads `value`, held in a register as `source` lays it out, as `target`
/// views the register `bit_offset` bits past its lowest: at `0` its low bits,
/// or the same bits as another kind of the same width; past them, a lane of
/// the register's value as wide as `target` (a float or an integer), at an
/// offset that is a multiple of that width. `None` where no view of the
/// register reads `target` from it there.
pub fn view<T: Target>(
    value: &Value<T>,
    source: Option<TypeLayout>,
    target: &T::Type,
    bit_offset: u32,
    machine: Machine,
) -> Option<Value<T>> {
    // A register whose layout nothing states still holds what a constant
    // states of itself: its width and signedness are its bits'.
    let source = source
        .filter(|layout| !layout.is_unknown())
        .or_else(|| own_layout(value, machine));
    let (source, destination) = source.zip(T::type_layout(target, machine.ptr_size))?;
    if bit_offset == 0 {
        read_known(value, source, target, destination, machine)
    } else if source.is_integer() && destination.is_integer() {
        high_bits(value, source, target, destination, bit_offset, machine)
    } else {
        lane(value, source, target, destination, bit_offset, machine)
    }
}

/// The layout an integer constant states of itself: its own width and
/// signedness. `None` for any other value, whose bits only a stated layout
/// tells.
fn own_layout<T: Target>(value: &Value<T>, machine: Machine) -> Option<TypeLayout> {
    let Value::Const(constant) = value else {
        return None;
    };
    let bits = constant.bit_width(machine.ptr_size)?;
    IntegerType::new(bits, constant.is_signed()).map(TypeLayout::integer)
}

/// Reads the bits of the integer `value` that begin `bit_offset` bits past
/// its lowest, as wide as the integer `destination`: the value shifted down
/// by the offset, its low bits read as `target`. `None` where they reach past
/// the register's end.
fn high_bits<T: Target>(
    value: &Value<T>,
    source: TypeLayout,
    target: &T::Type,
    destination: TypeLayout,
    bit_offset: u32,
    machine: Machine,
) -> Option<Value<T>> {
    let source_bits = source.bit_width()?;
    if bit_offset.checked_add(destination.bit_width()?)? > source_bits {
        return None;
    }
    let operand = SsaVarId::from_index(0);
    let amount = SsaVarId::from_index(1);
    let shift = Value::Const(ConstValue::integer(
        source_bits,
        false,
        i64::from(bit_offset),
    )?);
    let shifted = Scalar::new(machine).evaluate_with_operand_layouts(
        &SsaOp::Shr {
            dest: operand,
            value: operand,
            amount,
            unsigned: true,
            flags: None,
        },
        Destination::from_type_layout(source),
        |var| {
            if var == amount {
                shift.clone()
            } else {
                value.clone()
            }
        },
        |_| OperandLayout::from_type_layout(source),
    );
    read_known(&shifted, source, target, destination, machine)
}

/// Widens `value`, held in a register view laid out as `source`, by
/// `widening`: the register's whole content, and its layout. `None` where
/// `source` is no integer narrower than the widening, or the target states no
/// integer of its width.
pub fn widen<T: Target>(
    value: &Value<T>,
    source: Option<TypeLayout>,
    widening: Widening,
    machine: Machine,
) -> Option<(Value<T>, TypeLayout)> {
    let source = source.filter(|source| source.is_integer())?;
    if source.bit_width()? >= widening.bits {
        return None;
    }
    let target = T::integer_type(widening.bits, widening.signed)?;
    let destination = T::type_layout(&target, machine.ptr_size)?;
    let operand = SsaVarId::from_index(0);
    let op = SsaOp::IntConv {
        dest: operand,
        operand,
        target,
        unsigned: !widening.signed,
        overflow_check: false,
    };
    Some((
        evaluate(value, source, destination, &op, machine),
        destination,
    ))
}

/// Evaluates one supported representation read without inventing upper bits.
fn read_known<T: Target>(
    value: &Value<T>,
    source: TypeLayout,
    target: &T::Type,
    destination: TypeLayout,
    machine: Machine,
) -> Option<Value<T>> {
    if source.is_unknown()
        || destination.is_unknown()
        || source.is_runtime_sized()
        || destination.is_runtime_sized()
    {
        return None;
    }
    // Native pointer types may leave their width to the machine contract.
    let source_bits = source
        .bit_width()
        .or_else(|| source.is_pointer().then_some(machine.ptr_size.bits()))?;
    let target_bits = destination
        .bit_width()
        .or_else(|| destination.is_pointer().then_some(machine.ptr_size.bits()))?;
    if target_bits == 0 || target_bits > source_bits {
        return None;
    }
    let operand = SsaVarId::from_index(0);
    let op = if source.is_integer() && destination.is_integer() {
        SsaOp::IntConv {
            dest: operand,
            operand,
            target: target.clone(),
            unsigned: true,
            overflow_check: false,
        }
    } else if source.is_pointer() && destination.is_integer() {
        SsaOp::PtrToInt {
            dest: operand,
            operand,
            target: target.clone(),
        }
    } else if source.is_integer() && destination.is_pointer() && target_bits == source_bits {
        SsaOp::IntToPtr {
            dest: operand,
            operand,
            target: target.clone(),
        }
    } else if source.vector_shape().is_some() {
        if destination.vector_shape().is_some() && target_bits == source_bits {
            SsaOp::VectorReinterpret {
                dest: operand,
                value: operand,
                target_type: target.clone(),
            }
        } else if destination.float_format().is_some() || destination.is_integer() {
            return lane(value, source, target, destination, 0, machine);
        } else {
            return None;
        }
    } else if source_bits == target_bits
        && ((source.float_format().is_some()
            && source.float_format() == destination.float_format())
            || (source.is_pointer() && destination.is_pointer())
            || (source.is_reference() && destination.is_reference())
            || (source.is_boolean()
                && destination.is_boolean()
                && source.boolean_storage().is_some()
                && source.boolean_storage() == destination.boolean_storage())
            || (source.vector_mask_descriptor().is_some()
                && source.vector_mask_descriptor() == destination.vector_mask_descriptor()))
    {
        return Some(value.clone());
    } else {
        return None;
    };
    Some(evaluate(value, source, destination, &op, machine))
}

/// Reads the lane of `value` that begins `bit_offset` bits past the
/// register's lowest, as wide as `destination`, through the shared
/// reinterpret, shuffle and bitcast kernels: the register viewed as lanes of
/// that width, the one lane taken, its bits read as `target`. A vector's
/// lanes are its own bits in order, the lowest first; a scalar integer or
/// float is viewed so as its bits are.
///
/// `None` where `destination` is no float or integer, where it does not
/// divide the register's width or `bit_offset`, or where the lane lies past
/// the register's end.
fn lane<T: Target>(
    value: &Value<T>,
    source: TypeLayout,
    target: &T::Type,
    destination: TypeLayout,
    bit_offset: u32,
    machine: Machine,
) -> Option<Value<T>> {
    if source.is_unknown()
        || destination.is_unknown()
        || source.is_runtime_sized()
        || destination.is_runtime_sized()
    {
        return None;
    }
    let lane_bits = destination.bit_width()?;
    let exact = destination
        .float_format()
        .map_or(destination.is_integer(), |format| {
            format.bits() == lane_bits
        });
    let shape = source.vector_shape();
    let total_bits = match shape {
        Some(shape) => shape.total_bits,
        None if source.is_integer() || source.float_format().is_some() => source.bit_width()?,
        None => return None,
    };
    if !exact
        || lane_bits == 0
        || !total_bits.is_multiple_of(lane_bits)
        || !bit_offset.is_multiple_of(lane_bits)
        || bit_offset >= total_bits
    {
        return None;
    }
    let lanes = total_bits.checked_div(lane_bits)?;
    let viewed = VectorShape::new(lanes, VectorLaneKind::Integer, lane_bits, total_bits)?;
    let low = VectorShape::new(1, VectorLaneKind::Integer, lane_bits, lane_bits)?;
    let viewed_type = T::vector_type(viewed)?;
    let low_type = T::vector_type(low)?;
    let viewed_layout = T::type_layout(&viewed_type, machine.ptr_size)?;
    let low_layout = T::type_layout(&low_type, machine.ptr_size)?;
    if viewed_layout.vector_shape() != Some(viewed) || low_layout.vector_shape() != Some(low) {
        return None;
    }
    let operand = SsaVarId::from_index(0);
    let viewed_value = match shape {
        Some(shape) => {
            let source_type = T::vector_type(shape)?;
            let source_layout = T::type_layout(&source_type, machine.ptr_size)?;
            if source_layout.vector_shape() != Some(shape) {
                return None;
            }
            evaluate(
                value,
                source_layout,
                viewed_layout,
                &SsaOp::VectorReinterpret {
                    dest: operand,
                    value: operand,
                    target_type: viewed_type,
                },
                machine,
            )
        }
        None => evaluate(
            value,
            source,
            viewed_layout,
            &SsaOp::Bitcast {
                dest: operand,
                operand,
                target: viewed_type,
            },
            machine,
        ),
    };
    let lane = bit_offset.checked_div(lane_bits)?;
    let low_value = evaluate(
        &viewed_value,
        viewed_layout,
        low_layout,
        &SsaOp::VectorShuffle {
            dest: operand,
            left: operand,
            right: None,
            selector: VectorShuffleSelector::Mask(VectorShuffleMask::new(vec![
                VectorShuffleLane::Left(lane),
            ])),
        },
        machine,
    );
    Some(evaluate(
        &low_value,
        low_layout,
        destination,
        &SsaOp::Bitcast {
            dest: operand,
            operand,
            target: target.clone(),
        },
        machine,
    ))
}

/// Runs a single-input typed operation with no dependence on the caller's SSA namespace.
fn evaluate<T: Target>(
    value: &Value<T>,
    source: TypeLayout,
    destination: TypeLayout,
    op: &SsaOp<T>,
    machine: Machine,
) -> Value<T> {
    Scalar::new(machine).evaluate_with_operand_layouts(
        op,
        Destination::from_type_layout(destination),
        |_| value.clone(),
        |_| OperandLayout::from_type_layout(source),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::execution::value::{Address, Root},
        ir::{
            exception::HandlerKind, float::FloatFormat, integer::IntegerBits, lanes::VectorConst,
        },
        pointer::PointerSize,
        target::{TargetManaged, TargetSymbols, TargetTypes, TargetVectors},
        testing::{MACHINE, MockTarget, MockType},
    };

    /// A host that names each fixed vector and scalar floating representation.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct ViewTarget;

    /// The exact representations this host makes available to register reads.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ViewType {
        Unknown,
        Float(FloatFormat),
        Vector(VectorShape),
    }

    impl TargetTypes for ViewTarget {
        type TypeRef = ();

        type MethodRef = ();

        type FieldRef = ();

        type SigRef = ();

        type SymbolRef = ();

        type ExceptionKind = ();

        type Type = ViewType;

        type OriginalInstruction = ();

        type LocalSignature = ();

        type VariableFacts = ();

        type InstructionFacts = ();

        type FunctionFacts = ();

        type Capability = ();
    }

    impl TargetVectors for ViewTarget {
        fn vector_shape(ty: &ViewType) -> Option<VectorShape> {
            if let ViewType::Vector(shape) = ty {
                Some(*shape)
            } else {
                None
            }
        }

        fn vector_type(shape: VectorShape) -> Option<ViewType> {
            Some(ViewType::Vector(shape))
        }
    }

    impl TargetManaged for ViewTarget {}

    impl TargetSymbols for ViewTarget {}

    impl Target for ViewTarget {
        fn ptr_bytes(&self) -> u32 {
            8
        }

        fn synthetic_instruction() {}

        fn unknown_type() -> ViewType {
            ViewType::Unknown
        }

        fn is_integer(_: &ViewType) -> bool {
            false
        }

        fn is_floating(ty: &ViewType) -> bool {
            matches!(ty, ViewType::Float(_))
        }

        fn is_signed(_: &ViewType) -> bool {
            false
        }

        fn is_pointer(_: &ViewType) -> bool {
            false
        }

        fn is_reference(_: &ViewType) -> bool {
            false
        }

        fn is_unknown(ty: &ViewType) -> bool {
            matches!(ty, ViewType::Unknown)
        }

        fn bit_width(ty: &ViewType) -> Option<u32> {
            match ty {
                ViewType::Unknown => None,
                ViewType::Float(format) => Some(format.bits()),
                ViewType::Vector(shape) => Some(shape.total_bits),
            }
        }

        fn float_format(ty: &ViewType) -> Option<FloatFormat> {
            if let ViewType::Float(format) = ty {
                Some(*format)
            } else {
                None
            }
        }

        fn type_layout(ty: &ViewType, ptr_size: PointerSize) -> Option<TypeLayout> {
            Some(TypeLayout::of::<Self>(ty, ptr_size))
        }

        fn instruction_mnemonic(_: &()) -> &'static str {
            "test"
        }

        fn instruction_rva(_: &()) -> u64 {
            0
        }

        fn handler_kind(_: &()) -> HandlerKind {
            HandlerKind::Catch
        }

        fn static_access_runs_initializer(_: &Self::FieldRef) -> bool {
            false
        }
    }

    /// Low floating reads reinterpret lane zero without including the upper lanes.
    #[test]
    fn low_float_reads_exact_low_lane() {
        for (format, bits) in [
            (FloatFormat::Single, 0x3f80_0000u128),
            (FloatFormat::Double, 0x3ff0_0000_0000_0000),
        ] {
            for width in [128, 512] {
                for lane_bits in [format.bits(), width] {
                    let lanes = width.checked_div(format.bits()).unwrap();
                    let mut words = vec![u128::MAX; usize::try_from(lanes).unwrap()];
                    *words.first_mut().unwrap() = bits;
                    let vector = VectorConst::from_lanes(format.bits(), words)
                        .unwrap()
                        .resized(lane_bits, width.checked_div(lane_bits).unwrap())
                        .unwrap();
                    let shape = VectorShape::new(
                        width.checked_div(lane_bits).unwrap(),
                        VectorLaneKind::Integer,
                        lane_bits,
                        width,
                    )
                    .unwrap();
                    let source =
                        ViewTarget::type_layout(&ViewType::Vector(shape), MACHINE.ptr_size);
                    let value = Value::<ViewTarget>::Const(ConstValue::Vector(vector));
                    let actual = read(&value, source, &ViewType::Float(format), MACHINE);
                    let constant = actual.constant().unwrap();
                    assert_eq!(
                        constant.float_bits(),
                        Some((format, bits)),
                        "{format:?} {shape:?}"
                    );
                }
            }
        }
    }

    /// **A view past a register's low bits reads the lane it begins at.** A
    /// 128-bit register holds four singles, or two doubles, however its own
    /// lanes divide it: the view at each lane's offset reads that lane's
    /// bits, and a view that begins inside a lane or past the register's end
    /// reads nothing.
    #[test]
    fn a_view_past_the_low_bits_reads_its_lane() {
        for (format, words) in [
            (
                FloatFormat::Single,
                vec![0x3f80_0000u128, 0x4000_0000, 0x4040_0000, 0x4080_0000],
            ),
            (
                FloatFormat::Double,
                vec![0x3ff0_0000_0000_0000, 0x4000_0000_0000_0000],
            ),
        ] {
            for lane_bits in [format.bits(), 32, 128] {
                let vector = VectorConst::from_lanes(format.bits(), words.clone())
                    .unwrap()
                    .resized(lane_bits, 128u32.checked_div(lane_bits).unwrap())
                    .unwrap();
                let shape = VectorShape::new(
                    128u32.checked_div(lane_bits).unwrap(),
                    VectorLaneKind::Integer,
                    lane_bits,
                    128,
                )
                .unwrap();
                let source = ViewTarget::type_layout(&ViewType::Vector(shape), MACHINE.ptr_size);
                let value = Value::<ViewTarget>::Const(ConstValue::Vector(vector));
                let target = ViewType::Float(format);
                for (lane, bits) in (0u32..).zip(&words) {
                    let offset = lane.checked_mul(format.bits()).unwrap();
                    let actual = view(&value, source, &target, offset, MACHINE)
                        .and_then(|value| value.constant().and_then(|value| value.float_bits()));
                    assert_eq!(
                        actual,
                        Some((format, *bits)),
                        "{format:?} {shape:?} lane {lane}"
                    );
                }
                for offset in [format.bits() / 2, 128] {
                    assert_eq!(
                        view(&value, source, &target, offset, MACHINE),
                        None,
                        "{format:?} {shape:?} at {offset}"
                    );
                }
            }
        }
    }

    /// Unknown vectors retain uncertainty and a possible stack escape through lane evaluation.
    #[test]
    fn low_float_preserves_unknown_and_stack_provenance() {
        let shape = VectorShape::new(1, VectorLaneKind::Integer, 512, 512).unwrap();
        let source = ViewTarget::type_layout(&ViewType::Vector(shape), MACHINE.ptr_size);
        for format in [FloatFormat::Single, FloatFormat::Double] {
            for value in [Value::<ViewTarget>::Unknown, Value::StackDerived] {
                assert_eq!(
                    read(&value, source, &ViewType::Float(format), MACHINE),
                    value
                );
                assert_eq!(
                    view(&value, source, &ViewType::Float(format), 64, MACHINE),
                    Some(value.clone())
                );
            }
        }
    }

    /// **An integer register's view past its low bits is the bits there.**
    /// `0x1122_3344_5566_7788` read as a byte at bit 8 is `0x77`, and as a
    /// 32-bit word at bit 32 is `0x1122_3344`.
    #[test]
    fn an_integer_view_past_the_low_bits_reads_the_bits_there() {
        let value = Value::<MockTarget>::Const(ConstValue::U64(0x1122_3344_5566_7788));
        let source = MockTarget::type_layout(&MockType::U64, MACHINE.ptr_size);
        for (target, offset, bits) in [(MockType::U8, 8, 0x77), (MockType::U32, 32, 0x1122_3344)] {
            let actual = view(&value, source, &target, offset, MACHINE)
                .and_then(|value| value.constant().and_then(|value| value.as_u64_bits()));
            assert_eq!(actual, Some(bits), "{target:?} at {offset}");
        }
    }

    /// **A register whose layout nothing states still holds what a constant
    /// states of itself.** A callee returns a pointer-width word it read
    /// untyped, `42` as a `u64`: its result register's layout is unknown,
    /// and read as a 64-bit or 32-bit integer it is still 42. A value that
    /// states no bits of its own (an address) stays unread.
    #[test]
    fn a_constant_held_under_no_stated_layout_reads_at_its_own_width() {
        let unknown = TypeLayout::of::<MockTarget>(&MockTarget::unknown_type(), MACHINE.ptr_size);
        let value = Value::<MockTarget>::Const(ConstValue::U64(42));
        for source in [None, Some(unknown)] {
            for target in [MockType::U64, MockType::U32] {
                assert_eq!(
                    read(&value, source, &target, MACHINE)
                        .constant()
                        .and_then(ConstValue::as_u64_bits),
                    Some(42),
                    "{source:?} as {target:?}"
                );
            }
        }
        let address =
            Value::<MockTarget>::Addr(Address::new(Root::Symbol, 0x1000, MACHINE.ptr_size));
        assert!(
            read(&address, Some(unknown), &MockType::U64, MACHINE)
                .constant()
                .is_none()
        );
    }

    /// Partial integer reads retain known low bits and their possible stack provenance.
    #[test]
    fn register_view_keeps_partial_integer_bits() {
        let partial = IntegerBits::new(64, 0xff00, 2).unwrap();
        let value = Value::<MockTarget>::partial_integer(partial, true);
        let source = MockTarget::type_layout(&MockType::U64, MACHINE.ptr_size);
        let actual = read(&value, source, &MockType::U8, MACHINE);
        assert_eq!(actual.integer_bits(), IntegerBits::new(8, 0, 2));
        assert!(actual.may_reference_stack());
    }
}

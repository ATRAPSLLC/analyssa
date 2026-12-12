//! The content encoding of each vector type ([`Emit`]): a tag for its
//! variant, then its fields in declaration order.

use crate::{
    encoder::{ContentWriter, Emit},
    ir::{
        content::ContentSink,
        ops::vector::{
            ComplexPart, ComplexProduct, ComplexRotation, ComplexShape, ContractElements,
            Contraction, ControlledKind, DotShape, ElementPattern, FlagAdjustKind, FloatDotRule,
            FloatElements, FloatSource, FpHelperKind, MatrixLayout, MatrixShape, OuterProduct,
            OuterSelection, OuterShape, ReduceGroups, SveComputeKind, VectorBinaryKind,
            VectorBitmaskKind, VectorCastKind, VectorCompareKind, VectorCryptoKind, VectorElement,
            VectorElementCountData, VectorElementKind, VectorExtendInLaneData, VectorFaultMode,
            VectorMaskBinaryKind, VectorMaskMode, VectorPackKind, VectorPredicateWhileData,
            VectorReduceKind, VectorSegmentLayout, VectorShuffleSelector,
            VectorStructLoadReplicateData, VectorSveComputeData, VectorTernaryKind,
            VectorUnaryKind,
        },
    },
    target::Target,
};

/// Implements [`Emit`] for a unit enum whose variants encode as explicit `u16`
/// content tags.
macro_rules! emit_unit_enum {
    ($ty:ty { $($variant:ident => $tag:literal),+ $(,)? }) => {
        impl<T: Target> Emit<T> for $ty {
            fn emit<S: ContentSink<T> + ?Sized>(
                &self,
                writer: &mut ContentWriter<'_, T, S>,
            ) -> Result<(), S::Error> {
                let tag: u16 = match self {
                    $(Self::$variant => $tag,)+
                };
                Emit::emit(&tag, writer)
            }
        }
    };
}

impl<T: Target> Emit<T> for ElementPattern {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Pow2 => {
                Emit::emit(&0u16, writer)?;
                Ok(())
            }
            Self::Fixed(field_0) => {
                Emit::emit(&1u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::Mul4 => {
                Emit::emit(&2u16, writer)?;
                Ok(())
            }
            Self::Mul3 => {
                Emit::emit(&3u16, writer)?;
                Ok(())
            }
            Self::All => {
                Emit::emit(&4u16, writer)?;
                Ok(())
            }
            Self::Reserved(field_0) => {
                Emit::emit(&5u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
        }
    }
}

emit_unit_enum!(FlagAdjustKind {
    InvertCarry => 0, RotateMaskInsert => 1, SetNzFrom8 => 2, SetNzFrom16 => 3,
    ConvertToFpFlags => 4, ConvertFromFpFlags => 5, ClearCarry => 6, SetCarry => 7,
    ClearDirection => 8, SetDirection => 9, ClearAlignCheck => 10, SetAlignCheck => 11,
    ClearInterrupt => 12, SetInterrupt => 13, LoadStatusFromReg => 14, StoreStatusToReg => 15,
    SetRegFromCarry => 16,
});

emit_unit_enum!(FpHelperKind {
    ReciprocalExponent => 0, ExtractExponent => 1, ExpAccelerate => 2, TrigMulAdd => 3,
    TrigSelectMul => 4, TrigSelect => 5,
});

emit_unit_enum!(SveComputeKind {
    AddCarryBottom => 0, AddCarryTop => 1, SubCarryBottom => 2, SubCarryTop => 3,
    Histogram => 4, HistogramSegment => 5, MatchElements => 6, NoMatchElements => 7,
    ClampSigned => 8, ClampUnsigned => 9, DivideReversedSigned => 10, DivideReversedUnsigned => 11,
    InterleaveXorBottomTop => 12, InterleaveXorTopBottom => 13, SaturatingAbs => 14, SaturatingNeg => 15,
    LogicalNot => 16, ComplexDotProduct => 17, ComplexMulAddRounding => 18,
});

emit_unit_enum!(VectorBinaryKind {
    Add => 0, Sub => 1, Mul => 2, Div => 3,
    Min => 4, Max => 5, And => 6, Or => 7,
    Xor => 8, Shl => 9, Shr => 10, AndNot => 11,
    MulHigh => 12, MulHighRound => 21, Avg => 13, AbsDiff => 14,
    SatAdd => 15, SatSub => 16, Scale => 17, Rol => 19,
    Ror => 20, VariableShiftLogical => 22, VariableShiftArithmetic => 23, ApplySign => 24,
    ReciprocalIter1 => 25, ReciprocalIter2 => 26, ReciprocalSqrtIter1 => 27, MaxMagnitude => 28,
    MulNegate => 29, OrNot => 30, AddAbs => 31, Rem => 32,
    Nor => 33, MulHighDoubleRound => 34, MulHighDoubleSat => 35, MulHighDoubleSatRound => 36,
    MinNum => 37, MaxNum => 38, MinMagnitude => 39, MinLess => 40,
    MaxGreater => 41, ScaleInteger => 42, MinimumNumber => 43, MaximumNumber => 44,
    MinimumMagnitude => 45, MaximumMagnitude => 46, MinimumMagnitudeNumber => 47, MaximumMagnitudeNumber => 48,
    MinAbs => 49, MaxAbs => 50, RecipStepFused => 51, RsqrtStepFused => 52,
    RecipStepStandard => 53, RsqrtStepStandard => 54,
});

emit_unit_enum!(VectorBitmaskKind { LaneMostSignificantBits => 0, PredicateBits => 1 });

emit_unit_enum!(VectorCastKind {
    Signed => 0, Unsigned => 1, Float => 2, BFloat16 => 3,
    FloatOpen => 4,
});

emit_unit_enum!(VectorCompareKind {
    Eq => 0, Ne => 1, Lt => 2, Le => 3,
    Gt => 4, Ge => 5, Unordered => 6, Ordered => 7,
    NotLt => 8, NotLe => 9, NotGe => 10, NotGt => 11,
    AlwaysTrue => 12, AlwaysFalse => 13, UnorderedEq => 14, OrderedNe => 15,
});

emit_unit_enum!(VectorCryptoKind {
    AesEncrypt => 0, AesEncryptLast => 1, AesDecrypt => 2, AesDecryptLast => 3,
    AesInvMixColumns => 4, AesKeygenAssist => 5, AesEncryptRound => 6, AesDecryptRound => 7,
    AesMixColumns => 8, Sha1Rounds4 => 9, Sha1NextE => 10, Sha1Msg1 => 11,
    Sha1Msg2 => 12, Sha256Rounds2 => 13, Sha256Msg1 => 14, Sha256Msg2 => 15,
    Sha512Rounds2 => 16, Sha512Msg1 => 17, Sha512Msg2 => 18, Sm3Msg1 => 19,
    Sm3Msg2 => 20, Sm3Rounds2 => 21, Sm4Key => 22, Sm4Rounds => 23,
    Gf2p8Affine => 24, Gf2p8AffineInv => 25, Gf2p8Mul => 26, AesEncryptKeyLocker => 27,
    AesDecryptKeyLocker => 28, Sha1HashChoose => 29, Sha1HashMajority => 30, Sha1HashParity => 31,
    Sha1FixedRotate => 32, Sha1ScheduleUpdate0 => 33, Sha1ScheduleUpdate1 => 34, Sha256Hash => 35,
    Sha256Hash2 => 36, Sha256ScheduleUpdate0 => 37, Sha256ScheduleUpdate1 => 38, Sm3PartW1 => 39,
    Sm3PartW2 => 40, Sm3SS1 => 41, Sm3TT1A => 42, Sm3TT1B => 43,
    Sm3TT2A => 44, Sm3TT2B => 45, AesExpand128 => 46, AesExpand256 => 47,
    GhashMultiply => 48, GhashMultiplyAdd => 49, Sha2Schedule4 => 50, Sha2Compress2Low => 51,
    Sha2Compress2High => 52, Sm3Expand8 => 53, Sm3Compress2 => 54, Sm4Expand4 => 55,
    AesDecryptKeyMix => 56, AesEncryptRoundMix => 57, AesDecryptRoundInvMix => 58, Sha512Hash => 59,
    Sha512Hash2 => 60, Sha512ScheduleUpdate0 => 61, Sha512ScheduleUpdate1 => 62, AesEncryptKeyLockerWide => 63,
    AesDecryptKeyLockerWide => 64,
});

impl<T: Target> Emit<T> for VectorElement {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            kind,
            bits,
            scalar,
            signed,
            rounding,
        } = self;
        Emit::emit(kind, writer)?;
        Emit::emit(bits, writer)?;
        Emit::emit(scalar, writer)?;
        Emit::emit(signed, writer)?;
        Emit::emit(rounding, writer)?;
        Ok(())
    }
}

impl<T: Target> Emit<T> for VectorElementCountData {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            element_bits,
            multiplier,
            pattern,
            streaming,
            outputs,
        } = self;
        Emit::emit(element_bits, writer)?;
        Emit::emit(multiplier, writer)?;
        Emit::emit(pattern, writer)?;
        Emit::emit(streaming, writer)?;
        Emit::emit(outputs, writer)?;
        Ok(())
    }
}

emit_unit_enum!(VectorElementKind {
    Integer => 0, Float => 1, Unknown => 2, BFloat16 => 3,
    FloatOpen => 4,
});

impl<T: Target> Emit<T> for VectorExtendInLaneData {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            signed,
            source_bits,
            element_bits,
            outputs,
            inputs,
        } = self;
        Emit::emit(signed, writer)?;
        Emit::emit(source_bits, writer)?;
        Emit::emit(element_bits, writer)?;
        Emit::emit(outputs, writer)?;
        Emit::emit(inputs, writer)?;
        Ok(())
    }
}

emit_unit_enum!(VectorFaultMode { Normal => 0, FirstFault => 1, FaultOnlyFirst => 2, NoFault => 3 });

emit_unit_enum!(VectorMaskBinaryKind {
    And => 0, Or => 1, Xor => 2, AndNot => 3,
    OrNot => 4, Nand => 5, Nor => 6, Xnor => 7,
});

emit_unit_enum!(VectorMaskMode { Merge => 0, Zero => 1 });

emit_unit_enum!(VectorPackKind { Compress => 0, Expand => 1 });

impl<T: Target> Emit<T> for VectorShuffleSelector {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Mask(mask) => {
                Emit::emit(&0u16, writer)?;
                Emit::emit(mask, writer)
            }
            Self::Index(index) => {
                Emit::emit(&1u16, writer)?;
                Emit::emit(index, writer)
            }
        }
    }
}

impl<T: Target> Emit<T> for VectorPredicateWhileData {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            kind,
            unsigned,
            elements,
            outputs,
            inputs,
        } = self;
        Emit::emit(kind, writer)?;
        Emit::emit(unsigned, writer)?;
        Emit::emit(elements, writer)?;
        Emit::emit(outputs, writer)?;
        Emit::emit(inputs, writer)?;
        Ok(())
    }
}

emit_unit_enum!(VectorReduceKind {
    Add => 0, Mul => 1, And => 2, Or => 3,
    Xor => 4, Min => 5, Max => 6, Any => 7,
    All => 8, MinNum => 9, MaxNum => 10, Difference => 11,
    MinimumNumber => 12, MaximumNumber => 13, MinimumMagnitude => 14, MaximumMagnitude => 15,
    MinimumMagnitudeNumber => 16, MaximumMagnitudeNumber => 17,
});

impl<T: Target> Emit<T> for ReduceGroups {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self { lanes, bits } = self;
        Emit::emit(lanes, writer)?;
        Emit::emit(bits, writer)?;
        Ok(())
    }
}

emit_unit_enum!(VectorSegmentLayout { Interleaved => 0, Consecutive => 1 });

impl<T: Target> Emit<T> for VectorStructLoadReplicateData {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            count,
            element_bits,
            outputs,
            inputs,
        } = self;
        Emit::emit(count, writer)?;
        Emit::emit(element_bits, writer)?;
        Emit::emit(outputs, writer)?;
        Emit::emit(inputs, writer)?;
        Ok(())
    }
}

impl<T: Target> Emit<T> for VectorSveComputeData {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            op,
            element_bits,
            rotation,
            outputs,
            inputs,
        } = self;
        Emit::emit(op, writer)?;
        Emit::emit(element_bits, writer)?;
        Emit::emit(rotation, writer)?;
        Emit::emit(outputs, writer)?;
        Emit::emit(inputs, writer)?;
        Ok(())
    }
}

emit_unit_enum!(VectorTernaryKind {
    Fma => 0, Select => 1, FunnelLeft => 2, FunnelRight => 3,
    MulAddHighDoubleSatRound => 4, MulSubHighDoubleSatRound => 5, FixupNan => 6, Fms => 7,
    Fnma => 8, Fnms => 9,
});

impl<T: Target> Emit<T> for VectorUnaryKind {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Neg => {
                Emit::emit(&0u16, writer)?;
                Ok(())
            }
            Self::Not => {
                Emit::emit(&1u16, writer)?;
                Ok(())
            }
            Self::Popcount => {
                Emit::emit(&2u16, writer)?;
                Ok(())
            }
            Self::Abs => {
                Emit::emit(&3u16, writer)?;
                Ok(())
            }
            Self::HorizontalAdd => {
                Emit::emit(&4u16, writer)?;
                Ok(())
            }
            Self::Sqrt => {
                Emit::emit(&5u16, writer)?;
                Ok(())
            }
            Self::Round => {
                Emit::emit(&6u16, writer)?;
                Ok(())
            }
            Self::Reciprocal => {
                Emit::emit(&7u16, writer)?;
                Ok(())
            }
            Self::ReciprocalSqrt => {
                Emit::emit(&8u16, writer)?;
                Ok(())
            }
            Self::GetExponent => {
                Emit::emit(&9u16, writer)?;
                Ok(())
            }
            Self::Identity => {
                Emit::emit(&13u16, writer)?;
                Ok(())
            }
            Self::LeadingZeros => {
                Emit::emit(&14u16, writer)?;
                Ok(())
            }
            Self::Fraction => {
                Emit::emit(&15u16, writer)?;
                Ok(())
            }
            Self::Conflict => {
                Emit::emit(&16u16, writer)?;
                Ok(())
            }
            Self::Exp2 => {
                Emit::emit(&17u16, writer)?;
                Ok(())
            }
            Self::Log2 => {
                Emit::emit(&18u16, writer)?;
                Ok(())
            }
            Self::LeadingSignBits => {
                Emit::emit(&19u16, writer)?;
                Ok(())
            }
            Self::LeadingOnes => {
                Emit::emit(&20u16, writer)?;
                Ok(())
            }
            Self::Truncate => {
                Emit::emit(&21u16, writer)?;
                Ok(())
            }
            Self::Floor => {
                Emit::emit(&22u16, writer)?;
                Ok(())
            }
            Self::Ceil => {
                Emit::emit(&23u16, writer)?;
                Ok(())
            }
            Self::RoundNearestEven => {
                Emit::emit(&24u16, writer)?;
                Ok(())
            }
            Self::RoundNearestAway => {
                Emit::emit(&25u16, writer)?;
                Ok(())
            }
            Self::Sign => {
                Emit::emit(&26u16, writer)?;
                Ok(())
            }
            Self::BitReverse => {
                Emit::emit(&27u16, writer)?;
                Ok(())
            }
            Self::TrailingZeros => {
                Emit::emit(&28u16, writer)?;
                Ok(())
            }
            Self::ByteSwap => {
                Emit::emit(&29u16, writer)?;
                Ok(())
            }
            Self::BitReverseIn8 => {
                Emit::emit(&30u16, writer)?;
                Ok(())
            }
            Self::RoundExact => Emit::emit(&31u16, writer),
            Self::RoundInt32 => Emit::emit(&32u16, writer),
            Self::RoundInt64 => Emit::emit(&33u16, writer),
            Self::NegArithmetic => Emit::emit(&34u16, writer),
            Self::AbsArithmetic => Emit::emit(&35u16, writer),
        }
    }
}

impl<T: Target> Emit<T> for ControlledKind {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::RoundScale => Emit::emit(&0u16, writer),
            Self::Reduce => Emit::emit(&1u16, writer),
            Self::GetMantissa => Emit::emit(&2u16, writer),
            Self::Range => Emit::emit(&3u16, writer),
            Self::Fixup => Emit::emit(&4u16, writer),
            Self::Classify => Emit::emit(&5u16, writer),
            Self::RoundFixedPoint => Emit::emit(&6u16, writer),
        }
    }
}

emit_unit_enum!(FloatDotRule {
    Sequential => 0, Fpcr => 1, DotAdd => 2, Fp8 => 3,
    RoundToOdd => 4,
});

impl<T: Target> Emit<T> for DotShape {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            source_bits,
            dest_bits,
            signed_a,
            signed_b,
            accumulates,
            saturates,
        } = self;
        Emit::emit(source_bits, writer)?;
        Emit::emit(dest_bits, writer)?;
        Emit::emit(signed_a, writer)?;
        Emit::emit(signed_b, writer)?;
        Emit::emit(accumulates, writer)?;
        Emit::emit(saturates, writer)?;
        Ok(())
    }
}

impl<T: Target> Emit<T> for FloatSource {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Format(format) => {
                Emit::emit(&0u16, writer)?;
                Emit::emit(format, writer)?;
                Ok(())
            }
            Self::Fp8 => Emit::emit(&1u16, writer),
        }
    }
}

impl<T: Target> Emit<T> for FloatElements {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        // The group only where it is not the widths', which a container's
        // tag says, so the elements of every dot product the widths group
        // keep their fingerprint.
        let Self {
            source,
            dest,
            group,
        } = self;
        Emit::emit(source, writer)?;
        Emit::emit(dest, writer)?;
        if !self.group_is_the_widths() {
            Emit::emit(group, writer)?;
        }
        Ok(())
    }
}

impl<T: Target> Emit<T> for ContractElements {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Integer {
                source_bits,
                dest_bits,
                signed_a,
                signed_b,
            } => {
                Emit::emit(&0u16, writer)?;
                Emit::emit(source_bits, writer)?;
                Emit::emit(dest_bits, writer)?;
                Emit::emit(signed_a, writer)?;
                Emit::emit(signed_b, writer)?;
                Ok(())
            }
            // Tag 3, not the 1 the stated-format case had nor the 2 of the
            // FP8 case it subsumes: a tag states one shape for good, so a
            // stream holding either of the old ones fails to decode rather
            // than decoding as this.
            // Tag 4 where the elements state their group.
            Self::Float(elements) => {
                let tag: u16 = if elements.group_is_the_widths() { 3 } else { 4 };
                Emit::emit(&tag, writer)?;
                Emit::emit(elements, writer)?;
                Ok(())
            }
        }
    }
}

impl<T: Target> Emit<T> for MatrixLayout {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Segments { segment_bits } => {
                Emit::emit(&0u16, writer)?;
                Emit::emit(segment_bits, writer)?;
                Ok(())
            }
            Self::Tiles => {
                Emit::emit(&1u16, writer)?;
                Ok(())
            }
        }
    }
}

emit_unit_enum!(ComplexPart { Real => 0, Imaginary => 1 });

impl<T: Target> Emit<T> for MatrixShape {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            elements,
            layout,
            complex,
        } = self;
        Emit::emit(elements, writer)?;
        Emit::emit(layout, writer)?;
        Emit::emit(complex, writer)?;
        Ok(())
    }
}

impl<T: Target> Emit<T> for OuterShape {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            elements,
            subtract,
            product,
            governed,
            selection,
        } = self;
        Emit::emit(elements, writer)?;
        Emit::emit(subtract, writer)?;
        Emit::emit(product, writer)?;
        // A governed dense product emits what it always did, so nothing the
        // sparse forms add moves an existing content hash.
        if !governed {
            Emit::emit(&2u16, writer)?;
        }
        if let Some(OuterSelection {
            values,
            candidates,
            per_value,
        }) = selection
        {
            Emit::emit(&1u16, writer)?;
            Emit::emit(values, writer)?;
            Emit::emit(candidates, writer)?;
            Emit::emit(per_value, writer)?;
        }
        Ok(())
    }
}

impl<T: Target> Emit<T> for OuterProduct {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Multiply => Emit::emit(&0u16, writer)?,
            Self::MatchingBits => Emit::emit(&1u16, writer)?,
        }
        Ok(())
    }
}

emit_unit_enum!(ComplexRotation { Quarter => 0, ThreeQuarters => 1 });

impl<T: Target> Emit<T> for ComplexProduct {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Multiply {
                conjugate,
                accumulates,
            } => {
                Emit::emit(&0u16, writer)?;
                Emit::emit(conjugate, writer)?;
                Emit::emit(accumulates, writer)?;
                Ok(())
            }
            Self::Rotate(field_0) => {
                Emit::emit(&1u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
        }
    }
}

impl<T: Target> Emit<T> for ComplexShape {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            product,
            element,
            saturates,
        } = self;
        Emit::emit(product, writer)?;
        Emit::emit(element, writer)?;
        Emit::emit(saturates, writer)?;
        Ok(())
    }
}

impl<T: Target> Emit<T> for Contraction {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Dot(field_0) => {
                Emit::emit(&0u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }

            Self::MultiplyAdd52 { high } => {
                Emit::emit(&2u16, writer)?;
                Emit::emit(high, writer)?;
                Ok(())
            }
            Self::MaskedDot {
                control,
                element_bits,
            } => {
                Emit::emit(&3u16, writer)?;
                Emit::emit(control, writer)?;
                Emit::emit(element_bits, writer)?;
                Ok(())
            }
            Self::Matrix(field_0) => {
                Emit::emit(&4u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::Outer(field_0) => {
                Emit::emit(&5u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::Complex(field_0) => {
                Emit::emit(&6u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            // Tag 7, not the 1 the bfloat16 dot it generalises had: a tag
            // states one shape for good, so a stream holding the old one
            // fails to decode rather than decoding as this.
            // Tag 8 where the elements state their group.
            Self::FloatDot { elements, rule } => {
                let tag: u16 = if elements.group_is_the_widths() { 7 } else { 8 };
                Emit::emit(&tag, writer)?;
                Emit::emit(elements, writer)?;
                Emit::emit(rule, writer)?;
                Ok(())
            }
        }
    }
}

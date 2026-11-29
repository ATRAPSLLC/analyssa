//! The operands an idiom matcher reads: a constant amount, seen through what
//! changes no bit of it ([`SsaFunction::peeled`]), and the width a value is
//! shifted in.
//!
//! The rotate, byte-swap, double-width and distribution folds match over one
//! substrate, so each reads its operands by one rule.

use std::collections::BTreeMap;

use crate::{
    ir::{SsaFunction, value::ConstValue, variable::SsaVarId},
    target::Target,
};

/// `var`'s constant value as a width or shift amount, if it has one.
pub fn const_amount<T: Target>(
    ssa: &SsaFunction<T>,
    constants: &BTreeMap<SsaVarId, ConstValue<T>>,
    var: SsaVarId,
) -> Option<u32> {
    // `as_i64` rather than `as_i32`: x86 materialises the mask as a 32-bit
    // constant, while AArch64 and MIPS emit `31` as an `I64`, which `as_i32`
    // answers `None` for.
    let value = constants.get(&ssa.peeled(var))?;
    u32::try_from(value.as_i64()?).ok()
}

/// The width `value` is shifted, rotated or swapped in: its type's, where
/// that is a machine word of 8, 16, 32 or 64 bits.
///
/// Taken unpeeled: the shift reads the value at a definite width, and peeling
/// to the wider thing a conversion narrowed would name the wrong rotation.
pub fn word_width<T: Target>(ssa: &SsaFunction<T>, value: SsaVarId) -> Option<u32> {
    ssa.bit_width(value)
        .filter(|width| matches!(width, 8 | 16 | 32 | 64))
}

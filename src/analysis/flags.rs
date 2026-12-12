//! Reading a flag through the operations that compose a flags value.
//!
//! A flags value is not always one operation's: an instruction that sets some
//! condition flags and leaves the rest keeps the others from the instruction
//! before it ([`SsaOp::MergeFlags`]), and a flag no operation describes is set
//! from a boolean ([`SsaOp::InsertFlag`]). A [`SsaOp::ReadFlags`] of such a
//! value reads whichever input the bits it selects came from, and [`route`]
//! says which: the flags value to read instead, or the boolean itself.
//!
//! For the IR-rewriting passes that fold expanded flag conditions and result
//! flag reads, see [`crate::passes::flags`].
//!
//! # Examples
//!
//! ```text
//! // v2 = mergeflags v0, v1, ZF        zero from v1, everything else from v0
//! // v3 = readflags v2, CF             -> readflags v0, CF
//! // v4 = readflags v2, ZF             -> readflags v1, ZF
//! // v6 = insertflag v2, v5, CF        carry is the boolean v5
//! // v7 = readflags v6, CF             -> v5
//! ```

use std::collections::BTreeSet;

use crate::{
    budget::{Allowance, Budget},
    ir::{
        CmpKind, SsaFunction,
        integer::IntegerBits,
        ops::{FlagsMask, SsaOp},
        variable::SsaVarId,
    },
    target::Target,
};

/// What a read of some flags resolves to once the composition is seen through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagSource {
    /// The same bits, read from this flags value.
    Flags(SsaVarId),
    /// The boolean the one bit read was set from.
    Bit(SsaVarId),
    /// The bits read from one of two flags values, which a select chooses by
    /// `condition`: a shift's flags where a count of zero keeps the flags it
    /// inherited, or where a count past the width leaves another shift's.
    Chosen {
        /// The select's condition.
        condition: SsaVarId,
        /// The flags it chooses where the condition holds.
        true_flags: SsaVarId,
        /// The flags it chooses otherwise.
        false_flags: SsaVarId,
    },
}

/// Resolves a read of `mask` from `flags` through the operations that composed
/// it.
///
/// A read whose bits all come from one input follows that input; one that
/// spans the bits of two inputs stops where it is, since no single source
/// holds them all.
///
/// # Arguments
///
/// * `ssa` - The function holding the definitions.
/// * `flags` - The flags value read.
/// * `mask` - The bits read.
/// * `allowance` - The compositions the read may be followed through
///   ([`Budget::FlagCompositions`]), and where it ran out of them.
///
/// # Returns
///
/// The source the read resolves to, or `None` when it already reads its source
/// (nothing composed `flags`, or the read spans two inputs at the first step).
#[must_use]
pub fn route<T: Target>(
    ssa: &SsaFunction<T>,
    flags: SsaVarId,
    mask: FlagsMask,
    allowance: &Allowance,
) -> Option<FlagSource> {
    if mask.is_empty() {
        return None;
    }
    let mut current = flags;
    let mut followed = 0usize;
    loop {
        let next = match ssa.get_definition(current) {
            Some(SsaOp::MergeFlags {
                base,
                update,
                mask: merged,
                ..
            }) => {
                if merged.contains(mask) {
                    *update
                } else if !merged.intersects(mask) {
                    *base
                } else {
                    break;
                }
            }
            Some(SsaOp::InsertFlag {
                base,
                bit,
                mask: inserted,
                ..
            }) => {
                if *inserted == mask {
                    return Some(FlagSource::Bit(*bit));
                } else if !inserted.intersects(mask) {
                    *base
                } else {
                    break;
                }
            }
            Some(SsaOp::Copy { src, .. }) => *src,
            Some(SsaOp::Select {
                condition,
                true_val,
                false_val,
                ..
            }) => {
                return Some(FlagSource::Chosen {
                    condition: *condition,
                    true_flags: *true_val,
                    false_flags: *false_val,
                });
            }
            _ => break,
        };
        // Each composition followed is one of the read's: past its budget,
        // the read is of the flags it has reached, the same bits, only less
        // far resolved.
        followed = followed.saturating_add(1);
        if !allowance.admits(Budget::FlagCompositions, followed) {
            break;
        }
        current = next;
    }
    (current != flags).then_some(FlagSource::Flags(current))
}

/// The relation a flag-setting instruction states about its operands, as the
/// host recorded it.
///
/// Recorded because the IR cannot say it: a comparison lowers to a `Sub` with
/// a flags output, and so does a real subtraction. Only the lift knows which
/// one is a comparison, and folding a condition against an arithmetic `Sub`
/// would state a relation the program never made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompareRelation {
    /// Left-hand operand of the comparison.
    pub left: SsaVarId,
    /// Right-hand operand of the comparison.
    pub right: SsaVarId,
    /// Whether the comparison happened only under a guard (AArch64 `ccmp`).
    ///
    /// A guarded relation holds on one path and not the other, and
    /// `SsaOp::BranchCmp` has nowhere to put the guard, so a fold declines it
    /// rather than assert the unguarded relation.
    pub conditional: bool,
    /// Whether the comparison compares floats (`fcmp`, `ucomiss`): a
    /// condition reads its flags by its float reading
    /// ([`ExpandedCondition::float`]), a NaN unordered with everything.
    pub float: bool,
}

/// A branch whose ordering condition the lift expanded into flag reads.
///
/// `Above`, `BelowOrEqual`, `Greater`, `GreaterOrEqual`, `Less` and
/// `LessOrEqual` are not single flag bits, so the lift expands them into a
/// `ReadFlags`/`Ceq`/`And` tree. Across a block boundary the comparison that
/// produced those flags is out of reach until phis resolve the block's flag
/// read, so the lift records the intent and [`crate::passes::flags::fold_flag_conditions`] completes
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpandedCondition {
    /// Block whose terminator branches on the expanded condition.
    pub block_idx: usize,
    /// Comparison the condition encodes after an integer comparison.
    pub cmp: CmpKind,
    /// Whether the comparison reads its operands as unsigned.
    pub unsigned: bool,
    /// The comparison the condition encodes after a float compare, and
    /// whether it also holds unordered, or `None` for a condition that states
    /// no float relation (an unordered test). The host's flag layout decides
    /// it: AArch64's `b.gt` after `fcmp` is an ordered greater-than, x86's
    /// `ja` after `ucomiss` too.
    pub float: Option<(CmpKind, bool)>,
}

/// What an architecture's flags mean where architectures disagree, which
/// [`crate::passes::flags::fold_result_flag_reads`] reads them by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlagConventions {
    /// What a subtraction's carry says.
    pub subtraction: SubtractionCarry,
    /// Whether a logical operation clears the carry and the overflow (x86's
    /// `and`, `or`, `xor`, `test`); ARM's take their carry from the shifter
    /// and keep their overflow.
    pub logic_clears_carry_and_overflow: bool,
    /// Whether the parity and adjust flags are x86's: PF the even parity of
    /// the result's low byte, AF the carry out of bit 3.
    pub parity_and_adjust: bool,
}

impl FlagConventions {
    /// x86's: the carry of a subtraction is its borrow, a logical operation
    /// clears the carry and the overflow, and PF and AF are stated.
    pub const X86: Self = Self {
        subtraction: SubtractionCarry::Borrow,
        logic_clears_carry_and_overflow: true,
        parity_and_adjust: true,
    };

    /// ARM's and AArch64's: the carry of a subtraction is set without a
    /// borrow, and a logical operation's carry and overflow are not its own.
    pub const ARM: Self = Self {
        subtraction: SubtractionCarry::NoBorrow,
        logic_clears_carry_and_overflow: false,
        parity_and_adjust: false,
    };

    /// No convention: only the flags every architecture agrees on fold.
    pub const UNSTATED: Self = Self {
        subtraction: SubtractionCarry::Unstated,
        logic_clears_carry_and_overflow: false,
        parity_and_adjust: false,
    };

    /// The bits of the flags value `flags` that `op` defines, a word in
    /// [`FlagsMask`]'s layout `width` bits wide, known where the operation
    /// states a flag from its operands and result ([`crate::passes::flags::fold_result_flag_reads`]'s
    /// expressions) and `bits` knows enough of them to settle it: the carry
    /// of `add ebx, ebx` of a known buffer is its top bit. A flag the
    /// operation states no expression of, and every bit no flag names, is
    /// unknown. `None` where no bit is known.
    ///
    /// # Arguments
    ///
    /// * `op` - The operation defining `flags`.
    /// * `flags` - Its flags output.
    /// * `width` - The width of the flags value.
    /// * `bits` - What is known of each operand and of the result.
    pub fn stated_word<T: Target>(
        self,
        op: &SsaOp<T>,
        flags: SsaVarId,
        width: u32,
        bits: impl Fn(SsaVarId) -> Option<IntegerBits>,
    ) -> Option<IntegerBits> {
        let (mut zeros, mut ones) = (0u128, 0u128);
        for mask in [
            FlagsMask::CARRY,
            FlagsMask::PARITY,
            FlagsMask::ADJUST,
            FlagsMask::ZERO,
            FlagsMask::SIGN,
            FlagsMask::OVERFLOW,
        ] {
            let bit = u128::from(mask.bits());
            match ResultFlag::of(op, flags, mask, self).and_then(|flag| flag.known(&bits)) {
                Some(true) => ones |= bit,
                Some(false) => zeros |= bit,
                None => {}
            }
        }
        (zeros | ones != 0)
            .then(|| IntegerBits::new(width, zeros, ones))
            .flatten()
    }
}

/// What a subtraction's carry flag says, which architectures disagree on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubtractionCarry {
    /// Set when the subtraction borrows, `left < right` unsigned: x86.
    Borrow,
    /// Set when it does not, `left >= right` unsigned: ARM and AArch64.
    NoBorrow,
    /// Not stated: a read of it stays a read.
    Unstated,
}

/// Which flag of an operation's result a read is rewritten from.
#[derive(Debug, Clone, Copy)]
pub enum ResultFlag {
    /// ZF, of the result the operation stated it from.
    Zero(SsaVarId),
    /// SF, likewise.
    Sign(SsaVarId),
    /// CF of an addition: its sum, and the operand an overflow leaves it below.
    Carry {
        /// The addition's result.
        sum: SsaVarId,
        /// Its left operand.
        left: SsaVarId,
    },
    /// CF of a subtraction: its operands, and which way round the flag is.
    Borrow {
        /// The minuend.
        left: SsaVarId,
        /// The subtrahend.
        right: SsaVarId,
        /// Whether the flag is set when the subtraction borrows.
        set_when_borrowing: bool,
    },
    /// CF of a negation, that of `0 - operand`.
    NegationBorrow {
        /// The negated value.
        operand: SsaVarId,
        /// Whether the flag is set when the subtraction borrows.
        set_when_borrowing: bool,
    },
    /// OF of an addition or a subtraction: the signed overflow.
    Overflow {
        /// The left operand.
        left: SsaVarId,
        /// The right operand.
        right: SsaVarId,
        /// The result.
        result: SsaVarId,
        /// Whether the operation subtracts.
        subtraction: bool,
    },
    /// OF of a negation: the operand is the least value.
    NegationOverflow(SsaVarId),
    /// PF: the even parity of the result's low byte.
    Parity(SsaVarId),
    /// AF: bit 4 of `left ^ right ^ result`, the carry out of bit 3, `right`
    /// absent for a negation, whose left operand is zero.
    Adjust {
        /// The left operand, or the negated value.
        left: SsaVarId,
        /// The right operand.
        right: Option<SsaVarId>,
        /// The result.
        result: SsaVarId,
    },
    /// A flag the operation sets to a value whatever its operands.
    Known(bool),
    /// `mask` read from whichever of two flags values a select chooses: the
    /// select of the two reads, each of which folds on its own.
    Chosen {
        /// The select's condition.
        condition: SsaVarId,
        /// The flags it chooses where the condition holds.
        true_flags: SsaVarId,
        /// The flags it chooses otherwise.
        false_flags: SsaVarId,
        /// The bits read.
        mask: FlagsMask,
    },
}

impl ResultFlag {
    /// The read of `mask` from `flags` as the expression it folds to, seen
    /// through the operations that composed the flags ([`route`]): the
    /// expression of the operation that defines them, or the select of the
    /// reads of two flags values a select chooses, which fold in turn, where
    /// an expression states the read of either. `None` where none does: a
    /// multiplication's carry, chosen or not, or a choice between two.
    pub fn read<T: Target>(
        ir: &SsaFunction<T>,
        flags: SsaVarId,
        mask: FlagsMask,
        conventions: FlagConventions,
        allowance: &Allowance,
    ) -> Option<Self> {
        // Whether every flags value the choices from `flags` reach states the
        // read: each value once, however many choices share it.
        let states = |flags: SsaVarId| -> bool {
            let mut pending = vec![flags];
            let mut seen: BTreeSet<SsaVarId> = BTreeSet::new();
            while let Some(flags) = pending.pop() {
                if !seen.insert(flags) {
                    continue;
                }
                match route(ir, flags, mask, allowance) {
                    Some(FlagSource::Bit(_)) => {}
                    Some(FlagSource::Chosen {
                        true_flags,
                        false_flags,
                        ..
                    }) => {
                        pending.push(true_flags);
                        pending.push(false_flags);
                    }
                    Some(FlagSource::Flags(source)) => {
                        let stated = ir
                            .get_definition(source)
                            .and_then(|op| Self::of(op, source, mask, conventions));
                        if stated.is_none() {
                            return false;
                        }
                    }
                    None => {
                        let stated = ir
                            .get_definition(flags)
                            .and_then(|op| Self::of(op, flags, mask, conventions));
                        if stated.is_none() {
                            return false;
                        }
                    }
                }
            }
            true
        };
        match route(ir, flags, mask, allowance) {
            Some(FlagSource::Bit(_)) => None,
            Some(FlagSource::Chosen {
                condition,
                true_flags,
                false_flags,
            }) => (states(true_flags) || states(false_flags)).then_some(Self::Chosen {
                condition,
                true_flags,
                false_flags,
                mask,
            }),
            Some(FlagSource::Flags(source)) => ir
                .get_definition(source)
                .and_then(|op| Self::of(op, source, mask, conventions)),
            None => ir
                .get_definition(flags)
                .and_then(|op| Self::of(op, flags, mask, conventions)),
        }
    }

    /// The flag `mask` of the flags value `flags` that `op` defines, as the
    /// expression of its operands and result it states, where it states one.
    pub fn of<T: Target>(
        op: &SsaOp<T>,
        flags: SsaVarId,
        mask: FlagsMask,
        conventions: FlagConventions,
    ) -> Option<Self> {
        let logical = matches!(
            op,
            SsaOp::And { flags: Some(stated), .. }
                | SsaOp::Or { flags: Some(stated), .. }
                | SsaOp::Xor { flags: Some(stated), .. }
                if *stated == flags
        );
        let subtraction = conventions.subtraction;
        if mask == FlagsMask::ZERO {
            return result_stating_flags(op, flags).map(Self::Zero);
        }
        if mask == FlagsMask::SIGN {
            return result_stating_flags(op, flags).map(Self::Sign);
        }
        if mask == FlagsMask::PARITY {
            return result_stating_flags(op, flags)
                .filter(|_| conventions.parity_and_adjust && !matches!(op, SsaOp::Mul { .. }))
                .map(Self::Parity);
        }
        if (mask == FlagsMask::CARRY || mask == FlagsMask::OVERFLOW) && logical {
            return conventions
                .logic_clears_carry_and_overflow
                .then_some(Self::Known(false));
        }
        match op {
            SsaOp::Add {
                dest,
                left,
                right,
                flags: Some(stated),
            } if *stated == flags => match mask {
                FlagsMask::CARRY => Some(Self::Carry {
                    sum: *dest,
                    left: *left,
                }),
                FlagsMask::OVERFLOW => Some(Self::Overflow {
                    left: *left,
                    right: *right,
                    result: *dest,
                    subtraction: false,
                }),
                FlagsMask::ADJUST if conventions.parity_and_adjust => Some(Self::Adjust {
                    left: *left,
                    right: Some(*right),
                    result: *dest,
                }),
                _ => None,
            },
            SsaOp::Sub {
                dest,
                left,
                right,
                flags: Some(stated),
            } if *stated == flags => match mask {
                FlagsMask::CARRY if subtraction != SubtractionCarry::Unstated => {
                    Some(Self::Borrow {
                        left: *left,
                        right: *right,
                        set_when_borrowing: subtraction == SubtractionCarry::Borrow,
                    })
                }
                FlagsMask::OVERFLOW => Some(Self::Overflow {
                    left: *left,
                    right: *right,
                    result: *dest,
                    subtraction: true,
                }),
                FlagsMask::ADJUST if conventions.parity_and_adjust => Some(Self::Adjust {
                    left: *left,
                    right: Some(*right),
                    result: *dest,
                }),
                _ => None,
            },
            SsaOp::Neg {
                dest,
                operand,
                flags: Some(stated),
            } if *stated == flags => match mask {
                FlagsMask::CARRY if subtraction != SubtractionCarry::Unstated => {
                    Some(Self::NegationBorrow {
                        operand: *operand,
                        set_when_borrowing: subtraction == SubtractionCarry::Borrow,
                    })
                }
                FlagsMask::OVERFLOW => Some(Self::NegationOverflow(*operand)),
                FlagsMask::ADJUST if conventions.parity_and_adjust => Some(Self::Adjust {
                    left: *operand,
                    right: None,
                    result: *dest,
                }),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether the flag is set, where `bits` knows enough of the values its
    /// expression reads to settle it.
    pub fn known(&self, bits: &impl Fn(SsaVarId) -> Option<IntegerBits>) -> Option<bool> {
        // Whether a value is zero: known where it is known whole, and false
        // where a bit of it is known set.
        let zero = |value: IntegerBits| match value.value() {
            Some(value) => Some(value == 0),
            None => (value.ones() != 0).then_some(false),
        };
        match *self {
            Self::Zero(result) => zero(bits(result)?),
            Self::Sign(result) => bits(result)?.sign(),
            // The addition wrapped exactly where its sum came out below its
            // left operand.
            Self::Carry { sum, left } => bits(sum)?.compare(CmpKind::Lt, true, bits(left)?),
            Self::Borrow {
                left,
                right,
                set_when_borrowing,
            } => bits(left)?
                .compare(CmpKind::Lt, true, bits(right)?)
                .map(|borrows| borrows == set_when_borrowing),
            Self::NegationBorrow {
                operand,
                set_when_borrowing,
            } => zero(bits(operand)?).map(|zero| !zero == set_when_borrowing),
            Self::Overflow {
                left,
                right,
                result,
                subtraction,
            } => {
                let (left, right, result) = (bits(left)?, bits(right)?, bits(result)?);
                let crossed = if subtraction {
                    left.xor(right)?.and(left.xor(result)?)?
                } else {
                    left.xor(result)?.and(right.xor(result)?)?
                };
                crossed.sign()
            }
            Self::NegationOverflow(operand) => {
                let operand = bits(operand)?;
                let least = IntegerBits::constant(
                    operand.width(),
                    1u128.checked_shl(operand.width().checked_sub(1)?)?,
                )?;
                operand.compare(CmpKind::Eq, true, least)
            }
            // The even parity of the low byte, where all eight bits are known.
            Self::Parity(result) => {
                let result = bits(result)?;
                let low = (result.zeros() | result.ones()) & 0xff;
                (low == 0xff).then(|| (result.ones() & 0xff).count_ones() % 2 == 0)
            }
            // Bit 4 of `left ^ right ^ result`, the carry out of bit 3.
            Self::Adjust {
                left,
                right,
                result,
            } => {
                let mut sum = bits(left)?.xor(bits(result)?)?;
                if let Some(right) = right {
                    sum = sum.xor(bits(right)?)?;
                }
                let bit = 1u128 << 4;
                if sum.ones() & bit != 0 {
                    Some(true)
                } else if sum.zeros() & bit != 0 {
                    Some(false)
                } else {
                    None
                }
            }
            Self::Known(set) => Some(set),
            Self::Chosen { .. } => None,
        }
    }
}

/// The result an operation states its zero and sign flags from, when
/// `flags` is its flags output and it states them that way.
fn result_stating_flags<T: Target>(op: &SsaOp<T>, flags: SsaVarId) -> Option<SsaVarId> {
    let (dest, stated) = match op {
        SsaOp::Add { dest, flags, .. }
        | SsaOp::Sub { dest, flags, .. }
        | SsaOp::Mul { dest, flags, .. }
        | SsaOp::And { dest, flags, .. }
        | SsaOp::Or { dest, flags, .. }
        | SsaOp::Xor { dest, flags, .. }
        | SsaOp::Shl { dest, flags, .. }
        | SsaOp::Shr { dest, flags, .. }
        | SsaOp::Neg { dest, flags, .. }
        | SsaOp::Not { dest, flags, .. } => (*dest, *flags),
        _ => return None,
    };
    (stated == Some(flags)).then_some(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        budget::WorkBudget,
        ir::{
            SsaBlock, SsaInstruction,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    /// A function with one block holding `ops`, over `count` variables.
    fn function(count: usize, ops: Vec<SsaOp<MockTarget>>) -> SsaFunction<MockTarget> {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        for _ in 0..count {
            ssa.create_variable(VariableOrigin::Phi, 0, DefSite::phi(0), MockType::Unknown);
        }
        let mut block = SsaBlock::new(0);
        for op in ops {
            block.add_instruction(SsaInstruction::synthetic(op));
        }
        block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(block);
        ssa.recompute_uses();
        ssa
    }

    fn v(index: usize) -> SsaVarId {
        SsaVarId::from_index(index)
    }

    /// **A read follows the input its bits came from.** Zero was merged from
    /// `v1`, so a zero read reads `v1`; carry was not, so a carry read reads
    /// `v0`; a read of both spans two inputs and stays where it is.
    #[test]
    fn a_read_follows_the_input_its_bits_came_from() {
        let ssa = function(
            3,
            vec![SsaOp::MergeFlags {
                dest: v(2),
                base: v(0),
                update: v(1),
                mask: FlagsMask::ZERO,
            }],
        );
        assert_eq!(
            route(
                &ssa,
                v(2),
                FlagsMask::ZERO,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Some(FlagSource::Flags(v(1)))
        );
        assert_eq!(
            route(
                &ssa,
                v(2),
                FlagsMask::CARRY,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Some(FlagSource::Flags(v(0)))
        );
        assert_eq!(
            route(
                &ssa,
                v(2),
                FlagsMask::ZERO.union(FlagsMask::CARRY),
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            None
        );
    }

    /// **An inserted bit is its boolean, and the rest pass through.** Through
    /// two steps: the carry read is the boolean `v3`, and a zero read goes past
    /// the insert and the merge to `v1`.
    #[test]
    fn an_inserted_bit_is_its_boolean() {
        let ssa = function(
            5,
            vec![
                SsaOp::MergeFlags {
                    dest: v(2),
                    base: v(0),
                    update: v(1),
                    mask: FlagsMask::ZERO,
                },
                SsaOp::InsertFlag {
                    dest: v(4),
                    base: v(2),
                    bit: v(3),
                    mask: FlagsMask::CARRY,
                },
            ],
        );
        assert_eq!(
            route(
                &ssa,
                v(4),
                FlagsMask::CARRY,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Some(FlagSource::Bit(v(3)))
        );
        assert_eq!(
            route(
                &ssa,
                v(4),
                FlagsMask::ZERO,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Some(FlagSource::Flags(v(1)))
        );
    }

    /// The control: flags no composition defined are already their source.
    #[test]
    fn uncomposed_flags_resolve_to_nothing() {
        let ssa = function(2, vec![]);
        assert_eq!(
            route(
                &ssa,
                v(1),
                FlagsMask::ZERO,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            None
        );
    }
}

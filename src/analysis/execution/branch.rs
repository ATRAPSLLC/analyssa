//! Where control goes from the end of a block.
//!
//! A transfer whose condition the execution knows is decided; one whose
//! condition it does not know may go to any of its targets, and exploring all
//! of them is the explorer's business. A flag-tested branch is decided from the
//! instruction that set the flags, on its result alone: zero and sign are facts
//! about the value, while carry and overflow are facts about how it was
//! computed, whose sense differs between architectures.

use std::fmt;

use crate::{
    analysis::{
        consts::{Machine, OperandLayout},
        execution::{
            alignment::CongruenceLookup,
            memory::Memory,
            span::Span,
            types::TypeLayouts,
            value::{Address, Root, Value},
        },
    },
    ir::{
        block::SsaBlock,
        float::FloatRules,
        function::SsaFunction,
        integer::IntegerBits,
        ops::{CmpKind, FlagCondition, SsaOp, SwitchCases},
        value::ConstValue,
        variable::SsaVarId,
    },
    pointer::PointerSize,
    target::Target,
};

/// Where control goes from the end of a block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// To this block, and nowhere else.
    Goto(usize),
    /// To any of these blocks: the condition is not known.
    Either(Vec<usize>),
    /// Out of the function, by returning.
    Return,
    /// Nowhere: control cannot reach past this point.
    Halt,
    /// Somewhere the execution cannot follow - a thrown exception, or an
    /// indirect jump to a target the function does not list.
    Stuck,
}

/// Decides the transfers of one function.
pub struct Branches<'a, T: Target> {
    /// The function, for the instruction a flags value was set by.
    ssa: &'a SsaFunction<T>,
    /// The width of a native integer, for a constant that states no other.
    ptr_size: PointerSize,
    /// The floating input modes allowed by the host.
    float: FloatRules,
    /// Numeric layouts shared by all paths of the body.
    layouts: Option<&'a TypeLayouts<'a, T>>,
    /// The path's memory, which says what addresses are never null
    /// ([`Memory::never_null`]).
    memory: Option<&'a Memory>,
    /// The path's spans of its values ([`Span`]).
    spans: Option<&'a dyn Fn(SsaVarId) -> Option<Span>>,
    /// The path's knowledge of the low bits of its roots' bases.
    congruences: Option<CongruenceLookup<'a>>,
}

impl<T: Target> fmt::Debug for Branches<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Branches")
            .field("ptr_size", &self.ptr_size)
            .field("float", &self.float)
            .field("layouts", &self.layouts.is_some())
            .field("memory", &self.memory.is_some())
            .field("spans", &self.spans.is_some())
            .field("congruences", &self.congruences)
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target> Branches<'a, T> {
    /// Decides the transfers of `ssa`, on a target whose pointers are
    /// `ptr_size` wide.
    pub const fn new(ssa: &'a SsaFunction<T>, ptr_size: PointerSize) -> Self {
        Self {
            ssa,
            ptr_size,
            float: FloatRules::NONE,
            layouts: None,
            memory: None,
            spans: None,
            congruences: None,
        }
    }

    /// Installs the path's spans of its values: an equality one side's
    /// known bits admit no number of the other side's span of cannot hold
    /// ([`Span::admits`]).
    pub const fn with_spans(mut self, spans: &'a dyn Fn(SsaVarId) -> Option<Span>) -> Self {
        self.spans = Some(spans);
        self
    }

    /// Installs the path's knowledge of the low bits of its roots' bases,
    /// which an address's own known bits are.
    pub const fn with_congruences(mut self, congruences: CongruenceLookup<'a>) -> Self {
        self.congruences = Some(congruences);
        self
    }

    /// Installs the path's memory, which says what addresses are never null.
    pub const fn with_memory(mut self, memory: &'a Memory) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Whether `address` is never null: the start of a heap block, or where
    /// the path's memory says so ([`Memory::never_null`]).
    fn never_null(&self, address: Address) -> bool {
        address.never_null() || self.memory.is_some_and(|memory| memory.never_null(address))
    }

    /// A condition's truth ([`Value::truth`]), an address that is never null
    /// true.
    fn truth(&self, condition: &Value<T>) -> Option<bool> {
        match condition {
            Value::Addr(address) if self.never_null(*address) => Some(true),
            _ => condition.truth(),
        }
    }

    /// Installs the host's floating input-mode contract.
    pub const fn with_float_rules(mut self, rules: FloatRules) -> Self {
        self.float = rules;
        self
    }

    /// Installs this body's shared numeric layouts.
    pub const fn with_layouts(mut self, layouts: &'a TypeLayouts<'a, T>) -> Self {
        self.layouts = Some(layouts);
        self
    }

    /// Reads a comparison input through the same layout cache as scalar
    /// execution, where one is installed.
    fn operand_layout(&self, value: SsaVarId) -> OperandLayout {
        match self.layouts {
            Some(layouts) => layouts.operand(value),
            None => OperandLayout::of(self.ssa, value),
        }
    }

    /// Decides where control goes from the end of `block`.
    ///
    /// # Arguments
    ///
    /// * `block` - The block.
    /// * `value` - What the execution knows about each value.
    pub fn decide(&self, block: &SsaBlock<T>, value: impl Fn(SsaVarId) -> Value<T>) -> Decision {
        let Some(terminator) = block.control_terminator() else {
            return match block.successors().as_slice() {
                [] => Decision::Halt,
                [only] => Decision::Goto(*only),
                many => Decision::Either(many.to_vec()),
            };
        };
        match terminator {
            SsaOp::Jump { target } | SsaOp::Leave { target } => Decision::Goto(*target),
            SsaOp::Branch {
                condition,
                true_target,
                false_target,
            } => Self::two_way(self.truth(&value(*condition)), *true_target, *false_target),
            SsaOp::BranchCmp {
                left,
                right,
                cmp,
                unsigned,
                true_target,
                false_target,
            } => {
                let (left_value, right_value) = (value(*left), value(*right));
                Self::two_way(
                    self.compare(
                        *cmp,
                        *unsigned,
                        &self.comparison_value(*left, left_value.clone()),
                        &self.comparison_value(*right, right_value.clone()),
                    )
                    .or_else(|| {
                        self.compare_bits(
                            *cmp,
                            *unsigned,
                            (*left, &left_value),
                            (*right, &right_value),
                        )
                    })
                    .or_else(|| {
                        self.compare_spans(*cmp, (*left, &left_value), (*right, &right_value))
                    }),
                    *true_target,
                    *false_target,
                )
            }
            SsaOp::BranchFlags {
                flags,
                condition,
                true_target,
                false_target,
            } => Self::two_way(
                self.flag(*flags, *condition, &value),
                *true_target,
                *false_target,
            ),
            SsaOp::Switch {
                value: selector,
                cases,
                default,
            } => {
                let held = value(*selector);
                let pattern = self
                    .comparison_value(*selector, held.clone())
                    .constant()
                    .and_then(|constant| constant.scalar_integer_pattern(self.ptr_size));
                match pattern {
                    Some((bits, width)) => {
                        Decision::Goto(cases.select(bits, width).unwrap_or(*default))
                    }
                    None => Self::cases(held.integer_bits(), cases, *default),
                }
            }
            SsaOp::IndirectBranch {
                resolved_targets, ..
            } => match resolved_targets.as_slice() {
                [] => Decision::Stuck,
                [only] => Decision::Goto(*only),
                many => Decision::Either(many.to_vec()),
            },
            SsaOp::Return { .. } | SsaOp::InterruptReturn => Decision::Return,
            SsaOp::Unreachable => Decision::Halt,
            _ => Decision::Stuck,
        }
    }

    /// A two-way transfer, decided when `taken` is known.
    fn two_way(taken: Option<bool>, true_target: usize, false_target: usize) -> Decision {
        match taken {
            Some(true) => Decision::Goto(true_target),
            Some(false) => Decision::Goto(false_target),
            None if true_target == false_target => Decision::Goto(true_target),
            None => Decision::Either(vec![true_target, false_target]),
        }
    }

    /// Where a switch on a selector not known whole goes: each case whose key
    /// the selector's known bits admit, and the default unless the admitted
    /// keys are every value those bits allow. No bits admit every case and the
    /// default.
    fn cases(bits: Option<IntegerBits>, cases: &SwitchCases, default: usize) -> Decision {
        let mut all: Vec<usize> = match bits {
            None => cases.targets().chain([default]).collect(),
            Some(bits) => {
                // Each key reduced to the selector's width; a key whose bits
                // contradict a known bit is no value the selector holds.
                let mut admitted: Vec<(u128, usize)> = cases
                    .iter()
                    .map(|(key, target)| (i128::from(key).cast_unsigned() & bits.mask(), target))
                    .filter(|(key, _)| {
                        IntegerBits::constant(bits.width(), *key).is_some_and(|case| {
                            bits.compare(CmpKind::Eq, true, case) != Some(false)
                        })
                    })
                    .collect();
                // Two keys equal in the width are one value; the lower key's
                // case is the one taken, and a stable sort keeps it first.
                admitted.sort_by_key(|(key, _)| *key);
                admitted.dedup_by_key(|(key, _)| *key);
                let unknown = (bits.mask() & !(bits.zeros() | bits.ones())).count_ones();
                let covered = 1u128
                    .checked_shl(unknown)
                    .and_then(|allowed| usize::try_from(allowed).ok())
                    .is_some_and(|allowed| admitted.len() == allowed);
                admitted
                    .into_iter()
                    .map(|(_, target)| target)
                    .chain((!covered).then_some(default))
                    .collect()
            }
        };
        all.sort_unstable();
        all.dedup();
        match all.as_slice() {
            [only] => Decision::Goto(*only),
            _ => Decision::Either(all),
        }
    }

    /// Reads comparison data at the source variable's declared layout.
    fn comparison_value(&self, var: SsaVarId, value: Value<T>) -> Value<T> {
        match value {
            Value::Const(constant) => self
                .operand_layout(var)
                .read_comparison(constant, self.ptr_size)
                .map_or(Value::Unknown, Value::Const),
            Value::Addr(_) if matches!(self.operand_layout(var), OperandLayout::Float(_)) => {
                Value::Unknown
            }
            other => other,
        }
    }

    /// Whether `left cmp right` holds, when the known bits of a partially
    /// known operand settle it: each operand read at its declared integer
    /// layout, a constant whole. Two constants are [`Self::compare`]'s.
    fn compare_bits(
        &self,
        cmp: CmpKind,
        unsigned: bool,
        left: (SsaVarId, &Value<T>),
        right: (SsaVarId, &Value<T>),
    ) -> Option<bool> {
        if !matches!(left.1, Value::Integer(_)) && !matches!(right.1, Value::Integer(_)) {
            return None;
        }
        let machine = Machine::new(self.ptr_size, None, self.float);
        let bits = |(var, value): (SsaVarId, &Value<T>)| match value {
            Value::Integer(_) => value.integer_bits(),
            Value::Const(constant) => {
                machine.constant_integer_bits(constant, self.operand_layout(var))
            }
            _ => None,
        };
        bits(left)?.compare(cmp, unsigned, bits(right)?)
    }

    /// Whether the equality `cmp` asks holds, where one side's known bits
    /// admit no number the other side spans ([`Span::admits`]): they are then
    /// unequal. An address's known bits are those its root's alignment fixes.
    fn compare_spans(
        &self,
        cmp: CmpKind,
        left: (SsaVarId, &Value<T>),
        right: (SsaVarId, &Value<T>),
    ) -> Option<bool> {
        if !matches!(cmp, CmpKind::Eq | CmpKind::Ne) {
            return None;
        }
        let spans = self.spans?;
        let machine = Machine::new(self.ptr_size, None, self.float);
        let facts = |(var, value): (SsaVarId, &Value<T>)| {
            (
                value.known_bits(self.operand_layout(var), machine, |address, width| {
                    self.congruences?.low_bits(address, width)
                }),
                spans(var),
            )
        };
        Span::apart(facts(left), facts(right)).then_some(cmp == CmpKind::Ne)
    }

    /// Whether `left cmp right` holds, when that is known.
    fn compare(
        &self,
        cmp: CmpKind,
        unsigned: bool,
        left: &Value<T>,
        right: &Value<T>,
    ) -> Option<bool> {
        match (left, right) {
            (Value::Const(left), Value::Const(right)) => {
                Machine::new(self.ptr_size, None, self.float)
                    .compare_values(left, right, cmp, unsigned)
            }
            (Value::Addr(left), Value::Addr(right)) => {
                if left.root() != right.root() {
                    return None;
                }
                if matches!(cmp, CmpKind::Eq | CmpKind::Ne) {
                    let equal = left.offset() == right.offset();
                    return Some(if cmp == CmpKind::Eq { equal } else { !equal });
                }
                // Relative coordinates do not establish target ordering: an
                // unknown base may place either pointer across the signed or
                // unsigned wrap. Number coordinates are actual target bits.
                if left.root() != Root::Number {
                    return None;
                }
                let numeric_unsigned = unsigned || self.ptr_size.bits() > 64;
                let (left, right) = if numeric_unsigned {
                    (
                        ConstValue::U64(self.ptr_size.mask_unsigned(left.offset().cast_unsigned())),
                        ConstValue::U64(
                            self.ptr_size.mask_unsigned(right.offset().cast_unsigned()),
                        ),
                    )
                } else {
                    (
                        ConstValue::I64(self.ptr_size.mask_signed(left.offset())),
                        ConstValue::I64(self.ptr_size.mask_signed(right.offset())),
                    )
                };
                self.compare(
                    cmp,
                    numeric_unsigned,
                    &Value::Const(left),
                    &Value::Const(right),
                )
            }

            (Value::Addr(address), Value::Const(constant))
            | (Value::Const(constant), Value::Addr(address))
                if constant.is_zero() && self.never_null(*address) =>
            {
                match cmp {
                    CmpKind::Eq => Some(false),
                    CmpKind::Ne => Some(true),
                    CmpKind::Lt | CmpKind::Le | CmpKind::Gt | CmpKind::Ge => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `condition` holds of the flags `flags` names: where the run
    /// knows the bit it tests of the flags word itself, as a flag read of it
    /// ([`SsaOp::ReadFlags`]) does, and otherwise where the result of the
    /// instruction that set them is known.
    ///
    /// A word the code composes of flag bits (`adc`'s carry inserted beside
    /// the rest, [`SsaOp::InsertFlag`]) describes no result; only its bits
    /// say what a branch on it does.
    fn flag(
        &self,
        flags: SsaVarId,
        condition: FlagCondition,
        value: &impl Fn(SsaVarId) -> Value<T>,
    ) -> Option<bool> {
        // A word known whole is a constant, one known in part a partial
        // integer.
        let word = match value(flags) {
            Value::Const(word) => word
                .as_u64()
                .and_then(|word| IntegerBits::constant(64, u128::from(word))),
            held => held.integer_bits(),
        };
        if let Some(holds) = word.and_then(|word| condition.holds_in_word(word)) {
            return Some(holds);
        }
        let result = self.ssa.flag_source(flags)?;
        let op = self.ssa.recorded_definition(flags)?.op();
        let result = value(result);
        // A result that is an address never null is no zero.
        if let Value::Addr(address) = result
            && self.never_null(address)
        {
            return match condition {
                FlagCondition::Zero => Some(false),
                FlagCondition::NotZero => Some(true),
                _ => None,
            };
        }
        // A partially known result settles what its known bits do: zero is
        // ruled out by a bit known set, the sign by a known sign bit.
        if let Some(bits) = result.integer_bits() {
            let zero = match bits.value() {
                Some(value) => Some(value == 0),
                None => (bits.ones() != 0).then_some(false),
            };
            return match condition {
                FlagCondition::Zero => zero,
                FlagCondition::NotZero => zero.map(|zero| !zero),
                FlagCondition::Negative => bits.sign(),
                FlagCondition::Positive => bits.sign().map(|sign| !sign),
                FlagCondition::Carry
                | FlagCondition::NotCarry
                | FlagCondition::Overflow
                | FlagCondition::NotOverflow
                | FlagCondition::ParityEven
                | FlagCondition::ParityOdd => None,
            };
        }
        let constant = result.constant()?;
        let bits = match self.layouts {
            Some(layouts) => layouts.destination(op).bits,
            None => op.dest().and_then(|var| self.ssa.bit_width(var)),
        }
        .or_else(|| constant.bit_width(self.ptr_size))?;
        let raw = constant
            .as_u64()
            .or_else(|| constant.as_i64().map(i64::cast_unsigned))?;
        let mask = 1u64
            .checked_shl(bits)
            .map_or(u64::MAX, |bound| bound.wrapping_sub(1));
        let masked = raw & mask;
        let sign = bits
            .checked_sub(1)
            .and_then(|top| masked.checked_shr(top))
            .is_some_and(|bit| bit & 1 == 1);
        match condition {
            FlagCondition::Zero => Some(masked == 0),
            FlagCondition::NotZero => Some(masked != 0),
            FlagCondition::Negative => Some(sign),
            FlagCondition::Positive => Some(!sign),
            FlagCondition::Carry
            | FlagCondition::NotCarry
            | FlagCondition::Overflow
            | FlagCondition::NotOverflow
            | FlagCondition::ParityEven
            | FlagCondition::ParityOdd => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::process;

    use super::*;
    use crate::{
        analysis::execution::{Address, PartialInteger},
        ir::function::{SsaDefSpec, SsaFunctionBuilder},
        testing::{MockTarget, MockType},
    };

    /// Ends the test: a fixture the builder rejects is a broken test.
    fn abort<E, R>(_: E) -> R {
        process::abort()
    }

    /// Every value unknown.
    fn nothing(_: SsaVarId) -> Value<MockTarget> {
        Value::Unknown
    }

    /// A compare-and-branch on two values, and the function holding it.
    fn compare_block(cmp: CmpKind) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId) {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let (left, right) = builder
            .in_block(0, |b| {
                let left = b.const_i32(SsaDefSpec::tmp(MockType::I32), 0)?;
                let right = b.const_i32(SsaDefSpec::tmp(MockType::I32), 0)?;
                b.branch_cmp(left, right, cmp, false, 1, 2)?;
                Ok((left, right))
            })
            .unwrap_or_else(abort);
        for block in [1, 2] {
            builder
                .in_block(block, |b| b.ret(None))
                .unwrap_or_else(abort);
        }
        (builder.finish().unwrap_or_else(abort), left, right)
    }

    /// A known comparison is decided; an unknown one may go either way.
    #[test]
    fn a_comparison_decides_when_known() {
        let (ssa, left, right) = compare_block(CmpKind::Lt);
        let block = ssa.block(0).unwrap_or_else(|| abort(()));
        let branches = Branches::new(&ssa, PointerSize::Bit64);
        let values = |var: SsaVarId| {
            if var == left {
                Value::Const(ConstValue::I32(-1))
            } else if var == right {
                Value::Const(ConstValue::I32(3))
            } else {
                Value::Unknown
            }
        };
        assert_eq!(branches.decide(block, values), Decision::Goto(1));
        assert_eq!(
            branches.decide(block, nothing),
            Decision::Either(vec![1, 2])
        );
    }

    /// Equality uses relative offsets; a displaced stack pointer has unknown nullness.
    #[test]
    fn addresses_compare_under_one_root() {
        let (ssa, left, right) = compare_block(CmpKind::Ne);
        let block = ssa.block(0).unwrap_or_else(|| abort(()));
        let branches = Branches::new(&ssa, PointerSize::Bit64);
        let stack = |offset| Value::Addr(Address::new(Root::Stack, offset, PointerSize::Bit64));
        let same = |var: SsaVarId| {
            if var == left || var == right {
                stack(-8)
            } else {
                Value::Unknown
            }
        };
        assert_eq!(branches.decide(block, same), Decision::Goto(2));
        let null_check = |var: SsaVarId| {
            if var == left {
                stack(-8)
            } else if var == right {
                Value::Const(ConstValue::I64(0))
            } else {
                Value::Unknown
            }
        };
        assert_eq!(
            branches.decide(block, null_check),
            Decision::Either(vec![1, 2])
        );
    }

    /// A flag-tested branch reads the zero and sign of the flag-setting
    /// result, and never its carry.
    #[test]
    fn flags_decide_on_the_result_only() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let (sum, flags) = builder
            .in_block(0, |b| {
                let one = b.const_i32(SsaDefSpec::tmp(MockType::I32), 1)?;
                let (sum, flags) = b.add_with_flags(
                    SsaDefSpec::tmp(MockType::I32),
                    SsaDefSpec::tmp(MockType::I32),
                    one,
                    one,
                )?;
                b.branch_flags(flags, FlagCondition::Zero, 1, 2)?;
                Ok((sum, flags))
            })
            .unwrap_or_else(abort);
        for block in [1, 2] {
            builder
                .in_block(block, |b| b.ret(None))
                .unwrap_or_else(abort);
        }
        let ssa = builder.finish().unwrap_or_else(abort);
        let block = ssa.block(0).unwrap_or_else(|| abort(()));
        let branches = Branches::new(&ssa, PointerSize::Bit64);
        let zero = |var: SsaVarId| {
            if var == sum {
                Value::Const(ConstValue::I32(0))
            } else {
                Value::Unknown
            }
        };
        assert_eq!(branches.decide(block, zero), Decision::Goto(1));
        let negative = |var: SsaVarId| {
            if var == sum {
                Value::Const(ConstValue::I32(-5))
            } else {
                Value::Unknown
            }
        };
        assert_eq!(branches.decide(block, negative), Decision::Goto(2));
        assert_ne!(sum, flags);
    }

    /// A known switch selector goes to its case or the default; an unknown
    /// one to every distinct target.
    #[test]
    fn a_switch_decides_by_its_selector() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let selector = builder
            .in_block(0, |b| {
                let selector = b.const_i32(SsaDefSpec::tmp(MockType::I32), 0)?;
                b.switch(selector, SwitchCases::dense(vec![1, 2, 1]), 3)?;
                Ok(selector)
            })
            .unwrap_or_else(abort);
        for block in [1, 2, 3] {
            builder
                .in_block(block, |b| b.ret(None))
                .unwrap_or_else(abort);
        }
        let ssa = builder.finish().unwrap_or_else(abort);
        let block = ssa.block(0).unwrap_or_else(|| abort(()));
        let branches = Branches::new(&ssa, PointerSize::Bit64);
        let pick = |index: u32| {
            move |var: SsaVarId| {
                if var == selector {
                    Value::Const(ConstValue::U32(index))
                } else {
                    Value::Unknown
                }
            }
        };
        assert_eq!(branches.decide(block, pick(1)), Decision::Goto(2));
        assert_eq!(branches.decide(block, pick(9)), Decision::Goto(3));
        assert_eq!(
            branches.decide(block, nothing),
            Decision::Either(vec![1, 2, 3])
        );
    }

    /// A keyed switch matches its keys in the selector's width: a negative key
    /// matches the selector's two's-complement bits, and a selector held as
    /// partial bits reaches each key those bits admit, plus the default unless
    /// the admitted keys are every value the bits allow.
    #[test]
    fn a_keyed_switch_decides_by_key_in_the_selector_width() {
        let keyed = |cases: Vec<(i64, usize)>| {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
            let cases = SwitchCases::keyed(cases).expect("distinct keys");
            let selector = builder
                .in_block(0, |b| {
                    let selector = b.const_i32(SsaDefSpec::tmp(MockType::I32), 0)?;
                    b.switch(selector, cases, 3)?;
                    Ok(selector)
                })
                .unwrap_or_else(abort);
            for block in [1, 2, 3] {
                builder
                    .in_block(block, |b| b.ret(None))
                    .unwrap_or_else(abort);
            }
            (builder.finish().unwrap_or_else(abort), selector)
        };
        let holding = |selector: SsaVarId, held: Value<MockTarget>| {
            move |var: SsaVarId| {
                if var == selector {
                    held.clone()
                } else {
                    Value::Unknown
                }
            }
        };
        // Bit 4 alone unknown: the selector is 0 or 16.
        let zero_or_sixteen = || {
            IntegerBits::new(32, 0xffff_ffef, 0)
                .and_then(PartialInteger::of_numbers)
                .map(Value::Integer)
                .unwrap_or_else(|| abort(()))
        };

        let (ssa, selector) = keyed(vec![(-1, 1), (16, 2)]);
        let block = ssa.block(0).unwrap_or_else(|| abort(()));
        let branches = Branches::new(&ssa, PointerSize::Bit64);
        assert_eq!(
            branches.decide(block, holding(selector, Value::Const(ConstValue::I32(-1)))),
            Decision::Goto(1)
        );
        assert_eq!(
            branches.decide(
                block,
                holding(selector, Value::Const(ConstValue::U32(0xffff_ffff)))
            ),
            Decision::Goto(1),
            "the same bits read unsigned"
        );
        assert_eq!(
            branches.decide(block, holding(selector, Value::Const(ConstValue::I32(16)))),
            Decision::Goto(2)
        );
        assert_eq!(
            branches.decide(block, holding(selector, Value::Const(ConstValue::I32(15)))),
            Decision::Goto(3)
        );
        assert_eq!(
            branches.decide(block, holding(selector, zero_or_sixteen())),
            Decision::Either(vec![2, 3]),
            "key -1 contradicts the known bits; 0 takes the default"
        );

        let (ssa, selector) = keyed(vec![(0, 1), (16, 2)]);
        let block = ssa.block(0).unwrap_or_else(|| abort(()));
        let branches = Branches::new(&ssa, PointerSize::Bit64);
        assert_eq!(
            branches.decide(block, holding(selector, zero_or_sixteen())),
            Decision::Either(vec![1, 2]),
            "both values the bits allow are keys: no default"
        );
    }

    /// Target order compares concrete bits, while relative offsets cannot establish it.
    #[test]
    fn pointer_order_and_nullness_need_the_correct_coordinate_contract() {
        let (ssa, _, _) = compare_block(CmpKind::Lt);
        let branches = Branches::<MockTarget>::new(&ssa, PointerSize::Bit8);
        let number = |offset| Value::Addr(Address::new(Root::Number, offset, PointerSize::Bit8));
        assert_eq!(
            branches.compare(CmpKind::Lt, true, &number(0), &number(255)),
            Some(true)
        );
        assert_eq!(
            branches.compare(CmpKind::Lt, false, &number(0), &number(255)),
            Some(false)
        );
        assert_eq!(
            branches.compare(CmpKind::Gt, true, &number(255), &number(0)),
            Some(true)
        );
        for root in [
            Root::Symbol,
            Root::Stack,
            Root::StackFrame(1),
            Root::Heap(0),
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(0),
                run: 0,
            },
        ] {
            let first = Value::Addr(Address::new(root, 0, PointerSize::Bit8));
            let last = Value::Addr(Address::new(root, 255, PointerSize::Bit8));
            assert_eq!(branches.compare(CmpKind::Lt, true, &first, &last), None);
            assert_eq!(branches.compare(CmpKind::Lt, false, &first, &last), None);
            assert_eq!(last.truth(), None);
        }
        assert_eq!(
            Value::<MockTarget>::Addr(Address::new(Root::Heap(0), 0, PointerSize::Bit8)).truth(),
            Some(true)
        );
    }

    /// **A branch on a word the code composes of flag bits reads the bit it
    /// tests.** UPX's NRV bit reader tests the carry `adc` left (`adc ebx,
    /// ebx; jb`), which the lift inserts into the flags word beside the rest;
    /// the word describes no result, so the branch was never decided and
    /// every bit test forked. Each condition is decided by its bit, known set
    /// or clear, as a flag read of the word decides it, and forks where the
    /// word leaves its bit open.
    #[test]
    fn a_composed_flags_word_decides_by_the_bit_it_tests() {
        let conditions = [
            FlagCondition::Carry,
            FlagCondition::NotCarry,
            FlagCondition::Zero,
            FlagCondition::NotZero,
            FlagCondition::Overflow,
            FlagCondition::NotOverflow,
            FlagCondition::Negative,
            FlagCondition::Positive,
            FlagCondition::ParityEven,
            FlagCondition::ParityOdd,
        ];
        for condition in conditions {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
            let word = builder
                .in_block(0, |b| {
                    let base = b.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
                    let bit = b.const_value(SsaDefSpec::tmp(MockType::Bool), ConstValue::True)?;
                    let word =
                        b.emit_def(SsaDefSpec::tmp(MockType::U64), |dest| SsaOp::InsertFlag {
                            dest,
                            base,
                            bit,
                            mask: condition.required_flags(),
                        })?;
                    b.branch_flags(word, condition, 1, 2)?;
                    Ok(word)
                })
                .unwrap_or_else(abort);
            for block in [1, 2] {
                builder
                    .in_block(block, |b| b.ret(None))
                    .unwrap_or_else(abort);
            }
            let ssa = builder.finish().unwrap_or_else(abort);
            let block = ssa.block(0).unwrap_or_else(|| abort(()));
            let branches = Branches::new(&ssa, PointerSize::Bit64);
            let bit = u128::from(condition.required_flags().bits());
            let holding = |zeros: u128, ones: u128| {
                move |var: SsaVarId| {
                    if var == word {
                        Value::partial_integer(
                            IntegerBits::new(64, zeros, ones).unwrap_or_else(|| abort(())),
                            false,
                        )
                    } else {
                        Value::Unknown
                    }
                }
            };
            let (set, clear) = if condition.holds_when_set() {
                (1, 2)
            } else {
                (2, 1)
            };
            assert_eq!(
                branches.decide(block, holding(0, bit)),
                Decision::Goto(set),
                "{condition:?} on a set bit"
            );
            assert_eq!(
                branches.decide(block, holding(bit, 0)),
                Decision::Goto(clear),
                "{condition:?} on a clear bit"
            );
            let others = 0x1ff & !bit;
            assert_eq!(
                branches.decide(block, holding(0, others)),
                Decision::Either(vec![1, 2]),
                "{condition:?} with only the other bits known"
            );
        }
    }
}

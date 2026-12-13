//! What one side of a fork knows from the condition it took.
//!
//! A branch the explorer cannot decide sends a path down each side. Each side
//! is refined by the condition it took, read in the one form [`Question`]
//! reads a branch: a value the side proves equal to a number holds that
//! number, and so does each value the number undoes to
//! ([`Equality::implied`]); a value the side proves ordered against a number
//! keeps the bits that order fixes ([`IntegerBits::bounded`]); a branch's own
//! truth value is the one the side took. A later branch on a refined value,
//! or on one computed from it, then decides, and a side no input satisfies is
//! no path.
//!
//! A refinement is read in place of the value until the value is defined
//! again ([`Frame::refine`]); what the value was defined as is kept, so two
//! paths that join keep the identity both gave it.
//!
//! [`Frame::refine`]: crate::analysis::execution::frame::Frame::refine

use std::cell::OnceCell;

use crate::{
    analysis::{
        consts::{Machine, OperandLayout},
        execution::{
            renaming::{Rename, Renaming},
            state::State,
            types::TypeLayouts,
            value::{Root, Value},
        },
        guards::{Definitions, Equality, Question},
    },
    ir::{
        function::SsaFunction,
        integer::IntegerBits,
        ops::{CmpKind, FlagCondition, SsaOp},
        value::ConstValue,
        variable::SsaVarId,
    },
    target::Target,
};

/// What the conditions a path took establish of one integer: the bits they
/// fix, and the numbers they rule out that the bits still admit.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Facts {
    /// What is known of its bits.
    bits: IntegerBits,
    /// Numbers it is not, in order: each one the bits admit.
    excluded: Vec<u128>,
}

impl Facts {
    /// How many excluded numbers one value keeps; a further inequality is
    /// dropped, which only forgets.
    const EXCLUDED: usize = 4;

    /// What `bits` alone say.
    pub const fn of(bits: IntegerBits) -> Self {
        Self {
            bits,
            excluded: Vec::new(),
        }
    }

    /// What is known of the bits.
    pub const fn bits(&self) -> IntegerBits {
        self.bits
    }

    /// These facts with `value cmp bound` holding as well, compared unsigned
    /// or two's complement; `None` when no value they admit satisfies it.
    ///
    /// An order or equality adds the bits it fixes
    /// ([`IntegerBits::bounded`]) and keeps the excluded numbers the new bits
    /// still admit; an inequality excludes its number, where the bits admit
    /// it. A number excluded is never the value.
    #[must_use]
    pub fn bounded(&self, cmp: CmpKind, unsigned: bool, bound: u128) -> Option<Self> {
        let bound = bound & self.bits.mask();
        if cmp == CmpKind::Ne {
            if self.bits.value() == Some(bound) {
                return None;
            }
            let mut excluded = self.excluded.clone();
            if self.admits(bound)
                && excluded.len() < Self::EXCLUDED
                && let Err(at) = excluded.binary_search(&bound)
            {
                excluded.insert(at, bound);
            }
            return Some(Self {
                bits: self.bits,
                excluded,
            });
        }
        let bits = self.bits.bounded(cmp, unsigned, bound)?;
        let narrowed = Self::of(bits);
        let excluded: Vec<u128> = self
            .excluded
            .iter()
            .copied()
            .filter(|number| narrowed.admits(*number))
            .collect();
        if bits.value().is_some_and(|value| excluded.contains(&value)) {
            return None;
        }
        Some(Self { bits, excluded })
    }

    /// Whether the bits admit `number`.
    fn admits(&self, number: u128) -> bool {
        IntegerBits::constant(self.bits.width(), number)
            .is_some_and(|number| self.bits.compare(CmpKind::Eq, true, number) != Some(false))
    }
}

/// What the conditions a path took establish of one value: what the value
/// is read as, and the facts that say so, which identify the refinement.
#[derive(Debug, Clone, PartialEq)]
pub struct Refined<T: Target> {
    /// What the value is read as.
    value: Value<T>,
    /// What is known of it.
    facts: Facts,
}

impl<T: Target> Rename for Refined<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self { value, facts: _ } = self;
        value.rename(renaming);
    }
}

impl<T: Target> Refined<T> {
    /// What the value is read as.
    pub const fn value(&self) -> &Value<T> {
        &self.value
    }

    /// What is known of it.
    pub const fn facts(&self) -> &Facts {
        &self.facts
    }
}

/// What one function's forks are refined through: derived from the function
/// once a fork in it first needs it, and shared by every path through it.
pub struct Conditions<T: Target> {
    /// The function's definitions, which a question and an equality are read
    /// through.
    definitions: OnceCell<Definitions<T>>,
}

impl<T: Target> Default for Conditions<T> {
    fn default() -> Self {
        Self {
            definitions: OnceCell::new(),
        }
    }
}

impl<T: Target> Conditions<T> {
    /// The definitions of `ssa`, the function these conditions are of.
    pub fn definitions(&self, ssa: &SsaFunction<T>) -> &Definitions<T> {
        self.definitions.get_or_init(|| Definitions::of(ssa))
    }
}

/// The sides of one function's forks, each refined by the condition it
/// took.
pub struct Taken<'a, T: Target> {
    /// The function whose terminators fork.
    ssa: &'a SsaFunction<T>,
    /// Its definitions, which a question and an equality are read through.
    definitions: &'a Definitions<T>,
    /// The declared layout of each of its values.
    layouts: &'a TypeLayouts<'a, T>,
    /// The machine whose integers the values are.
    machine: Machine,
}

impl<'a, T: Target> Taken<'a, T> {
    /// The sides of `ssa`'s forks, read through `definitions` at `layouts`.
    pub const fn new(
        ssa: &'a SsaFunction<T>,
        definitions: &'a Definitions<T>,
        layouts: &'a TypeLayouts<'a, T>,
        machine: Machine,
    ) -> Self {
        Self {
            ssa,
            definitions,
            layouts,
            machine,
        }
    }

    /// Refines `state` by the condition `terminator` took to send it to
    /// `target`; `false` when no input satisfies that condition together
    /// with what `state` already holds, so the side is no path.
    ///
    /// A terminator that asks no question, and a switch case reached by
    /// several indices, refine nothing.
    pub fn refine(&self, terminator: &SsaOp<T>, target: usize, state: &mut State<T>) -> bool {
        match terminator {
            SsaOp::Branch {
                condition,
                true_target,
                ..
            } => {
                let taken = target == *true_target;
                if !self.truth(*condition, taken, state) {
                    return false;
                }
                let (question, holds) = Question::of_value(*condition, self.definitions);
                self.answered(question, taken == holds, state)
            }
            SsaOp::BranchCmp { true_target, .. } | SsaOp::BranchFlags { true_target, .. } => {
                Question::of_terminator(terminator, self.definitions).is_none_or(
                    |(question, holds)| {
                        self.answered(question, (target == *true_target) == holds, state)
                    },
                )
            }
            SsaOp::Switch {
                value,
                cases,
                default,
            } => {
                let Some(width) = self
                    .layouts
                    .operand(*value)
                    .scalar_integer()
                    .map(|ty| ty.bits())
                else {
                    return true;
                };
                let Some(mask) = IntegerBits::unknown(width).map(IntegerBits::mask) else {
                    return true;
                };
                let reduce = |key: i64| i128::from(key).cast_unsigned() & mask;
                let mut keys = cases.keys_to(target);
                match (keys.next(), keys.next()) {
                    // The one key that leads here is the selector's value.
                    (Some(key), None) if target != *default => {
                        self.settle(*value, CmpKind::Eq, true, reduce(key), state)
                    }
                    // The default: the selector is past an index table, or
                    // equal to none of the keys.
                    (None, _) if target == *default => match cases.as_indexed() {
                        Some(targets) => u128::try_from(targets.len()).is_ok_and(|count| {
                            count <= mask && self.settle(*value, CmpKind::Ge, true, count, state)
                        }),
                        None => cases
                            .keys()
                            .all(|key| self.settle(*value, CmpKind::Ne, true, reduce(key), state)),
                    },
                    _ => true,
                }
            }
            _ => true,
        }
    }

    /// Refines `value` by its bits `ones` holding set and `zeros` clear, as a
    /// side of a fork over flags a model tests decides them
    /// ([`CallModel::flag_tests`]); `false` when what `state` already holds
    /// of the value has one of them otherwise, so the side is no path.
    ///
    /// Bits that leave the value whole settle it as an equality, which
    /// refines each value it undoes to as well ([`Equality::implied`]): a
    /// copy of it, or what it was computed from where the computation
    /// undoes. Others leave it read as the partial integer they make it.
    ///
    /// [`CallModel::flag_tests`]: crate::analysis::execution::CallModel::flag_tests
    pub fn fix(&self, value: SsaVarId, ones: u128, zeros: u128, state: &mut State<T>) -> bool {
        let layout = self.layouts.operand(value);
        let Some(width) = layout.scalar_integer().map(|ty| ty.bits()) else {
            return true;
        };
        let Some(mask) = IntegerBits::unknown(width).map(IntegerBits::mask) else {
            return true;
        };
        let Some(fixed) = IntegerBits::new(width, zeros & mask, ones & mask) else {
            return false;
        };
        let refined = state
            .frame()
            .and_then(|frame| frame.refinement(value))
            .map(|refined| refined.facts.bits());
        let held = state.value(value);
        let known = refined
            .or_else(|| self.known(&held, layout))
            .or_else(|| IntegerBits::unknown(width));
        let Some(both) = known.and_then(|known| known.meet(fixed)) else {
            return false;
        };
        if let Some(whole) = both.value() {
            return self.settle(value, CmpKind::Eq, true, whole, state);
        }
        if known == Some(both)
            || matches!(held, Value::Addr(_) | Value::Within { .. })
            || held.may_reference_stack()
        {
            return true;
        }
        state.refine(
            value,
            Some(Refined {
                value: Value::integer_like(both, &held),
                facts: Facts::of(both),
            }),
        );
        true
    }

    /// Fixes the truth value `condition` and each truth value it was copied
    /// or negated from to the one the side `taken` holds; `false` when one
    /// already holds the other.
    fn truth(&self, condition: SsaVarId, taken: bool, state: &mut State<T>) -> bool {
        let (mut current, mut holds) = (condition, taken);
        for _ in 0..self.definitions.values() {
            if !matches!(self.layouts.operand(current), OperandLayout::Boolean) {
                return true;
            }
            match state.value(current) {
                Value::Const(constant) => {
                    if constant.as_bool().is_some_and(|held| held != holds) {
                        return false;
                    }
                }
                _ => state.refine(
                    current,
                    IntegerBits::constant(1, u128::from(holds)).map(|bits| Refined {
                        value: Value::Const(ConstValue::from_bool(holds)),
                        facts: Facts::of(bits),
                    }),
                ),
            }
            match self.definitions.get_definition(current) {
                Some(SsaOp::Copy { src, .. }) => current = *src,
                Some(SsaOp::BoolNot { value, .. }) => {
                    current = *value;
                    holds = !holds;
                }
                _ => return true,
            }
        }
        true
    }

    /// Refines `state` by `question` answered `held`; `false` when nothing
    /// it holds answers so.
    fn answered(&self, question: Question, held: bool, state: &mut State<T>) -> bool {
        match question {
            Question::Compare {
                left,
                right,
                cmp,
                unsigned,
            } => {
                if [left, right]
                    .iter()
                    .any(|value| matches!(self.layouts.operand(*value), OperandLayout::Float(_)))
                {
                    return true;
                }
                let cmp = if held { cmp } else { cmp.negated() };
                // A pointer the paths that met keep offsets of, compared with
                // an address under its root, lies where the comparison holds.
                for (value, other, cmp) in [(left, right, cmp), (right, left, cmp.swapped())] {
                    let Some(span) = state.frame().and_then(|frame| frame.span(value)) else {
                        continue;
                    };
                    let Value::Addr(address) = state.value(other) else {
                        continue;
                    };
                    if span.root() != Some(address.root()) {
                        continue;
                    }
                    match span.bounded_by(cmp, address.offset(), false) {
                        None => return false,
                        Some(narrowed) if narrowed != span => state.narrow_span(value, narrowed),
                        Some(_) => {}
                    }
                }
                let (left_bound, right_bound) = (self.whole(left, state), self.whole(right, state));
                right_bound.is_none_or(|bound| self.settle(left, cmp, unsigned, bound, state))
                    && left_bound.is_none_or(|bound| {
                        self.settle(right, cmp.swapped(), unsigned, bound, state)
                    })
            }
            Question::Flags { flags, condition } => {
                // The flags describe the result of the operation that set
                // them, where it has one besides them.
                let Some(result) = self
                    .ssa
                    .recorded_definition(flags)
                    .and_then(|definition| definition.op().dest())
                    .filter(|result| *result != flags)
                else {
                    return true;
                };
                let condition = if held { condition } else { condition.negated() };
                let (cmp, unsigned) = match condition {
                    FlagCondition::Zero => (CmpKind::Eq, true),
                    FlagCondition::NotZero => (CmpKind::Ne, true),
                    FlagCondition::Negative => (CmpKind::Lt, false),
                    FlagCondition::Positive => (CmpKind::Ge, false),
                    FlagCondition::Carry
                    | FlagCondition::NotCarry
                    | FlagCondition::Overflow
                    | FlagCondition::NotOverflow
                    | FlagCondition::ParityEven
                    | FlagCondition::ParityOdd => return true,
                };
                self.settle(result, cmp, unsigned, 0, state)
            }
            Question::Value(value) => {
                let cmp = if held { CmpKind::Ne } else { CmpKind::Eq };
                self.settle(value, cmp, true, 0, state)
            }
        }
    }

    /// The number `value` holds on this path, where it holds one whole: its
    /// bits at its declared integer layout.
    fn whole(&self, value: SsaVarId, state: &State<T>) -> Option<u128> {
        let layout = self.layouts.operand(value);
        self.known(&state.value(value), layout)?.value()
    }

    /// What is known of the bits of `held`, read at `layout`: a constant
    /// whole, a partial integer as far as it is known, a numeric address as
    /// its number. An address of any other root is no number known here.
    fn known(&self, held: &Value<T>, layout: OperandLayout) -> Option<IntegerBits> {
        let width = layout.scalar_integer()?.bits();
        match held {
            Value::Const(constant) => self.machine.constant_integer_bits(constant, layout),
            Value::Integer(_) => held.integer_bits().filter(|bits| bits.width() == width),
            Value::Addr(address) if address.root() == Root::Number => {
                IntegerBits::constant(width, u128::from(address.offset().cast_unsigned()))
            }
            Value::Addr(_) | Value::Within { .. } | Value::StackDerived | Value::Unknown => None,
        }
    }

    /// Refines `value` by `value cmp bound` holding, and, for an equality,
    /// each value the number undoes to; `false` when what this path holds
    /// of one of them satisfies no such number.
    fn settle(
        &self,
        value: SsaVarId,
        cmp: CmpKind,
        unsigned: bool,
        bound: u128,
        state: &mut State<T>,
    ) -> bool {
        if !self.bounded(value, cmp, unsigned, bound, state) {
            return false;
        }
        if cmp != CmpKind::Eq {
            // The bound holds of what the value passes on in its order: a
            // counter a loop tests read as another type of its width, or
            // widened, is bounded where the loop reads it as itself.
            let (mut current, mut bound) = (value, bound);
            for _ in 0..self.definitions.values() {
                let Some((source, at)) = self.ordered_source(current, unsigned, bound) else {
                    return true;
                };
                if !self.bounded(source, cmp, unsigned, at, state) {
                    return false;
                }
                (current, bound) = (source, at);
            }
            return true;
        }
        let Some(width) = self
            .layouts
            .operand(value)
            .scalar_integer()
            .map(|ty| ty.bits())
        else {
            return true;
        };
        let Ok(bits) = u64::try_from(bound) else {
            return true;
        };
        Equality::new(value, bits, width)
            .implied(self.definitions, self.machine.ptr_size)
            .into_iter()
            .skip(1)
            .all(|implied| {
                self.bounded(
                    implied.value(),
                    CmpKind::Eq,
                    true,
                    u128::from(implied.bits()),
                    state,
                )
            })
    }

    /// The value `value` passes on in its order, and `bound` as that value
    /// holds it, where any comparison `unsigned` (or signed) of `value` with
    /// `bound` is the same comparison of it: a copy, or a conversion keeping
    /// its bits; a widening that fills with zeros under an unsigned
    /// comparison, or with the sign under a signed one, where the narrower
    /// value can be `bound`. `None` for any other definition, and where the
    /// bound lies past what the narrower value holds.
    fn ordered_source(
        &self,
        value: SsaVarId,
        unsigned: bool,
        bound: u128,
    ) -> Option<(SsaVarId, u128)> {
        let width = self.definitions.bit_width(value)?;
        let (source, zero_filled) = match self.definitions.get_definition(value)? {
            SsaOp::Copy { src, .. } => (*src, None),
            SsaOp::IntConv {
                operand, unsigned, ..
            } => (*operand, Some(*unsigned)),
            _ => return None,
        };
        let narrow = self.definitions.bit_width(source)?;
        if narrow == width {
            return Some((source, bound));
        }
        if narrow > width || zero_filled != Some(unsigned) {
            return None;
        }
        let mask = |bits: u32| u128::MAX.checked_shr(128_u32.checked_sub(bits)?);
        let held = bound & mask(narrow)?;
        let sign = 1_u128.checked_shl(narrow.checked_sub(1)?)?;
        let widened = if !unsigned && held & sign != 0 {
            (held | !mask(narrow)?) & mask(width)?
        } else {
            held
        };
        (widened == bound).then_some((source, held))
    }

    /// Refines `value` alone by `value cmp bound` holding; `false` when what
    /// this path holds of it satisfies no such number.
    ///
    /// A constant and a numeric address are judged and kept. A partial
    /// integer or a named input keeps what the bound adds: read as the number
    /// it is proved equal to, or as the partial integer the bits leave it,
    /// or, for a pointer (whose bits say nothing worth the object it names),
    /// as itself with the numbers it is not. An address of a known object is
    /// judged only where it can be no null, and kept.
    fn bounded(
        &self,
        value: SsaVarId,
        cmp: CmpKind,
        unsigned: bool,
        bound: u128,
        state: &mut State<T>,
    ) -> bool {
        let layout = self.layouts.operand(value);
        let Some(width) = layout.scalar_integer().map(|ty| ty.bits()) else {
            return true;
        };
        // What the paths that met held of it narrows to what satisfies the
        // bound; none of it doing so is no path ([`Span::compared`]).
        if let Some(span) = state.frame().and_then(|frame| frame.span(value)) {
            match span.compared(cmp, unsigned, bound, width) {
                None => return false,
                Some(narrowed) if narrowed != span => state.narrow_span(value, narrowed),
                Some(_) => {}
            }
        }
        let refinement = state
            .frame()
            .and_then(|frame| frame.refinement(value))
            .cloned();
        let held = state.value(value);
        // What is known of it, what it was defined as where it takes a bound,
        // and nothing more where it is known whole.
        let (facts, defined) = match (&refinement, &held) {
            (Some(refined), _) => (Some(refined.facts.clone()), Some(held.clone())),
            (None, Value::Addr(address)) if address.is_named() => (
                IntegerBits::unknown(width).map(Facts::of),
                Some(held.clone()),
            ),
            // An address of the numbers' own space at an offset nobody knows
            // is a number nobody knows: one it equals is the address, as a
            // number names it. An order says less, which would read it as
            // bits of no root.
            (None, Value::Within { root, .. }) if root.is_absolute() && cmp == CmpKind::Eq => (
                IntegerBits::unknown(width).map(Facts::of),
                Some(held.clone()),
            ),
            (None, Value::Addr(address)) if address.root() != Root::Number => {
                let never_null = matches!(address.root(), Root::Heap(_)) && address.offset() == 0;
                return !(never_null && cmp == CmpKind::Eq && bound == 0);
            }
            (None, Value::Integer(_)) => {
                (self.known(&held, layout).map(Facts::of), Some(held.clone()))
            }
            (None, _) => (self.known(&held, layout).map(Facts::of), None),
        };
        let Some(facts) = facts else {
            return true;
        };
        let Some(refined) = facts.bounded(cmp, unsigned, bound) else {
            return false;
        };
        let Some(defined) = defined.filter(|_| refined != facts) else {
            return true;
        };
        let stack_derived = defined.may_reference_stack();
        let pointer = self
            .ssa
            .variable(value)
            .is_some_and(|variable| T::is_pointer(variable.var_type()));
        let bits = refined.bits();
        // A value that may reference the stack keeps that provenance as a
        // partial integer, however much of it is known.
        let whole = bits
            .value()
            .filter(|_| !stack_derived)
            .and_then(|pattern| match layout {
                OperandLayout::Boolean => Some(ConstValue::from_bool(pattern != 0)),
                OperandLayout::Register(dest) => self.machine.integer_bits_constant(bits, dest),
                OperandLayout::Float(_) => None,
            });
        let read = match whole {
            Some(constant) => Value::Const(constant),
            None if !pointer && !bits.is_unknown() => Value::integer_like(bits, &defined),
            None => defined,
        };
        state.refine(
            value,
            Some(Refined {
                value: read,
                facts: refined,
            }),
        );
        true
    }
}

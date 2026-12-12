//! The values a call passes, captured before control leaves the caller.
//!
//! A call hands its callee ordinary arguments, implicit machine inputs keyed by
//! their role, and stack values staged for it ([`CallInputs`]). They are
//! captured once, before the call transfers control or retires its frame, so a
//! callee binding, a model and an unknown-effect clobber all see the same
//! values. Implicit inputs are found by key through [`InputIndex`], inline for
//! the usual one or two and in bounded tree storage beyond that.

use std::{collections::BTreeMap, mem};

use smallvec::SmallVec;

use crate::{
    analysis::execution::{
        ModelCall,
        access::Access,
        arguments::{ArgumentProjection, PhysicalArgument},
        dependence::{Carried, Dependence},
        state::State,
        trace::Trace,
        value::{Address, Value},
    },
    ir::{CallInput, CallInputKey, PointerReach, SsaVarId, StagedValue},
    target::Target,
};

/// A small inline lookup, with bounded tree storage for larger host contracts.
///
/// Indices address only the confirmed implicit range. Repeated keys resolve to their
/// last occurrence without dropping any declared SSA use or captured value.
pub enum InputIndex {
    /// At most two entries, searched in reverse emission order.
    Inline(SmallVec<[(CallInputKey, usize); 2]>),
    /// Unique keys mapped to their last suffix position.
    Indexed(BTreeMap<CallInputKey, usize>),
}

impl InputIndex {
    /// Builds an inline or indexed lookup, retaining the last position of repeated keys.
    pub fn new(inputs: &[CallInput]) -> Self {
        if inputs.len() <= 2 {
            Self::Inline(
                inputs
                    .iter()
                    .enumerate()
                    .map(|(index, input)| (input.key, index))
                    .collect(),
            )
        } else {
            Self::Indexed(
                inputs
                    .iter()
                    .enumerate()
                    .map(|(index, input)| (input.key, index))
                    .collect(),
            )
        }
    }

    /// Returns the last implicit position for a semantic key.
    pub fn get(&self, key: CallInputKey) -> Option<usize> {
        match self {
            Self::Inline(entries) => entries
                .iter()
                .rev()
                .find_map(|(held, index)| (*held == key).then_some(*index)),
            Self::Indexed(entries) => entries.get(&key).copied(),
        }
    }
}

/// Borrows confirmed machine inputs captured before call selection or frame retirement.
///
/// The host can inspect an explicitly declared semantic input without reading
/// caller registers again, projecting ABI arguments, or changing execution state.
/// Values remain owned by this call's single input capture.
pub struct CallValues<'a, T: Target> {
    /// Original captured call values and their existing semantic-key index.
    inputs: &'a CallInputs<T>,
}

impl<T: Target> CallValues<'_, T> {
    /// Returns the last confirmed implicit value carrying the host's semantic key.
    #[must_use]
    pub fn implicit(&self, key: CallInputKey) -> Option<&Value<T>> {
        let (values, index) = self.inputs.implicit();
        values.get(index.get(key)?)
    }
}

/// Actual values captured before the call transfers control or retires its frame.
///
/// A single vector holds ordinary arguments, implicit values and staged stack
/// candidates in separate ranges. Only ordinary arguments and implicit values
/// bind to callee inputs. Staged values retain possible aliases for unknown
/// effects and returns without asserting that the callee reads them.
pub struct CallInputs<T: Target> {
    /// Captured ordinary, implicit and staged values in emission order.
    values: Vec<Value<T>>,
    /// What else is known of each captured value, how it depends on the
    /// process launch and its span, in the same order.
    carried: Vec<Carried>,
    /// Length of the ordinary prefix.
    ordinary_count: usize,
    /// Exclusive end of confirmed implicit inputs, before staged candidates.
    implicit_end: usize,
    /// Whether any captured source may carry private stack-pointer bits.
    stack_aliases: bool,
    /// Last relative position of each semantic key within the implicit range.
    index: InputIndex,
    /// Actual carriers for an explicit host-bound ordinary argument view.
    physical: Option<Vec<PhysicalArgument<T>>>,
    /// The start of the object each ordinary argument is a pointer into,
    /// where it is one.
    objects: Vec<Option<Address>>,
    /// How far the callee reaches through its ordinary arguments, by
    /// position, where a declaration bounds it ([`PointerReach`]).
    reaches: Vec<PointerReach>,
    /// The operand each logical argument views, where a host bound them
    /// ([`Self::project`]): `None` before, each argument its own operand.
    sources: Option<Vec<Option<usize>>>,
}

impl<T: Target> CallInputs<T> {
    /// Captures each call input once before control transfers or the frame retires.
    ///
    /// Returns `None` when the combined input domains cannot be indexed by `usize`.
    pub fn capture(
        ordinary: &[SsaVarId],
        implicit: &[CallInput],
        staged: &[StagedValue],
        state: &State<T>,
    ) -> Option<Self> {
        let (implicit_end, count) =
            ordinary
                .len()
                .checked_add(implicit.len())
                .and_then(|implicit_end| {
                    implicit_end
                        .checked_add(staged.len())
                        .map(|count| (implicit_end, count))
                })?;
        let index = InputIndex::new(implicit);
        let mut values = Vec::with_capacity(count);
        let mut carried = Vec::with_capacity(count);
        let mut stack_aliases = false;
        for value in ordinary
            .iter()
            .copied()
            .chain(implicit.iter().map(|input| input.value))
            .chain(staged.iter().map(|input| input.value))
        {
            let held = state.value(value);
            stack_aliases |= held.may_reference_stack();
            values.push(held);
            carried.push(state.carried(value));
        }
        Some(Self {
            values,
            carried,
            ordinary_count: ordinary.len(),
            implicit_end,
            stack_aliases,
            index,
            physical: None,
            objects: Vec::new(),
            reaches: Vec::new(),
            sources: None,
        })
    }

    /// States the start of the object each ordinary argument is a pointer
    /// into, in argument order, `None` where it is none.
    #[must_use]
    pub fn with_objects(mut self, objects: Vec<Option<Address>>) -> Self {
        self.objects = objects;
        self
    }

    /// States how far the callee reaches through its ordinary arguments, by
    /// position, where a declaration bounds it: the bounds the call's
    /// operation states ([`CallEffects::reaches`]).
    ///
    /// [`CallEffects::reaches`]: crate::ir::CallEffects::reaches
    #[must_use]
    pub fn with_reaches(mut self, reaches: Vec<PointerReach>) -> Self {
        self.reaches = reaches;
        self
    }

    /// The start of the object an ordinary argument holding `value` is a
    /// pointer into, where one is.
    pub fn object_of(&self, value: &Value<T>) -> Option<Address> {
        self.ordinary()
            .iter()
            .zip(&self.objects)
            .find_map(|(argument, object)| (argument == value).then_some(*object).flatten())
    }

    /// Borrows captured source inputs before selecting a provider or projecting arguments.
    pub fn view(&self) -> CallValues<'_, T> {
        CallValues { inputs: self }
    }

    /// Returns the ordinary argument prefix, excluding every implicit value.
    pub fn ordinary(&self) -> &[Value<T>] {
        self.values.get(..self.ordinary_count).unwrap_or(&[])
    }

    /// Returns a uniquely identified staged value from the captured suffix.
    pub fn staged_at(&self, staged: &[StagedValue], offset: i64) -> Option<&Value<T>> {
        let mut found = staged
            .iter()
            .enumerate()
            .filter(|(_, value)| value.offset == offset);
        let (index, _) = found.next()?;
        if found.next().is_some() {
            return None;
        }
        self.values.get(self.implicit_end.checked_add(index)?)
    }

    /// Installs one host-bound logical view while retaining every original alias source.
    ///
    /// Each logical argument that views an ordinary operand points into the
    /// object that operand points into; any other points into none known.
    /// The callee reaches through them as far as the host declares
    /// ([`ArgumentProjection::reaches`]): the operation's bounds were stated
    /// for its operands, which the logical arguments replace.
    pub fn project(&mut self, projection: ArgumentProjection<T>) {
        let Some(mut values) = projection.values else {
            return;
        };
        self.objects = projection
            .sources
            .iter()
            .map(|source| source.and_then(|index| self.objects.get(index).copied().flatten()))
            .collect();
        self.reaches = projection.reaches;
        // A logical argument viewing an operand depends on the launch as it
        // does, and spans what it spans; one viewing none of them may hold
        // any of their bits, varies where any of them depends on the launch,
        // and spans nothing.
        let any =
            Carried {
                dependence: if self.carried.get(..self.ordinary_count).is_some_and(|held| {
                    held.iter().all(|held| held.dependence == Dependence::Fixed)
                }) {
                    Dependence::Fixed
                } else {
                    Dependence::Varies
                },
                span: None,
            };
        let mut carried: Vec<Carried> = projection
            .sources
            .iter()
            .map(|source| match source {
                Some(index) => self.carried.get(*index).copied().unwrap_or_default(),
                None => any,
            })
            .collect();
        carried.resize(values.len(), any);
        let mut original_carried = mem::take(&mut self.carried);
        let mut suffix_carried = original_carried.split_off(self.ordinary_count);
        carried.append(&mut suffix_carried);
        carried.append(&mut original_carried);
        self.carried = carried;
        self.sources = Some(projection.sources);
        let mut original = mem::take(&mut self.values);
        let mut suffix = original.split_off(self.ordinary_count);
        let ordinary_count = values.len();
        let implicit_count = self.implicit_end.saturating_sub(self.ordinary_count);
        values.append(&mut suffix);
        values.append(&mut original);
        self.stack_aliases |= values.iter().any(Value::may_reference_stack)
            || projection
                .physical
                .iter()
                .any(|value| value.value.may_reference_stack());
        self.values = values;
        self.ordinary_count = ordinary_count;
        self.implicit_end = ordinary_count.saturating_add(implicit_count);
        self.physical = Some(projection.physical);
    }

    /// The operand ordinary argument `argument` views: itself, unless a host
    /// bound the arguments ([`Self::project`]), and then the operand it
    /// bound there, where it bound one.
    pub fn operand(&self, argument: usize) -> Option<usize> {
        match &self.sources {
            None => Some(argument),
            Some(sources) => sources.get(argument).copied().flatten(),
        }
    }

    /// Returns whether logical positions replace the source operand indices.
    pub const fn is_projected(&self) -> bool {
        self.physical.is_some()
    }

    /// Borrows actual carrier values in the logical argument order.
    pub fn physical(&self) -> Option<&[PhysicalArgument<T>]> {
        self.physical.as_deref()
    }

    /// Returns cached stack provenance gathered while capturing inputs.
    pub const fn may_reference_stack(&self) -> bool {
        self.stack_aliases
    }

    /// What else is known of each ordinary argument ([`Carried`]).
    pub fn ordinary_carried(&self) -> &[Carried] {
        self.carried.get(..self.ordinary_count).unwrap_or(&[])
    }

    /// What else is known of each confirmed implicit input ([`Carried`]),
    /// in [`Self::implicit`]'s order.
    pub fn implicit_carried(&self) -> &[Carried] {
        self.carried
            .get(self.ordinary_count..self.implicit_end)
            .unwrap_or(&[])
    }

    /// Returns all possible inputs for escape, alias and unknown-effect handling.
    pub fn all(&self) -> &[Value<T>] {
        &self.values
    }

    /// Returns only confirmed implicit inputs and their lookup for callee binding.
    pub fn implicit(&self) -> (&[Value<T>], &InputIndex) {
        (
            self.values
                .get(self.ordinary_count..self.implicit_end)
                .unwrap_or(&[]),
            &self.index,
        )
    }

    /// Opens one alternative of a model's call on these inputs, on the path
    /// `state` and `trace` record: its own copy of the captured values, each
    /// ordinary argument `flags` names read as the value it pairs it with
    /// (the way this alternative reads the flags the model tests), the
    /// implicit inputs' lookup, the object each ordinary argument is a
    /// pointer into and how far the callee reaches through each.
    pub fn model_call<'a>(
        &'a self,
        state: &'a mut State<T>,
        trace: &'a mut Trace,
        access: Access<'a>,
        flags: &[(usize, Value<T>)],
    ) -> ModelCall<'a, T> {
        let mut values = self.values.clone();
        for (argument, value) in flags {
            if *argument < self.ordinary_count
                && let Some(held) = values.get_mut(*argument)
            {
                *held = value.clone();
            }
        }
        ModelCall::new(values, state, trace, access)
            .with_implicit_inputs(self.ordinary_count, &self.index)
            .with_objects(&self.objects)
            .with_reaches(&self.reaches)
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::{
        analysis::execution::{frame::Frame, value::Root},
        ir::{
            ConstValue, PointeeExtent, SsaFunction,
            variable::{DefSite, VariableOrigin},
        },
        pointer::PointerSize,
        testing::{MockTarget, MockType},
    };

    /// Supplies distinct SSA uses while allowing repeated semantic keys.
    fn inputs(keys: &[u32]) -> Vec<CallInput> {
        keys.iter()
            .enumerate()
            .map(|(index, key)| CallInput {
                key: CallInputKey::new(*key),
                value: SsaVarId::from_index(index),
            })
            .collect()
    }

    /// Inline and tree lookups agree with an independent reverse-search oracle.
    #[test]
    fn implicit_index_last_key_wins_in_both_storage_forms() {
        for keys in [vec![], vec![0], vec![0, 0], vec![17, 0, u32::MAX, 17]] {
            let index = InputIndex::new(&inputs(&keys));
            for key in [0, 17, 9, u32::MAX] {
                assert_eq!(
                    index.get(CallInputKey::new(key)),
                    keys.iter().rposition(|candidate| *candidate == key)
                );
            }
        }
    }

    /// Capturing a hidden owned value preserves its payload and the borrowed caller.
    #[test]
    fn implicit_capture_preserves_owned_payloads_and_caller() {
        let mut body = SsaFunction::<MockTarget>::new(0, 1);
        let value = body.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ref,
        );
        let state = State::new(Frame::enter(
            &body,
            0,
            0,
            0,
            vec![(
                value,
                Value::Const(ConstValue::DecryptedString("12345678".into())),
            )],
            PointerSize::Bit64,
        ));
        let implicit = [CallInput {
            key: CallInputKey::new(17),
            value,
        }];
        let captured = CallInputs::capture(&[], &implicit, &[], &state).unwrap();
        assert!(captured.ordinary().is_empty());
        assert_eq!(captured.all().len(), 1);
        assert_eq!(
            captured.implicit().0[0].constant(),
            Some(&ConstValue::DecryptedString("12345678".into()))
        );
        assert_eq!(
            state.value(value).constant(),
            captured.implicit().0[0].constant()
        );
    }

    /// Staged pointers retain aliases without occupying an argument or semantic key.
    #[test]
    fn staged_capture_keeps_aliases_outside_confirmed_input_domains() {
        let mut body = SsaFunction::<MockTarget>::new(0, 1);
        let value = body.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        let state = State::new(Frame::enter(
            &body,
            0,
            0,
            0,
            vec![(value, Value::StackDerived)],
            PointerSize::Bit64,
        ));
        let staged = [StagedValue { offset: -8, value }];
        let captured = CallInputs::capture(&[], &[], &staged, &state).unwrap();
        assert!(captured.ordinary().is_empty());
        assert!(captured.implicit().0.is_empty());
        assert_eq!(captured.implicit().1.get(CallInputKey::new(0)), None);
        assert_eq!(captured.all().len(), 1);
        assert!(captured.may_reference_stack());
    }

    /// **A projected argument points into what its operand points into.** A
    /// host that binds the arguments in another order (the second operand
    /// first) keeps each one's object with it: the operand that pointed into
    /// an object still does at its new position, and an unknown position the
    /// host added points into none. The oracle is the capture order itself.
    /// The callee reaches through the logical arguments as the host states,
    /// not as the operation stated for its operands.
    #[test]
    fn a_projected_argument_keeps_its_operands_object() {
        let mut body = SsaFunction::<MockTarget>::new(0, 2);
        let [first, second] = [0, 1].map(|slot| {
            body.create_variable(
                VariableOrigin::EntryLiveIn,
                slot,
                DefSite::entry(),
                MockType::Ptr,
            )
        });
        let object = Address::new(Root::Symbol, 0x100, PointerSize::Bit64);
        let [one, two] = [0x108, 0x200]
            .map(|offset| Value::Addr(Address::new(Root::Symbol, offset, PointerSize::Bit64)));
        let state = State::new(Frame::enter(
            &body,
            0,
            0,
            0,
            vec![(first, one.clone()), (second, two.clone())],
            PointerSize::Bit64,
        ));
        let mut captured = CallInputs::capture(&[first, second], &[], &[], &state)
            .unwrap()
            .with_objects(vec![Some(object), None])
            .with_reaches(vec![PointerReach {
                arg: 0,
                extent: PointeeExtent::Bytes(8),
            }]);
        assert_eq!(captured.object_of(&one), Some(object));
        let declared = PointerReach {
            arg: 1,
            extent: PointeeExtent::InArgument {
                index: 2,
                element_bytes: 1,
            },
        };
        captured.project(ArgumentProjection {
            values: Some(vec![two.clone(), one.clone(), Value::StackDerived]),
            physical: Vec::new(),
            sources: vec![Some(1), Some(0), None],
            reaches: vec![declared],
            accesses: Vec::new(),
            exhaustion: None,
            unresolved: false,
        });
        assert_eq!(
            captured.ordinary(),
            [two.clone(), one.clone(), Value::StackDerived]
        );
        assert_eq!(captured.object_of(&one), Some(object));
        assert_eq!(captured.object_of(&two), None);
        assert_eq!(captured.object_of(&Value::StackDerived), None);
        assert_eq!(captured.reaches, [declared]);
    }
}

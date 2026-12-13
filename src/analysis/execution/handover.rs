//! What a transfer hands on of the registers the code making it names.

use crate::{
    analysis::{
        consts::Machine,
        execution::{
            frame::{Frame, HeldRegister, Registers},
            register,
            types::TypeLayouts,
            value::Value,
        },
    },
    ir::{CallInputKey, function::StatedRegister},
    target::Target,
};

/// What a transfer at one point of a body hands on of the registers the body
/// names, as its code states it: each named register with the statement that
/// holds, its last, or none where the transfer states nothing of it. Fixed by
/// the code, so made once for a point however often a path passes it
/// ([`Self::overlay`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handover {
    /// Every register the body names, in key order, each with the statement
    /// of it that holds.
    named: Vec<(CallInputKey, Option<StatedRegister>)>,
}

impl Handover {
    /// The handover of a transfer stating `state` in a body naming the
    /// registers `named`, in key order and each once: the last statement of
    /// a register is the one that holds, and a statement of a register the
    /// body does not name (the transfer's target, a frame slot) is no
    /// register the activation holds.
    #[must_use]
    pub fn of(named: &[CallInputKey], state: &[StatedRegister]) -> Self {
        let mut named: Vec<(CallInputKey, Option<StatedRegister>)> =
            named.iter().map(|key| (*key, None)).collect();
        for input in state {
            if let Ok(slot) = named.binary_search_by(|(key, _)| key.cmp(&input.key))
                && let Some((_, holds)) = named.get_mut(slot)
            {
                *holds = Some(*input);
            }
        }
        Self { named }
    }

    /// What the machine registers hold over the transfer, read from `frame`,
    /// the activation running the code: each register the code names holds
    /// what its statement says, read from `frame`, and nothing known where
    /// none is stated or the value is not known; each it does not name holds
    /// what `frame` found in it ([`Frame::registers`]). Made in one pass over
    /// the two key orders.
    pub fn overlay<T: Target>(
        &self,
        frame: &Frame<T>,
        layouts: Option<&TypeLayouts<'_, T>>,
        machine: Machine,
    ) -> Registers<T> {
        let mut found = frame.registers().iter().peekable();
        let mut registers = Vec::with_capacity(frame.registers().len().max(self.named.len()));
        for (key, statement) in &self.named {
            while let Some(register) = found.next_if(|(held, _)| held < key) {
                registers.push(register.clone());
            }
            found.next_if(|(held, _)| held == key);
            if let Some(input) = statement
                && let Some(held) = Self::held(frame, input, layouts, machine)
            {
                registers.push((*key, held));
            }
        }
        registers.extend(found.cloned());
        registers.into_iter().collect()
    }

    /// What the register `input` states holds, read from `frame`; `None`
    /// where its value is not known or cannot be widened as it states.
    fn held<T: Target>(
        frame: &Frame<T>,
        input: &StatedRegister,
        layouts: Option<&TypeLayouts<'_, T>>,
        machine: Machine,
    ) -> Option<HeldRegister<T>> {
        let layout = layouts.and_then(|layouts| layouts.get(input.value));
        let value = frame
            .held_value(input.value)
            .filter(|value| **value != Value::Unknown)?;
        let span = frame.span(input.value);
        let (value, layout, span) = match input.widened {
            None => (value.clone(), layout, span),
            Some(widening) => {
                register::widen(value, layout, widening, machine).map(|(value, layout)| {
                    (
                        value,
                        Some(layout),
                        span.and_then(|span| span.widened(widening)),
                    )
                })?
            }
        };
        Some(HeldRegister {
            value,
            layout,
            dependence: frame.dependence(input.value),
            span,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{
        analysis::{
            execution::{
                dependence::Dependence,
                span::Span,
                value::{Address, Root},
            },
            range::IntervalRange,
        },
        ir::{
            SsaVarId,
            function::{SsaFunction, Widening},
        },
        pointer::PointerSize,
        testing::{MACHINE, MockTarget},
    };

    /// **A handover overlays the last statement of each named register.**
    /// Frames holding some values and some registers already, bodies naming
    /// random registers, and transfers stating registers at random, twice
    /// over, unnamed and widened among them: the overlay is what an
    /// independent reading gives, the frame's registers with each named one
    /// replaced by its last statement read from the frame, and dropped where
    /// none states it, its value is not known, or it cannot be widened; each
    /// with the span its value has.
    #[test]
    fn a_handover_overlays_the_last_statement_of_each_named_register() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let width = PointerSize::Bit64;
        let body = SsaFunction::<MockTarget>::new(0, 0);
        for trial in 0..500_i64 {
            let mut frame = Frame::enter_at(
                &body,
                0,
                0,
                Address::new(Root::Stack, 0, width),
                vec![],
                width,
            );
            for value in 0..8 {
                if next(3) != 0 {
                    let held = Address::new(Root::Symbol, trial * 64 + value, width);
                    let variable = SsaVarId::from_index(value as usize);
                    frame.define(variable, Value::Addr(held), 1);
                    if next(2) == 0 {
                        let low = i64::try_from(next(100)).unwrap_or(0);
                        frame.set_span(
                            variable,
                            Some(Span::numbers(IntervalRange::new(Some(-low), Some(low)))),
                        );
                    }
                }
            }
            let mut found = BTreeMap::new();
            for _ in 0..next(6) {
                found.insert(
                    CallInputKey::new(next(12) as u32),
                    HeldRegister {
                        value: Value::Addr(Address::new(Root::Symbol, -trial, width)),
                        layout: None,
                        dependence: Dependence::Fixed,
                        span: None,
                    },
                );
            }
            frame.set_registers(found.clone().into_iter().collect());
            let mut named: Vec<CallInputKey> = (0..next(8))
                .map(|_| CallInputKey::new(next(12) as u32))
                .collect();
            named.sort_unstable();
            named.dedup();
            let state: Vec<StatedRegister> = (0..next(10))
                .map(|_| StatedRegister {
                    key: CallInputKey::new(next(12) as u32),
                    value: SsaVarId::from_index(next(10) as usize),
                    widened: (next(4) == 0).then_some(Widening {
                        bits: 64,
                        signed: false,
                    }),
                })
                .collect();
            let mut expected = found;
            for key in &named {
                expected.remove(key);
                if let Some(input) = state.iter().rev().find(|input| input.key == *key)
                    && input.widened.is_none()
                    && let Some(value) = frame
                        .held_value(input.value)
                        .filter(|value| **value != Value::Unknown)
                {
                    expected.insert(
                        *key,
                        HeldRegister {
                            value: value.clone(),
                            layout: None,
                            dependence: frame.dependence(input.value),
                            span: frame.span(input.value),
                        },
                    );
                }
            }
            assert_eq!(
                Handover::of(&named, &state).overlay(&frame, None, MACHINE),
                expected.into_iter().collect(),
                "trial {trial}"
            );
        }
    }
}

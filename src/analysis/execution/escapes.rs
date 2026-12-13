//! Heap objects whose address the execution stops following.
//!
//! A heap object whose address never left the execution is the execution's
//! alone, as the private stack is: a routine the run does not follow can
//! neither end it nor write it ([`Memory::invalidate_lifetimes`]). Its
//! address leaves where it is stored where the execution does not follow it
//! or handed to such a routine, and also where the execution itself stops
//! naming it: an operation that computes something from the address which is
//! no longer an address under its root (masked beyond what the run tracks,
//! mixed with another value), or a load of part of a stored address. That
//! value may name the object without the run knowing, so the object escapes
//! there ([`Memory::escape_heap`]).
//!
//! [`Memory::invalidate_lifetimes`]: crate::analysis::execution::memory::Memory::invalidate_lifetimes
//! [`Memory::escape_heap`]: crate::analysis::execution::memory::Memory::escape_heap

use crate::{
    analysis::execution::{state::State, value::Root},
    ir::{ops::SsaOp, variable::SsaVarId},
    target::Target,
};

/// The private heap objects an operation's inputs name, taken before it
/// runs and judged against what it defines ([`Self::after`]).
#[derive(Debug, Default)]
pub struct Escapes {
    /// The heap objects, each once, whose address an input carries.
    named: Vec<Root>,
}

impl Escapes {
    /// Takes the private heap objects the inputs of `op` name: an operand
    /// that flows into a result, not the address an access goes through,
    /// whose contents it reads rather than the address; and the addresses
    /// the bytes a load reads hold, `width_of` giving the bits it loads.
    pub fn before<T: Target>(
        op: &SsaOp<T>,
        state: &State<T>,
        width_of: impl Fn(SsaVarId) -> Option<u32>,
    ) -> Self {
        let mut addresses = Vec::new();
        op.for_each_addressed_access_by(|_| None, |access| addresses.push(access.addr));
        let mut named = Vec::new();
        for used in op.uses() {
            if addresses.contains(&used) {
                continue;
            }
            if let Some(root) = state.value(used).heap_root() {
                named.push(root);
            }
        }
        if let SsaOp::LoadIndirect { dest, addr, .. } | SsaOp::VectorLoad { dest, addr, .. } = op
            && let Some(at) = state.value(*addr).address()
            && let Some(bytes) = width_of(*dest).map(|bits| bits.div_ceil(8))
        {
            named.extend(state.memory().heap_roots_in(at, bytes as usize));
        }
        named.retain(|root| state.memory().holds_heap_privately(*root));
        named.sort_unstable();
        named.dedup();
        Self { named }
    }

    /// Lets escape each object taken before `op` ran that no value it
    /// defined still names, where one of those values may carry an address:
    /// one that is no constant, `width_of` saying it is as wide as a pointer
    /// of `pointer_bits` or not saying.
    pub fn after<T: Target>(
        self,
        op: &SsaOp<T>,
        state: &mut State<T>,
        pointer_bits: u32,
        width_of: impl Fn(SsaVarId) -> Option<u32>,
    ) {
        if self.named.is_empty() {
            return;
        }
        let mut kept = Vec::new();
        let mut carries = false;
        for defined in op.defs() {
            let value = state.value(defined);
            match value.heap_root() {
                Some(root) => kept.push(root),
                None => {
                    carries |= value.constant().is_none()
                        && width_of(defined).is_none_or(|bits| bits >= pointer_bits);
                }
            }
        }
        if !carries {
            return;
        }
        for root in self.named {
            if !kept.contains(&root) {
                state.memory_mut().escape_heap(root);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        PointerSize,
        analysis::execution::{
            frame::Frame,
            value::{Address, Value},
        },
        ir::{ConstValue, function::SsaFunction},
        testing::MockTarget,
    };

    /// **An operation that stops naming a heap block lets it escape.** `v0`
    /// is the address of a private block; `v1 = v0 ^ v2` is a value as wide
    /// as a pointer that is no longer an address under the block's root, so
    /// the block escapes. A result that still names the block (`v0 + 8`), a
    /// constant, and one narrower than a pointer (a comparison) keep it.
    #[test]
    fn an_operation_that_stops_naming_a_block_lets_it_escape() {
        let (pointer, mask, result) = (
            SsaVarId::from_index(0),
            SsaVarId::from_index(1),
            SsaVarId::from_index(2),
        );
        let block = Root::Heap(0);
        let op = SsaOp::<MockTarget>::Xor {
            dest: result,
            left: pointer,
            right: mask,
            flags: None,
        };
        let after = |defined: Value<MockTarget>, bits: u32| {
            let mut state = State::new(Frame::enter_at(
                &SsaFunction::new(0, 0),
                0,
                0,
                Address::new(Root::Stack, 0, PointerSize::Bit64),
                vec![],
                PointerSize::Bit64,
            ));
            state.memory_mut().allocate(block, Some(16), None, None);
            state.define(
                pointer,
                Value::Addr(Address::new(block, 0, PointerSize::Bit64)),
            );
            state.define(mask, Value::Const(ConstValue::U64(7)));
            let escapes = Escapes::before(&op, &state, |_| Some(64));
            state.define(result, defined);
            escapes.after(&op, &mut state, 64, |_| Some(bits));
            state.memory().holds_heap_privately(block)
        };
        assert!(
            !after(Value::Unknown, 64),
            "a pointer-wide unknown escapes it"
        );
        assert!(
            after(Value::Addr(Address::new(block, 8, PointerSize::Bit64)), 64),
            "an address in it keeps it"
        );
        assert!(
            after(Value::Const(ConstValue::U64(0)), 64),
            "a constant keeps it"
        );
        assert!(after(Value::Unknown, 1), "a narrow value keeps it");
    }
}

//! What a function does with the pointers it is handed: whether it keeps any
//! of them, and how it reaches what each points at.
//!
//! A call that keeps nothing of a pointer it is passed, and states what it
//! reaches through it ([`CallLocation::Pointee`]), lends the caller's memory
//! for the call alone: a frame address the caller passes it stays the frame's
//! ([`Capture`]). For a routine the host models that comes from its model;
//! for one of the program's own functions it is what its body does with what
//! it is handed, which [`handed`] reads off the body, from the calls it makes
//! in turn ([`CallUses`]).
//!
//! A pointer is followed through what derives a pointer from it: a copy, a
//! conversion, a phi, an offset, a select, and the result of a call that
//! points into what it was passed (`stpncpy`'s end of the copy). Through
//! each, it is used as a memory access's address, compared, branched on or
//! passed to a call; any other use leaves (a store of it, a return, an
//! operand of an operation this does not follow), and so does an access
//! where an offset may lie below it, which no access stated from where a
//! pointer points reaches. The pointers read through one are its elements:
//! the variadic arguments a `va_list` holds, which `va_arg` and the callee a
//! list is handed to read.
//!
//! [`CallLocation::Pointee`]: crate::ir::ops::CallLocation::Pointee
//! [`Capture`]: crate::ir::ops::Capture

use std::mem;

use rustc_hash::FxHashMap;

use crate::{
    analysis::{cache::DefUseOf, defuse::DefUseIndex},
    ir::{
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{AccessMode, CallData, CallEffects, CallLocation, SsaEffectKind, SsaOp},
        variable::SsaVarId,
    },
    target::Target,
};

/// How a pointer handed over is reached through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reach {
    /// Kept, past the return or in a result, or reached below where it
    /// points: nothing bounds what is reached through it.
    Unbounded,
    /// Kept nowhere, and reached only from where it points up, as the access
    /// says; `None` where nothing is read or written through it.
    Upward(Option<AccessMode>),
}

impl Reach {
    /// Kept nowhere and reached not at all.
    pub const NONE: Self = Self::Upward(None);

    /// What reaches as either does.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Upward(left), Self::Upward(right)) => Self::Upward(match (left, right) {
                (None, access) | (access, None) => access,
                (Some(left), Some(right)) => Some(Self::both(left, right)),
            }),
            _ => Self::Unbounded,
        }
    }

    /// One access mode doing what both do.
    const fn both(left: AccessMode, right: AccessMode) -> AccessMode {
        match (left, right) {
            (AccessMode::Read, AccessMode::Read) => AccessMode::Read,
            (AccessMode::Write, AccessMode::Write) => AccessMode::Write,
            (AccessMode::MayWrite | AccessMode::Write, AccessMode::MayWrite)
            | (AccessMode::MayWrite, AccessMode::Write) => AccessMode::MayWrite,
            _ => AccessMode::Update,
        }
    }
}

/// What is done with one pointer handed over: through it, and with the
/// pointers read through it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Handed {
    /// How it is reached through.
    pub own: Reach,
    /// How the pointers read through it are reached through: a `va_list`'s
    /// variadic arguments.
    pub elements: Reach,
}

impl Handed {
    /// Kept nowhere and reached not at all, nor anything read through it.
    pub const UNUSED: Self = Self {
        own: Reach::NONE,
        elements: Reach::NONE,
    };

    /// What nothing bounds.
    pub const UNBOUNDED: Self = Self {
        own: Reach::Unbounded,
        elements: Reach::Unbounded,
    };

    /// What is done as either says.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        Self {
            own: self.own.join(other.own),
            elements: self.elements.join(other.elements),
        }
    }

    /// What a call with `effects` does with its argument at `position`, by
    /// what the effects state: a call that lists its accesses and keeps
    /// nothing of the argument reaches it as its accesses through it say
    /// ([`Self::reached`]), and nothing states what it does with the
    /// pointers it reads through one; every other call may do anything with
    /// it.
    #[must_use]
    pub fn stated<T: Target>(effects: Option<&CallEffects<T>>, position: u32) -> Self {
        match effects.filter(|effects| !effects.captures.keeps(position)) {
            Some(effects) => Self::reached(effects, position),
            None => Self::UNBOUNDED,
        }
    }

    /// How a call with `effects` reaches through its argument at `position`
    /// while it runs, whatever it keeps of it: what its accesses through it
    /// say, where it lists them. For an argument the call returns into, which
    /// the result carries on ([`CallUses::result_into`]).
    #[must_use]
    pub fn reached<T: Target>(effects: &CallEffects<T>, position: u32) -> Self {
        let Some(accesses) = effects.accesses() else {
            return Self::UNBOUNDED;
        };
        let own = accesses
            .iter()
            .filter(|access| {
                matches!(access.location, CallLocation::Pointee { arg, .. } if arg == position)
            })
            .fold(Reach::NONE, |reach, access| {
                reach.join(Reach::Upward(Some(access.access)))
            });
        Self {
            own,
            elements: Reach::Unbounded,
        }
    }
}

/// What the calls a function makes do with the arguments they are passed,
/// each call asked by its instruction.
pub trait CallUses<T: Target> {
    /// What `call` does with its argument at `position`.
    fn argument(&self, call: &SsaInstruction<T>, position: u32) -> Handed;

    /// The argument `call`'s result points into, where it returns an address
    /// in what it was passed.
    fn result_into(&self, call: &SsaInstruction<T>) -> Option<u32>;
}

/// The calls of a function as their effects state them: what each does with
/// its arguments ([`Handed::stated`]) and the argument its result points into
/// ([`CallEffects::result_into`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct StatedCalls;

impl<T: Target> CallUses<T> for StatedCalls {
    fn argument(&self, call: &SsaInstruction<T>, position: u32) -> Handed {
        Handed::stated(
            call.op()
                .as_call()
                .and_then(|call: &CallData<T>| call.effects.as_ref()),
            position,
        )
    }

    fn result_into(&self, call: &SsaInstruction<T>) -> Option<u32> {
        call.op()
            .as_call()
            .and_then(|call: &CallData<T>| call.effects.as_ref())
            .and_then(|effects| effects.result_into)
    }
}

/// What `ssa` does with each of `roots`, the pointers it is handed, by what
/// the calls it makes do with what they are passed (`calls`).
///
/// One worklist pass per root over the def-use index, following what derives
/// a pointer from it and the lowest offset each derived value may lie at; the
/// values read through it are then followed the same way, for its elements.
#[must_use]
pub fn handed<T: Target>(
    ssa: &SsaFunction<T>,
    roots: &[SsaVarId],
    calls: &impl CallUses<T>,
) -> Vec<Handed> {
    let index = DefUseOf::of(ssa, None);
    roots
        .iter()
        .map(|root| {
            let (own, read, elements) = followed(ssa, &index, *root, calls);
            let elements = read.into_iter().fold(elements, |reach, element| {
                reach.join(followed(ssa, &index, element, calls).0)
            });
            Handed { own, elements }
        })
        .collect()
}

/// How `root` is reached through in `ssa`, the values read through it, and
/// how the calls it is passed to reach the pointers read through it.
fn followed<T: Target>(
    ssa: &SsaFunction<T>,
    index: &DefUseIndex<T>,
    root: SsaVarId,
    calls: &impl CallUses<T>,
) -> (Reach, Vec<SsaVarId>, Reach) {
    // Each value derived from the root, with the lowest offset from it the
    // value may lie at: `None` where it may lie below.
    let mut derived: FxHashMap<SsaVarId, Option<i64>> = FxHashMap::default();
    derived.insert(root, Some(0));
    let mut worklist = vec![root];
    let mut own = Reach::NONE;
    let mut elements = Reach::NONE;
    let mut read: Vec<SsaVarId> = Vec::new();
    // The subtractions of a derived value whose other side was not derived
    // when it was met: a distance between two of the root's addresses where
    // both are once the walk is closed, a value the root's address carries
    // otherwise. Decided when nothing else is left to follow, by
    // `(destination, the derived side's lowest offset, whether it was
    // subtracted from, the other side)`.
    let mut subtractions: Vec<(SsaVarId, Option<i64>, bool, SsaVarId)> = Vec::new();
    // Derives `value` from the root at `lowest`, keeping the lowest offset
    // any derivation gives it. A value derived again lower than it was is
    // stepped down around a loop, which no offset bounds: it may lie below,
    // and the walk ends.
    let derive = |derived: &mut FxHashMap<SsaVarId, Option<i64>>,
                  worklist: &mut Vec<SsaVarId>,
                  value: SsaVarId,
                  lowest: Option<i64>| {
        let joined = match derived.get(&value) {
            None => lowest,
            Some(held) => held
                .zip(lowest)
                .and_then(|(held, lowest)| (lowest >= held).then_some(held)),
        };
        if derived.get(&value) != Some(&joined) {
            derived.insert(value, joined);
            worklist.push(value);
        }
    };
    let constant = |value: SsaVarId| match ssa.get_definition(value) {
        Some(SsaOp::Const { value, .. }) => value.as_i64(),
        _ => None,
    };
    loop {
        let Some(value) = worklist.pop() else {
            // The walk is closed but for the subtractions met first: each
            // whose other side it reached is a distance, and each other one
            // carries the address on.
            let deferred = mem::take(&mut subtractions);
            for (dest, lowest, minuend, other) in deferred {
                if derived.contains_key(&other) {
                    continue;
                }
                let moved = constant(other)
                    .zip(lowest.filter(|_| minuend))
                    .and_then(|(offset, lowest)| lowest.checked_sub(offset));
                derive(&mut derived, &mut worklist, dest, moved);
            }
            if worklist.is_empty() {
                break;
            }
            continue;
        };
        if own == Reach::Unbounded {
            break;
        }
        let lowest = derived.get(&value).copied().flatten();
        let upward = lowest.filter(|lowest| *lowest >= 0);
        for site in index.uses_of(value).unwrap_or(&[]) {
            let Some(body) = ssa.block(site.block()) else {
                continue;
            };
            if site.is_phi_operand() {
                if let Some(phi) = body.phi_nodes().get(site.index()) {
                    derive(&mut derived, &mut worklist, phi.result(), lowest);
                }
                continue;
            }
            let Some(instruction) = body.instructions().get(site.index()) else {
                continue;
            };
            let op = instruction.op();
            // Every use of the value the op makes, and how many of them the
            // cases below account for; any other leaves.
            let mut uses = 0usize;
            op.for_each_use(|used| {
                if used == value {
                    uses = uses.saturating_add(1);
                }
            });
            let mut accounted = 0usize;
            match op {
                SsaOp::Branch { .. }
                | SsaOp::BranchCmp { .. }
                | SsaOp::BranchFlags { .. }
                | SsaOp::Switch { .. }
                | SsaOp::Ceq { .. }
                | SsaOp::Clt { .. }
                | SsaOp::Cgt { .. } => accounted = uses,
                SsaOp::Copy { dest, .. }
                | SsaOp::PtrToInt { dest, .. }
                | SsaOp::IntToPtr { dest, .. }
                | SsaOp::Bitcast { dest, .. } => {
                    derive(&mut derived, &mut worklist, *dest, lowest);
                    accounted = uses;
                }
                SsaOp::Select {
                    dest, condition, ..
                } if *condition != value => {
                    derive(&mut derived, &mut worklist, *dest, lowest);
                    accounted = uses;
                }
                SsaOp::PtrAdd {
                    dest,
                    base,
                    index: None,
                    offset,
                    ..
                } if *base == value => {
                    let moved = lowest.and_then(|lowest| lowest.checked_add(*offset));
                    derive(&mut derived, &mut worklist, *dest, moved);
                    accounted = 1;
                }
                SsaOp::PtrAdd { dest, base, .. } if *base == value => {
                    derive(&mut derived, &mut worklist, *dest, None);
                    accounted = 1;
                }
                SsaOp::Add {
                    dest, left, right, ..
                } => {
                    let other = if *left == value { *right } else { *left };
                    let moved = constant(other)
                        .zip(lowest)
                        .and_then(|(offset, lowest)| lowest.checked_add(offset));
                    derive(&mut derived, &mut worklist, *dest, moved);
                    accounted = uses;
                }
                // A distance between two of the root's addresses is no
                // address; whether the other side is one is known once the
                // walk is closed.
                SsaOp::Sub {
                    left, right, dest, ..
                } => {
                    if *left == value && *right == value {
                        accounted = uses;
                    } else {
                        let (minuend, other) = if *left == value {
                            (true, *right)
                        } else {
                            (false, *left)
                        };
                        subtractions.push((*dest, lowest, minuend, other));
                        accounted = uses;
                    }
                }
                SsaOp::ArgNext { dest, list, .. } if *list == value => {
                    own = own.join(Reach::Upward(Some(AccessMode::Update)));
                    if upward.is_none() {
                        own = Reach::Unbounded;
                    }
                    read.push(*dest);
                    accounted = 1;
                }
                SsaOp::ArgStep {
                    dest, next, list, ..
                } if *list == value => {
                    own = own.join(Reach::Upward(Some(AccessMode::Read)));
                    if upward.is_none() {
                        own = Reach::Unbounded;
                    }
                    read.push(*dest);
                    derive(&mut derived, &mut worklist, *next, None);
                    accounted = 1;
                }
                SsaOp::Call(call) => {
                    for (position, arg) in (0u32..).zip(&call.args) {
                        if *arg != value {
                            continue;
                        }
                        // An argument the call returns into is carried on by
                        // the result, followed as the root; while the call
                        // runs it reaches what its accesses through it say.
                        let into = calls.result_into(instruction) == Some(position);
                        let passed = match (into, call.effects.as_ref()) {
                            (true, Some(effects)) => Handed::reached(effects, position),
                            (true, None) => Handed::UNBOUNDED,
                            (false, _) => calls.argument(instruction, position),
                        };
                        // What a callee reaches from where it is handed the
                        // pointer up is reached from the root up only where
                        // the pointer lies at or above it.
                        let reach = match (passed.own, upward) {
                            (Reach::Upward(Some(_)), None) => Reach::Unbounded,
                            (reach, _) => reach,
                        };
                        own = own.join(reach);
                        elements = elements.join(passed.elements);
                        if into && let Some(dest) = call.dest {
                            derive(&mut derived, &mut worklist, dest, upward);
                        }
                        accounted = accounted.saturating_add(1);
                    }
                }
                // An operation that computes its results alone carries the
                // address on, at an offset nothing bounds.
                _ if matches!(op.effects().kind, SsaEffectKind::Pure) => {
                    for dest in instruction.defs() {
                        derive(&mut derived, &mut worklist, dest, None);
                    }
                    accounted = uses;
                }
                _ => {
                    op.for_each_addressed_access(|access| {
                        if access.addr != value {
                            return;
                        }
                        accounted = accounted.saturating_add(1);
                        let mode = match (access.reads, access.writes) {
                            (true, true) => AccessMode::Update,
                            (false, true) => AccessMode::MayWrite,
                            _ => AccessMode::Read,
                        };
                        own = own.join(match upward {
                            Some(_) => Reach::Upward(Some(mode)),
                            None => Reach::Unbounded,
                        });
                        if access.reads
                            && let Some(dest) = op.dest()
                        {
                            read.push(dest);
                        }
                    });
                }
            }
            if accounted < uses {
                own = Reach::Unbounded;
            }
        }
    }
    (own, read, elements)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            block::SsaBlock,
            ops::{AccessQualifiers, CallMemory, Callee, Capture},
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    /// A function of two parameters whose body `body` builds from them,
    /// returning nothing; the parameters are its first two values.
    fn function(
        body: impl FnOnce(&mut SsaFunction<MockTarget>, &[SsaVarId]) -> Vec<SsaOp<MockTarget>>,
    ) -> (SsaFunction<MockTarget>, Vec<SsaVarId>) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(2, 0);
        let parameters: Vec<SsaVarId> = (0..2u16)
            .map(|index| {
                ssa.create_variable(
                    VariableOrigin::Argument(index),
                    0,
                    DefSite::entry(),
                    MockType::I64,
                )
            })
            .collect();
        let ops = body(&mut ssa, &parameters);
        let mut block = SsaBlock::new(0);
        for op in ops {
            block.add_instruction(SsaInstruction::new((), op));
        }
        block.add_instruction(SsaInstruction::new((), SsaOp::returns(None)));
        ssa.add_block(block);
        (ssa, parameters)
    }

    /// A fresh value of `ssa`.
    fn value(ssa: &mut SsaFunction<MockTarget>) -> SsaVarId {
        ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I64,
        )
    }

    /// A call to a function of the module passing `args`, with `effects`.
    fn call(
        dest: Option<SsaVarId>,
        args: Vec<SsaVarId>,
        effects: CallEffects<MockTarget>,
    ) -> SsaOp<MockTarget> {
        let mut data = CallData::new(dest, Callee::Direct(0), args);
        data.effects = Some(effects);
        SsaOp::Call(Box::new(data))
    }

    /// Effects that keep nothing and write through argument 0.
    fn writes_first() -> CallEffects<MockTarget> {
        CallEffects {
            memory: CallMemory::Only(vec![crate::ir::ops::CallAccess {
                location: CallLocation::Pointee {
                    arg: 0,
                    extent: crate::ir::ops::PointeeExtent::Unbounded,
                },
                access: AccessMode::MayWrite,
            }]),
            calls_back: false,
            captures: Capture::Nothing,
            ..CallEffects::unknown()
        }
    }

    /// Effects that keep nothing, write through argument 0 and return an
    /// address in it, as `stpncpy` returns the end of its copy.
    fn returns_first() -> CallEffects<MockTarget> {
        CallEffects {
            result_into: Some(0),
            ..writes_first()
        }
    }

    /// **A pointer read and written through from where it points up, and
    /// passed to a call that keeps nothing, is kept nowhere.** A load at
    /// `p + 8` and a store through `p` reach it upward, and a call that
    /// keeps nothing of what it writes through reaches it as it states; the
    /// second parameter, only compared, is reached not at all.
    #[test]
    fn a_pointer_used_upward_and_lent_is_kept_nowhere() {
        let (ssa, parameters) = function(|ssa, parameters| {
            let (at, loaded, flag) = (value(ssa), value(ssa), value(ssa));
            vec![
                SsaOp::PtrAdd {
                    dest: at,
                    base: parameters[0],
                    index: None,
                    stride: 1,
                    offset: 8,
                    result_type: MockType::I64,
                },
                SsaOp::LoadIndirect {
                    dest: loaded,
                    addr: at,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
                SsaOp::StoreIndirect {
                    addr: parameters[0],
                    value: loaded,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
                SsaOp::Ceq {
                    dest: flag,
                    left: parameters[1],
                    right: loaded,
                    signaling: false,
                },
                call(None, vec![parameters[0]], writes_first()),
            ]
        });
        let uses = handed(&ssa, &parameters, &StatedCalls);
        assert_eq!(uses[0].own, Reach::Upward(Some(AccessMode::Update)));
        assert_eq!(uses[1].own, Reach::NONE);
    }

    /// **A pointer stored, returned or reached below where it points is
    /// unbounded.** Storing it as a value keeps it, an access at `p - 8` lies
    /// below it, and a call that may keep it keeps it; a distance between
    /// two of its addresses is no address, and returning one keeps nothing.
    #[test]
    fn a_pointer_stored_or_reached_below_is_unbounded() {
        let stored = function(|_, parameters| {
            vec![SsaOp::StoreIndirect {
                addr: parameters[1],
                value: parameters[0],
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            }]
        });
        assert_eq!(
            handed(&stored.0, &stored.1[..1], &StatedCalls)[0].own,
            Reach::Unbounded
        );
        let below = function(|ssa, parameters| {
            let (at, loaded) = (value(ssa), value(ssa));
            vec![
                SsaOp::PtrAdd {
                    dest: at,
                    base: parameters[0],
                    index: None,
                    stride: 1,
                    offset: -8,
                    result_type: MockType::I64,
                },
                SsaOp::LoadIndirect {
                    dest: loaded,
                    addr: at,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
            ]
        });
        assert_eq!(
            handed(&below.0, &below.1[..1], &StatedCalls)[0].own,
            Reach::Unbounded
        );
        let kept =
            function(|_, parameters| vec![call(None, vec![parameters[0]], CallEffects::unknown())]);
        assert_eq!(
            handed(&kept.0, &kept.1[..1], &StatedCalls)[0].own,
            Reach::Unbounded
        );
        let distance = function(|ssa, parameters| {
            let (end, length) = (value(ssa), value(ssa));
            vec![
                SsaOp::PtrAdd {
                    dest: end,
                    base: parameters[0],
                    index: None,
                    stride: 1,
                    offset: 4,
                    result_type: MockType::I64,
                },
                SsaOp::Sub {
                    dest: length,
                    left: end,
                    right: parameters[0],
                    flags: None,
                },
                SsaOp::returns(Some(length)),
            ]
        });
        assert_eq!(
            handed(&distance.0, &distance.1[..1], &StatedCalls)[0].own,
            Reach::NONE,
            "a distance"
        );
    }

    /// **A pointer stepped down around a loop may lie below where it was
    /// handed, and one stepped up stays above it.** `p = p - 1` each trip,
    /// read through, reaches below the parameter, which no access stated
    /// from where it points reaches; `p = p + 1` reaches it upward. Both
    /// walks end: a value derived lower than it was is not followed lower.
    #[test]
    fn a_pointer_stepped_down_around_a_loop_may_lie_below() {
        let stepped = |step: i64| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 0);
            let parameter = ssa.create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::I64,
            );
            let cursor =
                ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(1), MockType::I64);
            let (next, loaded) = (value(&mut ssa), value(&mut ssa));
            let mut entry = SsaBlock::new(0);
            entry.add_instruction(SsaInstruction::new((), SsaOp::Jump { target: 1 }));
            ssa.add_block(entry);
            let mut body = SsaBlock::new(1);
            let mut phi = PhiNode::new(cursor, VariableOrigin::Local(0));
            phi.add_operand(PhiOperand::new(parameter, 0));
            phi.add_operand(PhiOperand::new(next, 1));
            body.add_phi(phi);
            for op in [
                SsaOp::PtrAdd {
                    dest: next,
                    base: cursor,
                    index: None,
                    stride: 1,
                    offset: step,
                    result_type: MockType::I64,
                },
                SsaOp::LoadIndirect {
                    dest: loaded,
                    addr: next,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
                SsaOp::Branch {
                    condition: loaded,
                    true_target: 1,
                    false_target: 2,
                },
            ] {
                body.add_instruction(SsaInstruction::new((), op));
            }
            ssa.add_block(body);
            let mut exit = SsaBlock::new(2);
            exit.add_instruction(SsaInstruction::new((), SsaOp::returns(None)));
            ssa.add_block(exit);
            handed(&ssa, &[parameter], &StatedCalls)[0].own
        };
        assert_eq!(stepped(-1), Reach::Unbounded, "stepped down");
        assert_eq!(
            stepped(1),
            Reach::Upward(Some(AccessMode::Read)),
            "stepped up"
        );
    }

    /// The calls of a test: each as its effects state it, the argument its
    /// result points into among it, and the elements of argument 1 read and
    /// written through, as a formatter handed a `va_list` reaches its
    /// arguments.
    struct Formatter;

    impl CallUses<MockTarget> for Formatter {
        fn argument(&self, call: &SsaInstruction<MockTarget>, position: u32) -> Handed {
            match position {
                0 => StatedCalls.argument(call, 0),
                _ => Handed {
                    own: Reach::Upward(Some(AccessMode::Read)),
                    elements: Reach::Upward(Some(AccessMode::Update)),
                },
            }
        }

        fn result_into(&self, call: &SsaInstruction<MockTarget>) -> Option<u32> {
            StatedCalls.result_into(call)
        }
    }

    /// **A result that points into an argument is followed as it, and a
    /// list's elements are what its callee does with them.** Written through
    /// the result of a call that returns into it, the first parameter is
    /// reached as that write says, though the call keeps it in that result;
    /// returned, the result keeps it. The second,
    /// handed on as a list whose arguments the callee reads and writes, has
    /// those elements; a value read through it and stored keeps that element.
    #[test]
    fn a_result_into_an_argument_is_followed_and_a_list_has_its_callees_elements() {
        let (ssa, parameters) = function(|ssa, parameters| {
            let (end, element, cell) = (value(ssa), value(ssa), value(ssa));
            vec![
                call(
                    Some(end),
                    vec![parameters[0], parameters[1]],
                    returns_first(),
                ),
                SsaOp::StoreIndirect {
                    addr: end,
                    value: cell,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
                SsaOp::Const {
                    dest: cell,
                    value: ConstValue::I64(0),
                },
                SsaOp::LoadIndirect {
                    dest: element,
                    addr: parameters[1],
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
            ]
        });
        let uses = handed(&ssa, &parameters, &Formatter);
        assert_eq!(uses[0].own, Reach::Upward(Some(AccessMode::MayWrite)));
        assert_eq!(uses[1].own, Reach::Upward(Some(AccessMode::Read)));
        assert_eq!(uses[1].elements, Reach::Upward(Some(AccessMode::Update)));
        let (returned, parameters) = function(|ssa, parameters| {
            let end = value(ssa);
            vec![
                call(Some(end), vec![parameters[0]], returns_first()),
                SsaOp::returns(Some(end)),
            ]
        });
        assert_eq!(
            handed(&returned, &parameters[..1], &Formatter)[0].own,
            Reach::Unbounded,
            "the result returned keeps it"
        );
        let (kept_by_result, parameters) = function(|ssa, parameters| {
            let end = value(ssa);
            vec![call(
                Some(end),
                vec![parameters[0]],
                CallEffects {
                    captures: Capture::Any,
                    ..returns_first()
                },
            )]
        });
        assert_eq!(
            handed(&kept_by_result, &parameters[..1], &Formatter)[0].own,
            Reach::Upward(Some(AccessMode::MayWrite)),
            "kept only in the result it returns into"
        );
        let (kept, parameters) = function(|ssa, parameters| {
            let element = value(ssa);
            vec![
                SsaOp::LoadIndirect {
                    dest: element,
                    addr: parameters[1],
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
                SsaOp::StoreIndirect {
                    addr: parameters[0],
                    value: element,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
            ]
        });
        assert_eq!(
            handed(&kept, &parameters[1..], &Formatter)[0].elements,
            Reach::Unbounded,
            "an element stored"
        );
    }
}

//! Static execution over whole functions: what it establishes about a buffer
//! decoded from read-only data, and what it must not establish when the
//! program's input decides the result.

use std::{ops::Range, sync::mpsc, thread, time::Duration};

use analyssa::{
    PointerSize, Result,
    analysis::{
        Machine,
        budget::{Budget, WorkBudget},
        context::AnalysisContext,
        execution::{
            Address, ArgumentBytes, ByteBound, CallModel, CallResolver, CallSite, CallStack,
            CodeRelifter, Completion, FindingKind, InstructionSources, LibraryModel, MemoryRefusal,
            MemoryWriteGuard, ObjectKind, ProcessEnvironment, Root, StaticExecution, StaticFacts,
            StringUnit, UnwrittenUseKind, Value, WritePath, WriteReach,
        },
        image::Mutability,
    },
    ir::{
        Callee,
        division::DivisionRules,
        function::{SsaBlockBuilder, SsaDefSpec, SsaEditOptions, SsaFunction, SsaFunctionBuilder},
        instruction::SsaInstruction,
        ops::{
            AccessQualifiers, AtomicAccessWidth, AtomicOrdering, CmpKind, CompareBlkData,
            FenceKind, FlagCondition, NativeKindedData, SsaOp, SystemOpKind, TrapOp,
            VectorSegmentLayout,
        },
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin, VariableRole},
    },
    passes::residual::residualize_loops,
    target::Endianness,
    testing::{BytesImage, MACHINE, MockTarget, MockType, TripsAt},
};

/// Where the encoded bytes live.
const ENCODED_AT: u64 = 0x1000;

/// `"hello, world!!"` XOR `0x5a`.
const ENCODED: [u8; 14] = [
    0x32, 0x3f, 0x36, 0x36, 0x35, 0x76, 0x7a, 0x2d, 0x35, 0x28, 0x36, 0x3e, 0x7b, 0x7b,
];

/// The plain text.
const PLAIN: &[u8] = b"hello, world!!";

/// Attests the decoder fixture's allocated 32 bytes below its entry stack pointer.
struct FrameHost;

impl CallResolver<MockTarget> for FrameHost {}

impl ProcessEnvironment<MockTarget> for FrameHost {
    fn stack_extent(
        &self,
        _body: &SsaFunction<MockTarget>,
        _method: Option<&u32>,
    ) -> Option<Range<i64>> {
        Some(-32..0)
    }
}

impl CodeRelifter<MockTarget> for FrameHost {}

/// The encoded bytes as read-only data.
fn encoded_image() -> BytesImage {
    BytesImage::new()
        .with_span(ENCODED_AT, ENCODED, Mutability::ReadOnly)
        .with_number_offset(0)
}

fn tmp(ty: MockType) -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(ty)
}

/// The decode loop, and the value of its call argument.
///
/// ```text
/// 0: buf = sp - 32; src = 0x1000; jump 1
/// 1: i = phi(0, i'); byte = src[i] ^ key; buf[i] = byte; i' = i + 1
///    if i' < 14 goto 1 else 2
/// 2: emit(buf, 14); return
/// ```
///
/// `key` is `0x5a`, or the function's parameter when `keyed_by_caller`; the
/// bound is 14, or the parameter when `bounded_by_caller`.
struct Decoder {
    ssa: SsaFunction<MockTarget>,
    /// The call's block and index.
    call: (usize, usize),
}

fn decoder(keyed_by_caller: bool, bounded_by_caller: bool) -> Decoder {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let (stack, parameter) = {
        let ssa = builder.function_mut();
        let stack = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let parameter = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U8,
        );
        (stack, parameter)
    };
    let (buffer, source, zero, one, count, fixed_key) = builder
        .in_block(0, |b| {
            let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: stack,
                index: None,
                stride: 1,
                offset: -32,
                result_type: MockType::Ptr,
            })?;
            let source = b.const_value(tmp(MockType::U64), ConstValue::U64(ENCODED_AT))?;
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            let count = b.const_value(tmp(MockType::I64), ConstValue::I64(ENCODED.len() as i64))?;
            let fixed_key = b.const_value(tmp(MockType::U8), ConstValue::U8(0x5a))?;
            b.jump(1)?;
            Ok((buffer, source, zero, one, count, fixed_key))
        })
        .expect("the test fixture holds");
    let key = if keyed_by_caller {
        parameter
    } else {
        fixed_key
    };
    let bound = if bounded_by_caller { parameter } else { count };
    let index = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    let next = builder
        .in_block(1, |b| {
            let from = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: source,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let encoded = b.load_indirect(tmp(MockType::U8), from, MockType::U8)?;
            let plain = b.xor(tmp(MockType::U8), encoded, key)?;
            let to = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: buffer,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            b.store_indirect(to, plain, MockType::U8)?;
            let next = b.add(tmp(MockType::I64), index, one)?;
            b.branch_cmp(next, bound, CmpKind::Lt, false, 1, 2)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 0, zero)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 1, next)
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| {
            b.call_void(Callee::Direct(7), vec![buffer, count])?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    Decoder {
        ssa: builder.finish().expect("the test fixture holds"),
        call: (2, 0),
    }
}

fn run(ssa: &SsaFunction<MockTarget>) -> StaticFacts<MockTarget> {
    let image = encoded_image();
    let context = AnalysisContext::new(MACHINE).with_image(&image);
    StaticExecution::new(ssa, &context)
        .with_host(&FrameHost)
        .run()
}

fn stack(offset: i64) -> Address {
    Address::new(Root::Stack, offset, PointerSize::Bit64)
}

/// A fixed key over read-only bytes decodes: the loop's effect is the plain
/// text, and the call is handed it.
#[test]
fn a_fixed_key_decodes() {
    let decoder = decoder(false, false);
    let facts = run(&decoder.ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(
        facts.usage().state_snapshots,
        0,
        "an exact path must not retain growing per-iteration snapshots"
    );
    let effect = facts.loop_effect(1).expect("the test fixture holds");
    assert_eq!(effect.writes, vec![(stack(-32), PLAIN.to_vec())]);
    assert_eq!(effect.exit, (1, 2));
    let arguments = facts.call_arguments(decoder.call.0, decoder.call.1);
    assert_eq!(
        arguments.first().map(|argument| argument.bytes.as_slice()),
        Some(PLAIN)
    );
}

/// A key the caller supplies decodes nothing: the loop has no effect the
/// execution can state, and the call is handed no known byte.
#[test]
fn a_callers_key_decodes_nothing() {
    let decoder = decoder(true, false);
    let facts = run(&decoder.ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert!(facts.loop_effect(1).is_none());
    assert!(
        facts
            .call_arguments(decoder.call.0, decoder.call.1)
            .is_empty()
    );
}

/// A loop the caller bounds closes: the joins at its header generalise the
/// counter, the exploration finishes, and the loop has no effect that holds
/// on every run.
#[test]
fn a_callers_bound_closes_the_loop() {
    let decoder = decoder(false, true);
    let facts = run(&decoder.ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert!(facts.loop_effect(1).is_none());
}

/// Ordered effects remain observable even when all decoded bytes are known.
#[test]
fn fences_prevent_loop_replacement() {
    for kind in [
        FenceKind::Full,
        FenceKind::Acquire,
        FenceKind::Release,
        FenceKind::AcqRel,
        FenceKind::SeqCst,
        FenceKind::Loads,
        FenceKind::Stores,
    ] {
        let mut decoder = decoder(false, false);
        decoder
            .ssa
            .edit(SsaEditOptions::new(), |editor| {
                editor.insert_before_terminator(
                    1,
                    SsaInstruction::synthetic(SsaOp::Fence { kind }),
                )?;
                Ok(())
            })
            .expect("the test fixture holds");
        let facts = run(&decoder.ssa);
        assert!(facts.is_complete());
        assert!(facts.loop_effect(1).is_none(), "{kind:?}");
        assert_eq!(
            residualize_loops(&mut decoder.ssa, &facts).expect("the test fixture holds"),
            0
        );
    }
}

/// What the decoder loop also does on each iteration, for
/// [`intermediate_effects_decide_loop_replacement`].
#[derive(Debug, Clone, Copy)]
enum Intermediate {
    /// `1 / index`: zero on the first iteration.
    DivideByIndex,
    /// `index / 1`.
    DivideByOne,
    /// A volatile read of the byte the iteration decodes.
    VolatileLoad,
    /// A volatile write of the byte the iteration stores.
    VolatileStore,
}

/// **What a replaced loop does on the way is part of the claim.** A division
/// that traps on one iteration, or a volatile access, keeps the decoder
/// loop; a division that completes on every iteration, by its divisor or by
/// the machine's own outcome for a zero divisor, does not.
#[test]
fn intermediate_effects_decide_loop_replacement() {
    for (case, rules, replaced) in [
        (Intermediate::DivideByIndex, DivisionRules::CHECKED, false),
        (Intermediate::DivideByIndex, DivisionRules::ARM, true),
        (Intermediate::DivideByOne, DivisionRules::CHECKED, true),
        (Intermediate::VolatileLoad, DivisionRules::CHECKED, false),
        (Intermediate::VolatileStore, DivisionRules::CHECKED, false),
    ] {
        let mut decoder = decoder(false, false);
        let body = decoder.ssa.block(1).expect("the test fixture holds");
        let index = body
            .phi_nodes()
            .first()
            .expect("the test fixture holds")
            .result();
        let def = |at: usize| {
            body.instruction(at)
                .and_then(|instruction| instruction.op().dest())
                .expect("the test fixture holds")
        };
        let (from, encoded, to) = (def(0), def(1), def(3));
        decoder
            .ssa
            .edit(SsaEditOptions::new(), |editor| {
                let one = editor.create_fresh_variable(
                    VariableOrigin::Phi,
                    0,
                    DefSite::instruction(1, 0),
                    MockType::I64,
                );
                editor.insert_before_terminator(
                    1,
                    SsaInstruction::synthetic(SsaOp::Const {
                        dest: one,
                        value: ConstValue::I64(1),
                    }),
                )?;
                let defines = !matches!(case, Intermediate::VolatileStore);
                let dest = defines.then(|| {
                    editor.create_fresh_variable(
                        VariableOrigin::Phi,
                        0,
                        DefSite::instruction(1, 0),
                        if matches!(case, Intermediate::VolatileLoad) {
                            MockType::U8
                        } else {
                            MockType::I64
                        },
                    )
                });
                let dest = dest.unwrap_or(one);
                let volatile = AccessQualifiers {
                    volatile: true,
                    ..AccessQualifiers::default()
                };
                let op = match case {
                    Intermediate::DivideByIndex => SsaOp::Div {
                        dest,
                        left: one,
                        right: index,
                        unsigned: true,
                        flags: None,
                    },
                    Intermediate::DivideByOne => SsaOp::Div {
                        dest,
                        left: index,
                        right: one,
                        unsigned: true,
                        flags: None,
                    },
                    Intermediate::VolatileLoad => SsaOp::LoadIndirect {
                        dest,
                        addr: from,
                        value_type: MockType::U8,
                        access: volatile,
                    },
                    Intermediate::VolatileStore => SsaOp::StoreIndirect {
                        addr: to,
                        value: encoded,
                        value_type: MockType::U8,
                        access: volatile,
                    },
                };
                editor.insert_before_terminator(1, SsaInstruction::synthetic(op))?;
                Ok(())
            })
            .expect("the test fixture holds");
        let image = encoded_image();
        let context = AnalysisContext::new(MACHINE.with_division_rules(rules)).with_image(&image);
        let facts = StaticExecution::new(&decoder.ssa, &context)
            .with_host(&FrameHost)
            .run();
        assert_eq!(facts.loop_effect(1).is_some(), replaced, "{case:?}");
        assert_eq!(
            residualize_loops(&mut decoder.ssa, &facts).expect("the test fixture holds"),
            usize::from(replaced),
            "{case:?}"
        );
    }
}

/// **Skipping a decoder preserves the initialized bytes the consumer
/// observes.** The decoder is entered under an unknown condition, and its
/// bytes are written back on that arm alone: the entry still tests, the
/// residual lies on a block split onto the edge into the loop, and the arm
/// that skips the loop reaches the consumer as it did.
#[test]
fn conditional_loop_entry_writes_its_residual_on_its_own_arm() {
    let mut decoder = decoder(false, false);
    let condition = decoder
        .ssa
        .variables()
        .iter()
        .find(|v| matches!(v.origin(), VariableOrigin::Argument(0)))
        .map(|v| v.id())
        .expect("the test fixture holds");
    let buffer = decoder
        .ssa
        .block(0)
        .and_then(|block| block.instruction(0))
        .and_then(|i| i.op().dest())
        .expect("the test fixture holds");
    decoder
        .ssa
        .edit(SsaEditOptions::new(), |editor| {
            let byte = editor.create_fresh_variable(
                VariableOrigin::Phi,
                0,
                DefSite::entry(),
                MockType::U8,
            );
            let count = editor.create_fresh_variable(
                VariableOrigin::Phi,
                0,
                DefSite::entry(),
                MockType::U64,
            );
            editor.insert_before_terminator(
                0,
                SsaInstruction::synthetic(SsaOp::Const {
                    dest: byte,
                    value: ConstValue::U8(b'!'),
                }),
            )?;
            editor.insert_before_terminator(
                0,
                SsaInstruction::synthetic(SsaOp::Const {
                    dest: count,
                    value: ConstValue::U64(14),
                }),
            )?;
            editor.insert_before_terminator(
                0,
                SsaInstruction::synthetic(SsaOp::InitBlk {
                    dest_addr: buffer,
                    value: byte,
                    size: count,
                    backward: None,
                    access: AccessQualifiers::FLAT,
                }),
            )?;
            editor.replace_terminator_op(
                0,
                SsaOp::Branch {
                    condition,
                    true_target: 1,
                    false_target: 2,
                },
            )?;
            // The new edge reaches block 2, which has no phi and reads only
            // values block 0 defines: nothing it carries needs restating.
            editor.declare_repaired();
            Ok(())
        })
        .expect("the test fixture holds");
    let facts = run(&decoder.ssa);
    assert!(facts.is_complete());
    assert!(
        facts.loop_effect(1).is_some(),
        "the taken edge still decodes"
    );
    assert!(
        facts
            .call_arguments(decoder.call.0, decoder.call.1)
            .is_empty(),
        "the two paths emit different bytes"
    );
    let decoded: Vec<u64> = facts
        .loop_effect(1)
        .and_then(|effect| effect.writes.first())
        .map(|(_, bytes)| bytes.iter().map(|byte| u64::from(*byte)).collect())
        .expect("the test fixture holds");
    assert_eq!(
        residualize_loops(&mut decoder.ssa, &facts).expect("the test fixture holds"),
        1
    );
    decoder.ssa.validate().expect("the test fixture holds");
    let entry = decoder.ssa.block(0).expect("the test fixture holds");
    let Some(SsaOp::Branch {
        condition: tested,
        true_target,
        false_target,
    }) = entry.control_terminator()
    else {
        panic!("the entry ends in a branch");
    };
    assert_eq!((*tested, *false_target), (condition, 2));
    // Nothing the residual writes is hoisted onto the entry.
    assert!(
        !entry
            .instructions()
            .iter()
            .any(|instruction| matches!(instruction.op(), SsaOp::StoreIndirect { .. }))
    );
    let residual = decoder
        .ssa
        .block(*true_target)
        .expect("the test fixture holds");
    assert_eq!(residual.successors()[..], [2]);
    let stored: Vec<u64> = residual
        .instructions()
        .iter()
        .filter_map(|instruction| match instruction.op() {
            SsaOp::StoreIndirect { value, .. } => decoder.ssa.get_var_constant(*value)?.as_u64(),
            _ => None,
        })
        .collect();
    assert_eq!(stored, decoded);
}

/// A possibly faulting unused read is not erased with a deterministic decoder.
#[test]
fn an_unknown_read_prevents_loop_replacement() {
    let mut decoder = decoder(false, false);
    decoder
        .ssa
        .edit(SsaEditOptions::new(), |editor| {
            let address = editor.create_fresh_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            let loaded = editor.create_fresh_variable(
                VariableOrigin::Phi,
                0,
                DefSite::entry(),
                MockType::U8,
            );
            editor.insert_before_terminator(
                1,
                SsaInstruction::synthetic(SsaOp::LoadIndirect {
                    dest: loaded,
                    addr: address,
                    value_type: MockType::U8,
                    access: AccessQualifiers::FLAT,
                }),
            )?;
            Ok(())
        })
        .expect("the test fixture holds");
    let facts = run(&decoder.ssa);
    assert!(facts.is_complete());
    assert!(facts.loop_effect(1).is_none());
    assert_eq!(
        residualize_loops(&mut decoder.ssa, &facts).expect("the test fixture holds"),
        0
    );
}

/// Fills repeat the low element in target byte order, including partial tails.
#[test]
fn fills_follow_target_byte_order() {
    for (order, width, expected) in [
        (Endianness::Little, 1, vec![0x44; 5]),
        (Endianness::Big, 1, vec![0x44; 5]),
        (Endianness::Little, 2, vec![0x44, 0x33, 0x44, 0x33, 0x44]),
        (Endianness::Big, 2, vec![0x33, 0x44, 0x33, 0x44, 0x33]),
        (Endianness::Little, 4, vec![0x44, 0x33, 0x22, 0x11, 0x44]),
        (Endianness::Big, 4, vec![0x11, 0x22, 0x33, 0x44, 0x11]),
        (Endianness::Little, 8, vec![0x44, 0x33, 0x22, 0x11, 0x88]),
        (Endianness::Big, 8, vec![0xff, 0xee, 0xdd, 0x88, 0x11]),
    ] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = {
            let ssa = builder.function_mut();
            let value = ssa.create_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            if let Some(v) = ssa.variable_mut(value) {
                v.set_role(VariableRole::EntryStackPointer);
            }
            value
        };
        builder
            .in_block(0, |b| {
                let target = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset: -16,
                    result_type: MockType::Ptr,
                })?;
                let (ty, value) = match width {
                    1 => (MockType::U8, ConstValue::U8(0x44)),
                    2 => (MockType::U16, ConstValue::U16(0x3344)),
                    4 => (MockType::U32, ConstValue::U32(0x11223344)),
                    _ => (MockType::U64, ConstValue::U64(0xffeedd8811223344)),
                };
                let value = b.const_value(tmp(ty), value)?;
                let size = b.const_value(tmp(MockType::U64), ConstValue::U64(5))?;
                b.init_blk(target, value, size, None)?;
                b.call_void(Callee::Direct(7), vec![target, size])?;
                b.ret(None)
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let context = AnalysisContext::new(Machine {
            byte_order: Some(order),
            ..MACHINE
        });
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&FrameHost)
            .run();
        assert!(facts.is_complete());
        assert_eq!(
            facts.call_arguments(0, 4).first().map(|a| &a.bytes),
            Some(&expected),
            "{order:?} element {width}"
        );
    }
}

/// Runs a budget regression with a bounded wait even if the interpreter loops.
fn completion_with_timeout(build: fn() -> SsaFunction<MockTarget>) -> Completion {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let ssa = build();
        let context = AnalysisContext::new(MACHINE)
            .with_budget(WorkBudget::DEFAULT.with_limit(Budget::ExecutionSteps, 16));
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&FrameHost)
            .run();
        // A run its budget stopped publishes nothing.
        if matches!(facts.completion(), Completion::Exhausted(_)) {
            assert!(facts.constants().is_empty());
        }
        let _ = sender.send(facts.completion());
    });
    let completion = receiver.recv_timeout(Duration::from_secs(10));
    assert!(
        completion.is_ok(),
        "static execution did not finish within ten seconds"
    );
    completion.expect("the test fixture holds")
}

/// A loop that comes back round with the state it held before does so without
/// end: its path ends there, and the run completes within its budget.
#[test]
fn a_control_only_loop_ends_where_its_state_recurs() {
    let completion = completion_with_timeout(|| {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |b| b.jump(0))
            .expect("the test fixture holds");
        builder.finish().expect("the test fixture holds")
    });
    assert!(matches!(completion, Completion::Complete), "{completion:?}");
}

/// An opaque call leaves the loop's state as it was on each round, so the
/// loop's path ends where that state recurs.
#[test]
fn a_call_only_loop_ends_where_its_state_recurs() {
    let completion = completion_with_timeout(|| {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |b| {
                b.call_void(Callee::Direct(7), vec![])?;
                b.jump(0)
            })
            .expect("the test fixture holds");
        builder.finish().expect("the test fixture holds")
    });
    assert!(matches!(completion, Completion::Complete), "{completion:?}");
}

/// **A loop that defines an unknown value on every round still comes back
/// round.** The opaque call's result is a value nobody knows, named afresh
/// each round; its state at the next round is the one before up to that
/// name, so the loop's path ends there.
#[test]
fn a_loop_defining_an_unknown_ends_where_its_state_recurs() {
    let completion = completion_with_timeout(|| {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |b| {
                b.call(tmp(MockType::I64), Callee::Direct(7), vec![])?;
                b.jump(0)
            })
            .expect("the test fixture holds");
        builder.finish().expect("the test fixture holds")
    });
    assert!(matches!(completion, Completion::Complete), "{completion:?}");
}

/// **A loop that stores an unknown value on every round still comes back
/// round.** The value the call returns, named afresh each round, is stored
/// in the frame: memory holds the new name where it held the old one.
#[test]
fn a_loop_storing_an_unknown_ends_where_its_state_recurs() {
    let completion = completion_with_timeout(|| {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = entry_stack(&mut builder);
        builder
            .in_block(0, |b| {
                let slot = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset: -8,
                    result_type: MockType::Ptr,
                })?;
                let held = b.call(tmp(MockType::I64), Callee::Direct(7), vec![])?;
                b.store_indirect(slot, held, MockType::I64)?;
                b.jump(0)
            })
            .expect("the test fixture holds");
        builder.finish().expect("the test fixture holds")
    });
    assert!(matches!(completion, Completion::Complete), "{completion:?}");
}

/// **A loop that carries an unknown value into the next round still comes
/// back round.** `y = x; x = unknown();`: a round later the state holds as
/// `y` the very value the earlier one held as `x`, so the two are not one
/// up to new numbers; two rounds later every number is new, and the path
/// ends there.
#[test]
fn a_loop_carrying_an_unknown_ends_where_its_state_recurs() {
    let completion = completion_with_timeout(|| {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let first = builder
            .in_block(0, |b| {
                let first = b.call(tmp(MockType::I64), Callee::Direct(7), vec![])?;
                b.jump(1)?;
                Ok(first)
            })
            .expect("the test fixture holds");
        let carried = builder
            .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
            .expect("the test fixture holds");
        let made = builder
            .in_block(1, |b| {
                let made = b.call(tmp(MockType::I64), Callee::Direct(7), vec![])?;
                b.call_void(Callee::Direct(8), vec![carried])?;
                b.jump(1)?;
                Ok(made)
            })
            .expect("the test fixture holds");
        for (predecessor, operand) in [(0, first), (1, made)] {
            builder
                .add_phi_operand(1, carried, predecessor, operand)
                .expect("the test fixture holds");
        }
        builder.finish().expect("the test fixture holds")
    });
    assert!(matches!(completion, Completion::Complete), "{completion:?}");
}

/// Serves the body of method 5: it returns what an opaque call returns.
struct SourceHost {
    source: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for SourceHost {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        (*method == 5).then_some(&self.source)
    }
}

impl ProcessEnvironment<MockTarget> for SourceHost {}

impl CodeRelifter<MockTarget> for SourceHost {}

/// **A loop that calls a body on every round still comes back round.**
/// `for (;;) sink(source());`: each round enters the callee as a fresh
/// activation, which names the opaque call's result under that activation
/// and a fresh run, and returns it. The state at the loop head differs from
/// the round before only in those numbers, so the path ends there.
#[test]
fn a_loop_calling_a_body_ends_where_its_state_recurs() {
    let mut source = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    source
        .in_block(0, |b| {
            let made = b.call(tmp(MockType::I64), Callee::Direct(7), vec![])?;
            b.ret(Some(made))
        })
        .expect("the test fixture holds");
    let source = source.finish().expect("the test fixture holds");
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder
        .in_block(0, |b| {
            let made = b.call(tmp(MockType::I64), Callee::Direct(5), vec![])?;
            b.call_void(Callee::Direct(8), vec![made])?;
            b.jump(0)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(MACHINE)
        .with_budget(WorkBudget::DEFAULT.with_limit(Budget::ExecutionSteps, 64));
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&SourceHost { source })
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
}

/// The instructions a block runs as work no later instruction reads: `WORK`
/// additions of constants, each counted as a step.
const WORK: usize = 32;

/// Emits [`WORK`] additions into the block `b` builds, none read again.
fn work(b: &mut SsaBlockBuilder<'_, MockTarget>) -> Result<()> {
    let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
    for _ in 0..WORK {
        b.add(tmp(MockType::I64), one, one)?;
    }
    Ok(())
}

/// An argument of the function `builder` builds: its `index`th, a number
/// nobody knows.
fn argument(builder: &mut SsaFunctionBuilder<MockTarget>, index: u16) -> SsaVarId {
    builder.function_mut().create_variable(
        VariableOrigin::Argument(index),
        0,
        DefSite::entry(),
        MockType::I64,
    )
}

/// Builds, into `builder`, a diamond branching on an argument nobody knows,
/// each side defining a different number, the sides meeting at block 3,
/// where `last` builds what the function does from there. Returns the
/// numbers.
fn diamond(
    builder: &mut SsaFunctionBuilder<MockTarget>,
    last: impl FnOnce(&mut SsaBlockBuilder<'_, MockTarget>) -> Result<()>,
) -> Vec<SsaVarId> {
    let input = argument(builder, 0);
    builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            b.branch_cmp(input, zero, CmpKind::Eq, false, 1, 2)
        })
        .expect("the test fixture holds");
    let mut numbers = Vec::new();
    for (block, number) in [(1, 1), (2, 2)] {
        numbers.push(
            builder
                .in_block(block, |b| {
                    let number = b.const_value(tmp(MockType::I64), ConstValue::I64(number))?;
                    b.jump(3)?;
                    Ok(number)
                })
                .expect("the test fixture holds"),
        );
    }
    builder.in_block(3, last).expect("the test fixture holds");
    numbers
}

/// **Paths that differ only in what no later instruction reads meet as
/// one.** A diamond branches on an argument nobody knows, each side
/// defining a number the block they meet at never reads. There the second
/// path to arrive holds what the first did, up to that number and the edge
/// it came in by, which the block's phis alone read: what it could do the
/// first has done, so the work after the meeting runs once. The oracle: the
/// steps of one run of the work and the few before it; a path kept apart by
/// the number, or by the edge, runs the work again.
#[test]
fn paths_apart_only_in_unread_values_meet_as_one() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    diamond(&mut builder, |b| {
        work(b)?;
        b.ret(None)?;
        Ok(())
    });
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&FrameHost)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert!(
        facts.usage().steps < 2 * WORK,
        "the work after the meeting runs once: {} steps",
        facts.usage().steps
    );
}

/// **A caller waits on its call holding only what it reads after it.**
/// A diamond's sides define different numbers and meet, where a phi takes
/// them; an addition reads the phi before a call, and nothing after it. The
/// met path and the one it joined both make the call. The callee branches
/// on an opaque call's result and meets before its work: there every path,
/// whichever caller's path it came by, holds the same, so the work runs
/// once. The oracle: the steps of one run of the work and the few around
/// it; with the caller keeping what it no longer reads, its two paths stand
/// apart in the callee, and the work runs twice.
#[test]
fn a_caller_waits_on_its_call_holding_only_what_it_reads_after() {
    let mut source = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    source
        .in_block(0, |b| {
            let made = b.call(tmp(MockType::I64), Callee::Direct(7), vec![])?;
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            b.branch_cmp(made, zero, CmpKind::Eq, false, 1, 2)
        })
        .expect("the test fixture holds");
    for block in [1, 2] {
        source
            .in_block(block, |b| b.jump(3))
            .expect("the test fixture holds");
    }
    source
        .in_block(3, |b| {
            work(b)?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    let source = source.finish().expect("the test fixture holds");

    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let met = builder
        .in_block(3, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    let numbers = diamond(&mut builder, |b| {
        b.add(tmp(MockType::I64), met, met)?;
        b.call_void(Callee::Direct(5), vec![])?;
        b.ret(None)?;
        Ok(())
    });
    for (predecessor, value) in [1, 2].into_iter().zip(numbers) {
        builder
            .add_phi_operand(3, met, predecessor, value)
            .expect("the test fixture holds");
    }
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&SourceHost { source })
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert!(
        facts.usage().steps < 2 * WORK,
        "the callee's work runs once: {} steps",
        facts.usage().steps
    );
}

/// Enters method 5 as its body, and has each call's callee start its stack
/// 16 bytes below where the caller's started: the host names the caller's
/// entry stack pointer, read at the call though the call names no operand
/// of it.
struct EntryStackHost {
    callee: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for EntryStackHost {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        (*method == 5).then_some(&self.callee)
    }
}

impl ProcessEnvironment<MockTarget> for EntryStackHost {
    fn stack_extent(&self, _: &SsaFunction<MockTarget>, _: Option<&u32>) -> Option<Range<i64>> {
        Some(-32..0)
    }

    fn call_stack(&self, site: CallSite<'_, MockTarget>) -> Option<CallStack> {
        Some(CallStack {
            stack_pointer: Some(site.caller.entry_stack_pointer()?),
            adjustment: -16,
        })
    }
}

impl CodeRelifter<MockTarget> for EntryStackHost {}

/// The stack pointer a function of `builder` is entered with.
fn entry_stack_pointer(builder: &mut SsaFunctionBuilder<MockTarget>) -> SsaVarId {
    let ssa = builder.function_mut();
    let stack = ssa.create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    if let Some(variable) = ssa.variable_mut(stack) {
        variable.set_role(VariableRole::EntryStackPointer);
    }
    stack
}

/// **An activation keeps the values it was entered with where paths
/// meet.** The root goes one of two ways on an argument nobody knows; where
/// they meet it calls a body, whose stack the host says starts 16 bytes
/// below the stack pointer the root was entered with. No instruction of
/// the root reads that pointer, yet it is no value the meeting may forget:
/// the activation holds it from entry on every path alike, and forgotten it
/// would read as an input nobody knows, not the stack it was, and the
/// callee would run on a stack of its own. The callee returns its stack
/// pointer: 16 bytes below the root's. The oracle is the host's statement.
#[test]
fn an_activation_keeps_its_entry_values_where_paths_meet() {
    let mut callee = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let pointer = entry_stack_pointer(&mut callee);
    callee
        .in_block(0, |b| b.ret(Some(pointer)))
        .expect("the test fixture holds");
    let callee = callee.finish().expect("the test fixture holds");

    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    entry_stack_pointer(&mut builder);
    diamond(&mut builder, |b| {
        let held = b.call(tmp(MockType::Ptr), Callee::Direct(5), vec![])?;
        b.ret(Some(held))?;
        Ok(())
    });
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&EntryStackHost { callee })
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(facts.returned(), Some(&Value::Addr(stack(-16))));
}

/// A loop over `x = phi(start, step(x))`, which runs on without end.
fn stepping_loop(
    step: fn(
        &mut SsaBlockBuilder<'_, MockTarget>,
        SsaVarId,
        SsaVarId,
    ) -> analyssa::Result<SsaVarId>,
) -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let (zero, one) = builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            b.jump(1)?;
            Ok((zero, one))
        })
        .expect("the test fixture holds");
    let held = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    let next = builder
        .in_block(1, |b| {
            let next = step(b, held, one)?;
            b.jump(1)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, held, 0, zero)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, held, 1, next)
        .expect("the test fixture holds");
    builder.finish().expect("the test fixture holds")
}

/// A value that alternates between two states comes back round with the
/// state of two rounds before: a cycle longer than one round ends too.
#[test]
fn a_loop_alternating_between_two_states_ends_where_they_recur() {
    let completion = completion_with_timeout(|| {
        stepping_loop(|b, held, one| b.xor(tmp(MockType::I64), held, one))
    });
    assert!(matches!(completion, Completion::Complete), "{completion:?}");
}

/// A count that grows on every round never comes back to a state it held, so
/// only the budget stops it.
#[test]
fn a_counting_loop_exhausts_its_budget() {
    let completion = completion_with_timeout(|| {
        stepping_loop(|b, held, one| b.add(tmp(MockType::I64), held, one))
    });
    assert!(
        matches!(completion, Completion::Exhausted(exhaustion) if exhaustion.budget == Budget::ExecutionSteps && exhaustion.limit == 16),
        "{completion:?}"
    );
}

/// **A side that proves an image address equal to a number holds that
/// number.** One way makes an address of the image's byte at `0x1000`, the
/// other the `-1` a failed mapping returns, as a `mmap` wrapper's two
/// returns do; where they meet, the value is an address of the image at an
/// offset nobody knows. The side of `x == 0x1000` holds `0x1000`, and a load
/// through it reads the image's byte there, `0x2a`; the control, the side of
/// `x != 0x1000`, is a path the load is never on.
#[test]
fn a_side_proving_an_image_address_equal_to_a_number_holds_it() {
    const AT: u64 = 0x1000;
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let taken = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::U64,
    );
    builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::U64), ConstValue::U64(0))?;
            b.branch_cmp(taken, zero, CmpKind::Eq, false, 1, 2)
        })
        .expect("the test fixture holds");
    let address = builder
        .in_block(1, |b| {
            let number = b.const_value(tmp(MockType::U64), ConstValue::U64(AT))?;
            let address = b.emit_def(tmp(MockType::U64), |dest| SsaOp::PtrAdd {
                dest,
                base: number,
                index: None,
                stride: 1,
                offset: 0,
                result_type: MockType::U64,
            })?;
            b.jump(3)?;
            Ok(address)
        })
        .expect("the test fixture holds");
    let failed = builder
        .in_block(2, |b| {
            let failed = b.const_value(tmp(MockType::U64), ConstValue::U64(u64::MAX))?;
            b.jump(3)?;
            Ok(failed)
        })
        .expect("the test fixture holds");
    let held = builder
        .in_block(3, |b| b.empty_phi(tmp(MockType::U64)))
        .expect("the test fixture holds");
    builder
        .add_phi_operand(3, held, 1, address)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(3, held, 2, failed)
        .expect("the test fixture holds");
    builder
        .in_block(3, |b| {
            let wanted = b.const_value(tmp(MockType::U64), ConstValue::U64(AT))?;
            b.branch_cmp(held, wanted, CmpKind::Eq, true, 4, 5)
        })
        .expect("the test fixture holds");
    let loaded = builder
        .in_block(4, |b| {
            let loaded = b.load_indirect(tmp(MockType::U8), held, MockType::U8)?;
            b.ret(Some(loaded))?;
            Ok(loaded)
        })
        .expect("the test fixture holds");
    builder
        .in_block(5, |b| b.ret(None))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let image = BytesImage::new()
        .with_span(AT, [0x2a; 16], Mutability::ReadOnly)
        .with_number_offset(0);
    let context = AnalysisContext::new(MACHINE).with_image(&image);
    let facts = StaticExecution::new(&ssa, &context).run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(facts.constant(loaded), Some(&ConstValue::U8(0x2a)));
}

/// **The path budget bounds the paths held at once, not those begun.** A
/// root tests each of eight bits of its argument in turn, both ways of each
/// test meeting before the next: it begins eight paths beside its first,
/// but never holds more than two. Allowed two paths it runs to its end;
/// allowed one, its first undecided test is over the budget.
#[test]
fn the_path_budget_bounds_the_paths_held_at_once() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let argument = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::U64,
    );
    let tests = 8;
    for test in 0..tests {
        let at = test * 3;
        builder
            .in_block(at, |b| {
                let bit = b.const_value(tmp(MockType::U64), ConstValue::U64(1_u64 << test))?;
                let held = b.and(tmp(MockType::U64), argument, bit)?;
                let zero = b.const_value(tmp(MockType::U64), ConstValue::U64(0))?;
                b.branch_cmp(held, zero, CmpKind::Eq, false, at + 1, at + 2)
            })
            .expect("the test fixture holds");
        for way in [at + 1, at + 2] {
            builder
                .in_block(way, |b| b.jump(at + 3))
                .expect("the test fixture holds");
        }
    }
    builder
        .in_block(tests * 3, |b| b.ret(None))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    for (paths, complete) in [(2, true), (1, false)] {
        let context = AnalysisContext::new(MACHINE)
            .with_budget(WorkBudget::DEFAULT.with_limit(Budget::ExecutionPaths, paths));
        let completion = StaticExecution::new(&ssa, &context).run().completion();
        if complete {
            assert_eq!(completion, Completion::Complete);
        } else {
            assert!(
                matches!(completion, Completion::Exhausted(exhaustion) if exhaustion.budget == Budget::ExecutionPaths),
                "{completion:?}"
            );
        }
    }
}

/// A function's entry stack pointer.
fn entry_stack(builder: &mut SsaFunctionBuilder<MockTarget>) -> SsaVarId {
    let ssa = builder.function_mut();
    let stack = ssa.create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    ssa.variable_mut(stack)
        .expect("the test fixture holds")
        .set_role(VariableRole::EntryStackPointer);
    stack
}

/// A loop that stores the same byte on every round holds the same memory
/// from its second round on, and ends there.
#[test]
fn a_loop_storing_the_same_byte_ends_where_its_state_recurs() {
    let completion = completion_with_timeout(|| {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = entry_stack(&mut builder);
        builder
            .in_block(0, |b| {
                let slot = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset: -8,
                    result_type: MockType::Ptr,
                })?;
                let byte = b.const_value(tmp(MockType::U8), ConstValue::U8(0x2a))?;
                b.store_indirect(slot, byte, MockType::U8)?;
                b.jump(0)
            })
            .expect("the test fixture holds");
        builder.finish().expect("the test fixture holds")
    });
    assert!(matches!(completion, Completion::Complete), "{completion:?}");
}

/// What a program does before it spins for ever holds on every run: the
/// spin ends its path, and the facts before it are published.
#[test]
fn facts_before_a_spin_are_published() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let stack = entry_stack(&mut builder);
    builder
        .in_block(0, |b| {
            let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: stack,
                index: None,
                stride: 1,
                offset: -16,
                result_type: MockType::Ptr,
            })?;
            let text = b.const_value(tmp(MockType::U32), ConstValue::U32(0x0021_6968))?;
            b.store_indirect(buffer, text, MockType::U32)?;
            let size = b.const_value(tmp(MockType::U64), ConstValue::U64(4))?;
            b.call_void(Callee::Direct(7), vec![buffer, size])?;
            b.jump(1)
        })
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| b.jump(1))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(Machine {
        byte_order: Some(Endianness::Little),
        ..MACHINE
    })
    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::ExecutionSteps, 64));
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&FrameHost)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(
        facts
            .call_arguments(0, 4)
            .first()
            .map(|a| a.bytes.as_slice()),
        Some(&b"hi!\0"[..])
    );
}

/// Losing a stack-derived index must invalidate every potentially addressed byte.
#[test]
fn unknown_stack_offsets_do_not_preserve_stale_plaintext() {
    for unknown in [false, true] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let (stack, input) = {
            let ssa = builder.function_mut();
            let stack = ssa.create_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            ssa.variable_mut(stack)
                .expect("the test fixture holds")
                .set_role(VariableRole::EntryStackPointer);
            let input = ssa.create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::I64,
            );
            (stack, input)
        };
        builder
            .in_block(0, |b| {
                let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset: -16,
                    result_type: MockType::Ptr,
                })?;
                let contents =
                    b.const_value(tmp(MockType::U64), ConstValue::U64(0x0807_0605_0403_0201))?;
                b.store_indirect(buffer, contents, MockType::U64)?;
                let index = if unknown {
                    input
                } else {
                    b.const_value(tmp(MockType::I64), ConstValue::I64(3))?
                };
                let target = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: buffer,
                    index: Some(index),
                    stride: 1,
                    offset: 0,
                    result_type: MockType::Ptr,
                })?;
                let zero = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
                b.store_indirect(target, zero, MockType::U8)?;
                b.call_void(analyssa::ir::Callee::Direct(99), vec![buffer])?;
                b.ret(None)
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let facts = run(&ssa);
        assert!(facts.is_complete(), "{:?}", facts.completion());
        let calls = facts.calls();
        let (_, arguments) = calls.first().expect("the test fixture holds");
        if unknown {
            assert!(arguments.is_empty());
        } else {
            assert_eq!(
                arguments.first().map(|bytes| bytes.bytes.as_slice()),
                Some([1, 2, 3, 0, 5, 6, 7, 8].as_slice())
            );
        }
    }
}

/// An unknown loop bound must converge with a separate header and body as well.
#[test]
fn unknown_bounds_keep_arrival_history_after_an_exit_path_returns() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let bound = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I64,
    );
    let (zero, one) = builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            b.jump(1)?;
            Ok((zero, one))
        })
        .expect("the test fixture holds");
    let index = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| b.branch_cmp(index, bound, CmpKind::Lt, false, 2, 3))
        .expect("the test fixture holds");
    let next = builder
        .in_block(2, |b| {
            let next = b.add(tmp(MockType::I64), index, one)?;
            b.jump(1)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 0, zero)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 2, next)
        .expect("the test fixture holds");
    builder
        .in_block(3, |b| b.ret(None))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(MACHINE)
        .with_budget(WorkBudget::default().with_limit(Budget::ExecutionSteps, 1000));
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&FrameHost)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert!(facts.usage().steps < 1000);
}

/// **A loop of unknown bound ends with a branch in its body as well.** The
/// count runs to an input nobody knows, and each round branches on a byte
/// read through another input, storing a different byte on each side before
/// the sides meet. Whichever path comes round to the header first, the
/// continuing side of the bound's test came round through a way that may
/// decide another round: it is joined with what the header holds, which
/// widens the count, and the run ends well within its steps.
#[test]
fn an_unknown_bound_with_a_branch_in_its_body_still_converges() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
    let (stack, bound, input) = {
        let ssa = builder.function_mut();
        let stack = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let bound = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I64,
        );
        let input = ssa.create_variable(
            VariableOrigin::Argument(1),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        (stack, bound, input)
    };
    let (zero, one, side) = builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            let side = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: stack,
                index: None,
                stride: 0,
                offset: -8,
                result_type: MockType::Ptr,
            })?;
            b.jump(1)?;
            Ok((zero, one, side))
        })
        .expect("the test fixture holds");
    let index = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| b.branch_cmp(index, bound, CmpKind::Lt, false, 2, 6))
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| {
            let read = b.load_indirect(tmp(MockType::U8), input, MockType::U8)?;
            let nul = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
            b.branch_cmp(read, nul, CmpKind::Eq, true, 3, 4)
        })
        .expect("the test fixture holds");
    for (block, byte) in [(3, 1u8), (4, 2)] {
        builder
            .in_block(block, |b| {
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(side, value, MockType::U8)?;
                b.jump(5)
            })
            .expect("the test fixture holds");
    }
    let next = builder
        .in_block(5, |b| {
            let next = b.add(tmp(MockType::I64), index, one)?;
            b.jump(1)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    for (predecessor, value) in [(0, zero), (5, next)] {
        builder
            .add_phi_operand(1, index, predecessor, value)
            .expect("the test fixture holds");
    }
    builder
        .in_block(6, |b| b.ret(None))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(MACHINE)
        .with_budget(WorkBudget::default().with_limit(Budget::ExecutionSteps, 1000));
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&FrameHost)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert!(facts.usage().steps < 1000);
}

/// Loading partial pointer bits must not erase their ability to address the stack.
#[test]
fn partially_overwritten_stack_pointers_invalidate_their_pointees() {
    for partial in [false, true] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        builder
            .function_mut()
            .variable_mut(stack)
            .expect("the test fixture holds")
            .set_role(VariableRole::EntryStackPointer);
        builder
            .in_block(0, |b| {
                let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset: -32,
                    result_type: MockType::Ptr,
                })?;
                let slot = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset: -16,
                    result_type: MockType::Ptr,
                })?;
                let contents =
                    b.const_value(tmp(MockType::U64), ConstValue::U64(0x0807_0605_0403_0201))?;
                let zero = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
                b.store_indirect(buffer, contents, MockType::U64)?;
                b.store_indirect(slot, buffer, MockType::Ptr)?;
                if partial {
                    b.store_indirect(slot, zero, MockType::U8)?;
                }
                let reloaded = b.load_indirect(tmp(MockType::Ptr), slot, MockType::Ptr)?;
                b.store_indirect(reloaded, zero, MockType::U8)?;
                b.call_void(analyssa::ir::Callee::Direct(99), vec![buffer])?;
                b.ret(None)
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let facts = run(&ssa);
        assert!(facts.is_complete(), "{:?}", facts.completion());
        let calls = facts.calls();
        let (_, arguments) = calls.first().expect("the test fixture holds");
        if partial {
            assert!(arguments.is_empty());
        } else {
            assert_eq!(
                arguments.first().map(|bytes| bytes.bytes.as_slice()),
                Some([0, 2, 3, 4, 5, 6, 7, 8].as_slice())
            );
        }
    }
}

/// Stack alignment retains one symbolic base without assuming an entry SP value.
#[test]
fn aligned_stack_locals_retain_identity_and_conservative_aliasing() {
    for alias in [false, true] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        builder
            .function_mut()
            .variable_mut(stack)
            .expect("the test fixture holds")
            .set_role(VariableRole::EntryStackPointer);
        builder
            .in_block(0, |b| {
                let mask = b.const_value(tmp(MockType::I64), ConstValue::I64(-16))?;
                let aligned = b.and(tmp(MockType::U64), stack, mask)?;
                let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: aligned,
                    index: None,
                    stride: 1,
                    offset: -64,
                    result_type: MockType::Ptr,
                })?;
                let contents =
                    b.const_value(tmp(MockType::U64), ConstValue::U64(0x0807_0605_0403_0201))?;
                b.store_indirect(buffer, contents, MockType::U64)?;
                if alias {
                    let other = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                        dest,
                        base: stack,
                        index: None,
                        stride: 1,
                        offset: -64,
                        result_type: MockType::Ptr,
                    })?;
                    b.store_indirect(other, contents, MockType::U64)?;
                }
                b.call_void(analyssa::ir::Callee::Direct(99), vec![buffer])?;
                b.ret(None)
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let facts = run(&ssa);
        assert!(facts.is_complete(), "{:?}", facts.completion());
        let calls = facts.calls();
        let (_, arguments) = calls.first().expect("the test fixture holds");
        if alias {
            assert!(arguments.is_empty());
        } else {
            assert_eq!(
                arguments.first().map(|bytes| bytes.bytes.as_slice()),
                Some([1, 2, 3, 4, 5, 6, 7, 8].as_slice())
            );
        }
    }
}

/// A proven checked overflow ends its path before observing a later consumer.
#[test]
fn checked_overflow_stops_before_unreachable_observations() {
    for kind in 0..3 {
        for overflow in [false, true] {
            for unknown in [false, true] {
                let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
                let input = builder.function_mut().create_variable(
                    VariableOrigin::Argument(0),
                    0,
                    DefSite::entry(),
                    MockType::U8,
                );
                builder
                    .in_block(0, |b| {
                        let left = b.const_value(
                            tmp(MockType::U8),
                            ConstValue::U8(if kind == 1 { 0 } else { 255 }),
                        )?;
                        let right = if unknown {
                            input
                        } else {
                            b.const_value(
                                tmp(MockType::U8),
                                ConstValue::U8(if overflow && kind == 2 {
                                    2
                                } else {
                                    u8::from(overflow)
                                }),
                            )?
                        };
                        b.emit_def(tmp(MockType::U8), |dest| match kind {
                            0 => SsaOp::AddOvf {
                                dest,
                                left,
                                right,
                                unsigned: true,
                                flags: None,
                            },
                            1 => SsaOp::SubOvf {
                                dest,
                                left,
                                right,
                                unsigned: true,
                                flags: None,
                            },
                            _ => SsaOp::MulOvf {
                                dest,
                                left,
                                right,
                                unsigned: true,
                                flags: None,
                            },
                        })?;
                        b.call_void(analyssa::ir::Callee::Direct(99), vec![])?;
                        b.ret(None)
                    })
                    .expect("the test fixture holds");
                let ssa = builder.finish().expect("the test fixture holds");
                let facts = run(&ssa);
                assert!(facts.is_complete(), "{:?}", facts.completion());
                let trapped = overflow && !unknown;
                assert_eq!(facts.calls().len(), usize::from(!trapped));
                assert_eq!(facts.usage().traps, usize::from(trapped));
            }
        }
    }
}

/// **A branch reads its condition back through every copy and negation.**
/// The condition is `x == 5` passed through a chain of copies and negations,
/// short or long: the side the test sends `x == 5` to holds `x` as 5, so it
/// returns 5 as the other side does, and the run returns 5.
#[test]
fn a_branch_reads_its_condition_through_any_chain_of_copies() {
    for links in [3usize, 40] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let input = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U8,
        );
        let mut negations = 0usize;
        builder
            .in_block(0, |b| {
                let five = b.const_value(tmp(MockType::U8), ConstValue::U8(5))?;
                let mut condition = b.ceq(tmp(MockType::Bool), input, five)?;
                for link in 0..links {
                    condition = if link.is_multiple_of(3) {
                        negations += 1;
                        b.bool_not(tmp(MockType::Bool), condition)?
                    } else {
                        b.copy(tmp(MockType::Bool), condition)?
                    };
                }
                // The side `x == 5` takes returns `x`.
                if negations.is_multiple_of(2) {
                    b.branch(condition, 1, 2)
                } else {
                    b.branch(condition, 2, 1)
                }
            })
            .expect("the test fixture holds");
        builder
            .in_block(1, |b| b.ret(Some(input)))
            .expect("the test fixture holds");
        builder
            .in_block(2, |b| {
                let five = b.const_value(tmp(MockType::U8), ConstValue::U8(5))?;
                b.ret(Some(five))
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let facts = run(&ssa);
        assert!(facts.is_complete(), "{links}: {:?}", facts.completion());
        assert_eq!(
            facts.returned(),
            Some(&Value::Const(ConstValue::U8(5))),
            "{links} links"
        );
    }
}

/// A proven trap discards only its path; another admitted path can still reach its consumer.
#[test]
fn checked_overflow_keeps_other_branch_observations() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let input = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::U8,
    );
    builder
        .in_block(0, |b| b.branch(input, 1, 2))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let max = b.const_value(tmp(MockType::U8), ConstValue::U8(255))?;
            let one = b.const_value(tmp(MockType::U8), ConstValue::U8(1))?;
            b.emit_def(tmp(MockType::U8), |dest| SsaOp::AddOvf {
                dest,
                left: max,
                right: one,
                unsigned: true,
                flags: None,
            })?;
            b.call_void(analyssa::ir::Callee::Direct(91), vec![])?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| {
            b.call_void(analyssa::ir::Callee::Direct(92), vec![])?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete());
    assert_eq!(facts.calls().len(), 1);
    assert_eq!(facts.usage().traps, 1);
    assert_eq!(facts.calls().first().map(|(site, _)| *site), Some((2, 0)));
}

/// A pointer observation is a linear prefix even when the underlying machine wraps.
#[test]
fn call_observations_stop_before_image_address_wrap() {
    for width in [
        PointerSize::Bit8,
        PointerSize::Bit16,
        PointerSize::Bit32,
        PointerSize::Bit64,
    ] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |b| {
                let first = b.const_value(tmp(MockType::Ptr), ConstValue::Symbol(0))?;
                let last = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: first,
                    index: None,
                    stride: 1,
                    offset: -1,
                    result_type: MockType::Ptr,
                })?;
                let x = b.const_value(tmp(MockType::U8), ConstValue::U8(b'x'))?;
                let y = b.const_value(tmp(MockType::U8), ConstValue::U8(b'y'))?;
                b.store_indirect(last, x, MockType::U8)?;
                b.store_indirect(first, y, MockType::U8)?;
                b.call_void(analyssa::ir::Callee::Direct(99), vec![last])?;
                b.ret(None)
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let context = AnalysisContext::new(Machine {
            ptr_size: width,
            ..MACHINE
        });
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&FrameHost)
            .run();
        assert!(facts.is_complete(), "{:?}", facts.completion());
        let calls = facts.calls();
        let (_, arguments) = calls.first().expect("the test fixture holds");
        assert_eq!(
            arguments.first().map(|argument| argument.bytes.as_slice()),
            Some(b"x".as_slice())
        );
        assert_eq!(
            arguments
                .first()
                .map(|argument| argument.address.pointer_size()),
            Some(width)
        );
    }
}

/// **The bytes a run wrote are observed at every use of a pointer to them.**
/// A root builds `"hi"` in its frame, reads its first byte, stores the
/// pointer to it in another slot and returns it: the load, the store and the
/// return each show the bytes behind the pointer, as the run left them there.
/// A load of the image's own bytes shows nothing, since the image holds them
/// unchanged.
#[test]
fn bytes_a_run_wrote_are_observed_at_each_use_of_a_pointer_to_them() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let entry = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    if let Some(variable) = builder.function_mut().variable_mut(entry) {
        variable.set_role(VariableRole::EntryStackPointer);
    }
    builder
        .in_block(0, |b| {
            let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -16,
                result_type: MockType::Ptr,
            })?;
            for (offset, byte) in [(0, b'h'), (1, b'i'), (2, 0)] {
                let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: buffer,
                    index: None,
                    stride: 0,
                    offset,
                    result_type: MockType::Ptr,
                })?;
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(at, value, MockType::U8)?;
            }
            // Instruction 10: a load through the pointer.
            b.load_indirect(tmp(MockType::U8), buffer, MockType::U8)?;
            // Instruction 12: the pointer stored in another slot.
            let slot = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -24,
                result_type: MockType::Ptr,
            })?;
            b.store_indirect(slot, buffer, MockType::Ptr)?;
            // Instruction 14: a load of the image's own bytes.
            let image = b.const_value(tmp(MockType::Ptr), ConstValue::U64(ENCODED_AT))?;
            b.load_indirect(tmp(MockType::U8), image, MockType::U8)?;
            b.ret(Some(buffer))
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    let shown = |bytes: &ArgumentBytes| (bytes.argument, bytes.address, bytes.bytes.clone());
    let uses: Vec<_> = facts
        .uses()
        .into_iter()
        .map(|(site, bytes)| (site, bytes.into_iter().map(shown).collect::<Vec<_>>()))
        .collect();
    let hi = || b"hi\0".to_vec();
    assert_eq!(
        uses,
        [
            ((0, 10), vec![(0, stack(-16), hi())]),
            ((0, 12), vec![(1, stack(-16), hi())]),
        ]
    );
    assert_eq!(
        facts.returned_bytes().map(shown),
        Some((0, stack(-16), hi()))
    );
    let frame = ByteBound::Object {
        start: -32,
        bytes: 32,
        kind: ObjectKind::Frame,
    };
    for (_, bytes) in facts.uses() {
        assert!(bytes.iter().all(|bytes| bytes.bound == frame), "{bytes:?}");
    }
    assert_eq!(facts.returned_bytes().map(|bytes| bytes.bound), Some(frame));
}

/// **The frame a pointer lies in ends the run behind it.** A root writes
/// eight bytes from four below its entry stack pointer, the last four past
/// the 32-byte frame the host promises, and loads through a pointer to the
/// first: the load shows the frame's last four bytes, the whole of what is
/// left of the frame there, not the four written past it.
#[test]
fn the_frame_a_pointer_lies_in_ends_its_run() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let entry = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    if let Some(variable) = builder.function_mut().variable_mut(entry) {
        variable.set_role(VariableRole::EntryStackPointer);
    }
    builder
        .in_block(0, |b| {
            let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -4,
                result_type: MockType::Ptr,
            })?;
            for offset in 0..8 {
                let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: buffer,
                    index: None,
                    stride: 0,
                    offset,
                    result_type: MockType::Ptr,
                })?;
                let value = b.const_value(
                    tmp(MockType::U8),
                    ConstValue::U8(u8::try_from(offset).expect("the test fixture holds")),
                )?;
                b.store_indirect(at, value, MockType::U8)?;
            }
            b.load_indirect(tmp(MockType::U8), buffer, MockType::U8)?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    let uses = facts.uses();
    assert_eq!(uses.len(), 1, "one use: {uses:?}");
    let seen = uses
        .first()
        .map(|(_, seen)| seen)
        .expect("the test fixture holds");
    assert_eq!(seen.len(), 1, "one operand: {seen:?}");
    let bytes = seen.first().expect("the test fixture holds");
    assert_eq!(bytes.address, stack(-4));
    assert_eq!(bytes.bytes, [0, 1, 2, 3]);
    assert_eq!(
        bytes.bound,
        ByteBound::Object {
            start: -32,
            bytes: 32,
            kind: ObjectKind::Frame,
        }
    );
    assert!(bytes.complete(), "the rest of the frame is known");
}

/// **A block compare shows the bytes the run wrote on the side that holds
/// them.** A root builds `"hi"` in its frame and compares it with the
/// image's bytes, as an inlined `memcmp` against a constant does: the
/// compare shows `"hi"` behind its left operand, and nothing behind its
/// right, the image's own unchanged bytes.
#[test]
fn a_block_compare_shows_the_written_side() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let entry = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    if let Some(variable) = builder.function_mut().variable_mut(entry) {
        variable.set_role(VariableRole::EntryStackPointer);
    }
    let site = builder
        .in_block(0, |b| {
            let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -16,
                result_type: MockType::Ptr,
            })?;
            for (offset, byte) in [(0, b'h'), (1, b'i')] {
                let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: buffer,
                    index: None,
                    stride: 0,
                    offset,
                    result_type: MockType::Ptr,
                })?;
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(at, value, MockType::U8)?;
            }
            let image = b.const_value(tmp(MockType::Ptr), ConstValue::U64(ENCODED_AT))?;
            let count = b.const_value(tmp(MockType::U64), ConstValue::U64(2))?;
            let flags_in = b.const_value(tmp(MockType::U32), ConstValue::U32(0))?;
            let forward = b.const_value(tmp(MockType::Bool), ConstValue::False)?;
            let defs = [
                tmp(MockType::U64),
                tmp(MockType::Ptr),
                tmp(MockType::Ptr),
                tmp(MockType::U32),
            ];
            b.emit_many_defs(&defs, |ids| {
                let &[remaining, left_next, right_next, flags] = ids else {
                    return SsaOp::Nop;
                };
                SsaOp::CompareBlk(Box::new(CompareBlkData {
                    remaining,
                    left_next,
                    right_next,
                    flags,
                    left: buffer,
                    right: image,
                    count,
                    flags_in: Some(flags_in),
                    backward: Some(forward),
                    element_bytes: 1,
                    while_equal: true,
                    left_access: AccessQualifiers::FLAT,
                    right_access: AccessQualifiers::FLAT,
                }))
            })?;
            b.ret(None)?;
            Ok(11)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    let uses: Vec<_> = facts
        .uses()
        .into_iter()
        .map(|(at, bytes)| {
            (
                at,
                bytes
                    .iter()
                    .map(|bytes| (bytes.argument, bytes.address, bytes.bytes.clone()))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    assert_eq!(uses, [((0, site), vec![(0, stack(-16), b"hi".to_vec())])]);
}

/// **A use that walks a buffer keeps the buffer from where the walk began.**
/// A root builds `"hi"` in its frame and reads it a byte per iteration, as a
/// loop comparing it with input does: each visit reads one byte further
/// along the same bytes, and the use shows them from the first.
#[test]
fn a_use_walking_a_buffer_shows_it_from_where_the_walk_began() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let entry = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    if let Some(variable) = builder.function_mut().variable_mut(entry) {
        variable.set_role(VariableRole::EntryStackPointer);
    }
    let (buffer, zero, one, count) = builder
        .in_block(0, |b| {
            let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -16,
                result_type: MockType::Ptr,
            })?;
            for (offset, byte) in [(0, b'h'), (1, b'i'), (2, 0)] {
                let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: buffer,
                    index: None,
                    stride: 0,
                    offset,
                    result_type: MockType::Ptr,
                })?;
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(at, value, MockType::U8)?;
            }
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            let count = b.const_value(tmp(MockType::I64), ConstValue::I64(2))?;
            b.jump(1)?;
            Ok((buffer, zero, one, count))
        })
        .expect("the test fixture holds");
    let index = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    let next = builder
        .in_block(1, |b| {
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: buffer,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            let next = b.add(tmp(MockType::I64), index, one)?;
            b.branch_cmp(next, count, CmpKind::Lt, false, 1, 2)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 0, zero)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 1, next)
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| b.ret(None))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    let uses: Vec<_> = facts
        .uses()
        .into_iter()
        .map(|(at, bytes)| {
            (
                at,
                bytes
                    .iter()
                    .map(|bytes| (bytes.argument, bytes.address, bytes.bytes.clone()))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    assert_eq!(uses, [((1, 1), vec![(0, stack(-16), b"hi\0".to_vec())])]);
}

/// **A use walking a buffer to the end pointer it holds keeps the buffer
/// where its rounds meet.** A root builds text in its frame and reads it an
/// element at a time from one step before it, comparing each with a byte of
/// unknown input and stopping where the pointer one step on is the end it
/// holds, as compiled string compares do: each round forks on the input,
/// the rounds meet, and the pointer's offsets widen to a step short of the
/// end, where the loop's test closes them, so every visit reads within the
/// text and the use shows it from its start. At steps of one and four.
#[test]
fn a_use_walking_a_buffer_to_its_end_pointer_keeps_it_where_its_rounds_meet() {
    for (step, text) in [
        (1_i64, &b"SAMPLE\0"[..]),
        (4, &b"SAMPLE TEXT FOR A WORD WALK\0"[..]),
    ] {
        let last = i64::try_from(text.len()).expect("a short text") - 1;
        let end_at = last - last % step;
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let sp = builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = builder.function_mut().variable_mut(sp) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let input = builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        let ptr_add = |b: &mut SsaBlockBuilder<'_, MockTarget>, base: SsaVarId, offset: i64| {
            b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base,
                index: None,
                stride: 0,
                offset,
                result_type: MockType::Ptr,
            })
        };
        let (start, before, end) = builder
            .in_block(0, |b| {
                let buffer = ptr_add(b, sp, -32)?;
                for (offset, byte) in (0_i64..).zip(text) {
                    let at = ptr_add(b, buffer, offset)?;
                    let value = b.const_value(tmp(MockType::U8), ConstValue::U8(*byte))?;
                    b.store_indirect(at, value, MockType::U8)?;
                }
                let start = ptr_add(b, buffer, -step)?;
                let before = ptr_add(b, input, -1)?;
                let end = ptr_add(b, buffer, end_at)?;
                b.jump(1)?;
                Ok((start, before, end))
            })
            .expect("the test fixture holds");
        let (walked, read) = builder
            .in_block(1, |b| {
                Ok((
                    b.empty_phi(tmp(MockType::Ptr))?,
                    b.empty_phi(tmp(MockType::Ptr))?,
                ))
            })
            .expect("the test fixture holds");
        let (next, read_next) = builder
            .in_block(1, |b| {
                let next = ptr_add(b, walked, step)?;
                let read_next = ptr_add(b, read, 1)?;
                let byte = b.load_indirect(tmp(MockType::U8), next, MockType::U8)?;
                let wanted = b.load_indirect(tmp(MockType::U8), read_next, MockType::U8)?;
                b.branch_cmp(byte, wanted, CmpKind::Ne, true, 3, 2)?;
                Ok((next, read_next))
            })
            .expect("the test fixture holds");
        builder
            .in_block(2, |b| b.branch_cmp(next, end, CmpKind::Ne, true, 1, 3))
            .expect("the test fixture holds");
        for (phi, entered, carried) in [(walked, start, next), (read, before, read_next)] {
            builder
                .add_phi_operand(1, phi, 0, entered)
                .expect("the test fixture holds");
            builder
                .add_phi_operand(1, phi, 2, carried)
                .expect("the test fixture holds");
        }
        builder
            .in_block(3, |b| b.ret(None))
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let facts = run(&ssa);
        assert!(facts.is_complete(), "step {step}: {:?}", facts.completion());
        assert_eq!(
            shown_at(&facts, (1, 2)),
            [(0, stack(-32), text.to_vec())],
            "step {step}"
        );
    }
}

/// The bytes each pointer use at `site` shows, by operand, address and
/// bytes; empty where it shows none.
fn shown_at(
    facts: &StaticFacts<MockTarget>,
    site: (usize, usize),
) -> Vec<(usize, Address, Vec<u8>)> {
    facts
        .uses()
        .into_iter()
        .filter(|(at, _)| *at == site)
        .flat_map(|(_, bytes)| {
            bytes
                .into_iter()
                .map(|bytes| (bytes.argument, bytes.address, bytes.bytes.clone()))
        })
        .collect()
}

/// A function whose frame holds the bytes `text` at `sp-16`, as a block it
/// builds them in, and whose entry stack pointer is `entry`.
fn frame_text(text: &[u8]) -> (SsaFunctionBuilder<MockTarget>, SsaVarId, SsaVarId) {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let entry = builder.function_mut().create_variable(
        VariableOrigin::EntryLiveIn,
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    if let Some(variable) = builder.function_mut().variable_mut(entry) {
        variable.set_role(VariableRole::EntryStackPointer);
    }
    let buffer = builder
        .in_block(0, |b| {
            let buffer = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -16,
                result_type: MockType::Ptr,
            })?;
            for (offset, byte) in (0..).zip(text) {
                let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: buffer,
                    index: None,
                    stride: 0,
                    offset,
                    result_type: MockType::Ptr,
                })?;
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(*byte))?;
                b.store_indirect(at, value, MockType::U8)?;
            }
            Ok(buffer)
        })
        .expect("the test fixture holds");
    (builder, entry, buffer)
}

/// **A walk counted in a frame slot keeps the buffer from where it began.**
/// As an unoptimised loop matching its caller's input does, the counter
/// lives in the frame at `sp-24`: the loop loads it to test it against 2,
/// loads it again to index `"hi\0"` and the input, returns where their bytes
/// differ, and loads it a third time to store it back one higher. Where the
/// rounds meet, memory keeps the counter's numbers, 0 and up; the test
/// narrows the one load to 0 through 2 and, with it, what the slot holds, so
/// the index the next load reads lies within the buffer, and the use shows
/// its bytes from the first, as the walk counted in a register does.
///
/// A counter as wide as a pointer meets whole; a narrower one meets byte by
/// byte, its bytes known to no one, so the load that reads it back can only
/// name what it read, and the span memory keeps is what says what it is.
#[test]
fn a_walk_counted_in_a_frame_slot_shows_the_buffer_from_where_it_began() {
    for (counter, zero, one, last) in [
        (
            MockType::I64,
            ConstValue::I64(0),
            ConstValue::I64(1),
            ConstValue::I64(2),
        ),
        (
            MockType::U32,
            ConstValue::U32(0),
            ConstValue::U32(1),
            ConstValue::U32(2),
        ),
    ] {
        let facts = run(&slot_counted_walk(counter, zero, one, last));
        assert!(facts.is_complete(), "{counter:?}: {:?}", facts.completion());
        assert_eq!(
            shown_at(&facts, (2, 3)),
            [(0, stack(-16), b"hi\0".to_vec())],
            "{counter:?}"
        );
    }
}

/// The walk of `a_walk_counted_in_a_frame_slot_shows_the_buffer_from_where_it_began`,
/// its counter of type `counter` starting at `zero`, moving by `one` and
/// tested against `last`.
fn slot_counted_walk(
    counter: MockType,
    zero: ConstValue<MockTarget>,
    one: ConstValue<MockTarget>,
    last: ConstValue<MockTarget>,
) -> SsaFunction<MockTarget> {
    let (mut builder, entry, buffer) = frame_text(b"hi\0");
    let input = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    let (slot, one) = builder
        .in_block(0, |b| {
            let slot = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -24,
                result_type: MockType::Ptr,
            })?;
            let zero = b.const_value(tmp(counter), zero)?;
            b.store_indirect(slot, zero, counter)?;
            let one = b.const_value(tmp(counter), one)?;
            b.jump(1)?;
            Ok((slot, one))
        })
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let count = b.load_indirect(tmp(counter), slot, counter)?;
            let last = b.const_value(tmp(counter), last)?;
            b.branch_cmp(count, last, CmpKind::Le, true, 2, 4)
        })
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| {
            let count = b.load_indirect(tmp(counter), slot, counter)?;
            let index = b.conv(tmp(MockType::I64), count, MockType::I64, false, true)?;
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: buffer,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let built = b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            let index = b.load_indirect(tmp(counter), slot, counter)?;
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: input,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let given = b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            b.branch_cmp(built, given, CmpKind::Eq, true, 3, 4)
        })
        .expect("the test fixture holds");
    builder
        .in_block(3, |b| {
            let count = b.load_indirect(tmp(counter), slot, counter)?;
            let next = b.add(tmp(counter), count, one)?;
            b.store_indirect(slot, next, counter)?;
            b.jump(1)
        })
        .expect("the test fixture holds");
    builder
        .in_block(4, |b| b.ret(None))
        .expect("the test fixture holds");
    builder.finish().expect("the test fixture holds")
}

/// **A walk counted in a register shows the buffer from where it began.**
/// The walk of `a_walk_counted_in_a_frame_slot_shows_the_buffer_from_where_it_began`
/// with its counter held in a value rather than a slot, as once the slot is
/// promoted: a phi of the start and the next count, widened to 64 bits where
/// it indexes. Where the rounds meet the counter keeps the span the test
/// bounds, so every byte the loop reads lies in the buffer. The test may read
/// the counter as it is, or through a conversion that keeps its order: as
/// another type of its width (a promoted RISC-V O0 loop tests its `uint32_t`
/// read as `int`, unsigned), widened with zeros under an unsigned test, or
/// with its sign under a signed one. Its bound is the counter's too.
#[test]
fn a_walk_counted_in_a_register_shows_the_buffer_from_where_it_began() {
    for (counter, tested, unsigned) in [
        (MockType::I64, None, true),
        (MockType::U32, None, true),
        (MockType::U32, Some((MockType::I32, false)), true),
        (MockType::U32, Some((MockType::I64, true)), true),
        (MockType::I32, Some((MockType::I64, false)), false),
    ] {
        let facts = run(&register_counted_walk(counter, tested, unsigned));
        assert!(
            facts.is_complete(),
            "{counter:?} {tested:?}: {:?}",
            facts.completion()
        );
        assert_eq!(
            shown_at(&facts, (2, 2)),
            [(0, stack(-16), b"hi\0".to_vec())],
            "{counter:?} {tested:?}"
        );
    }
}

/// The constant `value` of the integer type `ty`.
fn integer(ty: MockType, value: i64) -> ConstValue<MockTarget> {
    match ty {
        MockType::I32 => ConstValue::I32(i32::try_from(value).unwrap_or_default()),
        MockType::U32 => ConstValue::U32(u32::try_from(value).unwrap_or_default()),
        _ => ConstValue::I64(value),
    }
}

/// The walk of `a_walk_counted_in_a_register_shows_the_buffer_from_where_it_began`,
/// its counter of type `counter` starting at 0 and moving by 1 while it is
/// at most 2, read by the test as `tested` says (converted to a type, its
/// source read as unsigned or signed) and compared `unsigned` or signed.
fn register_counted_walk(
    counter: MockType,
    tested: Option<(MockType, bool)>,
    unsigned: bool,
) -> SsaFunction<MockTarget> {
    let (mut builder, _, buffer) = frame_text(b"hi\0");
    let input = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    let (zero, one) = builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(counter), integer(counter, 0))?;
            let one = b.const_value(tmp(counter), integer(counter, 1))?;
            b.jump(1)?;
            Ok((zero, one))
        })
        .expect("the test fixture holds");
    let count = builder
        .in_block(1, |b| b.empty_phi(tmp(counter)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let (read, ty) = match tested {
                Some((ty, source_unsigned)) => {
                    (b.conv(tmp(ty), count, ty, false, source_unsigned)?, ty)
                }
                None => (count, counter),
            };
            let last = b.const_value(tmp(ty), integer(ty, 2))?;
            b.branch_cmp(read, last, CmpKind::Le, unsigned, 2, 4)
        })
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| {
            let index = b.conv(tmp(MockType::I64), count, MockType::I64, false, true)?;
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: buffer,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let built = b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: input,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let given = b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            b.branch_cmp(built, given, CmpKind::Eq, true, 3, 4)
        })
        .expect("the test fixture holds");
    let next = builder
        .in_block(3, |b| {
            let next = b.add(tmp(counter), count, one)?;
            b.jump(1)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, count, 0, zero)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, count, 3, next)
        .expect("the test fixture holds");
    builder
        .in_block(4, |b| b.ret(None))
        .expect("the test fixture holds");
    builder.finish().expect("the test fixture holds")
}

/// **A walk tested past its index keeps the buffer from where it began.**
/// As an optimised loop matching its caller's input does, the index lives
/// in a register, steps to the next one, and the loop goes round while that
/// next index is not 7, returning where the buffer and the input differ.
/// Where the rounds meet, the index widens only as far as the test's
/// bound, so every byte the loop reads lies in the buffer, and the use shows
/// `"SAMPLE\0"` from its first byte.
#[test]
fn a_walk_tested_past_its_index_shows_the_buffer_from_where_it_began() {
    let (mut builder, _, buffer) = frame_text(b"SAMPLE\0");
    let input = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    let (zero, one) = builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            b.jump(1)?;
            Ok((zero, one))
        })
        .expect("the test fixture holds");
    let index = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: buffer,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let built = b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: input,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let given = b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            b.branch_cmp(built, given, CmpKind::Eq, true, 2, 3)
        })
        .expect("the test fixture holds");
    let next = builder
        .in_block(2, |b| {
            let next = b.add(tmp(MockType::I64), index, one)?;
            let end = b.const_value(tmp(MockType::I64), ConstValue::I64(7))?;
            b.branch_cmp(next, end, CmpKind::Ne, false, 1, 3)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 0, zero)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(1, index, 2, next)
        .expect("the test fixture holds");
    builder
        .in_block(3, |b| b.ret(None))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(
        shown_at(&facts, (1, 1)),
        [(0, stack(-16), b"SAMPLE\0".to_vec())]
    );
}

/// **A store through a walking pointer reaches only where it walks.** A
/// loop copies its caller's input into the frame buffer at `sp-16`, moving
/// on by one or by two as an input byte says, while the index stays below
/// 7; `"keep"` lies at `sp-40`, below the buffer. Where the rounds meet,
/// the pointer the loop stores through is one nothing places, but the
/// offsets it may lie at are kept: `sp-16` through `sp-10`. The store
/// reaches those bytes and no others, so after the loop the frame still
/// holds `"keep"`, and a load of it shows the bytes.
#[test]
fn a_store_through_a_walking_pointer_reaches_only_where_it_walks() {
    let (mut builder, entry, buffer) = frame_text(b"SAMPLE\0");
    let input = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    let (zero, one, two, kept) = builder
        .in_block(0, |b| {
            let kept = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: entry,
                index: None,
                stride: 0,
                offset: -40,
                result_type: MockType::Ptr,
            })?;
            let word = b.const_value(
                tmp(MockType::U32),
                ConstValue::U32(u32::from_le_bytes(*b"keep")),
            )?;
            b.store_indirect(kept, word, MockType::U32)?;
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            let two = b.const_value(tmp(MockType::I64), ConstValue::I64(2))?;
            b.jump(1)?;
            Ok((zero, one, two, kept))
        })
        .expect("the test fixture holds");
    let index = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let from = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: input,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            let given = b.load_indirect(tmp(MockType::U8), from, MockType::U8)?;
            let to = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: buffer,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            b.store_indirect(to, given, MockType::U8)?;
            let nothing = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
            b.branch_cmp(given, nothing, CmpKind::Eq, true, 2, 3)
        })
        .expect("the test fixture holds");
    let mut steps = Vec::new();
    for (block, by) in [(2, one), (3, two)] {
        let next = builder
            .in_block(block, |b| {
                let next = b.add(tmp(MockType::I64), index, by)?;
                let end = b.const_value(tmp(MockType::I64), ConstValue::I64(7))?;
                b.branch_cmp(next, end, CmpKind::Lt, false, 1, 4)?;
                Ok(next)
            })
            .expect("the test fixture holds");
        steps.push((block, next));
    }
    builder
        .add_phi_operand(1, index, 0, zero)
        .expect("the test fixture holds");
    for (block, next) in steps {
        builder
            .add_phi_operand(1, index, block, next)
            .expect("the test fixture holds");
    }
    builder
        .in_block(4, |b| {
            b.load_indirect(tmp(MockType::U32), kept, MockType::U32)?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(
        shown_at(&facts, (4, 0)),
        [(0, stack(-40), b"keep".to_vec())]
    );
}

/// **A walk no span bounds confirms no bytes.** As an interpreter stepping
/// through its caller's code does, the loop indexes `"abcdefgh"` by a
/// counter each round moves on by one or by two, as an input byte says,
/// wrapped to the buffer by a mask, until the caller's bound. Every visit a
/// path makes with the counter known reads within the buffer; where the
/// rounds meet, the counter is a number no span follows through the mask. A
/// visit that may read anywhere confirms nothing of the bytes the others
/// saw, so the use shows none, rather than the bytes the known visits saw
/// as if every visit read them.
#[test]
fn a_walk_no_span_bounds_confirms_no_bytes() {
    let (mut builder, _, buffer) = frame_text(b"abcdefgh");
    let bound = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I64,
    );
    let input = builder.function_mut().create_variable(
        VariableOrigin::Argument(1),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    let (zero, one, two, mask) = builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            let two = b.const_value(tmp(MockType::I64), ConstValue::I64(2))?;
            let mask = b.const_value(tmp(MockType::I64), ConstValue::I64(7))?;
            b.jump(1)?;
            Ok((zero, one, two, mask))
        })
        .expect("the test fixture holds");
    let index = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let at = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: buffer,
                index: Some(index),
                stride: 1,
                offset: 0,
                result_type: MockType::Ptr,
            })?;
            b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            let step = b.load_indirect(tmp(MockType::U8), input, MockType::U8)?;
            let nothing = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
            b.branch_cmp(step, nothing, CmpKind::Eq, true, 2, 3)
        })
        .expect("the test fixture holds");
    let mut steps = Vec::new();
    for (block, by) in [(2, one), (3, two)] {
        let next = builder
            .in_block(block, |b| {
                let moved = b.add(tmp(MockType::I64), index, by)?;
                let next = b.and(tmp(MockType::I64), moved, mask)?;
                b.branch_cmp(moved, bound, CmpKind::Lt, false, 1, 4)?;
                Ok(next)
            })
            .expect("the test fixture holds");
        steps.push((block, next));
    }
    builder
        .add_phi_operand(1, index, 0, zero)
        .expect("the test fixture holds");
    for (block, next) in steps {
        builder
            .add_phi_operand(1, index, block, next)
            .expect("the test fixture holds");
    }
    builder
        .in_block(4, |b| b.ret(None))
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let facts = run(&ssa);
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(shown_at(&facts, (1, 1)), []);
}

/// What a function does with the bytes it loads from its own frame, below
/// its entry stack pointer, after storing four bytes at `sp-16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// Branches on the never-written `u32` at `sp-8`.
    Branch,
    /// Branches on that `u32` masked with zero.
    MaskedZero,
    /// Branches on that `u32` masked with `0xff`.
    MaskedByte,
    /// Copies the eight bytes at `sp-16`, four stored and four of padding,
    /// to `sp-32`, and returns nothing.
    Copy,
    /// Copies them, then returns the copied padding.
    CopyReturned,
    /// Loads through the never-written `u64` at `sp-8`.
    Address,
    /// Hands the never-written `u32` to a function it cannot follow.
    Argument,
    /// Stores the stored field's `u32` back and returns it.
    Written,
    /// Hands the never-written bytes at `sp-8` to `strlen`, which reads them.
    ModelRead,
    /// Hands them to `memcpy`, which copies them to `sp-32`.
    ModelCopy,
}

/// The method `strlen` is called through.
const LENGTH: u32 = 50;

/// The method `memcpy` is called through.
const COPY: u32 = 51;

/// Models `strlen` and `memcpy`.
struct StringHost;

impl CallResolver<MockTarget> for StringHost {
    fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
        match *method {
            LENGTH => Some(&LibraryModel::Length {
                unit: StringUnit::Byte,
                bound: None,
            }),
            COPY => Some(&LibraryModel::Copy),
            _ => None,
        }
    }
}

impl ProcessEnvironment<MockTarget> for StringHost {}

impl CodeRelifter<MockTarget> for StringHost {}

/// The uses of never-written bits a run of `tail` records.
fn unwritten_uses(tail: Tail) -> Vec<UnwrittenUseKind> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    let stack = {
        let ssa = builder.function_mut();
        let stack = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        stack
    };
    let at = |b: &mut SsaBlockBuilder<'_, MockTarget>, offset| {
        b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
            dest,
            base: stack,
            index: None,
            stride: 1,
            offset,
            result_type: MockType::Ptr,
        })
    };
    builder
        .in_block(0, |b| {
            let field = at(b, -16)?;
            let stored = b.const_value(tmp(MockType::U32), ConstValue::U32(7))?;
            b.store_indirect(field, stored, MockType::U32)?;
            let local = at(b, -8)?;
            match tail {
                Tail::Branch | Tail::MaskedZero | Tail::MaskedByte => {
                    let loaded = b.load_indirect(tmp(MockType::U32), local, MockType::U32)?;
                    let decided = match tail {
                        Tail::Branch => loaded,
                        _ => {
                            let mask = b.const_value(
                                tmp(MockType::U32),
                                ConstValue::U32(if tail == Tail::MaskedZero { 0 } else { 0xff }),
                            )?;
                            b.emit_def(tmp(MockType::U32), |dest| SsaOp::And {
                                dest,
                                left: loaded,
                                right: mask,
                                flags: None,
                            })?
                        }
                    };
                    b.branch(decided, 1, 1)
                }
                Tail::Copy | Tail::CopyReturned => {
                    let record = b.load_indirect(tmp(MockType::U64), field, MockType::U64)?;
                    let copy = at(b, -32)?;
                    b.store_indirect(copy, record, MockType::U64)?;
                    if tail == Tail::Copy {
                        return b.ret(None);
                    }
                    let padding = at(b, -28)?;
                    let copied = b.load_indirect(tmp(MockType::U32), padding, MockType::U32)?;
                    b.ret(Some(copied))
                }
                Tail::Address => {
                    let pointer = b.load_indirect(tmp(MockType::Ptr), local, MockType::Ptr)?;
                    let through = b.load_indirect(tmp(MockType::U8), pointer, MockType::U8)?;
                    b.ret(Some(through))
                }
                Tail::Argument => {
                    let loaded = b.load_indirect(tmp(MockType::U32), local, MockType::U32)?;
                    b.call_void(Callee::Direct(99), vec![loaded])?;
                    b.ret(None)
                }
                Tail::ModelRead => {
                    b.call(tmp(MockType::U64), Callee::Direct(LENGTH), vec![local])?;
                    b.ret(None)
                }
                Tail::ModelCopy => {
                    let copy = at(b, -32)?;
                    let bytes = b.const_value(tmp(MockType::U64), ConstValue::U64(8))?;
                    b.call(
                        tmp(MockType::Ptr),
                        Callee::Direct(COPY),
                        vec![copy, local, bytes],
                    )?;
                    b.ret(None)
                }
                Tail::Written => {
                    let loaded = b.load_indirect(tmp(MockType::U32), field, MockType::U32)?;
                    b.ret(Some(loaded))
                }
            }
        })
        .expect("the test fixture holds");
    if matches!(tail, Tail::Branch | Tail::MaskedZero | Tail::MaskedByte) {
        builder
            .in_block(1, |b| b.ret(None))
            .expect("the test fixture holds");
    }
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(Machine {
        byte_order: Some(Endianness::Little),
        ..MACHINE
    });
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&StringHost)
        .run();
    facts
        .findings()
        .iter()
        .filter_map(|found| match found.kind {
            FindingKind::Unwritten(kind) => Some(kind),
            _ => None,
        })
        .collect()
}

/// **A use of bits never written is recorded; copying them is not a use.**
/// A branch on a local read before its store records one, and so does an
/// address formed from one, a call handed one and the root returning
/// copied padding; masking the local with zero writes every bit and records
/// nothing, masking it with `0xff` keeps its low byte never written; copying
/// a record with its padding, or returning a stored field, records nothing.
/// A model reading never-written bytes through a pointer it was handed
/// uses them; one copying them does not.
#[test]
fn a_use_of_bits_never_written_is_recorded_and_a_copy_is_not() {
    for (tail, expected) in [
        (Tail::Branch, vec![UnwrittenUseKind::Branch]),
        (Tail::MaskedZero, vec![]),
        (Tail::MaskedByte, vec![UnwrittenUseKind::Branch]),
        (Tail::Copy, vec![]),
        (Tail::CopyReturned, vec![UnwrittenUseKind::Return]),
        (Tail::Address, vec![UnwrittenUseKind::Address]),
        (Tail::Argument, vec![UnwrittenUseKind::Argument]),
        (Tail::Written, vec![]),
        (Tail::ModelRead, vec![UnwrittenUseKind::Argument]),
        (Tail::ModelCopy, vec![]),
    ] {
        assert_eq!(unwritten_uses(tail), expected, "{tail:?}");
    }
}

/// Refuses every write whose destination the execution cannot resolve.
#[derive(Debug)]
struct ResolvedWritesOnly;

impl MemoryWriteGuard for ResolvedWritesOnly {
    fn check_unresolved_write(
        &self,
        _: &mut WritePath<'_>,
        _reach: WriteReach,
        _len: Option<usize>,
    ) -> Result<(), MemoryRefusal> {
        Err(MemoryRefusal::UnresolvedWrite)
    }

    fn check_write(
        &self,
        _sources: &mut InstructionSources,
        _address: Address,
        _len: usize,
    ) -> Result<(), MemoryRefusal> {
        Ok(())
    }
}

/// Attests a 64-byte frame below the entry stack pointer and admits only
/// resolved writes.
struct IndexedStoreHost;

impl CallResolver<MockTarget> for IndexedStoreHost {}

impl ProcessEnvironment<MockTarget> for IndexedStoreHost {
    fn stack_extent(
        &self,
        _body: &SsaFunction<MockTarget>,
        _method: Option<&u32>,
    ) -> Option<Range<i64>> {
        Some(-64..0)
    }
}

impl CodeRelifter<MockTarget> for IndexedStoreHost {
    fn write_guard(&self) -> Option<&dyn MemoryWriteGuard> {
        Some(&ResolvedWritesOnly)
    }
}

/// **A store at a bounded offset inside one object writes some element of
/// it.** The frame holds known bytes at `sp-40` and `sp-12`; a byte is
/// stored at `sp-16` plus the parameter masked with `mask`, or the parameter
/// itself where there is none. Masked with 7 the store can reach only
/// `sp-16..sp-8`, inside the frame: the root runs on, the byte at `sp-12`
/// becomes unknown and the one at `sp-40` stays. Masked with `0xff` it can
/// reach past the frame, and unmasked anywhere: both stores are still
/// refused as unresolved.
#[test]
fn a_bounded_indexed_store_writes_some_element_of_its_object() {
    for mask in [Some(7u64), Some(0xff), None] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let (stack, index) = {
            let ssa = builder.function_mut();
            let stack = ssa.create_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            if let Some(variable) = ssa.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let index = ssa.create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::U64,
            );
            (stack, index)
        };
        let at = |b: &mut SsaBlockBuilder<'_, MockTarget>, index, offset| {
            b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: stack,
                index,
                stride: 1,
                offset,
                result_type: MockType::Ptr,
            })
        };
        let (kept, forgotten) = builder
            .in_block(0, |b| {
                let far = at(b, None, -40)?;
                let near = at(b, None, -12)?;
                let first = b.const_value(tmp(MockType::U8), ConstValue::U8(0x11))?;
                let second = b.const_value(tmp(MockType::U8), ConstValue::U8(0x22))?;
                b.store_indirect(far, first, MockType::U8)?;
                b.store_indirect(near, second, MockType::U8)?;
                let offset = match mask {
                    Some(mask) => {
                        let mask = b.const_value(tmp(MockType::U64), ConstValue::U64(mask))?;
                        b.emit_def(tmp(MockType::U64), |dest| SsaOp::And {
                            dest,
                            left: index,
                            right: mask,
                            flags: None,
                        })?
                    }
                    None => index,
                };
                let element = at(b, Some(offset), -16)?;
                let byte = b.const_value(tmp(MockType::U8), ConstValue::U8(0x41))?;
                b.store_indirect(element, byte, MockType::U8)?;
                let kept = b.load_indirect(tmp(MockType::U8), far, MockType::U8)?;
                let forgotten = b.load_indirect(tmp(MockType::U8), near, MockType::U8)?;
                b.ret(Some(kept))?;
                Ok((kept, forgotten))
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&IndexedStoreHost)
            .run();
        if mask == Some(7) {
            assert!(facts.is_complete(), "{mask:?}: {:?}", facts.completion());
            assert_eq!(facts.constant(kept), Some(&ConstValue::U8(0x11)));
            assert_eq!(facts.constant(forgotten), None);
        } else {
            assert!(
                matches!(
                    facts.completion(),
                    Completion::Memory {
                        reason: MemoryRefusal::UnresolvedWrite,
                        ..
                    }
                ),
                "{mask:?}: {:?}",
                facts.completion()
            );
        }
    }
}

/// Admits only resolved writes, and attests no frame: a write under the
/// stack at an offset nobody knows is one nothing places.
struct ResolvedOnlyHost;

impl CallResolver<MockTarget> for ResolvedOnlyHost {}

impl ProcessEnvironment<MockTarget> for ResolvedOnlyHost {}

impl CodeRelifter<MockTarget> for ResolvedOnlyHost {
    fn write_guard(&self) -> Option<&dyn MemoryWriteGuard> {
        Some(&ResolvedWritesOnly)
    }
}

/// **Alternatives that meet before a loop are joined at the same round of
/// it.** A root stores `"ab"` in its frame, takes an undecided branch whose
/// sides store different bytes and meet, then walks a pointer along the
/// string to its terminator and stores through it. The first side runs the
/// loop ahead: joined with where it stands then, the other side's pointer
/// would be any offset in the stack, and the store one nothing places,
/// which the guard refuses. Joined only at the round both stand at, each
/// side walks the bytes exactly, and the root runs to its end with the
/// store placed.
#[test]
fn alternatives_meeting_before_a_loop_walk_it_round_for_round() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let (stack, input) = {
        let ssa = builder.function_mut();
        let stack = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let input = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U64,
        );
        (stack, input)
    };
    let at = |b: &mut SsaBlockBuilder<'_, MockTarget>, base, offset| {
        b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
            dest,
            base,
            index: None,
            stride: 0,
            offset,
            result_type: MockType::Ptr,
        })
    };
    let (text, side) = builder
        .in_block(0, |b| {
            let text = at(b, stack, -32)?;
            for (offset, byte) in [(0, b'a'), (1, b'b'), (2, 0)] {
                let cell = at(b, text, offset)?;
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(cell, value, MockType::U8)?;
            }
            let side = at(b, stack, -40)?;
            let zero = b.const_value(tmp(MockType::U64), ConstValue::U64(0))?;
            b.branch_cmp(input, zero, CmpKind::Eq, true, 1, 2)?;
            Ok((text, side))
        })
        .expect("the test fixture holds");
    for (block, byte) in [(1, 1u8), (2, 2)] {
        builder
            .in_block(block, |b| {
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(side, value, MockType::U8)?;
                b.jump(3)
            })
            .expect("the test fixture holds");
    }
    builder
        .in_block(3, |b| b.jump(4))
        .expect("the test fixture holds");
    let walked = builder
        .in_block(4, |b| b.empty_phi(tmp(MockType::Ptr)))
        .expect("the test fixture holds");
    let next = builder
        .in_block(4, |b| {
            let byte = b.load_indirect(tmp(MockType::U8), walked, MockType::U8)?;
            let next = at(b, walked, 1)?;
            let nul = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
            b.branch_cmp(byte, nul, CmpKind::Ne, true, 5, 6)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .in_block(5, |b| b.jump(4))
        .expect("the test fixture holds");
    builder
        .add_phi_operand(4, walked, 3, text)
        .expect("the test fixture holds");
    builder
        .add_phi_operand(4, walked, 5, next)
        .expect("the test fixture holds");
    builder
        .in_block(6, |b| {
            let mark = b.const_value(tmp(MockType::U8), ConstValue::U8(7))?;
            b.store_indirect(walked, mark, MockType::U8)?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(Machine {
        byte_order: Some(Endianness::Little),
        ..MACHINE
    });
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&ResolvedOnlyHost)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
}

/// **A pointer to a stack slot the code wrote is never null.** A root
/// writes a word to its frame and holds a pointer to it, as a caller hands
/// a callee the address of a struct it filled. Whether the pointer is null
/// is known however the code asks: compared with zero, tested against
/// itself (`test p, p`, its result compared with zero), ordered unsigned
/// against zero either way, and branched on by the zero flag of that test.
/// The selects on the answers pick their first arms, and the branch takes
/// one way, so the root returns one number on one path. Unwritten, the
/// slot is no byte of storage the run knows is mapped, and every question
/// stays undecided.
#[test]
fn a_pointer_to_a_written_stack_slot_is_never_null() {
    for written in [true, false] {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = builder.function_mut().variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let chosen = builder
            .in_block(0, |b| {
                let slot = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 0,
                    offset: -32,
                    result_type: MockType::Ptr,
                })?;
                if written {
                    let word = b.const_value(tmp(MockType::U64), ConstValue::U64(7))?;
                    b.store_indirect(slot, word, MockType::U64)?;
                }
                let null = b.const_value(tmp(MockType::Ptr), ConstValue::U64(0))?;
                let is_null = b.ceq(tmp(MockType::Bool), slot, null)?;
                let held = b.bool_not(tmp(MockType::Bool), is_null)?;
                let (tested, flags) =
                    b.emit_two_defs(tmp(MockType::Ptr), tmp(MockType::I64), |dest, flags| {
                        SsaOp::And {
                            dest,
                            left: slot,
                            right: slot,
                            flags: Some(flags),
                        }
                    })?;
                let tested_null = b.ceq(tmp(MockType::Bool), tested, null)?;
                let tested_held = b.bool_not(tmp(MockType::Bool), tested_null)?;
                let above = b.emit_def(tmp(MockType::Bool), |dest| SsaOp::Clt {
                    dest,
                    left: null,
                    right: slot,
                    unsigned: true,
                    signaling: false,
                })?;
                let over = b.emit_def(tmp(MockType::Bool), |dest| SsaOp::Cgt {
                    dest,
                    left: slot,
                    right: null,
                    unsigned: true,
                    signaling: false,
                })?;
                let three = b.const_value(tmp(MockType::I64), ConstValue::I64(3))?;
                let five = b.const_value(tmp(MockType::I64), ConstValue::I64(5))?;
                let mut chosen = three;
                for condition in [over, above, tested_held, held] {
                    chosen = b.select(tmp(MockType::I64), condition, chosen, five)?;
                }
                b.branch_flags(flags, FlagCondition::NotZero, 1, 2)?;
                Ok(chosen)
            })
            .expect("the test fixture holds");
        builder
            .in_block(1, |b| b.ret(Some(chosen)))
            .expect("the test fixture holds");
        builder
            .in_block(2, |b| {
                let other = b.const_value(tmp(MockType::I64), ConstValue::I64(9))?;
                b.ret(Some(other))
            })
            .expect("the test fixture holds");
        let ssa = builder.finish().expect("the test fixture holds");
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&FrameHost)
            .run();
        assert!(facts.is_complete(), "{:?}", facts.completion());
        let returned = facts.returned().and_then(Value::constant);
        if written {
            assert_eq!(returned, Some(&ConstValue::I64(3)));
            assert_eq!(facts.usage().paths, 0, "the branch forks no path");
        } else {
            assert_eq!(returned, None);
            assert_eq!(facts.usage().paths, 1, "the branch forks");
        }
    }
}

/// **A branch a loop's body takes undecided leaves its rounds exact.** A
/// root walks a pointer along `"abc"` in its frame to the terminator, and on
/// each round branches on a byte read through the input, storing a
/// different byte on each side before the sides meet. The branch cannot
/// leave the loop, which its terminator test, decided on every round, does:
/// the rounds stay those the bytes say, the pointer exact, and the store
/// through it after the loop is placed. Were the branch taken to decide
/// another round, each round would be joined with the last, the pointer
/// would be any offset in the stack, and the guard would refuse the store.
#[test]
fn a_branch_inside_a_loop_keeps_its_rounds_exact() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let (stack, input) = {
        let ssa = builder.function_mut();
        let stack = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let input = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        (stack, input)
    };
    let at = |b: &mut SsaBlockBuilder<'_, MockTarget>, base, offset| {
        b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
            dest,
            base,
            index: None,
            stride: 0,
            offset,
            result_type: MockType::Ptr,
        })
    };
    let (text, side) = builder
        .in_block(0, |b| {
            let text = at(b, stack, -32)?;
            for (offset, byte) in [(0, b'a'), (1, b'b'), (2, b'c'), (3, 0)] {
                let cell = at(b, text, offset)?;
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(cell, value, MockType::U8)?;
            }
            let side = at(b, stack, -40)?;
            b.jump(1)?;
            Ok((text, side))
        })
        .expect("the test fixture holds");
    let walked = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::Ptr)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let byte = b.load_indirect(tmp(MockType::U8), walked, MockType::U8)?;
            let nul = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
            b.branch_cmp(byte, nul, CmpKind::Ne, true, 2, 6)
        })
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| {
            let read = b.load_indirect(tmp(MockType::U8), input, MockType::U8)?;
            let zero = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
            b.branch_cmp(read, zero, CmpKind::Eq, true, 3, 4)
        })
        .expect("the test fixture holds");
    for (block, byte) in [(3, 1u8), (4, 2)] {
        builder
            .in_block(block, |b| {
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(side, value, MockType::U8)?;
                b.jump(5)
            })
            .expect("the test fixture holds");
    }
    let next = builder
        .in_block(5, |b| {
            let next = at(b, walked, 1)?;
            b.jump(1)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    for (predecessor, value) in [(0, text), (5, next)] {
        builder
            .add_phi_operand(1, walked, predecessor, value)
            .expect("the test fixture holds");
    }
    builder
        .in_block(6, |b| {
            let mark = b.const_value(tmp(MockType::U8), ConstValue::U8(7))?;
            b.store_indirect(walked, mark, MockType::U8)?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(Machine {
        byte_order: Some(Endianness::Little),
        ..MACHINE
    });
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&ResolvedOnlyHost)
        .run();
    eprintln!(
        "DBG paths {} steps {} snaps {}",
        facts.usage().paths,
        facts.usage().steps,
        facts.usage().state_snapshots
    );
    assert!(facts.is_complete(), "{:?}", facts.completion());
}

/// **A loop entered again meets what its last visit left, and joins
/// afresh.** An outer loop runs six rounds; on each it enters an inner loop
/// of eight rounds, whose body branches on a byte read through the input,
/// which it reads anew each round, and stores a different byte on each side
/// before the sides meet. On the outer loop's second round
/// the inner loop's records hold what its first visit left, rounds on: the
/// first path there takes their place, so the sides of each later branch
/// still meet and are joined round by round, and the run ends within its
/// path budget rather than doubling its paths with every round of each later
/// visit.
#[test]
fn a_loop_entered_again_joins_its_paths_afresh() {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let (stack, input) = {
        let ssa = builder.function_mut();
        let stack = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let input = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        (stack, input)
    };
    let (zero, one, side) = builder
        .in_block(0, |b| {
            let zero = b.const_value(tmp(MockType::I64), ConstValue::I64(0))?;
            let one = b.const_value(tmp(MockType::I64), ConstValue::I64(1))?;
            let side = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                dest,
                base: stack,
                index: None,
                stride: 0,
                offset: -8,
                result_type: MockType::Ptr,
            })?;
            b.jump(1)?;
            Ok((zero, one, side))
        })
        .expect("the test fixture holds");
    let outer = builder
        .in_block(1, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    builder
        .in_block(1, |b| {
            let rounds = b.const_value(tmp(MockType::I64), ConstValue::I64(6))?;
            b.branch_cmp(outer, rounds, CmpKind::Lt, false, 2, 7)
        })
        .expect("the test fixture holds");
    builder
        .in_block(2, |b| b.jump(3))
        .expect("the test fixture holds");
    let inner = builder
        .in_block(3, |b| b.empty_phi(tmp(MockType::I64)))
        .expect("the test fixture holds");
    builder
        .in_block(3, |b| {
            let rounds = b.const_value(tmp(MockType::I64), ConstValue::I64(8))?;
            b.branch_cmp(inner, rounds, CmpKind::Lt, false, 4, 6)
        })
        .expect("the test fixture holds");
    builder
        .in_block(4, |b| {
            let read = b.load_indirect(tmp(MockType::U8), input, MockType::U8)?;
            let zero = b.const_value(tmp(MockType::U8), ConstValue::U8(0))?;
            b.branch_cmp(read, zero, CmpKind::Eq, true, 8, 9)
        })
        .expect("the test fixture holds");
    for (block, byte) in [(8, 1u8), (9, 2)] {
        builder
            .in_block(block, |b| {
                let value = b.const_value(tmp(MockType::U8), ConstValue::U8(byte))?;
                b.store_indirect(side, value, MockType::U8)?;
                b.jump(5)
            })
            .expect("the test fixture holds");
    }
    let inner_next = builder
        .in_block(5, |b| {
            let next = b.add(tmp(MockType::I64), inner, one)?;
            b.jump(3)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    let outer_next = builder
        .in_block(6, |b| {
            let next = b.add(tmp(MockType::I64), outer, one)?;
            b.jump(1)?;
            Ok(next)
        })
        .expect("the test fixture holds");
    builder
        .in_block(7, |b| b.ret(None))
        .expect("the test fixture holds");
    for (block, phi, predecessor, value) in [
        (1, outer, 0, zero),
        (1, outer, 6, outer_next),
        (3, inner, 2, zero),
        (3, inner, 5, inner_next),
    ] {
        builder
            .add_phi_operand(block, phi, predecessor, value)
            .expect("the test fixture holds");
    }
    let ssa = builder.finish().expect("the test fixture holds");
    let context = AnalysisContext::new(Machine {
        byte_order: Some(Endianness::Little),
        ..MACHINE
    });
    let facts = StaticExecution::new(&ssa, &context)
        .with_host(&ResolvedOnlyHost)
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
}

/// A store shape [`every_store_shape_at_a_bounded_offset_writes_some_element`]
/// makes through its element pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundedShape {
    /// A store of a truth value: one bit, stored in a byte.
    Truth,
    /// A masked vector store of sixteen bytes.
    MaskedVector,
    /// A structure store of two sixteen-byte segments.
    Segments,
    /// A four-byte block fill walking up.
    FillUp,
    /// A four-byte block fill walking down from its pointer.
    FillDown,
    /// A four-byte block copy into it.
    Copy,
    /// A four-byte block move into it.
    Move,
    /// A block fill at the exact address the element pointer starts from,
    /// as long as the masked argument.
    FillSized,
    /// A block copy there, as long as the masked argument.
    CopySized,
    /// A four-byte atomic store.
    AtomicStore,
    /// A four-byte atomic exchange.
    Exchange,
    /// A four-byte atomic load.
    AtomicLoad,
}

impl BoundedShape {
    /// Every shape.
    const ALL: [Self; 12] = [
        Self::Truth,
        Self::MaskedVector,
        Self::Segments,
        Self::FillUp,
        Self::FillDown,
        Self::Copy,
        Self::Move,
        Self::FillSized,
        Self::CopySized,
        Self::AtomicStore,
        Self::Exchange,
        Self::AtomicLoad,
    ];

    /// Whether it is atomic, which a run without an exact address refuses
    /// by the atomic contract rather than as an unresolved write.
    const fn atomic(self) -> bool {
        matches!(self, Self::AtomicStore | Self::Exchange | Self::AtomicLoad)
    }

    /// Whether it writes.
    const fn writes(self) -> bool {
        !matches!(self, Self::AtomicLoad)
    }
}

/// **Every store shape at a bounded offset inside one object writes some
/// element of it.** The frame holds known bytes at `sp-60` and `sp-46`; each
/// shape reaches memory at `sp-48` plus the first argument masked with
/// `mask`: a store of a truth value, one bit its type's byte holds, a masked
/// vector store, a two-segment structure store, a block
/// fill walking up and one walking down, a block copy and a block move into
/// it, an atomic store, an exchange and an atomic load; and a block fill and
/// a block copy at `sp-48` itself, as long as the masked argument. Masked with 7 every
/// byte it may reach lies in the frame: the root runs on, a writing shape
/// forgets the byte at `sp-46`, which it may reach, and every shape keeps the
/// one at `sp-60`, which none reaches. Masked with `0xff` it may reach past
/// the frame: a plain shape is refused as an unresolved write, an atomic one
/// by the atomic contract, as before.
#[test]
fn every_store_shape_at_a_bounded_offset_writes_some_element() {
    for shape in BoundedShape::ALL {
        for mask in [7u64, 0xff] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(3, 0);
            let (stack, index, lanes, vector) = {
                let ssa = builder.function_mut();
                let stack = ssa.create_variable(
                    VariableOrigin::EntryLiveIn,
                    0,
                    DefSite::entry(),
                    MockType::Ptr,
                );
                if let Some(variable) = ssa.variable_mut(stack) {
                    variable.set_role(VariableRole::EntryStackPointer);
                }
                let mut argument = |number, ty| {
                    ssa.create_variable(VariableOrigin::Argument(number), 0, DefSite::entry(), ty)
                };
                (
                    stack,
                    argument(0, MockType::U64),
                    argument(1, MockType::Mask4),
                    argument(2, MockType::V4I32),
                )
            };
            let at = |b: &mut SsaBlockBuilder<'_, MockTarget>, index, offset| {
                b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index,
                    stride: 1,
                    offset,
                    result_type: MockType::Ptr,
                })
            };
            let (kept, reached) = builder
                .in_block(0, |b| {
                    let far = at(b, None, -60)?;
                    let near = at(b, None, -46)?;
                    let source = at(b, None, -8)?;
                    let first = b.const_value(tmp(MockType::U8), ConstValue::U8(0x11))?;
                    let second = b.const_value(tmp(MockType::U8), ConstValue::U8(0x22))?;
                    b.store_indirect(far, first, MockType::U8)?;
                    b.store_indirect(near, second, MockType::U8)?;
                    let mask = b.const_value(tmp(MockType::U64), ConstValue::U64(mask))?;
                    let offset = b.emit_def(tmp(MockType::U64), |dest| SsaOp::And {
                        dest,
                        left: index,
                        right: mask,
                        flags: None,
                    })?;
                    let element = at(b, Some(offset), -48)?;
                    let start = at(b, None, -48)?;
                    let four = b.const_value(tmp(MockType::U64), ConstValue::U64(4))?;
                    let byte = b.const_value(tmp(MockType::U8), ConstValue::U8(0x41))?;
                    let word = b.const_value(tmp(MockType::U32), ConstValue::U32(0x41))?;
                    let down = b.const_value(tmp(MockType::Bool), ConstValue::True)?;
                    let access = AccessQualifiers::FLAT;
                    match shape {
                        BoundedShape::Truth => {
                            let truth = b.const_value(tmp(MockType::Bool), ConstValue::True)?;
                            b.store_indirect(element, truth, MockType::Bool)?;
                        }
                        BoundedShape::MaskedVector => b.emit_no_defs(SsaOp::VectorMaskedStore {
                            addr: element,
                            value: vector,
                            mask: lanes,
                            vector_type: MockType::V4I32,
                            access,
                        })?,
                        BoundedShape::Segments => b.emit_no_defs(SsaOp::VectorSegmentStore {
                            base: element,
                            values: vec![vector, vector],
                            mask: None,
                            vector_type: MockType::V4I32,
                            segments: 2,
                            layout: VectorSegmentLayout::Interleaved,
                            access,
                        })?,
                        BoundedShape::FillUp | BoundedShape::FillDown => {
                            b.emit_no_defs(SsaOp::InitBlk {
                                dest_addr: element,
                                value: byte,
                                size: four,
                                backward: (shape == BoundedShape::FillDown).then_some(down),
                                access,
                            })?;
                        }
                        BoundedShape::Copy => b.emit_no_defs(SsaOp::CopyBlk {
                            dest_addr: element,
                            src_addr: source,
                            size: four,
                            element_bytes: 1,
                            backward: None,
                            src_access: access,
                            dest_access: access,
                        })?,
                        BoundedShape::Move => b.emit_no_defs(SsaOp::MoveBlk {
                            dest_addr: element,
                            src_addr: source,
                            size: four,
                            src_access: access,
                            dest_access: access,
                        })?,
                        BoundedShape::FillSized => b.emit_no_defs(SsaOp::InitBlk {
                            dest_addr: start,
                            value: byte,
                            size: offset,
                            backward: None,
                            access,
                        })?,
                        BoundedShape::CopySized => b.emit_no_defs(SsaOp::CopyBlk {
                            dest_addr: start,
                            src_addr: source,
                            size: offset,
                            element_bytes: 1,
                            backward: None,
                            src_access: access,
                            dest_access: access,
                        })?,
                        BoundedShape::AtomicStore => b.emit_no_defs(SsaOp::AtomicStore {
                            addr: element,
                            value: word,
                            value_type: MockType::U32,
                            ordering: AtomicOrdering::SeqCst,
                            width: AtomicAccessWidth::Bits32,
                            access,
                        })?,
                        BoundedShape::Exchange => {
                            b.emit_def(tmp(MockType::U32), |dest| SsaOp::AtomicExchange {
                                dest,
                                addr: element,
                                value: word,
                                ordering: AtomicOrdering::SeqCst,
                                width: AtomicAccessWidth::Bits32,
                                access,
                            })?;
                        }
                        BoundedShape::AtomicLoad => {
                            b.emit_def(tmp(MockType::U32), |dest| SsaOp::AtomicLoad {
                                dest,
                                addr: element,
                                value_type: MockType::U32,
                                ordering: AtomicOrdering::Acquire,
                                width: AtomicAccessWidth::Bits32,
                                reserves: false,
                                access,
                            })?;
                        }
                    }
                    let kept = b.load_indirect(tmp(MockType::U8), far, MockType::U8)?;
                    let reached = b.load_indirect(tmp(MockType::U8), near, MockType::U8)?;
                    b.ret(Some(kept))?;
                    Ok((kept, reached))
                })
                .expect("the test fixture holds");
            let ssa = builder.finish().expect("the test fixture holds");
            let context = AnalysisContext::new(Machine {
                byte_order: Some(Endianness::Little),
                ..MACHINE
            });
            let facts = StaticExecution::new(&ssa, &context)
                .with_host(&IndexedStoreHost)
                .run();
            if mask == 7 {
                assert!(
                    facts.is_complete(),
                    "{shape:?} {mask}: {:?}",
                    facts.completion()
                );
                assert_eq!(
                    facts.constant(kept),
                    Some(&ConstValue::U8(0x11)),
                    "{shape:?}"
                );
                let left = (!shape.writes()).then_some(&ConstValue::U8(0x22));
                assert_eq!(facts.constant(reached), left, "{shape:?}");
            } else {
                let refused = if shape.atomic() {
                    MemoryRefusal::AtomicContract
                } else {
                    MemoryRefusal::UnresolvedWrite
                };
                assert!(
                    matches!(
                        facts.completion(),
                        Completion::Memory { reason, .. } if reason == refused
                    ),
                    "{shape:?} {mask}: {:?}",
                    facts.completion()
                );
            }
        }
    }
}

/// **A conditional trap writes nothing, and ends a path only where it
/// fires.** The frame holds a known byte at `sp-12`; a `teq` compares the
/// argument with zero, as MIPS checks a divisor, and the byte is read back.
/// On an unknown argument the trap may or may not fire: the root runs on
/// under a guard that refuses every unresolved write, and the byte stays
/// known. Comparing zero with zero it fires on every path, and no path
/// returns.
#[test]
fn a_conditional_trap_writes_nothing() {
    for fires in [false, true] {
        let mut kept = None;
        let ssa = of_argument(|builder, stack, argument| {
            kept = Some(
                builder
                    .in_block(0, |b| {
                        let near = b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                            dest,
                            base: stack,
                            index: None,
                            stride: 1,
                            offset: -12,
                            result_type: MockType::Ptr,
                        })?;
                        let byte = b.const_value(tmp(MockType::U8), ConstValue::U8(0x22))?;
                        b.store_indirect(near, byte, MockType::U8)?;
                        let zero = b.const_value(tmp(MockType::U64), ConstValue::U64(0))?;
                        let compared = if fires { zero } else { argument };
                        b.emit_no_defs(SsaOp::SystemOp(Box::new(NativeKindedData {
                            kind: SystemOpKind::Trap {
                                op: TrapOp::TrapIfEqual,
                                vector: Some(7),
                            },
                            mnemonic: String::new(),
                            metadata: None,
                            outputs: Vec::new(),
                            inputs: vec![compared, zero],
                        })))?;
                        let kept = b.load_indirect(tmp(MockType::U8), near, MockType::U8)?;
                        b.ret(Some(kept))?;
                        Ok(kept)
                    })
                    .expect("the test fixture holds"),
            );
        });
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&IndexedStoreHost)
            .run();
        assert!(facts.is_complete(), "{fires}: {:?}", facts.completion());
        let kept = kept.expect("the test fixture holds");
        if fires {
            assert_eq!(facts.returned(), None);
        } else {
            assert_eq!(facts.constant(kept), Some(&ConstValue::U8(0x22)));
        }
    }
}

/// A function of one 64-bit argument, built by `build` over its blocks.
fn of_argument(
    build: impl FnOnce(&mut SsaFunctionBuilder<MockTarget>, SsaVarId, SsaVarId),
) -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let (stack, argument) = {
        let ssa = builder.function_mut();
        let stack = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let argument = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U64,
        );
        (stack, argument)
    };
    build(&mut builder, stack, argument);
    builder.finish().expect("the test fixture holds")
}

/// **A store indexed by a value its branch bounded writes some element of
/// its object.** The frame holds known bytes at `sp-40` and `sp-12`; where
/// the argument is below eight, unsigned, a byte is stored at `sp-16` plus
/// the argument. The side that took the branch knows the argument's high
/// bits clear, so the store can reach only `sp-16..sp-8`: the root runs on,
/// the byte at `sp-12` becomes unknown on that side and the one at `sp-40`
/// stays on both. Bounded at 64 instead, it can reach past the frame and is
/// still refused as unresolved.
#[test]
fn a_store_indexed_by_a_branch_bounded_value_writes_some_element() {
    for bound in [8u64, 64] {
        let mut kept = None;
        let ssa = of_argument(|builder, stack, index| {
            let at = |b: &mut SsaBlockBuilder<'_, MockTarget>, index, offset| {
                b.emit_def(tmp(MockType::Ptr), |dest| SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index,
                    stride: 1,
                    offset,
                    result_type: MockType::Ptr,
                })
            };
            let far = builder
                .in_block(0, |b| {
                    let far = at(b, None, -40)?;
                    let near = at(b, None, -12)?;
                    let first = b.const_value(tmp(MockType::U8), ConstValue::U8(0x11))?;
                    let second = b.const_value(tmp(MockType::U8), ConstValue::U8(0x22))?;
                    b.store_indirect(far, first, MockType::U8)?;
                    b.store_indirect(near, second, MockType::U8)?;
                    let limit = b.const_value(tmp(MockType::U64), ConstValue::U64(bound))?;
                    b.branch_cmp(index, limit, CmpKind::Lt, true, 1, 2)?;
                    Ok(far)
                })
                .expect("the test fixture holds");
            builder
                .in_block(1, |b| {
                    let element = at(b, Some(index), -16)?;
                    let byte = b.const_value(tmp(MockType::U8), ConstValue::U8(0x41))?;
                    b.store_indirect(element, byte, MockType::U8)?;
                    b.jump(2)
                })
                .expect("the test fixture holds");
            kept = Some(
                builder
                    .in_block(2, |b| {
                        let kept = b.load_indirect(tmp(MockType::U8), far, MockType::U8)?;
                        b.ret(Some(kept))?;
                        Ok(kept)
                    })
                    .expect("the test fixture holds"),
            );
        });
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let facts = StaticExecution::new(&ssa, &context)
            .with_host(&IndexedStoreHost)
            .run();
        if bound == 8 {
            assert!(facts.is_complete(), "{bound}: {:?}", facts.completion());
            let kept = kept.expect("the test fixture holds");
            assert_eq!(facts.constant(kept), Some(&ConstValue::U8(0x11)));
        } else {
            assert!(
                matches!(
                    facts.completion(),
                    Completion::Memory {
                        reason: MemoryRefusal::UnresolvedWrite,
                        ..
                    }
                ),
                "{bound}: {:?}",
                facts.completion()
            );
        }
    }
}

/// **A branch on a value a taken branch fixed is decided.** Where the
/// argument is 5, a branch on the argument plus one being 6 goes one way
/// only: the run forks once, at the first branch. A branch on a difference
/// computed before the first (`argument - 5`, asked whether zero) on the side
/// that fixed the argument at 7 has one side no input satisfies: it forks no
/// further, and that side is counted infeasible.
#[test]
fn a_branch_on_a_value_its_path_fixed_is_decided() {
    let ssa = of_argument(|builder, _, argument| {
        builder
            .in_block(0, |b| {
                let five = b.const_value(tmp(MockType::U64), ConstValue::U64(5))?;
                b.branch_cmp(argument, five, CmpKind::Eq, false, 1, 3)
            })
            .expect("the test fixture holds");
        builder
            .in_block(1, |b| {
                let one = b.const_value(tmp(MockType::U64), ConstValue::U64(1))?;
                let next = b.add(tmp(MockType::U64), argument, one)?;
                let six = b.const_value(tmp(MockType::U64), ConstValue::U64(6))?;
                b.branch_cmp(next, six, CmpKind::Eq, false, 2, 3)
            })
            .expect("the test fixture holds");
        for (block, value) in [(2usize, 1u64), (3, 0)] {
            builder
                .in_block(block, |b| {
                    let returned = b.const_value(tmp(MockType::U64), ConstValue::U64(value))?;
                    b.ret(Some(returned))
                })
                .expect("the test fixture holds");
        }
    });
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&ssa, &context).run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(facts.usage().paths, 1, "{:?}", facts.usage());
    assert_eq!(facts.usage().infeasible_paths, 0, "{:?}", facts.usage());

    let ssa = of_argument(|builder, _, argument| {
        builder
            .in_block(0, |b| {
                let five = b.const_value(tmp(MockType::U64), ConstValue::U64(5))?;
                let difference = b.emit_def(tmp(MockType::U64), |dest| SsaOp::Sub {
                    dest,
                    left: argument,
                    right: five,
                    flags: None,
                })?;
                let seven = b.const_value(tmp(MockType::U64), ConstValue::U64(7))?;
                b.branch_cmp(argument, seven, CmpKind::Eq, false, 1, 3)?;
                Ok(difference)
            })
            .and_then(|difference| {
                builder.in_block(1, |b| {
                    let zero = b.const_value(tmp(MockType::U64), ConstValue::U64(0))?;
                    b.branch_cmp(difference, zero, CmpKind::Eq, false, 2, 3)
                })
            })
            .expect("the test fixture holds");
        for (block, value) in [(2usize, 1u64), (3, 0)] {
            builder
                .in_block(block, |b| {
                    let returned = b.const_value(tmp(MockType::U64), ConstValue::U64(value))?;
                    b.ret(Some(returned))
                })
                .expect("the test fixture holds");
        }
    });
    let facts = StaticExecution::new(&ssa, &context).run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(facts.usage().paths, 1, "{:?}", facts.usage());
    assert_eq!(facts.usage().infeasible_paths, 1, "{:?}", facts.usage());
}

/// **Two branches on one flag, a merge between them, run on no common
/// path.** A branch on the argument as a flag sends each side through its
/// own block to one merge, and on by one edge to a block that branches on the
/// argument again. The side that took it as set knows it is not zero, and the
/// one that took it clear knows it is zero: arriving by the same edge they
/// stand apart, as the argument is read there, and the second branch goes
/// one way on each. The run forks once, and the second branch's other side
/// on the set path is no path.
#[test]
fn a_flag_branched_on_twice_across_a_merge_forks_once() {
    let ssa = of_argument(|builder, _, flag| {
        builder
            .in_block(0, |b| b.branch(flag, 1, 2))
            .expect("the test fixture holds");
        for (block, next) in [(1usize, 3usize), (2, 3), (3, 4)] {
            builder
                .in_block(block, |b| b.jump(next))
                .expect("the test fixture holds");
        }
        builder
            .in_block(4, |b| b.branch(flag, 5, 6))
            .expect("the test fixture holds");
        for (block, value) in [(5usize, 1u64), (6, 0)] {
            builder
                .in_block(block, |b| {
                    let returned = b.const_value(tmp(MockType::U64), ConstValue::U64(value))?;
                    b.ret(Some(returned))
                })
                .expect("the test fixture holds");
        }
    });
    let context = AnalysisContext::new(MACHINE);
    let facts = StaticExecution::new(&ssa, &context).run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    assert_eq!(facts.usage().paths, 1, "{:?}", facts.usage());
    assert_eq!(facts.usage().infeasible_paths, 1, "{:?}", facts.usage());
}

/// `AnalysisContext::with_interrupt` cancels `StaticExecution` directly without
/// needing the legacy `with_cancellation` closure.
#[test]
fn context_interrupt_cancels_static_execution() {
    let ssa = of_argument(|builder, _, flag| {
        builder
            .in_block(0, |b| b.branch(flag, 1, 2))
            .expect("the test fixture holds");
        for (block, value) in [(1usize, 1u64), (2, 0)] {
            builder
                .in_block(block, |b| {
                    let returned = b.const_value(tmp(MockType::U64), ConstValue::U64(value))?;
                    b.ret(Some(returned))
                })
                .expect("the test fixture holds");
        }
    });
    let interrupt = TripsAt::new(1);
    let context = AnalysisContext::new(MACHINE).with_interrupt(&interrupt);
    let facts = StaticExecution::new(&ssa, &context).run();
    assert_eq!(facts.completion(), Completion::Cancelled);
}

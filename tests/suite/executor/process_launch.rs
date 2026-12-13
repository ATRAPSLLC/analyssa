//! A run that reads the process launch its root began in: what it computes
//! from the launch, and what the ways the launch decides change, depends on
//! the launch; what holds for every launch is published.

use std::{error::Error, sync::Arc};

use analyssa::{
    PointerSize,
    analysis::{
        context::AnalysisContext,
        execution::{
            Address, BranchContinuation, BranchSite, CallResolver, CallSite, CellVariation,
            CodeMemory, CodeRelifter, Completion, HandOffReason, Launch, LaunchCell, MemoryRefusal,
            ProcessEnvironment, Root, StaticExecution, StaticFacts, Value,
        },
    },
    ir::{
        CallData, Callee, ConstValue, SsaDefSpec, SsaFunction, SsaFunctionBuilder, SsaOp, SsaVarId,
        ops::CmpKind,
        variable::{DefSite, VariableOrigin, VariableRole},
    },
    target::Endianness,
    testing::{MACHINE, MockTarget, MockType},
};

/// A host that states a launch: an argument count of one, an argument
/// vector holding the address of `prog`, and the string.
struct Launcher;

impl CallResolver<MockTarget> for Launcher {}

impl ProcessEnvironment<MockTarget> for Launcher {
    fn launch(&self, _: &SsaFunction<MockTarget>, _: Option<&u32>) -> Option<Launch> {
        Some(Launch {
            cells: vec![
                (
                    0,
                    LaunchCell::Bytes(1u64.to_le_bytes().to_vec()),
                    CellVariation::Count(0),
                ),
                (
                    8,
                    LaunchCell::Address(Address::new(Root::Stack, 64, PointerSize::Bit64)),
                    CellVariation::Varies,
                ),
                (
                    16,
                    LaunchCell::Bytes(0u64.to_le_bytes().to_vec()),
                    CellVariation::Same,
                ),
                (
                    64,
                    LaunchCell::Bytes(b"prog\0".to_vec()),
                    CellVariation::Varies,
                ),
            ],
            vectors: std::iter::once(8..16).collect(),
        })
    }
}

impl CodeRelifter<MockTarget> for Launcher {}

/// A root entered with its stack pointer that returns the word there, the
/// launch's argument count, where `reads`, and seven otherwise.
fn root(reads: bool) -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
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
        .ok_or("the stack pointer")?
        .set_role(VariableRole::EntryStackPointer);
    builder.in_block(0, |block| {
        let returned = if reads {
            block.load_indirect(SsaDefSpec::tmp(MockType::U64), stack, MockType::U64)?
        } else {
            block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(7))?
        };
        block.ret(Some(returned))
    })?;
    Ok(builder.finish()?)
}

/// The context the launch tests run in: a little-endian machine.
fn context() -> AnalysisContext<'static> {
    AnalysisContext::new(analyssa::analysis::consts::Machine {
        byte_order: Some(Endianness::Little),
        ..MACHINE
    })
}

/// **A value computed from the argument count is the launch's; one computed
/// from nothing of it is the program's.** The root reads its argument count
/// and returns it: another launch counts otherwise, so the run publishes no
/// value for it, though this launch's count is one. The control: a root
/// returning seven publishes seven. Neither run's facts are any less the
/// root entry's.
#[test]
fn the_argument_count_is_the_launchs() -> Result<(), Box<dyn Error>> {
    let context = context();
    for reads in [true, false] {
        let root = root(reads)?;
        let facts = StaticExecution::new(&root, &context)
            .with_host(&Launcher)
            .with_method(0)
            .run();
        assert_eq!(facts.completion(), Completion::Complete, "reads {reads}");
        assert_eq!(
            facts.returned().and_then(Value::constant).cloned(),
            (!reads).then_some(ConstValue::U64(7)),
            "reads {reads}"
        );
        assert_eq!(facts.launch_read(), reads, "reads {reads}");
        assert!(facts.is_root_entry(), "reads {reads}");
    }
    Ok(())
}

/// The image address the kernel launch below states as the program headers'.
const HEADERS: i64 = 0x40;

/// A host that states a launch as a kernel lays one out: one argument, no
/// environment, and an auxiliary vector holding the program headers' address
/// and its terminator, each cell varying as it does between launches.
struct Kernel;

impl CallResolver<MockTarget> for Kernel {}

impl ProcessEnvironment<MockTarget> for Kernel {
    fn launch(&self, _: &SsaFunction<MockTarget>, _: Option<&u32>) -> Option<Launch> {
        kernel_launch()
    }
}

impl CodeRelifter<MockTarget> for Kernel {}

/// The launch [`Kernel`] states.
fn kernel_launch() -> Option<Launch> {
    let word = |value: u64| LaunchCell::Bytes(value.to_le_bytes().to_vec());
    let (same, varies) = (CellVariation::Same, CellVariation::Varies);
    Some(Launch {
        cells: vec![
            (0, word(1), CellVariation::Count(0)),
            (
                8,
                LaunchCell::Address(Address::new(Root::Stack, 0x80, PointerSize::Bit64)),
                varies,
            ),
            (16, word(0), same),
            (24, word(0), same),
            (32, word(3), same),
            (
                40,
                LaunchCell::Address(Address::new(Root::Symbol, HEADERS, PointerSize::Bit64)),
                same,
            ),
            (48, word(0), same),
            (56, word(0), same),
            (0x80, LaunchCell::Bytes(b"prog\0".to_vec()), varies),
        ],
        vectors: vec![8..16, 24..24],
    })
}

/// A root entered with its stack pointer, and that pointer.
fn entered() -> Result<(SsaFunctionBuilder<MockTarget>, SsaVarId), Box<dyn Error>> {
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
        .ok_or("the stack pointer")?
        .set_role(VariableRole::EntryStackPointer);
    Ok((builder, stack))
}

/// Builds a loop at `header` that loads a word through a pointer, steps the
/// pointer a word, and goes round while the word is not null, leaving for
/// `exit`: the pointer enters from `entry` by the edge from `from`. Returns
/// the pointer, its step past the null word, and the word.
fn walk(
    builder: &mut SsaFunctionBuilder<MockTarget>,
    (from, header, exit): (usize, usize, usize),
    entry: SsaVarId,
) -> Result<(SsaVarId, SsaVarId, SsaVarId), Box<dyn Error>> {
    let (pointer, next, loaded) = builder.in_block(header, |block| {
        let pointer = block.empty_phi(SsaDefSpec::tmp(MockType::Ptr))?;
        let loaded = block.load_indirect(SsaDefSpec::tmp(MockType::U64), pointer, MockType::U64)?;
        let word = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(8))?;
        let next = block.add(SsaDefSpec::tmp(MockType::Ptr), pointer, word)?;
        let null = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
        block.branch_cmp(loaded, null, CmpKind::Ne, false, header, exit)?;
        Ok((pointer, next, loaded))
    })?;
    builder.add_phi_operand(header, pointer, from, entry)?;
    builder.add_phi_operand(header, pointer, header, next)?;
    Ok((pointer, next, loaded))
}

/// Runs `root` in the kernel's launch.
fn run(root: &SsaFunction<MockTarget>) -> StaticFacts<MockTarget> {
    StaticExecution::new(root, &context())
        .with_host(&Kernel)
        .with_method(0)
        .run()
}

/// Asserts that the payload `facts` count for publication is the payload a
/// consumer publishes from them: the program's image, this launch's, the
/// bytes behind calls, uses and the returned pointer, and the constants.
fn assert_payload_counted(facts: &mut StaticFacts<MockTarget>) {
    let counted = facts.observation_payload_bytes(usize::MAX, &|| false);
    let images = facts
        .image_writes()
        .into_iter()
        .chain(facts.launch_image_writes())
        .map(|(_, bytes)| bytes.len())
        .sum::<usize>();
    let used = facts
        .uses()
        .into_iter()
        .flat_map(|(_, used)| used.into_iter().map(|bytes| bytes.bytes.len()))
        .chain(facts.returned_bytes().map(|bytes| bytes.bytes.len()))
        .sum::<usize>();
    let called = facts
        .take_calls()
        .into_iter()
        .flat_map(|call| call.arguments.into_iter().map(|bytes| bytes.bytes.len()))
        .sum::<usize>();
    let constants = facts
        .try_map_constants(|_, constant| Some(constant.payload_bytes()))
        .unwrap_or_default()
        .into_iter()
        .sum::<usize>();
    assert_eq!(
        counted,
        Ok([images, used, called, constants].into_iter().sum::<usize>())
    );
}

/// **A walk past the argument and environment vectors reaches the
/// auxiliary vector, which holds the same in every launch.** The root steps
/// a pointer from its first argument a word at a time while it reads a
/// non-null word, then on through the environment the same way, and reads
/// the auxiliary vector's first value: the program headers' address. Another
/// launch holds more arguments or variables, so the pointer stops a word
/// further on per entry; it stops at the vectors' terminators all the same,
/// and the value it reads there is the one every launch holds. The oracle
/// is the kernel's layout: the headers' address is the image's. The
/// control: the same walk begun at the argument vector's second word starts
/// at no vector's first entry, may step past its terminator in another
/// launch, and reads what varies.
#[test]
fn a_walk_past_the_vectors_reaches_what_every_launch_holds() -> Result<(), Box<dyn Error>> {
    for first in [8, 16] {
        let (mut builder, stack) = entered()?;
        let start = builder.in_block(0, |block| {
            let first =
                block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(first))?;
            let start = block.add(SsaDefSpec::tmp(MockType::Ptr), stack, first)?;
            block.jump(1)?;
            Ok(start)
        })?;
        let (_, arguments, _) = walk(&mut builder, (0, 1, 2), start)?;
        builder.in_block(2, |block| block.jump(3))?;
        let (_, environment, _) = walk(&mut builder, (2, 3, 4), arguments)?;
        builder.in_block(4, |block| {
            let word = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(8))?;
            let value = block.add(SsaDefSpec::tmp(MockType::Ptr), environment, word)?;
            let headers =
                block.load_indirect(SsaDefSpec::tmp(MockType::Ptr), value, MockType::Ptr)?;
            block.ret(Some(headers))
        })?;
        let facts = run(&builder.finish()?);
        assert_eq!(facts.completion(), Completion::Complete, "first {first}");
        let returned = facts.returned().cloned();
        if first == 8 {
            assert_eq!(
                returned,
                Some(Value::Addr(Address::new(
                    Root::Symbol,
                    HEADERS,
                    PointerSize::Bit64
                ))),
                "the headers' address"
            );
        } else {
            assert_eq!(returned, Some(Value::Unknown), "a walk from no first entry");
        }
    }
    Ok(())
}

/// **A walk past the vectors after paths met reaches what every launch
/// holds.** As [`a_walk_past_the_vectors_reaches_what_every_launch_holds`]
/// walks, after the root first goes one of two ways on an argument nobody
/// knows, the ways meeting before the walks: the run joins the states of
/// paths that meet, and where they meet each forgets what nothing reads of
/// it again. Past the loop's entry no instruction reads where the walk
/// began; the region the launch decides reads it as it closes, which keeps
/// it, and the walk reads the headers' address. The oracle is the kernel's
/// layout.
#[test]
fn a_walk_after_paths_met_reaches_what_every_launch_holds() -> Result<(), Box<dyn Error>> {
    let (mut builder, stack) = entered()?;
    let argument = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    let start = builder.in_block(0, |block| {
        let first = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(8))?;
        let start = block.add(SsaDefSpec::tmp(MockType::Ptr), stack, first)?;
        let zero = block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::U64(0))?;
        block.branch_cmp(argument, zero, CmpKind::Eq, false, 5, 6)?;
        Ok(start)
    })?;
    for way in [5, 6] {
        builder.in_block(way, |block| block.jump(7))?;
    }
    builder.in_block(7, |block| block.jump(1))?;
    let (_, arguments, _) = walk(&mut builder, (7, 1, 2), start)?;
    builder.in_block(2, |block| block.jump(3))?;
    let (_, environment, _) = walk(&mut builder, (2, 3, 4), arguments)?;
    builder.in_block(4, |block| {
        let word = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(8))?;
        let value = block.add(SsaDefSpec::tmp(MockType::Ptr), environment, word)?;
        let headers = block.load_indirect(SsaDefSpec::tmp(MockType::Ptr), value, MockType::Ptr)?;
        block.ret(Some(headers))
    })?;
    let facts = run(&builder.finish()?);
    assert_eq!(facts.completion(), Completion::Complete);
    assert_eq!(
        facts.returned().cloned(),
        Some(Value::Addr(Address::new(
            Root::Symbol,
            HEADERS,
            PointerSize::Bit64
        ))),
        "the headers' address"
    );
    Ok(())
}

/// **A copy of the launch through pointers stepping with a walk reads back
/// what every launch holds.** The root walks past its arguments, then copies
/// the environment, its terminator included, to a buffer below the stack,
/// both pointers stepping a word a round while the word copied is not null;
/// it copies the auxiliary vector's first value beside the copy and reads it
/// back from there. In another launch the copy is longer and the value lies
/// a word further on per variable, read through a pointer a word further on
/// alike. The oracle is the kernel's layout: the headers' address. The
/// control: read back through the buffer's fixed start plus where the value
/// lies in this launch, the same byte is another launch's.
#[test]
fn a_copy_of_the_launch_reads_back_what_every_launch_holds() -> Result<(), Box<dyn Error>> {
    for through_start in [false, true] {
        let (mut builder, stack) = entered()?;
        let start = builder.in_block(0, |block| {
            let word = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(8))?;
            let start = block.add(SsaDefSpec::tmp(MockType::Ptr), stack, word)?;
            block.jump(1)?;
            Ok(start)
        })?;
        let (_, arguments, _) = walk(&mut builder, (0, 1, 2), start)?;
        let buffer = builder.in_block(2, |block| {
            let below =
                block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0x800))?;
            let buffer = block.sub(SsaDefSpec::tmp(MockType::Ptr), stack, below)?;
            block.jump(3)?;
            Ok(buffer)
        })?;
        let (read, written, next, copied) = builder.in_block(3, |block| {
            let read = block.empty_phi(SsaDefSpec::tmp(MockType::Ptr))?;
            let written = block.empty_phi(SsaDefSpec::tmp(MockType::Ptr))?;
            let copied =
                block.load_indirect(SsaDefSpec::tmp(MockType::U64), read, MockType::U64)?;
            block.store_indirect(written, copied, MockType::U64)?;
            let word = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(8))?;
            let next_read = block.add(SsaDefSpec::tmp(MockType::Ptr), read, word)?;
            let next_written = block.add(SsaDefSpec::tmp(MockType::Ptr), written, word)?;
            let null = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
            block.branch_cmp(copied, null, CmpKind::Ne, false, 3, 4)?;
            Ok((read, written, (next_read, next_written), copied))
        })?;
        let _ = copied;
        builder.add_phi_operand(3, read, 2, arguments)?;
        builder.add_phi_operand(3, read, 3, next.0)?;
        builder.add_phi_operand(3, written, 2, buffer)?;
        builder.add_phi_operand(3, written, 3, next.1)?;
        builder.in_block(4, |block| {
            let word = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(8))?;
            let value = block.add(SsaDefSpec::tmp(MockType::Ptr), next.0, word)?;
            let headers =
                block.load_indirect(SsaDefSpec::tmp(MockType::Ptr), value, MockType::Ptr)?;
            let slot = block.add(SsaDefSpec::tmp(MockType::Ptr), next.1, word)?;
            block.store_indirect(slot, headers, MockType::Ptr)?;
            // The slot as this launch places it: the buffer's start, a word
            // for the environment's terminator, a word for the value.
            let placed = if through_start {
                let at = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(16))?;
                block.add(SsaDefSpec::tmp(MockType::Ptr), buffer, at)?
            } else {
                slot
            };
            let back =
                block.load_indirect(SsaDefSpec::tmp(MockType::Ptr), placed, MockType::Ptr)?;
            block.ret(Some(back))
        })?;
        let facts = run(&builder.finish()?);
        assert_eq!(facts.completion(), Completion::Complete);
        assert_eq!(
            facts.returned().cloned(),
            Some(if through_start {
                Value::Unknown
            } else {
                Value::Addr(Address::new(Root::Symbol, HEADERS, PointerSize::Bit64))
            }),
            "through the buffer's start {through_start}"
        );
    }
    Ok(())
}

/// **A loop's value the launch decides how far to carry is the launch's,
/// though this launch never carried it.** The root counts up from zero while
/// the count is below its argument count less one: this launch, with one
/// argument, leaves at once with zero, which another launch's rounds carry
/// further. The oracle is the program: the count is the arguments' less
/// one. The control: a loop bounded by a fixed two carries the count to two
/// in every launch.
#[test]
fn a_loop_value_the_launch_decides_is_the_launchs() -> Result<(), Box<dyn Error>> {
    for bounded_by_launch in [true, false] {
        let (mut builder, stack) = entered()?;
        let (zero, bound) = builder.in_block(0, |block| {
            let zero = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
            let bound = if bounded_by_launch {
                let count =
                    block.load_indirect(SsaDefSpec::tmp(MockType::U64), stack, MockType::U64)?;
                let one = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(1))?;
                block.sub(SsaDefSpec::tmp(MockType::U64), count, one)?
            } else {
                block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(2))?
            };
            block.jump(1)?;
            Ok((zero, bound))
        })?;
        let (counted, next) = builder.in_block(1, |block| {
            let counted = block.empty_phi(SsaDefSpec::tmp(MockType::U64))?;
            let one = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(1))?;
            let next = block.add(SsaDefSpec::tmp(MockType::U64), counted, one)?;
            block.branch_cmp(counted, bound, CmpKind::Lt, true, 2, 3)?;
            Ok((counted, next))
        })?;
        builder.in_block(2, |block| block.jump(1))?;
        builder.add_phi_operand(1, counted, 0, zero)?;
        builder.add_phi_operand(1, counted, 2, next)?;
        builder.in_block(3, |block| block.ret(Some(counted)))?;
        let facts = run(&builder.finish()?);
        assert_eq!(facts.completion(), Completion::Complete);
        assert_eq!(
            facts.returned().and_then(Value::constant).cloned(),
            (!bounded_by_launch).then_some(ConstValue::U64(2)),
            "bounded by the launch {bounded_by_launch}"
        );
    }
    Ok(())
}

/// **What the way the launch decides another launch takes writes is the
/// launch's, though this launch never wrote it.** The root stores 3 at
/// `0x3000`, stores 5 there where it holds more than one argument, and 4 at
/// `0x3003`: this launch, with one argument, leaves the 3, which another
/// launch overwrites. The image published holds the 4 alone. The oracle is
/// the program. The control: a branch on a fixed number leaves both bytes
/// the same in every launch, and the run, reading no launch, leaves no
/// result of one beside them.
#[test]
fn what_another_launch_writes_is_no_byte_of_the_program() -> Result<(), Box<dyn Error>> {
    for decided_by_launch in [true, false] {
        let (mut builder, stack) = entered()?;
        builder.in_block(0, |block| {
            let first =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
            let three = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(3))?;
            block.store_indirect(first, three, MockType::U8)?;
            let decided = if decided_by_launch {
                block.load_indirect(SsaDefSpec::tmp(MockType::U64), stack, MockType::U64)?
            } else {
                block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(1))?
            };
            let one = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(1))?;
            block.branch_cmp(decided, one, CmpKind::Gt, true, 1, 2)
        })?;
        builder.in_block(1, |block| {
            let first =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
            let five = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(5))?;
            block.store_indirect(first, five, MockType::U8)?;
            block.jump(2)
        })?;
        builder.in_block(2, |block| {
            let last =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3003))?;
            let four = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(4))?;
            block.store_indirect(last, four, MockType::U8)?;
            block.ret(None)
        })?;
        let mut facts = run(&builder.finish()?);
        assert_eq!(facts.completion(), Completion::Complete);
        let expected: Vec<(u64, Vec<u8>)> = if decided_by_launch {
            vec![(0x3003, vec![4])]
        } else {
            vec![(0x3000, vec![3]), (0x3003, vec![4])]
        };
        assert_eq!(
            facts.image_writes(),
            expected,
            "decided by the launch {decided_by_launch}"
        );
        // This launch's result keeps every byte it left, where the run read
        // the launch; a run that read none leaves every launch's image alone.
        assert_eq!(
            facts.launch_image_writes(),
            if decided_by_launch {
                vec![(0x3000, vec![3]), (0x3003, vec![4])]
            } else {
                Vec::new()
            },
            "decided by the launch {decided_by_launch}"
        );
        assert_payload_counted(&mut facts);
    }
    Ok(())
}

/// A host that states the kernel's launch and follows no call it cannot
/// evaluate.
struct Unfollowing;

impl CallResolver<MockTarget> for Unfollowing {
    fn admit_unevaluated_call(&self, _: CallSite<'_, MockTarget>) -> bool {
        false
    }
}

impl ProcessEnvironment<MockTarget> for Unfollowing {
    fn launch(&self, _: &SsaFunction<MockTarget>, _: Option<&u32>) -> Option<Launch> {
        kernel_launch()
    }
}

impl CodeRelifter<MockTarget> for Unfollowing {}

/// **A run that stops leaves this launch's image where its paths ended.**
/// The root stores 9 at `0x3000` and its argument count's word at
/// `0x3008`, then goes one of two ways on an argument nobody knows: one
/// stores 2 at `0x3001` and calls through the argument, which the run cannot
/// follow, stopping it; the other stores 1 there and returns. The image
/// every path leaves for every launch is the 9 alone. The run's own result,
/// the image the ends this launch's paths reached leave, holds the 1 beside
/// it, the stopped path having reached no end of its own, and the count,
/// this launch's. The oracle is the program. The control: a root storing a
/// fixed word reads no launch, and what it leaves is every launch's, with
/// no result of a launch beside it.
#[test]
fn a_stopped_run_leaves_the_image_where_its_paths_ended() -> Result<(), Box<dyn Error>> {
    for reads_launch in [true, false] {
        let (mut builder, stack) = entered()?;
        let argument = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        builder.in_block(0, |block| {
            let page =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
            let nine = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
            block.store_indirect(page, nine, MockType::U8)?;
            let word = if reads_launch {
                block.load_indirect(SsaDefSpec::tmp(MockType::U64), stack, MockType::U64)?
            } else {
                block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(1))?
            };
            let at =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3008))?;
            block.store_indirect(at, word, MockType::U64)?;
            let zero =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::NativeUInt(0))?;
            block.branch_cmp(argument, zero, CmpKind::Eq, true, 1, 2)
        })?;
        for (way, byte) in [(1, 2u8), (2, 1)] {
            builder.in_block(way, |block| {
                let next = block
                    .const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3001))?;
                let byte =
                    block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(byte))?;
                block.store_indirect(next, byte, MockType::U8)?;
                if way == 1 {
                    block.emit_no_defs(SsaOp::Call(Box::new(CallData::new(
                        None,
                        Callee::Indirect {
                            fptr: argument,
                            signature: 0,
                        },
                        Vec::new(),
                    ))))?;
                }
                block.ret(None)
            })?;
        }
        let mut facts = StaticExecution::new(&builder.finish()?, &context())
            .with_host(&Unfollowing)
            .with_method(0)
            .run();
        assert!(facts.is_stopped(), "{:?}", facts.completion());
        assert!(
            facts
                .hand_offs()
                .iter()
                .all(|hand_off| hand_off.reason == HandOffReason::Stopped)
        );
        let count = 1u64.to_le_bytes().to_vec();
        assert_eq!(facts.launch_read(), reads_launch);
        assert_eq!(
            facts.image_writes(),
            if reads_launch {
                vec![(0x3000, vec![9])]
            } else {
                vec![(0x3000, vec![9]), (0x3008, count.clone())]
            },
            "reads the launch {reads_launch}"
        );
        assert_eq!(
            facts.launch_image_writes(),
            if reads_launch {
                vec![(0x3000, vec![9, 1]), (0x3008, count)]
            } else {
                Vec::new()
            },
            "reads the launch {reads_launch}"
        );
        assert_payload_counted(&mut facts);
    }
    Ok(())
}

/// A host that states the kernel's launch and enters `callee` for method 2.
struct Calling {
    /// The body method 2 names.
    callee: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for Calling {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        (*method == 2).then_some(&self.callee)
    }
}

impl ProcessEnvironment<MockTarget> for Calling {
    fn launch(&self, _: &SsaFunction<MockTarget>, _: Option<&u32>) -> Option<Launch> {
        kernel_launch()
    }
}

impl CodeRelifter<MockTarget> for Calling {}

/// **The launch's result is its root run's, and a call's facts hold none of
/// it.** The root stores its argument count's word at `0x3008` and calls a
/// body that stores 5 at `0x3000`. The run read its launch: its own result
/// holds both, the call's write among them, while the call's facts, which
/// hold the image its activation leaves for every launch, the 5, hold no
/// result of a launch beside it. The oracle is the program.
#[test]
fn the_launch_result_is_the_roots_and_no_calls() -> Result<(), Box<dyn Error>> {
    let mut callee = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    callee.in_block(0, |block| {
        let at = block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
        let five = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(5))?;
        block.store_indirect(at, five, MockType::U8)?;
        block.ret(None)
    })?;
    let host = Calling {
        callee: callee.finish()?,
    };
    let (mut builder, stack) = entered()?;
    builder.in_block(0, |block| {
        let count = block.load_indirect(SsaDefSpec::tmp(MockType::U64), stack, MockType::U64)?;
        let at = block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3008))?;
        block.store_indirect(at, count, MockType::U64)?;
        block.emit_no_defs(SsaOp::Call(Box::new(CallData::new(
            None,
            Callee::Direct(2),
            Vec::new(),
        ))))?;
        block.ret(None)
    })?;
    let mut facts = StaticExecution::new(&builder.finish()?, &context())
        .with_host(&host)
        .with_method(0)
        .with_root_call_observations(4)
        .run();
    assert_eq!(facts.completion(), Completion::Complete);
    assert!(facts.launch_read());
    assert_eq!(facts.image_writes(), [(0x3000, vec![5])]);
    assert_eq!(
        facts.launch_image_writes(),
        [(0x3000, vec![5]), (0x3008, 1u64.to_le_bytes().to_vec())]
    );
    let [call] = facts.invocations() else {
        return Err(format!("one call, not {}", facts.invocations().len()).into());
    };
    assert!(call.facts.launch_read());
    assert_eq!(call.facts.image_writes(), [(0x3000, vec![5])]);
    assert_eq!(call.facts.launch_image_writes(), []);
    let mut call = facts.take_invocations().pop().ok_or("the call")?;
    assert_payload_counted(&mut call.facts);
    assert_payload_counted(&mut facts);
    Ok(())
}

/// A host that states the kernel's launch and lifts the code at `0x5000` as
/// the body it branches to there, reading the code's byte as it does.
struct Lifter {
    /// The body the code at `0x5000` lifts to.
    next: SsaFunction<MockTarget>,
}

impl CallResolver<MockTarget> for Lifter {}

impl ProcessEnvironment<MockTarget> for Lifter {
    fn launch(&self, _: &SsaFunction<MockTarget>, _: Option<&u32>) -> Option<Launch> {
        kernel_launch()
    }
}

impl CodeRelifter<MockTarget> for Lifter {
    fn body_snapshot(
        &self,
        method: &u32,
        memory: CodeMemory<'_>,
    ) -> Result<Option<Arc<SsaFunction<MockTarget>>>, MemoryRefusal> {
        if *method != 0x5000 {
            return Ok(None);
        }
        memory.read(Address::new(Root::Symbol, 0x5000, PointerSize::Bit64), 1)?;
        Ok(Some(Arc::new(self.next.clone())))
    }

    fn branch_continuation(
        &self,
        _: BranchSite<'_, MockTarget>,
        _: &Value<MockTarget>,
        _: CodeMemory<'_>,
    ) -> Result<Option<BranchContinuation<MockTarget>>, MemoryRefusal> {
        Ok(Some(BranchContinuation {
            method: 0x5000,
            bindings: Vec::new(),
            stack: None,
            frame: Vec::new(),
        }))
    }
}

/// **Code the launch wrote runs in this launch alone.** The root writes the
/// code at `0x5000` from its argument count and branches there; the code
/// stores 9 at `0x3000`. Another launch writes other code there and runs it,
/// so the 9 is no byte of the program, though this launch wrote it. The
/// control: code written from a fixed number runs in every launch, and the 9
/// is the program's.
#[test]
fn code_the_launch_wrote_runs_in_this_launch_alone() -> Result<(), Box<dyn Error>> {
    for written_by_launch in [true, false] {
        let mut next = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        next.in_block(0, |block| {
            let at =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x3000))?;
            let nine = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(9))?;
            block.store_indirect(at, nine, MockType::U8)?;
            block.ret(None)
        })?;
        let host = Lifter {
            next: next.finish()?,
        };
        let (mut builder, stack) = entered()?;
        builder.in_block(0, |block| {
            let byte = if written_by_launch {
                block.load_indirect(SsaDefSpec::tmp(MockType::U8), stack, MockType::U8)?
            } else {
                block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(0xc3))?
            };
            let code =
                block.const_value(SsaDefSpec::tmp(MockType::Ptr), ConstValue::Symbol(0x5000))?;
            block.store_indirect(code, byte, MockType::U8)?;
            block.emit_no_defs(SsaOp::IndirectBranch {
                target: code,
                resolved_targets: vec![],
                state: Box::default(),
            })
        })?;
        let root = builder.finish()?;
        let facts = StaticExecution::new(&root, &context())
            .with_host(&host)
            .with_method(0)
            .run();
        assert_eq!(
            facts.completion(),
            Completion::Complete,
            "written by the launch {written_by_launch}"
        );
        assert_eq!(
            facts.image_writes().contains(&(0x3000, vec![9])),
            !written_by_launch,
            "written by the launch {written_by_launch}: {:?}",
            facts.image_writes()
        );
    }
    Ok(())
}

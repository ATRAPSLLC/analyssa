//! Tests of what a variadic function reads.
//!
//! The functions are the shapes compilers give `va_arg` loops: the oracle is
//! the C each was written from, read by hand.

use std::collections::BTreeMap;

use crate::{
    analysis::{ArgReads, CountedRuns},
    ir::{
        CallData, Callee, CmpKind, ConstValue, PhiNode, PhiOperand, SsaBlock, SsaFunction,
        SsaInstruction, SsaOp, SsaVarId,
        ops::AccessQualifiers,
        variable::{DefSite, VariableOrigin},
    },
    testing::{MACHINE, MockTarget, MockType},
};

/// A function under construction.
struct Built {
    ir: SsaFunction<MockTarget>,
    blocks: Vec<SsaBlock<MockTarget>>,
}

impl Built {
    fn new(blocks: usize) -> Self {
        Self {
            ir: SsaFunction::<MockTarget>::with_capacity(0, 0, blocks, 16),
            blocks: (0..blocks).map(SsaBlock::new).collect(),
        }
    }

    fn push(&mut self, block: usize, op: SsaOp<MockTarget>) {
        if let Some(block) = self.blocks.get_mut(block) {
            block.add_instruction(SsaInstruction::new((), op));
        }
    }

    /// A fresh value of `ty` defined in `block` at its next row.
    fn fresh(&mut self, block: usize, ty: MockType) -> SsaVarId {
        let position = self
            .blocks
            .get(block)
            .map_or(0, |block| block.instructions().len());
        self.ir.create_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(block, position),
            ty,
        )
    }

    fn define(
        &mut self,
        block: usize,
        ty: MockType,
        op: impl FnOnce(SsaVarId) -> SsaOp<MockTarget>,
    ) -> SsaVarId {
        let dest = self.fresh(block, ty);
        self.push(block, op(dest));
        dest
    }

    fn argument(&mut self, index: u16, ty: MockType) -> SsaVarId {
        self.ir
            .create_variable(VariableOrigin::Argument(index), 0, DefSite::entry(), ty)
    }

    fn number(&mut self, block: usize, value: i32) -> SsaVarId {
        self.define(block, MockType::I32, |dest| SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        })
    }

    fn phi(&mut self, block: usize, ty: MockType) -> SsaVarId {
        self.ir
            .create_variable(VariableOrigin::Phi, 0, DefSite::phi(block), ty)
    }

    fn close(&mut self, block: usize, dest: SsaVarId, operands: &[(SsaVarId, usize)]) {
        let mut phi = PhiNode::new(dest, VariableOrigin::Phi);
        for (value, from) in operands {
            phi.add_operand(PhiOperand::new(*value, *from));
        }
        if let Some(block) = self.blocks.get_mut(block) {
            block.add_phi(phi);
        }
    }

    fn add(&mut self, block: usize, left: SsaVarId, right: SsaVarId) -> SsaVarId {
        self.define(block, MockType::I32, |dest| SsaOp::Add {
            dest,
            left,
            right,
            flags: None,
        })
    }

    fn arglist(&mut self, block: usize) -> SsaVarId {
        self.define(block, MockType::Ptr, |dest| SsaOp::ArgList { dest })
    }

    /// The list object at the handed frame address `frame`, the list stored
    /// in it.
    fn object(&mut self, block: usize, frame: SsaVarId, list: SsaVarId) -> SsaVarId {
        let object = self.define(block, MockType::Ptr, |dest| SsaOp::PtrAdd {
            dest,
            base: frame,
            index: None,
            stride: 1,
            offset: -24,
            result_type: MockType::Ptr,
        });
        self.push(
            block,
            SsaOp::StoreIndirect {
                addr: object,
                value: list,
                value_type: MockType::Ptr,
                access: AccessQualifiers::FLAT,
            },
        );
        object
    }

    fn next(&mut self, block: usize, list: SsaVarId, ty: MockType) -> SsaVarId {
        self.define(block, ty, |dest| SsaOp::ArgNext { dest, list, ty })
    }

    /// `dest, next = va_arg(list)`: the read value and the moved list.
    fn step(&mut self, block: usize, list: SsaVarId, ty: MockType) -> (SsaVarId, SsaVarId) {
        let dest = self.fresh(block, ty);
        let next = self.fresh(block, MockType::Ptr);
        self.push(
            block,
            SsaOp::ArgStep {
                dest,
                next,
                list,
                ty,
            },
        );
        (dest, next)
    }

    fn compare(
        &mut self,
        block: usize,
        left: SsaVarId,
        cmp: CmpKind,
        right: SsaVarId,
        targets: (usize, usize),
    ) {
        self.push(
            block,
            SsaOp::BranchCmp {
                left,
                right,
                cmp,
                unsigned: false,
                true_target: targets.0,
                false_target: targets.1,
            },
        );
    }

    fn finish(mut self) -> SsaFunction<MockTarget> {
        for block in self.blocks {
            self.ir.add_block(block);
        }
        self.ir.recompute_uses();
        self.ir
    }
}

/// How far each test's list held as a value moves past an argument: a
/// word, whatever its type.
fn word(_: &MockType) -> Option<i64> {
    Some(8)
}

fn reads(ir: &SsaFunction<MockTarget>) -> Option<ArgReads<MockTarget>> {
    ArgReads::of(ir, MACHINE.ptr_size, &word)
}

/// What a call passing `passed` for `count` reads.
fn unnamed(reads: &ArgReads<MockTarget>, count: SsaVarId, passed: i64) -> Option<Vec<MockType>> {
    reads.unnamed(|value| (value == count).then_some(passed), 64)
}

/// `int sum(int n, ...) { int s = 0; for (i = 0; i < n; i++) s +=
/// va_arg(ap, int); }` as an optimiser leaves it: the list held as a value,
/// the loop tested at its end on the counter after its step, and a test
/// ahead of it keeping it out where `n` is none. Where `guarded` is false
/// the guard tests `flag`, a value the count says nothing of.
fn counted_by_its_counter(guarded: bool) -> (SsaFunction<MockTarget>, SsaVarId) {
    let mut built = Built::new(5);
    let count = built.argument(0, MockType::I32);
    let flag = built.argument(1, MockType::I32);
    let start = built.arglist(0);
    let zero = built.number(0, 0);
    let tested = if guarded { count } else { flag };
    built.compare(0, tested, CmpKind::Le, zero, (3, 1));
    built.push(1, SsaOp::Jump { target: 2 });
    let list = built.phi(2, MockType::Ptr);
    let counter = built.phi(2, MockType::I32);
    let (_, moved) = built.step(2, list, MockType::I32);
    let one = built.number(2, 1);
    let stepped = built.add(2, counter, one);
    built.compare(2, count, CmpKind::Ne, stepped, (2, 4));
    built.push(3, SsaOp::returns(None));
    built.push(4, SsaOp::returns(None));
    built.close(2, list, &[(start, 1), (moved, 2)]);
    built.close(2, counter, &[(zero, 1), (stepped, 2)]);
    (built.finish(), count)
}

/// **A loop counted by a counter reads as many arguments as its count.**
/// `sum(3, a, b, c)` reads three integers, and a count of none is no count
/// the reads are stated for: only the guard ahead of the loop keeps it out
/// then. The control: a guard testing something else may keep the loop out
/// whatever the count, so the reads are not every call's.
#[test]
fn a_loop_counted_by_its_counter_reads_as_many_arguments_as_its_count() {
    let (ir, count) = counted_by_its_counter(true);
    let read = reads(&ir).expect("a counted loop");
    assert_eq!(read.segments().len(), 1);
    assert_eq!(
        read.segments().first().and_then(|segment| segment.runs),
        Some(CountedRuns {
            header: 2,
            count,
            bits: 32,
            extra: 0,
        })
    );
    assert_eq!(
        unnamed(&read, count, 3),
        Some(vec![MockType::I32; 3]),
        "three"
    );
    assert_eq!(unnamed(&read, count, 1), Some(vec![MockType::I32]), "one");
    assert_eq!(unnamed(&read, count, 0), None, "none");
    assert_eq!(unnamed(&read, count, -2), None, "a negative count");
    assert_eq!(
        read.unnamed(|value| (value == count).then_some(3), 2),
        None,
        "more than the call passes"
    );
    assert!(
        reads(&counted_by_its_counter(false).0).is_none(),
        "a guard of something else"
    );
}

/// `sum` as RISC-V's optimiser leaves it: no counter, the list walked until
/// it reaches the start plus the count's slots. With `size` the bytes the
/// walk's end counts per argument.
fn walked_to_its_end(size: u64) -> (SsaFunction<MockTarget>, SsaVarId) {
    let mut built = Built::new(5);
    let count = built.argument(0, MockType::I32);
    let start = built.arglist(0);
    let zero = built.number(0, 0);
    built.compare(0, zero, CmpKind::Ge, count, (3, 1));
    let end = built.define(1, MockType::Ptr, |dest| SsaOp::PtrAdd {
        dest,
        base: start,
        index: Some(count),
        stride: size,
        offset: 0,
        result_type: MockType::Ptr,
    });
    built.push(1, SsaOp::Jump { target: 2 });
    let list = built.phi(2, MockType::Ptr);
    let (_, moved) = built.step(2, list, MockType::F64);
    built.compare(2, moved, CmpKind::Ne, end, (2, 4));
    built.push(3, SsaOp::returns(None));
    built.push(4, SsaOp::returns(None));
    built.close(2, list, &[(start, 1), (moved, 2)]);
    (built.finish(), count)
}

/// **A list walked to the start plus its count of slots reads that many
/// arguments**, where each read moves it a slot: what the ABI says
/// (`steps`) and what the walk's end counts agree. The controls: an ABI
/// stating no step for the type leaves the walk uncounted, and an end
/// counting other slots than the reads move by is no count of them.
#[test]
fn a_list_walked_to_its_end_reads_as_many_arguments_as_its_count() {
    let (ir, count) = walked_to_its_end(8);
    let read = reads(&ir).expect("a walked list");
    assert_eq!(
        unnamed(&read, count, 2),
        Some(vec![MockType::F64; 2]),
        "two"
    );
    assert!(
        ArgReads::of(&ir, MACHINE.ptr_size, &|_| None).is_none(),
        "no step"
    );
    assert!(reads(&walked_to_its_end(16).0).is_none(), "other slots");
}

/// `int first = va_arg(ap, int); for (i = 0; i < n; i++) va_arg(ap,
/// double); long last = va_arg(ap, long);` as an unoptimised build leaves it:
/// the list in its object in the frame, the loop tested at its top. Where
/// `handed` is true the list's object is handed to a call too, as
/// `vprintf(format, ap)` is.
fn read_around_a_loop(handed: bool) -> (SsaFunction<MockTarget>, SsaVarId) {
    let mut built = Built::new(4);
    let count = built.argument(0, MockType::I32);
    let frame = built.argument(1, MockType::Ptr);
    let start = built.arglist(0);
    let object = built.object(0, frame, start);
    built.next(0, object, MockType::I32);
    let zero = built.number(0, 0);
    built.push(0, SsaOp::Jump { target: 1 });
    let counter = built.phi(1, MockType::I32);
    built.compare(1, counter, CmpKind::Lt, count, (2, 3));
    built.next(2, object, MockType::F64);
    let one = built.number(2, 1);
    let stepped = built.add(2, counter, one);
    built.push(2, SsaOp::Jump { target: 1 });
    built.next(3, object, MockType::I64);
    if handed {
        built.push(
            3,
            SsaOp::from(CallData::new(None, Callee::Direct(7), vec![object])),
        );
    }
    built.push(3, SsaOp::returns(None));
    built.close(1, counter, &[(zero, 0), (stepped, 2)]);
    (built.finish(), count)
}

/// **Reads before and after a counted loop run once, in order around it.**
/// The control: a list object handed to a call is read where this function
/// does not say.
#[test]
fn reads_around_a_counted_loop_run_once_in_order() {
    let (ir, count) = read_around_a_loop(false);
    let read = reads(&ir).expect("reads around a loop");
    assert_eq!(read.segments().len(), 3);
    assert_eq!(
        unnamed(&read, count, 2),
        Some(vec![
            MockType::I32,
            MockType::F64,
            MockType::F64,
            MockType::I64
        ])
    );
    assert!(reads(&read_around_a_loop(true).0).is_none(), "handed on");
}

/// `while (n--) va_arg(ap, int);`: the count itself counted down to none,
/// tested ahead of the read. Where `sentinel` is true the loop goes on while
/// what it read is not none instead, `while (va_arg(ap, int))`.
fn counted_down(sentinel: bool) -> (SsaFunction<MockTarget>, SsaVarId) {
    let mut built = Built::new(4);
    let count = built.argument(0, MockType::I32);
    let frame = built.argument(1, MockType::Ptr);
    let start = built.arglist(0);
    let object = built.object(0, frame, start);
    let zero = built.number(0, 0);
    built.push(0, SsaOp::Jump { target: 1 });
    let left = built.phi(1, MockType::I32);
    if sentinel {
        built.push(1, SsaOp::Jump { target: 2 });
    } else {
        built.compare(1, left, CmpKind::Ne, zero, (2, 3));
    }
    let value = built.next(2, object, MockType::I32);
    let less = built.number(2, -1);
    let stepped = built.add(2, left, less);
    if sentinel {
        built.compare(2, value, CmpKind::Ne, zero, (1, 3));
    } else {
        built.push(2, SsaOp::Jump { target: 1 });
    }
    built.push(3, SsaOp::returns(None));
    built.close(1, left, &[(count, 0), (stepped, 2)]);
    (built.finish(), count)
}

/// **A count counted down to none reads as many arguments as it counts.**
/// The control: a loop that ends on what it read reads as many as the
/// caller passes before the sentinel, which no count states.
#[test]
fn a_count_counted_down_reads_as_many_arguments_as_it_counts() {
    let (ir, count) = counted_down(false);
    let read = reads(&ir).expect("a count counted down");
    assert_eq!(unnamed(&read, count, 4), Some(vec![MockType::I32; 4]));
    assert!(reads(&counted_down(true).0).is_none(), "a sentinel");
}

/// `if (flag) va_arg(ap, int);` and a second `va_start`: the reads of one
/// call and not another, and a list read twice from its start.
#[test]
fn a_read_on_one_way_only_or_from_a_second_start_is_no_calls_reads() {
    let mut built = Built::new(3);
    let flag = built.argument(0, MockType::I32);
    let frame = built.argument(1, MockType::Ptr);
    let start = built.arglist(0);
    let object = built.object(0, frame, start);
    let zero = built.number(0, 0);
    built.compare(0, flag, CmpKind::Ne, zero, (1, 2));
    built.next(1, object, MockType::I32);
    built.push(1, SsaOp::Jump { target: 2 });
    built.push(2, SsaOp::returns(None));
    assert!(reads(&built.finish()).is_none(), "on one way");

    let mut built = Built::new(1);
    let frame = built.argument(0, MockType::Ptr);
    let start = built.arglist(0);
    let object = built.object(0, frame, start);
    built.next(0, object, MockType::I32);
    let again = built.arglist(0);
    built.push(
        0,
        SsaOp::StoreIndirect {
            addr: object,
            value: again,
            value_type: MockType::Ptr,
            access: AccessQualifiers::FLAT,
        },
    );
    built.next(0, object, MockType::I32);
    built.push(0, SsaOp::returns(None));
    assert!(reads(&built.finish()).is_none(), "a second start");
}

/// Two reads of a list held as a value, straight on: the second reads the
/// list the first moved, or where `again` is true the list the first read,
/// which reads the first argument twice rather than the second.
fn read_twice(again: bool) -> SsaFunction<MockTarget> {
    let mut built = Built::new(1);
    let start = built.arglist(0);
    let (_, moved) = built.step(0, start, MockType::I32);
    built.step(0, if again { start } else { moved }, MockType::I64);
    built.push(0, SsaOp::returns(None));
    built.finish()
}

/// **A list held as a value reads each argument from where the last read
/// left it.** The control: two reads of one place read one argument, and
/// state no order of two.
#[test]
fn a_list_held_as_a_value_reads_on_from_where_the_last_read_left_it() {
    let read = reads(&read_twice(false)).expect("straight reads");
    assert_eq!(
        read.unnamed(|_| None, 8),
        Some(vec![MockType::I32, MockType::I64])
    );
    assert!(reads(&read_twice(true)).is_none(), "one place twice");
}

/// **A block's runs in a counted loop follow where its tests stand.** A
/// loop tested at its top on the counter after its step runs its header as
/// many times as the count, and the block after the test one time fewer.
#[test]
fn a_blocks_runs_follow_where_its_loops_tests_stand() {
    // for (i = 0; i + 1 < n; i++) { block 2 }, tested at the top.
    let mut built = Built::new(4);
    let count = built.argument(0, MockType::I32);
    let zero = built.number(0, 0);
    built.push(0, SsaOp::Jump { target: 1 });
    let counter = built.phi(1, MockType::I32);
    let one = built.number(1, 1);
    let ahead = built.add(1, counter, one);
    built.compare(1, ahead, CmpKind::Lt, count, (2, 3));
    built.push(2, SsaOp::Jump { target: 1 });
    built.push(3, SsaOp::returns(None));
    built.close(1, counter, &[(zero, 0), (ahead, 2)]);
    let ir = built.finish();
    let runs = CountedRuns::of(&ir, MACHINE.ptr_size, &word);
    assert_eq!(
        runs,
        BTreeMap::from([
            (
                1,
                CountedRuns {
                    header: 1,
                    count,
                    bits: 32,
                    extra: 0,
                }
            ),
            (
                2,
                CountedRuns {
                    header: 1,
                    count,
                    bits: 32,
                    extra: -1,
                }
            ),
        ])
    );
}

/// What stands beside a list object in [`beside_the_object`].
#[derive(Clone, Copy)]
enum Beside {
    /// A local of its own, eight bytes on, written and read.
    Local,
    /// A word read four bytes before the object, reaching half of it.
    Overlapping,
    /// The object's own address, made again from the local's, handed to
    /// a call.
    Handed,
}

/// `double fsum(int n, ...)` as ARM's unoptimised build leaves its frame: the
/// list object at `frame - 24`, the sum a local of its own whose address
/// is made from the object's (`object + 8`), and one read of the list.
fn beside_the_object(beside: Beside) -> SsaFunction<MockTarget> {
    let mut built = Built::new(1);
    let frame = built.argument(0, MockType::Ptr);
    let start = built.arglist(0);
    let object = built.object(0, frame, start);
    let moved = |built: &mut Built, base: SsaVarId, offset: i64| {
        built.define(0, MockType::Ptr, |dest| SsaOp::PtrAdd {
            dest,
            base,
            index: None,
            stride: 1,
            offset,
            result_type: MockType::Ptr,
        })
    };
    let local = moved(&mut built, object, 8);
    let zero = built.number(0, 0);
    built.push(
        0,
        SsaOp::StoreIndirect {
            addr: local,
            value: zero,
            value_type: MockType::I32,
            access: AccessQualifiers::FLAT,
        },
    );
    built.next(0, object, MockType::I32);
    built.define(0, MockType::I32, |dest| SsaOp::LoadIndirect {
        dest,
        addr: local,
        value_type: MockType::I32,
        access: AccessQualifiers::FLAT,
    });
    match beside {
        Beside::Local => {}
        Beside::Overlapping => {
            let before = moved(&mut built, object, -4);
            built.define(0, MockType::I64, |dest| SsaOp::LoadIndirect {
                dest,
                addr: before,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            });
        }
        Beside::Handed => {
            let again = moved(&mut built, local, -8);
            built.push(
                0,
                SsaOp::from(CallData::new(None, Callee::Direct(7), vec![again])),
            );
        }
    }
    built.push(0, SsaOp::returns(None));
    built.finish()
}

/// **A list object is read through its own bytes alone.** A local whose
/// address is made from the object's is another object: writing and
/// reading it leaves the list's one read. The controls: a read reaching
/// half the object's bytes, or the object's own address made again and
/// handed to a call, may read or move the list, and nothing is read.
#[test]
fn a_list_object_is_read_through_its_own_bytes_alone() {
    let read = reads(&beside_the_object(Beside::Local)).expect("a local beside the list");
    assert_eq!(read.segments().len(), 1);
    assert_eq!(
        read.segments().first().map(|segment| segment.types.clone()),
        Some(vec![MockType::I32])
    );
    assert!(
        reads(&beside_the_object(Beside::Overlapping)).is_none(),
        "a read reaching the object"
    );
    assert!(
        reads(&beside_the_object(Beside::Handed)).is_none(),
        "the object's address handed on"
    );
}

//! Reads no execution of a function can fault on.
//!
//! A load is an effect of its own: it may fault, and whether it does is
//! something the program does at that row, which static execution reports and
//! a reader of the binary is owed. Where no execution of a load can fault, the
//! load is its result alone: one nothing reads reads nothing, and goes. That
//! holds for a read of the function's own frame, of the caller's word at its
//! entry or of the stack arguments the callers pass
//! ([`FunctionFacts::stack_arguments`]), of the first word of a symbol the
//! loader binds, of a cell the image
//! maps (at every address its index's bounds let it reach), and of a cell an
//! access before it already made on every way to it, with nothing between
//! that may change what is mapped ([`FaultlessReads::load`]). The memory pass
//! removes those nothing reads, and the moot-test pass takes all but the
//! image's as the values they are; every other read stays an effect for both,
//! as for dead-code elimination.

use std::sync::Arc;

use crate::{
    FunctionFacts,
    analysis::{
        budget::Unfinished,
        consts::Machine,
        context::AnalysisContext,
        everyway::{EveryWay, Made},
        frame::FrameAnchors,
        image::ImageData,
        memory::{IndirectLocation, MemoryLocation, MemoryLocator, MemoryOp},
        reach::IndexBounds,
    },
    ir::{SsaFunction, SsaOp, ops::AccessQualifiers},
    target::Target,
};

/// Why no execution of a read can fault ([`FaultlessReads::load`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Faultless {
    /// It reads the function's own frame, the caller's word at its entry, or
    /// the stack arguments the callers pass.
    Frame,
    /// It reads the first word of a symbol the host proves the loader binds
    /// ([`TargetSymbols::symbol_bound`](crate::target::TargetSymbols::symbol_bound)): storage mapped before the function ran.
    Bound,
    /// It reads `len` bytes at `address`, which the image maps: an indexed
    /// read at every address its index's bounds at the read let it reach.
    /// Removing such a read reports it ([`Target::record_image_read`]): the
    /// program still reads the cell there.
    Image {
        /// The address read, in the host's symbol space.
        address: u64,
        /// The bytes read.
        len: u64,
    },
    /// It reads a cell an access before it made on every way to it (a load
    /// or a store of the same bytes), with nothing between that may change
    /// what is mapped (a call, an operation whose effects are not modelled, a
    /// fence): that access did not fault, so neither can this read. A
    /// `va_list`'s count read again after each `va_arg`.
    Accessed,
}

/// Which loads of one function no execution can fault on, and why
/// ([`Self::load`]).
///
/// The frame's anchors are found at the first load asked about, the value
/// ranges that bound an index only at the first indexed read of the image,
/// and the cells accessed before each block only at the first read none of
/// the others answers.
pub struct FaultlessReads<'a, T: Target> {
    /// The function.
    ssa: &'a SsaFunction<T>,
    /// The target the function runs on: the pointer width addresses are
    /// read at, and the rules the memory it reads is located by.
    machine: Machine,
    /// The image, where the asker reads it; without one, no read is placed
    /// in it.
    image: Option<&'a dyn ImageData>,
    /// The frame's anchors once asked: `None` inside for a function with no
    /// entry stack pointer.
    anchors: Option<Option<Arc<FrameAnchors>>>,
    /// The bounds of the function's indices.
    bounds: IndexBounds<'a, T>,
    /// The cells accessed on every way into each block, once asked
    /// ([`Self::accessed_before`]).
    entered: Option<EveryWay<IndirectLocation>>,
}

impl<'a, T: Target> FaultlessReads<'a, T> {
    /// The faultless reads of `ssa`.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `image` - The image a read may be placed in; `None` places none
    ///   there ([`Faultless::Image`]).
    /// * `context` - The context the function is read in: its target
    ///   ([`AnalysisContext::machine`]), and an index's value ranges run in
    ///   it, its budget bounding them and its interrupt stopping them.
    #[must_use]
    pub fn new(
        ssa: &'a SsaFunction<T>,
        image: Option<&'a dyn ImageData>,
        context: AnalysisContext<'a>,
    ) -> Self {
        let machine = context.machine();
        Self {
            ssa,
            machine,
            image,
            anchors: None,
            bounds: IndexBounds::new(ssa, machine.ptr_size, context),
            entered: None,
        }
    }

    /// Why the value ranges an indexed read is placed by gave none, where
    /// they were asked and did not: their budget ran out, which a caller
    /// reports, or the interrupt stopped them. Either way no indexed read
    /// was placed in the image ([`Faultless::Image`]).
    #[must_use]
    pub fn unfinished(&self) -> Option<Unfinished> {
        self.bounds.unfinished()
    }

    /// Why no execution of `op`, row `instr` of `block`, can fault: `None`
    /// where one may, or where `op` is no plain load (a volatile or atomic
    /// read, one through another address space).
    ///
    /// # Arguments
    ///
    /// * `op` - The operation.
    /// * `block` / `instr` - Where it is.
    pub fn load(&mut self, op: &SsaOp<T>, block: usize, instr: usize) -> Option<Faultless> {
        let Some(MemoryOp::Load { location, .. }) =
            MemoryLocator::new(self.ssa, self.machine).classify(op, block, instr)
        else {
            return None;
        };
        self.located(&location, op, block, instr)
    }

    /// [`Self::load`] of a load whose location is already classified
    /// ([`MemoryLocator::classify`]) as `location`.
    ///
    /// # Arguments
    ///
    /// * `location` - What the load reads.
    /// * `op` - The load.
    /// * `block` / `instr` - Where it is.
    pub fn located(
        &mut self,
        location: &MemoryLocation<T>,
        op: &SsaOp<T>,
        block: usize,
        instr: usize,
    ) -> Option<Faultless> {
        let MemoryLocation::Indirect(cell) = location else {
            return None;
        };
        // A load of the cell's bytes as one value, scalar or vector: what it
        // reads is its result alone.
        if !matches!(
            op,
            SsaOp::LoadIndirect {
                access: AccessQualifiers {
                    address_space: None,
                    ..
                },
                ..
            } | SsaOp::VectorLoad {
                access: AccessQualifiers {
                    address_space: None,
                    ..
                },
                ..
            }
        ) {
            return None;
        }
        let (ssa, ptr_size) = (self.ssa, self.machine.ptr_size);
        let word_bits = i64::try_from(ptr_size.bytes())
            .unwrap_or(8)
            .saturating_mul(8);
        let anchors = self.anchors.get_or_insert_with(|| {
            ssa.entry_stack_pointer()
                .map(|pointer| FrameAnchors::kept(ssa, pointer, ptr_size))
        });
        // A cell of the frame, the return address's word, or the stack
        // arguments the callers pass ([`FunctionFacts::stack_arguments`]).
        let arguments = ssa.facts().stack_arguments().and_then(|area| area.bits());
        if anchors.as_ref().is_some_and(|anchors| {
            anchors.cell(location).is_some()
                || anchors.always_within(location, 0..word_bits)
                || arguments
                    .clone()
                    .is_some_and(|bits| anchors.always_within(location, bits))
        }) {
            return Some(Faultless::Frame);
        }
        if cell.bound_first_word(ssa, word_bits) {
            return Some(Faultless::Bound);
        }
        if let Some(image) = self.image {
            // An indexed read is placed where every address its index may
            // move it to is: a jump table's entry read at the dispatch's
            // guarded index.
            let index = cell
                .index
                .filter(|_| cell.base.is_absolute())
                .and_then(|index| self.bounds.at(index, block));
            if let Some((address, len)) = cell.placed_in_image(image, index) {
                return Some(Faultless::Image { address, len });
            }
        }
        self.accessed_before(cell, block, instr)
            .then_some(Faultless::Accessed)
    }

    /// Whether an access before row `instr` of `block` made `cell` on every
    /// way there, with nothing between that may change what is mapped
    /// ([`Self::step`]). Only a cell of known width is one an access is known
    /// to have made whole.
    fn accessed_before(&mut self, cell: &IndirectLocation, block: usize, instr: usize) -> bool {
        if !cell.must_alias(cell) {
            return false;
        }
        let locator = MemoryLocator::new(self.ssa, self.machine);
        let step = |op: &SsaOp<T>, block: usize, row: usize| Self::step(&locator, op, block, row);
        let ssa = self.ssa;
        self.entered
            .get_or_insert_with(|| EveryWay::of(ssa, step))
            .before(ssa, step, block, instr, cell)
    }

    /// What `op`, row `row` of `block`, does to the cells known accessed, as
    /// `locator` classifies it: a call, a type initializer, or an operation
    /// whose memory effects are not modelled (a system call, a fence that
    /// makes a page table's change take effect), each a barrier to memory SSA
    /// ([`MemoryOp::Barrier`], [`MemoryOp::Initializing`]) or a described call
    /// ([`MemoryOp::Accesses`]), may change what memory is mapped; a read or
    /// write through an address of a cell of known width made it, as it did
    /// not fault. A block or object operation, of several placed locations as
    /// a described call is, changes no mapping.
    fn step(
        locator: &MemoryLocator<'_, T>,
        op: &SsaOp<T>,
        block: usize,
        row: usize,
    ) -> Made<IndirectLocation> {
        match locator.classify(op, block, row) {
            Some(MemoryOp::Barrier { .. } | MemoryOp::Initializing { .. }) => Made::Cleared,
            Some(MemoryOp::Accesses { .. }) if op.as_call().is_some() => Made::Cleared,
            Some(access) => match access.location() {
                Some(MemoryLocation::Indirect(cell)) if cell.must_alias(cell) => Made::Key(*cell),
                _ => Made::Nothing,
            },
            None => Made::Nothing,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        analysis::{
            budget::{Budget, Exhaustion, Unfinished, WorkBudget},
            context::AnalysisContext,
            faultless::{Faultless, FaultlessReads},
            image::Mutability,
        },
        ir::{
            block::SsaBlock,
            function::SsaFunction,
            instruction::SsaInstruction,
            ops::{
                AccessMode, AccessQualifiers, CallAccess, CallData, CallEffects, CallLocation,
                CallMemory, CallTermination, Callee, Capture, CmpKind, SsaOp,
            },
            value::ConstValue,
            variable::{DefSite, SsaVarId, VariableOrigin, VariableRole},
        },
        testing::{BytesImage, MACHINE, MockTarget, MockType},
    };

    /// A read-only table of four words at `0x2000`, the image's one region.
    fn table_image() -> BytesImage {
        BytesImage::new().with_unread_span(0x2000, 0x10, Mutability::ReadOnly)
    }

    /// **An indexed read is placed in the image where its guard bounds it,
    /// and only where the ranges finished.** `if (i <u 4) x = table[i]`
    /// reads the table's four words, every one mapped: placed there. With no
    /// range round to spare beside a function of a hundred more values,
    /// nothing bounds `i`, the read is placed nowhere, and the reads say why.
    #[test]
    fn an_indexed_read_is_placed_where_its_guard_bounds_it() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 0);
        let index = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U32,
        );
        let mut define = |block, at, ty| {
            ssa.create_variable(VariableOrigin::Phi, 0, DefSite::instruction(block, at), ty)
        };
        let four = define(0, 0, MockType::U32);
        let table = define(0, 1, MockType::Ptr);
        let address = define(1, 0, MockType::Ptr);
        let value = define(1, 1, MockType::I32);
        let mut guard = SsaBlock::new(0);
        guard.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: four,
            value: ConstValue::U32(4),
        }));
        guard.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: table,
            value: ConstValue::Symbol(0x2000),
        }));
        // Values enough that the ranges take more steps than they may past
        // a limit of none.
        for at in 2..102 {
            let dest = ssa.create_variable(
                VariableOrigin::Phi,
                0,
                DefSite::instruction(0, at),
                MockType::U32,
            );
            guard.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                dest,
                value: ConstValue::U32(0),
            }));
        }
        guard.add_instruction(SsaInstruction::synthetic(SsaOp::BranchCmp {
            left: index,
            right: four,
            cmp: CmpKind::Lt,
            unsigned: true,
            true_target: 1,
            false_target: 2,
        }));
        let mut reading = SsaBlock::new(1);
        reading.add_instruction(SsaInstruction::synthetic(SsaOp::PtrAdd {
            dest: address,
            base: table,
            index: Some(index),
            stride: 4,
            offset: 0,
            result_type: MockType::Ptr,
        }));
        let load = SsaOp::LoadIndirect {
            dest: value,
            addr: address,
            value_type: MockType::I32,
            access: AccessQualifiers::FLAT,
        };
        reading.add_instruction(SsaInstruction::synthetic(load.clone()));
        reading.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(value))));
        let mut outside = SsaBlock::new(2);
        outside.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        for block in [guard, reading, outside] {
            ssa.add_block(block);
        }
        ssa.recompute_uses();
        let image = table_image();
        let placed = |budget: WorkBudget| {
            let mut reads = FaultlessReads::new(
                &ssa,
                Some(&image),
                AnalysisContext::new(MACHINE).with_budget(budget),
            );
            (reads.load(&load, 1, 1), reads.unfinished())
        };
        assert_eq!(
            placed(WorkBudget::DEFAULT),
            (
                Some(Faultless::Image {
                    address: 0x2000,
                    len: 16
                }),
                None
            )
        );
        assert_eq!(
            placed(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 0)),
            (
                None,
                Some(Unfinished::Exhausted(Exhaustion {
                    budget: Budget::RangeRounds,
                    limit: 0,
                    demand: 1,
                }))
            )
        );
    }

    /// `*address` as an `i32`, volatile or not.
    fn read(address: SsaVarId, volatile: bool) -> SsaOp<MockTarget> {
        SsaOp::LoadIndirect {
            dest: SsaVarId::from_index(9),
            addr: address,
            value_type: MockType::I32,
            access: AccessQualifiers {
                volatile,
                ..AccessQualifiers::FLAT
            },
        }
    }

    /// **A read of the frame cannot fault; a device read, or one through a
    /// pointer handed in, may.** The word at the entry stack pointer is the
    /// caller's, mapped before the function ran; the same read marked
    /// volatile is a device's, an effect whatever it reads; a read through an
    /// argument may fault, whatever the image holds, since no image is asked.
    #[test]
    fn a_frame_read_is_faultless_and_a_volatile_or_argument_read_is_not() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 0);
        let sp = ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ssa.variable_mut(sp) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let argument = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        let budget = WorkBudget::DEFAULT;
        let mut reads = FaultlessReads::new(
            &ssa,
            None,
            AnalysisContext::new(MACHINE).with_budget(budget),
        );
        assert_eq!(reads.load(&read(sp, false), 0, 0), Some(Faultless::Frame));
        assert_eq!(reads.load(&read(sp, true), 0, 0), None, "volatile");
        assert_eq!(
            reads.load(&read(argument, false), 0, 0),
            None,
            "an argument"
        );
    }

    /// **A cell read again is read without fault until something may change
    /// what is mapped.** `a = *p; b = *p` through an argument: the second read
    /// is of a cell the first made, and cannot fault; with a call between,
    /// described or not, which may unmap it, it may; a block copy between
    /// (`rep movsd` from one argument to another) maps nothing, and leaves it
    /// faultless; and a read of four bytes there says nothing of eight.
    #[test]
    fn a_read_of_a_cell_read_before_is_faultless_until_a_call() {
        let call = || CallData::new(None, Callee::Direct(7), Vec::new());
        let described = CallEffects {
            memory: CallMemory::Only(vec![CallAccess {
                location: CallLocation::Escaped,
                access: AccessMode::Read,
            }]),
            world: false,
            calls_back: false,
            captures: Capture::Nothing,
            result_into: None,
            termination: CallTermination::Returns,
            returns_twice: false,
            may_throw: false,
            reaches: Vec::new(),
        };
        let copy = |dest_addr: SsaVarId, src_addr: SsaVarId| SsaOp::CopyBlk {
            dest_addr,
            src_addr,
            size: SsaVarId::from_index(11),
            element_bytes: 4,
            backward: None,
            src_access: AccessQualifiers::FLAT,
            dest_access: AccessQualifiers::FLAT,
        };
        for (between, value_type, faultless) in [
            ("nothing", MockType::I32, true),
            ("a call", MockType::I32, false),
            ("a described call", MockType::I32, false),
            ("a block copy", MockType::I32, true),
            ("nothing", MockType::I64, false),
        ] {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(3, 0);
            let [pointer, dest, src] = [0u16, 1, 2].map(|index| {
                ssa.create_variable(
                    VariableOrigin::Argument(index),
                    0,
                    DefSite::entry(),
                    MockType::Ptr,
                )
            });
            let mut block = SsaBlock::new(0);
            block.add_instruction(SsaInstruction::synthetic(read(pointer, false)));
            let op = match between {
                "a call" => Some(call().into()),
                "a described call" => Some(call().with_effects(described.clone()).into()),
                "a block copy" => Some(copy(dest, src)),
                _ => None,
            };
            let at = 1 + usize::from(op.is_some());
            if let Some(op) = op {
                block.add_instruction(SsaInstruction::synthetic(op));
            }
            let again = SsaOp::LoadIndirect {
                dest: SsaVarId::from_index(10),
                addr: pointer,
                value_type,
                access: AccessQualifiers::FLAT,
            };
            block.add_instruction(SsaInstruction::synthetic(again.clone()));
            block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
            ssa.add_block(block);
            let budget = WorkBudget::DEFAULT;
            let mut reads = FaultlessReads::new(
                &ssa,
                None,
                AnalysisContext::new(MACHINE).with_budget(budget),
            );
            assert_eq!(
                reads.load(&again, 0, at),
                faultless.then_some(Faultless::Accessed),
                "{between} {value_type:?}"
            );
            assert_eq!(
                reads.load(&read(pointer, false), 0, 0),
                None,
                "the first read"
            );
        }
    }
}

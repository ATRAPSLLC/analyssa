//! What a static execution holds at once.
//!
//! An execution keeps a state for every path waiting to run and every place
//! a path has arrived at ([`crate::analysis::execution::ExecutionUsage`]).
//! States share what they have not changed since they parted: activations,
//! memory pages and their index, and the chain of decisions behind them. A
//! [`Tally`] walks the states held at one moment and counts each shared
//! allocation once, so what the execution holds is told apart from how many
//! states share it. [`Retention`] keeps the most of each it held at the
//! moments it was sampled.

use rustc_hash::FxHashSet;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// How many steps a static execution takes between the samples of what it
/// holds ([`Retention`]).
pub const SAMPLE_STEPS: usize = 1 << 18;

/// The most a static execution held at once, of each kind, as it was
/// sampled while it ran ([`Tally`]): each the greatest of the samples, not
/// necessarily taken at the same moment.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Retention {
    /// Paths waiting to run.
    pub paths: usize,
    /// Places a path arrived at, each holding the state last recorded there.
    pub arrivals: usize,
    /// States held: each waiting path's, each arrival's, and each a path
    /// keeps to find that it came back round to one it held before.
    pub states: usize,
    /// Activations, each counted once however many states share it.
    pub frames: usize,
    /// Indexes of memory pages, each counted once however many memories
    /// share it.
    pub page_indexes: usize,
    /// Chunks of those indexes, each holding the pages of 64 consecutive
    /// page numbers, each counted once however many indexes share it.
    pub page_chunks: usize,
    /// Memory pages, each counted once however many chunks share it.
    pub pages: usize,
    /// The cells those pages hold.
    pub cells: usize,
    /// Allocations the memories track, counted in each memory that tracks
    /// one: a memory keeps its own table of them.
    pub objects: usize,
    /// Decisions in the chains behind the states, each counted once however
    /// many chains share it.
    pub decisions: usize,
    /// Image reads the execution recorded inside loops.
    pub reads: usize,
}

impl Retention {
    /// The most of each kind either holds.
    #[must_use]
    pub fn peak(self, other: Self) -> Self {
        Self {
            paths: self.paths.max(other.paths),
            arrivals: self.arrivals.max(other.arrivals),
            states: self.states.max(other.states),
            frames: self.frames.max(other.frames),
            page_indexes: self.page_indexes.max(other.page_indexes),
            page_chunks: self.page_chunks.max(other.page_chunks),
            pages: self.pages.max(other.pages),
            cells: self.cells.max(other.cells),
            objects: self.objects.max(other.objects),
            decisions: self.decisions.max(other.decisions),
            reads: self.reads.max(other.reads),
        }
    }
}

/// Counts what the states an execution holds at one moment hold, each
/// shared allocation once.
#[derive(Debug, Default)]
pub struct Tally {
    /// The shared allocations counted so far, by address.
    seen: FxHashSet<usize>,
    /// What has been counted.
    pub held: Retention,
}

impl Tally {
    /// Whether the shared allocation at `pointer` is counted for the first
    /// time: `false` where a state walked before shares it.
    pub fn first<P: ?Sized>(&mut self, pointer: *const P) -> bool {
        self.seen.insert(pointer.cast::<()>().addr())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::{
            context::AnalysisContext,
            execution::{
                StaticExecution,
                memory::Memory,
                value::{Address, Root},
            },
        },
        ir::{
            CmpKind,
            function::{SsaDefSpec, SsaFunctionBuilder},
            value::ConstValue,
            variable::{DefSite, VariableOrigin},
        },
        pointer::PointerSize,
        testing::{MACHINE, MockTarget, MockType},
    };

    /// **What memories share is counted once.** A memory of 300 bytes holds
    /// three pages of 128, 128 and 44 cells under one index; a copy shares
    /// the index and its pages, so the two hold one index and three pages.
    /// A byte written in the copy copies the index and the one page it lies
    /// in: two indexes, four pages, the copied page's 128 cells more. The
    /// oracle is the page size, 128 bytes.
    #[test]
    fn what_memories_share_is_counted_once() {
        let at = |offset: i64| Address::new(Root::Symbol, offset, PointerSize::Bit64);
        let mut first = Memory::default();
        first.store_bytes(at(0), &[1; 300]);
        let mut second = first.clone();
        let tally = |memories: &[&Memory]| {
            let mut tally = Tally::default();
            for memory in memories {
                memory.tally(&mut tally);
            }
            tally.held
        };
        let held = tally(&[&first, &second]);
        assert_eq!((held.page_indexes, held.pages, held.cells), (1, 3, 300));
        second.store_bytes(at(0), &[2]);
        let held = tally(&[&first, &second]);
        assert_eq!((held.page_indexes, held.pages, held.cells), (2, 4, 428));
        first.store_bytes(at(1), &[3]);
        assert_eq!(tally(&[&first]).pages, 3);
    }

    /// **A write after a copy copies one chunk of the page index.** 256
    /// pages of 128 bytes lie in four chunks of 64 pages under one index; a
    /// copy written once more copies the index, the chunk the byte lies in
    /// and its page, and shares the other three chunks: two indexes, five
    /// chunks, 257 pages. The oracle is the chunk size, 64 pages.
    #[test]
    fn a_write_after_a_copy_copies_one_chunk_of_the_page_index() {
        let at = |offset: i64| Address::new(Root::Symbol, offset, PointerSize::Bit64);
        let mut first = Memory::default();
        first.store_bytes(at(0), &[1; 256 * 128]);
        let mut second = first.clone();
        second.store_bytes(at(200 * 128), &[2]);
        let mut tally = Tally::default();
        first.tally(&mut tally);
        second.tally(&mut tally);
        let held = tally.held;
        assert_eq!(
            (held.page_indexes, held.page_chunks, held.pages),
            (2, 5, 257)
        );
    }

    /// **Paths are recorded only where they can meet.** A branch on an
    /// argument nobody knows sends one path through two blocks each entered
    /// by one edge and the other through a third, both into a block with two
    /// edges into it, where the run returns the argument: only that block
    /// can hold a path another meets, so the run takes four snapshots of a
    /// path's state where recording each block entered took seven, one for
    /// each of the three blocks entered by one edge, and completes as it
    /// did.
    #[test]
    fn paths_are_recorded_only_where_they_can_meet() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let argument = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        builder
            .in_block(0, |block| {
                let zero = block.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(0))?;
                block.branch_cmp(argument, zero, CmpKind::Eq, false, 1, 4)
            })
            .and_then(|()| builder.in_block(1, |block| block.jump(2)))
            .and_then(|()| builder.in_block(2, |block| block.jump(3)))
            .and_then(|()| builder.in_block(4, |block| block.jump(3)))
            .and_then(|()| builder.in_block(3, |block| block.ret(Some(argument))))
            .unwrap_or_else(|error| panic!("{error:?}"));
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context).run();
        assert!(facts.is_complete(), "{:?}", facts.completion());
        assert_eq!(facts.usage().state_snapshots, 4, "{:?}", facts.usage());
    }

    /// **An execution reports the most paths it held waiting.** A branch on
    /// an argument nobody knows leaves both of its sides waiting to run,
    /// each holding a state; once both ran nothing waits, and the peak is
    /// two.
    #[test]
    fn an_execution_reports_the_most_paths_it_held_waiting() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let argument = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        builder
            .in_block(0, |block| {
                let zero = block.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(0))?;
                block.branch_cmp(argument, zero, CmpKind::Eq, false, 1, 2)
            })
            .and_then(|()| {
                builder.in_block(1, |block| {
                    let one =
                        block.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(1))?;
                    block.ret(Some(one))
                })
            })
            .and_then(|()| {
                builder.in_block(2, |block| {
                    let two =
                        block.const_value(SsaDefSpec::tmp(MockType::I32), ConstValue::I32(2))?;
                    block.ret(Some(two))
                })
            })
            .unwrap_or_else(|error| panic!("{error:?}"));
        let ssa = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let context = AnalysisContext::new(MACHINE);
        let facts = StaticExecution::new(&ssa, &context).run();
        let held = facts.usage().retention;
        assert_eq!(held.paths, 2, "{held:?}");
        assert!(held.states >= 2, "{held:?}");
        assert!(held.frames >= 1, "{held:?}");
    }
}

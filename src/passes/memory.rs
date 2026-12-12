//! Memory optimization pass - store-to-load forwarding, redundant load
//! elimination, and dead store elimination.
//!
//! Every rewrite here is gated on a Memory SSA alias *proof*
//! ([`MemoryLocation::must_alias`] / [`MemoryLocation::may_alias`]), never on
//! syntactic shape. That is what makes the pass safe on native code, where two
//! textually unrelated addresses routinely name one cell and one address
//! expression routinely names several.
//!
//! # Transforms
//!
//! - **Store-to-load forwarding.** A load whose location must-alias an earlier
//!   store's, with nothing in between that may-alias it, is replaced by the
//!   stored value. A load narrower than the store reads the stored value's
//!   bits at its place: the value narrowed where the two start together, a
//!   slice of it where the load reads a part further in (the high half of a
//!   doubleword, a word of a vector a structure store wrote). A load wider
//!   than any one store that two or more available stores tile exactly,
//!   through one base and contiguous, each holding a value of its own width,
//!   is their composition in the target's byte order (a word read back over
//!   four byte stores), where the byte order is stated.
//! - **Copies in parts rejoined.** Stores that put the parts loads read of
//!   one value stored whole back together at another place, every part once
//!   and nothing reading or writing those bytes between the first and the
//!   last, are one store of the value at the last: a record moved in two
//!   vector registers is the record stored again, whatever its type can be
//!   sliced into.
//! - **Redundant load elimination.** The same rule with an earlier *load* as
//!   the source: the second load is replaced by the first load's result.
//! - **Dead store elimination.** A store overwritten by a later must-aliasing
//!   store, with no possible read in between, is removed.
//! - **Silent stack stores.** A store into the stack (an address derived from
//!   the entry stack pointer) of the value just loaded from the cell, with
//!   nothing that may alias it written since, writes nothing and is removed:
//!   x86-64's stack probe `or qword [rsp], 0` loads a word of the frame it
//!   just allocated and stores it back, in line or in the loop allocating a
//!   large frame. Memory the function was handed stays written: a device
//!   register written back may act on it.
//! - **Image load folding.** A load of a cell the host's image reports
//!   read-only is replaced by the constant the image holds there. Memory SSA
//!   gives such a cell one version, [`MemoryDefSite::Image`], because a write
//!   to it faults and no execution continues past one - so this is
//!   store-to-load forwarding whose store is the image, and needs no proof
//!   about what ran before the function.
//! - **Frame-exit dead store elimination.** A store into the function's own
//!   frame (memory strictly below the stack pointer it was entered with, as the
//!   host declares through
//!   [`VariableRole::EntryStackPointer`](crate::ir::variable::VariableRole::EntryStackPointer))
//!   that nothing can observe before the function leaves is removed. The
//!   caller cannot reach that memory once the function returns, so the only
//!   possible readers are the function's own accesses, and an unread write to
//!   it is a callee-saved register save, a spill nothing reloads, or an
//!   initialisation the program overwrites. The same solve tracks the cells
//!   at or above that pointer a store writes - the stack arguments, the
//!   return address, the caller's frame - as the memory that outlives the
//!   function: live wherever it leaves, by a return or a throw, and read by
//!   any access that may name them, so only an overwrite before it leaves
//!   ends one. A call's own argument bytes are such an overwrite where they
//!   reach that high: an Arm `_start` pushes `stack_end` into the word it
//!   popped `argc` from, and the call passing it owns the word. The stack
//!   arguments the host states the callers pass
//!   ([`FunctionFacts::stack_arguments`]) are the function's own instead:
//!   no caller reads its callee's parameters back, so a store into a
//!   parameter's slot is dead where only the function's leaving follows it,
//!   unless a tail call hands the slot on.
//!
//! # Scope
//!
//! Forwarding and redundant-load elimination reach **across blocks**: a load
//! can be served by a store in a dominating block, read out of Memory SSA's
//! block-entry version. Overwrite-based dead store elimination is
//! deliberately **block-local** - proving a store overwritten across a merge
//! would need every path to overwrite it. Frame-exit elimination is the one
//! cross-block form: one backward liveness solve over the frame's cells, and
//! the caller's, covers every path from every store. Any load, read-write or
//! barrier on a path that may alias the cell keeps it, a block whose
//! continuation is not fully known (an unresolved indirect branch, a handler
//! end, a missing terminator) keeps it, and only a must-aliasing overwrite or
//! a real exit ends a path.
//!
//! # Exceptions
//!
//! A throw from any block of a protected region continues at the region's
//! handlers, not only a throw from the block that guards it. Both forms of dead
//! store elimination treat every instruction that may throw inside a protected
//! region as a path to those handlers: an overwrite that a fault can pre-empt
//! does not kill the store before it, and a handler that reads a frame cell
//! keeps every write to it the region can fault after. An exception a callee
//! raises, or a throw, may also leave the function for the caller it unwinds
//! to ([`SsaOp::may_unwind`]), so both forms treat such a call as an exit at
//! which all memory but the function's own frame is live. A fault is no such
//! exit: whether one reaches the caller is the runtime's to say, and like a
//! signal handler's read (below) it is not modelled.
//!
//! # Barriers
//!
//! Calls, fences, atomics, volatile accesses, and opaque native operations
//! classify to a barrier or an `Unknown` location. Both invalidate the whole
//! availability map and every pending dead-store candidate, so no value is
//! carried across an operation whose memory effect is not modelled.
//!
//! # What this does not model
//!
//! Removing a store is safe against anything *in-process*: a call is a barrier,
//! so a callee can never observe a store this pass removed, and a store is only
//! removed once it is proven overwritten before any read, or proven to be a
//! frame cell nothing reads before the function leaves. It is not
//! safe against a concurrent observer of a non-atomic, non-volatile cell - a
//! racing thread or a signal handler could read the intermediate value. That is
//! the same latitude an optimizing compiler takes, and the reason atomics,
//! volatile accesses, and fences are all barriers here.
//!
//! # Faults
//!
//! Removing an access changes *where* a memory fault would be raised, though
//! not whether one is. Forwarding a load past a must-aliasing store cannot
//! introduce a fault: the store already proved the address writable. Dead store
//! elimination drops a write whose address is proven written again later on the
//! same straight-line path, so the surviving store faults where the removed one
//! would have. Frame-exit elimination drops a write into the function's own
//! frame with nothing after it to fault in its place; a fault there is a stack
//! overflow, which this pass does not preserve.

use std::{cmp::Reverse, collections::BTreeSet, iter, sync::Arc};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    BitSet, FunctionFacts, Result,
    analysis::{
        address::AddressWalk,
        cfg::SsaCfg,
        context::AnalysisContext,
        exceptions::FunctionRoots,
        faultless::{Faultless, FaultlessReads},
        frame::{CellKey, FrameAnchors},
        image::{ImageData, ImageRead},
        memory::{
            IndirectLocation, MemoryDefSite, MemoryLocation, MemoryLocator, MemoryOp, MemorySsa,
        },
        pointsto::Footprint,
    },
    budget::{Allowance, Budget, Exhaustion, Unfinished},
    events::EventKind,
    graph::{NodeId, algorithms::DominatorTree},
    interrupt::{Interrupted, Probe},
    ir::{
        function::{Restating, SsaEditOptions, SsaEditor, SsaFunction},
        instruction::{InstrId, InstructionRole, SsaInstruction},
        ops::{
            AccessMode, AccessQualifiers, CallInputKey, SsaEffectKind, SsaOp, VectorMaskMode,
            VectorPackKind, VectorSegmentLayout,
        },
        phi::PhiOperand,
        value::ConstValue,
        variable::SsaVarId,
    },
    passes::promotion::CellPromotion,
    pointer::PointerSize,
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::{Endianness, Target, TargetTypes, VectorLaneKind, VectorShape},
};

/// One stored value of a load several stores tile.
#[derive(Debug, Clone, Copy)]
struct Piece {
    /// The value the store wrote.
    value: SsaVarId,
    /// The bit of the load its lowest bit lands on.
    shift: u32,
    /// The width the store wrote.
    width: u32,
}

/// A rewrite the analysis proved safe, applied in one editor session.
enum Rewrite<T: Target> {
    /// Replace every use of `redundant` with `available`, then nop the
    /// instruction at `(block, instr)` that defined it.
    Forward {
        /// Value produced by the redundant access.
        redundant: SsaVarId,
        /// The type the redundant access read, when the function states it:
        /// what the available value is reinterpreted as where its own type
        /// differs.
        read_type: Option<T::Type>,
        /// Value already holding that memory's contents.
        available: SsaVarId,
        /// Block of the access to remove.
        block: usize,
        /// Instruction index of the access to remove.
        instr: usize,
    },
    /// Remove the dead store at `(block, instr)`.
    DeadStore {
        /// Block of the store to remove.
        block: usize,
        /// Instruction index of the store to remove.
        instr: usize,
    },
    /// Remove the load at `(block, instr)`: nothing reads its result, and it
    /// reads a cell the image places, so it cannot fault either.
    ///
    /// The read is reported as a fold's is ([`Target::record_image_read`]):
    /// the program still reads the cell there, and a host recovering which
    /// objects its code touches counts the read with or without the load.
    DeadImageLoad {
        /// Block of the load to remove.
        block: usize,
        /// Instruction index of the load to remove.
        instr: usize,
        /// The address it reads, in the host's symbol space.
        address: u64,
        /// How many bytes it reads.
        len: u64,
        /// The type the bytes are read as: the load's own, or the pointer a
        /// cell the image proves holds an address is, as a fold of it reads it.
        read_type: T::Type,
    },
    /// Replace the load at `(block, instr)` by the value the stores it reads
    /// from compose: several narrower stores tile the bytes it reads exactly,
    /// and each piece is placed at its bits and the whole read as the load's
    /// type.
    Compose {
        /// The load's result, which the composition now defines.
        dest: SsaVarId,
        /// The type the load reads.
        read_type: T::Type,
        /// The load's width in bits.
        bits: u32,
        /// Each stored value, where it lands in the load.
        pieces: Vec<Piece>,
        /// Block of the load.
        block: usize,
        /// Instruction index of the load.
        instr: usize,
    },
    /// Replace the load at `(block, instr)` by the part of one wider stored
    /// value it reads: `bits` from bit `from` of `value`, a lane of a vector
    /// or the shifted bits of an integer.
    Slice {
        /// The load's result, which the slice now defines.
        dest: SsaVarId,
        /// The type the load reads.
        read_type: T::Type,
        /// The stored value the load reads part of.
        value: SsaVarId,
        /// Whether the load reads from where the value was stored whole, so
        /// the host keeps the value there ([`SsaEditor::note_whole`]).
        at_start: bool,
        /// The bit of the value the load's lowest bit is.
        from: u32,
        /// The load's width in bits.
        bits: u32,
        /// Block of the load.
        block: usize,
        /// Instruction index of the load.
        instr: usize,
    },
    /// Remove the load at `(block, instr)`: nothing reads its result, and no
    /// execution of it can fault ([`FaultlessReads`]) where nothing need be
    /// reported of it: it reads the function's own frame or the caller's word
    /// at its entry, the first word of a symbol the host proves the loader
    /// binds, or a cell an access before it already made.
    DeadLoad {
        /// Block of the load to remove.
        block: usize,
        /// Instruction index of the load to remove.
        instr: usize,
    },
    /// Replace the stores at `stores` of `block`, which put the parts of one
    /// stored value back together at another place, by one store of the
    /// value at the last of them: a record copied in two vector moves.
    Rejoin {
        /// The value the parts are of.
        value: SsaVarId,
        /// The address the part at the value's start is stored at.
        addr: SsaVarId,
        /// How that part is stored.
        access: AccessQualifiers,
        /// Block of the stores.
        block: usize,
        /// Instruction index of each store of a part, in block order; the
        /// last becomes the store of the value.
        stores: Vec<usize>,
    },
}

/// A load of read-only image data, and the constants its bytes hold.
struct Fold<T: Target> {
    /// Each value the load defines and the constant that now defines it, the
    /// first in the load's place: one for a load or a broadcast, one per
    /// segment for a segment load.
    values: Vec<(SsaVarId, ConstValue<T>)>,
    /// The type the destination takes, when the constant is an address the
    /// load read as an integer (see [`ImageData::address_at`]).
    dest_type: Option<T::Type>,
    /// The address the load read.
    address: u64,
    /// How many bytes it read.
    len: u64,
    /// The type it read them as.
    read_type: T::Type,
    /// Block of the load.
    block: usize,
    /// Instruction index of the load.
    instr: usize,
}

/// The values the load `read` makes of the image's `bytes` at `address`, the
/// type it reads them as, and the type its destination takes where the image
/// proves a pointer-wide cell holds an address.
type ImageValues<T> = (
    Vec<(SsaVarId, ConstValue<T>)>,
    <T as TargetTypes>::Type,
    Option<<T as TargetTypes>::Type>,
);

/// A masked read of the image whose mask, and what its inactive lanes keep,
/// are known constants: each lane the mask enables comes from the image, and
/// every other lane is the passthrough's, or zero.
struct MaskedRead {
    /// Whether each lane is enabled, lane 0 first.
    enabled: Vec<bool>,
    /// The bytes every lane holds where the mask disables it: the
    /// passthrough's, or zeros, in the image's byte order.
    inactive: Vec<u8>,
    /// The bytes of one lane.
    lane_bytes: usize,
}

impl MaskedRead {
    /// The read a masked access of `vector_type` makes under the constant
    /// `mask`, inactive lanes keeping the constant `passthrough` where `mode`
    /// merges and zero where it zeroes; `None` where either is unknown, or
    /// the lanes are no whole bytes.
    ///
    /// The mask is one bit per lane, bit `i` governing lane `i` (an AVX-512
    /// opmask), or a vector of the access's lanes, each nonzero where active
    /// (an SVE predicate).
    fn of<T: Target>(
        ssa: &SsaFunction<T>,
        mask: SsaVarId,
        passthrough: Option<SsaVarId>,
        mode: VectorMaskMode,
        vector_type: &T::Type,
        order: Endianness,
        context: &AnalysisContext<'_>,
    ) -> Option<Self> {
        let shape = T::vector_shape(vector_type)?;
        if shape.lane_bits % 8 != 0 {
            return None;
        }
        let lane_bytes = usize::try_from(shape.lane_bits / 8).ok()?;
        let lanes = usize::try_from(shape.lane_count).ok()?;
        let constant = |var: SsaVarId| match ssa.get_definition(var)? {
            SsaOp::Const { value, .. } => Some(value.clone()),
            _ => None,
        };
        let enabled: Vec<bool> = match constant(mask)? {
            ConstValue::Vector(predicate) => {
                if usize::try_from(predicate.lanes()).ok()? != lanes {
                    return None;
                }
                predicate.lane_values().map(|lane| lane != 0).collect()
            }
            bits => {
                let (pattern, width) = bits.integer_pattern(context.machine().ptr_size)?;
                (0..lanes)
                    .map(|lane| {
                        let lane = u32::try_from(lane).ok()?;
                        Some(lane < width && pattern >> lane & 1 == 1)
                    })
                    .collect::<Option<_>>()?
            }
        };
        let inactive = match (mode, passthrough) {
            (VectorMaskMode::Zero, _) => vec![0; lanes.checked_mul(lane_bytes)?],
            (VectorMaskMode::Merge, Some(passthrough)) => {
                constant(passthrough)?.to_bytes(order, context.machine().ptr_size)?
            }
            (VectorMaskMode::Merge, None) => return None,
        };
        (inactive.len() == lanes.checked_mul(lane_bytes)?).then_some(Self {
            enabled,
            inactive,
            lane_bytes,
        })
    }

    /// The bytes of the vector the read leaves, from the image's `bytes`: an
    /// enabled lane is the lane at its own place in them, or, where the read
    /// `expands`, the next of the elements laid out one after another.
    fn compose(&self, bytes: &[u8], expands: bool) -> Option<Vec<u8>> {
        let mut composed = Vec::with_capacity(self.inactive.len());
        let mut next = 0usize;
        for (lane, &enabled) in self.enabled.iter().enumerate() {
            let at = lane.checked_mul(self.lane_bytes)?;
            let source = if !enabled {
                self.inactive.get(at..at.checked_add(self.lane_bytes)?)?
            } else if expands {
                let from = next.checked_mul(self.lane_bytes)?;
                next = next.checked_add(1)?;
                bytes.get(from..from.checked_add(self.lane_bytes)?)?
            } else {
                bytes.get(at..at.checked_add(self.lane_bytes)?)?
            };
            composed.extend_from_slice(source);
        }
        Some(composed)
    }
}

/// The results of the loads nothing reads that cannot fault
/// ([`FaultlessReads`]), which the pass removes: a load of the function's own
/// frame or the caller's word at its entry, of a cell the image places, of the
/// first word of a symbol the loader binds, or of a cell an access before it
/// already made.
///
/// # Arguments
///
/// * `ssa` - The SSA function being analyzed.
/// * `mem_ssa` - Its memory, built under `context`.
/// * `context` - The analysis context the pass runs under.
///
/// # Returns
///
/// The loads, and why an analysis they are judged by gave no answer, where
/// one did not: Memory SSA, which leaves none, or the value ranges an indexed
/// cell is placed by, which leave out the indexed loads the image places.
#[must_use]
pub fn unread_loads<T: Target>(
    ssa: &SsaFunction<T>,
    mem_ssa: &MemorySsa<T>,
    context: &AnalysisContext<'_>,
) -> (BTreeSet<SsaVarId>, Option<Unfinished>) {
    if let Some(unfinished) = mem_ssa.unfinished() {
        return (BTreeSet::new(), Some(unfinished));
    }
    let (dead, unfinished) = MemoryPlanner::new(ssa, mem_ssa, context)
        .dead_image_loads(&FxHashSet::default(), &FxHashSet::default());
    let loads = dead
        .iter()
        .filter_map(|rewrite| match rewrite {
            Rewrite::DeadLoad { block, instr } | Rewrite::DeadImageLoad { block, instr, .. } => ssa
                .block(*block)
                .and_then(|body| body.instructions().get(*instr))
                .and_then(|instruction| instruction.op().dest()),
            _ => None,
        })
        .collect();
    (loads, unfinished)
}

/// The stores into the function's own frame that nothing observes before the
/// function leaves, and those into the caller's memory above it that the
/// function overwrites before it leaves: the ones the pass removes at frame
/// exit, by identity. Empty where the host declared no entry stack pointer or
/// Memory SSA ran out of budget.
///
/// # Arguments
///
/// * `ssa` - The SSA function being analyzed.
/// * `mem_ssa` - Its memory, built under `context`.
/// * `context` - The analysis context the pass runs under.
#[must_use]
pub fn dead_frame_stores<T: Target>(
    ssa: &SsaFunction<T>,
    mem_ssa: &MemorySsa<T>,
    context: &AnalysisContext<'_>,
) -> BTreeSet<InstrId> {
    if mem_ssa.unfinished().is_some() {
        return BTreeSet::new();
    }
    let graph = SsaCfg::from_ssa(ssa);
    let mut rewrites = Vec::new();
    MemoryPlanner::new(ssa, mem_ssa, context).frame_exit_dead_stores(&graph, &mut rewrites);
    rewrites
        .iter()
        .filter_map(|rewrite| match rewrite {
            Rewrite::DeadStore { block, instr } => ssa
                .block(*block)
                .and_then(|body| body.instructions().get(*instr))
                .and_then(SsaInstruction::id),
            _ => None,
        })
        .collect()
}

/// The planning of the rewrites over one function: the function, its Memory
/// SSA, its classified memory operations by position, and the context the
/// pass runs under.
struct MemoryPlanner<'a, T: Target> {
    /// The function planned on.
    ssa: &'a SsaFunction<T>,
    /// Its Memory SSA, which classifies every memory operation.
    mem_ssa: &'a MemorySsa<T>,
    /// The classified memory operations, by `(block, instr)`.
    by_position: FxHashMap<(usize, usize), &'a MemoryOp<T>>,
    /// The machine, image and budget the pass runs under.
    context: &'a AnalysisContext<'a>,
}

impl<'a, T: Target> MemoryPlanner<'a, T> {
    /// Plans over `ssa`, whose Memory SSA is `mem_ssa`, under `context`.
    fn new(
        ssa: &'a SsaFunction<T>,
        mem_ssa: &'a MemorySsa<T>,
        context: &'a AnalysisContext<'a>,
    ) -> Self {
        let by_position = mem_ssa
            .operations()
            .iter()
            .map(|op| ((op.block(), op.instr()), op))
            .collect();
        Self {
            ssa,
            mem_ssa,
            by_position,
            context,
        }
    }

    /// Plans a fold for every load of read-only image data whose bytes the image
    /// serves and whose type a constant can state.
    ///
    /// A load qualifies when Memory SSA reports its location immutable - which it
    /// only does for an absolute, whole-byte, unindexed access the image places in
    /// a read-only region. A scalar or a whole vector reads its type's bytes; a
    /// broadcast reads one element and splats it; a segment load reads its
    /// segments and deinterleaves them, one value each; a masked load, or an
    /// expanding one, under a constant mask reads the lanes the mask enables and
    /// keeps the passthrough, or zero, in the others ([`MaskedRead`]). The bytes
    /// are decoded in
    /// the image's byte order. Folding stops at the
    /// [`ImageBytes`](Budget::ImageBytes) budget, which is then returned.
    ///
    /// # Arguments
    ///
    fn image_folds(&self, spent: &mut usize) -> (Vec<Fold<T>>, Option<Exhaustion>) {
        let Some(image) = self.context.image() else {
            return (Vec::new(), None);
        };
        let mut folds = Vec::new();
        for op in self.mem_ssa.operations() {
            let location = match op {
                MemoryOp::Load { location, .. } | MemoryOp::Read { location, .. } => location,
                _ => continue,
            };
            let MemoryLocation::Indirect(cell) = location else {
                continue;
            };
            if !self.mem_ssa.is_immutable(location) {
                continue;
            }
            let (block, instr) = (op.block(), op.instr());
            let Some(read) = self
                .ssa
                .block(block)
                .and_then(|body| body.instructions().get(instr))
                .map(|instruction| instruction.op())
            else {
                continue;
            };
            let Some((address, extent)) = cell.image_extent(image, None) else {
                continue;
            };
            let Ok(len) = usize::try_from(extent) else {
                continue;
            };
            let Some(bytes) = image.bytes(address, len) else {
                continue;
            };
            let Some((values, read_type, dest_type)) =
                self.image_values(read, &bytes, address, extent, image)
            else {
                continue;
            };
            *spent = spent.saturating_add(len);
            if let Some(exhaustion) = self.context.budget().check(Budget::ImageBytes, *spent) {
                return (folds, Some(exhaustion));
            }
            folds.push(Fold {
                values,
                read_type,
                dest_type,
                address,
                len: extent,
                block,
                instr,
            });
        }
        (folds, None)
    }

    /// What `read` makes of the image's `bytes`: see [`MemoryPlanner::image_folds`].
    fn image_values(
        &self,
        read: &SsaOp<T>,
        bytes: &[u8],
        address: u64,
        extent: u64,
        image: &dyn ImageData,
    ) -> Option<ImageValues<T>> {
        let order = image.endianness();
        match read {
            SsaOp::LoadIndirect {
                dest, value_type, ..
            } => {
                // A cell the host proves holds an address folds to the location it
                // names. Its width must be the pointer's, which is also what makes
                // the named symbol mean the address and not a slice of it.
                let pointer = (u64::try_from(self.context.machine().ptr_size.bytes()).ok()
                    == Some(extent))
                .then(|| image.address_at(address, extent))
                .flatten()
                .and_then(|named| {
                    Some((
                        T::symbol_at(named)?,
                        u32::try_from(extent).ok().and_then(T::pointer_type),
                    ))
                });
                let (value, dest_type) = match pointer {
                    Some((symbol, pointer_type)) => (
                        ConstValue::Symbol(symbol),
                        pointer_type.filter(|pointer_type| pointer_type != value_type),
                    ),
                    None => (
                        ConstValue::from_typed_bytes(bytes, value_type, order)?,
                        None,
                    ),
                };
                let read_type = dest_type.clone().unwrap_or_else(|| value_type.clone());
                Some((vec![(*dest, value)], read_type, dest_type))
            }
            SsaOp::VectorLoad {
                dest, vector_type, ..
            } => Some((
                vec![(
                    *dest,
                    ConstValue::from_typed_bytes(bytes, vector_type, order)?,
                )],
                vector_type.clone(),
                None,
            )),
            SsaOp::VectorBroadcastLoad {
                dest, vector_type, ..
            } => {
                let shape = T::vector_shape(vector_type)?;
                let lanes = usize::try_from(shape.lane_count).ok()?;
                let splat: Vec<u8> = bytes
                    .iter()
                    .copied()
                    .cycle()
                    .take(bytes.len().checked_mul(lanes)?)
                    .collect();
                Some((
                    vec![(
                        *dest,
                        ConstValue::from_typed_bytes(&splat, vector_type, order)?,
                    )],
                    vector_type.clone(),
                    None,
                ))
            }
            SsaOp::VectorSegmentLoad {
                dests,
                vector_type,
                segments,
                layout,
                mask: None,
                ..
            } => {
                let shape = T::vector_shape(vector_type)?;
                let lane = usize::try_from(shape.lane_bits.checked_div(8)?).ok()?;
                let (lanes, count) = (
                    usize::try_from(shape.lane_count).ok()?,
                    usize::try_from(*segments).ok()?,
                );
                let values = (0..count)
                    .zip(dests)
                    .map(|(segment, dest)| {
                        let gathered = (0..lanes)
                            .map(|index| {
                                let element = match layout {
                                    VectorSegmentLayout::Interleaved => {
                                        index.checked_mul(count)?.checked_add(segment)?
                                    }
                                    VectorSegmentLayout::Consecutive => {
                                        segment.checked_mul(lanes)?.checked_add(index)?
                                    }
                                };
                                let at = element.checked_mul(lane)?;
                                bytes.get(at..at.checked_add(lane)?)
                            })
                            .collect::<Option<Vec<&[u8]>>>()?
                            .concat();
                        Some((
                            *dest,
                            ConstValue::from_typed_bytes(&gathered, vector_type, order)?,
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?;
                (values.len() == dests.len()).then(|| (values, vector_type.clone(), None))
            }
            SsaOp::VectorMaskedLoad {
                dest,
                mask,
                passthrough,
                vector_type,
                mode,
                ..
            } => {
                let read = MaskedRead::of(
                    self.ssa,
                    *mask,
                    *passthrough,
                    *mode,
                    vector_type,
                    order,
                    self.context,
                )?;
                let lanes = read.compose(bytes, false)?;
                Some((
                    vec![(
                        *dest,
                        ConstValue::from_typed_bytes(&lanes, vector_type, order)?,
                    )],
                    vector_type.clone(),
                    None,
                ))
            }
            SsaOp::VectorPackLoad {
                dest,
                mask,
                passthrough,
                vector_type,
                element_bits,
                kind: VectorPackKind::Expand,
                mode,
                ..
            } => {
                let read = MaskedRead::of(
                    self.ssa,
                    *mask,
                    *passthrough,
                    *mode,
                    vector_type,
                    order,
                    self.context,
                )?;
                if read.lane_bytes.checked_mul(8) != usize::try_from(*element_bits).ok() {
                    return None;
                }
                let lanes = read.compose(bytes, true)?;
                Some((
                    vec![(
                        *dest,
                        ConstValue::from_typed_bytes(&lanes, vector_type, order)?,
                    )],
                    vector_type.clone(),
                    None,
                ))
            }
            _ => None,
        }
    }

    /// Plans the removal of every load nothing reads whose cell the image places,
    /// the frame holds, or a symbol the host proves bound begins.
    ///
    /// A load is kept when its result is dead only because it may fault, and a
    /// cell the image places cannot: the loader maps it. Neither can the first
    /// word of an import the loader must bind ([`TargetSymbols::symbol_bound`](crate::target::TargetSymbols::symbol_bound)), whose
    /// storage it mapped before the function ran: a function that never returns
    /// loads `__stack_chk_guard` for a canary no check reads. Kept, a dead load held
    /// up the branch it sat under - `uidget`'s `if (reg_4 == *(0x250b0)) { }`,
    /// whose arm read a cell of `.bss` for a result the function does not return.
    /// An indexed cell is placed where the image places every byte the index's
    /// bounds at the load let it read: the entry a dispatch reads from its
    /// table, at the index its guard bounds, once a switch on the index
    /// replaced the jump the entry computed. Which loads cannot fault is
    /// [`FaultlessReads`]' to say, for this pass and the moot-test pass alike.
    ///
    /// # Arguments
    ///
    /// * `rewritten` - Positions another rewrite or fold already takes.
    /// * `forwarded` - Values another rewrite hands a load's readers, which are
    ///   read once it applies: a load nothing reads yet stays when a later load of
    ///   the same cell is forwarded its result.
    ///
    /// # Returns
    ///
    /// The removals, and why the value ranges an indexed cell is placed by
    /// gave none, where they did not ([`FaultlessReads::unfinished`]): no
    /// indexed load is then removed for the image placing it.
    fn dead_image_loads(
        &self,
        rewritten: &FxHashSet<(usize, usize)>,
        forwarded: &FxHashSet<SsaVarId>,
    ) -> (Vec<Rewrite<T>>, Option<Unfinished>) {
        let image = self.context.image();
        let ptr_size = self.context.machine().ptr_size;
        let mut read: FxHashSet<SsaVarId> = forwarded.clone();
        for block in self.ssa.blocks() {
            for phi in block.phi_nodes() {
                read.extend(phi.operands().iter().map(PhiOperand::value));
            }
            for instruction in block.instructions() {
                read.extend(instruction.op().uses());
            }
        }
        let mut dead = Vec::new();
        let mut faultless = FaultlessReads::new(self.ssa, image, *self.context);
        for op in self.mem_ssa.operations() {
            let MemoryOp::Load {
                location,
                dest,
                block,
                instr,
            } = op
            else {
                continue;
            };
            if read.contains(dest) || rewritten.contains(&(*block, *instr)) {
                continue;
            }
            let Some(load) = self
                .ssa
                .block(*block)
                .and_then(|body| body.instructions().get(*instr))
                .map(SsaInstruction::op)
            else {
                continue;
            };
            let (block, instr) = (*block, *instr);
            dead.push(match faultless.located(location, load, block, instr) {
                Some(Faultless::Frame | Faultless::Bound | Faultless::Accessed) => {
                    Rewrite::DeadLoad { block, instr }
                }
                Some(Faultless::Image { address, len }) => {
                    let value_type = match load {
                        SsaOp::LoadIndirect { value_type, .. }
                        | SsaOp::VectorLoad {
                            vector_type: value_type,
                            ..
                        } => value_type,
                        _ => continue,
                    };
                    let pointer = (u64::try_from(ptr_size.bytes()).ok() == Some(len))
                        .then(|| image.and_then(|image| image.address_at(address, len)))
                        .flatten()
                        .and_then(|_| T::pointer_type(u32::try_from(len).ok()?));
                    Rewrite::DeadImageLoad {
                        block,
                        instr,
                        address,
                        len,
                        read_type: pointer.unwrap_or_else(|| value_type.clone()),
                    }
                }
                None => continue,
            });
        }
        (dead, faultless.unfinished())
    }

    /// Walks every block and returns the rewrites the alias model proves safe.
    ///
    /// Plans each block independently ([`Self::block`]), reading what each
    /// instruction does to memory from the operations indexed by position.
    /// Cross-block forwarding is not lost by this per-block split: a value
    /// reaching a block from a dominating store or load is recovered by
    /// [`Self::seed_from_dominator`].
    ///
    /// # Returns
    ///
    /// Every proven-safe [`Rewrite`], in block-then-instruction order.
    fn rewrites(&self) -> Vec<Rewrite<T>> {
        let order = self.context.machine().byte_order;

        let graph = SsaCfg::from_ssa(self.ssa);
        let dominators = graph.dominators();
        let anchors = self
            .ssa
            .entry_stack_pointer()
            .map(|entry| FrameAnchors::kept(self.ssa, entry, self.context.machine().ptr_size));
        let loaded = LoadedVersions::of(self.mem_ssa, &dominators, anchors.as_deref());
        let mut rewrites = Vec::new();
        for block_idx in 0..self.ssa.block_count() {
            self.block(graph.roots(), &loaded, (block_idx, order), &mut rewrites);
        }
        self.frame_exit_dead_stores(&graph, &mut rewrites);
        // A rejoined copy writes every part at its last store, so a part whose
        // own store is dead would be written again: such a copy stays in parts.
        let dead: FxHashSet<(usize, usize)> = rewrites
            .iter()
            .filter_map(|rewrite| match rewrite {
                Rewrite::DeadStore { block, instr } => Some((*block, *instr)),
                _ => None,
            })
            .collect();
        rewrites.retain(|rewrite| {
            !matches!(rewrite, Rewrite::Rejoin { block, stores, .. }
                if stores.iter().any(|instr| dead.contains(&(*block, *instr))))
        });
        rewrites
    }

    /// Plans the removal of every store into the function's own frame that nothing
    /// observes before the function leaves, and of every store into the caller's
    /// memory above it that the function overwrites before it leaves.
    ///
    /// Applies only when the host has declared the entry stack pointer
    /// ([`VariableRole::EntryStackPointer`](crate::ir::variable::VariableRole::EntryStackPointer));
    /// without that fact no location is known to be private to the function, nor
    /// placed in the caller's frame, and nothing is removed.
    ///
    /// One backward liveness solve over the cells answers the question for
    /// every store at once ([`FrameLiveness`]): a store is dead exactly when the
    /// cell it writes is not live immediately after it.
    ///
    /// # Arguments
    ///
    /// * `graph` - The exception-aware CFG of `ssa`.
    /// * `rewrites` - Planned rewrites; frame-exit dead stores are appended, and a
    ///   store an earlier rule already removes is not planned twice.
    fn frame_exit_dead_stores(&self, graph: &SsaCfg<'_, T>, rewrites: &mut Vec<Rewrite<T>>) {
        let ptr_size = self.context.machine().ptr_size;
        let Some(entry_stack_pointer) = self.ssa.entry_stack_pointer() else {
            return;
        };
        let anchors = FrameAnchors::kept(self.ssa, entry_stack_pointer, ptr_size);
        let cells = FrameCells::collect(self.ssa, self.mem_ssa, &anchors);
        if cells.is_empty() {
            return;
        }
        let frame = FramePrivacy {
            anchors: &anchors,
            escapes: true,
            memory: self.mem_ssa,
            position: None,
        };
        let already_dead: FxHashSet<(usize, usize)> = rewrites
            .iter()
            .filter_map(|rewrite| match rewrite {
                Rewrite::DeadStore { block, instr } => Some((*block, *instr)),
                Rewrite::Forward { .. }
                | Rewrite::Compose { .. }
                | Rewrite::Slice { .. }
                | Rewrite::DeadImageLoad { .. }
                | Rewrite::DeadLoad { .. }
                | Rewrite::Rejoin { .. } => None,
            })
            .collect();
        let released = self
            .context
            .machine()
            .red_zone
            .map(|red_zone| cells.released(self.ssa, &anchors, (ptr_size, red_zone)))
            .unwrap_or_default();
        let Some(liveness) = FrameLiveness::solve(
            self.ssa,
            graph,
            &self.by_position,
            (&cells, &released),
            frame,
            self.context.probe(),
        ) else {
            return;
        };
        liveness.for_each_dead_store(|block, instr| {
            if !already_dead.contains(&(block, instr)) {
                rewrites.push(Rewrite::DeadStore { block, instr });
            }
        });
    }

    /// Plans the rewrites for one block.
    ///
    /// Walks the block instruction by instruction while maintaining two pieces of
    /// state: `available`, the value currently held by each location (from a store,
    /// or from an earlier load that could not itself be forwarded), and
    /// `pending_stores`, the unread must-aliasing stores a later store could kill.
    /// A load whose location is available becomes a [`Rewrite::Forward`]; a store
    /// that overwrites an unread must-aliasing store makes it a
    /// [`Rewrite::DeadStore`]. Every store, write, call and barrier then
    /// invalidates every location it gives a new version
    /// ([`MemorySsa::redefines`]), so no value is carried across an access whose
    /// effect is not covered. The `available` map is seeded from dominating
    /// stores and loads by [`MemoryPlanner::seed_from_dominator`] before the
    /// walk, which is what lets a load be served across block boundaries.
    ///
    /// # Arguments
    ///
    /// * `roots` - The function's exceptional entries, for the handlers a throw
    ///   from this block reaches.
    /// * `block_idx` - Index of the block to plan.
    /// * `rewrites` - Output sink; proven rewrites for this block are appended.
    fn block(
        &self,
        roots: &FunctionRoots,
        loaded: &LoadedVersions,
        (block_idx, order): (usize, Option<Endianness>),
        rewrites: &mut Vec<Rewrite<T>>,
    ) {
        let Some(block) = self.ssa.block(block_idx) else {
            return;
        };
        let protected = !roots.exceptional_successors(block_idx).is_empty();
        // Value currently held by each location, and the store that put it there
        // if it has not been read since.
        let mut available: Vec<(MemoryLocation<T>, SsaVarId)> = Vec::new();
        // Cells holding a lane of a stored value, and the bit of the value the
        // cell starts at: the elements a segment store wrote.
        let mut parts: Vec<(MemoryLocation<T>, SsaVarId, u32)> = Vec::new();
        let mut pending_stores: Vec<(MemoryLocation<T>, usize)> = Vec::new();
        let mut rejoining = Rejoining::new(self.mem_ssa);

        self.seed_from_dominator(block_idx, loaded, &mut available);

        for (instr_idx, instruction) in block.instructions().iter().enumerate() {
            // A throw from here reaches a handler with every pending store still
            // the cell's contents - including when this instruction is itself the
            // overwriting store, which writes nothing when it faults. The handler
            // may read them, so none of them is dead. So may the caller an
            // exception a callee raises unwinds to, whatever the function
            // catches; the pending stores into the function's own frame, which
            // the caller cannot read, are the frame-exit solve's
            // ([`MemoryPlanner::frame_exit_dead_stores`]).
            if (protected && instruction.may_throw()) || instruction.op().may_unwind() {
                pending_stores.clear();
                rejoining.clear();
            }
            let Some(op) = self.by_position.get(&(block_idx, instr_idx)) else {
                continue;
            };
            match op {
                MemoryOp::Load { location, dest, .. } => {
                    // A load reads whatever may-alias it, so any pending store it
                    // could observe is live.
                    pending_stores
                        .retain(|(pending, _)| !self.mem_ssa.may_alias(pending, location));
                    rejoining.load(self.ssa, &available, location, *dest);

                    if let Some(value) = lookup_available(&available, location)
                        && let Some((read_type, bits)) = narrowed_read(self.ssa, *dest, value)
                        && let Some(width) = self.ssa.bit_width(value)
                    {
                        // A store narrower than its value writes the value's low
                        // bits, and a load of that cell reads them back: the value
                        // narrowed to the width read, whatever the byte order. A
                        // composition of that one piece at the bottom.
                        rewrites.push(Rewrite::Compose {
                            dest: *dest,
                            read_type,
                            bits,
                            pieces: vec![Piece {
                                value,
                                shift: 0,
                                width,
                            }],
                            block: block_idx,
                            instr: instr_idx,
                        });
                    } else if let Some(value) = lookup_available(&available, location) {
                        // A value stored as the width the load reads is those
                        // bits whatever its own type says: `mov r2, #0; str r2`
                        // stores an integer the load reads back as `u32`. The
                        // load's type is carried where the two differ at one
                        // width, and the forward reinterprets.
                        let type_of =
                            |var: SsaVarId| self.ssa.variable(var).map(|v| v.var_type().clone());
                        let read_type = match (type_of(*dest), type_of(value)) {
                            (Some(read), Some(held))
                                if read != held
                                    && T::bit_width(&read).is_some()
                                    && T::bit_width(&read) == T::bit_width(&held) =>
                            {
                                Some(read)
                            }
                            _ => None,
                        };
                        rewrites.push(Rewrite::Forward {
                            redundant: *dest,
                            read_type,
                            available: value,
                            block: block_idx,
                            instr: instr_idx,
                        });
                    } else {
                        // Part of one wider stored value: a word of a vector a
                        // structure store wrote, the high half of a doubleword.
                        if let Some(Sliced {
                            value,
                            from,
                            bits,
                            at_start,
                        }) = order.and_then(|order| {
                            sliced_from(self.ssa, &available, &parts, location, order)
                        }) && let Some(read_type) = self
                            .ssa
                            .variable(*dest)
                            .map(|variable| variable.var_type().clone())
                        {
                            rewrites.push(Rewrite::Slice {
                                dest: *dest,
                                read_type,
                                value,
                                at_start,
                                from,
                                bits,
                                block: block_idx,
                                instr: instr_idx,
                            });
                        } else
                        // Several narrower stores that tile the bytes it reads:
                        // `-O0` x86 copies a `double` argument into a local in two
                        // 32-bit moves and reads the local back whole.
                        if let Some((bits, pieces)) = order
                            .and_then(|order| composed_from(self.ssa, &available, location, order))
                            && let Some(read_type) = self
                                .ssa
                                .variable(*dest)
                                .map(|variable| variable.var_type().clone())
                        {
                            rewrites.push(Rewrite::Compose {
                                dest: *dest,
                                read_type,
                                bits,
                                pieces,
                                block: block_idx,
                                instr: instr_idx,
                            });
                        }
                        // Its result is now the live value for this cell - that is
                        // redundant-load elimination for any later load of the
                        // same cell.
                        set_available(&mut available, location.clone(), *dest);
                    }
                }
                MemoryOp::Store {
                    location, value, ..
                } => {
                    // A store into the stack of the value just loaded from the cell
                    // writes nothing: the cell, and everything the walk knows of
                    // it, is as it was. A stack probe's `or [rsp], 0`, in line or
                    // in the loop that allocates a large frame a page at a time.
                    // The load stands between it and any store before, which it
                    // reads, so no other rule ends that store for this one; a
                    // store of the value a store put there is that store's
                    // overwrite instead, and ends it. The stack is every byte
                    // the store may write lying in the frame or the caller's
                    // bytes above it ([`Footprint::is_stack`]); memory the
                    // function was handed may be a device's, whose write-back
                    // may act, and stays.
                    if self
                        .mem_ssa
                        .footprint(location)
                        .is_some_and(Footprint::is_stack)
                        && lookup_available(&available, location) == Some(*value)
                        && matches!(
                            self.ssa.get_definition(*value),
                            Some(SsaOp::LoadIndirect { .. })
                        )
                    {
                        rewrites.push(Rewrite::DeadStore {
                            block: block_idx,
                            instr: instr_idx,
                        });
                        continue;
                    }
                    // A store that overwrites an unread must-aliasing store kills
                    // it. Only an exact must-alias proves full coverage; a partial
                    // overlap leaves some of the earlier store observable.
                    if let Some(position) = pending_stores
                        .iter()
                        .position(|(pending, _)| pending.must_alias(location))
                    {
                        let (_, dead_instr) = pending_stores.swap_remove(position);
                        rewrites.push(Rewrite::DeadStore {
                            block: block_idx,
                            instr: dead_instr,
                        });
                    }
                    // Anything this store gave a new version has unknown contents
                    // after it.
                    available
                        .retain(|(known, _)| !self.mem_ssa.redefines(known, block_idx, instr_idx));
                    parts.retain(|(known, _, _)| {
                        !self.mem_ssa.redefines(known, block_idx, instr_idx)
                    });
                    // A store this one only partially overlaps is not provably
                    // dead: part of it survives. Dropping the candidate is the
                    // conservative answer.
                    pending_stores
                        .retain(|(pending, _)| !self.mem_ssa.may_alias(pending, location));

                    set_available(&mut available, location.clone(), *value);
                    pending_stores.push((location.clone(), instr_idx));
                    // The last store of a value's parts, copied: the parts' stores
                    // are one store of the value now, which no later overwrite of
                    // one part's cell makes dead.
                    if let Some(rejoin) =
                        rejoining.store(instruction.op(), location, *value, (block_idx, instr_idx))
                    {
                        if let Rewrite::Rejoin { stores, .. } = &rejoin {
                            pending_stores.retain(|(_, pending)| !stores.contains(pending));
                        }
                        rewrites.push(rejoin);
                    }
                }
                // A read whose result is no value of the location: what it reads
                // observes every pending store that may alias it.
                MemoryOp::Read { location, .. } => {
                    pending_stores
                        .retain(|(pending, _)| !self.mem_ssa.may_alias(pending, location));
                    rejoining.read(location);
                }
                MemoryOp::ReadWrite { location, .. } | MemoryOp::Write { location, .. } => {
                    // Reads and writes an unmodelled amount of the location, or
                    // writes one; a write nothing places is kept from ending a
                    // pending store, as a read would be.
                    pending_stores
                        .retain(|(pending, _)| !self.mem_ssa.may_alias(pending, location));
                    rejoining.read(location);
                    available
                        .retain(|(known, _)| !self.mem_ssa.redefines(known, block_idx, instr_idx));
                    parts.retain(|(known, _, _)| {
                        !self.mem_ssa.redefines(known, block_idx, instr_idx)
                    });
                    // A segment store writes each element of its extent with a
                    // lane of one of its values.
                    parts.extend(segment_parts(self.ssa, instruction.op(), location));
                }
                MemoryOp::Barrier { .. } => {
                    // A call, fence, or opaque native operation: nothing survives.
                    available.clear();
                    parts.clear();
                    pending_stores.clear();
                    rejoining.clear();
                }
                MemoryOp::Initializing { .. } => {
                    // A type initializer runs as a call does: nothing survives
                    // it. The access after it leaves its field holding what it
                    // read or wrote, which a later read takes.
                    available.clear();
                    parts.clear();
                    pending_stores.clear();
                    rejoining.clear();
                    if let Some((field, value)) = op.held() {
                        set_available(&mut available, field.clone(), value);
                    }
                }
                MemoryOp::Accesses { .. } => {
                    // A call its host described, or a block or object
                    // operation. What it reads observes every pending store
                    // that may alias it, so none of those is dead; what it may
                    // write has unknown contents after it. Its write kills no
                    // pending store: a call's may not happen, and one it does
                    // not read stays a candidate for a later overwrite.
                    // Escaped memory is none of the frame's own cells while no
                    // address of the frame leaves ([`MemorySsa::may_alias`]).
                    for read in op.read_locations() {
                        pending_stores
                            .retain(|(pending, _)| !self.mem_ssa.may_alias(pending, read));
                    }
                    rejoining.clear();
                    available
                        .retain(|(known, _)| !self.mem_ssa.redefines(known, block_idx, instr_idx));
                    parts.retain(|(known, _, _)| {
                        !self.mem_ssa.redefines(known, block_idx, instr_idx)
                    });
                }
            }
        }
    }

    /// Seeds `available` with values reaching this block from a dominating
    /// store, or read by a load in a dominating block.
    ///
    /// Safe because a memory definition versions *every location it may alias*, not
    /// only the one it names (see `MemorySsa::rename_block`). So a location's
    /// block-entry version having a store as its definition really does mean that
    /// store's value is intact here: any intervening barrier, call, or overlapping
    /// store would have bumped this location's version and made its definition that
    /// operation instead, which the `MemoryOp::Store` and `must_alias` checks below
    /// then reject.
    ///
    /// Memory SSA renames on the dominator tree, so a location's block-entry
    /// version is the version its dominator left, or the block's own memory phi
    /// where two or more definitions merge. When that version is a store, the
    /// stored value dominates this block and can serve loads here; a phi names no
    /// single value, and is not a store.
    ///
    /// # Arguments
    ///
    /// * `block_idx` - Index of the block being seeded.
    /// * `available` - Availability map to populate with dominating stored values.
    fn seed_from_dominator(
        &self,
        block_idx: usize,
        loaded: &LoadedVersions,
        available: &mut Vec<(MemoryLocation<T>, SsaVarId)>,
    ) {
        for (location, site) in self.mem_ssa.entry_definitions(block_idx) {
            let MemoryDefSite::Store {
                block: store_block,
                instr: store_instr,
            } = site
            else {
                continue;
            };
            // A store in this very block is handled by the walk itself.
            if store_block == block_idx {
                continue;
            }
            // A store leaves the value it wrote, as does a static access after
            // the type initializer it runs ([`MemoryOp::held`]).
            let Some((stored_location, value)) = self
                .by_position
                .get(&(store_block, store_instr))
                .and_then(|operation| match operation {
                    MemoryOp::Store {
                        location, value, ..
                    } => Some((location, *value)),
                    other => other.held(),
                })
            else {
                continue;
            };
            // The recorded version identifies the location, but only an exact
            // must-alias proves the store covers a whole read of it.
            if !stored_location.must_alias(location) {
                continue;
            }
            // Guard against a malformed graph handing back a value nothing
            // defines; the editor's dominance check is the real gate, this is
            // cheap insurance. A phi or the function's entry defines a value as
            // well as an instruction does: an incoming register spilled across a
            // call is one.
            if !self.ssa.is_defined(value) {
                continue;
            }
            set_available(available, location.clone(), value);
        }
        // A load in a dominating block that read the version entering this
        // one read what the cell still holds here: `-O0` code reloads its
        // loop counter in every block that uses it. Only a cell of the
        // function's own frame ([`LoadedVersions::of`]).
        for (location, _) in self.mem_ssa.entry_definitions(block_idx) {
            if lookup_available(available, location).is_some() {
                continue;
            }
            let Some(id) = self.mem_ssa.location_id(location) else {
                continue;
            };
            let Some(version) = self.mem_ssa.version_before_id(id, block_idx, 0) else {
                continue;
            };
            if let Some(value) = loaded.reaching(id, version, block_idx)
                && self.ssa.is_defined(value)
            {
                set_available(available, location.clone(), value);
            }
        }
    }
}

/// The values the function's loads of its own frame cells read, by the
/// version of the cell each read, so that a block can take up what a
/// dominating load read of the version that enters it.
///
/// A frame cell is the function's own storage: a reload of one is the
/// compiler keeping a value it could have kept in a register, which is why
/// `-O0` code reloads its loop counter in every block. A read of any other
/// memory, a global or a field, is the program's: `uidget` in `which` tests
/// `current_user.home` and reads it again to free it, two reads, and the
/// listing keeps both, as the block-local walk keeps a load another block
/// repeats.
struct LoadedVersions<'d> {
    /// Each load's block and result, by the read cell's id and version, in
    /// the order the loads stand in the function.
    by_version: FxHashMap<(usize, u32), Vec<(usize, SsaVarId)>>,
    /// The function's dominator tree.
    dominators: &'d DominatorTree,
}

impl<'d> LoadedVersions<'d> {
    /// Indexes every load `mem_ssa` classifies of a cell of the frame
    /// `anchors` places, under `dominators`: none where the function has no
    /// frame anchors.
    fn of<T: Target>(
        mem_ssa: &MemorySsa<T>,
        dominators: &'d DominatorTree,
        anchors: Option<&FrameAnchors>,
    ) -> Self {
        let mut by_version: FxHashMap<(usize, u32), Vec<(usize, SsaVarId)>> = FxHashMap::default();
        for operation in mem_ssa.operations() {
            if let MemoryOp::Load { location, dest, .. } = operation
                && anchors.is_some_and(|anchors| anchors.cell(location).is_some())
                && let Some(id) = mem_ssa.location_id(location)
                && let Some(version) =
                    mem_ssa.version_before_id(id, operation.block(), operation.instr())
            {
                by_version
                    .entry((id, version))
                    .or_default()
                    .push((operation.block(), *dest));
            }
        }
        Self {
            by_version,
            dominators,
        }
    }

    /// The result of the first load of the cell `id` that read `version` in
    /// a block strictly dominating `block`, which every path to `block`
    /// passes with that version still the cell's.
    fn reaching(&self, id: usize, version: u32, block: usize) -> Option<SsaVarId> {
        self.by_version
            .get(&(id, version))?
            .iter()
            .find_map(|&(at, value)| {
                self.dominators
                    .strictly_dominates(NodeId::new(at), NodeId::new(block))
                    .then_some(value)
            })
    }
}

/// Every distinct cell of the frame, or of the caller's memory above it, some
/// store of the function writes.
///
/// A cell's position in `cells` is its bit in a [`FrameLiveness`] set.
struct FrameCells {
    /// The cells, by anchor and then in ascending offset order.
    cells: Vec<CellKey>,
    /// One past the last bit of each cell, indexed as `cells`.
    ends: Vec<i64>,
    /// Position of each cell in `cells`.
    positions: FxHashMap<CellKey, usize>,
    /// Width of the widest cell, in bits: no cell of a read's anchor that
    /// starts further than this below the read's offset can reach it.
    widest_bits: i64,
    /// The positions of the cells every store to which the host declared a
    /// save ([`InstructionRole::Save`]): the register saves, which no callee
    /// reads.
    saves: BTreeSet<usize>,
    /// The bit past the cells that stands for each cell holding a save and
    /// data both, by the cell's position: MSVC pushes an argument into the
    /// slot a register was saved in once the restores have popped it. A read
    /// of the frame's objects - a call, escaped memory, an access through
    /// another base or an index - reads such a cell by this bit, and a read
    /// at a fixed offset by the cell's own: a save store is live where the
    /// cell's own bit is, and any other where either is, so that the
    /// argument keeps no save alive ([`Self::object_reads`]).
    objects: FxHashMap<usize, usize>,
    /// The positions of the caller's cells ([`FrameAnchors::caller_cell`]):
    /// live wherever the function leaves, and read by every access that may
    /// name them, the ones through a pointer from outside included. As wide
    /// as a liveness set ([`Self::len`]). The stack arguments the callers
    /// pass ([`FunctionFacts::stack_arguments`]) are the function's, not
    /// theirs: no caller reads its callee's parameters back, so they are
    /// live where the function leaves only where a tail call hands them on,
    /// and read from outside only where an address of the frame left.
    callers: BitSet,
    /// The interned locations ([`MemorySsa::location_id`]) of the stores to
    /// each cell, indexed as `cells`: what Memory SSA is asked whether an
    /// access placed at no fixed offset from an anchor may touch
    /// ([`Self::aliased`]). [`usize::MAX`] for a store it interned none for,
    /// which every access may touch.
    stored: Vec<Vec<usize>>,
    /// The cell each store through a bounded index may write, its span
    /// ([`FrameAnchors::span`]), by the store's `(block, instr)`.
    spans: FxHashMap<(usize, usize), usize>,
}

impl FrameCells {
    /// The cells each instruction setting the stack pointer releases
    /// ([`InstructionRole::StackPointer`]), by the instruction's
    /// `(block, instr)`: the function's own cells of the anchor its result is
    /// measured from that lie wholly more than the machine's red zone
    /// ([`Machine::red_zone`](crate::analysis::Machine::red_zone)) below that
    /// result. A store into one, unread when the stack pointer rises past it,
    /// is lost there.
    ///
    /// The caller's cells stay the caller's: what a function releases above
    /// the stack pointer it was entered with is the convention's to say, and
    /// none is released here. A result no anchor places releases nothing.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `anchors` - The values the frame is addressed from.
    /// * `ptr_size`, `red_zone` - The target pointer width, which an address
    ///   wraps at, and the bytes below the stack pointer the platform keeps.
    fn released<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        anchors: &FrameAnchors,
        (ptr_size, red_zone): (PointerSize, u32),
    ) -> FxHashMap<(usize, usize), Vec<usize>> {
        let walk = AddressWalk::new(ssa, ptr_size);
        let mut released = FxHashMap::default();
        for (block_idx, block) in ssa.blocks().iter().enumerate() {
            for (instr_idx, instruction) in block.instructions().iter().enumerate() {
                if instruction.role() != Some(InstructionRole::StackPointer) {
                    continue;
                }
                let Some(pointer) = instruction.op().dest() else {
                    continue;
                };
                let address = walk.normalize(pointer);
                if address.index.is_some() {
                    continue;
                }
                let Some((anchor, at)) = address
                    .base
                    .value()
                    .filter(|base| anchors.contains(*base))
                    .and_then(|base| anchors.canonical(base, address.offset_bits))
                else {
                    continue;
                };
                let Some(floor) = i64::from(red_zone)
                    .checked_mul(8)
                    .and_then(|kept| at.checked_sub(kept))
                else {
                    continue;
                };
                let cells: Vec<usize> = self
                    .cells
                    .iter()
                    .zip(&self.ends)
                    .enumerate()
                    .filter(|(position, (cell, end))| {
                        cell.anchor == anchor && **end <= floor && !self.callers.contains(*position)
                    })
                    .map(|(position, _)| position)
                    .collect();
                if !cells.is_empty() {
                    released.insert((block_idx, instr_idx), cells);
                }
            }
        }
        released
    }

    /// Collects the frame cells, and the caller's, written by `mem_ssa`'s
    /// stores.
    ///
    /// # Arguments
    ///
    /// * `mem_ssa` - Memory SSA providing the classified operations.
    /// * `anchors` - The values the frame is addressed from.
    fn collect<T: Target>(
        ssa: &SsaFunction<T>,
        mem_ssa: &MemorySsa<T>,
        anchors: &FrameAnchors,
    ) -> Self {
        // Each store's cell, whether the host declared the store a save,
        // whether the cell is the caller's, whose stores save nothing, and the
        // location Memory SSA interned for the store. A stack argument is a
        // cell above the entry stack pointer, but the function's own.
        let arguments = ssa.facts().stack_arguments().and_then(|area| area.bits());
        let stores: Vec<(CellKey, bool, bool, usize)> = mem_ssa
            .operations()
            .iter()
            .filter_map(|op| match op {
                MemoryOp::Store {
                    location,
                    block,
                    instr,
                    ..
                } => {
                    let id = mem_ssa.location_id(location).unwrap_or(usize::MAX);
                    anchors
                        .cell(location)
                        .map(|cell| {
                            let save = ssa
                                .block(*block)
                                .and_then(|body| body.instructions().get(*instr))
                                .is_some_and(|store| store.role() == Some(InstructionRole::Save));
                            (cell, save, false, id)
                        })
                        .or_else(|| {
                            let passed = arguments
                                .clone()
                                .is_some_and(|bits| anchors.always_within(location, bits));
                            anchors
                                .caller_cell(location)
                                .map(|cell| (cell, false, !passed, id))
                        })
                }
                _ => None,
            })
            .collect();
        // Each store through a bounded index, by position, with the span it
        // may write and its interned location.
        let span_stores: Vec<((usize, usize), CellKey, usize)> = mem_ssa
            .operations()
            .iter()
            .filter_map(|op| {
                let MemoryOp::Store {
                    location,
                    block,
                    instr,
                    ..
                } = op
                else {
                    return None;
                };
                let bound = mem_ssa.index_bound(*block, *instr)?;
                let (anchor, start, end) = anchors.span(location, bound)?;
                let size_bits = u32::try_from(end.checked_sub(start)?).ok()?;
                let id = mem_ssa.location_id(location).unwrap_or(usize::MAX);
                Some((
                    (*block, *instr),
                    CellKey {
                        anchor,
                        offset_bits: start,
                        size_bits,
                    },
                    id,
                ))
            })
            .collect();
        let stores: Vec<(CellKey, bool, bool, usize)> = stores
            .into_iter()
            .chain(
                span_stores
                    .iter()
                    .map(|&(_, cell, id)| (cell, false, false, id)),
            )
            .collect();
        let mut cells: Vec<CellKey> = stores.iter().map(|(cell, ..)| *cell).collect();
        cells.sort_unstable();
        cells.dedup();
        let ends = cells
            .iter()
            .map(|cell| cell.offset_bits.saturating_add(i64::from(cell.size_bits)))
            .collect();
        let positions: FxHashMap<CellKey, usize> = cells
            .iter()
            .enumerate()
            .map(|(position, cell)| (*cell, position))
            .collect();
        let widest_bits = cells
            .iter()
            .map(|cell| i64::from(cell.size_bits))
            .max()
            .unwrap_or(0);
        let mut holds_data: BTreeSet<usize> = BTreeSet::new();
        let mut holds_saves: BTreeSet<usize> = BTreeSet::new();
        let mut caller_cells: Vec<usize> = Vec::new();
        let mut stored: Vec<Vec<usize>> = vec![Vec::new(); cells.len()];
        for (cell, save, caller, id) in &stores {
            if let Some(&position) = positions.get(cell) {
                if *save {
                    holds_saves.insert(position);
                } else {
                    holds_data.insert(position);
                }
                if *caller {
                    caller_cells.push(position);
                }
                if let Some(ids) = stored.get_mut(position)
                    && !ids.contains(id)
                {
                    ids.push(*id);
                }
            }
        }
        let saves = (0..cells.len())
            .filter(|position| !holds_data.contains(position))
            .collect();
        let objects: FxHashMap<usize, usize> = holds_saves
            .intersection(&holds_data)
            .zip(cells.len()..)
            .map(|(&cell, bit)| (cell, bit))
            .collect();
        let mut callers = BitSet::new(cells.len().saturating_add(objects.len()));
        for position in caller_cells {
            callers.insert(position);
        }
        let spans = span_stores
            .iter()
            .filter_map(|&(at, cell, _)| Some((at, *positions.get(&cell)?)))
            .collect();
        Self {
            cells,
            ends,
            positions,
            widest_bits,
            saves,
            objects,
            callers,
            stored,
            spans,
        }
    }

    /// The position of the cell a store to `location` writes, of the frame
    /// or of the caller's memory.
    fn written<T: Target>(
        &self,
        location: &MemoryLocation<T>,
        anchors: &FrameAnchors,
    ) -> Option<usize> {
        anchors
            .cell(location)
            .or_else(|| anchors.caller_cell(location))
            .and_then(|key| self.positions.get(&key).copied())
    }

    /// What an access that may name memory outside the function's frame, but
    /// none of the frame itself, reads of the cells: the caller's.
    fn read_outside(&self) -> CellEffect {
        if self.callers.is_empty() {
            CellEffect::None
        } else {
            CellEffect::Reads(self.callers.iter().collect())
        }
    }

    /// The cells wholly inside `location`, when it names bytes at a fixed
    /// offset from an anchor: the cells it covers, measured as cells are
    /// ([`FrameAnchors::canonical`]). A cell of an anchor placed only within
    /// bounds of another is never inside it.
    fn inside<T: Target>(
        &self,
        location: &MemoryLocation<T>,
        frame: FramePrivacy<'_, T>,
    ) -> Vec<usize> {
        let MemoryLocation::Indirect(access) = location else {
            return Vec::new();
        };
        if access.address_space.is_some() || access.crosses_wrap_boundary() {
            return Vec::new();
        }
        let Some((anchor, start, end)) = frame.anchors.extent(location) else {
            return Vec::new();
        };
        self.cells
            .iter()
            .zip(&self.ends)
            .enumerate()
            .filter(|(_, (cell, cell_end))| {
                cell.anchor == anchor && cell.offset_bits >= start && **cell_end <= end
            })
            .map(|(position, _)| position)
            .collect()
    }

    /// What a call nobody described reads of the frame, and what escaped
    /// memory holds of it: every object of it, and no register save
    /// ([`Self::object_reads`]).
    fn read_by_call(&self) -> CellEffect {
        self.objects_of(CellEffect::ReadsAll)
    }

    /// The bits a read of the frame's objects sets for the cells at
    /// `positions`: none for a register save, the object bit of a cell
    /// holding a save and data both ([`Self::objects`]), and any other
    /// cell's own, in ascending order.
    fn object_reads(&self, positions: impl IntoIterator<Item = usize>) -> Vec<usize> {
        let mut bits: Vec<usize> = positions
            .into_iter()
            .filter(|position| !self.saves.contains(position))
            .map(|position| self.objects.get(&position).copied().unwrap_or(position))
            .collect();
        bits.sort_unstable();
        bits.dedup();
        bits
    }

    /// `effect` as a read of the frame's objects ([`Self::object_reads`]):
    /// a write unchanged.
    fn objects_of(&self, effect: CellEffect) -> CellEffect {
        let bits = match effect {
            CellEffect::ReadsAll if self.saves.is_empty() && self.objects.is_empty() => {
                return CellEffect::ReadsAll;
            }
            CellEffect::ReadsAll => self.object_reads(0..self.cells.len()),
            CellEffect::Reads(read) => self.object_reads(read),
            effect => return effect,
        };
        if bits.is_empty() {
            CellEffect::None
        } else {
            CellEffect::Reads(bits)
        }
    }

    /// The cells at `positions` with the object bits of those that have one
    /// ([`Self::objects`]): what a write of them replaces.
    fn with_objects(&self, positions: &[usize]) -> Vec<usize> {
        positions
            .iter()
            .copied()
            .chain(
                positions
                    .iter()
                    .filter_map(|position| self.objects.get(position).copied()),
            )
            .collect()
    }

    /// Whether no store writes the frame at all.
    fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// The width of a liveness set: a bit per cell, and an object bit per
    /// cell holding a save and data both ([`Self::objects`]).
    fn len(&self) -> usize {
        self.cells.len().saturating_add(self.objects.len())
    }

    /// The cells an access to `read` may touch where nothing places it at a
    /// fixed offset from an anchor, as Memory SSA answers it
    /// ([`MemorySsa::may_alias`]): each cell a store to which may alias it,
    /// but a register save, which is no object - its restore reads it at a
    /// fixed offset from an anchor.
    ///
    /// Memory SSA sets a frame cell apart from escaped memory, and from an
    /// access through a pointer the function was handed, where no address of
    /// the frame leaves the function, and where the points-to relation places
    /// the cell where no address that does reaches: outside every escaped
    /// object the host knows, and below each byte an address into no such
    /// object escaped from
    /// ([`PointsTo::has_escaped`](crate::analysis::pointsto::PointsTo::has_escaped)).
    /// An access through a pointer the frame's address reached by memory is
    /// placed where the relation says it points.
    ///
    /// # Arguments
    ///
    /// * `read` - The location read.
    /// * `frame` - What is known about this function's frame.
    fn aliased<T: Target>(
        &self,
        read: &MemoryLocation<T>,
        frame: FramePrivacy<'_, T>,
    ) -> CellEffect {
        let memory = frame.memory;
        let read_id = memory.location_id(read);
        let may_touch = |id: usize| match read_id {
            Some(read_id) => memory.may_alias_ids(read_id, id),
            None => memory
                .location_by_id(id)
                .is_none_or(|stored| memory.may_alias(read, stored)),
        };
        let cells: Vec<usize> = self.object_reads(
            self.stored
                .iter()
                .enumerate()
                .filter(|(_, ids)| ids.iter().copied().any(may_touch))
                .map(|(position, _)| position),
        );
        if cells.is_empty() {
            CellEffect::None
        } else {
            CellEffect::Reads(cells)
        }
    }

    /// What reading `read` does to the frame cells.
    ///
    /// A managed location - an instance field, a static field, an array
    /// element - names no frame cell: [`FrameAnchors::cell`] requires the
    /// stored location to be indirect, and a managed location is not raw
    /// memory an indirect access reaches. [`MemoryLocation::Unknown`], what an
    /// access Memory SSA does not place classifies to, may read every cell.
    /// Escaped memory, and an access placed at no fixed offset from an anchor
    /// (through another base, or with an index term nothing bounds), read
    /// what Memory SSA says they may alias ([`Self::aliased`]). A read
    /// through an anchor and an index the memory bounds where it is made
    /// ([`MemorySsa::index_bound`]) reads the bytes the bound places it in
    /// ([`FrameAnchors::span`]), as a read at a fixed offset reads its
    /// extent: MSVC's `local_10[i]` under `i <u 4` reads its four words and
    /// no cell beside them, and, an object, no register save within them. A
    /// read
    /// through the entry stack pointer with a known extent is answered from
    /// the sorted cells, by the same extent comparison
    /// [`IndirectLocation::may_alias`](crate::analysis::memory::IndirectLocation::may_alias)
    /// makes, among the cells of the read's anchor, and each cell of another
    /// anchor the bounds on the two anchors' places let it reach. A read of
    /// no stated width reads from its offset up ([`FrameAnchors::reach`]), an
    /// object, and so no register save. An access that wraps the address
    /// space defeats the offset comparison, and may alias every cell.
    ///
    /// # Arguments
    ///
    /// * `read` - The location read.
    /// * `frame` - What is known about this function's frame.
    fn read_by<T: Target>(
        &self,
        read: &MemoryLocation<T>,
        frame: FramePrivacy<'_, T>,
    ) -> CellEffect {
        let access = match read {
            MemoryLocation::Indirect(access) => access,
            // Before an address of the frame left the function, escaped memory
            // holds none of its cells: what anything outside reads there is
            // the caller's.
            MemoryLocation::Escaped if !frame.escapes => return self.read_outside(),
            MemoryLocation::Escaped => return self.aliased(read, frame),
            MemoryLocation::Unknown => return CellEffect::ReadsAll,
            MemoryLocation::InstanceField(..)
            | MemoryLocation::StaticField(_)
            | MemoryLocation::ArrayElement(..) => return CellEffect::None,
        };
        // Every cell is in the default space, and distinct spaces never alias.
        if access.address_space.is_some() {
            return CellEffect::None;
        }
        // An access placed at no fixed offset from an anchor, nor at one an
        // index its bound places it within, reads an object, whichever
        // Memory SSA places it in ([`Self::aliased`]).
        if access
            .base
            .value()
            .filter(|base| frame.anchors.contains(*base))
            .is_none()
        {
            return self.aliased(read, frame);
        }
        let (anchor, start, end) = if access.index.is_some() {
            let spanned = frame
                .position
                .and_then(|(block, instr)| frame.memory.index_bound(block, instr))
                .and_then(|bound| frame.anchors.span(read, bound));
            match spanned {
                Some(span) => span,
                None => return self.aliased(read, frame),
            }
        } else {
            if access.crosses_wrap_boundary() {
                return CellEffect::ReadsAll;
            }
            match frame.anchors.reach(read) {
                Some(reach) => reach,
                None => return CellEffect::ReadsAll,
            }
        };
        let floor = start.saturating_sub(self.widest_bits);
        let first = self
            .cells
            .partition_point(|cell| (cell.anchor, cell.offset_bits) <= (anchor, floor));
        let mut read_cells: Vec<usize> = self
            .cells
            .iter()
            .zip(&self.ends)
            .enumerate()
            .skip(first)
            .take_while(|(_, (cell, _))| cell.anchor == anchor && cell.offset_bits < end)
            .filter(|(_, (_, cell_end))| start < **cell_end)
            .map(|(position, _)| position)
            .collect();
        // A cell measured from another anchor lies at a distance from this
        // one no constant states, only bounds.
        read_cells.extend(
            self.cells
                .iter()
                .zip(&self.ends)
                .enumerate()
                .filter(|(_, (cell, cell_end))| {
                    cell.anchor != anchor
                        && frame.anchors.may_overlap(
                            (anchor, start, end),
                            (cell.anchor, cell.offset_bits, **cell_end),
                        )
                })
                .map(|(position, _)| position),
        );
        // A read through an index reads an object, whatever its bound places
        // it in, and a register save is none: its restore reads it at a fixed
        // offset from an anchor ([`Self::aliased`]).
        if access.index.is_some() {
            read_cells = self.object_reads(read_cells);
        }
        // What a read of no stated width reaches is an object, from its
        // address up, and a register save is none: its restore reads it at a
        // fixed offset from an anchor. Where the points-to relation knows
        // the object the address points into, the read stays in it, as the
        // address's escape does ([`Self::aliased`]).
        if access.size_bits.is_none() {
            read_cells = self.object_reads(read_cells);
            match self.aliased(read, frame) {
                CellEffect::Reads(placed) => {
                    read_cells.retain(|cell| placed.binary_search(cell).is_ok());
                }
                _ => read_cells.clear(),
            }
        }
        read_cells.sort_unstable();
        if read_cells.is_empty() {
            CellEffect::None
        } else {
            CellEffect::Reads(read_cells)
        }
    }
}

/// What one instruction does to the frame's cells.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CellEffect {
    /// Neither reads nor overwrites any cell.
    None,
    /// May read the listed cells.
    Reads(Vec<usize>),
    /// May read every cell: a barrier, or an access whose location is not
    /// separable from the frame.
    ReadsAll,
    /// Overwrites exactly this cell, so no earlier value of it is read past
    /// here.
    Overwrites(usize),
    /// Overwrites exactly this cell with a register save
    /// ([`InstructionRole::Save`]): live only where a read at a fixed offset
    /// reads it, which no read of the frame's objects is
    /// ([`FrameCells::objects`]).
    Saves(usize),
    /// May write some of this cell - the span a store through a bounded
    /// index reaches - so an earlier value of the rest of it may still be
    /// read past here.
    MayWrite(usize),
}

impl CellEffect {
    /// The same effect with the cells at `positions` read no longer, of
    /// `cells` in all.
    fn without(self, positions: &[usize], cells: usize) -> Self {
        let kept: Vec<usize> = match self {
            Self::ReadsAll if !positions.is_empty() => (0..cells).collect(),
            Self::Reads(read) => read,
            effect => return effect,
        };
        let kept: Vec<usize> = kept
            .into_iter()
            .filter(|position| !positions.contains(position))
            .collect();
        if kept.is_empty() {
            Self::None
        } else {
            Self::Reads(kept)
        }
    }

    /// The effect of doing both: reading every cell either reads. An
    /// overwrite does not survive the union, since the other half may read
    /// the cell first.
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, effect) | (effect, Self::None) => match effect {
                Self::Overwrites(_) | Self::Saves(_) | Self::MayWrite(_) => Self::None,
                effect => effect,
            },
            (Self::ReadsAll, _) | (_, Self::ReadsAll) => Self::ReadsAll,
            (Self::Reads(mut left), Self::Reads(right)) => {
                left.extend(right);
                left.sort_unstable();
                left.dedup();
                Self::Reads(left)
            }
            (Self::Reads(cells), Self::Overwrites(_) | Self::Saves(_) | Self::MayWrite(_))
            | (Self::Overwrites(_) | Self::Saves(_) | Self::MayWrite(_), Self::Reads(cells)) => {
                Self::Reads(cells)
            }
            (
                Self::Overwrites(_) | Self::Saves(_) | Self::MayWrite(_),
                Self::Overwrites(_) | Self::Saves(_) | Self::MayWrite(_),
            ) => Self::None,
        }
    }
}

/// One instruction the liveness solve cannot skip.
struct Step {
    /// Position of the instruction in its block.
    instr: usize,
    /// What it does to the frame's cells.
    effect: CellEffect,
    /// The cells it replaces after reading what `effect` reads, without
    /// being a store of them.
    replaces: Vec<usize>,
    /// Whether it may throw, to the handlers of a block that has them.
    throws: bool,
    /// Whether it may raise an exception that unwinds out of the function
    /// ([`SsaOp::may_unwind`]), to a caller that may read its memory.
    unwinds: bool,
}

/// How control leaves a block when it runs to its terminator.
enum BlockExit {
    /// Through its terminator's named successors, and nothing else.
    Named,
    /// Out of the function, by a return or a throw, where the caller's
    /// cells are live: past the named successors and handlers it also has.
    Leaves,
    /// Somewhere this analysis cannot see: an unresolved indirect branch, a
    /// handler end, or no terminator at all. Every cell is live there.
    Unknown,
}

/// Backward liveness of the frame's cells over the exception-aware CFG.
///
/// A cell is live at a point when some path from there reads it before the
/// function leaves and before a must-aliasing store overwrites it. Reads are
/// what may alias the cell and may name the frame ([`FrameCells::read_by`]),
/// every barrier (a callee reads its stack arguments from this region), and
/// every exit whose continuation is unknown. A cell of the caller's memory,
/// but for the stack arguments the callers pass, is
/// read by the function leaving as well: every return, every throw, and every
/// call an exception may unwind out of ([`SsaOp::may_unwind`]), but for the
/// bytes that call itself replaces, which hold nothing of this function's
/// however it ends.
///
/// # Exceptional flow
///
/// A throw from *any* block of a protected region continues at the region's
/// handlers ([`FunctionRoots::exceptional_successors`](crate::analysis::exceptions::FunctionRoots::exceptional_successors)),
/// so for such a block:
///
/// - every instruction that may throw makes the handlers' live cells live in
///   front of it. An overwrite after a faulting load does not end the path: the
///   handler runs with the earlier value still in the cell. A faulting store
///   writes nothing, so its own overwrite does not cover the handler either.
/// - the end of the block flows to the handlers as well as to its named
///   successors. That covers a `Throw` or `Rethrow`, which leave the block only
///   for its handlers, and a `Leave` or return that runs a finally handler on
///   the way out.
struct FrameLiveness<'a> {
    /// The cells, whose positions are the bits of every set here.
    cells: &'a FrameCells,
    /// Per block, the instructions that read, overwrite, or may throw to a
    /// handler, in block order.
    steps: Vec<Vec<Step>>,
    /// Per block, the terminator successors.
    successors: Vec<Vec<usize>>,
    /// Per block, the handler and filter entries a throw from it reaches.
    handlers: Vec<Vec<usize>>,
    /// Per block, how it ends.
    exits: Vec<BlockExit>,
    /// Per block, the cells live on entry.
    live_in: Vec<BitSet>,
}

impl<'a> FrameLiveness<'a> {
    /// Solves frame-cell liveness for `ssa` to a fixpoint.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function being analyzed.
    /// * `graph` - The exception-aware CFG of `ssa`.
    /// * `by_position` - Classified memory operations indexed by `(block, instr)`.
    /// * `cells` - The frame cells whose liveness is tracked, and the ones
    ///   each instruction setting the stack pointer releases
    ///   ([`FrameCells::released`]).
    /// * `frame` - What is known about this function's frame.
    fn solve<T: Target>(
        ssa: &SsaFunction<T>,
        graph: &SsaCfg<'_, T>,
        by_position: &FxHashMap<(usize, usize), &MemoryOp<T>>,
        (cells, released): (&'a FrameCells, &FxHashMap<(usize, usize), Vec<usize>>),
        frame: FramePrivacy<'_, T>,
        probe: Probe<'_>,
    ) -> Option<Self> {
        let block_count = ssa.block_count();
        let width = cells.len();
        let roots = graph.roots();
        // A load nothing reads is removed in the same round, when it reads the
        // frame (`plan_dead_image_loads`), so it reads nothing here: counted,
        // a restore no instruction consumes kept its save alive for a round.
        let mut read_values: FxHashSet<SsaVarId> = FxHashSet::default();
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                read_values.extend(phi.operands().iter().map(PhiOperand::value));
            }
            for instruction in block.instructions() {
                read_values.extend(instruction.op().uses());
            }
        }
        let mut steps = Vec::with_capacity(block_count);
        let mut successors = Vec::with_capacity(block_count);
        let mut handlers = Vec::with_capacity(block_count);
        let mut exits = Vec::with_capacity(block_count);
        let mut live_in = Vec::with_capacity(block_count);
        for block_idx in 0..block_count {
            let block_handlers = roots.exceptional_successors(block_idx).to_vec();
            let Some(block) = ssa.block(block_idx) else {
                // A block the function does not have may continue anywhere.
                steps.push(Vec::new());
                successors.push(Vec::new());
                handlers.push(Vec::new());
                exits.push(BlockExit::Unknown);
                live_in.push(BitSet::full(width));
                continue;
            };
            let block_steps: Vec<Step> = block
                .instructions()
                .iter()
                .enumerate()
                .filter_map(|(instr, instruction)| {
                    // Cells the instruction replaces after its reads without
                    // being a store of them: the bytes a described call's callee
                    // owns and writes, and those the stack pointer rises past.
                    let frame = frame.at(block_idx, instr);
                    let mut replaces: Vec<usize> = released
                        .get(&(block_idx, instr))
                        .cloned()
                        .unwrap_or_default();
                    let effect = match by_position.get(&(block_idx, instr)) {
                        Some(MemoryOp::Load { location, dest, .. })
                            if !read_values.contains(dest)
                                && frame.anchors.cell(location).is_some() =>
                        {
                            CellEffect::None
                        }
                        // An access Memory SSA does not place - an atomic one -
                        // still reads through its own address operand, and when
                        // the function did not form it from its stack pointer
                        // it reaches the frame only as a pointer from outside
                        // does: what escaped memory holds of it, the objects
                        // whose addresses left.
                        Some(
                            MemoryOp::Load {
                                location: MemoryLocation::Unknown,
                                ..
                            }
                            | MemoryOp::ReadWrite {
                                location: MemoryLocation::Unknown,
                                ..
                            },
                        ) if frame.reads_only_foreign_addresses(instruction.op()) => {
                            cells.read_by(&MemoryLocation::Escaped, frame)
                        }
                        Some(
                            MemoryOp::Load { location, .. }
                            | MemoryOp::Read { location, .. }
                            | MemoryOp::ReadWrite { location, .. },
                        ) => cells.read_by(location, frame),
                        // **A call stays a barrier, and the reason is not
                        // escape.** A callee reads its stack arguments from the
                        // caller's frame, by convention and without ever being
                        // handed an address - and a pushed argument sits
                        // *below* the entry stack pointer, which is the same
                        // region `FrameAnchors::cell` claims. Bounding the argument
                        // area apart from the saves needs the stack depth at
                        // the call, which this pass does not have; a host that
                        // has it states the call's memory instead
                        // (`CallLocation::Frame`).
                        //
                        // So "nothing escaped" does not make the frame private
                        // to a call, only to a pointer the function was handed.
                        // What it does make private is the register saves: a
                        // callee reads arguments, and a save above the locals is
                        // none (`InstructionRole::Save`).
                        //
                        // A fence is no call: it orders this thread's accesses
                        // and reads no memory itself, so a cell of the frame is
                        // observed past it only by an observer holding an
                        // address of the frame, which nothing has while no
                        // address of it escapes.
                        Some(MemoryOp::Barrier { effects, .. })
                            if effects.kind == SsaEffectKind::Fence =>
                        {
                            cells.read_by(&MemoryLocation::Escaped, frame)
                        }
                        Some(MemoryOp::Barrier { .. }) => cells.read_by_call(),
                        // A type initializer is handed no arguments: it reads
                        // a cell of the frame only through an address of the
                        // frame that escaped, as a fence's observer does.
                        Some(MemoryOp::Initializing { .. }) => {
                            cells.read_by(&MemoryLocation::Escaped, frame)
                        }
                        // A write that reads nothing observes no store, and at
                        // a location nothing places it overwrites no cell for
                        // certain: a move into a special register (`msr
                        // basepri`) leaves every save before it unread.
                        Some(MemoryOp::Write { .. }) => CellEffect::None,
                        // A call its host described reads what it says it
                        // reads - which, for a callee with arguments on the
                        // stack, the host must state as the argument area or
                        // carry as operands. A write it states of other memory
                        // overwrites nothing for certain: it may not happen.
                        // A block or object operation reads the extents its
                        // addresses and size place, and owns no bytes.
                        //
                        // The bytes the callee owns are read and written as it
                        // says, whatever its other accesses would reach of
                        // them, and the ones it writes hold nothing of this
                        // function's after it.
                        Some(MemoryOp::Accesses {
                            accesses, owned, ..
                        }) => {
                            let reads = |accesses: &[(MemoryLocation<T>, AccessMode)]| {
                                accesses
                                    .iter()
                                    .filter(|(_, access)| access.reads())
                                    .map(|(location, _)| cells.read_by(location, frame))
                                    .fold(CellEffect::None, CellEffect::union)
                            };
                            let inside: Vec<usize> = owned
                                .iter()
                                .flat_map(|(location, _)| cells.inside(location, frame))
                                .collect();
                            replaces.extend(
                                owned
                                    .iter()
                                    .filter(|(_, access)| *access == AccessMode::Write)
                                    .flat_map(|(location, _)| cells.inside(location, frame)),
                            );
                            // The frame bytes a call names are the stack it
                            // reads as its arguments, and a register save is
                            // none: a call reading every byte above the ones it
                            // passes, as one nothing bounds does, keeps the
                            // saves no more than a barrier does.
                            reads(accesses)
                                .without(&cells.with_objects(&inside), cells.len())
                                .union(cells.objects_of(reads(owned)))
                        }
                        Some(MemoryOp::Store { location, .. }) => {
                            match cells.written(location, frame.anchors) {
                                Some(cell) if instruction.role() == Some(InstructionRole::Save) => {
                                    CellEffect::Saves(cell)
                                }
                                Some(cell) => CellEffect::Overwrites(cell),
                                None => cells
                                    .spans
                                    .get(&(block_idx, instr))
                                    .map_or(CellEffect::None, |&cell| CellEffect::MayWrite(cell)),
                            }
                        }
                        None => CellEffect::None,
                    };
                    let throws = instruction.may_throw();
                    let unwinds = instruction.op().may_unwind();
                    let replaces = cells.with_objects(&replaces);
                    (effect != CellEffect::None || !replaces.is_empty() || throws).then_some(Step {
                        instr,
                        effect,
                        replaces,
                        throws,
                        unwinds,
                    })
                })
                .collect();
            let exit = match block.control_terminator() {
                Some(SsaOp::Return { .. } | SsaOp::Throw { .. } | SsaOp::Rethrow) => {
                    BlockExit::Leaves
                }
                Some(
                    SsaOp::Unreachable
                    | SsaOp::Jump { .. }
                    | SsaOp::Leave { .. }
                    | SsaOp::Branch { .. }
                    | SsaOp::BranchCmp { .. }
                    | SsaOp::BranchFlags { .. }
                    | SsaOp::Switch { .. },
                ) => BlockExit::Named,
                _ => BlockExit::Unknown,
            };
            steps.push(block_steps);
            // Terminator successors only: the handlers this block can throw to
            // are tracked separately, just below.
            successors.push(graph.terminator_successors(block_idx).to_vec());
            handlers.push(block_handlers);
            exits.push(exit);
            live_in.push(BitSet::new(width));
        }

        let mut liveness = Self {
            cells,
            steps,
            successors,
            handlers,
            exits,
            live_in,
        };
        if !liveness.iterate(ssa, graph, probe) {
            return None;
        }
        Some(liveness)
    }

    /// Iterates block transfer functions until no block's entry set grows.
    ///
    /// The sets only grow from empty and every transfer is monotone, so a
    /// union into the entry set is the whole update, and the solve ends after
    /// at most one growth per cell per block. Returns `false` if interrupted.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function being analyzed.
    /// * `graph` - Its exception-aware CFG, whose predecessors of a block are
    ///   what a growth of the block's entry set is carried back to: the blocks
    ///   transferring to it, and for a handler the blocks throwing to it.
    /// * `probe` - Cooperative interrupt probe polled at worklist steps.
    fn iterate<T: Target>(
        &mut self,
        ssa: &SsaFunction<T>,
        graph: &SsaCfg<'_, T>,
        probe: Probe<'_>,
    ) -> bool {
        let block_count = self.live_in.len();
        let mut queued = vec![true; block_count];
        // Popped from the back, so the last block is solved first: the usual
        // order for a backward problem over blocks laid out in program order.
        let mut worklist: Vec<usize> = (0..block_count)
            .filter(|b| ssa.block(*b).is_some())
            .collect();
        let mut steps = 0usize;
        while let Some(block) = worklist.pop() {
            if probe.interrupted_at(steps) {
                return false;
            }
            steps = steps.saturating_add(1);
            if let Some(slot) = queued.get_mut(block) {
                *slot = false;
            }
            let entry = self.block_entry(block);
            let grew = self
                .live_in
                .get_mut(block)
                .is_some_and(|live| live.union_with(&entry));
            if !grew {
                continue;
            }
            for predecessor in graph.block_predecessors(block) {
                if let Some(slot) = queued.get_mut(*predecessor)
                    && !*slot
                {
                    *slot = true;
                    worklist.push(*predecessor);
                }
            }
        }
        true
    }

    /// The union of the entry sets of `blocks`; every cell for a block the
    /// function does not have.
    ///
    /// # Arguments
    ///
    /// * `blocks` - The blocks whose entry sets to join.
    fn join(&self, blocks: &[usize]) -> BitSet {
        let mut joined = BitSet::new(self.cells.len());
        for block in blocks {
            match self.live_in.get(*block) {
                Some(live) => {
                    joined.union_with(live);
                }
                None => joined.fill(),
            }
        }
        joined
    }

    /// The cells live after `block`'s last instruction, and the cells live on
    /// entry to its handlers.
    ///
    /// # Arguments
    ///
    /// * `block` - The block whose exit to evaluate.
    fn block_exit(&self, block: usize) -> (BitSet, BitSet) {
        let handlers = self.join(self.handlers.get(block).map_or(&[][..], Vec::as_slice));
        let mut live = match self.exits.get(block) {
            Some(BlockExit::Named) => {
                self.join(self.successors.get(block).map_or(&[][..], Vec::as_slice))
            }
            Some(BlockExit::Leaves) => {
                let mut live = self.join(self.successors.get(block).map_or(&[][..], Vec::as_slice));
                live.union_with(&self.cells.callers);
                live
            }
            Some(BlockExit::Unknown) | None => BitSet::full(self.cells.len()),
        };
        live.union_with(&handlers);
        (live, handlers)
    }

    /// Runs `block` backward from its exit and returns the cells live on entry.
    ///
    /// Calls `on_store` with each tracked store's position and whether its
    /// cell is live immediately after it.
    ///
    /// # Arguments
    ///
    /// * `block` - The block to run.
    /// * `on_store` - Visitor for each tracked store in the block.
    fn run_block(&self, block: usize, mut on_store: impl FnMut(usize, bool)) -> BitSet {
        let (mut live, handlers) = self.block_exit(block);
        for step in self
            .steps
            .get(block)
            .map_or(&[][..], Vec::as_slice)
            .iter()
            .rev()
        {
            for cell in &step.replaces {
                if *cell < live.len() {
                    live.remove(*cell);
                }
            }
            match &step.effect {
                CellEffect::None => {}
                CellEffect::Reads(read) => {
                    for cell in read {
                        live.insert(*cell);
                    }
                }
                CellEffect::ReadsAll => live.fill(),
                CellEffect::Overwrites(cell) | CellEffect::Saves(cell) => {
                    let object = self.cells.objects.get(cell).copied();
                    let read = live.contains(*cell)
                        || (!matches!(step.effect, CellEffect::Saves(_))
                            && object.is_some_and(|bit| live.contains(bit)));
                    on_store(step.instr, read);
                    for bit in iter::once(*cell).chain(object) {
                        if bit < live.len() {
                            live.remove(bit);
                        }
                    }
                }
                // Dead when nothing reads its span after it; it leaves the
                // span's earlier contents live where they were.
                CellEffect::MayWrite(cell) => on_store(
                    step.instr,
                    live.contains(*cell)
                        || self
                            .cells
                            .objects
                            .get(cell)
                            .is_some_and(|bit| live.contains(*bit)),
                ),
            }
            // A throw here leaves before this instruction's write lands, with
            // every earlier value still in place for the handler to read.
            if step.throws {
                live.union_with(&handlers);
            }
            // And for the caller an exception it raises unwinds to: all of the
            // caller's cells but the ones this instruction replaces, which the
            // callee that threw owned.
            if step.unwinds {
                let mut outlive = self.cells.callers.clone();
                for cell in &step.replaces {
                    if *cell < outlive.len() {
                        outlive.remove(*cell);
                    }
                }
                live.union_with(&outlive);
            }
        }
        live
    }

    /// The cells live on entry to `block`, from its successors' current sets.
    ///
    /// # Arguments
    ///
    /// * `block` - The block to evaluate.
    fn block_entry(&self, block: usize) -> BitSet {
        self.run_block(block, |_, _| {})
    }

    /// Calls `dead` with the position of every tracked store whose cell is
    /// not live after it.
    ///
    /// # Arguments
    ///
    /// * `dead` - Visitor receiving `(block, instr)` for each dead store.
    fn for_each_dead_store(&self, mut dead: impl FnMut(usize, usize)) {
        for block in 0..self.live_in.len() {
            self.run_block(block, |instr, live| {
                if !live {
                    dead(block, instr);
                }
            });
        }
    }
}

/// What is known about who can name the function's own frame.
struct FramePrivacy<'a, T: Target> {
    /// The values the frame is addressed from.
    anchors: &'a FrameAnchors,
    /// Whether an address of the frame may have left the function where the
    /// access asked about is made ([`Self::at`]): whether escaped memory, which
    /// an access no location places reads through addresses that hold none
    /// of the frame, holds any of its cells. So it may before one is named.
    escapes: bool,
    /// The function's memory, which says what an access placed at no fixed
    /// offset from an anchor may touch ([`FrameCells::aliased`]).
    memory: &'a MemorySsa<T>,
    /// The `(block, instr)` of the access asked about ([`Self::at`]), whose
    /// index the memory bounds ([`MemorySsa::index_bound`]). `None` before
    /// one is named.
    position: Option<(usize, usize)>,
}

impl<T: Target> Clone for FramePrivacy<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Target> Copy for FramePrivacy<'_, T> {}

impl<'a, T: Target> FramePrivacy<'a, T> {
    /// The frame as the instruction at `instr` of `block` finds it: escaped
    /// only where an address of it has left the function by then, as the
    /// relation the memory was placed by says ([`MemorySsa::frame_left`]);
    /// escaped where the memory was placed by none.
    fn at(self, block: usize, instr: usize) -> Self {
        Self {
            escapes: self
                .memory
                .frame_left()
                .is_none_or(|left| left.at(block, instr)),
            position: Some((block, instr)),
            ..self
        }
    }
}

impl<T: Target> FramePrivacy<'_, T> {
    /// Whether `op` reads memory through the one address it names, and that
    /// address holds no address of the frame, as the relation the memory was
    /// placed by says ([`PointsTo::holds_frame_address`](crate::analysis::pointsto::PointsTo::holds_frame_address)): an
    /// atomic access, which Memory SSA places nowhere because what another
    /// thread stored may be seen across it ([`MemoryLocator::classify`](crate::analysis::memory::MemoryLocator::classify)). Any
    /// other operation, and one that reads through no address, is `false`.
    ///
    /// # Arguments
    ///
    /// * `op` - The reading operation.
    fn reads_only_foreign_addresses(self, op: &SsaOp<T>) -> bool {
        op.memory_effect()
            .filter(|effect| effect.reads)
            .is_some_and(|effect| {
                self.memory
                    .points_to()
                    .is_some_and(|relation| !relation.holds_frame_address(effect.addr))
            })
    }
}

/// Returns the value available for an exact read of `location`.
///
/// Requires [`MemoryLocation::must_alias`], which rejects unknown-width
/// accesses and partial overlaps - a value is only usable when the recorded
/// write covers exactly what is being read.
///
/// # Arguments
///
/// * `available` - Current availability map of `(location, value)` entries.
/// * `location` - The location being read.
///
/// # Returns
///
/// The available value if one must-aliases `location`, otherwise `None`.
fn lookup_available<T: Target>(
    available: &[(MemoryLocation<T>, SsaVarId)],
    location: &MemoryLocation<T>,
) -> Option<SsaVarId> {
    available
        .iter()
        .find(|(known, _)| known.must_alias(location))
        .map(|(_, value)| *value)
}

/// The type and width of `dest`, a load, when the value `held` that serves it
/// is wider: a store narrower than its value put only the value's low bits in
/// the cell the load reads.
fn narrowed_read<T: Target>(
    ssa: &SsaFunction<T>,
    dest: SsaVarId,
    held: SsaVarId,
) -> Option<(T::Type, u32)> {
    let read = ssa.variable(dest)?.var_type().clone();
    let read_bits = T::bit_width(&read)?;
    let held_bits = ssa.bit_width(held)?;
    (held_bits > read_bits && read_bits <= 64).then_some((read, read_bits))
}

/// Replaces the load at position `instr` of `block` by the composition of
/// `pieces`: each stored value read as an integer of the width its store
/// wrote, widened to `bits`, shifted to the bit its lowest bit lands on, and
/// the pieces or-ed together; the load's result is that integer read as
/// `read_type`. A load wider than a machine word (an x87
/// extended float, a vector) is the pieces concatenated, low part first
/// ([`concatenate_load`]).
///
/// Every type is settled before anything is inserted, so a composition either
/// happens whole or not at all.
///
/// # Returns
///
/// Whether the load was replaced.
///
/// # Errors
///
/// Returns an error when the editor refuses an insertion or the replacement.
fn compose_load<T: Target>(
    editor: &mut SsaEditor<'_, T>,
    dest: SsaVarId,
    read_type: &T::Type,
    bits: u32,
    pieces: &[Piece],
    (block, instr): (usize, usize),
) -> Result<bool> {
    // Through an integer only as wide as a machine word: a wider integer is
    // arithmetic no instruction performed on the pieces, where their
    // concatenation states them as they are.
    let Some(wide) = T::integer_type(bits, false).filter(|_| bits <= 64) else {
        return concatenate_load(editor, dest, read_type, pieces, (block, instr));
    };
    let Some(amount_type) = T::integer_type(32, true) else {
        return Ok(false);
    };
    let mut typed = Vec::with_capacity(pieces.len());
    for &Piece {
        value,
        shift,
        width,
    } in pieces
    {
        let Some(held) = editor
            .function()
            .variable(value)
            .map(|variable| variable.var_type().clone())
        else {
            return Ok(false);
        };
        let Some(narrow) = T::integer_type(width, false) else {
            return Ok(false);
        };
        // A value of no stated type is the integer its store wrote.
        let held = if T::is_unknown(&held) {
            narrow.clone()
        } else {
            held
        };
        typed.push((value, shift, held, narrow));
    }
    let mut rows = Restating::of(editor.function(), (block, instr), instr);
    let mut combined: Option<SsaVarId> = None;
    for (value, shift, held, narrow) in typed {
        let as_integer = if held == narrow {
            value
        } else {
            rows.define(editor, &narrow, |dest| {
                SsaOp::reinterpretation(dest, value, narrow.clone(), &held)
            })?
        };
        let widened = rows.define(editor, &wide, |dest| SsaOp::IntConv {
            dest,
            operand: as_integer,
            target: wide.clone(),
            overflow_check: false,
            unsigned: true,
        })?;
        let placed = if shift == 0 {
            widened
        } else {
            let amount = rows.define(editor, &amount_type, |dest| SsaOp::Const {
                dest,
                value: ConstValue::I32(i32::try_from(shift).unwrap_or(i32::MAX)),
            })?;
            rows.define(editor, &wide, |dest| SsaOp::Shl {
                dest,
                value: widened,
                amount,
                flags: None,
            })?
        };
        combined = Some(match combined {
            None => placed,
            Some(acc) => rows.define(editor, &wide, |dest| SsaOp::Or {
                dest,
                left: acc,
                right: placed,
                flags: None,
            })?,
        });
    }
    let Some(combined) = combined else {
        return Ok(false);
    };
    editor.replace_instruction_op(
        block,
        rows.at(),
        SsaOp::reinterpretation(dest, combined, read_type.clone(), &wide),
    )?;
    Ok(true)
}

/// Replaces the load at position `instr` of `block` by `pieces`
/// concatenated, low part first: what a load as wide as no integer reads of
/// the stores that tile it. Each piece is its value, read as the integer its
/// store wrote where it states no type; each running concatenation short of
/// the whole is an integer of its width, or a vector of its bytes, and the
/// whole is `read_type`.
///
/// Every type is settled before anything is inserted, so a concatenation
/// either happens whole or not at all.
///
/// # Returns
///
/// Whether the load was replaced: not where a piece or a running
/// concatenation has no type of its width.
///
/// # Errors
///
/// Returns an error when the editor refuses an insertion or the replacement.
fn concatenate_load<T: Target>(
    editor: &mut SsaEditor<'_, T>,
    dest: SsaVarId,
    read_type: &T::Type,
    pieces: &[Piece],
    (block, instr): (usize, usize),
) -> Result<bool> {
    let mut ordered: Vec<&Piece> = pieces.iter().collect();
    ordered.sort_by_key(|piece| piece.shift);
    // Each piece as the value it is, or as the integer its store wrote.
    let mut typed = Vec::with_capacity(ordered.len());
    for piece in ordered {
        let Some(held) = editor
            .function()
            .variable(piece.value)
            .map(|variable| variable.var_type().clone())
        else {
            return Ok(false);
        };
        let narrow = if T::is_unknown(&held) || T::bit_width(&held) != Some(piece.width) {
            let Some(narrow) = T::integer_type(piece.width, false) else {
                return Ok(false);
            };
            Some(narrow)
        } else {
            None
        };
        typed.push((piece.value, piece.width, held, narrow));
    }
    // The type of each running concatenation short of the whole.
    let mut running = Vec::with_capacity(typed.len());
    let mut width = 0u32;
    let last = typed.len().saturating_sub(1);
    for (at, (_, piece_width, ..)) in typed.iter().enumerate() {
        width = width.saturating_add(*piece_width);
        if at == 0 || at == last {
            running.push(None);
            continue;
        }
        let Some(ty) = T::integer_type(width, false).or_else(|| {
            VectorShape::new(width / 8, VectorLaneKind::Integer, 8, width)
                .filter(|_| width.is_multiple_of(8))
                .and_then(T::vector_type)
        }) else {
            return Ok(false);
        };
        running.push(Some(ty));
    }
    let mut rows = Restating::of(editor.function(), (block, instr), instr);
    let mut combined: Option<SsaVarId> = None;
    for (index, ((value, _, held, narrow), running)) in typed.into_iter().zip(running).enumerate() {
        let piece = match narrow {
            Some(narrow) if !T::is_unknown(&held) => rows.define(editor, &narrow, |dest| {
                SsaOp::reinterpretation(dest, value, narrow.clone(), &held)
            })?,
            _ => value,
        };
        combined = Some(match combined {
            None => piece,
            Some(low) if index == last => {
                editor.replace_instruction_op(
                    block,
                    rows.at(),
                    SsaOp::VectorConcat {
                        dest,
                        left: low,
                        right: piece,
                        target_type: read_type.clone(),
                    },
                )?;
                return Ok(true);
            }
            Some(low) => {
                let Some(ty) = running else {
                    return Ok(false);
                };
                rows.define(editor, &ty, |dest| SsaOp::VectorConcat {
                    dest,
                    left: low,
                    right: piece,
                    target_type: ty.clone(),
                })?
            }
        });
    }
    Ok(false)
}

/// The stored values that tile `location` exactly, each with the bit its
/// lowest bit lands on, and the location's width: two or more available cells
/// through the same base, contiguous, covering the load's bytes and no more,
/// each holding a value of its own width or of none, and the width each
/// store wrote.
///
/// `order` says which end of the load a lower address is: its low bits on a
/// little-endian target, its high bits on a big-endian one.
fn composed_from<T: Target>(
    ssa: &SsaFunction<T>,
    available: &[(MemoryLocation<T>, SsaVarId)],
    location: &MemoryLocation<T>,
    order: Endianness,
) -> Option<(u32, Vec<Piece>)> {
    let MemoryLocation::Indirect(load) = location else {
        return None;
    };
    let bits = load.size_bits?;
    if load.index.is_some() || load.address_space.is_some() {
        return None;
    }
    let start = load.offset_bits;
    let end = start.checked_add(i64::from(bits))?;
    let mut pieces: Vec<(i64, i64, SsaVarId)> = available
        .iter()
        .filter_map(|(known, value)| {
            let MemoryLocation::Indirect(cell) = known else {
                return None;
            };
            let size = i64::from(cell.size_bits?);
            let cell_end = cell.offset_bits.checked_add(size)?;
            (cell.base == load.base
                && cell.index.is_none()
                && cell.address_space.is_none()
                && cell.offset_bits >= start
                && cell_end <= end)
                .then_some((cell.offset_bits, cell_end, *value))
        })
        .collect();
    pieces.sort_unstable_by_key(|(offset, _, _)| *offset);
    if pieces.len() < 2 {
        return None;
    }
    let mut at = start;
    let mut placed = Vec::with_capacity(pieces.len());
    for (offset, piece_end, value) in pieces {
        let width = u32::try_from(piece_end.checked_sub(offset)?).ok()?;
        // A value of no stated type is the bits its store writes: the store
        // states the width, and the value has no other to disagree with it.
        let held = ssa.variable(value)?.var_type().clone();
        if offset != at || T::bit_width(&held).is_some_and(|held| held != width) {
            return None;
        }
        let from_low = u32::try_from(offset.checked_sub(start)?).ok()?;
        let shift = match order {
            Endianness::Little => from_low,
            Endianness::Big => bits.checked_sub(from_low)?.checked_sub(width)?,
        };
        placed.push(Piece {
            value,
            shift,
            width,
        });
        at = piece_end;
    }
    // Wider than a machine word, the pieces are concatenated: what that tells
    // the load is what stores wrote. Where every piece is a value a narrower
    // load read of the same memory, the concatenation only reads again what
    // the wide load reads once, and the load stays.
    let reread = bits > 64
        && placed.iter().all(|piece| {
            matches!(
                ssa.get_definition(piece.value),
                Some(SsaOp::LoadIndirect { .. })
            )
        });
    (at == end && !reread).then_some((bits, placed))
}

/// Part of one value stored whole that a load read: the bits from `from` of
/// the cell the value was stored to, of the `size` it fills.
#[derive(Debug, Clone, Copy)]
struct HeldPart {
    /// The value stored whole.
    value: SsaVarId,
    /// The bit of the value's cell the part starts at.
    from: i64,
    /// The part's width in bits.
    bits: u32,
    /// The value's width in bits.
    size: u32,
}

/// One value's parts being stored back together, filling `extent`.
struct Reassembly<T: Target> {
    /// The value the parts are of.
    value: SsaVarId,
    /// The bytes the parts fill once every one is stored.
    extent: MemoryLocation<T>,
    /// Each part stored so far: the bit of the extent it starts at, its
    /// width, and the store's instruction index.
    stored: Vec<(i64, u32, usize)>,
    /// The address and access of the store of the part at the extent's
    /// start, once it is stored.
    head: Option<(SsaVarId, AccessQualifiers)>,
}

/// The copies a block makes of stored values in parts ([`Rewrite::Rejoin`]):
/// the loads holding a part of a value stored whole, and the stores putting
/// the parts back together at another place.
///
/// A copy is rejoined only where nothing between its first store and its
/// last reads or writes the bytes it fills, and nothing may leave the block
/// there, so writing all of it at its last store is the same as writing it
/// part by part. What may read or write them is what the function's memory
/// SSA says may alias them ([`MemorySsa::may_alias`]), as for the walk the
/// copies are found in.
struct Rejoining<'m, T: Target> {
    /// The function's memory SSA, which answers what may alias what.
    memory: &'m MemorySsa<T>,
    /// Each load's result that holds part of a value stored whole.
    parts: FxHashMap<SsaVarId, HeldPart>,
    /// The copies whose parts are being stored.
    copies: Vec<Reassembly<T>>,
}

impl<'m, T: Target> Rejoining<'m, T> {
    /// Starts a block with no part known and no copy under way, over the
    /// function's memory SSA `memory`.
    fn new(memory: &'m MemorySsa<T>) -> Self {
        Self {
            memory,
            parts: FxHashMap::default(),
            copies: Vec::new(),
        }
    }

    /// Notes the load of `location` into `dest`: it may read the bytes of a
    /// copy under way, which then stays in parts, and it holds part of a
    /// value an available store wrote whole where that store's cell holds
    /// every bit it reads and more.
    fn load(
        &mut self,
        ssa: &SsaFunction<T>,
        available: &[(MemoryLocation<T>, SsaVarId)],
        location: &MemoryLocation<T>,
        dest: SsaVarId,
    ) {
        self.read(location);
        let MemoryLocation::Indirect(load) = location else {
            return;
        };
        let Some(bits) = load.size_bits.filter(|bits| *bits > 0) else {
            return;
        };
        if load.index.is_some() || load.address_space.is_some() {
            return;
        }
        let Some(end) = load.offset_bits.checked_add(i64::from(bits)) else {
            return;
        };
        let held = available.iter().find_map(|(known, value)| {
            let MemoryLocation::Indirect(cell) = known else {
                return None;
            };
            let size = cell.size_bits?;
            let inside = cell.base == load.base
                && cell.index.is_none()
                && cell.address_space.is_none()
                && cell.offset_bits <= load.offset_bits
                && end <= cell.offset_bits.checked_add(i64::from(size))?
                && size > bits;
            let whole = ssa.bit_width(*value) == Some(size);
            (inside && whole).then_some(HeldPart {
                value: *value,
                from: load.offset_bits.checked_sub(cell.offset_bits)?,
                bits,
                size,
            })
        });
        if let Some(held) = held {
            self.parts.insert(dest, held);
        }
    }

    /// Notes a read of `location`: each copy whose bytes it may read stays in
    /// parts.
    fn read(&mut self, location: &MemoryLocation<T>) {
        self.copies
            .retain(|copy| !self.memory.may_alias(&copy.extent, location));
    }

    /// Notes that nothing is known past this point: a barrier, or an
    /// instruction a throw may leave the block from.
    fn clear(&mut self) {
        self.copies.clear();
    }

    /// Notes the store of `value` to `location` by `op` at `(block, instr)`:
    /// it continues the copy of the value its part belongs to, or starts one,
    /// and any other copy whose bytes it may write stays in parts.
    ///
    /// # Returns
    ///
    /// The rewrite of a copy this store completes: every part stored, none
    /// twice, and the part at the start stored by a plain or vector store
    /// whose address the rewrite then stores the value at.
    fn store(
        &mut self,
        op: &SsaOp<T>,
        location: &MemoryLocation<T>,
        value: SsaVarId,
        (block, instr): (usize, usize),
    ) -> Option<Rewrite<T>> {
        let part = self.parts.get(&value).copied();
        let placed = part.and_then(|part| {
            let MemoryLocation::Indirect(cell) = location else {
                return None;
            };
            let fits = cell.size_bits == Some(part.bits)
                && cell.index.is_none()
                && cell.address_space.is_none();
            let start = cell.offset_bits.checked_sub(part.from)?;
            let extent = MemoryLocation::Indirect(IndirectLocation {
                offset_bits: start,
                size_bits: Some(part.size),
                ..*cell
            });
            fits.then_some((part, extent))
        });
        let Some((part, extent)) = placed else {
            self.read(location);
            return None;
        };
        let of_this = |copy: &Reassembly<T>| copy.value == part.value && copy.extent == extent;
        let memory = self.memory;
        self.copies
            .retain(|copy| of_this(copy) || !memory.may_alias(&copy.extent, location));
        let index = match self.copies.iter().position(of_this) {
            Some(index) => index,
            None => {
                self.copies.push(Reassembly {
                    value: part.value,
                    extent,
                    stored: Vec::new(),
                    head: None,
                });
                self.copies.len().checked_sub(1)?
            }
        };
        let copy = self.copies.get_mut(index)?;
        let end = part.from.checked_add(i64::from(part.bits))?;
        let overlaps = copy.stored.iter().any(|(from, bits, _)| {
            from.checked_add(i64::from(*bits))
                .is_none_or(|stored_end| *from < end && part.from < stored_end)
        });
        if overlaps {
            self.copies.swap_remove(index);
            return None;
        }
        copy.stored.push((part.from, part.bits, instr));
        if part.from == 0 {
            copy.head = match op {
                SsaOp::StoreIndirect { addr, access, .. }
                | SsaOp::VectorStore { addr, access, .. } => Some((*addr, *access)),
                _ => None,
            };
        }
        let filled: u64 = copy
            .stored
            .iter()
            .map(|(_, bits, _)| u64::from(*bits))
            .sum();
        if filled != u64::from(part.size) {
            return None;
        }
        let done = self.copies.swap_remove(index);
        let (addr, access) = done.head?;
        let mut stores: Vec<usize> = done.stored.iter().map(|(_, _, at)| *at).collect();
        stores.sort_unstable();
        Some(Rewrite::Rejoin {
            value: done.value,
            addr,
            access,
            block,
            stores,
        })
    }
}

/// The part of one wider stored value a load reads ([`sliced_from`]).
struct Sliced {
    /// The stored value.
    value: SsaVarId,
    /// The bit of the value the load's lowest bit is.
    from: u32,
    /// The load's width in bits.
    bits: u32,
    /// Whether the load reads from where the value was stored as a whole:
    /// the cell's start, of a value stored by one store. A lane a segment
    /// store wrote is part of an interleaving, not of a value stored whole.
    at_start: bool,
}

/// The one available stored value that holds every bit `location` reads,
/// wider than it: the value, the bit of it the load's lowest bit is, and the
/// load's width.
///
/// A vector serves a load of a whole lane of its, at the lane's width: a
/// lane of the vector's own on either byte order, any aligned width on a
/// little-endian target, where lane `i` of a narrower view is the bytes from
/// `i` times its width. An integer of at most 64 bits serves any load inside
/// it, its bits counted from the low end the byte order puts there.
fn sliced_from<T: Target>(
    ssa: &SsaFunction<T>,
    available: &[(MemoryLocation<T>, SsaVarId)],
    parts: &[(MemoryLocation<T>, SsaVarId, u32)],
    location: &MemoryLocation<T>,
    order: Endianness,
) -> Option<Sliced> {
    let MemoryLocation::Indirect(load) = location else {
        return None;
    };
    let bits = load.size_bits.filter(|bits| *bits > 0 && *bits <= 128)?;
    if load.index.is_some() || load.address_space.is_some() {
        return None;
    }
    let end = load.offset_bits.checked_add(i64::from(bits))?;
    // Within one lane a segment store wrote: the lane's bits, from the bit
    // the lane starts at, on a little-endian target where they lie in order.
    let in_part = parts.iter().find_map(|(known, value, start)| {
        let MemoryLocation::Indirect(cell) = known else {
            return None;
        };
        let size = cell.size_bits?;
        let cell_end = cell.offset_bits.checked_add(i64::from(size))?;
        let inside = cell.base == load.base
            && cell.index.is_none()
            && cell.address_space.is_none()
            && cell.offset_bits <= load.offset_bits
            && end <= cell_end;
        if !inside || order != Endianness::Little {
            return None;
        }
        let from = start
            .checked_add(u32::try_from(load.offset_bits.checked_sub(cell.offset_bits)?).ok()?)?;
        from.is_multiple_of(bits).then_some(Sliced {
            value: *value,
            from,
            bits,
            at_start: false,
        })
    });
    if in_part.is_some() {
        return in_part;
    }
    available.iter().find_map(|(known, value)| {
        let MemoryLocation::Indirect(cell) = known else {
            return None;
        };
        let size = cell.size_bits?;
        let cell_end = cell.offset_bits.checked_add(i64::from(size))?;
        if cell.base != load.base
            || cell.index.is_some()
            || cell.address_space.is_some()
            || cell.offset_bits > load.offset_bits
            || end > cell_end
            || size <= bits
        {
            return None;
        }
        let from = u32::try_from(load.offset_bits.checked_sub(cell.offset_bits)?).ok()?;
        let at_start = from == 0;
        let held = ssa.variable(*value)?.var_type();
        if T::bit_width(held) != Some(size) {
            return None;
        }
        match T::vector_shape(held) {
            Some(shape) => {
                let aligned = from.is_multiple_of(bits) && size.is_multiple_of(bits);
                let laid = order == Endianness::Little || shape.lane_bits == bits;
                (aligned && laid).then_some(Sliced {
                    value: *value,
                    from,
                    bits,
                    at_start,
                })
            }
            // Any other value is the bits its type states, whatever their
            // width: an integer shifted down, or a value no integer holds (an
            // x87 extended float) sliced.
            None => Some(Sliced {
                value: *value,
                from: match order {
                    Endianness::Little => from,
                    Endianness::Big => size.checked_sub(from)?.checked_sub(bits)?,
                },
                bits,
                at_start,
            }),
        }
    })
}

/// The elements a segment store `op` writes of `extent`, each a cell holding
/// a lane of one of its values: lane `j` of segment `m` is element `j *
/// segments + m` interleaved, `m * lanes + j` consecutive. Nothing for any
/// other operation, a masked store, or an extent of no known place.
fn segment_parts<T: Target>(
    ssa: &SsaFunction<T>,
    op: &SsaOp<T>,
    extent: &MemoryLocation<T>,
) -> Vec<(MemoryLocation<T>, SsaVarId, u32)> {
    let (
        SsaOp::VectorSegmentStore {
            values,
            mask: None,
            vector_type,
            segments,
            layout,
            ..
        },
        MemoryLocation::Indirect(cell),
    ) = (op, extent)
    else {
        return Vec::new();
    };
    let Some(shape) = T::vector_shape(vector_type) else {
        return Vec::new();
    };
    let (lane_bits, lanes) = (shape.lane_bits, shape.lane_count);
    let element = |segment: u32, lane: u32| match layout {
        VectorSegmentLayout::Interleaved => lane.checked_mul(*segments)?.checked_add(segment),
        VectorSegmentLayout::Consecutive => segment.checked_mul(lanes)?.checked_add(lane),
    };
    let mut parts = Vec::new();
    for (segment, value) in (0u32..).zip(values) {
        if ssa
            .variable(*value)
            .map(|variable| T::bit_width(variable.var_type()))
            != Some(T::bit_width(vector_type))
        {
            return Vec::new();
        }
        for lane in 0..lanes {
            let Some(offset) = element(segment, lane)
                .and_then(|element| i64::from(element).checked_mul(i64::from(lane_bits)))
                .and_then(|offset| cell.offset_bits.checked_add(offset))
            else {
                return Vec::new();
            };
            let part = IndirectLocation::new(
                cell.base,
                None,
                0,
                offset,
                Some(lane_bits),
                None,
                cell.ptr_size,
            );
            let Some(start) = lane.checked_mul(lane_bits) else {
                return Vec::new();
            };
            parts.push((MemoryLocation::Indirect(part), *value, start));
        }
    }
    parts
}

/// Replaces the load at position `instr` of `block` by `bits` from bit
/// `from` of `value` ([`sliced_from`]): the lane a reinterpretation of a vector in lanes that
/// wide holds there, an integer shifted down and narrowed, or, for a value no
/// integer holds, its bits sliced, read as `read_type`.
///
/// # Returns
///
/// Whether the load was replaced.
///
/// # Errors
///
/// Returns an error when the editor refuses an insertion or the replacement.
fn slice_load<T: Target>(
    editor: &mut SsaEditor<'_, T>,
    dest: SsaVarId,
    read_type: &T::Type,
    value: SsaVarId,
    (from, bits): (u32, u32),
    (block, instr): (usize, usize),
) -> Result<bool> {
    let Some(held) = editor
        .function()
        .variable(value)
        .map(|variable| variable.var_type().clone())
    else {
        return Ok(false);
    };
    let Some(size) = T::bit_width(&held) else {
        return Ok(false);
    };
    let mut rows = Restating::of(editor.function(), (block, instr), instr);
    if T::vector_shape(&held).is_some() {
        let lanes = size.checked_div(bits).unwrap_or(0);
        let Some(view) =
            VectorShape::new(lanes, VectorLaneKind::Integer, bits, size).and_then(T::vector_type)
        else {
            return Ok(false);
        };
        let Some(lane_type) = VectorShape::new(lanes, VectorLaneKind::Integer, bits, size)
            .and_then(T::vector_lane_type)
        else {
            return Ok(false);
        };
        let relaid = rows.define(editor, &view, |dest| SsaOp::VectorReinterpret {
            dest,
            value,
            target_type: view.clone(),
        })?;
        let lane = rows.define(editor, &lane_type, |dest| SsaOp::VectorExtract {
            dest,
            vector: relaid,
            lane: from.checked_div(bits).unwrap_or(0),
        })?;
        editor.replace_instruction_op(
            block,
            rows.at(),
            SsaOp::reinterpretation(dest, lane, read_type.clone(), &lane_type),
        )?;
        return Ok(true);
    }
    let (Some(wide), Some(narrow), Some(amount_type)) = (
        T::integer_type(size, false),
        T::integer_type(bits, false),
        T::integer_type(32, true),
    ) else {
        // As wide as no integer: the bits sliced out where they stand.
        let Some(count) = T::integer_type(32, false) else {
            return Ok(false);
        };
        let offset = rows.define(editor, &count, |dest| SsaOp::Const {
            dest,
            value: ConstValue::U32(from),
        })?;
        let length = rows.define(editor, &count, |dest| SsaOp::Const {
            dest,
            value: ConstValue::U32(bits),
        })?;
        editor.replace_instruction_op(
            block,
            rows.at(),
            SsaOp::VectorSlice {
                dest,
                vector: value,
                offset,
                length,
                target_type: read_type.clone(),
            },
        )?;
        return Ok(true);
    };
    let as_integer = if held == wide {
        value
    } else {
        rows.define(editor, &wide, |dest| {
            SsaOp::reinterpretation(dest, value, wide.clone(), &held)
        })?
    };
    let shifted = if from == 0 {
        as_integer
    } else {
        let amount = rows.define(editor, &amount_type, |dest| SsaOp::Const {
            dest,
            value: ConstValue::I32(i32::try_from(from).unwrap_or(i32::MAX)),
        })?;
        rows.define(editor, &wide, |dest| SsaOp::Shr {
            dest,
            value: as_integer,
            amount,
            unsigned: true,
            flags: None,
        })?
    };
    let narrowed = rows.define(editor, &narrow, |dest| SsaOp::IntConv {
        dest,
        operand: shifted,
        target: narrow.clone(),
        overflow_check: false,
        unsigned: true,
    })?;
    editor.replace_instruction_op(
        block,
        rows.at(),
        SsaOp::reinterpretation(dest, narrowed, read_type.clone(), &narrow),
    )?;
    Ok(true)
}

/// Records `value` as the live contents of `location`, replacing any entry for
/// the same cell.
///
/// Matches on exact equality rather than [`MemoryLocation::must_alias`] so a
/// location keeps a single slot: the same cell is updated in place, and a
/// distinct-but-aliasing cell (already invalidated by the caller) gets its own
/// entry.
///
/// # Arguments
///
/// * `available` - Availability map to update.
/// * `location` - The location whose contents are now known.
/// * `value` - The value the location holds.
fn set_available<T: Target>(
    available: &mut Vec<(MemoryLocation<T>, SsaVarId)>,
    location: MemoryLocation<T>,
    value: SsaVarId,
) {
    if let Some(slot) = available
        .iter_mut()
        .find(|(known, _)| *known == location)
        .map(|(_, existing)| existing)
    {
        *slot = value;
        return;
    }
    available.push((location, value));
}

/// Applies planned rewrites in one checked editor session.
///
/// A forward is only completed when *every* use of the redundant value could be
/// replaced - the editor's dominance check may refuse some - otherwise the
/// access stays and only the replaced uses benefit.
///
/// An edit the verifier refuses unwinds the whole batch, is recorded declined,
/// and the function is reported unchanged; only fully applied
/// batches emit the [`EventKind::LoadForwarded`] / [`EventKind::DeadStoreRemoved`]
/// summary events.
///
/// # Arguments
///
/// * `ssa` - The SSA function to rewrite in place.
/// * `env` - The pass environment: where events are recorded, naming the method.
/// * `rewrites` - The proven-safe rewrites to apply, from [`MemoryPlanner::rewrites`].
/// * `folds` - The image loads to fold, from [`MemoryPlanner::image_folds`]. Each load is
///   rewritten in place into the constant, so it keeps its value and its
///   readers.
///
/// # Returns
///
/// `true` if any load was forwarded or folded, or any dead store removed.
fn apply_rewrites<T>(
    ssa: &mut SsaFunction<T>,
    env: &PassEnv<'_, T>,
    rewrites: Vec<Rewrite<T>>,
    folds: Vec<Fold<T>>,
) -> bool
where
    T: Target,
{
    let mut forwarded = 0usize;
    let mut dead_stores = 0usize;
    let mut dead_loads = 0usize;
    let mut image_folds = 0usize;
    let mut rejoined = 0usize;
    // Taken before the edit, which moves the loads it folds and removes the
    // dead ones: once each is a constant or gone, only this says the function
    // read the image there, and whether it entered what it read.
    let entered = ssa.entered_values();
    let read_at = |block: usize,
                   instr: usize,
                   address: u64,
                   len: u64,
                   value_type: T::Type,
                   value: Option<ConstValue<T>>| {
        let instruction = ssa
            .block(block)
            .and_then(|body| body.instructions().get(instr));
        ImageRead {
            address,
            len,
            instruction: instruction.and_then(SsaInstruction::id),
            original: instruction.map(|instruction| instruction.original().clone()),
            value_type,
            value,
            entered: instruction
                .and_then(|instruction| instruction.op().dest())
                .is_some_and(|dest| entered.contains(&dest)),
        }
    };
    let reads: Vec<ImageRead<T>> = folds
        .iter()
        .map(|fold| {
            read_at(
                fold.block,
                fold.instr,
                fold.address,
                fold.len,
                fold.read_type.clone(),
                fold.values.first().map(|(_, value)| value.clone()),
            )
        })
        .chain(rewrites.iter().filter_map(|rewrite| match rewrite {
            Rewrite::DeadImageLoad {
                block,
                instr,
                address,
                len,
                read_type,
            } => Some(read_at(
                *block,
                *instr,
                *address,
                *len,
                read_type.clone(),
                None,
            )),
            _ => None,
        }))
        .collect();
    // Each completed forward's redundant value, to the value that replaced it.
    let mut replaced: FxHashMap<SsaVarId, SsaVarId> = FxHashMap::default();
    // The value standing for `value` once the completed forwards are applied:
    // a forward's redundant value has no definition left, so anything built
    // after it - a later forward, a composition's piece - reads what replaced
    // it. A chain is finite: each step replaces a value with one planned
    // earlier, and a completed forward is recorded once. The bound only guards
    // the loop.
    let surviving = |replaced: &FxHashMap<SsaVarId, SsaVarId>, value: SsaVarId| {
        let mut source = value;
        for _ in 0..=replaced.len() {
            match replaced.get(&source) {
                Some(next) => source = *next,
                None => break,
            }
        }
        source
    };

    // A composition inserts its pieces ahead of its load, so it runs after
    // every other rewrite, from the end of each block back: no insertion then
    // moves a position a rewrite still to run names.
    let (mut composes, rewrites): (Vec<Rewrite<T>>, Vec<Rewrite<T>>) = rewrites
        .into_iter()
        .partition(|rewrite| matches!(rewrite, Rewrite::Compose { .. } | Rewrite::Slice { .. }));
    composes.sort_by_key(|rewrite| match rewrite {
        Rewrite::Compose { block, instr, .. } | Rewrite::Slice { block, instr, .. } => {
            Reverse((*block, *instr))
        }
        _ => Reverse((0, 0)),
    });
    // A load into a version of a slot the function reads as storage also
    // writes the slot: forwarded or unread, the write stays.
    let slots = ssa.storage_slots();
    let report = env.edit(ssa, SsaEditOptions::new(), |editor| {
        let writes_slot = |editor: &SsaEditor<'_, T>, block: usize, instr: usize| {
            editor
                .function()
                .block(block)
                .and_then(|this| this.instruction(instr))
                .is_some_and(|this| slots.written_by(editor.function(), this.op()))
        };
        // From the end of each block back, so a segment load's further
        // constants, inserted after it, move no position a fold still to
        // run names.
        let mut folds = folds;
        folds.sort_by_key(|fold| Reverse((fold.block, fold.instr)));
        for fold in folds {
            let mut values = fold.values.into_iter();
            let Some((dest, value)) = values.next() else {
                continue;
            };
            let op = SsaOp::Const { dest, value };
            match fold.dest_type {
                Some(dest_type) => {
                    editor.replace_instruction_op_as(fold.block, fold.instr, op, dest_type)?;
                }
                None => editor.replace_instruction_op(fold.block, fold.instr, op)?,
            }
            // The load's other results, after it.
            let mut rows = Restating::of(
                editor.function(),
                (fold.block, fold.instr),
                fold.instr.saturating_add(1),
            );
            for (dest, value) in values {
                rows.insert(editor, SsaOp::Const { dest, value })?;
            }
            image_folds = image_folds.saturating_add(1);
        }
        for rewrite in rewrites {
            match rewrite {
                Rewrite::Forward {
                    redundant,
                    read_type,
                    available,
                    block,
                    instr,
                } => {
                    let source = surviving(&replaced, available);
                    if let Some(read_type) = read_type {
                        // The load becomes the reinterpretation, and its
                        // result keeps its readers and its type.
                        let held = editor
                            .function()
                            .variable(source)
                            .map(|variable| variable.var_type().clone())
                            .unwrap_or_else(T::unknown_type);
                        editor.replace_instruction_op(
                            block,
                            instr,
                            SsaOp::reinterpretation(redundant, source, read_type, &held),
                        )?;
                        forwarded = forwarded.saturating_add(1);
                        continue;
                    }
                    let result = editor.replace_uses_checked(redundant, source);
                    if result.is_complete() {
                        if !writes_slot(editor, block, instr) {
                            editor.nop_instruction(block, instr)?;
                        }
                        replaced.insert(redundant, source);
                        forwarded = forwarded.saturating_add(1);
                    }
                }
                Rewrite::DeadStore { block, instr, .. } => {
                    editor.nop_instruction(block, instr)?;
                    dead_stores = dead_stores.saturating_add(1);
                }
                Rewrite::DeadImageLoad { block, instr, .. }
                | Rewrite::DeadLoad { block, instr } => {
                    if !writes_slot(editor, block, instr) {
                        editor.nop_instruction(block, instr)?;
                        dead_loads = dead_loads.saturating_add(1);
                    }
                }
                Rewrite::Rejoin {
                    value,
                    addr,
                    access,
                    block,
                    stores,
                } => {
                    let Some((last, parts)) = stores.split_last() else {
                        continue;
                    };
                    let value = surviving(&replaced, value);
                    let Some(value_type) = editor
                        .function()
                        .variable(value)
                        .map(|variable| variable.var_type().clone())
                    else {
                        continue;
                    };
                    let op = if T::vector_shape(&value_type).is_some() {
                        SsaOp::VectorStore {
                            addr,
                            value,
                            vector_type: value_type,
                            access,
                        }
                    } else {
                        SsaOp::StoreIndirect {
                            addr,
                            value,
                            value_type,
                            access,
                        }
                    };
                    for part in parts {
                        editor.nop_instruction(block, *part)?;
                    }
                    editor.replace_instruction_op(block, *last, op)?;
                    rejoined = rejoined.saturating_add(1);
                }
                Rewrite::Compose { .. } | Rewrite::Slice { .. } => {}
            }
        }
        for compose in composes {
            let done = match compose {
                Rewrite::Compose {
                    dest,
                    read_type,
                    bits,
                    pieces,
                    block,
                    instr,
                } => {
                    let pieces: Vec<Piece> = pieces
                        .into_iter()
                        .map(|piece| Piece {
                            value: surviving(&replaced, piece.value),
                            ..piece
                        })
                        .collect();
                    compose_load(editor, dest, &read_type, bits, &pieces, (block, instr))?
                }
                Rewrite::Slice {
                    dest,
                    read_type,
                    value,
                    at_start,
                    from,
                    bits,
                    block,
                    instr,
                } => {
                    let value = surviving(&replaced, value);
                    let sliced = slice_load(
                        editor,
                        dest,
                        &read_type,
                        value,
                        (from, bits),
                        (block, instr),
                    )?;
                    if sliced && at_start {
                        editor.note_whole(value, dest, None);
                    }
                    sliced
                }
                _ => false,
            };
            if done {
                forwarded = forwarded.saturating_add(1);
            }
        }
        Ok(())
    });

    if let Err(error) = report {
        env.declined("memory rewrites", &error);
        return false;
    }
    for read in reads {
        ssa.update_facts(|facts| T::record_image_read(facts, read));
    }
    if forwarded > 0 {
        env.record(EventKind::LoadForwarded).message(format!(
            "forwarded {forwarded} load(s) from available memory"
        ));
    }
    if dead_stores > 0 {
        env.record(EventKind::DeadStoreRemoved)
            .message(format!("removed {dead_stores} dead store(s)"));
    }
    if image_folds > 0 {
        env.record(EventKind::ImageLoadFolded).message(format!(
            "folded {image_folds} load(s) of read-only image data"
        ));
    }
    if dead_loads > 0 {
        env.record(EventKind::InstructionRemoved)
            .message(format!("removed {dead_loads} dead load(s) of image data"));
    }
    if rejoined > 0 {
        env.record(EventKind::CopyPropagated)
            .message(format!("stored {rejoined} value(s) copied in parts whole"));
    }
    forwarded > 0 || dead_stores > 0 || image_folds > 0 || dead_loads > 0 || rejoined > 0
}

/// Memory optimization pass.
///
/// Runs store-to-load forwarding, redundant load elimination, and dead store
/// elimination, all gated on Memory SSA alias proofs.
///
/// # Modification scope
///
/// [`ModificationScope::InstructionsOnly`] - replaces uses and nops
/// instructions, never touching the CFG.
#[derive(Debug, Default, Clone, Copy)]
pub struct MemoryOptimizationPass;

impl<T> FunctionPass<T> for MemoryOptimizationPass
where
    T: Target,
    T::MethodRef: Send + Sync,
{
    /// Returns this pass's unique short name for logging.
    fn name(&self) -> &'static str {
        "memory-optimization"
    }

    /// Returns this pass's human-readable description.
    fn description(&self) -> &'static str {
        "Forward stores to loads, drop redundant loads, and remove dead stores"
    }

    /// Returns the IR scope this pass may modify.
    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::InstructionsOnly
    }

    /// Reports whether this pass leaves the SSA form intact for the next pass.
    fn repairs_ssa(&self) -> bool {
        true
    }

    /// Runs memory optimization on `ssa` with the host's facts.
    ///
    /// Two phases. First the loads of read-only image data fold
    /// (`plan_image_folds`), round after round until none does, since a fold can
    /// form the address the next one reads; each round is planned over a fresh
    /// Memory SSA. Then the rewrites the alias model proves safe (`plan_rewrites`)
    /// and the dead loads of image cells (`plan_dead_image_loads`) are planned over
    /// the folded function, using the Memory SSA of the round that folded nothing,
    /// and applied in one checked editor session (`apply_rewrites`). A clean
    /// function pays for one analysis.
    ///
    /// A budget the analysis runs out of is reported as
    /// [`EventKind::BudgetExhausted`], and the work stops there: an empty Memory
    /// SSA proves nothing, and fewer folds are only less precise.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function to rewrite in place.
    /// * `env` - The pass environment: where events are recorded, naming the
    ///   method, and the context, budget and range facts the pass reads.
    ///
    /// # Returns
    ///
    /// `true` if any load was forwarded or folded, or any dead store removed.
    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let context = env.context();
        // Every rewrite is of a load, a read or a store: one is folded,
        // forwarded or removed, and a store is what a load is forwarded from
        // and what dies. A static access that may run its type's initializer
        // is one where the function's memory knows the initializer has run.
        // A function with none of them, whatever else it does to memory, has
        // nothing for the pass to do.
        let locator = MemoryLocator::new(ssa, context.machine());
        let rewritable = ssa.iter_blocks().any(|(block_idx, block)| {
            block
                .instructions()
                .iter()
                .enumerate()
                .any(|(instr, instruction)| {
                    matches!(
                        locator.classify(instruction.op(), block_idx, instr),
                        Some(
                            MemoryOp::Load { .. }
                                | MemoryOp::Read { .. }
                                | MemoryOp::Store { .. }
                                | MemoryOp::Initializing { .. }
                        )
                    )
                })
        });
        if !rewritable {
            return Ok(false);
        }
        // Folding first, to its own fixpoint. A folded load is the constant it
        // read, and an address built from that constant only then names the cell
        // every other copy of it names: planned together, a store through one
        // copy of a literal-pool address and a load through another were never
        // matched, and `uidget` stored `0` and read it back.
        let mut changed = false;
        let mut image_bytes_spent = 0usize;
        // The Memory SSA of the function the last round left unfolded, which is the
        // one the rewrites are planned over: the function has not changed since.
        // The first round reads the one the passes before this one left true.
        let mem_ssa = loop {
            let mem_ssa = if changed {
                Arc::new(MemorySsa::build(ssa, context))
            } else {
                env.memory_ssa(ssa)
            };
            if let Some(unfinished) = mem_ssa.unfinished() {
                if let Some(exhaustion) = unfinished.exhaustion() {
                    env.exhausted(exhaustion);
                }
                return Ok(changed);
            }
            if let Some(exhaustion) = mem_ssa.coarsened() {
                env.exhausted(exhaustion);
            }
            let (folds, exhaustion) =
                MemoryPlanner::new(ssa, &mem_ssa, context).image_folds(&mut image_bytes_spent);
            if let Some(exhaustion) = exhaustion {
                env.exhausted(exhaustion);
                return Ok(changed | apply_rewrites(ssa, env, Vec::new(), folds));
            }
            if folds.is_empty() {
                break mem_ssa;
            }
            if !apply_rewrites(ssa, env, Vec::new(), folds) {
                return Ok(changed);
            }
            changed = true;
        };
        // Every read the image maps whole is kept with the function: a later step
        // that no longer has the image knows it cannot fault.
        if size_of::<T::FunctionFacts>() > 0
            && let Some(image) = context.image()
        {
            let mapped: Vec<(u64, u64)> = mem_ssa
                .operations()
                .iter()
                .filter_map(|op| match op {
                    MemoryOp::Load {
                        location: MemoryLocation::Indirect(cell),
                        ..
                    } if cell.index.is_none() => cell.placed_in_image(image, None),
                    _ => None,
                })
                .collect();
            for (address, len) in mapped {
                if ssa.update_facts(|facts| T::record_mapped_read(facts, address, len)) {
                    changed = true;
                }
            }
        }
        let rewrites = {
            let planner = MemoryPlanner::new(ssa, &mem_ssa, context);
            let mut rewrites = planner.rewrites();
            let rewritten: FxHashSet<(usize, usize)> = rewrites
                .iter()
                .flat_map(|rewrite| match *rewrite {
                    Rewrite::Forward { block, instr, .. }
                    | Rewrite::Compose { block, instr, .. }
                    | Rewrite::Slice { block, instr, .. }
                    | Rewrite::DeadStore { block, instr }
                    | Rewrite::DeadImageLoad { block, instr, .. }
                    | Rewrite::DeadLoad { block, instr } => vec![(block, instr)],
                    Rewrite::Rejoin {
                        block, ref stores, ..
                    } => stores.iter().map(|instr| (block, *instr)).collect(),
                })
                .collect();
            let forwarded: FxHashSet<SsaVarId> = rewrites
                .iter()
                .flat_map(|rewrite| match rewrite {
                    Rewrite::Forward { available, .. } => vec![*available],
                    Rewrite::Compose { pieces, .. } => {
                        pieces.iter().map(|piece| piece.value).collect()
                    }
                    Rewrite::Slice { value, .. } | Rewrite::Rejoin { value, .. } => vec![*value],
                    _ => Vec::new(),
                })
                .collect();
            let (dead, unfinished) = planner.dead_image_loads(&rewritten, &forwarded);
            match unfinished {
                // What is left of a round the interrupt stopped is not
                // applied: the run it was part of fails.
                Some(Unfinished::Interrupted) => return Ok(changed),
                Some(Unfinished::Exhausted(exhaustion)) => env.exhausted(exhaustion),
                None => {}
            }
            rewrites.extend(dead);
            rewrites
        };
        if rewrites.is_empty() {
            // Nothing a dominating store or load answers: what is left is the
            // loads that read a frame cell through a merge.
            let Some(entry_stack_pointer) = ssa.entry_stack_pointer() else {
                return Ok(changed);
            };
            let anchors = FrameAnchors::kept(ssa, entry_stack_pointer, context.machine().ptr_size);
            // A plan the interrupt stopped is not applied: the run it is part
            // of fails.
            let Ok(promotion) = CellPromotion::plan(ssa, &mem_ssa, &anchors, context.probe())
            else {
                return Ok(changed);
            };
            return Ok(promotion.apply(ssa, env) || changed);
        }
        Ok(apply_rewrites(ssa, env, rewrites, Vec::new()) || changed)
    }
}

/// What [`release_execution_operands`] removed with the operands it released.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Released {
    /// How many definitions went with the operands.
    pub removed: usize,
    /// The budgets the analyses the removals were judged by ran out of, each
    /// once at the greatest demand: each left in place what only it would
    /// have shown unread.
    pub exhausted: Vec<Exhaustion>,
}

/// Drops the operands only static execution reads and removes the computation,
/// loads and frame saves that existed only for them.
///
/// # Errors
///
/// Returns an error if repairing the function after removals fails, or
/// [`Interrupted`] if `context`'s interrupt stopped an analysis.
pub fn release_execution_operands<T: Target>(
    ssa: &mut SsaFunction<T>,
    context: &AnalysisContext<'_>,
    execution_input: impl Fn(CallInputKey) -> bool,
) -> Result<Option<Released>> {
    let refused = Allowance::new(*context.budget());
    let finished = |unfinished: Option<Unfinished>| -> Result<bool> {
        match unfinished {
            None => Ok(true),
            Some(Unfinished::Exhausted(exhaustion)) => {
                refused.refuse(exhaustion);
                Ok(false)
            }
            Some(Unfinished::Interrupted) => Err(Interrupted.into()),
        }
    };
    let releases = ssa
        .iter_instructions()
        .any(|(_, _, instruction)| match instruction.op() {
            SsaOp::Return { transfer, .. } => transfer.is_some(),
            SsaOp::IndirectBranch { state, .. } => !state.is_empty(),
            SsaOp::Call(call) => call
                .implicit_inputs
                .iter()
                .any(|input| execution_input(input.key)),
            _ => false,
        });
    if !releases {
        let _ = ssa.strip_execution_operands(execution_input);
        return Ok(None);
    }
    let before = MemorySsa::build(ssa, context);
    finished(before.unfinished())?;
    let dead_before = dead_frame_stores(ssa, &before, context);
    let mut released = ssa.strip_execution_operands(execution_input);
    if released.is_empty() {
        return Ok(None);
    }
    let released_with = |removed: usize| {
        Ok(Some(Released {
            removed,
            exhausted: refused.exhausted(),
        }))
    };
    let options = SsaEditOptions::new();
    let mut reached: BTreeSet<InstrId> = BTreeSet::new();
    let mut removed = 0usize;
    loop {
        let mut walked: BTreeSet<SsaVarId> = BTreeSet::new();
        while let Some(value) = released.pop() {
            if !walked.insert(value) {
                continue;
            }
            let Some(recorded) = ssa.recorded_definition(value) else {
                continue;
            };
            if let Some(id) = recorded.instruction().id() {
                reached.insert(id);
            }
            recorded.op().for_each_use(|read| released.push(read));
        }
        let mut unchanged: Option<MemorySsa<T>> = None;
        loop {
            let memory = MemorySsa::build(ssa, context);
            let (loads, unfinished) = unread_loads(ssa, &memory, context);
            finished(unfinished)?;
            let mut sites: Vec<(usize, usize)> = Vec::new();
            for (block_idx, block) in ssa.blocks().iter().enumerate() {
                for (instr_idx, instruction) in block.instructions().iter().enumerate() {
                    let op = instruction.op();
                    let removable = op.dest().is_some_and(|dest| {
                        (op.effects().removable_when_unused() && !matches!(op, SsaOp::Pop { .. }))
                            || loads.contains(&dest)
                    });
                    if removable && instruction.id().is_some_and(|id| reached.contains(&id)) {
                        sites.push((block_idx, instr_idx));
                    }
                }
            }
            if sites.is_empty() {
                unchanged = Some(memory);
                break;
            }
            let mut round = 0;
            ssa.edit(options, |editor| {
                round = editor.remove_unread_instructions(sites).len();
                Ok(())
            })?;
            if round == 0 {
                break;
            }
            removed = removed.saturating_add(round);
        }
        if removed == 0 {
            return released_with(0);
        }
        let memory = unchanged.unwrap_or_else(|| MemorySsa::build(ssa, context));
        if !finished(memory.unfinished())? {
            return released_with(removed);
        }
        let saves: BTreeSet<InstrId> = dead_frame_stores(ssa, &memory, context)
            .difference(&dead_before)
            .copied()
            .collect();
        let mut sites: Vec<(usize, usize)> = Vec::new();
        for (block_idx, block) in ssa.blocks().iter().enumerate() {
            for (instr_idx, instruction) in block.instructions().iter().enumerate() {
                if instruction.id().is_some_and(|id| saves.contains(&id)) {
                    sites.push((block_idx, instr_idx));
                    instruction.op().for_each_use(|read| released.push(read));
                }
            }
        }
        if sites.is_empty() {
            return released_with(removed);
        }
        let mut round = 0;
        let report = ssa.edit(options, |editor| {
            round = editor.remove_unread_instructions(sites).len();
            Ok(())
        })?;
        if round == 0 {
            return released_with(removed);
        }
        removed = removed.saturating_add(round);
        released = report.variables.remap_ids(released);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::cache::MemorySsaOf,
        events::NullListener,
        ir::{
            Callee,
            function::SsaFunctionBuilder,
            ops::{AtomicAccessWidth, AtomicOrdering, FenceKind},
        },
        testing::{MACHINE, MockTarget, MockType, mock_i32, mock_ptr},
    };

    /// A function that calls, exchanges a word atomically and fences, and
    /// with `stores` stores to the word too, returning what it exchanged.
    fn calls_and_barriers(stores: bool) -> SsaFunction<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 4);
        builder
            .in_block(0, |block| {
                let addr = block.const_value(mock_ptr(), ConstValue::NativeUInt(0x1000))?;
                let value = block.const_i32(mock_i32(), 100)?;
                block.call_void(Callee::Direct(7), vec![addr])?;
                if stores {
                    block.store_indirect(addr, value, MockType::I32)?;
                }
                let old = block.atomic_exchange(
                    mock_i32(),
                    addr,
                    value,
                    AtomicOrdering::AcqRel,
                    AtomicAccessWidth::Bits32,
                    AccessQualifiers::FLAT,
                )?;
                block.fence(FenceKind::Acquire)?;
                block.ret(Some(old))
            })
            .unwrap();
        builder.finish().unwrap()
    }

    /// **A function that neither loads, reads nor stores is left without
    /// building its memory.** Its call, atomic exchange and fence touch
    /// memory, but nothing of them is folded, forwarded or removed: the pass
    /// changes nothing and keeps no memory SSA of it. The control: the same
    /// function with a store has its memory built and kept.
    #[test]
    fn a_function_of_calls_and_barriers_builds_no_memory() {
        for (stores, kept) in [(false, 0), (true, 1)] {
            let mut ssa = calls_and_barriers(stores);
            let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));
            let changed = MemoryOptimizationPass.run(&mut ssa, &env);
            assert_eq!(changed, Ok(false), "{ssa}");
            assert_eq!(
                ssa.analyses().kept_keys::<MemorySsaOf<MockTarget>>(),
                kept,
                "stores: {stores}"
            );
        }
    }
}

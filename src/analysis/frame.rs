//! The function's own frame: where it is addressed from, and where it stops
//! being private to the function.
//!
//! A cell wholly below the entry stack pointer belongs to the function
//! ([`FrameAnchors::cell`]), and nothing outside it can name the cell until
//! an address of the frame leaves: [`EscapedFrom`] says where one does, over
//! every value the points-to relation says may hold one.

use std::{ops::Range, sync::Arc};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    analysis::{
        address::{AddressWalk, alignment_mask},
        cfg::SsaCfg,
        memory::MemoryLocation,
        pointsto::PointsTo,
        range::ValueRange,
    },
    graph::GraphBase,
    ir::{
        function::{PartSet, SsaFunction},
        instruction::{InstructionRole, SsaInstruction},
        ops::{SsaEffectKind, SsaOp},
        store::Analysis,
        variable::SsaVarId,
    },
    pointer::PointerSize,
    target::Target,
};

/// What an operation does with a frame-derived operand.
enum OperandFate {
    /// Accesses memory through it, or branches on it: nothing learns the
    /// address.
    Contained,
    /// Computes new values from it, which may carry the address in turn.
    Carries,
    /// Hands it somewhere this function does not control.
    Leaves,
}

impl OperandFate {
    /// Classifies how `instruction` uses the frame-derived `value`: as its
    /// operation does ([`Self::of`]), but for a store that stages a call's
    /// stack arguments ([`InstructionRole::Argument`]), which hands the value
    /// to the call that takes it and is contained: that call names the value
    /// among its own operands, and its use decides.
    ///
    /// # Arguments
    ///
    /// * `instruction` - The using instruction.
    /// * `value` - The frame-derived operand.
    fn of_instruction<T: Target>(instruction: &SsaInstruction<T>, value: SsaVarId) -> Self {
        match instruction.op() {
            // The call that takes what a store staging its stack arguments
            // writes names the value itself ([`InstructionRole::Argument`]).
            SsaOp::StoreIndirect {
                addr,
                value: stored,
                ..
            } if *stored == value
                && *addr != value
                && instruction.role() == Some(InstructionRole::Argument) =>
            {
                Self::Contained
            }
            op => Self::of(op, value),
        }
    }

    /// Classifies how `op` uses the frame-derived `value`.
    ///
    /// An allow-list: only a memory access's own address operand, a branch
    /// condition, and an argument a call lists everything it touches through and
    /// does not keep ([`Capture::keeps`]) are contained, and only an operation
    /// with no effect beyond its results carries. Every other use leaves: a
    /// store's value, a field or element write, an atomic's operand, an argument
    /// a call may keep or reach in ways it does not state, an intrinsic's
    /// operand, a return or a throw. That is the conservative answer for an
    /// operation this does not recognise.
    ///
    /// A call that lists its accesses ([`CallEffects::accesses`]) and does not
    /// keep an address it is passed reaches that address's memory only through
    /// the accesses it states of it ([`CallLocation::Pointee`]), while it runs:
    /// AAPCS64 hands a `va_list` on as the address of a copy in the caller's
    /// frame, and a callee that only reads it with `va_arg` reads the copy, not
    /// the frame around it. One it returns the address in
    /// ([`CallEffects::result_into`]) hands it to its result, which then holds
    /// an address of the frame itself and is asked of in turn.
    ///
    /// [`CallEffects::result_into`]: crate::ir::ops::CallEffects::result_into
    /// [`Capture::keeps`]: crate::ir::ops::Capture::keeps
    /// [`CallEffects::accesses`]: crate::ir::ops::CallEffects::accesses
    /// [`CallLocation::Pointee`]: crate::ir::ops::CallLocation::Pointee
    ///
    /// # Arguments
    ///
    /// * `op` - The using operation.
    /// * `value` - The frame-derived operand.
    fn of<T: Target>(op: &SsaOp<T>, value: SsaVarId) -> Self {
        match op {
            SsaOp::Branch { .. }
            | SsaOp::BranchCmp { .. }
            | SsaOp::BranchFlags { .. }
            | SsaOp::Switch { .. } => return Self::Contained,
            _ => {}
        }
        if matches!(op.effects().kind, SsaEffectKind::Pure) {
            return Self::Carries;
        }
        if let Some(call) = op.as_call() {
            // Count only values the call actually hands its callee or stages,
            // excluding the host's call-stack position input (`CallData::handed`),
            // matching `pointsto.rs`.
            let uses = call
                .handed()
                .chain(call.staged.iter().map(|staged| staged.value))
                .filter(|used| *used == value)
                .count();
            let confined = call
                .effects
                .as_ref()
                .filter(|effects| effects.accesses().is_some())
                .map_or(0, |effects| {
                    (0u32..)
                        .zip(&call.args)
                        .filter(|(position, arg)| {
                            **arg == value && !effects.captures.keeps(*position)
                        })
                        .count()
                });
            return if uses <= confined {
                Self::Contained
            } else {
                Self::Leaves
            };
        }
        let addresses: [Option<SsaVarId>; 2] = match op {
            SsaOp::CopyBlk {
                dest_addr,
                src_addr,
                ..
            }
            | SsaOp::MoveBlk {
                dest_addr,
                src_addr,
                ..
            }
            | SsaOp::CopyObj {
                dest_addr,
                src_addr,
                ..
            } => [Some(*dest_addr), Some(*src_addr)],
            _ => [op.memory_effect().map(|effect| effect.addr), None],
        };
        let as_address = addresses
            .iter()
            .filter(|address| **address == Some(value))
            .count();
        let mut uses = 0usize;
        op.for_each_use(|used| {
            if used == value {
                uses = uses.saturating_add(1);
            }
        });
        if uses <= as_address {
            Self::Contained
        } else {
            Self::Leaves
        }
    }
}

/// Where an address of a function's frame has left it by.
///
/// **This is the fact that makes a frame cell private to the function's own
/// pointers.** A cell below the entry stack pointer is the function's own, but
/// "own" is not the same as "unreachable": the question is whether anything
/// *else* can name it. A pointer the function was handed cannot, before an
/// address of the frame has left: it was formed by the caller, before this
/// frame existed, so it cannot point into it - the region below the entry
/// stack pointer is dead stack the ABI gives the caller no way to address.
/// `IndirectLocation::may_alias` cannot know that: it is a pure function on
/// two locations, sees two different SSA roots, and must answer "may".
///
/// A callee is a different matter. It reads its stack arguments out of this
/// region by convention, without being handed an address, so a call that
/// does not state its memory stays a barrier to the frame whatever this
/// answers.
///
/// Accessing memory *through* a frame address is not leaving - that is the
/// frame being used. Leaving is any other use: stored into
/// memory as a value, written to a field or element, passed to a call or
/// intrinsic, returned or thrown. A store that stages a call's stack
/// arguments ([`InstructionRole::Argument`]) is no leaving of its own: the
/// call that takes the value names it among its operands, and it is that use
/// that decides, as for a value passed in a register.
#[derive(Debug, Clone, Default)]
pub struct EscapedFrom {
    /// Whether each block is entered with one already out.
    entered: Vec<bool>,
    /// The first instruction in each block that hands one out.
    first: FxHashMap<usize, usize>,
}

impl EscapedFrom {
    /// Where an address of the frame of `ssa` leaves it, over `graph`, the
    /// exception-aware CFG of `ssa`, as `relation`, its points-to relation,
    /// places its values.
    ///
    /// An address leaves where a value that may hold one
    /// ([`PointsTo::holds_frame_address`]) is stored as a value, passed to a
    /// call that may keep it or reach past what it states, returned or
    /// thrown, over every value that may hold one, whatever route it took
    /// there (a number, a load, a call's result).
    /// A function calling one that returns twice, and one whose relation's
    /// solve stopped short, has its frame escaped from its start.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `relation` - Its points-to relation.
    /// * `graph` - Its control flow, its throws to handlers included.
    #[must_use]
    pub fn of<T: Target>(ssa: &SsaFunction<T>, relation: &PointsTo, graph: &SsaCfg<'_, T>) -> Self {
        let mut leaves: Vec<(usize, usize)> = Vec::new();
        for (block, index, instruction) in ssa.iter_instructions() {
            let op = instruction.op();
            let mut leaving = false;
            op.for_each_use(|used| {
                leaving = leaving
                    || (relation.holds_frame_address(used)
                        && matches!(
                            OperandFate::of_instruction(instruction, used),
                            OperandFate::Leaves
                        ));
            });
            if leaving {
                leaves.push((block, index));
            }
        }
        // A call that returns twice (`setjmp`) comes back a second time from
        // whichever later call jumps to it, and the code it resumes reads
        // what the frame holds then: dash's `main` sets `state` before each
        // profile it reads and reads it where `setjmp` returns again. No edge
        // of the function leads from those calls to that code, so its frame
        // is as good as escaped to every call: what each reads is what it
        // may resume.
        let from_start = ssa.calls_returning_twice() || relation.unfinished().is_some();
        Self::spread(&leaves, from_start, graph)
    }

    /// The blocks entered with an address of the frame out, from the
    /// instructions `leaves` hands one out at, over `graph`: a block reached
    /// from one that hands one out, or one entered with one out, is entered
    /// with one out. Every block is where `from_start`.
    fn spread<T: Target>(
        leaves: &[(usize, usize)],
        from_start: bool,
        graph: &SsaCfg<'_, T>,
    ) -> Self {
        let mut first: FxHashMap<usize, usize> = FxHashMap::default();
        for &(block, instr) in leaves {
            first
                .entry(block)
                .and_modify(|at| *at = (*at).min(instr))
                .or_insert(instr);
        }
        let mut entered = vec![from_start; graph.node_count()];
        let mut pending: Vec<usize> = first.keys().copied().collect();
        while let Some(block) = pending.pop() {
            for &successor in graph.block_successors(block) {
                if let Some(seen) = entered.get_mut(successor)
                    && !*seen
                {
                    *seen = true;
                    pending.push(successor);
                }
            }
        }
        Self { entered, first }
    }

    /// Whether an address of the frame has left the function by the time
    /// the instruction at `instr` of `block` runs, it included: a call it is
    /// handed to reads through it there.
    #[must_use]
    pub fn at(&self, block: usize, instr: usize) -> bool {
        self.entered.get(block).copied().unwrap_or(true)
            || self.first.get(&block).is_some_and(|first| *first <= instr)
    }

    /// Whether an address of the frame left the function before the
    /// instruction at `instr` of `block` runs: a store that hands one out
    /// writes through its own address, which is no address it hands out.
    #[must_use]
    pub fn before(&self, block: usize, instr: usize) -> bool {
        self.entered.get(block).copied().unwrap_or(true)
            || self.first.get(&block).is_some_and(|first| *first < instr)
    }

    /// The values of `ssa` it defines where no address of its frame has left
    /// it, where each is defined in it now: an instruction's results where
    /// none has by the time it runs, it included (a call handed one may
    /// return it), a phi's where none has entering its block, and each value
    /// no instruction or phi defines, which the function is entered with,
    /// where none has at its start. An address such a value holds was formed
    /// before any address of the frame was out.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function this was worked out for.
    #[must_use]
    pub fn formed_kept<T: Target>(&self, ssa: &SsaFunction<T>) -> FxHashSet<SsaVarId> {
        let mut kept = FxHashSet::default();
        let mut defined = FxHashSet::default();
        for (block, index, instruction) in ssa.iter_instructions() {
            let out = self.at(block, index);
            for value in instruction.defs() {
                defined.insert(value);
                if !out {
                    kept.insert(value);
                }
            }
        }
        for (block, contents) in ssa.blocks().iter().enumerate() {
            let out = self.before(block, 0);
            for phi in contents.phi_nodes() {
                defined.insert(phi.result());
                if !out {
                    kept.insert(phi.result());
                }
            }
        }
        if !self.before(0, 0) {
            kept.extend(
                ssa.variables()
                    .iter()
                    .map(|variable| variable.id())
                    .filter(|value| !defined.contains(value)),
            );
        }
        kept
    }
}

/// A cell of the function's own frame, by its extent below the value it is
/// measured from: the entry stack pointer wherever the anchor it is addressed
/// from has one place there ([`FrameAnchors::canonical`]), the anchor itself
/// otherwise.
///
/// Two own-frame locations with equal keys name the same bytes: both have an
/// anchor as base, no index and the default address space
/// ([`FrameAnchors::cell`] requires all three), which leaves where the anchor
/// lies, the offset and the width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CellKey {
    /// The anchor the cell is measured from ([`FrameAnchors`]).
    pub anchor: SsaVarId,
    /// Displacement from the anchor, in bits.
    pub offset_bits: i64,
    /// Width of the access, in bits.
    pub size_bits: u32,
}

/// The values the function's own frame is addressed from, each placed
/// relative to the entry stack pointer.
///
/// The entry stack pointer, and each value that rounds an address measured
/// from an anchor down to an alignment (`and esp, -16`). Rounding down moves an
/// address by less than the alignment, so a realigned anchor lies within a
/// known interval of the entry stack pointer, and a cell wholly below the
/// entry stack pointer wherever in that interval its anchor falls is the
/// function's own. A realigned frame - x86 `main`, a function with an
/// over-aligned local - keeps its register saves and locals below such a
/// value, at a distance from the entry stack pointer no constant states.
///
/// And each phi that joins addresses of one place on every path: the stack
/// pointer after an `if` whose arms each made a call, or around a loop that
/// leaves it where it found it.
///
/// And each phi that joins anchors at different places: the stack pointer
/// after an `if` whose arms leave different depths, as an i386 frame
/// addressed off its frame pointer leaves the arguments of several calls
/// pushed until one `add` pops them all. Such a phi lies between the lowest
/// and the highest place its operands have, and is measured from itself
/// ([`Self::canonical`]): no one byte of the frame is its offset on every
/// path. A phi a loop moves further each time round joins its own value,
/// which is no anchor, and lies nowhere known.
#[derive(Debug)]
pub struct FrameAnchors {
    /// Each anchor, with the lowest and the highest place it can have,
    /// measured from the entry stack pointer in bits.
    anchors: FxHashMap<SsaVarId, (i64, i64)>,
    /// Each phi anchor, with the value it is measured from and the bits from
    /// it: one place on every path relative to that value, even where the
    /// value has none relative to entry.
    rooted: FxHashMap<SsaVarId, (SsaVarId, i64)>,
    /// The entry stack pointer, which an anchor of one place is measured from.
    entry: SsaVarId,
    /// Each alignment of the frame: the value it gives, and the alignment in
    /// bytes it rounds down to.
    alignments: Vec<(SsaVarId, u64)>,
}

/// A function's [`FrameAnchors`] as the function keeps them
/// ([`AnalysisStore`](crate::ir::store::AnalysisStore)), by the entry stack
/// pointer they are measured from and the pointer width an alignment is read
/// at: found once per state of the function, however many passes, locations
/// and calls ask.
struct AnchorsOf;

impl Analysis for AnchorsOf {
    type Kept = Option<Arc<FrameAnchors>>;
    type Key = (SsaVarId, PointerSize);
    const READS: PartSet = PartSet::COMPUTATION;
}

impl FrameAnchors {
    /// The anchors of `ssa`'s frame ([`Self::of`]), found once for the
    /// function as it stands and kept with it.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function being analyzed.
    /// * `entry_stack_pointer` - The value the host declared the entry stack pointer.
    /// * `ptr_size` - The target pointer width, which an alignment mask is read at.
    pub fn kept<T: Target>(
        ssa: &SsaFunction<T>,
        entry_stack_pointer: SsaVarId,
        ptr_size: PointerSize,
    ) -> Arc<Self> {
        ssa.analyses().answer::<AnchorsOf, _>(
            ssa.state(),
            (entry_stack_pointer, ptr_size),
            || Arc::new(Self::of(ssa, entry_stack_pointer, ptr_size)),
            |_| true,
        )
    }

    /// Finds the anchors of `ssa`'s frame.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function being analyzed.
    /// * `entry_stack_pointer` - The value the host declared the entry stack pointer.
    /// * `ptr_size` - The target pointer width, which an alignment mask is read at.
    pub fn of<T: Target>(
        ssa: &SsaFunction<T>,
        entry_stack_pointer: SsaVarId,
        ptr_size: PointerSize,
    ) -> Self {
        // An alignment rounds an address down by less than its alignment
        // ([`alignment_mask`]): the bits below it are how far it may move.
        let aligned = |mask: SsaVarId| {
            let alignment = alignment_mask(ssa.const_i64(mask)?, ptr_size)?;
            let slack = i64::try_from(alignment.checked_sub(1)?)
                .ok()?
                .checked_mul(8)?;
            Some((slack, alignment))
        };
        let realignments: Vec<(SsaVarId, SsaVarId, i64, u64)> = ssa
            .blocks()
            .iter()
            .flat_map(|block| block.instructions())
            .filter_map(|instruction| match instruction.op() {
                SsaOp::And {
                    dest, left, right, ..
                } => aligned(*right)
                    .map(|(slack, alignment)| (*dest, *left, slack, alignment))
                    .or_else(|| {
                        aligned(*left).map(|(slack, alignment)| (*dest, *right, slack, alignment))
                    }),
                _ => None,
            })
            .collect();
        let mut alignments = Vec::new();
        let mut anchors: FxHashMap<SsaVarId, (i64, i64)> =
            FxHashMap::from_iter([(entry_stack_pointer, (0, 0))]);
        let mut rooted = FxHashMap::default();
        loop {
            let before = anchors.len();
            for (phi, (root, offset_bits)) in
                merged_anchors(ssa, &anchors, &rooted, entry_stack_pointer, ptr_size)
            {
                let Some(&(low, high)) = anchors.get(&root) else {
                    continue;
                };
                if let (Some(low), Some(high)) =
                    (low.checked_add(offset_bits), high.checked_add(offset_bits))
                {
                    anchors.insert(phi, (low, high));
                    rooted.insert(phi, (root, offset_bits));
                }
            }
            for &(dest, source, slack, alignment) in &realignments {
                if anchors.contains_key(&dest) {
                    continue;
                }
                let address = AddressWalk::new(ssa, ptr_size).normalize(source);
                let Some(&(low, high)) = address
                    .base
                    .value()
                    .filter(|_| address.index.is_none())
                    .and_then(|base| anchors.get(&base))
                else {
                    continue;
                };
                if let (Some(low), Some(high)) = (
                    low.checked_add(address.offset_bits)
                        .and_then(|low| low.checked_sub(slack)),
                    high.checked_add(address.offset_bits),
                ) {
                    anchors.insert(dest, (low, high));
                    alignments.push((dest, alignment));
                }
            }
            if anchors.len() > before {
                continue;
            }
            // Only once nothing more holds one place does a phi of several
            // become an anchor of its own: one that a later anchor would
            // place exactly is placed so.
            let joined = joined_anchors(ssa, &anchors, ptr_size);
            if joined.is_empty() {
                break;
            }
            anchors.extend(joined);
        }
        Self {
            anchors,
            rooted,
            entry: entry_stack_pointer,
            alignments,
        }
    }

    /// The frame's one alignment, by the value it gives and the alignment in
    /// bytes it rounds down to: the anchor an aligned frame's objects are
    /// measured from. `None` where nothing aligns the frame, and equally where
    /// more than one alignment does, of the entry stack pointer or of another
    /// alignment's result, which is more than one anchor and names no single
    /// space.
    #[must_use]
    pub fn alignment(&self) -> Option<(SsaVarId, u64)> {
        match self.alignments.as_slice() {
            [alignment] => Some(*alignment),
            _ => None,
        }
    }

    /// Returns the frame cell `location` names, when it lies wholly below the
    /// entry stack pointer.
    ///
    /// The whole extent, `[offset, offset + size)` from its anchor, has to end
    /// at or below the entry stack pointer wherever the anchor lies: a cell
    /// that straddles it overlaps the return address or the caller's frame,
    /// both of which outlive the function. An access of unknown width, through
    /// an index, or in a qualified address space is never claimed.
    ///
    /// # Arguments
    ///
    /// * `location` - The accessed location.
    pub fn cell<T: Target>(&self, location: &MemoryLocation<T>) -> Option<CellKey> {
        let MemoryLocation::Indirect(cell) = location else {
            return None;
        };
        let anchor = cell.base.value()?;
        let &(_, high) = self.anchors.get(&anchor)?;
        if cell.index.is_some() || cell.address_space.is_some() {
            return None;
        }
        let size_bits = cell.size_bits?;
        let end = cell.offset_bits.checked_add(i64::from(size_bits))?;
        if high.checked_add(end)? > 0 {
            return None;
        }
        let (anchor, offset_bits) = self.canonical(anchor, cell.offset_bits)?;
        Some(CellKey {
            anchor,
            offset_bits,
            size_bits,
        })
    }

    /// Returns the cell of the caller's memory `location` names, when it lies
    /// wholly at or above the entry stack pointer: the stack arguments, the
    /// return address, the caller's frame, all of which outlive the function.
    ///
    /// The whole extent has to start at or above the entry stack pointer
    /// wherever the anchor lies; a cell straddling it is neither the
    /// function's own ([`Self::cell`]) nor the caller's, and is not tracked.
    /// An access of unknown width, through an index, or in a qualified address
    /// space is never claimed.
    ///
    /// # Arguments
    ///
    /// * `location` - The accessed location.
    pub fn caller_cell<T: Target>(&self, location: &MemoryLocation<T>) -> Option<CellKey> {
        let MemoryLocation::Indirect(cell) = location else {
            return None;
        };
        let anchor = cell.base.value()?;
        let &(low, _) = self.anchors.get(&anchor)?;
        if cell.index.is_some() || cell.address_space.is_some() {
            return None;
        }
        let size_bits = cell.size_bits?;
        cell.offset_bits.checked_add(i64::from(size_bits))?;
        if low.checked_add(cell.offset_bits)? < 0 {
            return None;
        }
        let (anchor, offset_bits) = self.canonical(anchor, cell.offset_bits)?;
        Some(CellKey {
            anchor,
            offset_bits,
            size_bits,
        })
    }

    /// Whether `location` lies within `bits` off the entry stack pointer, at
    /// a fixed offset from an anchor whose every place keeps it there: the
    /// word at the entry stack pointer, which a stack growing downward holds
    /// the return address an x86 `call` pushes in
    /// ([`VariableRole::EntryStackPointer`]), or the stack arguments the
    /// callers pass ([`StackArguments::bits`]).
    ///
    /// [`VariableRole::EntryStackPointer`]: crate::ir::variable::VariableRole::EntryStackPointer
    /// [`StackArguments::bits`]: crate::facts::StackArguments::bits
    ///
    /// # Arguments
    ///
    /// * `location` - The accessed location.
    /// * `bits` - The extent, in bits off the entry stack pointer.
    pub fn always_within<T: Target>(&self, location: &MemoryLocation<T>, bits: Range<i64>) -> bool {
        let MemoryLocation::Indirect(cell) = location else {
            return false;
        };
        let Some(&(low, high)) = cell
            .base
            .value()
            .and_then(|anchor| self.anchors.get(&anchor))
        else {
            return false;
        };
        let Some(end) = cell
            .size_bits
            .and_then(|size| cell.offset_bits.checked_add(i64::from(size)))
        else {
            return false;
        };
        cell.index.is_none()
            && cell.address_space.is_none()
            && low
                .checked_add(cell.offset_bits)
                .is_some_and(|start| start >= bits.start)
            && high.checked_add(end).is_some_and(|end| end <= bits.end)
    }

    /// `offset_bits` from `anchor`, measured from the value the anchor is
    /// rooted at where it is a phi, from the entry stack pointer where the
    /// anchor has one place there, and from the anchor itself where it does
    /// not: one byte of the frame has one name wherever it can, so a store
    /// through a merged stack pointer overwrites the cell a push through the
    /// value it merges wrote.
    pub fn canonical(&self, anchor: SsaVarId, offset_bits: i64) -> Option<(SsaVarId, i64)> {
        if let Some(&(root, at)) = self.rooted.get(&anchor) {
            return Some((root, at.checked_add(offset_bits)?));
        }
        match self.place(anchor) {
            Some(place) if anchor != self.entry => {
                Some((self.entry, place.checked_add(offset_bits)?))
            }
            _ => Some((anchor, offset_bits)),
        }
    }

    /// The bytes `location` names in the frame - its anchor and its extent in
    /// bits from it, measured as [`Self::canonical`] measures - when it is an
    /// access at a fixed offset from an anchor with a width.
    pub fn extent<T: Target>(&self, location: &MemoryLocation<T>) -> Option<(SsaVarId, i64, i64)> {
        let MemoryLocation::Indirect(access) = location else {
            return None;
        };
        let anchor = access
            .base
            .value()
            .filter(|base| self.contains(*base) && access.index.is_none())?;
        let end = access
            .size_bits
            .and_then(|size| access.offset_bits.checked_add(i64::from(size)))?;
        let (anchor, start) = self.canonical(anchor, access.offset_bits)?;
        let end = start.checked_add(end.checked_sub(access.offset_bits)?)?;
        Some((anchor, start, end))
    }

    /// The bytes an access to `location` through an index may touch in the
    /// frame - its anchor and the extent in bits from it, measured as
    /// [`Self::canonical`] measures - when its base is an anchor and its
    /// index holds the values in `index`
    /// ([`IndirectLocation::span_within`](crate::analysis::memory::IndirectLocation::span_within)).
    ///
    /// # Arguments
    ///
    /// * `location` - The access.
    /// * `index` - The values its index holds where it is made.
    pub fn span<T: Target>(
        &self,
        location: &MemoryLocation<T>,
        index: &ValueRange,
    ) -> Option<(SsaVarId, i64, i64)> {
        let MemoryLocation::Indirect(access) = location else {
            return None;
        };
        let anchor = access
            .base
            .value()
            .filter(|base| self.contains(*base) && access.index.is_some())?;
        let (low, high) = access.span_within(Some(index))?;
        let (low, high) = (i64::try_from(low).ok()?, i64::try_from(high).ok()?);
        let (anchor, start) = self.canonical(anchor, low)?;
        let end = start.checked_add(high.checked_sub(low)?)?;
        Some((anchor, start, end))
    }

    /// The bytes an access to `location` may touch in the frame - its anchor
    /// and the extent in bits from it, as [`Self::extent`] measures - when it
    /// is an access at a fixed offset from an anchor: one of no stated width
    /// reaches from its offset up without end, never below it.
    pub fn reach<T: Target>(&self, location: &MemoryLocation<T>) -> Option<(SsaVarId, i64, i64)> {
        let MemoryLocation::Indirect(access) = location else {
            return None;
        };
        if access.size_bits.is_some() {
            return self.extent(location);
        }
        let anchor = access
            .base
            .value()
            .filter(|base| self.contains(*base) && access.index.is_none())?;
        let (anchor, start) = self.canonical(anchor, access.offset_bits)?;
        Some((anchor, start, i64::MAX))
    }

    /// Whether `value` is one of the anchors.
    pub fn contains(&self, value: SsaVarId) -> bool {
        self.anchors.contains_key(&value)
    }

    /// The place of `anchor` in bits from the entry stack pointer, when it
    /// has exactly one.
    pub fn place(&self, anchor: SsaVarId) -> Option<i64> {
        self.anchors
            .get(&anchor)
            .and_then(|&(low, high)| (low == high).then_some(low))
    }

    /// The lowest and the highest place of `anchor`, in bits from the entry
    /// stack pointer: one place where the anchor has one there, the span an
    /// alignment may leave it in where it was rounded down (`and sp, -16`),
    /// each alignment of an aligned anchor widening it by its own, and the
    /// places a phi joining anchors at different places takes from them.
    ///
    /// # Arguments
    ///
    /// * `anchor` - One of the anchors ([`Self::contains`]).
    #[must_use]
    pub fn interval(&self, anchor: SsaVarId) -> Option<(i64, i64)> {
        self.anchors.get(&anchor).copied()
    }

    /// Whether `[start, end)` from `anchor` and `[other_start, other_end)` from
    /// `other` may overlap, wherever in their intervals the two anchors lie.
    ///
    /// # Arguments
    ///
    /// * `anchor`, `start`, `end` - One extent, in bits from its anchor.
    /// * `other`, `other_start`, `other_end` - The other, in bits from its.
    pub fn may_overlap(
        &self,
        (anchor, start, end): (SsaVarId, i64, i64),
        (other, other_start, other_end): (SsaVarId, i64, i64),
    ) -> bool {
        let (Some(&(low, high)), Some(&(other_low, other_high))) =
            (self.anchors.get(&anchor), self.anchors.get(&other))
        else {
            return true;
        };
        low.saturating_add(start) < other_high.saturating_add(other_end)
            && other_low.saturating_add(other_start) < high.saturating_add(end)
    }
}

/// The phis not yet in `anchors` each operand of which is an anchor, or an
/// offset of one, with no index: each with the lowest and the highest place
/// its operands give it, in bits from the entry stack pointer.
///
/// A phi joining its own value, or a value off it, is left out: its operand
/// is no anchor while it is none, so a loop that moves the stack pointer each
/// time round leaves the phi nowhere known rather than over a span that grows
/// with every turn.
fn joined_anchors<T: Target>(
    ssa: &SsaFunction<T>,
    anchors: &FxHashMap<SsaVarId, (i64, i64)>,
    ptr_size: PointerSize,
) -> Vec<(SsaVarId, (i64, i64))> {
    let walk = AddressWalk::new(ssa, ptr_size);
    ssa.blocks()
        .iter()
        .flat_map(|block| block.phi_nodes())
        .filter(|phi| !anchors.contains_key(&phi.result()))
        .filter_map(|phi| {
            let hull = phi
                .operands()
                .iter()
                .try_fold(None::<(i64, i64)>, |hull, operand| {
                    let address = walk.normalize(operand.value());
                    let &(low, high) = address
                        .base
                        .value()
                        .filter(|_| address.index.is_none())
                        .and_then(|base| anchors.get(&base))?;
                    let low = low.checked_add(address.offset_bits)?;
                    let high = high.checked_add(address.offset_bits)?;
                    Some(Some(
                        hull.map_or((low, high), |(least, most): (i64, i64)| {
                            (least.min(low), most.max(high))
                        }),
                    ))
                })??;
            // One place on every path is the merge's to give, measured from
            // the value it is rooted at ([`merged_anchors`]).
            (hull.0 < hull.1).then_some((phi.result(), hull))
        })
        .collect()
}

/// The phis not yet in `anchors` that hold one exact place in the frame
/// on every path, each with that place: the value it is measured from, the
/// entry stack pointer or an alignment's result, and the bits from it.
///
/// Where two paths leave the stack pointer at one depth they reach the
/// merge as two values, and the phi that joins them is an address like
/// either: after an `if` whose arm makes a call, every push below it is
/// through the phi. The places are solved optimistically, so a loop that
/// leaves the stack pointer where it found it resolves, a phi of its
/// own header's value included: each phi is taken to hold the place its
/// other operands give, and is dropped once an operand places it
/// elsewhere, cannot be placed, or depends on a dropped phi. What is left
/// holds its place on every path, by induction over the paths.
fn merged_anchors<T: Target>(
    ssa: &SsaFunction<T>,
    anchors: &FxHashMap<SsaVarId, (i64, i64)>,
    rooted: &FxHashMap<SsaVarId, (SsaVarId, i64)>,
    entry: SsaVarId,
    ptr_size: PointerSize,
) -> Vec<(SsaVarId, (SsaVarId, i64))> {
    let placed_at = |base: SsaVarId| {
        rooted.get(&base).copied().or_else(|| {
            anchors
                .get(&base)
                .map(|&(low, high)| if low == high { (entry, low) } else { (base, 0) })
        })
    };
    let walk = AddressWalk::new(ssa, ptr_size);
    let phis: Vec<_> = ssa
        .blocks()
        .iter()
        .flat_map(|block| block.phi_nodes())
        .filter(|phi| !anchors.contains_key(&phi.result()))
        .map(|phi| {
            let operands: Vec<_> = phi
                .operands()
                .iter()
                .map(|operand| {
                    let address = walk.normalize(operand.value());
                    address
                        .base
                        .value()
                        .filter(|_| address.index.is_none())
                        .map(|base| (base, address.offset_bits))
                })
                .collect();
            (phi.result(), operands)
        })
        .collect();
    let mut candidates: FxHashMap<SsaVarId, Option<(SsaVarId, i64)>> =
        phis.iter().map(|(phi, _)| (*phi, None)).collect();
    loop {
        let mut changed = false;
        for (phi, operands) in &phis {
            let Some(guess) = candidates.get(phi).copied() else {
                continue;
            };
            let mut place: Option<(SsaVarId, i64)> = None;
            let mut placed = true;
            for operand in operands {
                let Some((base, offset_bits)) = *operand else {
                    placed = false;
                    break;
                };
                let from = placed_at(base)
                    .map(Some)
                    .or_else(|| candidates.get(&base).copied());
                match from {
                    // Not placed at one point, or through a phi already
                    // dropped.
                    None => {
                        placed = false;
                        break;
                    }
                    // A phi whose place is not yet known says nothing.
                    Some(None) => {}
                    Some(Some((root, at))) => match at.checked_add(offset_bits) {
                        Some(at) if place.is_none_or(|known| known == (root, at)) => {
                            place = Some((root, at));
                        }
                        _ => {
                            placed = false;
                            break;
                        }
                    },
                }
            }
            let keep = placed && (guess.is_none() || place.is_none() || guess == place);
            if !keep {
                candidates.remove(phi);
                changed = true;
            } else if guess.is_none() && place.is_some() {
                candidates.insert(*phi, place);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    candidates
        .into_iter()
        .filter_map(|(phi, place)| Some((phi, place?)))
        .collect()
}

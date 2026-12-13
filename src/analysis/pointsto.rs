//! Inclusion-based (Andersen) points-to analysis core.
//!
//! This is the solver: it takes a set of inclusion [`Constraint`]s over opaque
//! abstract [`Loc`]ations and computes their least fixpoint - each location's
//! points-to set. Constraint *extraction* from the SSA (and any interprocedural
//! summaries that feed it) layer on top; keeping the solver standalone lets it
//! be reasoned about and tested in isolation.
//!
//! [`analyze_function`] is the intraprocedural extractor: SSA value ids are
//! pointer locations; the function's frame, the image and each allocation are
//! [`Object`]s whose bytes are cells of their own ([`Constraint::Points`]),
//! moved through by address arithmetic ([`Constraint::Offset`]); and a managed
//! front end's locals, arguments and struct fields get stable synthetic
//! locations so two addresses of the same cell coincide. A host states what
//! the functions a call reaches do
//! ([`CallModels`](crate::analysis::context::CallModels)); an object whose address
//! leaves the function by any other call, a return or the image may hold
//! anything ([`Constraint::Escape`]), and of the frame, the locals from the
//! least address that leaves up: a register spilled below them holds what the
//! function stored.
//!
//! The analysis is a **may**-analysis: every result over-approximates, and each
//! of its limits falls back toward *more* aliasing, never less. Field-cell
//! exhaustion falls back to the whole object; an object a pointer walks,
//! indexes without a bound or copies onto itself is one cell. Accesses at
//! overlapping bytes are one cell of the bytes they cover, and one of no
//! stated width one cell of the bytes from it to the object's end; the
//! object's other bytes stay cells of their own. An exhausted step budget
//! ([`Budget::PointsToStepsPerConstraint`]) stops the solve before the fixpoint,
//! when some sets are still missing members they would have gained - a partial
//! relation that would answer "no alias" for pointers it had not finished, so
//! the result answers every location with [`UNKNOWN_LOC`] instead, and records
//! the [`Exhaustion`].
//!
//! # Reading a result
//!
//! An empty or absent points-to set means **unconstrained**, not "points
//! nowhere". A definition this module does not model - the result of a call no
//! model describes - is seeded with [`UNKNOWN_LOC`], which aliases
//! everything, and what it holds is unknown too.
//!
//! A pointee is a cell: a byte of an object, the bytes a pointer may point
//! at any of, or a whole object. Two pointers at different cells may still
//! reach one byte: one at any of several bytes reaches those other cells
//! name, and an access moved by a displacement, or wider than a byte, reaches
//! past its cell. So "could these two accesses alias?" is asked of the bytes
//! each may touch ([`PointsTo::footprint`], [`Footprint::overlaps`]), never
//! of the sets' intersection, which also answers `NoAlias` for any pointer
//! the extractor did not understand.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, VecDeque},
    mem,
    num::NonZeroU64,
    slice,
    sync::Arc,
};

use log::warn;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::{SmallVec, smallvec};

use crate::{
    analysis::{
        address::{AddressBase, AddressWalk, AliasKey, alignment_mask},
        bits::KnownBits,
        cfg::SsaCfg,
        consts::Machine,
        context::AnalysisContext,
        frame::EscapedFrom,
        memory::IndirectLocation,
    },
    bitset::BitSet,
    budget::{Budget, Exhaustion, Unfinished, WorkBudget},
    facts::FunctionFacts,
    graph::IndexedGraph,
    ir::{
        CallData, ConstValue, InstrId, SsaFunction, SsaOp, SsaVarId,
        function::PartSet,
        instruction::InstructionRole,
        ops::{BlockReach, CallLocation, CallMemory, FrameOrigin, PointeeExtent, SsaEffectKind},
        store::Analysis,
    },
    model::{Allocation, Delivery, LibraryModel, ModelValue},
    pointer::PointerSize,
    target::Target,
};

/// An abstract memory location - an SSA value id, an allocation site, a stack
/// slot, a global. Opaque to the solver, which only relates locations by
/// inclusion.
pub type Loc = u32;

/// One inclusion constraint over abstract locations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    /// `ptr ∋ &target` - `target` is a member of `pts(ptr)`.
    AddressOf {
        /// The pointer whose points-to set gains a member.
        ptr: Loc,
        /// The location whose address is taken.
        target: Loc,
    },
    /// `dst = src` - `pts(src) ⊆ pts(dst)`.
    Copy {
        /// Destination, which absorbs the source's points-to set.
        dst: Loc,
        /// Source of the copied points-to set.
        src: Loc,
    },
    /// `dst = *ptr` - for every `o ∈ pts(ptr)`, `pts(o) ⊆ pts(dst)`.
    Load {
        /// Destination of the loaded value.
        dst: Loc,
        /// Pointer being dereferenced.
        ptr: Loc,
    },
    /// `*ptr = src` - for every `o ∈ pts(ptr)`, `pts(src) ⊆ pts(o)`.
    Store {
        /// Pointer being written through.
        ptr: Loc,
        /// Value whose points-to set flows into the pointee.
        src: Loc,
    },
    /// `ptr ∋ &object[offset]` - `ptr` points at byte `offset` of `object`, a
    /// cell of its own ([`PointsTo::cell`]).
    Points {
        /// The pointer whose points-to set gains the cell.
        ptr: Loc,
        /// The object it points into.
        object: Object,
        /// The byte it points at.
        offset: i64,
    },
    /// `*dst = *src` for every byte (a `memcpy`): each cell of the bytes from
    /// where `src` points on is copied into the cell as far into what `dst`
    /// points into, up to the end of the object of the frame the host knows
    /// they lie in, or of any other object.
    CopyCells {
        /// The pointer copied to.
        dst: Loc,
        /// The pointer copied from.
        src: Loc,
    },
    /// What `ptr` points at escapes the function: handed to a call, returned.
    /// An escaped object's cells may hold anything ([`UNKNOWN_LOC`]), and
    /// what they hold escapes too. Of the frame, what escapes is the object
    /// the host knows a pointer into it points at, and no byte past it, or
    /// where it knows none there, every byte from there up. A byte below
    /// them, a register the function spills, is the function's own.
    Escape {
        /// The pointer that escapes.
        ptr: Loc,
    },
    /// The frame's bytes `first..first + bytes`, off the entry stack
    /// pointer, are bytes of one object the host knows
    /// ([`FunctionFacts::frame_objects`]):
    /// an escape or a call reaching a byte of them reaches them all, as one
    /// reaching into the bytes an access moves does. Where the object `ends`
    /// there, it reaches no byte past them.
    FrameObject {
        /// Its first byte.
        first: i64,
        /// How many bytes from its first it holds at least.
        bytes: u64,
        /// Whether it holds no byte past them
        /// ([`crate::facts::FrameObject::ends`]).
        ends: bool,
    },
    /// The frame's bytes `first..first + bytes`, off the entry stack
    /// pointer, are a word the function saves a register in
    /// ([`FunctionFacts::frame_saves`]): an address of a byte below them the
    /// function lets go of reaches no byte of them, as a call handed an
    /// address of a local reaches only that local's bytes. An index the
    /// function applies itself is not bounded by them: its own code
    /// addresses its saves and its locals off one base, the stack or the
    /// frame pointer, which an index moves anywhere in the frame.
    FrameSave {
        /// Its first byte.
        first: i64,
        /// How many bytes from its first it holds.
        bytes: u64,
    },
    /// The frame's bytes `first..first + bytes`, off the entry stack
    /// pointer, are words a call the function makes reads as its stack
    /// arguments, as a store staging one writes them
    /// ([`InstructionRole::Argument`]): no byte of any local.
    /// A pointer into the frame outside them, however far it moves, stays
    /// out of them, and one formed inside them, the stack pointer a call is
    /// made with, is bounded by nothing of theirs.
    CallArguments {
        /// Their first byte.
        first: i64,
        /// How many bytes they hold.
        bytes: u64,
    },
    /// The bytes `first..first + bytes` past the entry stack pointer are the
    /// stack arguments the callers pass ([`FunctionFacts::stack_arguments`]):
    /// the function's own while it runs, as its frame is, and escaped only
    /// where an address of them leaves, or one of the frame below them whose
    /// bytes run up into them ([`FrameSpace`]).
    StackArguments {
        /// Their first byte.
        first: i64,
        /// How many bytes they hold.
        bytes: u64,
    },
    /// No object of the frame lies below the byte `first` off the entry
    /// stack pointer ([`FunctionFacts::stack_depth`]): the stack pointer goes
    /// no deeper, the red zone the convention keeps below it counted. Below
    /// the lowest object of the frame the host knows, the bytes from here up
    /// are a gap between objects like any other ([`FrameSpace`]).
    FrameFloor {
        /// The lowest byte of the frame's own.
        first: i64,
    },
    /// An access through `ptr` moves `bytes` bytes, `None` where it does not
    /// say: two accesses to one object whose bytes overlap without being the
    /// same are one cell of the bytes they cover, and one of no stated width
    /// one cell of the bytes from it to the object's end (the frame's at the
    /// entry stack pointer), so a write is seen by every read of a byte it
    /// reaches.
    Width {
        /// The pointer accessed through.
        ptr: Loc,
        /// How many bytes the access moves.
        bytes: Option<u32>,
    },
    /// A call reaches the bytes `reached` names through `ptr` while it runs:
    /// where it `writes`, each cell there may hold anything once it returns;
    /// where it `reads`, what each holds escapes to it; where it `keeps` what
    /// it reaches, every byte from there up escapes ([`Constraint::Escape`]).
    /// A cell is reached where its first byte is, as an escape reaches the
    /// frame; the bytes one access moves are reached where any of them is.
    Touch {
        /// The pointer the call is handed, or one the bytes it names are
        /// measured from.
        ptr: Loc,
        /// Which bytes, from where `ptr` points.
        reached: Reached,
        /// What the call does there.
        reach: Reach,
    },
    /// `dst = src + by` - for every cell `object[offset] ∈ pts(src)`,
    /// `object[offset + by] ∈ pts(dst)`, and every other pointee of `src` as
    /// it is ([`Shift`]).
    Offset {
        /// The pointer moved to.
        dst: Loc,
        /// The pointer moved from.
        src: Loc,
        /// How far.
        by: Shift,
    },
}

/// A memory object a pointer may point into, whose bytes are cells of their
/// own ([`Constraint::Points`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Object {
    /// The function's own frame: the bytes below its entry stack pointer,
    /// by their (negative) offset from it.
    Frame,
    /// The caller's bytes from the function's entry stack pointer up, by
    /// their offset from it: what the caller may have let go of, escaped
    /// from the outset. One space of offsets with [`Object::Frame`]
    /// ([`Object::at`]).
    Caller,
    /// The stack below the frame's floor, by offset from the entry stack
    /// pointer ([`Constraint::FrameFloor`]): no byte of the function's, but
    /// stack its callees and the system write at will, escaped from the
    /// outset. One space of offsets with [`Object::Frame`] and
    /// [`Object::Caller`] ([`FrameSpace::object_at`]): an address a compiler
    /// folds a byte below a buffer at the floor (`buf - 1`) is moved back
    /// into the frame.
    Beneath,
    /// The image, by address.
    Image,
    /// What one allocation returns, by the instruction that allocates it: a
    /// call to an allocator, or stack memory allocated as the function runs.
    Allocation(InstrId),
}

/// The frame's space of offsets, measured from the entry stack pointer: the
/// frame's bytes below it, the caller's from it up, except the stack
/// arguments the callers pass ([`Constraint::StackArguments`]), which are
/// the function's own while it runs and the frame's as escape reads them:
/// they escape only where an address of them leaves, or one of the frame
/// below them whose bytes run up into them. The caller's other bytes, the
/// return address among them, escaped from the start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameSpace {
    /// The stack arguments' bytes `[first, end)`, where the host states them.
    arguments: Option<(i64, i64)>,
    /// The lowest byte of the frame's own, where the host states how deep
    /// its stack pointer goes ([`Constraint::FrameFloor`]).
    floor: Option<i64>,
}

impl FrameSpace {
    /// A space with no stack arguments stated.
    const NONE: Self = Self {
        arguments: None,
        floor: None,
    };

    /// The byte past the frame's own: the entry stack pointer, or the end of
    /// the stack arguments where the host states them above it.
    fn end(self) -> i64 {
        self.arguments.map_or(0, |(_, end)| end.max(0))
    }

    /// The space `constraints` state: the stack arguments their
    /// [`Constraint::StackArguments`] names, and the floor their
    /// [`Constraint::FrameFloor`] does, the last of each where several do.
    fn of(constraints: &[Constraint]) -> Self {
        let floor = constraints
            .iter()
            .rev()
            .find_map(|constraint| match *constraint {
                Constraint::FrameFloor { first } => Some(first),
                _ => None,
            });
        let arguments = constraints
            .iter()
            .rev()
            .find_map(|constraint| match *constraint {
                Constraint::StackArguments { first, bytes } => i64::try_from(bytes)
                    .ok()
                    .and_then(|bytes| first.checked_add(bytes))
                    .filter(|end| *end > first)
                    .map(|end| (first, end)),
                _ => None,
            });
        Self { arguments, floor }
    }

    /// The object byte `offset` of `object`'s space of offsets lies in
    /// ([`Object::at`]), a stack argument's being the frame's and one below
    /// the frame's floor the stack's beneath it ([`Object::Beneath`]).
    ///
    /// # Arguments
    ///
    /// * `object` - The object whose space `offset` is measured in.
    /// * `offset` - The byte.
    #[must_use]
    pub fn object_at(self, object: Object, offset: i64) -> Object {
        match object.at(offset) {
            Object::Caller
                if self
                    .arguments
                    .is_some_and(|(first, end)| first <= offset && offset < end) =>
            {
                Object::Frame
            }
            Object::Frame if self.floor.is_some_and(|floor| offset < floor) => Object::Beneath,
            other => other,
        }
    }

    /// Adds to `spans` the bytes `[first, end)` of `object`'s space of
    /// offsets, cut where they run from one object into another
    /// ([`Self::object_at`]): at the entry stack pointer, at either end of
    /// the stack arguments, and at the frame's floor.
    ///
    /// # Arguments
    ///
    /// * `object` - The object whose space the bytes are measured in.
    /// * `(first, end)` - The bytes.
    /// * `spans` - The spans of a [`Footprint::Placed`] being gathered.
    fn split(
        self,
        object: Object,
        (first, end): (i64, i64),
        spans: &mut Vec<(Object, Option<(i64, i64)>)>,
    ) {
        if end <= first {
            spans.push((self.object_at(object, first), Some((first, end))));
            return;
        }
        let mut cuts: Vec<i64> = match object {
            Object::Frame | Object::Caller | Object::Beneath => [Some(0), self.floor]
                .into_iter()
                .chain(self.arguments.map(|(arguments, _)| Some(arguments)))
                .chain(self.arguments.map(|(_, end)| Some(end)))
                .flatten()
                .filter(|cut| first < *cut && *cut < end)
                .collect(),
            Object::Image | Object::Allocation(_) => Vec::new(),
        };
        cuts.sort_unstable();
        cuts.dedup();
        let mut from = first;
        for cut in cuts.into_iter().chain([end]) {
            spans.push((self.object_at(object, from), Some((from, cut))));
            from = cut;
        }
    }

    /// The area of the frame byte `offset` off the entry stack pointer lies
    /// in, `(floor, ceiling)`: the frame's own bytes, from its floor where
    /// the host states one, and where it does not from as deep as they run,
    /// up to the entry stack pointer, or the stack arguments. `None` for a
    /// byte of the caller's, or one below the floor, which no object of the
    /// function's holds.
    fn area(self, offset: i64) -> Option<(Option<i64>, i64)> {
        match self.object_at(Object::Frame, offset) {
            Object::Frame if offset < 0 => self
                .floor
                .is_none_or(|floor| floor <= offset)
                .then_some((self.floor, 0)),
            Object::Frame => self.arguments.map(|(first, end)| (Some(first), end)),
            Object::Caller | Object::Beneath | Object::Image | Object::Allocation(_) => None,
        }
    }

    /// Adds to `spans` every byte an address into `object` may reach once
    /// something moves it by an amount no constant states: any byte of it,
    /// and from the caller's bytes or the stack beneath the frame any of the
    /// frame's and of the other, where the floor is known, which share one
    /// space of offsets with them ([`Self::object_at`]).
    ///
    /// # Arguments
    ///
    /// * `object` - The object the address points into.
    /// * `spans` - The spans of a [`Footprint::Placed`] being gathered.
    fn reached_whole(self, object: Object, spans: &mut Vec<(Object, Option<(i64, i64)>)>) {
        let beneath = self.floor.map(|_| (Object::Beneath, None));
        match object {
            Object::Caller => spans.extend([(Object::Frame, None)].into_iter().chain(beneath)),
            Object::Beneath => spans.extend([(Object::Frame, None), (Object::Caller, None)]),
            Object::Frame | Object::Image | Object::Allocation(_) => {}
        }
        spans.push((object, None));
    }

    /// Whether the bytes `first..end` off the entry stack pointer are the
    /// frame's and may be one object of it: all in one of its areas
    /// ([`Self::area`]), none running from its own bytes or the stack
    /// arguments into the caller's or the other. A run of a frame buffer
    /// past the entry stack pointer reaches the return address, which is no
    /// byte of any object of the function's.
    fn holds(self, (first, end): (i64, i64)) -> bool {
        end.checked_sub(1)
            .filter(|&last| first <= last)
            .and_then(|last| self.area(first).zip(self.area(last)))
            .is_some_and(|(low, high)| low == high)
    }
}

impl Object {
    /// The object byte `offset` of this one's space of offsets lies in: of
    /// the frame, the caller's bytes and the stack beneath the frame, which
    /// share the entry stack pointer's, the caller's from it up and the
    /// frame's below, where the floor is not known
    /// ([`FrameSpace::object_at`]); any other object is itself.
    #[must_use]
    pub const fn at(self, offset: i64) -> Self {
        match self {
            Self::Frame | Self::Caller | Self::Beneath if offset >= 0 => Self::Caller,
            Self::Frame | Self::Caller | Self::Beneath => Self::Frame,
            Self::Image | Self::Allocation(_) => self,
        }
    }

    /// Whether a walk stepping `step` bytes at a time from a byte of this
    /// object runs into the frame, which bounds it by its objects: from the
    /// caller's bytes down, from the stack beneath the frame up. Over any
    /// other object, the walk is anywhere in it.
    ///
    /// # Arguments
    ///
    /// * `step` - How far the walk moves each round.
    const fn walks_into_frame(self, step: i64) -> bool {
        match self {
            Self::Caller => step < 0,
            Self::Beneath => step > 0,
            Self::Frame | Self::Image | Self::Allocation(_) => false,
        }
    }

    /// Whether every byte of it escaped whatever the function does: the
    /// image, which any other function may read and write, the caller's
    /// bytes, and the stack beneath the frame.
    #[must_use]
    pub const fn always_escaped(self) -> bool {
        matches!(self, Self::Image | Self::Caller | Self::Beneath)
    }
}

/// How far an [`Constraint::Offset`] moves a pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shift {
    /// By a known number of bytes.
    Bytes(i64),
    /// By an amount nothing bounds: anywhere in the object. The object's
    /// bytes are then one cell ([`PointsTo::cell`] answers `None` for its
    /// offset), the image's alone excepted, which is too many objects to be
    /// one: a pointer into it moved by an unknown amount may point anywhere
    /// ([`UNKNOWN_LOC`]).
    Unknown,
    /// By an amount nothing bounds, a value formed from the function's own
    /// stack pointer ([`SsaFunction::stack_pointer_values`]): as
    /// [`Self::Unknown`], save that the entry stack pointer moved so (`sp -
    /// n`, stack the function allocates as it runs) points into its own
    /// frame. An address of the caller's first byte the function reads or
    /// is handed is the caller's, and moved so stays in the caller's bytes.
    Allocating,
    /// By a known number of bytes and then by an amount nothing bounds, an
    /// index scaled onto a displacement (`sp + 16 + i * 4`): anywhere in the
    /// object the byte the displacement names lies in, as
    /// [`Self::Unknown`] is from the byte it starts at.
    Indexed(i64),
    /// Down to a multiple of this many bytes, a power of two: by less than
    /// it, to any of the bytes from that many less one below where the
    /// pointer points up to that byte itself (`and sp, -16`). A move that
    /// comes back to itself through one aligns again each round, which no
    /// displacement bounds: such a cycle walks.
    Aligned(u64),
    /// By any number of bytes from `first` to `last`, both included: where
    /// each element of a block starts, as the elements it moves one after
    /// another place them ([`BlockReach::elements`]). An access through the
    /// pointer then reaches each element's bytes, each staying a cell of
    /// its own.
    Spanning {
        /// The least displacement.
        first: i64,
        /// The greatest displacement.
        last: i64,
    },
}

impl Shift {
    /// The move an `And` of `operands` into `dest` makes where one operand
    /// is a constant clearing the other's low bits ([`alignment_mask`]),
    /// read at the width `dest` is: the operand it aligns, and how far. A
    /// value of no stated width reads it at 64 bits, where a mask that
    /// aligns clears the same low bits at any narrower width.
    ///
    /// # Arguments
    ///
    /// * `ir` - The function the `And` is in.
    /// * `dest` - The value the `And` defines.
    /// * `operands` - Its two operands.
    fn aligning<T: Target>(
        ir: &SsaFunction<T>,
        dest: SsaVarId,
        operands: [SsaVarId; 2],
    ) -> Option<(SsaVarId, Self)> {
        let width = ir
            .variable(dest)
            .and_then(|variable| T::bit_width(variable.var_type()))
            .map_or(Some(PointerSize::Bit64), |bits| {
                PointerSize::try_from_bytes(bits / 8)
            })?;
        let [left, right] = operands;
        [(left, right), (right, left)]
            .into_iter()
            .find_map(|(src, mask)| {
                let alignment = alignment_mask(ir.const_i64(mask)?, width)?;
                Some((src, Self::Aligned(alignment)))
            })
    }

    /// Where an address a block steps through it an element at a time
    /// stops, from where it started ([`BlockReach::stepped`]): any of the
    /// bytes its size bounds, anywhere in its object where no bits settle
    /// it.
    ///
    /// # Arguments
    ///
    /// * `block` - What the block reaches.
    fn stepped(block: Option<BlockReach>) -> Self {
        match block.and_then(|block| block.stepped()) {
            Some((first, last)) if first == last => Self::Bytes(first),
            Some((first, last)) => Self::Spanning { first, last },
            None => Self::Unknown,
        }
    }

    /// The lowest byte a pointer to byte `offset` may point at once aligned
    /// down to a multiple of `alignment` bytes: `alignment` less one below
    /// it.
    ///
    /// # Arguments
    ///
    /// * `offset` - The byte the pointer points at.
    /// * `alignment` - The alignment, in bytes.
    fn aligned_down(offset: i64, alignment: u64) -> Option<i64> {
        offset.checked_sub(i64::try_from(alignment.checked_sub(1)?).ok()?)
    }
}

/// Which bytes a call reaches through a pointer ([`Constraint::Touch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reached {
    /// Any byte of the object the pointer points into.
    Object,
    /// From `at` bytes past where the pointer points.
    From {
        /// How far past where the pointer points the bytes begin.
        at: i64,
        /// How many bytes from there; to the object's end where `None`.
        bytes: Option<NonZeroU64>,
    },
    /// The bytes of the caller's frame the call names itself, from `at`
    /// bytes past where the pointer points: its stack arguments, which the
    /// call reaches as [`Self::From`] does, and which say nothing of an
    /// object's extent ([`CallLocation::Frame`]).
    Named {
        /// How far past where the pointer points the bytes begin.
        at: i64,
        /// How many bytes from there.
        bytes: NonZeroU64,
    },
}

/// What a call does to the bytes it reaches ([`Constraint::Touch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Reach {
    /// It may write them.
    pub writes: bool,
    /// It may read them.
    pub reads: bool,
    /// It may keep their address past its return.
    pub keeps: bool,
}

/// A location's points-to set, as a solved relation holds it: its pointees
/// in ascending order, each once ([`PointsTo::get`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Pointees<'a> {
    /// The pointees, ascending.
    pointees: &'a [Loc],
}

impl<'a> Pointees<'a> {
    /// Whether `loc` is a pointee.
    #[must_use]
    pub fn contains(&self, loc: &Loc) -> bool {
        self.pointees.binary_search(loc).is_ok()
    }

    /// The pointees, ascending.
    pub fn iter(&self) -> slice::Iter<'a, Loc> {
        self.pointees.iter()
    }

    /// How many pointees there are.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.pointees.len()
    }

    /// Whether there are none.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pointees.is_empty()
    }

    /// The least pointee.
    #[must_use]
    pub const fn first(&self) -> Option<&'a Loc> {
        self.pointees.first()
    }

    /// Whether no pointee is one of `other`'s.
    #[must_use]
    pub fn is_disjoint(&self, other: Pointees<'_>) -> bool {
        let (mut ours, mut theirs) = (self.iter().peekable(), other.iter().peekable());
        while let (Some(a), Some(b)) = (ours.peek(), theirs.peek()) {
            match a.cmp(b) {
                Ordering::Less => {
                    ours.next();
                }
                Ordering::Greater => {
                    theirs.next();
                }
                Ordering::Equal => return false,
            }
        }
        true
    }

    /// The pointees as one ascending slice.
    #[must_use]
    pub const fn as_slice(&self) -> &'a [Loc] {
        self.pointees
    }
}

impl<'a> IntoIterator for Pointees<'a> {
    type Item = &'a Loc;
    type IntoIter = slice::Iter<'a, Loc>;

    fn into_iter(self) -> Self::IntoIter {
        self.pointees.iter()
    }
}

/// Every location's points-to set of a solved relation, in three arrays
/// rather than a tree of sets: the locations with a pointee, ascending; where
/// each one's pointees end; and the pointees of all of them, one set after
/// another, each ascending.
///
/// The solve grows its sets as a tree each ([`SolverGraph`]); the relation
/// it hands back is kept with the function for as long as the function is
/// as it was ([`SolvedPointsTo`]), and a tree per set holds several times
/// its pointees.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct PointeeTable {
    /// The locations with a pointee, ascending.
    locs: Vec<Loc>,
    /// Where each location's pointees end in [`Self::pointees`]; the first
    /// begin at 0, each other where the one before ends.
    ends: Vec<usize>,
    /// The pointees, location by location.
    pointees: Vec<Loc>,
}

impl PointeeTable {
    /// No location points anywhere.
    const fn new() -> Self {
        Self {
            locs: Vec::new(),
            ends: Vec::new(),
            pointees: Vec::new(),
        }
    }

    /// The pointees of the location at `index` among [`Self::locs`].
    fn at(&self, index: usize) -> Pointees<'_> {
        let begin = index
            .checked_sub(1)
            .and_then(|before| self.ends.get(before))
            .copied()
            .unwrap_or(0);
        let end = self.ends.get(index).copied().unwrap_or(begin);
        Pointees {
            pointees: self.pointees.get(begin..end).unwrap_or_default(),
        }
    }

    /// The pointees of `loc`; none where it has none.
    fn get(&self, loc: Loc) -> Pointees<'_> {
        self.locs
            .binary_search(&loc)
            .map_or_else(|_| Pointees::default(), |index| self.at(index))
    }

    /// Each location with a pointee, ascending, with its pointees.
    fn iter(&self) -> impl Iterator<Item = (Loc, Pointees<'_>)> {
        self.locs
            .iter()
            .enumerate()
            .map(|(index, loc)| (*loc, self.at(index)))
    }
}

impl From<FxHashMap<Loc, FxHashSet<Loc>>> for PointeeTable {
    fn from(sets: FxHashMap<Loc, FxHashSet<Loc>>) -> Self {
        let mut entries: Vec<(Loc, FxHashSet<Loc>)> = sets
            .into_iter()
            .filter(|(_, set)| !set.is_empty())
            .collect();
        entries.sort_unstable_by_key(|(loc, _)| *loc);
        let mut table = Self {
            locs: Vec::with_capacity(entries.len()),
            ends: Vec::with_capacity(entries.len()),
            pointees: Vec::with_capacity(entries.iter().map(|(_, set)| set.len()).sum()),
        };
        for (loc, set) in entries {
            table.locs.push(loc);
            let start = table.pointees.len();
            table.pointees.extend(set);
            if let Some(slice) = table.pointees.get_mut(start..) {
                slice.sort_unstable();
            }
            table.ends.push(table.pointees.len());
        }
        table
    }
}

/// The points-to relation - each location's points-to set.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PointsTo {
    /// Why the solve stopped short of the fixpoint, when it did: the budget
    /// it ran out of, or the host's interrupt. Such a relation is not a
    /// fixpoint, and answers every location with [`UNKNOWN_LOC`].
    unfinished: Option<Unfinished>,
    /// The object named apart in more bytes than [`Budget::ObjectCells`],
    /// where one was: it is one cell, a fixpoint coarser than it would be;
    /// of memory that always escaped, each byte it names past them is the
    /// whole of it ([`Object::always_escaped`]).
    coarsened: Option<Exhaustion>,
    /// Each location's points-to set.
    sets: PointeeTable,
    /// Each cell location's object and byte, by its distance from
    /// [`CELL_LOC_BASE`]; `None` for the byte of a collapsed object.
    cells: Vec<(Object, Option<i64>)>,
    /// Precomputed cell locations grouped by object so [`Self::region`] runs
    /// in O(|object cells|) instead of scanning all cells.
    cells_by_object: BTreeMap<Object, Vec<Loc>>,
    /// The objects whose every byte escaped ([`Constraint::Escape`]).
    escaped: BTreeSet<Object>,
    /// What of the frame escaped, where only some of it did.
    frame_escaped: FrameEscapes,
    /// The frame's objects the host knows ([`Constraint::FrameObject`]): an
    /// address into one reaches that object and no byte past it.
    frame_objects: DeclaredObjects,
    /// The bytes `[first, end)` of its object each span cell stands for any
    /// byte of ([`Self::cell_bytes`]).
    spans: BTreeMap<Loc, (i64, i64)>,
    /// Which of the frame's space of offsets is the frame's.
    space: FrameSpace,
    /// The values that hold no address of the frame, by where the function
    /// solved forms them ([`Self::frameless`]); `None` of a relation solved
    /// from constraints alone.
    frameless: Option<BitSet>,
}

impl PointsTo {
    /// The empty relation - every location points nowhere known.
    ///
    /// `const` so a consumer that has no relation to offer can borrow a
    /// `'static` one instead of owning an instance, which is what lets an alias
    /// oracle borrow its relation from [`FunctionAnalyses`] in the common case
    /// and still have an empty fallback.
    ///
    /// [`FunctionAnalyses`]: crate::analysis::cache::FunctionAnalyses
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            unfinished: None,
            coarsened: None,
            sets: PointeeTable::new(),
            cells: Vec::new(),
            cells_by_object: BTreeMap::new(),
            escaped: BTreeSet::new(),
            frame_escaped: FrameEscapes::NONE,
            frame_objects: DeclaredObjects::NONE,
            spans: BTreeMap::new(),
            space: FrameSpace::NONE,
            frameless: None,
        }
    }

    /// Whether `value` may hold an address of a byte of the frame, the
    /// stack arguments among them ([`FrameSpace`]): one of its pointees is a
    /// cell of it, unless it holds none of the
    /// frame's addresses whatever the relation's sets say
    /// ([`Self::frameless`]). Any value may where the solve stopped short
    /// ([`Self::unfinished`]).
    ///
    /// # Arguments
    ///
    /// * `value` - The value asked about.
    #[must_use]
    pub fn holds_frame_address(&self, value: SsaVarId) -> bool {
        self.unfinished.is_some()
            || (!self.frameless(value)
                && self
                    .get(value.as_u32())
                    .iter()
                    .any(|&pointee| self.names_frame(pointee)))
    }

    /// The bytes of the frame `value` may point at, off the entry stack
    /// pointer, the stack arguments among them ([`Self::holds_frame_address`]):
    /// the first byte each of its cells of the frame may be
    /// ([`Self::cell_bytes`]), empty where it holds no address of the frame.
    /// `None` where one of them is the frame as one cell, or the solve
    /// stopped short ([`Self::unfinished`]): it may point anywhere in it.
    ///
    /// # Arguments
    ///
    /// * `value` - The value asked about.
    #[must_use]
    pub fn frame_bytes(&self, value: SsaVarId) -> Option<BTreeSet<i64>> {
        if self.unfinished.is_some() {
            return None;
        }
        if self.frameless(value) {
            return Some(BTreeSet::new());
        }
        let mut bytes = BTreeSet::new();
        for &pointee in self.get(value.as_u32()) {
            if self.names_frame(pointee) {
                let (_, at) = self.cell_bytes(pointee)?;
                bytes.insert(at?.0);
            }
        }
        Some(bytes)
    }

    /// Whether the location `pointee` is a cell of the frame, its stack
    /// arguments among them ([`FrameSpace`]): a value holding its address
    /// holds the frame's, and hands it out where it hands that value out.
    fn names_frame(&self, pointee: Loc) -> bool {
        self.cell(pointee).is_some_and(|(object, at)| {
            at.map_or(object, |at| self.space.object_at(object, at)) == Object::Frame
        })
    }

    /// Whether `value` holds no address of the frame, nor one of memory the
    /// function lets go of that a frame byte may be among: every address it
    /// may hold was formed where no address of the frame had left the
    /// function, from what it read from memory, what a call returned, what
    /// it was handed and numbers ([`Self::place_frameless`]). Before an
    /// address of the frame leaves, no memory holds one and no call was
    /// handed one to keep - storing one is leaving - so what any of those
    /// gives names none of the frame's bytes, whatever the relation's
    /// flow-insensitive sets add from what the function stores later.
    /// Never of a relation solved from constraints alone.
    ///
    /// # Arguments
    ///
    /// * `value` - The value asked about.
    #[must_use]
    pub fn frameless(&self, value: SsaVarId) -> bool {
        self.frameless
            .as_ref()
            .is_some_and(|frameless| frameless.contains(value.index()))
    }

    /// Marks the values of `ir`, whose `constraints` this relation solved,
    /// that hold no address of its frame ([`Self::frameless`]): each value
    /// no address of the frame may reach, where one reaches every value
    /// defined where an address of the frame may have left the function
    /// ([`EscapedFrom`], as this relation places the addresses it hands
    /// out), each the function points at a byte of the frame or at a
    /// location ([`Constraint::Points`], [`Constraint::AddressOf`]), and
    /// each a value it reaches is copied or moved to ([`Constraint::Copy`],
    /// [`Constraint::Offset`]). A load gives a value what memory holds, and
    /// a call what it returns, only where they are made: placed where none
    /// may be out, they give it none. Nothing of a relation whose solve
    /// stopped short.
    ///
    /// # Arguments
    ///
    /// * `ir` - The function the constraints were read off.
    /// * `constraints` - The constraints this relation solved.
    pub fn place_frameless<T: Target>(&mut self, ir: &SsaFunction<T>, constraints: &[Constraint]) {
        if self.unfinished.is_some() {
            return;
        }
        let kept = EscapedFrom::of(ir, self, &SsaCfg::from_ssa(ir)).formed_kept(ir);
        let values = ir.variable_count();
        let mut moves: FxHashMap<Loc, Vec<Loc>> = FxHashMap::default();
        let mut framed: FxHashSet<Loc> = FxHashSet::default();
        let mut work: Vec<Loc> = Vec::new();
        for constraint in constraints {
            match *constraint {
                Constraint::Copy { dst, src } | Constraint::Offset { dst, src, .. }
                    if src < CELL_LOC_BASE =>
                {
                    moves.entry(src).or_default().push(dst);
                }
                Constraint::Points {
                    ptr,
                    object: Object::Frame,
                    ..
                } => work.push(ptr),
                Constraint::AddressOf { ptr, target } if target != UNKNOWN_LOC => work.push(ptr),
                _ => {}
            }
        }
        work.extend(
            (0..values)
                .map(SsaVarId::from_index)
                .filter(|value| !kept.contains(value))
                .map(SsaVarId::as_u32),
        );
        while let Some(loc) = work.pop() {
            if framed.insert(loc) {
                work.extend(moves.get(&loc).into_iter().flatten().copied());
            }
        }
        let mut frameless = BitSet::new(values);
        for index in 0..values {
            if !framed.contains(&SsaVarId::from_index(index).as_u32()) {
                frameless.insert(index);
            }
        }
        self.frameless = Some(frameless);
    }

    /// Whether byte `offset` of `object` (`None` for any of its bytes) has
    /// escaped the function ([`Constraint::Escape`]): anything may write it,
    /// any call among them. The image and the caller's bytes always have
    /// ([`Object::always_escaped`]); of the frame, the bytes of each object
    /// the host knows whose address escaped, and the bytes from the least
    /// one an address into no such object escaped from up, from the first of
    /// an access's bytes where the address points into them. Every byte has,
    /// of a relation whose solve stopped short ([`Self::unfinished`]).
    #[must_use]
    pub fn has_escaped(&self, object: Object, offset: Option<i64>) -> bool {
        self.unfinished.is_some()
            || object.always_escaped()
            || self.escaped.contains(&object)
            || (object == Object::Frame && self.frame_escaped.covers(offset))
    }

    /// The cells a pointer to the cell `loc` reaches beside it: every cell of
    /// its object; of the frame, those of the objects the host knows hold
    /// the bytes it may point at, or of the gaps between them from its first
    /// byte up ([`DeclaredObjects::escaping`], [`Self::cell_bytes`]), as
    /// escape reads them, and where nothing bounds them, those from its
    /// first byte up and the caller's above them all, the object's one cell
    /// included. Empty where `loc` is no cell.
    fn region(&self, loc: Loc) -> Vec<Loc> {
        let Some((object, bytes)) = self.cell_bytes(loc) else {
            return Vec::new();
        };
        let from = bytes.map(|(first, _)| first);
        let bounded = bytes
            .filter(|_| object == Object::Frame)
            .and_then(|(first, last)| self.frame_objects.escaping(first, last));
        let mut result = Vec::new();
        if let Some(object_cells) = self.cells_by_object.get(&object) {
            for &cell_loc in object_cells {
                let offset = self.cell(cell_loc).and_then(|(_, offset)| offset);
                let matches = match bounded {
                    Some((first, end)) => offset.is_some_and(|off| first <= off && off < end),
                    None => {
                        object != Object::Frame
                            || from.zip(offset).is_none_or(|(from, off)| off >= from)
                    }
                };
                if matches {
                    result.push(cell_loc);
                }
            }
        }
        if bounded.is_none()
            && object == Object::Frame
            && let Some(caller_cells) = self.cells_by_object.get(&Object::Caller)
        {
            result.extend_from_slice(caller_cells);
        }
        result
    }

    /// The object and byte the cell location `loc` stands for
    /// ([`Constraint::Points`]), the byte `None` where the object is one cell
    /// ([`Shift::Unknown`]); `None` where `loc` is no cell.
    #[must_use]
    pub fn cell(&self, loc: Loc) -> Option<(Object, Option<i64>)> {
        let index = loc.checked_sub(CELL_LOC_BASE)?;
        self.cells.get(usize::try_from(index).ok()?).copied()
    }

    /// The object the cell location `loc` stands for a byte of, and the
    /// first and last of the bytes that byte may be: the one byte of a cell
    /// of a byte, any of a span's of a pointer that may point at any of them
    /// (a walk over a buffer, `buf + i`), `None` where the object is one
    /// cell ([`Self::cell`]); `None` where `loc` is no cell. What an access
    /// through a pointer to it moves is placed over every byte it may be
    /// ([`Self::footprint`]).
    #[must_use]
    pub fn cell_bytes(&self, loc: Loc) -> Option<(Object, Option<(i64, i64)>)> {
        let (object, at) = self.cell(loc)?;
        let bytes = at.map(|at| {
            self.spans
                .get(&loc)
                .map_or((at, at), |&(first, end)| (first, end.saturating_sub(1)))
        });
        Some((object, bytes))
    }

    /// Returns the points-to set of `loc`, empty when the location points
    /// nowhere known.
    ///
    /// For a relation whose solve stopped short ([`Self::unfinished`]), every
    /// location's answer is `{`[`UNKNOWN_LOC`]`}`: the solve stopped before the
    /// fixpoint, so no set it holds is known to be complete.
    #[must_use]
    pub fn get(&self, loc: Loc) -> Pointees<'_> {
        static ANYWHERE: [Loc; 1] = [UNKNOWN_LOC];
        if self.unfinished.is_some() {
            return Pointees {
                pointees: &ANYWHERE,
            };
        }
        self.sets.get(loc)
    }

    /// Iterates each location with a non-empty points-to set and its pointees.
    ///
    /// Empty for a relation whose solve stopped short ([`Self::unfinished`]):
    /// it lists nothing it cannot vouch for, and [`get`](Self::get) answers
    /// every location.
    pub fn iter(&self) -> impl Iterator<Item = (Loc, Pointees<'_>)> {
        let listed = if self.unfinished.is_some() {
            None
        } else {
            Some(&self.sets)
        };
        listed.into_iter().flat_map(PointeeTable::iter)
    }

    /// Why the solve stopped short of the fixpoint, when it did.
    #[must_use]
    pub const fn unfinished(&self) -> Option<Unfinished> {
        self.unfinished
    }

    /// The object made one cell for being named apart in more bytes than
    /// [`Budget::ObjectCells`], where one was: the relation is a fixpoint,
    /// coarser there than the budget a larger limit would give. Of memory
    /// that always escaped ([`Object::always_escaped`]), the bytes named
    /// before stay cells of their own, and each named past the budget is
    /// the whole of it.
    #[must_use]
    pub const fn coarsened(&self) -> Option<Exhaustion> {
        self.coarsened
    }

    /// Returns the budget the solve ran out of, when it did.
    #[must_use]
    pub const fn exhaustion(&self) -> Option<Exhaustion> {
        match self.unfinished {
            Some(unfinished) => unfinished.exhaustion(),
            None => None,
        }
    }

    /// Whether the host's interrupt stopped the solve. Such a relation
    /// answers as one that ran out of budget does, says nothing of the
    /// function, and is not kept ([`SolvedPointsTo`]): the run it is part of
    /// fails.
    #[must_use]
    pub const fn interrupted(&self) -> bool {
        matches!(self.unfinished, Some(Unfinished::Interrupted))
    }

    /// Returns the transitive points-to closure reachable from `seeds`.
    ///
    /// Starting from each seed location, follows points-to edges to a fixpoint,
    /// collecting every abstract location a chain of dereferences could reach.
    /// The seeds themselves are included. Used to compute what memory a callee
    /// can touch through the pointer arguments it is handed.
    ///
    /// # Arguments
    ///
    /// * `seeds` - The starting locations; each is added to the result and its
    ///   points-to edges are followed transitively.
    ///
    /// # Returns
    ///
    /// The set of all locations reachable from `seeds`, seeds included.
    #[must_use]
    pub fn reachable_closure<I>(&self, seeds: I) -> BTreeSet<Loc>
    where
        I: IntoIterator<Item = Loc>,
    {
        let mut reached: BTreeSet<Loc> = BTreeSet::new();
        let mut stack: Vec<Loc> = Vec::new();
        for seed in seeds {
            if reached.insert(seed) {
                stack.push(seed);
            }
        }
        while let Some(loc) = stack.pop() {
            // A pointer into an object reaches the rest of what it points
            // into, and what that holds.
            for beside in self.region(loc) {
                if reached.insert(beside) {
                    stack.push(beside);
                }
            }
            for &pointee in self.get(loc) {
                if reached.insert(pointee) {
                    stack.push(pointee);
                }
            }
        }
        reached
    }

    /// Whether an access over `a` and one over `b` may touch one byte, as
    /// the relation places each ([`IndirectLocation::footprint`],
    /// [`Footprint::overlaps`]): each base's pointees moved by its
    /// displacement, over its width.
    ///
    /// The cells two pointers point at are no answer by themselves: a pointer
    /// that may point at any of several bytes (a stack pointer an alignment
    /// rounded down) is a cell of its own over bytes other cells name, and
    /// two pointers at different cells, each displaced, may name one byte
    /// (`ebp - 8` and `esp + 8` where `ebp` lies 16 bytes above `esp`). An
    /// access of no stated width may reach every byte above its first.
    ///
    /// An access through a pointer at nothing but whole objects of no bytes
    /// the relation tells apart (a local, an argument, a field: no cell of
    /// any [`Object`]) touches one of them, wherever its displacement takes
    /// it in it: it meets another such access only where both name one
    /// object, and none through a pointer at bytes of an object.
    ///
    /// # Arguments
    ///
    /// * `a` - One access.
    /// * `b` - The other.
    #[must_use]
    pub fn may_overlap(&self, a: &IndirectLocation, b: &IndirectLocation) -> bool {
        match (self.named(a), self.named(b)) {
            (Named::Objects(left), Named::Objects(right)) => !left.is_disjoint(right),
            (Named::Objects(_), Named::Bytes) | (Named::Bytes, Named::Objects(_)) => false,
            _ => a
                .footprint(self, None)
                .overlaps(&b.footprint(self, None), true),
        }
    }

    /// What an access over `access` names ([`Named`]).
    ///
    /// # Arguments
    ///
    /// * `access` - The access.
    fn named(&self, access: &IndirectLocation) -> Named<'_> {
        let AddressBase::Value(base) = access.base else {
            return Named::Unplaced;
        };
        if access.index.is_some() || access.address_space.is_some() {
            return Named::Unplaced;
        }
        let pointees = self.get(base.as_u32());
        if pointees.is_empty() || pointees.contains(&UNKNOWN_LOC) {
            return Named::Unplaced;
        }
        let cells = pointees
            .iter()
            .filter(|pointee| self.cell(**pointee).is_some())
            .count();
        if cells == 0 {
            Named::Objects(pointees)
        } else if cells == pointees.len() {
            Named::Bytes
        } else {
            Named::Unplaced
        }
    }

    /// The footprint of an access through the value `pointer`, from `first`
    /// bytes past where it points to `end`, on a target whose addresses are
    /// `ptr_size` wide. `end` is `None` where the access's extent is unknown
    /// or an index moves it: it may then touch any byte of the object its
    /// first byte lies in, which an index does not leave, of the frame the
    /// object the host knows that byte lies in
    /// ([`FunctionFacts::frame_objects`]) where it knows one, and through a
    /// cell whose bytes run on into the objects beside it, any byte of
    /// those; but one from the
    /// caller's bytes may run down into the frame below them, as an AAPCS64
    /// `va_arg` reads the register save area below the caller's stack
    /// arguments at a negative offset from them, and so may an address the
    /// relation places among the caller's bytes at no known offset. Through
    /// a cell that may be any of several bytes ([`Self::cell_bytes`]), the
    /// access is placed from where it begins at the first of them to where
    /// it ends at the last.
    ///
    /// A value the relation places nowhere - a number, a value computed from
    /// numbers alone, one nothing defines - holds no address of an object
    /// the function made or of a byte of its frame that never escaped: every
    /// operation that carries a pointer carries its pointees
    /// ([`Constraint::Offset`]), and one stored and loaded back carries them
    /// through the cell. An access through it touches memory the function
    /// lets go of ([`Footprint::ESCAPED`]), as one through a pointer of
    /// unknown pointees does: a number names the stack the frame lies in,
    /// not a cell of it.
    ///
    /// [`Footprint::Anywhere`] where it points at a location that is no
    /// object's byte, and where an offset leaves the range of the target's
    /// addresses, which the relation does not wrap.
    ///
    /// # Arguments
    ///
    /// * `pointer` - The value the access goes through.
    /// * `first` - Its first byte, from where `pointer` points.
    /// * `end` - The byte past its last, where its extent is known.
    /// * `ptr_size` - The target's pointer width.
    #[must_use]
    pub fn footprint(
        &self,
        pointer: SsaVarId,
        first: i64,
        end: Option<i64>,
        ptr_size: PointerSize,
    ) -> Footprint {
        let frameless = self.frameless(pointer);
        let mut spans = Vec::new();
        let mut escaped = false;
        // Placed nowhere, it holds a number: memory the function lets go of.
        let mut placed = false;
        for &pointee in self.get(pointer.as_u32()) {
            if frameless && self.names_frame(pointee) {
                continue;
            }
            placed = true;
            if pointee == UNKNOWN_LOC {
                escaped = true;
                continue;
            }
            let Some((object, bytes)) = self.cell_bytes(pointee) else {
                return Footprint::Anywhere;
            };
            // The image is addressed unsigned, every other object from its
            // start or its entry stack pointer, signed.
            let addressable = |offset: i64| match object {
                Object::Image => u64::try_from(offset)
                    .is_ok_and(|offset| ptr_size.mask_unsigned(offset) == offset),
                Object::Frame | Object::Caller | Object::Beneath | Object::Allocation(_) => {
                    ptr_size.mask_signed(offset) == offset
                }
            };
            // The bytes the pointer may point at, the first and the last.
            let Some((at, last)) = bytes else {
                self.space.reached_whole(object, &mut spans);
                continue;
            };
            let Some(first) = at.checked_add(first).filter(|first| addressable(*first)) else {
                return Footprint::Anywhere;
            };
            // Bytes of the frame's space of offsets on either side of the
            // entry stack pointer are the frame's and the caller's, the stack
            // arguments the frame's.
            let below = self.space.object_at(object, first);
            let Some(end) = end else {
                // Of the frame, an index does not leave the object the host
                // knows the byte it starts from lies in, of those holding
                // the bytes the pointer may point at ([`Self::region`]).
                let reach = last.checked_add(first.saturating_sub(at));
                match reach
                    .filter(|_| below == Object::Frame)
                    .and_then(|reach| self.frame_objects.spanning(first, reach))
                {
                    Some(bounds) => spans.push((Object::Frame, Some(bounds))),
                    None => self.space.reached_whole(below, &mut spans),
                }
                continue;
            };
            let Some(end) = last
                .checked_add(end)
                .filter(|end| *end <= first || addressable(end.saturating_sub(1)))
            else {
                return Footprint::Anywhere;
            };
            self.space.split(object, (first, end), &mut spans);
        }
        self.placed(spans, LetGo::of(escaped || !placed, frameless))
    }

    /// The footprint of an access over `footprint` whose address a value
    /// moves, `index` (an indexed access's index, scaled by its stride): a
    /// sum of two values may be either moved by the other ([`SsaOp::Add`]),
    /// so an index computed from a pointer - `p + (q - p)` is `q` - leaves the
    /// address anywhere in what that pointer points into: of the frame, the
    /// object the host knows its bytes lie in, or the gap between them,
    /// and one of unknown
    /// pointees anywhere the function lets go of. A number moves it within
    /// what `footprint` already holds.
    ///
    /// # Arguments
    ///
    /// * `footprint` - What the access touches by its base alone.
    /// * `index` - The value moving it.
    #[must_use]
    pub fn moved_by(&self, footprint: Footprint, index: SsaVarId) -> Footprint {
        let Footprint::Placed {
            mut spans,
            mut escaped,
            ..
        } = footprint
        else {
            return Footprint::Anywhere;
        };
        let frameless = self.frameless(index);
        for &pointee in self.get(index.as_u32()) {
            if frameless && self.names_frame(pointee) {
                continue;
            }
            if pointee == UNKNOWN_LOC {
                escaped = escaped.max(LetGo::of(true, frameless));
                continue;
            }
            if self.reached(pointee, &mut spans).is_none() {
                return Footprint::Anywhere;
            }
        }
        self.placed(spans, escaped)
    }

    /// The bytes an access through a pointer to the cell `pointee` touches
    /// once an amount nothing bounds moves it, pushed onto `spans`: of the
    /// frame, the objects the host knows, and the gaps between them, the
    /// bytes the cell may be lie in, which such a move does not leave
    /// ([`DeclaredObjects::spanning`]), as an index does not
    /// ([`Self::footprint`]); of bytes of the frame nothing bounds, and of
    /// any other object, the whole object. `None` where `pointee` is no
    /// cell.
    fn reached(&self, pointee: Loc, spans: &mut Vec<(Object, Option<(i64, i64)>)>) -> Option<()> {
        let (object, bytes) = self.cell_bytes(pointee)?;
        match bytes
            .filter(|_| object == Object::Frame)
            .and_then(|(first, last)| self.frame_objects.spanning(first, last))
        {
            Some(bounds) => spans.push((Object::Frame, Some(bounds))),
            None => self.space.reached_whole(object, spans),
        }
        Some(())
    }

    /// What an access through `pointer` may touch at whatever offset from
    /// it, either way: every byte of each object it points into, of the frame
    /// the object the host knows or the gap between them, and memory
    /// the function lets go of where one of its pointees is unknown, or
    /// where it points nowhere and holds a number ([`Self::footprint`]).
    /// What a block operation of unknown length or direction reads through
    /// its address.
    ///
    /// # Arguments
    ///
    /// * `pointer` - The value the access goes through.
    #[must_use]
    pub fn reach(&self, pointer: SsaVarId) -> Footprint {
        let frameless = self.frameless(pointer);
        let mut spans = Vec::new();
        let mut escaped = false;
        let mut placed = false;
        for &pointee in self.get(pointer.as_u32()) {
            if frameless && self.names_frame(pointee) {
                continue;
            }
            placed = true;
            if pointee == UNKNOWN_LOC {
                escaped = true;
                continue;
            }
            if self.reached(pointee, &mut spans).is_none() {
                return Footprint::Anywhere;
            }
        }
        self.placed(spans, LetGo::of(escaped || !placed, frameless))
    }

    /// The footprint of an access over `spans`, and, where `escaped`, over
    /// memory the function lets go of, with how a span holds a byte that
    /// escaped ([`Self::has_escaped`], [`Exposure`]): of the frame, an
    /// escaped object the span meets, or the bytes an address into no object
    /// escaped from up, once an address of the frame has left the function;
    /// of any other object, from the start.
    ///
    /// # Arguments
    ///
    /// * `spans` - Each object and the bytes of it, `None` for any of them.
    /// * `escaped` - The memory let go of the access may touch.
    #[must_use]
    pub fn placed(&self, spans: Vec<(Object, Option<(i64, i64)>)>, escaped: LetGo) -> Footprint {
        let exposed = spans
            .iter()
            .map(|&(object, bytes)| {
                if self.unfinished.is_some() {
                    return Exposure::Always;
                }
                let reached = match bytes {
                    Some((first, end)) if object == Object::Frame => {
                        self.escaped.contains(&object) || self.frame_escaped.meets(first, end)
                    }
                    _ => self.has_escaped(object, bytes.map(|(_, end)| end.saturating_sub(1))),
                };
                // A byte of the frame is reached through memory let go of
                // only once an address of the frame has left.
                match (reached, object) {
                    (false, _) => Exposure::Kept,
                    (true, Object::Frame) => Exposure::Left,
                    (true, _) => Exposure::Always,
                }
            })
            .max()
            .unwrap_or(Exposure::Kept);
        Footprint::Placed {
            spans,
            escaped,
            exposed,
        }
    }
}

/// The memory an access may touch, as a [`PointsTo`] relation places it
/// ([`PointsTo::footprint`]): bytes of the objects it names, and the memory
/// the function lets go of.
///
/// Objects are apart from one another. What a pointer of unknown pointees
/// ([`UNKNOWN_LOC`]) may reach is every byte that escaped the function and
/// every byte of no object the function knows, which leaves out what the
/// function keeps to itself: the frame's bytes no escaped address reaches, and
/// each allocation that never escapes ([`PointsTo::has_escaped`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Footprint {
    /// Any memory: nothing places the access.
    Anywhere,
    /// Bytes of the objects the relation names, and, where `escaped`, any
    /// byte that escaped the function or lies in no object it knows
    /// ([`PointsTo::placed`]).
    Placed {
        /// Each object the access may touch, with the bytes `[first, end)` of
        /// it the access may touch, `None` for any of them.
        spans: Vec<(Object, Option<(i64, i64)>)>,
        /// The memory the relation knows only as escaped the access may
        /// touch.
        escaped: LetGo,
        /// How one of `spans` holds a byte that escaped, which memory let go
        /// of may be.
        exposed: Exposure,
    },
}

/// What of the memory the function lets go of an access may touch
/// ([`Footprint::Placed`]): the memory an address of unknown pointees, a
/// number, may name.
///
/// Such an address names a byte of the frame only once an address of the
/// frame has left the function ([`Exposure::Left`]): one formed before -
/// read from memory, returned by a call or handed in before any address of
/// the frame was out - names none of the frame's bytes, whatever escapes
/// after ([`PointsTo::frameless`]). Ordered by how much it may touch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LetGo {
    /// None of it.
    Nothing,
    /// What escaped the function but its frame's bytes: through addresses
    /// formed before an address of the frame left it.
    Outside,
    /// Any of it.
    Any,
}

impl LetGo {
    /// What of the memory let go of an access touches where it may touch
    /// it (`escaped`), through an address that is `frameless`
    /// ([`PointsTo::frameless`]): none where it may not, what escaped but
    /// the frame's bytes through such an address, and any of it otherwise.
    #[must_use]
    pub const fn of(escaped: bool, frameless: bool) -> Self {
        match (escaped, frameless) {
            (false, _) => Self::Nothing,
            (true, true) => Self::Outside,
            (true, false) => Self::Any,
        }
    }
}

/// How an access's bytes ([`Footprint::Placed`]) hold one that escaped the
/// function, which an access through memory it lets go of may reach.
///
/// A byte of the frame escapes where an address of it leaves the function,
/// and memory let go of holds none of the frame's bytes before one has: what
/// stands outside the function can name a byte of the frame only through an
/// address the function handed out. Every other escaped byte is outside from
/// the start: the image, the caller's bytes, an object whose address
/// escaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Exposure {
    /// No byte escaped.
    Kept,
    /// A byte of the frame escaped: reached through memory let go of once an
    /// address of the frame has left the function.
    Left,
    /// A byte escaped from the start.
    Always,
}

impl Footprint {
    /// Whether every byte it touches is the stack's: placed, in the
    /// function's frame or the caller's bytes above it, and in no memory the
    /// function lets go of but those. Memory the function was handed may be
    /// a device's, and so may a number.
    #[must_use]
    pub fn is_stack(&self) -> bool {
        match self {
            Self::Placed { spans, escaped, .. } => {
                *escaped == LetGo::Nothing
                    && !spans.is_empty()
                    && spans.iter().all(|(object, _)| {
                        matches!(object, Object::Frame | Object::Caller | Object::Beneath)
                    })
            }
            Self::Anywhere => false,
        }
    }

    /// Memory the function lets go of: any byte that escaped it, and any
    /// byte of no object it knows.
    pub const ESCAPED: Self = Self::Placed {
        spans: Vec::new(),
        escaped: LetGo::Any,
        exposed: Exposure::Kept,
    };

    /// The bytes `[first, end)` of the image, `None` for any of them: an
    /// access at an address the program states. Every byte of the image
    /// escaped.
    #[must_use]
    pub fn image(bytes: Option<(i64, i64)>) -> Self {
        Self::Placed {
            spans: vec![(Object::Image, bytes)],
            escaped: LetGo::Nothing,
            exposed: Exposure::Always,
        }
    }

    /// Whether an access over `self`, made where an address of the frame
    /// has `left` the function or not yet, and one over `other` may touch one
    /// byte.
    ///
    /// Through memory let go of, the access over `self` reaches a byte of the
    /// frame `other` holds only once an address of the frame has left
    /// ([`Exposure::Left`]): before, nothing outside the function can name
    /// it. One over `other` through memory let go of may be made anywhere,
    /// so it reaches a byte of the frame `self` holds whenever one escapes.
    /// Asked of two accesses whose order nothing states, `left` is `true`,
    /// which answers alike whichever comes first. Either reaches no byte of
    /// the frame through an address formed before any left
    /// ([`LetGo::Outside`]), wherever it is made.
    ///
    /// # Arguments
    ///
    /// * `other` - The other access's footprint, placed by the same relation.
    /// * `left` - Whether an address of the frame has left the function where
    ///   the access over `self` is made.
    #[must_use]
    pub fn overlaps(&self, other: &Self, left: bool) -> bool {
        let (
            Self::Placed {
                spans: mine,
                escaped: mine_escaped,
                exposed: mine_exposed,
            },
            Self::Placed {
                spans: theirs,
                escaped: theirs_escaped,
                exposed: theirs_exposed,
            },
        ) = (self, other)
        else {
            return true;
        };
        let shared = mine.iter().any(|&(object, bytes)| {
            theirs.iter().any(|&(other, other_bytes)| {
                object == other
                    && bytes.zip(other_bytes).is_none_or(
                        |((first, end), (other_first, other_end))| {
                            first < other_end && other_first < end
                        },
                    )
            })
        });
        // Whether an access through memory let go of, `through`, made where
        // an address of the frame has `left` or not yet, reaches a byte a
        // span held as `held` holds.
        let reaches = |through: LetGo, held: Exposure, left: bool| match (through, held) {
            (LetGo::Nothing, _) | (_, Exposure::Kept) | (LetGo::Outside, Exposure::Left) => false,
            (_, Exposure::Always) => true,
            (LetGo::Any, Exposure::Left) => left,
        };
        (*mine_escaped != LetGo::Nothing && *theirs_escaped != LetGo::Nothing)
            || reaches(*mine_escaped, *theirs_exposed, left)
            || reaches(*theirs_escaped, *mine_exposed, true)
            || shared
    }
}

/// What a forward analysis of memory asks of the function's aliasing: which
/// alias cells a call may write ([`CallEscape::clobbers`]), and the relation
/// that says whether two accesses may overlap ([`PointsTo::may_overlap`]).
///
/// An oracle the analysis was handed answers both at once ([`CallEscape`]).
/// The function's analyses answer each the first time it is asked
/// ([`FunctionAnalyses`]): a function with no call asks no call question,
/// and one whose stores meet no cell another access may name asks the
/// relation nothing, so neither solves points-to.
///
/// [`FunctionAnalyses`]: crate::analysis::cache::FunctionAnalyses
pub trait AliasOracle {
    /// Whether a call may write the alias cell `key`.
    ///
    /// # Arguments
    ///
    /// * `key` - The cell a fact is held of.
    fn clobbers(&self, key: &AliasKey) -> bool;

    /// The function's points-to relation.
    fn points_to(&self) -> &PointsTo;
}

impl AliasOracle for CallEscape {
    fn clobbers(&self, key: &AliasKey) -> bool {
        Self::clobbers(self, key)
    }

    fn points_to(&self) -> &PointsTo {
        Self::points_to(self)
    }
}

/// The mod-ref question for a call, answered from points-to: which alias cells
/// can a call write?
///
/// A call cannot modify the cell behind a pointer whose address provably never
/// reaches the callee - it is neither passed (directly or transitively) as an
/// argument nor stored into memory that escapes. Built once per function, it
/// lets a forward analysis keep what it knows of such cells across a call
/// instead of forgetting every cell at every call.
///
/// Always sound: where escape cannot be proven - no points-to information for
/// a cell's base, or a base that reaches escaped memory - the cell is
/// clobbered, exactly as forgetting everything would.
///
/// It shares the relation it answers from, so one oracle per function can be
/// kept beside the relation ([`FunctionAnalyses::call_escape`]) and asked by
/// every solve of that function.
///
/// [`FunctionAnalyses::call_escape`]: crate::analysis::cache::FunctionAnalyses::call_escape
#[derive(Debug, Clone)]
pub struct CallEscape {
    /// The function's points-to relation.
    points_to: Arc<PointsTo>,
    /// Locations whose address escapes the function whatever the call -
    /// anything passed to any call, and its points-to closure. A cell whose
    /// base reaches one of these is clobberable by *any* call.
    globally_escaped: BTreeSet<Loc>,
    /// The least byte of each object the calls' inputs reach a cell of: every
    /// byte of it from there up a call may reach ([`i64::MIN`] for all).
    reached_from: BTreeMap<Object, i64>,
}

impl Default for CallEscape {
    /// The oracle built from no information: every call clobbers every cell.
    fn default() -> Self {
        Self {
            points_to: Arc::new(PointsTo::empty()),
            globally_escaped: BTreeSet::new(),
            reached_from: BTreeMap::new(),
        }
    }
}

/// What an access names through its base's pointees
/// ([`PointsTo::may_overlap`]).
enum Named<'a> {
    /// Only whole objects of no bytes, each a location of its own.
    Objects(Pointees<'a>),
    /// Only bytes of objects: cells ([`PointsTo::cell`]).
    Bytes,
    /// Both, an index or an address space moving it, or anywhere.
    Unplaced,
}

impl CallEscape {
    /// Builds the oracle from a function's points-to relation and the
    /// locations handed to some call.
    ///
    /// The seeds must cover **every** call in the function: each call's ordinary
    /// and implicit inputs, and an indirect call's target too. That lets one set
    /// answer for all of them - a single call's reachable closure is a subset
    /// of the closure over every call's arguments, so its union with the global
    /// set *is* the global set, and no call needs a closure of its own.
    #[must_use]
    pub fn new<I>(points_to: Arc<PointsTo>, call_input_values: I) -> Self
    where
        I: IntoIterator<Item = Loc>,
    {
        let globally_escaped = points_to.reachable_closure(call_input_values);
        let mut reached_from: BTreeMap<Object, i64> = BTreeMap::new();
        for (object, offset) in globally_escaped
            .iter()
            .filter_map(|loc| points_to.cell(*loc))
        {
            let from = match (object, offset) {
                (Object::Frame, Some(offset)) => offset,
                _ => i64::MIN,
            };
            let least = reached_from.entry(object).or_insert(from);
            *least = (*least).min(from);
        }
        Self {
            points_to,
            globally_escaped,
            reached_from,
        }
    }

    /// Builds the oracle for `ssa`, seeded with every value it hands a call -
    /// each call's ordinary and implicit inputs and each indirect target - and
    /// every value it stores to memory.
    ///
    /// A stored value escapes as surely as a passed one: an address written to
    /// a static field, a field or an element is there for any callee to read
    /// back and write through. Seeding the arguments alone let a call keep a
    /// cell whose address it could reach through a global.
    #[must_use]
    pub fn of<T: Target>(points_to: Arc<PointsTo>, ssa: &SsaFunction<T>) -> Self {
        let mut values: Vec<Loc> = Vec::new();
        for block in ssa.blocks() {
            for instruction in block.instructions() {
                match instruction.op() {
                    SsaOp::Call(call) => {
                        values.extend(call.handed().map(SsaVarId::as_u32));
                    }
                    SsaOp::StoreStaticField { value, .. }
                    | SsaOp::StoreField { value, .. }
                    | SsaOp::StoreElement { value, .. }
                    | SsaOp::StoreIndirect { value, .. } => values.push(value.as_u32()),
                    _ => {}
                }
            }
        }
        values.sort_unstable();
        values.dedup();
        Self::new(points_to, values)
    }

    /// The relation the oracle answers from.
    #[must_use]
    pub fn points_to(&self) -> &PointsTo {
        &self.points_to
    }

    /// Returns `true` when a call can clobber the alias cell `key`.
    ///
    /// The cell survives only when its base's points-to set is wholly disjoint
    /// from what the function's calls can reach. A base with no points-to
    /// information is treated as reachable: nothing proves it stays local.
    ///
    /// An absolute cell has no base value; it is answered as its constant's
    /// points-to set reads, which is the single unknown location. A slot of
    /// the function's own frame is its own location, reachable exactly when
    /// its address escaped.
    #[must_use]
    pub fn clobbers(&self, key: &AliasKey) -> bool {
        let base = match key.base {
            AddressBase::Value(base) => base,
            AddressBase::Local(index) => {
                return self
                    .globally_escaped
                    .contains(&LOCAL_LOC_BASE.saturating_add(u32::from(index)));
            }
            AddressBase::Argument(index) => {
                return self
                    .globally_escaped
                    .contains(&ARG_LOC_BASE.saturating_add(u32::from(index)));
            }
            AddressBase::Symbol | AddressBase::Number => {
                return self.globally_escaped.contains(&UNKNOWN_LOC);
            }
        };
        let pointees = self.points_to.get(base.as_u32());
        if pointees.is_empty() {
            return true;
        }
        // The byte the key names past each cell its base points at, or any
        // of the object's where an index moves it.
        let moved = key
            .index
            .is_none()
            .then(|| {
                key.offset_bits
                    .checked_div(8)
                    .filter(|_| key.offset_bits % 8 == 0)
            })
            .flatten();
        pointees
            .iter()
            .any(|pointee| match self.points_to.cell_bytes(*pointee) {
                // Through a cell that may be any of several bytes of the
                // frame, any of them moved that far.
                Some((Object::Frame, Some((first, last)))) if first != last => {
                    let Some((first, last)) = moved.and_then(|moved| {
                        Some((first.checked_add(moved)?, last.checked_add(moved)?))
                    }) else {
                        return self.points_to.has_escaped(Object::Frame, None)
                            || self.reached(Object::Frame, None);
                    };
                    let relation = &self.points_to;
                    last >= 0
                        || relation.unfinished.is_some()
                        || relation.escaped.contains(&Object::Frame)
                        || relation.frame_escaped.meets(first, last.saturating_add(1))
                        || self.reached(Object::Frame, Some(last))
                }
                Some((object, bytes)) => {
                    let moved = |byte: i64| moved.and_then(|moved| byte.checked_add(moved));
                    let byte = bytes.and_then(|(first, _)| moved(first));
                    // A byte of the frame's space of offsets moved across the
                    // entry stack pointer is the caller's, or the frame's.
                    let object =
                        byte.map_or(object, |byte| self.points_to.space.object_at(object, byte));
                    // A call reaching from a byte at or below the last of
                    // them reaches one.
                    let last = bytes.and_then(|(_, last)| moved(last));
                    self.points_to.has_escaped(object, byte) || self.reached(object, last)
                }
                None => self.globally_escaped.contains(pointee),
            })
    }

    /// Whether a call may reach byte `byte` of `object` (`None` for any of
    /// its bytes) through what the function hands its calls: a cell of the
    /// object the calls' inputs reach, of the frame one at or below the byte.
    fn reached(&self, object: Object, byte: Option<i64>) -> bool {
        self.reached_from
            .get(&object)
            .is_some_and(|from| byte.is_none_or(|byte| byte >= *from))
    }
}

/// The load / store constraints, indexed by the pointer location they
/// dereference.
///
/// What an address is formed from ([`FixedAddresses`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Root {
    /// The object an anchor names a byte of ([`Constraint::Points`]): a
    /// slot of the frame, a global of the image.
    Object(Object),
    /// A pointer the function forms no other way: one it loads, or a call
    /// returns. Each time it is that value, the address it roots is one
    /// address, a field of the record it points at.
    Value(Loc),
}

/// Each pointer's root and byte where the function forms it at a fixed one
/// from a single root, followed through constant moves and copies: `None`
/// where two of them place it apart.
struct FixedAddresses(BTreeMap<Loc, Option<(Root, i64)>>);

impl FixedAddresses {
    /// The addresses `constraints` place their pointers at.
    fn of(constraints: &[Constraint]) -> Self {
        let mut offsets: BTreeMap<Loc, Option<(Root, i64)>> = BTreeMap::new();
        let place = |offsets: &mut BTreeMap<Loc, Option<(Root, i64)>>,
                     ptr: Loc,
                     offset: Option<(Root, i64)>| match offsets.get(&ptr) {
            None => {
                offsets.insert(ptr, offset);
                true
            }
            Some(known) if *known != offset && known.is_some() => {
                offsets.insert(ptr, None);
                true
            }
            Some(_) => false,
        };
        // The pointers an anchor, a constant move or a copy forms, which
        // are no roots of their own.
        let formed: BTreeSet<Loc> = constraints
            .iter()
            .filter_map(|constraint| match *constraint {
                Constraint::Offset {
                    dst,
                    by: Shift::Bytes(_),
                    ..
                }
                | Constraint::Copy { dst, .. }
                | Constraint::Points { ptr: dst, .. } => Some(dst),
                _ => None,
            })
            .collect();
        for constraint in constraints {
            match *constraint {
                Constraint::Points {
                    ptr,
                    object,
                    offset,
                } => {
                    place(&mut offsets, ptr, Some((Root::Object(object), offset)));
                }
                Constraint::Load { ptr, .. } | Constraint::Store { ptr, .. }
                    if !formed.contains(&ptr) =>
                {
                    place(&mut offsets, ptr, Some((Root::Value(ptr), 0)));
                }
                Constraint::Offset {
                    src,
                    by: Shift::Bytes(_),
                    ..
                }
                | Constraint::Copy { src, .. }
                    if !formed.contains(&src) =>
                {
                    place(&mut offsets, src, Some((Root::Value(src), 0)));
                }
                _ => {}
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for constraint in constraints {
                let (dst, src, by) = match *constraint {
                    Constraint::Offset {
                        dst,
                        src,
                        by: Shift::Bytes(by),
                    } => (dst, src, by),
                    Constraint::Copy { dst, src } => (dst, src, 0),
                    _ => continue,
                };
                let Some(from) = offsets.get(&src).copied() else {
                    continue;
                };
                let moved = from.and_then(|(root, from)| Some((root, from.checked_add(by)?)));
                changed |= place(&mut offsets, dst, moved);
            }
        }
        Self(offsets)
    }

    /// The root and byte `ptr` is formed at, where it is one.
    fn of_pointer(&self, ptr: Loc) -> Option<(Root, i64)> {
        self.0.get(&ptr).copied().flatten()
    }

    /// The offset into the frame `ptr` is formed at, where it is one.
    fn in_frame(&self, ptr: Loc) -> Option<i64> {
        match self.of_pointer(ptr) {
            Some((Root::Object(Object::Frame), offset)) => Some(offset),
            _ => None,
        }
    }
}

/// Written once while loading the constraint set and never mutated afterwards.
/// Kept out of [`SolverGraph`] precisely so the worklist loop can hold these
/// borrowed while it mutates the solver state - the two are disjoint, and
/// merging them would force the loop to clone an edge list on every pop just to
/// satisfy the borrow checker.
#[derive(Default)]
struct DerefConstraints {
    /// Load constraints indexed by pointer: `ptr → {dst}` means `dst = *ptr`.
    loads: BTreeMap<Loc, BTreeSet<Loc>>,
    /// Store constraints indexed by pointer: `ptr → {src}` means `*ptr = src`.
    stores: BTreeMap<Loc, BTreeSet<Loc>>,
    /// Offset constraints indexed by the pointer moved: `src → {(dst, by)}`
    /// means `dst = src + by`.
    offsets: BTreeMap<Loc, Vec<(Loc, Shift)>>,
    /// The widths of the accesses through each pointer ([`Constraint::Width`]).
    widths: BTreeMap<Loc, BTreeSet<Option<u32>>>,
    /// The pointers that escape ([`Constraint::Escape`]).
    escapes: BTreeSet<Loc>,
    /// What calls reach through each pointer ([`Constraint::Touch`]).
    touches: BTreeMap<Loc, BTreeSet<Touch>>,
    /// Block copies, indexed by either pointer: `loc → {(dst, src)}`
    /// ([`Constraint::CopyCells`]).
    copies: BTreeMap<Loc, BTreeSet<(Loc, Loc)>>,
    /// The moves a loop's cursor steps by, `(src, dst)`
    /// ([`Self::mark_walks`]).
    walks: BTreeSet<(Loc, Loc)>,
    /// The pointers a loop steps, each on a cycle of [`Self::walks`].
    walkers: BTreeSet<Loc>,
}

impl DerefConstraints {
    /// Marks each move a loop's cursor steps by as a walk: a move on a cycle
    /// of moves and `copy_edges` that does not bring the pointer back to the
    /// byte it left, `p = phi(start, q); q = p - 1`. Any other move is a
    /// displacement, `sp + 16`, which names the byte that far on as it is,
    /// though the byte it is made from lies in an object of its own: a
    /// frame's addresses are all its stack pointer's displacements, and one
    /// pushed and popped around a loop comes back where it was. A value
    /// stored at an address the function forms at a fixed byte of one root
    /// ([`FixedAddresses`]), a slot of the frame, a global of the image, a
    /// field of a record it loads the address of, flows to each load from
    /// that address, as a copy does: a cursor a loop keeps in its slot walks,
    /// as a count a loop keeps in a global or a record's field steps. One that flows back only
    /// through other memory is no walk here; the solve bounds it by the
    /// bytes it names ([`Cells::bound_walk`]).
    ///
    /// # Arguments
    ///
    /// * `copy_edges` - The copy constraints, `src → {dst}`.
    /// * `fixed` - The fixed address each pointer is formed at.
    fn mark_walks(&mut self, copy_edges: &FxHashMap<Loc, FxHashSet<Loc>>, fixed: &FixedAddresses) {
        // Each flow `src → dst` and how far it moves the pointer, `None` for
        // an amount nothing bounds.
        let mut flows: BTreeMap<Loc, Vec<(Loc, Option<i64>)>> = BTreeMap::new();
        for (&src, moved) in &self.offsets {
            for &(dst, by) in moved {
                let by = match by {
                    Shift::Bytes(bytes) => Some(bytes),
                    Shift::Unknown
                    | Shift::Allocating
                    | Shift::Indexed(_)
                    | Shift::Aligned(_)
                    | Shift::Spanning { .. } => None,
                };
                flows.entry(src).or_default().push((dst, by));
            }
        }
        for (&src, dsts) in copy_edges {
            flows
                .entry(src)
                .or_default()
                .extend(dsts.iter().map(|&dst| (dst, Some(0))));
        }
        // What is stored at and loaded from each fixed address.
        let mut slots: BTreeMap<(Root, i64), (Vec<Loc>, Vec<Loc>)> = BTreeMap::new();
        for (&ptr, srcs) in &self.stores {
            if let Some(address) = fixed.of_pointer(ptr) {
                slots.entry(address).or_default().0.extend(srcs);
            }
        }
        for (&ptr, dsts) in &self.loads {
            if let Some(address) = fixed.of_pointer(ptr) {
                slots.entry(address).or_default().1.extend(dsts);
            }
        }
        for (stored, loaded) in slots.values() {
            for &src in stored {
                flows
                    .entry(src)
                    .or_default()
                    .extend(loaded.iter().map(|&dst| (dst, Some(0))));
            }
        }
        let mut graph: IndexedGraph<Loc, ()> = IndexedGraph::new();
        for (&src, dsts) in &flows {
            for &(dst, _) in dsts {
                // `add_edge` fails only on a broken graph invariant; a flow
                // it drops leaves a walk a displacement, which names exact
                // bytes.
                if graph.add_edge(src, dst, ()).is_err() {
                    warn!("points-to: flow {src} -> {dst} not recorded");
                }
            }
        }
        for members in graph.strongly_connected_components() {
            let component: BTreeSet<Loc> = members.iter().copied().collect();
            let inside = |src: Loc| {
                flows
                    .get(&src)
                    .into_iter()
                    .flatten()
                    .filter(|(dst, _)| component.contains(dst))
                    .map(move |&(dst, by)| (src, dst, by))
            };
            // Each member's displacement from the first, along the flows in
            // the component: a cycle that moves the pointer is one that
            // reaches a member at a second displacement.
            let Some(&root) = members.first() else {
                continue;
            };
            let mut placed: BTreeMap<Loc, i64> = BTreeMap::from([(root, 0)]);
            let mut pending = vec![root];
            let mut drifts = false;
            while let Some(src) = pending.pop() {
                let Some(&at) = placed.get(&src) else {
                    continue;
                };
                for (_, dst, by) in inside(src) {
                    let Some(moved) = by.and_then(|by| at.checked_add(by)) else {
                        drifts = true;
                        continue;
                    };
                    match placed.get(&dst) {
                        Some(&known) => drifts |= known != moved,
                        None => {
                            placed.insert(dst, moved);
                            pending.push(dst);
                        }
                    }
                }
            }
            if drifts {
                self.walkers.extend(members.iter().copied());
                self.walks.extend(
                    members
                        .iter()
                        .flat_map(|&src| inside(src))
                        .map(|(src, dst, _)| (src, dst)),
                );
            }
        }
    }
}

/// How many distinct bytes of one object one pointer may point at before
/// the object is one cell: a pointer a loop walks reaches a new byte each
/// trip, where a record's pointer names one of a few.
const MAX_POINTER_BYTES: usize = 16;

/// The cells a solve names ([`Constraint::Points`]), minted as constraints
/// and moves reach them.
#[derive(Default)]
struct Cells {
    /// Which of the frame's space of offsets is the frame's
    /// ([`Constraint::StackArguments`]).
    space: FrameSpace,
    /// The most bytes of one object named apart ([`Budget::ObjectCells`]).
    most_bytes: usize,
    /// The object named past [`Self::most_bytes`] in most bytes, where one
    /// was: it is one cell.
    coarsened: Option<Exhaustion>,
    /// Each cell's location, by object and byte.
    by_name: BTreeMap<(Object, Option<i64>), Loc>,
    /// Each cell's object and byte, by its distance from [`CELL_LOC_BASE`].
    names: Vec<(Object, Option<i64>)>,
    /// Each object's cells.
    of: BTreeMap<Object, Vec<Loc>>,
    /// The objects that are one cell.
    collapsed: BTreeSet<Object>,
    /// The objects whose bytes always escaped ([`Object::always_escaped`])
    /// named past [`Self::most_bytes`]: a byte of one not named before is
    /// the object's whole cell, which stands beside the cells named before
    /// ([`Self::cell`]).
    full: BTreeSet<Object>,
    /// Each object's bytes that are one cell, apart from its others
    /// ([`Self::merge`]), by the order they were merged in.
    merged: BTreeMap<Object, Vec<Merged>>,
    /// The bytes each object's accesses move, as `(first byte, length)`.
    accessed: BTreeMap<Object, BTreeSet<(i64, u32)>>,
    /// The bytes of each object the host knows are one object of its own
    /// ([`Constraint::FrameObject`]).
    declared: BTreeMap<Object, DeclaredObjects>,
    /// The objects whose addresses escaped the function; the image always,
    /// which any other function may read and write.
    escaped: BTreeSet<Object>,
    /// What of the frame escaped, where only some of it did, each byte
    /// lowered to the first of the bytes an access moves that hold it
    /// ([`Self::escape`]).
    frame_escaped: FrameEscapes,
    /// The bytes of each object a call reaches ([`Self::touch`]).
    touched: BTreeMap<Object, Vec<Touched>>,
    /// Block copies between objects: each cell of the first object in the
    /// bytes the copy reads ([`Cells::reaching`]) is copied into the second's
    /// bytes from the first many bytes further to the last
    /// ([`Cells::span`]), `None` where it is copied into the second's one
    /// cell.
    copied: BTreeSet<(Object, Touched, Displacements, Object)>,
    /// The cells named since the copies were last applied ([`Self::drain`]).
    fresh: Vec<Loc>,
    /// The span cells ([`Self::span`]), each by its object and bytes
    /// `[first, end)`.
    spans: BTreeMap<(Object, i64, i64), Loc>,
    /// The bytes `[first, end)` of its object each span cell may stand for
    /// any byte of.
    span_of: BTreeMap<Loc, (i64, i64)>,
    /// The bytes each span cell reaches, by object ([`Spanned`]).
    spanned: BTreeMap<Object, Vec<Spanned>>,
    /// Each span cell's write sink ([`Self::written`]).
    sinks: BTreeMap<Loc, Loc>,
}

/// The least and the most bytes a block copy moves each byte it copies
/// ([`Cells::copy`]); `None` where it copies into the whole object.
type Displacements = Option<(i64, i64)>;

/// Bytes of one object that are one cell ([`Cells::merge`]): an access of no
/// stated width reaches from its first byte on, and two accesses of
/// overlapping bytes may each be the other's, so neither names its bytes
/// apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Merged {
    /// The first byte.
    first: i64,
    /// The byte past the last, `None` for the object's end.
    end: Option<i64>,
    /// The cell they are.
    cell: Loc,
}

impl Merged {
    /// Whether byte `offset` lies in these bytes.
    fn holds(&self, offset: i64) -> bool {
        self.first <= offset && self.end.is_none_or(|end| offset < end)
    }

    /// Whether these bytes meet `first..end`, `end` `None` for the object's
    /// end.
    fn meets(&self, first: i64, end: Option<i64>) -> bool {
        end.is_none_or(|end| self.first < end) && self.end.is_none_or(|own| first < own)
    }
}

/// The bytes a span cell reaches ([`Cells::span`]): a read through it reads
/// any of them, which is what `read`, the span cell, holds, each of their
/// cells feeding it; a write through it writes any of them, which is what
/// `write` holds, feeding each of their cells and `read`. A byte's own cell
/// holds what is stored to that byte and what is written through the span,
/// and no other byte's: a pointer that may be any byte of a buffer does not
/// make the locals beside it one variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Spanned {
    /// The first byte.
    first: i64,
    /// The byte past the last, `None` for the object's end.
    end: Option<i64>,
    /// The span cell: what a read through it reads.
    read: Loc,
    /// Its write sink: what a write through it writes.
    write: Loc,
}

impl Spanned {
    /// Whether byte `offset` lies in these bytes.
    fn holds(&self, offset: i64) -> bool {
        self.first <= offset && self.end.is_none_or(|end| offset < end)
    }
}

/// What a call reaches through one pointer ([`Constraint::Touch`]): the bytes
/// and what it does there, as the constraint states them.
type Touch = (Reached, Reach);

/// The bytes `[first, end)` of an object of the frame the host knows, and
/// whether it ends there or may run past them ([`DeclaredObjects`]).
type ObjectBytes = (i64, i64, bool);

/// The bytes of an object the host knows are objects of their own
/// ([`Constraint::FrameObject`]), each `[first, end)` and whether the
/// object ends there, and the areas of the frame they lie in
/// ([`FrameSpace`]). Objects that overlap are one, and where each object
/// of no known end among them lies whole in one that ends, they end: they
/// are a wall ([`Self::walls`]). The walls tile each area: a byte in none
/// lies in an object between those around it, the gap from the end of the
/// one below to the start of the one above, or to the area's end where
/// none is ([`Self::containing`]). The words the function saves registers in
/// ([`Constraint::FrameSave`]) bound what an address let go of reaches
/// ([`Self::escaping`]), and no index. The words calls read as their stack
/// arguments ([`Constraint::CallArguments`]) bound the gaps beside them, and
/// nothing of the bytes among them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct DeclaredObjects {
    /// Each object's bytes.
    objects: BTreeSet<ObjectBytes>,
    /// The bytes `[first, end)` of each run of objects that overlap and
    /// end, ascending: the objects no pointer into another runs into.
    walls: Vec<(i64, i64)>,
    /// The first byte of each word the function saves a register in.
    saves: BTreeSet<i64>,
    /// The bytes `[first, end)` of each run of words calls read as their
    /// stack arguments, ascending, runs that meet or overlap as one.
    arguments: Vec<(i64, i64)>,
    /// The areas of the frame: its own bytes below the entry stack pointer,
    /// and the stack arguments.
    space: FrameSpace,
}

impl DeclaredObjects {
    /// No object, and no stack arguments.
    const NONE: Self = Self::of(FrameSpace::NONE);

    /// No object yet, in the frame `space` lays out.
    const fn of(space: FrameSpace) -> Self {
        Self {
            objects: BTreeSet::new(),
            walls: Vec::new(),
            saves: BTreeSet::new(),
            arguments: Vec::new(),
            space,
        }
    }

    /// Records the bytes `first..end` as bytes of an object, which `ends`
    /// there or may run past them, returning whether they were not recorded
    /// so already.
    fn insert(&mut self, first: i64, end: i64, ends: bool) -> bool {
        let inserted = self.objects.insert((first, end, ends));
        if inserted {
            self.walls = self.walls();
        }
        inserted
    }

    /// These objects, in a frame whose words the function saves registers
    /// in and whose words its calls read as stack arguments `constraints`
    /// state ([`Constraint::FrameSave`], [`Constraint::CallArguments`]), read
    /// before any cell is named.
    fn stating(mut self, constraints: &[Constraint]) -> Self {
        let mut arguments: Vec<(i64, i64)> = Vec::new();
        for constraint in constraints {
            match *constraint {
                Constraint::FrameSave { first, bytes } if bytes > 0 => {
                    self.saves.insert(first);
                }
                Constraint::CallArguments { first, bytes } => {
                    if let Some(end) = i64::try_from(bytes)
                        .ok()
                        .and_then(|bytes| first.checked_add(bytes))
                        .filter(|end| *end > first)
                    {
                        arguments.push((first, end));
                    }
                }
                _ => {}
            }
        }
        arguments.sort_unstable();
        for (first, end) in arguments {
            match self.arguments.last_mut() {
                Some(last) if first <= last.1 => last.1 = last.1.max(end),
                _ => self.arguments.push((first, end)),
            }
        }
        self
    }

    /// The runs of objects that overlap, `[first, end)`, that end: where
    /// every object of no known end among them lies whole in one that ends.
    /// One that may run past its bytes, as a record known only by the
    /// members the function touches does, may run either way, past the
    /// objects in it, up to the walls around it.
    fn walls(&self) -> Vec<(i64, i64)> {
        let mut runs: Vec<(i64, i64, Vec<ObjectBytes>)> = Vec::new();
        for &(first, end, ends) in &self.objects {
            match runs.last_mut() {
                Some((_, run_end, members)) if first < *run_end => {
                    *run_end = (*run_end).max(end);
                    members.push((first, end, ends));
                }
                _ => runs.push((first, end, vec![(first, end, ends)])),
            }
        }
        runs.into_iter()
            .filter(|(.., members)| {
                members.iter().all(|&(first, end, ends)| {
                    ends || members.iter().any(|&(held_first, held_end, held_ends)| {
                        held_ends && held_first <= first && end <= held_end
                    })
                })
            })
            .map(|(first, end, _)| (first, end))
            .collect()
    }

    /// The bytes of every object, `(first, end)`, whether it ends there or
    /// not.
    fn iter(&self) -> impl Iterator<Item = (i64, i64)> + '_ {
        self.objects.iter().map(|&(first, end, _)| (first, end))
    }

    /// The bytes of the object that holds byte `offset`: the wall that
    /// holds it ([`Self::walls`]), every object of it together, so a record
    /// holding an array is the record and two that overlap are one; where
    /// none does, the gap between the walls around it, within the area of
    /// the frame it lies in ([`FrameSpace::area`]), its end where none is
    /// above, which an object of no known end there lies in, however far it
    /// runs. The words calls read as their stack arguments
    /// ([`Self::arguments`]) bound a gap as walls do, for a byte outside
    /// them: no local runs into them. A byte among them lies in the gap the
    /// walls alone leave, as the stack pointer a call is made with addresses
    /// the locals above them. `None` where `offset` lies in no wall and no
    /// area of the frame, or no wall or end of its area lies below it: a
    /// frame's own bytes run on down past its lowest object. An object's end
    /// holds nothing of it.
    fn containing(&self, offset: i64) -> Option<(i64, i64)> {
        if let Some(&wall) = self
            .walls
            .iter()
            .find(|&&(first, end)| first <= offset && offset < end)
        {
            return Some(wall);
        }
        let (floor, ceiling) = self.space.area(offset)?;
        let arguments: &[(i64, i64)] = if self
            .arguments
            .iter()
            .any(|&(first, end)| first <= offset && offset < end)
        {
            &[]
        } else {
            &self.arguments
        };
        let bounds = || self.walls.iter().chain(arguments);
        let below = bounds()
            .map(|&(_, end)| end)
            .filter(|&end| end <= offset)
            .chain(floor)
            .max()?;
        let above = bounds()
            .map(|&(first, _)| first)
            .filter(|&first| first > offset)
            .chain([ceiling])
            .min()?;
        Some((below, above))
    }

    /// The bytes of the objects a pointer to any of the bytes `first..end`
    /// is in one of ([`Self::containing`]): where they meet objects that
    /// hold every byte from the first of them they hold to the last, save
    /// bytes at one end, which hold none, those objects. `p - 1` of a pointer
    /// anywhere in a buffer runs a byte before it, an overrun of the buffer
    /// rather than a reach of the bytes beside; `p + 32` of one runs into the
    /// object after, which it may be in, as an index from the buffer may;
    /// and a span running from before the buffer into the object after may
    /// be in either. Otherwise every object and gap the bytes meet
    /// ([`Self::spanning`]). `None` where they run where nothing bounds.
    fn holding(&self, first: i64, end: i64) -> Option<(i64, i64)> {
        let last = end.checked_sub(1)?;
        let met = self
            .objects
            .iter()
            .filter(|&&(object_first, object_end, _)| object_first <= last && first < object_end);
        let overrun = met
            .clone()
            .map(|&(object_first, ..)| object_first)
            .min()
            .zip(met.map(|&(_, object_end, _)| object_end).max())
            .map(|(low, high)| (low.max(first), high.saturating_sub(1).min(last)))
            .filter(|&(from, to)| (from, to) != (first, last) && (from == first || to == last));
        match overrun {
            Some((from, to)) => self.spanning(from, to),
            None => self.spanning(first, last),
        }
    }

    /// The bytes of the frame's objects and gaps a pointer to any of the
    /// bytes `first..end` of the frame's space of offsets is in, one entry
    /// for each area of the frame they run through ([`FrameSpace::split`]):
    /// the bytes holding those of the area ([`Self::holding`]), and for the
    /// bytes among them that are no byte of the frame's, the caller's (the
    /// return address's) and the stack's beneath it, those bytes of their
    /// object. `None` where bytes of an area run where nothing bounds.
    fn pieces(&self, first: i64, end: i64) -> Option<Vec<(Object, (i64, i64))>> {
        let mut spans = Vec::new();
        self.space.split(Object::Frame, (first, end), &mut spans);
        spans
            .into_iter()
            .map(|(object, bytes)| match (object, bytes) {
                (Object::Frame, Some((first, end))) => {
                    self.holding(first, end).map(|bytes| (Object::Frame, bytes))
                }
                (_, None) => None,
                (
                    Object::Caller | Object::Beneath | Object::Image | Object::Allocation(_),
                    Some(bytes),
                ) => Some((object, bytes)),
            })
            .collect()
    }

    /// The bytes an address of any of the bytes `first` to `last` lets go
    /// of where it escapes: the objects and gaps that hold them
    /// ([`Self::spanning`]), from the first byte of the object the host
    /// knows `first` lies in, or from `first` itself where it lies in a gap:
    /// an address of a local is of its first byte, and the object it is of
    /// may run up from it to the next object, not down. No further than the
    /// first word above them the function saves a register in
    /// ([`Self::saves`]), which no local runs into. `None` where nothing
    /// bounds the bytes.
    fn escaping(&self, first: i64, last: i64) -> Option<(i64, i64)> {
        let save = self.saves.range(last.saturating_add(1)..).next().copied();
        let Some((start, end)) = self.spanning(first, last) else {
            return save.map(|save| (first, save));
        };
        let known = self
            .objects
            .iter()
            .any(|&(object_first, object_end, ends)| {
                ends && object_first <= first && first < object_end
            });
        Some((
            if known { start } else { first },
            save.map_or(end, |save| end.min(save)),
        ))
    }

    /// The bytes `moved` a span of `before` moves to, kept out of the words
    /// calls read as their stack arguments ([`Self::arguments`]) that
    /// `before` meets none of: a pointer into a local, moved, reaches no
    /// argument a call is staged with, so the bytes it runs into them by are
    /// an overrun of the local, as `p - 1` of a buffer's address is, not a
    /// reach of the argument. Where every byte of `moved` lies in such words,
    /// `moved` as it is.
    fn kept_out(&self, before: (i64, i64), moved: (i64, i64)) -> (i64, i64) {
        let (mut first, mut end) = moved;
        for &(argument_first, argument_end) in &self.arguments {
            let meets = |(low, high): (i64, i64)| low < argument_end && argument_first < high;
            if meets(before) || !meets((first, end)) {
                continue;
            }
            if first < argument_first {
                end = end.min(argument_first);
            } else {
                first = first.max(argument_end);
            }
        }
        if first < end { (first, end) } else { moved }
    }

    /// The bytes of the objects and gaps that hold every byte from `first`
    /// to `last`: the one [`Self::containing`] `first`, and each one beside
    /// it on up to the one holding `last`. A pointer anywhere in those bytes
    /// is in one of them, and an index from it stays in that one; `None`
    /// where a byte between lies where nothing bounds, or the bytes run from
    /// one area of the frame into another.
    fn spanning(&self, first: i64, last: i64) -> Option<(i64, i64)> {
        let (start, mut end) = self.containing(first)?;
        while end <= last {
            let (_, next) = self.containing(end)?;
            end = next;
        }
        Some((start, end))
    }
}

/// What of the frame escaped where only some of it did
/// ([`PointsTo::has_escaped`]): each object the host knows whose address
/// escaped, whole and no byte past it, and each gap between them an address
/// escaped from, from that byte up ([`DeclaredObjects::escaping`]), and the
/// least byte an address nothing bounds escaped from, every byte above it
/// with it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct FrameEscapes {
    /// Each escaped object the host knows, or gap from the byte an address
    /// escaped from up, `[first, end)`.
    objects: BTreeSet<(i64, i64)>,
    /// The least byte an address nothing bounds escaped from.
    from: Option<i64>,
}

impl FrameEscapes {
    /// Nothing escaped.
    const NONE: Self = Self {
        objects: BTreeSet::new(),
        from: None,
    };

    /// Whether byte `offset` escaped.
    fn holds(&self, offset: i64) -> bool {
        self.from.is_some_and(|from| offset >= from)
            || self
                .objects
                .iter()
                .any(|&(first, end)| first <= offset && offset < end)
    }

    /// Whether every byte of `first..end` escaped: the bytes from the least
    /// an address into no object escaped from up hold them, or one escaped
    /// object does.
    fn holds_all(&self, first: i64, end: i64) -> bool {
        self.from.is_some_and(|from| from <= first)
            || self
                .objects
                .iter()
                .any(|&(object_first, object_end)| object_first <= first && end <= object_end)
    }

    /// Whether a byte of `first..end` escaped.
    fn meets(&self, first: i64, end: i64) -> bool {
        first < end
            && (self.from.is_some_and(|from| from < end)
                || self
                    .objects
                    .iter()
                    .any(|&(object_first, object_end)| object_first < end && first < object_end))
    }

    /// Whether byte `offset` escaped, any byte for `None`.
    fn covers(&self, offset: Option<i64>) -> bool {
        match offset {
            Some(offset) => self.holds(offset),
            None => self.from.is_some() || !self.objects.is_empty(),
        }
    }
}

/// Bytes of one object a call reaches ([`Constraint::Touch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Touched {
    /// The first byte.
    first: i64,
    /// The byte past the last, `None` for the object's end.
    end: Option<i64>,
    /// What the call does there.
    reach: Reach,
}

impl Touched {
    /// Whether the cell whose first byte is `offset` (`None` for the cell
    /// of a whole object) lies in these bytes.
    fn reaches(&self, offset: Option<i64>) -> bool {
        offset.is_none_or(|offset| self.first <= offset && self.end.is_none_or(|end| offset < end))
    }

    /// Makes the reached cell `cell` hold anything where the call writes
    /// it, and what is written to it, `written` ([`Cells::written`]), escape
    /// where the call reads it.
    fn apply(&self, (cell, written): (Loc, Loc), graph: &mut SolverGraph, work: &mut Worklist) {
        if self.reach.writes && graph.add_pointee(cell, UNKNOWN_LOC) {
            work.push(cell);
        }
        if self.reach.reads {
            graph.add_copy_edge(written, UNKNOWN_LOC, work);
        }
    }
}

/// What a reach from one cell covers ([`Cells::reaching`]).
struct Reaching {
    /// The object its bytes lie in.
    object: Object,
    /// The byte it reaches from, `None` where it reaches the whole object.
    first: Option<i64>,
    /// The last byte the cell names, of a span cell its last.
    last: Option<i64>,
    /// Whether the cell is a span cell ([`Cells::span`]).
    spanned: bool,
    /// The bytes it covers.
    touched: Touched,
}

/// What a copy reads: the bytes from its source's on, as a call reading
/// through it does ([`Cells::reaching`]).
const COPY_READS: Reach = Reach {
    writes: false,
    reads: true,
    keeps: false,
};

impl Cells {
    /// The cell of byte `offset` of `object`, `None` for the whole of it,
    /// minted on first sight; [`UNKNOWN_LOC`] once the cell band is full.
    ///
    /// A byte of the frame's space of offsets is the caller's, the frame's
    /// or the stack's beneath it as it lies ([`FrameSpace::object_at`]): a
    /// pointer moved below the floor by a constant leaves the frame, and one
    /// moved back by another comes back to it. Naming the whole object, or more of its
    /// bytes than [`Budget::ObjectCells`], makes it one cell, and is recorded
    /// ([`PointsTo::coarsened`]): every cell of it holds what the others do
    /// ([`Self::collapse`]), and every byte of it is that cell from then on.
    /// Not of an object whose bytes always escaped, the image's or the
    /// caller's ([`Object::always_escaped`]): every cell of it, the whole
    /// one's among them, is let go as it is named ([`Self::settle`]), so
    /// each holds what may be anything and lets go of what is stored to it,
    /// which a read through any other sees. Its whole cell stands beside the
    /// cells of its bytes, each of which stays the byte it is: the entry
    /// stack pointer stays the caller's first byte when a pointer may be at
    /// any of them, and the frame's bytes stay at their offsets from it. Past
    /// the budget, a byte of it not named before is the whole cell.
    fn cell(
        &mut self,
        object: Object,
        offset: Option<i64>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> Loc {
        let object = offset.map_or(object, |offset| self.space.object_at(object, offset));
        let offset = offset.filter(|_| !self.collapsed.contains(&object));
        if let Some(loc) = self.by_name.get(&(object, offset)) {
            return *loc;
        }
        if offset.is_some() && self.full.contains(&object) {
            return self.cell(object, None, graph, work);
        }
        let loc = self.named(object, offset, graph, work);
        // A byte of merged bytes holds what they hold, as one named before
        // they were merged does ([`Self::merge`]), and stays the byte it is:
        // an access through it, a move and a call's reach start there.
        if let Some(byte) = offset
            && !self.collapsed.contains(&object)
            && let Some(merged) = self.merged_at(object, byte)
            && loc != merged.cell
            && loc != UNKNOWN_LOC
        {
            graph.unite(loc, merged.cell, work);
        }
        // A byte a span reaches is one a read through the span may read and
        // a write through it may write ([`Spanned`]).
        if let Some(byte) = offset
            && loc != UNKNOWN_LOC
            && !self.span_of.contains_key(&loc)
        {
            let reaching: Vec<Spanned> = self
                .spanned
                .get(&object)
                .into_iter()
                .flatten()
                .filter(|spanned| spanned.holds(byte))
                .copied()
                .collect();
            for spanned in reaching {
                graph.add_copy_edge(loc, spanned.read, work);
                graph.add_copy_edge(spanned.write, loc, work);
            }
        }
        loc
    }

    /// Where a write through the cell `loc` goes: a span cell's write sink,
    /// which feeds every byte the span reaches ([`Spanned`]), and `loc`
    /// itself for any other cell.
    fn written(&self, loc: Loc) -> Loc {
        self.sinks.get(&loc).copied().unwrap_or(loc)
    }

    /// Lets go of the cell `loc`: it holds anything, and what is written to
    /// it ([`Self::written`]) is what may be anywhere holds. Of a span cell,
    /// a read through it reads anything and what is written through it is
    /// let go; what the bytes it reaches hold is not, each of them let go
    /// as it escapes itself.
    fn let_go(&self, loc: Loc, graph: &mut SolverGraph, work: &mut Worklist) {
        if graph.add_pointee(loc, UNKNOWN_LOC) {
            work.push(loc);
        }
        graph.add_copy_edge(self.written(loc), UNKNOWN_LOC, work);
    }

    /// Gives the new cell `loc` of byte `offset` of `object` what the escapes
    /// and calls placed before it did there: it is let go where that byte
    /// escaped ([`Self::let_go`]), and each call reaching it applies.
    fn settle(
        &mut self,
        (object, offset): (Object, Option<i64>),
        loc: Loc,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        if self.has_escaped(object, offset) {
            self.let_go(loc, graph, work);
        }
        let reaching: Vec<Touched> = self
            .touched
            .get(&object)
            .into_iter()
            .flatten()
            .filter(|touched| self.touch_reaches(object, touched, offset))
            .copied()
            .collect();
        for touched in reaching {
            touched.apply((loc, self.written(loc)), graph, work);
        }
    }

    /// Makes the span cell `read` of `object` reach its bytes up to `end`,
    /// `None` for the object's end, where it reached fewer: each cell named
    /// among the bytes it reaches now and did not feeds it, and its write
    /// sink feeds them ([`Spanned`]); cells named there later are tied as
    /// they are named ([`Self::cell`]).
    fn cover(
        &mut self,
        object: Object,
        read: Loc,
        end: Option<i64>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        let Some(spanned) = self
            .spanned
            .get_mut(&object)
            .and_then(|spans| spans.iter_mut().find(|spanned| spanned.read == read))
        else {
            return;
        };
        let before = *spanned;
        let wider = match (before.end, end) {
            (None, _) => return,
            (Some(_), None) => None,
            (Some(own), Some(end)) if end > own => Some(end),
            (Some(_), Some(_)) => return,
        };
        spanned.end = wider;
        let after = *spanned;
        let newly: Vec<Loc> = self
            .of
            .get(&object)
            .into_iter()
            .flatten()
            .copied()
            .filter(|cell| !self.span_of.contains_key(cell))
            .filter(|&cell| {
                self.name(cell)
                    .and_then(|(_, offset)| offset)
                    .is_some_and(|offset| after.holds(offset) && !before.holds(offset))
            })
            .collect();
        for cell in newly {
            graph.add_copy_edge(cell, after.read, work);
            graph.add_copy_edge(after.write, cell, work);
        }
    }

    /// The merged bytes of `object` byte `offset` lies in, where it lies in
    /// any ([`Self::merge`]).
    fn merged_at(&self, object: Object, offset: i64) -> Option<Merged> {
        self.merged
            .get(&object)?
            .iter()
            .find(|merged| merged.holds(offset))
            .copied()
    }

    /// Mints the cell of byte `offset` of `object`, `None` for the whole of
    /// it, named nowhere before ([`Self::cell`]); [`UNKNOWN_LOC`] once the
    /// cell band is full.
    fn named(
        &mut self,
        object: Object,
        offset: Option<i64>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> Loc {
        self.mint((object, offset), true, graph, work)
    }

    /// Mints a cell named byte `offset` of `object`, `None` for the whole of
    /// it: where `found`, the cell that name finds ([`Self::named`]), and
    /// otherwise one no name finds ([`Self::span`]); [`UNKNOWN_LOC`] once the
    /// cell band is full.
    fn mint(
        &mut self,
        (object, offset): (Object, Option<i64>),
        found: bool,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> Loc {
        let Some(loc) = u32::try_from(self.names.len())
            .ok()
            .and_then(|index| CELL_LOC_BASE.checked_add(index))
            .filter(|loc| *loc < SYNTHETIC_LOC_BASE)
        else {
            return UNKNOWN_LOC;
        };
        if found {
            self.by_name.insert((object, offset), loc);
        }
        self.names.push((object, offset));
        let most_bytes = self.most_bytes;
        let cells = self.of.entry(object).or_default();
        cells.push(loc);
        let named = cells.len();
        // The whole object's cell, minted when it is made one, is no byte.
        let too_many = offset.is_some() && named > most_bytes;
        if too_many && self.coarsened.is_none_or(|known| known.demand < named) {
            self.coarsened = Some(Exhaustion {
                budget: Budget::ObjectCells,
                limit: most_bytes,
                demand: named,
            });
        }
        // A span cell is settled once its sink is ([`Self::span`]).
        if found {
            self.settle((object, offset), loc, graph, work);
        }
        // A copy out of the object reaches the new cell too, once drained.
        self.fresh.push(loc);
        if offset.is_none() {
            if !object.always_escaped() {
                self.collapse(object, loc, graph, work);
            }
        } else if too_many {
            // Of an object that is not made one cell, the byte is its whole
            // cell from now on, and the cell minted for it no byte's.
            if object.always_escaped() {
                self.full.insert(object);
                self.by_name.remove(&(object, offset));
            }
            return self.cell(object, None, graph, work);
        }
        loc
    }

    /// Applies the copies out of each object to its cells named since the last
    /// drain ([`Self::copy`]), and to those the copies name in turn.
    fn drain(&mut self, graph: &mut SolverGraph, work: &mut Worklist) {
        while let Some(loc) = self.fresh.pop() {
            let Some((object, _)) = self.name(loc) else {
                continue;
            };
            let offset = self.name(loc).and_then(|(_, offset)| offset);
            let copies: Vec<(Displacements, Object)> = self
                .copied
                .iter()
                .filter(|(from, read, _, _)| {
                    *from == object && self.touch_reaches(object, read, offset)
                })
                .map(|(_, _, delta, to)| (*delta, *to))
                .collect();
            for copy in copies {
                self.copy_cell(loc, copy, graph, work);
            }
        }
    }

    /// States each collapsed object as the one cell it is, in the solved
    /// `sets` and in the names ([`Self::collapse`]): a pointer to a byte of
    /// it named before it collapsed points at the whole of it, as one named
    /// after does, and the byte names the object, no byte of it.
    ///
    /// Collapsing ties the cells' contents together but leaves each pointer
    /// to an earlier byte naming that byte alone, so which pointers name the
    /// whole would follow the order the solve reached them in: two pointers
    /// into one collapsed object would read as pointing into disjoint cells,
    /// a stack pointer moved by `sp - n` apart from a slot named first.
    fn one_cell_each(&mut self, sets: &mut FxHashMap<Loc, FxHashSet<Loc>>) {
        // Each merged bytes' cells named before they merged point at their
        // one cell too, and keep their bytes' names: what escaped of them is
        // asked byte by byte ([`Self::has_escaped`]).
        for (object, ranges) in &self.merged {
            if self.collapsed.contains(object) {
                continue;
            }
            for merged in ranges {
                let bytes: FxHashSet<Loc> = self
                    .of
                    .get(object)
                    .into_iter()
                    .flatten()
                    .copied()
                    .filter(|&loc| loc != merged.cell)
                    .filter(|&loc| {
                        self.name(loc)
                            .and_then(|(_, offset)| offset)
                            .is_some_and(|offset| merged.holds(offset))
                    })
                    .collect();
                if bytes.is_empty() {
                    continue;
                }
                for set in sets.values_mut() {
                    if !set.is_disjoint(&bytes) {
                        set.insert(merged.cell);
                    }
                }
            }
        }
        for object in &self.collapsed {
            let Some(&whole) = self.by_name.get(&(*object, None)) else {
                continue;
            };
            let bytes: FxHashSet<Loc> = self
                .of
                .get(object)
                .into_iter()
                .flatten()
                .copied()
                .filter(|cell| *cell != whole)
                .collect();
            if bytes.is_empty() {
                continue;
            }
            for set in sets.values_mut() {
                if !set.is_disjoint(&bytes) {
                    set.insert(whole);
                }
            }
            for byte in &bytes {
                if let Some(name) = byte
                    .checked_sub(CELL_LOC_BASE)
                    .and_then(|index| usize::try_from(index).ok())
                    .and_then(|index| self.names.get_mut(index))
                {
                    name.1 = None;
                }
            }
        }
    }

    /// The object and byte the cell `loc` names; `None` where it is no cell.
    fn name(&self, loc: Loc) -> Option<(Object, Option<i64>)> {
        loc.checked_sub(CELL_LOC_BASE)
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| self.names.get(index))
            .copied()
    }

    /// Copies what `src` holds into `dst` byte for byte, where both are cells
    /// ([`Constraint::CopyCells`]): each cell of the bytes the copy reads,
    /// those from `src`'s on as a call reading through it reaches them
    /// ([`Self::reaching`]), into the cell as far from `dst`, now and as
    /// cells are named. Where either may be any of several bytes
    /// ([`Self::span`]), a byte copied may land as far from any of `dst`'s as
    /// it lies from any of `src`'s: in the span of those bytes. A copy from
    /// what may be anywhere writes anything; one to it hands what it reads
    /// away, as a call reading those bytes does ([`Self::touch`]).
    fn copy(&mut self, dst: Loc, src: Loc, graph: &mut SolverGraph, work: &mut Worklist) {
        let read = Reached::From { at: 0, bytes: None };
        match (self.name(src), self.name(dst)) {
            (Some((_, src_offset)), Some((to, dst_offset))) => {
                let Some(Reaching {
                    object: from,
                    touched: reads,
                    ..
                }) = self.reaching(src, read, COPY_READS)
                else {
                    return;
                };
                // The least and the most bytes a byte moves.
                let bytes = |loc: Loc, offset: Option<i64>| {
                    let (first, end) = self
                        .span_of
                        .get(&loc)
                        .copied()
                        .or_else(|| offset.map(|offset| (offset, offset.saturating_add(1))))?;
                    Some((first, end.checked_sub(1)?))
                };
                let delta = bytes(src, src_offset).zip(bytes(dst, dst_offset)).and_then(
                    |((src_first, src_last), (dst_first, dst_last))| {
                        Some((
                            dst_first.checked_sub(src_last)?,
                            dst_last.checked_sub(src_first)?,
                        ))
                    },
                );
                self.record_copy((from, reads, delta, to), graph, work);
            }
            (None, Some(_)) if src == UNKNOWN_LOC => {
                let written = self.written(dst);
                if graph.add_pointee(written, UNKNOWN_LOC) {
                    work.push(written);
                }
            }
            (Some(_), None) if dst == UNKNOWN_LOC => {
                self.touch(src, read, COPY_READS, graph, work);
            }
            _ => {}
        }
    }

    /// Records the copy of the bytes `reads` of `from`, `delta` further into
    /// `to` ([`Self::copy`]), and copies each of their cells named so far. A
    /// copy within one object that may land a byte it reads further into the
    /// bytes it reads would name a byte further on for every byte it
    /// reaches: the object is one cell instead, which the copy leaves as it
    /// was.
    fn record_copy(
        &mut self,
        (from, reads, delta, to): (Object, Touched, Displacements, Object),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        if from == to && self.lands_in(from, &reads, delta) {
            self.cell(from, None, graph, work);
            return;
        }
        if !self.copied.insert((from, reads, delta, to)) {
            return;
        }
        for cell in self.of.get(&from).cloned().unwrap_or_default() {
            let offset = self.name(cell).and_then(|(_, offset)| offset);
            if self.touch_reaches(from, &reads, offset) {
                self.copy_cell(cell, (delta, to), graph, work);
            }
        }
    }

    /// Whether a copy of the bytes `reads` of `object`, `delta` further on,
    /// may land a byte in them: where it moves them at all, unless every byte
    /// lands past them or before them. Of the frame, a reach of no stated end
    /// ends with the object the host knows its first byte lies in
    /// ([`Self::touch_reaches`]).
    fn lands_in(&self, object: Object, reads: &Touched, delta: Displacements) -> bool {
        let Some((least, most)) = delta else {
            return true;
        };
        if (least, most) == (0, 0) {
            return false;
        }
        let end = reads.end.or_else(|| {
            (object == Object::Frame)
                .then(|| self.declared.get(&object))
                .flatten()
                .and_then(|declared| declared.containing(reads.first))
                .map(|(_, end)| end)
        });
        let Some(end) = end else {
            return true;
        };
        reads.first.saturating_add(least) < end
            && end.saturating_sub(1).saturating_add(most) >= reads.first
    }

    /// Copies the cell `cell` into the bytes of `to` as far on as `delta`'s
    /// least to its most ([`Self::copy`]); into the whole of `to` where
    /// `delta` or the cell's byte is unknown. A span cell holds what its
    /// bytes' cells hold, which are copied themselves.
    fn copy_cell(
        &mut self,
        cell: Loc,
        (delta, to): (Displacements, Object),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        if self.span_of.contains_key(&cell) {
            return;
        }
        let offset = self.name(cell).and_then(|(_, offset)| offset);
        let target = match delta.zip(offset).and_then(|((least, most), offset)| {
            Some((
                offset.checked_add(least)?,
                offset.checked_add(most)?.checked_add(1)?,
            ))
        }) {
            Some((first, end)) => self.span((to, first, end), graph, work),
            None => smallvec![self.cell(to, None, graph, work)],
        };
        for target in target {
            graph.add_copy_edge(cell, self.written(target), work);
        }
    }

    /// Whether byte `offset` of `object`, `None` for the whole of it, has
    /// escaped ([`Self::escape`]).
    fn has_escaped(&self, object: Object, offset: Option<i64>) -> bool {
        object.always_escaped()
            || self.escaped.contains(&object)
            || (object == Object::Frame && self.frame_escaped.covers(offset))
    }

    /// Marks what the cell `pointee` points into escaped: each cell of it may
    /// hold anything, and what it holds escapes ([`Self::let_go`]).
    /// Of an object, that is the whole of it; of the frame, the object the
    /// host knows the cell lies in, whose address escaped, and no byte past
    /// it: an access past it is an overrun, not a reach. Where the host knows
    /// no object there, the local the cell begins and every local above it
    /// another escape may begin ([`Constraint::Escape`]), unless the frame is
    /// one cell.
    fn escape(&mut self, pointee: Loc, graph: &mut SolverGraph, work: &mut Worklist) {
        let Some((object, offset)) = self.name(pointee) else {
            return;
        };
        let through = self.span_of.get(&pointee).map(|&(_, end)| end);
        self.escape_from((object, offset), through, graph, work);
    }

    /// The first byte of the bytes of `object` an access moves, a merge
    /// makes one cell or the host knows are one object, that hold byte
    /// `offset`, and of those that hold that one, down: `offset` where none
    /// holds it. An address into a word an access reads (`&cell + 4` of an
    /// eight-byte cell) is one of the word's, and one of a record's member
    /// (`&s.b`) one of the record's.
    fn held_from(&self, object: Object, offset: i64) -> i64 {
        let mut from = offset;
        loop {
            let accessed = self
                .accessed
                .get(&object)
                .into_iter()
                .flatten()
                .filter(|&&(at, length)| at < from && from < at.saturating_add(i64::from(length)))
                .map(|&(at, _)| at);
            let merged = self
                .merged
                .get(&object)
                .into_iter()
                .flatten()
                .filter(|merged| merged.first < from && merged.holds(from))
                .map(|merged| merged.first);
            let declared = self
                .declared
                .get(&object)
                .into_iter()
                .flat_map(DeclaredObjects::iter)
                .filter(|&(first, end)| first < from && from < end)
                .map(|(first, _)| first);
            match accessed.chain(merged).chain(declared).min() {
                Some(lower) => from = lower,
                None => return from,
            }
        }
    }

    /// Records that the bytes `first..end` of `object` are bytes of one
    /// object the host knows, which `ends` there or may run past them
    /// ([`Constraint::FrameObject`]), and reaches them from their first
    /// where an escape or a call already reaches a byte of them
    /// ([`Self::hold`]).
    fn declare(
        &mut self,
        object: Object,
        first: i64,
        end: i64,
        ends: bool,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        let space = self.space;
        if self
            .declared
            .entry(object)
            .or_insert_with(|| DeclaredObjects::of(space))
            .insert(first, end, ends)
        {
            self.hold(object, first, Some(end), graph, work);
        }
    }

    /// Reaches the bytes `first..end` of `object`, `end` `None` for its end,
    /// that an access moves or a merge makes one cell, from their first,
    /// where an escape or a call reaches a byte of them past it
    /// ([`Self::held_from`]): the frame lets them go where the least byte
    /// that escaped lies in them, and a call reaching from a byte in them
    /// reaches them all. One seen before the access does as one seen after
    /// it would.
    fn hold(
        &mut self,
        object: Object,
        first: i64,
        end: Option<i64>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        let within = |byte: i64| first < byte && end.is_none_or(|end| byte < end);
        if object == Object::Frame && self.frame_escaped.from.is_some_and(within) {
            self.escape_from((object, Some(first)), None, graph, work);
        }
        let lowered: Vec<Touched> = self
            .touched
            .get(&object)
            .into_iter()
            .flatten()
            .filter(|touched| within(touched.first))
            .map(|touched| Touched { first, ..*touched })
            .collect();
        for touched in lowered {
            self.record_touch(object, touched, graph, work);
        }
        let lowered: Vec<(Object, Touched, Displacements, Object)> = self
            .copied
            .iter()
            .filter(|(from, reads, _, _)| *from == object && within(reads.first))
            .map(|&(from, reads, delta, to)| (from, Touched { first, ..reads }, delta, to))
            .collect();
        for copy in lowered {
            self.record_copy(copy, graph, work);
        }
    }

    /// Marks `object` escaped from its byte `offset` up ([`Self::escape`]):
    /// of the frame, the object the host knows that byte lies in, or the
    /// gap between them from that byte up ([`DeclaredObjects::escaping`]),
    /// and no byte past it, however far past it the address may run (a span
    /// cell's, up to the byte before `through`, [`Self::span`]): an address
    /// into an object names no byte of the next, and an access through it
    /// past the object is an overrun, not a reach. Where nothing bounds the
    /// bytes there, the bytes from there up; every byte where `offset` is
    /// `None` or the frame is one cell; of any other object, the whole of
    /// it.
    fn escape_from(
        &mut self,
        (object, offset): (Object, Option<i64>),
        through: Option<i64>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        let offset = offset.or((object == Object::Frame).then_some(i64::MIN));
        if object.always_escaped() {
            return;
        }
        // An address into the bytes an access moves lets all of them go: the
        // access reads or writes the escaped byte with the others.
        let offset = offset.map(|offset| self.held_from(object, offset));
        // The bytes from `first` up to `end`, `None` for the object's end,
        // that escape.
        let reached = match (object, offset) {
            (Object::Frame, Some(offset)) if !self.collapsed.contains(&Object::Frame) => {
                let bounds = self
                    .declared
                    .get(&Object::Frame)
                    .and_then(|declared| declared.escaping(offset, offset));
                let through = through.unwrap_or_else(|| offset.saturating_add(1));
                let through = bounds.map_or(through, |(_, end)| through.min(end));
                if self.escaped.contains(&object) || self.frame_escaped.holds_all(offset, through) {
                    return;
                }
                match bounds {
                    Some((first, end)) => {
                        self.frame_escaped.objects.insert((first, end));
                        Some((first, Some(end)))
                    }
                    None => {
                        self.frame_escaped.from = Some(offset);
                        Some((offset, None))
                    }
                }
            }
            _ => {
                if !self.escaped.insert(object) {
                    return;
                }
                None
            }
        };
        for cell in self.of.get(&object).cloned().unwrap_or_default() {
            let tied = match (reached, self.name(cell)) {
                (Some((first, end)), Some((_, Some(offset)))) => {
                    offset >= first && end.is_none_or(|end| offset < end)
                }
                _ => true,
            };
            if tied {
                self.let_go(cell, graph, work);
            }
        }
    }

    /// The bytes a reach from the cell `pointee` covers, as `reached` names
    /// them past it and `reach` says what is done there: of a span cell, from
    /// its first byte's on to past its last's ([`Self::span`]).
    fn reaching(&self, pointee: Loc, reached: Reached, reach: Reach) -> Option<Reaching> {
        let (object, offset) = self.name(pointee)?;
        let (at, bytes) = match reached {
            Reached::Object => (None, None),
            Reached::From { at, bytes } => (Some(at), bytes.map(NonZeroU64::get)),
            Reached::Named { at, bytes } => (Some(at), Some(bytes.get())),
        };
        let first = offset
            .zip(at)
            .and_then(|(offset, at)| offset.checked_add(at));
        // Through a span cell, the bytes from its first byte's on to past its
        // last's ([`Self::span`]); through the span of an object the host
        // knows ends, no byte past the object, which a reach from a byte in
        // it does not pass ([`Self::object_cell`]).
        let spanned = self.span_of.get(&pointee).copied();
        let object_span = spanned.filter(|&(span_first, span_end)| {
            self.declared
                .get(&object)
                .and_then(|declared| declared.containing(span_first))
                == Some((span_first, span_end))
        });
        let last = match spanned {
            Some((span_first, span_end)) => first.and_then(|first| {
                first.checked_add(span_end.checked_sub(span_first)?.checked_sub(1)?)
            }),
            None => first,
        };
        // The bytes lie where their first does in the frame's space of
        // offsets; anywhere in that space, the frame's own are the ones the
        // call can change, the caller's having escaped.
        let object = match first {
            Some(first) => self.space.object_at(object, first),
            None if matches!(object, Object::Caller | Object::Beneath) => Object::Frame,
            None => object,
        };
        // A call reaching from a byte of the bytes an access moves reaches
        // them all.
        let touched = Touched {
            first: first.map_or(i64::MIN, |first| self.held_from(object, first)),
            end: last
                .zip(bytes)
                .and_then(|(last, bytes)| {
                    i64::try_from(bytes)
                        .ok()
                        .and_then(|bytes| last.checked_add(bytes))
                })
                .map(|end| object_span.map_or(end, |(_, object_end)| end.min(object_end))),
            reach,
        };
        Some(Reaching {
            object,
            first,
            last,
            spanned: spanned.is_some(),
            touched,
        })
    }

    /// Records that a call reaches the bytes `reached` names past the cell
    /// `pointee`, as `reach` says ([`Constraint::Touch`]): each cell there
    /// named so far, and each named later ([`Self::cell`]). The cells of an
    /// object that always escaped are tied to what may be anywhere already.
    fn touch(
        &mut self,
        pointee: Loc,
        reached: Reached,
        reach: Reach,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        let Some(Reaching {
            object,
            first,
            last,
            spanned,
            touched,
        }) = self.reaching(pointee, reached, reach)
        else {
            return;
        };
        if object.always_escaped() {
            return;
        }
        if reach.keeps {
            let through = last
                .filter(|_| spanned)
                .and_then(|last| last.checked_add(1));
            self.escape_from((object, first), through, graph, work);
        }
        self.record_touch(object, touched, graph, work);
    }

    /// Records that a call reaches `touched` of `object`, and makes each of
    /// its cells there hold what the call leaves ([`Touched::apply`]).
    fn record_touch(
        &mut self,
        object: Object,
        touched: Touched,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        let recorded = self.touched.entry(object).or_default();
        if recorded.contains(&touched) {
            return;
        }
        recorded.push(touched);
        for cell in self.of.get(&object).cloned().unwrap_or_default() {
            let offset = self.name(cell).and_then(|(_, offset)| offset);
            if self.touch_reaches(object, &touched, offset) {
                touched.apply((cell, self.written(cell)), graph, work);
            }
        }
    }

    /// Whether the call `touched` records reaches the cell of `object` whose
    /// first byte is `offset` (`None` for the cell of a whole object): one of
    /// its bytes, and where it states no end, of the frame, no byte past the
    /// object the host knows its first lies in, as that object stands
    /// ([`DeclaredObjects::containing`]).
    fn touch_reaches(&self, object: Object, touched: &Touched, offset: Option<i64>) -> bool {
        touched.reaches(offset)
            && (touched.end.is_some()
                || object != Object::Frame
                || offset
                    .zip(
                        self.declared
                            .get(&object)
                            .and_then(|declared| declared.containing(touched.first)),
                    )
                    .is_none_or(|(offset, (_, end))| offset < end))
    }

    /// Declares, for each call `constraints` state reaches a fixed number of
    /// bytes from an address of the frame the function forms at a fixed
    /// offset ([`Constraint::Touch`]), those bytes bytes of one object of
    /// the frame, which may run past them ([`Self::declare`]): `fgets`
    /// handed a buffer and its size reaches the buffer, which is at least
    /// as long as that, the address at the offset `offsets` place it
    /// ([`FixedAddresses`]). Where the address lies in an object the host
    /// knows already, the object runs at least that far: `stat` handed
    /// `&st` reads the whole `struct stat` the function's own accesses
    /// spanned part of. A reach bounds what the call touches, not the
    /// object: the buffer may be longer, or a member of a record that holds
    /// more, as `GetDiskFreeSpaceW`'s four counts may be. Only a fixed
    /// address says so; a pointer that may point at the object among others
    /// says nothing of how long it is. A reach running from the frame's own
    /// bytes into the caller's, or the stack arguments', makes no object
    /// ([`FrameSpace::holds`]).
    fn declare_stated(
        &mut self,
        constraints: &[Constraint],
        offsets: &FixedAddresses,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        for constraint in constraints {
            let Constraint::Touch {
                ptr,
                reached:
                    Reached::From {
                        at,
                        bytes: Some(bytes),
                    },
                ..
            } = *constraint
            else {
                continue;
            };
            let Some(first) = offsets
                .in_frame(ptr)
                .and_then(|offset| offset.checked_add(at))
            else {
                continue;
            };
            let Some(end) = i64::try_from(bytes.get())
                .ok()
                .and_then(|bytes| first.checked_add(bytes))
            else {
                continue;
            };
            if self.space.holds((first, end)) {
                self.declare(Object::Frame, first, end, false, graph, work);
            }
        }
    }

    /// Makes `object` one cell, `whole`: each cell of it named so far and
    /// `whole` hold what the other holds.
    fn collapse(
        &mut self,
        object: Object,
        whole: Loc,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        self.collapsed.insert(object);
        let cells = self.of.get(&object).cloned().unwrap_or_default();
        for cell in cells.into_iter().filter(|cell| *cell != whole) {
            graph.unite(cell, whole, work);
        }
    }

    /// Records an access of `bytes` bytes at the cell `pointee`, making the
    /// bytes it may move one cell ([`Self::merge`]): from its byte to the
    /// object's end where it says no width, the frame's ending at the entry
    /// stack pointer; where it overlaps another of the object's accesses
    /// without being the same bytes, the bytes of every access that overlaps
    /// it, and of each that overlaps one of those. The object's other bytes
    /// stay cells of their own. Through a span cell, the span reaches every
    /// byte the access may move ([`Self::cover`]), each staying a cell of its
    /// own. One of the frame that runs into the caller's bytes lets the frame
    /// go from its first, through a span from the lowest byte an access
    /// through it may start at to do so: the object the host knows it lies
    /// in, where it knows one ([`Self::escape_from`]).
    fn access(
        &mut self,
        pointee: Loc,
        bytes: Option<u32>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        // Through a span cell, the bytes the access moves wherever in the
        // span it is made: each a byte the span reaches ([`Spanned`]).
        if let Some(&(first, end)) = self.span_of.get(&pointee)
            && let Some((object, _)) = self.name(pointee)
        {
            let moved = bytes
                .filter(|bytes| *bytes > 0)
                .map(|bytes| end.saturating_sub(1).saturating_add(i64::from(bytes)));
            if object != Object::Frame {
                self.cover(object, pointee, moved, graph, work);
                self.rise_into_frame(object, moved, graph, work);
                return;
            }
            self.cover(
                object,
                pointee,
                Some(moved.unwrap_or(0).min(0)),
                graph,
                work,
            );
            // One that may straddle the entry stack pointer lets the frame go
            // from the lowest byte it may start at doing so, as one through a
            // byte does: an access made wholly in the caller's bytes touches
            // memory anyone holds, and shares no object of the frame.
            let straddles = bytes
                .and_then(|bytes| 1_i64.checked_sub(i64::from(bytes)))
                .map(|lowest| lowest.max(first))
                .filter(|&start| start < 0 && start < end);
            if let Some(start) = straddles {
                self.escape_from((object, Some(start)), None, graph, work);
            }
            return;
        }
        let Some(&(object, Some(offset))) = pointee
            .checked_sub(CELL_LOC_BASE)
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| self.names.get(index))
        else {
            return;
        };
        let Some(bytes) = bytes.filter(|bytes| *bytes > 0) else {
            let end = (object == Object::Frame).then_some(0);
            self.merge(object, offset, end, graph, work);
            self.rise_into_frame(object, None, graph, work);
            return;
        };
        let end = offset.saturating_add(i64::from(bytes));
        self.rise_into_frame(object, Some(end), graph, work);
        // An access of the frame that runs into the caller's bytes reaches
        // what the caller may have let go of.
        if object == Object::Frame && end > 0 {
            self.escape_from((object, Some(offset)), None, graph, work);
        }
        let accessed = self.accessed.entry(object).or_default();
        // Whether another access moves some of the bytes `low..high`.
        let meets = |&(at, length): &(i64, u32), low: i64, high: i64| {
            (at, length) != (offset, bytes)
                && at < high
                && low < at.saturating_add(i64::from(length))
        };
        let overlaps = accessed
            .range(..(end, 0))
            .any(|other| meets(other, offset, end));
        // The bytes of the accesses that overlap this one, and those that
        // overlap them in turn.
        let (mut first, mut last) = (offset, end);
        if overlaps {
            loop {
                let widened = accessed
                    .range(..(last, 0))
                    .filter(|other| meets(other, first, last))
                    .fold((first, last), |(low, high), &(at, length)| {
                        (low.min(at), high.max(at.saturating_add(i64::from(length))))
                    });
                if widened == (first, last) {
                    break;
                }
                (first, last) = widened;
            }
        }
        accessed.insert((offset, bytes));
        if overlaps {
            self.merge(object, first, Some(last), graph, work);
        }
        self.hold(object, offset, Some(end), graph, work);
    }

    /// Lets the frame go from its floor where an access of the stack beneath
    /// it, reaching up to the byte before `end` (`None` where it says no
    /// width), runs into it, as one of the frame running into the caller's
    /// bytes does ([`Self::access`]): the frame's bytes it moves are moved
    /// through memory anyone holds.
    fn rise_into_frame(
        &mut self,
        object: Object,
        end: Option<i64>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        if object != Object::Beneath {
            return;
        }
        if let Some(floor) = self.space.floor
            && end.is_none_or(|end| end > floor)
        {
            self.escape_from((Object::Frame, Some(floor)), None, graph, work);
        }
    }

    /// Makes bytes `first..end` of `object`, `end` `None` for its end, one
    /// cell, with every bytes merged before that they meet: each cell named
    /// in them, then or later ([`Self::cell`]), holds what the others do, as
    /// [`Self::collapse`] ties a whole object's, and stays the byte it is.
    /// The cell of the first byte is theirs. The object's other bytes stay
    /// cells of their own.
    fn merge(
        &mut self,
        object: Object,
        first: i64,
        end: Option<i64>,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) {
        if self.collapsed.contains(&object) {
            return;
        }
        // Grown by every merged bytes they meet, each of which they absorb.
        let (mut first, mut end) = (first, end);
        let mut absorbed: Vec<Merged> = Vec::new();
        {
            let ranges = self.merged.entry(object).or_default();
            let mut kept: Vec<Merged> = Vec::with_capacity(ranges.len());
            let mut changed = true;
            while changed {
                changed = false;
                kept.clear();
                for met in ranges.drain(..) {
                    if met.meets(first, end) {
                        first = first.min(met.first);
                        end = end.zip(met.end).map(|(own, other)| own.max(other));
                        absorbed.push(met);
                        changed = true;
                    } else {
                        kept.push(met);
                    }
                }
                mem::swap(ranges, &mut kept);
            }
        }
        if absorbed.len() == 1
            && absorbed
                .first()
                .is_some_and(|met| (met.first, met.end) == (first, end))
        {
            self.merged.entry(object).or_default().extend(absorbed);
            return;
        }
        let cell = match self.by_name.get(&(object, Some(first))) {
            Some(&loc) => loc,
            None => self.named(object, Some(first), graph, work),
        };
        if cell == UNKNOWN_LOC {
            return;
        }
        self.merged
            .entry(object)
            .or_default()
            .push(Merged { first, end, cell });
        let merged = Merged { first, end, cell };
        let members: Vec<Loc> = self
            .of
            .get(&object)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&loc| loc != cell)
            .filter(|&loc| {
                self.name(loc)
                    .and_then(|(_, offset)| offset)
                    .is_some_and(|offset| merged.holds(offset))
            })
            .collect();
        for member in members {
            graph.unite(member, cell, work);
        }
        self.hold(object, first, end, graph, work);
    }

    /// Bounds the walk the pointer `dst` takes where it now points at more
    /// than [`MAX_POINTER_BYTES`] of the bytes of the object of the cell
    /// `moved`, moved from what the pointer `from` points at where a move
    /// named it: the cells of the bytes it walks, which `dst` then points at
    /// too, the move then being a walk of them ([`Self::walked`]). `None`
    /// where it names no more.
    fn bound_walk(
        &mut self,
        dst: Loc,
        (from, moved): (Option<Loc>, Loc),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> Option<Vec<Loc>> {
        let (object, _) = self.name(moved).filter(|(_, offset)| offset.is_some())?;
        let pointees = graph.set(dst)?;
        if pointees.len() <= MAX_POINTER_BYTES {
            return None;
        }
        let held = pointees
            .iter()
            .filter(|pointee| {
                pointee
                    .checked_sub(CELL_LOC_BASE)
                    .and_then(|index| usize::try_from(index).ok())
                    .and_then(|index| self.names.get(index))
                    .is_some_and(|(held, _)| *held == object)
            })
            .count();
        if held <= MAX_POINTER_BYTES {
            return None;
        }
        let named: Vec<(i64, i64)> = graph
            .set(dst)
            .into_iter()
            .chain(from.and_then(|from| graph.set(from)))
            .flatten()
            .filter_map(|&pointee| {
                self.bytes(pointee)
                    .filter(|&(held, ..)| held == object)
                    .map(|(_, first, end)| (first, end))
            })
            .collect();
        let bounds = match self.walked_regions(object, &named) {
            Some(regions) => regions
                .into_iter()
                .map(|region| self.object_cell(region, graph, work))
                .collect::<Option<Vec<_>>>()
                .map(|cells| cells.into_iter().flatten().collect::<Vec<Loc>>()),
            None => None,
        };
        let bounds = bounds.unwrap_or_else(|| vec![self.cell(object, None, graph, work)]);
        for &bound in &bounds {
            if graph.add_pointee(dst, bound) {
                work.push(dst);
            }
        }
        Some(bounds)
    }

    /// The bytes a walk over the bytes `named` of `object` stays in: of the
    /// frame, for each, the objects or gaps the host's objects place it in,
    /// in each area of the frame it runs through
    /// ([`DeclaredObjects::pieces`]), a pointer staying in the object it
    /// points into however far it is moved, those that overlap one. A
    /// cursor handed buffers of the frame and strings of the image walks
    /// each buffer it is handed, and no other. `None` for any other object,
    /// or where a byte lies where nothing bounds: below the lowest object of
    /// a frame whose floor the host does not know ([`FrameSpace::area`]).
    fn walked_regions(&self, object: Object, named: &[(i64, i64)]) -> Option<Vec<(i64, i64)>> {
        if object != Object::Frame || self.collapsed.contains(&Object::Frame) {
            return None;
        }
        let declared = self.declared.get(&Object::Frame)?;
        let mut regions: Vec<(i64, i64)> = named
            .iter()
            .map(|&(first, end)| declared.pieces(first, end))
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .flatten()
            .filter_map(|(object, bytes)| (object == Object::Frame).then_some(bytes))
            .collect();
        regions.sort_unstable();
        let mut merged: Vec<(i64, i64)> = Vec::with_capacity(regions.len());
        for (first, end) in regions {
            match merged.last_mut() {
                Some(last) if first < last.1 => last.1 = last.1.max(end),
                _ => merged.push((first, end)),
            }
        }
        Some(merged)
    }

    /// Where a walk bounded to the cells `bounds` ([`Self::bound_walk`])
    /// moves the cell `pointee`: to the bound each object or gap `pointee`
    /// lies in is in, in each area of the frame it runs through
    /// ([`DeclaredObjects::pieces`]); to the bound that is its whole object.
    /// A byte the walk named before it was bounded steps on through the
    /// object, not past it, a byte each round. `None` where a piece of
    /// `pointee` lies in an object or gap no bound holds, which the walk may
    /// reach as well, the caller's bytes and the stack's beneath the frame
    /// among them, or where nothing bounds it.
    fn walked(&self, bounds: &[Loc], pointee: Loc) -> Option<Vec<Loc>> {
        let (object, first, end) = self.bytes(pointee)?;
        if let Some(&whole) = bounds
            .iter()
            .find(|&&bound| self.name(bound) == Some((object, None)))
        {
            return Some(vec![whole]);
        }
        let mut moved: Vec<Loc> = self
            .declared
            .get(&object)?
            .pieces(first, end)?
            .into_iter()
            .map(|(piece, (held_first, held_end))| {
                bounds.iter().copied().find(|&bound| {
                    self.bytes(bound)
                        .is_some_and(|(bound_object, bound_first, bound_end)| {
                            bound_object == piece
                                && bound_first <= held_first
                                && held_end <= bound_end
                        })
                })
            })
            .collect::<Option<_>>()?;
        moved.sort_unstable();
        moved.dedup();
        Some(moved)
    }

    /// The object and the bytes `first..end` a pointer to the cell
    /// `pointee` may point at: a span cell's ([`Self::span`]), or its one
    /// byte. `None` where it is no cell, or names no byte of its object, one
    /// cell.
    fn bytes(&self, pointee: Loc) -> Option<(Object, i64, i64)> {
        let (object, offset) = self.name(pointee)?;
        match self.span_of.get(&pointee) {
            Some(&(first, end)) => Some((object, first, end)),
            None => {
                let offset = offset?;
                Some((object, offset, offset.checked_add(1)?))
            }
        }
    }

    /// The span cells of the frame's objects the host knows, or the gaps
    /// between them, a pointer to any of the bytes `first..end` is in, one
    /// for each area of the frame they run through ([`Self::span`],
    /// [`DeclaredObjects::pieces`]), and the span of the caller's bytes and
    /// the stack's beneath the frame among them, where the frame is not one
    /// cell already: a
    /// pointer into one moved by an amount nothing bounds, or walked over
    /// it, stays in it, an access past it being an overrun, and may be at
    /// any of its bytes. `None` where nothing bounds them.
    fn object_cell(
        &mut self,
        (first, end): (i64, i64),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> Option<SmallVec<[Loc; 2]>> {
        if self.collapsed.contains(&Object::Frame) {
            return None;
        }
        let pieces = self.declared.get(&Object::Frame)?.pieces(first, end)?;
        Some(
            pieces
                .into_iter()
                .flat_map(|(object, (first, end))| self.span((object, first, end), graph, work))
                .collect(),
        )
    }

    /// The cells of a pointer to any one of the bytes `moved` of `object`, a
    /// span of `before` moved there ([`Self::span`]): of the frame, kept out
    /// of the words calls read as their stack arguments that `before` meets
    /// none of ([`DeclaredObjects::kept_out`]).
    fn kept_span(
        &mut self,
        object: Object,
        before: (i64, i64),
        moved: (i64, i64),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> SmallVec<[Loc; 2]> {
        let (first, end) = match self.declared.get(&Object::Frame) {
            Some(declared) if object == Object::Frame => declared.kept_out(before, moved),
            _ => moved,
        };
        self.span((object, first, end), graph, work)
    }

    /// The cells of a pointer to any one of the bytes `first..end` of
    /// `object`: one for the bytes in each object they run through, of the
    /// frame's space of offsets the frame's own, the caller's and the
    /// stack's beneath the frame ([`FrameSpace::split`]), each a span of
    /// those bytes ([`Self::piece`]). A move of the pointer moves each by
    /// the same bytes, so the bytes a move takes out of the frame and back
    /// into it are the frame's again.
    fn span(
        &mut self,
        (object, first, end): (Object, i64, i64),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> SmallVec<[Loc; 2]> {
        let mut pieces = Vec::new();
        self.space.split(object, (first, end), &mut pieces);
        pieces
            .into_iter()
            .map(|(object, bytes)| match bytes {
                Some((first, end)) => self.piece((object, first, end), graph, work),
                None => self.cell(object, None, graph, work),
            })
            .collect()
    }

    /// The cell of a pointer to any one of the bytes `first..end` of
    /// `object`, all of them in it ([`Self::span`]): apart from the cell of
    /// byte `first` itself, which is where a pointer to that byte points. A
    /// read through it reads what any byte it reaches holds, and a write
    /// through it writes each of them, each byte's cell holding what is
    /// stored to that byte alone besides ([`Spanned`]). A footprint, an
    /// escape, a call's reach, an access, a block copy and a move through it
    /// take its bytes as the span's ([`PointsTo::cell_bytes`]). A single
    /// byte is that byte's cell; of an object that is one cell, that cell.
    /// Bytes of the image are what may be anywhere, which reaches them, as a
    /// move of a pointer into the image keeps it there or lets it be
    /// anywhere. Of the caller's bytes and the stack's beneath the frame,
    /// which always escaped, it holds anything and lets go of what it is
    /// handed, as each of their cells does ([`Self::settle`]).
    fn piece(
        &mut self,
        (object, first, end): (Object, i64, i64),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> Loc {
        if object == Object::Image {
            return UNKNOWN_LOC;
        }
        if self.collapsed.contains(&object) || end <= first {
            return self.cell(object, None, graph, work);
        }
        if first.checked_add(1) == Some(end) {
            return self.cell(object, Some(first), graph, work);
        }
        if let Some(&loc) = self.spans.get(&(object, first, end)) {
            return loc;
        }
        // The first byte has a cell of its own, which a write through the
        // span reaches whatever else is named.
        let held = self.cell(object, Some(first), graph, work);
        if held == UNKNOWN_LOC || self.collapsed.contains(&object) {
            return held;
        }
        let loc = self.mint((object, Some(first)), false, graph, work);
        // Minting past the cells one object may name makes it one cell,
        // which is what the span is then.
        if loc == UNKNOWN_LOC || self.collapsed.contains(&object) {
            return self.cell(object, None, graph, work);
        }
        let Some(write) = self.sink((object, first)) else {
            return self.cell(object, None, graph, work);
        };
        self.spans.insert((object, first, end), loc);
        self.span_of.insert(loc, (first, end));
        self.sinks.insert(loc, write);
        self.spanned.entry(object).or_default().push(Spanned {
            first,
            end: Some(first),
            read: loc,
            write,
        });
        graph.add_copy_edge(write, loc, work);
        self.cover(object, loc, Some(end), graph, work);
        self.settle((object, Some(first)), loc, graph, work);
        loc
    }

    /// Mints the write sink of a span cell of `object` from byte `first`
    /// ([`Spanned`]): a location no pointer points at, named as the span
    /// cell is and no cell of the object, which only a write through the
    /// span fills; `None` once the cell band is full.
    fn sink(&mut self, (object, first): (Object, i64)) -> Option<Loc> {
        let loc = u32::try_from(self.names.len())
            .ok()
            .and_then(|index| CELL_LOC_BASE.checked_add(index))
            .filter(|loc| *loc < SYNTHETIC_LOC_BASE)?;
        self.names.push((object, Some(first)));
        Some(loc)
    }

    /// Where `pointee` is moved `by`: a cell to its object's byte that far
    /// on, any other location as it is; the entry stack pointer's byte moved
    /// by an amount nothing bounds, the function's own frame as one cell.
    /// Where the move `walks` ([`DerefConstraints::mark_walks`]), a byte of
    /// an object of the frame the host knows ends, or of a gap between them,
    /// stays in that object or gap, and a byte of any other object is
    /// anywhere in it, its whole cell, but for a walk down from the
    /// caller's bytes into the frame. A span cell ([`Self::span`]) moved by a
    /// displacement is the span that far on, and one a walk moves the
    /// objects and gaps it is in, or its object as one cell where nothing
    /// bounds it.
    ///
    /// Any other byte moved by an amount nothing bounds is anywhere in its
    /// object, the object the byte a displacement scaled onto names lies in
    /// ([`Shift::Indexed`]): of the image, what may be anywhere
    /// ([`UNKNOWN_LOC`]); of the frame, what depends on the escapes and
    /// accesses the rest of the relation finds, so which it is waits for them
    /// (`None`, [`Self::undecided_move`]): escapes only grow, and the object
    /// made one cell before a byte of it escapes stays one.
    fn moved(
        &mut self,
        pointee: Loc,
        (by, walks): (Shift, bool),
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> Option<SmallVec<[Loc; 2]>> {
        if let Some(&(first, end)) = self.span_of.get(&pointee) {
            let object = self
                .name(pointee)
                .map_or(Object::Frame, |(object, _)| object);
            return match by {
                Shift::Bytes(0) => Some(smallvec![pointee]),
                Shift::Bytes(_) | Shift::Aligned(_) | Shift::Spanning { .. }
                    if walks
                        && !matches!(by, Shift::Bytes(bytes) if object.walks_into_frame(bytes)) =>
                {
                    let known = (object == Object::Frame)
                        .then(|| self.object_cell((first, end), graph, work))
                        .flatten();
                    Some(known.unwrap_or_else(|| smallvec![self.cell(object, None, graph, work)]))
                }
                Shift::Bytes(bytes) => {
                    Some(match first.checked_add(bytes).zip(end.checked_add(bytes)) {
                        Some(moved) => self.kept_span(object, (first, end), moved, graph, work),
                        None => smallvec![self.cell(object, None, graph, work)],
                    })
                }
                Shift::Aligned(alignment) => Some(match Shift::aligned_down(first, alignment) {
                    Some(aligned) => {
                        self.kept_span(object, (first, end), (aligned, end), graph, work)
                    }
                    None => smallvec![self.cell(object, None, graph, work)],
                }),
                Shift::Spanning { first: least, last } => {
                    Some(match first.checked_add(least).zip(end.checked_add(last)) {
                        Some(moved) => self.kept_span(object, (first, end), moved, graph, work),
                        None => smallvec![self.cell(object, None, graph, work)],
                    })
                }
                Shift::Unknown | Shift::Allocating | Shift::Indexed(_) => None,
            };
        }
        let Some(&(object, offset)) = pointee
            .checked_sub(CELL_LOC_BASE)
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| self.names.get(index))
        else {
            return Some(smallvec![pointee]);
        };
        match (by, offset) {
            (_, None) => Some(smallvec![pointee]),
            // A walk over the frame's object the host knows ends is anywhere
            // in the object: the solve does not bound it by its loop's test,
            // and a step past the object is an overrun, not a reach of the
            // bytes beside. A displacement made once names the byte it moves
            // to: `sp + 16` is the frame's next object, wherever `sp` itself
            // points.
            (Shift::Bytes(bytes), Some(offset)) if walks && object == Object::Frame => self
                .object_cell((offset, offset.checked_add(1)?), graph, work)
                .or_else(|| {
                    Some(smallvec![self.cell(
                        object,
                        offset.checked_add(bytes),
                        graph,
                        work
                    )])
                }),
            // A walk over any other object is anywhere in it, as a span cell
            // a walk moves is: no object the host knows tiles the image, an
            // allocation, the caller's bytes or the stack beneath the frame,
            // and stepped a byte each round the walk would name a new one
            // each round until its object had too many. Down from the
            // caller's bytes and up from the stack beneath it runs into the
            // frame, which shares their space of offsets ([`Object::at`]),
            // where the frame's objects bound it.
            (Shift::Bytes(bytes), Some(_)) if walks && !object.walks_into_frame(bytes) => {
                Some(smallvec![self.cell(object, None, graph, work)])
            }
            (Shift::Bytes(bytes), Some(offset)) => {
                let moved = offset.checked_add(bytes);
                Some(smallvec![self.cell(object, moved, graph, work)])
            }
            // An alignment a walk repeats rounds down again each round: of
            // the frame, the object the host knows the byte is in, else the
            // object as one cell.
            (Shift::Aligned(_) | Shift::Spanning { .. }, Some(offset)) if walks => Some(
                (object == Object::Frame)
                    .then(|| self.object_cell((offset, offset.checked_add(1)?), graph, work))
                    .flatten()
                    .unwrap_or_else(|| smallvec![self.cell(object, None, graph, work)]),
            ),
            // Aligned once, any of the bytes it may round down to: the entry
            // stack pointer realigned is the frame's bytes just below it, or
            // the caller's first where it was aligned already.
            (Shift::Aligned(alignment), Some(offset)) => Some(
                match Shift::aligned_down(offset, alignment).zip(offset.checked_add(1)) {
                    Some((first, end)) => self.span((object, first, end), graph, work),
                    None => smallvec![self.cell(object, None, graph, work)],
                },
            ),
            // Moved to any of a block's elements, the bytes they start at.
            (Shift::Spanning { first, last }, Some(offset)) => Some(
                match offset.checked_add(first).zip(
                    offset
                        .checked_add(last)
                        .and_then(|last| last.checked_add(1)),
                ) {
                    Some((first, end)) => self.span((object, first, end), graph, work),
                    None => smallvec![self.cell(object, None, graph, work)],
                },
            ),
            // The entry stack pointer moved by an amount nothing bounds
            // (`sp - n`) points into the function's own frame, where it
            // allocates: the caller's bytes are reached by stated offsets.
            (Shift::Allocating, Some(0)) if object == Object::Caller => {
                Some(smallvec![self.cell(Object::Frame, None, graph, work)])
            }
            // A byte of the image moved anywhere in it is any byte of
            // memory let go: what may be anywhere, which reaches each.
            (Shift::Unknown | Shift::Allocating | Shift::Indexed(_), Some(offset)) => {
                let at = match by {
                    Shift::Indexed(at) => at,
                    Shift::Bytes(_)
                    | Shift::Unknown
                    | Shift::Allocating
                    | Shift::Aligned(_)
                    | Shift::Spanning { .. } => 0,
                };
                let anchor = offset.checked_add(at)?;
                (self.space.object_at(object, anchor) == Object::Image)
                    .then(|| smallvec![UNKNOWN_LOC])
            }
        }
    }

    /// Where the cell `pointee`, moved `at` bytes and then by an amount
    /// nothing bounds, lies once the relation holds still ([`Self::moved`]):
    /// in the object the byte it names lies in, escaped or not. Of the
    /// image, what may be anywhere: too many objects to be one. Of the
    /// frame, the span cells of the objects the host knows, or the gaps
    /// between them, the bytes it may name are in, one for each area of the
    /// frame they run through and what may be anywhere for the caller's
    /// bytes among them ([`DeclaredObjects::pieces`]), or where nothing
    /// bounds those, the
    /// bytes from them to those the cell names: `buf - 1 + strlen(buf)`, the
    /// `- 1` a compiler folds into the address it indexes from, starts a byte
    /// before the buffer it indexes, an overrun of it; where nothing bounds
    /// either, of a byte that escaped, the bytes an escape of its address
    /// reaches, from those that hold it up to the frame's end
    /// ([`Self::held_from`]), and of one that did not, the frame as one
    /// cell. Of any other object, the object as
    /// one cell: the caller's bytes and an allocation escape whole, each
    /// cell of them let go already. A span cell names any of its bytes moved
    /// that far. An access through what it gives touches the object the
    /// address lies in, the stack's bytes staying the stack's.
    fn undecided_move(
        &mut self,
        pointee: Loc,
        at: i64,
        graph: &mut SolverGraph,
        work: &mut Worklist,
    ) -> SmallVec<[Loc; 2]> {
        let (object, first, end) = match self.bytes(pointee) {
            Some(bytes) => bytes,
            None => match self.name(pointee) {
                Some((Object::Image, None)) => return smallvec![UNKNOWN_LOC],
                Some((object, None)) => return smallvec![self.cell(object, None, graph, work)],
                _ => return smallvec![pointee],
            },
        };
        let (from, to) = (first, end);
        let Some((first, end)) = first.checked_add(at).zip(end.checked_add(at)) else {
            return smallvec![self.cell(object, None, graph, work)];
        };
        let object = self.space.object_at(object, first);
        match object {
            Object::Image => return smallvec![UNKNOWN_LOC],
            Object::Caller | Object::Beneath | Object::Allocation(_) => {
                return smallvec![self.cell(object, None, graph, work)];
            }
            Object::Frame => {}
        }
        let bounds = self.declared.get(&Object::Frame).and_then(|declared| {
            declared
                .pieces(first, end)
                .or_else(|| declared.pieces(first.min(from), end.max(to)))
        });
        match bounds {
            Some(pieces) => pieces
                .into_iter()
                .flat_map(|(object, (first, end))| self.span((object, first, end), graph, work))
                .collect(),
            None if self.has_escaped(Object::Frame, Some(first)) => {
                let from = self.held_from(Object::Frame, first);
                self.span((Object::Frame, from, self.space.end()), graph, work)
            }
            None => smallvec![self.cell(Object::Frame, None, graph, work)],
        }
    }
}

/// The mutable solver state a [`solve`] run propagates over: the points-to sets
/// themselves plus the copy-edge adjacency, both of which grow as the fixpoint
/// is approached.
///
/// The static load / store index lives in [`DerefConstraints`].
///
/// Locations the solve makes one ([`Self::unite`]) keep one set, one list
/// of fresh members and one list of copy edges between them, under the
/// location they were made one with ([`Unions::find`]): two locations each
/// holding what the other does would otherwise each take every member the
/// pair gains, and pass it on to the other along an edge that adds nothing.
#[derive(Default)]
struct SolverGraph {
    /// Each location's current points-to set, by the location it is one
    /// with.
    sets: FxHashMap<Loc, FxHashSet<Loc>>,
    /// The members each location gained since it was last popped: what a
    /// pop propagates, everything before it having gone on already.
    /// Uniqueness is guaranteed because members are pushed only when
    /// `sets[loc].insert(member)` returns `true`.
    fresh: FxHashMap<Loc, Vec<Loc>>,
    /// Copy edges `src → {dst}`: `pts(src) ⊆ pts(dst)` for every `dst`,
    /// from the location `src` is one with.
    copy_edges: FxHashMap<Loc, FxHashSet<Loc>>,
    /// The locations made one.
    unions: Unions,
    /// The loads through what may be anywhere ([`UNKNOWN_LOC`]), by their
    /// results ([`Self::read_anywhere`]).
    anywhere: FxHashSet<Loc>,
    /// Reusable buffer for propagating `src`'s existing members across a new
    /// copy edge without allocating a fresh set.
    scratch: Vec<Loc>,
}

/// The locations a solve made one ([`SolverGraph::unite`]): each, with the
/// location it was made one with.
#[derive(Debug, Default)]
struct Unions(FxHashMap<Loc, Loc>);

impl Unions {
    /// The location `loc` is one with that was made one with no other: the
    /// one whose set, fresh members and copy edges are `loc`'s.
    fn find(&self, mut loc: Loc) -> Loc {
        while let Some(&with) = self.0.get(&loc) {
            loc = with;
        }
        loc
    }
}

impl SolverGraph {
    /// Adds `target` to `loc`'s points-to set, returning `true` when it grew.
    fn add_pointee(&mut self, loc: Loc, target: Loc) -> bool {
        let loc = self.unions.find(loc);
        let grew = self.sets.entry(loc).or_default().insert(target);
        if grew {
            self.fresh.entry(loc).or_default().push(target);
        }
        grew
    }

    /// `loc`'s points-to set, `None` where it has none yet.
    fn set(&self, loc: Loc) -> Option<&FxHashSet<Loc>> {
        self.sets.get(&self.unions.find(loc))
    }

    /// Makes `loc` one with `into`: the two hold what either does from now
    /// on, as copy edges each way would have them hold, with one set between
    /// them. What `into` held goes along `loc`'s edges, which are `into`'s
    /// from then on, and what `loc` held that `into` did not goes on as
    /// `into`'s fresh members.
    ///
    /// Only cells are made one: no constraint reads or writes through a
    /// cell, so none is indexed by one ([`DerefConstraints`]).
    fn unite(&mut self, loc: Loc, into: Loc, work: &mut Worklist) {
        let (loc, into) = (self.unions.find(loc), self.unions.find(into));
        if loc == into {
            return;
        }
        self.unions.0.insert(loc, into);
        let held: Vec<Loc> = self.sets.remove(&loc).into_iter().flatten().collect();
        self.fresh.remove(&loc);
        let edges = self.copy_edges.remove(&loc).unwrap_or_default();
        let had: Vec<Loc> = self
            .sets
            .get(&into)
            .into_iter()
            .flatten()
            .copied()
            .collect();
        let mut onward = Vec::new();
        for dst in edges {
            let dst = self.unions.find(dst);
            if dst != into {
                Self::propagate_into(
                    &mut self.sets,
                    &mut self.fresh,
                    &self.unions,
                    &had,
                    dst,
                    work,
                );
                onward.push(dst);
            }
        }
        self.copy_edges.entry(into).or_default().extend(onward);
        Self::propagate_into(
            &mut self.sets,
            &mut self.fresh,
            &self.unions,
            &held,
            into,
            work,
        );
    }

    /// Every location's points-to set, each location made one with another
    /// holding the set they share.
    fn into_sets(self) -> FxHashMap<Loc, FxHashSet<Loc>> {
        let mut sets = self.sets;
        for &loc in self.unions.0.keys() {
            if let Some(held) = sets.get(&self.unions.find(loc)).cloned() {
                sets.insert(loc, held);
            }
        }
        sets
    }

    /// Adds `members` to `dst`'s points-to set, enqueueing `dst` when it grew
    /// so the new pointees propagate onward.
    ///
    /// Takes the sets rather than `&mut self` so a caller can iterate
    /// `copy_edges` - a different field - while this mutates the points-to
    /// sets, instead of cloning the edge list to break the borrow.
    fn propagate_into(
        sets: &mut FxHashMap<Loc, FxHashSet<Loc>>,
        fresh: &mut FxHashMap<Loc, Vec<Loc>>,
        unions: &Unions,
        members: &[Loc],
        dst: Loc,
        work: &mut Worklist,
    ) {
        let dst = unions.find(dst);
        let held = sets.entry(dst).or_default();
        let mut grew = false;
        let dst_fresh = fresh.entry(dst).or_default();
        for &member in members {
            if held.insert(member) {
                dst_fresh.push(member);
                grew = true;
            }
        }
        if grew {
            work.push(dst);
        }
    }

    /// Makes `dst` the result of a load through what may be anywhere
    /// ([`UNKNOWN_LOC`]): memory the function let go of holds what may be
    /// anywhere, which is every byte that escaped, and of the rest of what
    /// it was handed, the locations no byte of an object names (a bytecode
    /// local's or argument's address, a field's). Each escaped cell is among
    /// what may be anywhere, not a pointee of its own: moved, a cell the
    /// function's own code never addressed would name bytes it keeps to
    /// itself, or the caller's, which what may be anywhere moved never
    /// reaches. What [`UNKNOWN_LOC`] gains later reaches `dst` as it is
    /// popped ([`Self::pass_anywhere`]).
    fn read_anywhere(&mut self, dst: Loc, work: &mut Worklist) {
        if !self.anywhere.insert(dst) {
            return;
        }
        let members: Vec<Loc> = self
            .sets
            .get(&self.unions.find(UNKNOWN_LOC))
            .into_iter()
            .flatten()
            .copied()
            .filter(|member| !(CELL_LOC_BASE..SYNTHETIC_LOC_BASE).contains(member))
            .chain([UNKNOWN_LOC])
            .collect();
        Self::propagate_into(
            &mut self.sets,
            &mut self.fresh,
            &self.unions,
            &members,
            dst,
            work,
        );
    }

    /// Passes the members [`UNKNOWN_LOC`] gained, `fresh`, on to each load
    /// through it ([`Self::read_anywhere`]): those no cell names.
    fn pass_anywhere(&mut self, fresh: &[Loc], work: &mut Worklist) {
        let members: Vec<Loc> = fresh
            .iter()
            .copied()
            .filter(|member| !(CELL_LOC_BASE..SYNTHETIC_LOC_BASE).contains(member))
            .collect();
        if members.is_empty() {
            return;
        }
        for &dst in &self.anywhere {
            Self::propagate_into(
                &mut self.sets,
                &mut self.fresh,
                &self.unions,
                &members,
                dst,
                work,
            );
        }
    }

    /// Adds a copy edge `src → dst` and immediately propagates `src`'s set across
    /// it, so a load/store-induced edge takes effect without a second visit.
    fn add_copy_edge(&mut self, src: Loc, dst: Loc, work: &mut Worklist) {
        let (src, dst) = (self.unions.find(src), self.unions.find(dst));
        if src == dst {
            return;
        }
        // A new edge carries everything `src` holds once; what `src` gains
        // later goes on along it as `src`'s fresh members.
        if self.copy_edges.entry(src).or_default().insert(dst)
            && let Some(members) = self.sets.get(&src)
            && !members.is_empty()
        {
            self.scratch.clear();
            self.scratch.extend(members.iter().copied());
            Self::propagate_into(
                &mut self.sets,
                &mut self.fresh,
                &self.unions,
                &self.scratch,
                dst,
                work,
            );
        }
    }
}

/// A FIFO worklist of locations whose points-to set has grown, de-duplicated so
/// a location queued while already pending is processed only once per growth.
#[derive(Default)]
struct Worklist {
    queue: VecDeque<Loc>,
    queued: FxHashSet<Loc>,
}

impl Worklist {
    /// Enqueues `loc` unless it is already pending.
    fn push(&mut self, loc: Loc) {
        if self.queued.insert(loc) {
            self.queue.push_back(loc);
        }
    }

    /// Dequeues the next pending location, if any.
    fn pop(&mut self) -> Option<Loc> {
        let loc = self.queue.pop_front()?;
        self.queued.remove(&loc);
        Some(loc)
    }
}

/// Solves a constraint set to its least fixpoint.
///
/// Uses an inclusion-based (Andersen) **difference-propagation worklist**: the
/// constraints are loaded once into a `SolverGraph` of points-to sets and copy
/// edges, alongside a static `DerefConstraints` index of the load / store
/// constraints keyed by their pointer, with the `AddressOf` base facts seeding
/// the points-to sets. A location is processed by pushing only the
/// *new* members of its points-to set along its copy edges and, for each load /
/// store it is the pointer of, materializing the dynamic copy edges `o → dst` /
/// `src → o` for every freshly reachable pointee `o`. Re-enqueueing a location
/// whose set grows drives the run to the same least fixpoint as a naive
/// rescan, without re-scanning every constraint each round.
///
/// A step budget proportional to the constraint count caps pathological cubic
/// runs: `budget`'s
/// [`PointsToStepsPerConstraint`](Budget::PointsToStepsPerConstraint) times one
/// more than the constraint count, so an empty or tiny constraint set still has
/// room to converge.
///
/// # Arguments
///
/// * `constraints` - The inclusion constraints to solve; base `AddressOf` facts
///   seed the points-to sets and the rest form the copy / load / store edges.
/// * `context` - The host's context: its budget bounds the solve, and its
///   interrupt stops it.
///
/// # Returns
///
/// The [`PointsTo`] relation at the least fixpoint, or, when the step budget was
/// exceeded or the interrupt tripped, a saturated one that answers every
/// location with [`UNKNOWN_LOC`] and records why ([`PointsTo::unfinished`],
/// [`PointsTo::get`]).
#[must_use]
pub fn solve(constraints: &[Constraint], context: &AnalysisContext<'_>) -> PointsTo {
    let probe = context.probe();
    let mut graph = SolverGraph::default();
    let mut deref = DerefConstraints::default();
    let mut work = Worklist::default();
    let space = FrameSpace::of(constraints);
    let mut cells = Cells {
        most_bytes: context.budget().limit(Budget::ObjectCells),
        space,
        // The frame's areas bound the objects in them whether or not the
        // host knows any ([`DeclaredObjects::containing`]).
        declared: BTreeMap::from([(
            Object::Frame,
            DeclaredObjects::of(space).stating(constraints),
        )]),
        ..Cells::default()
    };
    // What may be anywhere holds what may be anything: a load through an
    // unknown pointer reads an unknown value.
    if graph.add_pointee(UNKNOWN_LOC, UNKNOWN_LOC) {
        work.push(UNKNOWN_LOC);
    }

    // Load the constraint graph: base facts seed points-to sets (and enqueue the
    // pointer for propagation); copy / load / store edges are indexed by source.
    for constraint in constraints {
        match *constraint {
            Constraint::AddressOf { ptr, target } => {
                if graph.add_pointee(ptr, target) {
                    work.push(ptr);
                }
            }
            Constraint::Copy { dst, src } => {
                graph.copy_edges.entry(src).or_default().insert(dst);
                // Seed propagation from a source that may already hold pointees.
                if graph.set(src).is_some() {
                    work.push(src);
                }
            }
            Constraint::Load { dst, ptr } => {
                deref.loads.entry(ptr).or_default().insert(dst);
                if graph.set(ptr).is_some() {
                    work.push(ptr);
                }
            }
            Constraint::Store { ptr, src } => {
                deref.stores.entry(ptr).or_default().insert(src);
                if graph.set(ptr).is_some() {
                    work.push(ptr);
                }
            }
            Constraint::Points {
                ptr,
                object,
                offset,
            } => {
                let cell = cells.cell(object, Some(offset), &mut graph, &mut work);
                if graph.add_pointee(ptr, cell) {
                    work.push(ptr);
                }
            }
            Constraint::Offset { dst, src, by } => {
                deref.offsets.entry(src).or_default().push((dst, by));
                if graph.set(src).is_some() {
                    work.push(src);
                }
            }
            Constraint::Width { ptr, bytes } => {
                deref.widths.entry(ptr).or_default().insert(bytes);
                if graph.set(ptr).is_some() {
                    work.push(ptr);
                }
            }
            Constraint::FrameObject { first, bytes, ends } => {
                let end = i64::try_from(bytes)
                    .ok()
                    .and_then(|bytes| first.checked_add(bytes));
                if let Some(end) = end.filter(|end| *end > first) {
                    cells.declare(Object::Frame, first, end, ends, &mut graph, &mut work);
                }
            }
            // Read before any cell is named ([`FrameSpace::of`]).
            Constraint::StackArguments { .. }
            | Constraint::FrameFloor { .. }
            | Constraint::FrameSave { .. }
            | Constraint::CallArguments { .. } => {}
            Constraint::Escape { ptr } => {
                deref.escapes.insert(ptr);
                if graph.set(ptr).is_some() {
                    work.push(ptr);
                }
            }
            Constraint::Touch {
                ptr,
                reached,
                reach,
            } => {
                deref
                    .touches
                    .entry(ptr)
                    .or_default()
                    .insert((reached, reach));
                if graph.set(ptr).is_some() {
                    work.push(ptr);
                }
            }
            Constraint::CopyCells { dst, src } => {
                for pointer in [dst, src] {
                    deref.copies.entry(pointer).or_default().insert((dst, src));
                    if graph.set(pointer).is_some() {
                        work.push(pointer);
                    }
                }
            }
        }
    }
    let fixed = FixedAddresses::of(constraints);
    deref.mark_walks(&graph.copy_edges, &fixed);
    // The objects of the frame the calls' stated reaches make, known before
    // any escape is placed: an escape placed first could not be bounded after.
    cells.declare_stated(constraints, &fixed, &mut graph, &mut work);
    // What may be anywhere has escaped: a store through an unknown pointer
    // hands its value to whoever holds that pointer.
    deref.escapes.insert(UNKNOWN_LOC);
    cells.drain(&mut graph, &mut work);

    // Safety budget. The difference-propagation worklist converges by monotone
    // set growth, but a crafted function with dense aliasing can drive
    // worst-case cubic work and pin a CPU core. Bound the work proportional to
    // the constraint count so normal functions always converge first. On
    // exceed the sets are not a fixpoint - some are missing members they would
    // have gained - so the relation is saturated rather than returned partial:
    // a partial may-relation answers "no alias" for exactly the pointers it had
    // not finished.
    let safety_bound = context
        .budget()
        .limit(Budget::PointsToStepsPerConstraint)
        .saturating_mul(constraints.len().saturating_add(1));
    let mut unfinished = None;
    let mut steps = 0usize;
    let mut pops = 0usize;
    // Each move of a byte by an amount nothing bounds that waits for the
    // escapes the rest of the relation finds ([`Cells::moved`]): the pointer
    // moved into, and the cell moved.
    let mut undecided: BTreeSet<(Loc, Loc, i64)> = BTreeSet::new();
    // The cell each walk the solve bounded walks ([`Cells::bound_walk`]),
    // by its move.
    let mut bounds: BTreeMap<(Loc, Loc), Vec<Loc>> = BTreeMap::new();
    'solve: loop {
        while let Some(loc) = work.pop() {
            // A pop is work of its own, whatever it propagates.
            steps = steps.saturating_add(1);
            // The probe is asked by pops: the steps grow by uneven amounts, and
            // would step over the multiples it is asked at.
            pops = pops.saturating_add(1);
            if probe.interrupted_at(pops) {
                unfinished = Some(Unfinished::Interrupted);
                break 'solve;
            }
            // The budget counts *work*, not pops. A single pop propagates along
            // every outgoing copy edge and, for each load or store through `loc`,
            // does `pointees x destinations` work - so bounding pops left the cubic
            // term unbounded, and the guard could not fire before the analysis had
            // already done the work it was meant to prevent.
            if steps > safety_bound {
                warn!(
                    "points-to analysis exceeded its step budget ({} constraints, bound {safety_bound}); every location may point anywhere",
                    constraints.len()
                );
                unfinished = Some(Unfinished::Exhausted(Exhaustion {
                    budget: Budget::PointsToStepsPerConstraint,
                    limit: safety_bound,
                    demand: steps,
                }));
                break 'solve;
            }
            // What `loc` gained since it was last popped: everything it held
            // before has gone along every edge and through every constraint on it
            // already, so only these are new to any of them.
            // A location made one with another holds its members under the
            // one it was made one with ([`SolverGraph::unite`]), whoever
            // queued it.
            let loc = graph.unions.find(loc);
            let fresh = graph.fresh.remove(&loc).unwrap_or_default();
            if fresh.is_empty() {
                continue;
            }
            // Propagate the new members along every copy edge out of `loc`.
            // `copy_edges` and `sets` are disjoint fields, so the edge list is
            // iterated in place rather than cloned.
            if let Some(dsts) = graph.copy_edges.get(&loc) {
                steps = steps.saturating_add(fresh.len().saturating_mul(dsts.len()));
                for &dst in dsts {
                    if dst != loc {
                        SolverGraph::propagate_into(
                            &mut graph.sets,
                            &mut graph.fresh,
                            &graph.unions,
                            &fresh,
                            dst,
                            &mut work,
                        );
                    }
                }
            }
            // For each load `dst = *loc`, every pointee `o ∈ pts(loc)` contributes a
            // dynamic copy edge `o → dst` (`pts(o) ⊆ pts(dst)`); the earlier
            // pointees' edges are in place. The load / store index is read in
            // place, because `deref` is never written after setup.
            if let Some(dsts) = deref.loads.get(&loc) {
                steps = steps.saturating_add(fresh.len().saturating_mul(dsts.len()));
                for &pointee in &fresh {
                    for &dst in dsts {
                        if pointee == UNKNOWN_LOC {
                            graph.read_anywhere(dst, &mut work);
                        } else {
                            graph.add_copy_edge(pointee, dst, &mut work);
                        }
                    }
                }
            }
            if loc == graph.unions.find(UNKNOWN_LOC) {
                graph.pass_anywhere(&fresh, &mut work);
            }
            // Each block copy through `loc`, between every pair of cells its two
            // pointers may point at that one of `loc`'s new pointees is in: the
            // pairs of earlier pointees were copied when the later of the two
            // arrived.
            if let Some(copies) = deref.copies.get(&loc) {
                for &(dst, src) in copies {
                    let mut pairs: BTreeSet<(Loc, Loc)> = BTreeSet::new();
                    if dst == loc {
                        let sources = graph.set(src).cloned().unwrap_or_default();
                        pairs.extend(fresh.iter().flat_map(|&target| {
                            sources.iter().map(move |&source| (target, source))
                        }));
                    }
                    if src == loc {
                        let targets = graph.set(dst).cloned().unwrap_or_default();
                        pairs.extend(
                            targets.iter().flat_map(|&target| {
                                fresh.iter().map(move |&source| (target, source))
                            }),
                        );
                    }
                    steps = steps.saturating_add(pairs.len());
                    for (target, source) in pairs {
                        cells.copy(target, source, &mut graph, &mut work);
                    }
                }
            }
            cells.drain(&mut graph, &mut work);
            // What an escaping pointer points at escapes.
            if deref.escapes.contains(&loc) {
                steps = steps.saturating_add(fresh.len());
                for &pointee in &fresh {
                    cells.escape(pointee, &mut graph, &mut work);
                }
            }
            // What each call reaches through `loc`, of every cell it may point at.
            if let Some(touches) = deref.touches.get(&loc) {
                steps = steps.saturating_add(fresh.len().saturating_mul(touches.len()));
                for &pointee in &fresh {
                    for &(reached, reach) in touches {
                        cells.touch(pointee, reached, reach, &mut graph, &mut work);
                    }
                }
            }
            // Each access through `loc` at its width, on every cell it may reach.
            if let Some(widths) = deref.widths.get(&loc) {
                steps = steps.saturating_add(fresh.len().saturating_mul(widths.len()));
                for &pointee in &fresh {
                    for &bytes in widths {
                        cells.access(pointee, bytes, &mut graph, &mut work);
                    }
                }
            }
            // For each move `dst = loc + by`, every pointee moved that far is one
            // of `dst`'s.
            let mut walked: Vec<((Loc, Loc), Vec<Loc>)> = Vec::new();
            if let Some(moves) = deref.offsets.get(&loc) {
                steps = steps.saturating_add(fresh.len().saturating_mul(moves.len()));
                for &pointee in &fresh {
                    for &(dst, by) in moves {
                        let walks = deref.walks.contains(&(loc, dst));
                        let moved = match bounds
                            .get(&(loc, dst))
                            .and_then(|bounds| cells.walked(bounds, pointee))
                        {
                            Some(bounded) => Some(bounded),
                            None => cells
                                .moved(pointee, (by, walks), &mut graph, &mut work)
                                .map(SmallVec::into_vec),
                        };
                        match moved {
                            Some(moved) => {
                                for moved in moved {
                                    if graph.add_pointee(dst, moved) {
                                        work.push(dst);
                                        // A pointer displaced once from a walking
                                        // one names no more bytes than it does,
                                        // which is bounded itself; a walk through
                                        // memory is no cycle of moves, and is
                                        // bounded by the bytes it names.
                                        // One bounded walks from then on: moving
                                        // what it named further would name a byte
                                        // more each round of the solve.
                                        if (walks || !deref.walkers.contains(&loc))
                                            && let Some(bound) = cells.bound_walk(
                                                dst,
                                                (Some(loc), moved),
                                                &mut graph,
                                                &mut work,
                                            )
                                        {
                                            walked.push(((loc, dst), bound));
                                        }
                                    }
                                }
                            }
                            None => {
                                let at = match by {
                                    Shift::Indexed(at) => at,
                                    Shift::Bytes(_)
                                    | Shift::Unknown
                                    | Shift::Allocating
                                    | Shift::Aligned(_)
                                    | Shift::Spanning { .. } => 0,
                                };
                                undecided.insert((dst, pointee, at));
                            }
                        }
                    }
                }
            }
            for (walk, bound) in walked {
                deref.walks.insert(walk);
                bounds.insert(walk, bound);
            }
            // For each store `*loc = src`, every pointee `o ∈ pts(loc)` contributes a
            // dynamic copy edge `src → o` (`pts(src) ⊆ pts(o)`).
            if let Some(srcs) = deref.stores.get(&loc) {
                steps = steps.saturating_add(fresh.len().saturating_mul(srcs.len()));
                for &pointee in &fresh {
                    for &src in srcs {
                        graph.add_copy_edge(src, cells.written(pointee), &mut work);
                    }
                }
            }
        }
        // The relation holds still. Every move waiting on it is decided
        // against the same escapes, each where its byte lies now, and the
        // solve goes on from what they add, until none waits: a pointer whose
        // pointees wait on a decision points somewhere already.
        if !undecided.is_empty() {
            let decided: Vec<(Loc, Loc)> = mem::take(&mut undecided)
                .into_iter()
                .flat_map(|(dst, pointee, at)| {
                    cells
                        .undecided_move(pointee, at, &mut graph, &mut work)
                        .into_iter()
                        .map(move |moved| (dst, moved))
                })
                .collect();
            steps = steps.saturating_add(decided.len());
            for (dst, moved) in decided {
                if graph.add_pointee(dst, moved) {
                    work.push(dst);
                    cells.bound_walk(dst, (None, moved), &mut graph, &mut work);
                }
            }
            cells.drain(&mut graph, &mut work);
            continue;
        }
        // With none waiting, a number used as an address - a pointer loaded,
        // stored or copied through that points nowhere - may be any address:
        // what may be anywhere, which a store through it hands its value to
        // and a load through it reads. Its footprint is memory the function
        // lets go of either way ([`PointsTo::footprint`]); a frame address
        // stored through it escapes as one stored through an unknown pointer
        // does.
        let numbers: BTreeSet<Loc> = deref
            .loads
            .keys()
            .chain(deref.stores.keys())
            .chain(deref.copies.keys())
            .filter(|ptr| graph.set(**ptr).is_none_or(FxHashSet::is_empty))
            .copied()
            .collect();
        if numbers.is_empty() {
            break;
        }
        steps = steps.saturating_add(numbers.len());
        for ptr in numbers {
            if graph.add_pointee(ptr, UNKNOWN_LOC) {
                work.push(ptr);
            }
        }
    }

    if unfinished.is_some() {
        return PointsTo {
            unfinished,
            coarsened: cells.coarsened,
            ..PointsTo::empty()
        };
    }

    let mut sets = graph.into_sets();
    cells.one_cell_each(&mut sets);
    let mut cells_by_object: BTreeMap<Object, Vec<Loc>> = BTreeMap::new();
    for (index, &(object, _)) in cells.names.iter().enumerate() {
        if let Some(cell_loc) = u32::try_from(index)
            .ok()
            .and_then(|index| CELL_LOC_BASE.checked_add(index))
        {
            cells_by_object.entry(object).or_default().push(cell_loc);
        }
    }
    PointsTo {
        unfinished,
        coarsened: cells.coarsened,
        sets: PointeeTable::from(sets),
        cells: cells.names,
        cells_by_object,
        escaped: cells.escaped,
        frame_escaped: cells.frame_escaped,
        frame_objects: cells
            .declared
            .remove(&Object::Frame)
            .unwrap_or(DeclaredObjects::of(cells.space)),
        space: cells.space,
        spans: cells
            .spans
            .into_iter()
            .filter(|((object, ..), _)| !cells.collapsed.contains(object))
            .map(|((_, first, end), loc)| (loc, (first, end)))
            .collect(),
        frameless: None,
    }
}

/// The constraints of a call that lists every access it makes
/// ([`CallEffects::accesses`]), pushed onto `constraints`: an argument it does
/// not keep ([`Capture::keeps`]) reaches it only through the accesses it
/// states of it ([`CallLocation::Pointee`]), as far as each reaches at this
/// call ([`PointeeExtent::at_call`]), and only while it runs
/// ([`Constraint::Touch`]); every other operand escapes, as one passed to a
/// call that says nothing does, and an argument it keeps reaches what it
/// states of it besides, which says how far the object it points into runs
/// (`memcpy` writes the bytes it copies). Its result points into the
/// argument it states its result points into ([`CallEffects::result_into`]),
/// at one of the bytes it reaches through it or just past them: `fgets`
/// returns its buffer, `stpcpy` the end of what it copied. What else it
/// defines may point anywhere.
///
/// [`CallEffects::result_into`]: crate::ir::ops::CallEffects::result_into
///
/// [`CallEffects::accesses`]: crate::ir::ops::CallEffects::accesses
/// [`Capture::keeps`]: crate::ir::ops::Capture::keeps
fn stated_call<T: Target>(
    constraints: &mut Vec<Constraint>,
    ir: &SsaFunction<T>,
    op: &SsaOp<T>,
    call: &CallData<T>,
    machine: Machine,
) {
    let Some(effects) = call.effects.as_ref() else {
        return;
    };
    let confined: Vec<(u32, SsaVarId)> = (0u32..)
        .zip(call.args.iter().copied())
        .filter(|(position, _)| !effects.captures.keeps(*position))
        .collect();
    // An argument the call keeps escapes all the same, but the accesses it
    // states through it still say how far the object it points into runs.
    let kept: Vec<(u32, SsaVarId)> = (0u32..)
        .zip(call.args.iter().copied())
        .filter(|(position, _)| effects.captures.keeps(*position))
        .collect();
    // An operand escapes where it is handed more often than it is
    // confined: what the call hands its callee and what it stages, not the
    // stack position it is made at ([`CallData::handed`]).
    let mut uses: BTreeMap<SsaVarId, usize> = BTreeMap::new();
    for used in call
        .handed()
        .chain(call.staged.iter().map(|staged| staged.value))
    {
        let count = uses.entry(used).or_default();
        *count = count.saturating_add(1);
    }
    for (_, arg) in &confined {
        if let Some(count) = uses.get_mut(arg) {
            *count = count.saturating_sub(1);
        }
    }
    for (value, _) in uses.iter().filter(|(_, count)| **count > 0) {
        constraints.push(Constraint::Escape {
            ptr: value.as_u32(),
        });
    }
    // An argument that escapes reaches its callee as one passed to a call
    // that says nothing does, as far as its declaration bounds it.
    declared_reaches(constraints, ir, call, machine, |position| {
        !confined.iter().any(|(confined, _)| *confined == position)
    });
    let stated = stated_reaches(ir, call, machine);
    for (position, _) in confined.into_iter().chain(kept) {
        for &(_, arg, bytes, reach) in stated.iter().filter(|(named, ..)| *named == position) {
            constraints.push(Constraint::Touch {
                ptr: arg.as_u32(),
                reached: Reached::From { at: 0, bytes },
                reach,
            });
        }
    }
    // Its result is an address in the bytes it reaches through the argument
    // it returns into, or one past them (`memccpy` returns the byte after the
    // one it stopped at), and anywhere in that object where no number of
    // bytes bounds what it reaches.
    let into = effects
        .result_into
        .and_then(|position| {
            let arg = *call.args.get(usize::try_from(position).ok()?)?;
            let most = stated
                .iter()
                .filter(|(named, ..)| *named == position)
                .try_fold(None, |most: Option<u64>, &(_, _, bytes, _)| {
                    bytes.map(|bytes| Some(most.map_or(bytes.get(), |most| most.max(bytes.get()))))
                })
                .flatten();
            let by = most
                .and_then(|bytes| i64::try_from(bytes).ok())
                .map_or(Shift::Unknown, |last| Shift::Spanning { first: 0, last });
            Some((arg, by))
        })
        .zip(call.dest);
    for dest in op.defs() {
        match into {
            Some(((arg, by), result)) if result == dest => constraints.push(Constraint::Offset {
                dst: dest.as_u32(),
                src: arg.as_u32(),
                by,
            }),
            _ => constraints.push(Constraint::AddressOf {
                ptr: dest.as_u32(),
                target: UNKNOWN_LOC,
            }),
        }
    }
}

/// Each access `call` states it makes through one of its arguments
/// ([`CallLocation::Pointee`]), as far as it reaches at this call
/// ([`PointeeExtent::at_call`]): the argument's position, the argument, the
/// bytes from where it points, `None` where they are no fixed number, and
/// what the call does there. An access of no bytes reaches none, and is not
/// listed.
fn stated_reaches<T: Target>(
    ir: &SsaFunction<T>,
    call: &CallData<T>,
    machine: Machine,
) -> Vec<(u32, SsaVarId, Option<NonZeroU64>, Reach)> {
    let accesses = call
        .effects
        .as_ref()
        .and_then(|effects| effects.accesses())
        .unwrap_or_default();
    let mut stated = Vec::new();
    for access in accesses {
        let CallLocation::Pointee {
            arg: position,
            extent,
        } = access.location
        else {
            continue;
        };
        let Some(&arg) = usize::try_from(position)
            .ok()
            .and_then(|index| call.args.get(index))
        else {
            continue;
        };
        let bytes = match extent.at_call(&call.args, |count| KnownBits::settled(ir, count, machine))
        {
            PointeeExtent::Bytes(bytes) | PointeeExtent::Object { bytes } => {
                match NonZeroU64::new(bytes) {
                    Some(bytes) => Some(bytes),
                    None => continue,
                }
            }
            PointeeExtent::InArgument { .. }
            | PointeeExtent::ThroughArgument { .. }
            | PointeeExtent::Unbounded => None,
        };
        let reach = Reach {
            writes: access.access.writes(),
            reads: access.access.reads(),
            keeps: false,
        };
        stated.push((position, arg, bytes, reach));
    }
    stated
}

/// The constraints of the bytes `call` states it reaches through its
/// arguments where nothing lists the accesses it makes there
/// ([`CallEffects::reaches`]), for each argument at a position `escaping`
/// admits, pushed onto `constraints`: the declaration bounds what the callee
/// reaches through the argument, as `stat`'s does a `struct stat`, so the
/// object the argument points into runs at least that far
/// ([`Constraint::Touch`]). The argument escapes all the same, as one passed
/// to a call that says nothing does.
///
/// [`CallEffects::reaches`]: crate::ir::ops::CallEffects::reaches
fn declared_reaches<T: Target>(
    constraints: &mut Vec<Constraint>,
    ir: &SsaFunction<T>,
    call: &CallData<T>,
    machine: Machine,
    escaping: impl Fn(u32) -> bool,
) {
    let Some(effects) = call.effects.as_ref() else {
        return;
    };
    for reach in effects.reaches.iter().filter(|reach| escaping(reach.arg)) {
        let Some(arg) = usize::try_from(reach.arg)
            .ok()
            .and_then(|position| call.args.get(position))
        else {
            continue;
        };
        let bytes = match reach
            .extent
            .at_call(&call.args, |count| KnownBits::settled(ir, count, machine))
        {
            PointeeExtent::Bytes(bytes) | PointeeExtent::Object { bytes } => NonZeroU64::new(bytes),
            PointeeExtent::InArgument { .. }
            | PointeeExtent::ThroughArgument { .. }
            | PointeeExtent::Unbounded => None,
        };
        let Some(bytes) = bytes else {
            continue;
        };
        constraints.push(Constraint::Touch {
            ptr: arg.as_u32(),
            reached: Reached::From {
                at: 0,
                bytes: Some(bytes),
            },
            reach: Reach {
                writes: true,
                reads: true,
                keeps: false,
            },
        });
    }
}

/// The constraints of the bytes of the caller's frame `call` states it
/// reaches ([`CallLocation::Frame`]), measured from the entry stack pointer
/// `stack`: what it writes there holds anything once it returns, and what
/// it reads escapes to it. Bytes measured from the stack pointer the call is
/// made with are at their offset from that value
/// ([`CallData::stack_input`]).
fn frame_reaches<T: Target>(
    constraints: &mut Vec<Constraint>,
    call: &CallData<T>,
    stack: SsaVarId,
) {
    let Some(CallMemory::Only(accesses)) = call.effects.as_ref().map(|effects| &effects.memory)
    else {
        return;
    };
    for access in accesses {
        let CallLocation::Frame {
            origin,
            offset,
            bytes,
        } = access.location
        else {
            continue;
        };
        let Some(bytes) = NonZeroU64::new(bytes) else {
            continue;
        };
        // Bytes measured from the stack pointer the call is made with are at
        // their offset from that value; a call that passes none reaches the
        // whole frame.
        let (ptr, reached) = match (origin, call.stack_input()) {
            (FrameOrigin::Entry, _) => (stack, Reached::Named { at: offset, bytes }),
            (FrameOrigin::Call, Some(at_call)) => (at_call, Reached::Named { at: offset, bytes }),
            (FrameOrigin::Call, None) => (stack, Reached::Object),
        };
        constraints.push(Constraint::Touch {
            ptr: ptr.as_u32(),
            reached,
            reach: Reach {
                writes: access.access.writes(),
                reads: access.access.reads(),
                keeps: false,
            },
        });
    }
}

/// The constraints of a call to a function `model` describes, pushed onto
/// `constraints`; `false`, pushing nothing, where the model does not say what
/// the call does with what it is handed.
///
/// A fill, a string copy, a length, a release or a read writes no pointer and
/// keeps none of its arguments; a block copy copies the bytes it is handed,
/// pointers included ([`Constraint::CopyCells`]); an allocation returns an
/// object of its own, named by the call ([`Object::Allocation`]), a
/// reallocation with the old object's bytes copied in; a function that
/// returns one of its arguments returns that pointer.
///
/// A pointer the model returns without saying which - `stpcpy`'s end of the
/// copy, `memccpy`'s byte past the stop, `strchr`'s match, the address of the
/// library's own state that `__ctype_b_loc` returns, a read whose result the
/// model does not state - may point anywhere into what any argument points
/// into, or at memory the function lets go of ([`UNKNOWN_LOC`]), never at a
/// byte of its frame no address of which left. Only a result the model
/// states is a number (a length, a status) points at nothing.
fn modelled_call<T: Target>(
    constraints: &mut Vec<Constraint>,
    call: &CallData<T>,
    site: Option<InstrId>,
    model: &LibraryModel,
) -> bool {
    let argument = |index: usize| call.args.get(index).map(|arg| arg.as_u32());
    let result = call.dest.map(|dest| dest.as_u32());
    match model {
        LibraryModel::Fill
        | LibraryModel::CopyString { .. }
        | LibraryModel::AppendString { .. }
        | LibraryModel::Length { .. }
        | LibraryModel::Free(_)
        | LibraryModel::NoWrites
        | LibraryModel::ReadsArguments
        | LibraryModel::Computes(_)
        | LibraryModel::ReadsState
        | LibraryModel::Identity { .. }
        | LibraryModel::DestroyHeap { .. } => {}
        // The block goes to the cell the out argument points at, which no
        // constraint here names without a value holding the block's
        // address; its result is a status. As an unmodeled call, its
        // arguments' pointees may hold anything.
        LibraryModel::Allocate(Allocation {
            delivery: Delivery::Out { .. },
            ..
        }) => return false,
        // It may store pointers in what its arguments reach and in data the
        // program let escape, which no constraint here names: as an
        // unmodeled call, its arguments' pointees may hold anything.
        LibraryModel::WritesData(_) => return false,
        // A block copy, or one ended by a byte (`memccpy`), carries the
        // pointers the bytes it copies hold.
        LibraryModel::Copy | LibraryModel::CopyUntil { .. } => {
            if let (Some(dst), Some(src)) = (argument(0), argument(1)) {
                constraints.push(Constraint::CopyCells { dst, src });
            }
        }
        LibraryModel::Allocate(_)
        | LibraryModel::Duplicate(_)
        | LibraryModel::Reallocate(_)
        | LibraryModel::CreateHeap { .. } => {
            let (Some(result), Some(site)) = (result, site) else {
                return false;
            };
            constraints.push(Constraint::Points {
                ptr: result,
                object: Object::Allocation(site),
                offset: 0,
            });
            if let (LibraryModel::Reallocate(_), Some(old)) = (model, argument(0)) {
                constraints.push(Constraint::CopyCells {
                    dst: result,
                    src: old,
                });
            }
        }
        LibraryModel::NoReturn | LibraryModel::ProtectCode { .. } => return false,
        // A thrown object goes to the runtime, which hands it to whichever
        // handler takes it: the object a handler's `__cxa_begin_catch` returns
        // is no value of its call, so these are read as unmodeled calls.
        LibraryModel::Throw { .. }
        | LibraryModel::Rethrow
        | LibraryModel::Resume
        | LibraryModel::BeginCatch
        | LibraryModel::EndCatch { .. } => return false,
    }
    let allocates = matches!(
        model,
        LibraryModel::Allocate(_)
            | LibraryModel::Duplicate(_)
            | LibraryModel::Reallocate(_)
            | LibraryModel::CreateHeap { .. }
    );
    if let Some(result) = result.filter(|_| !allocates) {
        match model.returned_argument().and_then(argument) {
            Some(returned) => constraints.push(Constraint::Copy {
                dst: result,
                src: returned,
            }),
            None if model
                .returns()
                .is_none_or(|kind| kind == ModelValue::Pointer) =>
            {
                for arg in &call.args {
                    constraints.push(Constraint::Offset {
                        dst: result,
                        src: arg.as_u32(),
                        by: Shift::Unknown,
                    });
                }
                constraints.push(Constraint::AddressOf {
                    ptr: result,
                    target: UNKNOWN_LOC,
                });
            }
            None => {}
        }
    }
    true
}

/// Lower bound of the cell locations ([`Constraint::Points`]), which the
/// solver mints as it names objects' bytes: above every dense SSA value id,
/// below the synthetic band.
pub const CELL_LOC_BASE: Loc = 0x8000_0000;

/// Lower bound of the synthetic object-location range. SSA value ids are dense
/// from zero, so any location at or above this is a synthetic stack/argument
/// cell rather than a pointer-valued SSA id.
const SYNTHETIC_LOC_BASE: Loc = 0xF000_0000;
/// Abstract-location base for a function's local variables (`&localN`). Chosen
/// well above any dense SSA value id so synthetic object locations never
/// collide with pointer-value locations.
const LOCAL_LOC_BASE: Loc = SYNTHETIC_LOC_BASE;
/// Abstract-location base for a function's argument cells (`&argN`).
const ARG_LOC_BASE: Loc = 0xF800_0000;
/// Abstract-location base for field-sensitive cells (`&object.field`). Sits
/// above the local / argument cell bases so a synthesized field cell never
/// collides with a stack slot, an argument cell, or a dense SSA value id.
const FIELD_LOC_BASE: Loc = 0xFC00_0000;
/// Abstract location standing for "could be anything".
///
/// Seeded for every definition the extractor does not model, so that a value's
/// points-to set being *absent* can never be read as *empty*. Without it, a
/// consumer implementing the documented "could these alias?" query as a set
/// intersection gets `NoAlias` for any pointer this module happens not to
/// understand - an under-approximation, and an unsound alias proof.
///
/// Sits at the top of the synthetic band so it never collides with a stack slot,
/// an argument cell, a field cell, or a dense SSA value id.
pub const UNKNOWN_LOC: Loc = 0xFFFF_FFFF;

/// The least address any object lies at: no process maps the first 64 KiB
/// (Linux's default `mmap_min_addr`, the region Windows reserves), so a value
/// below it is a number, never an address. A value of at most 16 bits, and one
/// masked below it, points at nothing.
pub const ADDRESS_FLOOR: u64 = 0x1_0000;

/// Returns `true` when `loc` is a synthetic object cell (a stack slot, an
/// argument cell, or a field cell) rather than a pointer-valued SSA id.
#[must_use]
pub fn is_synthetic_object(loc: Loc) -> bool {
    loc >= SYNTHETIC_LOC_BASE
}

/// Allocates stable synthetic locations for field-sensitive cells.
///
/// Each distinct `(object SSA id, member index)` pair is handed one abstract
/// location in the [`FIELD_LOC_BASE`]`..=`[`Loc::MAX`] band, allocated densely
/// on first sight and memoized so every `&object.field` of the same field of
/// the same object coincides while distinct fields stay disjoint. Allocation
/// stops (returning `None`) once the band is exhausted, so a pathological
/// function falls back to the field-insensitive alias rather than wrapping into
/// the local / argument ranges.
#[derive(Default)]
struct FieldCells {
    cells: BTreeMap<(u32, u32), Loc>,
    next: u32,
}

impl FieldCells {
    /// Returns the stable field cell for `(object, member_index)`, minting one
    /// on first sight. Returns `None` once the dense field range is exhausted,
    /// so the caller falls back to the field-insensitive whole-object alias.
    fn cell(&mut self, object: u32, member_index: u32) -> Option<Loc> {
        if let Some(loc) = self.cells.get(&(object, member_index)) {
            return Some(*loc);
        }
        let loc = FIELD_LOC_BASE.checked_add(self.next)?;
        self.next = self.next.saturating_add(1);
        self.cells.insert((object, member_index), loc);
        Some(loc)
    }
}

/// The pointers the extraction forms beside the function's own values: a
/// block's address moved to where its elements lie ([`Shift::Spanning`]),
/// each a location above every value of the function and below the cells
/// ([`CELL_LOC_BASE`]).
struct BlockPointers {
    /// The next location to hand out.
    next: Loc,
}

impl BlockPointers {
    /// None handed out yet in `ir`: the first location past its values.
    fn above<T: Target>(ir: &SsaFunction<T>) -> Self {
        Self {
            next: Loc::try_from(ir.variable_count()).unwrap_or(CELL_LOC_BASE),
        }
    }

    /// The pointer an access a block makes through `ptr` goes through, and
    /// the bytes it moves there, by what the block reaches
    /// ([`BlockReach`]): `ptr` itself for one element at it, a pointer to
    /// any of the elements' first bytes for several, each moved at its
    /// width ([`Shift::Spanning`]), and to anywhere in its object for a
    /// block that may reach anywhere. A block of no stated end reaches from
    /// its first byte up to the object's end. Past the locations it may
    /// hand out, `ptr` is moved anywhere in its object itself, which only
    /// adds to where it may point.
    ///
    /// # Arguments
    ///
    /// * `ptr` - The address the block names.
    /// * `reach` - What the block reaches through it; not empty.
    /// * `constraints` - Where the move is pushed.
    fn through(
        &mut self,
        ptr: Loc,
        reach: BlockReach,
        constraints: &mut Vec<Constraint>,
    ) -> (Loc, Option<u32>) {
        let width = |bytes: u64| u32::try_from(bytes).ok();
        let (by, bytes) = match (reach.extent(), reach.elements()) {
            (Some(_), Some((first, element, count))) => {
                let last = count
                    .checked_sub(1)
                    .and_then(|rest| rest.checked_mul(element))
                    .and_then(|rest| i64::try_from(rest).ok())
                    .and_then(|rest| first.checked_add(rest));
                match (last, width(element)) {
                    (Some(last), Some(element)) if last == first => {
                        (Shift::Bytes(first), Some(element))
                    }
                    (Some(last), Some(element)) => (Shift::Spanning { first, last }, Some(element)),
                    _ => (Shift::Unknown, None),
                }
            }
            (Some((first, None)), None) => (Shift::Bytes(first), None),
            (Some((first, Some(bytes))), None) => match width(bytes) {
                Some(bytes) => (Shift::Bytes(first), Some(bytes)),
                None => (Shift::Unknown, None),
            },
            (None, _) => (Shift::Unknown, None),
        };
        if by == Shift::Bytes(0) {
            return (ptr, bytes);
        }
        if self.next >= CELL_LOC_BASE {
            constraints.push(Constraint::Offset {
                dst: ptr,
                src: ptr,
                by: Shift::Unknown,
            });
            return (ptr, None);
        }
        let moved = self.next;
        self.next = self.next.saturating_add(1);
        constraints.push(Constraint::Offset {
            dst: moved,
            src: ptr,
            by,
        });
        (moved, bytes)
    }
}

/// Extracts inclusion constraints from a function's SSA and solves them.
///
/// SSA value ids are pointer locations. The entry stack pointer is the frame's
/// first byte, a symbol's address the image's byte at it, and a sum with a
/// constant the same object that many bytes on ([`Object`]); every access of
/// every operation loads or stores its cell at its width. A managed front
/// end's locals and arguments get stable synthetic locations so two
/// addresses of the same slot coincide. The analysis
/// is **field-sensitive**: `&object.field` resolves to a distinct abstract cell
/// per `(object, field)`, so two different fields of the same object do not
/// alias. A field whose host reports no member index via
/// [`TargetManaged::field_member_index`](crate::target::TargetManaged::field_member_index) (or once the field-cell range is exhausted)
/// falls back to the sound field-insensitive whole-object alias.
///
/// Phi nodes are walked alongside instructions because they live in a separate
/// vector; missing them would give every merge-defined pointer - loop-carried
/// pointers and if/else results - an empty (and unsound) points-to set. Any op
/// the extractor does not model has its defs seeded with [`UNKNOWN_LOC`].
///
/// # Arguments
///
/// * `ir` - The SSA function to extract constraints from.
/// * `context` - The host's context: its budget bounds the solve and its
///   interrupt stops it ([`solve`]), and its call models
///   ([`AnalysisContext::call_model`]) say what the functions the code calls do:
///   a call no model describes may do anything with what it is handed.
///
/// # Returns
///
/// The solved [`PointsTo`] relation for the function's SSA value ids and
/// synthetic object cells; see [`solve`] for what a solve stopped short does
/// to it.
/// Constraints the function was solved to before are not solved again
/// ([`SolvedPointsTo`]).
#[must_use]
pub fn analyze_function<T: Target>(
    ir: &SsaFunction<T>,
    context: &AnalysisContext<'_>,
) -> Arc<PointsTo> {
    let mut constraints: Vec<Constraint> = Vec::new();
    let mut field_cells = FieldCells::default();
    let mut block_pointers = BlockPointers::above(ir);
    // The stack pointer the function is entered with is its frame's first
    // byte.
    if let Some(stack) = ir.entry_stack_pointer() {
        constraints.push(Constraint::Points {
            ptr: stack.as_u32(),
            object: Object::Frame,
            offset: 0,
        });
        // The records and arrays of the frame the host knows, measured from
        // that byte.
        constraints.extend(ir.facts().frame_objects().iter().map(|object| {
            Constraint::FrameObject {
                first: object.first,
                bytes: object.bytes,
                ends: object.ends,
            }
        }));
        // The words it saves registers in.
        constraints.extend(
            ir.facts()
                .frame_saves()
                .iter()
                .map(|save| Constraint::FrameSave {
                    first: save.first,
                    bytes: save.bytes,
                }),
        );
        // The words its calls read as their stack arguments: what each store
        // staging one writes ([`InstructionRole::Argument`]).
        let walk = AddressWalk::new(ir, context.machine().ptr_size);
        for (_, _, instruction) in ir.iter_instructions() {
            if instruction.role() != Some(InstructionRole::Argument) {
                continue;
            }
            instruction.op().for_each_addressed_access(|access| {
                if let (true, Some(first), Some(bits)) = (
                    access.writes,
                    walk.normalize(access.addr).frame_offset_bytes(stack),
                    access.width_bits,
                ) {
                    constraints.push(Constraint::CallArguments {
                        first,
                        bytes: u64::from(bits.div_ceil(8)),
                    });
                }
            });
        }
        // The stack arguments the callers pass, the function's own.
        constraints.extend(
            ir.facts()
                .stack_arguments()
                .filter(|area| area.bytes > 0)
                .map(|area| Constraint::StackArguments {
                    first: area.first,
                    bytes: area.bytes,
                }),
        );
        // How deep the frame's own bytes run: as deep as the stack pointer
        // goes, and the red zone below it.
        constraints.extend(
            ir.facts()
                .stack_depth()
                .and_then(|depth| {
                    depth.checked_add(u64::from(context.machine().red_zone.unwrap_or(0)))
                })
                .and_then(|below| i64::try_from(below).ok())
                .and_then(i64::checked_neg)
                .map(|first| Constraint::FrameFloor { first }),
        );
    }
    // A value the function is entered with, other than its stack pointer,
    // was formed before the frame existed: it points at what the caller may
    // hold, memory the function knows only as escaped, and at no byte of the
    // frame or of an allocation the function makes. Its address taken or
    // not, a pointer the caller handed in reads the caller's memory.
    for variable in ir.variables() {
        if ir.is_entry_defined(variable) && ir.entry_stack_pointer() != Some(variable.id()) {
            constraints.push(Constraint::AddressOf {
                ptr: variable.id().as_u32(),
                target: UNKNOWN_LOC,
            });
        }
    }
    // A call that returns twice resumes code no edge leads to, which reads
    // the frame as a later call leaves it: every byte of the frame escapes.
    if let Some(stack) = ir.entry_stack_pointer()
        && ir.calls_returning_twice()
    {
        constraints.push(Constraint::Touch {
            ptr: stack.as_u32(),
            reached: Reached::Object,
            reach: Reach {
                writes: true,
                reads: true,
                keeps: true,
            },
        });
    }
    for (block_index, block) in ir.blocks().iter().enumerate() {
        // A phi is a merge: its result may hold any of its operands' values.
        // Phis live in a separate vector from instructions, so iterating only
        // `instructions()` silently gave every merge-defined pointer - which is
        // every loop-carried pointer, and every pointer out of an if/else - an
        // empty points-to set.
        for phi in block.phi_nodes() {
            for operand in phi.operands() {
                constraints.push(Constraint::Copy {
                    dst: phi.result().as_u32(),
                    src: operand.value().as_u32(),
                });
            }
        }
        for (instruction_index, instruction) in block.instructions().iter().enumerate() {
            let op = instruction.op();
            // The bytes of the frame a call states it reaches, whatever else
            // is known of it.
            if let SsaOp::Call(call) = op
                && let Some(stack) = ir.entry_stack_pointer()
            {
                frame_reaches(&mut constraints, call, stack);
            }
            // A call whose function the host models does what the model says,
            // and nothing else with what it is handed.
            if let SsaOp::Call(call) = op
                && let Some(model) = context.call_model(ir, block_index, instruction_index)
                && modelled_call(&mut constraints, call, instruction.id(), &model)
            {
                // The bytes the call states it reaches through an argument
                // say how far the object the argument points into runs, as
                // they do of a call no model describes; the model says what
                // it does there ([`Cells::declare_stated`]).
                for (_, arg, bytes, _) in stated_reaches(ir, call, context.machine()) {
                    if let Some(bytes) = bytes {
                        constraints.push(Constraint::Touch {
                            ptr: arg.as_u32(),
                            reached: Reached::From {
                                at: 0,
                                bytes: Some(bytes),
                            },
                            reach: Reach {
                                writes: false,
                                reads: false,
                                keeps: false,
                            },
                        });
                    }
                }
                // The model says what its result is, and nothing of what the
                // call returns beside it.
                for result in &call.results {
                    constraints.push(Constraint::AddressOf {
                        ptr: result.value.as_u32(),
                        target: UNKNOWN_LOC,
                    });
                }
                continue;
            }
            // Every access the operation makes, at its width: a write stores
            // its value, or an unknown one where it states none or also
            // reads (an exchange, a block copy), and a read loads into its
            // value, or into the results it reads into where it names none
            // ([`SsaOp::read_into`]). A block's accesses reach the bytes its
            // size, its element and its direction place
            // ([`BlockPointers::through`]); one of no bytes moves none.
            let mut loaded: Vec<SsaVarId> = Vec::new();
            let mut accessed = false;
            let block = BlockReach::of(ir, op, context.machine());
            op.for_each_addressed_access(|access| {
                accessed = true;
                let (ptr, bytes) = match block.filter(|block| !block.is_empty()) {
                    Some(block) => {
                        block_pointers.through(access.addr.as_u32(), block, &mut constraints)
                    }
                    None => (
                        access.addr.as_u32(),
                        access
                            .width_bits
                            .filter(|bits| bits.is_multiple_of(8))
                            .map(|bits| bits / 8),
                    ),
                };
                if !block.is_some_and(|block| block.is_empty()) {
                    constraints.push(Constraint::Width { ptr, bytes });
                }
                if access.writes {
                    let src = access
                        .value
                        .filter(|_| !access.reads)
                        .map_or(UNKNOWN_LOC, SsaVarId::as_u32);
                    constraints.push(Constraint::Store { ptr, src });
                }
                if access.reads {
                    let read: Vec<SsaVarId> = match access.value.filter(|_| !access.writes) {
                        Some(value) => vec![value],
                        None => op.read_into().collect(),
                    };
                    for dst in read {
                        constraints.push(Constraint::Load {
                            dst: dst.as_u32(),
                            ptr,
                        });
                        loaded.push(dst);
                    }
                }
            });
            match op {
                SsaOp::Copy { dest, src } => constraints.push(Constraint::Copy {
                    dst: dest.as_u32(),
                    src: src.as_u32(),
                }),
                SsaOp::IntConv { dest, operand, .. }
                | SsaOp::IntToPtr { dest, operand, .. }
                | SsaOp::PtrToInt { dest, operand, .. }
                | SsaOp::IntToFloat { dest, operand, .. }
                | SsaOp::FloatToInt { dest, operand, .. }
                | SsaOp::FloatConv { dest, operand, .. }
                | SsaOp::Bitcast { dest, operand, .. } => {
                    constraints.push(Constraint::Copy {
                        dst: dest.as_u32(),
                        src: operand.as_u32(),
                    });
                }
                // An address computed from a base points into the base's
                // object, its displacement on, or anywhere in it where it
                // adds an index.
                SsaOp::PtrAdd {
                    dest,
                    base,
                    index,
                    offset,
                    ..
                } => constraints.push(Constraint::Offset {
                    dst: dest.as_u32(),
                    src: base.as_u32(),
                    by: index.map_or(Shift::Bytes(*offset), |_| Shift::Indexed(*offset)),
                }),
                // A sum with a constant is a pointer moved that far; a sum of
                // two values may be either moved by the other.
                SsaOp::Add {
                    dest, left, right, ..
                }
                | SsaOp::AddOvf {
                    dest, left, right, ..
                } => {
                    let moved = |src: SsaVarId, by: Shift| Constraint::Offset {
                        dst: dest.as_u32(),
                        src: src.as_u32(),
                        by,
                    };
                    match (ir.const_i64(*left), ir.const_i64(*right)) {
                        (_, Some(bytes)) => constraints.push(moved(*left, Shift::Bytes(bytes))),
                        (Some(bytes), None) => constraints.push(moved(*right, Shift::Bytes(bytes))),
                        (None, None) => {
                            constraints.push(moved(*left, Shift::Unknown));
                            constraints.push(moved(*right, Shift::Unknown));
                        }
                    }
                }
                // A difference with a constant is the left pointer moved back
                // that far; one of two values may be either moved by the
                // other: `x - (x - p)` is `p`.
                SsaOp::Sub {
                    dest, left, right, ..
                }
                | SsaOp::SubOvf {
                    dest, left, right, ..
                } => match ir.const_i64(*right).and_then(i64::checked_neg) {
                    Some(bytes) => constraints.push(Constraint::Offset {
                        dst: dest.as_u32(),
                        src: left.as_u32(),
                        by: Shift::Bytes(bytes),
                    }),
                    None => {
                        for src in [left, right] {
                            constraints.push(Constraint::Offset {
                                dst: dest.as_u32(),
                                src: src.as_u32(),
                                by: Shift::Unknown,
                            });
                        }
                    }
                },
                // A mask clearing an address's low bits rounds it down by less
                // than the alignment it names (`and sp, -16`); one below the
                // least address any object lies at leaves a number, which
                // points at nothing (`p & 0xff`); any other leaves the pointer
                // somewhere in its object (a tag).
                SsaOp::And {
                    dest, left, right, ..
                } => match Shift::aligning(ir, *dest, [*left, *right]) {
                    Some((src, by)) => constraints.push(Constraint::Offset {
                        dst: dest.as_u32(),
                        src: src.as_u32(),
                        by,
                    }),
                    None if [left, right].into_iter().any(|operand| {
                        ir.const_u64(*operand)
                            .is_some_and(|mask| mask < ADDRESS_FLOOR)
                    }) => {}
                    None => {
                        for src in [left, right] {
                            constraints.push(Constraint::Offset {
                                dst: dest.as_u32(),
                                src: src.as_u32(),
                                by: Shift::Unknown,
                            });
                        }
                    }
                },
                // Any other arithmetic on a pointer leaves it somewhere in its
                // object (a tag); on integers, nothing.
                SsaOp::Mul { .. }
                | SsaOp::MulOvf { .. }
                | SsaOp::Div { .. }
                | SsaOp::Rem { .. }
                | SsaOp::Neg { .. }
                | SsaOp::Or { .. }
                | SsaOp::Xor { .. }
                | SsaOp::Not { .. }
                | SsaOp::Shl { .. }
                | SsaOp::Shr { .. }
                | SsaOp::Rol { .. }
                | SsaOp::Ror { .. } => {
                    for dest in op.defs() {
                        for src in op.uses() {
                            constraints.push(Constraint::Offset {
                                dst: dest.as_u32(),
                                src: src.as_u32(),
                                by: Shift::Unknown,
                            });
                        }
                    }
                }
                // Stack memory a function allocates as it runs (`alloca`) is an
                // object of its own, named by the instruction that allocates it.
                SsaOp::LocalAlloc { dest, .. } => match instruction.id() {
                    Some(site) => constraints.push(Constraint::Points {
                        ptr: dest.as_u32(),
                        object: Object::Allocation(site),
                        offset: 0,
                    }),
                    None => constraints.push(Constraint::AddressOf {
                        ptr: dest.as_u32(),
                        target: UNKNOWN_LOC,
                    }),
                },
                // A selection is one of its arms: it may hold what either
                // holds, and hands neither anywhere else. Its condition is a
                // truth value.
                SsaOp::Select {
                    dest,
                    true_val,
                    false_val,
                    ..
                } => {
                    for arm in [true_val, false_val] {
                        constraints.push(Constraint::Copy {
                            dst: dest.as_u32(),
                            src: arm.as_u32(),
                        });
                    }
                }
                // A branch compares and goes; it hands nothing on.
                SsaOp::Jump { .. }
                | SsaOp::Branch { .. }
                | SsaOp::BranchCmp { .. }
                | SsaOp::BranchFlags { .. }
                | SsaOp::Switch { .. } => {}
                // A comparison is no pointer, nor a number.
                SsaOp::Ceq { .. }
                | SsaOp::Clt { .. }
                | SsaOp::Cgt { .. }
                | SsaOp::BoolAnd { .. }
                | SsaOp::BoolOr { .. }
                | SsaOp::BoolXor { .. }
                | SsaOp::BoolNot { .. } => {}
                // A symbol's address is that byte of the image; a number points
                // nowhere known, and nothing derives an object from it.
                SsaOp::Const { dest, value } => {
                    if let ConstValue::Symbol(symbol) = value {
                        match T::symbol_address(symbol) {
                            Some(address) => constraints.push(Constraint::Points {
                                ptr: dest.as_u32(),
                                object: Object::Image,
                                offset: address,
                            }),
                            None => constraints.push(Constraint::AddressOf {
                                ptr: dest.as_u32(),
                                target: UNKNOWN_LOC,
                            }),
                        }
                    }
                }
                // Field-sensitive: `&object.field` resolves to a distinct
                // synthetic cell per `(object, field)`. The address value first
                // takes the object's pointees (so it stays anchored to the same
                // object), then additionally points at the field cell - keeping
                // `&o.a` and `&o.b` disjoint while both resolve through `o`. An
                // unindexed field falls back to the whole-object alias only.
                SsaOp::LoadFieldAddr {
                    dest,
                    object,
                    field,
                } => {
                    constraints.push(Constraint::Copy {
                        dst: dest.as_u32(),
                        src: object.as_u32(),
                    });
                    if let Some(member_index) = T::field_member_index(field)
                        && let Some(cell) = field_cells.cell(object.as_u32(), member_index)
                    {
                        constraints.push(Constraint::AddressOf {
                            ptr: dest.as_u32(),
                            target: cell,
                        });
                    }
                }
                SsaOp::LoadArgAddr { dest, arg_index } => constraints.push(Constraint::AddressOf {
                    ptr: dest.as_u32(),
                    target: ARG_LOC_BASE.saturating_add(u32::from(*arg_index)),
                }),
                SsaOp::LoadLocalAddr { dest, local_index } => {
                    constraints.push(Constraint::AddressOf {
                        ptr: dest.as_u32(),
                        target: LOCAL_LOC_BASE.saturating_add(u32::from(*local_index)),
                    });
                }
                // A scan, a block read and a comparison step their addresses
                // through their blocks an element at a time, each stopping
                // within the steps the block's size bounds, anywhere in its
                // object where no bits settle it; what each counts as left is
                // its count less those done, and its flags hold no address.
                // A block read of no elements keeps the value it had.
                SsaOp::ScanBlk {
                    remaining,
                    next,
                    address,
                    count,
                    ..
                } => {
                    constraints.extend([
                        Constraint::Offset {
                            dst: next.as_u32(),
                            src: address.as_u32(),
                            by: Shift::stepped(block),
                        },
                        Constraint::Offset {
                            dst: remaining.as_u32(),
                            src: count.as_u32(),
                            by: Shift::Unknown,
                        },
                    ]);
                }
                SsaOp::LoadBlk {
                    value,
                    next,
                    address,
                    value_in,
                    ..
                } => {
                    constraints.push(Constraint::Offset {
                        dst: next.as_u32(),
                        src: address.as_u32(),
                        by: Shift::stepped(block),
                    });
                    if let Some(value_in) = value_in {
                        constraints.push(Constraint::Copy {
                            dst: value.as_u32(),
                            src: value_in.as_u32(),
                        });
                    }
                }
                SsaOp::CompareBlk(data) => {
                    constraints.extend([
                        Constraint::Offset {
                            dst: data.left_next.as_u32(),
                            src: data.left.as_u32(),
                            by: Shift::stepped(block),
                        },
                        Constraint::Offset {
                            dst: data.right_next.as_u32(),
                            src: data.right.as_u32(),
                            by: Shift::stepped(block),
                        },
                        Constraint::Offset {
                            dst: data.remaining.as_u32(),
                            src: data.count.as_u32(),
                            by: Shift::Unknown,
                        },
                    ]);
                }
                // A call that lists what it touches reaches what it does not
                // keep only as it says.
                SsaOp::Call(call)
                    if call
                        .effects
                        .as_ref()
                        .is_some_and(|effects| effects.accesses().is_some()) =>
                {
                    stated_call(&mut constraints, ir, op, call, context.machine());
                }
                // Anything not modelled above - a call no model describes, a
                // return - may hand what it is given anywhere, and
                // defines a value whose pointees this module cannot determine.
                // Recording `UNKNOWN_LOC` keeps "unmodelled" distinguishable from
                // "points nowhere"; the latter would let a consumer prove NoAlias
                // against everything.
                other => {
                    // A load or store says all it does with its operands
                    // through its accesses; a pure value-computing op has no
                    // side effects and cannot leak its operands externally;
                    // a call or other side-effecting op may hand them on.
                    let described = accessed && !matches!(other, SsaOp::Call(_));
                    let is_pure = matches!(other.effects().kind, SsaEffectKind::Pure);
                    // A call hands on what it hands its callee and what it
                    // stages, not the stack position it is made at.
                    let handed: Vec<SsaVarId> = match other {
                        SsaOp::Call(call) => call
                            .handed()
                            .chain(call.staged.iter().map(|staged| staged.value))
                            .collect(),
                        other => other.uses().into_iter().collect(),
                    };
                    for src in handed.into_iter().filter(|_| !described && !is_pure) {
                        constraints.push(Constraint::Escape { ptr: src.as_u32() });
                    }
                    if let SsaOp::Call(call) = other {
                        declared_reaches(&mut constraints, ir, call, context.machine(), |_| true);
                    }
                    // An operation computing its results from its operands
                    // alone may leave a pointer it reads anywhere in its
                    // object, as the arithmetic above does: a byte swap
                    // done twice is the pointer it started from.
                    if !accessed && is_pure {
                        for dest in other.defs() {
                            for src in other.uses() {
                                constraints.push(Constraint::Offset {
                                    dst: dest.as_u32(),
                                    src: src.as_u32(),
                                    by: Shift::Unknown,
                                });
                            }
                        }
                    }
                    for dest in other.defs().filter(|dest| !loaded.contains(dest)) {
                        constraints.push(Constraint::AddressOf {
                            ptr: dest.as_u32(),
                            target: UNKNOWN_LOC,
                        });
                    }
                }
            }
        }
    }
    // A value of at most 16 bits lies below the least address any object
    // does ([`ADDRESS_FLOOR`]): no address is formed as one, so what an
    // operation the function does not see into defines at that width points
    // at nothing ([`Constraint::AddressOf`], [`Constraint::Points`]).
    let narrow = |loc: Loc| {
        usize::try_from(loc)
            .ok()
            .filter(|_| loc < CELL_LOC_BASE)
            .and_then(|index| ir.variable(SsaVarId::from_index(index)))
            .and_then(|variable| T::bit_width(variable.var_type()))
            .is_some_and(|bits| {
                1u64.checked_shl(bits)
                    .is_some_and(|values| values <= ADDRESS_FLOOR)
            })
    };
    // Arithmetic whose result is narrower than an address computes none: a
    // compiler forms addresses at the width of a pointer, so a count read as
    // 32 bits on a 64-bit target and stepped on (`n + 32`) moves no pointer
    // a load of it may have read. A value of any narrower width still carries
    // the bytes of the pointer it was read or copied from: a copy, load or
    // store moves them on, and a call handed it may keep them (a pointer
    // copied as two halves, or a byte at a time), and arithmetic at the
    // width of a pointer joins them back into one.
    let pointer_bits = context.machine().ptr_size.bits();
    let partial = |loc: Loc| {
        usize::try_from(loc)
            .ok()
            .filter(|_| loc < CELL_LOC_BASE)
            .and_then(|index| ir.variable(SsaVarId::from_index(index)))
            .and_then(|variable| T::bit_width(variable.var_type()))
            .is_some_and(|bits| bits < pointer_bits)
    };
    constraints.retain(|constraint| match *constraint {
        Constraint::AddressOf { ptr, .. } | Constraint::Points { ptr, .. } => !narrow(ptr),
        Constraint::Offset { dst, .. } => !partial(dst),
        Constraint::Escape { .. }
        | Constraint::Copy { .. }
        | Constraint::Load { .. }
        | Constraint::Store { .. }
        | Constraint::CopyCells { .. }
        | Constraint::Width { .. }
        | Constraint::Touch { .. }
        | Constraint::FrameObject { .. }
        | Constraint::FrameSave { .. }
        | Constraint::CallArguments { .. }
        | Constraint::StackArguments { .. }
        | Constraint::FrameFloor { .. } => true,
    });
    // An amount nothing bounds moves a value formed from the stack pointer
    // into the frame it allocates (`sp - n`), as it moves no other address
    // ([`Shift::Allocating`]).
    let stack = ir.stack_pointer_values();
    for constraint in &mut constraints {
        if let Constraint::Offset { src, by, .. } = constraint
            && *by == Shift::Unknown
            && usize::try_from(*src).is_ok_and(|index| stack.contains(index))
        {
            *by = Shift::Allocating;
        }
    }
    SolvedPointsTo::solve(ir, constraints, context)
}

/// The relations a function's points-to constraints were last solved to,
/// kept with the function so the same constraints are not solved again.
///
/// A relation is what its constraints and budget solve to, whatever the
/// function: one is reused only where both are equal to a kept solve's, so a
/// reuse is that solve. A solve the interrupt stopped is no such answer, and
/// is not kept. The pipeline runs a pass again after any other pass
/// changes the function, and each consumer of the relation asks for it of the
/// function as it then stands, so most solves are of constraints solved
/// before: the state a function was last solved in is the one asked of
/// again, so the latest [`Self::KEPT`] solve is kept, with the function and
/// its copies ([`AnalysisStore`](crate::ir::store::AnalysisStore)), whatever
/// state it is in: the constraints carry all a solve depends on. A solve of
/// an earlier state would hold memory for as long as the function lives,
/// and is seldom asked of again.
pub struct SolvedPointsTo;

impl Analysis for SolvedPointsTo {
    /// The latest solves, the most recent first.
    type Kept = Vec<Arc<Solved>>;
    type Key = ();
    const READS: PartSet = PartSet::NONE;
}

/// One kept solve ([`SolvedPointsTo`]).
pub struct Solved {
    /// The constraints solved.
    constraints: Vec<Constraint>,
    /// The budget they were solved within.
    budget: WorkBudget,
    /// What they solved to.
    relation: Arc<PointsTo>,
}

impl SolvedPointsTo {
    /// How many solves are kept.
    pub const KEPT: usize = 1;

    /// The relation `constraints`, read off `ir`, solve to in `context`: a
    /// kept solve's where they are its constraints and budget, solved and
    /// kept otherwise, unless the interrupt stopped it.
    ///
    /// # Arguments
    ///
    /// * `ir` - The function the constraints were read off, which keeps the
    ///   solves.
    /// * `constraints` - The constraints to solve.
    /// * `context` - The context to solve them in: its budget and interrupt
    ///   ([`solve`]).
    #[must_use]
    pub fn solve<T: Target>(
        ir: &SsaFunction<T>,
        constraints: Vec<Constraint>,
        context: &AnalysisContext<'_>,
    ) -> Arc<PointsTo> {
        let budget = context.budget();
        let found = ir.analyses().read::<Self, _>(ir.state(), (), |kept| {
            kept.iter()
                .find(|solved| solved.budget == *budget && solved.constraints == constraints)
                .map(|solved| Arc::clone(&solved.relation))
        });
        if let Some(relation) = found {
            return relation;
        }
        let mut relation = solve(&constraints, context);
        relation.place_frameless(ir, &constraints);
        let relation = Arc::new(relation);
        if relation.interrupted() {
            return relation;
        }
        ir.analyses().read::<Self, _>(ir.state(), (), |kept| {
            kept.insert(
                0,
                Arc::new(Solved {
                    constraints,
                    budget: *budget,
                    relation: Arc::clone(&relation),
                }),
            );
            kept.truncate(Self::KEPT);
        });
        relation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::{
            cache::FunctionAnalyses,
            context::CallModels,
            execution::{AllocatorFamily, Conditions, Operand, StringUnit},
        },
        ir::{
            AccessMode, CallAccess, CallData, CallEffects, CallInputKey, CallTermination, Callee,
            Capture, SsaBlock, SsaInstruction, SsaVarId,
            ops::{AccessQualifiers, PointerReach},
            phi::{PhiNode, PhiOperand},
            variable::{DefSite, VariableOrigin, VariableRole},
        },
        testing::{
            MACHINE, MOCK_CALL_STACK_INPUT, MOCK_FIELD_UNRESOLVED, MockTarget, MockType, TripsAt,
        },
    };

    /// Declares a pointer-typed variable defined at `(block, instruction)`.
    fn ptr_var(
        ir: &mut SsaFunction<MockTarget>,
        origin: VariableOrigin,
        block: usize,
        instruction: usize,
    ) -> SsaVarId {
        ir.create_variable(
            origin,
            0,
            DefSite::instruction(block, instruction),
            MockType::Ptr,
        )
    }

    /// Wraps `op` in an instruction. `MockTarget` carries no original-instruction
    /// breadcrumb (its `OriginalInstruction` is `()`), so the unit is passed
    /// literally rather than through `synthetic_instruction()`.
    fn instr(op: SsaOp<MockTarget>) -> SsaInstruction<MockTarget> {
        SsaInstruction::new((), op)
    }

    /// A phi is a merge, so its result may hold any operand's value. Phis are
    /// stored separately from instructions, so an extractor walking only
    /// `instructions()` gave every merge-defined pointer an empty set - which is
    /// every loop-carried pointer and every pointer out of an if/else.
    #[test]
    fn a_phi_merges_the_pointees_of_its_operands() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let mk = |ir: &mut SsaFunction<MockTarget>, idx: u16, block: usize, instr: usize| {
            ir.create_variable(
                VariableOrigin::Local(idx),
                0,
                DefSite::instruction(block, instr),
                MockType::Ptr,
            )
        };
        let left = mk(&mut ir, 0, 1, 0);
        let right = mk(&mut ir, 1, 2, 0);
        let merged =
            ir.create_variable(VariableOrigin::Local(2), 0, DefSite::phi(3), MockType::Ptr);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ir.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::LoadLocalAddr {
            dest: left,
            local_index: 5,
        }));
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 3 }));
        ir.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(SsaInstruction::synthetic(SsaOp::LoadLocalAddr {
            dest: right,
            local_index: 9,
        }));
        b2.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 3 }));
        ir.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        let mut phi = PhiNode::new(merged, VariableOrigin::Local(2));
        phi.add_operand(PhiOperand::new(left, 1));
        phi.add_operand(PhiOperand::new(right, 2));
        b3.add_phi(phi);
        b3.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ir.add_block(b3);
        ir.recompute_uses();

        let result = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let pointees = result.get(merged.as_u32());

        assert!(
            pointees.contains(&(LOCAL_LOC_BASE + 5)),
            "the phi must inherit the true arm's pointee; got {pointees:?}"
        );
        assert!(
            pointees.contains(&(LOCAL_LOC_BASE + 9)),
            "and the false arm's; got {pointees:?}"
        );
    }

    /// `cond ? &a : &b` points at `a` and `b`: a selection is one of its arms,
    /// as a phi is one of its operands, and nothing unknown.
    #[test]
    fn a_selection_points_at_what_its_arms_point_at() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(1, 4);
        let condition = ir.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Bool,
        );
        let left = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let right = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let chosen = ptr_var(&mut ir, VariableOrigin::Local(2), 0, 2);
        let mut block = SsaBlock::new(0);
        block.add_instruction(instr(SsaOp::LoadLocalAddr {
            dest: left,
            local_index: 5,
        }));
        block.add_instruction(instr(SsaOp::LoadLocalAddr {
            dest: right,
            local_index: 9,
        }));
        block.add_instruction(instr(SsaOp::Select {
            dest: chosen,
            condition,
            true_val: left,
            false_val: right,
        }));
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();

        let result = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let pointees: Vec<Loc> = result.get(chosen.as_u32()).iter().copied().collect();
        assert_eq!(
            pointees,
            vec![LOCAL_LOC_BASE + 5, LOCAL_LOC_BASE + 9],
            "both arms' locals and nothing else"
        );
    }

    /// An unmodelled definition must not look like "points nowhere", or a
    /// consumer implementing the documented alias query as a set intersection
    /// gets `NoAlias` against everything.
    #[test]
    fn an_unmodelled_definition_points_to_unknown() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let a = ir.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::Ptr,
        );
        let b = ir.create_variable(
            VariableOrigin::Local(1),
            0,
            DefSite::instruction(0, 1),
            MockType::Ptr,
        );
        let sum = ir.create_variable(
            VariableOrigin::Local(2),
            0,
            DefSite::instruction(0, 2),
            MockType::Ptr,
        );

        let mut block = SsaBlock::new(0);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::LoadLocalAddr {
            dest: a,
            local_index: 1,
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::LoadLocalAddr {
            dest: b,
            local_index: 2,
        }));
        // An operation the extractor does not model, on an address.
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Popcount {
            dest: sum,
            src: a,
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();

        let result = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        assert!(
            result.get(sum.as_u32()).contains(&UNKNOWN_LOC),
            "an unmodelled pointer definition must be unconstrained, not empty"
        );
    }

    /// A copy edge carries the source's taken address into the destination's set.
    #[test]
    fn copy_propagates_address_of() {
        // p = &x; q = p  =>  q -> x
        let pts = solve(
            &[
                Constraint::AddressOf { ptr: 1, target: 10 },
                Constraint::Copy { dst: 2, src: 1 },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(pts.get(2).contains(&10));
    }

    /// A load resolves the pointer one level and inherits its pointee's pointees.
    #[test]
    fn load_dereferences_pointer() {
        // p -> a, a -> b; q = *p  =>  q -> b
        let pts = solve(
            &[
                Constraint::AddressOf { ptr: 1, target: 20 }, // p -> a(20)
                Constraint::AddressOf {
                    ptr: 20,
                    target: 30,
                }, // a -> b(30)
                Constraint::Load { dst: 2, ptr: 1 },          // q = *p
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(pts.get(2).contains(&30));
    }

    /// A store flows the source's pointees into every pointee of the pointer.
    #[test]
    fn store_writes_through_pointer() {
        // p -> a, s -> b; *p = s  =>  a -> b
        let pts = solve(
            &[
                Constraint::AddressOf { ptr: 1, target: 20 }, // p -> a(20)
                Constraint::AddressOf { ptr: 3, target: 30 }, // s -> b(30)
                Constraint::Store { ptr: 1, src: 3 },         // *p = s
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(pts.get(20).contains(&30));
    }

    /// A 64-link copy chain propagates the seeded address all the way to the tail.
    #[test]
    fn deep_copy_chain_converges() {
        // a0 = &x; a1 = a0; ... ; a64 = a63  =>  every link points at x. A long
        // chain exercises the worklist's diff-propagation without a per-round
        // full rescan; the tail must still see the address.
        let mut constraints = vec![Constraint::AddressOf {
            ptr: 0,
            target: 500,
        }];
        for dst in 1u32..=64 {
            constraints.push(Constraint::Copy {
                dst,
                src: dst.saturating_sub(1),
            });
        }
        let pts = solve(&constraints, &AnalysisContext::new(MACHINE));
        assert!(pts.get(64).contains(&500));
        assert!(pts.get(32).contains(&500));
    }

    /// A solve that runs out of budget answers every location "anywhere",
    /// never the partial set it had reached, and says why.
    ///
    /// A may-relation cut off before its fixpoint is missing members some sets
    /// would have gained, so a partial answer is a false "no alias" for exactly
    /// the pointers it had not finished.
    #[test]
    fn an_exhausted_solve_saturates_rather_than_truncating() {
        let mut constraints = vec![Constraint::AddressOf {
            ptr: 0,
            target: 777,
        }];
        for dst in 1u32..=64 {
            constraints.push(Constraint::Copy {
                dst,
                src: dst.saturating_sub(1),
            });
        }
        let starved = WorkBudget::DEFAULT.with_limit(Budget::PointsToStepsPerConstraint, 0);
        let pts = solve(
            &constraints,
            &AnalysisContext::new(MACHINE).with_budget(starved),
        );
        let exhaustion = pts.exhaustion().expect("a zero budget cannot converge");
        assert_eq!(exhaustion.budget, Budget::PointsToStepsPerConstraint);
        assert_eq!(pts.get(64).as_slice(), &[UNKNOWN_LOC]);
        assert_eq!(pts.get(9999).as_slice(), &[UNKNOWN_LOC], "any location");
        assert_eq!(
            pts.iter().count(),
            0,
            "it lists nothing it cannot vouch for"
        );
        assert_eq!(
            solve(&constraints, &AnalysisContext::new(MACHINE)).exhaustion(),
            None
        );
    }

    /// A large but legitimate chain stays under the step budget and is not truncated.
    #[test]
    fn large_chain_stays_within_step_budget_without_truncation() {
        // The step budget is `64 * len + 64`. A legitimately large function
        // (here a 2000-link chain, 2001 constraints, needing ~2000 worklist
        // steps) is well under that bound, so the safety stop must NOT truncate
        // it - the tail still resolves the seeded address. This guards the budget
        // against firing on real code while still capping pathological cubic runs.
        let mut constraints = vec![Constraint::AddressOf {
            ptr: 0,
            target: 777,
        }];
        for dst in 1u32..=2000 {
            constraints.push(Constraint::Copy {
                dst,
                src: dst.saturating_sub(1),
            });
        }
        let pts = solve(&constraints, &AnalysisContext::new(MACHINE));
        assert!(
            pts.get(2000).contains(&777),
            "tail must resolve the address"
        );
        assert!(pts.get(1000).contains(&777));
    }

    /// **An interrupt stops the solve, whose relation then answers nothing
    /// and is kept nowhere.** A three-thousand-link chain pops a location
    /// per link, and the probe is asked every [`Probe::STEPS`] pops: tripping
    /// on its second ask, the solve stops there and asks no more, and its
    /// relation is saturated, interrupted and no exhaustion. A function's
    /// kept solves keep no such relation: asked again of the same
    /// constraints, uninterrupted, the solve runs and converges, and is kept.
    #[test]
    fn an_interrupted_solve_answers_anywhere_and_is_not_kept() {
        let mut constraints = vec![Constraint::AddressOf {
            ptr: 0,
            target: 777,
        }];
        for dst in 1u32..=3000 {
            constraints.push(Constraint::Copy {
                dst,
                src: dst.saturating_sub(1),
            });
        }
        let tripping = TripsAt::new(2);
        let stopping = AnalysisContext::new(MACHINE).with_interrupt(&tripping);
        let stopped = solve(&constraints, &stopping);
        assert_eq!(tripping.asks(), 2, "asked no more once it tripped");
        assert!(stopped.interrupted());
        assert_eq!(stopped.unfinished(), Some(Unfinished::Interrupted));
        assert_eq!(
            stopped.exhaustion(),
            None,
            "an interruption is no exhaustion"
        );
        assert_eq!(stopped.get(5).as_slice(), &[UNKNOWN_LOC]);
        assert_eq!(stopped.iter().count(), 0, "it lists nothing");

        let kept = SsaFunction::<MockTarget>::new(0, 0);
        let tripped = TripsAt::new(1);
        let first = SolvedPointsTo::solve(
            &kept,
            constraints.clone(),
            &AnalysisContext::new(MACHINE).with_interrupt(&tripped),
        );
        assert!(first.interrupted());
        let plain = AnalysisContext::new(MACHINE);
        let second = SolvedPointsTo::solve(&kept, constraints.clone(), &plain);
        assert!(!second.interrupted(), "the interrupted solve was not kept");
        assert!(second.get(3000).contains(&777));
        assert!(
            Arc::ptr_eq(&second, &SolvedPointsTo::solve(&kept, constraints, &plain)),
            "the converged one is"
        );
    }

    /// The objects and bytes of `loc`'s pointees, a non-cell as `None`.
    fn cells_of(relation: &PointsTo, loc: Loc) -> Vec<Option<(Object, Option<i64>)>> {
        relation
            .get(loc)
            .iter()
            .map(|pointee| relation.cell(*pointee))
            .collect()
    }

    /// A pointer stored at the frame's byte 8, read back through another
    /// address of byte 8 into `5` and through byte 0 into `6`, solved in
    /// `context`.
    fn two_fields(context: &AnalysisContext<'_>) -> PointsTo {
        let (frame, at_8, again_8, table, read, other) = (1, 2, 3, 4, 5, 6);
        solve(
            &[
                Constraint::Points {
                    ptr: frame,
                    object: Object::Frame,
                    offset: -128,
                },
                Constraint::Offset {
                    dst: at_8,
                    src: frame,
                    by: Shift::Bytes(8),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: at_8,
                    src: table,
                },
                Constraint::Offset {
                    dst: again_8,
                    src: frame,
                    by: Shift::Bytes(8),
                },
                Constraint::Load {
                    dst: read,
                    ptr: again_8,
                },
                Constraint::Load {
                    dst: other,
                    ptr: frame,
                },
            ],
            context,
        )
    }

    /// **An object named in more bytes than its budget is one cell, and says
    /// so.** The frame's bytes 0 and 8, two cells under the default budget,
    /// are one under a budget of one: a read of byte 0 sees what byte 8
    /// holds, and the relation records the frame's two bytes against the
    /// budget of one. The control is the default budget, which keeps them
    /// apart and records nothing.
    #[test]
    fn an_object_named_past_its_budget_is_one_cell_and_says_so() {
        let one = WorkBudget::DEFAULT.with_limit(Budget::ObjectCells, 1);
        let coarse = two_fields(&AnalysisContext::new(MACHINE).with_budget(one));
        assert_eq!(
            cells_of(&coarse, 6),
            vec![Some((Object::Image, Some(0x1000)))],
            "one cell holds what each byte does"
        );
        assert_eq!(
            coarse.coarsened(),
            Some(Exhaustion {
                budget: Budget::ObjectCells,
                limit: 1,
                demand: 2,
            })
        );
        let apart = two_fields(&AnalysisContext::new(MACHINE));
        assert!(apart.get(6).is_empty());
        assert_eq!(apart.coarsened(), None);
    }

    /// **Bytes of one object are cells of their own.** A pointer stored at
    /// the frame's byte 8 is read back through another address of byte 8,
    /// and not through byte 0: two fields of one record.
    #[test]
    fn bytes_of_one_object_are_cells_of_their_own() {
        let (frame, at_8, again_8, table, read, other) = (1, 2, 3, 4, 5, 6);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: frame,
                    object: Object::Frame,
                    offset: -128,
                },
                Constraint::Offset {
                    dst: at_8,
                    src: frame,
                    by: Shift::Bytes(8),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: at_8,
                    src: table,
                },
                Constraint::Offset {
                    dst: again_8,
                    src: frame,
                    by: Shift::Bytes(8),
                },
                Constraint::Load {
                    dst: read,
                    ptr: again_8,
                },
                Constraint::Load {
                    dst: other,
                    ptr: frame,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(
            cells_of(&relation, read),
            vec![Some((Object::Image, Some(0x1000)))]
        );
        assert!(
            relation.get(other).is_empty(),
            "byte 0 holds nothing stored"
        );
    }

    /// **An object moved by an unknown amount is one cell.** A store through
    /// the frame moved by an index nothing bounds may write any byte of it,
    /// so a read of byte 8 sees it; the image moved so may be anywhere.
    #[test]
    fn an_object_moved_by_an_unknown_amount_is_one_cell() {
        let (frame, anywhere, value, read, image, somewhere, at_8) = (1, 2, 3, 4, 5, 6, 7);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: frame,
                    object: Object::Frame,
                    offset: -128,
                },
                Constraint::Offset {
                    dst: anywhere,
                    src: frame,
                    by: Shift::Unknown,
                },
                Constraint::Points {
                    ptr: value,
                    object: Object::Image,
                    offset: 0x2000,
                },
                Constraint::Store {
                    ptr: anywhere,
                    src: value,
                },
                Constraint::Offset {
                    dst: at_8,
                    src: frame,
                    by: Shift::Bytes(8),
                },
                Constraint::Load {
                    dst: read,
                    ptr: at_8,
                },
                Constraint::Points {
                    ptr: image,
                    object: Object::Image,
                    offset: 0x3000,
                },
                Constraint::Offset {
                    dst: somewhere,
                    src: image,
                    by: Shift::Unknown,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(
            cells_of(&relation, read),
            vec![Some((Object::Image, Some(0x2000)))]
        );
        assert_eq!(relation.get(somewhere).as_slice(), &[UNKNOWN_LOC]);
    }

    /// **A walk over an object other than the frame is anywhere in it from
    /// its first step.** A pointer a loop moves four bytes a trip, into an
    /// allocation, the image or the caller's bytes, points at the byte it
    /// starts at and the object as one cell, and names no byte past it: a
    /// byte each round, it would name a new one each round until the object
    /// had too many. A load through an unknown pointer reads an unknown
    /// value. The control: a walk down from the caller's bytes runs into
    /// the frame, a byte at a time where nothing bounds it there.
    #[test]
    fn a_walk_over_an_object_other_than_the_frame_is_anywhere_in_it() {
        let walk = |object: Object, offset: i64, step: i64| {
            let (start, walked, next, read, unknown_read) = (1, 2, 3, 4, 5);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: start,
                        object,
                        offset,
                    },
                    Constraint::Copy {
                        dst: walked,
                        src: start,
                    },
                    Constraint::Offset {
                        dst: next,
                        src: walked,
                        by: Shift::Bytes(step),
                    },
                    Constraint::Copy {
                        dst: walked,
                        src: next,
                    },
                    Constraint::Load {
                        dst: read,
                        ptr: walked,
                    },
                    Constraint::Load {
                        dst: unknown_read,
                        ptr: UNKNOWN_LOC,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            assert!(relation.exhaustion().is_none(), "converged");
            assert_eq!(relation.get(unknown_read).as_slice(), &[UNKNOWN_LOC]);
            let mut named: Vec<(Object, Option<i64>)> = relation
                .get(walked)
                .iter()
                .filter_map(|pointee| relation.cell(*pointee))
                .collect();
            named.sort_unstable();
            named.dedup();
            named
        };
        let allocation = Object::Allocation(InstrId::from_raw(1).expect("nonzero"));
        assert_eq!(
            walk(allocation, 0, 4),
            [(allocation, None)],
            "an allocation, one cell"
        );
        assert_eq!(
            walk(Object::Image, 0x2000, 1),
            [(Object::Image, None), (Object::Image, Some(0x2000))],
            "a string of the image"
        );
        assert_eq!(
            walk(Object::Caller, 8, 4),
            [(Object::Caller, None), (Object::Caller, Some(8))],
            "the caller's bytes"
        );
        assert!(
            walk(Object::Caller, 8, -4).len() > 2,
            "the control: down into the frame"
        );
    }

    /// A cyclic store-then-load through a self-referential pointer reaches a fixpoint.
    #[test]
    fn store_load_through_pointer_cycle_converges() {
        // A store-then-load cycle through a self-referential pointer must reach a
        // fixpoint: p -> a; *p = q where q -> a; r = *p  =>  pts(a) ⊇ {a} and
        // r -> a. The store grows pts(a) (a now points at itself), which feeds
        // back through the load - a genuine cyclic dependency.
        let pts = solve(
            &[
                Constraint::AddressOf {
                    ptr: 1,
                    target: 100,
                }, // p -> a(100)
                Constraint::AddressOf {
                    ptr: 2,
                    target: 100,
                }, // q -> a(100)
                Constraint::Store { ptr: 1, src: 2 }, // *p = q  => a -> a
                Constraint::Load { dst: 3, ptr: 1 },  // r = *p  => r -> a
            ],
            &AnalysisContext::new(MACHINE),
        );
        // a now points at itself (the store wrote q's pointee a into a).
        assert!(pts.get(100).contains(&100));
        // r loaded a's contents, which include a.
        assert!(pts.get(3).contains(&100));
    }

    /// A three-link copy chain resolves the address while an unrelated location stays empty.
    #[test]
    fn transitive_copy_chain_converges() {
        // a = &x; b = a; c = b  =>  c -> x
        let pts = solve(
            &[
                Constraint::AddressOf { ptr: 1, target: 99 },
                Constraint::Copy { dst: 2, src: 1 },
                Constraint::Copy { dst: 3, src: 2 },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(pts.get(3).contains(&99));
        assert!(pts.get(4).is_empty());
    }

    /// Extraction turns `LoadLocalAddr` plus a copy into both pointers aliasing the local.
    #[test]
    fn extracts_local_address_through_copy() {
        let mut ir = SsaFunction::<MockTarget>::with_capacity(0, 0, 1, 2);
        let p = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let q = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let mut block = SsaBlock::with_capacity(0, 0, 2);
        block.add_instruction(instr(SsaOp::LoadLocalAddr {
            dest: p,
            local_index: 5,
        }));
        block.add_instruction(instr(SsaOp::Copy { dest: q, src: p }));
        ir.add_block(block);
        ir.recompute_uses();

        // p = &local_5; q = p  =>  both point to the local_5 object.
        let pts = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let local5 = LOCAL_LOC_BASE.saturating_add(5);
        assert!(pts.get(p.as_u32()).contains(&local5));
        assert!(pts.get(q.as_u32()).contains(&local5));
    }

    /// Distinct fields of one object hold disjoint field cells yet both resolve through the object.
    #[test]
    fn distinct_fields_do_not_alias_but_resolve_through_object() {
        let mut ir = SsaFunction::<MockTarget>::with_capacity(0, 0, 1, 4);
        // `o = &local_3` gives the object a concrete pointee to share.
        let object = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let field_a = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let field_b = ptr_var(&mut ir, VariableOrigin::Local(2), 0, 2);
        let mut block = SsaBlock::with_capacity(0, 0, 3);
        block.add_instruction(instr(SsaOp::LoadLocalAddr {
            dest: object,
            local_index: 3,
        }));
        block.add_instruction(instr(SsaOp::LoadFieldAddr {
            dest: field_a,
            object,
            field: 0,
        }));
        block.add_instruction(instr(SsaOp::LoadFieldAddr {
            dest: field_b,
            object,
            field: 1,
        }));
        ir.add_block(block);
        ir.recompute_uses();

        let pts = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let local3 = LOCAL_LOC_BASE.saturating_add(3);
        let a_set = pts.get(field_a.as_u32());
        let b_set = pts.get(field_b.as_u32());
        // Both resolve through the object: each sees the object's `local_3` cell.
        assert!(a_set.contains(&local3), "&o.a resolves through o");
        assert!(b_set.contains(&local3), "&o.b resolves through o");
        // ...but they hold disjoint field cells, so the two fields do not alias.
        assert_ne!(a_set, b_set, "distinct fields must not alias");
        let a_only: BTreeSet<Loc> = a_set
            .iter()
            .filter(|loc| !b_set.contains(loc))
            .copied()
            .collect();
        let b_only: BTreeSet<Loc> = b_set
            .iter()
            .filter(|loc| !a_set.contains(loc))
            .copied()
            .collect();
        assert!(
            a_only.iter().all(|loc| *loc >= FIELD_LOC_BASE),
            "&o.a's exclusive cell is a field cell"
        );
        assert!(
            b_only.iter().all(|loc| *loc >= FIELD_LOC_BASE),
            "&o.b's exclusive cell is a field cell"
        );
        assert!(!a_only.is_empty() && !b_only.is_empty());
    }

    /// A field with no recovered member index aliases the whole object, minting no field cell.
    #[test]
    fn unindexed_field_falls_back_to_object_alias() {
        let mut ir = SsaFunction::<MockTarget>::with_capacity(0, 0, 1, 2);
        let object = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let field_dest = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let mut block = SsaBlock::with_capacity(0, 0, 2);
        block.add_instruction(instr(SsaOp::LoadLocalAddr {
            dest: object,
            local_index: 7,
        }));
        block.add_instruction(instr(SsaOp::LoadFieldAddr {
            dest: field_dest,
            object,
            // No recovered member index → field-insensitive fallback.
            field: MOCK_FIELD_UNRESOLVED,
        }));
        ir.add_block(block);
        ir.recompute_uses();

        let pts = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let local7 = LOCAL_LOC_BASE.saturating_add(7);
        let set = pts.get(field_dest.as_u32());
        // The fallback aliases the whole object: only the object's pointee, no
        // synthesized field cell.
        assert!(set.contains(&local7));
        assert!(set.iter().all(|loc| *loc < FIELD_LOC_BASE));
    }

    /// The cell of a pointer to one place, keyed by the pointer value.
    fn cell_of(base: u32) -> AliasKey {
        AliasKey {
            base: AddressBase::Value(SsaVarId::from_index(base as usize)),
            index: None,
            stride_bytes: 0,
            offset_bits: 0,
        }
    }

    /// **A call reaches the bytes of the local it is handed, not the
    /// function's own.** A shell routine hands `setstackmark` its `stackmark`
    /// at frame byte `48`, which the callee fills three words of: a call may
    /// write the mark's words at `48` and `56`, read off the entry stack
    /// pointer, and a byte above it; the register the routine spilled at
    /// `20`, below, it may not. The control: handed the frame's first byte,
    /// a call reaches the spill too.
    #[test]
    fn a_call_reaches_the_bytes_of_the_local_it_is_handed() {
        let clobbered = |handed: i64| {
            let (sp, mark) = (1, 2);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: sp,
                        object: Object::Frame,
                        offset: -128,
                    },
                    Constraint::Offset {
                        dst: mark,
                        src: sp,
                        by: Shift::Bytes(handed),
                    },
                    Constraint::Escape { ptr: mark },
                ],
                &AnalysisContext::new(MACHINE),
            );
            let escape = CallEscape::new(Arc::new(relation), [mark]);
            [48, 56, 100, 20].map(|byte: i64| {
                escape.clobbers(&AliasKey {
                    offset_bits: byte * 8,
                    ..cell_of(sp)
                })
            })
        };
        assert_eq!(clobbered(48), [true, true, true, false]);
        assert_eq!(clobbered(0), [true; 4], "the control");
    }

    /// **A call keeps the cells its arguments cannot reach.** Value 1 points
    /// at 100 and value 9 at 200; only 9 is handed to a call, so a call may
    /// write 200 and cannot write 100. A base nothing is known about proves
    /// nothing, and is clobbered.
    #[test]
    fn a_call_clobbers_only_what_escapes_to_it() {
        let points_to = solve(
            &[
                Constraint::AddressOf {
                    ptr: 1,
                    target: 100,
                },
                Constraint::AddressOf {
                    ptr: 9,
                    target: 200,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        let escape = CallEscape::new(Arc::new(points_to), [9u32]);
        assert!(!escape.clobbers(&cell_of(1)), "100 never reaches a call");
        assert!(escape.clobbers(&cell_of(9)), "200 is handed to one");
        assert!(
            escape.clobbers(&cell_of(5)),
            "an unknown base proves nothing"
        );
        assert!(
            CallEscape::default().clobbers(&cell_of(1)),
            "control: with no points-to at all, every call clobbers every cell"
        );
    }

    /// **Overlapping accesses are one cell of their bytes.** A word stored
    /// at byte 0 and a byte read at byte 2 touch the same bytes at different
    /// starts, so the read sees the store; two accesses of the same bytes
    /// stay a cell of their own. The control: the read at byte 4, which no
    /// store touches, sees nothing.
    #[test]
    fn overlapping_accesses_are_one_cell_of_their_bytes() {
        let read_at = |at: i64, bytes: u32| {
            let (frame, inner, value, read) = (1, 2, 3, 4);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: frame,
                        object: Object::Frame,
                        offset: -128,
                    },
                    Constraint::Points {
                        ptr: value,
                        object: Object::Image,
                        offset: 0x1000,
                    },
                    Constraint::Width {
                        ptr: frame,
                        bytes: Some(4),
                    },
                    Constraint::Store {
                        ptr: frame,
                        src: value,
                    },
                    Constraint::Offset {
                        dst: inner,
                        src: frame,
                        by: Shift::Bytes(at),
                    },
                    Constraint::Width {
                        ptr: inner,
                        bytes: Some(bytes),
                    },
                    Constraint::Load {
                        dst: read,
                        ptr: inner,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            relation.get(read).is_empty()
        };
        assert!(!read_at(2, 1), "a byte inside the stored word sees it");
        assert!(!read_at(0, 4), "the same word sees it");
        assert!(read_at(4, 4), "the control: the next word does not");
    }

    /// The relation of a frame whose slots (`slots`: each slot's byte off
    /// the entry stack pointer, and the width its accesses state) are each
    /// addressed by a pointer of their own: the entry stack pointer is
    /// location 1 and slot `i`'s pointer `i + 2`. The constraints are stated
    /// in order, or with the slots reversed.
    fn frame_with(slots: &[(i64, Option<u32>)], reversed: bool) -> PointsTo {
        let mut constraints = vec![Constraint::Points {
            ptr: 1,
            object: Object::Frame,
            offset: 0,
        }];
        let mut each: Vec<[Constraint; 2]> = slots
            .iter()
            .zip(2u32..)
            .map(|(&(at, bytes), ptr)| {
                [
                    Constraint::Offset {
                        dst: ptr,
                        src: 1,
                        by: Shift::Bytes(at),
                    },
                    Constraint::Width { ptr, bytes },
                ]
            })
            .collect();
        if reversed {
            each.reverse();
        }
        constraints.extend(each.into_iter().flatten());
        solve(&constraints, &AnalysisContext::new(MACHINE))
    }

    /// Whether the pointers `a` and `b` of `relation` point at one cell.
    fn shared(relation: &PointsTo, a: Loc, b: Loc) -> bool {
        !relation.get(a).is_disjoint(relation.get(b))
    }

    /// **An access of no stated width is one cell with every byte above it,
    /// and none below.** A frame slot handed a call that states no width,
    /// at `-0x38`, a slot above it at `-0x30` and one below at `-0x40`, as
    /// dash's `printf` hands `&local_38` on and keeps `local_40` below it:
    /// the access may reach up to the entry stack pointer, so the slot above
    /// is its cell, and the slot below stays one of its own, whichever the
    /// solve names first.
    #[test]
    fn an_access_of_no_width_is_one_cell_with_the_bytes_above_it() {
        for reversed in [false, true] {
            let relation = frame_with(
                &[(-0x38, None), (-0x30, Some(4)), (-0x40, Some(4))],
                reversed,
            );
            let (handed, above, below) = (2, 3, 4);
            assert!(
                shared(&relation, handed, above),
                "the slot above: {reversed}"
            );
            assert!(
                !shared(&relation, handed, below),
                "the control, below: {reversed}"
            );
            assert!(
                !shared(&relation, above, below),
                "below stays apart: {reversed}"
            );
        }
    }

    /// **Two overlapping accesses are one cell, and only their bytes.** A
    /// word at `-0x20` and a word at `-0x1c` inside it, and a word apart at
    /// `-0x10`: the pair is one cell, the word apart its own, whichever the
    /// solve names first.
    #[test]
    fn two_overlapping_accesses_are_one_cell_of_their_bytes() {
        for reversed in [false, true] {
            let relation = frame_with(
                &[(-0x20, Some(8)), (-0x1c, Some(4)), (-0x10, Some(4))],
                reversed,
            );
            let (wide, inside, apart) = (2, 3, 4);
            assert!(shared(&relation, wide, inside), "the pair: {reversed}");
            assert!(
                !shared(&relation, wide, apart),
                "the control, apart: {reversed}"
            );
        }
    }

    /// **A chain of overlapping accesses is one cell.** Words at `-0x20`,
    /// `-0x1a` and `-0x17`: the first meets the second and the second the
    /// third, though the first and third do not meet, so the three are one
    /// cell; a word at `-0x10` stays its own, whichever the solve names first.
    #[test]
    fn a_chain_of_overlapping_accesses_is_one_cell() {
        for reversed in [false, true] {
            let relation = frame_with(
                &[
                    (-0x20, Some(8)),
                    (-0x1a, Some(4)),
                    (-0x17, Some(4)),
                    (-0x10, Some(4)),
                ],
                reversed,
            );
            let (first, middle, last, apart) = (2, 3, 4, 5);
            assert!(
                shared(&relation, first, middle),
                "first and middle: {reversed}"
            );
            assert!(
                shared(&relation, first, last),
                "first and last, through the middle: {reversed}"
            );
            assert!(
                !shared(&relation, last, apart),
                "the control, apart: {reversed}"
            );
        }
    }

    /// **What escapes may be written by anyone.** A frame byte whose address
    /// is handed away holds anything after; one never handed away holds only
    /// what the function stored.
    #[test]
    fn what_escapes_may_be_written_by_anyone() {
        let read = |escapes: bool| {
            let (frame, read) = (1, 2);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: frame,
                    object: Object::Frame,
                    offset: -128,
                },
                Constraint::Load {
                    dst: read,
                    ptr: frame,
                },
            ];
            if escapes {
                constraints.push(Constraint::Escape { ptr: frame });
            }
            solve(&constraints, &AnalysisContext::new(MACHINE))
                .get(read)
                .contains(&UNKNOWN_LOC)
        };
        assert!(read(true));
        assert!(!read(false), "the control: kept to itself");
    }

    /// **A declared object is reached from its outermost first byte, and
    /// only from inside it.** An escape at `-16` into an array at `-24..-8`
    /// that lies in a record at `-32..0` lets the frame go from the record's
    /// first byte. An escape exactly at an object's end (`-16` of
    /// `-32..-16`) is outside it, and lets go from `-16` alone. An object
    /// nothing escapes into, or that is zero bytes long, lets nothing go.
    #[test]
    fn a_declared_object_reaches_from_its_outermost_first_byte() {
        let escaped = |objects: &[(i64, u64)], escape: Option<i64>, byte: Option<i64>| {
            let pointer = 1;
            let mut constraints: Vec<Constraint> = objects
                .iter()
                .map(|&(first, bytes)| Constraint::FrameObject {
                    first,
                    bytes,
                    ends: false,
                })
                .collect();
            if let Some(offset) = escape {
                constraints.push(Constraint::Points {
                    ptr: pointer,
                    object: Object::Frame,
                    offset,
                });
                constraints.push(Constraint::Escape { ptr: pointer });
            }
            solve(&constraints, &AnalysisContext::new(MACHINE)).has_escaped(Object::Frame, byte)
        };
        let nested = [(-32, 32), (-24, 16)];
        assert!(
            escaped(&nested, Some(-16), Some(-32)),
            "the record's first byte"
        );
        assert!(
            !escaped(&nested, Some(-16), Some(-33)),
            "nothing below the record"
        );
        let below = [(-32, 16)];
        assert!(
            !escaped(&below, Some(-16), Some(-17)),
            "an object ending at the escape keeps its bytes"
        );
        assert!(
            escaped(&below, Some(-16), Some(-16)),
            "the escape's own byte"
        );
        assert!(
            !escaped(&nested, None, None),
            "a declared object nothing escapes into"
        );
        assert!(
            !escaped(&[(-32, 0)], Some(-24), Some(-32)),
            "a zero-byte object is ignored"
        );
    }

    /// **A call's reach through an address it may keep bounds no escape.**
    /// nsis-x86's `sub_4b12` hands `GetDiskFreeSpaceW` four addresses of
    /// its frame, each of a four-byte count it writes, and the call may keep
    /// them: the reach declared each count an object that ended where the
    /// four bytes do, the escape of its address let those four go alone,
    /// and a load of `local_10` after the call read the store before it.
    /// What the call writes through an address bounds those bytes, not the
    /// object they lie in, which may run on: the escape lets the frame go
    /// from the count up. The control: with no reach stated, the same.
    #[test]
    fn a_reach_through_an_address_it_may_keep_bounds_no_escape() {
        let escaped = |touch: bool| {
            let pointer = 1;
            let mut constraints: Vec<Constraint> =
                [(-76, 28), (-36, 4), (-24, 4), (-20, 4), (-16, 4)]
                    .into_iter()
                    .map(|(first, bytes)| Constraint::FrameObject {
                        first,
                        bytes,
                        ends: false,
                    })
                    .collect();
            constraints.extend([
                Constraint::StackArguments {
                    first: 4,
                    bytes: 16,
                },
                Constraint::FrameFloor { first: -112 },
                Constraint::Points {
                    ptr: pointer,
                    object: Object::Frame,
                    offset: -16,
                },
            ]);
            if touch {
                constraints.push(Constraint::Touch {
                    ptr: pointer,
                    reached: Reached::From {
                        at: 0,
                        bytes: NonZeroU64::new(4),
                    },
                    reach: Reach {
                        writes: true,
                        reads: true,
                        keeps: false,
                    },
                });
            }
            constraints.push(Constraint::Escape { ptr: pointer });
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (-120..0)
                .filter(|&byte| relation.has_escaped(Object::Frame, Some(byte)))
                .collect::<Vec<i64>>()
        };
        let from_the_count: Vec<i64> = (-16..0).collect();
        assert_eq!(escaped(true), from_the_count, "the reach stated");
        assert_eq!(escaped(false), from_the_count, "the control: none stated");
    }

    /// **An escaped address into an object the host knows reaches that
    /// object and no byte past it.** Each case declares frame objects, lets
    /// an address at one byte escape, and reads back which bytes escaped
    /// ([`PointsTo::has_escaped`]) and which cells the escaped address
    /// reaches beside its own ([`PointsTo::region`]); the two answer alike:
    ///
    /// * into `-24..-8`, at `-20`: all of the object, its first byte below
    ///   the address included, not `-8` past its end nor `-25` below it, nor
    ///   the caller's bytes;
    /// * at `-40`, in no object below one, the lowest: every byte from `-40`
    ///   up, the object and the caller's bytes among them, and nothing
    ///   below, no object bounding the bytes there from below;
    /// * at `-32`, between `-48..-40` and `-24..-8`: from `-32` up to the
    ///   object above, the gap between the two no other object overlaps,
    ///   both objects kept;
    /// * at `-16`, the end of `-32..-16` and the first byte of `-16..-8`: the
    ///   second object alone; at `-8`, the end of the last: the gap from it
    ///   to the entry stack pointer, not the caller's bytes;
    /// * at `-16`, inside an array `-24..-8` in a record `-32..0`: the
    ///   record, its first byte to its end, and nothing past it;
    /// * through a pointer of no known object moved by an amount nothing
    ///   bounds: the frame is one cell, and all of it escapes (one moved
    ///   inside a known object stays in it:
    ///   `a_pointer_moved_anywhere_in_a_known_object_stays_in_it`);
    /// * into `-24..-8` at `-20`, where the object may run past its bytes:
    ///   from its first byte up, as before objects bounded an escape.
    ///
    /// The control is the rule before objects bounded an escape: with no
    /// object declared, every case escapes from its byte up.
    #[test]
    fn an_escape_into_a_known_object_reaches_it_and_nothing_past_it() {
        // The relation, and the cell the escaped address points at, with the
        // objects ending where they are declared to or not.
        let solved_with = |objects: &[(i64, u64)], ends: bool, at: i64, unbounded: bool| {
            let (pointer, moved) = (1, 2);
            let mut constraints: Vec<Constraint> = objects
                .iter()
                .map(|&(first, bytes)| Constraint::FrameObject { first, bytes, ends })
                .collect();
            // A cell at every eighth byte from -56 to the caller's 8, so a
            // region has cells to name.
            for (index, offset) in (-56..=8).step_by(8).enumerate() {
                constraints.push(Constraint::Points {
                    ptr: 100 + u32::try_from(index).unwrap(),
                    object: Object::Frame,
                    offset,
                });
            }
            constraints.push(Constraint::Points {
                ptr: pointer,
                object: Object::Frame,
                offset: at,
            });
            let escaping = if unbounded {
                constraints.push(Constraint::Offset {
                    dst: moved,
                    src: pointer,
                    by: Shift::Unknown,
                });
                moved
            } else {
                pointer
            };
            constraints.push(Constraint::Escape { ptr: escaping });
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            let cell = relation.get(escaping).iter().copied().next();
            (relation, cell)
        };
        let solved = |objects: &[(i64, u64)], at: i64, unbounded: bool| {
            solved_with(objects, true, at, unbounded)
        };
        // The bytes among `bytes` that escaped, those the escaped address's
        // region names, the frame's and the caller's above it, and whether it
        // names a caller's cell.
        let read = |objects: &[(i64, u64)], at: i64, bytes: &[i64]| {
            let (relation, cell) = solved(objects, at, false);
            let escaped: Vec<i64> = bytes
                .iter()
                .copied()
                .filter(|&byte| relation.has_escaped(Object::Frame, Some(byte)))
                .collect();
            let mut region: Vec<i64> = cell
                .map(|cell| relation.region(cell))
                .unwrap_or_default()
                .into_iter()
                .filter_map(|loc| match relation.cell(loc) {
                    Some((Object::Frame | Object::Caller, Some(offset))) => Some(offset),
                    _ => None,
                })
                .filter(|offset| bytes.contains(offset))
                .collect();
            region.sort_unstable();
            let caller = cell.is_some_and(|cell| {
                relation
                    .region(cell)
                    .into_iter()
                    .any(|loc| matches!(relation.cell(loc), Some((Object::Caller, _))))
            });
            (escaped, region, caller)
        };
        let bytes = [-56, -48, -40, -32, -24, -16, -8, 0];

        // Into an object: the object alone.
        let (escaped, region, caller) = read(&[(-24, 16)], -20, &[-25, -24, -16, -9, -8, 0]);
        assert_eq!(escaped, [-24, -16, -9], "into an object: what escaped");
        assert_eq!(region, [-24, -16], "into an object: the cells of all of it");
        assert!(!caller, "into an object: no caller's byte");
        let (escaped, region, caller) = read(&[(-24, 16)], -24, &bytes);
        assert_eq!(escaped, [-24, -16], "at an object's first byte");
        assert_eq!(
            region, escaped,
            "at an object's first byte: has_escaped and region agree"
        );
        assert!(!caller, "at an object's first byte: no caller's byte");

        // In no object: from the byte up.
        let (escaped, region, caller) = read(&[(-24, 16)], -40, &bytes);
        assert_eq!(escaped, [-40, -32, -24, -16, -8, 0], "below an object");
        assert_eq!(
            region, escaped,
            "below an object: has_escaped and region agree"
        );
        assert!(caller, "below an object: the caller's bytes");
        let (escaped, region, _) = read(&[(-48, 8), (-24, 16)], -32, &bytes);
        assert_eq!(escaped, [-32], "between objects: the gap from it up");
        assert_eq!(
            region, escaped,
            "between objects: has_escaped and region agree"
        );

        // An object's end belongs to the next object, or to none.
        let (escaped, region, caller) = read(&[(-32, 16), (-16, 8)], -16, &bytes);
        assert_eq!(
            escaped,
            [-16],
            "the end of one object, the first byte of the next"
        );
        assert_eq!(region, escaped, "at an end: has_escaped and region agree");
        assert!(!caller, "at an end: no caller's byte");
        let (escaped, region, caller) = read(&[(-32, 16), (-16, 8)], -8, &bytes);
        assert_eq!(escaped, [-8], "the end of the last object: the gap above");
        assert_eq!(
            region, escaped,
            "past the last: has_escaped and region agree"
        );
        assert!(!caller, "past the last: no caller's byte");

        // Nested objects: the outermost.
        let (escaped, _, caller) = read(&[(-32, 32), (-24, 16)], -16, &bytes);
        assert_eq!(
            escaped,
            [-32, -24, -16, -8],
            "an array in a record: the record"
        );
        assert!(!caller, "an array in a record: no caller's byte");
        let (escaped, region, _) = read(&[(-32, 32), (-24, 16)], -32, &bytes);
        assert_eq!(
            region, escaped,
            "a record's first byte: has_escaped and region agree"
        );

        // Moved by an amount nothing bounds where no object holds it: the
        // whole frame.
        let (relation, _) = solved(&[], -20, true);
        for byte in [-56, -24, -8, 0] {
            assert!(
                relation.has_escaped(Object::Frame, Some(byte)),
                "an unbounded move: byte {byte}"
            );
        }

        // An object that may run past its bytes: from its first byte up.
        let (relation, _) = solved_with(&[(-24, 16)], false, -20, false);
        let escaped: Vec<i64> = [-25, -24, -16, -8, 0]
            .into_iter()
            .filter(|&byte| relation.has_escaped(Object::Frame, Some(byte)))
            .collect();
        assert_eq!(escaped, [-24, -16, -8, 0], "an object of no known end");

        // The control: with no object declared, from the byte up.
        let (escaped, region, caller) = read(&[], -24, &bytes);
        assert_eq!(escaped, [-24, -16, -8, 0], "the control: no object");
        assert_eq!(region, escaped, "the control: has_escaped and region agree");
        assert!(caller, "the control: the caller's bytes");
    }

    /// **A call reaching from a byte of an object the host knows, as far as
    /// it says no end, writes that object and no byte past it.** A call
    /// handed the address of `-24`, in the object `-24..-8`, writes from it
    /// with no stated width; a word at `-16` in the object and one at `-8`
    /// past it each hold a table's address. The word in the object may then
    /// hold anything; the one past it keeps the table's address. Where the
    /// object may run past its bytes, as a record known by its touched
    /// members, nothing says where the call stops. The control: with no
    /// object known, the call writes from `-24` to the frame's end, both
    /// words with it.
    #[test]
    fn a_call_reaching_into_a_known_object_stops_at_its_end() {
        let read = |known: Option<bool>| {
            let (handed, inside, past, table, read_inside, read_past) = (1, 2, 3, 4, 5, 6);
            let mut constraints = Vec::new();
            if let Some(ends) = known {
                constraints.push(Constraint::FrameObject {
                    first: -24,
                    bytes: 16,
                    ends,
                });
            }
            constraints.extend([
                Constraint::Points {
                    ptr: handed,
                    object: Object::Frame,
                    offset: -24,
                },
                Constraint::Points {
                    ptr: inside,
                    object: Object::Frame,
                    offset: -16,
                },
                Constraint::Points {
                    ptr: past,
                    object: Object::Frame,
                    offset: -8,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: inside,
                    src: table,
                },
                Constraint::Store {
                    ptr: past,
                    src: table,
                },
                Constraint::Touch {
                    ptr: handed,
                    reached: Reached::From { at: 0, bytes: None },
                    reach: Reach {
                        writes: true,
                        reads: false,
                        keeps: false,
                    },
                },
                Constraint::Load {
                    dst: read_inside,
                    ptr: inside,
                },
                Constraint::Load {
                    dst: read_past,
                    ptr: past,
                },
            ]);
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                relation.get(read_inside).contains(&UNKNOWN_LOC),
                relation.get(read_past).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(
            read(Some(true)),
            (true, false),
            "the object, and nothing past it"
        );
        assert_eq!(
            read(Some(false)),
            (true, true),
            "an object that may run past its bytes: to the frame's end"
        );
        assert_eq!(read(None), (true, true), "the control: to the frame's end");
    }

    /// **An address of a record's member is one of the whole record.** The
    /// host knows bytes `-16..0` are one record; its first word, `s.a`,
    /// holds a table's address, and `&s.b` at `-8` escapes or is handed to a
    /// call that writes from it: the call may reach `s.a` too, as C's
    /// `container_of` does, so a load of it reads what the call may have
    /// left. The record is known before the escape or after it alike. The
    /// control: with no record known, `s.a` is a local of its own below the
    /// address and keeps the table's address.
    #[test]
    fn an_address_of_a_members_record_reaches_all_of_it() {
        let read = |known: bool, how: &str, record_first: bool| {
            let (first_word, member, table, read) = (1, 2, 3, 4);
            let reach = match how {
                "escape" => Constraint::Escape { ptr: member },
                _ => Constraint::Touch {
                    ptr: member,
                    reached: Reached::From {
                        at: 0,
                        bytes: NonZeroU64::new(8),
                    },
                    reach: Reach {
                        writes: true,
                        reads: false,
                        keeps: false,
                    },
                },
            };
            let mut constraints = vec![
                Constraint::Points {
                    ptr: first_word,
                    object: Object::Frame,
                    offset: -16,
                },
                Constraint::Points {
                    ptr: member,
                    object: Object::Frame,
                    offset: -8,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Width {
                    ptr: first_word,
                    bytes: Some(8),
                },
            ];
            let record = Constraint::FrameObject {
                first: -16,
                bytes: 16,
                ends: false,
            };
            match (known, record_first) {
                (false, _) => constraints.push(reach),
                (true, true) => constraints.extend([record, reach]),
                (true, false) => constraints.extend([reach, record]),
            }
            constraints.extend([
                Constraint::Store {
                    ptr: first_word,
                    src: table,
                },
                Constraint::Load {
                    dst: read,
                    ptr: first_word,
                },
            ]);
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            relation.get(read).contains(&UNKNOWN_LOC)
        };
        for how in ["escape", "touch"] {
            for record_first in [true, false] {
                assert!(
                    read(true, how, record_first),
                    "{how} of a member, record first: {record_first}"
                );
            }
            assert!(!read(false, how, true), "the control: {how} with no record");
        }
    }

    /// **An address into a word an access moves lets the whole word go.** A
    /// function keeps a table's address in the eight-byte cell at `-8` and
    /// hands `&cell + 4` to a call, or a call writes from there: the call
    /// reaches the cell's upper half, so a load of the whole cell reads what
    /// the call may have left. The escape or the call is seen before the
    /// access states the cell's width, or after it, alike. The control: an
    /// address just above the cell reaches none of it.
    #[test]
    fn an_address_into_an_accessed_word_reaches_all_of_it() {
        let read = |at: i64, how: &str, escape_first: bool| {
            let (spill, inside, table, read) = (1, 2, 3, 4);
            let reach = match how {
                "escape" => Constraint::Escape { ptr: inside },
                _ => Constraint::Touch {
                    ptr: inside,
                    reached: Reached::From {
                        at: 0,
                        bytes: NonZeroU64::new(4),
                    },
                    reach: Reach {
                        writes: true,
                        reads: false,
                        keeps: false,
                    },
                },
            };
            let mut constraints = vec![
                Constraint::Points {
                    ptr: spill,
                    object: Object::Frame,
                    offset: -8,
                },
                Constraint::Points {
                    ptr: inside,
                    object: Object::Frame,
                    offset: at,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
            ];
            let width = Constraint::Width {
                ptr: spill,
                bytes: Some(8),
            };
            if escape_first {
                constraints.extend([reach, width]);
            } else {
                constraints.extend([width, reach]);
            }
            constraints.extend([
                Constraint::Store {
                    ptr: spill,
                    src: table,
                },
                Constraint::Load {
                    dst: read,
                    ptr: spill,
                },
            ]);
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            relation.get(read).contains(&UNKNOWN_LOC)
        };
        for how in ["escape", "touch"] {
            for escape_first in [true, false] {
                assert!(
                    read(-4, how, escape_first),
                    "{how} into the word, first: {escape_first}"
                );
                assert!(
                    !read(0, how, escape_first),
                    "the control: {how} above the word, first: {escape_first}"
                );
            }
        }
    }

    /// **Of the frame, what escapes is the locals whose addresses do.** A
    /// shell routine keeps the global offset table's address in a frame
    /// byte (`-108`), hands its `jmploc` (`-80`) to `handler`, and anything may
    /// then write through what it reads back from the `jmploc`: the kept
    /// byte holds the table's address alone. The controls: a byte above the
    /// escaped local is part of what escapes, and so is every byte from a
    /// lower escape up.
    #[test]
    fn of_the_frame_what_escapes_is_the_locals_whose_addresses_do() {
        let read = |kept: i64, lowest: Option<i64>| {
            let (spill, local, table, read, anywhere, other, low) = (1, 2, 3, 4, 5, 6, 7);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: spill,
                    object: Object::Frame,
                    offset: kept,
                },
                Constraint::Points {
                    ptr: local,
                    object: Object::Frame,
                    offset: -80,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: spill,
                    src: table,
                },
                Constraint::Escape { ptr: local },
                Constraint::Load {
                    dst: anywhere,
                    ptr: local,
                },
                Constraint::Points {
                    ptr: other,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: anywhere,
                    src: other,
                },
                Constraint::Load {
                    dst: read,
                    ptr: spill,
                },
            ];
            if let Some(offset) = lowest {
                constraints.push(Constraint::Points {
                    ptr: low,
                    object: Object::Frame,
                    offset,
                });
                constraints.push(Constraint::Escape { ptr: low });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            let held = relation.get(read);
            !held.is_empty() && !held.contains(&UNKNOWN_LOC)
        };
        assert!(read(-108, None), "a byte below the escaped local is kept");
        assert!(!read(-68, None), "the control: a byte above it escaped");
        assert!(
            !read(-108, Some(-120)),
            "the control: a lower escape reaches it"
        );
    }

    /// **Escaped memory moved anywhere is anywhere.** A shell routine keeps
    /// a table's address in a frame byte (`-108`) below a local whose address
    /// escapes (`-80`), and a value it reads through a pointer that may be
    /// anywhere, which may be that local's address, is moved by an amount
    /// nothing bounds (a `ctype` lookup's index): it may point anywhere, and
    /// the kept byte still holds the table's address alone.
    #[test]
    fn escaped_memory_moved_anywhere_is_anywhere() {
        let (spill, local, table, read, anywhere, loaded, moved) = (1, 2, 3, 4, 5, 6, 7);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: spill,
                    object: Object::Frame,
                    offset: -108,
                },
                Constraint::Points {
                    ptr: local,
                    object: Object::Frame,
                    offset: -80,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x1_1224,
                },
                Constraint::Store {
                    ptr: spill,
                    src: table,
                },
                Constraint::Escape { ptr: local },
                Constraint::Store {
                    ptr: local,
                    src: local,
                },
                Constraint::Load {
                    dst: anywhere,
                    ptr: local,
                },
                Constraint::Load {
                    dst: loaded,
                    ptr: anywhere,
                },
                Constraint::Offset {
                    dst: moved,
                    src: loaded,
                    by: Shift::Unknown,
                },
                Constraint::Load {
                    dst: read,
                    ptr: spill,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(relation.get(moved).contains(&UNKNOWN_LOC));
        let held = relation.get(read);
        assert!(!held.is_empty() && !held.contains(&UNKNOWN_LOC));
    }

    /// **A block copy copies each byte's pointer to the byte as far on.** A
    /// table's address at byte 8 of a frame record, copied into an
    /// allocation at byte 64, is at its byte 72; its byte 64 holds nothing
    /// copied. A copy within one object to another place in it makes the
    /// object one cell (the frame here, copied onto itself 16 bytes on).
    #[test]
    fn a_block_copy_copies_each_bytes_pointer_as_far_on() {
        let (from, from_8, to, to_8, table, read, other) = (1, 2, 3, 4, 5, 6, 7);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: from,
                    object: Object::Frame,
                    offset: -128,
                },
                Constraint::Offset {
                    dst: from_8,
                    src: from,
                    by: Shift::Bytes(8),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: from_8,
                    src: table,
                },
                Constraint::Points {
                    ptr: to,
                    object: Object::Allocation(InstrId::from_raw(2).expect("nonzero")),
                    offset: 64,
                },
                Constraint::CopyCells { dst: to, src: from },
                Constraint::Offset {
                    dst: to_8,
                    src: to,
                    by: Shift::Bytes(8),
                },
                Constraint::Load {
                    dst: read,
                    ptr: to_8,
                },
                Constraint::Load {
                    dst: other,
                    ptr: to,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(
            cells_of(&relation, read),
            vec![Some((Object::Image, Some(0x1000)))]
        );
        assert!(
            relation.get(other).is_empty(),
            "nothing was copied to byte 64"
        );

        let (on, word, onto) = (8, 9, 10);
        let onto_itself = solve(
            &[
                Constraint::Points {
                    ptr: from,
                    object: Object::Frame,
                    offset: -128,
                },
                Constraint::Points {
                    ptr: word,
                    object: Object::Image,
                    offset: 0x2000,
                },
                Constraint::Store {
                    ptr: from,
                    src: word,
                },
                Constraint::Offset {
                    dst: on,
                    src: from,
                    by: Shift::Bytes(16),
                },
                Constraint::CopyCells { dst: on, src: from },
                Constraint::Load { dst: onto, ptr: on },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(
            onto_itself.exhaustion().is_none(),
            "the copy onto itself ends"
        );
        assert!(
            cells_of(&onto_itself, onto).contains(&Some((Object::Image, Some(0x2000)))),
            "the byte copied 16 bytes on holds what byte 0 did"
        );
    }

    /// The host's models for one test: what the call at each position does.
    #[derive(Debug)]
    struct Models(Vec<((usize, usize), LibraryModel)>);

    impl CallModels for Models {
        fn model(&self, block: usize, instruction: usize) -> Option<LibraryModel> {
            self.0
                .iter()
                .find(|(at, _)| *at == (block, instruction))
                .map(|(_, model)| *model)
        }
    }

    /// **A modelled call keeps what it is handed.** A record in the frame
    /// holds a table's address at its first byte and is then filled, as dash
    /// clears a `synstack` record with `memset`: a fill writes no pointer and
    /// keeps none of its arguments, so the record's first byte still holds
    /// the table's address and nothing else. The control: a call no model
    /// describes takes the record's address, which escapes, and its bytes may
    /// hold anything.
    /// A frame record that holds a table's address at its first byte and is
    /// then filled by the call at `(0, 3)`, and the value read back from its
    /// first byte.
    fn filled_record() -> (SsaFunction<MockTarget>, SsaVarId) {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let stack = ir.create_variable(VariableOrigin::Phi, 0, DefSite::entry(), MockType::Ptr);
        if let Some(variable) = ir.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let record = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let table = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let read = ptr_var(&mut ir, VariableOrigin::Local(2), 0, 4);
        let mut block = SsaBlock::with_capacity(0, 0, 6);
        block.add_instruction(instr(SsaOp::PtrAdd {
            dest: record,
            base: stack,
            index: None,
            stride: 1,
            offset: -16,
            result_type: MockType::Ptr,
        }));
        block.add_instruction(instr(SsaOp::Const {
            dest: table,
            value: ConstValue::Symbol(0x1000),
        }));
        block.add_instruction(instr(SsaOp::StoreIndirect {
            addr: record,
            value: table,
            value_type: MockType::Ptr,
            access: AccessQualifiers::FLAT,
        }));
        block.add_instruction(instr(SsaOp::from(CallData::new(
            None,
            Callee::Direct(7),
            vec![record],
        ))));
        block.add_instruction(instr(SsaOp::LoadIndirect {
            dest: read,
            addr: record,
            value_type: MockType::Ptr,
            access: AccessQualifiers::FLAT,
        }));
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();

        (ir, read)
    }

    #[test]
    fn a_modelled_call_keeps_what_it_is_handed() {
        let (ir, read) = filled_record();
        let fill = Models(vec![((0, 3), LibraryModel::Fill)]);
        let modelled = analyze_function(&ir, &AnalysisContext::new(MACHINE).with_models(&fill));
        assert_eq!(
            cells_of(&modelled, read.as_u32()),
            vec![Some((Object::Image, Some(0x1000)))]
        );
        let unmodelled = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        assert!(
            unmodelled.get(read.as_u32()).contains(&UNKNOWN_LOC),
            "the control: a call no model describes may write the record"
        );
    }

    /// **A model says nothing of what a call returns beside its result.** A
    /// fill's model describes the pointer it returns and the bytes it writes;
    /// a value the call returns beside that may point anywhere, as one no
    /// constraint names would read as pointing nowhere.
    #[test]
    fn a_modelled_calls_values_beside_its_result_point_anywhere() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let beside = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let mut block = SsaBlock::with_capacity(0, 0, 2);
        block.add_instruction(instr(SsaOp::from(
            CallData::new(None, Callee::Direct(7), vec![])
                .with_result(CallInputKey::new(2), beside),
        )));
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();
        let fill = Models(vec![((0, 0), LibraryModel::Fill)]);
        let modelled = analyze_function(&ir, &AnalysisContext::new(MACHINE).with_models(&fill));
        assert!(modelled.get(beside.as_u32()).contains(&UNKNOWN_LOC));
    }

    /// **A modelled call's result its model says nothing of points where an
    /// unmodeled call's does.** A call modelled as writing nothing returns a
    /// pointer: it may point into escaped memory, as an unmodeled call's
    /// result does, and an access through it reaches no byte of the frame
    /// whose address never left: returned where none had, it holds none of
    /// the frame's ([`PointsTo::frameless`]). With no constraint its set was
    /// empty, which placed the access anywhere. A length is a number and
    /// points at nothing, and an access through a number touches escaped
    /// memory alone as well ([`PointsTo::footprint`]).
    #[test]
    fn a_modelled_calls_unstated_result_points_where_an_unmodeled_one_does() {
        for (model, pointer) in [
            (LibraryModel::NoWrites, true),
            (LibraryModel::ReadsState, true),
            (LibraryModel::ReadsArguments, true),
            (
                LibraryModel::Length {
                    unit: StringUnit::Byte,
                    bound: None,
                },
                false,
            ),
        ] {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
            let result = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
            let mut block = SsaBlock::with_capacity(0, 0, 2);
            block.add_instruction(instr(SsaOp::from(CallData::new(
                Some(result),
                Callee::Direct(7),
                vec![],
            ))));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            let models = Models(vec![((0, 0), model)]);
            let modelled =
                analyze_function(&ir, &AnalysisContext::new(MACHINE).with_models(&models));
            let expected = if pointer {
                vec![UNKNOWN_LOC]
            } else {
                Vec::new()
            };
            assert_eq!(
                modelled
                    .get(result.as_u32())
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                expected,
                "{model:?}: a pointer points into escaped memory, a number nowhere"
            );
            assert_eq!(
                modelled.footprint(result, 0, Some(8), PointerSize::Bit64),
                Footprint::Placed {
                    spans: Vec::new(),
                    escaped: LetGo::Outside,
                    exposed: Exposure::Kept,
                },
                "{model:?}: an access through it touches escaped memory alone, the frame's none"
            );
        }
    }

    /// **A pointer a model returns without placing it points into what its
    /// arguments do.** `strchr(record, c)` returns a byte of `record` or
    /// null, and its model - a routine that only reads its arguments - says
    /// neither which argument nor which byte: the result may point anywhere
    /// in the frame record it is handed, and at memory the function lets go
    /// of. Read as pointing nowhere it would be a number, and a store through
    /// it would leave the record alone. The control: a length is a number.
    #[test]
    fn a_pointer_a_model_does_not_place_points_into_its_arguments() {
        let returned = |model: LibraryModel| {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
            let stack = ir.create_variable(VariableOrigin::Phi, 0, DefSite::entry(), MockType::Ptr);
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let record = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
            let result = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
            let mut block = SsaBlock::with_capacity(0, 0, 3);
            block.add_instruction(instr(SsaOp::PtrAdd {
                dest: record,
                base: stack,
                index: None,
                stride: 1,
                offset: -16,
                result_type: MockType::Ptr,
            }));
            block.add_instruction(instr(SsaOp::from(CallData::new(
                Some(result),
                Callee::Direct(7),
                vec![record],
            ))));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            let models = Models(vec![((0, 1), model)]);
            let relation =
                analyze_function(&ir, &AnalysisContext::new(MACHINE).with_models(&models));
            (
                cells_of(&relation, result.as_u32()),
                relation.get(result.as_u32()).contains(&UNKNOWN_LOC),
            )
        };
        let (cells, unknown) = returned(LibraryModel::ReadsArguments);
        assert!(
            cells.contains(&Some((Object::Frame, None))),
            "anywhere in the record: {cells:?}"
        );
        assert!(unknown, "or memory let go of");
        let (cells, unknown) = returned(LibraryModel::Length {
            unit: StringUnit::Byte,
            bound: None,
        });
        assert!(
            cells.is_empty() && !unknown,
            "the control: a length points nowhere"
        );
    }

    /// **The models a context states reach the points-to relation its
    /// analyses cache.** The record filled through a modelled fill keeps the
    /// table's address where the context carries the model
    /// ([`AnalysisContext::with_models`]), and may hold anything where it
    /// carries none.
    #[test]
    fn a_contexts_models_reach_the_cached_relation() {
        let (ir, read) = filled_record();
        let fill = Models(vec![((0, 3), LibraryModel::Fill)]);
        let context = AnalysisContext::new(MACHINE).with_models(&fill);
        assert_eq!(context.call_model(&ir, 0, 3), Some(LibraryModel::Fill));
        let modelled = FunctionAnalyses::new(&ir, &context);
        assert_eq!(
            cells_of(modelled.points_to(), read.as_u32()),
            vec![Some((Object::Image, Some(0x1000)))]
        );
        let plain = AnalysisContext::new(MACHINE);
        let unmodelled = FunctionAnalyses::new(&ir, &plain);
        assert!(
            unmodelled
                .points_to()
                .get(read.as_u32())
                .contains(&UNKNOWN_LOC)
        );
    }

    /// **An allocator delivering through a cell points no result at its
    /// block.** `posix_memalign(&p, 16, n)` returns a status and writes the
    /// block to `p`: its result points at nothing, and as a call no
    /// constraint states the store of, the cell it is handed may hold
    /// anything. The control: `malloc(n)`, which returns the block, points
    /// its result at the allocation.
    #[test]
    fn an_allocator_delivering_through_a_cell_points_no_result_at_its_block() {
        let build = || {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
            let stack = ir.create_variable(VariableOrigin::Phi, 0, DefSite::entry(), MockType::Ptr);
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let cell = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
            let result = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
            let mut block = SsaBlock::with_capacity(0, 0, 3);
            block.add_instruction(instr(SsaOp::PtrAdd {
                dest: cell,
                base: stack,
                index: None,
                stride: 1,
                offset: -16,
                result_type: MockType::Ptr,
            }));
            block.add_instruction(instr(SsaOp::from(CallData::new(
                Some(result),
                Callee::Direct(7),
                vec![cell],
            ))));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            (ir, result)
        };
        let allocation = |delivery| {
            LibraryModel::Allocate(Allocation {
                family: AllocatorFamily(1),
                size: Operand::Argument(2),
                count: None,
                alignment: None,
                zeroed: false,
                flags: None,
                delivery,
                requires: Conditions::NONE,
                fails_unless: Conditions::NONE,
                pages: None,
                protection: None,
                heap: None,
            })
        };
        let (ir, result) = build();
        let out = Models(vec![(
            (0, 1),
            allocation(Delivery::Out {
                out: 0,
                failure: 12,
            }),
        )]);
        let delivered = analyze_function(&ir, &AnalysisContext::new(MACHINE).with_models(&out));
        assert!(
            cells_of(&delivered, result.as_u32())
                .iter()
                .all(|cell| !matches!(cell, Some((Object::Allocation(_), _)))),
            "a status points at no block"
        );
        let returned = Models(vec![((0, 1), allocation(Delivery::Returned))]);
        let made = analyze_function(&ir, &AnalysisContext::new(MACHINE).with_models(&returned));
        assert!(
            cells_of(&made, result.as_u32())
                .iter()
                .any(|cell| matches!(cell, Some((Object::Allocation(_), _)))),
            "the control: a returned block is what the result points at"
        );
    }

    /// **An address stored to memory escapes, and so does a slot's.** Local
    /// 3's address is written to a static field and a call follows: the call
    /// can read the field and write through it, so it clobbers local 3's cell.
    /// The control drops the store: nothing hands the call the address, and
    /// the cell survives it.
    #[test]
    fn an_address_stored_to_memory_escapes_to_every_call() {
        let build = |store: bool| {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
            let address = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
            let mut block = SsaBlock::new(0);
            block.add_instruction(instr(SsaOp::LoadLocalAddr {
                dest: address,
                local_index: 3,
            }));
            if store {
                block.add_instruction(instr(SsaOp::StoreStaticField {
                    access: AccessQualifiers::FLAT,
                    field: 1,
                    value: address,
                }));
            }
            block.add_instruction(instr(SsaOp::from(CallData::new(
                None,
                Callee::Direct(7),
                Vec::new(),
            ))));
            ir.add_block(block);
            ir.recompute_uses();
            ir
        };
        let slot = AliasKey {
            base: AddressBase::Local(3),
            index: None,
            stride_bytes: 0,
            offset_bits: 0,
        };
        let stored = build(true);
        let points_to = analyze_function(&stored, &AnalysisContext::new(MACHINE));
        assert!(
            CallEscape::of(points_to, &stored).clobbers(&slot),
            "the call can reach local 3 through the field"
        );
        let kept = build(false);
        let points_to = analyze_function(&kept, &AnalysisContext::new(MACHINE));
        assert!(
            !CallEscape::of(points_to, &kept).clobbers(&slot),
            "control: nothing hands the call local 3's address"
        );
    }

    /// An implicit pointer reaches the same cells as an ordinary argument;
    /// the unpassed control remains private despite sharing the call's block.
    #[test]
    fn implicit_call_inputs_escape_and_unpassed_controls_remain_private() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let hidden = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let private = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let mut block = SsaBlock::new(0);
        block.add_instruction(instr(SsaOp::LoadLocalAddr {
            dest: hidden,
            local_index: 3,
        }));
        block.add_instruction(instr(SsaOp::LoadLocalAddr {
            dest: private,
            local_index: 4,
        }));
        block.add_instruction(instr(
            CallData::new(None, Callee::Direct(7), vec![])
                .with_implicit_input(CallInputKey::new(17), hidden)
                .into(),
        ));
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();
        let points_to = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let escape = CallEscape::of(points_to, &ir);
        assert!(escape.clobbers(&cell_of(hidden.as_u32())));
        assert!(!escape.clobbers(&cell_of(private.as_u32())));
    }

    /// **The stack position a call is made at is no address it is handed.**
    /// A call is handed frame byte `-8` as an implicit input, so the frame
    /// escapes from there up; it is made at frame byte `-32`
    /// ([`Target::call_stack_input`]), where its callee's stack begins,
    /// which escapes no byte of the frame below `-8`: for a call nothing
    /// describes and for one that states its effects alike.
    #[test]
    fn a_calls_stack_position_escapes_nothing() {
        for stated in [false, true] {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
            let stack = ir.create_variable(VariableOrigin::Phi, 0, DefSite::entry(), MockType::Ptr);
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let handed = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
            let position = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
            let mut block = SsaBlock::new(0);
            for (dest, offset) in [(handed, -8), (position, -32)] {
                block.add_instruction(instr(SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset,
                    result_type: MockType::Ptr,
                }));
            }
            let call = CallData::new(None, Callee::Direct(7), vec![])
                .with_implicit_input(CallInputKey::new(17), handed)
                .with_implicit_input(MOCK_CALL_STACK_INPUT, position);
            let call = if stated {
                call.with_effects(CallEffects {
                    memory: CallMemory::Only(vec![CallAccess {
                        location: CallLocation::Escaped,
                        access: AccessMode::Update,
                    }]),
                    ..CallEffects::unknown()
                })
            } else {
                call
            };
            block.add_instruction(instr(call.into()));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            let points_to = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            assert!(
                points_to.has_escaped(Object::Frame, Some(-8)),
                "stated {stated}: the handed byte"
            );
            assert!(
                !points_to.has_escaped(Object::Frame, Some(-32)),
                "stated {stated}: the stack position"
            );
            let escape = CallEscape::of(points_to, &ir);
            assert!(
                !escape.clobbers(&cell_of(position.as_u32())),
                "stated {stated}: no call reaches the stack position"
            );
        }
    }

    /// A cell as [`PointsTo::cell`] names it.
    type Cell = Option<(Object, Option<i64>)>;

    /// What the cells a solve reads back hold: whether `read` may be
    /// anything, and the cells it points at.
    fn holds(relation: &PointsTo, read: Loc) -> (bool, Vec<Cell>) {
        (
            relation.get(read).contains(&UNKNOWN_LOC),
            cells_of(relation, read)
                .into_iter()
                .filter(Option::is_some)
                .collect(),
        )
    }

    /// **A call reaches the bytes it states, and no others.** Frame bytes
    /// `-16` and `-8` each hold the image's `0x1000`; a call writes 4 bytes
    /// from byte `-16` and keeps nothing: byte `-16` may then hold anything,
    /// byte `-8` holds what it did, and no byte of the frame escaped. A cell
    /// named only after the call is reached all the same (byte `-14`, through
    /// a move the solve makes later). The control: a call reaching to the
    /// object's end reaches byte `-8` too.
    #[test]
    fn a_call_reaches_the_bytes_it_states_and_no_others() {
        let solved = |bytes: Option<NonZeroU64>| {
            let (frame, at8, value, inner) = (1, 2, 3, 4);
            let (read0, read8, read2) = (10, 11, 12);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: frame,
                        object: Object::Frame,
                        offset: -16,
                    },
                    Constraint::Points {
                        ptr: at8,
                        object: Object::Frame,
                        offset: -8,
                    },
                    Constraint::Points {
                        ptr: value,
                        object: Object::Image,
                        offset: 0x1000,
                    },
                    Constraint::Store {
                        ptr: frame,
                        src: value,
                    },
                    Constraint::Store {
                        ptr: at8,
                        src: value,
                    },
                    Constraint::Touch {
                        ptr: frame,
                        reached: Reached::From { at: 0, bytes },
                        reach: Reach {
                            writes: true,
                            reads: false,
                            keeps: false,
                        },
                    },
                    Constraint::Offset {
                        dst: inner,
                        src: frame,
                        by: Shift::Bytes(2),
                    },
                    Constraint::Load {
                        dst: read0,
                        ptr: frame,
                    },
                    Constraint::Load {
                        dst: read8,
                        ptr: at8,
                    },
                    Constraint::Load {
                        dst: read2,
                        ptr: inner,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            (
                relation.get(read0).contains(&UNKNOWN_LOC),
                relation.get(read8).contains(&UNKNOWN_LOC),
                relation.get(read2).contains(&UNKNOWN_LOC),
                relation.has_escaped(Object::Frame, Some(-16)),
            )
        };
        assert_eq!(solved(NonZeroU64::new(4)), (true, false, true, false));
        assert_eq!(
            solved(None),
            (true, true, true, false),
            "the control: to the object's end"
        );
    }

    /// **What a call reads escapes to it; what it keeps escapes from there
    /// up.** Frame byte `-32` holds the address of frame byte `-16`. A call
    /// that reads byte `-32` learns that address, so byte `-16` escapes; one
    /// that only writes it learns nothing. One that keeps what it reaches
    /// lets byte `-32` and everything above it escape, and one that keeps
    /// the whole frame lets every byte go, byte `-40` below it included.
    #[test]
    fn what_a_call_reads_escapes_and_what_it_keeps_escapes_from_there_up() {
        let solved = |at: Option<i64>, reach: Reach| {
            let (frame, local, read) = (1, 2, 3);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: frame,
                        object: Object::Frame,
                        offset: -32,
                    },
                    Constraint::Points {
                        ptr: local,
                        object: Object::Frame,
                        offset: -16,
                    },
                    Constraint::Store {
                        ptr: frame,
                        src: local,
                    },
                    Constraint::Touch {
                        ptr: frame,
                        reached: at.map_or(Reached::Object, |at| Reached::From {
                            at,
                            bytes: NonZeroU64::new(4),
                        }),
                        reach,
                    },
                    Constraint::Load {
                        dst: read,
                        ptr: frame,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            [-40, -32, -16].map(|byte| relation.has_escaped(Object::Frame, Some(byte)))
        };
        let reach = |writes, reads, keeps| Reach {
            writes,
            reads,
            keeps,
        };
        assert_eq!(
            solved(Some(0), reach(false, true, false)),
            [false, false, true]
        );
        assert_eq!(
            solved(Some(0), reach(true, false, false)),
            [false, false, false],
            "the control: a write learns nothing"
        );
        assert_eq!(
            solved(Some(0), reach(true, true, true)),
            [false, true, true]
        );
        assert_eq!(solved(None, reach(true, true, true)), [true, true, true]);
    }

    /// One function for the call-effect tests: a record at frame byte `-16`
    /// and a slot at `-8` each hold the image's `0x1000`, a call with
    /// `effects` is handed the record, and each is read back after it.
    ///
    /// Returns the function and the two values read back.
    fn handed_record(
        effects: CallEffects<MockTarget>,
    ) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId) {
        handed_counted_record(effects, None)
    }

    /// The count a call of [`handed_counted_record`] is handed.
    #[derive(Clone, Copy, Debug)]
    enum Count {
        /// The constant.
        Constant(i32),
        /// The number masks settle: a value the function is entered with,
        /// every bit of it cleared, and the number set into it.
        Settled(i32),
        /// A value the function is entered with, any number.
        Entered,
    }

    /// One block over the frame, built an instruction at a time: an address
    /// is the frame byte that far from the entry stack pointer, a value 64
    /// bits wide.
    struct FrameBlock {
        /// The function the block goes into.
        ir: SsaFunction<MockTarget>,
        /// The block.
        block: SsaBlock<MockTarget>,
        /// The entry stack pointer.
        stack: SsaVarId,
    }

    impl FrameBlock {
        /// An empty block, entered with the entry stack pointer.
        fn new() -> Self {
            let mut ir = SsaFunction::new(0, 4);
            let stack = ir.create_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            Self {
                ir,
                block: SsaBlock::new(0),
                stack,
            }
        }

        /// A value of `value_type` the next instruction defines.
        fn value(&mut self, value_type: MockType) -> SsaVarId {
            let at = self.block.instructions().len();
            self.ir.create_variable(
                VariableOrigin::Local(0),
                0,
                DefSite::instruction(0, at),
                value_type,
            )
        }

        /// Adds `op`.
        fn push(&mut self, op: SsaOp<MockTarget>) {
            self.block.add_instruction(instr(op));
        }

        /// The address of frame byte `offset`.
        fn at(&mut self, offset: i64) -> SsaVarId {
            let (dest, base) = (self.value(MockType::Ptr), self.stack);
            self.push(SsaOp::PtrAdd {
                dest,
                base,
                index: None,
                stride: 1,
                offset,
                result_type: MockType::Ptr,
            });
            dest
        }

        /// The constant `value`.
        fn constant(&mut self, value: i64) -> SsaVarId {
            let dest = self.value(MockType::I64);
            self.push(SsaOp::Const {
                dest,
                value: ConstValue::I64(value),
            });
            dest
        }

        /// The address of the image's byte `address`.
        fn symbol(&mut self, address: u32) -> SsaVarId {
            let dest = self.value(MockType::Ptr);
            self.push(SsaOp::Const {
                dest,
                value: ConstValue::Symbol(address),
            });
            dest
        }

        /// Stores the 8 bytes of `value` at `addr`.
        fn store(&mut self, addr: SsaVarId, value: SsaVarId) {
            self.push(SsaOp::StoreIndirect {
                addr,
                value,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            });
        }

        /// Loads 8 bytes from `addr`.
        fn load(&mut self, addr: SsaVarId) -> SsaVarId {
            let dest = self.value(MockType::I64);
            self.push(SsaOp::LoadIndirect {
                dest,
                addr,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            });
            dest
        }

        /// The relation of the function the block returns from.
        fn solve(mut self) -> Arc<PointsTo> {
            self.push(SsaOp::returns(None));
            self.ir.add_block(self.block);
            self.ir.recompute_uses();
            analyze_function(&self.ir, &AnalysisContext::new(MACHINE))
        }
    }

    /// Whether `value` may point at frame byte `offset`, by `relation`.
    fn points_at(relation: &PointsTo, value: SsaVarId, offset: i64) -> bool {
        relation
            .get(value.as_u32())
            .iter()
            .any(|&pointee| relation.cell(pointee) == Some((Object::Frame, Some(offset))))
    }

    /// Whether every pointee of `value` lies in frame bytes `first..=last`,
    /// by `relation`, and it has one.
    fn points_within(relation: &PointsTo, value: SsaVarId, first: i64, last: i64) -> bool {
        let pointees = relation.get(value.as_u32());
        !pointees.is_empty()
            && pointees.iter().all(|&pointee| {
                relation.cell_bytes(pointee).is_some_and(|(object, bytes)| {
                    object == Object::Frame
                        && bytes.is_some_and(|(low, high)| first <= low && high <= last)
                })
            })
    }

    /// **A store staging a call's stack argument states its word as no
    /// local's.** A function stages a call's argument at frame byte `-136`
    /// ([`InstructionRole::Argument`]) and works out a pointer from the
    /// buffer above it at `-128` moved by an amount nothing bounds: the
    /// frame bytes it may point at run from the buffer up, and take in no
    /// byte of the staged argument; nor do they a byte back from there, as a
    /// length worked out as `end - start - 1` is: an overrun of the buffer
    /// rather than a reach of the argument. The control: the same store with no role, and the moved
    /// pointer may point anywhere in the frame.
    #[test]
    fn a_store_staging_a_call_argument_states_its_word_as_no_locals() {
        // Whether the buffer's address moved by an amount nothing bounds, and
        // then `back` bytes down, points at no frame byte below the buffer.
        let within = |role: Option<InstructionRole>, back: i64| {
            let mut frame = FrameBlock::new();
            let (argument, buffer) = (frame.at(-136), frame.at(-128));
            let table = frame.symbol(0x1000);
            let (staged, amount) = (frame.load(table), frame.load(table));
            let mut staging = instr(SsaOp::StoreIndirect {
                addr: argument,
                value: staged,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            });
            if let Some(role) = role {
                staging.set_role(role);
            }
            frame.block.add_instruction(staging);
            let moved = frame.value(MockType::Ptr);
            frame.push(SsaOp::Sub {
                dest: moved,
                left: buffer,
                right: amount,
                flags: None,
            });
            let step = frame.constant(back);
            let stepped = frame.value(MockType::Ptr);
            frame.push(SsaOp::Sub {
                dest: stepped,
                left: moved,
                right: step,
                flags: None,
            });
            frame
                .solve()
                .frame_bytes(stepped)
                .is_some_and(|bytes| !bytes.is_empty() && bytes.iter().all(|first| *first >= -128))
        };
        let argument = Some(InstructionRole::Argument);
        assert!(within(argument, 0), "the staged word");
        assert!(within(argument, 1), "a byte back");
        assert!(!within(None, 0), "the control: a store with no role");
    }

    /// **A block copy moves its elements, each the bytes of a slot of its
    /// own.** A `rep movsq` of four elements from the image into frame byte
    /// `-56` writes
    /// what it copies to each of `-56`, `-48`, `-40` and `-32`, and the slots
    /// stay apart: the address stored to the slot at `-40` is not what the
    /// slot at `-48` holds. Without its size the copy would make every byte
    /// from `-56` to the entry stack pointer one cell.
    #[test]
    fn a_block_copy_moves_its_elements_each_a_cell_of_its_own() {
        let mut frame = FrameBlock::new();
        let (dest, counter, kept) = (frame.at(-56), frame.at(-48), frame.at(-40));
        let (source, pointer) = (frame.symbol(0x1000), frame.at(-120));
        frame.store(kept, pointer);
        let size = frame.constant(32);
        frame.push(SsaOp::CopyBlk {
            dest_addr: dest,
            src_addr: source,
            size,
            element_bytes: 8,
            backward: None,
            src_access: AccessQualifiers::FLAT,
            dest_access: AccessQualifiers::FLAT,
        });
        let (count, held) = (frame.load(counter), frame.load(kept));
        let relation = frame.solve();
        for (value, what) in [(count, "-48"), (held, "-40")] {
            assert!(
                relation.get(value.as_u32()).contains(&UNKNOWN_LOC),
                "the copy writes the slot at {what}"
            );
        }
        assert!(
            points_at(&relation, held, -120),
            "the slot at -40 holds the address"
        );
        assert!(
            !points_at(&relation, count, -120),
            "the slot at -48 holds nothing stored to the slot at -40"
        );
    }

    /// **A block copy walking down reaches the elements below its address.**
    /// With the direction flag set, a copy of four 8-byte elements from the
    /// image to frame byte `-24` writes its last element there and its first at `-48`: a
    /// read at `-48` sees it, and one at `-16`, above the copy, does not.
    #[test]
    fn a_block_copy_walking_down_reaches_below_its_address() {
        let mut frame = FrameBlock::new();
        let (last, below, above) = (frame.at(-24), frame.at(-48), frame.at(-16));
        let source = frame.symbol(0x1000);
        let (down, size) = (frame.constant(1), frame.constant(32));
        frame.push(SsaOp::CopyBlk {
            dest_addr: last,
            src_addr: source,
            size,
            element_bytes: 8,
            backward: Some(down),
            src_access: AccessQualifiers::FLAT,
            dest_access: AccessQualifiers::FLAT,
        });
        let (first, past) = (frame.load(below), frame.load(above));
        let relation = frame.solve();
        assert!(
            relation.get(first.as_u32()).contains(&UNKNOWN_LOC),
            "the copy writes its first element, at -48"
        );
        assert!(
            !relation.get(past.as_u32()).contains(&UNKNOWN_LOC),
            "the copy writes nothing at -16"
        );
    }

    /// **A scan and a block read step their address through the block.** A
    /// `repne scasb` of 16 bytes and a `rep lodsq` of two elements from the
    /// buffer at frame byte `-64` each stop at an address in the buffer or
    /// just past it, which is no byte the buffer holds; the block read keeps
    /// the last element it read, the address stored there.
    #[test]
    fn a_scan_and_a_block_read_step_their_address_through_the_block() {
        let mut frame = FrameBlock::new();
        let (buffer, elsewhere) = (frame.at(-64), frame.at(-120));
        frame.store(buffer, elsewhere);
        let (scanned, value) = (frame.constant(16), frame.constant(0));
        let [remaining, next, flags] =
            [MockType::I64, MockType::Ptr, MockType::I64].map(|value_type| frame.value(value_type));
        frame.push(SsaOp::ScanBlk {
            remaining,
            next,
            flags,
            address: buffer,
            value,
            count: scanned,
            flags_in: None,
            backward: None,
            element_bytes: 1,
            while_equal: false,
            access: AccessQualifiers::FLAT,
        });
        let read = frame.constant(2);
        let [element, after] =
            [MockType::I64, MockType::Ptr].map(|value_type| frame.value(value_type));
        frame.push(SsaOp::LoadBlk {
            value: element,
            next: after,
            address: buffer,
            count: read,
            value_in: None,
            backward: None,
            element_bytes: 8,
            access: AccessQualifiers::FLAT,
        });
        let relation = frame.solve();
        assert!(
            points_within(&relation, next, -64, -48),
            "the scan stops in the buffer"
        );
        assert!(
            points_within(&relation, after, -64, -48),
            "so does the block read"
        );
        assert!(points_at(&relation, element, -120), "the element read");
        for (value, what) in [(remaining, "the count left"), (flags, "the flags")] {
            assert!(
                !points_at(&relation, value, -120),
                "{what} is no byte the scan read"
            );
        }
    }

    /// **A value below the least address any object lies at points at
    /// nothing.** A frame address masked with `0xff` is a number below
    /// 64 KiB: it points into no frame byte, so arithmetic on it moves none.
    /// The controls: the address kept in a slot and read back as a word, and
    /// the address aligned with `-16`, still point into the frame.
    #[test]
    fn a_value_below_the_address_floor_points_at_nothing() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let stack = ir.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ir.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let local = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let slot = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let word = ptr_var(&mut ir, VariableOrigin::Local(2), 0, 3);
        let [low, align, masked, aligned] =
            [4, 5, 6, 7].map(|at| ptr_var(&mut ir, VariableOrigin::Local(4), 0, at));
        let mut block = SsaBlock::with_capacity(0, 0, 10);
        for (dest, offset) in [(local, -16), (slot, -32)] {
            block.add_instruction(instr(SsaOp::PtrAdd {
                dest,
                base: stack,
                index: None,
                stride: 1,
                offset,
                result_type: MockType::Ptr,
            }));
        }
        block.add_instruction(instr(SsaOp::StoreIndirect {
            addr: slot,
            value: local,
            value_type: MockType::I64,
            access: AccessQualifiers::FLAT,
        }));
        block.add_instruction(instr(SsaOp::LoadIndirect {
            dest: word,
            addr: slot,
            value_type: MockType::I64,
            access: AccessQualifiers::FLAT,
        }));
        for (dest, value) in [(low, 0xff), (align, -16)] {
            block.add_instruction(instr(SsaOp::Const {
                dest,
                value: ConstValue::I64(value),
            }));
        }
        for (dest, mask) in [(masked, low), (aligned, align)] {
            block.add_instruction(instr(SsaOp::And {
                dest,
                left: local,
                right: mask,
                flags: None,
            }));
        }
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();
        let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let framed = |value: SsaVarId| {
            relation.get(value.as_u32()).iter().any(|&pointee| {
                relation
                    .cell(pointee)
                    .is_some_and(|(object, _)| object == Object::Frame)
            })
        };
        assert!(!framed(masked), "an address masked below 64 KiB");
        assert!(framed(word), "the control: the word read back");
        assert!(framed(aligned), "the control: an aligned address");
    }

    /// **A value narrower than a pointer carries the bytes it was read
    /// from.** A frame address kept in the slot at `-32` is copied to the
    /// slot at `-64` a part at a time, at 8, 16 and 32 bits: the word read
    /// back from the copy points into the frame, as one joined from the
    /// first two parts at the width of a pointer does, and a call handed the
    /// first part lets the frame's bytes escape. The controls: a number kept
    /// in the slot and copied the same way leaves the copy holding no
    /// pointer, not one that may be any, and handing a part of it to the call
    /// lets no frame byte escape.
    #[test]
    fn a_value_narrower_than_a_pointer_carries_the_bytes_it_was_read_from() {
        let build = |part_type: MockType, parts: i64, address: bool| {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
            let stack = ir.create_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let kept = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
            let mut block = SsaBlock::new(0);
            if address {
                block.add_instruction(instr(SsaOp::PtrAdd {
                    dest: kept,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset: -16,
                    result_type: MockType::Ptr,
                }));
            } else {
                block.add_instruction(instr(SsaOp::Const {
                    dest: kept,
                    value: ConstValue::I64(7),
                }));
            }
            let slot = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
            let copy = ptr_var(&mut ir, VariableOrigin::Local(2), 0, 2);
            for (dest, offset) in [(slot, -32), (copy, -64)] {
                block.add_instruction(instr(SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset,
                    result_type: MockType::Ptr,
                }));
            }
            block.add_instruction(instr(SsaOp::StoreIndirect {
                addr: slot,
                value: kept,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            }));
            let width = 8 / parts;
            let mut read = Vec::new();
            for part in 0..parts {
                let at = 3 + usize::try_from(part).expect("a part") * 4;
                let [from, to] = [(slot, at), (copy, at + 1)].map(|(base, def)| {
                    let address = ptr_var(&mut ir, VariableOrigin::Local(3), 0, def);
                    block.add_instruction(instr(SsaOp::PtrAdd {
                        dest: address,
                        base,
                        index: None,
                        stride: 1,
                        offset: part * width,
                        result_type: MockType::Ptr,
                    }));
                    address
                });
                let value = ir.create_variable(
                    VariableOrigin::Local(4),
                    0,
                    DefSite::instruction(0, at + 2),
                    part_type,
                );
                block.add_instruction(instr(SsaOp::LoadIndirect {
                    dest: value,
                    addr: from,
                    value_type: part_type,
                    access: AccessQualifiers::FLAT,
                }));
                block.add_instruction(instr(SsaOp::StoreIndirect {
                    addr: to,
                    value,
                    value_type: part_type,
                    access: AccessQualifiers::FLAT,
                }));
                read.push(value);
            }
            let word = ptr_var(&mut ir, VariableOrigin::Local(5), 0, 100);
            block.add_instruction(instr(SsaOp::LoadIndirect {
                dest: word,
                addr: copy,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            }));
            let joined = ptr_var(&mut ir, VariableOrigin::Local(6), 0, 101);
            block.add_instruction(instr(SsaOp::Or {
                dest: joined,
                left: read[0],
                right: read[1],
                flags: None,
            }));
            block.add_instruction(instr(SsaOp::from(CallData::new(
                None,
                Callee::Direct(7),
                vec![read[0]],
            ))));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            let framed = |value: SsaVarId| {
                relation.get(value.as_u32()).iter().any(|&pointee| {
                    relation
                        .cell(pointee)
                        .is_some_and(|(object, _)| object == Object::Frame)
                })
            };
            let held: Vec<Loc> = relation.get(word.as_u32()).iter().copied().collect();
            (
                framed(word),
                framed(joined),
                held,
                relation.has_escaped(Object::Frame, Some(-16)),
            )
        };
        for (part_type, parts) in [(MockType::U8, 8), (MockType::U16, 4), (MockType::U32, 2)] {
            let (word, joined, _, escaped) = build(part_type, parts, true);
            assert!(word, "{part_type}: the word read back from the copy");
            assert!(joined, "{part_type}: the parts joined at pointer width");
            assert!(escaped, "{part_type}: a part handed to a call");
            let (word, joined, held, escaped) = build(part_type, parts, false);
            assert!(
                !word && !joined,
                "{part_type}: the control: a number copied"
            );
            assert!(
                held.is_empty(),
                "{part_type}: the control: the copy holds no pointer, not any: {held:?}"
            );
            assert!(
                !escaped,
                "{part_type}: the control: a part of a number handed on"
            );
        }
    }

    /// **Arithmetic narrower than an address computes none.** A 64-bit
    /// target stores the address of the frame byte `-64` in the slot at `-8`
    /// and reads its low 32 bits back: that half still carries the address,
    /// as a pointer copied in two halves does. Stepped on by 32 at 32 bits,
    /// a count's `n + 32`, it is no address. The control: read and stepped
    /// at 64 bits, it is the frame byte 32 on.
    #[test]
    fn arithmetic_narrower_than_an_address_computes_none() {
        let read = |width: MockType| {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 8);
            let types = [
                MockType::I64,
                MockType::I64,
                MockType::I64,
                width,
                width,
                width,
            ];
            let [stack, buffer, slot, half, step, stepped] = [0, 1, 2, 3, 4, 5].map(|index| {
                ir.create_variable(
                    if index == 0 {
                        VariableOrigin::EntryLiveIn
                    } else {
                        VariableOrigin::Local(index)
                    },
                    0,
                    if index == 0 {
                        DefSite::entry()
                    } else {
                        DefSite::instruction(0, index as usize)
                    },
                    types[index as usize],
                )
            });
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let mut block = SsaBlock::with_capacity(0, 0, 8);
            for (dest, offset) in [(buffer, -64), (slot, -8)] {
                block.add_instruction(instr(SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset,
                    result_type: MockType::I64,
                }));
            }
            block.add_instruction(instr(SsaOp::StoreIndirect {
                addr: slot,
                value: buffer,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            }));
            let half_type = ir.variable(half).map(|variable| *variable.var_type());
            block.add_instruction(instr(SsaOp::LoadIndirect {
                dest: half,
                addr: slot,
                value_type: half_type.unwrap_or(MockType::I64),
                access: AccessQualifiers::FLAT,
            }));
            block.add_instruction(instr(SsaOp::Const {
                dest: step,
                value: ConstValue::I32(32),
            }));
            block.add_instruction(instr(SsaOp::Add {
                dest: stepped,
                left: half,
                right: step,
                flags: None,
            }));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            let bytes = |value: SsaVarId| {
                relation
                    .get(value.as_u32())
                    .iter()
                    .map(|&pointee| relation.cell_bytes(pointee))
                    .collect::<Vec<_>>()
            };
            (bytes(half), bytes(stepped))
        };
        assert_eq!(
            read(MockType::I32),
            (vec![Some((Object::Frame, Some((-64, -64))))], vec![]),
            "the half carries it, the step computes none"
        );
        assert_eq!(
            read(MockType::I64).1,
            vec![Some((Object::Frame, Some((-32, -32))))],
            "the control: at 64 bits, the byte 32 on"
        );
    }

    /// **The entry stack pointer aligned is the bytes just below it.** A
    /// prologue rounds the stack pointer down to a multiple of 16 and
    /// addresses its locals from there: the aligned pointer is any of the
    /// sixteen bytes up to the entry stack pointer's, the caller's first
    /// among them, and a local `32` below it any of the sixteen `32` lower,
    /// the frame's bytes staying cells of their own. A store through that local leaves a register save at `-4`
    /// as it was. At 64 bits the mask is `-16`; at 32 bits, the unsigned
    /// `0xffff_fff0` the operand carries. The control: a mask clearing bits
    /// that are no alignment (`-24`) moves the pointer anywhere in the
    /// frame, which is one cell then, and the save holds what was stored.
    #[test]
    fn the_entry_stack_pointer_aligned_is_the_bytes_just_below_it() {
        let relation = |width: MockType, mask: ConstValue<MockTarget>| {
            // A 32-bit stack pointer is a 32-bit target's, whose addresses
            // are 32 bits wide.
            let mut machine = MACHINE;
            if width == MockType::Ptr32 {
                machine.ptr_size = PointerSize::Bit32;
            }
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 8);
            let [stack, mask_value, aligned, local, save, other, read] =
                [0, 1, 2, 3, 4, 5, 6].map(|index| {
                    ir.create_variable(
                        if index == 0 {
                            VariableOrigin::EntryLiveIn
                        } else {
                            VariableOrigin::Local(index)
                        },
                        0,
                        if index == 0 {
                            DefSite::entry()
                        } else {
                            DefSite::instruction(0, index as usize)
                        },
                        width,
                    )
                });
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let mut block = SsaBlock::with_capacity(0, 0, 8);
            block.add_instruction(instr(SsaOp::Const {
                dest: mask_value,
                value: mask,
            }));
            block.add_instruction(instr(SsaOp::And {
                dest: aligned,
                left: stack,
                right: mask_value,
                flags: None,
            }));
            for (dest, base, offset) in [
                (local, aligned, -32),
                (save, stack, -4),
                (other, stack, -64),
            ] {
                block.add_instruction(instr(SsaOp::PtrAdd {
                    dest,
                    base,
                    index: None,
                    stride: 1,
                    offset,
                    result_type: width,
                }));
            }
            block.add_instruction(instr(SsaOp::StoreIndirect {
                addr: local,
                value: other,
                value_type: width,
                access: AccessQualifiers::FLAT,
            }));
            block.add_instruction(instr(SsaOp::LoadIndirect {
                dest: read,
                addr: save,
                value_type: width,
                access: AccessQualifiers::FLAT,
            }));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            let relation = analyze_function(&ir, &AnalysisContext::new(machine));
            let bytes = |value: SsaVarId| {
                relation
                    .get(value.as_u32())
                    .iter()
                    .map(|&pointee| relation.cell_bytes(pointee))
                    .collect::<Vec<_>>()
            };
            let saved = relation
                .get(read.as_u32())
                .iter()
                .any(|pointee| relation.get(other.as_u32()).contains(pointee));
            (bytes(aligned), bytes(local), saved)
        };
        for (width, mask) in [
            (MockType::I64, ConstValue::I64(-16)),
            (MockType::Ptr32, ConstValue::U32(0xffff_fff0)),
        ] {
            let (aligned, local, saved) = relation(width, mask);
            assert_eq!(
                aligned,
                [
                    Some((Object::Caller, Some((0, 0)))),
                    Some((Object::Frame, Some((-15, -1))))
                ],
                "{width:?}"
            );
            let mut placed: Vec<(i64, i64)> = local
                .iter()
                .map(|cell| match cell {
                    Some((Object::Frame, Some(bytes))) => *bytes,
                    other => panic!("a cell of the frame's bytes: {other:?} ({width:?})"),
                })
                .collect();
            placed.sort_unstable();
            assert!(
                placed.first().is_some_and(|&(first, _)| first == -47)
                    && placed.last().is_some_and(|&(_, last)| last == -32)
                    && placed
                        .windows(2)
                        .all(|pair| pair[0].1.checked_add(1) == Some(pair[1].0)),
                "the sixteen bytes 32 lower: {placed:?} ({width:?})"
            );
            assert!(!saved, "the save keeps what it held: {width:?}");
        }
        let (_, local, saved) = relation(MockType::I64, ConstValue::I64(-24));
        assert_eq!(
            local,
            [Some((Object::Frame, None))],
            "the control: the frame as one cell"
        );
        assert!(saved, "the control: the save holds what was stored");
    }

    /// **A byte moved by an amount nothing bounds is decided once its
    /// escape is known.** A local at `-16` moved anywhere in it, whose
    /// address escapes only at the end of a chain of copies the solve reaches
    /// after the move: the moved pointer may be any byte the escape reaches,
    /// the local's and the frame's above it, still the stack's and nowhere
    /// else, and the frame below the local stays the function's own,
    /// whichever the solve reaches first. The control: a local that never
    /// escapes moved anywhere is the frame as one cell.
    #[test]
    fn a_byte_moved_anywhere_is_decided_once_its_escape_is_known() {
        let (stack, local, walked) = (1, 2, 3);
        let relation = |escapes: bool, escape_first: bool| {
            let mut constraints = vec![
                Constraint::Points {
                    ptr: stack,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: local,
                    src: stack,
                    by: Shift::Bytes(-16),
                },
            ];
            let mut chain = vec![
                Constraint::Copy { dst: 4, src: local },
                Constraint::Copy { dst: 5, src: 4 },
                Constraint::Copy { dst: 6, src: 5 },
            ];
            if escapes {
                chain.push(Constraint::Escape { ptr: 6 });
            }
            let moved = Constraint::Offset {
                dst: walked,
                src: local,
                by: Shift::Unknown,
            };
            if escape_first {
                constraints.extend(chain);
                constraints.push(moved);
            } else {
                constraints.push(moved);
                constraints.extend(chain);
            }
            solve(&constraints, &AnalysisContext::new(MACHINE))
        };
        for escape_first in [false, true] {
            let escaped = relation(true, escape_first);
            assert_eq!(
                escaped
                    .get(walked)
                    .iter()
                    .map(|&pointee| escaped.cell_bytes(pointee))
                    .collect::<Vec<_>>(),
                [Some((Object::Frame, Some((-16, -1))))],
                "the moved pointer is the bytes the escape reaches: {escape_first}"
            );
            assert!(
                !escaped.has_escaped(Object::Frame, Some(-32)),
                "the frame below the local is its own: {escape_first}"
            );
            assert!(
                escaped.has_escaped(Object::Frame, Some(-16)),
                "the local escaped: {escape_first}"
            );
        }
        let kept = relation(false, false);
        assert_eq!(
            kept.get(walked)
                .iter()
                .map(|&pointee| kept.cell(pointee))
                .collect::<Vec<_>>(),
            [Some((Object::Frame, None))],
            "the control: the frame as one cell"
        );
    }

    /// **A solved relation answers every set as the solve grew it.** The
    /// flat table holds each location's pointees ascending and nothing for a
    /// location without one, an empty set included; and the view's
    /// membership and disjointness agree with the sets themselves over every
    /// pair of a family of sets that meet, nest, interleave and miss.
    #[test]
    fn a_solved_relation_answers_every_set_as_the_solve_grew_it() {
        let family: Vec<BTreeSet<Loc>> = vec![
            BTreeSet::new(),
            BTreeSet::from([3]),
            BTreeSet::from([1, 3, 5]),
            BTreeSet::from([2, 4, 6]),
            BTreeSet::from([5, 6, 7, 8]),
            BTreeSet::from([0, 9]),
            BTreeSet::from([UNKNOWN_LOC, 4]),
        ];
        let sets: BTreeMap<Loc, BTreeSet<Loc>> = family
            .iter()
            .enumerate()
            .map(|(at, set)| (u32::try_from(at * 7).expect("small") + 100, set.clone()))
            .collect();
        let table = PointeeTable::from(
            sets.iter()
                .map(|(&loc, set)| (loc, set.iter().copied().collect::<FxHashSet<Loc>>()))
                .collect::<FxHashMap<Loc, FxHashSet<Loc>>>(),
        );
        assert_eq!(
            table.locs.len(),
            family.len() - 1,
            "the empty set is left out"
        );
        for (loc, set) in &sets {
            let held = table.get(*loc);
            assert_eq!(held.as_slice(), set.iter().copied().collect::<Vec<_>>());
            assert_eq!(held.len(), set.len());
            assert_eq!(held.first(), set.first());
        }
        assert!(
            table.get(99).is_empty(),
            "a location the solve never reached"
        );
        assert_eq!(
            table.iter().map(|(loc, _)| loc).collect::<Vec<_>>(),
            sets.iter()
                .filter(|(_, set)| !set.is_empty())
                .map(|(loc, _)| *loc)
                .collect::<Vec<_>>()
        );
        for (a, left) in &sets {
            for (b, right) in &sets {
                assert_eq!(
                    table.get(*a).is_disjoint(table.get(*b)),
                    left.is_disjoint(right),
                    "{left:?} against {right:?}"
                );
            }
            for loc in 0..12 {
                assert_eq!(table.get(*a).contains(&loc), left.contains(&loc));
            }
        }
    }

    /// **A collapsed object is one cell to every pointer into it.** A slot
    /// 16 bytes below the entry stack pointer, and the entry stack pointer
    /// moved by an amount nothing bounds (`sp - n`, [`Shift::Allocating`]),
    /// which makes the frame one cell: whichever the solve names first, the slot's pointer
    /// points at the frame's one cell and names no byte of it, the aligned
    /// pointer's cell. Named first and left naming its byte, the slot read
    /// as an object apart from the aligned pointer's.
    #[test]
    fn a_collapsed_object_is_one_cell_to_every_pointer_into_it() {
        let (stack, slot, aligned) = (1, 2, 3);
        for slot_first in [true, false] {
            let named = Constraint::Offset {
                dst: slot,
                src: stack,
                by: Shift::Bytes(-16),
            };
            let moved = Constraint::Offset {
                dst: aligned,
                src: stack,
                by: Shift::Allocating,
            };
            let mut constraints = vec![Constraint::Points {
                ptr: stack,
                object: Object::Frame,
                offset: 0,
            }];
            if slot_first {
                constraints.extend([named, moved]);
            } else {
                constraints.extend([moved, named]);
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            let cells = |loc: Loc| {
                relation
                    .get(loc)
                    .iter()
                    .map(|&pointee| relation.cell(pointee))
                    .collect::<BTreeSet<_>>()
            };
            assert_eq!(
                cells(slot),
                BTreeSet::from([Some((Object::Frame, None))]),
                "the slot's pointer, named first: {slot_first}"
            );
            assert!(
                shared(&relation, slot, aligned),
                "one cell, the slot named first: {slot_first}"
            );
        }
    }

    /// **A collapsed object costs one set, not one per byte.** Each of 48
    /// slots of the frame holds an address of its own, and the entry stack
    /// pointer moved by an amount nothing bounds makes the frame one cell,
    /// which a load through the moved pointer reads every address from,
    /// within eight steps a constraint. The control: each slot's cell kept
    /// holding what the frame's one cell does through a copy edge each way
    /// takes every address to every slot, and each back, past the budget.
    #[test]
    fn a_collapsed_object_costs_one_set_not_one_per_byte() {
        let slots: u32 = 48;
        let (stack, moved, read) = (1, 2, 3);
        let mut constraints = vec![Constraint::Points {
            ptr: stack,
            object: Object::Frame,
            offset: 0,
        }];
        for index in 0..slots {
            let (slot, address) = (100 + index, 200 + index);
            constraints.extend([
                Constraint::Offset {
                    dst: slot,
                    src: stack,
                    by: Shift::Bytes(-8 * i64::from(index + 1)),
                },
                Constraint::AddressOf {
                    ptr: address,
                    target: 1000 + index,
                },
                Constraint::Store {
                    ptr: slot,
                    src: address,
                },
            ]);
        }
        constraints.extend([
            Constraint::Offset {
                dst: moved,
                src: stack,
                by: Shift::Allocating,
            },
            Constraint::Load {
                dst: read,
                ptr: moved,
            },
        ]);
        let budget = WorkBudget::DEFAULT.with_limit(Budget::PointsToStepsPerConstraint, 8);
        let relation = solve(
            &constraints,
            &AnalysisContext::new(MACHINE).with_budget(budget),
        );
        assert!(
            relation.unfinished().is_none(),
            "{:?}",
            relation.unfinished()
        );
        assert_eq!(
            relation.get(read).iter().copied().collect::<BTreeSet<_>>(),
            (0..slots).map(|index| 1000 + index).collect(),
        );
    }

    /// An access of `bytes` through `pointer`, `displacement` bytes past
    /// where it points.
    fn access(pointer: Loc, displacement: i64, bytes: u32) -> IndirectLocation {
        IndirectLocation::new(
            SsaVarId::from(pointer),
            None,
            0,
            displacement.saturating_mul(8),
            Some(bytes.saturating_mul(8)),
            None,
            PointerSize::Bit64,
        )
    }

    /// **A pointer at any of several bytes reaches the cells among them.**
    /// The entry stack pointer rounded down to 16 is any of the sixteen bytes
    /// up to it, a cell of its own, and a word 8 below it any of the bytes
    /// from `-23` to `-8`: a word at `-16` named off the entry stack pointer
    /// is another cell, yet the two accesses may write one byte. The control:
    /// a word at `-64` lies below every byte the aligned access may touch.
    #[test]
    fn a_pointer_at_any_of_several_bytes_reaches_the_cells_among_them() {
        let (stack, aligned, slot) = (1, 2, 3);
        let overlaps = |at: i64| {
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: stack,
                        object: Object::Frame,
                        offset: 0,
                    },
                    Constraint::Offset {
                        dst: aligned,
                        src: stack,
                        by: Shift::Aligned(16),
                    },
                    Constraint::Offset {
                        dst: slot,
                        src: stack,
                        by: Shift::Bytes(at),
                    },
                    Constraint::Width {
                        ptr: slot,
                        bytes: Some(8),
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            assert!(
                !shared(&relation, aligned, slot),
                "two cells, the slot at {at}"
            );
            relation.may_overlap(&access(aligned, -8, 8), &access(slot, 0, 8))
        };
        assert!(overlaps(-16), "the word among the aligned bytes");
        assert!(!overlaps(-64), "the control: a word below them");
    }

    /// **Accesses to whole objects meet only in one object.** Pointers at
    /// two locals, `&local100` and `&local200`, name two objects of no
    /// bytes; a third at `&local100` names the first's; a fourth points at
    /// a frame byte. Accesses at any displacement off the first two are
    /// apart, the first and third meet, and none through a local meets the
    /// frame's. The control: a pointer at the local or the frame byte names
    /// no one kind, and may meet the frame byte's.
    #[test]
    fn accesses_to_whole_objects_meet_only_in_one_object() {
        let (first, second, same, frame, either, stack) = (1, 2, 3, 4, 5, 6);
        let relation = solve(
            &[
                Constraint::AddressOf {
                    ptr: first,
                    target: 100,
                },
                Constraint::AddressOf {
                    ptr: second,
                    target: 200,
                },
                Constraint::AddressOf {
                    ptr: same,
                    target: 100,
                },
                Constraint::Points {
                    ptr: stack,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: frame,
                    src: stack,
                    by: Shift::Bytes(-8),
                },
                Constraint::Width {
                    ptr: frame,
                    bytes: Some(8),
                },
                Constraint::Copy {
                    dst: either,
                    src: frame,
                },
                Constraint::AddressOf {
                    ptr: either,
                    target: 100,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        let meet = |a: Loc, b: Loc| relation.may_overlap(&access(a, 8, 8), &access(b, 0, 8));
        assert!(!meet(first, second), "two locals");
        assert!(meet(first, same), "one local");
        assert!(!meet(first, frame), "a local and the frame");
        assert!(meet(either, frame), "the control: a local or the frame");
    }

    /// **Two pointers at different cells, each displaced, may name one
    /// byte.** A frame pointer 8 below the entry stack pointer and a stack
    /// pointer 24 below it each point at a cell of its own; a word 8 below
    /// the first and a word 8 above the second are the same bytes, at `-16`.
    /// The control: the word 12 above the second lies at `-12`, past the
    /// other word's last byte.
    #[test]
    fn two_displaced_pointers_at_different_cells_may_name_one_byte() {
        let (stack, frame, sp) = (1, 2, 3);
        let mut constraints = vec![Constraint::Points {
            ptr: stack,
            object: Object::Frame,
            offset: 0,
        }];
        for (ptr, at) in [(frame, -8), (sp, -24)] {
            constraints.extend([
                Constraint::Offset {
                    dst: ptr,
                    src: stack,
                    by: Shift::Bytes(at),
                },
                Constraint::Width {
                    ptr,
                    bytes: Some(4),
                },
            ]);
        }
        let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
        assert!(!shared(&relation, frame, sp), "two cells");
        assert!(
            relation.may_overlap(&access(frame, -8, 4), &access(sp, 8, 4)),
            "one word, named off each"
        );
        assert!(
            !relation.may_overlap(&access(frame, -8, 4), &access(sp, 12, 4)),
            "the control: the next word"
        );
    }

    /// **What is computed from a pointer may point into its object.** A
    /// byte swap done twice is the pointer it started from, and `h - (h - p)`
    /// is `p`: both point into the frame `p` does. The control: a value a
    /// constant moved back is the left operand's, the right holding none.
    #[test]
    fn what_is_computed_from_a_pointer_may_point_into_its_object() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let stack = ir.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ir.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let handed = ir.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        let [once, twice, distance, back, eight, moved] =
            [0, 1, 2, 3, 4, 5].map(|at| ptr_var(&mut ir, VariableOrigin::Local(5), 0, at));
        let mut block = SsaBlock::with_capacity(0, 0, 7);
        block.add_instruction(instr(SsaOp::BSwap {
            dest: once,
            src: stack,
        }));
        block.add_instruction(instr(SsaOp::BSwap {
            dest: twice,
            src: once,
        }));
        block.add_instruction(instr(SsaOp::Sub {
            dest: distance,
            left: handed,
            right: stack,
            flags: None,
        }));
        block.add_instruction(instr(SsaOp::Sub {
            dest: back,
            left: handed,
            right: distance,
            flags: None,
        }));
        block.add_instruction(instr(SsaOp::Const {
            dest: eight,
            value: ConstValue::I64(8),
        }));
        block.add_instruction(instr(SsaOp::Sub {
            dest: moved,
            left: handed,
            right: eight,
            flags: None,
        }));
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();
        let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        let framed = |value: SsaVarId| {
            relation.get(value.as_u32()).iter().any(|&pointee| {
                relation
                    .cell(pointee)
                    .is_some_and(|(object, _)| object == Object::Frame)
            })
        };
        assert!(framed(twice), "a byte swap done twice");
        assert!(framed(back), "the difference of a difference");
        assert!(
            !framed(moved),
            "the control: a pointer moved back by a constant"
        );
    }

    /// **What the function is entered with points at the caller's memory.**
    /// A pointer the caller handed in was formed before the frame existed:
    /// it points at memory the function knows only as escaped, so a read
    /// through it holds no byte of the frame below the least escaped local.
    /// The stack pointer is the frame's first byte. The control: a value
    /// whose definition went, which no caller supplied, is placed nowhere.
    /// Both are copied, not read through: a pointer read through that points
    /// nowhere may be any address
    /// ([`a_number_used_as_an_address_may_be_any_address`]).
    #[test]
    fn a_value_the_function_is_entered_with_points_at_the_callers_memory() {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let stack = ir.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(variable) = ir.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let handed = ir.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        let orphan = ir.create_variable(VariableOrigin::Phi, 0, DefSite::entry(), MockType::Ptr);
        let mut block = SsaBlock::with_capacity(0, 0, 3);
        for (index, src) in [handed, orphan].into_iter().enumerate() {
            let dest = ptr_var(&mut ir, VariableOrigin::Local(5), 0, index);
            block.add_instruction(instr(SsaOp::Copy { dest, src }));
        }
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();
        let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        assert_eq!(
            relation.get(handed.as_u32()).as_slice(),
            &[UNKNOWN_LOC],
            "a pointer the caller handed in"
        );
        let framed = relation.get(stack.as_u32());
        assert!(
            !framed.is_empty() && !framed.contains(&UNKNOWN_LOC),
            "the stack pointer names the frame: {framed:?}"
        );
        assert!(
            relation.get(orphan.as_u32()).is_empty(),
            "the control: a value no caller supplied"
        );
    }

    /// **A number used as an address may be any address.** A frame address
    /// stored through a pointer the relation places nowhere - an absolute
    /// address the program states as a number, one computed from numbers -
    /// is stored where any call may find it, and a load through such a pointer
    /// may read anything: the pointer is what may be anywhere, and the local
    /// escapes. The control: the same frame address stored into a frame cell
    /// of its own stays the function's.
    #[test]
    fn a_number_used_as_an_address_may_be_any_address() {
        let stored = |through_number: bool| {
            let (frame, local, cell, number, read) = (1, 2, 3, 4, 5);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: frame,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: local,
                    src: frame,
                    by: Shift::Bytes(-16),
                },
                Constraint::Offset {
                    dst: cell,
                    src: frame,
                    by: Shift::Bytes(-8),
                },
            ];
            let address = if through_number { number } else { cell };
            constraints.push(Constraint::Store {
                ptr: address,
                src: local,
            });
            constraints.push(Constraint::Load {
                dst: read,
                ptr: address,
            });
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                relation.has_escaped(Object::Frame, Some(-16)),
                relation.get(read).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(
            stored(true),
            (true, true),
            "through a number the local escapes, and the read may be anything"
        );
        assert_eq!(
            stored(false),
            (false, false),
            "the control: through a frame cell the local stays the function's"
        );
    }

    /// **A pointer whose pointees wait on a decision is no number.** A byte
    /// moved by an amount nothing bounds is placed once the relation holds
    /// still ([`Cells::undecided_move`]); until then the pointer moved into
    /// points nowhere, and so does each copy of it. A load through either
    /// reads the object the byte lies in - a local of the frame, the caller's
    /// bytes above the entry stack pointer - and never what may be anywhere,
    /// so the access stays the stack's. The control: a pointer that points
    /// nowhere once every move is decided is a number, and may be any
    /// address.
    #[test]
    fn a_pointer_whose_pointees_wait_on_a_decision_is_no_number() {
        let (stack, local, walked, alias, number) = (1, 2, 3, 4, 5);
        let (from_walked, from_alias, from_entry, from_number) = (6, 7, 8, 9);
        let entry_walked = 10;
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: stack,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: local,
                    src: stack,
                    by: Shift::Bytes(-16),
                },
                Constraint::Offset {
                    dst: walked,
                    src: local,
                    by: Shift::Indexed(0),
                },
                Constraint::Copy {
                    dst: alias,
                    src: walked,
                },
                Constraint::Offset {
                    dst: entry_walked,
                    src: stack,
                    by: Shift::Indexed(0),
                },
                Constraint::Load {
                    dst: from_walked,
                    ptr: walked,
                },
                Constraint::Load {
                    dst: from_alias,
                    ptr: alias,
                },
                Constraint::Load {
                    dst: from_entry,
                    ptr: entry_walked,
                },
                Constraint::Load {
                    dst: from_number,
                    ptr: number,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        for (pointer, object, what) in [
            (walked, Object::Frame, "the local moved"),
            (alias, Object::Frame, "a copy of it"),
            (
                entry_walked,
                Object::Caller,
                "the entry stack pointer moved",
            ),
        ] {
            assert_eq!(
                relation
                    .get(pointer)
                    .iter()
                    .map(|&pointee| relation.cell(pointee))
                    .collect::<Vec<_>>(),
                [Some((object, None))],
                "{what}"
            );
            assert!(
                relation
                    .reach(SsaVarId::from_index(pointer as usize))
                    .is_stack(),
                "{what} is the stack's"
            );
        }
        assert_eq!(
            relation.get(number).iter().copied().collect::<Vec<_>>(),
            [UNKNOWN_LOC],
            "the control: a number"
        );
    }

    /// [`handed_record`], the call passed `count` after the record, where
    /// one is given.
    fn handed_counted_record(
        effects: CallEffects<MockTarget>,
        count: Option<Count>,
    ) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId) {
        let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let stack = ir.create_variable(VariableOrigin::Phi, 0, DefSite::entry(), MockType::Ptr);
        if let Some(variable) = ir.variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let record = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
        let slot = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
        let table = ptr_var(&mut ir, VariableOrigin::Local(2), 0, 2);
        let from_record = ptr_var(&mut ir, VariableOrigin::Local(3), 0, 6);
        let from_slot = ptr_var(&mut ir, VariableOrigin::Local(4), 0, 7);
        let mut block = SsaBlock::with_capacity(0, 0, 9);
        for (dest, offset) in [(record, -16), (slot, -8)] {
            block.add_instruction(instr(SsaOp::PtrAdd {
                dest,
                base: stack,
                index: None,
                stride: 1,
                offset,
                result_type: MockType::Ptr,
            }));
        }
        block.add_instruction(instr(SsaOp::Const {
            dest: table,
            value: ConstValue::Symbol(0x1000),
        }));
        for addr in [record, slot] {
            block.add_instruction(instr(SsaOp::StoreIndirect {
                addr,
                value: table,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            }));
        }
        let mut args = vec![record];
        if let Some(count) = count {
            let word = |ir: &mut SsaFunction<MockTarget>, local: u16, at: usize| {
                ir.create_variable(
                    VariableOrigin::Local(local),
                    0,
                    DefSite::instruction(0, at),
                    MockType::I32,
                )
            };
            let entered = |ir: &mut SsaFunction<MockTarget>| {
                ir.create_variable(
                    VariableOrigin::EntryLiveIn,
                    0,
                    DefSite::entry(),
                    MockType::I32,
                )
            };
            let counted = match count {
                Count::Constant(bytes) => {
                    let counted = word(&mut ir, 5, block.instruction_count());
                    block.add_instruction(instr(SsaOp::Const {
                        dest: counted,
                        value: ConstValue::I32(bytes),
                    }));
                    counted
                }
                Count::Settled(bytes) => {
                    let handed = entered(&mut ir);
                    let none = word(&mut ir, 5, block.instruction_count());
                    block.add_instruction(instr(SsaOp::Const {
                        dest: none,
                        value: ConstValue::I32(0),
                    }));
                    let cleared = word(&mut ir, 6, block.instruction_count());
                    block.add_instruction(instr(SsaOp::And {
                        dest: cleared,
                        left: handed,
                        right: none,
                        flags: None,
                    }));
                    let set = word(&mut ir, 7, block.instruction_count());
                    block.add_instruction(instr(SsaOp::Const {
                        dest: set,
                        value: ConstValue::I32(bytes),
                    }));
                    let counted = word(&mut ir, 8, block.instruction_count());
                    block.add_instruction(instr(SsaOp::Or {
                        dest: counted,
                        left: cleared,
                        right: set,
                        flags: None,
                    }));
                    counted
                }
                Count::Entered => entered(&mut ir),
            };
            args.push(counted);
        }
        block.add_instruction(instr(SsaOp::from(
            CallData::new(None, Callee::Direct(7), args).with_effects(effects),
        )));
        for (dest, addr) in [(from_record, record), (from_slot, slot)] {
            block.add_instruction(instr(SsaOp::LoadIndirect {
                dest,
                addr,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            }));
        }
        block.add_instruction(instr(SsaOp::returns(None)));
        ir.add_block(block);
        ir.recompute_uses();
        (ir, from_record, from_slot)
    }

    /// The effects of a call that reads and writes escaped memory and
    /// `accesses`, keeping what `captures` says, returning twice where
    /// `returns_twice` does.
    fn stated(
        accesses: Vec<CallAccess<MockTarget>>,
        captures: Capture,
        returns_twice: bool,
    ) -> CallEffects<MockTarget> {
        let mut memory = vec![CallAccess {
            location: CallLocation::Escaped,
            access: AccessMode::Update,
        }];
        memory.extend(accesses);
        CallEffects {
            memory: CallMemory::Only(memory),
            world: true,
            calls_back: true,
            captures,
            result_into: None,
            termination: CallTermination::Returns,
            returns_twice,
            may_throw: false,
            reaches: Vec::new(),
        }
    }

    /// **A call reaches an argument it does not keep only as it says.** A
    /// shell routine hands a 12-byte record in its frame to a call that
    /// updates the record and keeps nothing: the record may hold anything
    /// after, the slot above it holds what it did, and no byte of the frame
    /// escaped. The control: a call that may keep the record lets it go from
    /// its first byte up. The access it states says how far the record runs
    /// at least, not where it ends, so the slot above it may be the
    /// record's, and may hold anything too.
    #[test]
    fn a_call_reaches_an_argument_it_does_not_keep_only_as_it_says() {
        let record = CallAccess {
            location: CallLocation::Pointee {
                arg: 0,
                extent: PointeeExtent::Bytes(4),
            },
            access: AccessMode::Update,
        };
        let solved = |captures: Capture| {
            let (ir, from_record, from_slot) =
                handed_record(stated(vec![record.clone()], captures, false));
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            (
                holds(&relation, from_record.as_u32()).0,
                holds(&relation, from_slot.as_u32()),
                relation.has_escaped(Object::Frame, Some(-16)),
            )
        };
        assert_eq!(
            solved(Capture::AnyBut(vec![0])),
            (
                true,
                (false, vec![Some((Object::Image, Some(0x1000)))]),
                false
            )
        );
        let (record_anything, (slot_anything, _), escaped) = solved(Capture::Any);
        assert!(
            record_anything && escaped && slot_anything,
            "the control: the call may keep the record, and what may run on past it"
        );
    }

    /// **A call's result carries the address it returns; the call keeps
    /// nothing.** `fgets(buf, 16, stream)` writes up to sixteen bytes of a
    /// buffer at frame byte `-32` and returns the buffer: the slot at `-8`
    /// above it holds the image address stored to it, no byte of the frame
    /// escaped, and the result points into the buffer. Storing the result to
    /// the image lets the buffer go, as storing its address would, from its
    /// first byte up, the slot with it. A call that states no number of
    /// bytes it reaches returns an address anywhere in the frame, which then
    /// is one cell with the slot. The control: a call that keeps its buffer
    /// lets it go as well.
    #[test]
    fn a_call_returning_an_address_it_was_handed_keeps_nothing() {
        let solved_with = |extent: PointeeExtent, captures: Capture, stored: bool| {
            let mut frame = FrameBlock::new();
            let (buffer, slot, table) = (frame.at(-32), frame.at(-8), frame.symbol(0x1000));
            frame.store(slot, table);
            let mut effects = stated(
                vec![CallAccess {
                    location: CallLocation::Pointee { arg: 0, extent },
                    access: AccessMode::Write,
                }],
                captures,
                false,
            );
            effects.result_into = Some(0);
            let result = frame.value(MockType::Ptr);
            frame.push(SsaOp::from(
                CallData::new(Some(result), Callee::Direct(7), vec![buffer]).with_effects(effects),
            ));
            if stored {
                let global = frame.symbol(0x2000);
                frame.store(global, result);
            }
            let from_slot = frame.load(slot);
            let relation = frame.solve();
            let into_buffer = relation.get(result.as_u32()).iter().any(|&pointee| {
                relation.cell_bytes(pointee).is_some_and(|(object, bytes)| {
                    object == Object::Frame
                        && bytes.is_none_or(|(low, high)| low <= -32 && -32 <= high)
                })
            });
            (
                holds(&relation, from_slot.as_u32()).0,
                relation.has_escaped(Object::Frame, Some(-32)),
                into_buffer,
            )
        };
        let solved = |captures: Capture, stored: bool| {
            solved_with(PointeeExtent::Bytes(16), captures, stored)
        };
        assert_eq!(solved(Capture::Nothing, false), (false, false, true));
        assert_eq!(
            solved(Capture::Nothing, true),
            (true, true, true),
            "the result stored lets the buffer go"
        );
        assert_eq!(
            solved_with(PointeeExtent::Unbounded, Capture::Nothing, false),
            (true, false, true),
            "an address anywhere in the frame"
        );
        assert_eq!(
            solved(Capture::Any, false),
            (true, true, true),
            "the control: a call that keeps its buffer lets it go"
        );
    }

    /// **An address of the caller's first byte read from memory moved by an
    /// amount nothing bounds stays the caller's.** The address of a buffer at
    /// `-32` is stored to the image, and a number read back from there, the
    /// address among what it may be, is moved 32 bytes on (`c + 32`), past
    /// the frame to the caller's first byte, which the entry stack pointer
    /// equals. Taken from another number (`n - c`) it is anywhere in the
    /// caller's bytes, and the slot at `-48`, below the buffer and never let
    /// go, holds the table stored there alone. The control: the stack pointer
    /// itself moved so (`sp - n`) is stack the function allocates, in its
    /// own frame, which is then one cell with the buffer.
    #[test]
    fn the_callers_first_byte_read_from_memory_moved_anywhere_stays_the_callers() {
        let solved = |own: bool| {
            let mut frame = FrameBlock::new();
            let (buffer, slot, table) = (frame.at(-32), frame.at(-48), frame.symbol(0x1000));
            frame.store(slot, table);
            let global = frame.symbol(0x2000);
            frame.store(global, buffer);
            let read = frame.load(global);
            let step = frame.constant(32);
            let past = frame.value(MockType::Ptr);
            frame.push(SsaOp::Add {
                dest: past,
                left: read,
                right: step,
                flags: None,
            });
            let count = frame.symbol(0x3000);
            let count = frame.load(count);
            let moved = frame.value(MockType::Ptr);
            let right = if own { frame.stack } else { past };
            frame.push(SsaOp::Sub {
                dest: moved,
                left: count,
                right,
                flags: None,
            });
            let from_slot = frame.load(slot);
            let relation = frame.solve();
            (
                cells_of(&relation, past.as_u32()).contains(&Some((Object::Caller, Some(0)))),
                holds(&relation, from_slot.as_u32()).0,
            )
        };
        assert_eq!(solved(false), (true, false));
        assert_eq!(
            solved(true),
            (true, true),
            "the control: the stack pointer moved so"
        );
    }

    /// **A call reaches as many bytes as the number its count argument
    /// holds.** `memcpy(dst, src, n)` writes `n` bytes from `dst`: a call
    /// updating four bytes of the record, as its second argument counts them,
    /// leaves the slot above it holding what it did, whether the four is a
    /// constant or the number masks settle a value to, `(n & 0) | 4`. The
    /// controls: sixteen bytes reach the slot, and so does a count the
    /// function was entered with, which bounds nothing.
    #[test]
    fn a_call_reaches_as_many_bytes_as_its_count_holds() {
        let counted = CallAccess {
            location: CallLocation::Pointee {
                arg: 0,
                extent: PointeeExtent::InArgument {
                    index: 1,
                    element_bytes: 1,
                },
            },
            access: AccessMode::Update,
        };
        let slot_anything = |count: Count| {
            let (ir, _, from_slot) = handed_counted_record(
                stated(vec![counted.clone()], Capture::AnyBut(vec![0, 1]), false),
                Some(count),
            );
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            holds(&relation, from_slot.as_u32()).0
        };
        assert!(
            !slot_anything(Count::Constant(4)),
            "four bytes reach the record alone"
        );
        assert!(
            !slot_anything(Count::Settled(4)),
            "and so do four the masks settle"
        );
        assert!(slot_anything(Count::Constant(16)), "sixteen reach the slot");
        assert!(
            slot_anything(Count::Entered),
            "the control: a count the function was entered with bounds nothing"
        );
    }

    /// **A declaration bounds what a call reaches through an argument, not
    /// the object an address it keeps lets go.** A call that states nothing
    /// of its memory, its declaration bounding what it reaches through its
    /// first argument by its second ([`CallEffects::reaches`]), is handed
    /// the record at `-16`, and may keep its address. The count says how far
    /// the record runs at least, not where it ends: the address handed away
    /// lets the frame go from the record up, and the slot at `-8` may hold
    /// anything, whatever the count holds: four, a constant or the number
    /// masks settle a value to, sixteen, or a count the function was entered
    /// with.
    #[test]
    fn a_declaration_bounds_no_object_an_address_it_keeps_lets_go() {
        let slot_anything = |count: Count| {
            let mut effects = CallEffects::unknown();
            effects.reaches = vec![PointerReach {
                arg: 0,
                extent: PointeeExtent::InArgument {
                    index: 1,
                    element_bytes: 1,
                },
            }];
            let (ir, _, from_slot) = handed_counted_record(effects, Some(count));
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            holds(&relation, from_slot.as_u32()).0
        };
        for count in [
            Count::Constant(4),
            Count::Settled(4),
            Count::Constant(16),
            Count::Entered,
        ] {
            assert!(slot_anything(count), "{count:?}");
        }
    }

    /// **A modelled call's stated bytes are bytes of one object.** A call
    /// the host models as a fill (`memset(record, 0, count)`) states it
    /// writes `count` bytes from the record at `-32`, whose first word the
    /// function stores; a call that says nothing is then handed the address
    /// `-20`, past that word. With `count` the constant 16 the sixteen bytes
    /// are one object's, so the address handed away lets it go from its
    /// first byte, `-32`, up. What the fill reaches bounds what it writes,
    /// not the object, so the slot at `-8` may hold anything. The control: a
    /// fill of eight bytes ends before the address handed away, which lies
    /// in none of its bytes, and the escape lets the frame go from it,
    /// `-20`, up, the record's first word kept, and so does a count that is
    /// no constant, which may be none and states no byte of an object.
    #[test]
    fn a_modelled_calls_stated_bytes_are_bytes_of_one_object() {
        let counted = CallAccess {
            location: CallLocation::Pointee {
                arg: 0,
                extent: PointeeExtent::InArgument {
                    index: 1,
                    element_bytes: 1,
                },
            },
            access: AccessMode::Write,
        };
        let solved = |constant: Option<i32>| {
            let mut ir: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
            let stack = ir.create_variable(VariableOrigin::Phi, 0, DefSite::entry(), MockType::Ptr);
            if let Some(variable) = ir.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let record = ptr_var(&mut ir, VariableOrigin::Local(0), 0, 0);
            let slot = ptr_var(&mut ir, VariableOrigin::Local(1), 0, 1);
            let table = ptr_var(&mut ir, VariableOrigin::Local(2), 0, 2);
            let count = ptr_var(&mut ir, VariableOrigin::Local(3), 0, 5);
            let inner = ptr_var(&mut ir, VariableOrigin::Local(5), 0, 7);
            let from_slot = ptr_var(&mut ir, VariableOrigin::Local(4), 0, 9);
            let mut block = SsaBlock::with_capacity(0, 0, 11);
            for (dest, offset) in [(record, -32), (slot, -8)] {
                block.add_instruction(instr(SsaOp::PtrAdd {
                    dest,
                    base: stack,
                    index: None,
                    stride: 1,
                    offset,
                    result_type: MockType::Ptr,
                }));
            }
            block.add_instruction(instr(SsaOp::Const {
                dest: table,
                value: ConstValue::Symbol(0x1000),
            }));
            for addr in [record, slot] {
                block.add_instruction(instr(SsaOp::StoreIndirect {
                    addr,
                    value: table,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                }));
            }
            // A count read back from the frame is no constant.
            block.add_instruction(instr(match constant {
                Some(bytes) => SsaOp::Const {
                    dest: count,
                    value: ConstValue::I32(bytes),
                },
                None => SsaOp::LoadIndirect {
                    dest: count,
                    addr: slot,
                    value_type: MockType::I64,
                    access: AccessQualifiers::FLAT,
                },
            }));
            block.add_instruction(instr(SsaOp::from(
                CallData::new(None, Callee::Direct(7), vec![record, count]).with_effects(stated(
                    vec![counted.clone()],
                    Capture::AnyBut(vec![0, 1]),
                    false,
                )),
            )));
            block.add_instruction(instr(SsaOp::PtrAdd {
                dest: inner,
                base: record,
                index: None,
                stride: 1,
                offset: 12,
                result_type: MockType::Ptr,
            }));
            block.add_instruction(instr(SsaOp::from(CallData::new(
                None,
                Callee::Direct(8),
                vec![inner],
            ))));
            block.add_instruction(instr(SsaOp::LoadIndirect {
                dest: from_slot,
                addr: slot,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            }));
            block.add_instruction(instr(SsaOp::returns(None)));
            ir.add_block(block);
            ir.recompute_uses();
            let fill = Models(vec![((0, 6), LibraryModel::Fill)]);
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE).with_models(&fill));
            (
                relation.has_escaped(Object::Frame, Some(-32)),
                relation.has_escaped(Object::Frame, Some(-20)),
                holds(&relation, from_slot.as_u32()).0,
            )
        };
        assert_eq!(
            solved(Some(16)),
            (true, true, true),
            "the filled bytes go from their first, and the slot past them"
        );
        assert_eq!(
            solved(Some(8)),
            (false, true, true),
            "the control: eight bytes, from the address handed away up"
        );
        assert_eq!(
            solved(None),
            (false, true, true),
            "and so does no constant count"
        );
    }

    /// **A call writes the bytes of the frame it names.** A call that keeps
    /// nothing it is handed writes 4 bytes at frame byte `-8`, where its
    /// arguments lie: the slot there may hold anything after it, the record
    /// below holds what it did. Bytes at `-4` are the slot's upper half,
    /// which it reads with the rest. The control: bytes at `-24` miss both.
    #[test]
    fn a_call_writes_the_bytes_of_the_frame_it_names() {
        let solved = |offset: i64| {
            let (ir, from_record, from_slot) = handed_record(stated(
                vec![CallAccess {
                    location: CallLocation::Frame {
                        origin: FrameOrigin::Entry,
                        offset,
                        bytes: 4,
                    },
                    access: AccessMode::Write,
                }],
                Capture::Nothing,
                false,
            ));
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            (
                holds(&relation, from_record.as_u32()).0,
                holds(&relation, from_slot.as_u32()).0,
                relation.has_escaped(Object::Frame, None),
            )
        };
        assert_eq!(solved(-8), (false, true, false));
        assert_eq!(solved(-4), (false, true, false), "the slot's upper half");
        assert_eq!(
            solved(-24),
            (false, false, false),
            "the control: other bytes"
        );
    }

    /// **A call that returns twice lets every byte of the frame go.** It
    /// resumes code no edge leads to, which reads the frame as a later call
    /// leaves it: the slot, which nothing hands away, may hold anything. The
    /// control: the same call returning once.
    #[test]
    fn a_call_that_returns_twice_lets_every_byte_of_the_frame_go() {
        let solved = |returns_twice: bool| {
            let (ir, _, from_slot) =
                handed_record(stated(Vec::new(), Capture::Nothing, returns_twice));
            let relation = analyze_function(&ir, &AnalysisContext::new(MACHINE));
            (
                holds(&relation, from_slot.as_u32()).0,
                relation.has_escaped(Object::Frame, Some(-16)),
            )
        };
        assert_eq!(solved(true), (true, true));
        assert_eq!(
            solved(false),
            (false, false),
            "the control: it returns once"
        );
    }

    /// **Footprints overlap where their objects' bytes do.** Two words of the
    /// frame apart, two allocations, the frame against memory let go of while
    /// no byte of it is: apart. The same word, any byte of one allocation,
    /// and memory let go of against a frame byte that escaped: together; and
    /// a footprint of any memory overlaps everything. Memory let go of
    /// through an address formed before the frame's left reaches no byte of
    /// the frame, either way round, and still the image and memory let go of
    /// ([`Footprint::outside`]); through any address, none before an
    /// address of the frame has left.
    #[test]
    fn footprints_overlap_where_their_objects_bytes_do() {
        let site = |n: u32| InstrId::from_raw(n).map(Object::Allocation);
        let (Some(first), Some(second)) = (site(1), site(2)) else {
            panic!("allocation sites");
        };
        let relation = |escaped_from: Option<i64>| {
            let (frame, local) = (1, 2);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: frame,
                    object: Object::Frame,
                    offset: -16,
                },
                Constraint::Points {
                    ptr: local,
                    object: Object::Frame,
                    offset: escaped_from.unwrap_or(0),
                },
            ];
            if escaped_from.is_some() {
                constraints.push(Constraint::Escape { ptr: local });
            }
            solve(&constraints, &AnalysisContext::new(MACHINE))
        };
        let kept = relation(None);
        let placed = |spans: Vec<(Object, Option<(i64, i64)>)>| kept.placed(spans, LetGo::Nothing);
        let word = |at: i64| placed(vec![(Object::Frame, Some((at, at + 4)))]);
        assert!(!word(-16).overlaps(&word(-8), true));
        assert!(word(-16).overlaps(&word(-14), true));
        assert!(
            !placed(vec![(first, Some((0, 4)))])
                .overlaps(&placed(vec![(second, Some((0, 4)))]), true)
        );
        assert!(placed(vec![(first, None)]).overlaps(&placed(vec![(first, Some((8, 12)))]), true));
        assert!(!Footprint::ESCAPED.overlaps(&word(-16), true));
        assert!(!Footprint::ESCAPED.overlaps(&placed(vec![(first, None)]), true));
        assert!(Footprint::ESCAPED.overlaps(&Footprint::image(Some((0x1000, 0x1004))), true));
        assert!(Footprint::ESCAPED.overlaps(&Footprint::ESCAPED, true));
        assert!(Footprint::Anywhere.overlaps(&word(-16), true));
        let let_go = relation(Some(-20));
        let word =
            |at: i64| let_go.placed(vec![(Object::Frame, Some((at, at + 4)))], LetGo::Nothing);
        assert!(
            Footprint::ESCAPED.overlaps(&word(-16), true),
            "the control: a byte from the escaped local up"
        );
        assert!(
            !Footprint::ESCAPED.overlaps(&word(-24), true),
            "one below it"
        );
        assert!(
            !Footprint::ESCAPED.overlaps(&word(-16), false),
            "before the frame's address left"
        );
        let outside = Footprint::Placed {
            spans: Vec::new(),
            escaped: LetGo::Outside,
            exposed: Exposure::Kept,
        };
        assert!(
            !outside.overlaps(&word(-16), true),
            "through an address formed before the frame's left"
        );
        assert!(!word(-16).overlaps(&outside, true), "either way round");
        assert!(
            outside.overlaps(&Footprint::image(Some((0x1000, 0x1004))), true),
            "the image, which escaped from the start"
        );
        assert!(
            outside.overlaps(&Footprint::ESCAPED, true),
            "memory let go of"
        );
    }

    /// **A footprint past the target's addresses is any memory.** The
    /// relation does not wrap an offset at the pointer's width, so a byte it
    /// names past that range may be one it names by another number: on a
    /// 32-bit target, frame byte `0xffff_fff8` is byte `-8`. The control: the
    /// same byte on a 64-bit target is placed, among the caller's bytes.
    #[test]
    fn a_footprint_past_the_targets_addresses_is_any_memory() {
        let (frame, moved) = (1, 2);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: frame,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: moved,
                    src: frame,
                    by: Shift::Bytes(0xffff_fff8),
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        let pointer = SsaVarId::from_index(moved as usize);
        assert_eq!(
            relation.footprint(pointer, 0, Some(4), PointerSize::Bit32),
            Footprint::Anywhere
        );
        assert_eq!(
            relation.footprint(pointer, 0, Some(4), PointerSize::Bit64),
            Footprint::Placed {
                spans: vec![(Object::Caller, Some((0xffff_fff8, 0xffff_fffc)))],
                escaped: LetGo::Nothing,
                exposed: Exposure::Always,
            },
            "the control: within a 64-bit target's, a byte of the caller's"
        );
    }

    /// **The caller's bytes are anyone's.** A pointer to frame byte `-8`
    /// names, 16 bytes on, byte `8`: the caller's, which any call may write
    /// though nothing hands one the frame. The control: 4 bytes on, byte
    /// `-4` is the function's own and no call reaches it.
    #[test]
    fn the_callers_bytes_are_anyones() {
        let frame = 1;
        let points_to = solve(
            &[Constraint::Points {
                ptr: frame,
                object: Object::Frame,
                offset: -8,
            }],
            &AnalysisContext::new(MACHINE),
        );
        let escape = CallEscape::new(Arc::new(points_to), std::iter::empty());
        let at = |bytes: i64| AliasKey {
            offset_bits: bytes * 8,
            ..cell_of(frame)
        };
        assert!(escape.clobbers(&at(16)), "byte 8 is the caller's");
        assert!(!escape.clobbers(&at(4)), "the control: byte -4 is its own");
    }

    /// **A pointer into the frame reaches the caller's bytes above it.** A
    /// frame byte's address handed on reaches, besides the frame's bytes
    /// from it up, the caller's bytes above the entry stack pointer and what
    /// they hold. The control: nothing below it.
    #[test]
    fn a_pointer_into_the_frame_reaches_the_callers_bytes_above_it() {
        let (local, below, caller) = (1, 2, 3);
        let points_to = solve(
            &[
                Constraint::Points {
                    ptr: local,
                    object: Object::Frame,
                    offset: -16,
                },
                Constraint::Points {
                    ptr: below,
                    object: Object::Frame,
                    offset: -32,
                },
                Constraint::Points {
                    ptr: caller,
                    object: Object::Frame,
                    offset: 8,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        let reached: BTreeSet<Option<(Object, Option<i64>)>> = points_to
            .reachable_closure([local])
            .into_iter()
            .map(|loc| points_to.cell(loc))
            .collect();
        assert!(reached.contains(&Some((Object::Caller, Some(8)))));
        assert!(
            !reached.contains(&Some((Object::Frame, Some(-32)))),
            "the control: a byte below"
        );
    }

    /// **An access running into the caller's bytes lets the frame go from
    /// it.** An 8-byte read at frame byte `-4` reads 4 of the caller's
    /// bytes, which the caller may have let go of: the frame escapes from
    /// byte `-4` up. The control: a 4-byte read there stays the function's.
    #[test]
    fn an_access_running_into_the_callers_bytes_lets_the_frame_go_from_it() {
        let escaped = |bytes: u32| {
            let frame = 1;
            solve(
                &[
                    Constraint::Points {
                        ptr: frame,
                        object: Object::Frame,
                        offset: -4,
                    },
                    Constraint::Width {
                        ptr: frame,
                        bytes: Some(bytes),
                    },
                ],
                &AnalysisContext::new(MACHINE),
            )
            .has_escaped(Object::Frame, Some(-4))
        };
        assert!(escaped(8));
        assert!(!escaped(4), "the control: it ends at the entry");
    }

    /// **The entry stack pointer moved down by an amount nothing bounds
    /// points into the frame.** `sp - n` (stack the function allocates as it
    /// runs) moves the entry stack pointer into the function's own frame,
    /// which is then one cell and escaped no more than it was. The controls:
    /// a caller's byte above the entry moved so (a walk of the stack
    /// arguments) is any of the caller's bytes, one cell, which escaped from
    /// the start: the stack's still, not anywhere; and the caller's first
    /// byte moved so by a value not formed from the stack pointer (an
    /// address of it a call left in memory) is too, the frame staying cells
    /// of its own.
    #[test]
    fn the_entry_stack_pointer_moved_anywhere_points_into_the_frame() {
        let moved = |from: i64, by: Shift| {
            let (entry, aligned, slot) = (1, 2, 3);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: entry,
                        object: Object::Frame,
                        offset: from,
                    },
                    Constraint::Points {
                        ptr: slot,
                        object: Object::Frame,
                        offset: -8,
                    },
                    Constraint::Offset {
                        dst: aligned,
                        src: entry,
                        by,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            let cells = |value: Loc| {
                let mut cells = cells_of(&relation, value);
                cells.dedup();
                cells
            };
            (
                cells(aligned),
                cells(slot),
                relation.has_escaped(Object::Frame, None),
            )
        };
        let (frame, slot) = (Some((Object::Frame, None)), Some((Object::Frame, Some(-8))));
        let caller = Some((Object::Caller, None));
        assert_eq!(
            moved(0, Shift::Allocating),
            (vec![frame], vec![frame], false)
        );
        assert_eq!(
            moved(4, Shift::Allocating),
            (vec![caller], vec![slot], false),
            "the control: a caller's byte"
        );
        assert_eq!(
            moved(0, Shift::Unknown),
            (vec![caller], vec![slot], false),
            "the control: the caller's first byte"
        );
    }

    /// **What a read through what may be anywhere gives is what may be
    /// anywhere.** An address of the frame's slot at `-8` is stored through
    /// an unknown pointer, and so escapes; read back through the same
    /// pointer, it is among what may be anywhere, which reaches every byte
    /// that escaped, and no cell of its own: moved down four bytes, it names
    /// no byte the function keeps to itself (`-12`), as what may be anywhere
    /// moved never does. The control reads the slot through its own address,
    /// and gets the table stored there by name.
    #[test]
    fn a_read_through_what_may_be_anywhere_gives_what_may_be_anywhere() {
        let (unknown, slot, read, below, table, kept) = (1, 2, 3, 4, 5, 6);
        let relation = solve(
            &[
                Constraint::AddressOf {
                    ptr: unknown,
                    target: UNKNOWN_LOC,
                },
                Constraint::Points {
                    ptr: slot,
                    object: Object::Frame,
                    offset: -8,
                },
                Constraint::Store {
                    ptr: unknown,
                    src: slot,
                },
                Constraint::Load {
                    dst: read,
                    ptr: unknown,
                },
                Constraint::Offset {
                    dst: below,
                    src: read,
                    by: Shift::Bytes(-4),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: slot,
                    src: table,
                },
                Constraint::Load {
                    dst: kept,
                    ptr: slot,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(relation.has_escaped(Object::Frame, Some(-8)));
        assert_eq!(
            relation.get(read).iter().collect::<Vec<_>>(),
            [&UNKNOWN_LOC]
        );
        assert_eq!(
            relation.get(below).iter().collect::<Vec<_>>(),
            [&UNKNOWN_LOC]
        );
        assert!(
            cells_of(&relation, kept).contains(&Some((Object::Image, Some(0x1000)))),
            "the control: {:?}",
            cells_of(&relation, kept)
        );
    }

    /// **An address moved anywhere stays in its object, escaped or not.** An
    /// index moves an address within what it points into: an allocation
    /// whose address escaped is still that allocation, one cell, and the
    /// caller's bytes, escaped from the start, still the stack's, so a read
    /// through the entry stack pointer moved by an index (`[rsp + rcx*4]`)
    /// reads the stack and no device. The control: an index into the image
    /// is anywhere, too many objects to be one.
    #[test]
    fn an_address_moved_anywhere_stays_in_its_object() {
        let (heap, entry, table, moved_heap, moved_entry, moved_table) = (1, 2, 3, 4, 5, 6);
        let allocation = Object::Allocation(InstrId::from_raw(1).expect("nonzero"));
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: heap,
                    object: allocation,
                    offset: 0,
                },
                Constraint::Escape { ptr: heap },
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Offset {
                    dst: moved_heap,
                    src: heap,
                    by: Shift::Indexed(0),
                },
                Constraint::Offset {
                    dst: moved_entry,
                    src: entry,
                    by: Shift::Indexed(0),
                },
                Constraint::Offset {
                    dst: moved_table,
                    src: table,
                    by: Shift::Indexed(0),
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(
            relation.has_escaped(allocation, Some(0)),
            "the allocation escaped"
        );
        assert_eq!(
            cells_of(&relation, moved_heap),
            [Some((allocation, None))],
            "an escaped allocation"
        );
        assert_eq!(
            cells_of(&relation, moved_entry),
            [Some((Object::Caller, None))],
            "the caller's bytes"
        );
        let entry_moved = SsaVarId::from_index(moved_entry as usize);
        assert!(
            relation.reach(entry_moved).is_stack(),
            "the caller's bytes are the stack's"
        );
        assert_eq!(
            relation
                .get(moved_table)
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [UNKNOWN_LOC],
            "the control: the image"
        );
    }

    /// **A pointer that may be at any of the bytes of memory that always
    /// escaped leaves each byte the byte it is.** The entry stack pointer
    /// moved by an index may be at any of the caller's bytes: a cell of the
    /// whole of them stands beside the caller's first byte, which the entry
    /// stack pointer still is, and an access through it 40 bytes down
    /// touches the four bytes of the frame there alone. Past its budget of
    /// one cell, the image names a byte it had not named as the whole image,
    /// each time it is named and minting no cell again, and the global it
    /// named before stays that global. The control is the
    /// object made one cell, as one the function may keep to itself is: the
    /// entry stack pointer is any of the caller's bytes, and the access any
    /// of the frame's.
    #[test]
    fn a_pointer_anywhere_in_memory_that_always_escaped_leaves_each_byte_itself() {
        let (entry, anywhere, first, second, again) = (1, 2, 3, 4, 5);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: anywhere,
                    src: entry,
                    by: Shift::Indexed(0),
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(
            cells_of(&relation, anywhere),
            [Some((Object::Caller, None))],
            "any of the caller's bytes"
        );
        assert_eq!(
            cells_of(&relation, entry),
            [Some((Object::Caller, Some(0)))],
            "the entry stack pointer"
        );
        let pointer = SsaVarId::from_index(entry as usize);
        assert_eq!(
            relation.footprint(pointer, -40, Some(-36), PointerSize::Bit64),
            Footprint::Placed {
                spans: vec![(Object::Frame, Some((-40, -36)))],
                escaped: LetGo::Nothing,
                exposed: Exposure::Kept,
            },
            "a local below it"
        );
        let one = WorkBudget::DEFAULT.with_limit(Budget::ObjectCells, 1);
        let globals = solve(
            &[
                Constraint::Points {
                    ptr: first,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Points {
                    ptr: second,
                    object: Object::Image,
                    offset: 0x2000,
                },
                Constraint::Points {
                    ptr: again,
                    object: Object::Image,
                    offset: 0x2000,
                },
            ],
            &AnalysisContext::new(MACHINE).with_budget(one),
        );
        assert_eq!(
            cells_of(&globals, first),
            [Some((Object::Image, Some(0x1000)))],
            "the global named first"
        );
        assert_eq!(
            globals.coarsened(),
            Some(Exhaustion {
                budget: Budget::ObjectCells,
                limit: 1,
                demand: 2,
            }),
            "two of the image's bytes named"
        );
        for (name, pointer) in [("a byte past the budget", second), ("named again", again)] {
            assert_eq!(
                cells_of(&globals, pointer),
                [Some((Object::Image, None))],
                "{name}"
            );
        }
    }

    /// **The frame bytes a value may point at are its cells' first bytes.**
    /// A join of two locals' addresses at `-16` and `-40`, and of a pointer
    /// the function was handed, may point at either local; one read back
    /// from the slot at `-8` the second was stored in points at it; the
    /// pointer handed in points at no byte of the frame. The control: the
    /// entry stack pointer moved by an amount nothing bounds (`sp - n`)
    /// points at the frame as one cell, at no byte it can name.
    #[test]
    fn the_frame_bytes_a_value_may_point_at_are_its_cells_first_bytes() {
        let (entry, low, high, handed, joined, slot, read, moved) = (1, 2, 3, 4, 5, 6, 7, 8);
        let solved = |allocating: bool| {
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: low,
                    src: entry,
                    by: Shift::Bytes(-40),
                },
                Constraint::Offset {
                    dst: high,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::AddressOf {
                    ptr: handed,
                    target: UNKNOWN_LOC,
                },
                Constraint::Copy {
                    dst: joined,
                    src: low,
                },
                Constraint::Copy {
                    dst: joined,
                    src: high,
                },
                Constraint::Copy {
                    dst: joined,
                    src: handed,
                },
                Constraint::Offset {
                    dst: slot,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Store {
                    ptr: slot,
                    src: low,
                },
                Constraint::Load {
                    dst: read,
                    ptr: slot,
                },
            ];
            if allocating {
                constraints.push(Constraint::Offset {
                    dst: moved,
                    src: entry,
                    by: Shift::Allocating,
                });
            }
            solve(&constraints, &AnalysisContext::new(MACHINE))
        };
        let relation = solved(false);
        let bytes = |value: Loc| relation.frame_bytes(SsaVarId::from_index(value as usize));
        assert_eq!(bytes(joined), Some(BTreeSet::from([-40, -16])), "the join");
        assert_eq!(bytes(read), Some(BTreeSet::from([-40])), "read back");
        assert_eq!(bytes(handed), Some(BTreeSet::new()), "handed in");
        assert_eq!(
            solved(true).frame_bytes(SsaVarId::from_index(moved as usize)),
            None,
            "the control: the frame as one cell"
        );
    }

    /// **A word a register is saved in bounds an escape, not an index.** The
    /// function saves its frame pointer at `-8` (`push rbp; mov rbp, rsp`)
    /// in a frame 64 bytes deep, and hands a call the address of a local at
    /// `-40`: the call reaches the local's bytes up to the save and none of
    /// it, as no local runs into a saved register. An access at the frame
    /// pointer moved by an index (`[rbp + rsi]`) may touch a local at `-16`,
    /// and one from the local at `-40` the save: the function's own code
    /// addresses its saves and its locals off one base. The control: no save
    /// stated, the escape runs on over the saved word.
    #[test]
    fn a_word_a_register_is_saved_in_bounds_an_escape_not_an_index() {
        let (entry, local) = (1, 2);
        let solved = |saved: bool| {
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameFloor { first: -64 },
                Constraint::Offset {
                    dst: local,
                    src: entry,
                    by: Shift::Bytes(-40),
                },
                Constraint::Escape { ptr: local },
            ];
            if saved {
                constraints.push(Constraint::FrameSave {
                    first: -8,
                    bytes: 8,
                });
            }
            solve(&constraints, &AnalysisContext::new(MACHINE))
        };
        let relation = solved(true);
        assert!(relation.has_escaped(Object::Frame, Some(-40)), "the local");
        assert!(
            relation.has_escaped(Object::Frame, Some(-16)),
            "up to the save"
        );
        assert!(!relation.has_escaped(Object::Frame, Some(-8)), "the save");
        let pointer = SsaVarId::from_index(entry as usize);
        let indexed = |first: i64| relation.footprint(pointer, first, None, PointerSize::Bit64);
        let at =
            |first: i64| relation.footprint(pointer, first, Some(first + 4), PointerSize::Bit64);
        assert!(
            indexed(-8).overlaps(&at(-16), true),
            "from the frame pointer"
        );
        assert!(indexed(-40).overlaps(&at(-8), true), "from the local");
        assert!(
            solved(false).has_escaped(Object::Frame, Some(-8)),
            "the control: no save stated"
        );
    }

    /// **A pointer into a local, however moved, reaches no word a call reads
    /// as its stack argument.** dash's ARM `argstr` reserves 32 bytes below
    /// a frame 104 deep (`sub sp, #0x20`), stages a call's fifth argument at
    /// the new stack pointer, `-136`, and hands the call the buffer above it
    /// at `-128`; a length it later works out from a cursor into the buffer
    /// (`end - start - 1`) is that address moved by an amount nothing
    /// bounds. It may point anywhere in the buffer, and at no byte of the
    /// staged argument. The stack pointer the call is made with, moved by an
    /// index, still reaches the buffer: the function addresses its locals off
    /// it. The control: no argument words stated, the moved address reaches
    /// the staged one.
    #[test]
    fn a_pointer_into_a_local_reaches_no_word_a_call_reads_as_its_argument() {
        let (entry, stack, buffer, moved, indexed) = (1, 2, 3, 4, 5);
        let solved = |stated: bool| {
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameFloor { first: -136 },
                Constraint::Offset {
                    dst: stack,
                    src: entry,
                    by: Shift::Bytes(-136),
                },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(-128),
                },
                Constraint::Escape { ptr: buffer },
                Constraint::Offset {
                    dst: moved,
                    src: buffer,
                    by: Shift::Unknown,
                },
                Constraint::Offset {
                    dst: indexed,
                    src: stack,
                    by: Shift::Indexed(0),
                },
            ];
            if stated {
                constraints.push(Constraint::CallArguments {
                    first: -136,
                    bytes: 8,
                });
            }
            solve(&constraints, &AnalysisContext::new(MACHINE))
        };
        let reaches = |relation: &PointsTo, pointer: Loc, at: i64| {
            let byte = relation.footprint(
                SsaVarId::from_index(entry as usize),
                at,
                Some(at + 4),
                PointerSize::Bit64,
            );
            relation
                .footprint(
                    SsaVarId::from_index(pointer as usize),
                    0,
                    None,
                    PointerSize::Bit64,
                )
                .overlaps(&byte, true)
        };
        let relation = solved(true);
        assert!(reaches(&relation, moved, -120), "the buffer");
        assert!(!reaches(&relation, moved, -136), "the staged argument");
        assert!(
            !relation.has_escaped(Object::Frame, Some(-136)),
            "the staged argument let go"
        );
        assert!(
            reaches(&relation, indexed, -120),
            "the stack pointer indexed"
        );
        assert!(
            reaches(&solved(false), moved, -136),
            "the control: no argument words stated"
        );
    }

    /// **A read through the frame pointer moved anywhere reads the whole
    /// frame.** A table's address is stored in a local at `-16`, and read
    /// back through the address of the saved frame pointer at `-8` moved by
    /// an amount nothing bounds: the read may give the table, as the frame
    /// pointer addresses every byte of the frame. The control: the word
    /// stated as an object that ends, the move stays in it and the read
    /// gives nothing of the local.
    #[test]
    fn a_read_through_the_frame_pointer_moved_anywhere_reads_the_whole_frame() {
        let (entry, local, table, frame_pointer, moved, read) = (1, 2, 3, 4, 5, 6);
        let read_gives_table = |saved: bool| {
            let word = if saved {
                Constraint::FrameSave {
                    first: -8,
                    bytes: 8,
                }
            } else {
                Constraint::FrameObject {
                    first: -8,
                    bytes: 8,
                    ends: true,
                }
            };
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: entry,
                        object: Object::Frame,
                        offset: 0,
                    },
                    Constraint::FrameFloor { first: -64 },
                    word,
                    Constraint::Offset {
                        dst: local,
                        src: entry,
                        by: Shift::Bytes(-16),
                    },
                    Constraint::Points {
                        ptr: table,
                        object: Object::Image,
                        offset: 0x1000,
                    },
                    Constraint::Store {
                        ptr: local,
                        src: table,
                    },
                    Constraint::Offset {
                        dst: frame_pointer,
                        src: entry,
                        by: Shift::Bytes(-8),
                    },
                    Constraint::Offset {
                        dst: moved,
                        src: frame_pointer,
                        by: Shift::Unknown,
                    },
                    Constraint::Load {
                        dst: read,
                        ptr: moved,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            cells_of(&relation, read).contains(&Some((Object::Image, Some(0x1000))))
        };
        assert!(read_gives_table(true));
        assert!(!read_gives_table(false), "the control: an object that ends");
    }

    /// **An indexed access lies in the object of its first byte, and one from
    /// the caller's bytes may run down into the frame.** An index into a
    /// local array 40 bytes below the entry stack pointer, of no stated
    /// extent, may touch any byte of the frame, the array's own elements
    /// among them, and none of the caller's above it. One from 8 bytes above
    /// it may touch the caller's bytes and the frame's below them: AAPCS64's
    /// `va_arg` reads down from the caller's stack arguments into the
    /// register save area. The control: an index into the image lies in the
    /// image.
    #[test]
    fn an_indexed_access_lies_in_the_object_of_its_first_byte() {
        let (entry, table) = (1, 2);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x1000,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        let pointer = SsaVarId::from_index(entry as usize);
        let indexed = |first: i64| relation.footprint(pointer, first, None, PointerSize::Bit64);
        assert_eq!(
            indexed(-40),
            Footprint::Placed {
                spans: vec![(Object::Frame, None)],
                escaped: LetGo::Nothing,
                exposed: Exposure::Kept,
            },
            "a local's elements"
        );
        let element = relation.footprint(pointer, -4, Some(0), PointerSize::Bit64);
        assert!(indexed(-40).overlaps(&element, true), "its own element");
        assert_eq!(
            indexed(8),
            Footprint::Placed {
                spans: vec![(Object::Frame, None), (Object::Caller, None)],
                escaped: LetGo::Nothing,
                exposed: Exposure::Always,
            },
            "from the caller's bytes down"
        );
        assert!(
            indexed(8).overlaps(&element, true),
            "a frame byte below them"
        );
        assert_eq!(
            relation.footprint(
                SsaVarId::from_index(table as usize),
                0,
                None,
                PointerSize::Bit64
            ),
            Footprint::Placed {
                spans: vec![(Object::Image, None)],
                escaped: LetGo::Nothing,
                exposed: Exposure::Always,
            },
            "the control: the image's bytes"
        );
    }

    /// **A call stating it reaches past an object the host knows says the
    /// object runs that far.** The host knows `-24..-16` as one object, and
    /// its address escapes; a call handed the same address states it reads
    /// 16 bytes from it, as `stat` reads a whole `struct stat` the caller's
    /// own accesses spanned only part of. The object then runs at least to
    /// `-8`, past where the host knew it to end, and so to no known end: its
    /// bytes escape with it from `-24` up, `-4` past the sixteen among them,
    /// and a call reaching into it with no stated end writes to `-8`, in
    /// whichever order the constraints come. The control: with no call
    /// stating a reach, the object stays `-24..-16`, and nothing past it
    /// escapes.
    #[test]
    fn a_stated_reach_past_a_known_object_widens_it() {
        let read = |stated: bool, stated_first: bool| {
            let (escaping, reading, writing, word, past, read_word) = (1, 2, 3, 4, 5, 6);
            let mut constraints = vec![Constraint::FrameObject {
                first: -24,
                bytes: 8,
                ends: true,
            }];
            for (ptr, offset) in [
                (escaping, -24),
                (reading, -24),
                (writing, -24),
                (word, -12),
                (past, -4),
            ] {
                constraints.push(Constraint::Points {
                    ptr,
                    object: Object::Frame,
                    offset,
                });
            }
            let reach = Constraint::Touch {
                ptr: reading,
                reached: Reached::From {
                    at: 0,
                    bytes: NonZeroU64::new(16),
                },
                reach: Reach {
                    writes: false,
                    reads: true,
                    keeps: false,
                },
            };
            let escape = Constraint::Escape { ptr: escaping };
            match (stated, stated_first) {
                (false, _) => constraints.push(escape),
                (true, true) => constraints.extend([reach, escape]),
                (true, false) => constraints.extend([escape, reach]),
            }
            constraints.extend([
                Constraint::Touch {
                    ptr: writing,
                    reached: Reached::From { at: 0, bytes: None },
                    reach: Reach {
                        writes: true,
                        reads: false,
                        keeps: false,
                    },
                },
                Constraint::Load {
                    dst: read_word,
                    ptr: word,
                },
            ]);
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                [-20, -12, -4].map(|byte| relation.has_escaped(Object::Frame, Some(byte))),
                relation.get(read_word).contains(&UNKNOWN_LOC),
            )
        };
        for stated_first in [true, false] {
            assert_eq!(
                read(true, stated_first),
                ([true, true, true], true),
                "stated first: {stated_first}"
            );
        }
        assert_eq!(
            read(false, true),
            ([true, false, false], false),
            "the control"
        );
    }

    /// **A call stating how far it reaches through a pointer that may point
    /// at an object among others says nothing of how long the object is.**
    /// The host knows `-24..-16` as one object; a call states it writes
    /// sixteen bytes through a pointer that holds its address or a table's,
    /// as a cursor a loop hands from a frame buffer or a string of the
    /// image does. An index into the object stays in its eight bytes. The
    /// control: the pointer holds the object's address alone, and the
    /// object runs at least the sixteen bytes the call reaches, past where
    /// the host knew it to end: what the call reaches says where the object
    /// runs to at least, not where it ends, so an index into it reaches any
    /// byte of the frame.
    #[test]
    fn a_reach_through_a_pointer_that_may_point_elsewhere_sizes_no_object() {
        let reached = |elsewhere: bool| {
            let (entry, field, table, cursor) = (1, 2, 3, 4);
            let mut constraints = vec![
                Constraint::FrameObject {
                    first: -24,
                    bytes: 8,
                    ends: true,
                },
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: field,
                    src: entry,
                    by: Shift::Bytes(-24),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Copy {
                    dst: cursor,
                    src: field,
                },
                Constraint::Touch {
                    ptr: cursor,
                    reached: Reached::From {
                        at: 0,
                        bytes: NonZeroU64::new(16),
                    },
                    reach: Reach {
                        writes: true,
                        reads: false,
                        keeps: false,
                    },
                },
            ];
            if elsewhere {
                constraints.push(Constraint::Copy {
                    dst: cursor,
                    src: table,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            relation.reach(SsaVarId::from_index(field as usize))
        };
        let frame = |bytes: (i64, i64)| Footprint::Placed {
            spans: vec![(Object::Frame, Some(bytes))],
            escaped: LetGo::Nothing,
            exposed: Exposure::Kept,
        };
        assert_eq!(reached(true), frame((-24, -16)), "the object as known");
        assert_eq!(
            reached(false),
            Footprint::Placed {
                spans: vec![(Object::Frame, None)],
                escaped: LetGo::Nothing,
                exposed: Exposure::Kept,
            },
            "the control: run past its end, the object has none"
        );
    }

    /// **A call's stated reach is an object only where it stays in one
    /// area of the frame.** The host knows a word `-16..-8`; a call is
    /// handed the address of `-32`, another the word's, and another the
    /// address of the stack argument at `8`, of the sixteen bytes from `8`.
    /// Twenty-four bytes from `-32` are bytes of an object holding the word,
    /// which may run past them, so an index into the word reaches any byte
    /// of the frame; forty-eight from `-32`, or thirty-two from the word,
    /// run past the entry stack pointer over the return address, which no
    /// object of the function's holds, and are none, the word staying an
    /// object of its own. Eight bytes from `8` are bytes of an object of the
    /// stack arguments, and twenty-four run past their end into the caller's
    /// bytes and are none: an index into them stays in the stack arguments
    /// either way.
    #[test]
    fn a_stated_reach_is_an_object_in_one_area_of_the_frame() {
        let reached = |local: u64, own: u64, argument: u64| {
            let (entry, buffer, word, stacked) = (1, 2, 3, 4);
            let mut constraints = vec![
                Constraint::StackArguments {
                    first: 8,
                    bytes: 16,
                },
                Constraint::FrameObject {
                    first: -16,
                    bytes: 8,
                    ends: true,
                },
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
            ];
            for (ptr, by, bytes) in [
                (buffer, -32, local),
                (word, -16, own),
                (stacked, 8, argument),
            ] {
                constraints.push(Constraint::Offset {
                    dst: ptr,
                    src: entry,
                    by: Shift::Bytes(by),
                });
                if let Some(bytes) = NonZeroU64::new(bytes) {
                    constraints.push(Constraint::Touch {
                        ptr,
                        reached: Reached::From {
                            at: 0,
                            bytes: Some(bytes),
                        },
                        reach: Reach {
                            writes: true,
                            reads: false,
                            keeps: false,
                        },
                    });
                }
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            [word, stacked].map(
                |ptr| match relation.reach(SsaVarId::from_index(ptr as usize)) {
                    Footprint::Placed { spans, .. } => spans
                        .into_iter()
                        .filter(|(object, _)| *object == Object::Frame)
                        .collect::<Vec<_>>(),
                    Footprint::Anywhere => vec![],
                },
            )
        };
        let frame = |bytes: (i64, i64)| vec![(Object::Frame, Some(bytes))];
        assert_eq!(
            reached(24, 0, 8),
            [vec![(Object::Frame, None)], frame((8, 24))],
            "both stay in their areas, objects of no known end"
        );
        let [word, stacked] = reached(48, 32, 24);
        assert_eq!(word, frame((-16, -8)), "past the entry stack pointer");
        assert_eq!(
            stacked,
            frame((8, 24)),
            "past the stack arguments: in no object, the arguments' bytes"
        );
    }

    /// **A call stating how far it reaches from an address of the frame
    /// makes those bytes bytes of one object.** `fgets` is handed the
    /// address of `-32`, moved there from the entry stack pointer, and its
    /// size, sixteen; the address of `-24`, in the middle of those bytes,
    /// escapes to a call that says nothing. The escape lets the buffer go
    /// from its first byte, `-32`, up. The size bounds what `fgets` writes,
    /// not the buffer, so the word at `-8`, above the sixteen bytes, goes
    /// with it, and may hold anything. The control: with no reach stated,
    /// the escape lets the frame go from `-24` up, the word with it, and
    /// not the buffer's first bytes.
    #[test]
    fn a_stated_reach_from_a_frame_address_is_bytes_of_one_object() {
        let read = |stated: bool| {
            let (entry, buffer, inner, word, table, read_word) = (1, 2, 3, 4, 5, 6);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(-32),
                },
                Constraint::Offset {
                    dst: inner,
                    src: entry,
                    by: Shift::Bytes(-24),
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: word,
                    src: table,
                },
                Constraint::Escape { ptr: inner },
            ];
            if stated {
                constraints.push(Constraint::Touch {
                    ptr: buffer,
                    reached: Reached::From {
                        at: 0,
                        bytes: NonZeroU64::new(16),
                    },
                    reach: Reach {
                        writes: true,
                        reads: false,
                        keeps: false,
                    },
                });
            }
            constraints.push(Constraint::Load {
                dst: read_word,
                ptr: word,
            });
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                relation.has_escaped(Object::Frame, Some(-32)),
                relation.has_escaped(Object::Frame, Some(-8)),
                relation.get(read_word).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(
            read(true),
            (true, true, true),
            "the buffer from its first byte, and the word"
        );
        assert_eq!(read(false), (false, true, true), "the control: from -24 up");
    }

    /// **An index or a block operation through a pointer into an object
    /// of the frame the host knows touches that object.** The buffer
    /// `-64..-32` is one; the word at `-16` lies in none. An index holding
    /// the buffer's address (`p + (q - p)`), and a copy of unknown length
    /// through it, touch the buffer alone; through the word's address, the
    /// gap from the buffer's end to the entry stack pointer, which the
    /// word's own object lies in. The control: the buffer unknown to the
    /// host, nothing bounds the word's object below, and either touches any
    /// byte of the frame.
    #[test]
    fn an_index_into_an_object_the_host_knows_touches_that_object() {
        let touched = |known: bool| {
            let (entry, buffer, word, base): (Loc, Loc, Loc, Loc) = (1, 2, 3, 4);
            let var = |loc: Loc| SsaVarId::from_index(usize::try_from(loc).unwrap_or_default());
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(-64),
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Points {
                    ptr: base,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            let spans = |footprint: Footprint| match footprint {
                Footprint::Placed { spans, .. } => spans
                    .into_iter()
                    .filter(|(object, _)| *object == Object::Frame)
                    .collect(),
                Footprint::Anywhere => vec![],
            };
            let based = relation.footprint(var(base), 0, Some(8), PointerSize::Bit64);
            [buffer, word].map(|index| {
                let index = SsaVarId::from_index(index as usize);
                (
                    spans(relation.moved_by(based.clone(), index)),
                    spans(relation.reach(index)),
                )
            })
        };
        let buffer = vec![(Object::Frame, Some((-64, -32)))];
        let gap = vec![(Object::Frame, Some((-32, 0)))];
        let anywhere = vec![(Object::Frame, None)];
        assert_eq!(
            touched(true),
            [(buffer.clone(), buffer), (gap.clone(), gap)],
            "the buffer, then the gap above it"
        );
        assert_eq!(
            touched(false)[0],
            (anywhere.clone(), anywhere),
            "the control: no buffer the host knows"
        );
    }

    /// **An index from a byte before an object the host knows, its base in
    /// it, indexes that object.** `buf - 1 + strlen(buf)`, a compiler having
    /// folded the `- 1` into the address it indexes from, with the buffer
    /// `-32..-16`: the index starts a byte before the buffer, an overrun of
    /// it, and its escape lets the buffer go and not the word at `-8`, which
    /// keeps a table's address. The control: an index from 4 bytes past the
    /// buffer, its base 2 bytes past it, lies in the gap above the buffer,
    /// and its escape lets the gap go, the word in it, and not the buffer.
    #[test]
    fn an_index_from_a_byte_before_an_object_indexes_that_object() {
        let read = |(base, at): (i64, i64)| {
            let (entry, buffer, moved, word, table, read_word) = (1, 2, 3, 4, 5, 6);
            let constraints = [
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(base),
                },
                Constraint::Offset {
                    dst: moved,
                    src: buffer,
                    by: Shift::Indexed(at),
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: word,
                    src: table,
                },
                Constraint::Escape { ptr: moved },
                Constraint::Load {
                    dst: read_word,
                    ptr: word,
                },
                Constraint::FrameObject {
                    first: -32,
                    bytes: 16,
                    ends: true,
                },
            ];
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                [-32, -24, -8].map(|byte| relation.has_escaped(Object::Frame, Some(byte))),
                relation.get(read_word).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(
            read((-32, -1)),
            ([true, true, false], false),
            "the buffer alone"
        );
        assert_eq!(
            read((-14, 2)),
            ([false, false, true], true),
            "the control: the gap above"
        );
    }

    /// **A pointer into an object the host knows, moved by an amount nothing
    /// bounds, stays in that object.** `&buf[0] + strlen(buf) - 1` into the
    /// buffer `-32..-16` escapes; a word at `-8`, above the buffer, holds a
    /// table's address. The moved pointer is the buffer as one cell, its
    /// escape lets the buffer go and not the word, which keeps the table's
    /// address. The control: with no object known, the moved pointer is the
    /// frame as one cell, and everything in it escapes.
    #[test]
    fn a_pointer_moved_anywhere_in_a_known_object_stays_in_it() {
        let read = |known: bool| {
            let (entry, buffer, moved, word, table, read_word) = (1, 2, 3, 4, 5, 6);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(-32),
                },
                Constraint::Offset {
                    dst: moved,
                    src: buffer,
                    by: Shift::Unknown,
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: word,
                    src: table,
                },
                Constraint::Escape { ptr: moved },
                Constraint::Load {
                    dst: read_word,
                    ptr: word,
                },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -32,
                    bytes: 16,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                [-32, -24, -8].map(|byte| relation.has_escaped(Object::Frame, Some(byte))),
                relation.get(read_word).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(read(true), ([true, true, false], false), "the buffer alone");
        assert_eq!(
            read(false),
            ([true, true, true], true),
            "the control: the frame"
        );
    }

    /// **An address a byte below a buffer at the frame's floor comes back
    /// into the frame.** ARM `-O2` builds a seven-byte string in a buffer at
    /// the floor, `-16`, through a cursor at `buf - 1` stepped before each
    /// byte store, stores its terminator at `-10`, and compares it through a
    /// second cursor from `buf - 1` the same way: the byte below the floor
    /// is the stack beneath the frame, and a step up from it is the frame's
    /// again, so the compare's load may read the terminator, and the build's
    /// stores reach the bytes it reads. The control, the byte below the
    /// floor what may be anywhere: neither cursor points into the frame, and
    /// nothing reads the terminator.
    #[test]
    fn an_address_below_the_frames_floor_comes_back_into_the_frame() {
        let (entry, buffer, terminator, built, build, stepped_built, stored_at, value) =
            (1, 2, 3, 4, 5, 6, 7, 8);
        let (compared, compare, stepped_compared, loaded_at, read) = (9, 10, 11, 12, 13);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameFloor { first: -16 },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Offset {
                    dst: built,
                    src: buffer,
                    by: Shift::Bytes(-1),
                },
                Constraint::Copy {
                    dst: build,
                    src: built,
                },
                Constraint::Copy {
                    dst: build,
                    src: stepped_built,
                },
                Constraint::Offset {
                    dst: stepped_built,
                    src: build,
                    by: Shift::Bytes(1),
                },
                Constraint::Offset {
                    dst: stored_at,
                    src: build,
                    by: Shift::Bytes(1),
                },
                Constraint::Width {
                    ptr: stored_at,
                    bytes: Some(1),
                },
                Constraint::Store {
                    ptr: stored_at,
                    src: value,
                },
                Constraint::Offset {
                    dst: terminator,
                    src: buffer,
                    by: Shift::Bytes(6),
                },
                Constraint::Width {
                    ptr: terminator,
                    bytes: Some(1),
                },
                Constraint::Store {
                    ptr: terminator,
                    src: value,
                },
                Constraint::Offset {
                    dst: compared,
                    src: buffer,
                    by: Shift::Bytes(-1),
                },
                Constraint::Copy {
                    dst: compare,
                    src: compared,
                },
                Constraint::Copy {
                    dst: compare,
                    src: stepped_compared,
                },
                Constraint::Offset {
                    dst: stepped_compared,
                    src: compare,
                    by: Shift::Bytes(1),
                },
                Constraint::Offset {
                    dst: loaded_at,
                    src: compare,
                    by: Shift::Bytes(1),
                },
                Constraint::Width {
                    ptr: loaded_at,
                    bytes: Some(1),
                },
                Constraint::Load {
                    dst: read,
                    ptr: loaded_at,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(relation.unfinished(), None);
        let reaches = |ptr: Loc, byte: i64| {
            relation.get(ptr).iter().any(|&pointee| {
                matches!(
                    relation.cell_bytes(pointee),
                    Some((Object::Frame, Some((first, last)))) if first <= byte && byte <= last
                ) || relation.cell_bytes(pointee) == Some((Object::Frame, None))
            })
        };
        assert!(reaches(loaded_at, -10), "the compare reads the terminator");
        assert!(
            (-16..=-11).all(|byte| reaches(stored_at, byte) && reaches(loaded_at, byte)),
            "the build writes the bytes the compare reads"
        );
        assert!(
            !relation.has_escaped(Object::Frame, Some(-10)),
            "the buffer stays the function's"
        );
        assert_eq!(
            relation
                .get(built)
                .iter()
                .map(|&pointee| relation.cell_bytes(pointee))
                .collect::<Vec<_>>(),
            [Some((Object::Beneath, Some((-17, -17))))],
            "the byte below the buffer is the stack beneath the frame"
        );
    }

    /// **A span of the frame's space keeps its offsets wherever its bytes
    /// lie.** A table's address is stored in the frame's byte `-10`, and read
    /// back through a span that runs from below the floor at `-16` up into
    /// the frame (`buf - 1` spread over the buffer's elements), through that
    /// span moved a byte on, and through spans moved into the frame from
    /// bytes elsewhere in its space of offsets: from wholly below the floor,
    /// and from the caller's bytes (a span from the entry stack pointer up,
    /// moved 16 bytes down); and through a span that lies in the stack
    /// arguments, of an address stored in one of them. Each read reaches the
    /// slot and reads the table's address. The controls, a span being one
    /// cell of the object its first byte is in, what may be anywhere where
    /// that memory always escaped, or reaching no byte past the entry stack
    /// pointer: the reads reach no byte of the frame's.
    #[test]
    fn a_span_of_the_frames_space_keeps_its_offsets_wherever_its_bytes_lie() {
        let read = |from_entry: i64, spread: (i64, i64), back: i64, slot: i64| {
            let (entry, start, spanned, moved, stored, table, value) = (1, 2, 3, 4, 5, 6, 7);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: entry,
                        object: Object::Frame,
                        offset: 0,
                    },
                    Constraint::FrameFloor { first: -16 },
                    Constraint::StackArguments {
                        first: 8,
                        bytes: 16,
                    },
                    Constraint::Offset {
                        dst: stored,
                        src: entry,
                        by: Shift::Bytes(slot),
                    },
                    Constraint::Points {
                        ptr: table,
                        object: Object::Image,
                        offset: 0x2_fd54,
                    },
                    Constraint::Width {
                        ptr: stored,
                        bytes: Some(1),
                    },
                    Constraint::Store {
                        ptr: stored,
                        src: table,
                    },
                    Constraint::Offset {
                        dst: start,
                        src: entry,
                        by: Shift::Bytes(from_entry),
                    },
                    Constraint::Offset {
                        dst: spanned,
                        src: start,
                        by: Shift::Spanning {
                            first: spread.0,
                            last: spread.1,
                        },
                    },
                    Constraint::Offset {
                        dst: moved,
                        src: spanned,
                        by: Shift::Bytes(back),
                    },
                    Constraint::Width {
                        ptr: moved,
                        bytes: Some(1),
                    },
                    Constraint::Load {
                        dst: value,
                        ptr: moved,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            assert_eq!(relation.unfinished(), None);
            let slot_reached = relation.get(moved).iter().any(|&pointee| {
                matches!(
                    relation.cell_bytes(pointee),
                    Some((Object::Frame, Some((first, last)))) if first <= slot && slot <= last
                )
            });
            let table_read = relation
                .get(value)
                .iter()
                .any(|&pointee| matches!(relation.cell_bytes(pointee), Some((Object::Image, _))));
            slot_reached && table_read
        };
        assert!(
            read(-17, (0, 7), 0, -10),
            "from below the floor into the frame"
        );
        assert!(read(-17, (0, 7), 1, -10), "from below the floor, moved on");
        assert!(read(-20, (0, 2), 8, -10), "from wholly below the floor");
        assert!(read(0, (0, 7), -16, -10), "from the caller's bytes");
        assert!(read(0, (8, 15), 0, 12), "in the stack arguments");
    }

    /// **An access from beneath the frame's floor that runs into the frame
    /// lets the frame go from the floor.** A word read at `-20`, the floor
    /// at `-16`, moves the frame's bytes `-16..-12` through memory anyone
    /// holds, as one running from the frame into the caller's bytes does:
    /// the buffer at the floor escapes, and the slot at `-8` above it does
    /// not. The control, a word read at `-24`: nothing of the frame
    /// escapes.
    #[test]
    fn an_access_rising_into_the_frame_lets_it_go_from_its_floor() {
        let escaped = |at: i64| {
            let (entry, pointer) = (1, 2);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: entry,
                        object: Object::Frame,
                        offset: 0,
                    },
                    Constraint::FrameFloor { first: -16 },
                    Constraint::FrameObject {
                        first: -16,
                        bytes: 8,
                        ends: true,
                    },
                    Constraint::Offset {
                        dst: pointer,
                        src: entry,
                        by: Shift::Bytes(at),
                    },
                    Constraint::Width {
                        ptr: pointer,
                        bytes: Some(8),
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            [-16, -12, -8].map(|byte| relation.has_escaped(Object::Frame, Some(byte)))
        };
        assert_eq!(escaped(-20), [true, true, false], "the buffer at the floor");
        assert_eq!(escaped(-24), [false, false, false], "the control: below it");
    }

    /// **A walk over an object the host knows walks that object.** A loop
    /// steps a pointer a byte at a time from the start of the buffer
    /// `-64..-32`, and the pointer escapes; a word at `-8`, above the buffer,
    /// holds a table's address. The walk is the buffer as one cell, its
    /// escape lets the buffer go and not the word, which keeps the table's
    /// address. The control: with no object known, the walk is the frame as
    /// one cell, and everything in it escapes.
    #[test]
    fn a_walk_over_a_known_object_walks_that_object() {
        let read = |known: bool| {
            let (entry, cursor, word, table, read_word) = (1, 2, 3, 4, 5);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: cursor,
                    src: entry,
                    by: Shift::Bytes(-64),
                },
                Constraint::Offset {
                    dst: cursor,
                    src: cursor,
                    by: Shift::Bytes(1),
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: word,
                    src: table,
                },
                Constraint::Escape { ptr: cursor },
                Constraint::Load {
                    dst: read_word,
                    ptr: word,
                },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                [-64, -40, -8].map(|byte| relation.has_escaped(Object::Frame, Some(byte))),
                relation.get(read_word).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(read(true), ([true, true, false], false), "the buffer alone");
        assert_eq!(
            read(false),
            ([true, true, true], true),
            "the control: the frame"
        );
    }

    /// **An index through a pointer into a known object of the frame stays in
    /// it.** A buffer of 32 bytes at `-64` escapes; an access through its
    /// address at an index nothing bounds touches the buffer, as the escape
    /// reaches it, not the local at `-8` above it, which did not escape. The
    /// control knows no object, where the access may touch the whole frame.
    #[test]
    fn an_index_into_a_known_object_stays_in_it() {
        let place = |known: bool| {
            let (entry, buffer) = (1, 2);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(-64),
                },
                Constraint::Escape { ptr: buffer },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            let local = relation.placed(vec![(Object::Frame, Some((-8, 0)))], LetGo::Nothing);
            let indexed = relation.footprint(SsaVarId::from_index(2), 0, None, PointerSize::Bit64);
            (indexed.overlaps(&local, true), indexed)
        };
        let (overlaps, indexed) = place(true);
        assert!(!overlaps, "the buffer alone: {indexed:?}");
        assert_eq!(
            indexed,
            Footprint::Placed {
                spans: vec![(Object::Frame, Some((-64, -32)))],
                escaped: LetGo::Nothing,
                exposed: Exposure::Left,
            }
        );
        assert!(place(false).0, "the control: the whole frame");
    }

    /// **An object of no known end is bounded only by a stated one that
    /// covers it.** The host knows bytes `-32..-24` of a record only as the
    /// members the function touches; a declaration sizes the record at
    /// `-32..-8`. An escape of the record's address lets the record go to
    /// `-8`, and not the word at `-4`. Where the touched members run to `-4`
    /// past the stated `-32..-16`, nothing says where the record ends: it
    /// lets the frame go from `-32` up. The control: the touched members
    /// alone bound nothing.
    #[test]
    fn an_object_of_no_known_end_is_bounded_by_a_stated_one_covering_it() {
        let escaped = |objects: &[(i64, u64, bool)]| {
            let pointer = 1;
            let mut constraints: Vec<Constraint> = objects
                .iter()
                .map(|&(first, bytes, ends)| Constraint::FrameObject { first, bytes, ends })
                .collect();
            constraints.extend([
                Constraint::Points {
                    ptr: pointer,
                    object: Object::Frame,
                    offset: -32,
                },
                Constraint::Escape { ptr: pointer },
            ]);
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            [-32, -12, -4].map(|byte| relation.has_escaped(Object::Frame, Some(byte)))
        };
        assert_eq!(
            escaped(&[(-32, 8, false), (-32, 24, true)]),
            [true, true, false],
            "touched members inside a stated record"
        );
        assert_eq!(
            escaped(&[(-32, 28, false), (-32, 16, true)]),
            [true, true, true],
            "touched members past the stated record"
        );
        assert_eq!(
            escaped(&[(-32, 8, false)]),
            [true, true, true],
            "the control: touched members alone"
        );
    }

    /// **The bytes of the frame a call names itself say nothing of an
    /// object.** A call reads sixteen bytes it names at `-32`, its stack
    /// arguments; the address of `-28`, among them, escapes. Nothing bounds
    /// the escape, which lets the frame go from `-28` up, the word at `-8`
    /// with it, and not `-32`; a known object `-32..-24` the address lies in
    /// and the named bytes run past stays as it is, and the escape lets it
    /// go alone. The control: the same sixteen bytes reached through a
    /// pointer to `-32` handed to the call are bytes of one object, which
    /// the escape lets go from its first byte up.
    #[test]
    fn the_bytes_a_call_names_of_the_frame_are_no_object() {
        let escaped = |named: bool, known: bool| {
            let (entry, start, pointer) = (1, 2, 3);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Points {
                    ptr: start,
                    object: Object::Frame,
                    offset: -32,
                },
                Constraint::Points {
                    ptr: pointer,
                    object: Object::Frame,
                    offset: -28,
                },
                Constraint::Touch {
                    ptr: if named { entry } else { start },
                    reached: if named {
                        Reached::Named {
                            at: -32,
                            bytes: NonZeroU64::new(16).unwrap_or(NonZeroU64::MIN),
                        }
                    } else {
                        Reached::From {
                            at: 0,
                            bytes: NonZeroU64::new(16),
                        }
                    },
                    reach: Reach {
                        writes: false,
                        reads: true,
                        keeps: false,
                    },
                },
                Constraint::Escape { ptr: pointer },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -32,
                    bytes: 8,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            [-32, -20, -8].map(|byte| relation.has_escaped(Object::Frame, Some(byte)))
        };
        assert_eq!(
            escaped(true, false),
            [false, true, true],
            "named: no object, from the address up"
        );
        assert_eq!(
            escaped(true, true),
            [true, false, false],
            "named past a known object: the object as it is"
        );
        assert_eq!(
            escaped(false, false),
            [true, true, true],
            "the control: reached through a handed pointer, from the object's first byte"
        );
    }

    /// **A pointer stepped out of an object the host knows ends stays in
    /// it.** A loop steps a pointer down a byte at a time from the last byte
    /// of the buffer `-64..-32`, guarded by a test the solve does not read,
    /// so it steps past the buffer's first byte; the pointer escapes. A word
    /// at `-68`, below the buffer, holds a table's address: the walk is the
    /// buffer as one cell, its escape lets the buffer go and not the word,
    /// which keeps the table's address. The control: with no object known,
    /// the walk is the frame as one cell, the word with it.
    #[test]
    fn a_pointer_stepped_out_of_a_known_object_stays_in_it() {
        let read = |known: bool| {
            let (entry, cursor, word, table, read_word) = (1, 2, 3, 4, 5);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: cursor,
                    src: entry,
                    by: Shift::Bytes(-33),
                },
                Constraint::Offset {
                    dst: cursor,
                    src: cursor,
                    by: Shift::Bytes(-1),
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-68),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: word,
                    src: table,
                },
                Constraint::Escape { ptr: cursor },
                Constraint::Load {
                    dst: read_word,
                    ptr: word,
                },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                [-64, -33, -68].map(|byte| relation.has_escaped(Object::Frame, Some(byte))),
                relation.get(read_word).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(read(true), ([true, true, false], false), "the buffer alone");
        assert_eq!(
            read(false),
            ([true, true, true], true),
            "the control: the frame"
        );
    }

    /// **A cursor a loop steps through a phi out of an object the host
    /// knows ends stays in it.** `p = phi(sp - 33, q); q = p - 1` walks down
    /// from the last byte of the buffer `-64..-32` past its first; `p`
    /// escapes. The buffer lets go and the word at `-68` below it does not.
    /// The control: with no object known, the walk is the frame as one cell,
    /// the word with it.
    #[test]
    fn a_cursor_stepped_through_a_phi_out_of_a_known_object_stays_in_it() {
        let escaped = |known: bool| {
            let (entry, start, cursor, stepped) = (1, 2, 3, 4);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Bytes(-33),
                },
                Constraint::Copy {
                    dst: cursor,
                    src: start,
                },
                Constraint::Copy {
                    dst: cursor,
                    src: stepped,
                },
                Constraint::Offset {
                    dst: stepped,
                    src: cursor,
                    by: Shift::Bytes(-1),
                },
                Constraint::Escape { ptr: cursor },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            [-64, -33, -68].map(|byte| relation.has_escaped(Object::Frame, Some(byte)))
        };
        assert_eq!(escaped(true), [true, true, false], "the buffer alone");
        assert_eq!(escaped(false), [true, true, true], "the control: the frame");
    }

    /// **A displacement made once out of an object the host knows ends
    /// names the byte it moves to.** The stack pointer rests at `-144`, the
    /// first byte of a 16-byte record that ends there; `sp + 16` is the
    /// address of the next object, an `int[2]` at `-128` a call is handed
    /// (`pipe(pip)` after `find_command(name, &entry, ...)`). The escape
    /// lets go of `-128` and every byte above it, `pip[1]` at `-124` among
    /// them, which a read after the call takes from the call; the record
    /// below stays the function's. The control steps the same move around a
    /// loop: a walk out of the record is in it, and lets go of it alone.
    #[test]
    fn a_displacement_out_of_a_known_object_names_the_byte_it_moves_to() {
        let solved = |walked: bool| {
            let (entry, sp, pip, second, read) = (1, 2, 3, 4, 5);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: sp,
                    src: entry,
                    by: Shift::Bytes(-144),
                },
                Constraint::Offset {
                    dst: pip,
                    src: sp,
                    by: Shift::Bytes(16),
                },
                Constraint::Offset {
                    dst: second,
                    src: sp,
                    by: Shift::Bytes(20),
                },
                Constraint::FrameObject {
                    first: -144,
                    bytes: 16,
                    ends: true,
                },
                Constraint::Escape { ptr: pip },
                Constraint::Load {
                    dst: read,
                    ptr: second,
                },
            ];
            if walked {
                constraints.push(Constraint::Copy { dst: sp, src: pip });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                [-144, -128, -124].map(|byte| relation.has_escaped(Object::Frame, Some(byte))),
                relation.get(read).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(
            solved(false),
            ([false, true, true], true),
            "the next object and up"
        );
        assert_eq!(
            solved(true),
            ([true, false, false], false),
            "the control: a walk stays in the record"
        );
    }

    /// The relation of a frame whose stack pointer rests at `-144`, the
    /// first byte of a 16-byte record that ends there, with `pip`, an
    /// `int[2]` at `-128` the host knows ends too where `pip_known`, and the
    /// pointer `second` to `pip[1]` at `-124`; `extra` adds what reaches
    /// through the stack pointer `sp` (2).
    fn record_then_pip(pip_known: bool, extra: &[Constraint]) -> PointsTo {
        let (entry, sp, second) = (1, 2, 9);
        let mut constraints = vec![
            Constraint::Points {
                ptr: entry,
                object: Object::Frame,
                offset: 0,
            },
            Constraint::Offset {
                dst: sp,
                src: entry,
                by: Shift::Bytes(-144),
            },
            Constraint::Offset {
                dst: second,
                src: sp,
                by: Shift::Bytes(20),
            },
            Constraint::FrameObject {
                first: -144,
                bytes: 16,
                ends: true,
            },
        ];
        if pip_known {
            constraints.push(Constraint::FrameObject {
                first: -128,
                bytes: 8,
                ends: true,
            });
        }
        constraints.extend_from_slice(extra);
        solve(&constraints, &AnalysisContext::new(MACHINE))
    }

    /// Whether a word access through `pointer` meets one through `other`.
    fn words_meet(relation: &PointsTo, pointer: Loc, other: Loc) -> bool {
        let word = |pointer: Loc| {
            relation.footprint(SsaVarId::from(pointer), 0, Some(4), PointerSize::Bit64)
        };
        word(pointer).overlaps(&word(other), true)
    }

    /// **An index from the stack pointer, then a displacement, may reach
    /// any byte of the object the index starts in moved that far.** The
    /// RISC shape of `pip[i]` with `pip` at `sp + 16`: `a5 = sp + i * 4`,
    /// then the word at `a5 + 16`. The stack pointer points at a record the
    /// host knows ends, so `a5` is anywhere in the record; `a5 + 16` is then
    /// anywhere in the 16 bytes past it, `pip[1]` among them, and its escape
    /// lets `pip[1]` go. The control is the same displacement from the stack
    /// pointer itself, `sp + 16`, which is `pip[0]` alone.
    #[test]
    fn a_displacement_after_an_index_reaches_the_bytes_moved_that_far() {
        let (sp, a5, t, second) = (2, 3, 4, 9);
        let indexed = [
            Constraint::Offset {
                dst: a5,
                src: sp,
                by: Shift::Unknown,
            },
            Constraint::Offset {
                dst: t,
                src: a5,
                by: Shift::Bytes(16),
            },
            Constraint::Escape { ptr: t },
        ];
        let relation = record_then_pip(false, &indexed);
        assert!(words_meet(&relation, t, second), "pip[i] may be pip[1]");
        assert!(
            relation.has_escaped(Object::Frame, Some(-124)),
            "pip[1] lets go"
        );
        let displaced = [
            Constraint::Offset {
                dst: t,
                src: sp,
                by: Shift::Bytes(16),
            },
            Constraint::Escape { ptr: t },
        ];
        let control = record_then_pip(true, &displaced);
        assert!(
            !words_meet(&control, t, second),
            "the control: pip[0] alone"
        );
    }

    /// **An access and a call's reach through a span run on from its last
    /// byte.** `a5 + 16`, `a5` anywhere in the record at the stack pointer,
    /// is anywhere in `-128..-112`, which is no object the host knows: an
    /// eight-byte access through it may reach `-105`, so it meets the word
    /// at `-108`, and a call writing eight bytes there may write that word.
    /// The control is the same access and call through `sp + 16`, which
    /// reach `-120` at most.
    #[test]
    fn a_span_reaches_on_from_its_last_byte() {
        let (entry, sp, a5, t, beyond, read) = (1, 2, 3, 4, 20, 21);
        let solved = |by: Shift| {
            let relation = record_then_pip(
                false,
                &[
                    Constraint::Offset {
                        dst: a5,
                        src: sp,
                        by,
                    },
                    Constraint::Offset {
                        dst: t,
                        src: a5,
                        by: Shift::Bytes(16),
                    },
                    Constraint::Offset {
                        dst: beyond,
                        src: entry,
                        by: Shift::Bytes(-108),
                    },
                    Constraint::Touch {
                        ptr: t,
                        reached: Reached::From {
                            at: 0,
                            bytes: NonZeroU64::new(8),
                        },
                        reach: Reach {
                            reads: false,
                            writes: true,
                            keeps: false,
                        },
                    },
                    Constraint::Load {
                        dst: read,
                        ptr: beyond,
                    },
                ],
            );
            let access = relation.footprint(SsaVarId::from(t), 0, Some(8), PointerSize::Bit64);
            (
                access.overlaps(
                    &relation.footprint(SsaVarId::from(beyond), 0, Some(4), PointerSize::Bit64),
                    true,
                ),
                relation.get(read).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(
            solved(Shift::Unknown),
            (true, true),
            "past the span's last byte"
        );
        assert_eq!(
            solved(Shift::Bytes(0)),
            (false, false),
            "the control: sp + 16"
        );
    }

    /// **A cursor a loop keeps in memory walks the object it is in.** The
    /// cursor starts at the buffer `-1024..-24` and lives in the slot at
    /// `-16`: each trip loads it, steps it on by 1 or by 32 and stores it
    /// back, a loop that closes through memory alone. Once it names more
    /// bytes of the buffer than a record's pointer would, each step walks:
    /// the cursor is anywhere in the buffer, names a bounded number of
    /// cells, and none past the buffer, the slot it lives in among them.
    /// The control is the solve without the walk, which steps every byte and
    /// span it named on again each round, and runs past the buffer.
    #[test]
    fn a_cursor_kept_in_memory_walks_its_object() {
        let (entry, start, slot, cursor, step, stride) = (1, 2, 3, 4, 5, 6);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -1024,
                    bytes: 1000,
                    ends: true,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Bytes(-1024),
                },
                Constraint::Offset {
                    dst: slot,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Store {
                    ptr: slot,
                    src: start,
                },
                Constraint::Load {
                    dst: cursor,
                    ptr: slot,
                },
                Constraint::Offset {
                    dst: step,
                    src: cursor,
                    by: Shift::Bytes(1),
                },
                Constraint::Offset {
                    dst: stride,
                    src: cursor,
                    by: Shift::Bytes(32),
                },
                Constraint::Store {
                    ptr: slot,
                    src: step,
                },
                Constraint::Store {
                    ptr: slot,
                    src: stride,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(relation.unfinished(), None);
        let named: Vec<(i64, i64)> = relation
            .get(cursor)
            .iter()
            .filter_map(|&pointee| match relation.cell_bytes(pointee) {
                Some((Object::Frame, Some(bytes))) => Some(bytes),
                _ => None,
            })
            .collect();
        assert!(
            named.contains(&(-1024, -25)),
            "anywhere in the buffer: {named:?}"
        );
        assert!(
            named.len() <= 2 * MAX_POINTER_BYTES,
            "a bounded number of cells: {}",
            named.len()
        );
        assert!(
            named.iter().all(|&(_, last)| last < -24),
            "none past the buffer: {named:?}"
        );
    }

    /// **A walk bounded to one buffer still walks another it is handed.**
    /// The cursor of the walk below steps through the buffer `-1024..-24`,
    /// from a byte before it, and is bounded to it; the slot it lives in is
    /// handed a pointer indexed into a second buffer, `-2000..-1500`, besides,
    /// which the solve places once the rest holds still, after the bound. The
    /// cursor walks from there too: it walks each buffer, a byte before the
    /// first an overrun of it, and the frame stays cells of its own. The
    /// control: a bounded walk that moved every cell to its buffer would keep
    /// the cursor out of the second.
    #[test]
    fn a_walk_bounded_to_one_buffer_still_walks_another_it_is_handed() {
        let (entry, start, slot, cursor, step, low, high) = (1, 2, 3, 4, 5, 6, 7);
        let (other, indexed) = (8, 9);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -1024,
                    bytes: 1000,
                    ends: true,
                },
                Constraint::FrameObject {
                    first: -2000,
                    bytes: 500,
                    ends: true,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Bytes(-1024),
                },
                Constraint::Offset {
                    dst: other,
                    src: entry,
                    by: Shift::Bytes(-2000),
                },
                Constraint::Offset {
                    dst: low,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Offset {
                    dst: high,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Copy {
                    dst: slot,
                    src: low,
                },
                Constraint::Copy {
                    dst: slot,
                    src: high,
                },
                Constraint::Store {
                    ptr: slot,
                    src: start,
                },
                Constraint::Load {
                    dst: cursor,
                    ptr: slot,
                },
                Constraint::Offset {
                    dst: step,
                    src: cursor,
                    by: Shift::Bytes(-1),
                },
                Constraint::Store {
                    ptr: slot,
                    src: step,
                },
                Constraint::Offset {
                    dst: indexed,
                    src: other,
                    by: Shift::Indexed(0),
                },
                Constraint::Store {
                    ptr: slot,
                    src: indexed,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(relation.unfinished(), None);
        let named: Vec<_> = relation
            .get(cursor)
            .iter()
            .filter_map(|&pointee| relation.cell_bytes(pointee))
            .collect();
        assert!(
            named.contains(&(Object::Frame, Some((-1024, -25))))
                && named.contains(&(Object::Frame, Some((-2000, -1501)))),
            "each buffer: {named:?}"
        );
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own: {named:?}"
        );
    }

    /// **A cursor a loop keeps in memory, stepped to a byte before its
    /// buffer, walks the buffer.** The buffer `-1024..-24`; the cursor starts
    /// at it and lives in the slot at `-16` or the one at `-8`, whichever the
    /// function picks: each trip loads it, steps it back by 1 or on by 32 and
    /// stores it back, the first step back naming the byte before the
    /// buffer. The host states the frame's floor at `-1100`. Once it names
    /// more bytes than a record's pointer would it walks the buffer and the
    /// gap below it over the floor, the byte before the buffer lying in the
    /// gap: anywhere in either, the frame staying cells of its own. The
    /// controls: no floor the host knows, nothing bounds the byte before the
    /// buffer, and with no buffer the host knows either, the walk is the
    /// frame as one cell.
    #[test]
    fn a_cursor_kept_in_memory_stepped_before_its_buffer_walks_it() {
        let walked = |known: bool, floor: Option<i64>| {
            let (entry, start, slot, cursor, step, stride, low, high) = (1, 2, 3, 4, 5, 6, 7, 8);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Bytes(-1024),
                },
                Constraint::Offset {
                    dst: low,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Offset {
                    dst: high,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Copy {
                    dst: slot,
                    src: low,
                },
                Constraint::Copy {
                    dst: slot,
                    src: high,
                },
                Constraint::Store {
                    ptr: slot,
                    src: start,
                },
                Constraint::Load {
                    dst: cursor,
                    ptr: slot,
                },
                Constraint::Offset {
                    dst: step,
                    src: cursor,
                    by: Shift::Bytes(-1),
                },
                Constraint::Offset {
                    dst: stride,
                    src: cursor,
                    by: Shift::Bytes(32),
                },
                Constraint::Store {
                    ptr: slot,
                    src: step,
                },
                Constraint::Store {
                    ptr: slot,
                    src: stride,
                },
            ];
            if known {
                constraints.push(Constraint::FrameObject {
                    first: -1024,
                    bytes: 1000,
                    ends: true,
                });
            }
            constraints.extend(floor.map(|first| Constraint::FrameFloor { first }));
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            assert_eq!(relation.unfinished(), None, "{known} {floor:?}");
            relation
                .get(cursor)
                .iter()
                .filter_map(|&pointee| relation.cell_bytes(pointee))
                .collect::<Vec<_>>()
        };
        let named = walked(true, Some(-1100));
        assert!(
            named.contains(&(Object::Frame, Some((-1024, -25))))
                && named.contains(&(Object::Frame, Some((-1100, -1025)))),
            "anywhere in the buffer, or below it over the floor: {named:?}"
        );
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own: {named:?}"
        );
        assert!(
            walked(true, None).contains(&(Object::Frame, None)),
            "the control: no floor the host knows"
        );
        assert!(
            walked(false, None).contains(&(Object::Frame, None)),
            "the control: no buffer the host knows"
        );
    }

    /// **A cursor a loop keeps in memory walks the objects its bytes are
    /// in.** Two buffers the host knows lie side by side, `-1024..-524` and
    /// `-524..-24`; the cursor starts at the first buffer, or 32 bytes past
    /// anywhere in it (`buf + strlen(buf) + 32`), which runs into the
    /// second, and lives in the slot at `-16` or the one at `-8`, whichever
    /// the function picks: each trip loads it, steps it on by 1 or by 32 and
    /// stores it back, a step no fixed address makes a walk before the solve
    /// names its bytes. Its bytes are in one buffer or in either, and once it
    /// names more of them than a record's pointer would it walks the two:
    /// anywhere in their bytes, the frame staying cells of its own. With the
    /// second buffer starting 4 bytes after the first ends, the bytes
    /// between lie in a gap no other object overlaps, and it walks the two
    /// and the gap. The control: no object known, nothing bounds the bytes
    /// it names, and the walk is the frame as one cell.
    #[test]
    fn a_cursor_kept_in_memory_walks_the_objects_its_bytes_are_in() {
        let walked = |second: Option<i64>| {
            let (entry, start, slot, cursor, step, stride) = (1, 2, 3, 4, 5, 6);
            let (anywhere, past, low, high) = (7, 8, 9, 10);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Bytes(-1024),
                },
                Constraint::Offset {
                    dst: anywhere,
                    src: start,
                    by: Shift::Unknown,
                },
                Constraint::Offset {
                    dst: past,
                    src: anywhere,
                    by: Shift::Bytes(32),
                },
                Constraint::Store {
                    ptr: slot,
                    src: past,
                },
                Constraint::Offset {
                    dst: low,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Offset {
                    dst: high,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Copy {
                    dst: slot,
                    src: low,
                },
                Constraint::Copy {
                    dst: slot,
                    src: high,
                },
                Constraint::Store {
                    ptr: slot,
                    src: start,
                },
                Constraint::Load {
                    dst: cursor,
                    ptr: slot,
                },
                Constraint::Offset {
                    dst: step,
                    src: cursor,
                    by: Shift::Bytes(1),
                },
                Constraint::Offset {
                    dst: stride,
                    src: cursor,
                    by: Shift::Bytes(32),
                },
                Constraint::Store {
                    ptr: slot,
                    src: step,
                },
                Constraint::Store {
                    ptr: slot,
                    src: stride,
                },
            ];
            if let Some(second) = second {
                constraints.extend([
                    Constraint::FrameObject {
                        first: -1024,
                        bytes: 500,
                        ends: true,
                    },
                    Constraint::FrameObject {
                        first: second,
                        bytes: u64::try_from(-24 - second).unwrap_or_default(),
                        ends: true,
                    },
                ]);
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            assert_eq!(relation.unfinished(), None, "{second:?}");
            relation
                .get(cursor)
                .iter()
                .filter_map(|&pointee| relation.cell_bytes(pointee))
                .collect::<Vec<_>>()
        };
        let named = walked(Some(-524));
        assert!(
            named.contains(&(Object::Frame, Some((-1024, -25)))),
            "anywhere in the two: {named:?}"
        );
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own: {named:?}"
        );
        let named = walked(Some(-520));
        assert!(
            named.contains(&(Object::Frame, Some((-1024, -25)))),
            "anywhere in the two and the gap between: {named:?}"
        );
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own, a gap between: {named:?}"
        );
        assert!(
            walked(None).contains(&(Object::Frame, None)),
            "the control: no object known"
        );
    }

    /// **A pointer to any of bytes the host knows objects hold is in one of
    /// the objects they meet.** The buffer `-1576..-552` and the object
    /// after it, `-552..-136`, which end. Bytes in the buffer are in it; bytes
    /// from a byte before it to a byte in the object after are in one of the
    /// two, the overrun at one end no reach of the bytes beside, as are bytes
    /// from the buffer running past the object after; bytes before the
    /// buffer to bytes past the object after, overruns at both ends, run
    /// below the lowest object, where nothing bounds them. Bytes in the
    /// buffer running into an object after a gap are in the buffer, the gap
    /// or the object, and bytes above the last object are in the gap from it
    /// to the entry stack pointer. The control: bytes below the lowest
    /// object, which nothing bounds.
    #[test]
    fn a_pointer_to_any_of_known_bytes_is_in_the_objects_they_meet() {
        let mut declared = DeclaredObjects::NONE;
        declared.insert(-1576, -552, true);
        declared.insert(-552, -136, true);
        assert_eq!(
            declared.holding(-1544, -1000),
            Some((-1576, -552)),
            "in the buffer"
        );
        assert_eq!(
            declared.holding(-1577, -137),
            Some((-1576, -136)),
            "a byte before the buffer into the object after"
        );
        assert_eq!(
            declared.holding(-1577, -553),
            Some((-1576, -552)),
            "a byte before the buffer"
        );
        assert_eq!(
            declared.holding(-1544, -100),
            Some((-1576, -136)),
            "past the object after"
        );
        assert_eq!(declared.holding(-1577, -100), None, "overruns at both ends");
        let mut apart = DeclaredObjects::NONE;
        apart.insert(-1576, -552, true);
        apart.insert(-540, -136, true);
        assert_eq!(
            apart.holding(-1544, -500),
            Some((-1576, -136)),
            "a gap between"
        );
        assert_eq!(apart.holding(-550, -545), Some((-552, -540)), "in the gap");
        assert_eq!(
            declared.holding(-100, -50),
            Some((-136, 0)),
            "above the last"
        );
        assert_eq!(
            declared.holding(-1700, -1600),
            None,
            "the control: below the lowest"
        );
    }

    /// **A cursor handed buffers apart walks each, and the gaps it is handed
    /// bytes of.** The host knows the buffer `-64..-32` and the word
    /// `-20..-16`, and the stack arguments `8..24`. A loop keeps a cursor in
    /// the slot at `-12` or the one at `-8`, whichever the function picks, a
    /// step no fixed address makes a walk before the solve names its bytes,
    /// and steps it a byte a trip from the buffer,
    /// from `-28`, a local in the gap between
    /// the two objects, from the stack argument at `8`, and from a string of
    /// the image, as `nsis`'s string copies do: it walks the buffer, the gap
    /// from `-32` to `-20` the local lies in, and the stack arguments, each
    /// bounded, and the frame stays cells of its own, the word among them.
    /// The control: the buffer unknown to the host, nothing bounds the bytes
    /// below the word, and the walk is the frame as one cell.
    #[test]
    fn a_cursor_handed_buffers_apart_walks_each_and_its_gaps() {
        let walked = |buffer_known: bool| {
            let (entry, buffer, local, argument, string, slot, cursor, step) =
                (1, 2, 3, 4, 5, 6, 7, 8);
            let (low, high) = (9, 10);
            let mut constraints = vec![
                Constraint::StackArguments {
                    first: 8,
                    bytes: 16,
                },
                Constraint::FrameObject {
                    first: -20,
                    bytes: 4,
                    ends: true,
                },
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Points {
                    ptr: string,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Offset {
                    dst: low,
                    src: entry,
                    by: Shift::Bytes(-12),
                },
                Constraint::Offset {
                    dst: high,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Copy {
                    dst: slot,
                    src: low,
                },
                Constraint::Copy {
                    dst: slot,
                    src: high,
                },
                Constraint::Store {
                    ptr: slot,
                    src: string,
                },
                Constraint::Load {
                    dst: cursor,
                    ptr: slot,
                },
                Constraint::Offset {
                    dst: step,
                    src: cursor,
                    by: Shift::Bytes(1),
                },
                Constraint::Store {
                    ptr: slot,
                    src: step,
                },
            ];
            for (ptr, by) in [(buffer, -64), (local, -28), (argument, 8)] {
                constraints.extend([
                    Constraint::Offset {
                        dst: ptr,
                        src: entry,
                        by: Shift::Bytes(by),
                    },
                    Constraint::Store {
                        ptr: slot,
                        src: ptr,
                    },
                ]);
            }
            if buffer_known {
                constraints.push(Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            assert_eq!(relation.unfinished(), None, "{buffer_known}");
            relation
                .get(cursor)
                .iter()
                .filter_map(|&pointee| relation.cell_bytes(pointee))
                .filter(|(object, _)| *object == Object::Frame)
                .collect::<Vec<_>>()
        };
        let named = walked(true);
        for (bytes, what) in [
            ((-64, -33), "the buffer"),
            ((-32, -21), "the gap the local lies in"),
            ((8, 23), "the stack arguments"),
        ] {
            assert!(
                named.contains(&(Object::Frame, Some(bytes))),
                "{what}: {named:?}"
            );
        }
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own: {named:?}"
        );
        assert!(
            named
                .iter()
                .all(|(_, bytes)| bytes.is_some_and(|(first, last)| last < -20 || first >= -16)),
            "none in the word: {named:?}"
        );
        let named = walked(false);
        assert!(
            named.contains(&(Object::Frame, None)),
            "the control: no buffer known: {named:?}"
        );
    }

    /// **A walk running from the frame's own bytes into its stack arguments
    /// is bounded in each.** A pointer that may point at any of forty halves
    /// of the record `-96..-16`, or at byte `-100` below it, is moved 40
    /// bytes on, and the walk that makes
    /// is bounded to the record, the gap above it up to the entry stack
    /// pointer, and the stack arguments `4..12`; moved 8 bytes further into
    /// a pointer that may also point at the halves, the gap's bytes run past
    /// the entry stack pointer, over the return address, into the stack
    /// arguments. They lie in the gap and in the stack arguments, the return
    /// address being no byte of the frame's, and the frame stays cells of
    /// its own, as it does where a cursor from them steps on a byte each
    /// round, and where an index is added to them. The control: with no
    /// floor known,
    /// nothing bounds byte `-100`, below the lowest object, and the frame is
    /// one cell.
    #[test]
    fn a_walk_into_the_stack_arguments_is_bounded_in_each_area() {
        let solved = |floor: Option<i64>| {
            let (entry, any, far, farther, cursor, step, indexed) = (1, 2, 3, 4, 6, 7, 8);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::StackArguments { first: 4, bytes: 8 },
                Constraint::FrameObject {
                    first: -96,
                    bytes: 80,
                    ends: true,
                },
            ];
            constraints.extend(floor.map(|first| Constraint::FrameFloor { first }));
            for half in 0..40 {
                let at = 10 + half;
                constraints.push(Constraint::Offset {
                    dst: at,
                    src: entry,
                    by: Shift::Bytes(-96 + 2 * i64::from(half)),
                });
                constraints.push(Constraint::Copy { dst: any, src: at });
                constraints.push(Constraint::Copy {
                    dst: farther,
                    src: at,
                });
            }
            constraints.push(Constraint::Offset {
                dst: 5,
                src: entry,
                by: Shift::Bytes(-100),
            });
            constraints.push(Constraint::Copy { dst: any, src: 5 });
            constraints.push(Constraint::Offset {
                dst: far,
                src: any,
                by: Shift::Bytes(40),
            });
            constraints.push(Constraint::Offset {
                dst: farther,
                src: far,
                by: Shift::Bytes(8),
            });
            constraints.extend([
                Constraint::Copy {
                    dst: cursor,
                    src: farther,
                },
                Constraint::Offset {
                    dst: step,
                    src: cursor,
                    by: Shift::Bytes(1),
                },
                Constraint::Copy {
                    dst: cursor,
                    src: step,
                },
                Constraint::Offset {
                    dst: indexed,
                    src: farther,
                    by: Shift::Indexed(0),
                },
            ]);
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            assert_eq!(relation.unfinished(), None, "{floor:?}");
            let named = |var: u32| {
                relation
                    .get(var)
                    .iter()
                    .map(|&pointee| relation.cell_bytes(pointee))
                    .collect::<Vec<_>>()
            };
            (named(farther), named(cursor), named(indexed))
        };
        let (farther, cursor, indexed) = solved(Some(-128));
        for (name, named) in [("the cursor", &cursor), ("the index", &indexed)] {
            assert!(
                !named.contains(&Some((Object::Frame, None))),
                "{name}: the frame stays cells of its own: {named:?}"
            );
            assert!(!named.is_empty(), "{name}");
        }
        assert!(
            !farther.contains(&Some((Object::Frame, None))),
            "the frame stays cells of its own: {farther:?}"
        );
        assert!(
            farther.contains(&Some((Object::Frame, Some((4, 11))))),
            "the stack arguments: {farther:?}"
        );
        assert!(
            solved(None).0.contains(&Some((Object::Frame, None))),
            "the control: the frame is one cell"
        );
    }

    /// **A pointer moved below the frame's floor leaves the frame.** A value
    /// that may point at any of twenty words of the frame is compared with a
    /// constant, a difference nothing reads (`cmp eax, 0xbadf00d`), which
    /// moves it some 195 MB below the 128 bytes the function's stack pointer
    /// goes: no byte of its frame, but the stack beneath it, which its
    /// callees write at will. The frame's words stay cells of their own. The
    /// control: with no floor known, the difference names bytes of the
    /// frame no object bounds, and walking them makes the frame one cell.
    #[test]
    fn a_pointer_moved_below_the_frames_floor_leaves_the_frame() {
        let solved = |floor: Option<i64>| {
            let (entry, any, far) = (1, 2, 3);
            let mut constraints = vec![Constraint::Points {
                ptr: entry,
                object: Object::Frame,
                offset: 0,
            }];
            constraints.extend(floor.map(|first| Constraint::FrameFloor { first }));
            for word in 0..20 {
                let at = 10 + word;
                constraints.push(Constraint::Offset {
                    dst: at,
                    src: entry,
                    by: Shift::Bytes(-4 - 4 * i64::from(word)),
                });
                constraints.push(Constraint::Copy { dst: any, src: at });
            }
            constraints.push(Constraint::Offset {
                dst: far,
                src: any,
                by: Shift::Bytes(-0x0bad_f00d),
            });
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            assert_eq!(relation.unfinished(), None, "{floor:?}");
            let named = |var: u32| {
                relation
                    .get(var)
                    .iter()
                    .map(|&pointee| (pointee, relation.cell_bytes(pointee)))
                    .collect::<Vec<_>>()
            };
            (named(any), named(far))
        };
        let (any, far) = solved(Some(-128));
        assert!(
            !far.is_empty()
                && far
                    .iter()
                    .all(|(_, bytes)| matches!(bytes, Some((Object::Beneath, _)))),
            "the stack beneath the frame: {far:?}"
        );
        assert_eq!(any.len(), 20, "the words: {any:?}");
        assert!(
            any.iter()
                .all(|(_, bytes)| matches!(bytes, Some((Object::Frame, Some(_))))),
            "cells of their own: {any:?}"
        );
        let (any, _) = solved(None);
        assert!(
            any.iter()
                .any(|(_, bytes)| *bytes == Some((Object::Frame, None))),
            "the control: the frame is one cell: {any:?}"
        );
    }

    /// **A record of no known end holding objects that end lies between the
    /// objects around it.** The record `-144..-28` is known by the members
    /// the function touches, two of which calls state the sizes of,
    /// `-116..-84` and `-60..-28`, one holding a smaller one, `-60..-56`;
    /// below lies the buffer `-736..-144`, above the word `-20..-16`. A byte
    /// in a member, or the record's, is in the record, which may run past
    /// its bytes, but not into the buffer or the word: `-144..-20`. The
    /// buffer and the word stay objects of their own. The control: with no
    /// buffer below and no floor known, the record may run down without end,
    /// and nothing bounds a byte of it.
    #[test]
    fn a_record_of_no_known_end_lies_between_the_objects_around_it() {
        let declared = |buffer: bool| {
            let mut declared = DeclaredObjects::of(FrameSpace {
                arguments: Some((4, 8)),
                floor: None,
            });
            declared.insert(-144, -28, false);
            declared.insert(-116, -84, true);
            declared.insert(-60, -28, true);
            declared.insert(-60, -56, true);
            declared.insert(-20, -16, true);
            if buffer {
                declared.insert(-736, -144, true);
            }
            declared
        };
        let bounded = declared(true);
        for byte in [-144, -100, -58, -50, -24] {
            assert_eq!(bounded.containing(byte), Some((-144, -20)), "byte {byte}");
        }
        assert_eq!(bounded.containing(-200), Some((-736, -144)), "the buffer");
        assert_eq!(bounded.containing(-18), Some((-20, -16)), "the word");
        assert_eq!(
            bounded.holding(-60, -40),
            Some((-144, -20)),
            "a span of a member"
        );
        assert_eq!(declared(false).containing(-50), None, "the control");
    }

    /// **The objects the host knows that end tile each area of the frame.**
    /// The buffer `-64..-32` and the word `-20..-16` end; a record known by
    /// its touched members, `-30..-26`, may run past them; the stack
    /// arguments are `8..24`. A byte in the buffer is in it; one between the
    /// two, the record's among them, in the gap `-32..-20`, which an escape
    /// of its address lets go of from it up; one above the word in the gap
    /// up to the entry stack pointer; a stack argument in the stack
    /// arguments; bytes from the buffer to the top in every object and gap
    /// between. Nothing bounds a byte below the buffer where the host knows
    /// no floor of the frame, and where it does, the gap from the floor up
    /// bounds it, and nothing a byte below the floor. Nothing bounds the
    /// return address or the caller's bytes, nor a byte of the gap where a
    /// record of no known end runs into the buffer. The control: with no
    /// object known, nothing bounds a byte of the frame's own.
    #[test]
    fn known_objects_tile_each_area_of_the_frame() {
        let space = FrameSpace {
            arguments: Some((8, 24)),
            floor: None,
        };
        let mut declared = DeclaredObjects::of(space);
        declared.insert(-64, -32, true);
        declared.insert(-20, -16, true);
        declared.insert(-30, -26, false);
        assert_eq!(declared.containing(-48), Some((-64, -32)), "the buffer");
        assert_eq!(
            declared.containing(-32),
            Some((-32, -20)),
            "its end: the gap"
        );
        assert_eq!(
            declared.containing(-28),
            Some((-32, -20)),
            "the record's gap"
        );
        assert_eq!(declared.containing(-8), Some((-16, 0)), "above the word");
        assert_eq!(declared.containing(12), Some((8, 24)), "a stack argument");
        assert_eq!(declared.spanning(-48, -8), Some((-64, 0)), "to the top");
        assert_eq!(
            declared.escaping(-24, -24),
            Some((-24, -20)),
            "an escape from the gap: from it up"
        );
        assert_eq!(
            declared.escaping(-40, -40),
            Some((-64, -32)),
            "an escape from the buffer: all of it"
        );
        for byte in [-65, 4, 24] {
            assert_eq!(declared.containing(byte), None, "nothing bounds {byte}");
        }
        let mut floored = declared.clone();
        floored.space.floor = Some(-100);
        assert_eq!(
            floored.containing(-65),
            Some((-100, -64)),
            "below the lowest object, over the floor"
        );
        assert_eq!(floored.containing(-101), None, "below the floor");
        let mut running = declared.clone();
        running.insert(-36, -28, false);
        assert_eq!(
            running.containing(-30),
            None,
            "a record of no known end running into the buffer"
        );
        assert_eq!(
            DeclaredObjects::of(space).containing(-8),
            None,
            "the control: no object known"
        );
    }

    /// **A cursor that starts a byte before its buffer walks the buffer.**
    /// The cursor starts at `p - 1` of a pointer anywhere in the buffer
    /// `-1024..-24` (`buf + strlen(buf) - 1`), a span running one byte below
    /// it, and lives in the slot at `-16`: each trip loads it, steps it on by
    /// 1 or by 32 and stores it back. It walks the buffer, a byte before it
    /// being an overrun of it, and the frame stays cells of its own. Where
    /// an object of the frame lies just below the buffer, the span runs into
    /// it, and the cursor, in one of the two, walks the two. Starting 16
    /// bytes before the buffer, in the object below, which ends 6 bytes
    /// before the buffer, it is in that object, the gap after it, or the
    /// buffer, and walks the three. The control: the object below may run
    /// past its bytes, so nothing bounds the bytes below the buffer, and the
    /// walk is the frame as one cell.
    #[test]
    fn a_cursor_starting_a_byte_before_its_buffer_walks_the_buffer() {
        let walked = |below: Option<(u64, i64, bool)>| {
            let (entry, anywhere, start, home, cursor, step, stride) = (1, 2, 3, 4, 5, 6, 7);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -1024,
                    bytes: 1000,
                    ends: true,
                },
                Constraint::Offset {
                    dst: anywhere,
                    src: entry,
                    by: Shift::Indexed(-1024),
                },
                Constraint::Offset {
                    dst: start,
                    src: anywhere,
                    by: Shift::Bytes(below.map_or(-1, |(_, before, _)| before)),
                },
                Constraint::Offset {
                    dst: home,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Store {
                    ptr: home,
                    src: start,
                },
                Constraint::Load {
                    dst: cursor,
                    ptr: home,
                },
                Constraint::Offset {
                    dst: step,
                    src: cursor,
                    by: Shift::Bytes(1),
                },
                Constraint::Offset {
                    dst: stride,
                    src: cursor,
                    by: Shift::Bytes(32),
                },
                Constraint::Store {
                    ptr: home,
                    src: step,
                },
                Constraint::Store {
                    ptr: home,
                    src: stride,
                },
            ];
            if let Some((bytes, _, ends)) = below {
                constraints.push(Constraint::FrameObject {
                    first: -1100,
                    bytes,
                    ends,
                });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            assert_eq!(relation.unfinished(), None, "{below:?}");
            relation
                .get(cursor)
                .iter()
                .filter_map(|&pointee| relation.cell_bytes(pointee))
                .collect::<Vec<_>>()
        };
        let named = walked(None);
        assert!(
            named.contains(&(Object::Frame, Some((-1024, -25)))),
            "anywhere in the buffer: {named:?}"
        );
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own: {named:?}"
        );
        let named = walked(Some((76, -1, true)));
        assert!(
            named.contains(&(Object::Frame, Some((-1100, -25)))),
            "anywhere in the two: {named:?}"
        );
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own, an object below: {named:?}"
        );
        let named = walked(Some((70, -16, true)));
        assert!(
            named.contains(&(Object::Frame, Some((-1100, -25)))),
            "anywhere in the two and the gap between: {named:?}"
        );
        assert!(
            !named.contains(&(Object::Frame, None)),
            "the frame stays cells of its own, a gap between: {named:?}"
        );
        assert!(
            walked(Some((70, -16, false))).contains(&(Object::Frame, None)),
            "the control: an object below of no known end bounds nothing"
        );
    }

    /// **A cursor kept at a fixed address walks from its first step.** The
    /// cursor starts anywhere in the buffer `-1024..-24` (`buf + strlen(buf)`)
    /// and lives in the slot at `-16` of the frame, in a global of the
    /// image, or in a field of a record whose address the function loads:
    /// each trip loads it, steps it on by 1 and stores it back. The address
    /// is formed at a fixed byte of one root, so the store flows to the load
    /// as a copy does, and the step is a walk before the solve names
    /// anything: the cursor never points past the buffer, its first step
    /// included.
    #[test]
    fn a_cursor_kept_at_a_fixed_address_walks_from_its_first_step() {
        let past = |home: &[Constraint]| {
            let (entry, start, slot, cursor, step) = (1, 2, 3, 4, 5);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -1024,
                    bytes: 1000,
                    ends: true,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Indexed(-1024),
                },
            ];
            constraints.extend_from_slice(home);
            let relation = solve(
                &[
                    constraints.as_slice(),
                    &[
                        Constraint::Store {
                            ptr: slot,
                            src: start,
                        },
                        Constraint::Load {
                            dst: cursor,
                            ptr: slot,
                        },
                        Constraint::Offset {
                            dst: step,
                            src: cursor,
                            by: Shift::Bytes(1),
                        },
                        Constraint::Store {
                            ptr: slot,
                            src: step,
                        },
                    ],
                ]
                .concat(),
                &AnalysisContext::new(MACHINE),
            );
            assert_eq!(relation.unfinished(), None);
            [cursor, step]
                .into_iter()
                .flat_map(|pointer| relation.get(pointer).iter().copied())
                .filter_map(|pointee| match relation.cell_bytes(pointee) {
                    Some((Object::Frame, Some((first, last)))) if last >= -24 => {
                        Some((first, last))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let in_frame = Constraint::Offset {
            dst: 3,
            src: 1,
            by: Shift::Bytes(-16),
        };
        let in_image = Constraint::Points {
            ptr: 3,
            object: Object::Image,
            offset: 0x4000,
        };
        let in_record = [
            Constraint::Load { dst: 6, ptr: 1 },
            Constraint::Offset {
                dst: 3,
                src: 6,
                by: Shift::Bytes(12),
            },
        ];
        assert_eq!(past(&[in_frame]), [], "a slot of the frame");
        assert_eq!(past(&[in_image]), [], "a global of the image");
        assert_eq!(past(&in_record), [], "a field of a record");
    }

    /// **A span lets the frame go only where an access through it may
    /// straddle the entry stack pointer.** MIPS `-O0` fills a buffer at
    /// `-40` of a frame reaching down to `-72`, whose objects the host does
    /// not know, through `fp + 24 + i + 8`, the counter at `-48` the address
    /// it indexes from: the index may be anywhere in the frame, and moved 8
    /// on, its byte store runs into the caller's bytes. A byte store made
    /// there touches the caller's bytes alone, which anyone holds, and
    /// shares no object of the frame: the buffer's escape lets it and the
    /// bytes above it go, and the counter keeps a table's address. The
    /// control, the buffer not escaping: an eight-byte access through the
    /// same span may straddle the entry from `-7`, and lets the frame go
    /// from there up, and no lower.
    #[test]
    fn a_span_lets_the_frame_go_where_an_access_may_straddle_the_entry() {
        let solved = |bytes: u32, escapes: bool| {
            let (entry, buffer, folded, moved, element, table, read_counter, stored) =
                (1, 2, 3, 4, 5, 6, 7, 8);
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameFloor { first: -72 },
                Constraint::Offset {
                    dst: buffer,
                    src: entry,
                    by: Shift::Bytes(-40),
                },
                Constraint::Offset {
                    dst: folded,
                    src: entry,
                    by: Shift::Bytes(-48),
                },
                Constraint::Offset {
                    dst: moved,
                    src: folded,
                    by: Shift::Unknown,
                },
                Constraint::Offset {
                    dst: element,
                    src: moved,
                    by: Shift::Bytes(8),
                },
                Constraint::Width {
                    ptr: element,
                    bytes: Some(bytes),
                },
                Constraint::Store {
                    ptr: element,
                    src: stored,
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x2_fd54,
                },
                Constraint::Store {
                    ptr: folded,
                    src: table,
                },
                Constraint::Load {
                    dst: read_counter,
                    ptr: folded,
                },
            ];
            if escapes {
                constraints.push(Constraint::Escape { ptr: buffer });
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            (
                [-48, -44, -40, -8, -7].map(|byte| relation.has_escaped(Object::Frame, Some(byte))),
                relation.get(read_counter).contains(&UNKNOWN_LOC),
            )
        };
        assert_eq!(
            solved(1, true),
            ([false, false, true, true, true], false),
            "the buffer and the bytes above it escape, and not the counter"
        );
        assert_eq!(
            solved(1, false),
            ([false, false, false, false, false], false),
            "the control: a byte store straddles nothing"
        );
        assert_eq!(
            solved(8, false),
            ([false, false, false, false, true], false),
            "the control: an eight-byte access may straddle the entry from -7"
        );
    }

    /// **A span running into the caller's bytes lets go of what is written
    /// through it, and not of what its frame bytes hold.** `t`, anywhere in
    /// `-8..8` (a cursor anywhere in the object `-16..0`, moved 8 on), the
    /// frame's bytes `-8..0` and the caller's `0..8` ([`Cells::span`]), reads
    /// what may be anywhere as well as the slot at `-8`, and what is stored
    /// through it may land in the caller's bytes; the address the slot at
    /// `-8` holds of its own is not handed to anything. The control: what
    /// is written through `t` is in what may be anywhere.
    #[test]
    fn a_span_past_the_entry_lets_go_of_writes_alone() {
        let (entry, cursor, t, slot, own, written, read) = (1, 3, 4, 5, 6, 7, 8);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -16,
                    bytes: 16,
                    ends: true,
                },
                Constraint::Offset {
                    dst: cursor,
                    src: entry,
                    by: Shift::Indexed(-16),
                },
                Constraint::Offset {
                    dst: t,
                    src: cursor,
                    by: Shift::Bytes(8),
                },
                Constraint::Offset {
                    dst: slot,
                    src: entry,
                    by: Shift::Bytes(-8),
                },
                Constraint::Points {
                    ptr: own,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: slot,
                    src: own,
                },
                Constraint::Points {
                    ptr: written,
                    object: Object::Image,
                    offset: 0x8000,
                },
                Constraint::Store {
                    ptr: t,
                    src: written,
                },
                Constraint::Load { dst: read, ptr: t },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(relation.unfinished(), None);
        let held: Vec<_> = relation
            .get(t)
            .iter()
            .map(|&pointee| relation.cell_bytes(pointee))
            .collect();
        assert!(
            held.contains(&Some((Object::Frame, Some((-8, -1)))))
                && held.contains(&Some((Object::Caller, Some((0, 7))))),
            "t is anywhere in -8..8, the frame's bytes and the caller's: {held:?}"
        );
        assert!(
            relation.get(read).contains(&UNKNOWN_LOC),
            "a read through t reads anything"
        );
        assert_eq!(
            image_bytes(&relation, read),
            BTreeSet::from([0x1000, 0x8000]),
            "and the slot, and what is written through t"
        );
        assert_eq!(
            image_bytes(&relation, UNKNOWN_LOC),
            BTreeSet::from([0x8000]),
            "what is written through t is let go, and the slot's own is not"
        );
    }

    /// **A span over an escaped object lets go of what is written through it
    /// alone.** `t` is anywhere in -24..-8, from `buf` (-32..-16) into the
    /// slot at -12, which holds its own pointer; `t` escapes, and with it the
    /// object its first byte lies in, `buf`. A read through `t` reads
    /// anything and the slot's pointer; what is written through `t` reaches
    /// the escaped bytes and is let go; the slot's own pointer, which never
    /// escaped, is not.
    #[test]
    fn a_span_over_an_escaped_object_lets_go_of_writes_alone() {
        let (entry, cursor, t, slot, own, written, read) = (1, 2, 3, 4, 5, 6, 7);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -32,
                    bytes: 16,
                    ends: true,
                },
                Constraint::FrameObject {
                    first: -12,
                    bytes: 4,
                    ends: true,
                },
                Constraint::Offset {
                    dst: cursor,
                    src: entry,
                    by: Shift::Indexed(-32),
                },
                Constraint::Offset {
                    dst: t,
                    src: cursor,
                    by: Shift::Bytes(8),
                },
                Constraint::Escape { ptr: t },
                Constraint::Offset {
                    dst: slot,
                    src: entry,
                    by: Shift::Bytes(-12),
                },
                Constraint::Points {
                    ptr: own,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: slot,
                    src: own,
                },
                Constraint::Points {
                    ptr: written,
                    object: Object::Image,
                    offset: 0x8000,
                },
                Constraint::Store {
                    ptr: t,
                    src: written,
                },
                Constraint::Load { dst: read, ptr: t },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(relation.unfinished(), None);
        assert!(
            relation.get(t).iter().any(|&pointee| {
                relation.cell_bytes(pointee) == Some((Object::Frame, Some((-24, -9))))
            }),
            "t is anywhere in -24..-8"
        );
        assert!(
            relation.get(read).contains(&UNKNOWN_LOC),
            "a read through t reads the escaped bytes, which hold anything"
        );
        assert!(
            image_bytes(&relation, read).contains(&0x1000),
            "and the slot's pointer"
        );
        assert_eq!(
            image_bytes(&relation, UNKNOWN_LOC),
            BTreeSet::from([0x8000]),
            "what is written through t is let go, and the slot's own pointer is not"
        );
    }

    /// **A call reaching through a span running past an object reaches the
    /// object alone.** `t` is anywhere in -24..-8, from `buf` (-32..-16) into
    /// the slot at -12; a call reads and writes through `t` with no stated
    /// length. `buf`'s word at -24 may now hold anything; the slot past `buf`
    /// holds its own pointer alone, and lets none of it go: an access through
    /// `t` past `buf` is an overrun, as an escape through it is
    /// ([`Cells::escape_from`]).
    #[test]
    fn a_call_through_a_span_past_an_object_reaches_the_object_alone() {
        let (entry, cursor, t, slot, own, word, read_word, read_slot) = (1, 2, 3, 4, 5, 6, 7, 8);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -32,
                    bytes: 16,
                    ends: true,
                },
                Constraint::FrameObject {
                    first: -12,
                    bytes: 4,
                    ends: true,
                },
                Constraint::Offset {
                    dst: cursor,
                    src: entry,
                    by: Shift::Indexed(-32),
                },
                Constraint::Offset {
                    dst: t,
                    src: cursor,
                    by: Shift::Bytes(8),
                },
                Constraint::Offset {
                    dst: slot,
                    src: entry,
                    by: Shift::Bytes(-12),
                },
                Constraint::Points {
                    ptr: own,
                    object: Object::Image,
                    offset: 0x1000,
                },
                Constraint::Store {
                    ptr: slot,
                    src: own,
                },
                Constraint::Touch {
                    ptr: t,
                    reached: Reached::From { at: 0, bytes: None },
                    reach: Reach {
                        writes: true,
                        reads: true,
                        keeps: false,
                    },
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-24),
                },
                Constraint::Load {
                    dst: read_word,
                    ptr: word,
                },
                Constraint::Load {
                    dst: read_slot,
                    ptr: slot,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert_eq!(relation.unfinished(), None);
        assert!(
            relation.get(t).iter().any(|&pointee| {
                relation.cell_bytes(pointee) == Some((Object::Frame, Some((-24, -9))))
            }),
            "t is anywhere in -24..-8"
        );
        assert!(
            relation.get(read_word).contains(&UNKNOWN_LOC),
            "buf's word may hold anything"
        );
        assert!(
            !relation.get(read_slot).contains(&UNKNOWN_LOC),
            "the slot past buf is not written"
        );
        assert_eq!(image_bytes(&relation, read_slot), BTreeSet::from([0x1000]));
        assert!(
            image_bytes(&relation, UNKNOWN_LOC).is_empty(),
            "and lets none of its pointer go"
        );
    }

    /// **An index through a span running into the next object stays in the
    /// two.** `t`, `cursor + 16` with `cursor` anywhere in `buf` (-64..-32),
    /// is anywhere in -48..-16, in `buf` or in `next` (-32..-16) beside it:
    /// an access through `t` at an index nothing bounds lies in one of them,
    /// and is apart from the slot at -100. `which`'s `main` keeps a record
    /// pointer at -120 apart from the heap stores through what a cursor into
    /// its line buffer reaches. The control: where the host knows no object
    /// at -32, the bytes past `buf` are a gap up to the entry stack pointer,
    /// and the access may be anywhere in `buf` and the gap, still apart from
    /// the slot below.
    #[test]
    fn an_index_through_a_span_into_the_next_object_stays_in_the_two() {
        let (entry, cursor, t, slot, at_24, read_slot, read_24) = (1, 2, 3, 4, 5, 6, 7);
        let solved = |next_known: bool| {
            let mut constraints = vec![
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                },
                Constraint::FrameObject {
                    first: -100,
                    bytes: 8,
                    ends: true,
                },
                Constraint::Offset {
                    dst: cursor,
                    src: entry,
                    by: Shift::Indexed(-64),
                },
                Constraint::Offset {
                    dst: t,
                    src: cursor,
                    by: Shift::Bytes(16),
                },
                Constraint::Offset {
                    dst: slot,
                    src: entry,
                    by: Shift::Bytes(-100),
                },
                Constraint::Offset {
                    dst: at_24,
                    src: entry,
                    by: Shift::Bytes(-24),
                },
                Constraint::Load {
                    dst: read_slot,
                    ptr: slot,
                },
                Constraint::Load {
                    dst: read_24,
                    ptr: at_24,
                },
            ];
            if next_known {
                constraints.push(Constraint::FrameObject {
                    first: -32,
                    bytes: 16,
                    ends: true,
                });
            }
            solve(&constraints, &AnalysisContext::new(MACHINE))
        };
        let relation = solved(true);
        assert_eq!(relation.unfinished(), None);
        assert_eq!(
            relation
                .get(t)
                .iter()
                .map(|&pointee| relation.cell_bytes(pointee))
                .collect::<Vec<_>>(),
            vec![Some((Object::Frame, Some((-48, -17))))],
            "t is anywhere in -48..-16"
        );
        let indexed = |relation: &PointsTo| {
            relation.footprint(SsaVarId::from(t), 0, None, PointerSize::Bit64)
        };
        let slot_word = relation.footprint(SsaVarId::from(slot), 0, Some(8), PointerSize::Bit64);
        assert_eq!(
            indexed(&relation),
            Footprint::Placed {
                spans: vec![(Object::Frame, Some((-64, -16)))],
                escaped: LetGo::Nothing,
                exposed: Exposure::Kept,
            },
            "an index through t stays in buf and next"
        );
        assert!(
            !indexed(&relation).overlaps(&slot_word, true),
            "and apart from the slot"
        );
        let cell_at = |relation: &PointsTo, offset: i64| {
            (CELL_LOC_BASE..)
                .take_while(|&loc| relation.cell(loc).is_some())
                .find(|&loc| relation.cell(loc) == Some((Object::Frame, Some(offset))))
        };
        let beside = relation.region(*relation.get(t).first().expect("t points"));
        let at_minus_24 = cell_at(&relation, -24).expect("the cell at -24");
        let at_minus_100 = cell_at(&relation, -100).expect("the cell at -100");
        assert!(beside.contains(&at_minus_24), "t reaches -24 in next");
        assert!(!beside.contains(&at_minus_100), "and not the slot");
        let gap = solved(false);
        assert_eq!(
            indexed(&gap),
            Footprint::Placed {
                spans: vec![(Object::Frame, Some((-64, 0)))],
                escaped: LetGo::Nothing,
                exposed: Exposure::Kept,
            },
            "the control: -32 lies in the gap above buf"
        );
    }

    /// **An escape through a span running past an object lets go of the
    /// object and no byte past it.** `a5 + 16`, `a5` anywhere in the record
    /// at the stack pointer, is anywhere in `-128..-112`, which runs past
    /// `pip` at `-128..-120`: its escape lets go of `pip`, and `-116`, past
    /// it, is a byte an access through it overruns to, not one it reaches.
    /// The control: where the host knows no object at `-128`, the escape
    /// lets the frame go from `-128` up, `-116` among the bytes.
    #[test]
    fn an_escape_through_a_span_past_an_object_lets_go_of_the_object() {
        let (sp, a5, t) = (2, 3, 4);
        let escaped = |pip_known: bool, at: i64| {
            record_then_pip(
                pip_known,
                &[
                    Constraint::Offset {
                        dst: a5,
                        src: sp,
                        by: Shift::Unknown,
                    },
                    Constraint::Offset {
                        dst: t,
                        src: a5,
                        by: Shift::Bytes(16),
                    },
                    Constraint::Escape { ptr: t },
                ],
            )
            .has_escaped(Object::Frame, Some(at))
        };
        assert!(escaped(true, -124), "pip");
        assert!(!escaped(true, -116), "past pip");
        assert!(escaped(false, -116), "the control: no object known there");
    }

    /// A frame with `buf` (-32..-16) and a slot at -12 (4 bytes), each
    /// stated as an object where `known`: the slot holds the image's byte
    /// `0x1000`, `buf`'s word at -24 holds `0x8000`, and its word at -28,
    /// stored through an address read back from the frame word at -4 (so
    /// named after the rest), `0x9000`. `entry` is 1 and `buf` 2; `extra`
    /// follows.
    fn buffer_beside_a_slot(known: bool, extra: &[Constraint]) -> PointsTo {
        let (entry, buf, slot, own, word, written, home, kept, late, lately) =
            (1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
        let mut constraints = vec![
            Constraint::Points {
                ptr: entry,
                object: Object::Frame,
                offset: 0,
            },
            Constraint::Offset {
                dst: buf,
                src: entry,
                by: Shift::Bytes(-32),
            },
            Constraint::Offset {
                dst: slot,
                src: entry,
                by: Shift::Bytes(-12),
            },
            Constraint::Points {
                ptr: own,
                object: Object::Image,
                offset: 0x1000,
            },
            Constraint::Store {
                ptr: slot,
                src: own,
            },
            Constraint::Offset {
                dst: word,
                src: entry,
                by: Shift::Bytes(-24),
            },
            Constraint::Points {
                ptr: written,
                object: Object::Image,
                offset: 0x8000,
            },
            Constraint::Store {
                ptr: word,
                src: written,
            },
            Constraint::Offset {
                dst: home,
                src: entry,
                by: Shift::Bytes(-4),
            },
            Constraint::Offset {
                dst: late,
                src: buf,
                by: Shift::Bytes(4),
            },
            Constraint::Store {
                ptr: home,
                src: late,
            },
            Constraint::Load {
                dst: kept,
                ptr: home,
            },
            Constraint::Points {
                ptr: lately,
                object: Object::Image,
                offset: 0x9000,
            },
            Constraint::Store {
                ptr: kept,
                src: lately,
            },
        ];
        if known {
            for (first, bytes) in [(-32, 16), (-12, 4), (-4, 4)] {
                constraints.push(Constraint::FrameObject {
                    first,
                    bytes,
                    ends: true,
                });
            }
        }
        constraints.extend_from_slice(extra);
        solve(&constraints, &AnalysisContext::new(MACHINE))
    }

    /// **A block copy reads the object its source lies in.**
    /// `memcpy(alloc, buf, n)`: the allocation's byte 20 is where the slot
    /// at -12 would land, and the copy reads no byte past `buf`, so the word
    /// read back there holds nothing of the slot's; `buf`'s word at -24
    /// lands at byte 8. The control states no objects: the copy reads to
    /// the frame's end.
    #[test]
    fn a_copy_reads_the_object_its_source_lies_in() {
        let (buf, alloc, at_8, at_20, read_8, read_20) = (2, 40, 41, 42, 43, 44);
        let copied = |known: bool| {
            let relation = buffer_beside_a_slot(
                known,
                &[
                    Constraint::Points {
                        ptr: alloc,
                        object: Object::Allocation(InstrId::from_raw(1).expect("nonzero")),
                        offset: 0,
                    },
                    Constraint::CopyCells {
                        dst: alloc,
                        src: buf,
                    },
                    Constraint::Offset {
                        dst: at_8,
                        src: alloc,
                        by: Shift::Bytes(8),
                    },
                    Constraint::Load {
                        dst: read_8,
                        ptr: at_8,
                    },
                    Constraint::Offset {
                        dst: at_20,
                        src: alloc,
                        by: Shift::Bytes(20),
                    },
                    Constraint::Load {
                        dst: read_20,
                        ptr: at_20,
                    },
                ],
            );
            assert_eq!(relation.unfinished(), None);
            (
                image_bytes(&relation, read_8),
                image_bytes(&relation, read_20),
            )
        };
        let (word, past) = copied(true);
        assert_eq!(word, BTreeSet::from([0x8000]), "buf's word lands at byte 8");
        assert!(past.is_empty(), "no byte past buf is read: {past:?}");
        let (_, past) = copied(false);
        assert_eq!(
            past,
            BTreeSet::from([0x1000]),
            "the control: no objects known, the copy reads on to the slot"
        );
    }

    /// **A block copy into what may be anywhere lets go of what it reads
    /// alone.** `memcpy(unknown, buf, n)`: `buf`'s words, the one at -28
    /// named after the copy is seen too, may now be anywhere; the slot at
    /// -12, past `buf`, holds its own pointer still. The control states no
    /// objects: the copy reads on to the slot, whose pointer is let go.
    #[test]
    fn a_copy_to_anywhere_lets_go_of_what_it_reads_alone() {
        let (buf, unknown) = (2, 40);
        let let_go = |known: bool| {
            let relation = buffer_beside_a_slot(
                known,
                &[
                    Constraint::AddressOf {
                        ptr: unknown,
                        target: UNKNOWN_LOC,
                    },
                    Constraint::CopyCells {
                        dst: unknown,
                        src: buf,
                    },
                ],
            );
            assert_eq!(relation.unfinished(), None);
            image_bytes(&relation, UNKNOWN_LOC)
        };
        assert_eq!(
            let_go(true),
            BTreeSet::from([0x8000, 0x9000]),
            "buf's words, and not the slot's"
        );
        assert!(
            let_go(false).contains(&0x1000),
            "the control: no objects known, the slot's pointer is let go"
        );
    }

    /// **A block copy between two of the frame's objects keeps the frame's
    /// cells apart.** `memcpy(&other, buf, 16)`, `other` at -64..-48: `buf`'s
    /// word at -24 lands at -56, and the slot at -12 holds its own pointer
    /// alone. The control states no objects: a copy within the frame to
    /// another place in it makes the frame one cell, the slot's pointer
    /// among the rest.
    #[test]
    fn a_copy_between_frame_objects_keeps_the_frame_apart() {
        let (entry, buf, other, at, landed, slot, read_slot) = (1, 2, 40, 41, 42, 3, 43);
        let copied = |known: bool| {
            let other_known = Constraint::FrameObject {
                first: -64,
                bytes: 16,
                ends: true,
            };
            let mut extra: Vec<Constraint> = known.then_some(other_known).into_iter().collect();
            extra.extend([
                Constraint::Offset {
                    dst: other,
                    src: entry,
                    by: Shift::Bytes(-64),
                },
                Constraint::CopyCells {
                    dst: other,
                    src: buf,
                },
                Constraint::Offset {
                    dst: at,
                    src: entry,
                    by: Shift::Bytes(-56),
                },
                Constraint::Load {
                    dst: landed,
                    ptr: at,
                },
                Constraint::Load {
                    dst: read_slot,
                    ptr: slot,
                },
            ]);
            let relation = buffer_beside_a_slot(known, &extra);
            assert_eq!(relation.unfinished(), None);
            (
                image_bytes(&relation, landed),
                image_bytes(&relation, read_slot),
            )
        };
        let (landed, slot) = copied(true);
        assert!(
            landed.contains(&0x8000),
            "buf's word lands at -56: {landed:?}"
        );
        assert_eq!(
            slot,
            BTreeSet::from([0x1000]),
            "the slot holds its own alone"
        );
        let (_, slot) = copied(false);
        assert!(
            slot.contains(&0x8000),
            "the control: the frame is one cell, the slot holding buf's word too"
        );
    }

    /// The constraints of an allocation `alloc` (40) whose byte `at` holds
    /// the address `table` (42) of the image's byte `0x3000`, through the
    /// pointer `slot` (41).
    fn allocation_holding_table(at: i64) -> [Constraint; 4] {
        let (alloc, slot, table) = (40, 41, 42);
        [
            Constraint::Points {
                ptr: alloc,
                object: Object::Allocation(InstrId::from_raw(1).expect("nonzero")),
                offset: 0,
            },
            Constraint::Offset {
                dst: slot,
                src: alloc,
                by: Shift::Bytes(at),
            },
            Constraint::Points {
                ptr: table,
                object: Object::Image,
                offset: 0x3000,
            },
            Constraint::Store {
                ptr: slot,
                src: table,
            },
        ]
    }

    /// **A block copy into a span may land each byte as far from any of the
    /// span's.** `memcpy(a5 + 16, alloc, n)`, `a5 + 16` anywhere in
    /// `-128..-112`: the allocation's byte 16, holding a table's address,
    /// may land anywhere in `-112..-96`, so the word read back at `-100` may
    /// be that address. The control copies to `sp + 16`, landing byte 16 at
    /// `-112` alone.
    #[test]
    fn a_copy_into_a_span_lands_as_far_from_any_of_its_bytes() {
        let (entry, sp, a5, t, far, read, table) = (1, 2, 3, 4, 20, 21, 42);
        let copied = |by: Shift| {
            let mut extra = vec![
                Constraint::Offset {
                    dst: a5,
                    src: sp,
                    by,
                },
                Constraint::Offset {
                    dst: t,
                    src: a5,
                    by: Shift::Bytes(16),
                },
                Constraint::CopyCells { dst: t, src: 40 },
                Constraint::Offset {
                    dst: far,
                    src: entry,
                    by: Shift::Bytes(-100),
                },
                Constraint::Load {
                    dst: read,
                    ptr: far,
                },
            ];
            extra.extend(allocation_holding_table(16));
            let relation = record_then_pip(false, &extra);
            !relation.get(table).is_empty()
                && relation
                    .get(table)
                    .iter()
                    .all(|pointee| relation.get(read).contains(pointee))
        };
        assert!(copied(Shift::Unknown), "anywhere in -112..-96");
        assert!(!copied(Shift::Bytes(0)), "the control: at -112");
    }

    /// **A block copy out of a span may take each byte as far from any of
    /// the span's.** `memcpy(alloc, a5 + 16, n)`, `a5 + 16` anywhere in
    /// `-128..-112`: the frame's word at `-100`, holding a table's address,
    /// may land anywhere in the allocation's bytes `13..29`, so the word
    /// read back at byte 24 may be that address. The control copies from
    /// `sp + 16`, landing `-100` at byte 28 alone.
    #[test]
    fn a_copy_out_of_a_span_takes_as_far_from_any_of_its_bytes() {
        let (entry, sp, a5, t, far, read, alloc, table) = (1, 2, 3, 4, 20, 21, 40, 42);
        let inside = 22;
        let copied = |by: Shift| {
            let relation = record_then_pip(
                false,
                &[
                    Constraint::Offset {
                        dst: a5,
                        src: sp,
                        by,
                    },
                    Constraint::Offset {
                        dst: t,
                        src: a5,
                        by: Shift::Bytes(16),
                    },
                    Constraint::Offset {
                        dst: far,
                        src: entry,
                        by: Shift::Bytes(-100),
                    },
                    Constraint::Points {
                        ptr: table,
                        object: Object::Image,
                        offset: 0x3000,
                    },
                    Constraint::Store {
                        ptr: far,
                        src: table,
                    },
                    Constraint::Points {
                        ptr: alloc,
                        object: Object::Allocation(InstrId::from_raw(1).expect("nonzero")),
                        offset: 0,
                    },
                    Constraint::CopyCells { dst: alloc, src: t },
                    Constraint::Offset {
                        dst: inside,
                        src: alloc,
                        by: Shift::Bytes(24),
                    },
                    Constraint::Load {
                        dst: read,
                        ptr: inside,
                    },
                ],
            );
            !relation.get(table).is_empty()
                && relation
                    .get(table)
                    .iter()
                    .all(|pointee| relation.get(read).contains(pointee))
        };
        assert!(copied(Shift::Unknown), "anywhere in 13..29");
        assert!(!copied(Shift::Bytes(0)), "the control: at 28");
    }

    /// The constraints making `t` (4) a pointer anywhere in `-128..-112`:
    /// `a5 + 16`, `a5` (3) anywhere in the record at the stack pointer.
    const SPAN_AT_PIP: [Constraint; 2] = [
        Constraint::Offset {
            dst: 3,
            src: 2,
            by: Shift::Unknown,
        },
        Constraint::Offset {
            dst: 4,
            src: 3,
            by: Shift::Bytes(16),
        },
    ];

    /// **An access through a span moves the bytes from its first byte to
    /// past its last.** An eight-byte read through `t`, anywhere in
    /// `-128..-112`, may read up to `-105`: the table's address stored at
    /// `-108` may be what it reads. The control: a read of a single byte
    /// reads no further than `-113`.
    #[test]
    fn an_access_through_a_span_moves_past_its_last_byte() {
        let (entry, t, beyond, read) = (1, 4, 20, 21);
        let table = 42;
        let reads = |bytes: u32| {
            let mut extra = SPAN_AT_PIP.to_vec();
            extra.extend([
                Constraint::Offset {
                    dst: beyond,
                    src: entry,
                    by: Shift::Bytes(-108),
                },
                Constraint::Points {
                    ptr: table,
                    object: Object::Image,
                    offset: 0x3000,
                },
                Constraint::Store {
                    ptr: beyond,
                    src: table,
                },
                Constraint::Width {
                    ptr: t,
                    bytes: Some(bytes),
                },
                Constraint::Load { dst: read, ptr: t },
            ]);
            let relation = record_then_pip(false, &extra);
            relation
                .get(table)
                .iter()
                .all(|pointee| relation.get(read).contains(pointee))
        };
        assert!(reads(8), "up to -105");
        assert!(!reads(1), "the control: up to -113");
    }

    /// **A call reaches a span where it reaches any byte of it.** With a
    /// call handed `-116`, a cell through `t`, anywhere in `-128..-112`, may
    /// be at `-116` and is clobbered; with the object at `-120..-112`
    /// escaped, so is a cell through `t` that no call is handed. The
    /// controls: the cell through `sp + 16`, at `-128`, is below the byte
    /// handed and apart from the escaped object.
    #[test]
    fn a_call_reaches_a_span_where_it_reaches_any_byte_of_it() {
        let (entry, sp, t, handed, known) = (1, 2, 4, 20, 21);
        let clobbers = |by: Shift, escaped: bool| {
            let mut extra = vec![
                Constraint::Offset {
                    dst: 3,
                    src: sp,
                    by,
                },
                Constraint::Offset {
                    dst: t,
                    src: 3,
                    by: Shift::Bytes(16),
                },
            ];
            let seeds = if escaped {
                extra.extend([
                    Constraint::Offset {
                        dst: known,
                        src: entry,
                        by: Shift::Bytes(-120),
                    },
                    Constraint::FrameObject {
                        first: -120,
                        bytes: 8,
                        ends: true,
                    },
                    Constraint::Escape { ptr: known },
                ]);
                Vec::new()
            } else {
                extra.push(Constraint::Offset {
                    dst: handed,
                    src: entry,
                    by: Shift::Bytes(-116),
                });
                vec![handed]
            };
            let relation = record_then_pip(escaped, &extra);
            CallEscape::new(Arc::new(relation), seeds).clobbers(&cell_of(t))
        };
        assert!(clobbers(Shift::Unknown, false), "a call handed -116");
        assert!(clobbers(Shift::Unknown, true), "the object at -120 escaped");
        assert!(
            !clobbers(Shift::Bytes(0), false),
            "the control: -128 is below -116"
        );
        assert!(
            !clobbers(Shift::Bytes(0), true),
            "the control: pip is its own"
        );
    }

    /// **A call handed a span running past an object reaches past it.**
    /// `t`, anywhere in `-128..-112`, runs past `pip` at `-128..-120`: a
    /// call handed it reaches the word at `-116`. The control: a call handed
    /// `sp + 16`, `pip`'s first byte, reaches `pip` alone.
    #[test]
    fn a_call_handed_a_span_past_an_object_reaches_past_it() {
        let (entry, sp, t, word) = (1, 2, 4, 20);
        let reaches = |by: Shift| {
            let relation = record_then_pip(
                true,
                &[
                    Constraint::Offset {
                        dst: 3,
                        src: sp,
                        by,
                    },
                    Constraint::Offset {
                        dst: t,
                        src: 3,
                        by: Shift::Bytes(16),
                    },
                    Constraint::Offset {
                        dst: word,
                        src: entry,
                        by: Shift::Bytes(-116),
                    },
                ],
            );
            let reached = relation.reachable_closure([t]);
            // The word's own cell, not the merged bytes' it points at too.
            let own = relation.get(word).iter().copied().find(|&pointee| {
                relation.cell_bytes(pointee) == Some((Object::Frame, Some((-116, -116))))
            });
            own.is_some_and(|own| reached.contains(&own))
        };
        assert!(reaches(Shift::Unknown), "past pip");
        assert!(!reaches(Shift::Bytes(0)), "the control: pip alone");
    }

    /// **A byte of merged bytes stays the byte it is.** The bytes
    /// `-128..-112` are one cell once a span names them; a pointer to `-124`
    /// formed only after, from an address read back through the span, still
    /// points at `-124`: a sixteen-byte access through it runs to `-108` and
    /// meets the word at `-110`. The control: a four-byte access through it
    /// ends at `-120`, short of that word.
    #[test]
    fn a_byte_of_merged_bytes_stays_the_byte_it_is() {
        let (entry, sp, a5, t, read, moved, word) = (1, 2, 3, 4, 30, 31, 32);
        let relation = record_then_pip(
            false,
            &[
                Constraint::Offset {
                    dst: a5,
                    src: sp,
                    by: Shift::Unknown,
                },
                Constraint::Offset {
                    dst: t,
                    src: a5,
                    by: Shift::Bytes(16),
                },
                Constraint::Store { ptr: t, src: entry },
                Constraint::Load { dst: read, ptr: t },
                Constraint::Offset {
                    dst: moved,
                    src: read,
                    by: Shift::Bytes(-124),
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-110),
                },
            ],
        );
        let reaches = |bytes: i64| {
            relation
                .footprint(SsaVarId::from(moved), 0, Some(bytes), PointerSize::Bit64)
                .overlaps(
                    &relation.footprint(SsaVarId::from(word), 0, Some(4), PointerSize::Bit64),
                    true,
                )
        };
        assert!(reaches(16), "the access runs to -108");
        assert!(!reaches(4), "the control: four bytes end at -120");
    }

    /// A buffer of the frame the host knows, `-4096..-96`, whose first
    /// `bytes` words each hold an address of their own into the image, and a
    /// cursor that may be any byte of it (`buf + i`), through which an
    /// address is stored and the buffer read. The buffer's words are the
    /// pointers `2000..`, the image addresses `1000..`; the cursor is 3, what
    /// is read through it 4, what is stored through it 5 and what is read
    /// back from the first word 6.
    fn words_beside_a_cursor(words: u32) -> PointsTo {
        let (entry, cursor, read, stored, first) = (1, 3, 4, 5, 6);
        let mut constraints = vec![
            Constraint::Points {
                ptr: entry,
                object: Object::Frame,
                offset: 0,
            },
            Constraint::FrameObject {
                first: -4096,
                bytes: 4000,
                ends: true,
            },
            Constraint::Offset {
                dst: cursor,
                src: entry,
                by: Shift::Indexed(-4096),
            },
            Constraint::Points {
                ptr: stored,
                object: Object::Image,
                offset: 0x8000,
            },
            Constraint::Store {
                ptr: cursor,
                src: stored,
            },
            Constraint::Load {
                dst: read,
                ptr: cursor,
            },
            Constraint::Load {
                dst: first,
                ptr: 2000,
            },
        ];
        for word in 0..words {
            constraints.push(Constraint::Points {
                ptr: 1000 + word,
                object: Object::Image,
                offset: 0x1000 + i64::from(word) * 8,
            });
            constraints.push(Constraint::Offset {
                dst: 2000 + word,
                src: entry,
                by: Shift::Bytes(-4096 + i64::from(word) * 8),
            });
            constraints.push(Constraint::Store {
                ptr: 2000 + word,
                src: 1000 + word,
            });
        }
        solve(&constraints, &AnalysisContext::new(MACHINE))
    }

    /// The image bytes the addresses `pointer` holds point at.
    fn image_bytes(relation: &PointsTo, pointer: Loc) -> BTreeSet<i64> {
        relation
            .get(pointer)
            .iter()
            .filter_map(|&pointee| match relation.cell_bytes(pointee) {
                Some((Object::Image, Some((first, _)))) => Some(first),
                _ => None,
            })
            .collect()
    }

    /// **A pointer that may be any byte of a buffer does not make its words
    /// one variable.** Each word of the buffer holds the address stored to
    /// it and what is stored through the cursor, which may be that word; a
    /// read through the cursor reads what any word holds. The first word
    /// read back holds its own address and the cursor's, not the second
    /// word's. The control is the read through the cursor, which holds
    /// every word's.
    #[test]
    fn a_span_leaves_each_byte_it_reaches_its_own() {
        let relation = words_beside_a_cursor(2);
        assert_eq!(relation.unfinished(), None);
        assert_eq!(
            image_bytes(&relation, 6),
            BTreeSet::from([0x1000, 0x8000]),
            "the first word holds its own address and what the cursor stored"
        );
        assert_eq!(
            image_bytes(&relation, 4),
            BTreeSet::from([0x1000, 0x1008, 0x8000]),
            "the control: a read through the cursor reads any word"
        );
    }

    /// **A cursor over a buffer of many words costs each word once.** Two
    /// hundred words, each holding an address of its own, are each fed to
    /// what the cursor reads, and the solve finishes within its budget:
    /// tying each word both ways to one cell of the buffer sent every
    /// address to every word, two hundred times two hundred, past it.
    #[test]
    fn a_span_over_many_words_finishes() {
        let relation = words_beside_a_cursor(200);
        assert_eq!(relation.unfinished(), None);
        assert_eq!(image_bytes(&relation, 4).len(), 201);
        assert_eq!(image_bytes(&relation, 6), BTreeSet::from([0x1000, 0x8000]));
    }

    /// **An index scaled onto a displacement is in the object the
    /// displacement names.** `sp + 16 + i * 4` (`[sp + i*4 + 16]`) with
    /// `pip` known at `-128..-120`: the address is anywhere in `pip`, so it
    /// may be `pip[1]`, and is no byte of the record at the stack pointer.
    /// The control drops the displacement, `sp + i * 4`, which is in the
    /// record and not in `pip`.
    #[test]
    fn an_index_on_a_displacement_is_in_the_object_the_displacement_names() {
        let (entry, sp, element, record, second) = (1, 2, 3, 4, 9);
        let placed = |at: i64| {
            let relation = record_then_pip(
                true,
                &[
                    Constraint::Offset {
                        dst: element,
                        src: sp,
                        by: Shift::Indexed(at),
                    },
                    Constraint::Offset {
                        dst: record,
                        src: entry,
                        by: Shift::Bytes(-140),
                    },
                ],
            );
            (
                words_meet(&relation, element, second),
                words_meet(&relation, element, record),
            )
        };
        assert_eq!(placed(16), (true, false), "in pip");
        assert_eq!(placed(0), (false, true), "the control: in the record");
    }

    /// **A walk over a known object may access any of its bytes, at any
    /// displacement.** A cursor stepped down from the last byte of the
    /// buffer `-64..-32` is anywhere in it; a word read 8 bytes past it is
    /// anywhere from `-56` to `-25`, so it may be the word at `-56`. The
    /// controls: the word at `-60`, below every byte 8 bytes past the
    /// buffer's first, and a word past the buffer, at `-16`, are out of
    /// every reach of the read's words.
    #[test]
    fn a_walk_over_a_known_object_may_access_any_of_its_bytes() {
        let (entry, start, cursor, stepped, read, word, past, below) = (1, 2, 3, 4, 5, 6, 7, 8);
        let relation = solve(
            &[
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Bytes(-33),
                },
                Constraint::Copy {
                    dst: cursor,
                    src: start,
                },
                Constraint::Copy {
                    dst: cursor,
                    src: stepped,
                },
                Constraint::Offset {
                    dst: stepped,
                    src: cursor,
                    by: Shift::Bytes(-1),
                },
                Constraint::Offset {
                    dst: read,
                    src: cursor,
                    by: Shift::Bytes(8),
                },
                Constraint::Offset {
                    dst: word,
                    src: entry,
                    by: Shift::Bytes(-56),
                },
                Constraint::Offset {
                    dst: past,
                    src: entry,
                    by: Shift::Bytes(-16),
                },
                Constraint::Offset {
                    dst: below,
                    src: entry,
                    by: Shift::Bytes(-60),
                },
                Constraint::FrameObject {
                    first: -64,
                    bytes: 32,
                    ends: true,
                },
            ],
            &AnalysisContext::new(MACHINE),
        );
        assert!(words_meet(&relation, read, word), "any word 8 bytes on");
        assert!(!words_meet(&relation, read, below), "the control: below it");
        assert!(!words_meet(&relation, read, past), "the control: past it");
    }

    /// **A call writing through an index into a known object may write any
    /// of its bytes, and none past it.** `buf + i`, `buf` a 32-byte buffer
    /// at `-64` the host knows ends, is handed to a call that writes four
    /// bytes there: the word at `-40` may hold anything after, and the
    /// pointer at `-24`, past the buffer, still holds the table's address.
    /// The control writes through `buf` itself, which reaches `-64..-60`
    /// alone.
    #[test]
    fn a_call_writing_through_an_index_writes_any_byte_of_the_object() {
        let read = |indexed: bool| {
            let (entry, buf, at, inside, past, table, read_inside, read_past) =
                (1, 2, 3, 4, 5, 6, 7, 8);
            let relation = solve(
                &[
                    Constraint::Points {
                        ptr: entry,
                        object: Object::Frame,
                        offset: 0,
                    },
                    Constraint::Offset {
                        dst: buf,
                        src: entry,
                        by: Shift::Bytes(-64),
                    },
                    Constraint::Offset {
                        dst: at,
                        src: buf,
                        by: if indexed {
                            Shift::Unknown
                        } else {
                            Shift::Bytes(0)
                        },
                    },
                    Constraint::Offset {
                        dst: inside,
                        src: entry,
                        by: Shift::Bytes(-40),
                    },
                    Constraint::Offset {
                        dst: past,
                        src: entry,
                        by: Shift::Bytes(-24),
                    },
                    Constraint::Points {
                        ptr: table,
                        object: Object::Image,
                        offset: 0x2_fd54,
                    },
                    Constraint::Store {
                        ptr: inside,
                        src: table,
                    },
                    Constraint::Store {
                        ptr: past,
                        src: table,
                    },
                    Constraint::FrameObject {
                        first: -64,
                        bytes: 32,
                        ends: true,
                    },
                    Constraint::Touch {
                        ptr: at,
                        reached: Reached::From {
                            at: 0,
                            bytes: NonZeroU64::new(4),
                        },
                        reach: Reach {
                            reads: false,
                            writes: true,
                            keeps: false,
                        },
                    },
                    Constraint::Load {
                        dst: read_inside,
                        ptr: inside,
                    },
                    Constraint::Load {
                        dst: read_past,
                        ptr: past,
                    },
                ],
                &AnalysisContext::new(MACHINE),
            );
            [read_inside, read_past].map(|read| relation.get(read).contains(&UNKNOWN_LOC))
        };
        assert_eq!(read(true), [true, false], "any byte of the buffer");
        assert_eq!(read(false), [false, false], "the control: its first word");
    }

    /// **A stack pointer pushed and popped around a loop is no walk.** The
    /// stack pointer rests at `-144`, the first byte of a 16-byte record that
    /// ends there; each trip pushes a word at `-148` and pops it again,
    /// `sp = phi(sp0, popped); pushed = sp - 4; popped = pushed + 4`, and
    /// the pushed word's address escapes. Every move of the cycle brings the
    /// pointer back where it was, so the push names `-148` and the escape
    /// lets go of it and every byte above. The control: a cycle that moves
    /// the pointer each trip (`popped = pushed + 8`) walks, and the push is
    /// in the record.
    #[test]
    fn a_stack_pointer_pushed_and_popped_around_a_loop_is_no_walk() {
        let escaped = |pop: i64| {
            let (entry, start, sp, pushed, popped) = (1, 2, 3, 4, 5);
            let constraints = [
                Constraint::Points {
                    ptr: entry,
                    object: Object::Frame,
                    offset: 0,
                },
                Constraint::Offset {
                    dst: start,
                    src: entry,
                    by: Shift::Bytes(-144),
                },
                Constraint::Copy {
                    dst: sp,
                    src: start,
                },
                Constraint::Copy {
                    dst: sp,
                    src: popped,
                },
                Constraint::Offset {
                    dst: pushed,
                    src: sp,
                    by: Shift::Bytes(-4),
                },
                Constraint::Offset {
                    dst: popped,
                    src: pushed,
                    by: Shift::Bytes(pop),
                },
                Constraint::FrameObject {
                    first: -144,
                    bytes: 16,
                    ends: true,
                },
                Constraint::Escape { ptr: pushed },
            ];
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            [-148, -124].map(|byte| relation.has_escaped(Object::Frame, Some(byte)))
        };
        assert_eq!(escaped(4), [true, true], "the pushed word and up");
        assert_eq!(escaped(8), [false, false], "the control: a walk");
    }

    /// **A span of the frame is exposed where it meets an escaped object,
    /// whichever of its bytes is the last.** The object `-24..-8` escapes;
    /// the frame's bytes above it keep to the function. A span `-32..0`
    /// over it is exposed though its last byte is not escaped; one `-8..0`
    /// above it and one `-40..-24` below it are not. The control: a span
    /// over the bytes an address into no object let go of from `-40` up.
    #[test]
    fn a_frame_span_meeting_an_escaped_object_is_exposed() {
        let exposed = |objects: &[(i64, u64)], at: i64, first: i64, end: i64| {
            let pointer = 1;
            let mut constraints: Vec<Constraint> = objects
                .iter()
                .map(|&(first, bytes)| Constraint::FrameObject {
                    first,
                    bytes,
                    ends: true,
                })
                .collect();
            constraints.extend([
                Constraint::Points {
                    ptr: pointer,
                    object: Object::Frame,
                    offset: at,
                },
                Constraint::Escape { ptr: pointer },
            ]);
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            match relation.placed(vec![(Object::Frame, Some((first, end)))], LetGo::Nothing) {
                Footprint::Placed { exposed, .. } => exposed != Exposure::Kept,
                Footprint::Anywhere => true,
            }
        };
        let object = [(-24, 16)];
        assert!(exposed(&object, -24, -32, 0), "a span over the object");
        assert!(!exposed(&object, -24, -8, 0), "a span above the object");
        assert!(!exposed(&object, -24, -40, -24), "a span below the object");
        assert!(exposed(&[], -40, -8, 0), "the control: from a byte up");
        assert!(!exposed(&[], -40, -48, -40), "the control: below the byte");
    }

    /// **A stack argument escapes only where an address of it leaves.** The
    /// stack arguments the callers pass, `8..16` past the entry stack
    /// pointer, are the function's own: a word of them keeps to the function
    /// until an address of it escapes, or one of the frame below them whose
    /// bytes run up into them. The return address below them and the
    /// caller's bytes above them escaped from the start, and so does every
    /// byte above the entry stack pointer where no arguments are stated. An
    /// access over the return address and the first argument is cut where
    /// they meet.
    #[test]
    fn a_stack_argument_escapes_only_where_an_address_of_it_leaves() {
        // `stated`: the arguments stated; `escaped`: the byte an address
        // escapes from, if any.
        let placed = |stated: bool, escaped: Option<i64>, first: i64, end: i64| {
            let mut constraints = vec![Constraint::Points {
                ptr: 1,
                object: Object::Frame,
                offset: 0,
            }];
            if stated {
                constraints.push(Constraint::StackArguments { first: 8, bytes: 8 });
            }
            if let Some(at) = escaped {
                constraints.extend([
                    Constraint::Points {
                        ptr: 2,
                        object: Object::Frame,
                        offset: at,
                    },
                    Constraint::Escape { ptr: 2 },
                ]);
            }
            let relation = solve(&constraints, &AnalysisContext::new(MACHINE));
            relation.footprint(
                SsaVarId::from_index(1),
                first,
                Some(end),
                PointerSize::Bit64,
            )
        };
        let exposure = |footprint: Footprint| match footprint {
            Footprint::Placed { exposed, .. } => Some(exposed),
            Footprint::Anywhere => None,
        };
        assert_eq!(
            placed(true, None, 8, 16),
            Footprint::Placed {
                spans: vec![(Object::Frame, Some((8, 16)))],
                escaped: LetGo::Nothing,
                exposed: Exposure::Kept,
            },
            "a stated argument keeps to the function"
        );
        assert_eq!(
            exposure(placed(true, Some(8), 8, 16)),
            Some(Exposure::Left),
            "its address escaped"
        );
        assert_eq!(
            exposure(placed(true, Some(-16), 8, 16)),
            Some(Exposure::Left),
            "a local's below it, whose bytes run up into it"
        );
        assert_eq!(
            exposure(placed(true, None, 16, 24)),
            Some(Exposure::Always),
            "the caller's bytes above the arguments"
        );
        assert_eq!(
            placed(true, None, 0, 16),
            Footprint::Placed {
                spans: vec![
                    (Object::Caller, Some((0, 8))),
                    (Object::Frame, Some((8, 16))),
                ],
                escaped: LetGo::Nothing,
                exposed: Exposure::Always,
            },
            "the return address and the first argument, cut where they meet"
        );
        assert_eq!(
            exposure(placed(false, None, 8, 16)),
            Some(Exposure::Always),
            "the control: no arguments stated"
        );
    }

    /// **A write through escaped memory reaches a frame byte only once an
    /// address of the frame left.** Escaped memory against a frame word whose
    /// address escaped overlaps where the frame's address has left at the
    /// write, and not before; written the other way, a frame word against
    /// escaped memory, it overlaps either way, since the access through
    /// escaped memory may come later. The image's bytes escaped from the
    /// start.
    #[test]
    fn escaped_memory_reaches_a_frame_byte_once_the_frame_left() {
        let word = Footprint::Placed {
            spans: vec![(Object::Frame, Some((-16, -8)))],
            escaped: LetGo::Nothing,
            exposed: Exposure::Left,
        };
        assert!(
            Footprint::ESCAPED.overlaps(&word, true),
            "after the frame left"
        );
        assert!(!Footprint::ESCAPED.overlaps(&word, false), "before it left");
        assert!(
            word.overlaps(&Footprint::ESCAPED, false),
            "the frame word written first"
        );
        assert!(
            Footprint::ESCAPED.overlaps(&Footprint::image(Some((0x1000, 0x1008))), false),
            "the control: the image's bytes"
        );
    }

    /// **The same constraints are solved once.** A function asked for its
    /// relation twice as it stands gets the one solve both times, its copy
    /// too; the controls solve again: the function with a store added, whose
    /// constraints differ, and the same constraints within another budget.
    #[test]
    fn the_same_constraints_are_solved_once() {
        let (mut ir, _, _) = handed_record(stated(Vec::new(), Capture::Nothing, false));
        let first = analyze_function(&ir, &AnalysisContext::new(MACHINE));
        assert!(Arc::ptr_eq(
            &first,
            &analyze_function(&ir, &AnalysisContext::new(MACHINE))
        ));
        assert!(Arc::ptr_eq(
            &first,
            &analyze_function(&ir.clone(), &AnalysisContext::new(MACHINE))
        ));
        let tight = WorkBudget::DEFAULT.with_limit(Budget::PointsToStepsPerConstraint, 1);
        assert!(
            !Arc::ptr_eq(
                &first,
                &analyze_function(&ir, &AnalysisContext::new(MACHINE).with_budget(tight))
            ),
            "the control: another budget"
        );
        let value = ptr_var(&mut ir, VariableOrigin::Local(9), 0, 8);
        if let Some(block) = ir.block_mut(0) {
            block.add_instruction(instr(SsaOp::Const {
                dest: value,
                value: ConstValue::Symbol(0x2000),
            }));
        }
        ir.recompute_uses();
        assert!(
            !Arc::ptr_eq(
                &first,
                &analyze_function(&ir, &AnalysisContext::new(MACHINE))
            ),
            "the control: other constraints"
        );
    }
}

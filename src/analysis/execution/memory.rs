//! The memory a static execution knows, one byte at a time.
//!
//! A byte is keyed by its [`Root`] and target-width offset. Explicit cells
//! override lazy object initialization. Unknown writes mask initialized
//! ranges, so removing a cell cannot reveal a stale initial byte. An unwritten
//! [`Root::Symbol`] byte reads through only where the image oracle promises
//! lifetime immutability; writable image contents are not entry assumptions.
//!
//! A stored address is not a number the execution can write out: an address
//! under the stack or under an opaque root has no bytes. It is kept as pieces
//! instead, and a load that reads back exactly those pieces in order reads the
//! address again. Anything else that reads a piece reads an unknown byte.
//!
//! # Aliasing
//!
//! A store writes its own bytes and forgets every byte under another root the
//! same memory may be named by:
//!
//! - The image, the stack and each heap allocation never overlap one another.
//! - The stack below the outermost activation's entry pointer is private to
//!   the execution until a stack address escapes. At and above that pointer it
//!   is the caller's memory, which anything else may name.
//! - An integer address the host cannot place, and an opaque value, may name
//!   any memory but the private stack. A [`Root::StackDerived`] identity may
//!   also reach private stack storage; it retains related offsets after an
//!   operation such as alignment loses the original stack coordinate.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    fmt,
    hash::{Hash, Hasher},
    mem,
    ops::{
        Bound::{self, Excluded, Included, Unbounded},
        Range, RangeInclusive,
    },
    ptr,
    sync::Arc,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
#[cfg(test)]
use smallvec::smallvec;

pub use crate::model::{AllocatorFamily, StringUnit};
use crate::{
    Runs,
    analysis::{
        execution::{
            InstructionPermissions, InstructionSources, MemoryWriteGuard, ObjectExtents,
            ObservationSizeRefusal, Value,
            access::Numbers,
            alignment::RootCongruence,
            dependence::Dependence,
            facts::{ExtentSource, StorageObject, WrittenRanges},
            findings::{
                Decisions, Ending, Finding, FindingKind, Findings, FoundObject, ReleaseFault,
            },
            memory::{
                bases::Bases,
                cells::{CellCursor, Cells},
                launchbytes::LaunchBytes,
                origins::ImageOrigins,
                remapped::Remapped,
                stored::Stored,
                unwritten::Unwritten,
                writers::{CurrentWriter, ImageWriters, StorageWriters, Writer},
            },
            renaming::{Rename, Renaming},
            retention::Tally,
            span::Span,
            value::{Address, Root},
            writeguard::{WritePath, check_write},
        },
        image::{ImageData, InstructionRun, Mutability},
        range::IntervalRange,
    },
    pointer::PointerSize,
    target::{Endianness, Target},
};

mod bases;
mod cells;
mod launchbytes;
mod launched;
mod origins;
mod remapped;
mod stored;
mod unwritten;
mod writers;

pub use self::{
    launchbytes::{LaunchByte, Writing},
    launched::Launched,
    stored::{Holder, Storing, Through, Transfer},
    writers::WriteSite,
};

/// One contiguous image-coordinate byte range a static execution wrote.
#[derive(Debug, PartialEq, Eq)]
pub struct ImageWrite {
    /// Unsigned image coordinate of the first byte.
    pub address: u64,
    /// Exact known bytes, stopping before gaps and coordinate wrap.
    pub bytes: Vec<u8>,
    /// Every instruction that wrote bytes of the run, sorted, all of one
    /// activation; empty when paths that agree on the bytes wrote them at
    /// different instructions.
    pub sites: Vec<WriteSite>,
}
/// An exact prefix of an indefinitely repeated, nonempty byte pattern.
struct PatternBytes<'a> {
    /// The borrowed element in target byte order.
    pattern: &'a [u8],
    /// The next position within the pattern.
    offset: usize,
    /// Bytes still to emit, including a possible partial final element.
    remaining: usize,
}

impl Iterator for PatternBytes<'_> {
    type Item = u8;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let byte = *self.pattern.get(self.offset)?;
        let next = self.offset.saturating_add(1);
        self.offset = if next == self.pattern.len() { 0 } else { next };
        self.remaining = self.remaining.saturating_sub(1);
        Some(byte)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for PatternBytes<'_> {}

/// The memory contract needed to continue an execution proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MemoryRefusal {
    /// A physical-state binding is malformed or lacks a compatible source contract.
    MachineState,

    /// The address span exceeds the execution domain's coordinate range.
    AddressRange,
    /// A streamed block has no nonzero element width or a partial reverse element.
    BlockLayout,
    /// A repeated block operation (`rep scas`, `rep cmps`, `rep lods`) ran
    /// with a count of zero where it states its count is never zero, and so
    /// names no value its empty run leaves.
    EmptyBlockInput,
    /// An atomic access lacks an exclusive private span or an exact layout contract.
    AtomicContract,
    /// A write the program may not make intersects image storage the oracle
    /// promises remains immutable: a model's write, which the routine may
    /// hand to the kernel and fail rather than fault, or one that may land
    /// on writable bytes instead (a lane an unknown mask may leave alone,
    /// one element of a span). A store the program makes there faults its
    /// path instead, found as [`FindingKind::ReadOnlyWrite`].
    ReadOnlyImage,
    /// A write the program may not make reaches numeric addresses no mapping
    /// of the program ever holds, as the host reserves them
    /// ([`AnalysisContext::with_reserved`](crate::analysis::context::AnalysisContext::with_reserved)):
    /// a model's write, which the routine may hand to the kernel and fail
    /// rather than fault. A store the program makes there faults its path
    /// instead, found as [`FindingKind::UnmappedWrite`].
    Unmapped,
    /// Instruction-source conditions could not be preserved across a write.
    InstructionSource,
    /// Control reaches code whose bytes this execution does not know: bytes
    /// no write reached and no image holds, or bytes a write left unknown,
    /// as a read from a file nobody knows leaves them. A path passing control
    /// there hands it on ([`HandOff`](crate::analysis::execution::HandOff)).
    UnknownCode,
    /// Control reaches code in storage the path leaves without execute
    /// permission, as the host's mappings and the path's protection changes
    /// state it: the machine faults the fetch. A host reports it from a
    /// code request
    /// ([`CodeMemory::refuse_fetch`](crate::analysis::execution::CodeMemory::refuse_fetch));
    /// a transfer the program
    /// makes there faults its path instead, found as
    /// [`FindingKind::UnexecutableFetch`].
    NotExecutable,
    /// A read reaches storage the path leaves without read permission, as
    /// its protection changes state it (`PROT_NONE`): the machine faults it.
    /// A model's read is refused, as the routine may hand it to the kernel
    /// and fail rather than fault; a load the program makes faults its path
    /// instead, found as [`FindingKind::UnreadableRead`].
    NotReadable,
    /// Paths that met left different permissions in force over the `len`
    /// bytes from `address` ([`InForce`](crate::analysis::execution::InForce)), and the access fares differently
    /// under them: the path splits there into one for each, which run the
    /// access again, and the run never ends on it.
    UndecidedProtection {
        /// The first of the bytes.
        address: Address,
        /// How many.
        len: u64,
    },
    /// The configured write policy requires a footprint that could not be established.
    UnresolvedWrite,
    /// The root's declared entry contract cannot be stated over its stack.
    StackAlignment,
    /// A physical return target or outgoing stack coordinate cannot satisfy its frame's obligation.
    ReturnControl,
}

/// The ordering and indivisible read unit of a modeled block copy.
#[derive(Debug, Clone, Copy)]
pub enum CopyOrder {
    /// Reads the whole source before the first destination write.
    Snapshot,
    /// Reads one complete element before writing it, then advances in the stated direction.
    Stream {
        /// Byte width of each element.
        element_bytes: usize,
        /// Whether successive elements begin at lower addresses.
        reverse: bool,
    },
}

impl CopyOrder {
    /// Returns the lowest address and full linear extent without target-coordinate wrap.
    pub fn span(self, first: Address, len: usize) -> Result<Address, MemoryRefusal> {
        let Self::Stream {
            element_bytes,
            reverse,
        } = self
        else {
            return Ok(first);
        };
        if element_bytes == 0 || !len.is_multiple_of(element_bytes) {
            return Err(MemoryRefusal::BlockLayout);
        }
        if !reverse || len == 0 {
            return Ok(first);
        }
        let delta = len
            .checked_sub(element_bytes)
            .and_then(|delta| i64::try_from(delta).ok())
            .ok_or(MemoryRefusal::AddressRange)?;
        let start = first
            .moved(delta.saturating_neg(), first.pointer_size())
            .filter(|start| first.follows(*start, delta as usize))
            .ok_or(MemoryRefusal::AddressRange)?;
        Ok(start)
    }
}

/// One byte of memory the execution holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Cell {
    /// A known byte.
    Byte(u8),
    /// Unknown bits derived from a stack address on at least one joined path.
    StackBits,
    /// Byte `index` of an address stored `width` bytes wide.
    Piece {
        /// The address stored.
        address: Address,
        /// Which of its bytes this is, from the lowest address up.
        index: u8,
        /// How many bytes it was stored in.
        width: u8,
    },
    /// Byte `index` of a number as wide as a pointer, stored whole `width`
    /// bytes wide: read as its byte, and joined with another number stored
    /// there as the address under the root numbers name ([`Self::Within`]).
    Numeral {
        /// The byte.
        byte: u8,
        /// Which of the number's bytes this is, from the lowest address up.
        index: u8,
        /// How many bytes it was stored in.
        width: u8,
    },
    /// Byte `index` of an address under `root` at an offset nobody knows
    /// ([`Value::Within`]), stored `width` bytes wide: what two addresses, or
    /// two numbers, stored there on two paths join to.
    Within {
        /// The root every address it may be lies under.
        root: Root,
        /// The width governing arithmetic under the root.
        pointer: PointerSize,
        /// Which of its bytes this is, from the lowest address up.
        index: u8,
        /// How many bytes it was stored in.
        width: u8,
    },
}

impl Rename for Cell {
    fn rename(&mut self, renaming: &mut Renaming) {
        match self {
            Self::Byte(_) | Self::StackBits | Self::Numeral { .. } => {}
            Self::Piece {
                address,
                index: _,
                width: _,
            } => address.rename(renaming),
            Self::Within { root, .. } => root.rename(renaming),
        }
    }
}

impl Cell {
    /// The heap object whose address this byte is a byte of, where it is one:
    /// an address stored under a heap root, exactly or at an offset nobody
    /// knows.
    const fn heap_root(self) -> Option<Root> {
        match self {
            Self::Piece { address, .. } if matches!(address.root(), Root::Heap(_)) => {
                Some(address.root())
            }
            Self::Within { root, .. } if matches!(root, Root::Heap(_)) => Some(root),
            _ => None,
        }
    }

    /// Whether it is the first byte of an address under a stack root: where
    /// memory holds a pointer that may point into the stack.
    const fn starts_stack_address(self) -> bool {
        matches!(self, Self::Piece { address, index: 0, .. } if address.root().may_reference_stack())
    }

    /// Returns whether a byte may retain private stack-pointer bits.
    const fn may_reference_stack(self) -> bool {
        matches!(self, Self::StackBits)
            || matches!(self, Self::Piece { address, .. } if address.root().may_reference_stack())
            || matches!(self, Self::Within { root, .. } if root.may_reference_stack())
    }

    /// Whether two cells hold the same: they are one cell, or both a known
    /// byte, the same one, whatever value it is a byte of.
    fn agrees(self, other: Self) -> bool {
        self == other || self.byte().is_some_and(|byte| other.byte() == Some(byte))
    }

    /// The byte it holds, where it holds a known one.
    const fn byte(self) -> Option<u8> {
        match self {
            Self::Byte(byte) | Self::Numeral { byte, .. } => Some(byte),
            Self::StackBits | Self::Piece { .. } | Self::Within { .. } => None,
        }
    }

    /// Whether this is byte `index` of `number` stored `width` bytes wide
    /// in `order` ([`Self::Numeral`]).
    fn is_numeral_of(self, number: u64, index: u8, width: u8, order: Endianness) -> bool {
        let Self::Numeral {
            byte,
            index: at,
            width: stored,
        } = self
        else {
            return false;
        };
        let bytes = number.to_le_bytes();
        let wide = usize::from(width);
        if (at, stored) != (index, width)
            || bytes
                .get(wide..)
                .is_some_and(|high| high.iter().any(|byte| *byte != 0))
        {
            return false;
        }
        let position = match order {
            Endianness::Little => Some(usize::from(index)),
            Endianness::Big => wide
                .checked_sub(usize::from(index))
                .and_then(|above| above.checked_sub(1)),
        };
        position.and_then(|position| bytes.get(position)) == Some(&byte)
    }

    /// What two bytes of one address or number, stored on two paths, join
    /// to, where they differ: an address under one root at an offset nobody
    /// knows, where both are addresses under it or numbers, which as
    /// addresses lie under `numeric`.
    fn join_within(self, other: Self, numeric: Option<Root>) -> Option<Self> {
        let region = |cell: Self| match cell {
            Self::Piece {
                address,
                index,
                width,
            } => Some((address.root(), Some(address.pointer_size()), index, width)),
            Self::Within {
                root,
                pointer,
                index,
                width,
            } => Some((root, Some(pointer), index, width)),
            Self::Numeral { index, width, .. } => Some((numeric?, None, index, width)),
            Self::Byte(_) | Self::StackBits => None,
        };
        let (root, left, index, width) = region(self)?;
        let (other_root, right, other_index, other_width) = region(other)?;
        if (root, index, width) != (other_root, other_index, other_width) {
            return None;
        }
        let pointer = match (left, right) {
            (Some(left), Some(right)) if left == right => left,
            (Some(pointer), None) | (None, Some(pointer)) => pointer,
            (None, None) => PointerSize::try_from_bytes(u32::from(width))?,
            _ => return None,
        };
        Some(Self::Within {
            root,
            pointer,
            index,
            width,
        })
    }
}

/// What a load reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Loaded {
    /// Known bytes, lowest address first (inline up to 16 bytes for zero-alloc scalar/128b loads).
    Bytes(SmallVec<[u8; 16]>),
    /// An address stored whole at exactly the bytes read.
    Address(Address),
    /// An address under a root at an offset nobody knows, stored whole at
    /// exactly the bytes read ([`Value::Within`]).
    Within {
        /// The root every address it may be lies under.
        root: Root,
        /// The width governing arithmetic under the root.
        pointer: PointerSize,
    },
    /// Unknown bits retaining stack-pointer provenance.
    StackDerived,
    /// Anything else.
    Unknown,
}

/// What a bounded string scan found, and how many bytes it inspected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringScan<S> {
    /// What came before the first terminator, or `None` where unknown data
    /// or the limit came first.
    pub string: Option<S>,
    /// The bytes the scan inspected, the terminator or the unknown byte that
    /// stopped it included.
    pub inspected: usize,
    /// Whether the scan read every unit its limit allowed, each known and
    /// none a terminator: where a routine bounded by that many units reads
    /// no further (`strnlen`, `strncpy`), what came first is all it sees.
    pub filled: bool,
}

/// The bytes an allocation holds: those it holds on every path, and the most
/// it may hold, which an access is judged against, where its allocator states
/// it.
///
/// `malloc(8)` holds exactly eight bytes; `VirtualAlloc` of 100 bytes holds at
/// least a page, and exactly one where the platform's page size is fixed; a
/// size the call does not state holds no byte known to belong to it and has
/// no extent to be past.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockSize {
    /// The bytes it holds on every path.
    pub guaranteed: u64,
    /// The most bytes it may hold, where they are known.
    pub extent: Option<u64>,
}

impl BlockSize {
    /// A size no allocator states.
    pub const UNSTATED: Self = Self {
        guaranteed: 0,
        extent: None,
    };

    /// Exactly `bytes`.
    #[must_use]
    pub const fn exact(bytes: u64) -> Self {
        Self {
            guaranteed: bytes,
            extent: Some(bytes),
        }
    }

    /// At least `bytes`, with no extent known.
    #[must_use]
    pub const fn at_least(bytes: u64) -> Self {
        Self {
            guaranteed: bytes,
            extent: None,
        }
    }
}

impl From<Option<u64>> for BlockSize {
    /// Exactly the bytes stated, or [`BlockSize::UNSTATED`].
    fn from(bytes: Option<u64>) -> Self {
        bytes.map_or(Self::UNSTATED, Self::exact)
    }
}

/// The allocator a block belongs to: its family, and the heap of that family
/// it was made in where the routine names one (`HeapAlloc`'s handle, the
/// block `HeapCreate` made it). A deallocator ends only a block of its own
/// family, and of its own heap where both name one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Allocator {
    /// The family, where the routine states one.
    pub family: Option<AllocatorFamily>,
    /// The heap: the root of the block its handle names.
    pub heap: Option<Root>,
}

impl Allocator {
    /// Whether a deallocator of this allocator may end a block of `family`
    /// made in `heap`: every part each states agrees.
    #[must_use]
    pub fn admits(self, family: Option<AllocatorFamily>, heap: Option<Root>) -> bool {
        self.family.is_none_or(|wanted| family == Some(wanted))
            && self
                .heap
                .zip(heap)
                .is_none_or(|(wanted, made)| wanted == made)
    }
}

impl From<Option<AllocatorFamily>> for Allocator {
    /// The family alone, of no named heap.
    fn from(family: Option<AllocatorFamily>) -> Self {
        Self { family, heap: None }
    }
}

/// How an object's lifetime stands over the paths joined into a state, and
/// what ended it.
///
/// A site is the call of the outermost activation whose execution ended the
/// object, as `(block, instruction)`. An access in every state but
/// [`Self::Live`] is a finding ([`FindingKind::Ended`]); the states apart from it say
/// whether a deallocation the execution stated ended the object on every
/// path, on some, or whether an effect it cannot follow may have.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Lifetime {
    /// Live on every joined path.
    Live,
    /// Ended on every joined path by a stated deallocation at one of `sites`.
    Ended {
        /// The deallocations that ended it.
        sites: BTreeSet<(usize, usize)>,
    },
    /// Ended on some joined paths by a stated deallocation at one of
    /// `sites`, and live on the others.
    EndedOnSome {
        /// The deallocations that ended it where it ended.
        sites: BTreeSet<(usize, usize)>,
    },
    /// Possibly ended by an effect the execution cannot follow (a call
    /// through an unknown pointer, a deallocation of an unknown address), on
    /// a path where it was not already ended; `sites` are the stated
    /// deallocations that ended it on other paths.
    PossiblyEnded {
        /// The stated deallocations that ended it on some path.
        sites: BTreeSet<(usize, usize)>,
    },
}

impl Lifetime {
    /// Whether the object is live on every path.
    #[must_use]
    pub const fn is_live(&self) -> bool {
        matches!(self, Self::Live)
    }

    /// How surely the object has ended: `None` where it is live on every
    /// path.
    #[must_use]
    pub const fn ending(&self) -> Option<Ending> {
        match self {
            Self::Live => None,
            Self::Ended { .. } => Some(Ending::Every),
            Self::EndedOnSome { .. } => Some(Ending::Some),
            Self::PossiblyEnded { .. } => Some(Ending::Possibly),
        }
    }

    /// The stated deallocations that ended the object on some path.
    #[must_use]
    pub fn sites(&self) -> Option<&BTreeSet<(usize, usize)>> {
        match self {
            Self::Live => None,
            Self::Ended { sites } | Self::EndedOnSome { sites } | Self::PossiblyEnded { sites } => {
                Some(sites)
            }
        }
    }

    /// The lifetime over both paths: the weaker of the two states, with the
    /// sites of both. Ended on one path and live on the other is ended on
    /// some; an effect that may have ended it on either path may have ended
    /// it on the join.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        let sites = || {
            let mut sites = self.sites().cloned().unwrap_or_default();
            sites.extend(other.sites().into_iter().flatten().copied());
            sites
        };
        match (self, other) {
            (Self::Live, Self::Live) => Self::Live,
            (Self::PossiblyEnded { .. }, _) | (_, Self::PossiblyEnded { .. }) => {
                Self::PossiblyEnded { sites: sites() }
            }
            (Self::Ended { .. }, Self::Ended { .. }) => Self::Ended { sites: sites() },
            _ => Self::EndedOnSome { sites: sites() },
        }
    }

    /// The lifetime once an effect the execution cannot follow may have
    /// ended the object: one already ended on every path stays ended, and
    /// one live on some path may have ended there.
    #[must_use]
    fn possibly_ended(&self) -> Self {
        match self {
            Self::Ended { .. } | Self::PossiblyEnded { .. } => self.clone(),
            Self::Live => Self::PossiblyEnded {
                sites: BTreeSet::new(),
            },
            Self::EndedOnSome { sites } => Self::PossiblyEnded {
                sites: sites.clone(),
            },
        }
    }
}

/// What a deallocation of an address does, classified by what the address
/// names.
///
/// [`Self::Released`] ends a live object and [`Self::Null`] does nothing, as
/// the C library states them; [`Self::Ended`], [`Self::Interior`],
/// [`Self::NotHeap`] and [`Self::OtherFamily`] are deallocations no allocator
/// defines; [`Self::Unknown`] names nothing the execution can follow.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FreeOutcome {
    /// Ended the live object the address starts.
    Released,
    /// A null pointer: no effect.
    Null,
    /// An object whose lifetime is not live on every path: ended, ended on
    /// some, or possibly ended, with the earlier deallocations' sites.
    Ended {
        /// How the object's lifetime stood before this deallocation.
        lifetime: Lifetime,
    },
    /// An address inside a heap object, `offset` bytes past its start.
    Interior {
        /// The distance from the object's first byte.
        offset: i64,
    },
    /// An address of no heap object: the stack or the image.
    NotHeap,
    /// A live object another allocator family made, or one whose family the
    /// joined paths do not agree on (`made_by` is `None`).
    OtherFamily {
        /// The family that made the object, where every path agrees on one.
        made_by: Option<AllocatorFamily>,
    },
    /// An address the execution cannot name.
    Unknown,
}

impl FreeOutcome {
    /// What was wrong with the release, where it was one no allocator
    /// defines, as surely as the paths that reach it say: a release of a
    /// block an effect the run could not follow may have ended is possibly a
    /// second one, and one of a block the paths made with different families
    /// is of another family on some of them. `None` for a release, a null and
    /// an address the execution cannot name.
    #[must_use]
    pub const fn fault(&self) -> Option<ReleaseFault> {
        match self {
            Self::Released | Self::Null | Self::Unknown => None,
            Self::Ended { lifetime } => match lifetime.ending() {
                Some(ending) => Some(ReleaseFault::Repeated(ending)),
                None => None,
            },
            Self::Interior { .. } => Some(ReleaseFault::Interior),
            Self::NotHeap => Some(ReleaseFault::NotHeap),
            Self::OtherFamily { made_by } => {
                Some(ReleaseFault::OtherFamily(if made_by.is_some() {
                    Ending::Every
                } else {
                    Ending::Some
                }))
            }
        }
    }
}

/// The accessible prefix, extent, lazy initial contents and lifetime of one
/// allocation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Object {
    /// Bytes guaranteed to belong to the allocation on every joined path.
    size: u64,
    /// The most bytes the allocation holds on any joined path, an access past
    /// which is past it on every path; `None` where a path's allocator did
    /// not state its size.
    extent: Option<u64>,
    /// The allocator that made it, where every joined path agrees on one.
    family: Option<AllocatorFamily>,
    /// The heap it was made in, where its routine names one and every
    /// joined path agrees on it.
    heap: Option<Root>,
    /// The call of the outermost activation whose execution allocated it, as
    /// `(block, instruction)`, where every joined path agrees on one.
    site: Option<(usize, usize)>,
    /// Whether it is live, and what ended it where it is not.
    lifetime: Lifetime,
    /// Initial byte value, when a zeroing allocator established one.
    initial: Option<u8>,
    /// Offsets that no longer have known initial contents.
    unknown: Runs<u64>,
    /// Whether its address went where the execution does not follow it, on
    /// some joined path: a routine the run does not follow may then reach it
    /// ([`Memory::escape_heap`]). One that has not is the execution's alone,
    /// as the private stack is.
    escaped: bool,
    /// The low bits of its start its allocator states: a page allocator's
    /// block starts on a page, an aligned one at its alignment, on every
    /// joined path.
    alignment: Option<RootCongruence>,
}

impl Rename for Object {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            size: _,
            extent: _,
            family: _,
            heap,
            site: _,
            lifetime: _,
            initial: _,
            unknown: _,
            escaped: _,
            alignment: _,
        } = self;
        heap.rename(renaming);
    }
}

impl Object {
    /// A live allocation of `size`, made by allocator `family`, each byte
    /// `initial` where it states one.
    fn fresh(size: BlockSize, initial: Option<u8>, allocator: Allocator) -> Self {
        Self {
            size: size.guaranteed,
            extent: size.extent,
            family: allocator.family,
            heap: allocator.heap,
            site: None,
            lifetime: Lifetime::Live,
            initial,
            unknown: Runs::default(),
            escaped: false,
            alignment: None,
        }
    }

    /// Returns an unwritten byte unless an unknown write reached it.
    fn byte(&self, offset: u64) -> Option<u8> {
        if offset >= self.size || self.unknown.contains(offset) {
            None
        } else {
            self.initial
        }
    }

    /// Marks the offsets of `run` the allocation holds unknown.
    fn forget(&mut self, run: Range<u64>) {
        if self.initial.is_some() {
            self.unknown.insert(run.start..run.end.min(self.size));
        }
    }

    /// Returns the allocation extent and initial bytes common to both paths.
    fn join(&self, other: &Self) -> Self {
        let mut joined = Self {
            size: self.size.min(other.size),
            extent: self
                .extent
                .zip(other.extent)
                .map(|(left, right)| left.max(right)),
            family: self.family.filter(|family| other.family == Some(*family)),
            heap: self.heap.filter(|heap| other.heap == Some(*heap)),
            site: self.site.filter(|site| other.site == Some(*site)),
            lifetime: self.lifetime.join(&other.lifetime),
            initial: self
                .initial
                .filter(|initial| other.initial == Some(*initial)),
            unknown: Runs::default(),
            escaped: self.escaped || other.escaped,
            alignment: self
                .alignment
                .zip(other.alignment)
                .and_then(|(left, right)| left.meet(right)),
        };
        for run in self.unknown.iter().chain(other.unknown.iter()) {
            joined.forget(run);
        }
        joined
    }
}

/// The image bytes one activation's own execution wrote, retained at an
/// observation independently of execution storage, with the write that
/// produced each.
#[derive(Debug, Clone)]
pub struct ImageContents {
    /// Shared image pages holding only the activation's own bytes; private
    /// stack and heap pages are excluded.
    cells: Cells,
    /// The writer of every retained byte.
    writers: ImageWriters,
    /// The offsets that depend on the launch on any path observed: a retained
    /// byte among them is this launch's result, no byte of the program's
    /// ([`Self::runs`]). Retained bytes only ever go, so an offset holding
    /// none here is never read.
    launched: Runs<i64>,
}

impl ImageContents {
    /// Counts the known image bytes [`Self::runs`] returns, the program's,
    /// without assembling runs or copying payloads.
    pub fn payload_bytes_within(
        &self,
        maximum_bytes: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<usize, ObservationSizeRefusal> {
        self.payload_of(maximum_bytes, cancelled, true)
    }

    /// Counts the known image bytes [`Self::launch_runs`] returns, this
    /// launch's, without assembling runs or copying payloads.
    pub fn launch_payload_bytes_within(
        &self,
        maximum_bytes: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<usize, ObservationSizeRefusal> {
        self.payload_of(maximum_bytes, cancelled, false)
    }

    /// Counts the known image bytes, without those that depend on the
    /// launch where `program`, as [`Self::runs_of`] keeps them.
    fn payload_of(
        &self,
        maximum_bytes: usize,
        cancelled: &dyn Fn() -> bool,
        program: bool,
    ) -> Result<usize, ObservationSizeRefusal> {
        let nonnegative = self
            .cells
            .range((Root::Symbol, 0)..=(Root::Symbol, i64::MAX));
        let negative = self
            .cells
            .range((Root::Symbol, i64::MIN)..=(Root::Symbol, -1));
        let mut bytes = 0usize;
        for ((_, at), cell) in nonnegative.chain(negative) {
            if cancelled() {
                return Err(ObservationSizeRefusal::Cancelled);
            }
            if cell.byte().is_some() && (!program || !self.launched.contains(at)) {
                bytes = bytes
                    .checked_add(1)
                    .filter(|bytes| *bytes <= maximum_bytes)
                    .ok_or(ObservationSizeRefusal::OutputLimit)?;
            }
        }
        Ok(bytes)
    }

    /// Keeps the bytes `other` also holds and that activation `since` or a
    /// later one wrote there too, joining their writers; later memory growth
    /// cannot enlarge this observation.
    ///
    /// A page both memories share agrees throughout, and one whose bytes all
    /// keep a writer keeps them all, so only pages that are not both are
    /// read byte by byte.
    pub fn intersect(&mut self, other: &Memory, since: u32) {
        self.writers = self.writers.join(&other.writers.owned_since(since));
        let mut derived: Option<Range<i64>> = None;
        for (run, _) in other.derived.held(Root::Symbol) {
            derived = match derived {
                Some(held) if held.end == run.start => Some(held.start..run.end),
                Some(held) => {
                    self.launched.insert(held);
                    Some(run)
                }
                None => Some(run),
            };
        }
        if let Some(held) = derived {
            self.launched.insert(held);
        }
        let mut removed = Vec::new();
        for page in self.cells.page_keys() {
            let shared = self.cells.shares_page(&other.cells, page);
            let written = self
                .cells
                .page_limits(page)
                .is_some_and(|(first, last)| self.writers.writes_all(first, last));
            if shared && written {
                continue;
            }
            for key in self.cells.keys_on_page(page) {
                if (!shared
                    && !self
                        .cells
                        .get(&key)
                        .zip(other.cells.get(&key))
                        .is_some_and(|(mine, theirs)| mine.agrees(theirs)))
                    || (!written && self.writers.writer(key.1).is_none())
                {
                    removed.push(key);
                }
            }
        }
        for key in removed {
            self.cells.remove(&key);
            self.launched.remove(key.1..key.1.saturating_add(1));
        }
    }

    /// Returns the known runs of the program in unsigned image order under
    /// the caller's output bound: the bytes every launch leaves.
    pub fn runs(&self, maximum_bytes: usize) -> Option<Vec<ImageWrite>> {
        self.runs_of(maximum_bytes, true)
    }

    /// Returns the known runs this launch left in unsigned image order under
    /// the caller's output bound, the bytes that depend on the launch among
    /// them: the run's own result.
    pub fn launch_runs(&self, maximum_bytes: usize) -> Option<Vec<ImageWrite>> {
        self.runs_of(maximum_bytes, false)
    }

    /// Returns the known runs, without the bytes that depend on the launch
    /// where `program`.
    fn runs_of(&self, maximum_bytes: usize, program: bool) -> Option<Vec<ImageWrite>> {
        let nonnegative = self
            .cells
            .range((Root::Symbol, 0)..=(Root::Symbol, i64::MAX));
        let negative = self
            .cells
            .range((Root::Symbol, i64::MIN)..=(Root::Symbol, -1));
        let mut runs: Vec<ImageWrite> = Vec::new();
        let mut bytes = 0usize;
        let mut next = None;
        let mut run_owner = None;
        for ((_, at), cell) in nonnegative.chain(negative) {
            let Some(byte) = cell
                .byte()
                .filter(|_| !program || !self.launched.contains(at))
            else {
                next = None;
                continue;
            };
            bytes = bytes.saturating_add(1);
            if bytes > maximum_bytes {
                return None;
            }
            // A run is what one activation wrote: where another invocation's
            // bytes begin, so does another run, and two calls' writes left
            // side by side are never one value. One activation's several
            // stores (an unrolled decoder's) stay one run.
            let writer = self.writers.writer(at);
            let owner = writer.map(|writer| (writer.activation, writer.site.is_some()));
            match runs.last_mut() {
                Some(run) if next == Some(at) && run_owner == owner => {
                    run.bytes.push(byte);
                    if let Some(site) = writer.and_then(|writer| writer.site)
                        && let Err(index) = run.sites.binary_search(&site)
                    {
                        run.sites.insert(index, site);
                    }
                }
                _ => {
                    run_owner = owner;
                    runs.push(ImageWrite {
                        address: at.cast_unsigned(),
                        bytes: vec![byte],
                        sites: writer.and_then(|writer| writer.site).into_iter().collect(),
                    });
                }
            }
            next = at.cast_unsigned().checked_add(1).map(u64::cast_signed);
        }
        Some(runs)
    }
}

/// An activation that returned: where its frame lay on the shared stack,
/// and how surely it had returned on the paths joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Returned {
    /// The stack pointer it was entered with on the shared stack
    /// ([`Root::Stack`]), below which its frame lay; `None` for a frame of
    /// its own ([`Root::StackFrame`]), whose root names it.
    entry: Option<i64>,
    /// Whether it had returned on every joined path or on some.
    ending: Ending,
}

/// The bytes a static execution holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Memory {
    /// Every byte the execution has an answer for.
    cells: Cells,
    /// Known instruction-source writes and entries belonging to this path.
    sources: InstructionSources,
    /// Initial image bindings invalidated by exact writes or unresolved aliases.
    image_origins: ImageOrigins,
    /// The image's addresses a mapping replaced with fresh pages, which no
    /// longer read as the image binds them ([`Self::replace_pages`]).
    remapped: Remapped,
    /// The write that produced each image byte.
    writers: ImageWriters,
    /// The write that produced each byte under any other root.
    storage_writers: StorageWriters,
    /// The write the running instruction performs.
    current: CurrentWriter,
    /// Live heap objects; absence prevents dereferencing a stale allocation identity.
    objects: BTreeMap<Root, Object>,
    /// The low bits of the bases of the roots the run named for want of
    /// computing them ([`Bases`]).
    bases: Bases,
    /// Attested numeric ranges in this root's physical address space.
    disjoint_numeric: Option<Arc<[Range<u64>]>>,
    /// A memory operation whose contract could not be established.
    refusal: Option<MemoryRefusal>,
    /// The write that reached storage that may not be written, which the
    /// machine faults: why it may not be written, its first byte and how many
    /// it writes. The path goes no further than that write.
    fault: Option<(MemoryRefusal, Address, u64)>,
    /// Whether an address into the stack has escaped where the execution
    /// cannot follow it.
    stack_escaped: bool,
    /// The activations that have returned, by number: an access through a
    /// pointer into a returned frame is a use of storage that has ended
    /// ([`Self::end_frame`]).
    returned: BTreeMap<u32, Returned>,
    /// The host's objects outside the heap for this root.
    extents: Option<Extents>,
    /// Where the run records what this memory's accesses find wrong with
    /// the program; `None` outside a run.
    findings: Option<Findings>,
    /// The bits no write has reached since their object began.
    unwritten: Unwritten,
    /// What is kept of the values stored here whole: the objects stored
    /// pointers were formed into, and the spans of stored values.
    stored: Stored,
    /// The objects the running access goes through.
    through: Through,
    /// The decisions of the path this memory runs on.
    decisions: Decisions,
    /// The process launch the run begins in, which notes the paths' reads of
    /// it; `None` outside a launch.
    launch: Option<Launched>,
    /// What each byte holds of the launch ([`LaunchBytes`]).
    derived: LaunchBytes,
    /// How what the operation running now writes depends on the launch
    /// ([`Self::begin_operation`]).
    writing: Writing,
}

/// The host's table of objects outside the heap for one root
/// ([`ObjectExtents`]), shared by every path of the run, and how much of the
/// root's stack it describes on this path.
#[derive(Clone)]
struct Extents {
    /// The host's table.
    table: Arc<dyn ObjectExtents>,
    /// The lowest offset of [`Root::Stack`] the table describes: the root
    /// function's frame lies above it, and below it lies a callee's storage,
    /// whose layout the root's is not. `i64::MAX` once the root's activation
    /// runs another function's body, which lays its frame out as it does.
    floor: i64,
}

impl fmt::Debug for Extents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Extents")
            .field("table", &self.table)
            .field("floor", &self.floor)
            .finish_non_exhaustive()
    }
}

/// One table is one table: every path of a run shares the run's.
impl PartialEq for Extents {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.table, &other.table) && self.floor == other.floor
    }
}

impl Eq for Extents {}

impl Hash for Extents {
    fn hash<H: Hasher>(&self, state: &mut H) {
        ptr::hash(Arc::as_ptr(&self.table).cast::<u8>(), state);
        self.floor.hash(state);
    }
}

impl Rename for Memory {
    /// Findings are recorded for the whole execution, not held by a path:
    /// they are shared, and compared by identity, as they are.
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            cells,
            sources,
            image_origins: _,
            remapped: _,
            writers,
            storage_writers,
            current,
            objects,
            bases,
            disjoint_numeric: _,
            refusal: _,
            fault,
            stack_escaped: _,
            returned,
            extents: _,
            findings: _,
            unwritten,
            stored,
            through,
            decisions: _,
            launch: _,
            derived,
            writing: _,
        } = self;
        if !renaming.is_identity() {
            *returned = mem::take(returned)
                .into_iter()
                .map(|(mut activation, frame)| {
                    renaming.activation(&mut activation);
                    (activation, frame)
                })
                .collect();
        }
        cells.rename(renaming);
        sources.rename(renaming);
        writers.rename(renaming);
        storage_writers.rename(renaming);
        current.rename(renaming);
        objects.rename(renaming);
        bases.rename(renaming);
        if let Some((_, address, _)) = fault {
            address.rename(renaming);
        }
        unwritten.rename(renaming);
        stored.rename(renaming);
        derived.rename(renaming);
        through.rename(renaming);
    }
}

impl Memory {
    /// Counts what this memory holds ([`Tally`]): its pages, each once
    /// however many memories share it, and the allocations it tracks.
    pub fn tally(&self, tally: &mut Tally) {
        self.cells.tally(tally);
        tally.held.objects = tally.held.objects.saturating_add(self.objects.len());
    }

    /// Retains the valid numeric disjointness declarations for this root.
    pub fn set_disjoint_numeric(&mut self, ranges: Vec<Range<u64>>, width: PointerSize) {
        let mut ranges = ranges;
        ranges.retain(|range| {
            range.start < range.end
                && width.mask_unsigned(range.start) == range.start
                && width.mask_unsigned(range.end.saturating_sub(1)) == range.end.saturating_sub(1)
        });
        ranges.sort_unstable_by_key(|range| (range.start, range.end));
        self.disjoint_numeric = (!ranges.is_empty()).then(|| Arc::from(ranges));
    }

    /// Checks that the whole numeric write lies in one independently mapped range.
    fn disjoint_numeric_span(&self, address: Address, len: usize) -> bool {
        if address.root() != Root::Number || address.linear_prefix_len(len) != len {
            return false;
        }
        let first = address.offset().cast_unsigned();
        let Some(end) = u64::try_from(len)
            .ok()
            .and_then(|len| first.checked_add(len))
        else {
            return false;
        };
        self.disjoint_numeric.as_ref().is_some_and(|ranges| {
            ranges
                .iter()
                .any(|range| range.start <= first && end <= range.end)
        })
    }

    /// Forgets numeric cells that lack a disjoint physical mapping.
    fn forget_unmapped_numeric(&mut self) {
        let Some(ranges) = &self.disjoint_numeric else {
            self.erase_interval(Root::Number, i64::MIN, i64::MAX);
            return;
        };
        let mut start = Included((Root::Number, i64::MIN));
        let end = Included((Root::Number, i64::MAX));
        loop {
            let key = self.cells.range((start, end)).next().map(|(key, _)| key);
            let Some(key) = key else { break };
            start = Excluded(key);
            if !ranges
                .iter()
                .any(|range| range.contains(&key.1.cast_unsigned()))
            {
                self.cells.remove(&key);
            }
        }
    }

    /// Returns whether paths can merge without mixing distinct
    /// instruction-source histories: what their protection changes left in
    /// force joins ([`InstructionSources::joins`]).
    pub fn same_instruction_sources(&self, other: &Self) -> bool {
        self.sources.joins(&other.sources)
    }

    /// Borrows instruction events without projecting them into ordinary data cells.
    pub const fn instruction_sources(&self) -> &InstructionSources {
        &self.sources
    }

    /// Borrows the path's source history for body and write admission.
    pub fn instruction_sources_mut(&mut self) -> &mut InstructionSources {
        &mut self.sources
    }

    /// Returns whether a complete image cell retains its declared initial binding.
    pub fn initial_image_binding(&self, address: Address, len: usize) -> bool {
        self.refusal.is_none()
            && self.image_origins.unchanged(address, len)
            && !self.remaps(address, len)
    }

    /// Whether a mapping replaced any of the `len` bytes at `address`, so the
    /// image no longer says what they hold ([`Self::replace_pages`]).
    #[must_use]
    pub fn remaps(&self, address: Address, len: usize) -> bool {
        if address.root() != Root::Symbol || len == 0 {
            return false;
        }
        let Some(last) = address.offset_at(len.saturating_sub(1)) else {
            return true;
        };
        // No replaced range reaches the last offset ([`Self::replace_pages`]).
        let start = address.offset();
        let end = last.saturating_add(1);
        if start <= last {
            self.remapped.overlaps(start, end)
        } else {
            self.remapped.overlaps(start, i64::MAX) || self.remapped.overlaps(i64::MIN, end)
        }
    }

    /// Replaces the `len` bytes at `address` with fresh pages, as a mapping
    /// placed over them does (`mmap` with `MAP_FIXED`): zeros where `zeroed`,
    /// nothing a read takes otherwise (`munmap`, or a file's bytes). The pages
    /// lie in the image's addresses, or in a live block at offsets from its
    /// start up to the most it may hold.
    ///
    /// No cell there survives, nor one another root that may name them holds,
    /// and no instruction or launch wrote them; a later write fills them as
    /// it fills any byte. In the image, the image no longer says what they
    /// hold. In a block, they read zero only where the block's own bytes do:
    /// a block whose bytes are not all zero, or whose size the run does not
    /// know, reads nothing there.
    ///
    /// Returns whether it replaced them: a span in neither, or one that wraps
    /// the address space or the offsets' sign, is no range of pages a program
    /// maps.
    pub fn replace_pages(&mut self, address: Address, len: usize, zeroed: bool) -> bool {
        let root = address.root();
        if len == 0 || address.linear_prefix_len(len) != len {
            return false;
        }
        let start = address.offset();
        let Some(end) = address
            .offset_at(len.saturating_sub(1))
            .filter(|last| *last >= start)
            .and_then(|last| last.checked_add(1))
        else {
            return false;
        };
        let placeable = match root {
            Root::Symbol => true,
            Root::Heap(_) => self.live(root).is_some_and(|object| {
                start >= 0
                    && object
                        .extent
                        .is_none_or(|extent| end.cast_unsigned() <= extent)
            }),
            _ => false,
        };
        if !placeable {
            return false;
        }
        // Code there is replaced as a write replaces it: no instruction
        // fetched since is vouched for.
        self.sources.dirty_fetch();
        self.forget_named_elsewhere(root, false, false);
        self.writers.write(address, len, None);
        self.storage_writers.write(address, len, None);
        self.mark_written(address, len);
        self.erase_interval(root, start, end.saturating_sub(1));
        if root == Root::Symbol {
            self.remapped.replace(start, end, zeroed);
            self.image_origins.rebind(address, len);
        } else if let Some(object) = self.objects.get_mut(&root) {
            let run = start.cast_unsigned()..end.cast_unsigned();
            if zeroed && object.initial == Some(0) {
                object.unknown.remove(run);
            } else {
                object.forget(run);
            }
        }
        true
    }

    /// The image stretches a write of this path reached, by unsigned offset
    /// and in order, from the one reaching `from` on; `None` where a write it
    /// could not place may have reached any, or an access was refused. A
    /// cell no stretch reaches holds its initial binding
    /// ([`Self::initial_image_binding`]).
    pub fn written_image(
        &self,
        from: u64,
    ) -> Option<impl Iterator<Item = RangeInclusive<u64>> + '_> {
        self.refusal
            .is_none()
            .then(|| self.image_origins.written(from))
            .flatten()
    }

    /// The instructions whose writes the `len` bytes at `address` hold, where
    /// one instruction wrote each byte: bytes no write of this path reached,
    /// and bytes joined paths wrote at different instructions, name none.
    #[must_use]
    pub fn write_sites(&self, address: Address, len: usize) -> BTreeSet<WriteSite> {
        (0..len)
            .filter_map(|index| address.offset_at(index))
            .filter_map(|at| {
                if address.root() == Root::Symbol {
                    self.writers.writer(at)
                } else {
                    self.storage_writers.writer(address.root(), at)
                }
            })
            .filter_map(|writer| writer.site)
            .collect()
    }

    /// Returns a memory-contract refusal, when one occurred.
    pub const fn refusal(&self) -> Option<MemoryRefusal> {
        self.refusal
    }

    /// Withholds this execution's facts after an unsupported memory access.
    pub fn refuse(&mut self, reason: MemoryRefusal) {
        self.refusal.get_or_insert(reason);
    }

    /// The write that reached storage that may not be written
    /// ([`Self::deny_write`]): why it may not be, its first byte and how many
    /// it writes. The machine faults it, and the path goes no further. `None`
    /// where no write faulted.
    pub const fn fault(&self) -> Option<(MemoryRefusal, Address, u64)> {
        self.fault
    }

    /// Denies the write of `len` bytes at `address` for `reason`. A write
    /// the run places exactly into storage the image, a protection change the
    /// path made or the write guard states may not be written
    /// ([`MemoryRefusal::ReadOnlyImage`]), or at
    /// addresses no mapping holds ([`MemoryRefusal::Unmapped`]), is one the
    /// machine faults, where the program's own store makes it
    /// ([`Self::fault`]). One through an address the run cannot place (in an
    /// opaque or stack-derived root, which the guard judges as a write it
    /// cannot place) may land elsewhere, and like any other reason refuses
    /// the execution.
    pub fn deny_write(&mut self, reason: MemoryRefusal, address: Address, len: usize) {
        let placed = !matches!(
            address.root(),
            Root::Opaque { .. } | Root::StackDerived { .. }
        );
        if matches!(
            reason,
            MemoryRefusal::ReadOnlyImage | MemoryRefusal::Unmapped
        ) && placed
        {
            self.fault
                .get_or_insert((reason, address, u64::try_from(len).unwrap_or(u64::MAX)));
        } else {
            self.refuse(reason);
        }
    }

    /// Admits an access of `len` bytes at `address`, moving bytes as
    /// `transfer` says: records what it finds wrong with the program at the
    /// running instruction, where it lands ([`Self::access_finding`]) and
    /// against the object its pointer was formed into ([`Self::set_through`]),
    /// and returns the refusal where the executor cannot model the access at
    /// all. An access the program should not make is still made.
    pub fn admit(&self, address: Address, len: usize, transfer: Transfer) -> Option<MemoryRefusal> {
        if let Some(kind) = self.access_finding(address, len) {
            let accessed = Some((address, u64::try_from(len).unwrap_or(u64::MAX)));
            self.record(kind, accessed, self.found_object(address));
        }
        if let Some(object) = self.through.object(transfer) {
            self.judge_formed(address, len, object);
        }
        if let Some(reason) = self.access_refusal(address, len) {
            return Some(reason);
        }
        if transfer != Transfer::Read {
            return None;
        }
        self.undecided(address, len, |_, _, held| Self::denies_read(held))
            .or_else(|| {
                self.unreadable(address, len)
                    .then_some(MemoryRefusal::NotReadable)
            })
    }

    /// Whether `held` in force over a byte denies a read of it: installed
    /// permissions without read access; the storage's own admit it.
    fn denies_read(held: Option<InstructionPermissions>) -> bool {
        held.is_some_and(|permissions| !permissions.readable)
    }

    /// The first piece of the `len` bytes from `address` over which the
    /// ways that may be in force ([`InForce`](crate::analysis::execution::InForce)) differ on whether `denies`
    /// an access of the piece's bytes, as one held there says
    /// ([`MemoryRefusal::UndecidedProtection`]).
    fn undecided(
        &self,
        address: Address,
        len: usize,
        denies: impl Fn(Address, u64, Option<InstructionPermissions>) -> bool,
    ) -> Option<MemoryRefusal> {
        let span = u64::try_from(len).ok().filter(|span| *span != 0)?;
        if !self.sources.undecided_permissions() {
            return None;
        }
        self.sources
            .permissions_over(address, span)
            .into_iter()
            .find(|(piece, bytes, in_force)| {
                in_force
                    .decide(|held| denies(*piece, *bytes, held))
                    .is_none()
            })
            .map(|(address, len, _)| MemoryRefusal::UndecidedProtection { address, len })
    }

    /// Whether the path leaves any of the `len` bytes from `address` without
    /// read permission on every way that may be in force over it: a
    /// protection change installed no access over one.
    #[must_use]
    pub fn unreadable(&self, address: Address, len: usize) -> bool {
        let Ok(span) = u64::try_from(len) else {
            return false;
        };
        len != 0
            && self
                .sources
                .permissions_over(address, span)
                .into_iter()
                .any(|(_, _, in_force)| in_force.all(Self::denies_read))
    }

    /// States the objects the running access goes through: every access
    /// admitted from here until the next statement is judged against the
    /// object its direction names, whatever object it lands in. Whoever
    /// knows the access's pointers states them before it and
    /// [`Through::default`] after it.
    pub const fn set_through(&mut self, through: Through) {
        self.through = through;
    }

    /// Where the running store writes through its pointer, where the paths
    /// that met keep the offsets the pointer may lie at
    /// ([`Through::storing`]).
    #[must_use]
    pub const fn storing(&self) -> Option<Storing> {
        self.through.storing
    }

    /// Whether an access of `len` bytes at `address` is one the program may
    /// make and the executor can model: nothing found, nothing refused.
    /// Asks; records nothing.
    pub fn is_sound(&self, address: Address, len: usize) -> bool {
        self.access_refusal(address, len).is_none() && self.access_finding(address, len).is_none()
    }

    /// The refusal of an access of `len` bytes at `address` the executor
    /// cannot model: one whose last byte has no offset in its root, which only
    /// a 128-bit coordinate leaving the 64-bit offsets can have. At narrower
    /// widths a span runs on modulo the width, as the machine computes it.
    pub fn access_refusal(&self, address: Address, len: usize) -> Option<MemoryRefusal> {
        (len != 0 && address.offset_at(len.saturating_sub(1)).is_none())
            .then_some(MemoryRefusal::AddressRange)
    }

    /// What is wrong with an access of `len` bytes at `address`, as the
    /// program would make it: heap storage whose lifetime ended, or a span
    /// past the extent of the object its first byte lies in (a heap block's
    /// as its allocator made it, any other's as the host's table states it).
    #[must_use]
    pub fn access_finding(&self, address: Address, len: usize) -> Option<FindingKind> {
        if len == 0 || address.offset_at(len.saturating_sub(1)).is_none() {
            return None;
        }
        if let Root::StackFrame(activation) = address.root()
            && let Some(frame) = self.returned.get(&activation)
        {
            return Some(FindingKind::Ended(frame.ending));
        }
        if !matches!(address.root(), Root::Heap(_)) {
            let object = self.stated_object(address)?;
            return u64::try_from(len)
                .is_ok_and(|len| !object.holds(address, len))
                .then_some(FindingKind::PastExtent(object.source));
        }
        let object = self.objects.get(&address.root())?;
        if let Some(ending) = object.lifetime.ending() {
            return Some(FindingKind::Ended(ending));
        }
        let extent = object.extent?;
        let within = address
            .offset()
            .cast_unsigned()
            .checked_add(len as u64)
            .is_some_and(|end| end <= extent);
        (!within).then_some(FindingKind::PastExtent(ExtentSource::Allocator))
    }

    /// Records `kind` as found at the running instruction, in the run's
    /// record, with the bytes `access` reached, the `object` it was judged
    /// against and the decisions of the path that found it
    /// ([`Self::set_decisions`]). A memory outside a run, or before its first
    /// instruction, records nothing.
    pub fn record(
        &self,
        kind: FindingKind,
        access: Option<(Address, u64)>,
        object: Option<FoundObject>,
    ) {
        if let (Some(findings), Some(site)) = (
            &self.findings,
            self.current.0.and_then(|writer| writer.site),
        ) && !findings.has(site.body, site.block, site.instruction, kind)
        {
            // The first path to find it gives the evidence: a loop that finds
            // it on every iteration reads its witness out once.
            findings.record(Finding {
                body: site.body,
                block: site.block,
                instruction: site.instruction,
                kind,
                access,
                object,
                witness: self.decisions.witness(),
            });
        }
    }

    /// The object `address` lies in, as a finding names it: the heap block
    /// its root is, or the object outside the heap the host's table states.
    fn found_object(&self, address: Address) -> Option<FoundObject> {
        match address.root() {
            root @ Root::Heap(_) => {
                let object = self.objects.get(&root)?;
                let ended_at = match &object.lifetime {
                    Lifetime::Live => BTreeSet::new(),
                    Lifetime::Ended { sites }
                    | Lifetime::EndedOnSome { sites }
                    | Lifetime::PossiblyEnded { sites } => sites.clone(),
                };
                Some(FoundObject::Block {
                    root,
                    size: object.size,
                    extent: object.extent,
                    family: object.family,
                    allocated_at: object.site,
                    ended_at,
                })
            }
            root => self
                .stated_object(address)
                .map(|object| FoundObject::Stated { root, object }),
        }
    }

    /// The decisions of the path this memory runs on.
    #[must_use]
    pub const fn decisions(&self) -> &Decisions {
        &self.decisions
    }

    /// States the decisions of the path this memory runs on, which every
    /// finding it records from here carries as its witness.
    pub fn set_decisions(&mut self, decisions: Decisions) {
        self.decisions = decisions;
    }

    /// Hands the run the host's table of objects outside the heap, which
    /// every access outside the heap is judged against from here on.
    pub fn set_object_extents(&mut self, table: Arc<dyn ObjectExtents>) {
        self.extents = Some(Extents {
            table,
            floor: i64::MIN,
        });
    }

    /// States the lowest offset of [`Root::Stack`] the host's table describes
    /// on this path ([`State`](crate::analysis::execution::State) keeps it as
    /// its activations change): the root function's frame lies above it.
    pub fn set_stated_frame_floor(&mut self, floor: i64) {
        if let Some(extents) = &mut self.extents {
            extents.floor = floor;
        }
    }

    /// Hands the run's record of findings to this memory, which records in
    /// it what its accesses find wrong with the program.
    pub fn set_findings(&mut self, findings: Findings) {
        self.findings = Some(findings);
    }

    /// Hands the run's launch to this memory, which notes from here on every
    /// read of it the run makes ([`Launched::was_read`]).
    pub fn set_launch(&mut self, launch: Launched) {
        self.launch = Some(launch);
    }

    /// Notes that the run reads the `len` bytes at `address`, where they
    /// reach its launch ([`Launched::note`]): the program's load, a model's
    /// read in its place, a fetch of the code it runs. [`Self::load`], the
    /// string scans and the copies note their own reads; a reader of the
    /// cells for any other purpose (a join, an intersection, a publication's
    /// walk) reads none of them for the run and notes nothing.
    ///
    /// What the bytes hold of the launch, read through an address moving as
    /// the running operation's reads do, joins what it has read
    /// ([`Launched::operation_read`]).
    pub fn note_read(&self, address: Address, len: usize) {
        if let Some(launch) = &self.launch {
            launch.note(address.root(), address.offset(), len);
            launch.note_operation_read(self.derived.read(address, len, self.writing.reads_at));
        }
    }

    /// Records that the running operation wrote the `len` bytes at
    /// `address`: they hold what it writes of the launch, sitting where the
    /// addresses it writes through move ([`Writing`]). An opaque operation
    /// that has read anything of the launch writes what varies.
    fn mark_written(&mut self, address: Address, len: usize) {
        if self.launch.is_none() {
            return;
        }
        let read = self.operation_read();
        let content = if (self.writing.opaque || self.writing.combines) && read != Dependence::Fixed
        {
            Dependence::Varies
        } else {
            self.writing.content
        };
        self.derived
            .write(address, len, self.writing.writes_at, content);
    }

    /// The object outside the heap `address` lies in, as the host's table
    /// states it, with where its extent comes from.
    #[must_use]
    pub fn stated_object(&self, address: Address) -> Option<StorageObject> {
        let extents = self.extents.as_ref()?;
        if address.root() == Root::Stack && address.offset() < extents.floor {
            return None;
        }
        extents.table.object(address)
    }

    /// Whether the host states objects outside the heap for this run: what a
    /// pointer outside the heap can be formed into.
    #[must_use]
    pub const fn states_objects(&self) -> bool {
        self.extents.is_some()
    }

    /// Keeps `object`, the start of the object a pointer was formed into, as
    /// that of the pointer just stored in `width` bytes at `at`.
    pub fn keep_formed(&mut self, at: Address, width: usize, object: Address) {
        self.stored.store_object(at, width, object);
    }

    /// The start of the object the pointer stored in exactly `width` bytes
    /// at `at` was formed into, where the span still holds it.
    #[must_use]
    pub fn formed(&self, at: Address, width: usize) -> Option<Address> {
        self.stored.object(at, width)
    }

    /// Keeps the store just made of `width` bytes at `at`, of a value
    /// `holder` with `span` ([`Span`]), known to equal it; `None` for one
    /// held exactly, whose bytes say it: their layout is kept with them,
    /// where memory holds what was stored in bytes one after another, so a
    /// meeting of paths that stored different values there reads each
    /// side's value whole ([`Self::join`]). A store it could not place
    /// leaves nothing a meeting could read back.
    pub fn keep_span(&mut self, at: Address, width: usize, span: Option<Span>, holder: Holder) {
        if let Some(span) = span {
            self.stored.store_span(at, width, span, holder);
            return;
        }
        let consecutive = width
            .checked_sub(1)
            .and_then(|last| Some((at.offset_at(last)?, i64::try_from(last).ok()?)))
            .is_some_and(|(end, last)| at.offset().checked_add(last) == Some(end));
        let held = consecutive
            && self.accessible(at.root(), at.offset(), width)
            && match self.contents(at, width, None) {
                Loaded::Address(_) => true,
                Loaded::Bytes(bytes) => bytes.len() == width,
                Loaded::Within { .. } | Loaded::StackDerived | Loaded::Unknown => false,
            };
        if held {
            self.cells.record(at.root(), at.offset(), width);
        }
    }

    /// The span of the value stored in exactly `width` bytes at `at`, where
    /// the span still holds it, now held by `holder`, the value a load of it
    /// just defined.
    pub fn load_span(&mut self, at: Address, width: usize, holder: Holder) -> Option<Span> {
        self.stored.load_span(at, width, holder)
    }

    /// The span of the value stored in exactly `width` bytes at `at`, where
    /// the span still holds it, for a value that never narrows it: a
    /// parameter bound from the stack slot its caller staged it in.
    #[must_use]
    pub fn stored_span(&self, at: Address, width: usize) -> Option<Span> {
        self.stored.span(at, width)
    }

    /// The span of what the `width` bytes at `at` hold exactly, as a stored
    /// value whose span memory kept no more of ([`Span::of`]): an address
    /// stored whole, or known bytes read as a signed number in `byte_order`.
    /// A join asks it, which reads for no run: it notes nothing.
    #[must_use]
    pub fn held_span(
        &self,
        at: Address,
        width: usize,
        byte_order: Option<Endianness>,
    ) -> Option<Span> {
        if !self.accessible(at.root(), at.offset(), width) {
            return None;
        }
        match self.contents(at, width, None) {
            Loaded::Address(address) => Some(Span::offsets(
                address.root(),
                IntervalRange::constant(address.offset()),
            )),
            Loaded::Bytes(bytes) if bytes.len() == width && (1..=8).contains(&width) => {
                let order = byte_order.or_else(|| (width == 1).then_some(Endianness::Little))?;
                let mut word = [0u8; 8];
                match order {
                    Endianness::Little => word.get_mut(..width)?.copy_from_slice(&bytes),
                    Endianness::Big => {
                        for (slot, byte) in word.iter_mut().zip(bytes.iter().rev()) {
                            *slot = *byte;
                        }
                    }
                }
                let shift = u32::try_from(64usize.checked_sub(width.checked_mul(8)?)?).ok()?;
                let number = i64::from_le_bytes(word)
                    .checked_shl(shift)?
                    .checked_shr(shift)?;
                Some(Span::numbers(IntervalRange::constant(number)))
            }
            Loaded::Bytes(_) | Loaded::Within { .. } | Loaded::StackDerived | Loaded::Unknown => {
                None
            }
        }
    }

    /// Narrows the span of the value stored in exactly `width` bytes at `at`
    /// to `span`, where `holder`, the value a path narrowed to it, is still
    /// known to equal it.
    pub fn narrow_span(&mut self, at: Address, width: usize, holder: Holder, span: Span) {
        self.stored.narrow(at, width, holder, span);
    }

    /// Records an access of `len` bytes at `address`, through a pointer
    /// formed into the object starting at `object`, that runs outside that
    /// object as the host's table states it: past its extent, whatever
    /// object the access itself lands in.
    fn judge_formed(&self, address: Address, len: usize, object: Address) {
        // A pointer into a frame that has returned uses storage that ended,
        // wherever on the stack it lands now.
        if let Root::StackFrame(activation) = object.root()
            && let Some(frame) = self.returned.get(&activation)
            && address.root() != object.root()
        {
            self.record(
                FindingKind::Ended(frame.ending),
                Some((address, u64::try_from(len).unwrap_or(u64::MAX))),
                None,
            );
            return;
        }
        // An access in another root than the object's, as through an
        // unknown address, is no access this judges.
        if address.root() != object.root() {
            return;
        }
        let Some(stated) = self.stated_object(object) else {
            return;
        };
        let within = u64::try_from(len).is_ok_and(|len| stated.holds(address, len));
        if !within && len != 0 {
            self.record(
                FindingKind::PastExtent(stated.source),
                Some((address, u64::try_from(len).unwrap_or(u64::MAX))),
                Some(FoundObject::Stated {
                    root: object.root(),
                    object: stated,
                }),
            );
        }
    }

    /// The allocation `root` names, where it is live on every path.
    fn live(&self, root: Root) -> Option<&Object> {
        self.objects
            .get(&root)
            .filter(|object| object.lifetime.is_live())
    }

    /// Checks destination lifetime, coordinates and protection before any
    /// write or escape: an image byte's own, and what a protection change the
    /// path made installed over any byte ([`Self::installed_write_refusal`]).
    ///
    /// Target-width wrapping splits the span into linear image queries. A write
    /// covering a complete small address space checks that space only once.
    pub fn write_refusal(
        &self,
        address: Address,
        len: usize,
        image: Option<&dyn ImageData>,
    ) -> Option<MemoryRefusal> {
        if let Some(reason) = self.admit(address, len, Transfer::Write) {
            return Some(reason);
        }
        let (Some(at), Some(image)) = (address.image_address(), image) else {
            return self.installed_write_refusal(address, len);
        };
        if len == 0 {
            return None;
        }
        let protected = if address.covers_space(len) {
            image.read_only_overlap(0, 1u64 << address.pointer_size().bits())
        } else {
            let prefix = address.linear_prefix_len(len);
            let suffix = len.saturating_sub(prefix);
            // A piece the ways in force over it write apart splits the path.
            let denies = |piece: Address, bytes, held| {
                Self::denies_image_write(address, at, image, (piece, bytes, held))
            };
            if let Some(undecided) = self.undecided(address, prefix, denies) {
                return Some(undecided);
            }
            let Ok(span) = u64::try_from(prefix) else {
                return Some(MemoryRefusal::ReadOnlyImage);
            };
            self.sources
                .permissions_over(address, span)
                .into_iter()
                .any(|(piece, bytes, in_force)| in_force.all(|held| denies(piece, bytes, held)))
                || (suffix != 0 && image.read_only_overlap(0, suffix as u64))
        };
        protected.then_some(MemoryRefusal::ReadOnlyImage)
    }

    /// Why the path may not write the `len` bytes from `address`, outside any
    /// image, by what its protection changes installed over them: a piece
    /// every way in force over denies writes is read-only storage, and one
    /// they write apart splits the path
    /// ([`MemoryRefusal::UndecidedProtection`]). Where nothing was installed
    /// the storage's own permissions hold, which the write guard judges.
    fn installed_write_refusal(&self, address: Address, len: usize) -> Option<MemoryRefusal> {
        let denies = |held: Option<InstructionPermissions>| {
            held.is_some_and(|permissions| !permissions.writable)
        };
        if let Some(undecided) = self.undecided(address, len, |_, _, held| denies(held)) {
            return Some(undecided);
        }
        let span = u64::try_from(len).ok().filter(|span| *span != 0)?;
        self.sources
            .permissions_over(address, span)
            .into_iter()
            .any(|(_, _, in_force)| in_force.all(denies))
            .then_some(MemoryRefusal::ReadOnlyImage)
    }

    /// Whether `held` in force over the `bytes` image bytes from `piece`, of
    /// a write from `address` (at `at` in the image), denies the write:
    /// installed permissions without write access, or, for the storage's
    /// own, the image's.
    fn denies_image_write(
        address: Address,
        at: u64,
        image: &dyn ImageData,
        (piece, bytes, held): (Address, u64, Option<InstructionPermissions>),
    ) -> bool {
        match held {
            Some(permissions) => !permissions.writable,
            None => {
                let offset = piece
                    .offset()
                    .wrapping_sub(address.offset())
                    .cast_unsigned();
                image.read_only_overlap(at.wrapping_add(offset), bytes)
            }
        }
    }

    /// The path a write is checked on, whose addresses are `width` wide, over
    /// `image`: what it may write, and its instruction-source history.
    #[must_use]
    pub fn write_path<'a>(
        &'a mut self,
        image: Option<&'a dyn ImageData>,
        width: PointerSize,
    ) -> WritePath<'a> {
        WritePath::new(&mut self.sources, image, width)
    }

    /// Whether the image byte at `address` still holds what the image binds,
    /// for a byte of read-only image: one no protection change covered on
    /// this path, or one no write since reached.
    fn image_byte_holds(&self, address: Address) -> bool {
        !self.sources.protection_changed(address, 1) || self.image_origins.unchanged(address, 1)
    }

    /// Records a refusal before a write can install a partial memory effect,
    /// and otherwise states that the write reaches its span: none of its
    /// bits is never written from here on.
    fn admit_write(&mut self, address: Address, len: usize) -> bool {
        if let Some(reason) = self.admit(address, len, Transfer::Write) {
            self.refuse(reason);
            false
        } else {
            let start = address.offset();
            let end = i64::try_from(len).map_or(i64::MAX, |len| start.saturating_add(len));
            self.unwritten.write(address.root(), start, end);
            self.stored.write(address.root(), start, end);
            true
        }
    }

    /// Creates replacement storage carrying only the destination's allocation extent.
    pub fn write_candidate(&self, address: Address) -> Self {
        let mut candidate = Self::default();
        if let Some(object) = self.live(address.root()) {
            candidate.objects.insert(
                address.root(),
                Object::fresh(
                    BlockSize {
                        guaranteed: object.size,
                        extent: object.extent,
                    },
                    None,
                    Allocator {
                        family: object.family,
                        heap: object.heap,
                    },
                ),
            );
        }
        // The candidate states contents only; what was never written is the
        // memory's own.
        candidate.unwritten = Unwritten::default();
        candidate
    }

    /// Registers a fresh allocation of `size` made by `allocator`, without
    /// materializing its initial bytes: each is `initial` where it states
    /// one, else never written. A size of `None` is one the allocator did not
    /// state: no byte is known to belong to it, and no access is past it.
    pub fn allocate(
        &mut self,
        root: Root,
        size: impl Into<BlockSize>,
        initial: Option<u8>,
        allocator: impl Into<Allocator>,
    ) {
        let size = size.into();
        if initial.is_none() {
            self.unwritten
                .begin(root, 0, i64::try_from(size.guaranteed).unwrap_or(i64::MAX));
        } else {
            self.unwritten.write_root(root);
            self.stored.write_root(root);
        }
        self.objects
            .insert(root, Object::fresh(size, initial, allocator.into()));
    }

    /// States the low bits of the start of `root` ([`Self::alignment`]):
    /// of an allocation, where its allocator places it; of a root the run
    /// named for want of computing it ([`Root::Opaque`]), as the operation
    /// naming it states.
    pub fn align(&mut self, root: Root, alignment: RootCongruence) {
        if let Some(object) = self.objects.get_mut(&root) {
            object.alignment = Some(alignment);
        } else if matches!(root, Root::Opaque { .. }) {
            self.bases.align(root, alignment);
        }
    }

    /// The low bits of the start of `root`, where they are stated: of an
    /// allocation, whether it still lives or not, as its number does not
    /// change when it ends; of a root the run named, wherever it is named,
    /// as its name does not change when the activation that named it
    /// returns.
    #[must_use]
    pub fn alignment(&self, root: Root) -> Option<RootCongruence> {
        self.objects
            .get(&root)
            .and_then(|object| object.alignment)
            .or_else(|| self.bases.get(root))
    }

    /// States the call of the outermost activation, `(block, instruction)`,
    /// whose execution made the live allocation `root`.
    pub fn locate(&mut self, root: Root, site: (usize, usize)) {
        if let Some(object) = self.objects.get_mut(&root) {
            object.site = Some(site);
        }
    }

    /// The call of the outermost activation whose execution made the live
    /// allocation `root`, where every path agrees on one.
    #[must_use]
    pub fn allocation_site(&self, root: Root) -> Option<(usize, usize)> {
        self.objects.get(&root)?.site
    }

    /// Whether `address` is never the null address on this path: it names
    /// storage that never lies at null, which the path knows it does. That is
    /// a byte of a heap block as its allocator made it, or the end just past
    /// it, whether the block still lives or not, as its number does not
    /// change when it ends; a byte of the stack the path holds, because it
    /// wrote it or the launch did; or a byte of the run's launch
    /// ([`Launched::holds`]). The stack and an allocator's blocks are never
    /// placed at null; image addresses are left to the image.
    #[must_use]
    pub fn never_null(&self, address: Address) -> bool {
        let root = address.root();
        let offset = address.offset();
        address.never_null()
            || self
                .launch
                .as_ref()
                .is_some_and(|launch| launch.holds(address))
            || (matches!(root, Root::Heap(_))
                && self
                    .objects
                    .get(&root)
                    .is_some_and(|object| offset.cast_unsigned() <= object.size))
            || (root.is_stack_storage() && self.cells.contains_key(&(root, offset)))
    }

    /// Returns the bytes a live allocation is known to hold on every path,
    /// and the allocator that made it where every path agrees on one.
    #[must_use]
    pub fn object(&self, root: Root) -> Option<(u64, Option<AllocatorFamily>)> {
        self.live(root).map(|object| (object.size, object.family))
    }

    /// The length of the live allocation `root`, where it is known: where
    /// every path holds exactly as many bytes as it is sure to, the block
    /// made of one size. `None` for a block the paths made at different
    /// sizes, or one an allocator granted at least some bytes of.
    #[must_use]
    pub fn length(&self, root: Root) -> Option<u64> {
        self.live(root)
            .filter(|object| object.extent == Some(object.size))
            .map(|object| object.size)
    }

    /// Returns the allocator that made the live allocation `root`: its
    /// family and its heap, each where every path agrees on it.
    #[must_use]
    pub fn made_by(&self, root: Root) -> Option<Allocator> {
        self.live(root).map(|object| Allocator {
            family: object.family,
            heap: object.heap,
        })
    }

    /// Deallocates `address` by allocator `family` where one is stated, the
    /// call at `site` doing it, and says what the address named.
    ///
    /// Only the start of an object live on every path, made by `family`,
    /// ends: its lifetime becomes ended at `site` and its contents are
    /// discarded ([`FreeOutcome::Released`]). Anything else changes nothing,
    /// and is classified: an object not live on every path, an interior
    /// pointer, another family's object (or one whose family the paths do
    /// not agree on, where a family is stated), the stack or the image, and
    /// an address the execution cannot name.
    ///
    /// # Arguments
    ///
    /// * `address` - The address deallocated.
    /// * `family` - The deallocator's allocator family, where it states one.
    /// * `site` - The call of the outermost activation whose execution
    ///   deallocates, as `(block, instruction)`.
    pub fn free(
        &mut self,
        address: Address,
        allocator: impl Into<Allocator>,
        site: Option<(usize, usize)>,
    ) -> FreeOutcome {
        // The block as the release finds it, before it ends.
        let object = self.found_object(address);
        let outcome = self.release(address, allocator.into(), site);
        if let Some(fault) = outcome.fault() {
            self.record(FindingKind::Release(fault), Some((address, 0)), object);
        }
        outcome
    }

    /// Ends the object `address` starts, where it is a live heap object of
    /// `family`, as [`Self::free`] does, finding nothing.
    fn release(
        &mut self,
        address: Address,
        allocator: Allocator,
        site: Option<(usize, usize)>,
    ) -> FreeOutcome {
        let root = address.root();
        match root {
            Root::Heap(_) => {}
            Root::Symbol | Root::Stack | Root::StackFrame(_) | Root::StackAligned { .. } => {
                return FreeOutcome::NotHeap;
            }
            _ => return FreeOutcome::Unknown,
        }
        let Some(object) = self.objects.get_mut(&root) else {
            return FreeOutcome::Unknown;
        };
        if !object.lifetime.is_live() {
            // Where it was still live, this release ends it: after it the
            // block has ended on every path.
            let before = object.lifetime.clone();
            let mut sites = before.sites().cloned().unwrap_or_default();
            if !matches!(before, Lifetime::Ended { .. }) {
                sites.extend(site);
            }
            object.lifetime = Lifetime::Ended { sites };
            self.erase_interval(root, i64::MIN, i64::MAX);
            return FreeOutcome::Ended { lifetime: before };
        }
        if address.offset() != 0 {
            return FreeOutcome::Interior {
                offset: address.offset(),
            };
        }
        if !allocator.admits(object.family, object.heap) {
            return FreeOutcome::OtherFamily {
                made_by: object.family,
            };
        }
        object.lifetime = Lifetime::Ended {
            sites: site.into_iter().collect(),
        };
        self.erase_interval(root, i64::MIN, i64::MAX);
        FreeOutcome::Released
    }

    /// Ends every live block made in `heap`, as destroying the heap does,
    /// at `site`; a heap the execution cannot name may be any, so every
    /// lifetime becomes possibly ended ([`Self::invalidate_lifetimes`]).
    pub fn destroy_heap(&mut self, heap: Option<Root>, site: Option<(usize, usize)>) {
        let Some(heap) = heap else {
            self.invalidate_lifetimes();
            return;
        };
        let ended: Vec<Root> = self
            .objects
            .iter_mut()
            .filter(|(_, object)| object.heap == Some(heap) && object.lifetime.is_live())
            .map(|(root, object)| {
                object.lifetime = Lifetime::Ended {
                    sites: site.into_iter().collect(),
                };
                *root
            })
            .collect();
        for root in ended {
            self.erase_interval(root, i64::MIN, i64::MAX);
        }
    }

    /// Marks every heap lifetime an unknown call may end as possibly ended,
    /// and discards the contents of every such heap object: those whose
    /// address escaped ([`Self::escape_heap`]). An object whose address never
    /// left the execution is one no routine it does not follow can name, so
    /// the call can neither end it nor write it.
    pub fn invalidate_lifetimes(&mut self) {
        let escaped: Vec<Root> = self
            .objects
            .iter_mut()
            .filter(|(_, object)| object.escaped)
            .map(|(root, object)| {
                object.lifetime = object.lifetime.possibly_ended();
                *root
            })
            .collect();
        for root in escaped {
            self.erase_interval(root, i64::MIN, i64::MAX);
        }
    }

    /// Returns whether a heap access stays inside a live allocation's proven extent.
    fn accessible(&self, root: Root, offset: i64, len: usize) -> bool {
        if len == 0 || !matches!(root, Root::Heap(_)) {
            return true;
        }
        let Some(object) = self.live(root) else {
            return false;
        };
        offset
            .cast_unsigned()
            .checked_add(len as u64)
            .is_some_and(|end| end <= object.size)
    }

    /// Returns a stored cell or a byte supplied by a live object's initializer.
    fn cell(&self, root: Root, offset: i64) -> Option<Cell> {
        self.cell_in(&mut self.cells.cursor(), root, offset)
    }

    /// [`Self::cell`], read through `cursor`, a reader of this memory's
    /// cells that finds a page once for a run of reads in it.
    fn cell_in(&self, cursor: &mut CellCursor<'_>, root: Root, offset: i64) -> Option<Cell> {
        if !self.accessible(root, offset, 1) {
            return None;
        }
        cursor.get((root, offset)).or_else(|| {
            self.objects
                .get(&root)?
                .byte(offset.cast_unsigned())
                .map(Cell::Byte)
        })
    }

    /// Whether `root` has an initial backing byte value that an absent cell
    /// reads from ([`Object::initial`]).
    fn has_backing(&self, root: Root) -> bool {
        self.objects
            .get(&root)
            .is_some_and(|object| object.initial.is_some())
    }

    /// Returns the exclusive unsigned offset limit for a 1-byte access under
    /// `root`: `Some(u64::MAX)` when every offset is accessible (non-heap
    /// roots), `Some(size)` for a live heap object, or `None` when no offset
    /// is accessible.
    fn accessible_limit(&self, root: Root) -> Option<u64> {
        if !matches!(root, Root::Heap(_)) {
            return Some(u64::MAX);
        }
        self.live(root).map(|object| object.size)
    }

    /// Reads the initial backing byte at `(root, offset)` when no explicit
    /// cell covers it and the byte is accessible.
    fn backing_cell(&self, root: Root, offset: i64) -> Option<Cell> {
        if !self.accessible(root, offset, 1) {
            return None;
        }
        self.objects
            .get(&root)?
            .byte(offset.cast_unsigned())
            .map(Cell::Byte)
    }

    /// Hides backing bytes overwritten by an unknown transfer, which may have
    /// written them, and forgets what was kept of the stores it reached.
    fn forget_backing(&mut self, root: Root, offset: i64, len: usize) {
        let end = i64::try_from(len).map_or(i64::MAX, |len| offset.saturating_add(len));
        self.stored.write(root, offset, end);
        self.hide_backing(root, offset, len);
    }

    /// Hides the backing bytes of `len` bytes at `offset` under `root`, which
    /// the paths that met wrote apart: no backing byte is what they hold.
    /// What both kept of the stores that wrote them stays ([`Stored::join`]).
    fn hide_backing(&mut self, root: Root, offset: i64, len: usize) {
        let end = i64::try_from(len).map_or(i64::MAX, |len| offset.saturating_add(len));
        self.unwritten.write(root, offset, end);
        if let Some(object) = self.objects.get_mut(&root)
            && let start = offset.cast_unsigned()
            && let Some(end) = start.checked_add(len as u64)
        {
            object.forget(start..end);
        }
    }

    /// Discards initial byte knowledge while retaining the allocation's
    /// lifetime and extent: an unknown effect may have written any of it.
    fn clear_backing(&mut self, root: Root) {
        self.unwritten.write_root(root);
        self.stored.write_root(root);
        if let Some(object) = self.objects.get_mut(&root) {
            object.initial = None;
            object.unknown.clear();
        }
    }

    /// Marks the stack as escaped: from now on any name may reach all of it,
    /// and so the address of every heap object it holds.
    pub fn escape_stack(&mut self) {
        if self.stack_escaped {
            return;
        }
        self.stack_escaped = true;
        let held: Vec<Root> = self
            .cells
            .others(..)
            .filter(|((root, _), _)| root.is_stack_storage())
            .filter_map(|(_, cell)| cell.heap_root())
            .collect();
        for root in held {
            self.escape_heap(root);
        }
    }

    /// Marks the heap object at `root` escaped: its address went where the
    /// execution does not follow it, so a routine the run does not follow
    /// may end it or write it ([`Self::invalidate_lifetimes`],
    /// [`Self::clobber`]). Whatever it holds escapes with it: the address of
    /// another heap object stored in it, and the stack, where it holds an
    /// address into the stack.
    pub fn escape_heap(&mut self, root: Root) {
        let mut pending = vec![root];
        let mut stack = false;
        while let Some(root) = pending.pop() {
            match self.objects.get_mut(&root) {
                Some(object) if !object.escaped => object.escaped = true,
                _ => continue,
            }
            for (_, cell) in self.cells.others((root, i64::MIN)..=(root, i64::MAX)) {
                stack |= cell.may_reference_stack();
                pending.extend(cell.heap_root());
            }
        }
        if stack {
            self.escape_stack();
        }
    }

    /// Records that `activation` returned, its frame entered at `entry` on
    /// the shared stack or, for `None`, a frame of its own, where a pointer
    /// into the frame survives it: one of the addresses it `handed` back, or
    /// one stored in memory. A frame nothing points into leaves no record, so
    /// a loop calling a function comes back round to the state it left. A
    /// stored address into the frame on the shared stack is marked as one
    /// into the returned frame ([`Self::returned_frame`]), the way the
    /// frame's own root marks a pointer into a frame of its own: a pointer
    /// the frame left behind (`*out = &local`) is then judged as a use of
    /// ended storage, whatever the stack holds where it lands. A stored
    /// address already marked as one into an earlier returned frame stays
    /// that frame's: a later activation entered at the same place, as a
    /// loop calling a function enters each, did not leave it.
    pub fn end_frame(&mut self, activation: u32, entry: Option<i64>, handed: &[Address]) {
        let own = Root::StackFrame(activation);
        let into = |address: Address| {
            address.root() == own
                || entry
                    .is_some_and(|entry| address.root() == Root::Stack && address.offset() < entry)
        };
        // A pointer an earlier activation entered at the same place left, and
        // that was formed into that activation's frame when it returned, is
        // a pointer into the earlier frame, not into this one.
        let earlier = |at: Address, width: usize| {
            self.formed(at, width).is_some_and(
                |object| matches!(object.root(), Root::StackFrame(other) if other != activation),
            )
        };
        // A pointer into the frame lies under a stack root, so only the
        // first bytes of stored stack addresses can begin one.
        let left: Vec<(Address, usize)> = self
            .cells
            .stack_addresses()
            .filter_map(|((root, offset), cell)| match cell {
                Cell::Piece {
                    address,
                    index: 0,
                    width,
                } if into(address) => Some((
                    Address::new(root, offset, address.pointer_size()),
                    usize::from(width),
                )),
                _ => None,
            })
            .filter(|(at, width)| !earlier(*at, *width))
            .collect();
        if left.is_empty() && !handed.iter().any(|address| into(*address)) {
            return;
        }
        self.returned.insert(
            activation,
            Returned {
                entry,
                ending: Ending::Every,
            },
        );
        if entry.is_some() {
            let frame = Address::new(own, 0, PointerSize::Bit64);
            for (at, width) in left {
                self.keep_formed(at, width, frame);
            }
        }
    }

    /// The returned frame `address` lies in, as the object a pointer into it
    /// is formed into: a frame of its own, or the frame of a returned
    /// activation entered above `address` on the shared stack, the nearest
    /// one where several were.
    pub fn returned_frame(&self, address: Address) -> Option<Address> {
        let activation = match address.root() {
            Root::StackFrame(activation) if self.returned.contains_key(&activation) => {
                Some(activation)
            }
            Root::Stack => self
                .returned
                .iter()
                .filter_map(|(activation, frame)| Some((frame.entry?, *activation)))
                .filter(|(entry, _)| address.offset() < *entry)
                .min()
                .map(|(_, activation)| activation),
            _ => None,
        }?;
        Some(Address::new(
            Root::StackFrame(activation),
            0,
            address.pointer_size(),
        ))
    }

    /// Whether some activation has returned ([`Self::end_frame`]): pointers
    /// then carry the frame they were made in.
    pub fn has_returned(&self) -> bool {
        !self.returned.is_empty()
    }

    /// Whether the heap object at `root` is the execution's alone: one whose
    /// address has not escaped ([`Self::escape_heap`]).
    pub fn holds_heap_privately(&self, root: Root) -> bool {
        matches!(root, Root::Heap(_)) && self.is_private(root, 0)
    }

    /// Whether some heap object is the execution's alone
    /// ([`Self::holds_heap_privately`]).
    pub fn holds_heap_privately_any(&self) -> bool {
        self.objects
            .iter()
            .any(|(root, object)| matches!(root, Root::Heap(_)) && !object.escaped)
    }

    /// The heap objects the `len` bytes at `address` hold an address into.
    pub fn heap_roots_in(&self, address: Address, len: usize) -> Vec<Root> {
        let start = address.offset();
        let end = i64::try_from(len)
            .ok()
            .and_then(|len| start.checked_add(len))
            .unwrap_or(i64::MAX);
        let root = address.root();
        let mut roots: Vec<Root> = self
            .cells
            .others((root, start)..(root, end))
            .filter_map(|(_, cell)| cell.heap_root())
            .collect();
        roots.sort_unstable();
        roots.dedup();
        roots
    }

    /// Lets escape what the address `address` names, as storing it where the
    /// execution cannot follow it does ([`Self::escape_value`]).
    pub fn escape_address(&mut self, address: Address) {
        if address.root().may_reference_stack() {
            self.escape_stack();
        }
        if matches!(address.root(), Root::Heap(_)) {
            self.escape_heap(address.root());
        }
    }

    /// Lets escape what `value` may name, as storing it where the execution
    /// cannot follow it does: the stack, where it may hold a stack address
    /// ([`Self::escape_stack`]), and the heap object it is an address into
    /// ([`Self::escape_heap`]).
    pub fn escape_value<T: Target>(&mut self, value: &Value<T>) {
        if value.may_reference_stack() {
            self.escape_stack();
        }
        if let Some(root) = value.heap_root() {
            self.escape_heap(root);
        }
    }

    /// Whether an address into the stack has escaped.
    #[cfg(test)]
    pub const fn stack_escaped(&self) -> bool {
        self.stack_escaped
    }

    /// Whether the byte at `root + offset` is one only this execution reaches:
    /// the stack below the entry pointer, a callee-local frame, and a frame
    /// realigned from either that lies wholly below it, while the stack has
    /// not escaped; and a heap object whose address has not
    /// ([`Self::escape_heap`]).
    fn is_private(&self, root: Root, offset: i64) -> bool {
        if matches!(root, Root::Heap(_)) {
            return self
                .objects
                .get(&root)
                .is_some_and(|object| !object.escaped);
        }
        let private = match root {
            Root::Stack => offset < 0,
            Root::StackFrame(_) | Root::StackAligned { frame: Some(_), .. } => true,
            Root::StackAligned {
                frame: None, at, ..
            } => at.saturating_add(offset) < 0,
            _ => false,
        };
        private && !self.stack_escaped
    }

    /// Writes `bytes` at `address`.
    pub fn store_bytes(&mut self, address: Address, bytes: &[u8]) {
        self.store_encoded(address, bytes.iter().copied());
    }

    /// Stores an encoding after checking its complete destination extent.
    ///
    /// The entire extent is checked before any write or source-byte inspection.
    pub fn store_encoded(
        &mut self,
        address: Address,
        mut bytes: impl ExactSizeIterator<Item = u8>,
    ) {
        let len = bytes.len();
        if !self.admit_write(address, len) {
            return;
        }
        self.forget_aliases(address, len);
        for index in 0..len {
            let Some(byte) = bytes.next() else {
                return;
            };
            if let Some(at) = address.offset_at(index) {
                self.cells.insert((address.root(), at), Cell::Byte(byte));
            }
        }
    }

    /// Repeats a byte pattern directly into memory.
    ///
    /// An empty pattern establishes unknown bytes. Extent checks and source
    /// cancellation share the exact encoding path used by scalar stores.
    pub fn store_pattern(&mut self, address: Address, pattern: &[u8], len: usize) {
        if pattern.is_empty() {
            self.store_unknown(address, len);
            return;
        }
        self.store_encoded(
            address,
            PatternBytes {
                pattern,
                offset: 0,
                remaining: len,
            },
        );
    }

    /// Writes `value`, an address, `width` bytes wide at `address`.
    pub fn store_address(&mut self, address: Address, value: Address, width: u8) {
        self.store_address_prefix(address, value, width, width);
    }

    /// Writes a prefix retaining the pointer's complete representation width.
    pub fn store_address_prefix(&mut self, address: Address, value: Address, width: u8, bytes: u8) {
        if bytes > width {
            self.refuse(MemoryRefusal::BlockLayout);
            return;
        }
        let may_name_stack = value.root().may_reference_stack();
        self.store_cells(address, bytes, may_name_stack, |index| Cell::Piece {
            address: value,
            index,
            width,
        });
    }

    /// Writes `bytes`, a number as wide as a pointer, at `address`: read as
    /// its bytes, and joined with another number stored there as the address
    /// under the root numbers name ([`Cell::Numeral`]).
    pub fn store_numeral(&mut self, address: Address, bytes: &[u8]) {
        let Ok(width) = u8::try_from(bytes.len()) else {
            self.store_encoded(address, bytes.iter().copied());
            return;
        };
        self.store_cells(address, width, false, |index| Cell::Numeral {
            byte: bytes.get(usize::from(index)).copied().unwrap_or_default(),
            index,
            width,
        });
    }

    /// Writes an address under `root` at an offset nobody knows
    /// ([`Value::Within`]), at `pointer`'s width, `width` bytes wide at
    /// `address`.
    pub fn store_within(&mut self, address: Address, root: Root, pointer: PointerSize, width: u8) {
        let may_name_stack = root.may_reference_stack();
        self.store_cells(address, width, may_name_stack, |index| Cell::Within {
            root,
            pointer,
            index,
            width,
        });
    }

    /// Writes `bytes` cells of one value at `address`, each as `cell` makes
    /// the byte of that index; a value that `may_name_stack` lets the stack
    /// escape where the bytes are not all private.
    fn store_cells(
        &mut self,
        address: Address,
        bytes: u8,
        may_name_stack: bool,
        cell: impl Fn(u8) -> Cell,
    ) {
        let len = usize::from(bytes);
        if !self.admit_write(address, len) {
            return;
        }
        if may_name_stack
            && len > 0
            && (!self.is_private(address.root(), address.offset())
                || address
                    .offset_at(len.saturating_sub(1))
                    .is_none_or(|end| !self.is_private(address.root(), end)))
        {
            self.escape_stack();
        }
        // An address into a heap object escapes with it into storage the
        // execution does not hold alone.
        if let Some(heap) = cell(0).heap_root()
            && len > 0
            && (!self.is_private(address.root(), address.offset())
                || address
                    .offset_at(len.saturating_sub(1))
                    .is_none_or(|end| !self.is_private(address.root(), end)))
        {
            self.escape_heap(heap);
        }
        self.forget_aliases(address, len);
        for index in 0..bytes {
            if let Some(at) = address.offset_at(usize::from(index)) {
                self.cells.insert((address.root(), at), cell(index));
            }
        }
    }

    /// Writes `len` unknown bytes, including spans crossing the target modulus.
    pub fn store_unknown(&mut self, address: Address, len: usize) {
        if len == 0 {
            return;
        }
        if !self.admit_write(address, len) {
            return;
        }
        self.forget_aliases(address, len);
        let root = address.root();
        let start = address.offset();
        self.forget_backing(root, start, len);
        let end = address.offset_at(len.saturating_sub(1));
        if address.covers_space(len) || end.is_none() {
            self.erase_interval(root, i64::MIN, i64::MAX);
        } else if let Some(end) = end {
            if start <= end {
                self.erase_interval(root, start, end);
            } else {
                self.erase_interval(root, start, i64::MAX);
                self.erase_interval(root, i64::MIN, end);
            }
        }
    }

    /// Erases an inclusive interval without overflowing its final coordinate:
    /// whatever erased it may have written it.
    fn erase_interval(&mut self, root: Root, start: i64, end: i64) {
        if start > end {
            return;
        }
        self.unwritten.write(root, start, end.saturating_add(1));
        self.stored.write(root, start, end.saturating_add(1));
        self.storage_writers.erase(root, start, end);
        self.cells.erase(root, start, end);
    }

    /// The realigned frames ([`Root::StackAligned`]) of `frame` some cell is
    /// held under.
    fn realigned_roots(&self, frame: Root) -> Vec<Root> {
        let first = Root::StackAligned {
            frame: None,
            at: i64::MIN,
            bits: 0,
        };
        let mut roots = Vec::new();
        let mut next = self
            .cells
            .range((first, i64::MIN)..)
            .next()
            .map(|((root, _), _)| root);
        while let Some(root) = next {
            let Some((of, _)) = root.realigned_window() else {
                break;
            };
            if of == frame {
                roots.push(root);
            }
            next = self
                .cells
                .range((Excluded((root, i64::MAX)), Unbounded))
                .next()
                .map(|((root, _), _)| root);
        }
        roots
    }

    /// Forgets every cell of a frame realigned from `frame` that may lie at
    /// its offsets `start..=end`: a cell at offset `d` of a base realigned
    /// from `at` lies somewhere in `at - 2^bits + 1 + d ..= at + d`.
    fn erase_realigned(&mut self, frame: Root, start: i64, end: i64) {
        for root in self.realigned_roots(frame) {
            let Some((_, window)) = root.realigned_window() else {
                continue;
            };
            self.erase_interval(
                root,
                start.saturating_sub(*window.end()),
                end.saturating_sub(*window.start()),
            );
        }
    }

    /// Forgets every cell of a frame realigned from `frame` that lies below
    /// its offset `entry` wherever the base is: what an activation that has
    /// returned leaves dead there.
    fn release_realigned(&mut self, frame: Root, entry: i64) {
        for root in self.realigned_roots(frame) {
            let Some((_, window)) = root.realigned_window() else {
                continue;
            };
            self.erase_interval(
                root,
                i64::MIN,
                entry.saturating_sub(*window.end()).saturating_sub(1),
            );
        }
    }

    /// Forgets every byte under another root that a store of `len` bytes at
    /// `address` may also write. A store at an address the execution only
    /// names, through a pointer whose offsets under another root the paths
    /// that met keep ([`Self::storing`]), lands among those offsets, its
    /// length past the highest, and may write nothing else.
    fn forget_aliases(&mut self, address: Address, len: usize) {
        if len == 0 {
            return;
        }
        if address.is_named()
            && let Some((start, end)) = self
                .through
                .storing
                .and_then(|storing| storing.reach(Some(address), Some(len), address.pointer_size()))
            && !start.is_named()
        {
            self.writers.write(address, len, self.current.0);
            self.storage_writers.write(address, len, self.current.0);
            self.mark_written(address, len);
            self.store_unknown_between(start, end);
            return;
        }
        let disjoint_numeric = self.disjoint_numeric_span(address, len);
        if !disjoint_numeric {
            self.image_origins.write(address, len);
        }
        self.writers.write(address, len, self.current.0);
        self.storage_writers.write(address, len, self.current.0);
        self.mark_written(address, len);
        let root = address.root();
        let end = i64::try_from(len)
            .ok()
            .and_then(|len| address.offset().checked_add(len));
        let private = !self.stack_escaped
            && match root {
                Root::StackFrame(_) | Root::StackAligned { frame: Some(_), .. } => true,
                Root::Stack => end.is_some_and(|end| end <= 0),
                Root::StackAligned {
                    frame: None, at, ..
                } => end.is_some_and(|end| at.saturating_add(end) <= 0),
                _ => false,
            };
        self.forget_named_elsewhere(root, private, disjoint_numeric);
        // The window a realigned store may land in, in the frame it was
        // realigned from; and the realigned cells a store into that frame may
        // overlap.
        let last = address
            .offset()
            .saturating_add(i64::try_from(len).unwrap_or(i64::MAX))
            .saturating_sub(1);
        if let Some((frame, window)) = root.realigned_window() {
            self.erase_interval(
                frame,
                window.start().saturating_add(address.offset()),
                window.end().saturating_add(last),
            );
        } else if matches!(root, Root::Stack | Root::StackFrame(_)) {
            self.erase_realigned(root, address.offset(), last);
        }
    }

    /// Forgets every byte under another root than `own` that a store under
    /// `own` may also write: `private` where the store stays in private stack
    /// storage, `disjoint_numeric` where a numeric store lies in a span no
    /// other root maps.
    fn forget_named_elsewhere(&mut self, own: Root, private: bool, disjoint_numeric: bool) {
        let escaped = self.stack_escaped;
        let named_elsewhere = |key: &(Root, i64)| -> bool {
            let (other, at) = *key;
            if other == own {
                return false;
            }
            match (own, other) {
                (Root::StackDerived { .. }, _) | (_, Root::StackDerived { .. }) => true,
                // A realigned frame and the frame it was realigned from alias
                // in a bounded window, forgotten below; two realigned from one
                // frame may overlap anywhere.
                (Root::StackAligned { .. }, Root::StackAligned { .. }) => {
                    own.realigned_window().map(|(frame, _)| frame)
                        == other.realigned_window().map(|(frame, _)| frame)
                }
                (Root::StackAligned { .. }, Root::Stack | Root::StackFrame(_))
                | (Root::Stack | Root::StackFrame(_), Root::StackAligned { .. }) => false,
                (Root::Number | Root::Opaque { .. }, Root::StackAligned { .. }) => escaped,
                (Root::Number, other) if disjoint_numeric => matches!(other, Root::Opaque { .. }),
                // Integer addresses and opaque values may name anything but
                // the private stack.
                (Root::Number | Root::Opaque { .. }, Root::Stack) => at >= 0 || escaped,
                (Root::Number | Root::Opaque { .. }, Root::StackFrame(_)) => escaped,
                (Root::Number | Root::Opaque { .. }, _) => true,
                // Everything else is named by integers and opaque values only.
                (_, Root::Number | Root::Opaque { .. }) => !private,
                _ => false,
            }
        };
        // Skip complete root ranges instead of testing every byte in the
        // destination's growing buffer on each store, and every root of a
        // kind `own` cannot alias: only aliased roots pay for visiting their
        // cells, exactly when those facts are invalidated.
        let mut next = self.next_cell_root(own, None);
        while let Some(other) = next {
            next = self.next_cell_root(own, Some(other));
            let start = if !escaped
                && other == Root::Stack
                && matches!(own, Root::Number | Root::Opaque { .. })
            {
                0
            } else {
                i64::MIN
            };
            if named_elsewhere(&(other, start)) {
                if other == Root::Number
                    && matches!(
                        own,
                        Root::Symbol
                            | Root::Stack
                            | Root::StackFrame(_)
                            | Root::StackAligned { .. }
                            | Root::Heap(_)
                    )
                {
                    self.forget_unmapped_numeric();
                } else {
                    self.erase_interval(other, start, i64::MAX);
                }
            }
        }
        // Storage never written holds no cell, and a store through a name
        // that may alias it may write it as well.
        if matches!(
            own,
            Root::Number
                | Root::Opaque { .. }
                | Root::StackDerived { .. }
                | Root::StackAligned { .. }
        ) {
            let mut roots = self.unwritten.roots();
            roots.extend(self.stored.roots());
            roots.sort_unstable();
            roots.dedup();
            for other in roots {
                let start = if !escaped
                    && other == Root::Stack
                    && matches!(own, Root::Number | Root::Opaque { .. })
                {
                    0
                } else {
                    i64::MIN
                };
                if named_elsewhere(&(other, start)) {
                    self.unwritten.write(other, start, i64::MAX);
                    self.stored.write(other, start, i64::MAX);
                }
            }
        }
        if !private {
            let mut next = self.next_object_root(own, None);
            while let Some(root) = next {
                next = self.next_object_root(own, Some(root));
                if named_elsewhere(&(root, 0)) {
                    self.clear_backing(root);
                }
            }
        }
    }

    /// Where the roots a store under `own` may alias resume past `root`, when
    /// `root` is of a kind it cannot alias; `None` where `root` is one it may.
    ///
    /// An integer, an opaque value or a stack-derived address may name any
    /// root. Every other root is named only by those and by realigned frames:
    /// [`Root::Number`] and, in [`Root`]'s order, the roots past every heap
    /// block. The symbol, the stacks and the heap blocks between are skipped
    /// whole, so a store into one of many heap blocks visits none of the rest.
    fn alias_resumes(own: Root, root: Root) -> Option<Bound<Root>> {
        if matches!(
            own,
            Root::Number | Root::Opaque { .. } | Root::StackDerived { .. }
        ) {
            return None;
        }
        match root {
            Root::Symbol => Some(Included(Root::Number)),
            Root::Stack | Root::StackFrame(_) | Root::Heap(_) => {
                Some(Excluded(Root::Heap(u32::MAX)))
            }
            Root::Number
            | Root::StackDerived { .. }
            | Root::StackAligned { .. }
            | Root::Opaque { .. } => None,
        }
    }

    /// The first root holding a cell past `after` (from the first with
    /// `None`) of a kind a store under `own` may alias
    /// ([`Self::alias_resumes`]).
    fn next_cell_root(&self, own: Root, after: Option<Root>) -> Option<Root> {
        let mut from = after.map_or(Unbounded, |root| Excluded((root, i64::MAX)));
        loop {
            let ((root, _), _) = self.cells.range((from, Unbounded)).next()?;
            match Self::alias_resumes(own, root) {
                None => return Some(root),
                Some(Included(resume)) => from = Included((resume, i64::MIN)),
                Some(Excluded(resume)) => from = Excluded((resume, i64::MAX)),
                Some(Unbounded) => from = Unbounded,
            }
        }
    }

    /// The first root holding an object past `after` (from the first with
    /// `None`) of a kind a store under `own` may alias
    /// ([`Self::alias_resumes`]).
    fn next_object_root(&self, own: Root, after: Option<Root>) -> Option<Root> {
        let mut from = after.map_or(Unbounded, Excluded);
        loop {
            let (root, _) = self.objects.range((from, Unbounded)).next()?;
            match Self::alias_resumes(own, *root) {
                None => return Some(*root),
                Some(resume) => from = resume,
            }
        }
    }

    /// Makes unknown every byte a store under `root` at an offset nothing
    /// knows may write ([`Value::Within`]): every byte under `root`, and every
    /// byte under another root that may name it. Where `root` may name image
    /// storage, no image byte is still the one the image binds.
    pub fn store_unknown_within(&mut self, root: Root) {
        match root {
            Root::Symbol | Root::Number | Root::Opaque { .. } | Root::StackDerived { .. } => {
                self.image_origins.clobber();
            }
            Root::Stack | Root::StackFrame(_) | Root::StackAligned { .. } | Root::Heap(_) => {}
        }
        self.clear_backing(root);
        self.forget_reached(root, i64::MIN, i64::MAX);
    }

    /// Makes unknown every byte a store under `start`'s root that lies at
    /// `start` or above may write, below the offset `end` where that is
    /// known: those bytes, and every byte under another root that may name
    /// them ([`WriteReach::Between`](crate::analysis::execution::WriteReach::Between)).
    /// Where the root may name image
    /// storage, no image byte the store may reach is still the one the image
    /// binds.
    pub fn store_unknown_between(&mut self, start: Address, end: Option<i64>) {
        let root = start.root();
        let from = start.offset();
        let last = end.map_or(i64::MAX, |end| end.saturating_sub(1));
        if from > last {
            return;
        }
        let len =
            usize::try_from(last.abs_diff(from)).map_or(usize::MAX, |len| len.saturating_add(1));
        match root {
            Root::Symbol if end.is_some() => self.image_origins.write(start, len),
            Root::Symbol | Root::Number | Root::Opaque { .. } | Root::StackDerived { .. } => {
                self.image_origins.clobber();
            }
            Root::Stack | Root::StackFrame(_) | Root::StackAligned { .. } | Root::Heap(_) => {}
        }
        self.forget_backing(root, from, len);
        self.forget_reached(root, from, last);
    }

    /// Forgets the cells a store under `root` at offsets `from..=last` may
    /// write: its own, those of another root that may name them, and those
    /// of a frame realigned from or to it that may overlap them.
    fn forget_reached(&mut self, root: Root, from: i64, last: i64) {
        self.erase_interval(root, from, last);
        let private = !self.stack_escaped
            && matches!(
                root,
                Root::StackFrame(_) | Root::StackAligned { frame: Some(_), .. }
            );
        self.forget_named_elsewhere(root, private, false);
        if let Some((frame, window)) = root.realigned_window() {
            self.erase_interval(
                frame,
                window.start().saturating_add(from),
                window.end().saturating_add(last),
            );
        } else if matches!(root, Root::Stack | Root::StackFrame(_)) {
            self.erase_realigned(root, from, last);
        }
    }

    /// Makes unknown every byte a call with no known effect may write: all of
    /// them but the private stack. Such a call may write code as well, so no
    /// instruction fetched since is vouched for, and no image byte is still
    /// the one the image binds.
    pub fn clobber(&mut self) {
        self.sources.dirty_fetch();
        self.image_origins.clobber();
        self.clobber_data();
    }

    /// Makes unknown every byte a call that writes no code may write: all of
    /// them but the private stack, as [`Self::clobber`] does, while the
    /// instructions fetched since stay vouched for and the image keeps the
    /// initial bindings of its code and of its pointer cells that bind code
    /// (an import's slot): the routine writes neither. Writable image bytes
    /// read unknown after it, written or not, since only read-only image is
    /// read from the image where no cell holds it.
    pub fn clobber_data(&mut self) {
        // The pages a mapping placed over the image are storage the call may
        // write, as the image's writable bytes are.
        self.remapped.forget();
        self.clobber_roots(|_| true);
    }

    /// Makes unknown every byte a write of a length nobody knows from inside
    /// `root` may reach: all of the stack where `root` is a view of it, its
    /// frames being views of one storage, and all of `root` otherwise. What
    /// lies under any other root keeps its bytes: no write runs from one
    /// root's storage into another's. The private stack keeps its bytes
    /// unless the stack escaped ([`Self::escape_stack`]), as at
    /// [`Self::clobber_data`].
    pub fn clobber_storage(&mut self, root: Root) {
        let stack = root.is_stack_storage();
        self.clobber_roots(|held| held == root || (stack && held.is_stack_storage()));
    }

    /// Makes unknown what of each root `reaches` admits a call with no known
    /// effect may write ([`Self::clobber_root`]), its backing bytes included.
    fn clobber_roots(&mut self, reaches: impl Fn(Root) -> bool) {
        let mut next = self.objects.first_key_value().map(|(root, _)| *root);
        while let Some(root) = next {
            next = self
                .objects
                .range((Excluded(root), Unbounded))
                .next()
                .map(|(root, _)| *root);
            if reaches(root) && !self.is_private(root, 0) {
                self.clear_backing(root);
            }
        }
        let mut next = self.cells.first_key_value().map(|((root, _), _)| root);
        while let Some(root) = next {
            next = self
                .cells
                .range((Excluded((root, i64::MAX)), Unbounded))
                .next()
                .map(|((root, _), _)| root);
            if reaches(root) {
                self.clobber_root(root);
            }
        }
        // Storage never written holds no cell, and the call may write it as
        // well; so may a span holding a stored pointer.
        let mut roots = self.unwritten.roots();
        roots.extend(self.stored.roots());
        roots.sort_unstable();
        roots.dedup();
        for root in roots {
            if reaches(root) {
                self.clobber_root(root);
            }
        }
    }

    /// Makes unknown what of `root` a call with no known effect may write.
    fn clobber_root(&mut self, root: Root) {
        match root {
            // A heap object whose address never left the execution is no
            // routine's to write.
            Root::Heap(_) if self.is_private(root, 0) => {}
            Root::Stack if !self.stack_escaped => self.erase_interval(root, 0, i64::MAX),
            Root::StackFrame(_) | Root::StackAligned { frame: Some(_), .. }
                if !self.stack_escaped => {}
            // What may lie at or above the entry pointer is the caller's.
            Root::StackAligned {
                frame: None, at, ..
            } if !self.stack_escaped => {
                self.erase_interval(root, at.saturating_neg(), i64::MAX);
            }
            _ => self.erase_interval(root, i64::MIN, i64::MAX),
        }
    }

    /// Forgets the stack below `entry`, the pointer an activation that has
    /// just returned was entered with: those bytes are dead, and the frame
    /// of the next activation entered there begins never written.
    pub fn release_below(&mut self, entry: i64) {
        if let Some(last) = entry.checked_sub(1) {
            self.cells.erase(Root::Stack, i64::MIN, last);
        }
        self.release_realigned(Root::Stack, entry);
        if !self.stack_escaped {
            self.unwritten.begin(Root::Stack, i64::MIN, entry);
        }
    }

    /// States that the frame of an activation entered with its stack pointer
    /// at `entry` of `root` begins never written below it.
    pub fn begin_frame(&mut self, root: Root, entry: i64) {
        if !self.stack_escaped {
            self.unwritten.begin(root, i64::MIN, entry);
        }
    }

    /// The bits of the `len` bytes at `address` that no write has reached
    /// since their object began, byte by byte from the lowest address:
    /// `None` where every bit was written, or may have been.
    #[must_use]
    pub fn unwritten_bits(&self, address: Address, len: usize) -> Option<Vec<u8>> {
        if self.unwritten.is_empty() || len == 0 {
            return None;
        }
        let bits: Vec<u8> = (0..len)
            .map(|index| {
                address
                    .offset_at(index)
                    .map_or(0, |at| self.unwritten.bits(address.root(), at))
            })
            .collect();
        bits.iter().any(|bits| *bits != 0).then_some(bits)
    }

    /// Records the never-written bits a value carried into the `bits.len()`
    /// bytes just stored at `address`, byte by byte from the lowest address.
    pub fn carry_unwritten(&mut self, address: Address, bits: &[u8]) {
        if bits.iter().all(|bits| *bits == 0) {
            return;
        }
        self.unwritten.carry(address.root(), address.offset(), bits);
    }

    /// Releases only storage owned by a detached activation or below its ABI entry.
    pub fn release_activation(&mut self, root: Root, entry: i64, activation: u32) {
        let end = if root == Root::StackFrame(activation) {
            i64::MAX
        } else {
            let Some(end) = entry.checked_sub(1) else {
                return;
            };
            end
        };
        self.erase_interval(root, i64::MIN, end);
        self.release_realigned(root, end.saturating_add(1));
    }

    /// Reads one known byte without allocating a scalar-load buffer.
    pub fn known_byte(&self, address: Address) -> Option<u8> {
        self.byte_at(&mut self.cells.cursor(), address, 0, None)
    }

    /// Proves a read span is backed without allocating or retaining its bytes.
    ///
    /// Live heap extents and complete mapped image spans need no byte walk.
    /// Other storage requires a cell or immutable image byte at each coordinate.
    pub fn readable_span(
        &self,
        address: Address,
        len: usize,
        image: Option<&dyn ImageData>,
    ) -> bool {
        if !self.accessible(address.root(), address.offset(), len) {
            return false;
        }
        if len == 0 || matches!(address.root(), Root::Heap(_)) {
            return true;
        }
        if let Some(at) = address.image_address()
            && let Some(image) = image
            && image
                .region(at)
                .is_some_and(|region| region.covers(at, len as u64))
            && image.serves(at, len)
        {
            return true;
        }
        let mut cursor = self.cells.cursor();
        (0..len).all(|index| {
            address
                .offset_at(index)
                .is_some_and(|at| self.cell_in(&mut cursor, address.root(), at).is_some())
                || self.byte_at(&mut cursor, address, index, image).is_some()
        })
    }

    /// Borrows a complete immutable image cell's address fact without overriding stored cells.
    ///
    /// Read-only backing is the oracle's lifetime promise. Legal writes cannot
    /// invalidate it; explicit execution cells still take precedence. Mutable,
    /// partial, wrapping, unserved and target-unrepresentable cells supply no fact.
    pub fn unchanged_image_address(
        &self,
        address: Address,
        len: usize,
        image: &dyn ImageData,
    ) -> Option<Address> {
        if self.refusal.is_some()
            || address.root() != Root::Symbol
            || len != address.pointer_size().bytes()
            || address.linear_prefix_len(len) != len
        {
            return None;
        }
        for index in 0..len {
            if self
                .cells
                .get(&(address.root(), address.offset_at(index)?))
                .is_some()
            {
                return None;
            }
        }
        let at = address.image_address()?;
        let extent = u64::try_from(len).ok()?;
        let region = image.region(at)?;
        if region.mutability != Mutability::ReadOnly
            || !region.covers(at, extent)
            || (self.sources.protection_changed(address, extent)
                && !self.image_origins.unchanged(address, len))
        {
            return None;
        }
        if image.bytes(at, len)?.len() != len {
            return None;
        }
        let named = image.address_at(at, extent)?;
        if address.pointer_size().mask_unsigned(named) != named {
            return None;
        }
        Some(Address::new(
            Root::Symbol,
            named.cast_signed(),
            address.pointer_size(),
        ))
    }

    /// Reads `len` bytes at `address`.
    ///
    /// # Arguments
    ///
    /// * `address` - Where the read starts.
    /// * `len` - How many bytes it reads.
    /// * `image` - Where a never-written image byte is read from.
    pub fn load(&self, address: Address, len: usize, image: Option<&dyn ImageData>) -> Loaded {
        if !self.accessible(address.root(), address.offset(), len) {
            return Loaded::Unknown;
        }
        self.note_read(address, len);
        self.contents(address, len, image)
    }

    /// What the `len` bytes at `address`, which the path may access, hold,
    /// read for no run: it notes nothing ([`Self::note_read`]).
    fn contents(&self, address: Address, len: usize, image: Option<&dyn ImageData>) -> Loaded {
        let mut cursor = self.cells.cursor();
        if len > 0
            && let Some(first) = self.cell_in(&mut cursor, address.root(), address.offset())
        {
            match first {
                Cell::Piece { .. } => {
                    if let Some(stored) = self.load_address(address, len) {
                        return Loaded::Address(stored);
                    }
                }
                Cell::Within { .. } | Cell::Numeral { .. } => {
                    if let Some((root, pointer)) = self.load_within(address, len) {
                        return Loaded::Within { root, pointer };
                    }
                }
                Cell::Byte(_) | Cell::StackBits => {}
            }
        }
        let mut bytes = SmallVec::with_capacity(len);
        for index in 0..len {
            match self.byte_at(&mut cursor, address, index, image) {
                Some(byte) => bytes.push(byte),
                None => {
                    let stack_bits = (0..len).any(|index| {
                        address
                            .offset_at(index)
                            .and_then(|offset| self.cell_in(&mut cursor, address.root(), offset))
                            .is_some_and(Cell::may_reference_stack)
                    });
                    return if stack_bits {
                        Loaded::StackDerived
                    } else {
                        Loaded::Unknown
                    };
                }
            }
        }
        Loaded::Bytes(bytes)
    }

    /// Copies bytes and symbolic pointer pieces with forward or snapshot semantics.
    ///
    /// Pointer pieces retain their original indices, so a complete transferred
    /// pointer can be loaded as an address without inventing numeric bytes.
    /// Returns whether every actual source read has readable backing, independently
    /// of whether its contents are known. A refused transfer returns `false`.
    pub fn copy(
        &mut self,
        to: Address,
        from: Address,
        len: i64,
        image: Option<&dyn ImageData>,
        buffered: bool,
    ) -> bool {
        self.copy_ordered(
            to,
            from,
            len,
            image,
            if buffered {
                CopyOrder::Snapshot
            } else {
                CopyOrder::Stream {
                    element_bytes: 1,
                    reverse: false,
                }
            },
        )
    }

    /// Copies complete elements in stream order, preserving symbolic pointer pieces.
    ///
    /// Returns whether every source read has readable backing at the instant it
    /// executes. Earlier stream writes can provide later source cells; a snapshot
    /// reads its entire source before any write. A refused transfer returns `false`.
    fn copy_ordered(
        &mut self,
        to: Address,
        from: Address,
        len: i64,
        image: Option<&dyn ImageData>,
        order: CopyOrder,
    ) -> bool {
        self.copy_with_guard(to, from, len, image, order, None)
    }

    /// Preflights a complete transfer and its path-local host constraint before changing memory.
    pub fn copy_with_guard(
        &mut self,
        to: Address,
        from: Address,
        len: i64,
        image: Option<&dyn ImageData>,
        order: CopyOrder,
        guard: Option<&dyn MemoryWriteGuard>,
    ) -> bool {
        let ptr_size = to.pointer_size();
        if ptr_size != from.pointer_size() {
            self.refuse(MemoryRefusal::AddressRange);
            return false;
        }
        let Ok(bytes) = usize::try_from(len) else {
            self.clobber();
            return false;
        };
        let (to, from) = match (order.span(to, bytes), order.span(from, bytes)) {
            (Ok(to), Ok(from)) => (to, from),
            (Err(reason), _) | (_, Err(reason)) => {
                self.refuse(reason);
                return false;
            }
        };
        if let Some(reason) = self.write_refusal(to, bytes, image) {
            self.deny_write(reason, to, bytes);
            return false;
        }
        if let Some(reason) = self.admit(from, bytes, Transfer::Read) {
            self.refuse(reason);
            return false;
        }
        if bytes != 0
            && let Some(guard) = guard
            && let Err(reason) = check_write(guard, &mut self.sources, image, to, bytes)
        {
            self.refuse(reason);
            return false;
        }
        let mut readable = true;
        let mut read = |memory: &Self, delta| {
            let Some(offset) = usize::try_from(delta)
                .ok()
                .and_then(|index| from.offset_at(index))
            else {
                readable = false;
                return (None, 0, None);
            };
            let address = Address::new(from.root(), offset, ptr_size);
            let (cell, backed) = memory.transfer_cell(address, image);
            readable &= backed;
            // What the byte holds of the launch moves with it.
            let launched = memory.launch.is_some().then(|| {
                let writing = memory.writing;
                if writing.content == Dependence::Varies {
                    Some(LaunchByte::Varies)
                } else {
                    LaunchByte::moved(
                        memory.derived.byte(from.root(), offset),
                        writing.reads_at,
                        writing.writes_at,
                    )
                }
            });
            (cell, memory.unwritten.bits(from.root(), offset), launched)
        };
        // Which aliases a byte's store invalidates depends on the byte only
        // through whether it is private stack, so forgetting them for the
        // whole destination at the first write is the union of the per-byte
        // forgets, at one walk over the roots instead of one per byte. Only an
        // escape the copy itself causes widens that set, and forgets again.
        let mut forgotten_escaped = None;
        // Each byte copied carries the bits of its source no write reached.
        let mut write = |memory: &mut Self,
                         delta,
                         (cell, unwritten, launched): (
            Option<Cell>,
            u8,
            Option<Option<LaunchByte>>,
        )| {
            let Some(offset) = usize::try_from(delta)
                .ok()
                .and_then(|index| to.offset_at(index))
            else {
                memory.clobber();
                return;
            };
            let address = Address::new(to.root(), offset, ptr_size);
            if cell.is_some_and(Cell::may_reference_stack)
                && !memory.is_private(address.root(), address.offset())
            {
                memory.escape_stack();
            }
            if let Some(heap) = cell.and_then(Cell::heap_root)
                && !memory.is_private(address.root(), address.offset())
            {
                memory.escape_heap(heap);
            }
            if forgotten_escaped != Some(memory.stack_escaped) {
                memory.forget_aliases(to, bytes);
                forgotten_escaped = Some(memory.stack_escaped);
            }
            let key = (address.root(), address.offset());
            match cell {
                Some(cell) => {
                    memory.cells.insert(key, cell);
                    // The byte replaces whatever pointer the destination
                    // held there, as a store does: that pointer no longer
                    // names the object it was formed into.
                    memory
                        .stored
                        .write(address.root(), offset, offset.saturating_add(1));
                }
                None => {
                    memory.cells.remove(&key);
                    memory.forget_backing(address.root(), address.offset(), 1);
                }
            }
            // Written now, with whatever bits of the source were never.
            memory
                .unwritten
                .write(to.root(), offset, offset.saturating_add(1));
            if unwritten != 0 {
                memory.unwritten.carry(to.root(), offset, &[unwritten]);
            }
            if let Some(launched) = launched {
                memory.derived.set_byte(to.root(), offset, launched);
            }
        };
        if matches!(order, CopyOrder::Snapshot) {
            let mut cells = Vec::with_capacity(bytes);
            for delta in 0..len {
                cells.push(read(self, delta));
            }
            for (delta, cell) in (0..len).zip(cells) {
                write(self, delta, cell);
            }
        } else if let CopyOrder::Stream {
            element_bytes,
            reverse,
        } = order
        {
            // Byte streams need no temporary allocation, including backward streams.
            if element_bytes == 1 {
                for step in 0..len {
                    let delta = if reverse {
                        len.saturating_sub(step).saturating_sub(1)
                    } else {
                        step
                    };
                    let cell = read(self, delta);
                    write(self, delta, cell);
                }
                return readable;
            }
            let mut cells = Vec::with_capacity(element_bytes.min(bytes));
            let Some(count) = bytes.checked_div(element_bytes) else {
                self.refuse(MemoryRefusal::BlockLayout);
                return false;
            };
            for step in 0..count {
                let element = if reverse {
                    count.saturating_sub(step).saturating_sub(1)
                } else {
                    step
                };
                let base = element.saturating_mul(element_bytes);
                cells.clear();
                for offset in 0..element_bytes {
                    cells.push(read(self, base.saturating_add(offset) as i64));
                }
                for (offset, cell) in cells.iter().copied().enumerate() {
                    write(self, base.saturating_add(offset) as i64, cell);
                }
            }
        }
        readable
    }

    /// Reads one transfer cell and proves backing without requiring a known byte.
    fn transfer_cell(
        &self,
        address: Address,
        image: Option<&dyn ImageData>,
    ) -> (Option<Cell>, bool) {
        self.note_read(address, 1);
        if let Some(cell) = self.cell(address.root(), address.offset()) {
            return (Some(cell), true);
        }
        if matches!(address.root(), Root::Heap(_)) {
            return (None, self.accessible(address.root(), address.offset(), 1));
        }
        let (Some(at), Some(image)) = (address.image_address(), image) else {
            return (None, false);
        };
        let Some(region) = image.region(at).filter(|region| region.covers(at, 1)) else {
            return (None, false);
        };
        let Some(&[byte]) = image.bytes(at, 1).as_deref() else {
            return (None, false);
        };
        let cell = (region.mutability == Mutability::ReadOnly && self.image_byte_holds(address))
            .then_some(Cell::Byte(byte));
        (cell, true)
    }

    /// The address stored whole at exactly the `len` bytes at `address`.
    fn load_address(&self, address: Address, len: usize) -> Option<Address> {
        let width = u8::try_from(len).ok()?;
        let mut found = None;
        for index in 0..width {
            let at = address.offset_at(usize::from(index))?;
            match self.cells.get(&(address.root(), at))? {
                Cell::Piece {
                    address: stored,
                    index: piece,
                    width: stored_width,
                } if piece == index && stored_width == width => {
                    if found.is_some_and(|first| first != stored) {
                        return None;
                    }
                    found = Some(stored);
                }
                Cell::Piece { .. }
                | Cell::Byte(_)
                | Cell::StackBits
                | Cell::Numeral { .. }
                | Cell::Within { .. } => return None,
            }
        }
        found
    }

    /// The address under a root at an offset nobody knows stored whole at
    /// exactly the `len` bytes at `address`: every byte one of it, but those
    /// both paths stored the same number's byte at, which a join leaves the
    /// number's ([`Cell::Within`]).
    fn load_within(&self, address: Address, len: usize) -> Option<(Root, PointerSize)> {
        let width = u8::try_from(len).ok()?;
        let mut found = None;
        for index in 0..width {
            let at = address.offset_at(usize::from(index))?;
            match self.cells.get(&(address.root(), at))? {
                Cell::Within {
                    root,
                    pointer,
                    index: piece,
                    width: stored,
                } if piece == index && stored == width => {
                    if found.is_some_and(|first| first != (root, pointer)) {
                        return None;
                    }
                    found = Some((root, pointer));
                }
                Cell::Numeral {
                    index: piece,
                    width: stored,
                    ..
                } if piece == index && stored == width => {}
                _ => return None,
            }
        }
        found
    }

    /// The known byte `index` bytes past `address`: held, or read-only in the
    /// image and never written.
    ///
    /// `cursor` reads this memory's cells ([`Cells::cursor`]): a run of
    /// reads through one finds each page once.
    fn byte_at(
        &self,
        cursor: &mut CellCursor<'_>,
        address: Address,
        index: usize,
        image: Option<&dyn ImageData>,
    ) -> Option<u8> {
        let at = address.offset_at(index)?;
        match self.cell_in(cursor, address.root(), at) {
            Some(cell @ (Cell::Byte(_) | Cell::Numeral { .. })) => cell.byte(),
            Some(Cell::Piece { .. } | Cell::StackBits | Cell::Within { .. }) => None,
            None if address.root() == Root::Symbol => {
                let byte = Address::new(Root::Symbol, at, address.pointer_size());
                // A mapping placed over the image holds its own bytes, zero
                // until a write reaches them.
                if let Some(fill) = self.remapped.fill(at) {
                    return fill.filter(|_| self.image_origins.unchanged(byte, 1));
                }
                let image = image?;
                let location = at.cast_unsigned();
                match image.region(location) {
                    Some(region) => {
                        if region.mutability != Mutability::ReadOnly || !self.image_byte_holds(byte)
                        {
                            return None;
                        }
                        image.bytes(location, 1)?.first().copied()
                    }
                    // Code holds what the file does until a write may have
                    // reached it, read as data as it is fetched
                    // ([`ImageData::instruction_bytes`]): a packer's input
                    // beside its stub, a table or a literal among
                    // instructions. Code may be writable as well, so a
                    // write anywhere it may lie, protection changed or not,
                    // leaves it unknown.
                    None if self.image_origins.unchanged(byte, 1) => {
                        image.instruction_bytes(location, 1)?.first().copied()
                    }
                    None => None,
                }
            }
            None => None,
        }
    }

    /// The known bytes from `index` bytes past `address` on, up to `limit`
    /// of them, where they are the image's code memory holds nothing of:
    /// what [`Self::byte_at`] reads of each, read at once and asked about as
    /// it asks ([`ImageData::instruction_run`]). `None` where memory holds
    /// the first itself, or a write may have reached it.
    ///
    /// `cursor` reads this memory's cells ([`Cells::cursor`]).
    fn code_run<'i>(
        &self,
        cursor: &mut CellCursor<'_>,
        address: Address,
        (index, limit): (usize, usize),
        image: Option<&'i dyn ImageData>,
    ) -> Option<InstructionRun<'i>> {
        let (Some(image), Root::Symbol, Some(at)) =
            (image, address.root(), address.offset_at(index))
        else {
            return None;
        };
        if self.objects.contains_key(&Root::Symbol) {
            return None;
        }
        // Bytes no cell holds, no mapping replaced, and no write may have
        // reached.
        let from = Address::new(Root::Symbol, at, address.pointer_size());
        let vacant = cursor.vacant_run((Root::Symbol, at), from.linear_prefix_len(limit));
        let unreplaced = self.remapped.replaced_from(at).map_or(usize::MAX, |start| {
            usize::try_from(start.saturating_sub(at)).unwrap_or(0)
        });
        let unwritten = self
            .image_origins
            .written(at.cast_unsigned())?
            .next()
            .map_or(usize::MAX, |stretch| {
                let distance = stretch.start().saturating_sub(at.cast_unsigned());
                usize::try_from(distance).unwrap_or(usize::MAX)
            });
        let len = vacant.min(unreplaced).min(unwritten);
        (len > 0).then(|| image.instruction_run(at.cast_unsigned(), len))
    }

    /// The known read-only data bytes from `index` bytes past `address` on, up
    /// to `limit` of them, where memory holds no cell and no remapped fill,
    /// read in one call ([`ImageData::read_only_run`]).
    fn readonly_run<'i>(
        &self,
        cursor: &mut CellCursor<'_>,
        address: Address,
        (index, limit): (usize, usize),
        image: Option<&'i dyn ImageData>,
    ) -> Option<Cow<'i, [u8]>> {
        let (Some(image), Root::Symbol, Some(at)) =
            (image, address.root(), address.offset_at(index))
        else {
            return None;
        };
        if self.objects.contains_key(&Root::Symbol) {
            return None;
        }
        let from = Address::new(Root::Symbol, at, address.pointer_size());
        let vacant = cursor.vacant_run((Root::Symbol, at), from.linear_prefix_len(limit));
        let unreplaced = self.remapped.replaced_from(at).map_or(usize::MAX, |start| {
            usize::try_from(start.saturating_sub(at)).unwrap_or(0)
        });
        let span = vacant.min(unreplaced);
        if span == 0 {
            return None;
        }
        let span_u64 = u64::try_from(span).unwrap_or(u64::MAX);
        let usable = if self.sources.protection_changed(from, span_u64) {
            let unwritten = self
                .image_origins
                .written(at.cast_unsigned())?
                .next()
                .map_or(usize::MAX, |stretch| {
                    let distance = stretch.start().saturating_sub(at.cast_unsigned());
                    usize::try_from(distance).unwrap_or(usize::MAX)
                });
            span.min(unwritten)
        } else {
            span
        };
        if usable == 0 {
            return None;
        }
        let bytes = image.read_only_run(at.cast_unsigned(), usable);
        (!bytes.is_empty()).then_some(bytes)
    }

    /// Hands `each` the known bytes from `address` on, up to `limit` of
    /// them, in order, stopping at the first byte that is not known: each
    /// read as [`Self::byte_at`] reads it, runs of the image's code
    /// ([`Self::code_run`]) and read-only data ([`Self::readonly_run`]) at
    /// once.
    fn known_runs(
        &self,
        address: Address,
        limit: usize,
        image: Option<&dyn ImageData>,
        mut each: impl FnMut(&[u8]),
    ) {
        let mut cursor = self.cells.cursor();
        let mut index = 0;
        while index < limit {
            let remaining = limit.saturating_sub(index);
            let run = self.code_run(&mut cursor, address, (index, remaining), image);
            let read = run.as_ref().map_or(0, |run| run.bytes.len().min(remaining));
            if let Some(bytes) = run.as_ref().and_then(|run| run.bytes.get(..read))
                && read > 0
            {
                each(bytes);
            }
            index = index.saturating_add(read);
            if index >= limit {
                break;
            }
            let try_readonly = match run.as_ref().and_then(|run| run.region) {
                Some(region) => region.mutability == Mutability::ReadOnly,
                None => run.is_none(),
            };
            if try_readonly
                && let Some(ro_bytes) = self.readonly_run(
                    &mut cursor,
                    address,
                    (index, limit.saturating_sub(index)),
                    image,
                )
            {
                let take = ro_bytes.len().min(limit.saturating_sub(index));
                if let Some(slice) = ro_bytes.get(..take)
                    && take > 0
                {
                    each(slice);
                    index = index.saturating_add(take);
                    continue;
                }
            }
            let Some(byte) = self.byte_at(&mut cursor, address, index, image) else {
                return;
            };
            each(&[byte]);
            index = index.saturating_add(1);
        }
    }

    /// Collects the bytes of a string's units before its first terminator
    /// within `limit` units.
    ///
    /// Unknown bytes or a missing terminator leave no string, without
    /// exposing a partial buffer. Either way the scan says how many bytes it
    /// inspected.
    ///
    /// # Errors
    ///
    /// Returns a [`crate::analysis::execution::MemoryRefusal`] when a visited
    /// byte has an unrepresentable coordinate or lacks a live object extent.
    pub fn read_string(
        &self,
        address: Address,
        unit: StringUnit,
        limit: usize,
        image: Option<&dyn ImageData>,
    ) -> Result<StringScan<Vec<u8>>, MemoryRefusal> {
        let mut bytes = Vec::new();
        let scan = self.scan_string(address, unit, limit, image, |piece| {
            bytes.extend_from_slice(piece);
            true
        })?;
        Ok(StringScan {
            string: scan.string.map(|_| bytes),
            inspected: scan.inspected,
            filled: scan.filled,
        })
    }

    /// Collects the bytes of a string's units up to `limit` units: those
    /// before its first terminator within them, or all `limit` units' bytes
    /// where none is one ([`StringScan::filled`]) - what a routine bounded by
    /// `limit` units reads (`strnlen`, `strncpy`).
    ///
    /// Unknown bytes leave no string, without exposing a partial buffer.
    ///
    /// # Errors
    ///
    /// Returns a [`crate::analysis::execution::MemoryRefusal`] when a visited
    /// byte has an unrepresentable coordinate or lacks a live object extent.
    pub fn read_units(
        &self,
        address: Address,
        unit: StringUnit,
        limit: usize,
        image: Option<&dyn ImageData>,
    ) -> Result<StringScan<Vec<u8>>, MemoryRefusal> {
        let mut bytes = Vec::new();
        let scan = self.scan_string(address, unit, limit, image, |piece| {
            bytes.extend_from_slice(piece);
            true
        })?;
        Ok(StringScan {
            string: (scan.string.is_some() || scan.filled).then_some(bytes),
            inspected: scan.inspected,
            filled: scan.filled,
        })
    }

    /// Counts the units before a bounded string's first terminator without
    /// retained storage.
    ///
    /// Uses the same byte, lifetime and coordinate checks as
    /// [`Self::read_string`]. Unknown bytes or an absent terminator within
    /// `limit` units leave no length.
    ///
    /// # Errors
    ///
    /// Returns a [`crate::analysis::execution::MemoryRefusal`] for a visited
    /// byte outside a live object or a representable address span.
    pub fn string_length(
        &self,
        address: Address,
        unit: StringUnit,
        limit: usize,
        image: Option<&dyn ImageData>,
    ) -> Result<StringScan<usize>, MemoryRefusal> {
        self.scan_string(address, unit, limit, image, |_| true)
    }

    /// Visits known units that are not a terminator and returns the first
    /// terminator's index, in units, with the bytes inspected.
    ///
    /// A visitor returning `false` stops the scan immediately, as does unknown
    /// data. The terminator is inspected but never passed to the visitor.
    ///
    /// # Errors
    ///
    /// Returns a [`crate::analysis::execution::MemoryRefusal`] before reading
    /// a byte whose address, lifetime or extent cannot be established.
    fn scan_string(
        &self,
        address: Address,
        unit: StringUnit,
        limit: usize,
        image: Option<&dyn ImageData>,
        mut accept: impl FnMut(&[u8]) -> bool,
    ) -> Result<StringScan<usize>, MemoryRefusal> {
        let width = unit.bytes();
        let mut piece = Vec::with_capacity(width);
        let mut inspected = 0usize;
        let mut cursor = self.cells.cursor();
        for index in 0..limit {
            piece.clear();
            for byte in 0..width {
                let at = index
                    .checked_mul(width)
                    .and_then(|start| start.checked_add(byte))
                    .ok_or(MemoryRefusal::AddressRange)?;
                let offset = address.offset_at(at).ok_or(MemoryRefusal::AddressRange)?;
                // The coordinate is already normalized; a single-byte
                // admission check cannot advance it into another target
                // coordinate.
                if let Some(reason) = self.admit(
                    Address::new(address.root(), offset, PointerSize::Bit64),
                    1,
                    Transfer::Read,
                ) {
                    return Err(reason);
                }
                inspected = at.saturating_add(1);
                self.note_read(Address::new(address.root(), offset, PointerSize::Bit64), 1);
                match self.byte_at(&mut cursor, address, at, image) {
                    Some(value) => piece.push(value),
                    None => {
                        return Ok(StringScan {
                            string: None,
                            inspected,
                            filled: false,
                        });
                    }
                }
            }
            if piece.iter().all(|byte| *byte == 0) {
                return Ok(StringScan {
                    string: Some(index),
                    inspected,
                    filled: false,
                });
            }
            if !accept(&piece) {
                return Ok(StringScan {
                    string: None,
                    inspected,
                    filled: false,
                });
            }
        }
        Ok(StringScan {
            string: None,
            inspected,
            filled: true,
        })
    }

    /// The known bytes from `address` on, up to `limit` of them, stopping at
    /// the first byte that is not known.
    pub fn known_run(
        &self,
        address: Address,
        limit: usize,
        image: Option<&dyn ImageData>,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.known_runs(address, limit, image, |run| bytes.extend_from_slice(run));
        bytes
    }

    /// Which of the `len` bytes at `address` the run wrote: those memory
    /// holds of its own, rather than the read-only image's unchanged
    /// contents.
    #[must_use]
    pub fn written(&self, address: Address, len: usize) -> WrittenRanges {
        let mut cursor = self.cells.cursor();
        WrittenRanges::of_offsets(
            (0..len).filter(|index| self.byte_at(&mut cursor, address, *index, None).is_some()),
        )
    }

    /// Collects a known prefix without materializing a payload byte beyond the retained allowance.
    ///
    /// `None` means an additional known byte would exceed the allowance. Unknown
    /// memory or the requested end completes a shorter prefix successfully.
    pub fn known_run_within(
        &self,
        address: Address,
        limit: usize,
        maximum: usize,
        image: Option<&dyn ImageData>,
    ) -> Option<Vec<u8>> {
        // A byte known past the allowance is read, as one past it, and no
        // further.
        let mut bytes = Vec::new();
        self.known_runs(
            address,
            limit.min(maximum.saturating_add(1)),
            image,
            |run| bytes.extend_from_slice(run),
        );
        if bytes.len() > maximum {
            return None;
        }
        Some(bytes)
    }

    /// Shrinks an existing prefix to bytes still known at the same address.
    pub fn intersect_known_run(
        &self,
        address: Address,
        bytes: &mut Vec<u8>,
        image: Option<&dyn ImageData>,
    ) {
        let mut cursor = self.cells.cursor();
        let common = bytes
            .iter()
            .enumerate()
            .take_while(|(index, byte)| {
                self.byte_at(&mut cursor, address, *index, image) == Some(**byte)
            })
            .count();
        bytes.truncate(common);
    }

    /// Returns linear runs under `root`, in unsigned-coordinate or signed-displacement order.
    ///
    /// Runs cross a host signed-integer boundary when unsigned addresses remain
    /// consecutive, and stop before address-space wrap.
    #[cfg(test)]
    fn held_runs(&self, root: Root) -> Vec<(i64, Vec<u8>)> {
        let mut runs: Vec<(i64, Vec<u8>)> = Vec::new();
        let mut next: Option<i64> = None;
        let negative = self.cells.range((root, i64::MIN)..=(root, -1));
        let nonnegative = self.cells.range((root, 0)..=(root, i64::MAX));
        let (first, second) = if root.unsigned_offsets() {
            (nonnegative, negative)
        } else {
            (negative, nonnegative)
        };
        for ((_, at), cell) in first.chain(second) {
            let Some(byte) = cell.byte() else {
                next = None;
                continue;
            };
            match runs.last_mut() {
                Some((_, run)) if next == Some(at) => run.push(byte),
                _ => runs.push((at, vec![byte])),
            }
            next = if root.unsigned_offsets() {
                at.cast_unsigned().checked_add(1).map(u64::cast_signed)
            } else {
                at.checked_add(1)
            };
        }
        runs
    }

    /// The image bytes activation `since` and the activations it ran wrote,
    /// for an observation, without retaining private storage.
    pub fn image_contents(&self, since: u32) -> ImageContents {
        let writers = self.writers.owned_since(since);
        let mut cells = self.cells.for_root(Root::Symbol);
        let foreign: Vec<_> = cells
            .iter()
            .filter(|((_, at), _)| writers.writer(*at).is_none())
            .map(|(key, _)| key)
            .collect();
        for key in foreign {
            cells.remove(&key);
        }
        // A byte depending on the launch is this launch's, no byte of the
        // program's.
        let mut launched = Runs::default();
        for (range, _) in self.derived.held(Root::Symbol) {
            launched.insert(range);
        }
        ImageContents {
            cells,
            writers,
            launched,
        }
    }

    /// Begins an operation, whose writes depend on the launch as `writing`
    /// states ([`Writing`]), and which has read nothing yet.
    pub fn begin_operation(&mut self, writing: Writing) {
        self.writing = writing;
        if let Some(launch) = &self.launch {
            launch.begin_operation();
        }
    }

    /// Keeps what the running opaque operation has read: where it read
    /// anything of the launch, what it writes from here on varies whatever
    /// runs between, as the run's note of the read is shared by every path
    /// and the next operation clears it.
    pub fn settle_operation(&mut self) {
        if self.operation_read() != Dependence::Fixed {
            self.writing.content = Dependence::Varies;
        }
        if let Some(launch) = &self.launch {
            launch.begin_operation();
        }
    }

    /// Whether the run begins in a process launch ([`Self::set_launch`]).
    #[must_use]
    pub const fn has_launch(&self) -> bool {
        self.launch.is_some()
    }

    /// How what the running operation has read depends on the launch, its
    /// reads joined: fixed where it has read nothing.
    #[must_use]
    pub fn operation_read(&self) -> Dependence {
        self.launch
            .as_ref()
            .and_then(Launched::operation_read)
            .unwrap_or_default()
    }

    /// Begins reading code to enter: what the run reads from here on, until
    /// the next operation begins, is that code
    /// ([`Self::operation_read`]).
    pub fn begin_fetch(&self) {
        if let Some(launch) = &self.launch {
            launch.begin_operation();
        }
    }

    /// How what the running opaque operation returns depends on the launch:
    /// varying where its inputs vary or it has read anything of the launch,
    /// fixed otherwise ([`Writing::opaque`]).
    #[must_use]
    pub fn opaque_result(&self) -> Dependence {
        if self.writing.content == Dependence::Fixed && self.operation_read() == Dependence::Fixed {
            Dependence::Fixed
        } else {
            Dependence::Varies
        }
    }

    /// How the value the `len` bytes at `address` hold, read through an
    /// address moving as `at`, depends on the launch ([`LaunchBytes::read`]).
    #[must_use]
    pub fn launch_read(&self, address: Address, len: usize, at: Dependence) -> Dependence {
        if self.launch.is_none() {
            return Dependence::Fixed;
        }
        self.derived.read(address, len, at)
    }

    /// States that the `len` bytes at `address` sit at a position moving as
    /// `at` and hold a content depending on the launch as `content` does:
    /// a launch's own cells as the run begins.
    pub fn place_launch(
        &mut self,
        address: Address,
        len: usize,
        at: Dependence,
        content: Dependence,
    ) {
        self.derived.write(address, len, at, content);
    }

    /// Marks every byte this memory may hold as varying with the launch:
    /// another launch's way may have written anywhere.
    pub fn vary_everything(&mut self) {
        if self.launch.is_none() {
            return;
        }
        let mut roots: BTreeSet<Root> = self.cells.page_keys().map(|key| key.0).collect();
        roots.extend(self.objects.keys().copied());
        roots.extend([Root::Stack, Root::Symbol]);
        self.derived.vary_roots(roots);
    }

    /// What each byte holds of the launch, to change.
    pub const fn launch_bytes_mut(&mut self) -> &mut LaunchBytes {
        &mut self.derived
    }

    pub fn set_writer(&mut self, activation: u32, site: WriteSite) {
        self.current = CurrentWriter(Some(Writer {
            activation,
            site: Some(site),
        }));
    }

    /// The byte at `(root, offset)` of an address one memory stored whole
    /// where the other stored the number naming it ([`Numbers::number`]),
    /// as wide and in `numbers`' byte order: one address held as the
    /// address on one path and as its number on the other is that address.
    /// Every byte of the value must be so, not this one alone: a number
    /// naming another address may share a byte with it.
    fn named_alike(
        &self,
        other: &Self,
        (root, offset): (Root, i64),
        numbers: Numbers<'_>,
    ) -> Option<Cell> {
        let order = numbers.byte_order()?;
        let (stored, numeral) = match (self.cell(root, offset)?, other.cell(root, offset)?) {
            (Cell::Piece { .. }, Cell::Numeral { .. }) => (self, other),
            (Cell::Numeral { .. }, Cell::Piece { .. }) => (other, self),
            _ => return None,
        };
        let piece = stored.cell(root, offset)?;
        let Cell::Piece {
            address,
            index,
            width,
        } = piece
        else {
            return None;
        };
        let number = numbers.number(address)?;
        let start = offset.checked_sub(i64::from(index))?;
        let whole = (0..width).all(|at| {
            let Some(offset) = start.checked_add(i64::from(at)) else {
                return false;
            };
            stored.cell(root, offset)
                == Some(Cell::Piece {
                    address,
                    index: at,
                    width,
                })
                && numeral
                    .cell(root, offset)
                    .is_some_and(|cell| cell.is_numeral_of(number, at, width, order))
        });
        whole.then_some(piece)
    }

    /// Returns what both of two memories hold: the bytes they agree on; an
    /// address stored whole on one path where the other stored the number
    /// naming it; and where they hold different addresses under one root,
    /// or different numbers as wide as a pointer, stored whole, an address
    /// under that root at an offset nobody knows ([`Cell::Within`]).
    ///
    /// # Arguments
    ///
    /// * `other` - The memory on the other path.
    /// * `numbers` - How the program's numbers name addresses and lie in its
    ///   memory, where the run knows ([`Numbers`]): the root every number
    ///   used as an address names, the number naming an address, and the
    ///   byte order a number one memory holds where the other kept a span
    ///   of a stored value reads by ([`Self::held_span`]).
    /// * `spans` - What two different spans of one stored value make where
    ///   the paths meet: their hull, or a widening of it ([`Span`]).
    #[must_use]
    pub fn join(
        &self,
        other: &Self,
        numbers: Option<Numbers<'_>>,
        spans: impl Fn(&Span, &Span) -> Option<Span>,
    ) -> Self {
        let numeric = numbers.and_then(Numbers::root);
        let byte_order = numbers.and_then(Numbers::byte_order);
        if self == other {
            // Equal memories may still differ in who wrote their bytes, and in
            // which of them hold values stored whole.
            let mut joined = self.clone();
            joined.storage_writers = self.storage_writers.join(&other.storage_writers);
            joined.cells.keep_layout_alike(&other.cells);
            return joined;
        }
        let mut objects = BTreeMap::new();
        for (root, object) in &self.objects {
            if let Some(other) = other.objects.get(root) {
                objects.insert(*root, object.join(other));
            }
        }
        let mut joined = Self {
            cells: self.cells.clone(),
            sources: self.sources.union(&other.sources),
            image_origins: self.image_origins.union(&other.image_origins),
            remapped: self.remapped.join(&other.remapped),
            writers: self.writers.join(&other.writers),
            storage_writers: self.storage_writers.join(&other.storage_writers),
            current: self.current,
            objects,
            bases: self.bases.join(&other.bases),
            disjoint_numeric: if self.disjoint_numeric == other.disjoint_numeric {
                self.disjoint_numeric.clone()
            } else {
                None
            },
            refusal: self.refusal.or(other.refusal),
            fault: self.fault.or(other.fault),
            stack_escaped: self.stack_escaped || other.stack_escaped,
            // An activation returned on both paths returned as surely as on
            // the less sure; on one, on some.
            returned: self
                .returned
                .keys()
                .chain(other.returned.keys())
                .map(|activation| {
                    let (left, right) = (
                        self.returned.get(activation),
                        other.returned.get(activation),
                    );
                    let frame = match (left, right) {
                        (Some(left), Some(right)) => Returned {
                            entry: left.entry.filter(|entry| right.entry == Some(*entry)),
                            ending: if left.ending == Ending::Every && right.ending == Ending::Every
                            {
                                Ending::Every
                            } else {
                                Ending::Some
                            },
                        },
                        (Some(one), None) | (None, Some(one)) => Returned {
                            ending: Ending::Some,
                            ..*one
                        },
                        (None, None) => Returned {
                            entry: None,
                            ending: Ending::Some,
                        },
                    };
                    (*activation, frame)
                })
                .collect(),
            // Paths that join stand in the same activations: a floor that
            // differs is the higher, below which neither describes.
            extents: match (&self.extents, &other.extents) {
                (Some(left), Some(right)) => Some(Extents {
                    table: Arc::clone(&left.table),
                    floor: left.floor.max(right.floor),
                }),
                (left, right) => left.clone().or_else(|| right.clone()),
            },
            findings: self.findings.clone().or_else(|| other.findings.clone()),
            unwritten: self.unwritten.join(&other.unwritten),
            stored: Stored::default(),
            through: Through::default(),
            decisions: self.decisions.joined(),
            launch: self.launch.clone().or_else(|| other.launch.clone()),
            derived: self.derived.join(&other.derived),
            writing: Writing::default(),
        };
        // The heap objects whose address a joined byte stops naming.
        let mut lost = Vec::new();
        // The values stored whole that either path holds as one store wrote
        // them, in bytes the two hold differently ([`Cells::recorded`]):
        // read as wide as it was stored, each side's bytes there are a value
        // of the joined one.
        let mut met = Vec::new();
        // Joins every explicit cell on one page from `self` and `other` into
        // `joined`, looking up each memory's page once and mutating at most
        // one cloned leaf per page.
        let mut join_page = |joined: &mut Self, page: (Root, i64)| {
            let root = page.0;
            let (p_first, p_last) = Cells::page_bounds(page);
            let is_heap = matches!(root, Root::Heap(_));
            let self_limit = self.accessible_limit(root);
            let other_limit = other.accessible_limit(root);
            let joined_limit = joined.accessible_limit(root);
            let all_accessible = !is_heap
                || joined_limit.is_some_and(|limit| {
                    p_first >= 0 && p_last >= 0 && p_last.cast_unsigned() < limit
                });
            let self_backing = self.has_backing(root);
            let other_backing = other.has_backing(root);
            let joined_backing = joined.has_backing(root);
            let joined_unwritten_page = joined.unwritten.overlaps_inclusive(root, p_first, p_last);
            let check_heap_refs =
                self.cells.page_has_heap_refs(page) || other.cells.page_has_heap_refs(page);
            let can_access = |limit: Option<u64>, offset: i64| -> bool {
                !is_heap || limit.is_some_and(|bound| offset.cast_unsigned() < bound)
            };
            let Self {
                cells: joined_cells,
                objects: joined_objects,
                unwritten: joined_unwritten,
                ..
            } = joined;
            self.cells.join_page(
                &other.cells,
                joined_cells,
                page,
                all_accessible,
                |offset, left_explicit, right_explicit, left_whole, right_whole| {
                    let left = match left_explicit {
                        Some(cell) => can_access(self_limit, offset).then_some(cell),
                        None if self_backing => self.backing_cell(root, offset),
                        None => None,
                    };
                    let right = match right_explicit {
                        Some(cell) => can_access(other_limit, offset).then_some(cell),
                        None if other_backing => other.backing_cell(root, offset),
                        None => None,
                    };
                    if let (Some(l), Some(r)) = (left, right)
                        && !l.agrees(r)
                        && (left_whole || right_whole)
                    {
                        let key = (root, offset);
                        if left_whole && let Some((first, width)) = self.cells.recorded(key) {
                            met.push(((root, first), width));
                        }
                        if right_whole && let Some((first, width)) = other.cells.recorded(key) {
                            met.push(((root, first), width));
                        }
                    }
                    let accessible = all_accessible || can_access(joined_limit, offset);
                    let cell = if !accessible {
                        None
                    } else {
                        match (left, right) {
                            (Some(l), Some(r)) if l == r => Some(l),
                            // The same byte, of a number stored whole on one
                            // path and on its own on the other.
                            (Some(l), Some(r)) if l.agrees(r) => l.byte().map(Cell::Byte),
                            (l, r) => {
                                // A piece both paths name alike, else the
                                // offsets under one root both may lie at.
                                let alike = match (l, r) {
                                    (Some(l), Some(r)) => numbers
                                        .and_then(|numbers| {
                                            self.named_alike(other, (root, offset), numbers)
                                        })
                                        .or_else(|| l.join_within(r, numeric)),
                                    _ => None,
                                };
                                alike.or_else(|| {
                                    (l.is_some_and(Cell::may_reference_stack)
                                        || r.is_some_and(Cell::may_reference_stack))
                                    .then_some(Cell::StackBits)
                                })
                            }
                        }
                    };
                    if check_heap_refs {
                        let kept = cell.and_then(Cell::heap_root);
                        if let Some(l_root) = left.and_then(Cell::heap_root)
                            && kept != Some(l_root)
                        {
                            lost.push(l_root);
                        }
                        if let Some(r_root) = right.and_then(Cell::heap_root)
                            && kept != Some(r_root)
                        {
                            lost.push(r_root);
                        }
                    }
                    if cell.is_none() && (joined_backing || joined_unwritten_page) {
                        if joined_unwritten_page {
                            joined_unwritten.write(root, offset, offset.saturating_add(1));
                        }
                        if joined_backing
                            && let Some(object) = joined_objects.get_mut(&root)
                            && let start = offset.cast_unsigned()
                            && let Some(end) = start.checked_add(1)
                        {
                            object.forget(start..end);
                        }
                    }
                    cell
                },
            );
        };
        // A shared leaf proves agreement of its explicit cells. Its extreme
        // coordinates additionally prove that every cell survives a heap meet.
        // A leaf present on only one side with no backing, unwritten overlap,
        // or stack/heap references is dropped or skipped whole in O(1).
        for page in self.cells.page_keys() {
            if self.cells.shares_page(&other.cells, page)
                && self.cells.page_limits(page).is_some_and(|(first, last)| {
                    joined.accessible(page.0, first, 1) && joined.accessible(page.0, last, 1)
                })
            {
                continue;
            }
            if !other.cells.contains_page(page)
                && !other.has_backing(page.0)
                && !self.cells.page_has_refs(page)
            {
                let (first, last) = Cells::page_bounds(page);
                if !joined.unwritten.overlaps_inclusive(page.0, first, last) {
                    joined.cells.remove_page(page);
                    continue;
                }
            }
            join_page(&mut joined, page);
        }
        let other_pages: Vec<(Root, i64)> = self
            .cells
            .other_only_pages_for_join(
                &other.cells,
                |root| self.has_backing(root) || joined.unwritten.has_root(root),
                |page| {
                    let (first, last) = Cells::page_bounds(page);
                    self.has_backing(page.0)
                        || joined.unwritten.overlaps_inclusive(page.0, first, last)
                },
            )
            .collect();
        for page in other_pages {
            join_page(&mut joined, page);
        }
        met.sort_unstable();
        met.dedup();
        joined.stored = self.stored.join(
            &other.stored,
            spans,
            (
                |at, width| self.held_span(at, width, byte_order),
                |at, width| other.held_span(at, width, byte_order),
            ),
            &met,
        );
        for root in lost {
            joined.escape_heap(root);
        }
        joined
    }

    /// Returns whether every byte belongs exclusively to this execution.
    ///
    /// The complete span must remain linear and private; checking only the
    /// first byte would admit an access reaching caller-owned storage.
    pub fn private_span(&self, address: Address, bytes: usize) -> bool {
        let Some(last) = bytes
            .checked_sub(1)
            .and_then(|last| i64::try_from(last).ok())
        else {
            return false;
        };
        self.holds_privately(address)
            && address
                .moved(last, address.pointer_size())
                .is_some_and(|end| {
                    end.follows(address, bytes.saturating_sub(1)) && self.holds_privately(end)
                })
    }

    /// Retains cells shared by an unchanged span and one possible replacement.
    ///
    /// The candidate contains only the bounded write. No unrelated memory is
    /// copied or compared; each affected cell is compared exactly once.
    pub fn intersect_span(&mut self, candidate: &Self, address: Address, bytes: usize) {
        if !self.admit_write(address, bytes) {
            return;
        }
        self.forget_aliases(address, bytes);
        for index in 0..bytes {
            let Some(at) = address.offset_at(index) else {
                return;
            };
            if self.cell(address.root(), at) != candidate.cell(address.root(), at) {
                self.cells.remove(&(address.root(), at));
            }
        }
        self.stack_escaped |= candidate.stack_escaped;
    }

    /// Whether the byte at `address` is private to the execution.
    pub fn holds_privately(&self, address: Address) -> bool {
        self.is_private(address.root(), address.offset())
    }
}

#[cfg(test)]
mod tests {
    use std::{borrow::Cow, cell::Cell as Counter, collections::BTreeSet, iter, sync::Mutex};

    use super::*;
    use crate::{
        Endianness,
        analysis::{
            AnalysisContext, ImageRegion, Machine,
            execution::{InstructionPermissions, findings::Witness},
        },
        ir::variable::SsaVarId,
        pointer::PointerSize,
        testing::{BytesImage, MACHINE},
    };

    /// A little-endian machine's context, which `image` may relate numbers
    /// and symbols for.
    fn little(image: Option<&BytesImage>) -> AnalysisContext<'_> {
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        match image {
            Some(image) => context.with_image(image),
            None => context,
        }
    }

    /// **Only a read the run makes reads the launch.** Two paths that each
    /// store their own byte beside the launch's are joined cell by cell over
    /// the launch's page, which compares the launch's cells and reads none of
    /// them for the program; a load of a launch byte does, and so do a string
    /// scan and a copy whose source is the launch, each on a memory of its
    /// own. Read as a read, the join withheld every fact of a process entry
    /// whose paths met.
    #[test]
    fn only_a_read_the_run_makes_reads_the_launch() {
        let at = |offset| Address::new(Root::Stack, offset, PointerSize::Bit64);
        let launch = Launched::new(Root::Stack, 0..8);
        let mut memory = Memory::default();
        memory.store_bytes(at(0), &1u64.to_le_bytes());
        memory.set_launch(launch.clone());
        let mut left = memory.clone();
        let mut right = memory.clone();
        left.store_bytes(at(8), &[3]);
        right.store_bytes(at(8), &[4]);
        let joined = left.join(&right, None, Span::join);
        assert_eq!(joined.known_byte(at(0)), Some(1));
        assert!(!launch.was_read(), "the join");
        let _ = memory.load(at(8), 1, None);
        assert!(!launch.was_read(), "a load beside the launch");
        let _ = memory.load(at(0), 8, None);
        assert!(launch.was_read(), "a load of the launch");
        for read in ["a string scan", "a copy"] {
            let launch = Launched::new(Root::Stack, 0..8);
            let mut memory = Memory::default();
            memory.store_bytes(at(0), b"prog\0\0\0\0");
            memory.set_launch(launch.clone());
            if read == "a copy" {
                memory.copy(at(-16), at(0), 4, None, true);
            } else {
                let _ = memory.string_length(at(0), StringUnit::Byte, 8, None);
            }
            assert!(launch.was_read(), "{read}");
        }
    }

    /// **An address of storage never placed at null is never null.** A
    /// stack byte the path wrote, a byte of the launch, and any byte of a
    /// heap block or the end just past it, before and after the block ends,
    /// are never null; a stack byte the path holds nothing of, a heap offset
    /// past the end or before the start, a block the path never made, and an
    /// image address are not known to be.
    #[test]
    fn storage_never_placed_at_null_is_never_null() {
        let at = |root, offset| Address::new(root, offset, PointerSize::Bit64);
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Stack, -16), &[1, 2]);
        memory.set_launch(Launched::new(Root::Stack, 0..8));
        memory.allocate(Root::Heap(1), Some(8), None, None);
        for (address, never) in [
            (at(Root::Stack, -16), true),
            (at(Root::Stack, -15), true),
            (at(Root::Stack, -24), false),
            (at(Root::Stack, 4), true),
            (at(Root::Stack, 8), false),
            (at(Root::Heap(1), 0), true),
            (at(Root::Heap(1), 7), true),
            (at(Root::Heap(1), 8), true),
            (at(Root::Heap(1), 9), false),
            (at(Root::Heap(1), -1), false),
            (at(Root::Heap(2), 4), false),
            (at(Root::Symbol, 0x1000), false),
        ] {
            assert_eq!(memory.never_null(address), never, "{address:?}");
        }
        let _ = memory.free(at(Root::Heap(1), 0), None, None);
        assert!(memory.never_null(at(Root::Heap(1), 4)), "an ended block");
    }

    /// **A store visits only the roots it may alias.** With 20,000 heap
    /// blocks and the symbol each holding a byte, a store under one of them
    /// visits none of the others and keeps their bytes; an integer store may
    /// name any of them and visits every one.
    #[test]
    fn a_store_visits_only_the_roots_it_may_alias() {
        const BLOCKS: u32 = 20_000;
        let at = |root, offset| Address::new(root, offset, PointerSize::Bit64);
        let byte = |memory: &Memory, root| memory.known_byte(at(root, 0));
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Symbol, 0), &[3]);
        for block in 0..BLOCKS {
            memory.allocate(Root::Heap(block), Some(1), None, None);
            memory.store_bytes(at(Root::Heap(block), 0), &[1]);
        }
        let visits = |memory: &Memory, own| {
            iter::successors(memory.next_cell_root(own, None), |root| {
                memory.next_cell_root(own, Some(*root))
            })
            .collect::<Vec<_>>()
        };
        let objects = |memory: &Memory, own| {
            iter::successors(memory.next_object_root(own, None), |root| {
                memory.next_object_root(own, Some(*root))
            })
            .count()
        };
        assert_eq!(visits(&memory, Root::Heap(7)), Vec::new());
        assert_eq!(visits(&memory, Root::Symbol), Vec::new());
        assert_eq!(objects(&memory, Root::Heap(7)), 0);
        assert_eq!(
            objects(&memory, Root::Number),
            usize::try_from(BLOCKS).unwrap_or(usize::MAX)
        );
        assert_eq!(
            visits(&memory, Root::Number).len(),
            usize::try_from(BLOCKS).unwrap_or(usize::MAX) + 1
        );
        memory.store_bytes(at(Root::Heap(7), 0), &[9]);
        assert_eq!(byte(&memory, Root::Heap(7)), Some(9));
        assert_eq!(byte(&memory, Root::Heap(8)), Some(1));
        assert_eq!(byte(&memory, Root::Symbol), Some(3));
        memory.store_bytes(at(Root::Number, 0x40), &[2]);
        assert_eq!(byte(&memory, Root::Heap(8)), None, "an integer may name it");
    }

    /// **Read-only image a path made writable is written, and served only
    /// while unwritten.** A write into read-only image is refused, until a
    /// protection change installs write permission over it; then a written
    /// byte reads as written and an unwritten one as the image binds it, and
    /// once read-only again it refuses writes anew. After a write nobody can
    /// place, the bytes a change covered are no longer the image's. The
    /// control: read-only image no change covered is served after such a
    /// write as before.
    #[test]
    fn read_only_image_a_path_made_writable_is_served_only_while_unwritten() {
        let at = |offset| Address::new(Root::Symbol, offset, PointerSize::Bit64);
        let byte = |memory: &Memory, offset| match memory.load(at(offset), 1, Some(&image())) {
            Loaded::Bytes(bytes) => bytes.first().copied(),
            _ => None,
        };
        let mut memory = Memory::default();
        assert_eq!(
            memory.write_refusal(at(0x1001), 1, Some(&image())),
            Some(MemoryRefusal::ReadOnlyImage)
        );
        let mut clobbered = memory.clone();
        clobbered.clobber();
        assert_eq!(byte(&clobbered, 0x1000), Some(0x10));

        memory.instruction_sources_mut().set_permissions(
            at(0x1000),
            4,
            InstructionPermissions::readable(true, false),
        );
        assert_eq!(memory.write_refusal(at(0x1001), 1, Some(&image())), None);
        memory.store_bytes(at(0x1001), &[0x55]);
        assert_eq!(byte(&memory, 0x1001), Some(0x55));
        assert_eq!(byte(&memory, 0x1000), Some(0x10));
        memory.instruction_sources_mut().set_permissions(
            at(0x1000),
            4,
            InstructionPermissions::readable(false, true),
        );
        assert_eq!(
            memory.write_refusal(at(0x1001), 1, Some(&image())),
            Some(MemoryRefusal::ReadOnlyImage)
        );
        assert_eq!(byte(&memory, 0x1001), Some(0x55));
        memory.clobber();
        assert_eq!(byte(&memory, 0x1000), None);
    }

    /// How the lifetime of the allocation `root` stands in `memory`, and what
    /// ended it where it is not live; `None` where no path made it.
    fn lifetime(memory: &Memory, root: Root) -> Option<&Lifetime> {
        memory.objects.get(&root).map(|object| &object.lifetime)
    }

    /// Read-only bytes `0x10..0x14` at `0x1000`; a writable region at `0x2000`.
    fn image() -> BytesImage {
        BytesImage::new()
            .with_span(0x1000, [0x10, 0x11, 0x12, 0x13], Mutability::ReadOnly)
            .with_unread_span(0x2000, 4, Mutability::Writable)
    }

    fn at(root: Root, offset: i64) -> Address {
        Address::new(root, offset, PointerSize::Bit64)
    }

    /// Two live heap blocks of eight bytes, `Heap(0)` and `Heap(1)`.
    fn two_blocks() -> Memory {
        let mut memory = Memory::default();
        memory.allocate(Root::Heap(0), Some(8), None, None);
        memory.allocate(Root::Heap(1), Some(8), None, None);
        memory
    }

    /// **A heap block's address escapes where it is stored where the
    /// execution does not hold the bytes alone, and with what holds it.** In
    /// the private stack, or in a block whose own address has not escaped,
    /// the address stays the execution's; in a global it escapes. When the
    /// holding block escapes, the address it holds escapes with it, and so
    /// does the stack, where the block holds an address into the stack.
    #[test]
    fn a_heap_address_escapes_with_what_holds_it() {
        let (held, holder) = (Root::Heap(1), Root::Heap(0));
        let mut memory = two_blocks();
        memory.store_address(at(Root::Stack, -8), at(held, 0), 8);
        assert!(memory.holds_heap_privately(held), "in the private stack");
        memory.store_address(at(holder, 0), at(held, 0), 8);
        assert!(memory.holds_heap_privately(held), "in a private block");
        memory.escape_heap(holder);
        assert!(!memory.holds_heap_privately(held), "with its holder");

        let mut global = two_blocks();
        global.store_address(at(Root::Symbol, 0x3000), at(held, 0), 8);
        assert!(!global.holds_heap_privately(held), "in a global");

        let mut stack = two_blocks();
        stack.store_address(at(holder, 0), at(Root::Stack, -16), 8);
        assert!(
            !stack.stack_escaped(),
            "a private block keeps the stack private"
        );
        stack.escape_heap(holder);
        assert!(stack.stack_escaped(), "until the block escapes");

        let mut escaped = two_blocks();
        escaped.store_address(at(Root::Stack, -8), at(held, 0), 8);
        escaped.escape_stack();
        assert!(!escaped.holds_heap_privately(held), "with the stack");
    }

    /// **A returned frame is remembered only where a pointer into it
    /// survives.** A frame nothing points into leaves no record, so a loop
    /// calling a function comes back round to the state it left. One whose
    /// address it handed back, or left stored in memory, is remembered, and
    /// the stored pointer is judged against the returned frame.
    #[test]
    fn a_returned_frame_is_remembered_where_a_pointer_into_it_survives() {
        let local = at(Root::Stack, -24);
        let mut forgotten = Memory::default();
        forgotten.end_frame(3, Some(-8), &[at(Root::Stack, 16)]);
        assert!(!forgotten.has_returned());
        let mut handed = Memory::default();
        handed.end_frame(3, Some(-8), &[local]);
        assert_eq!(
            handed.returned_frame(local),
            Some(at(Root::StackFrame(3), 0))
        );
        let mut left = Memory::default();
        left.store_address(at(Root::Stack, 8), local, 8);
        left.end_frame(3, Some(-8), &[]);
        assert!(left.has_returned());
        assert_eq!(
            left.formed(at(Root::Stack, 8), 8),
            Some(at(Root::StackFrame(3), 0))
        );
    }

    /// **A pointer a returned frame left stays that frame's.** Activation 3
    /// leaves a pointer to its local stored above it, and returns; every
    /// later activation entered at the same place, as a loop calling a
    /// function enters each, returns with the pointer still there. It points
    /// into frame 3, which ended, not into theirs: they leave no record, and
    /// the pointer is still judged against frame 3.
    #[test]
    fn a_pointer_a_returned_frame_left_stays_that_frames() {
        let mut memory = Memory::default();
        memory.store_address(at(Root::Stack, 8), at(Root::Stack, -24), 8);
        memory.end_frame(3, Some(-8), &[]);
        for activation in 4..8 {
            memory.end_frame(activation, Some(-8), &[]);
        }
        assert_eq!(memory.returned.keys().copied().collect::<Vec<_>>(), [3]);
        assert_eq!(
            memory.formed(at(Root::Stack, 8), 8),
            Some(at(Root::StackFrame(3), 0))
        );
    }

    /// **Paths that stored different blocks' addresses in one cell lose
    /// both.** The joined cell names neither block, so a value read from it
    /// may be either one without the execution knowing: both escape. Paths
    /// that stored the same address keep it, and the blocks private.
    #[test]
    fn a_join_that_stops_naming_a_block_lets_it_escape() {
        let stored = |root| {
            let mut memory = two_blocks();
            memory.store_address(at(Root::Stack, -8), at(root, 0), 8);
            memory
        };
        let same = stored(Root::Heap(0)).join(&stored(Root::Heap(0)), None, Span::join);
        assert!(same.holds_heap_privately(Root::Heap(0)));
        assert!(same.holds_heap_privately(Root::Heap(1)));
        let apart = stored(Root::Heap(0)).join(&stored(Root::Heap(1)), None, Span::join);
        assert!(!apart.holds_heap_privately(Root::Heap(0)));
        assert!(!apart.holds_heap_privately(Root::Heap(1)));
    }

    /// **A range a mapping replaced reads zero, never the image.** Two of
    /// the read-only image's four bytes are replaced: they read zero, take
    /// what a write leaves, and read nothing after a write nobody knows the
    /// value of; their initial binding is gone, the bytes beside them keep
    /// theirs. Joined with a path that replaced nothing, or after a call that
    /// may write any data, they are no longer known to be zero; an unmapping
    /// leaves nothing to read; a span in no image is no range of pages.
    #[test]
    fn a_replaced_range_reads_zero_and_never_the_image() {
        let image = image();
        let read = |memory: &Memory| memory.known_run(at(Root::Symbol, 0x1000), 4, Some(&image));
        let mut memory = Memory::default();
        assert_eq!(read(&memory), [0x10, 0x11, 0x12, 0x13]);
        let untouched = memory.clone();

        assert!(memory.replace_pages(at(Root::Symbol, 0x1002), 2, true));
        assert_eq!(read(&memory), [0x10, 0x11, 0, 0]);
        assert!(!memory.initial_image_binding(at(Root::Symbol, 0x1002), 1));
        assert!(memory.initial_image_binding(at(Root::Symbol, 0x1000), 2));
        let mapped = memory.clone();

        memory.store_bytes(at(Root::Symbol, 0x1003), &[0x55]);
        assert_eq!(read(&memory), [0x10, 0x11, 0, 0x55]);
        memory.store_unknown(at(Root::Symbol, 0x1002), 1);
        assert_eq!(read(&memory), [0x10, 0x11]);

        assert_eq!(
            read(&mapped.join(&untouched, None, Span::join)),
            [0x10, 0x11]
        );
        assert_eq!(
            read(&mapped.join(&mapped, None, Span::join)),
            [0x10, 0x11, 0, 0]
        );
        let mut clobbered = mapped.clone();
        clobbered.clobber_data();
        assert_eq!(read(&clobbered), [0x10, 0x11]);

        let mut unmapped = untouched.clone();
        assert!(unmapped.replace_pages(at(Root::Symbol, 0x1002), 2, false));
        assert_eq!(read(&unmapped), [0x10, 0x11]);
        assert!(!unmapped.replace_pages(at(Root::Heap(0), 0), 2, true));
    }

    /// **Fresh pages hold nothing written before them.** Pages placed over
    /// the image, or in a live block from its start up to the most it may
    /// hold, drop what a pointer of another root that may name them stored
    /// there, the instruction that wrote them and the launch's marks on them;
    /// in a zeroed block they read zero, and nothing where they are a file's,
    /// the bytes beside them keeping what they held. The controls: a range
    /// past the block's extent, or in a block that ended, is no range of its
    /// pages.
    #[test]
    fn fresh_pages_hold_nothing_written_before() {
        let site = WriteSite {
            body: 0,
            block: 0,
            instruction: 7,
        };
        let mut memory = Memory::default();
        memory.set_launch(Launched::new(Root::Stack, 0..8));
        memory.set_writer(1, site);
        memory.begin_operation(Writing::storing(Dependence::Varies));
        memory.store_bytes(at(Root::Symbol, 0x1000), &[0x66]);
        memory.store_bytes(at(opaque(1), 0), &[0x77]);
        memory.begin_operation(Writing::default());
        let varies = |memory: &Memory, address, len| {
            memory.launch_read(address, len, Dependence::Fixed) == Dependence::Varies
        };
        assert!(varies(&memory, at(Root::Symbol, 0x1000), 1));
        assert_eq!(memory.known_run(at(opaque(1), 0), 1, None), [0x77]);
        assert!(memory.replace_pages(at(Root::Symbol, 0x1000), 0x10, true));
        assert_eq!(
            memory.known_run(at(opaque(1), 0), 1, None),
            Vec::<u8>::new()
        );
        assert!(memory.write_sites(at(Root::Symbol, 0x1000), 1).is_empty());
        assert!(!varies(&memory, at(Root::Symbol, 0x1000), 1));

        let block = Root::Heap(0);
        memory.allocate(block, BlockSize::exact(0x40), Some(0), None);
        memory.begin_operation(Writing::storing(Dependence::Varies));
        memory.store_bytes(at(block, 0x10), &[0x55; 4]);
        memory.store_bytes(at(block, 0x30), &[0x55]);
        memory.begin_operation(Writing::default());
        assert!(varies(&memory, at(block, 0x10), 4));
        assert!(memory.replace_pages(at(block, 0x10), 0x10, true));
        assert_eq!(memory.known_run(at(block, 0x10), 4, None), [0; 4]);
        assert!(memory.write_sites(at(block, 0x10), 4).is_empty());
        assert!(!varies(&memory, at(block, 0x10), 4));
        assert_eq!(memory.known_run(at(block, 0x30), 1, None), [0x55]);
        assert!(memory.replace_pages(at(block, 0x10), 0x10, false));
        assert_eq!(memory.known_run(at(block, 0x10), 4, None), Vec::<u8>::new());
        assert!(!memory.replace_pages(at(block, 0x38), 0x10, true));

        let unstated = Root::Heap(1);
        memory.allocate(unstated, BlockSize::UNSTATED, Some(0), None);
        assert!(memory.replace_pages(at(unstated, 0x1000), 0x1000, true));
        let _ = memory.free(at(unstated, 0), None, None);
        assert!(!memory.replace_pages(at(unstated, 0x1000), 0x1000, true));
    }

    fn opaque(index: usize) -> Root {
        Root::Opaque {
            activation: 0,
            value: SsaVarId::from_index(index),
            run: 0,
        }
    }

    /// A never-written image byte reads from the image only where it is
    /// read-only.
    #[test]
    fn only_read_only_image_bytes_read_through() {
        let memory = Memory::default();
        assert_eq!(
            memory.load(at(Root::Symbol, 0x1001), 2, Some(&image())),
            Loaded::Bytes(smallvec![0x11, 0x12])
        );
        assert_eq!(
            memory.load(at(Root::Symbol, 0x2000), 1, Some(&image())),
            Loaded::Unknown
        );
        assert_eq!(
            memory.load(at(Root::Symbol, 0x1000), 1, None),
            Loaded::Unknown
        );
    }

    /// A stored address reads back whole, and only whole.
    #[test]
    fn an_address_reads_back_only_whole() {
        let mut memory = Memory::default();
        let slot = at(Root::Stack, -16);
        let buffer = at(Root::Stack, -48);
        memory.store_address(slot, buffer, 8);
        assert_eq!(memory.load(slot, 8, None), Loaded::Address(buffer));
        assert_eq!(memory.load(slot, 4, None), Loaded::StackDerived);
        assert_eq!(
            memory.load(slot.moved(1, PointerSize::Bit64).unwrap_or(slot), 8, None),
            Loaded::StackDerived
        );
    }

    /// A store through an opaque pointer forgets the image bytes the execution
    /// wrote, but never the private stack.
    #[test]
    fn an_opaque_store_spares_only_the_private_stack() {
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Symbol, 0x2000), &[1, 2]);
        memory.store_bytes(at(Root::Stack, -8), &[3]);
        memory.store_bytes(at(Root::Stack, 8), &[4]);
        memory.store_bytes(at(opaque(1), 0), &[0]);
        assert_eq!(
            memory.load(at(Root::Symbol, 0x2000), 1, Some(&image())),
            Loaded::Unknown
        );
        assert_eq!(
            memory.load(at(Root::Stack, -8), 1, None),
            Loaded::Bytes(smallvec![3])
        );
        assert_eq!(memory.load(at(Root::Stack, 8), 1, None), Loaded::Unknown);
    }

    /// Once the stack escapes, an opaque store may reach all of it.
    #[test]
    fn an_escaped_stack_is_reachable() {
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Stack, -8), &[3]);
        memory.escape_stack();
        memory.store_bytes(at(opaque(1), 0), &[0]);
        assert_eq!(memory.load(at(Root::Stack, -8), 1, None), Loaded::Unknown);
    }

    /// Two opaque roots may name the same memory; one root's other offsets
    /// are other bytes.
    #[test]
    fn opaque_roots_alias_each_other_but_not_themselves() {
        let mut memory = Memory::default();
        memory.store_bytes(at(opaque(1), 0), &[7]);
        memory.store_bytes(at(opaque(1), 1), &[8]);
        assert_eq!(
            memory.load(at(opaque(1), 0), 1, None),
            Loaded::Bytes(smallvec![7])
        );
        memory.store_bytes(at(opaque(2), 0), &[9]);
        assert_eq!(memory.load(at(opaque(1), 0), 1, None), Loaded::Unknown);
    }

    /// A store to the image does not reach the private stack or a heap block.
    #[test]
    fn disjoint_spaces_do_not_alias() {
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Stack, -4), &[1]);
        memory.allocate(Root::Heap(0), Some(1), None, None);
        memory.store_bytes(at(Root::Heap(0), 0), &[2]);
        memory.store_bytes(at(Root::Symbol, 0x2000), &[3]);
        assert_eq!(
            memory.load(at(Root::Stack, -4), 1, None),
            Loaded::Bytes(smallvec![1])
        );
        assert_eq!(
            memory.load(at(Root::Heap(0), 0), 1, None),
            Loaded::Bytes(smallvec![2])
        );
    }

    /// Repeated exit observations inspect retained image pages and never absorb later growth.
    #[test]
    fn exit_image_intersection_is_monotone_and_excludes_private_storage() {
        let mut memory = Memory::default();
        memory.set_writer(
            1,
            WriteSite {
                body: 0,
                block: 0,
                instruction: 0,
            },
        );
        memory.store_bytes(at(Root::Stack, -8), &[3]);
        memory.store_bytes(at(Root::Symbol, 0x2000), &[7]);
        let mut image = memory.image_contents(0);
        assert_eq!(image.cells.iter().count(), 1);
        for index in 1..1024 {
            memory.store_bytes(at(Root::Symbol, 0x2000 + index * 128), &[9]);
        }
        image.intersect(&memory, 0);
        assert_eq!(image.cells.iter().count(), 1);
        assert_eq!(image.runs(1).unwrap()[0].bytes, vec![7]);
        memory.store_bytes(at(Root::Symbol, 0x2000), &[8]);
        image.intersect(&memory, 0);
        assert!(image.runs(0).unwrap().is_empty());
        memory.store_bytes(at(Root::Symbol, 0x2000), &[7]);
        image.intersect(&memory, 0);
        assert!(image.runs(0).unwrap().is_empty());
    }

    /// **A join's read of what memory holds reads nothing for the run.** A
    /// span held over the launch's bytes is read without noting a read of
    /// the launch or anything the running operation read; the program's own
    /// load of them notes both.
    #[test]
    fn a_span_read_for_a_join_notes_nothing() {
        let launch = Launched::new(Root::Stack, 0..8);
        let mut memory = Memory::default();
        memory.set_launch(launch.clone());
        memory.store_bytes(at(Root::Stack, 0), &[1; 8]);
        memory.begin_operation(Writing::default());
        assert!(!launch.was_read());
        assert_eq!(
            memory.held_span(at(Root::Stack, 0), 8, Some(Endianness::Little)),
            Some(Span::numbers(IntervalRange::constant(
                0x0101_0101_0101_0101
            )))
        );
        assert!(!launch.was_read());
        assert_eq!(launch.operation_read(), None);
        assert_eq!(
            memory.load(at(Root::Stack, 0), 8, None),
            Loaded::Bytes(smallvec![1; 8])
        );
        assert!(launch.was_read());
        assert!(launch.operation_read().is_some());
    }

    /// **An image observation intersected with a memory sharing its pages
    /// keeps what it keeps with an equal memory sharing none.** The
    /// observation holds four pages: one activation 1 wrote, one activations
    /// 1 and 2 wrote, one holding launch-dependent bytes of activation 2, and
    /// one where a second path differs in four bytes and stores four alike
    /// but from the launch. Intersected with that path as owned from
    /// activation 2, the first page and the second's half go, the differing
    /// bytes go, and the bytes from the launch are the launch's, not the
    /// program's: alike whether the path copied the observed memory or was
    /// built apart from it.
    #[test]
    fn an_image_intersection_keeps_the_same_bytes_whether_pages_are_shared() {
        let site = |instruction| WriteSite {
            body: 0,
            block: 0,
            instruction,
        };
        let symbol = |offset| at(Root::Symbol, offset);
        let base = || {
            let mut memory = Memory::default();
            memory.set_launch(Launched::new(Root::Stack, 0..8));
            memory.set_writer(1, site(1));
            memory.store_bytes(symbol(0x1000), &[0x11; 0x80]);
            memory.set_writer(2, site(2));
            memory.store_bytes(symbol(0x1080), &[0x22; 0x40]);
            memory.set_writer(1, site(3));
            memory.store_bytes(symbol(0x10c0), &[0x33; 0x40]);
            memory.set_writer(2, site(4));
            memory.begin_operation(Writing::storing(Dependence::Varies));
            memory.store_bytes(symbol(0x1100), &[0x44; 8]);
            memory.begin_operation(Writing::default());
            memory.store_bytes(symbol(0x1180), &[0x55; 0x10]);
            memory
        };
        let path = |mut memory: Memory| {
            memory.set_writer(2, site(5));
            memory.store_bytes(symbol(0x1184), &[0x66; 4]);
            memory.begin_operation(Writing::storing(Dependence::Varies));
            memory.store_bytes(symbol(0x1188), &[0x55; 4]);
            memory.begin_operation(Writing::default());
            memory
        };
        let observed = base();
        let image = observed.image_contents(0);
        let spans = |writes: Option<Vec<ImageWrite>>| -> Vec<(u64, Vec<u8>)> {
            writes
                .unwrap_or_default()
                .into_iter()
                .map(|write| (write.address, write.bytes))
                .collect()
        };
        let mut shared = image.clone();
        let copied = path(observed.clone());
        assert!(
            copied
                .cells
                .shares_page(&observed.cells, (Root::Symbol, 0x1100 >> 7))
        );
        shared.intersect(&copied, 2);
        let mut apart = image;
        apart.intersect(&path(base()), 2);
        let program = vec![
            (0x1080, vec![0x22; 0x40]),
            (0x1180, vec![0x55; 4]),
            (0x118c, vec![0x55; 4]),
        ];
        let launch = vec![
            (0x1080, vec![0x22; 0x40]),
            (0x1100, vec![0x44; 8]),
            (0x1180, vec![0x55; 4]),
            (0x1188, vec![0x55; 4]),
            (0x118c, vec![0x55; 4]),
        ];
        for intersected in [&shared, &apart] {
            assert_eq!(spans(intersected.runs(usize::MAX)), program);
            assert_eq!(spans(intersected.launch_runs(usize::MAX)), launch);
        }
    }

    /// **Bytes under any root name the instruction that wrote them.** A
    /// stack store's bytes name its instruction, and bytes two stores wrote
    /// name both; a join keeps a writer only where both paths wrote the byte
    /// at one instruction. The writers say how bytes got there, not what they
    /// are: memories that differ only in them compare equal.
    #[test]
    fn written_bytes_under_any_root_name_their_writer() {
        let site = |instruction| WriteSite {
            body: 0,
            block: 0,
            instruction,
        };
        let stack = |offset| at(Root::Stack, offset);
        let mut memory = Memory::default();
        memory.set_writer(1, site(1));
        memory.store_bytes(stack(-16), &[1, 2, 3, 4]);
        memory.set_writer(1, site(2));
        memory.store_bytes(stack(-12), &[5, 6]);
        assert_eq!(memory.write_sites(stack(-16), 4), BTreeSet::from([site(1)]));
        assert_eq!(
            memory.write_sites(stack(-16), 6),
            BTreeSet::from([site(1), site(2)])
        );
        assert!(memory.write_sites(stack(-32), 4).is_empty());

        let mut other = Memory::default();
        other.set_writer(1, site(3));
        other.store_bytes(stack(-16), &[1, 2, 3, 4]);
        other.set_writer(1, site(2));
        other.store_bytes(stack(-12), &[5, 6]);
        assert_eq!(memory, other, "writers do not tell paths apart");
        let joined = memory.join(&other, None, Span::join);
        assert!(joined.write_sites(stack(-16), 4).is_empty());
        assert_eq!(joined.write_sites(stack(-12), 2), BTreeSet::from([site(2)]));
    }

    /// **An observation keeps its own activation's writes, one run per
    /// writing activation.** Bytes a caller wrote before the call are not the
    /// callee's; a later call's write over the start of an earlier call's
    /// leaves two runs, not one value no invocation wrote.
    #[test]
    fn exit_contents_keep_own_writes_split_by_writer() {
        let site = |instruction| WriteSite {
            body: 0,
            block: 0,
            instruction,
        };
        let mut memory = Memory::default();
        memory.set_writer(1, site(1));
        memory.store_bytes(at(Root::Symbol, 0x1000), b"caller");
        memory.set_writer(2, site(2));
        memory.store_bytes(at(Root::Symbol, 0x2000), b"0123456789");
        memory.set_writer(3, site(3));
        memory.store_bytes(at(Root::Symbol, 0x2000), b"abcdefgh");
        let own = memory.image_contents(2);
        let runs = own.runs(usize::MAX).unwrap_or_default();
        assert_eq!(
            runs,
            vec![
                ImageWrite {
                    address: 0x2000,
                    bytes: b"abcdefgh".to_vec(),
                    sites: vec![site(3)],
                },
                ImageWrite {
                    address: 0x2008,
                    bytes: b"89".to_vec(),
                    sites: vec![site(2)],
                },
            ]
        );
        // One activation's two stores are one run that names both.
        memory.set_writer(3, site(4));
        memory.store_bytes(at(Root::Symbol, 0x2008), b"ij");
        assert_eq!(
            memory
                .image_contents(3)
                .runs(usize::MAX)
                .unwrap_or_default(),
            vec![ImageWrite {
                address: 0x2000,
                bytes: b"abcdefghij".to_vec(),
                sites: vec![site(3), site(4)],
            }]
        );
        let whole = memory
            .image_contents(0)
            .runs(usize::MAX)
            .unwrap_or_default();
        assert_eq!(
            whole.first().map(|run| run.bytes.as_slice()),
            Some(&b"caller"[..])
        );
    }

    /// Paths agree only on bytes both hold alike.
    /// **What two paths stored whole as one pointer joins to an address
    /// under its root at an offset nobody knows.** Two addresses under one
    /// root, two numbers as wide as a pointer, which as addresses lie under
    /// the root numbers name, and a number and such an address, stored at
    /// one slot, load whole as an address under that root; a byte of one
    /// loads unknown, and a byte the numbers share loads as it is. Two
    /// addresses under different roots, a number and a heap address, or
    /// numbers where no one root names them all, load unknown. A number
    /// stored whole on one path and its bytes on their own on the other are
    /// those bytes. An address stored whole on one path and the number naming
    /// it on the other load whole as that address, in either byte order;
    /// where the run knows no numbers, or the number names another address,
    /// they do not.
    #[test]
    fn different_pointers_stored_whole_join_under_their_root() {
        let slot = at(Root::Stack, -16);
        let image = BytesImage::new().with_number_offset(0);
        let imaged = little(Some(&image));
        let big = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Big),
            ..MACHINE
        })
        .with_image(&image);
        let symbols = Some(Numbers::new(&imaged));
        let heap = |offset| at(Root::Heap(0), offset);
        let stored = |write: &dyn Fn(&mut Memory)| {
            let mut memory = Memory::default();
            write(&mut memory);
            memory
        };
        let address =
            |value: Address| move |memory: &mut Memory| memory.store_address(slot, value, 8);
        let number = |value: u64| {
            move |memory: &mut Memory| memory.store_numeral(slot, &value.to_le_bytes())
        };
        let big_number = |value: u64| {
            move |memory: &mut Memory| memory.store_numeral(slot, &value.to_be_bytes())
        };
        let within = |root| Loaded::Within {
            root,
            pointer: PointerSize::Bit64,
        };
        let shared = |byte| Loaded::Bytes(smallvec![byte]);
        for (left, right, numbers, whole, second) in [
            (
                stored(&address(heap(0))),
                stored(&address(heap(4))),
                None,
                within(Root::Heap(0)),
                Loaded::Unknown,
            ),
            (
                stored(&number(0x2000)),
                stored(&number(0x2003)),
                symbols,
                within(Root::Symbol),
                shared(0x20),
            ),
            (
                stored(&number(0x2000)),
                stored(&address(at(Root::Symbol, 0x2008))),
                symbols,
                within(Root::Symbol),
                Loaded::Unknown,
            ),
            (
                stored(&address(heap(0))),
                stored(&address(at(Root::Heap(1), 0))),
                None,
                Loaded::Unknown,
                Loaded::Unknown,
            ),
            (
                stored(&number(0x2000)),
                stored(&address(heap(0))),
                symbols,
                Loaded::Unknown,
                Loaded::Unknown,
            ),
            (
                stored(&number(0x2000)),
                stored(&number(0x2003)),
                None,
                Loaded::Unknown,
                shared(0x20),
            ),
            (
                stored(&number(0x2000)),
                stored(&|memory: &mut Memory| {
                    memory.store_bytes(slot, &0x2000u64.to_le_bytes());
                }),
                symbols,
                Loaded::Bytes(SmallVec::from_slice(&0x2000u64.to_le_bytes())),
                shared(0x20),
            ),
            (
                stored(&number(0x2000)),
                stored(&address(at(Root::Symbol, 0x2000))),
                symbols,
                Loaded::Address(at(Root::Symbol, 0x2000)),
                Loaded::Unknown,
            ),
            (
                stored(&address(at(Root::Symbol, 0x2000))),
                stored(&big_number(0x2000)),
                Some(Numbers::new(&big)),
                Loaded::Address(at(Root::Symbol, 0x2000)),
                Loaded::Unknown,
            ),
            (
                stored(&number(0x2000)),
                stored(&address(at(Root::Symbol, 0x2000))),
                None,
                Loaded::Unknown,
                Loaded::Unknown,
            ),
        ] {
            let joined = left.join(&right, numbers, Span::join);
            let case = format!(
                "{:?} {:?}",
                left.load(slot, 8, None),
                right.load(slot, 8, None)
            );
            assert_eq!(joined.load(slot, 8, None), whole, "{case}");
            assert_eq!(
                joined.load(slot, 1, None) == Loaded::Unknown,
                !matches!(whole, Loaded::Bytes(_)),
                "{case}"
            );
            assert_eq!(joined.load(at(Root::Stack, -15), 1, None), second, "{case}");
        }
    }

    #[test]
    fn join_keeps_only_agreement() {
        let mut left = Memory::default();
        let mut right = Memory::default();
        left.store_bytes(at(Root::Stack, -2), &[1, 2]);
        right.store_bytes(at(Root::Stack, -2), &[1, 5]);
        let joined = left.join(&right, None, Span::join);
        assert_eq!(
            joined.load(at(Root::Stack, -2), 1, None),
            Loaded::Bytes(smallvec![1])
        );
        assert_eq!(joined.load(at(Root::Stack, -1), 1, None), Loaded::Unknown);
    }

    /// **Paths agree on a block's start as far as both place it.** A block
    /// one path places on a page and the other at 64 bytes starts at 64
    /// bytes on the joined paths, and one a path places nowhere is placed
    /// nowhere; a block's start holds once it ends.
    #[test]
    fn paths_agree_on_a_blocks_start_as_far_as_both_place_it() {
        let root = Root::Heap(1);
        let placed = |bits| {
            let mut memory = Memory::default();
            memory.allocate(root, BlockSize::exact(64), None, Allocator::default());
            if let Some(bits) = bits {
                memory.align(root, RootCongruence::from_low_bits(bits, 0).unwrap());
            }
            memory
        };
        let joined = |left, right| {
            placed(left)
                .join(&placed(right), None, Span::join)
                .alignment(root)
        };
        assert_eq!(
            joined(Some(12), Some(12)),
            RootCongruence::from_low_bits(12, 0)
        );
        assert_eq!(
            joined(Some(12), Some(6)),
            RootCongruence::from_low_bits(6, 0)
        );
        assert_eq!(
            joined(Some(6), Some(12)),
            RootCongruence::from_low_bits(6, 0)
        );
        assert_eq!(joined(Some(12), None), None);
        assert_eq!(joined(None, Some(12)), None);
        let mut ended = placed(Some(12));
        assert_eq!(
            ended.free(at(root, 0), Allocator::default(), None),
            FreeOutcome::Released
        );
        assert_eq!(ended.alignment(root), RootCongruence::from_low_bits(12, 0));
    }

    /// **A named root's base holds wherever the root is named.** An
    /// address the run named for want of computing it, stated on a page,
    /// keeps that start in memory, whichever activation holds it after: the
    /// joined paths place it as far as both do, one a path never named is
    /// placed nowhere, a renaming carries the fact with the root, and a root
    /// that is neither named so nor allocated is placed nowhere.
    #[test]
    fn a_named_roots_base_holds_wherever_the_root_is_named() {
        let named = |run| Root::Opaque {
            activation: 1,
            value: SsaVarId::from_index(3),
            run,
        };
        let placed = |bits: Option<u32>| {
            let mut memory = Memory::default();
            if let Some(bits) = bits {
                memory.align(named(12), RootCongruence::from_low_bits(bits, 0).unwrap());
            }
            memory
        };
        assert_eq!(
            placed(Some(12)).alignment(named(12)),
            RootCongruence::from_low_bits(12, 0)
        );
        assert_eq!(placed(Some(12)).alignment(named(11)), None);
        let joined = |left, right| {
            placed(left)
                .join(&placed(right), None, Span::join)
                .alignment(named(12))
        };
        assert_eq!(
            joined(Some(12), Some(3)),
            RootCongruence::from_low_bits(3, 0)
        );
        assert_eq!(joined(Some(12), None), None);
        assert_eq!(joined(None, Some(12)), None);
        let mut renamed = placed(Some(12));
        renamed.rename(&mut Renaming::since([2, 10, 0], [2, 13, 0]));
        assert_eq!(renamed.alignment(named(12)), None);
        assert_eq!(
            renamed.alignment(named(9)),
            RootCongruence::from_low_bits(12, 0)
        );
        let mut plain = Memory::default();
        plain.align(Root::Number, RootCongruence::from_low_bits(12, 0).unwrap());
        plain.align(Root::Heap(4), RootCongruence::from_low_bits(12, 0).unwrap());
        assert_eq!(plain, Memory::default());
    }

    /// A returned activation's frame is dead; its caller's side is not.
    #[test]
    fn release_forgets_only_below_the_entry() {
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Stack, -40), &[1]);
        memory.store_bytes(at(Root::Stack, -8), &[2]);
        memory.release_below(-16);
        assert_eq!(memory.load(at(Root::Stack, -40), 1, None), Loaded::Unknown);
        assert_eq!(
            memory.load(at(Root::Stack, -8), 1, None),
            Loaded::Bytes(smallvec![2])
        );
    }

    /// A run stops at the first byte that is not known, and held runs split
    /// where bytes are missing.
    #[test]
    fn runs_stop_at_the_unknown() {
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Symbol, 0x3000), b"ab");
        memory.store_bytes(at(Root::Symbol, 0x3003), b"c");
        assert_eq!(
            memory.known_run(at(Root::Symbol, 0x3000), 8, None),
            b"ab".to_vec()
        );
        assert_eq!(
            memory.held_runs(Root::Symbol),
            vec![(0x3000, b"ab".to_vec()), (0x3003, b"c".to_vec())]
        );
    }
    /// Detached objects neither overlap each other nor delete their caller's bytes.
    #[test]
    fn detached_stack_lifetimes_and_escape_are_explicit() {
        let mut memory = Memory::default();
        let caller = at(Root::Stack, -(1i64 << 33));
        let first = at(Root::StackFrame(1), -8);
        let second = at(Root::StackFrame(2), -8);
        memory.store_bytes(caller, &[1]);
        memory.store_bytes(first, &[2]);
        memory.store_bytes(second, &[3]);
        memory.release_activation(Root::StackFrame(2), 0, 2);
        assert_eq!(memory.known_run(caller, 1, None), [1]);
        assert_eq!(memory.known_run(first, 1, None), [2]);
        assert!(memory.known_run(second, 1, None).is_empty());
        memory.clobber();
        assert_eq!(memory.known_run(first, 1, None), [2]);
        memory.escape_stack();
        memory.clobber();
        assert!(memory.known_run(first, 1, None).is_empty());
    }
    /// **A realigned frame lives and dies with the stack it was realigned
    /// from.** Its base lies in `at - 15 ..= at` for `and sp, -16`. A call
    /// with no known effect keeps what lies wholly below the entry pointer
    /// and forgets what may lie at or above it; an activation's return
    /// releases what lies wholly below its entry and keeps what may lie above;
    /// a detached frame's realignment dies with the frame; and once the stack
    /// escapes, a call forgets all of it.
    #[test]
    fn a_realigned_frame_follows_its_stack_lifetimes() {
        let realigned = |frame, at| Root::StackAligned { frame, at, bits: 4 };
        // Base in -23..=-8: byte -8 lies in -31..=-16, byte 20 in -3..=12.
        let below = at(realigned(None, -8), -8);
        let straddling = at(realigned(None, -8), 20);
        let mut memory = Memory::default();
        memory.store_bytes(below, &[1]);
        memory.store_bytes(straddling, &[2]);
        memory.clobber();
        assert_eq!(memory.known_run(below, 1, None), [1]);
        assert!(memory.known_run(straddling, 1, None).is_empty());

        // Returning from an activation entered at -40: byte -40 lies in
        // -63..=-48, below it; byte -24 in -47..=-32, which may be above.
        let dead = at(realigned(None, -8), -40);
        let live = at(realigned(None, -8), -24);
        memory.store_bytes(dead, &[3]);
        memory.store_bytes(live, &[4]);
        memory.release_below(-40);
        assert!(memory.known_run(dead, 1, None).is_empty());
        assert_eq!(memory.known_run(live, 1, None), [4]);

        let detached = at(realigned(Some(2), -8), -8);
        let kept = at(realigned(Some(1), -8), -8);
        memory.store_bytes(detached, &[5]);
        memory.store_bytes(kept, &[6]);
        memory.release_activation(Root::StackFrame(2), 0, 2);
        assert!(memory.known_run(detached, 1, None).is_empty());
        assert_eq!(memory.known_run(kept, 1, None), [6]);
        memory.clobber();
        assert_eq!(memory.known_run(kept, 1, None), [6]);
        memory.escape_stack();
        memory.clobber();
        assert!(memory.known_run(kept, 1, None).is_empty());
        assert!(memory.known_run(below, 1, None).is_empty());
    }

    /// A multi-byte access advances in the target space, including its wrap.
    #[test]
    fn absolute_memory_spans_keep_the_target_pointer_width() {
        for (width, start, coordinates) in [
            (PointerSize::Bit8, 254, [254, 255, 0, 1]),
            (PointerSize::Bit16, 65534, [65534, 65535, 0, 1]),
            (
                PointerSize::Bit32,
                4294967294,
                [4294967294, 4294967295, 0, 1],
            ),
            (
                PointerSize::Bit64,
                i64::MAX - 1,
                [i64::MAX - 1, i64::MAX, i64::MIN, i64::MIN + 1],
            ),
            (PointerSize::Bit64, -2, [-2, -1, 0, 1]),
        ] {
            let mut memory = Memory::default();
            let start = Address::new(Root::Symbol, start, width);
            memory.store_bytes(start, &[1, 2, 3, 4]);
            assert_eq!(
                memory.load(start, 4, None),
                Loaded::Bytes(smallvec![1, 2, 3, 4])
            );
            for (offset, expected) in coordinates.into_iter().zip([1, 2, 3, 4]) {
                assert_eq!(
                    memory.load(Address::new(Root::Symbol, offset, width), 1, None),
                    Loaded::Bytes(smallvec![expected])
                );
            }
            memory.store_unknown(start, 4);
            for offset in coordinates {
                assert_eq!(
                    memory.load(Address::new(Root::Symbol, offset, width), 1, None),
                    Loaded::Unknown
                );
            }
        }
    }

    /// Pointer fragments survive storage and copying across a target wrap.
    #[test]
    fn symbolic_pointer_storage_can_cross_the_target_wrap() {
        let mut memory = Memory::default();
        let source = Address::new(Root::Symbol, 0xffff_fffc, PointerSize::Bit32);
        let dest = Address::new(Root::Symbol, 64, PointerSize::Bit32);
        let pointer = Address::of_root(Root::Heap(9));
        memory.store_address(source, pointer, 8);
        assert_eq!(memory.load(source, 8, None), Loaded::Address(pointer));
        memory.copy(dest, source, 8, None, true);
        assert_eq!(memory.load(dest, 8, None), Loaded::Address(pointer));
    }

    /// Zero-length writes have no aliases or bytes to invalidate.
    #[test]
    fn zero_length_writes_preserve_other_address_roots() {
        let mut memory = Memory::default();
        let symbol = at(Root::Symbol, 0x1000);
        let number = at(Root::Number, 0x2000);
        memory.store_bytes(symbol, &[17]);
        memory.store_unknown(number, 0);
        memory.store_bytes(number, &[]);
        memory.store_address(number, Address::of_root(Root::Heap(1)), 0);
        assert_eq!(memory.load(symbol, 1, None), Loaded::Bytes(smallvec![17]));
    }

    /// Protected image storage is checked after modular wrap and across a complete address space.
    #[test]
    fn image_write_protection_covers_wrapped_and_complete_target_spans() {
        fn tiny() -> BytesImage {
            BytesImage::new().with_unread_span(0x10, 0x10, Mutability::ReadOnly)
        }
        let memory = Memory::default();
        let at = Address::new(Root::Symbol, 0xfc, PointerSize::Bit8);
        assert_eq!(memory.write_refusal(at, 20, Some(&tiny())), None);
        for len in [21, 256, 1024] {
            assert_eq!(
                memory.write_refusal(at, len, Some(&tiny())),
                Some(MemoryRefusal::ReadOnlyImage)
            );
        }
        assert_eq!(memory.write_refusal(at, 0, Some(&tiny())), None);
        assert_eq!(memory.write_refusal(at, 21, None), None);
    }

    /// Erasing an entire small target space includes every coordinate once.
    #[test]
    fn unknown_spans_can_cover_an_entire_address_space() {
        let mut memory = Memory::default();
        for offset in [0, 17, 200, 255] {
            memory.store_bytes(Address::new(Root::Symbol, offset, PointerSize::Bit8), &[3]);
        }
        memory.store_unknown(Address::new(Root::Symbol, 200, PointerSize::Bit8), 256);
        for offset in [0, 17, 200, 255] {
            assert_eq!(
                memory.load(
                    Address::new(Root::Symbol, offset, PointerSize::Bit8),
                    1,
                    None
                ),
                Loaded::Unknown
            );
        }
        let relative = at(Root::Stack, i64::MAX);
        memory.store_bytes(relative, &[4]);
        memory.store_unknown(relative, 1);
        assert_eq!(memory.load(relative, 1, None), Loaded::Unknown);
    }

    /// An unrepresentable wider address must not alias byte zero.
    #[test]
    fn a_wider_pointer_span_does_not_wrap_at_sixty_four_bits() {
        let mut memory = Memory::default();
        let high = Address::new(Root::Number, -1, PointerSize::Bit128);
        let zero = Address::new(Root::Number, 0, PointerSize::Bit128);
        memory.store_bytes(zero, &[9]);
        memory.store_bytes(high, &[1, 2]);
        assert_eq!(memory.load(high, 2, None), Loaded::Unknown);
        assert_eq!(memory.load(zero, 1, None), Loaded::Bytes(smallvec![9]));
    }

    /// Huge initialized objects consume metadata until individual bytes are written.
    #[test]
    fn lazy_allocations_track_unknown_intervals_against_a_byte_oracle() {
        let mut memory = Memory::default();
        let root = Root::Heap(0);
        memory.allocate(root, Some(1 << 40), Some(0), None);
        assert_eq!(memory.cells.range(..).count(), 0);
        assert_eq!(
            memory
                .read_string(at(root, 0), StringUnit::Byte, 1 << 20, None)
                .map(|scan| scan.string),
            Ok(Some(vec![]))
        );
        let mut expected = [Some(0); 32];
        for (start, len) in [(4, 4), (8, 4), (2, 3), (19, 5), (16, 8)] {
            memory.store_unknown(at(root, start as i64), len);
            expected[start..start + len].fill(None);
            for (index, expected) in expected.iter().enumerate() {
                assert_eq!(memory.known_byte(at(root, index as i64)), *expected);
            }
        }
        memory.store_bytes(at(root, 7), &[17, 19]);
        expected[7..9].copy_from_slice(&[Some(17), Some(19)]);
        for (index, expected) in expected.iter().enumerate() {
            assert_eq!(memory.known_byte(at(root, index as i64)), *expected);
        }
        assert_eq!(memory.cells.range(..).count(), 2);
        memory.store_bytes(at(opaque(17), 0), &[1]);
        assert_eq!(memory.load(at(root, 0), 1, None), Loaded::Unknown);
        assert_eq!(memory.access_refusal(at(root, 0), 32), None);
    }

    /// A joined default cannot reveal bytes that disagreed or became unknown;
    /// the bytes known to belong to the object are those every path holds,
    /// and an access is past it only past what any path holds.
    #[test]
    fn object_joins_intersect_contents_extents_and_lifetimes() {
        let root = Root::Heap(0);
        let mut left = Memory::default();
        left.allocate(root, Some(16), Some(0), None);
        let mut right = left.clone();
        left.store_bytes(at(root, 1), &[1]);
        right.store_bytes(at(root, 2), &[2]);
        left.store_unknown(at(root, 5), 2);
        left.store_bytes(at(root, 6), &[9]);
        right.store_bytes(at(root, 6), &[9]);
        let joined = left.join(&right, None, Span::join);
        for (index, expected) in [
            Some(0),
            None,
            None,
            Some(0),
            Some(0),
            None,
            Some(9),
            Some(0),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(joined.known_byte(at(root, index as i64)), expected);
        }
        assert_eq!(joined, right.join(&left, None, Span::join));
        right.allocate(root, Some(8), Some(0), None);
        assert_eq!(
            left.join(&right, None, Span::join).known_byte(at(root, 8)),
            None
        );
        assert_eq!(
            left.join(&right, None, Span::join)
                .access_finding(at(root, 8), 1),
            None
        );
        assert_eq!(
            left.join(&right, None, Span::join)
                .access_finding(at(root, 16), 1),
            Some(FindingKind::PastExtent(ExtentSource::Allocator))
        );
        assert_eq!(right.free(at(root, 0), None, None), FreeOutcome::Released);
        assert_eq!(
            left.join(&right, None, Span::join)
                .access_finding(at(root, 0), 1),
            Some(FindingKind::Ended(Ending::Some))
        );
    }

    /// **A block whose size no allocator stated has no extent to be past.**
    /// An allocation of unstated size holds no byte known to belong to it,
    /// so a read of it is unknown, and no access is found past it; joined
    /// with a path that states eight bytes, it still has none. The control: a
    /// block of eight stated bytes is past at its ninth.
    #[test]
    fn a_block_of_unstated_size_has_no_extent_to_be_past() {
        let root = Root::Heap(0);
        let mut unstated = Memory::default();
        unstated.allocate(root, None, Some(0), None);
        assert_eq!(unstated.load(at(root, 0), 1, None), Loaded::Unknown);
        assert_eq!(unstated.access_finding(at(root, 8), 1), None);
        let mut stated = Memory::default();
        stated.allocate(root, Some(8), Some(0), None);
        assert_eq!(
            stated.access_finding(at(root, 8), 1),
            Some(FindingKind::PastExtent(ExtentSource::Allocator)),
            "the control: past a stated size is past the block"
        );
        for joined in [
            unstated.join(&stated, None, Span::join),
            stated.join(&unstated, None, Span::join),
        ] {
            assert_eq!(joined.access_finding(at(root, 8), 1), None);
            assert_eq!(joined.load(at(root, 0), 1, None), Loaded::Unknown);
        }
    }

    /// **An object keeps the family every path agrees made it, and only a
    /// deallocator of that family ends it.** Joined with the same family the
    /// object keeps it; joined with another, it has none a stated
    /// deallocator ends, while one stating no family still ends it.
    #[test]
    fn an_object_keeps_the_family_its_paths_agree_on() {
        let root = Root::Heap(0);
        let (libc, heap) = (AllocatorFamily(1), AllocatorFamily(2));
        let mut left = Memory::default();
        left.allocate(root, Some(8), None, Some(libc));
        let same = left.join(&left.clone(), None, Span::join);
        assert_eq!(same.object(root), Some((8, Some(libc))));
        let mut right = Memory::default();
        right.allocate(root, Some(8), None, Some(heap));
        let mut joined = left.join(&right, None, Span::join);
        assert_eq!(joined.object(root), Some((8, None)));
        assert_eq!(
            joined.free(at(root, 0), Some(libc), None),
            FreeOutcome::OtherFamily { made_by: None }
        );
        assert_eq!(joined.free(at(root, 0), None, None), FreeOutcome::Released);
        assert_eq!(
            left.free(at(root, 0), Some(heap), None),
            FreeOutcome::OtherFamily {
                made_by: Some(libc)
            }
        );
        assert_eq!(
            left.free(at(root, 0), Some(libc), None),
            FreeOutcome::Released
        );
        assert_eq!(left.object(root), None);
    }

    /// **A byte reads never written until a write may have reached it.**
    /// `malloc`'s bytes are never written and `calloc`'s are zero; a frame's
    /// bytes below its entry are never written until stored, and after an
    /// unknown call that received the stack they may have been written; a
    /// returned activation's frame is fresh for the next one.
    #[test]
    fn a_byte_reads_never_written_until_a_write_may_reach_it() {
        let heap = Root::Heap(0);
        let mut malloc = Memory::default();
        malloc.allocate(heap, Some(4), None, None);
        assert_eq!(malloc.unwritten_bits(at(heap, 0), 4), Some(vec![0xff; 4]));
        malloc.store_bytes(at(heap, 1), &[7]);
        assert_eq!(
            malloc.unwritten_bits(at(heap, 0), 4),
            Some(vec![0xff, 0, 0xff, 0xff])
        );
        let mut calloc = Memory::default();
        calloc.allocate(heap, Some(4), Some(0), None);
        assert_eq!(calloc.unwritten_bits(at(heap, 0), 4), None);

        let mut frame = Memory::default();
        frame.begin_frame(Root::Stack, 0);
        assert_eq!(
            frame.unwritten_bits(at(Root::Stack, -8), 8),
            Some(vec![0xff; 8])
        );
        assert_eq!(
            frame.unwritten_bits(at(Root::Stack, 0), 8),
            None,
            "the caller's"
        );
        let mut stored = frame.clone();
        stored.store_bytes(at(Root::Stack, -8), &[1; 8]);
        assert_eq!(stored.unwritten_bits(at(Root::Stack, -8), 8), None);
        let mut kept = frame.clone();
        kept.clobber();
        assert_eq!(
            kept.unwritten_bits(at(Root::Stack, -8), 8),
            Some(vec![0xff; 8]),
            "an unknown call cannot reach the private stack"
        );
        let mut escaped = frame.clone();
        escaped.escape_stack();
        escaped.clobber();
        assert_eq!(escaped.unwritten_bits(at(Root::Stack, -8), 8), None);
        let mut aliased = frame.clone();
        aliased.escape_stack();
        aliased.store_unknown(at(Root::Number, 0x5000), 4);
        assert_eq!(aliased.unwritten_bits(at(Root::Stack, -8), 8), None);

        let mut returned = stored.clone();
        returned.store_bytes(at(Root::Stack, -24), &[2; 8]);
        returned.release_below(-16);
        assert_eq!(
            returned.unwritten_bits(at(Root::Stack, -24), 8),
            Some(vec![0xff; 8])
        );
        assert_eq!(returned.unwritten_bits(at(Root::Stack, -8), 8), None);

        assert_eq!(
            frame
                .join(&stored, None, Span::join)
                .unwritten_bits(at(Root::Stack, -8), 8),
            None,
            "written on one path"
        );
        assert_eq!(
            frame
                .join(&frame.clone(), None, Span::join)
                .unwritten_bits(at(Root::Stack, -8), 8),
            Some(vec![0xff; 8])
        );
    }

    /// **A copy carries what was never written.** Copying never-written
    /// bytes and stored bytes into a frame leaves the copied never-written
    /// bytes never written and the copied stored ones written; a value
    /// stored with never-written bits keeps exactly those.
    #[test]
    fn a_copy_carries_what_was_never_written() {
        let mut memory = Memory::default();
        memory.begin_frame(Root::Stack, 0);
        memory.store_bytes(at(Root::Stack, -16), &[1, 2]);
        memory.carry_unwritten(at(Root::Stack, -16), &[0, 0x0f]);
        assert!(
            !memory.copy(at(Root::Stack, -32), at(Root::Stack, -16), 4, None, true),
            "a never-written byte backs no read"
        );
        assert_eq!(
            memory.unwritten_bits(at(Root::Stack, -32), 4),
            Some(vec![0, 0x0f, 0xff, 0xff])
        );
        memory.store_bytes(at(Root::Stack, -31), &[3]);
        assert_eq!(
            memory.unwritten_bits(at(Root::Stack, -32), 4),
            Some(vec![0, 0, 0xff, 0xff])
        );
    }

    /// **A lifetime joins; it is never replaced.** A free on one arm joined
    /// with a live arm is ended on some path, with the free's site; freed on
    /// both arms it is ended, with both sites; an unknown effect makes a live
    /// object possibly ended, not ended, and leaves an ended one ended. Every
    /// state but live refuses an access.
    #[test]
    fn a_lifetime_joins_what_ended_it() {
        let root = Root::Heap(0);
        let live = || {
            let mut memory = Memory::default();
            memory.allocate(root, Some(8), None, None);
            memory
        };
        let freed = |site| {
            let mut memory = live();
            assert_eq!(
                memory.free(at(root, 0), None, Some(site)),
                FreeOutcome::Released
            );
            memory
        };
        let sites = |list: &[(usize, usize)]| list.iter().copied().collect::<BTreeSet<_>>();

        let one_arm = freed((1, 2)).join(&live(), None, Span::join);
        assert_eq!(
            lifetime(&one_arm, root),
            Some(&Lifetime::EndedOnSome {
                sites: sites(&[(1, 2)])
            })
        );
        assert_eq!(one_arm, live().join(&freed((1, 2)), None, Span::join));
        let both = freed((1, 2)).join(&freed((3, 0)), None, Span::join);
        assert_eq!(
            lifetime(&both, root),
            Some(&Lifetime::Ended {
                sites: sites(&[(1, 2), (3, 0)])
            })
        );
        assert_eq!(
            lifetime(&live().join(&live(), None, Span::join), root),
            Some(&Lifetime::Live)
        );

        // An unknown call reaches only an object whose address escaped.
        let mut kept = live();
        kept.invalidate_lifetimes();
        assert_eq!(lifetime(&kept, root), Some(&Lifetime::Live));
        let mut unknown = live();
        unknown.escape_heap(root);
        unknown.invalidate_lifetimes();
        assert_eq!(
            lifetime(&unknown, root),
            Some(&Lifetime::PossiblyEnded { sites: sites(&[]) })
        );
        let mut ended = freed((1, 2));
        ended.escape_heap(root);
        ended.invalidate_lifetimes();
        assert_eq!(
            lifetime(&ended, root),
            Some(&Lifetime::Ended {
                sites: sites(&[(1, 2)])
            })
        );
        let mut some = one_arm.clone();
        some.escape_heap(root);
        some.invalidate_lifetimes();
        assert_eq!(
            lifetime(&some, root),
            Some(&Lifetime::PossiblyEnded {
                sites: sites(&[(1, 2)])
            })
        );
        assert_eq!(
            lifetime(&unknown.join(&freed((1, 2)), None, Span::join), root),
            Some(&Lifetime::PossiblyEnded {
                sites: sites(&[(1, 2)])
            })
        );

        for memory in [&one_arm, &both, &unknown, &ended, &some] {
            assert!(matches!(
                memory.access_finding(at(root, 0), 1),
                Some(FindingKind::Ended(_))
            ));
            assert_eq!(memory.access_refusal(at(root, 0), 1), None);
            assert_eq!(memory.object(root), None);
        }
        assert_eq!(live().access_finding(at(root, 0), 1), None);
    }

    /// **A deallocation says what its address named.** Each outcome of
    /// [`Memory::free`]: the start of a live object of the family is
    /// released; an ended, ended-on-some or possibly-ended object reports its
    /// lifetime; an interior pointer its offset; the stack and the image are
    /// no heap object; another family's object names the family that made
    /// it; a number and an allocation no path made are
    /// unknown. Only the release changes anything.
    #[test]
    fn a_free_is_classified_by_what_its_address_names() {
        let (libc, heap) = (AllocatorFamily(1), AllocatorFamily(2));
        let root = Root::Heap(0);
        let live = || {
            let mut memory = Memory::default();
            memory.allocate(root, Some(8), Some(0), Some(libc));
            memory
        };
        let unchanged = |address: Address, family, expected: FreeOutcome| {
            let mut memory = live();
            let before = memory.clone();
            assert_eq!(memory.free(address, family, Some((5, 1))), expected);
            assert_eq!(memory, before, "{expected:?} changes nothing");
        };

        let mut released = live();
        assert_eq!(
            released.free(at(root, 0), Some(libc), Some((5, 1))),
            FreeOutcome::Released
        );
        assert_eq!(
            released.free(at(root, 0), Some(libc), Some((6, 0))),
            FreeOutcome::Ended {
                lifetime: Lifetime::Ended {
                    sites: BTreeSet::from([(5, 1)])
                }
            }
        );
        let mut possibly = live();
        possibly.escape_heap(root);
        possibly.invalidate_lifetimes();
        assert_eq!(
            possibly.free(at(root, 0), Some(libc), None),
            FreeOutcome::Ended {
                lifetime: Lifetime::PossiblyEnded {
                    sites: BTreeSet::new()
                }
            }
        );
        let mut some = released.join(&live(), None, Span::join);
        assert_eq!(
            some.free(at(root, 0), Some(libc), Some((7, 0))),
            FreeOutcome::Ended {
                lifetime: Lifetime::EndedOnSome {
                    sites: BTreeSet::from([(5, 1)])
                }
            }
        );
        // A release that is possibly or on some paths a second one ends the
        // block where it was live: after it, the block has ended on every
        // path, and a further release is a second one for certain.
        for (mut memory, sites) in [
            (possibly, BTreeSet::new()),
            (some, BTreeSet::from([(5, 1), (7, 0)])),
        ] {
            assert_eq!(
                memory
                    .objects
                    .get(&root)
                    .map(|object| object.lifetime.clone()),
                Some(Lifetime::Ended { sites }),
            );
            assert_eq!(
                memory.free(at(root, 0), Some(libc), Some((8, 0))).fault(),
                Some(ReleaseFault::Repeated(Ending::Every))
            );
        }
        for (lifetime, ending) in [
            (
                Lifetime::Ended {
                    sites: BTreeSet::new(),
                },
                Ending::Every,
            ),
            (
                Lifetime::EndedOnSome {
                    sites: BTreeSet::new(),
                },
                Ending::Some,
            ),
            (
                Lifetime::PossiblyEnded {
                    sites: BTreeSet::new(),
                },
                Ending::Possibly,
            ),
        ] {
            assert_eq!(
                FreeOutcome::Ended { lifetime }.fault(),
                Some(ReleaseFault::Repeated(ending))
            );
        }
        // Paths that made the block with different families release it with
        // another family's routine on some of them.
        let mut other = Memory::default();
        other.allocate(root, Some(8), Some(0), Some(heap));
        let mut mixed = live().join(&other, None, Span::join);
        let outcome = mixed.free(at(root, 0), Some(libc), None);
        assert_eq!(outcome, FreeOutcome::OtherFamily { made_by: None });
        assert_eq!(
            outcome.fault(),
            Some(ReleaseFault::OtherFamily(Ending::Some))
        );
        assert_eq!(
            FreeOutcome::OtherFamily {
                made_by: Some(heap)
            }
            .fault(),
            Some(ReleaseFault::OtherFamily(Ending::Every))
        );

        unchanged(at(root, 3), Some(libc), FreeOutcome::Interior { offset: 3 });
        unchanged(
            at(root, 0),
            Some(heap),
            FreeOutcome::OtherFamily {
                made_by: Some(libc),
            },
        );
        for not_heap in [Root::Stack, Root::StackFrame(1), Root::Symbol] {
            unchanged(at(not_heap, -16), Some(libc), FreeOutcome::NotHeap);
        }
        unchanged(at(Root::Number, 0x1000), Some(libc), FreeOutcome::Unknown);
        unchanged(at(Root::Heap(7), 0), Some(libc), FreeOutcome::Unknown);
    }

    /// **An access past a block or to an ended one, and a release that is no
    /// live block, are findings at the running instruction; the run goes
    /// on.** A write running past its block lands, and the block reads as
    /// the machine left it within its extent. Stale pointers keep their
    /// identity; what they reach after the block ended reads as unknown.
    #[test]
    fn object_misuse_is_found_and_the_run_goes_on() {
        let findings = Findings::default();
        let mut memory = Memory::default();
        memory.set_findings(findings.clone());
        let site = |instruction| WriteSite {
            body: 0,
            block: 1,
            instruction,
        };
        // Each finding carries the bytes it reached and the block as it
        // stood, ended at the release before a repeated one.
        let found = |instruction, kind, access, ended_at: &[(usize, usize)]| Finding {
            body: 0,
            block: 1,
            instruction,
            kind,
            access: Some(access),
            object: Some(FoundObject::Block {
                root: Root::Heap(0),
                size: 4,
                extent: Some(4),
                family: None,
                allocated_at: None,
                ended_at: ended_at.iter().copied().collect(),
            }),
            witness: Witness::default(),
        };
        let block = at(Root::Heap(0), 0);
        memory.allocate(block.root(), Some(4), Some(0), None);
        memory.store_address(at(Root::Stack, -8), block, 8);
        memory.store_bytes(block, &[1, 2, 3, 4]);
        memory.set_writer(0, site(5));
        memory.store_bytes(at(block.root(), 3), &[5, 6]);
        assert_eq!(memory.refusal(), None);
        assert_eq!(
            memory.load(block, 4, None),
            Loaded::Bytes(smallvec![1, 2, 3, 5])
        );
        memory.set_writer(0, site(6));
        assert_eq!(
            memory.free(at(block.root(), 1), None, None),
            FreeOutcome::Interior { offset: 1 }
        );
        assert_eq!(
            memory.free(block, None, Some((2, 3))),
            FreeOutcome::Released
        );
        assert_eq!(
            memory.free(block, None, None),
            FreeOutcome::Ended {
                lifetime: Lifetime::Ended {
                    sites: BTreeSet::from([(2, 3)])
                }
            }
        );
        assert_eq!(
            memory.load(at(Root::Stack, -8), 8, None),
            Loaded::Address(block)
        );
        assert_eq!(memory.load(block, 1, None), Loaded::Unknown);
        assert_eq!(
            memory.access_finding(block, 1),
            Some(FindingKind::Ended(Ending::Every))
        );
        assert_eq!(memory.access_finding(block, 0), None);
        memory.allocate(Root::Heap(1), Some(4), Some(0), None);
        assert_eq!(memory.known_run(at(Root::Heap(1), 0), 4, None), [0; 4]);
        memory.escape_heap(Root::Heap(1));
        memory.invalidate_lifetimes();
        assert_eq!(
            memory.access_finding(at(Root::Heap(1), 0), 1),
            Some(FindingKind::Ended(Ending::Possibly))
        );
        assert_eq!(
            findings.all(),
            [
                found(
                    5,
                    FindingKind::PastExtent(ExtentSource::Allocator),
                    (at(Root::Heap(0), 3), 2),
                    &[]
                ),
                found(
                    6,
                    FindingKind::Release(ReleaseFault::Repeated(Ending::Every)),
                    (block, 0),
                    &[(2, 3)]
                ),
                found(
                    6,
                    FindingKind::Release(ReleaseFault::Interior),
                    (at(Root::Heap(0), 1), 0),
                    &[]
                ),
            ]
        );
    }

    /// Copying any symbolic stack-pointer piece into public storage publishes the stack.
    #[test]
    fn copied_pointer_fragments_expose_private_stack_storage() {
        for width in [1, 4, 8] {
            let mut memory = Memory::default();
            let slot = at(Root::Stack, -16);
            let buffer = at(Root::Stack, -32);
            memory.store_bytes(buffer, b"secret");
            memory.store_address(slot, buffer, 8);
            assert!(!memory.stack_escaped());
            memory.copy(at(Root::Symbol, 0x2000), slot, width, None, true);
            assert!(memory.stack_escaped());
            memory.clobber();
            assert!(memory.known_run(buffer, 6, None).is_empty());
        }
    }

    /// A string read stops at its terminator instead of requiring the whole
    /// limit, and counts the bytes it inspected whatever stopped it. A scan
    /// that reads its whole limit of known units and no terminator fills it.
    #[test]
    fn string_reads_stop_at_their_terminator() {
        let mut memory = Memory::default();
        let root = Root::Heap(0);
        memory.allocate(root, Some(4), None, None);
        memory.store_bytes(at(root, 0), b"abc\0");
        assert_eq!(
            memory.read_string(at(root, 0), StringUnit::Byte, 1 << 20, None),
            Ok(StringScan {
                string: Some(b"abc".to_vec()),
                inspected: 4,
                filled: false,
            })
        );
        assert_eq!(
            memory.string_length(at(root, 0), StringUnit::Byte, 2, None),
            Ok(StringScan {
                string: None,
                inspected: 2,
                filled: true,
            }),
            "two known units and no terminator fill a limit of two"
        );
        memory.store_bytes(at(root, 3), b"d");
        // Past the block nothing is known: the scan reads its fifth byte as
        // unknown, where the program reads past the block.
        assert_eq!(
            memory.read_string(at(root, 0), StringUnit::Byte, 1 << 20, None),
            Ok(StringScan {
                string: None,
                inspected: 5,
                filled: false,
            })
        );
        memory.store_unknown(at(root, 2), 1);
        assert_eq!(
            memory.read_string(at(root, 0), StringUnit::Byte, 1 << 20, None),
            Ok(StringScan {
                string: None,
                inspected: 3,
                filled: false,
            })
        );
    }

    /// Stack and opaque spans normalize bytes across the signed coordinate boundary.
    #[test]
    fn relative_spans_obey_the_same_modulus_as_scalar_arithmetic() {
        for root in [Root::Stack, Root::StackFrame(1), opaque(2)] {
            let mut memory = Memory::default();
            let start = Address::new(root, 126, PointerSize::Bit8);
            memory.store_bytes(start, &[1, 2, 3, 4]);
            for (offset, expected) in [(126, 1), (127, 2), (-128, 3), (-127, 4)] {
                assert_eq!(
                    memory.load(Address::new(root, offset, PointerSize::Bit8), 1, None),
                    Loaded::Bytes(smallvec![expected])
                );
            }
            memory.store_unknown(start, 4);
            assert!(memory.known_run(start, 4, None).is_empty());
            for offset in [126, 127, -128, -127] {
                assert_eq!(
                    memory.load(Address::new(root, offset, PointerSize::Bit8), 1, None),
                    Loaded::Unknown
                );
            }
        }
        let mut memory = Memory::default();
        let root = Root::Heap(0);
        memory.allocate(root, Some(u64::MAX), Some(0), None);
        let high = Address::new(root, -2, PointerSize::Bit64);
        assert_eq!(memory.load(high, 1, None), Loaded::Bytes(smallvec![0]));
        memory.store_unknown(high, 1);
        assert_eq!(memory.load(high, 1, None), Loaded::Unknown);
        assert_eq!(memory.access_refusal(high, 2), None);
        assert_eq!(
            memory.access_finding(high, 2),
            Some(FindingKind::PastExtent(ExtentSource::Allocator))
        );
    }

    /// Partial loads and joins retain provenance even when exact pointer identity is lost.
    #[test]
    fn incomplete_and_joined_pointer_pieces_remain_stack_derived() {
        let mut left = Memory::default();
        let slot = at(Root::Stack, -16);
        left.store_address(slot, at(Root::Stack, -32), 8);
        left.store_unknown(slot, 1);
        assert_eq!(left.load(slot, 8, None), Loaded::StackDerived);
        let mut right = Memory::default();
        right.store_address(slot, at(Root::Stack, -48), 8);
        let mut joined = left.join(&right, None, Span::join);
        assert_eq!(joined.load(slot, 8, None), Loaded::StackDerived);
        joined.copy(at(Root::Symbol, 0x2000), slot, 1, None, true);
        assert!(joined.stack_escaped());
        assert_eq!(
            joined.load(at(Root::Symbol, 0x2000), 1, None),
            Loaded::StackDerived
        );
    }

    /// Derived identities relate their own offsets but alias both public and private roots.
    #[test]
    fn named_stack_derivatives_keep_offsets_without_hiding_private_aliases() {
        let derived = Root::StackDerived {
            activation: 0,
            value: SsaVarId::from_index(7),
            run: 1,
        };
        let mut memory = Memory::default();
        memory.store_bytes(at(Root::Stack, -16), b"private");
        memory.store_bytes(at(derived, 0), b"aligned");
        memory.store_bytes(at(derived, 8), b"counter");
        assert_eq!(memory.known_run(at(derived, 0), 7, None), b"aligned");
        assert!(memory.known_run(at(Root::Stack, -16), 7, None).is_empty());
        memory.store_bytes(at(Root::Stack, -32), b"other");
        assert!(memory.known_run(at(derived, 0), 7, None).is_empty());
        assert!(memory.known_run(at(derived, 8), 7, None).is_empty());
        assert!(!memory.stack_escaped());
        memory.store_address(at(Root::Symbol, 0x2000), at(derived, 0), 8);
        assert!(memory.stack_escaped());
    }

    /// The alias-space matrix is independent of byte-map traversal and root order.
    #[test]
    fn root_invalidation_matches_the_private_and_escaped_alias_matrix() {
        // Columns and rows: image, numeric, private stack, public stack,
        // detached stack, heap, opaque, stack-derived.
        let private = [
            [false, true, false, false, false, false, true, true],
            [true, false, false, true, false, true, true, true],
            [false, false, false, false, false, false, false, true],
            [false, true, false, false, false, false, true, true],
            [false, false, false, false, false, false, false, true],
            [false, true, false, false, false, false, true, true],
            [true, true, false, true, false, true, false, true],
            [true, true, true, true, true, true, true, false],
        ];
        let escaped = [
            [false, true, false, false, false, false, true, true],
            [true, false, true, true, true, true, true, true],
            [false, true, false, false, false, false, true, true],
            [false, true, false, false, false, false, true, true],
            [false, true, false, false, false, false, true, true],
            [false, true, false, false, false, false, true, true],
            [true, true, true, true, true, true, false, true],
            [true, true, true, true, true, true, true, false],
        ];
        let derived = Root::StackDerived {
            activation: 0,
            value: SsaVarId::from_index(7),
            run: 1,
        };
        let roots = [
            Root::Symbol,
            Root::Number,
            Root::Stack,
            Root::Stack,
            Root::StackFrame(1),
            Root::Heap(0),
            opaque(1),
            derived,
        ];
        let stored_offsets = [0, 0, -8, 8, 0, 0, 0, 0];
        let write_offsets = [64, 64, -32, 0, 64, 16, 64, 64];
        for (escaped_stack, matrix) in [(false, private), (true, escaped)] {
            for (row, writer) in roots.iter().enumerate() {
                let mut memory = Memory::default();
                memory.allocate(Root::Heap(0), Some(32), None, None);
                if escaped_stack {
                    memory.escape_stack();
                }
                for (root, offset) in roots.iter().zip(stored_offsets) {
                    memory.cells.insert((*root, offset), Cell::Byte(55));
                }
                memory.store_bytes(at(*writer, write_offsets[row]), &[99]);
                for (column, (root, offset)) in roots.iter().zip(stored_offsets).enumerate() {
                    let expected = if matrix[row][column] {
                        Loaded::Unknown
                    } else {
                        Loaded::Bytes(smallvec![55])
                    };
                    assert_eq!(
                        memory.load(at(*root, offset), 1, None),
                        expected,
                        "escaped={escaped_stack} row={row} column={column}"
                    );
                }
            }
        }
    }

    /// A store under a root at an offset nothing knows forgets every byte
    /// under that root, at every offset, and of every other root just what a
    /// placed store under it forgets: a public one for the stack, which may
    /// lie at or above the entry pointer.
    #[test]
    fn a_store_within_a_root_forgets_that_root_and_its_aliases() {
        // Columns: image, numeric, private stack, public stack, detached
        // stack, heap, opaque, stack-derived. Rows: what a placed store under
        // each writer forgets of the other roots.
        let private = [
            [false, true, false, false, false, false, true, true],
            [true, false, false, true, false, true, true, true],
            [false, true, false, false, false, false, true, true],
            [false, false, false, false, false, false, false, true],
            [false, true, false, false, false, false, true, true],
            [true, true, false, true, false, true, false, true],
            [true, true, true, true, true, true, true, false],
        ];
        let escaped = [
            [false, true, false, false, false, false, true, true],
            [true, false, true, true, true, true, true, true],
            [false, true, false, false, false, false, true, true],
            [false, true, false, false, false, false, true, true],
            [false, true, false, false, false, false, true, true],
            [true, true, true, true, true, true, false, true],
            [true, true, true, true, true, true, true, false],
        ];
        let derived = Root::StackDerived {
            activation: 0,
            value: SsaVarId::from_index(7),
            run: 1,
        };
        let roots = [
            Root::Symbol,
            Root::Number,
            Root::Stack,
            Root::Stack,
            Root::StackFrame(1),
            Root::Heap(0),
            opaque(1),
            derived,
        ];
        let writers = [
            Root::Symbol,
            Root::Number,
            Root::Stack,
            Root::StackFrame(1),
            Root::Heap(0),
            opaque(1),
            derived,
        ];
        let stored_offsets = [0, 0, -8, 8, 0, 0, 0, 0];
        for (escaped_stack, matrix) in [(false, private), (true, escaped)] {
            for (row, writer) in writers.iter().enumerate() {
                let mut memory = Memory::default();
                memory.allocate(Root::Heap(0), Some(32), None, None);
                if escaped_stack {
                    memory.escape_stack();
                }
                for (root, offset) in roots.iter().zip(stored_offsets) {
                    memory.cells.insert((*root, offset), Cell::Byte(55));
                }
                memory.store_unknown_within(*writer);
                for (column, (root, offset)) in roots.iter().zip(stored_offsets).enumerate() {
                    let expected = if matrix[row][column] || root == writer {
                        Loaded::Unknown
                    } else {
                        Loaded::Bytes(smallvec![55])
                    };
                    assert_eq!(
                        memory.load(at(*root, offset), 1, None),
                        expected,
                        "escaped={escaped_stack} writer={writer:?} column={column}"
                    );
                }
            }
        }
    }

    /// **Paths that stored apart keep what both stored.** Two paths store
    /// different four-byte counters in one slot, and different pointers
    /// formed into one object in another: where they meet, the bytes are
    /// known on neither path's terms, but the counter is still one of the
    /// two numbers, their hull, and the pointer still one formed into the
    /// object. A path that wrote the slot through a pointer nothing places
    /// keeps neither. The oracle is what each path stored.
    #[test]
    fn paths_that_stored_apart_keep_what_both_stored() {
        let at = |offset| Address::new(Root::Stack, offset, PointerSize::Bit64);
        let object = Address::new(Root::Symbol, 0x3000, PointerSize::Bit64);
        let holder = Holder {
            activation: 0,
            value: SsaVarId::from_index(9),
        };
        let number = |value| Span::numbers(IntervalRange::constant(value));
        let stored = |count: u32, pointer: i64| {
            let mut memory = Memory::default();
            memory.store_bytes(at(-24), &count.to_le_bytes());
            if count > 0 {
                memory.keep_span(at(-24), 4, Some(number(i64::from(count))), holder);
            }
            memory.store_bytes(at(-16), &(0x3000 + pointer).to_le_bytes());
            memory.keep_formed(at(-16), 8, object);
            memory
        };
        let context = little(None);
        let mut joined = stored(0, 0).join(&stored(1, 4), Some(Numbers::new(&context)), Span::join);
        assert_eq!(joined.known_byte(at(-24)), None);
        assert_eq!(
            joined.load_span(at(-24), 4, holder),
            Some(Span::numbers(IntervalRange::new(Some(0), Some(1))))
        );
        assert_eq!(joined.formed(at(-16), 8), Some(object));

        let mut written = stored(1, 4);
        written.forget_backing(Root::Stack, -24, 1);
        let mut joined = stored(0, 0).join(&written, Some(Numbers::new(&context)), Span::join);
        assert_eq!(joined.load_span(at(-24), 4, holder), None);
    }

    /// **A value stored exactly is kept where memory holds it.** Paths that
    /// stored different values whole in one slot, keeping no span of
    /// either, meet at their hull, read as wide as they were stored: 1 and
    /// 256 in four bytes span 1 through 256, not what each byte could be,
    /// and so does a value whose bytes cross from one page of memory to the
    /// next. A third path meeting that hull with 3 widens it to 3. A write
    /// over part of the value leaves bytes no store wrote whole: met with a
    /// path still holding the value whole, its bytes read as wide (1 and
    /// 512 span 1 through 512); met with another such path, no value. Paths
    /// that met keep a value stored whole only as both stored it, whichever
    /// way round they meet: one that wrote the same bytes another way keeps
    /// none for the next meeting. A store through a pointer the run only
    /// names leaves no bytes memory holds: the memory is as it was. The
    /// oracle is what each path stored.
    #[test]
    fn a_value_stored_exactly_is_kept_where_memory_holds_it() {
        let holder = Holder {
            activation: 0,
            value: SsaVarId::from_index(9),
        };
        let context = little(None);
        let little = Some(Numbers::new(&context));
        let numbers = |low, high| Span::numbers(IntervalRange::new(Some(low), Some(high)));
        // Whether `span` holds the two numbers `low` and `high` alone.
        let pair = |span: Option<Span>, low: i64, high: i64| {
            span.and_then(|span| span.bounds()) == Some((low, high))
                && span
                    .and_then(|span| {
                        span.meet(&IntervalRange::new(low.checked_add(1), high.checked_sub(1)))
                    })
                    .is_none()
        };
        for offset in [-24, -130] {
            let slot = Address::new(Root::Stack, offset, PointerSize::Bit64);
            let stored = |value: u32| {
                let mut memory = Memory::default();
                memory.store_bytes(slot, &value.to_le_bytes());
                memory.keep_span(slot, 4, None, holder);
                memory
            };
            let mut joined = stored(1).join(&stored(256), little, Span::join);
            assert_eq!(joined.known_byte(slot), None);
            // The two numbers the paths stored, and none between them.
            assert!(pair(joined.load_span(slot, 4, holder), 1, 256));
            let mut third = joined.join(&stored(3), little, Span::join);
            assert_eq!(third.load_span(slot, 4, holder), Some(numbers(1, 256)));
            let mut again = stored(1).join(&stored(2), little, Span::join);
            let mut widened = again.join(&stored(3), little, Span::join);
            assert_eq!(again.load_span(slot, 4, holder), Some(numbers(1, 2)));
            assert_eq!(widened.load_span(slot, 4, holder), Some(numbers(1, 3)));

            let overwritten = |value: u32, byte: u8| {
                let mut memory = stored(value);
                memory.store_bytes(slot.moved(1, PointerSize::Bit64).unwrap_or(slot), &[byte]);
                memory
            };
            let mut one = stored(1).join(&overwritten(256, 2), little, Span::join);
            assert!(pair(one.load_span(slot, 4, holder), 1, 512));
            let mut neither = overwritten(1, 3).join(&overwritten(256, 2), little, Span::join);
            assert_eq!(neither.load_span(slot, 4, holder), None);

            let bytes = |value: u32| {
                let mut memory = Memory::default();
                memory.store_bytes(slot, &value.to_le_bytes());
                memory
            };
            let beside = slot.moved(-8, PointerSize::Bit64).unwrap_or(slot);
            for apart in [None, Some((7, 9))] {
                let marked = |mut memory: Memory, byte: Option<u8>| {
                    if let Some(byte) = byte {
                        memory.store_bytes(beside, &[byte]);
                    }
                    memory
                };
                let (whole, written) = (
                    marked(stored(1), apart.map(|(left, _)| left)),
                    marked(bytes(1), apart.map(|(_, right)| right)),
                );
                for (left, right) in [(&whole, &written), (&written, &whole)] {
                    let met = left.join(right, little, Span::join);
                    let mut then = met.join(&bytes(2), little, Span::join);
                    assert_eq!(then.load_span(slot, 4, holder), None);
                }
            }
        }
        let named = Address::new(
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(4),
                run: 1,
            },
            0,
            PointerSize::Bit64,
        );
        let before = Memory::default();
        let mut after = before.clone();
        after.keep_span(named, 1, None, holder);
        assert_eq!(after, before);
    }

    /// A copy over a stored pointer replaces it, as a store does: the object
    /// the old pointer was formed into is no longer what the span holds, so
    /// a load of the span finds none, whichever order the copy runs in.
    #[test]
    fn a_copy_forgets_the_object_its_destination_pointer_was_formed_into() {
        for buffered in [false, true] {
            let mut memory = Memory::default();
            let slot = at(Root::Stack, -16);
            memory.store_address(slot, at(Root::Symbol, 0x2000), 8);
            memory.keep_formed(slot, 8, at(Root::Symbol, 0x2000));
            assert_eq!(memory.formed(slot, 8), Some(at(Root::Symbol, 0x2000)));
            memory.store_bytes(at(Root::Stack, -32), &[7; 8]);
            assert!(memory.copy(slot, at(Root::Stack, -32), 8, None, buffered));
            assert_eq!(memory.formed(slot, 8), None, "buffered={buffered}");
        }
    }

    /// Copy coordinates require the same target width even for a zero-byte copy.
    #[test]
    fn copy_rejects_mixed_target_widths() {
        let mut memory = Memory::default();
        memory.copy(
            Address::new(Root::Stack, -1, PointerSize::Bit32),
            Address::new(Root::Symbol, 0, PointerSize::Bit64),
            0,
            None,
            true,
        );
        assert_eq!(memory.refusal(), Some(MemoryRefusal::AddressRange));
    }

    /// **A span refused whole is refused before the first byte of its
    /// encoding is fetched; one running past its block lands.** A store of
    /// two bytes from the last of a 128-bit space wraps it, and reads none of
    /// its bytes.
    /// Seventeen bytes into a 16-byte block are an access past its extent,
    /// which the program makes: all are read, and the block holds the
    /// sixteen within it.
    #[test]
    fn encoded_stores_check_the_whole_span_before_reading() {
        let reads = Counter::new(0);
        let encoding = |count: usize| {
            (0..count).map(|_| {
                reads.set(reads.get() + 1);
                0x5a
            })
        };
        let mut memory = Memory::default();
        memory.store_encoded(
            Address::new(Root::Symbol, -1, PointerSize::Bit128),
            encoding(2),
        );
        assert_eq!(reads.get(), 0);
        assert_eq!(memory.refusal(), Some(MemoryRefusal::AddressRange));

        let mut memory = Memory::default();
        memory.allocate(Root::Heap(0), Some(16), Some(0), None);
        memory.store_encoded(at(Root::Heap(0), 0), encoding(17));
        assert_eq!(reads.get(), 17);
        assert_eq!(memory.refusal(), None);
        assert_eq!(memory.known_run(at(Root::Heap(0), 0), 16, None), [0x5a; 16]);
        assert_eq!(
            memory.access_finding(at(Root::Heap(0), 0), 17),
            Some(FindingKind::PastExtent(ExtentSource::Allocator))
        );
    }

    /// Repeated encodings keep an exact remaining length, including an incomplete last element.
    #[test]
    fn repeated_patterns_are_exact_and_bounded() {
        let expected = [0x12, 0, 0xfe, 0x12, 0, 0xfe, 0x12, 0, 0xfe, 0x12, 0];
        let mut bytes = PatternBytes {
            pattern: &[0x12, 0, 0xfe],
            offset: 0,
            remaining: expected.len(),
        };
        for (index, byte) in expected.iter().enumerate() {
            assert_eq!(bytes.len(), expected.len() - index);
            assert_eq!(bytes.next(), Some(*byte));
        }
        assert_eq!(bytes.len(), 0);
        assert_eq!(bytes.next(), None);
        assert_eq!(bytes.next(), None);
        let mut memory = Memory::default();
        let address = at(Root::Stack, -32);
        memory.store_pattern(address, &[0x12, 0, 0xfe], expected.len());
        assert_eq!(memory.known_run(address, expected.len(), None), expected);
        memory.store_pattern(address, &[], 1);
        assert_eq!(memory.load(address, 1, None), Loaded::Unknown);
        assert_eq!(
            memory.known_run(address.moved(1, PointerSize::Bit64).unwrap(), 10, None),
            expected[1..]
        );
    }

    #[test]
    fn disjoint_numeric_stores_preserve_public_stack_and_image_bindings() {
        let mut memory = Memory::default();
        memory.set_disjoint_numeric(iter::once(0x5000..0x5008).collect(), PointerSize::Bit64);
        let stack = Address::new(Root::Stack, 0, PointerSize::Bit64);
        let symbol = Address::new(Root::Symbol, 0x2000, PointerSize::Bit64);
        let numeric = Address::new(Root::Number, 0x5000, PointerSize::Bit64);
        memory.store_bytes(stack, &[42]);
        memory.store_bytes(numeric, &[3]);
        assert_eq!(memory.known_byte(stack), Some(42));
        assert!(memory.initial_image_binding(symbol, 1));
        memory.store_bytes(symbol, &[11]);
        assert_eq!(memory.known_byte(numeric), Some(3));
        let unmapped = Address::new(Root::Number, 0x5010, PointerSize::Bit64);
        memory.store_bytes(unmapped, &[9]);
        assert_eq!(memory.known_byte(stack), None);
        assert!(!memory.initial_image_binding(symbol, 1));
        memory.clobber();
        assert_eq!(memory.known_byte(numeric), None);
    }

    /// Makes explicit cells, symbolic fragments and lazy heap intervals independently.
    fn copy_fixture(count: usize, intervals: usize) -> Memory {
        let mut memory = Memory {
            stack_escaped: true,
            refusal: Some(MemoryRefusal::BlockLayout),
            ..Memory::default()
        };
        for index in 0..count {
            let cell = match index % 3 {
                0 => Cell::Byte(index as u8),
                1 => Cell::StackBits,
                _ => Cell::Piece {
                    address: Address::new(Root::StackFrame(7), -16, PointerSize::Bit32),
                    index: (index % 4) as u8,
                    width: 4,
                },
            };
            memory.cells.insert((Root::Stack, index as i64), cell);
        }
        memory.objects.insert(
            Root::Heap(3),
            Object {
                size: 16384,
                extent: Some(16384),
                family: Some(AllocatorFamily(5)),
                heap: None,
                site: None,
                lifetime: Lifetime::Live,
                initial: Some(0),
                unknown: (0..intervals)
                    .map(|index| (index * 2) as u64..(index * 2 + 1) as u64)
                    .collect(),
                escaped: false,
                alignment: None,
            },
        );
        memory
    }

    /// Snapshots share cells while independently copied interval metadata compares exactly.
    #[test]
    fn memory_copies_share_cells_and_preserve_interval_metadata() {
        for (cells, intervals) in [(4096, 0), (0, 4096), (4096, 4096)] {
            let memory = copy_fixture(cells, intervals);
            let original = copy_fixture(cells, intervals);
            let copied = memory.clone();
            assert!(copied.cells.shares(&memory.cells));
            assert_eq!(copied, original);
            assert_eq!(memory, original);

            assert!(memory.eq(&original));
        }
    }

    /// Equal counts do not hide a different interval, object, provenance or refusal.
    #[test]
    fn memory_agreement_compares_semantic_metadata_and_map_contents() {
        let original = copy_fixture(8, 4);
        for field in 0..9 {
            let mut changed = original.clone();
            match field {
                0 => changed.stack_escaped = false,
                1 => changed.refusal = None,
                2 => {
                    changed.cells.insert((Root::Stack, 1), Cell::Byte(3));
                }
                3 => changed.objects.get_mut(&Root::Heap(3)).unwrap().size = 16383,
                4 => changed.objects.get_mut(&Root::Heap(3)).unwrap().initial = Some(1),
                7 => changed.objects.get_mut(&Root::Heap(3)).unwrap().family = None,
                8 => changed.objects.get_mut(&Root::Heap(3)).unwrap().extent = None,
                5 => {
                    changed
                        .objects
                        .get_mut(&Root::Heap(3))
                        .unwrap()
                        .unknown
                        .insert(0..2);
                }
                _ => {
                    let object = changed.objects.remove(&Root::Heap(3)).unwrap();
                    changed.objects.insert(Root::Heap(4), object);
                }
            }
            assert_ne!(original, changed, "field {field}");
        }
    }

    /// Sharing explicit cells does not prove agreement of lifetime, backing or escape rules.
    #[test]
    fn shared_cell_joins_still_meet_all_memory_contracts() {
        let heap = Root::Heap(4);
        let mut left = Memory::default();
        left.allocate(heap, Some(8), Some(0), None);
        left.store_bytes(at(heap, 0), &[0x11]);
        let mut right = left.clone();
        right.objects.get_mut(&heap).unwrap().size = 4;
        right.objects.get_mut(&heap).unwrap().extent = Some(4);
        right.objects.get_mut(&heap).unwrap().initial = Some(1);
        right.stack_escaped = true;
        right.refusal = Some(MemoryRefusal::AddressRange);
        assert!(left.cells.shares(&right.cells));
        for joined in [
            left.join(&right, None, Span::join),
            right.join(&left, None, Span::join),
        ] {
            assert_eq!(
                joined.load(at(heap, 0), 1, None),
                Loaded::Bytes(smallvec![0x11])
            );
            assert_eq!(joined.load(at(heap, 1), 1, None), Loaded::Unknown);
            // Past the four bytes one path holds is inside the other's eight,
            // so only past the eight is past the block on every path.
            assert_eq!(joined.access_finding(at(heap, 4), 1), None);
            assert_eq!(
                joined.access_finding(at(heap, 8), 1),
                Some(FindingKind::PastExtent(ExtentSource::Allocator))
            );
            assert_eq!(joined.refusal(), Some(MemoryRefusal::AddressRange));
            assert!(joined.stack_escaped());
        }
        right.objects.remove(&heap);
        let joined = left.join(&right, None, Span::join);
        assert_eq!(joined.load(at(heap, 0), 1, None), Loaded::Unknown);
        assert_eq!(joined.access_finding(at(heap, 0), 1), None);
    }

    /// A conflicting byte does not require rebuilding every untouched byte of a decoded buffer.
    #[test]
    fn conflicting_memory_joins_reuse_unmodified_pages_with_bounded_copies() {
        let address = at(Root::Stack, -8192);
        let last = at(Root::Stack, -1);
        let mut left = Memory::default();
        left.store_bytes(address, &[0x5a; 8192]);
        let mut right = left.clone();
        right.store_bytes(last, &[0x11]);

        let joined = left.join(&right, None, Span::join);

        assert_eq!(joined.known_run(address, 8192, None), vec![0x5a; 8191]);
        assert_eq!(joined.load(last, 1, None), Loaded::Unknown);
        assert_eq!(left.load(last, 1, None), Loaded::Bytes(smallvec![0x5a]));
        assert_eq!(right.load(last, 1, None), Loaded::Bytes(smallvec![0x11]));
    }

    /// A shared page survives only inside the common live extent, including high unsigned offsets.
    #[test]
    fn shared_pages_do_not_preserve_cells_outside_the_joined_heap_extent() {
        let root = Root::Heap(3);
        for (offset, size, joined_size, count, retained) in [
            (0, 1024, 128, 256usize, 128usize),
            (-129, u64::MAX, u64::MAX - 64, 128, 64),
        ] {
            let address = at(root, offset);
            let mut left = Memory::default();
            left.allocate(root, Some(size), None, None);
            left.store_bytes(address, &vec![0x42; count]);
            let mut right = left.clone();
            right.objects.get_mut(&root).unwrap().size = joined_size;
            for joined in [
                left.join(&right, None, Span::join),
                right.join(&left, None, Span::join),
            ] {
                assert_eq!(joined.known_run(address, count, None), vec![0x42; retained]);
                let explicit: Vec<_> = joined
                    .held_runs(root)
                    .into_iter()
                    .flat_map(|(_, bytes)| bytes)
                    .collect();
                assert_eq!(explicit, vec![0x42; retained]);
            }
            assert_eq!(left.known_run(address, count, None), vec![0x42; count]);
            right.objects.remove(&root);
            let joined = left.join(&right, None, Span::join);
            assert!(joined.held_runs(root).is_empty());
            assert_eq!(joined.access_finding(address, 1), None);
        }
    }

    /// Invalid reverse spans and malformed elements refuse before the destination changes.
    #[test]
    fn streamed_block_spans_refuse_wrap_and_invalid_layout_before_writes() {
        for pointer_size in [
            PointerSize::Bit16,
            PointerSize::Bit32,
            PointerSize::Bit64,
            PointerSize::Bit128,
        ] {
            for root in [Root::Number, Root::Stack] {
                let minimum = if root == Root::Number {
                    0
                } else {
                    i64::MIN >> 64u32.saturating_sub(pointer_size.bits())
                };
                let valid = Address::new(root, 128, pointer_size);
                let too_low = Address::new(root, minimum + 1, pointer_size);
                for invalid_source in [false, true] {
                    let mut memory = Memory::default();
                    memory.store_bytes(valid, &[0x55; 16]);
                    memory.copy_ordered(
                        if invalid_source { valid } else { too_low },
                        if invalid_source { too_low } else { valid },
                        8,
                        None,
                        CopyOrder::Stream {
                            element_bytes: 2,
                            reverse: true,
                        },
                    );
                    assert_eq!(memory.refusal(), Some(MemoryRefusal::AddressRange));
                    assert_eq!(memory.known_run(valid, 16, None), [0x55; 16]);
                }
            }
        }
        for (width, len) in [(0, 8), (3, 8), (16, 8)] {
            let mut memory = Memory::default();
            let address = at(Root::Stack, -64);
            memory.store_bytes(address, &[0x77; 16]);
            memory.copy_ordered(
                address,
                address,
                len,
                None,
                CopyOrder::Stream {
                    element_bytes: width,
                    reverse: false,
                },
            );
            assert_eq!(memory.refusal(), Some(MemoryRefusal::BlockLayout));
            assert_eq!(memory.known_run(address, 16, None), [0x77; 16]);
        }
    }

    /// Stream copies retain whole pointer identities regardless of element partition or direction.
    #[test]
    fn streamed_block_copies_preserve_pointer_pieces_and_heap_admission() {
        for reverse in [false, true] {
            for width in [1, 2, 4, 8] {
                let mut memory = Memory::default();
                let source = at(Root::Stack, -192);
                let dest = at(Root::Stack, -128);
                let pointer = at(Root::Stack, -24);
                memory.store_address(source, pointer, 8);
                let delta = if reverse { 8 - width } else { 0 };
                memory.copy_ordered(
                    dest.moved(delta as i64, PointerSize::Bit64).unwrap(),
                    source.moved(delta as i64, PointerSize::Bit64).unwrap(),
                    8,
                    None,
                    CopyOrder::Stream {
                        element_bytes: width,
                        reverse,
                    },
                );
                assert_eq!(memory.refusal(), None);
                assert_eq!(memory.load(dest, 8, None), Loaded::Address(pointer));
            }
        }
        for live in [false, true] {
            let mut memory = Memory::default();
            let dest = at(Root::Stack, -64);
            let source = at(Root::Heap(1), 2);
            memory.store_bytes(dest, &[0x88; 8]);
            if live {
                memory.allocate(Root::Heap(1), Some(3), Some(0x11), None);
            }
            memory.copy_ordered(
                dest,
                source,
                4,
                None,
                CopyOrder::Stream {
                    element_bytes: 2,
                    reverse: false,
                },
            );
            // The copy is made: past the block, and from a block the path never
            // made, the source is unknown, and so is what the copy writes.
            assert_eq!(memory.refusal(), None);
            assert_eq!(
                memory.access_finding(source, 4),
                live.then_some(FindingKind::PastExtent(ExtentSource::Allocator))
            );
            assert_eq!(
                memory.known_run(dest.moved(4, PointerSize::Bit64).unwrap(), 4, None),
                [0x88; 4]
            );
            assert_eq!(memory.known_run(dest, 2, None).len(), usize::from(live));
        }
    }

    /// A readable live object need not have known contents; its ended lifetime admits no read.
    #[test]
    fn transfer_read_evidence_distinguishes_unknown_contents_and_lifetime() {
        for width in [1usize, 2, 16] {
            for reverse in [false, true] {
                for buffered in [false, true] {
                    let bytes = 3 * width;
                    let first_offset = if reverse && !buffered {
                        (bytes - width) as i64
                    } else {
                        0
                    };
                    let source = at(Root::Heap(1), first_offset);
                    let destination = at(Root::Stack, -128 + first_offset);
                    let low_destination = at(Root::Stack, -128);
                    let order = if buffered {
                        CopyOrder::Snapshot
                    } else {
                        CopyOrder::Stream {
                            element_bytes: width,
                            reverse,
                        }
                    };
                    let mut memory = Memory::default();
                    memory.allocate(Root::Heap(1), Some(bytes as u64), None, None);
                    memory.store_bytes(low_destination, &vec![0xaa; bytes]);
                    assert!(memory.copy_ordered(destination, source, bytes as i64, None, order));
                    assert_eq!(memory.refusal(), None);
                    assert_eq!(memory.load(low_destination, bytes, None), Loaded::Unknown);
                    assert_eq!(
                        memory.free(at(Root::Heap(1), 0), None, None),
                        FreeOutcome::Released
                    );
                    memory.store_bytes(low_destination, &vec![0xbb; bytes]);
                    // A copy out of the ended block is made, and finds it ended:
                    // what it writes is unknown.
                    assert!(!memory.copy_ordered(destination, source, bytes as i64, None, order));
                    assert_eq!(memory.refusal(), None);
                    assert_eq!(
                        memory.access_finding(source, 1),
                        Some(FindingKind::Ended(Ending::Every))
                    );
                    assert!(memory.known_run(low_destination, bytes, None).is_empty());
                }
            }
        }
        for root in [Root::Symbol, Root::Number, Root::Stack] {
            let mut memory = Memory::default();
            let destination = at(Root::Stack, -128);
            let source = at(root, if root == Root::Stack { -64 } else { 0x3000 });
            memory.store_bytes(destination, &[0xaa; 4]);
            assert!(!memory.copy(destination, source, 4, None, true));
            assert_eq!(memory.refusal(), None);
            assert_eq!(memory.load(destination, 4, None), Loaded::Unknown);
        }
    }

    /// Copying image bytes preserves independent heap objects.
    #[test]
    fn copy_preserves_independent_heap_objects() {
        let used = |roots: u32| {
            let mut memory = Memory::default();
            for heap in 0..roots {
                memory.allocate(Root::Heap(heap), Some(1), None, None);
                memory.store_bytes(at(Root::Heap(heap), 0), &[1]);
            }
            assert_eq!(memory.known_run(at(Root::Heap(roots - 1), 0), 1, None), [1]);
            memory.store_bytes(at(Root::Symbol, 0x1_0000), &[0x5a; 4096]);

            memory.copy_ordered(
                at(Root::Symbol, 0x2_0000),
                at(Root::Symbol, 0x1_0000),
                4096,
                None,
                CopyOrder::Stream {
                    element_bytes: 1,
                    reverse: false,
                },
            );

            assert_eq!(
                memory.known_run(at(Root::Symbol, 0x2_0000), 4096, None),
                [0x5a; 4096]
            );
            assert_eq!(memory.known_run(at(Root::Heap(roots - 1), 0), 1, None), [1]);
        };
        used(1);
        used(256);
    }

    /// A pointer the copy itself carries into named memory escapes the stack
    /// part-way through, and from then on its stores may reach private stack
    /// bytes: those are forgotten exactly as a byte-by-byte copy forgets them.
    #[test]
    fn copy_escaping_the_stack_forgets_private_stack_aliases() {
        let mut memory = Memory::default();
        let private = at(Root::Stack, -8);
        memory.store_bytes(private, &[0xaa]);
        memory.store_bytes(at(Root::Stack, -80), &[0x11; 8]);
        memory.store_address(at(Root::Stack, -72), private, 8);
        assert!(!memory.stack_escaped());
        assert_eq!(memory.known_run(private, 1, None), [0xaa]);
        let dest = at(Root::Number, 0x5000);
        memory.copy_ordered(
            dest,
            at(Root::Stack, -80),
            16,
            None,
            CopyOrder::Stream {
                element_bytes: 1,
                reverse: false,
            },
        );
        assert!(memory.stack_escaped());
        assert_eq!(memory.known_run(dest, 8, None), [0x11; 8]);
        assert!(memory.known_run(private, 1, None).is_empty());
    }

    /// An image that notes every address it is asked about, as a host
    /// recording what a run read does: a run of code asked about as the
    /// bytes it reads and the one it stops at.
    struct Asking<'a> {
        /// The image answering.
        image: &'a dyn ImageData,
        /// Every address asked about.
        asked: Mutex<BTreeSet<u64>>,
    }

    impl Asking<'_> {
        /// Notes the `len` addresses from `address`.
        fn ask(&self, address: u64, len: usize) {
            if let Ok(mut asked) = self.asked.lock() {
                asked.extend((0..len as u64).map(|index| address.wrapping_add(index)));
            }
        }

        /// Every address asked about.
        fn asked(&self) -> Vec<u64> {
            self.asked
                .lock()
                .map(|asked| asked.iter().copied().collect())
                .unwrap_or_default()
        }
    }

    impl ImageData for Asking<'_> {
        fn endianness(&self) -> Endianness {
            self.image.endianness()
        }

        fn region(&self, address: u64) -> Option<ImageRegion> {
            self.ask(address, 1);
            self.image.region(address)
        }

        fn bytes(&self, address: u64, len: usize) -> Option<Cow<'_, [u8]>> {
            self.ask(address, len);
            self.image.bytes(address, len)
        }

        fn instruction_bytes(&self, address: u64, len: usize) -> Option<&[u8]> {
            self.ask(address, len);
            self.image.instruction_bytes(address, len)
        }

        fn instruction_run(&self, address: u64, len: usize) -> InstructionRun<'_> {
            let run = self.image.instruction_run(address, len);
            self.ask(address, run.bytes.len().saturating_add(1).min(len));
            run
        }

        fn read_only_run(&self, address: u64, len: usize) -> Cow<'_, [u8]> {
            let bytes = self.image.read_only_run(address, len);
            self.ask(address, bytes.len().saturating_add(1).min(len));
            bytes
        }
    }

    /// A host stating, at one address of its code, a region that ends where
    /// it starts.
    struct Empty<'a> {
        /// The code and data beneath.
        image: &'a BytesImage,
        /// Where the empty region is stated.
        at: u64,
    }

    impl ImageData for Empty<'_> {
        fn endianness(&self) -> Endianness {
            self.image.endianness()
        }

        fn region(&self, address: u64) -> Option<ImageRegion> {
            (address == self.at)
                .then_some(ImageRegion {
                    start: address,
                    end: address,
                    mutability: Mutability::ReadOnly,
                })
                .or_else(|| self.image.region(address))
        }

        fn bytes(&self, address: u64, len: usize) -> Option<Cow<'_, [u8]>> {
            self.image.bytes(address, len)
        }

        fn instruction_bytes(&self, address: u64, len: usize) -> Option<&[u8]> {
            self.image.instruction_bytes(address, len)
        }
    }

    /// **A run stopping at a region that ends where it starts reads on a
    /// byte at a time.** A host states an empty region in the middle of its
    /// code: a known run from every address before it ends, and reads what
    /// reading one byte after another reads.
    #[test]
    fn a_run_stopping_at_an_empty_region_reads_on() {
        let code = BytesImage::new().with_instruction_bytes(0x300, vec![0x90_u8; 32]);
        let image = Empty {
            image: &code,
            at: 0x308,
        };
        let memory = Memory::default();
        for start in 0x300..0x310_i64 {
            let address = Address::new(Root::Symbol, start, PointerSize::Bit64);
            let mut cursor = memory.cells.cursor();
            let expected: Vec<u8> = (0..24)
                .map_while(|index| memory.byte_at(&mut cursor, address, index, Some(&image)))
                .collect();
            assert_eq!(
                memory.known_run(address, 24, Some(&image)),
                expected,
                "{start:#x}"
            );
        }
    }

    /// **Known bytes read in runs are what reading them a byte at a time
    /// reads, asked about alike.** Memories holding random bytes, pointer
    /// pieces and unknown bytes over an image of code, read-only data and
    /// writable data, some of it mapped over and some written, the writes
    /// sometimes unplaced, and some backed by an object of their own: read
    /// at random places and lengths, a known run
    /// and a run within an allowance read what reading
    /// ([`Memory::byte_at`]) one byte after another reads, the oracle, and
    /// ask an image noting what it is asked about of the same addresses.
    #[test]
    fn known_runs_read_and_ask_what_bytes_read_one_at_a_time() {
        let base = BytesImage::new()
            .with_span(
                0x100,
                (0..=255_u8).collect::<Vec<_>>(),
                Mutability::ReadOnly,
            )
            .with_span(0x200, vec![7_u8; 64], Mutability::Writable)
            .with_instruction_bytes(
                0x300,
                (0..300).map(|byte| (byte % 251) as u8).collect::<Vec<_>>(),
            )
            .with_instruction_bytes(0x1c0, vec![0xcc; 80]);
        let seed = Counter::new(0x2545_f491_4f6c_dd1d_u64);
        let next = |bound: u64| {
            let mut state = seed.get();
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            seed.set(state);
            state % bound
        };
        let place =
            |offset: u64| Address::new(Root::Symbol, offset.cast_signed(), PointerSize::Bit64);
        let mut runs = 0;
        for trial in 0..300 {
            let mut memory = Memory::default();
            for _ in 0..next(12) {
                let address = place(0xc0 + next(0x2c0));
                match next(6) {
                    0 | 1 => {
                        let bytes: Vec<u8> = (0..1 + next(24)).map(|_| next(256) as u8).collect();
                        memory.store_bytes(address, &bytes);
                    }
                    2 => memory.store_address(address, place(0x40), 8),
                    3 => memory.store_unknown(address, 1 + next(16) as usize),
                    4 => {
                        let start = address.offset();
                        memory.remapped.replace(
                            start,
                            start.saturating_add(1 + next(40) as i64),
                            next(2) == 0,
                        );
                    }
                    _ => memory.image_origins.write(address, 1 + next(30) as usize),
                }
            }
            if next(10) == 0 {
                memory.image_origins.clobber();
            }
            if next(8) == 0 {
                memory.allocate(Root::Symbol, Some(0x380), Some(0x5a), None);
            }
            for _ in 0..30 {
                let address = place(0xa0 + next(0x2f0));
                let len = next(400) as usize;
                let (one, many) = (
                    Asking {
                        image: &base,
                        asked: Mutex::default(),
                    },
                    Asking {
                        image: &base,
                        asked: Mutex::default(),
                    },
                );
                let mut cursor = memory.cells.cursor();
                let expected: Vec<u8> = (0..len)
                    .map_while(|index| memory.byte_at(&mut cursor, address, index, Some(&one)))
                    .collect();
                let case = format!("trial {trial} {address:?} {len}");
                assert_eq!(
                    memory.known_run(address, len, Some(&many)),
                    expected,
                    "{case}"
                );
                assert_eq!(many.asked(), one.asked(), "{case}");
                runs += usize::from(expected.len() > 1);
                let maximum = next(400) as usize;
                let (one, many) = (
                    Asking {
                        image: &base,
                        asked: Mutex::default(),
                    },
                    Asking {
                        image: &base,
                        asked: Mutex::default(),
                    },
                );
                let mut cursor = memory.cells.cursor();
                let mut within = Vec::new();
                let mut over = false;
                for index in 0..len {
                    let Some(byte) = memory.byte_at(&mut cursor, address, index, Some(&one)) else {
                        break;
                    };
                    if within.len() >= maximum {
                        over = true;
                        break;
                    }
                    within.push(byte);
                }
                assert_eq!(
                    memory.known_run_within(address, len, maximum, Some(&many)),
                    (!over).then_some(within),
                    "{case} {maximum}"
                );
                assert_eq!(many.asked(), one.asked(), "{case} {maximum}");
            }
        }
        assert!(runs > 1000, "{runs} runs");
    }
}

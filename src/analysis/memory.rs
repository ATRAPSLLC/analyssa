//! Memory SSA (MSSA) for tracking versioned memory locations.
//!
//! This module extends SSA to track state stored in fields, arrays, and heap locations.
//! Memory SSA is essential for precise analysis of obfuscated code that stores state
//! in memory rather than local variables, and for field-based state machines in
//! control flow flattening.
//!
//! # Architecture
//!
//! Memory SSA builds on top of traditional SSA by adding:
//!
//! 1. **Memory Locations**: Abstract representation of memory (fields, arrays, pointers)
//! 2. **Memory Versioning**: Each store creates a new version, each load reads a version
//! 3. **Memory Phi Nodes**: At control flow merges, memory versions are merged
//!
//! ```text
//! Traditional SSA:           Memory SSA:
//!
//!   v1 = x                     v1 = x
//!   obj.field = v1             mem[obj.field]₁ = v1
//!   ...                        ...
//!   v2 = obj.field             v2 = mem[obj.field]₁
//! ```
//!
//! # Construction Algorithm (three-phase)
//!
//! **Phase 1: Operation Identification** (O(N)):
//! Scan all instructions to classify memory operations (LoadField, StoreField,
//! LoadStaticField, StoreStaticField, LoadElement, StoreElement, LoadIndirect,
//! StoreIndirect). Each operation is recorded with its location and block/instr position.
//!
//! **Phases 2 and 3: Phi placement and renaming**, by the construction every
//! SSA construction of the crate shares (`ir::function::reaching`), each
//! location a key defined in every block that clobbers it:
//! 1. Memory phis go at the iterated dominance frontier of each location's
//!    defining blocks, over every edge a throw's included, and at each
//!    handler entry a block that throws to it defines the location in
//! 2. One walk of the dominator forest records each location's version at
//!    every block's entry and exit, and defines a new version for every
//!    location each operation clobbers
//! 3. A phi takes the version each predecessor's transfer exits with, and
//!    from each block that throws to it the version the block was entered
//!    with and each it defines: a throw may come before or after any store
//! 4. A handler whose protected region is not known gives every location a
//!    store or merge defined a fresh version standing for "unknown"
//!
//! Instruction-point queries index existing definitions on first use. The
//! location/version traversal already orders each block's records, so the
//! bounded index needs no sort. Subsequent queries allocate nothing and use
//! binary search; block-boundary consumers build no instruction index.
//!
//! # Memory Location Hierarchy
//!
//! Memory locations form a hierarchy for alias analysis:
//!
//! ```text
//! Unknown (may alias anything)
//!   ├── StaticField(token)      - Specific static field
//!   ├── InstanceField(obj, token) - Specific instance field
//!   ├── ArrayElement(arr, idx)   - Specific array element
//!   │     ├── ArrayElement(arr, Constant(i)) - Known index
//!   │     └── ArrayElement(arr, Variable(v)) - Unknown index (may alias)
//!   └── Indirect{base,index,offset,size} - Decoded pointer dereference
//!         ├── same base    - compare bit extents (disjoint offsets don't alias)
//!         └── other base   - may alias (needs points-to to separate)
//! ```
//!
//! # Alias Analysis
//!
//! The `may_alias` and `must_alias` methods on `MemoryLocation` provide
//! location-based alias analysis:
//!
//! | Location A | Location B | may_alias | must_alias |
//! |------------|------------|-----------|------------|
//! | StaticField(f1) | StaticField(f2) | f1 == f2 | f1 == f2 |
//! | InstanceField(o1, f1) | InstanceField(o2, f2) | o1==o2 && f1==f2 | o1==o2 && f1==f2 |
//! | ArrayElement(a1, i1) | ArrayElement(a2, i2) | a1==a2 && i1.may_overlap(i2) | a1==a2 && i1.must_equal(i2) |
//! | Indirect(a) | Indirect(b) | see below | see below |
//! | Unknown | Anything | true | false |
//! | StaticField | InstanceField/ArrayElement | false | false |
//! | InstanceField | ArrayElement | false | false |
//!
//! An `Indirect` location is a *decoded* address - `base + index*stride +
//! offset` plus the access width - not the SSA id of the address operand. Two
//! of them off a common base compare by overlapping bit extent, so `[rbp-8]`
//! and `[rbp-16]` are provably disjoint; different bases conservatively
//! may-alias, since two SSA pointers can hold one address - except where
//! both bases are storage of their own: two different frame slots, and a
//! frame slot against a *stated* absolute address, which is a link-time or
//! program-stated address and so names no slot of the function being
//! analysed. An address the
//! program states as a number has the absolute base, so two image cells
//! compare by extent too, however their addresses were materialised. See
//! [`IndirectLocation`] for the full rationale, including why keying on the
//! address value id is both imprecise and unstable under GVN.
//!
//! # Regions
//!
//! A location lies in a [`MemoryRegion`]: the image's read-only data, its
//! writable data, the function's own frame, or anywhere else. The region is
//! what decides what a location holds when the function is entered, and one
//! rule decides everything built on it:
//!
//! > A load folds to a constant only if its region is provably unwritten on
//! > every path reaching it.
//!
//! A [read-only image](MemoryRegion::ImageReadOnly) cell gives that for free: a
//! write to it faults, so no execution continues past one, and nothing the
//! function does can have changed it. Such a location is never versioned by a
//! store or a barrier, and its one version is defined by
//! [`MemoryDefSite::Image`] - the image's bytes. Every other region's entry
//! version is [`MemoryDefSite::Entry`], which says nothing about what an
//! earlier function wrote. The regions come from the host through
//! [`AnalysisContext`]; without an image every location is
//! [`MemoryRegion::Unknown`] and nothing is read.
//!
//! # Usage
//!
//! ```rust
//! use analyssa::{
//!     analysis::{
//!         memory::{MemoryLocation, MemorySsa},
//!         AnalysisContext, SsaCfg,
//!     },
//!     ir::SsaVarId,
//!     testing,
//! };
//!
//! // A function that stores to `object.field1`, loads it back, then performs
//! // an indirect store and an atomic exchange.
//! let ssa = testing::memory_effect_fixture();
//! let cfg = SsaCfg::from_ssa(&ssa);
//! let mem_ssa = MemorySsa::build(&ssa, &AnalysisContext::new(testing::MACHINE));
//!
//! // The store and the load are attributed to the same memory location.
//! let object = SsaVarId::from_index(0);
//! let loc = MemoryLocation::InstanceField(object, 1);
//! assert!(mem_ssa.locations().contains(&loc));
//!
//! // Query the memory version entering and leaving a block. Every operation
//! // that may alias this location bumps its version, not just the ones naming
//! // it: the function's indirect store and atomic exchange both classify to
//! // `Unknown`, which may-aliases everything, so the field's version advances
//! // past them too. That is what makes a version comparison a valid test for
//! // "is the value I read here still intact".
//! assert_eq!(mem_ssa.version_at_entry(&loc, 0), Some(0));
//! assert_eq!(mem_ssa.version_at_exit(&loc, 0), Some(4));
//!
//! // A must-alias query holds for the identical location...
//! assert!(loc.must_alias(&loc));
//!
//! // ...but a distinct field of the same object does not alias it.
//! let other = MemoryLocation::InstanceField(object, 2);
//! assert!(!loc.may_alias(&other));
//! ```
//!
//! # References
//!
//! - Chow et al., "Effective Representation of Aliases and Indirect Memory
//!   Operations in SSA Form", CC 1996

use std::{
    borrow::Borrow,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU16,
    ops::Range,
    rc::Rc,
    sync::{Arc, OnceLock},
};

use log::warn;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    FunctionFacts,
    analysis::{
        address::{AddressBase, AddressWalk},
        bits::KnownBits,
        budget::{Budget, Exhaustion, Unfinished},
        cells::MemoryCells,
        cfg::SsaCfg,
        consts::Machine,
        context::AnalysisContext,
        frame::{EscapedFrom, FrameAnchors},
        image::{ImageData, Mutability},
        initializers::Initializers,
        pointsto::{self, Footprint, PointsTo},
        range::ValueRange,
        ranges::{self, GuardedRanges, ValueRanges},
    },
    bitset::BitSet,
    graph::GraphBase,
    interrupt::{Interrupt, Interrupted, Probe},
    ir::{
        function::{Asked, Graph, Scope, SsaFunction, Visitor},
        ops::{
            AccessMode, BlockReach, CallAccess, CallLocation, FrameOrigin, MemoryEffectLocation,
            PointeeExtent, SsaEffectKind, SsaEffects, SsaOp, SystemOpKind,
        },
        phi::PhiEdge,
        value::ConstValue,
        variable::SsaVarId,
    },
    pointer::PointerSize,
    target::Target,
};

/// Escaped memory's footprint, the one it has whatever the relation
/// ([`Footprint::ESCAPED`]), for an escaped location no access interned.
static ESCAPED_FOOTPRINT: Footprint = Footprint::ESCAPED;

/// Represents an abstract memory location.
///
/// Memory locations are used to track which memory is being accessed by
/// load/store operations. The granularity varies by location type:
///
/// - Static fields are precise (one location per field)
/// - Instance fields depend on object identity (may alias if objects may alias)
/// - Array elements depend on both array identity and index
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub enum MemoryLocation<T: Target> {
    /// Instance field access: `object.field`
    ///
    /// The `SsaVarId` identifies the object, and `T::FieldRef` identifies the field.
    /// Two instance field locations may alias if the objects may alias.
    InstanceField(SsaVarId, T::FieldRef),

    /// Static field access: `ClassName.field`
    ///
    /// Static fields are uniquely identified by their token. Two static field
    /// locations alias iff they have the same token.
    StaticField(T::FieldRef),

    /// Array element access: `array[index]`
    ///
    /// The `SsaVarId` identifies the array, and `ArrayIndex` identifies the index.
    /// Array element locations may alias based on array identity and index overlap.
    ArrayElement(SsaVarId, ArrayIndex),

    /// Indirect memory access through a pointer: `*(base + index*stride + offset)`
    ///
    /// Decoded from the address expression rather than keyed on the address
    /// value id - see [`IndirectLocation`] for why that distinction is
    /// load-bearing.
    Indirect(IndirectLocation),

    /// Unknown/escaped memory.
    ///
    /// Used when we can't determine the exact location (e.g., after a call
    /// that may modify memory, or for volatile accesses).
    Unknown,

    /// Any memory the program has let escape: every location but the
    /// function's own frame cells whose address it kept to itself.
    ///
    /// What a call that touches memory only through what it was handed, and
    /// carries its stack arguments as operands, reaches
    /// ([`CallLocation::Escaped`]). It
    /// may alias every location [`Self::Unknown`] does, except a frame cell
    /// whose address never left the function.
    Escaped,
}

impl<T: Target> MemoryLocation<T> {
    /// Returns the region this location lies in.
    ///
    /// # Arguments
    ///
    /// * `context` - The host's facts, for its image.
    /// * `entry_stack_pointer` - The value the host declared the stack pointer
    ///   at entry, when it declared one.
    #[must_use]
    pub fn region(
        &self,
        context: &AnalysisContext<'_>,
        entry_stack_pointer: Option<SsaVarId>,
    ) -> MemoryRegion {
        let Self::Indirect(cell) = self else {
            return MemoryRegion::Unknown;
        };
        if cell.base.is_slot() {
            return MemoryRegion::Frame;
        }
        if entry_stack_pointer.is_some_and(|sp| cell.base == AddressBase::Value(sp))
            && cell.index.is_none()
            && cell.address_space.is_none()
        {
            return MemoryRegion::Frame;
        }
        let Some(image) = context.image() else {
            return MemoryRegion::Unknown;
        };
        let Some((address, len)) = cell.image_extent(image, None) else {
            return MemoryRegion::Unknown;
        };
        match image.region(address) {
            Some(region) if region.covers(address, len) => match region.mutability {
                Mutability::ReadOnly => MemoryRegion::ImageReadOnly,
                Mutability::Writable => MemoryRegion::ImageWritable,
            },
            _ => MemoryRegion::Unknown,
        }
    }

    /// Returns the memory an access to this location may touch, as
    /// `relation` places it ([`Footprint`]): escaped memory for
    /// [`Escaped`](Self::Escaped), an indirect cell's
    /// ([`IndirectLocation::footprint`]), and anywhere for the rest.
    ///
    /// # Arguments
    ///
    /// * `relation` - The function's points-to relation.
    /// * `image` - The host's image, which places a stated address in it.
    #[must_use]
    pub fn footprint(&self, relation: &PointsTo, image: Option<&dyn ImageData>) -> Footprint {
        match self {
            Self::Escaped => Footprint::ESCAPED,
            Self::Indirect(cell) => cell.footprint(relation, image),
            Self::InstanceField(..)
            | Self::StaticField(_)
            | Self::ArrayElement(..)
            | Self::Unknown => Footprint::Anywhere,
        }
    }

    /// Returns the base object variable, if any.
    ///
    /// For instance fields and arrays, this is the object/array variable, and
    /// for an indirect access its base value. For static fields, unknown
    /// locations and absolute addresses, returns `None`.
    #[must_use]
    pub fn base_object(&self) -> Option<SsaVarId> {
        match self {
            Self::InstanceField(obj, _) => Some(*obj),
            Self::ArrayElement(arr, _) => Some(*arr),
            Self::Indirect(indirect) => indirect.base.value(),
            Self::StaticField(_) | Self::Unknown | Self::Escaped => None,
        }
    }

    /// Returns `true` if this location may alias the other location.
    ///
    /// Conservative by design: when non-aliasing cannot be proven the answer is
    /// `true`. This predicate drives the *invalidation* half of the memory pass -
    /// a store or barrier bumps the version of every location it may-alias - so a
    /// false negative here would let a stale value survive a clobbering write.
    /// Distinct SSA ids for the same object or array are therefore treated as
    /// possibly equal; only [`must_alias`](Self::must_alias) insists on identical
    /// ids. `Unknown` aliases everything, and an `Indirect` cell conservatively
    /// aliases every concrete managed location.
    ///
    /// # Arguments
    ///
    /// * `other` - The location to test against.
    ///
    /// # Returns
    ///
    /// `true` if the two locations may refer to overlapping memory.
    #[must_use]
    pub fn may_alias(&self, other: &Self) -> bool {
        match (self, other) {
            // A slot of the function's own frame is not a static field.
            (Self::Indirect(cell), Self::StaticField(_))
            | (Self::StaticField(_), Self::Indirect(cell))
                if cell.base.is_slot() =>
            {
                false
            }
            // Unknown aliases everything; Indirect may alias any concrete location.
            // Escaped memory leaves out only frame cells whose address never left
            // the function, which this predicate cannot tell apart, so it aliases
            // everything too; the memory pass, which knows the frame, narrows it.
            (Self::Unknown | Self::Escaped, _)
            | (_, Self::Unknown | Self::Escaped)
            | (
                Self::Indirect(_),
                Self::InstanceField(..) | Self::ArrayElement(..) | Self::StaticField(_),
            )
            | (
                Self::InstanceField(..) | Self::ArrayElement(..) | Self::StaticField(_),
                Self::Indirect(_),
            ) => true,

            // Static fields alias iff same field
            (Self::StaticField(f1), Self::StaticField(f2)) => f1 == f2,

            // Static fields don't alias instance fields or arrays;
            // Instance fields don't alias array elements (different memory types)
            (Self::StaticField(_), Self::InstanceField(..) | Self::ArrayElement(..))
            | (Self::InstanceField(..) | Self::ArrayElement(..), Self::StaticField(_))
            | (Self::InstanceField(..), Self::ArrayElement(..))
            | (Self::ArrayElement(..), Self::InstanceField(..)) => false,

            // Instance fields on the same object alias iff it is the same field.
            //
            // Different *SSA ids* for the object do NOT prove different objects:
            // two un-GVN'd loads of one slot, two arguments, or a value and a phi
            // of it all name one object through distinct ids. Treating distinct
            // ids as disjoint would be a false NoAlias, which is unsound in the
            // direction that matters - `may_alias` drives the invalidation half
            // of the memory pass, so a false NoAlias lets a stale value survive a
            // store to the same cell. This mirrors `Indirect`, which is already
            // may-alias across distinct bases for exactly this reason.
            //
            // `must_alias` keeps requiring identical ids, so forwarding still
            // fires on the common same-id case.
            (Self::InstanceField(obj1, f1), Self::InstanceField(obj2, f2)) => {
                obj1 != obj2 || f1 == f2
            }

            // Array elements: same reasoning for the array reference. Distinct
            // ids may name one array, so only same-id lets the index comparison
            // prove disjointness.
            (Self::ArrayElement(arr1, idx1), Self::ArrayElement(arr2, idx2)) => {
                arr1 != arr2 || idx1.may_overlap(idx2)
            }

            // Two indirect accesses: compare the decoded address expressions.
            (Self::Indirect(a), Self::Indirect(b)) => a.may_alias(b),
        }
    }

    /// Returns `true` if this location must alias the other location.
    ///
    /// The precise counterpart to [`may_alias`](Self::may_alias): it returns
    /// `true` only when the two descriptions provably denote one cell, requiring
    /// identical object/array ids together with identical field tokens or
    /// constant indices. `Unknown` never must-aliases, not even itself. This
    /// drives the *forwarding* half of the memory pass, where a false positive
    /// would be unsound, so it never guesses.
    ///
    /// # Arguments
    ///
    /// * `other` - The location to test against.
    ///
    /// # Returns
    ///
    /// `true` if the two locations provably refer to the same memory cell.
    #[must_use]
    pub fn must_alias(&self, other: &Self) -> bool {
        match (self, other) {
            // Static fields must-alias iff same field
            (Self::StaticField(f1), Self::StaticField(f2)) => f1 == f2,

            // Instance fields must-alias iff same object AND same field
            (Self::InstanceField(obj1, f1), Self::InstanceField(obj2, f2)) => {
                obj1 == obj2 && f1 == f2
            }

            // Array elements must-alias iff same array AND same constant index
            (Self::ArrayElement(arr1, idx1), Self::ArrayElement(arr2, idx2)) => {
                arr1 == arr2 && idx1.must_equal(idx2)
            }

            // Indirect must-alias iff the decoded addresses denote one cell
            (Self::Indirect(a), Self::Indirect(b)) => a.must_alias(b),

            // Unknown never must-aliases (not precise enough)
            _ => false,
        }
    }

    /// Returns `true` when every byte of `other` is provably one of this
    /// location's: a write of this location leaves nothing `other` held
    /// before. Two indirect accesses compare their extents
    /// ([`IndirectLocation::must_cover`]); any other pair covers only where it
    /// is one cell ([`Self::must_alias`]).
    ///
    /// # Arguments
    ///
    /// * `other` - The location asked about.
    #[must_use]
    pub fn must_cover(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Indirect(a), Self::Indirect(b)) => a.must_cover(b),
            _ => self.must_alias(other),
        }
    }

    /// Returns `true` when this location and `other` provably share a byte.
    /// Two indirect accesses compare their extents
    /// ([`IndirectLocation::must_overlap`]); any other pair shares one only
    /// where it is one cell ([`Self::must_alias`]).
    ///
    /// # Arguments
    ///
    /// * `other` - The location asked about.
    #[must_use]
    pub fn must_overlap(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Indirect(a), Self::Indirect(b)) => a.must_overlap(b),
            _ => self.must_alias(other),
        }
    }
}

/// Which part of the program's memory a location lies in.
///
/// Decides what the location holds when the function is entered; see the
/// module documentation for the rule a fold rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryRegion {
    /// Image data the host reports read-only: the file's bytes, in every
    /// function, always.
    ImageReadOnly,
    /// Image data the program may write: the file's bytes only until
    /// something writes them, which can happen before this function runs.
    ImageWritable,
    /// The function's own frame, addressed from the stack pointer it was
    /// entered with.
    Frame,
    /// Anywhere else, or somewhere the analysis cannot place: memory reached
    /// through a pointer, the heap, an address the host does not serve.
    Unknown,
}

impl MemoryRegion {
    /// Whether this region and `other` cannot be the same memory.
    ///
    /// The frame is the stack the function was entered on; the image's two
    /// regions are the bytes the host serves at the addresses it states. No two
    /// of those three overlap. [`MemoryRegion::Unknown`] is the answer for memory
    /// reached through a pointer, so it overlaps everything, itself included.
    #[must_use]
    pub const fn is_apart_from(self, other: Self) -> bool {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) => false,
            (Self::Frame, Self::Frame)
            | (Self::ImageReadOnly, Self::ImageReadOnly)
            | (Self::ImageWritable, Self::ImageWritable) => false,
            (Self::Frame, Self::ImageReadOnly | Self::ImageWritable)
            | (Self::ImageReadOnly, Self::Frame | Self::ImageWritable)
            | (Self::ImageWritable, Self::Frame | Self::ImageReadOnly) => true,
        }
    }
}

/// A pointer dereference decoded into `base + index*stride + offset`, together
/// with the width of the access.
///
/// # Why not the address value id
///
/// The obvious encoding for `*ptr` is the `SsaVarId` of the address operand.
/// That is wrong for native code in both directions:
///
/// - It is **imprecise**: `[rbp-8]` and `[rbp-16]` compute two different
///   address values, so nothing relates them - even though they provably do not
///   overlap. Every stack slot looks unrelated to every other.
/// - It is **unstable**: the address is produced by a [`SsaOp::PtrAdd`], which
///   is a pure op, so GVN and LICM freely re-number and hoist it. The identity
///   of a memory cell would then depend on which optimization ran.
///
/// Decoding the address (via [`AddressWalk::normalize`](crate::analysis::address::AddressWalk::normalize))
/// fixes both: the cell is named by what it *is*, not by which instruction computed
/// it, and two accesses off a common base become comparable by offset.
///
/// # Soundness
///
/// Distinct `base` values are treated as **may-alias**. Two unrelated SSA
/// pointers can hold the same address, so nothing in the address expression
/// alone can rule that out; separating them requires a points-to oracle, which
/// is not available to a pure function on locations (see
/// [`pointsto`]). This is deliberately weaker than
/// the managed-code variants above, which key on object identity.
///
/// The absolute bases are the exception, and they are one because they are not
/// values: two addresses in one absolute space are numbers, so their extents
/// are directly comparable. An absolute address against a value base may alias,
/// since the value may hold that number, and the [`Symbol`](AddressBase::Symbol)
/// and [`Number`](AddressBase::Number) spaces may alias each other, since the
/// host's symbol space and the program's need not agree.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct IndirectLocation {
    /// What the address is measured from.
    pub base: AddressBase,
    /// Scaled index term, when the address carries one.
    pub index: Option<SsaVarId>,
    /// Stride applied to [`Self::index`], in bytes.
    ///
    /// Meaningless without an index, and therefore held at `0` whenever
    /// [`Self::index`] is `None` - see [`IndirectLocation::new`]. Keeping that
    /// invariant is what lets the derived `Eq`/`Hash` agree with
    /// [`must_alias`](Self::must_alias): otherwise two locations denoting the
    /// same cell could differ in a field neither alias rule consults, and be
    /// tracked as two separate memory versions.
    pub stride_bytes: u64,
    /// Constant displacement from [`Self::base`], in bits.
    pub offset_bits: i64,
    /// Width of the access in bits; `None` when the host reports no width.
    pub size_bits: Option<u32>,
    /// Address space the access is qualified by, or `None` for the target's
    /// default (flat) space. Distinct spaces never alias.
    pub address_space: Option<NonZeroU16>,
    /// Target pointer width this address was decoded against.
    ///
    /// Address arithmetic wraps here, so the width is part of what the offset
    /// *means*: `+4294967288` and `-8` are one displacement on a 32-bit target
    /// and two distinct ones on a 64-bit target.
    /// [`AddressWalk::normalize`](crate::analysis::address::AddressWalk::normalize)
    /// canonicalises every folded displacement into it, and
    /// `extents_overlap` needs it to notice an access
    /// that runs off the top of the address space and wraps to the bottom.
    ///
    /// Every location within one function shares this, so it does not fragment
    /// the derived `Eq`/`Hash`.
    pub ptr_size: PointerSize,
}

impl IndirectLocation {
    /// Builds a location, normalizing the stride so it is `0` whenever there is
    /// no index (see [`Self::stride_bytes`]).
    #[must_use]
    pub fn new(
        base: impl Into<AddressBase>,
        index: Option<SsaVarId>,
        stride_bytes: u64,
        offset_bits: i64,
        size_bits: Option<u32>,
        address_space: Option<NonZeroU16>,
        ptr_size: PointerSize,
    ) -> Self {
        Self {
            base: base.into(),
            index,
            stride_bytes: if index.is_some() { stride_bytes } else { 0 },
            offset_bits,
            size_bits,
            address_space,
            ptr_size,
        }
    }

    /// Returns the memory this access may touch, as `relation` places it
    /// ([`PointsTo::footprint`]): through a value, the bytes of what the
    /// value points into; at a stated address, those bytes of the image
    /// where `image` places them. A symbol's address `image` does not place
    /// is still the image's, any byte of it, and a number's is memory the
    /// function lets go of: neither holds a byte of its own frame or
    /// allocations unless that byte escaped, and a symbol's not even then.
    ///
    /// An index moves it further, into whatever the index points into
    /// ([`PointsTo::moved_by`]), whatever its base: a table at a stated
    /// address indexed by a pointer's difference from it is that pointer.
    ///
    /// Anywhere for an access in a qualified address space, one that wraps
    /// the address space, and one off a slot base, which the relation does
    /// not place.
    ///
    /// # Arguments
    ///
    /// * `relation` - The function's points-to relation.
    /// * `image` - The host's image.
    #[must_use]
    pub fn footprint(&self, relation: &PointsTo, image: Option<&dyn ImageData>) -> Footprint {
        if self.address_space.is_some() || self.crosses_wrap_boundary() {
            return Footprint::Anywhere;
        }
        // Its first byte from its base, and the byte past its last where no
        // index moves it.
        let first = self.offset_bits.div_euclid(8);
        let end = self
            .index
            .is_none()
            .then_some(self.size_bits)
            .flatten()
            .and_then(|size| {
                let end_bits = self.offset_bits.checked_add(i64::from(size))?;
                end_bits
                    .div_euclid(8)
                    .checked_add(i64::from(end_bits.rem_euclid(8) != 0))
            });
        let based = match self.base {
            AddressBase::Value(pointer) => relation.footprint(pointer, first, end, self.ptr_size),
            AddressBase::Symbol | AddressBase::Number => {
                match image.and_then(|image| self.image_extent(image, None)) {
                    Some((address, len)) => Footprint::image(
                        i64::try_from(address).ok().zip(
                            address
                                .checked_add(len)
                                .and_then(|end| i64::try_from(end).ok()),
                        ),
                    ),
                    None if self.base == AddressBase::Symbol => Footprint::image(None),
                    None => Footprint::ESCAPED,
                }
            }
            AddressBase::Local(_) | AddressBase::Argument(_) => Footprint::Anywhere,
        };
        match self.index {
            Some(index) => relation.moved_by(based, index),
            None => based,
        }
    }

    /// Returns where in `image` this access reads, as `(address, bytes)` in the
    /// host's symbol space, when it names a whole-byte extent of the image:
    /// for an indexed access, every byte an index from `index`'s least to
    /// its greatest value may move it over, a table read at a guarded index
    /// spanning the table.
    ///
    /// `None` for an access through a value, an indexed one `index` does not
    /// bound, one in a qualified address space, one of unknown or sub-byte
    /// width, one that wraps the address space, and a
    /// [`Number`](AddressBase::Number) address when the host cannot relate
    /// the program's integers to its symbols.
    ///
    /// # Arguments
    ///
    /// * `image` - The host's image, which also says how the two absolute
    ///   spaces relate.
    /// * `index` - The least and greatest value of [`Self::index`] where the
    ///   access is made; read only for an indexed access.
    #[must_use]
    pub fn image_extent(
        &self,
        image: &dyn ImageData,
        index: Option<(i64, i64)>,
    ) -> Option<(u64, u64)> {
        if self.address_space.is_some() || self.crosses_wrap_boundary() {
            return None;
        }
        let size_bits = self.size_bits?;
        if size_bits == 0 || size_bits % 8 != 0 || self.offset_bits % 8 != 0 {
            return None;
        }
        let bytes = self.offset_bits / 8;
        let (first, last) = match self.index {
            None => (bytes, bytes),
            Some(_) => {
                let (low, high) = index?;
                let stride = i64::try_from(self.stride_bytes).ok()?;
                (
                    bytes.checked_add(low.checked_mul(stride)?)?,
                    bytes.checked_add(high.checked_mul(stride)?)?,
                )
            }
        };
        let in_symbol_space = |offset: i64| match self.base {
            AddressBase::Symbol => Some(offset),
            AddressBase::Number => offset.checked_add(image.number_offset()?),
            AddressBase::Value(_) | AddressBase::Local(_) | AddressBase::Argument(_) => None,
        };
        let (first, last) = (in_symbol_space(first)?, in_symbol_space(last)?);
        let len = u64::try_from(last.checked_sub(first)?)
            .ok()?
            .checked_add(u64::from(size_bits / 8))?;
        let address = self.ptr_size.mask_unsigned(first.cast_unsigned());
        // An index moving the access across the top of the address space
        // reads at both ends of it, which no one extent says.
        let top = u128::from(self.ptr_size.mask_unsigned(u64::MAX)).saturating_add(1);
        (u128::from(address).saturating_add(u128::from(len)) <= top).then_some((address, len))
    }

    /// Returns where in `image` this access reads, as [`Self::image_extent`]
    /// does, where the image maps the whole of it ([`ImageData::mapped`]):
    /// storage the loader mapped, which no read of it faults on.
    ///
    /// # Arguments
    ///
    /// * `image` - The host's image.
    /// * `index` - The least and greatest value of [`Self::index`] where the
    ///   access is made; read only for an indexed access.
    #[must_use]
    pub fn placed_in_image(
        &self,
        image: &dyn ImageData,
        index: Option<(i64, i64)>,
    ) -> Option<(u64, u64)> {
        self.image_extent(image, index)
            .filter(|(address, extent)| image.mapped(*address, *extent))
    }

    /// Whether this access reads the first word of a symbol the host proves
    /// bound ([`TargetSymbols::symbol_bound`](crate::target::TargetSymbols::symbol_bound)): storage the loader mapped before the
    /// function ran, at an address no read of a word there faults on.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function the access is in, whose facts the host reads.
    /// * `word_bits` - The target's word, in bits.
    #[must_use]
    pub fn bound_first_word<T: Target>(&self, ssa: &SsaFunction<T>, word_bits: i64) -> bool {
        let AddressBase::Value(base) = self.base else {
            return false;
        };
        self.index.is_none()
            && self.offset_bits == 0
            && self
                .size_bits
                .is_some_and(|bits| i64::from(bits) <= word_bits)
            && matches!(
                ssa.get_definition(base),
                Some(SsaOp::Const {
                    value: ConstValue::Symbol(symbol),
                    ..
                }) if T::symbol_bound(ssa.facts(), symbol)
            )
    }

    /// Whether no read of this access can fault: the first word of a bound
    /// symbol ([`Self::bound_first_word`]), or an unindexed access the image
    /// maps whole ([`Self::placed_in_image`]) - or, with no image at hand, one
    /// the function's facts hold mapped ([`TargetSymbols::address_mapped`](crate::target::TargetSymbols::address_mapped)).
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function the access is in.
    /// * `image` - The host's image, where it has one.
    /// * `word_bits` - The target's word, in bits.
    #[must_use]
    pub fn reads_mapped<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        image: Option<&dyn ImageData>,
        word_bits: i64,
    ) -> bool {
        if self.bound_first_word(ssa, word_bits) {
            return true;
        }
        if self.index.is_some() {
            return false;
        }
        match image {
            Some(image) => self.placed_in_image(image, None).is_some(),
            None => self
                .symbol_extent()
                .is_some_and(|(address, len)| T::address_mapped(ssa.facts(), address, len)),
        }
    }

    /// Returns where this unindexed access reads in the host's symbol space,
    /// as `(address, bytes)`, where its address is a symbol's: what
    /// [`Self::image_extent`] says of it without an image.
    #[must_use]
    pub fn symbol_extent(&self) -> Option<(u64, u64)> {
        if self.base != AddressBase::Symbol
            || self.index.is_some()
            || self.address_space.is_some()
            || self.crosses_wrap_boundary()
        {
            return None;
        }
        let size_bits = self.size_bits?;
        if size_bits == 0 || size_bits % 8 != 0 || self.offset_bits % 8 != 0 {
            return None;
        }
        let address = self
            .ptr_size
            .mask_unsigned((self.offset_bits / 8).cast_unsigned());
        Some((address, u64::from(size_bits / 8)))
    }

    /// Returns `true` when this access runs past the top of the address space.
    ///
    /// Displacements are canonicalised into the signed pointer-width range, so
    /// an access whose *end* exceeds that range wraps around to the bottom - and
    /// can then overlap a low-offset access that the linear extent comparison
    /// calls disjoint.
    pub fn crosses_wrap_boundary(&self) -> bool {
        let Some(size) = self.size_bits else {
            return false;
        };
        // Highest representable signed displacement, in bits. Beyond 64-bit
        // pointers this cannot overflow `i64` in a reachable way, and the shift
        // would, so treat those as never wrapping.
        let Some(max_bits) = 1i64
            .checked_shl(self.ptr_size.bits().saturating_sub(1))
            .and_then(|bytes| bytes.checked_mul(8))
        else {
            return false;
        };
        self.offset_bits
            .checked_add(i64::from(size))
            .is_none_or(|end| end > max_bits)
    }

    /// Returns `true` if the two accesses may touch overlapping memory.
    ///
    /// Tries three cheap disjointness proofs before the last-resort extent
    /// comparison: different address spaces never alias; different bases always
    /// may-alias (two SSA pointers can hold one address, and a value can hold an
    /// absolute one); and an index term that
    /// cannot be equated defeats offset reasoning, since the indices could take
    /// the same value. Only when space, base, and index all line up does it
    /// compare the `[offset, offset + size)` bit extents.
    ///
    /// # Arguments
    ///
    /// * `other` - The other decoded access to test against.
    ///
    /// # Returns
    ///
    /// `true` unless the two accesses are provably disjoint.
    #[must_use]
    pub fn may_alias(&self, other: &Self) -> bool {
        // Distinct address spaces are disjoint by construction: a segmented
        // access and a flat one at the same numeric offset name different
        // memory, so this holds even when everything else matches.
        if self.address_space != other.address_space {
            return false;
        }
        // Different roots: two distinct SSA pointers can hold the same
        // address, so they may alias. Two bases that are each storage of
        // their own cannot - which is both slots, and a slot against a
        // *stated* absolute address: the displacement of a symbol or a bare
        // integer is a link-time or program-stated address, and no such
        // address names a frame slot of the function being analysed
        // ([`AddressBase::Local`]). An address a *value* holds is not stated,
        // so it keeps aliasing the frame.
        if self.base != other.base {
            let slot_against_absolute =
                |a: AddressBase, b: AddressBase| a.is_slot() && b.is_absolute();
            return !((self.base.is_slot() && other.base.is_slot())
                || slot_against_absolute(self.base, other.base)
                || slot_against_absolute(other.base, self.base));
        }
        // A scaled index term whose contribution we cannot equate defeats any
        // offset reasoning - the indices could take the same value.
        if !self.index_matches(other) {
            return true;
        }
        self.extents_overlap(other)
    }

    /// Whether this access and `other` touch no common byte when this one's
    /// index lies in `index` and the other's in `other_index`.
    ///
    /// [`Self::may_alias`] compares the accesses alone, so an index on one of
    /// them could take any value and reach the other: `[fp + i - 32]` against
    /// `[fp - 4]`. With `i` in `[0, 7]`, the first reaches `fp - 32` through
    /// `fp - 25` and the second `fp - 4` through `fp - 1`, and they are apart.
    /// Each access's bytes run from its offset plus the least index times its
    /// stride to its offset plus the greatest index times its stride and its
    /// width. An index no range bounds, a width no access states, or a span
    /// that may leave the pointer's signed range, where the address wraps,
    /// proves nothing.
    ///
    /// Each range is a caller's proof of the values that index holds when its
    /// access is made: a guard's edge at the access, a loop's bound. The two
    /// are stated apart because they need not hold at one point: a store
    /// under a guard against a cell read in a later loop iteration, whose
    /// index has moved on, is bounded only by what holds of that index
    /// everywhere.
    ///
    /// # Arguments
    ///
    /// * `index` - The values this access's index holds, `None` where nothing
    ///   bounds it; unread when the access has no index.
    /// * `other` - The other access.
    /// * `other_index` - The values the other access's index holds.
    #[must_use]
    pub fn disjoint_within(
        &self,
        index: Option<&ValueRange>,
        other: &Self,
        other_index: Option<&ValueRange>,
    ) -> bool {
        if !self.may_alias(other) {
            return true;
        }
        if self.base != other.base || self.address_space != other.address_space {
            return false;
        }
        match (self.span_within(index), other.span_within(other_index)) {
            (Some((start, end)), Some((other_start, other_end))) => {
                end <= other_start || other_end <= start
            }
            _ => false,
        }
    }

    /// The bits this access may touch, from and to bits measured from its
    /// base, when its index lies in `index`.
    ///
    /// An access with no index touches its own extent. An indexed one's bytes
    /// run from its offset plus the least index times its stride to its
    /// offset plus the greatest index times its stride and its width. `None`
    /// for an index `index` does not bound, an access of no stated width, or
    /// a span that may leave the pointer's signed reach, where the address
    /// wraps to anywhere.
    ///
    /// # Arguments
    ///
    /// * `index` - The values the index holds where the access is made,
    ///   `None` where nothing bounds it; unread when the access has no index.
    #[must_use]
    pub fn span_within(&self, index: Option<&ValueRange>) -> Option<(i128, i128)> {
        // One past the address space's signed reach, in bits.
        let reach = 1i128 << (self.ptr_size.bits().saturating_add(2));
        let size = i128::from(self.size_bits?);
        let offset = i128::from(self.offset_bits);
        let (start, end) = match self.index {
            None => (offset, offset.checked_add(size)?),
            Some(_) => {
                let range = index?;
                let stride = i128::from(self.stride_bytes).checked_mul(8)?;
                let low = i128::from(range.min()?).checked_mul(stride)?;
                let high = i128::from(range.max()?).checked_mul(stride)?;
                (
                    offset.checked_add(low.min(high))?,
                    offset.checked_add(low.max(high))?.checked_add(size)?,
                )
            }
        };
        (start > reach.saturating_neg() && end < reach).then_some((start, end))
    }

    /// Returns `true` if the two accesses provably name exactly one cell.
    ///
    /// Requires everything the extent comparison relies on to be known and equal:
    /// same address space, same base, matching index contribution, equal offset,
    /// and equal known widths. An unknown width can never prove equal extent, so
    /// a width-less access never must-aliases, not even against itself.
    ///
    /// # Arguments
    ///
    /// * `other` - The other decoded access to test against.
    ///
    /// # Returns
    ///
    /// `true` only when both accesses provably denote the same memory cell.
    #[must_use]
    pub fn must_alias(&self, other: &Self) -> bool {
        self.address_space == other.address_space
            && self.base == other.base
            && self.index_matches(other)
            && self.offset_bits == other.offset_bits
            // An unknown width cannot prove equal extent, so it never
            // must-aliases -- not even against itself.
            && matches!(
                (self.size_bits, other.size_bits),
                (Some(a), Some(b)) if a == b
            )
    }

    /// Returns `true` when every bit of `other` is provably one of this
    /// access's bits: a store of this extent leaves nothing `other` held
    /// before.
    ///
    /// As [`Self::must_alias`], the two must share their space, their base and
    /// their index contribution, and both widths must be known; this extent
    /// then begins at or below `other`'s and ends at or above it. An eight-byte
    /// store at `fp - 16` covers the four-byte cell at `fp - 12`, and a cell
    /// covers itself. Neither may wrap the address space, where the linear
    /// comparison says nothing.
    ///
    /// # Arguments
    ///
    /// * `other` - The access asked about.
    #[must_use]
    pub fn must_cover(&self, other: &Self) -> bool {
        self.comparable_extents(other)
            .is_some_and(|((start, end), (other_start, other_end))| {
                start <= other_start && other_end <= end
            })
    }

    /// Returns `true` when this access and `other` provably share a bit:
    /// both are off one space, base and index contribution, both widths are
    /// known, and their extents intersect. A store of this extent changes
    /// some of what `other` holds, all of it only where it also covers
    /// `other` ([`Self::must_cover`]).
    ///
    /// # Arguments
    ///
    /// * `other` - The access asked about.
    #[must_use]
    pub fn must_overlap(&self, other: &Self) -> bool {
        self.comparable_extents(other)
            .is_some_and(|((start, end), (other_start, other_end))| {
                start < other_end && other_start < end
            })
    }

    /// The half-open bit extents of this access and `other`, measured from
    /// their one base, when the two are comparable: one space, one base, one
    /// index contribution, both widths known and neither wrapping the address
    /// space.
    fn comparable_extents(&self, other: &Self) -> Option<((i128, i128), (i128, i128))> {
        if self.address_space != other.address_space
            || self.base != other.base
            || !self.index_matches(other)
            || self.crosses_wrap_boundary()
            || other.crosses_wrap_boundary()
        {
            return None;
        }
        let extent = |location: &Self| {
            let start = i128::from(location.offset_bits);
            Some((start, start.checked_add(i128::from(location.size_bits?))?))
        };
        Some((extent(self)?, extent(other)?))
    }

    /// Returns `true` when both addresses carry the same scaled-index
    /// contribution, so their constant offsets are directly comparable.
    ///
    /// Equal index *value ids* with equal strides contribute equally whatever
    /// the runtime value. Anything else - different index values, different
    /// strides, or an index on only one side (it could be zero) - is not
    /// comparable.
    fn index_matches(&self, other: &Self) -> bool {
        match (self.index, other.index) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b && self.stride_bytes == other.stride_bytes,
            _ => false,
        }
    }

    /// Returns `true` when the half-open bit extents `[offset, offset + size)`
    /// intersect. An unknown width reaches from the offset up without end,
    /// never below it: what an access of no stated width touches begins at
    /// its address, as a pointee reached from where it points on, a block
    /// copy of unknown length or a load of a width no type states does.
    fn extents_overlap(&self, other: &Self) -> bool {
        // An access that wraps off the top of the address space reappears at the
        // bottom, where the linear comparison below cannot see it. Refuse to
        // prove disjointness rather than prove it wrongly.
        if self.crosses_wrap_boundary() || other.crosses_wrap_boundary() {
            return true;
        }
        // One past the last bit, `None` for no end.
        let end = |location: &Self| {
            location
                .size_bits
                .map(|size| location.offset_bits.checked_add(i64::from(size)))
        };
        match (end(self), end(other)) {
            (Some(None), _) | (_, Some(None)) => true,
            (self_end, other_end) => {
                other_end
                    .flatten()
                    .is_none_or(|other_end| self.offset_bits < other_end)
                    && self_end
                        .flatten()
                        .is_none_or(|self_end| other.offset_bits < self_end)
            }
        }
    }
}

/// Represents an array index for array element memory locations.
///
/// The granularity of the index determines alias precision:
/// - A known constant index allows precise alias analysis (same index = must alias)
/// - A variable index conservatively assumes it may overlap with any other index
/// - Unknown represents a completely indeterminate index (may alias everything)
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub enum ArrayIndex {
    /// A known constant index value. Two constants with the same value must alias.
    Constant(i64),
    /// A variable-driven index. Conservatively may overlap any other variable or unknown index.
    Variable(SsaVarId),
    /// Completely unknown index. May alias any other index (most conservative).
    Unknown,
}

impl ArrayIndex {
    /// Returns `true` if these indices may refer to the same element.
    ///
    /// A variable or unknown index may take any runtime value, so it overlaps
    /// anything; two constants overlap only when equal.
    ///
    /// # Arguments
    ///
    /// * `other` - The index to test against.
    ///
    /// # Returns
    ///
    /// `true` unless both indices are constants with different values.
    #[must_use]
    pub fn may_overlap(&self, other: &Self) -> bool {
        match (self, other) {
            // Unknown overlaps everything; Variable indices may overlap (conservative)
            (Self::Unknown | Self::Variable(_), _) | (_, Self::Unknown | Self::Variable(_)) => true,
            // Constants overlap iff equal
            (Self::Constant(i1), Self::Constant(i2)) => i1 == i2,
        }
    }

    /// Returns `true` if these indices must refer to the same element.
    ///
    /// Provable only for two equal constants or two identical index variables;
    /// any other pairing, including a variable against a constant, is not equal
    /// enough to prove.
    ///
    /// # Arguments
    ///
    /// * `other` - The index to test against.
    ///
    /// # Returns
    ///
    /// `true` only when the indices provably select the same element.
    #[must_use]
    pub fn must_equal(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Constant(i1), Self::Constant(i2)) => i1 == i2,
            (Self::Variable(v1), Self::Variable(v2)) => v1 == v2,
            _ => false,
        }
    }
}

/// A memory operation (load or store).
#[derive(Debug, Clone)]
pub enum MemoryOp<T: Target> {
    /// A memory load operation.
    Load {
        /// The memory location being loaded.
        location: MemoryLocation<T>,
        /// The SSA variable receiving the loaded value.
        dest: SsaVarId,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
    /// A memory store operation.
    Store {
        /// The memory location being stored to.
        location: MemoryLocation<T>,
        /// The SSA variable being stored.
        value: SsaVarId,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
    /// A read of a location that defines no value the location holds: a load
    /// whose result is computed from the bytes it reads (a broadcast of one
    /// element, a deinterleaving of segments, a masked read).
    Read {
        /// The memory location read.
        location: MemoryLocation<T>,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
    /// A memory operation that both reads and writes, or whose value operand is implicit.
    ReadWrite {
        /// The memory location being read and written.
        location: MemoryLocation<T>,
        /// Effect summary attached to this operation.
        effects: SsaEffects,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
    /// A write of a location that stores no value an operand holds and reads
    /// nothing ([`SsaEffectKind::Write`]): a coprocessor register stored to
    /// memory, a move into a special register whose memory effect is not
    /// modelled. What the location holds is unknown after it, and no store
    /// before it is observed by it.
    Write {
        /// The memory location written.
        location: MemoryLocation<T>,
        /// Effect summary attached to this operation.
        effects: SsaEffects,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
    /// An operation that touches several placed locations, and no other
    /// memory: a call whose host stated its effects
    /// ([`CallEffects`](crate::ir::ops::CallEffects)), or a block or object
    /// operation at the extents its addresses, its size and its direction
    /// place ([`MemoryLocator::classify`]). A call nobody described is a
    /// [`Self::Barrier`].
    Accesses {
        /// Each location the operation touches, and how.
        accesses: Vec<(MemoryLocation<T>, AccessMode)>,
        /// The frame bytes a call's callee owns for the duration of the call
        /// ([`CallLocation::Frame`]), and how it treats them; none for any
        /// other operation. What the callee does to them is this, whatever
        /// escaped memory it reaches otherwise: no object of the caller lies
        /// where a callee's parameters do.
        owned: Vec<(MemoryLocation<T>, AccessMode)>,
        /// Effect summary attached to this operation.
        effects: SsaEffects,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
    /// A static access that may run its type's initializer
    /// ([`Initializers`]): code that may read and write any memory a call may,
    /// run before the access, which a barrier over [`MemoryLocation::Unknown`]
    /// says. After it, the field holds what the access read or wrote, which a
    /// later read of the field takes as it would a store's.
    Initializing {
        /// What the initializer may touch: [`MemoryLocation::Unknown`].
        location: MemoryLocation<T>,
        /// The field the access reads, writes or takes the address of.
        field: MemoryLocation<T>,
        /// What the field holds after it: the value read or written; `None`
        /// for an address taken.
        value: Option<SsaVarId>,
        /// Effect summary attached to this operation.
        effects: SsaEffects,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
    /// A memory barrier, call, or opaque operation that constrains memory state.
    Barrier {
        /// Conservative memory location affected by the barrier.
        location: MemoryLocation<T>,
        /// Effect summary attached to this barrier.
        effects: SsaEffects,
        /// Block containing this operation.
        block: usize,
        /// Instruction index within the block.
        instr: usize,
    },
}

impl<T: Target> MemoryOp<T> {
    /// Whether an address of the frame has left the function, by `left`,
    /// where this operation writes: by its own instruction, it included, for
    /// a call or a block operation, which reaches through what it is handed;
    /// before it for an access through its own address, which is no address
    /// it hands out.
    ///
    /// # Arguments
    ///
    /// * `left` - Where an address of the frame leaves the function.
    #[must_use]
    pub fn frame_left(&self, left: &EscapedFrom) -> bool {
        match self {
            Self::Accesses { .. } | Self::Initializing { .. } | Self::Barrier { .. } => {
                left.at(self.block(), self.instr())
            }
            Self::Load { .. }
            | Self::Store { .. }
            | Self::Read { .. }
            | Self::ReadWrite { .. }
            | Self::Write { .. } => left.before(self.block(), self.instr()),
        }
    }

    /// This operation as a volatile access makes it, with `effects`: a
    /// [`Self::ReadWrite`] of its location. A volatile access may be observed
    /// (an earlier store to its cell stays live) and may change what the cell
    /// holds (a device register's read), so no value is forwarded through it
    /// and it is no store a later one makes dead. An operation of several
    /// placed locations reads and may change each ([`AccessMode::Update`]): a
    /// volatile block copy observes its destination as it does its source. A
    /// barrier stays as it is.
    #[must_use]
    pub fn made_volatile(self, effects: SsaEffects) -> Self {
        match self {
            Self::Load {
                location,
                block,
                instr,
                ..
            }
            | Self::Store {
                location,
                block,
                instr,
                ..
            }
            | Self::Read {
                location,
                block,
                instr,
            } => Self::ReadWrite {
                location,
                effects,
                block,
                instr,
            },
            Self::Accesses {
                accesses,
                owned,
                block,
                instr,
                ..
            } => {
                let updated = |accesses: Vec<(MemoryLocation<T>, AccessMode)>| {
                    accesses
                        .into_iter()
                        .map(|(location, _)| (location, AccessMode::Update))
                        .collect()
                };
                Self::Accesses {
                    accesses: updated(accesses),
                    owned: updated(owned),
                    effects,
                    block,
                    instr,
                }
            }
            other => other,
        }
    }

    /// Returns the one memory location this operation accesses, or `None` for
    /// a [`Self::Accesses`], which may access several ([`Self::accessed_locations`]).
    #[must_use]
    pub fn location(&self) -> Option<&MemoryLocation<T>> {
        match self {
            Self::Load { location, .. }
            | Self::Store { location, .. }
            | Self::Read { location, .. }
            | Self::ReadWrite { location, .. }
            | Self::Write { location, .. }
            | Self::Initializing { location, .. }
            | Self::Barrier { location, .. } => Some(location),
            Self::Accesses { .. } => None,
        }
    }

    /// Returns every location this operation reads or writes.
    pub fn accessed_locations(&self) -> impl Iterator<Item = &MemoryLocation<T>> {
        self.location()
            .into_iter()
            .chain(self.held().map(|(field, _)| field))
            .chain(self.call_accesses().map(|(location, _)| location))
    }

    /// The location this operation leaves holding a value it names, and the
    /// value: an initializing access's field and what it read or wrote
    /// ([`Self::Initializing`]). `None` for any other operation.
    #[must_use]
    pub fn held(&self) -> Option<(&MemoryLocation<T>, SsaVarId)> {
        match self {
            Self::Initializing {
                field,
                value: Some(value),
                ..
            } => Some((field, *value)),
            _ => None,
        }
    }

    /// Returns the locations this operation may write: each one gets a new
    /// version here, as does every location it may alias.
    pub fn defined_locations(&self) -> impl Iterator<Item = &MemoryLocation<T>> {
        let single = match self {
            Self::Store { location, .. }
            | Self::ReadWrite { location, .. }
            | Self::Write { location, .. }
            | Self::Initializing { location, .. }
            | Self::Barrier { location, .. } => Some(location),
            Self::Load { .. } | Self::Read { .. } | Self::Accesses { .. } => None,
        };
        single.into_iter().chain(
            self.call_accesses()
                .filter(|(_, access)| access.writes())
                .map(|(location, _)| location),
        )
    }

    /// Returns the locations this operation may read, so that a store to any
    /// location that may alias one of them is observed here.
    pub fn read_locations(&self) -> impl Iterator<Item = &MemoryLocation<T>> {
        let single = match self {
            Self::Load { location, .. }
            | Self::Read { location, .. }
            | Self::ReadWrite { location, .. }
            | Self::Initializing { location, .. }
            | Self::Barrier { location, .. } => Some(location),
            Self::Store { .. } | Self::Write { .. } | Self::Accesses { .. } => None,
        };
        single.into_iter().chain(
            self.call_accesses()
                .filter(|(_, access)| access.reads())
                .map(|(location, _)| location),
        )
    }

    /// Returns every location a described call touches, owned bytes
    /// included, and how; nothing for any other operation.
    fn call_accesses(&self) -> impl Iterator<Item = &(MemoryLocation<T>, AccessMode)> {
        let (accesses, owned) = match self {
            Self::Accesses {
                accesses, owned, ..
            } => (accesses.as_slice(), owned.as_slice()),
            _ => (&[][..], &[][..]),
        };
        accesses.iter().chain(owned)
    }

    /// Returns the block index containing this operation.
    #[must_use]
    pub fn block(&self) -> usize {
        match self {
            Self::Load { block, .. }
            | Self::Store { block, .. }
            | Self::Read { block, .. }
            | Self::ReadWrite { block, .. }
            | Self::Write { block, .. }
            | Self::Accesses { block, .. }
            | Self::Initializing { block, .. }
            | Self::Barrier { block, .. } => *block,
        }
    }

    /// Returns the instruction index within the block.
    #[must_use]
    pub fn instr(&self) -> usize {
        match self {
            Self::Load { instr, .. }
            | Self::Store { instr, .. }
            | Self::Read { instr, .. }
            | Self::ReadWrite { instr, .. }
            | Self::Write { instr, .. }
            | Self::Accesses { instr, .. }
            | Self::Initializing { instr, .. }
            | Self::Barrier { instr, .. } => *instr,
        }
    }

    /// Returns `true` if this is a store operation.
    #[must_use]
    pub fn is_store(&self) -> bool {
        matches!(self, Self::Store { .. })
    }

    /// Returns `true` if this operation defines a new memory version.
    #[must_use]
    pub fn defines_memory(&self) -> bool {
        self.defined_locations().next().is_some()
    }

    /// Returns `true` if this is a load operation.
    #[must_use]
    pub fn is_load(&self) -> bool {
        matches!(self, Self::Load { .. })
    }

    /// Returns the detailed effect summary for classified effectful operations.
    #[must_use]
    pub fn effects(&self) -> Option<SsaEffects> {
        match self {
            Self::ReadWrite { effects, .. }
            | Self::Write { effects, .. }
            | Self::Barrier { effects, .. }
            | Self::Initializing { effects, .. }
            | Self::Accesses { effects, .. } => Some(*effects),
            Self::Load { .. } | Self::Store { .. } | Self::Read { .. } => None,
        }
    }
}

/// A phi node for memory locations.
///
/// Memory phi nodes are placed at control flow merge points where different
/// memory versions from different predecessors need to be merged.
#[derive(Debug, Clone)]
pub struct MemoryPhi<T: Target> {
    /// The memory location this phi node is for.
    pub location: MemoryLocation<T>,
    /// The result version number produced by this phi.
    pub result_version: u32,
    /// The operands from each predecessor.
    pub operands: Vec<MemoryPhiOperand>,
}

impl<T: Target> MemoryPhi<T> {
    /// Creates a new memory phi node.
    #[must_use]
    pub fn new(location: MemoryLocation<T>, result_version: u32) -> Self {
        Self {
            location,
            result_version,
            operands: Vec::new(),
        }
    }

    /// Adds an operand from a predecessor block.
    pub fn add_operand(&mut self, predecessor: usize, version: u32) {
        self.operands.push(MemoryPhiOperand {
            predecessor,
            version,
            exceptional: false,
        });
    }

    /// Adds an operand a throw out of `predecessor` brings: one of the
    /// versions the block may hold when it throws.
    pub fn add_exceptional_operand(&mut self, predecessor: usize, version: u32) {
        self.operands.push(MemoryPhiOperand {
            predecessor,
            version,
            exceptional: true,
        });
    }

    /// Returns the first operand from a specific predecessor, if present: the
    /// one its terminator's transfer brings, or the first a throw out of it
    /// does.
    #[must_use]
    pub fn operand_from(&self, predecessor: usize) -> Option<&MemoryPhiOperand> {
        self.operands
            .iter()
            .find(|op| op.predecessor == predecessor)
    }
}

/// An operand of a memory phi node, connecting a predecessor block to a memory version.
///
/// Memory phi operands work like regular SSA phi operands: at a control flow merge,
/// each predecessor its terminator transfers from contributes the version it
/// exits with, and each block that throws to a handler every version it may
/// hold when it throws: the one it was entered with and each it defines.
#[derive(Debug, Clone)]
pub struct MemoryPhiOperand {
    /// The predecessor block whose memory version this operand represents.
    pub predecessor: usize,
    /// The memory version number from that predecessor at the time of the merge.
    pub version: u32,
    /// Whether a throw out of the predecessor brings this version, rather
    /// than a transfer its terminator makes.
    pub exceptional: bool,
}

/// Memory version identifier.
///
/// Combines a memory location with a version number to uniquely identify
/// a specific "value" of that memory location.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct MemoryVersion<T: Target> {
    /// The memory location.
    pub location: MemoryLocation<T>,
    /// The version number.
    pub version: u32,
}

impl<T: Target> MemoryVersion<T> {
    /// Creates a new memory version.
    #[must_use]
    pub fn new(location: MemoryLocation<T>, version: u32) -> Self {
        Self { location, version }
    }
}

/// Definition site for a memory version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryDefSite {
    /// Defined at function entry (initial version before any stores).
    ///
    /// Says nothing about the contents: an earlier function may have written
    /// the location, and a caller may have handed any value in.
    Entry,
    /// Defined by the image: the location lies in a region the host reports
    /// read-only, so its contents are the image's bytes and nothing the
    /// function does changes them.
    ///
    /// The one version such a location has. Unlike [`Self::Entry`] it states
    /// the contents, which is what lets a load of it fold to a constant.
    Image,
    /// Defined by a store instruction at a specific block and instruction index.
    Store {
        /// The block containing the store.
        block: usize,
        /// The instruction index within the block.
        instr: usize,
    },
    /// Defined by a memory phi node at a control flow merge point.
    Phi {
        /// The block containing the phi node.
        block: usize,
    },
    /// Defined by entry into an exception handler or filter.
    ///
    /// The runtime dispatches here from *somewhere* inside the protected
    /// region, not from the end of it, so a store the region performs may or
    /// may not have run. This version stands for "unknown, because the region
    /// was interrupted", and it is deliberately not a [`Self::Store`]: the
    /// forwarding in `passes::memory` matches only `Store`, so it declines to
    /// forward across an exceptional edge by construction rather than by a
    /// check somebody has to remember to write.
    ExceptionEntry {
        /// The handler or filter entry block.
        block: usize,
    },
}

/// The rename's side of the walk ([`MemorySsa::construct_versions`]): each
/// location's version on entry to the function, the versions each block's
/// operations define, and the versions every block is entered and exited
/// with.
struct Versions<'m, 'c, T: Target> {
    /// The structure being built.
    memory: &'m mut MemorySsa<T>,
    /// The flow view the construction reads, for its handler entries.
    eh: &'m SsaCfg<'c, T>,
    /// The locations each operation defines, by operation.
    clobbers: &'m [Rc<[usize]>],
    /// What the walk asks, every so many steps of its work, whether to stop.
    probe: Probe<'m>,
    /// Steps of work so far: each block entered, each cell of the entry and
    /// exit tables recorded, each version defined.
    steps: usize,
    /// Whether the probe asked to stop.
    stopped: bool,
}

impl<T: Target> Versions<'_, '_, T> {
    /// The interned id of `key`, the walk's name for a location.
    fn location(key: u32) -> usize {
        usize::try_from(key).unwrap_or(usize::MAX)
    }

    /// Counts `steps` of work, asking the probe where the count passes a
    /// multiple of [`Probe::STEPS`].
    fn work(&mut self, steps: usize) {
        let before = self.steps / Probe::STEPS;
        self.steps = self.steps.saturating_add(steps);
        if self.steps / Probe::STEPS > before && self.probe.interrupted() {
            self.stopped = true;
        }
    }
}

impl<T: Target> Visitor for Versions<'_, '_, T> {
    type Value = u32;

    /// Every location's version on entry to the function: the image's bytes
    /// for a location nothing can write, the entry state otherwise.
    fn start(&mut self, scope: &mut Scope<u32>) {
        for (id, key) in (0..self.memory.ordered_locations.len()).zip(0u32..) {
            let site = if self.memory.immutable.contains(id) {
                MemoryDefSite::Image
            } else {
                MemoryDefSite::Entry
            };
            let version = self.memory.define(id, site);
            scope.arrive(key, version);
        }
    }

    fn interrupted(&mut self) -> bool {
        self.work(1);
        self.stopped
    }

    /// Memory phis define their versions at the block's entry, before
    /// anything in it runs.
    fn phi(&mut self, block: usize, key: u32) -> u32 {
        let id = Self::location(key);
        let version = self.memory.define(id, MemoryDefSite::Phi { block });
        let location = self.memory.ordered_locations.get(id).cloned();
        if let (Some(location), Some(phis), Some(locations)) = (
            location,
            self.memory.memory_phis.get_mut(block),
            self.memory.phi_locations.get_mut(block),
        ) {
            phis.push(MemoryPhi::new(location, version));
            locations.push(id);
        }
        version
    }

    /// Entering a handler or filter whose protected region is not known: the
    /// region was interrupted part-way, and nothing says which blocks it
    /// covers, so any store it may have made is not known to have run. A
    /// location whose version here a store or a merge defined gets a fresh
    /// version standing for "unknown", unless a phi here merges it already. A
    /// handler whose region is known merges what each block throwing to it
    /// may hold instead, as a phi the construction places.
    fn enter(&mut self, block: usize, scope: &mut Scope<u32>) {
        let roots = self.eh.roots();
        if !roots.is_flow_root(block) || roots.region_of(block).is_some() {
            return;
        }
        let mut merged = BitSet::new(self.memory.ordered_locations.len());
        if let Some(locs) = self.memory.phi_locations.get(block) {
            for &loc in locs {
                merged.insert(loc);
            }
        }
        for (id, key) in (0..self.memory.ordered_locations.len()).zip(0u32..) {
            if self.memory.immutable.contains(id) || merged.contains(id) {
                continue;
            }
            let Some(current) = scope.reaching(key) else {
                continue;
            };
            let unknown = match self.memory.defined_at(id, current) {
                None | Some(MemoryDefSite::Store { .. } | MemoryDefSite::Phi { .. }) => true,
                Some(
                    MemoryDefSite::ExceptionEntry { .. }
                    | MemoryDefSite::Entry
                    | MemoryDefSite::Image,
                ) => false,
            };
            if unknown {
                let version = self
                    .memory
                    .define(id, MemoryDefSite::ExceptionEntry { block });
                scope.hold(key, version);
            }
        }
    }

    /// Records the versions the block is entered with, defines a version of
    /// every location each of its operations clobbers, and records the
    /// versions it exits with.
    ///
    /// The op defines its own location *and clobbers every location it may
    /// alias*. A store to `*(p+16)` invalidates the overlapping `*(p+0)`; a
    /// call, fence, atomic, volatile or opaque op classifies to `Unknown`,
    /// which may-aliases everything and so invalidates all of memory. A call
    /// its host described defines only what it may write.
    fn block(&mut self, block: usize, scope: &mut Scope<u32>) {
        let locations = self.memory.ordered_locations.len();
        let keys = u32::try_from(locations).unwrap_or(u32::MAX);
        self.work(locations.saturating_mul(2));
        self.memory
            .entry_versions
            .record(block, scope.reaching_each(keys));
        // The block's operations were classified once, when they were
        // identified, and the function has not changed since.
        let operations = self
            .memory
            .block_operations
            .get(block)
            .map(|block| block.operations.clone())
            .unwrap_or_default();
        for index in operations {
            let Some(instr) = self
                .memory
                .operations
                .get(index)
                .filter(|op| op.defines_memory())
                .map(MemoryOp::instr)
            else {
                continue;
            };
            for &id in self.clobbers.get(index).map_or(&[][..], |row| &**row) {
                self.work(1);
                let version = self
                    .memory
                    .define(id, MemoryDefSite::Store { block, instr });
                if let Ok(key) = u32::try_from(id) {
                    scope.define(key, version);
                }
            }
        }
        self.memory
            .exit_versions
            .record(block, scope.reaching_each(keys));
    }
}

/// A dense table of memory versions, one cell per `(block, location)`.
///
/// Renaming records the version of every location at every block's entry and
/// exit, so the table holds `blocks x locations` cells by construction. Cells
/// are addressed by an interned location id, not by the location: the lookup
/// is a multiply and an add, where keying a map by location hashes a ~48 byte
/// value for every one of those cells.
#[derive(Debug, Default)]
struct VersionTable {
    /// Locations per row; a row holds one block.
    width: usize,
    /// Row-major cells, [`Self::ABSENT`] where the location had no version.
    cells: Vec<u32>,
}

impl VersionTable {
    /// The cell value of a location that has no live version in the block.
    const ABSENT: u32 = u32::MAX;

    /// Creates a table with every cell absent.
    fn new(blocks: usize, locations: usize) -> Self {
        Self {
            width: locations,
            cells: vec![Self::ABSENT; blocks.saturating_mul(locations)],
        }
    }

    /// The version `location` had in `block`, when it had one.
    fn get(&self, block: usize, location: usize) -> Option<u32> {
        if location >= self.width {
            return None;
        }
        let cell = block.checked_mul(self.width)?.checked_add(location)?;
        self.cells.get(cell).copied().filter(|&v| v != Self::ABSENT)
    }

    /// Records, for `block`, the version `live` gives every location that
    /// has one, in location order.
    fn record(&mut self, block: usize, live: impl Iterator<Item = Option<u32>>) {
        let start = block.saturating_mul(self.width);
        let Some(row) = self.cells.get_mut(start..start.saturating_add(self.width)) else {
            return;
        };
        for (cell, version) in row.iter_mut().zip(live) {
            if let Some(version) = version {
                *cell = version;
            }
        }
    }
}

/// A location's new version immediately after one instruction completes.
#[derive(Debug)]
struct VersionWrite {
    /// Interned location whose state changes.
    location: usize,
    /// Instruction making the change within its block.
    instruction: usize,
    /// Version defined by that instruction.
    version: usize,
}

/// A block's instruction extent and classified memory-operation range.
#[derive(Debug)]
struct MemoryBlock {
    /// One past the final instruction, also the block-exit query position.
    instructions: usize,
    /// Classified operations in the shared operation vector.
    operations: Range<usize>,
}

/// The locations a store may clobber, indexed so that its candidates are
/// found without testing every location ([`MemorySsa::clobbered_by`]).
///
/// Indirect accesses are grouped by address space and base, and a group's
/// accesses with a known extent by offset. A candidate set is a superset of
/// what a defined location may alias: what it leaves out is what
/// [`MemoryLocation::may_alias`] sets apart, so the full test still decides
/// each candidate.
///
/// - Another address space is never a candidate.
/// - Another base is one, except that of two slots, or of a slot and a stated
///   absolute address, which name storage of their own.
/// - The same base is one wherever the two extents can meet: an access with
///   an index term, no stated width, or a reach past the top of the address
///   space meets any, and two placed accesses meet where their extents do.
/// - Every location that is no indirect access is one.
#[derive(Debug, Default)]
struct AliasIndex {
    /// The locations that are no indirect access: fields, array elements,
    /// unknown and escaped memory.
    others: Vec<usize>,
    /// The indirect accesses, by address space and base.
    bases: FxHashMap<(Option<NonZeroU16>, AddressBase), AliasBucket>,
}

/// The indirect accesses of one address space and base ([`AliasIndex`]).
#[derive(Debug, Default)]
struct AliasBucket {
    /// The accesses no offset sets apart: an index term, no stated width, or
    /// an extent past the top of the address space.
    unplaced: Vec<usize>,
    /// The rest, `(offset, end, id)` in bits, ascending by offset.
    placed: Vec<(i64, i64, usize)>,
    /// The widest extent among [`Self::placed`]: none of them starts more
    /// than this below an extent it meets.
    widest: i64,
}

impl AliasIndex {
    /// The index of `locations`, whose ids are their positions.
    fn of<T: Target>(locations: &[MemoryLocation<T>]) -> Self {
        let mut index = Self::default();
        for (id, location) in locations.iter().enumerate() {
            let MemoryLocation::Indirect(access) = location else {
                index.others.push(id);
                continue;
            };
            let bucket = index
                .bases
                .entry((access.address_space, access.base))
                .or_default();
            match Self::extent(access) {
                Some((offset, end)) => {
                    bucket.placed.push((offset, end, id));
                    bucket.widest = bucket.widest.max(end.saturating_sub(offset));
                }
                None => bucket.unplaced.push(id),
            }
        }
        for bucket in index.bases.values_mut() {
            bucket.placed.sort_unstable();
        }
        index
    }

    /// The bit extent `[offset, end)` of an access an offset sets apart from
    /// another of its base, or `None` where none does.
    fn extent(access: &IndirectLocation) -> Option<(i64, i64)> {
        if access.index.is_some() || access.crosses_wrap_boundary() {
            return None;
        }
        let size = access.size_bits?;
        let end = access.offset_bits.checked_add(i64::from(size))?;
        Some((access.offset_bits, end))
    }

    /// Appends to `candidates` the ids of the locations `location` may alias,
    /// and some it does not, of `count` locations.
    fn candidates<T: Target>(
        &self,
        location: &MemoryLocation<T>,
        count: usize,
        candidates: &mut Vec<usize>,
    ) {
        let MemoryLocation::Indirect(access) = location else {
            candidates.extend(0..count);
            return;
        };
        candidates.extend_from_slice(&self.others);
        let extent = Self::extent(access);
        for (&(space, base), bucket) in &self.bases {
            if space != access.address_space {
                continue;
            }
            if base != access.base {
                let apart =
                    |one: AddressBase, other: AddressBase| one.is_slot() && other.is_absolute();
                if !((base.is_slot() && access.base.is_slot())
                    || apart(base, access.base)
                    || apart(access.base, base))
                {
                    candidates.extend_from_slice(&bucket.unplaced);
                    candidates.extend(bucket.placed.iter().map(|&(_, _, id)| id));
                }
                continue;
            }
            candidates.extend_from_slice(&bucket.unplaced);
            match extent {
                // Placed members starting at or below `offset - widest` end at
                // or below `offset`, and those starting at `end` or above
                // begin past it.
                Some((offset, end)) => {
                    let low = offset.saturating_sub(bucket.widest);
                    let first = bucket.placed.partition_point(|&(start, _, _)| start <= low);
                    candidates.extend(
                        bucket
                            .placed
                            .get(first..)
                            .unwrap_or_default()
                            .iter()
                            .take_while(|&&(start, _, _)| start < end)
                            .filter(|&&(_, stop, _)| stop > offset)
                            .map(|&(_, _, id)| id),
                    );
                }
                None => candidates.extend(bucket.placed.iter().map(|&(_, _, id)| id)),
            }
        }
    }
}

/// Memory SSA representation.
///
/// This structure tracks versioned memory locations throughout a function,
/// enabling precise tracking of memory state for analysis.
///
/// Every location is interned to its index in the first-appearance order while
/// the operations are identified. Everything keyed by location afterwards (the
/// definitions, the live versions during renaming, the entry and exit versions)
/// is a dense vector indexed by that id, and only the public lookups by
/// [`MemoryLocation`] hash one, once per call.
#[derive(Debug)]
pub struct MemorySsa<T: Target> {
    /// Memory phi nodes at each block, indexed by block.
    memory_phis: Vec<Vec<MemoryPhi<T>>>,

    /// The interned location id of each phi in [`Self::memory_phis`], in the
    /// same order, so renaming never looks a phi's location up.
    ///
    /// Phis are placed one location at a time in id order, at most one per
    /// block and location, so each block's row ascends strictly and
    /// [`Self::memory_phi`] finds a location's phi by binary search.
    phi_locations: Vec<Vec<usize>>,

    /// Definition site of each memory version, indexed by interned location id
    /// and then by version number. A location's versions are numbered in the
    /// order they are defined, so the position in its row is the number.
    definitions: Vec<Vec<MemoryDefSite>>,

    /// Memory version at block entry.
    entry_versions: VersionTable,

    /// Memory version at block exit.
    exit_versions: VersionTable,

    /// Instruction-local versions, derived only when an observation requests them.
    write_versions: OnceLock<Vec<Vec<VersionWrite>>>,

    /// Interning table: location to its index in [`Self::ordered_locations`].
    location_ids: FxHashMap<MemoryLocation<T>, usize>,

    /// All identified memory operations, in instruction order.
    operations: Vec<MemoryOp<T>>,

    /// The operations and instruction extent of each block.
    block_operations: Vec<MemoryBlock>,

    /// All unique memory locations in the function.
    locations: FxHashSet<MemoryLocation<T>>,
    /// The same locations in first-appearance order.
    ///
    /// `locations` is a hash set, so its iteration order follows the hasher
    /// rather than the function. Version numbers and the order availability is
    /// seeded both derive from this list instead, and the downstream similarity
    /// pipeline is content-addressed - it requires byte-identical optimized IR.
    /// This list is built from `operations`, which is instruction order.
    ordered_locations: Vec<MemoryLocation<T>>,

    /// Interned ids of the locations in [`MemoryRegion::ImageReadOnly`]: never
    /// versioned by a store or a barrier, and defined by
    /// [`MemoryDefSite::Image`].
    immutable: BitSet,

    /// The region each interned location lies in, by its id - the same answer
    /// [`MemoryLocation::region`] gives, kept because the invalidation half
    /// asks it of every (candidate, defined) pair and the host's context is
    /// not in hand there.
    regions: Vec<MemoryRegion>,

    /// The anchors of the function's own frame, where some operation touches
    /// a static field, which is no cell of it ([`Self::may_alias`]).
    frame: Option<Arc<FrameAnchors>>,

    /// The stack arguments the callers pass, in bits off the entry stack
    /// pointer ([`FunctionFacts::stack_arguments`]): the function's own
    /// while it runs, so no static field is a cell of them.
    arguments: Option<Range<i64>>,

    /// The memory each interned location may touch
    /// ([`MemoryLocation::footprint`]), by id; empty where no footprint can
    /// set two locations apart ([`Self::footprints_may_separate`]), which
    /// places nothing apart.
    footprints: Vec<Footprint>,

    /// The points-to relation the footprints were placed by, where they
    /// were ([`Self::points_to`]).
    relation: Option<Arc<PointsTo>>,

    /// Where an address of the frame leaves the function, by the relation
    /// the footprints were placed by ([`Self::frame_left`]).
    left: Option<EscapedFrom>,

    /// Why the build stopped short, when it did: the budget it ran out of,
    /// or the host's interrupt. Such a structure is empty.
    unfinished: Option<Unfinished>,

    /// The budget that left the analysis telling fewer locations apart than
    /// it could: the object the points-to relation its footprints read made
    /// one cell ([`PointsTo::coarsened`]), or the range fixpoint its indexed
    /// accesses read, where either ran out.
    coarsened: Option<Exhaustion>,

    /// The values the index of each access through one holds where the
    /// access is made, a store's or a read's, by its `(block, instr)`, where
    /// the build read them.
    index_bounds: FxHashMap<(usize, usize), ValueRange>,
}

/// Where the memory operations of one function on one target read and
/// write: each classified into the location it touches ([`Self::classify`]),
/// the one [`MemorySsa`] versions.
#[derive(Debug, Clone, Copy)]
pub struct MemoryLocator<'a, T: Target> {
    /// The function.
    ssa: &'a SsaFunction<T>,
    /// The target the function runs on: the pointer width addresses are
    /// read at, and the rules by which a block's size and direction settle
    /// ([`BlockReach::of`]).
    machine: Machine,
    /// Which static accesses of the function may run a type initializer;
    /// without it, every one an operation says may ([`Self::with_initializers`]).
    initializers: Option<&'a Initializers<'a, T>>,
}

impl<'a, T: Target> MemoryLocator<'a, T> {
    /// Locates the memory operations of `ssa` on `machine`.
    #[must_use]
    pub const fn new(ssa: &'a SsaFunction<T>, machine: Machine) -> Self {
        Self {
            ssa,
            machine,
            initializers: None,
        }
    }

    /// This locator, told which static accesses of the function may run a
    /// type initializer: an access that follows another of its field on
    /// every way to it is a plain access of the field, where without this
    /// every static access its operation says may run one
    /// ([`SsaOp::runs_initializer`]) is a barrier.
    #[must_use]
    pub const fn with_initializers(mut self, initializers: &'a Initializers<'a, T>) -> Self {
        self.initializers = Some(initializers);
        self
    }

    /// Classifies an SSA operation as a memory operation, if applicable.
    ///
    /// Public because the classification - not the versioning built on top of
    /// it - is what a consumer needs to ask "does this operation touch memory,
    /// and which cell". Everything whose effect is not modelled classifies to a
    /// [`MemoryOp::Barrier`], [`MemoryOp::ReadWrite`] or [`MemoryOp::Write`] over
    /// [`MemoryLocation::Unknown`], which may-aliases every location, so a
    /// consumer that consults [`MemoryLocation::may_alias`] is conservative by
    /// construction.
    ///
    /// # Arguments
    ///
    /// * `op` - The operation to classify.
    /// * `block` / `instr` - Position recorded on the returned [`MemoryOp`].
    ///
    /// # Returns
    ///
    /// The classified memory operation, or `None` when the operation touches no
    /// memory. A volatile access classifies as [`MemoryOp::made_volatile`]
    /// makes it.
    #[must_use]
    pub fn classify(&self, op: &SsaOp<T>, block: usize, instr: usize) -> Option<MemoryOp<T>> {
        let classified = if let SsaOp::Call(call) = op
            && let Some(stated) = &call.effects
        {
            let args = &call.args;
            let stack = call.stack_input();
            let effects = op.effects();
            // Its memory unknown, or running code that may touch any:
            // the barrier every undescribed call is.
            let Some(accesses) = stated.accesses() else {
                return Some(MemoryOp::Barrier {
                    location: MemoryLocation::Unknown,
                    effects,
                    block,
                    instr,
                });
            };
            // A tail call hands its callee the stack arguments its own
            // callers passed: the callee reads them where the function was
            // passed them, whatever the function stored there last, as MSVC's
            // `mov [esp+4], eax; jmp g` passes `g` its first argument.
            let passed = self
                .ssa
                .facts()
                .stack_arguments()
                .filter(|area| call.tail && area.bytes > 0)
                .map(|area| CallAccess {
                    location: CallLocation::Frame {
                        origin: FrameOrigin::Entry,
                        offset: area.first,
                        bytes: area.bytes,
                    },
                    access: AccessMode::Read,
                });
            if accesses.is_empty() && passed.is_none() {
                return None;
            }
            let (mut owned, accesses) = accesses.iter().partition::<Vec<_>, _>(|access| {
                matches!(access.location, CallLocation::Frame { .. })
            });
            owned.extend(passed.as_ref());
            let located = |accesses: Vec<&CallAccess<T>>| {
                accesses
                    .into_iter()
                    .map(|access| (self.call_location(access, args, stack), access.access))
                    .collect()
            };
            Some(MemoryOp::Accesses {
                accesses: located(accesses),
                owned: located(owned),
                effects,
                block,
                instr,
            })
        } else if self.initializers.map_or_else(
            || op.runs_initializer(),
            |known| known.runs_at(op, block, instr),
        ) {
            // A static access that may run its type's initializer runs code
            // that may touch any memory a call may, before its own access.
            op.static_field().map(|field| MemoryOp::Initializing {
                location: MemoryLocation::Unknown,
                field: MemoryLocation::StaticField(field.clone()),
                value: match op {
                    SsaOp::LoadStaticField { dest, .. } => Some(*dest),
                    SsaOp::StoreStaticField { value, .. } => Some(*value),
                    _ => None,
                },
                effects: op.effects(),
                block,
                instr,
            })
        } else {
            match op {
                SsaOp::LoadField {
                    dest,
                    object,
                    field,
                    ..
                } => {
                    let location = MemoryLocation::InstanceField(*object, field.clone());
                    Some(MemoryOp::Load {
                        location,
                        dest: *dest,
                        block,
                        instr,
                    })
                }
                SsaOp::StoreField {
                    object,
                    field,
                    value,
                    ..
                } => {
                    let location = MemoryLocation::InstanceField(*object, field.clone());
                    Some(MemoryOp::Store {
                        location,
                        value: *value,
                        block,
                        instr,
                    })
                }
                SsaOp::LoadStaticField { dest, field, .. } => {
                    let location = MemoryLocation::StaticField(field.clone());
                    Some(MemoryOp::Load {
                        location,
                        dest: *dest,
                        block,
                        instr,
                    })
                }
                SsaOp::StoreStaticField { field, value, .. } => {
                    let location = MemoryLocation::StaticField(field.clone());
                    Some(MemoryOp::Store {
                        location,
                        value: *value,
                        block,
                        instr,
                    })
                }
                SsaOp::LoadElement {
                    dest, array, index, ..
                } => {
                    let idx = self.resolve_array_index(*index);
                    let location = MemoryLocation::ArrayElement(*array, idx);
                    Some(MemoryOp::Load {
                        location,
                        dest: *dest,
                        block,
                        instr,
                    })
                }
                SsaOp::StoreElement {
                    array,
                    index,
                    value,
                    ..
                } => {
                    let idx = self.resolve_array_index(*index);
                    let location = MemoryLocation::ArrayElement(*array, idx);
                    Some(MemoryOp::Store {
                        location,
                        value: *value,
                        block,
                        instr,
                    })
                }
                // A fill writes elements from index 0 on, as many as its table
                // holds: elements of that array, at no one index.
                SsaOp::ArrayFill { array, .. } => Some(MemoryOp::Write {
                    location: MemoryLocation::ArrayElement(*array, ArrayIndex::Unknown),
                    effects: op.effects(),
                    block,
                    instr,
                }),
                SsaOp::LoadIndirect {
                    dest,
                    addr,
                    value_type,
                    access: space,
                } => {
                    let location = self.indirect_location(*addr, value_type, space.address_space);
                    Some(MemoryOp::Load {
                        location,
                        dest: *dest,
                        block,
                        instr,
                    })
                }
                SsaOp::StoreIndirect {
                    addr,
                    value,
                    value_type,
                    access: space,
                } => {
                    let location = self.indirect_location(*addr, value_type, space.address_space);
                    Some(MemoryOp::Store {
                        location,
                        value: *value,
                        block,
                        instr,
                    })
                }
                // A whole vector moves as a value of its type does.
                SsaOp::VectorLoad {
                    dest,
                    addr,
                    vector_type,
                    access: space,
                } => Some(MemoryOp::Load {
                    location: self.indirect_location(*addr, vector_type, space.address_space),
                    dest: *dest,
                    block,
                    instr,
                }),
                SsaOp::VectorStore {
                    addr,
                    value,
                    vector_type,
                    access: space,
                } => Some(MemoryOp::Store {
                    location: self.indirect_location(*addr, vector_type, space.address_space),
                    value: *value,
                    block,
                    instr,
                }),
                // The bytes a vector read computes its lanes from, and a vector
                // write that writes them in a layout of its own or only where its
                // mask says.
                SsaOp::VectorBroadcastLoad {
                    addr,
                    vector_type,
                    access: space,
                    ..
                } => Some(MemoryOp::Read {
                    location: self.indirect_extent(
                        *addr,
                        T::vector_shape(vector_type).map(|shape| shape.lane_bits),
                        space.address_space,
                    ),
                    block,
                    instr,
                }),
                // One segment is the vector it loads.
                SsaOp::VectorSegmentLoad {
                    dests,
                    base,
                    mask: None,
                    vector_type,
                    segments: 1,
                    access: space,
                    ..
                } if dests.len() == 1 => Some(MemoryOp::Load {
                    location: self.indirect_location(*base, vector_type, space.address_space),
                    dest: dests.first().copied()?,
                    block,
                    instr,
                }),
                SsaOp::VectorSegmentLoad {
                    base,
                    vector_type,
                    segments,
                    access: space,
                    ..
                } => Some(MemoryOp::Read {
                    location: self.indirect_extent(
                        *base,
                        T::bit_width(vector_type).and_then(|bits| bits.checked_mul(*segments)),
                        space.address_space,
                    ),
                    block,
                    instr,
                }),
                // A masked read, and an expanding one, which reads the elements
                // its mask enables one after another, read within the vector's
                // extent at the address.
                SsaOp::VectorMaskedLoad {
                    addr,
                    vector_type,
                    access: space,
                    ..
                }
                | SsaOp::VectorPackLoad {
                    addr,
                    vector_type,
                    access: space,
                    ..
                } => Some(MemoryOp::Read {
                    location: self.indirect_location(*addr, vector_type, space.address_space),
                    block,
                    instr,
                }),
                // One segment is the vector it stores.
                SsaOp::VectorSegmentStore {
                    base,
                    values,
                    mask: None,
                    vector_type,
                    segments: 1,
                    access: space,
                    ..
                } if values.len() == 1 => Some(MemoryOp::Store {
                    location: self.indirect_location(*base, vector_type, space.address_space),
                    value: values.first().copied()?,
                    block,
                    instr,
                }),
                SsaOp::VectorSegmentStore {
                    base,
                    vector_type,
                    segments,
                    access: space,
                    ..
                } => Some(MemoryOp::ReadWrite {
                    location: self.indirect_extent(
                        *base,
                        T::bit_width(vector_type).and_then(|bits| bits.checked_mul(*segments)),
                        space.address_space,
                    ),
                    effects: op.effects(),
                    block,
                    instr,
                }),
                // So do a masked write and a compressing one.
                SsaOp::VectorMaskedStore {
                    addr,
                    vector_type,
                    access: space,
                    ..
                }
                | SsaOp::VectorPackStore {
                    addr,
                    vector_type,
                    access: space,
                    ..
                } => Some(MemoryOp::ReadWrite {
                    location: self.indirect_location(*addr, vector_type, space.address_space),
                    effects: op.effects(),
                    block,
                    instr,
                }),
                // A cache operation on one line reads the line its address names,
                // or writes it where it zeroes or discards the line: the bytes at
                // and around the address, in a size the implementation fixes and
                // no operand states ([`Self::line_extent`]). Read as memory
                // nothing can place, `clflush [rdi+32]` kept every register save
                // of its function alive.
                SsaOp::SystemOp(data)
                    if matches!(
                        data.kind,
                        SystemOpKind::CacheMaintenance(line) if line.names_a_line()
                    ) && !data.inputs.is_empty() =>
                {
                    let effects = op.effects();
                    let address = data.inputs.first().copied()?;
                    let location = self.line_extent(address);
                    Some(match effects.kind {
                        SsaEffectKind::Read => MemoryOp::Read {
                            location,
                            block,
                            instr,
                        },
                        _ => MemoryOp::ReadWrite {
                            location,
                            effects,
                            block,
                            instr,
                        },
                    })
                }
                // A block or object operation reaches the extents its
                // addresses, its size and its direction place.
                SsaOp::CopyBlk { .. }
                | SsaOp::MoveBlk { .. }
                | SsaOp::InitBlk { .. }
                | SsaOp::ScanBlk { .. }
                | SsaOp::LoadBlk { .. }
                | SsaOp::CompareBlk(_)
                | SsaOp::LoadObj { .. }
                | SsaOp::StoreObj { .. }
                | SsaOp::CopyObj { .. }
                | SsaOp::InitObj { .. } => Some(MemoryOp::Accesses {
                    accesses: self.block_accesses(op),
                    owned: Vec::new(),
                    effects: op.effects(),
                    block,
                    instr,
                }),
                // A move to or from a register the machine holds reads no memory.
                // One that writes the register may decide what memory holds at an
                // address (a translation base), which is a write nothing places:
                // `msr basepri, r3` read as a read of every cell kept each register
                // save of a Cortex-M critical section alive.
                SsaOp::SystemOp(data)
                    if matches!(
                        data.kind,
                        SystemOpKind::ControlRegister(register) if !register.moves_memory()
                    ) =>
                {
                    let effects = op.effects();
                    match effects.kind {
                        SsaEffectKind::Write | SsaEffectKind::ReadWrite => Some(MemoryOp::Write {
                            location: MemoryLocation::Unknown,
                            effects,
                            block,
                            instr,
                        }),
                        _ => None,
                    }
                }
                // An atomic access is an event in the order of memory: what
                // another thread stored may be seen across it, so every
                // location may hold something new past it, whichever way it
                // accesses its own.
                _ if op.effects().is_atomic() => Some(MemoryOp::ReadWrite {
                    location: MemoryLocation::Unknown,
                    effects: op.effects(),
                    block,
                    instr,
                }),
                _ => {
                    let effects = op.effects();
                    match effects.kind {
                        SsaEffectKind::ReadWrite => Some(MemoryOp::ReadWrite {
                            location: MemoryLocation::Unknown,
                            effects,
                            block,
                            instr,
                        }),
                        SsaEffectKind::Fence | SsaEffectKind::Call if !effects.is_pure() => {
                            Some(MemoryOp::Barrier {
                                location: MemoryLocation::Unknown,
                                effects,
                                block,
                                instr,
                            })
                        }
                        SsaEffectKind::Opaque
                            if !effects.is_pure()
                                && !matches!(effects.memory, MemoryEffectLocation::None) =>
                        {
                            Some(MemoryOp::Barrier {
                                location: MemoryLocation::Unknown,
                                effects,
                                block,
                                instr,
                            })
                        }
                        // A read without a result (a cache clean or flush) still
                        // observes the memory it reads.
                        SsaEffectKind::Read => Some(op.dest().map_or(
                            MemoryOp::Read {
                                location: MemoryLocation::Unknown,
                                block,
                                instr,
                            },
                            |dest| MemoryOp::Load {
                                location: MemoryLocation::Unknown,
                                dest,
                                block,
                                instr,
                            },
                        )),
                        SsaEffectKind::Write => Some(MemoryOp::Write {
                            location: MemoryLocation::Unknown,
                            effects,
                            block,
                            instr,
                        }),
                        SsaEffectKind::Pure
                        | SsaEffectKind::RuntimeDefined
                        | SsaEffectKind::Fence
                        | SsaEffectKind::Call
                        | SsaEffectKind::Opaque => None,
                    }
                }
            }
        };
        if op.is_volatile() {
            classified.map(|classified| classified.made_volatile(op.effects()))
        } else {
            classified
        }
    }

    /// The memory location a call's stated access names.
    ///
    /// A named field is that static field; escaped memory is
    /// [`MemoryLocation::Escaped`]; frame bytes are the cells an access through
    /// the value they are measured from names, the entry stack pointer or the
    /// call's own (`stack`,
    /// [`CallData::stack_input`](crate::ir::CallData::stack_input)); memory an
    /// argument points to is what that
    /// address names, as a load or store through it would see it
    /// ([`MemoryLocator::pointee_location`]).
    fn call_location(
        &self,
        access: &CallAccess<T>,
        args: &[SsaVarId],
        stack: Option<SsaVarId>,
    ) -> MemoryLocation<T> {
        match &access.location {
            CallLocation::Field(field) => MemoryLocation::StaticField(field.clone()),
            CallLocation::Escaped => MemoryLocation::Escaped,
            // The bytes an indirect access through the value they are measured
            // from would name at that offset: the entry stack pointer, or the
            // stack pointer the call is made with, decoded as any address is
            // (a stack pointer below an alignment is the aligned value moved
            // by a number of bytes, as the stores that stage the call's
            // arguments address it). With neither to measure from, no frame
            // is placed and they may be anywhere.
            CallLocation::Frame {
                origin,
                offset,
                bytes,
            } => match origin {
                FrameOrigin::Entry => self.ssa.entry_stack_pointer(),
                FrameOrigin::Call => stack,
            }
            .map(|from| AddressWalk::new(self.ssa, self.machine.ptr_size).normalize(from))
            .zip(offset.checked_mul(8))
            .and_then(|(from, offset_bits)| {
                Some((from.offset_bits.checked_add(offset_bits)?, from))
            })
            .zip(
                bytes
                    .checked_mul(8)
                    .and_then(|bits| u32::try_from(bits).ok()),
            )
            .map_or(
                MemoryLocation::Unknown,
                |((offset_bits, from), size_bits)| {
                    MemoryLocation::Indirect(IndirectLocation::new(
                        from.base,
                        from.index,
                        from.stride_bytes,
                        offset_bits,
                        Some(size_bits),
                        None,
                        self.machine.ptr_size,
                    ))
                },
            ),
            CallLocation::Pointee { extent, .. } => {
                access
                    .pointer_argument(args)
                    .map_or(MemoryLocation::Unknown, |addr| {
                        let extent = extent.at_call(args, |count| {
                            KnownBits::settled(self.ssa, count, self.machine)
                        });
                        self.pointee_location(addr, extent)
                    })
            }
        }
    }

    /// The memory an address names, `extent` wide.
    ///
    /// An address taken of a field names that field: a by-reference argument
    /// built with `LoadStaticFieldAddr` is the static field itself. Any other
    /// address is decoded as an indirect access through it would be, with the
    /// extent's width when it states one and no width - overlapping whatever
    /// lies from the address on - when it does not.
    fn pointee_location(&self, addr: SsaVarId, extent: PointeeExtent) -> MemoryLocation<T> {
        match self.ssa.get_definition(addr) {
            Some(SsaOp::LoadStaticFieldAddr { field, .. }) => {
                return MemoryLocation::StaticField(field.clone());
            }
            Some(SsaOp::LoadFieldAddr { object, field, .. }) => {
                return MemoryLocation::InstanceField(*object, field.clone());
            }
            _ => {}
        }
        let size_bits = match extent {
            PointeeExtent::Bytes(bytes) | PointeeExtent::Object { bytes } => bytes
                .checked_mul(8)
                .and_then(|bits| u32::try_from(bits).ok()),
            PointeeExtent::InArgument { .. }
            | PointeeExtent::ThroughArgument { .. }
            | PointeeExtent::Unbounded => None,
        };
        let address = AddressWalk::new(self.ssa, self.machine.ptr_size).normalize(addr);
        MemoryLocation::Indirect(IndirectLocation::new(
            address.base,
            address.index,
            address.stride_bytes,
            address.offset_bits,
            size_bits,
            None,
            self.machine.ptr_size,
        ))
    }

    /// Decodes an indirect access into an offset-aware memory location.
    ///
    /// The address is normalized to `base + index*stride + offset` rather than
    /// keyed on `addr` itself, so the resulting cell identity survives the
    /// address computation being re-numbered or hoisted. See
    /// [`IndirectLocation`].
    fn indirect_location(
        &self,
        addr: SsaVarId,
        value_type: &T::Type,
        address_space: Option<NonZeroU16>,
    ) -> MemoryLocation<T> {
        let address = AddressWalk::new(self.ssa, self.machine.ptr_size).normalize(addr);
        MemoryLocation::Indirect(IndirectLocation::new(
            address.base,
            address.index,
            address.stride_bytes,
            address.offset_bits,
            T::bit_width(value_type),
            address_space,
            self.machine.ptr_size,
        ))
    }

    /// The `bits` from `addr` in `address_space`: the extent a vector access
    /// touches, whatever value its lanes make of it.
    fn indirect_extent(
        &self,
        addr: SsaVarId,
        bits: Option<u32>,
        address_space: Option<NonZeroU16>,
    ) -> MemoryLocation<T> {
        let address = AddressWalk::new(self.ssa, self.machine.ptr_size).normalize(addr);
        MemoryLocation::Indirect(IndirectLocation::new(
            address.base,
            address.index,
            address.stride_bytes,
            address.offset_bits,
            bits,
            address_space,
            self.machine.ptr_size,
        ))
    }

    /// The locations a block or object operation reaches through each address
    /// it names ([`SsaOp::for_each_addressed_access`]), and how: a copy reads
    /// its source and writes its destination, a fill writes, a scan, a read
    /// and a compare read.
    ///
    /// Each reaches the bytes its size, its element and its direction place
    /// ([`BlockReach`]), unknown memory where it may reach anywhere, and
    /// nothing where its size is zero. A write replaces its extent only where
    /// the extent is exact ([`AccessMode::Write`]); one of more bytes than the
    /// block may reach replaces some of them ([`AccessMode::MayWrite`]).
    fn block_accesses(&self, op: &SsaOp<T>) -> Vec<(MemoryLocation<T>, AccessMode)> {
        let reach = BlockReach::of(self.ssa, op, self.machine);
        if reach.is_some_and(|reach| reach.is_empty()) {
            return Vec::new();
        }
        let exact = reach.is_some_and(|reach| reach.is_exact());
        let reach = reach.and_then(|reach| reach.extent());
        let mut accesses = Vec::new();
        op.for_each_addressed_access(|access| {
            let location = reach
                .and_then(|(start, bytes)| {
                    let address =
                        AddressWalk::new(self.ssa, self.machine.ptr_size).normalize(access.addr);
                    let offset = address.offset_bits.checked_add(start.checked_mul(8)?)?;
                    Some(MemoryLocation::Indirect(IndirectLocation::new(
                        address.base,
                        address.index,
                        address.stride_bytes,
                        offset,
                        bytes
                            .and_then(|bytes| bytes.checked_mul(8))
                            .and_then(|bits| u32::try_from(bits).ok()),
                        access.qualifiers.address_space,
                        self.machine.ptr_size,
                    )))
                })
                .unwrap_or(MemoryLocation::Unknown);
            let mode = match (access.reads, access.writes) {
                (true, true) => AccessMode::Update,
                (false, true) if exact => AccessMode::Write,
                (false, true) => AccessMode::MayWrite,
                _ => AccessMode::Read,
            };
            accesses.push((location, mode));
        });
        accesses
    }

    /// The cache line `addr` lies in: the bytes around it a line holds, in a
    /// size the implementation fixes, up to a page on every architecture
    /// (AArch64's `dc zva` block reaches 2 KiB, a RISC-V cache block a
    /// page). So the line lies within a page below the address and a page
    /// above it, which a width of its own states: one of no stated width
    /// reaches only from the address up. Unknown memory where the page below
    /// does not fit the offset.
    fn line_extent(&self, addr: SsaVarId) -> MemoryLocation<T> {
        /// The most a cache line reaches past either side of an address in it,
        /// in bits: a page.
        const PAGE_BITS: i64 = 4096 * 8;
        let address = AddressWalk::new(self.ssa, self.machine.ptr_size).normalize(addr);
        let (Some(offset), Ok(bits)) = (
            address.offset_bits.checked_sub(PAGE_BITS - 8),
            u32::try_from(2 * PAGE_BITS - 8),
        ) else {
            return MemoryLocation::Unknown;
        };
        MemoryLocation::Indirect(IndirectLocation::new(
            address.base,
            address.index,
            address.stride_bytes,
            offset,
            Some(bits),
            None,
            self.machine.ptr_size,
        ))
    }

    /// Resolves an array index to an [`ArrayIndex`] abstraction, folding a
    /// constant index so that distinct constant elements stop may-aliasing.
    fn resolve_array_index(&self, index_var: SsaVarId) -> ArrayIndex {
        match self.ssa.const_i64(index_var) {
            Some(index) => ArrayIndex::Constant(index),
            None => ArrayIndex::Variable(index_var),
        }
    }
}

impl<T: Target> MemorySsa<T> {
    /// Creates an empty Memory SSA structure.
    #[must_use]
    pub fn new() -> Self {
        Self {
            memory_phis: Vec::new(),
            phi_locations: Vec::new(),
            definitions: Vec::new(),
            entry_versions: VersionTable::default(),
            exit_versions: VersionTable::default(),
            write_versions: OnceLock::new(),
            location_ids: FxHashMap::default(),
            operations: Vec::new(),
            block_operations: Vec::new(),
            locations: FxHashSet::default(),
            ordered_locations: Vec::new(),
            immutable: BitSet::new(0),
            regions: Vec::new(),
            frame: None,
            arguments: None,
            footprints: Vec::new(),
            relation: None,
            left: None,
            unfinished: None,
            coarsened: None,
            index_bounds: FxHashMap::default(),
        }
    }

    /// Builds Memory SSA from an SSA function, with the host's facts: its
    /// pointer width, which canonicalises folded address displacements; its
    /// image, which places locations in their [`MemoryRegion`]; and its work
    /// budget.
    ///
    /// This performs the full Memory SSA construction: it identifies every
    /// memory operation, places memory phi nodes at dominance frontiers, and
    /// renames memory versions by a dominator tree traversal. Address
    /// arithmetic wraps at the pointer width, and the model cannot tell a
    /// sign-extended `-8` from a zero-extended `0xFFFF_FFF8` without it
    /// ([`AddressWalk::normalize`](crate::analysis::address::AddressWalk::normalize)).
    ///
    /// A location in [`MemoryRegion::ImageReadOnly`] is never versioned by a
    /// store or a barrier and its one version is [`MemoryDefSite::Image`] (see
    /// the module documentation). Past the
    /// [`MemorySsaCells`](Budget::MemorySsaCells) budget for block/location cells
    /// plus may-alias instruction definitions, the structure is empty
    /// and records the [`Exhaustion`]: every alias query then falls back to the
    /// conservative answer and a consumer finds nothing to do. So it is, and
    /// records that, where the host's interrupt stops the build
    /// ([`Self::interrupted`]).
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function to analyze.
    /// * `context` - The host's machine, image, budget and interrupt.
    ///
    /// # Returns
    ///
    /// A complete Memory SSA representation, or an empty one that says why.
    #[must_use]
    pub fn build(ssa: &SsaFunction<T>, context: &AnalysisContext<'_>) -> Self {
        let eh = SsaCfg::from_ssa(ssa);
        Self::build_with_cfg(
            &eh,
            context,
            || pointsto::analyze_function(ssa, context),
            || ranges::analyze(ssa, context, &BTreeMap::new()),
        )
    }

    /// Builds canonical memory state while reusing the caller's CFG.
    ///
    /// The function is borrowed from the CFG, so its block coordinates cannot
    /// name a different body. Dominance is read for the construction only
    /// after checking the configured retained-cell limit.
    ///
    /// `points_to` gives the function's points-to relation under `context`,
    /// asked only where a footprint can set two locations apart: solved for
    /// the build, or the one a function's analyses hold
    /// ([`FunctionAnalyses::memory_ssa`](crate::analysis::cache::FunctionAnalyses::memory_ssa)).
    ///
    /// `ranges` gives the function's value ranges, asked only where an
    /// access goes through an index: a store through one reaches only the
    /// cells of its base its index can carry it to, the values the index
    /// holds where the store is made, under the guards it lies under. A
    /// fixpoint the budget stopped bounds nothing
    /// ([`Self::coarsened`]); one the interrupt stopped stops the build.
    pub fn build_with_cfg<V: Borrow<ValueRanges>>(
        eh: &SsaCfg<'_, T>,
        context: &AnalysisContext<'_>,
        points_to: impl FnOnce() -> Arc<PointsTo>,
        ranges: impl FnOnce() -> Result<V, Unfinished>,
    ) -> Self {
        let ssa = eh.ssa();
        let ptr_size = context.machine().ptr_size;
        let mut mem_ssa = Self::new();

        // Phase 1: Identify all memory operations
        mem_ssa.identify_memory_operations(eh, context.machine());

        // Renaming records an entry and an exit version for every location in
        // every block, so the retained size is `2 × blocks × locations`. A
        // function that is really misread data yields a distinct `Indirect`
        // location per distinct `base + offset`, so the location count scales
        // with the block count and the product is quadratic.
        //
        // Past the budget, drop the analysis rather than the process.
        let cells = mem_ssa
            .ordered_locations
            .len()
            .saturating_mul(ssa.block_count());
        if let Some(exhaustion) = context.budget().check(Budget::MemorySsaCells, cells) {
            warn!(
                "memory SSA exceeded its size budget ({} locations x {} blocks); {exhaustion}; \
                 skipping memory analysis for this function",
                mem_ssa.ordered_locations.len(),
                ssa.block_count(),
            );
            return Self::refused(exhaustion.into());
        }

        // No location needs versioning or a dominance frontier.
        if mem_ssa.ordered_locations.is_empty() {
            return mem_ssa;
        }

        // Which locations the image says nothing can write.
        let entry_stack_pointer = ssa.entry_stack_pointer();
        let mut immutable = BitSet::new(mem_ssa.ordered_locations.len());
        let mut regions = Vec::with_capacity(mem_ssa.ordered_locations.len());
        for (id, location) in mem_ssa.ordered_locations.iter().enumerate() {
            let region = location.region(context, entry_stack_pointer);
            if region == MemoryRegion::ImageReadOnly {
                immutable.insert(id);
            }
            regions.push(region);
        }
        mem_ssa.immutable = immutable;
        mem_ssa.regions = regions;
        // What each location may touch, where a footprint can set two apart:
        // the relation is over the function's values, its objects' bytes and
        // what escapes, with the host's call models.
        // Where an address of the frame has left the function, which a
        // write through memory it lets go of needs to reach a cell of the
        // frame ([`Footprint::overlaps`]): asked only where footprints place
        // the accesses.
        if mem_ssa.footprints_may_separate() {
            let relation = points_to();
            // A relation the interrupt stopped sets nothing apart, and the run
            // it is part of fails: the build stops with it.
            if relation.interrupted() {
                return Self::refused(Unfinished::Interrupted);
            }
            mem_ssa.coarsened = relation.coarsened();
            mem_ssa.footprints = mem_ssa
                .ordered_locations
                .iter()
                .map(|location| location.footprint(&relation, context.image()))
                .collect();
            mem_ssa.left = Some(EscapedFrom::of(ssa, &relation, eh));
            mem_ssa.relation = Some(relation);
        }
        // A static field is no cell of the frame; worked out only where
        // something touches one.
        let touches_field = mem_ssa.operations.iter().any(|operation| {
            operation
                .defined_locations()
                .chain(operation.read_locations())
                .any(|location| matches!(location, MemoryLocation::StaticField(_)))
        });
        mem_ssa.arguments = ssa.facts().stack_arguments().and_then(|area| area.bits());
        mem_ssa.frame = entry_stack_pointer
            .filter(|_| touches_field)
            .map(|pointer| FrameAnchors::kept(ssa, pointer, ptr_size));

        // Placement and renaming both version what each defining operation
        // clobbers, which is asked of every location once.
        // Admit each changed-location cell before retaining it. Both temporary
        // clobber lists and canonical definitions obey the combined allowance;
        // a rejected long block must not first allocate its complete write set.
        let mut clobbers: Vec<Rc<[usize]>> = Vec::with_capacity(mem_ssa.operations.len());
        let mut demand = cells;
        // The construction's graph, whose entry dominance also places where an
        // index's range holds.
        let graph = Graph::of_cfg(eh);
        // What the indexes hold, where an access goes through one.
        let indexed = mem_ssa.ordered_locations.iter().any(
            |location| matches!(location, MemoryLocation::Indirect(cell) if cell.index.is_some()),
        );
        let held_ranges = if indexed {
            match ranges() {
                Ok(ranges) => Some(ranges),
                Err(Unfinished::Interrupted) => return Self::refused(Unfinished::Interrupted),
                Err(Unfinished::Exhausted(exhaustion)) => {
                    mem_ssa.coarsened.get_or_insert(exhaustion);
                    None
                }
            }
        } else {
            None
        };
        let held_ranges = held_ranges.as_ref().map(Borrow::borrow);
        // Operations defining the same locations, through indexes that hold
        // the same values, clobber the same ones: each such set is worked out
        // once, and held once.
        // A row, by the locations defined and their indexes' ranges.
        type Rows = FxHashMap<(Vec<usize>, Vec<Option<ValueRange>>, bool), Rc<[usize]>>;
        let mut shared: Rows = FxHashMap::default();
        let mut index_bounds: FxHashMap<(usize, usize), ValueRange> = FxHashMap::default();
        let none: Rc<[usize]> = Rc::from(Vec::new());
        let index = AliasIndex::of(&mem_ssa.ordered_locations);
        let limit = context.budget().limit(Budget::MemorySsaCells);
        let probe = context.probe();
        for (op_idx, operation) in mem_ssa.operations.iter().enumerate() {
            if probe.interrupted_at(op_idx.saturating_add(1)) {
                return Self::refused(Unfinished::Interrupted);
            }
            // The values the index a read goes through holds where it is
            // made, which bound the bytes it may read as a store's bound the
            // bytes it may write.
            if let MemoryOp::Load { location, .. }
            | MemoryOp::Read { location, .. }
            | MemoryOp::ReadWrite { location, .. } = operation
                && let MemoryLocation::Indirect(cell) = location
                && let Some(index) = cell.index
                && let (Some(ranges), Some(dominators)) = (held_ranges, graph.entry_dominators())
            {
                index_bounds.insert(
                    (operation.block(), operation.instr()),
                    ranges.range_at(ssa, dominators, index, operation.block()),
                );
            }
            if !operation.defines_memory() {
                clobbers.push(Rc::clone(&none));
                continue;
            }
            let defined: Vec<usize> = operation
                .defined_locations()
                .filter_map(|location| mem_ssa.location_ids.get(location).copied())
                .collect();
            // The values each index the operation writes through holds where
            // it is made.
            let bounds: Vec<Option<ValueRange>> = match (held_ranges, graph.entry_dominators()) {
                (Some(ranges), Some(dominators)) => operation
                    .defined_locations()
                    .map(|location| match location {
                        MemoryLocation::Indirect(cell) => cell.index.map(|index| {
                            ranges.range_at(ssa, dominators, index, operation.block())
                        }),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            };
            if let MemoryOp::Store { .. } = operation
                && let Some(Some(bound)) = bounds.first()
            {
                index_bounds.insert((operation.block(), operation.instr()), bound.clone());
            }
            let out = mem_ssa
                .left
                .as_ref()
                .is_none_or(|left| operation.frame_left(left));
            let key = (defined, bounds, out);
            let row = match shared.get(&key) {
                Some(row) => Rc::clone(row),
                None => {
                    // No more of the row than the budget has room for: one
                    // past it is enough to refuse the function.
                    let room = limit.saturating_sub(demand).saturating_add(1);
                    let row: Rc<[usize]> = Rc::from(
                        mem_ssa
                            .clobbered_by(
                                operation,
                                &index,
                                held_ranges.map(|ranges| (ranges, key.1.as_slice())),
                                key.2,
                            )
                            .take(room)
                            .collect::<Vec<usize>>(),
                    );
                    shared.insert(key, Rc::clone(&row));
                    row
                }
            };
            let Some(next) = demand.checked_add(row.len()) else {
                return Self::refused(Unfinished::Exhausted(Exhaustion {
                    budget: Budget::MemorySsaCells,
                    limit: context.budget().limit(Budget::MemorySsaCells),
                    demand: usize::MAX,
                }));
            };
            if let Some(exhaustion) = context.budget().check(Budget::MemorySsaCells, next) {
                warn!(
                    "memory SSA exceeded its definition budget; {exhaustion}; skipping memory analysis for this function"
                );
                return Self::refused(exhaustion.into());
            }
            demand = next;
            clobbers.push(row);
        }
        mem_ssa.index_bounds = index_bounds;

        // Phases 2 and 3: place memory phis and rename every location's
        // versions.
        if mem_ssa
            .construct_versions(eh, &graph, &clobbers, context.probe())
            .is_err()
        {
            return Self::refused(Unfinished::Interrupted);
        }

        mem_ssa
    }

    /// Withholds a partial structure: the configured cell limit or index
    /// range was exceeded, or the host's interrupt stopped the build.
    fn refused(unfinished: Unfinished) -> Self {
        let mut empty = Self::new();
        empty.unfinished = Some(unfinished);
        empty
    }

    /// Returns whether an access to `one` may touch `other`: whether the two
    /// may alias ([`MemoryLocation::may_alias`]), except that a static field -
    /// the runtime's own state, a program's static variable - is no cell of
    /// the function's own frame ([`FrameAnchors::cell`]) nor of the stack
    /// arguments its callers pass ([`FunctionFacts::stack_arguments`]), and
    /// that two locations whose footprints do not overlap
    /// ([`Footprint::overlaps`]) touch no byte in common: a pointer into one
    /// object against one into another, or memory the function lets go of -
    /// escaped memory, an access through a number or a pointer of unknown
    /// pointees - against a frame cell or a stack argument no escaped
    /// address reaches.
    ///
    /// A call that states it reaches escaped memory touches what it was
    /// handed and what the program let escape, and carries its stack
    /// arguments as operands: a spill kept across it in a frame whose
    /// address it never saw holds what was stored there, and so does a
    /// parameter's slot the function reuses as a local. A tail call reads
    /// the stack arguments as its callee's ([`MemoryLocator::classify`]).
    ///
    /// # Arguments
    ///
    /// * `one` - One accessed location.
    /// * `other` - The other.
    #[must_use]
    pub fn may_alias(&self, one: &MemoryLocation<T>, other: &MemoryLocation<T>) -> bool {
        self.may_alias_interned(
            (one, self.location_ids.get(one).copied()),
            (other, self.location_ids.get(other).copied()),
            true,
        )
    }

    /// [`Self::may_alias`] of the locations interned as `one` and `other`
    /// ([`Self::location_id`]): what a caller asking it of many pairs asks
    /// without hashing either location again. `true` where either id names
    /// no interned location, which nothing places apart from any other.
    ///
    /// # Arguments
    ///
    /// * `one` - One accessed location's id.
    /// * `other` - The other's.
    #[must_use]
    pub fn may_alias_ids(&self, one: usize, other: usize) -> bool {
        match (
            self.ordered_locations.get(one),
            self.ordered_locations.get(other),
        ) {
            (Some(first), Some(second)) => {
                self.may_alias_interned((first, Some(one)), (second, Some(other)), true)
            }
            _ => true,
        }
    }

    /// [`Self::may_alias`] of two locations, each with its interned id
    /// where it has one: whether an access to `one`, made where an address of
    /// the frame has `left` the function or not yet, may touch `other`
    /// ([`Footprint::overlaps`]). Before one has, an access through memory
    /// the function lets go of reaches no byte of the frame: nothing outside
    /// the function can name one.
    ///
    /// # Arguments
    ///
    /// * `one` - The location the access is made to, and its id.
    /// * `other` - The other location, and its id.
    /// * `left` - Whether an address of the frame has left the function
    ///   where the access to `one` is made; `true` where nothing orders the
    ///   two.
    fn may_alias_interned(
        &self,
        (one, one_id): (&MemoryLocation<T>, Option<usize>),
        (other, other_id): (&MemoryLocation<T>, Option<usize>),
        left: bool,
    ) -> bool {
        // A cell of the frame, or of the stack arguments the callers pass,
        // which the function owns while it runs as it owns its frame: no
        // caller holds the address of its callee's parameters.
        let in_frame = |location: &MemoryLocation<T>| {
            self.frame.as_ref().is_some_and(|anchors| {
                anchors.cell(location).is_some()
                    || self
                        .arguments
                        .clone()
                        .is_some_and(|bits| anchors.always_within(location, bits))
            })
        };
        let field =
            |location: &MemoryLocation<T>| matches!(location, MemoryLocation::StaticField(_));
        one.may_alias(other)
            // A static field - the runtime's own state, a program's static
            // variable - is no cell of the frame, escaped or not.
            && !(field(one) && in_frame(other))
            && !(field(other) && in_frame(one))
            && self
                .placed(one, one_id)
                .zip(self.placed(other, other_id))
                .is_none_or(|(one, other)| one.overlaps(other, left))
    }

    /// What an access to `location` may touch ([`MemoryLocation::footprint`]),
    /// as the build placed it: `None` where no footprint can set two
    /// locations apart, which the build placed nothing for, and for a
    /// location no operation names.
    ///
    /// # Arguments
    ///
    /// * `location` - The location accessed.
    #[must_use]
    pub fn footprint(&self, location: &MemoryLocation<T>) -> Option<&Footprint> {
        self.placed(location, self.location_ids.get(location).copied())
    }

    /// The points-to relation the footprints were placed by, where a
    /// footprint can set two locations apart: what the function's pointers
    /// are judged by wherever this memory is.
    #[must_use]
    pub fn points_to(&self) -> Option<&PointsTo> {
        self.relation.as_deref()
    }

    /// Where an address of the function's frame leaves it, by the relation
    /// the footprints were placed by ([`EscapedFrom::of`]); `None` where
    /// they were placed by none ([`Self::points_to`]).
    #[must_use]
    pub const fn frame_left(&self) -> Option<&EscapedFrom> {
        self.left.as_ref()
    }

    /// [`Self::footprint`] of `location`, interned as `id` where it is.
    /// Escaped memory's footprint is what it is whatever the relation
    /// ([`Footprint::ESCAPED`]): placed alike where no access of the
    /// function names it, so the footprints were worked out without it.
    fn placed(&self, location: &MemoryLocation<T>, id: Option<usize>) -> Option<&Footprint> {
        id.and_then(|id| self.footprints.get(id)).or_else(|| {
            (matches!(location, MemoryLocation::Escaped) && !self.footprints.is_empty())
                .then_some(&ESCAPED_FOOTPRINT)
        })
    }

    /// Returns `true` when `location` lies in read-only image data: its
    /// contents are the image's bytes wherever the function reads them.
    #[must_use]
    pub fn is_immutable(&self, location: &MemoryLocation<T>) -> bool {
        self.location_ids
            .get(location)
            .is_some_and(|&id| self.is_immutable_id(id))
    }

    /// Tests a canonical interned cell without hashing host metadata again.
    pub fn is_immutable_id(&self, id: usize) -> bool {
        self.immutable.contains(id)
    }

    /// Returns the budget the build ran out of, when it did.
    #[must_use]
    pub const fn exhaustion(&self) -> Option<Exhaustion> {
        match self.unfinished {
            Some(unfinished) => unfinished.exhaustion(),
            None => None,
        }
    }

    /// The budget that left the analysis telling fewer locations apart than
    /// it could, where one did: the object the points-to relation the
    /// footprints read made one cell for being named in more bytes than
    /// [`Budget::ObjectCells`] ([`PointsTo::coarsened`]), whose locations
    /// are told apart no further, or the range fixpoint
    /// ([`Budget::RangeRounds`]) that would have bounded the indexes, whose
    /// accesses each reach every cell of their base.
    ///
    /// [`Budget::ObjectCells`]: crate::analysis::budget::Budget::ObjectCells
    /// [`Budget::RangeRounds`]: crate::analysis::budget::Budget::RangeRounds
    #[must_use]
    pub const fn coarsened(&self) -> Option<Exhaustion> {
        self.coarsened
    }

    /// Why the build stopped short, when it did: the budget it ran out of, or
    /// the host's interrupt. Such a structure is empty, and a consumer finds
    /// nothing in it to do.
    #[must_use]
    pub const fn unfinished(&self) -> Option<Unfinished> {
        self.unfinished
    }

    /// Whether the host's interrupt stopped the build. Such a structure is
    /// empty as one past its budget is, says nothing of the function, and the
    /// run it is part of fails.
    #[must_use]
    pub const fn interrupted(&self) -> bool {
        matches!(self.unfinished, Some(Unfinished::Interrupted))
    }

    /// Returns the memory phi nodes at a block.
    #[must_use]
    pub fn memory_phis(&self, block: usize) -> &[MemoryPhi<T>] {
        self.memory_phis.get(block).map_or(&[], Vec::as_slice)
    }

    /// Returns the memory phi that merges the location interned as `location`
    /// at `block`, if the block merges it.
    ///
    /// The phi a [`MemoryDefSite::Phi`] names, found without hashing a
    /// location: a walk back through a cell's merges asks this once per phi it
    /// passes.
    #[must_use]
    pub fn memory_phi(&self, block: usize, location: usize) -> Option<&MemoryPhi<T>> {
        let at = self
            .phi_locations
            .get(block)?
            .binary_search(&location)
            .ok()?;
        self.memory_phis.get(block)?.get(at)
    }

    /// Returns all memory operations.
    #[must_use]
    pub fn operations(&self) -> &[MemoryOp<T>] {
        &self.operations
    }

    /// Returns all unique memory locations.
    #[must_use]
    pub fn locations(&self) -> &FxHashSet<MemoryLocation<T>> {
        &self.locations
    }

    /// Returns the memory version at block entry for a location.
    ///
    /// The version every instruction in the block before the first write to the
    /// location reads. Where the block merges the location, that is its memory
    /// phi's version: the phi defines it at the block's entry.
    #[must_use]
    pub fn version_at_entry(&self, location: &MemoryLocation<T>, block: usize) -> Option<u32> {
        let id = *self.location_ids.get(location)?;
        self.entry_versions.get(block, id)
    }

    /// Returns the memory version at block exit for a location.
    #[must_use]
    pub fn version_at_exit(&self, location: &MemoryLocation<T>, block: usize) -> Option<u32> {
        let id = *self.location_ids.get(location)?;
        self.exit_versions.get(block, id)
    }

    /// Returns the version reaching a position immediately before an instruction.
    ///
    /// The instruction at `instruction` has not executed. A position equal to
    /// the block's instruction count denotes its normal exit. Earlier
    /// may-alias stores, calls and barriers contribute their versions, and
    /// block-entry phis and exception-entry unknowns retain their identities.
    /// The first interior mutable-state query derives a bounded index from
    /// existing definitions in one linear pass. Later queries allocate nothing
    /// and binary-search a location/position row. Entry and exit use the
    /// canonical boundary tables directly. A cell unchanged within its block
    /// uses the entry version, including read-only image cells. Block-boundary
    /// consumers build no such index.
    ///
    /// # Arguments
    ///
    /// * `location` - The memory cell whose state is requested.
    /// * `block` - The block containing the observation.
    /// * `instruction` - The position before which state is observed.
    ///
    /// # Returns
    ///
    /// The reaching version, or `None` for an unknown cell, unreachable block,
    /// invalid position, unrepresentable version or exhausted analysis. A
    /// version identifies state; it does not prove that the state's bytes are known.
    #[must_use]
    pub fn version_before(
        &self,
        location: &MemoryLocation<T>,
        block: usize,
        instruction: usize,
    ) -> Option<u32> {
        let id = self.location_ids.get(location).copied()?;
        self.version_before_id(id, block, instruction)
    }

    /// Queries one canonical cell by its analysis-local identity.
    ///
    /// Entry and exit boundaries use the canonical tables. Interior queries
    /// initialize a shared instruction-point index on first use.
    pub fn version_before_id(&self, id: usize, block: usize, instruction: usize) -> Option<u32> {
        let row = self.block_operations.get(block)?;
        if instruction > row.instructions {
            return None;
        }
        let entry = self.entry_versions.get(block, id)?;
        let exit = self.exit_versions.get(block, id);
        if instruction == 0 || exit == Some(entry) {
            return Some(entry);
        }
        if instruction == row.instructions {
            return exit;
        }
        let writes = self.instruction_versions().get(block)?;
        let mut low = 0usize;
        let mut high = writes.len();
        while low < high {
            let middle = low.saturating_add(high.saturating_sub(low) / 2);
            let write = writes.get(middle)?;
            if (write.location, write.instruction) < (id, instruction) {
                low = middle.saturating_add(1);
            } else {
                high = middle;
            }
        }
        if let Some(write) = low.checked_sub(1).and_then(|last| writes.get(last))
            && write.location == id
        {
            return u32::try_from(write.version).ok();
        }
        Some(entry)
    }

    /// Indexes writes by location and instruction position on first use.
    ///
    /// Existing definition order already sorts each block's writes. The index
    /// borrows the same immutable body and needs no second memory representation.
    fn instruction_versions(&self) -> &[Vec<VersionWrite>] {
        if let Some(index) = self.write_versions.get() {
            return index;
        }
        let mut blocks: Vec<Vec<VersionWrite>> = (0..self.block_operations.len())
            .map(|_| Vec::new())
            .collect();
        for (location, definitions) in self.definitions.iter().enumerate() {
            for (version, definition) in definitions.iter().enumerate() {
                if let MemoryDefSite::Store { block, instr } = definition
                    && let Some(writes) = blocks.get_mut(*block)
                {
                    writes.push(VersionWrite {
                        location,
                        instruction: *instr,
                        version,
                    });
                }
            }
        }

        self.write_versions.get_or_init(|| blocks)
    }

    /// The values the index of the access at `instruction` of `block` holds
    /// where the access is made, under the guards it lies under: for a
    /// store, what the build set its clobbers apart by, and for a load, a
    /// read or a read and write, what bounds the bytes it may read. `None`
    /// for an access through no index, or one the build read no range for.
    ///
    /// # Arguments
    ///
    /// * `block` - The block holding the store.
    /// * `instruction` - The store's position in it.
    #[must_use]
    pub fn index_bound(&self, block: usize, instruction: usize) -> Option<&ValueRange> {
        self.index_bounds.get(&(block, instruction))
    }

    /// Whether the instruction at `instruction` of `block` gives `location`
    /// a new version: writes it, or may.
    ///
    /// The one answer to what an operation clobbers: the locations it
    /// defines, every location those may alias that no region, footprint or
    /// index range sets apart, and none of the read-only image cells. `true`
    /// for a location or position the analysis does not know, which nothing
    /// places apart.
    ///
    /// # Arguments
    ///
    /// * `location` - The cell asked about.
    /// * `block` - The block holding the instruction.
    /// * `instruction` - The instruction's position in it.
    #[must_use]
    pub fn redefines(
        &self,
        location: &MemoryLocation<T>,
        block: usize,
        instruction: usize,
    ) -> bool {
        match (
            self.version_before(location, block, instruction),
            self.version_before(location, block, instruction.saturating_add(1)),
        ) {
            (Some(before), Some(after)) => before != after,
            _ => true,
        }
    }

    /// Returns every location with the definition site of the version that
    /// enters `block`, in the order the locations first appear in the function.
    ///
    /// The batch form of [`Self::version_at_entry`] followed by
    /// [`Self::definition`] for each location: it never hashes a location. A
    /// location with no version at the block's entry, as in a block the
    /// function's entry does not reach, is left out.
    pub fn entry_definitions(
        &self,
        block: usize,
    ) -> impl Iterator<Item = (&MemoryLocation<T>, MemoryDefSite)> {
        self.ordered_locations
            .iter()
            .enumerate()
            .filter_map(move |(id, location)| {
                let version = self.entry_versions.get(block, id)?;
                Some((location, self.defined_at(id, version)?))
            })
    }

    /// Returns the definition site for a memory version.
    #[must_use]
    pub fn definition(&self, version: &MemoryVersion<T>) -> Option<MemoryDefSite> {
        self.definition_of(&version.location, version.version)
    }

    /// Returns the definition of a borrowed cell's analysis-local version.
    ///
    /// Avoids cloning target field metadata when walking memory dependencies.
    #[must_use]
    pub fn definition_of(
        &self,
        location: &MemoryLocation<T>,
        version: u32,
    ) -> Option<MemoryDefSite> {
        self.defined_at(*self.location_ids.get(location)?, version)
    }

    /// Returns the canonical classified memory operation at an instruction.
    ///
    /// Uses block-local binary search. Unclassified instructions and invalid
    /// positions return `None`.
    #[must_use]
    pub fn operation_at(&self, block: usize, instruction: usize) -> Option<&MemoryOp<T>> {
        let row = self
            .operations
            .get(self.block_operations.get(block)?.operations.clone())?;
        let index = row
            .binary_search_by_key(&instruction, MemoryOp::instr)
            .ok()?;
        row.get(index)
    }

    /// Resolves a borrowed cell to this analysis's interned identity.
    pub fn location_id(&self, location: &MemoryLocation<T>) -> Option<usize> {
        self.location_ids.get(location).copied()
    }

    /// Borrows a canonical cell without copying host metadata.
    pub fn location_by_id(&self, id: usize) -> Option<&MemoryLocation<T>> {
        self.ordered_locations.get(id)
    }

    /// The values the load at `instruction` of `block` of `ssa` may read:
    /// what each store to its location that may reach it wrote, through the
    /// memory phis that merge them, each once, in value order.
    ///
    /// `None` where anything else may define what it reads: the function's
    /// entry or the image, a write that only may be to the location (a call,
    /// a store through an address the alias relation cannot tell from the
    /// location's), an exception handler's entry, which the protected region
    /// may have left at any point, or a store of more than one value; and
    /// where the instruction is no load of one location.
    #[must_use]
    pub fn stored_values(
        &self,
        ssa: &SsaFunction<T>,
        block: usize,
        instruction: usize,
    ) -> Option<Vec<SsaVarId>> {
        let load = self
            .operation_at(block, instruction)
            .filter(|operation| operation.is_load())?;
        let location = self.location_id(load.location()?)?;
        let mut pending = vec![self.version_before_id(location, block, instruction)?];
        let mut seen = FxHashSet::default();
        let mut stored = Vec::new();
        while let Some(version) = pending.pop() {
            if !seen.insert(version) {
                continue;
            }
            match self.defined_at(location, version)? {
                MemoryDefSite::Store { block, instr } => {
                    let store = self
                        .operation_at(block, instr)
                        .filter(|operation| operation.is_store())?;
                    if self.location_id(store.location()?)? != location {
                        return None;
                    }
                    let mut written = Vec::new();
                    ssa.block(block)?
                        .instructions()
                        .get(instr)?
                        .op()
                        .for_each_addressed_access(|access| {
                            if access.writes {
                                written.push(access.value);
                            }
                        });
                    let [Some(value)] = written[..] else {
                        return None;
                    };
                    stored.push(value);
                }
                MemoryDefSite::Phi { block } => pending.extend(
                    self.memory_phi(block, location)?
                        .operands
                        .iter()
                        .map(|operand| operand.version),
                ),
                MemoryDefSite::Entry
                | MemoryDefSite::Image
                | MemoryDefSite::ExceptionEntry { .. } => return None,
            }
        }
        stored.sort_unstable();
        stored.dedup();
        Some(stored)
    }

    /// Returns the definition site of every version of the location interned
    /// as `location`, in version order: every operation and merge that gives
    /// it a new version, and where it starts. Empty for an id the analysis
    /// interned no location for.
    ///
    /// # Arguments
    ///
    /// * `location` - The location's id ([`Self::location_id`]).
    #[must_use]
    pub fn definition_sites(&self, location: usize) -> &[MemoryDefSite] {
        self.definitions.get(location).map_or(&[], Vec::as_slice)
    }

    /// Returns the definition site of `version` of the location interned as
    /// `location`.
    pub fn defined_at(&self, location: usize, version: u32) -> Option<MemoryDefSite> {
        let version = usize::try_from(version).ok()?;
        self.definitions.get(location)?.get(version).copied()
    }

    /// Defines the next version of the location interned as `location` at
    /// `site`, and returns its number.
    ///
    /// A location's versions are numbered from zero in the order they are
    /// defined, which is the position of their site in its row of
    /// [`Self::definitions`].
    fn define(&mut self, location: usize, site: MemoryDefSite) -> u32 {
        let Some(versions) = self.definitions.get_mut(location) else {
            return 0;
        };
        let version = u32::try_from(versions.len()).unwrap_or(u32::MAX);
        versions.push(site);
        version
    }

    /// The interned ids of the locations `op` invalidates, in location order:
    /// each location it defines and every location those may alias, except the
    /// read-only image cells, which nothing can write.
    ///
    /// Only the locations `index` names as candidates are tested: those it
    /// leaves out are ones [`MemoryLocation::may_alias`] already sets apart
    /// from every location `op` defines.
    ///
    /// `bounded`, where the function's ranges are known, holds them and the
    /// values each index `op` writes through holds where it is made, in the
    /// order of its defined locations: an indexed access reaches only the
    /// cells its index can carry it to. A candidate's own index is bounded
    /// by what holds of it everywhere, since the cell may be read where that
    /// index has moved on.
    ///
    /// `left` is whether an address of the frame has left the function
    /// where `op` writes ([`EscapedFrom`]): before, a write through memory
    /// the function lets go of reaches no cell of the frame.
    fn clobbered_by<'a>(
        &'a self,
        op: &'a MemoryOp<T>,
        index: &AliasIndex,
        bounded: Option<(&'a ValueRanges, &'a [Option<ValueRange>])>,
        left: bool,
    ) -> impl Iterator<Item = usize> + 'a {
        // Each defined location's region, found once: a hash per candidate is
        // what this loop would otherwise spend most of its time on.
        type Defined<'d, T> = (
            &'d MemoryLocation<T>,
            Option<usize>,
            Option<MemoryRegion>,
            Option<&'d ValueRange>,
        );
        let defined: Vec<Defined<'a, T>> = op
            .defined_locations()
            .enumerate()
            .map(|(position, location)| {
                let id = self.location_ids.get(location).copied();
                let region = id.and_then(|id| self.regions.get(id).copied());
                let bound = bounded
                    .and_then(|(_, bounds)| bounds.get(position))
                    .and_then(Option::as_ref);
                (location, id, region, bound)
            })
            .collect();
        // Whether the written location, its index within `bound`, is apart
        // from the candidate, the candidate's index within what holds of it
        // everywhere.
        let apart = move |written: &MemoryLocation<T>,
                          bound: Option<&ValueRange>,
                          candidate: &MemoryLocation<T>| {
            match (bounded, written, candidate) {
                (
                    Some((ranges, _)),
                    MemoryLocation::Indirect(written),
                    MemoryLocation::Indirect(cell),
                ) => written.disjoint_within(
                    bound,
                    cell,
                    cell.index.and_then(|index| ranges.get(index)),
                ),
                _ => false,
            }
        };
        let mut candidates: Vec<usize> = Vec::new();
        for &(location, _, _, _) in &defined {
            index.candidates(location, self.ordered_locations.len(), &mut candidates);
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates.into_iter().filter(move |&id| {
            !self.immutable.contains(id)
                && self.ordered_locations.get(id).is_some_and(|candidate| {
                    defined
                        .iter()
                        .any(|&(location, defined_id, region, bound)| {
                            !self.regions_are_disjoint(id, region)
                                && self.may_alias_interned(
                                    (location, defined_id),
                                    (candidate, Some(id)),
                                    left,
                                )
                                && !apart(location, bound, candidate)
                        })
                })
        })
    }

    /// Whether footprints ([`MemoryLocation::footprint`]) can set two
    /// locations apart that their addresses leave may-aliasing: one reached
    /// through a value, which only the points-to relation places, against
    /// one of another base, or against escaped memory, which is asked about
    /// whether or not an access of the function names it: a block copy
    /// through addresses the function did not form reads what escaped memory
    /// holds ([`Self::may_alias`]). Every other location's footprint is any
    /// memory.
    fn footprints_may_separate(&self) -> bool {
        self.ordered_locations.iter().any(|location| {
            matches!(
                location,
                MemoryLocation::Indirect(IndirectLocation {
                    base: AddressBase::Value(_),
                    ..
                })
            )
        })
    }

    /// Whether the location interned as `id` and a location in the region
    /// `defined` (`None` for one the analysis has no region for) lie in regions
    /// that cannot be the same memory.
    ///
    /// The address expressions alone cannot say that a stack cell and an image
    /// cell are apart: the frame is addressed from a value and the image cell
    /// from a stated address, which [`IndirectLocation::may_alias`] must call
    /// a may-alias because a value can hold any address. Their *regions* say
    /// it - the frame is the stack the function was entered on and the image's
    /// cells are at addresses the host serves, and no frame of a running
    /// function lies in the image it was loaded from. This is where that is
    /// worth saying: a store to one otherwise defines a version of every
    /// location in the other, which is most of them.
    ///
    /// [`MemoryRegion::Unknown`] is disjoint from nothing - it is the answer
    /// for memory reached through a pointer, which may reach anywhere - so a
    /// location the analysis cannot place keeps clobbering everything.
    fn regions_are_disjoint(&self, id: usize, defined: Option<MemoryRegion>) -> bool {
        match (self.regions.get(id), defined) {
            (Some(&candidate), Some(other)) => candidate.is_apart_from(other),
            _ => false,
        }
    }

    /// Phase 1: Identify all memory operations in the SSA function.
    fn identify_memory_operations(&mut self, eh: &SsaCfg<'_, T>, machine: Machine) {
        let ssa = eh.ssa();
        self.block_operations = ssa
            .blocks()
            .iter()
            .map(|block| MemoryBlock {
                instructions: block.instructions().len(),
                operations: 0..0,
            })
            .collect();
        let initializers = Initializers::of_with_cfg(ssa, eh);
        let locator = MemoryLocator::new(ssa, machine).with_initializers(&initializers);
        for (block_idx, instr_idx, instr) in ssa.iter_instructions() {
            if let Some(mem_op) = locator.classify(instr.op(), block_idx, instr_idx) {
                for location in mem_op.accessed_locations() {
                    if self.locations.insert(location.clone()) {
                        self.location_ids
                            .insert(location.clone(), self.ordered_locations.len());
                        self.ordered_locations.push(location.clone());
                        self.definitions.push(Vec::new());
                    }
                }
                // Instructions are visited block by block, so a block's
                // operations are adjacent.
                let index = self.operations.len();
                if let Some(block) = self.block_operations.get_mut(block_idx) {
                    let range = &mut block.operations;
                    if range.start == range.end {
                        range.start = index;
                    }
                    range.end = index.saturating_add(1);
                }
                self.operations.push(mem_op);
            }
        }
    }

    /// Phases 2 and 3: places the memory phis and renames every location's
    /// versions, with the construction every SSA construction of the crate
    /// shares ([`Graph`]): each interned location a key, defined in every
    /// block an operation there clobbers it in.
    ///
    /// A definition of `L` is also a definition of every location it may
    /// alias, so each defining op defines all its clobbers, not just its own
    /// location: without that, an overlapping cell or a barrier's `Unknown`
    /// would receive no merge point and its version could survive a clobber.
    /// Phis are placed unpruned, at the iterated dominance frontier of each
    /// location's defining blocks and at each handler entry a block that
    /// throws to it defines the location in, where a throw brings every
    /// version the block may hold: the one it was entered with and each it
    /// defines. Version *numbering* is an opaque identity, not an ordering;
    /// consumers that need to recognise the entry version match
    /// [`MemoryDefSite::Entry`] via [`MemorySsa::definition`].
    ///
    /// # Arguments
    ///
    /// * `eh` - Exception-aware CFG the construction reads.
    /// * `graph` - The graph facts of `eh` ([`Graph::of_cfg`]).
    /// * `clobbers` - The locations each operation defines, by operation.
    /// * `probe` - What placement and renaming ask, every so many steps,
    ///   whether to stop.
    ///
    /// # Errors
    ///
    /// [`Interrupted`] where the probe stopped the construction.
    fn construct_versions(
        &mut self,
        eh: &SsaCfg<'_, T>,
        graph: &Graph,
        clobbers: &[Rc<[usize]>],
        probe: Probe<'_>,
    ) -> Result<(), Interrupted> {
        let block_count = eh.node_count();
        if block_count == 0 {
            return Ok(());
        }
        let locations = self.ordered_locations.len();
        // Each location's defining blocks, gathered as they come and each
        // set built at once from its sorted blocks: an operation clobbers
        // many locations, and a set grown block by block costs a search
        // per clobber.
        let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); locations];
        for (op, clobbered) in self.operations.iter().zip(clobbers) {
            for &id in clobbered.iter() {
                if let Some(blocks) = def_blocks.get_mut(id) {
                    blocks.push(op.block());
                }
            }
        }
        let defs: BTreeMap<u32, BTreeSet<usize>> = def_blocks
            .into_iter()
            .zip(0u32..)
            .filter(|(blocks, _)| !blocks.is_empty())
            .map(|(mut blocks, key)| {
                blocks.sort_unstable();
                blocks.dedup();
                (key, blocks.into_iter().collect())
            })
            .collect();
        let placements = graph.place(&defs, None, probe)?;
        self.memory_phis = vec![Vec::new(); block_count];
        self.phi_locations = vec![Vec::new(); block_count];
        self.entry_versions = VersionTable::new(block_count, locations);
        self.exit_versions = VersionTable::new(block_count, locations);
        let mut versions = Versions {
            memory: self,
            eh,
            clobbers,
            probe,
            steps: 0,
            stopped: false,
        };
        let walked = graph.walk(&placements, &Asked::default(), &mut versions);
        if walked.interrupted {
            return Err(Interrupted);
        }
        // The walk gave each visited block's placed phis their versions in
        // placement order, so a block's `n`th placement is its `n`th phi.
        let mut next = vec![0usize; block_count];
        for (&(block, _), operands) in placements.iter().zip(walked.phis) {
            let Some(index) = next.get_mut(block).map(|next| {
                let index = *next;
                *next = next.saturating_add(1);
                index
            }) else {
                continue;
            };
            let Some(phi) = self
                .memory_phis
                .get_mut(block)
                .and_then(|phis| phis.get_mut(index))
            else {
                continue;
            };
            // The phi has no operand yet, and the walk's list becomes its
            // own: an operand nothing reaches is none.
            phi.operands = operands
                .into_iter()
                .filter_map(|(predecessor, edge, version)| {
                    Some(MemoryPhiOperand {
                        predecessor,
                        version: version?,
                        exceptional: edge == PhiEdge::Exceptional,
                    })
                })
                .collect();
        }
        Ok(())
    }

    /// Returns statistics about the Memory SSA.
    #[must_use]
    pub fn stats(&self) -> MemorySsaStats {
        let total_phis = self.memory_phis.iter().map(Vec::len).sum();
        let store_count = self
            .operations
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    MemoryOp::Store { .. } | MemoryOp::ReadWrite { .. } | MemoryOp::Write { .. }
                )
            })
            .count();
        let load_count = self.operations.iter().filter(|op| op.is_load()).count();
        let barrier_count = self
            .operations
            .iter()
            .filter(|op| matches!(op, MemoryOp::Barrier { .. } | MemoryOp::Initializing { .. }))
            .count();
        let accesses_count = self
            .operations
            .iter()
            .filter(|op| matches!(op, MemoryOp::Accesses { .. }))
            .count();

        MemorySsaStats {
            location_count: self.locations.len(),
            memory_phi_count: total_phis,
            store_count,
            load_count,
            barrier_count,
            accesses_count,
            version_count: self.definitions.iter().map(Vec::len).sum(),
        }
    }
}

impl<T: Target> Default for MemorySsa<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics about Memory SSA.
#[derive(Debug, Clone, Copy)]
pub struct MemorySsaStats {
    /// Number of unique memory locations tracked.
    pub location_count: usize,
    /// Number of memory phi nodes placed.
    pub memory_phi_count: usize,
    /// Number of store operations.
    pub store_count: usize,
    /// Number of load operations.
    pub load_count: usize,
    /// Number of barriers: calls nobody described, opaque memory operations
    /// ([`MemoryOp::Barrier`]) and static accesses that may run a type
    /// initializer ([`MemoryOp::Initializing`]).
    pub barrier_count: usize,
    /// Number of operations touching several placed locations
    /// ([`MemoryOp::Accesses`]): described calls, block and object
    /// operations, each defining the locations it may write.
    pub accesses_count: usize,
    /// Total number of memory versions.
    pub version_count: usize,
}

/// SSA identities and memory versions retained along one analysis path.
///
/// Stores invalidate every location they may overwrite; loads resolve exact or
/// must-aliasing cells. The payload names an SSA definition rather than copying
/// its current evaluated value. An executor that revisits definitions uses
/// store-time value snapshots rather than reading this identity's later value.
///
/// # Examples
///
/// ```
/// use analyssa::{
///     analysis::memory::{MemoryLocation, MemoryState},
///     ir::variable::SsaVarId,
///     testing::MockTarget,
/// };
/// let mut state = MemoryState::<MockTarget>::new();
/// let value = SsaVarId::from_index(0);
/// let field = MemoryLocation::StaticField(1);
/// state.store(field.clone(), value, 1);
/// assert_eq!(state.load(&field), Some(value));
/// state.forget(&MemoryLocation::Unknown);
/// assert!(state.load(&field).is_none());
/// ```
#[derive(Debug, Clone)]
pub struct MemoryState<T: Target> {
    /// Current memory values: location -> (version, value as SSA variable).
    values: MemoryCells<T, (u32, SsaVarId)>,
}

impl<T: Target> MemoryState<T> {
    /// Creates a new empty memory state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            values: MemoryCells::new(),
        }
    }

    /// Records a memory store, overwriting any previous value for `location`.
    ///
    /// # Arguments
    ///
    /// * `location` - The cell being written.
    /// * `value` - SSA variable holding the stored value.
    /// * `version` - Memory version this store produces for the location.
    ///
    /// Whatever the store may overwrite is forgotten first: a cell that only
    /// may alias `location` no longer holds what was stored to it, and keeping
    /// it would answer a later load with a value this store may have replaced.
    pub fn store(&mut self, location: MemoryLocation<T>, value: SsaVarId, version: u32) {
        self.values.store(location, (version, value));
    }

    /// Forgets every value a write to `location` may change: each tracked
    /// cell that may alias it.
    ///
    /// # Arguments
    ///
    /// * `location` - The memory written, or [`MemoryLocation::Unknown`] for
    ///   a write that may reach anything.
    pub fn forget(&mut self, location: &MemoryLocation<T>) {
        self.values.forget(location);
    }

    /// Loads from a memory location, resolving through must-aliasing cells.
    ///
    /// A direct hit on `location` wins immediately. Otherwise the stored cells
    /// that must-alias the query are considered, and because several can hold
    /// different values, the most recently stored version wins, with the lower
    /// SSA id breaking a tie. That rule is deterministic, which matters because
    /// the downstream pipeline is content-addressed and must not depend on the
    /// hasher's per-instance seed.
    ///
    /// # Arguments
    ///
    /// * `location` - The cell to read.
    ///
    /// # Returns
    ///
    /// The SSA variable holding the value, or `None` if nothing is known.
    #[must_use]
    pub fn load(&self, location: &MemoryLocation<T>) -> Option<SsaVarId> {
        self.values
            .load(location, |(version, value)| (*version, Reverse(*value)))
            .map(|(_, value)| *value)
    }

    /// Returns the current version for a location, if known.
    #[must_use]
    pub fn version(&self, location: &MemoryLocation<T>) -> Option<u32> {
        self.values.direct(location).map(|(v, _)| *v)
    }

    /// Checks if any stored location may alias the given location.
    #[must_use]
    pub fn has_may_alias(&self, location: &MemoryLocation<T>) -> bool {
        self.values.has_may_alias(location)
    }

    /// Clears all memory state.
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// Returns the number of tracked locations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if no memory is being tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl<T: Target> Default for MemoryState<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of alias analysis between two memory locations.
///
/// Three outcomes are possible based on the precision of the location descriptions:
/// - `MustAlias`: Proven to refer to the same memory cell
/// - `MayAlias`: Cannot prove they are different (conservative approximation)
/// - `NoAlias`: Proven to refer to different memory cells
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum AliasResult {
    /// The two memory locations definitely refer to different memory cells.
    /// This is the strongest result and enables optimization.
    NoAlias,
    /// The two locations MAY refer to the same memory cell (conservative).
    /// Analysis must assume they could alias.
    MayAlias,
    /// The two locations definitely refer to the same memory cell.
    /// This requires proof (e.g., same static field, same object + same field).
    MustAlias,
}

/// Performs alias analysis between two memory locations.
///
/// Collapses the two boolean predicates into the three-valued [`AliasResult`]:
/// [`must_alias`](MemoryLocation::must_alias) proves `MustAlias`, else
/// [`may_alias`](MemoryLocation::may_alias) gives `MayAlias`, else the locations
/// are proven disjoint and the result is `NoAlias`.
///
/// # Arguments
///
/// * `loc1` - First location.
/// * `loc2` - Second location.
///
/// # Returns
///
/// The three-valued alias relationship between the two locations.
#[must_use]
pub fn analyze_alias<T: Target>(loc1: &MemoryLocation<T>, loc2: &MemoryLocation<T>) -> AliasResult {
    if loc1.must_alias(loc2) {
        AliasResult::MustAlias
    } else if loc1.may_alias(loc2) {
        AliasResult::MayAlias
    } else {
        AliasResult::NoAlias
    }
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU16, ptr, sync::Arc};

    use crate::{
        PointerSize,
        analysis::{
            address::AddressBase,
            budget::Unfinished,
            cache::{MemorySsaOf, PointsToOf},
            context::AnalysisContext,
            memory::{
                AliasIndex, IndirectLocation, MemoryDefSite, MemoryLocation, MemoryLocator,
                MemoryOp, MemorySsa,
            },
            pointsto::{Footprint, Object},
            range::ValueRange,
            ranges::ValueRanges,
        },
        ir::{
            CallData, Callee, ConstValue,
            function::{SsaBlockBuilder, SsaDefSpec, SsaFunction, SsaFunctionBuilder},
            ops::{
                AccessMode, CallAccess, CallEffects, CallLocation, CallMemory, CmpKind,
                PointeeExtent, SsaOp,
            },
            store::Held,
            variable::{DefSite, SsaVarId, VariableOrigin, VariableRole},
        },
        testing::{MACHINE, MockTarget, MockType, TripsAt, stored_then_jumps_fixture},
    };

    /// **A call's counted pointee is as wide as the number its count
    /// holds.** A call writing through its first argument as many bytes as
    /// its second counts, handed a value the function was entered with,
    /// every bit cleared and four set into it (`(n & 0) | 4`), writes a
    /// four-byte location there. The control: the value as the function was
    /// entered with it, any number, writes a location of no stated width.
    #[test]
    fn a_calls_counted_pointee_is_as_wide_as_its_count_holds() {
        let widths = |settled: bool| {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
            let entered = |ssa: &mut SsaFunction<MockTarget>, ty: MockType| {
                ssa.create_variable(VariableOrigin::EntryLiveIn, 0, DefSite::entry(), ty)
            };
            let pointer = entered(builder.function_mut(), MockType::Ptr);
            let handed = entered(builder.function_mut(), MockType::I32);
            let call = builder
                .in_block(0, |block| {
                    let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, value: i32| {
                        block.emit_def(SsaDefSpec::tmp(MockType::I32), |dest| SsaOp::Const {
                            dest,
                            value: ConstValue::I32(value),
                        })
                    };
                    let count = if settled {
                        let none = word(block, 0)?;
                        let cleared =
                            block.emit_def(SsaDefSpec::tmp(MockType::I32), |dest| SsaOp::And {
                                dest,
                                left: handed,
                                right: none,
                                flags: None,
                            })?;
                        let four = word(block, 4)?;
                        block.emit_def(SsaDefSpec::tmp(MockType::I32), |dest| SsaOp::Or {
                            dest,
                            left: cleared,
                            right: four,
                            flags: None,
                        })?
                    } else {
                        handed
                    };
                    let mut effects = CallEffects::unknown();
                    effects.calls_back = false;
                    effects.memory = CallMemory::Only(vec![CallAccess {
                        location: CallLocation::Pointee {
                            arg: 0,
                            extent: PointeeExtent::InArgument {
                                index: 1,
                                element_bytes: 1,
                            },
                        },
                        access: AccessMode::Write,
                    }]);
                    Ok(SsaOp::from(
                        CallData::new(None, Callee::Direct(7), vec![pointer, count])
                            .with_effects(effects),
                    ))
                })
                .unwrap();
            let ssa = builder.function_mut().clone();
            let Some(MemoryOp::Accesses { accesses, .. }) =
                MemoryLocator::new(&ssa, MACHINE).classify(&call, 0, 0)
            else {
                panic!("a call stating its memory touches its locations");
            };
            accesses
                .into_iter()
                .map(|(location, _)| match location {
                    MemoryLocation::Indirect(cell) => cell.size_bits,
                    other => panic!("a pointee is no {other:?}"),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(widths(true), vec![Some(32)]);
        assert_eq!(
            widths(false),
            vec![None],
            "control: a count the function was entered with"
        );
    }

    /// **A bounded index keeps an access off the cells its range misses.**
    /// `-O0` x86-64's `cfg[i] = ..` stores a byte at `fp + i - 32` with the
    /// counter `i` kept at `fp - 4`; the accesses alone may alias, since `i`
    /// could be anything, but with `i` in `[0, 7]` the store reaches
    /// `fp - 32` through `fp - 25` and leaves the counter alone. The controls:
    /// a range reaching the counter, an index nothing bounds, and a range so
    /// wide the address may wrap each prove nothing.
    #[test]
    fn a_bounded_index_keeps_an_access_off_the_cells_its_range_misses() {
        let index = SsaVarId::from_index(9);
        let store = IndirectLocation::new(
            AddressBase::Local(0),
            Some(index),
            1,
            -32 * 8,
            Some(8),
            None,
            PointerSize::Bit64,
        );
        let counter = IndirectLocation::new(
            AddressBase::Local(0),
            None,
            0,
            -4 * 8,
            Some(32),
            None,
            PointerSize::Bit64,
        );
        assert!(store.may_alias(&counter), "the accesses alone may alias");
        // Asked from either side, the range is the indexed access's own.
        let within = |range: Option<ValueRange>| {
            let forward = store.disjoint_within(range.as_ref(), &counter, None);
            let backward = counter.disjoint_within(None, &store, range.as_ref());
            assert_eq!(forward, backward, "one answer from either side");
            forward
        };
        assert!(
            within(Some(ValueRange::bounded(0, 7))),
            "the counter's own bound keeps them apart"
        );
        assert!(
            within(Some(ValueRange::bounded(-3, 7))),
            "an index below the base is apart too"
        );
        assert!(
            !within(Some(ValueRange::bounded(0, 28))),
            "control: a range reaching the counter"
        );
        assert!(!within(None), "control: an index nothing bounds");
        assert!(
            !within(Some(ValueRange::bounded(i64::MIN, i64::MAX))),
            "control: a range the address may wrap over"
        );
    }

    /// **A store through a guarded index leaves the cells it cannot reach.**
    /// `-O0` code keeps an array and its loop counter in one frame: `a[i] = 0`
    /// stores four bytes at `p + 4i - 64`, `i` the counter's 32 bits
    /// extended, under the loop's guard `i <u 8`,
    /// and the counter lives at `p - 4`. The accesses alone may alias, so the
    /// store gave the counter a new version, and a reload of it after the
    /// store was not the value read before. Under the guard the store reaches
    /// `p - 64` through `p - 33`, and the counter keeps its version. The
    /// controls: a guard of `i <u 16`, which lets the store reach the
    /// counter, and no guard at all.
    #[test]
    fn a_store_through_a_guarded_index_leaves_the_cells_it_cannot_reach() {
        let counter_kept = |bound: Option<i64>| {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
            let pointer = builder.function_mut().create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            let count = builder.function_mut().create_variable(
                VariableOrigin::Argument(1),
                0,
                DefSite::entry(),
                MockType::U32,
            );
            let at = |base: SsaVarId, index: Option<SsaVarId>, offset: i64| {
                move |dest: SsaVarId| SsaOp::PtrAdd {
                    dest,
                    base,
                    index,
                    stride: if index.is_some() { 4 } else { 0 },
                    offset,
                    result_type: MockType::Ptr,
                }
            };
            let index = builder
                .in_block(0, |block| {
                    let index = block.conv(
                        SsaDefSpec::tmp(MockType::U64),
                        count,
                        MockType::U64,
                        false,
                        true,
                    )?;
                    let counter =
                        block.emit_def(SsaDefSpec::tmp(MockType::Ptr), at(pointer, None, -4))?;
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), counter, MockType::I32)?;
                    match bound {
                        Some(bound) => {
                            let limit = block.const_i64(SsaDefSpec::tmp(MockType::U64), bound)?;
                            block.branch_cmp(index, limit, CmpKind::Lt, true, 1, 2)?;
                        }
                        None => block.jump(1)?,
                    }
                    Ok(index)
                })
                .unwrap();
            builder
                .in_block(1, |block| {
                    let element = block.emit_def(
                        SsaDefSpec::tmp(MockType::Ptr),
                        at(pointer, Some(index), -64),
                    )?;
                    let zero = block.const_i32(SsaDefSpec::tmp(MockType::I32), 0)?;
                    block.store_indirect(element, zero, MockType::I32)?;
                    block.jump(2)
                })
                .unwrap();
            builder.in_block(2, |block| block.ret(None)).unwrap();
            let ssa = builder.finish().unwrap();
            let memory = MemorySsa::build(&ssa, &AnalysisContext::new(MACHINE));
            let counter = memory
                .operations()
                .iter()
                .find_map(|operation| match operation {
                    MemoryOp::Load { location, .. } => Some(location.clone()),
                    _ => None,
                })
                .unwrap();
            let entry = memory.version_at_entry(&counter, 1);
            assert!(entry.is_some(), "the counter is versioned");
            entry == memory.version_at_exit(&counter, 1)
        };
        assert!(
            counter_kept(Some(8)),
            "the guard keeps the store off the counter"
        );
        assert!(
            !counter_kept(Some(16)),
            "control: a guard that reaches the counter"
        );
        assert!(!counter_kept(None), "control: an index nothing bounds");
    }

    /// **An access off a value the frame does not reach leaves the frame's
    /// own cells.** A local at `sp - 8` is read, and a store then goes
    /// through an address formed one of four ways; the local keeps its version
    /// exactly where nothing the address is computed from points into the
    /// frame ([`PointsTo::footprint`], [`PointsTo::moved_by`]). Through a
    /// number loaded back from another cell of the frame it does. The
    /// controls: the entry stack pointer moved to the local by integer
    /// arithmetic, and an index computed from the local's address, which takes
    /// the store into the frame whatever its base - a number, or memory the
    /// function allocates.
    ///
    /// [`PointsTo::footprint`]: crate::analysis::pointsto::PointsTo::footprint
    /// [`PointsTo::moved_by`]: crate::analysis::pointsto::PointsTo::moved_by
    #[test]
    fn an_access_off_a_value_the_frame_does_not_reach_leaves_its_cells() {
        #[derive(Clone, Copy)]
        enum Formed {
            Number,
            FrameArithmetic,
            NumberIndexedByFrame,
            AllocationIndexedByFrame,
        }
        let local_kept = |formed: Formed| {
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
            let at = |base: SsaVarId, index: Option<SsaVarId>, offset: i64| {
                move |dest: SsaVarId| SsaOp::PtrAdd {
                    dest,
                    base,
                    index,
                    stride: u64::from(index.is_some()),
                    offset,
                    result_type: MockType::Ptr,
                }
            };
            let pointer = |operand: SsaVarId| {
                move |dest: SsaVarId| SsaOp::IntToPtr {
                    dest,
                    operand,
                    target: MockType::Ptr,
                }
            };
            let integer = |operand: SsaVarId| {
                move |dest: SsaVarId| SsaOp::PtrToInt {
                    dest,
                    operand,
                    target: MockType::U64,
                }
            };
            let address = builder
                .in_block(0, |block| {
                    let local =
                        block.emit_def(SsaDefSpec::tmp(MockType::Ptr), at(stack, None, -8))?;
                    block.load_indirect(SsaDefSpec::tmp(MockType::I64), local, MockType::I64)?;
                    let spare =
                        block.emit_def(SsaDefSpec::tmp(MockType::Ptr), at(stack, None, -16))?;
                    let number = block.const_i64(SsaDefSpec::tmp(MockType::U64), 0x7fff_0000)?;
                    block.store_indirect(spare, number, MockType::U64)?;
                    let loaded = block.load_indirect(
                        SsaDefSpec::tmp(MockType::U64),
                        spare,
                        MockType::U64,
                    )?;
                    let address = match formed {
                        Formed::Number => {
                            block.emit_def(SsaDefSpec::tmp(MockType::Ptr), pointer(loaded))?
                        }
                        Formed::FrameArithmetic => {
                            let base =
                                block.emit_def(SsaDefSpec::tmp(MockType::U64), integer(stack))?;
                            let eight = block.const_i64(SsaDefSpec::tmp(MockType::U64), 8)?;
                            let moved = block.sub(SsaDefSpec::tmp(MockType::U64), base, eight)?;
                            block.emit_def(SsaDefSpec::tmp(MockType::Ptr), pointer(moved))?
                        }
                        Formed::NumberIndexedByFrame => {
                            let base =
                                block.emit_def(SsaDefSpec::tmp(MockType::Ptr), pointer(loaded))?;
                            let index =
                                block.emit_def(SsaDefSpec::tmp(MockType::U64), integer(local))?;
                            block.emit_def(
                                SsaDefSpec::tmp(MockType::Ptr),
                                at(base, Some(index), 0),
                            )?
                        }
                        Formed::AllocationIndexedByFrame => {
                            let size = block.const_i64(SsaDefSpec::tmp(MockType::U64), 64)?;
                            let base = block.emit_def(SsaDefSpec::tmp(MockType::Ptr), |dest| {
                                SsaOp::LocalAlloc {
                                    dest,
                                    size,
                                    zeroed: false,
                                }
                            })?;
                            let to =
                                block.emit_def(SsaDefSpec::tmp(MockType::U64), integer(local))?;
                            let from =
                                block.emit_def(SsaDefSpec::tmp(MockType::U64), integer(base))?;
                            let index = block.sub(SsaDefSpec::tmp(MockType::U64), to, from)?;
                            block.emit_def(
                                SsaDefSpec::tmp(MockType::Ptr),
                                at(base, Some(index), 0),
                            )?
                        }
                    };
                    block.jump(1)?;
                    Ok(address)
                })
                .unwrap();
            builder
                .in_block(1, |block| {
                    let zero = block.const_i64(SsaDefSpec::tmp(MockType::I64), 0)?;
                    block.store_indirect(address, zero, MockType::I64)?;
                    block.jump(2)
                })
                .unwrap();
            builder.in_block(2, |block| block.ret(None)).unwrap();
            let ssa = builder.finish().unwrap();
            let memory = MemorySsa::build(&ssa, &AnalysisContext::new(MACHINE));
            let local = memory
                .operations()
                .iter()
                .find_map(|operation| match operation {
                    MemoryOp::Load { location, .. } => Some(location.clone()),
                    _ => None,
                })
                .unwrap();
            let entry = memory.version_at_entry(&local, 1);
            assert!(entry.is_some(), "the local is versioned");
            entry == memory.version_at_exit(&local, 1)
        };
        assert!(
            local_kept(Formed::Number),
            "a number loaded back names no cell of the frame"
        );
        assert!(
            !local_kept(Formed::FrameArithmetic),
            "control: the stack pointer moved to the local"
        );
        assert!(
            !local_kept(Formed::NumberIndexedByFrame),
            "control: a number indexed by the local's address"
        );
        assert!(
            !local_kept(Formed::AllocationIndexedByFrame),
            "control: an allocation indexed by the local's distance from it"
        );
    }

    /// **An address formed before the frame's leaves no byte of the frame.**
    /// A call's result, a value of unknown pointees, indexes a table in the
    /// image after the function stores the address of its frame byte `-48`
    /// in the image, which lets the frame go from there up; the local at
    /// `-40` among those bytes keeps its version across the table's store
    /// where the call came before the frame's address left, as nothing
    /// outside the function could name the local then. The control: the
    /// call after it, whose result may be a difference reaching the local.
    #[test]
    fn an_address_formed_before_the_frame_left_reaches_none_of_it() {
        let local_kept = |formed_after: bool| {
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
            let at = |base: SsaVarId, index: Option<SsaVarId>, offset: i64| {
                move |dest: SsaVarId| SsaOp::PtrAdd {
                    dest,
                    base,
                    index,
                    stride: if index.is_some() { 4 } else { 1 },
                    offset,
                    result_type: MockType::Ptr,
                }
            };
            let symbol = |address: u32| {
                move |dest: SsaVarId| SsaOp::Const {
                    dest,
                    value: ConstValue::Symbol(address),
                }
            };
            let index = builder
                .in_block(0, |block| {
                    let call = |block: &mut SsaBlockBuilder<'_, MockTarget>| {
                        block.call(
                            SsaDefSpec::tmp(MockType::I64),
                            Callee::Direct(7),
                            Vec::new(),
                        )
                    };
                    let early = if formed_after {
                        None
                    } else {
                        Some(call(block)?)
                    };
                    let parameters =
                        block.emit_def(SsaDefSpec::tmp(MockType::Ptr), at(stack, None, -48))?;
                    let global = block.emit_def(SsaDefSpec::tmp(MockType::Ptr), symbol(0x2000))?;
                    block.store_indirect(global, parameters, MockType::Ptr)?;
                    let local =
                        block.emit_def(SsaDefSpec::tmp(MockType::Ptr), at(stack, None, -40))?;
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), local, MockType::I32)?;
                    let index = match early {
                        Some(index) => index,
                        None => call(block)?,
                    };
                    block.jump(1)?;
                    Ok(index)
                })
                .unwrap();
            builder
                .in_block(1, |block| {
                    let table = block.emit_def(SsaDefSpec::tmp(MockType::Ptr), symbol(0x3000))?;
                    let element = block
                        .emit_def(SsaDefSpec::tmp(MockType::Ptr), at(table, Some(index), 0))?;
                    let zero = block.const_i64(SsaDefSpec::tmp(MockType::I32), 0)?;
                    block.store_indirect(element, zero, MockType::I32)?;
                    block.jump(2)
                })
                .unwrap();
            builder.in_block(2, |block| block.ret(None)).unwrap();
            let ssa = builder.finish().unwrap();
            let memory = MemorySsa::build(&ssa, &AnalysisContext::new(MACHINE));
            let local = memory
                .operations()
                .iter()
                .find_map(|operation| match operation {
                    MemoryOp::Load { location, .. } => Some(location.clone()),
                    _ => None,
                })
                .unwrap();
            let entry = memory.version_at_entry(&local, 1);
            assert!(entry.is_some(), "the local is versioned");
            entry == memory.version_at_exit(&local, 1)
        };
        assert!(
            local_kept(false),
            "an index formed before the frame's address left"
        );
        assert!(
            !local_kept(true),
            "control: an index formed after the frame's address left"
        );
    }

    /// **A value read before the frame's address left holds none of it.**
    /// The function reads its frame byte `-52`, then stores that byte's
    /// address in the image, which lets the frame go from there up, and at
    /// its end stores in the cell what it reads from the image: what the
    /// cell holds is then anything memory let go of holds, its own address
    /// among them, as far as the flow-insensitive relation can tell. Read
    /// before, the value held no address of the frame, since none was out
    /// in memory yet ([`PointsTo::frameless`]), and hands none out; a write
    /// through it - an index into a table in the image, the address of a
    /// store, of a fill of a length nothing bounds - leaves the local at
    /// `-40`, among the bytes let go, its version. The control reads the cell
    /// after its address left, which may give back the frame's own address.
    ///
    /// [`PointsTo::frameless`]: crate::analysis::pointsto::PointsTo::frameless
    #[test]
    fn a_value_read_before_the_frame_left_holds_none_of_it() {
        #[derive(Clone, Copy, Debug)]
        enum Used {
            Index,
            Address,
            Fill,
        }
        let local_kept = |read_after: bool, used: Used| {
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
            let at = |base: SsaVarId, index: Option<SsaVarId>, offset: i64| {
                move |dest: SsaVarId| SsaOp::PtrAdd {
                    dest,
                    base,
                    index,
                    stride: if index.is_some() { 4 } else { 1 },
                    offset,
                    result_type: MockType::Ptr,
                }
            };
            let symbol = |address: u32| {
                move |dest: SsaVarId| SsaOp::Const {
                    dest,
                    value: ConstValue::Symbol(address),
                }
            };
            let (index, cell) = builder
                .in_block(0, |block| {
                    let cell =
                        block.emit_def(SsaDefSpec::tmp(MockType::Ptr), at(stack, None, -52))?;
                    let three = block.const_i64(SsaDefSpec::tmp(MockType::I32), 3)?;
                    block.store_indirect(cell, three, MockType::I32)?;
                    let read = |block: &mut SsaBlockBuilder<'_, MockTarget>| {
                        block.load_indirect(SsaDefSpec::tmp(MockType::I32), cell, MockType::I32)
                    };
                    let early = if read_after { None } else { Some(read(block)?) };
                    let global = block.emit_def(SsaDefSpec::tmp(MockType::Ptr), symbol(0x2000))?;
                    block.store_indirect(global, cell, MockType::Ptr)?;
                    let local =
                        block.emit_def(SsaDefSpec::tmp(MockType::Ptr), at(stack, None, -40))?;
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), local, MockType::I32)?;
                    let index = match early {
                        Some(index) => index,
                        None => read(block)?,
                    };
                    block.jump(1)?;
                    Ok((index, cell))
                })
                .unwrap();
            builder
                .in_block(1, |block| {
                    let zero = block.const_i64(SsaDefSpec::tmp(MockType::I32), 0)?;
                    match used {
                        Used::Index => {
                            let table =
                                block.emit_def(SsaDefSpec::tmp(MockType::Ptr), symbol(0x3000))?;
                            let element = block.emit_def(
                                SsaDefSpec::tmp(MockType::Ptr),
                                at(table, Some(index), 0),
                            )?;
                            block.store_indirect(element, zero, MockType::I32)?;
                        }
                        Used::Address => {
                            block.store_indirect(index, zero, MockType::I32)?;
                        }
                        Used::Fill => {
                            let size = block.load_indirect(
                                SsaDefSpec::tmp(MockType::U64),
                                index,
                                MockType::U64,
                            )?;
                            block.init_blk(index, zero, size, None)?;
                        }
                    }
                    block.jump(2)
                })
                .unwrap();
            builder
                .in_block(2, |block| {
                    let other = block.emit_def(SsaDefSpec::tmp(MockType::Ptr), symbol(0x2004))?;
                    let fetched = block.load_indirect(
                        SsaDefSpec::tmp(MockType::Ptr),
                        other,
                        MockType::Ptr,
                    )?;
                    block.store_indirect(cell, fetched, MockType::Ptr)?;
                    block.ret(None)
                })
                .unwrap();
            let ssa = builder.finish().unwrap();
            let memory = MemorySsa::build(&ssa, &AnalysisContext::new(MACHINE));
            let relation = memory.points_to().unwrap();
            assert!(
                relation.get(index.as_u32()).iter().any(|&pointee| relation
                    .cell(pointee)
                    .is_some_and(|(object, at)| object == Object::Frame && at == Some(-52))),
                "the relation's set holds the cell's own address either way"
            );
            assert_eq!(relation.frameless(index), !read_after);
            assert_eq!(relation.holds_frame_address(index), read_after);
            assert_eq!(
                matches!(relation.reach(index), Footprint::Placed { spans, .. }
                    if spans.iter().any(|(object, _)| *object == Object::Frame)),
                read_after,
                "what a walk through it reaches"
            );
            let local = memory
                .operations()
                .iter()
                .find_map(|operation| match operation {
                    MemoryOp::Load { location, .. }
                        if memory.footprint(location).is_some_and(|footprint| {
                            matches!(footprint, Footprint::Placed { spans, .. }
                                if spans == &[(Object::Frame, Some((-40, -36)))])
                        }) =>
                    {
                        Some(location.clone())
                    }
                    _ => None,
                })
                .unwrap();
            let entry = memory.version_at_entry(&local, 1);
            assert!(entry.is_some(), "the local is versioned");
            entry == memory.version_at_exit(&local, 1)
        };
        for used in [Used::Index, Used::Address, Used::Fill] {
            assert!(
                local_kept(false, used),
                "{used:?}: read before the frame's address left"
            );
            assert!(
                !local_kept(true, used),
                "control, {used:?}: read after the frame's address left"
            );
        }
    }

    /// **A store finds every location it may alias among its candidates.**
    /// Thousands of locations drawn from a fixed sequence: indirect accesses
    /// off slots, arguments, stated addresses and values, in two address
    /// spaces, with and without an index term or a width, some reaching past
    /// the top of the address space, and unknown and escaped memory. Every
    /// location one may alias ([`MemoryLocation::may_alias`], the oracle) is
    /// one of its candidates ([`AliasIndex::candidates`]).
    #[test]
    fn a_store_finds_every_location_it_may_alias_among_its_candidates() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let bases = [
            AddressBase::Local(0),
            AddressBase::Local(1),
            AddressBase::Argument(0),
            AddressBase::Symbol,
            AddressBase::Number,
            AddressBase::Value(SsaVarId::from_index(1)),
            AddressBase::Value(SsaVarId::from_index(2)),
        ];
        let mut checked = 0usize;
        for _ in 0..200 {
            let count = usize::try_from(next(40)).unwrap_or(0).saturating_add(1);
            let mut pick = |bound: u64| usize::try_from(next(bound)).unwrap_or(0);
            let locations: Vec<MemoryLocation<MockTarget>> = (0..count)
                .map(|_| match pick(12) {
                    0 => MemoryLocation::Unknown,
                    1 => MemoryLocation::Escaped,
                    _ => {
                        let base = bases.get(pick(bases.len() as u64)).copied();
                        let offset = match pick(10) {
                            0 => i64::MAX.saturating_sub(16),
                            at => i64::try_from(at).unwrap_or(0).saturating_mul(16),
                        };
                        MemoryLocation::Indirect(IndirectLocation::new(
                            base.unwrap_or(AddressBase::Symbol),
                            (pick(4) == 0).then(|| SsaVarId::from_index(5)),
                            4,
                            offset.saturating_sub(64),
                            [None, Some(8), Some(16), Some(32), Some(64)]
                                .get(pick(5))
                                .copied()
                                .flatten(),
                            (pick(5) == 0).then_some(NonZeroU16::MIN),
                            PointerSize::Bit64,
                        ))
                    }
                })
                .collect();
            let index = AliasIndex::of(&locations);
            for one in &locations {
                let mut candidates = Vec::new();
                index.candidates(one, locations.len(), &mut candidates);
                for (id, other) in locations.iter().enumerate() {
                    if one.may_alias(other) {
                        assert!(candidates.contains(&id), "{one:?} may alias {other:?}");
                        checked = checked.saturating_add(1);
                    }
                }
            }
        }
        assert!(
            checked > 10_000,
            "the sequence exercises the index: {checked}"
        );
    }

    /// **A store to one slot of a run is a candidate of itself alone.** A
    /// thousand 32-bit stores to consecutive offsets of one frame slot, an
    /// initialiser, set each other apart by offset: each store's candidates
    /// are the one location it names, not the thousand.
    #[test]
    fn a_store_to_one_cell_of_a_run_has_itself_alone_for_a_candidate() {
        let locations: Vec<MemoryLocation<MockTarget>> = (0..1000i64)
            .map(|at| {
                MemoryLocation::Indirect(IndirectLocation::new(
                    AddressBase::Local(0),
                    None,
                    0,
                    at.saturating_mul(32),
                    Some(32),
                    None,
                    PointerSize::Bit64,
                ))
            })
            .collect();
        let index = AliasIndex::of(&locations);
        for (id, location) in locations.iter().enumerate() {
            let mut candidates = Vec::new();
            index.candidates(location, locations.len(), &mut candidates);
            assert_eq!(candidates, vec![id]);
        }
    }

    /// Builds actual ordered writes to one mutable cell, followed by return.
    fn writes(count: usize) -> MemorySsa<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let pointer = builder.function_mut().create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        builder
            .in_block(0, |block| {
                let value = block.const_i32(SsaDefSpec::tmp(MockType::I32), 42)?;
                for _ in 0..count {
                    block.store_indirect(pointer, value, MockType::I32)?;
                }
                block.ret(None)
            })
            .unwrap();
        let ssa = builder.finish().unwrap();
        MemorySsa::build(&ssa, &AnalysisContext::new(MACHINE))
    }

    /// **An interrupt stops the build, which keeps nothing of it.** Six
    /// hundred blocks rename in twelve hundred steps, so the probe is asked
    /// once, at the step [`Probe::STEPS`]: tripped, the build is empty,
    /// interrupted and no exhaustion, and a function's kept analyses do not
    /// keep it; not tripped, the same build is whole and kept.
    #[test]
    fn an_interrupted_build_is_empty_and_not_kept() {
        let ssa = stored_then_jumps_fixture(600);
        let tripped = TripsAt::new(1);
        let stopping = AnalysisContext::new(MACHINE).with_interrupt(&tripped);
        let stopped = MemorySsa::build(&ssa, &stopping);
        assert_eq!(tripped.asks(), 1);
        assert!(stopped.interrupted());
        assert_eq!(stopped.unfinished(), Some(Unfinished::Interrupted));
        assert_eq!(
            stopped.exhaustion(),
            None,
            "an interruption is no exhaustion"
        );
        assert!(stopped.operations().is_empty(), "nothing partial is kept");

        // No access goes through an index, so no range is asked for.
        let ranges = || -> Result<ValueRanges, Unfinished> { Ok(ValueRanges::default()) };
        let holder = Held::new();
        let kept = |context: &AnalysisContext<'_>| {
            let key = context.key();
            MemorySsaOf::of(
                &ssa,
                context,
                key.as_ref(),
                Some(&holder),
                || PointsToOf::of(&ssa, context, key.as_ref(), Some(&holder)),
                ranges,
            )
        };
        let first = kept(&stopping);
        assert!(first.interrupted());
        assert!(!Arc::ptr_eq(&first, &kept(&stopping)), "not kept");

        let never = TripsAt::new(usize::MAX);
        let running = AnalysisContext::new(MACHINE).with_interrupt(&never);
        let built = kept(&running);
        assert_eq!(never.asks(), 1);
        assert_eq!(built.unfinished(), None);
        assert!(!built.operations().is_empty());
        assert!(Arc::ptr_eq(&built, &kept(&running)), "kept");
    }

    /// Interior queries initialize the write index once and reuse the exact versions.
    #[test]
    fn canonical_point_index_is_lazy_and_reusable() {
        let memory = writes(4096);
        let location = memory.location_by_id(0).unwrap();
        assert!(memory.write_versions.get().is_none());
        let version = memory.version_before(location, 0, 4096).unwrap();
        assert_eq!(
            memory.definition_of(location, version),
            Some(MemoryDefSite::Store {
                block: 0,
                instr: 4095
            })
        );
        let index = memory.write_versions.get().unwrap();
        assert_eq!(memory.version_before(location, 0, 4096), Some(version));
        assert!(ptr::eq(index, memory.write_versions.get().unwrap()));
    }

    /// Entry and exit queries use canonical tables without constructing a write index.
    #[test]
    fn canonical_point_boundaries_need_no_index_allocation() {
        let memory = writes(4);
        let location = memory.location_by_id(0).unwrap();
        for (instruction, expected) in [
            (0, memory.version_at_entry(location, 0)),
            (6, memory.version_at_exit(location, 0)),
        ] {
            assert_eq!(memory.version_before(location, 0, instruction), expected);
            assert!(memory.write_versions.get().is_none());
        }
    }
}

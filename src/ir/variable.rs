//! SSA variable representation, identifiers, and per-function allocation.
//!
//! This module defines the fundamental types for representing variables in SSA form.
//! Each SSA variable has a unique identifier within its function and is assigned
//! exactly once (the defining property of SSA), enabling precise data-flow tracking.
//!
//! # Key Types
//!
//! | Type | Purpose |
//! |------|---------|
//! | [`SsaVarId`] | Lightweight niche-bearing handle for O(1) variable lookup |
//! | [`VariableOrigin`] | Tracks the CIL source: argument, local, or phi node |
//! | [`SsaVariable`] | Full metadata: ID, origin, version, type, def/use sites |
//! | [`DefSite`] / [`UseSite`] | Location tracking for def-use chain construction |
//! | [`FunctionVarAllocator`] | Produces dense contiguous IDs within a function |
//!
//! # Design Rationale
//!
//! ## Dense Variable IDs
//!
//! SSA variables use dense sequential IDs (0, 1, 2, ...) within each function.
//! This enables O(1) lookup via `variables[id.index()]` and efficient `BitSet`
//! operations, at the cost of reindexing when variables are removed.
//!
//! ## Variable Origins
//!
//! CIL has three sources of values that become SSA variables:
//!
//! 1. **Arguments** - Method parameters (including `this` for instance methods)
//! 2. **Locals** - Local variables declared in the method signature
//! 3. **Phi** - Phi node results (synthetic, no corresponding CIL instruction)
//!
//! Stack temporaries and other intermediate values use `Phi` origin.
//!
//! ## Address-Taken Variables
//!
//! Variables whose address is taken (`ldarga`, `ldloca`) are marked `address_taken`.
//! These may be modified through pointers and cannot participate in certain
//! SSA optimizations (copy propagation, dead store elimination, etc.).
//!
//! ## Def-Use Chains
//!
//! Each `SsaVariable` records its definition site ([`DefSite`]) and all use sites
//! ([`UseSite`]). This enables direct def-use chain traversal without scanning
//! all instructions, supporting dead code elimination and constant propagation.

use std::{cmp::Ordering, fmt, num::NonZeroU32};

#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{ir::shared::Shared, target::Target};

/// Unique identifier for an SSA variable.
///
/// This is a lightweight handle into the variable table, providing O(1) access
/// to variable metadata. Variable IDs are dense and sequential within each
/// [`SsaFunction`](crate::ir::function::SsaFunction) (0, 1, 2, ...), enabling
/// direct indexing into the variables vector.
///
/// # Memory Layout
///
/// Internally a [`NonZeroU32`] storing the bitwise complement of the index.
/// This gives `SsaVarId` a niche, so `Option<SsaVarId>` is 4 bytes instead of
/// 8/16, which matters because many [`SsaOp`](crate::ir::SsaOp) operands are
/// `Option<SsaVarId>` (e.g. optional flags destinations). Indices are dense and
/// per-function, so the 32-bit range (~4.29 billion) is never exhausted; the
/// two highest indices are reserved (one as the [`PLACEHOLDER`](Self::PLACEHOLDER)
/// sentinel, one as the `Option` niche).
///
/// # Construction
///
/// Variable IDs are allocated by [`FunctionVarAllocator`] through
/// [`SsaFunction::create_variable()`](crate::ir::function::SsaFunction::create_variable).
/// Use [`SsaVarId::from_index()`] only to reconstruct IDs from stored indices.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SsaVarId(NonZeroU32);

impl SsaVarId {
    /// A sentinel value representing an uninitialized or placeholder variable ID.
    ///
    /// This is used during phi placement and other construction phases where a
    /// real variable ID hasn't been assigned yet. Placeholder IDs must be replaced
    /// with real IDs before the SSA function is finalized.
    ///
    /// Encoded as the reserved top of the index range (`u32::MAX - 1`), stored
    /// as the complement value `1` ([`NonZeroU32::MIN`]).
    pub const PLACEHOLDER: Self = Self(NonZeroU32::MIN);

    /// Returns `true` if this is the placeholder sentinel value.
    #[must_use]
    pub const fn is_placeholder(self) -> bool {
        self.0.get() == NonZeroU32::MIN.get()
    }

    /// Creates an `SsaVarId` from an index value.
    ///
    /// This is the primary way to construct variable IDs. In production code,
    /// IDs are allocated by [`FunctionVarAllocator`] to ensure dense, sequential
    /// numbering within each function. This method is also used to reconstruct
    /// IDs from stored indices (e.g., in BitSets).
    ///
    /// The index is stored as its bitwise complement so that index `0` becomes a
    /// non-zero value (giving the type its `Option` niche). Indices at or above
    /// the reserved top of the range collapse onto [`PLACEHOLDER`](Self::PLACEHOLDER);
    /// dense per-function indices never reach that far.
    ///
    /// # Arguments
    ///
    /// * `index` - The index value for this variable ID
    #[must_use]
    pub const fn from_index(index: usize) -> Self {
        // `!idx` is zero only when `idx == u32::MAX`; that single unrepresentable
        // index folds onto the placeholder sentinel rather than panicking.
        let idx = index as u32;
        match NonZeroU32::new(!idx) {
            Some(stored) => Self(stored),
            None => Self::PLACEHOLDER,
        }
    }

    /// Returns the underlying index.
    ///
    /// In production code, this index is dense and contiguous within a function
    /// (0, 1, 2, ...), enabling O(1) lookup via `variables[id.index()]`.
    #[must_use]
    pub const fn index(self) -> usize {
        // Undo the complement encoding applied in `from_index`.
        (!self.0.get()) as usize
    }

    /// Returns the underlying index as a `u32`.
    ///
    /// Identical to [`Self::index`] but in the `u32` domain the complement
    /// encoding guarantees, for hosts that persist compact value ids.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        !self.0.get()
    }
}

/// Reads a compact value id back as a variable id, as [`SsaVarId::from_index`]
/// does: the two ids at the reserved top of the range read as
/// [`SsaVarId::PLACEHOLDER`].
impl From<u32> for SsaVarId {
    fn from(index: u32) -> Self {
        Self::from_index(index as usize)
    }
}

/// Writes a variable id as the compact value id hosts persist, as
/// [`SsaVarId::as_u32`] does.
impl From<SsaVarId> for u32 {
    fn from(var: SsaVarId) -> Self {
        var.as_u32()
    }
}

impl Default for SsaVarId {
    fn default() -> Self {
        Self::from_index(0)
    }
}

impl PartialOrd for SsaVarId {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SsaVarId {
    fn cmp(&self, other: &Self) -> Ordering {
        // Order by logical index, not by the complement-encoded storage (which
        // would reverse the ordering).
        self.index().cmp(&other.index())
    }
}

/// Serializes as the logical index, not the internal representation.
///
/// `SsaVarId` stores the bitwise complement of its index to give the type an
/// `Option` niche. That encoding is an internal layout optimization, so the wire
/// format is the index itself - deriving would publish the complement and pin it
/// as the on-disk format forever.
#[cfg(feature = "serde")]
impl Serialize for SsaVarId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.as_u32())
    }
}

/// Deserializes from the logical index; see [`SsaVarId`]'s `Serialize` impl.
#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for SsaVarId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let index = <u32 as Deserialize>::deserialize(deserializer)?;
        Ok(Self::from_index(index as usize))
    }
}

impl fmt::Debug for SsaVarId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.index())
    }
}

impl fmt::Display for SsaVarId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.index())
    }
}

/// The origin of an SSA variable - where it came from in the original CIL.
///
/// This enum tracks the semantic source of each SSA variable, which is useful
/// for debugging, optimization decisions, and mapping back to source code.
///
/// # CIL Variable Mapping
///
/// | CIL Instruction | Variable Origin |
/// |-----------------|-----------------|
/// | `ldarg.N`, `ldarg.s`, `ldarg` | `Argument(N)` |
/// | `ldloc.N`, `ldloc.s`, `ldloc` | `Local(N)` |
/// | Stack operations (add, call, etc.) | `Local(num_locals + K)` |
/// | Phi node result | `Phi` |
///
/// # Machine-code front ends
///
/// The four variants above describe a CIL method, which has a declared
/// signature and a declared local table. A machine-code lifter has neither: a
/// register read before any write in the function body is a value the caller
/// supplied, but its position in the (unrecovered) signature is unknown at lift
/// time. That case is [`EntryLiveIn`](Self::EntryLiveIn) - not `Argument`, which
/// would assert a signature position the lifter cannot yet know.
///
/// # Examples
///
/// ```rust
/// use analyssa::ir::variable::VariableOrigin;
///
/// let arg_origin = VariableOrigin::Argument(0);  // First method argument
/// let local_origin = VariableOrigin::Local(2);   // Third local variable
/// let phi_origin = VariableOrigin::Phi;          // From phi node
/// let live_in = VariableOrigin::EntryLiveIn;     // Caller-supplied, position unknown
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum VariableOrigin {
    /// Method argument (parameter).
    ///
    /// The index corresponds to the argument's position in the method signature.
    /// For instance methods, argument 0 is `this`.
    Argument(u16),

    /// Local variable declared in the method.
    ///
    /// The index corresponds to the local's position in the local variable
    /// signature (accessed via `ldloc`/`stloc`). `Local(idx)` always refers
    /// to a real CIL local. Stack temporaries and other synthetics use
    /// `Phi` origin instead.
    Local(u16),

    /// Result of a phi node at a control flow merge.
    ///
    /// Phi nodes are synthetic - they don't correspond to any CIL instruction
    /// but rather represent the merging of values from different control flow paths.
    Phi,

    /// A value live on entry to the function, supplied by the caller, whose
    /// position in the signature is not known.
    ///
    /// Produced by machine-code front ends for a storage location (typically a
    /// register) that is read before the function body ever writes it. Like
    /// [`Argument`](Self::Argument) it needs no definition in the body - the
    /// verifier treats it as entry-defined - but unlike `Argument` it makes no
    /// claim about argument position, because at lift time the calling
    /// convention has not been recovered.
    ///
    /// ABI recovery may later reclassify such a variable as a real
    /// `Argument(n)`; until it does, this is the honest description.
    EntryLiveIn,
}

impl VariableOrigin {
    /// Returns the rename group this origin belongs to by construction.
    ///
    /// Every version of one argument or local slot is a version of one
    /// variable during SSA renaming, so the slot itself names the group: argument `i`
    /// is group `i`, local `i` is group `num_args + i`. A phi or entry live-in
    /// has no slot, and its group (if any) is assigned by connectivity during
    /// reconstruction.
    ///
    /// # Arguments
    ///
    /// * `num_args` - The function's argument count, which offsets the locals.
    ///
    /// # Returns
    ///
    /// The group for an argument or local origin, `None` otherwise.
    #[must_use]
    pub const fn canonical_rename_group(self, num_args: usize) -> Option<u32> {
        match self {
            Self::Argument(index) => Some(index as u32),
            Self::Local(index) => Some((num_args as u32).saturating_add(index as u32)),
            Self::Phi | Self::EntryLiveIn => None,
        }
    }

    /// Returns `true` if this origin names one storage slot: an argument or a
    /// local.
    ///
    /// Only such an origin has a type of its own. [`Self::Phi`] and
    /// [`Self::EntryLiveIn`] are shared by every value that has no slot - every
    /// stack temporary, every merge, every register live on entry - so a type
    /// recorded against one of them is the type of whichever value happened to
    /// be first, and says nothing about the next.
    #[must_use]
    pub const fn names_a_slot(&self) -> bool {
        matches!(self, Self::Argument(_) | Self::Local(_))
    }

    /// Returns `true` if this is an argument origin.
    #[must_use]
    pub const fn is_argument(&self) -> bool {
        matches!(self, Self::Argument(_))
    }

    /// Returns `true` if this is a local variable origin.
    #[must_use]
    pub const fn is_local(&self) -> bool {
        matches!(self, Self::Local(_))
    }

    /// Returns `true` if this is a phi node result.
    #[must_use]
    pub const fn is_phi(&self) -> bool {
        matches!(self, Self::Phi)
    }

    /// Returns `true` if this is a caller-supplied value live on function entry.
    #[must_use]
    pub const fn is_entry_live_in(&self) -> bool {
        matches!(self, Self::EntryLiveIn)
    }

    /// Returns `true` if the caller supplies this value, so it needs no
    /// definition in the function body.
    ///
    /// True for both [`Argument`](Self::Argument) (position known) and
    /// [`EntryLiveIn`](Self::EntryLiveIn) (position not yet recovered).
    #[must_use]
    pub const fn is_caller_supplied(&self) -> bool {
        matches!(self, Self::Argument(_) | Self::EntryLiveIn)
    }

    /// Returns the argument index if this is an argument origin.
    #[must_use]
    pub const fn argument_index(&self) -> Option<u16> {
        match self {
            Self::Argument(idx) => Some(*idx),
            _ => None,
        }
    }

    /// Returns the local index if this is a local variable origin.
    #[must_use]
    pub const fn local_index(&self) -> Option<u16> {
        match self {
            Self::Local(idx) => Some(*idx),
            _ => None,
        }
    }
}

impl fmt::Display for VariableOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Argument(idx) => write!(f, "arg{idx}"),
            Self::Local(idx) => write!(f, "loc{idx}"),
            Self::Phi => write!(f, "phi"),
            Self::EntryLiveIn => write!(f, "livein"),
        }
    }
}

/// Per-function allocator for dense, contiguous SSA variable IDs.
///
/// Unlike the global `SsaVarId::from_index(0)` counter, this allocator produces IDs
/// starting from 0 that are contiguous within a single function. This enables
/// O(1) variable lookup via direct vector indexing: `variables[id.index()]`.
///
/// # Usage
///
/// ```rust
/// use analyssa::ir::variable::FunctionVarAllocator;
///
/// let mut alloc = FunctionVarAllocator::new();
/// let id0 = alloc.alloc(); // SsaVarId(0)
/// let id1 = alloc.alloc(); // SsaVarId(1)
/// assert_eq!(alloc.count(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FunctionVarAllocator {
    next_id: usize,
}

impl FunctionVarAllocator {
    /// Creates a new allocator starting from ID 0.
    #[must_use]
    pub fn new() -> Self {
        Self { next_id: 0 }
    }

    /// Creates a new allocator starting from a specific ID.
    ///
    /// Used when resuming allocation after compaction or when
    /// variables already exist with IDs 0..start_id.
    #[must_use]
    pub fn starting_from(start_id: usize) -> Self {
        Self { next_id: start_id }
    }

    /// Moves the next ID past a table of `len` rows, so the ID it hands out
    /// next is the index of the row that follows them.
    ///
    /// A function's table can be longer than the IDs allocated for it: rows
    /// appended through the table itself, or read from a function that carries
    /// a row naming no variable. An ID drawn from the allocator then names a
    /// row that already exists. Does nothing when the allocator is already past
    /// the table.
    pub fn advance_past(&mut self, len: usize) {
        self.next_id = self.next_id.max(len);
    }

    /// Allocates the next dense variable ID.
    pub fn alloc(&mut self) -> SsaVarId {
        let id = SsaVarId::from_index(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// Returns the number of IDs allocated so far.
    #[must_use]
    pub fn count(&self) -> usize {
        self.next_id
    }
}

impl Default for FunctionVarAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// Definition site of an SSA variable.
///
/// Records where in the program a variable is defined. For most variables,
/// this is a specific instruction within a block. For phi nodes, the definition
/// is at the block entry.
///
/// Every variable holds one, so its indices are held in 32 bits, as a
/// [`UseSite`]'s are, the instruction's past every real index where the
/// definition is at the block's entry: 8 bytes rather than 24. It serializes
/// as the block and an optional instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(from = "DefSiteWire", into = "DefSiteWire"))]
pub struct DefSite {
    /// The block where this variable is defined.
    block: u32,
    /// The instruction index within the block, [`Self::AT_ENTRY`] for a phi
    /// node or the function's entry, which are defined at the "top" of the
    /// block, before any real instructions execute.
    instruction: u32,
}

impl DefSite {
    /// The instruction index of a definition at its block's entry.
    const AT_ENTRY: u32 = u32::MAX;

    /// Creates a definition site for a regular instruction.
    #[must_use]
    pub fn instruction(block: usize, instr_idx: usize) -> Self {
        Self {
            block: narrowed(block),
            instruction: narrowed(instr_idx).min(Self::AT_ENTRY.saturating_sub(1)),
        }
    }

    /// Creates a definition site for a phi node (at block entry).
    #[must_use]
    pub fn phi(block: usize) -> Self {
        Self {
            block: narrowed(block),
            instruction: Self::AT_ENTRY,
        }
    }

    /// Creates a definition site for function entry (arguments and initialized locals).
    ///
    /// These are defined at the entry block (block 0) before any instructions.
    #[must_use]
    pub const fn entry() -> Self {
        Self {
            block: 0,
            instruction: Self::AT_ENTRY,
        }
    }

    /// Returns the block where the variable is defined.
    #[must_use]
    pub const fn block(&self) -> usize {
        self.block as usize
    }

    /// Returns the instruction index within the block, or `None` for a
    /// definition at the block's entry (a phi node, the function's entry).
    #[must_use]
    pub const fn index(&self) -> Option<usize> {
        if self.instruction == Self::AT_ENTRY {
            None
        } else {
            Some(self.instruction as usize)
        }
    }

    /// Returns `true` if this is a phi node definition.
    #[must_use]
    pub const fn is_phi(&self) -> bool {
        self.instruction == Self::AT_ENTRY
    }

    /// The same definition in `block`: at the same instruction, or at the
    /// block's entry.
    #[must_use]
    pub fn with_block(self, block: usize) -> Self {
        Self {
            block: narrowed(block),
            instruction: self.instruction,
        }
    }
}

impl fmt::Debug for DefSite {
    /// Writes the block and the optional instruction, as the site reads: the
    /// text a function's `Debug` form is digested from does not depend on
    /// how the site is held.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DefSite")
            .field("block", &self.block())
            .field("instruction", &self.index())
            .finish()
    }
}

/// [`DefSite`] as it is serialized: the block and an optional instruction.
#[cfg(feature = "serde")]
#[derive(Serialize, Deserialize)]
struct DefSiteWire {
    /// [`DefSite::block`].
    block: usize,
    /// [`DefSite::index`].
    instruction: Option<usize>,
}

#[cfg(feature = "serde")]
impl From<DefSiteWire> for DefSite {
    /// Reads the block and the optional instruction.
    fn from(wire: DefSiteWire) -> Self {
        wire.instruction.map_or_else(
            || Self::phi(wire.block),
            |instruction| Self::instruction(wire.block, instruction),
        )
    }
}

#[cfg(feature = "serde")]
impl From<DefSite> for DefSiteWire {
    /// Writes the block and the optional instruction.
    fn from(site: DefSite) -> Self {
        Self {
            block: site.block(),
            instruction: site.index(),
        }
    }
}

/// Use site of an SSA variable.
///
/// Records where in the program a variable is used (read).
///
/// Every variable keeps one per use, so a function holds as many as it has
/// operands: the indices are held in 32 bits, which a function's blocks and a
/// block's rows never outnumber (the tables indexed by them could not be held
/// in memory if they did), and the site is 12 bytes rather than 24.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct UseSite {
    /// The block where this variable is used.
    block: u32,
    /// The instruction index within the block, or the phi node's index in
    /// the block's phi node list for a phi operand.
    instruction: u32,
    /// Whether this use is in a phi node operand.
    is_phi_operand: bool,
}

impl UseSite {
    /// Creates a use site for a regular instruction.
    #[must_use]
    pub fn instruction(block: usize, instr_idx: usize) -> Self {
        Self::at(block, instr_idx, false)
    }

    /// Creates a use site for a phi node operand.
    #[must_use]
    pub fn phi_operand(block: usize, phi_idx: usize) -> Self {
        Self::at(block, phi_idx, true)
    }

    /// The site at `index` of `block`, a phi node's where `is_phi_operand`.
    fn at(block: usize, index: usize, is_phi_operand: bool) -> Self {
        Self {
            block: narrowed(block),
            instruction: narrowed(index),
            is_phi_operand,
        }
    }

    /// Returns the block where the variable is used.
    #[must_use]
    pub const fn block(&self) -> usize {
        self.block as usize
    }

    /// Returns the instruction index within the block, or the phi node's
    /// index in the block's phi node list for a phi operand.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.instruction as usize
    }

    /// Returns whether this use is in a phi node operand.
    #[must_use]
    pub const fn is_phi_operand(&self) -> bool {
        self.is_phi_operand
    }
}

/// `index` in the 32 bits a [`UseSite`] holds it in.
///
/// A function's blocks and a block's rows are indexed by `usize` but never
/// reach 2^32 (see [`UseSite`]); an index that did would be no index of a
/// function this process holds, and saturates to one past every real index
/// rather than wrapping onto one.
fn narrowed(index: usize) -> u32 {
    u32::try_from(index).unwrap_or(u32::MAX)
}

/// Complete metadata for an SSA variable.
///
/// Each SSA variable has exactly one definition and zero or more uses.
/// This structure bundles all metadata needed for analysis, optimization,
/// and code generation.
///
/// # Invariants
///
/// - `id.index()` equals the variable's position in `SsaFunction::variables`
///   (maintained by `create_variable` and `compact_variables`)
/// - Version 0 of arguments/locals is typically the value at function entry
/// - `def_site` is `None`-instruction for phi nodes (definition at block entry)
///
/// # Construction
///
/// Variables are created through [`SsaFunction::create_variable()`](crate::ir::function::SsaFunction::create_variable),
/// which ensures dense ID allocation, origin registration, and type tracking.
#[derive(Debug)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(bound(
        serialize = "T::Type: serde::Serialize, T::VariableFacts: serde::Serialize",
        deserialize = "T::Type: serde::Deserialize<'de>, T::VariableFacts: serde::Deserialize<'de>"
    ))
)]
pub struct SsaVariable<T: Target> {
    /// Dense unique identifier within the owning function.
    /// Invariant: `id.index() == position in SsaFunction.variables`.
    id: SsaVarId,

    /// CIL origin of this variable: method argument, local, or phi node result.
    /// Used for rename grouping and debug display.
    origin: VariableOrigin,

    /// SSA version number for this variable.
    ///
    /// For arguments and locals, each assignment creates a new version.
    /// Version 0 is the initial value at method entry (argument values,
    /// zero-initialized locals). Higher versions correspond to later
    /// assignments.
    version: u32,

    /// Location in the SSA function where this variable is defined.
    ///
    /// - `DefSite::instruction(block, idx)` for instruction-defined variables
    /// - `DefSite::phi(block)` for phi node results
    /// - `DefSite::entry()` for arguments and initialized locals (implicit def)
    def_site: DefSite,

    /// The type of this variable, resolved during SSA construction.
    ///
    /// Inferred from the defining instruction's result type or the origin's
    /// canonical type. `T::unknown_type()` if type inference is pending.
    var_type: T::Type,

    /// All use sites where this variable is referenced as an operand.
    ///
    /// Populated during SSA construction by
    /// [`crate::ir::function::SsaFunction::recompute_uses`].
    /// Enables dead code elimination (empty uses = dead) and use-based
    /// analyses.
    uses: Shared<Vec<UseSite>>,

    /// Whether this variable's address has been taken via `ldarga`/`ldloca`.
    ///
    /// Address-taken variables may be modified through pointers, making them
    /// ineligible for copy propagation, dead store elimination, and other
    /// optimizations that assume single-assignment immutability.
    address_taken: bool,

    /// What the host declares this value to be, beyond where it came from.
    ///
    /// A fact only a front end can state - which of the values live on entry is
    /// the stack pointer, say - carried on the variable itself so it moves with
    /// it through every renumbering. `None` for every value the host says
    /// nothing about.
    #[cfg_attr(feature = "serde", serde(default))]
    role: Option<VariableRole>,

    /// What the host knows about this value.
    ///
    /// Carried here rather than in a table beside the function, so it moves
    /// with the value through renumbering and is restored with it when an edit
    /// rolls back. [`VariableFacts`](crate::facts::VariableFacts) states what
    /// happens to it when a value is derived, joined or substituted.
    #[cfg_attr(feature = "serde", serde(default))]
    facts: T::VariableFacts,
}

/// A host-declared fact about what an SSA value *is*.
///
/// Distinct from [`VariableOrigin`], which says where a value came from and
/// drives renaming. A role is a claim about the value's meaning that analyses
/// may act on, and only the front end that lifted the function can make it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum VariableRole {
    /// The stack pointer the caller hands the function, on a stack that grows
    /// toward lower addresses.
    ///
    /// Memory strictly below it is the function's own frame: nothing outside
    /// the function can reach it once the function returns, so a write there
    /// that the function itself never reads again is dead.
    ///
    /// # Host obligations
    ///
    /// Declaring this role is a promise the memory pass acts on, and removes
    /// stores and loads on the strength of:
    ///
    /// - **The stack grows downward.** A cell counts as the frame only when its
    ///   whole extent, `[offset, offset + size)`, ends at or below this value
    ///   (`offset + size <= 0`). On an upward-growing stack that region is
    ///   the caller's, and the role must not be declared.
    /// - **The word at it is the caller's.** The stack is full-descending and
    ///   unbiased: the pointer-wide cell at this value is the last word the
    ///   caller's stack holds (the return address an x86 `call` pushes), so a
    ///   read of it cannot fault, and an unread one is removed.
    /// - **Every stack-pointer-relative address is derived from this value.**
    ///   The pass recognises a frame address by following it back to this
    ///   value through address arithmetic and phis. A stack pointer the host
    ///   models as a fresh value - reloaded after a call, or after a stack
    ///   switch - is not derived from it, and an access through it is read as
    ///   one through a pointer the caller handed in, which cannot name the
    ///   frame. Thread the stack pointer through as arithmetic on this value
    ///   (for example `sp' = sp + delta` across a call), or do not declare the
    ///   role.
    EntryStackPointer,
}

impl<T: Target> Clone for SsaVariable<T> {
    fn clone(&self) -> Self {
        let Self {
            id,
            origin,
            version,
            def_site,
            var_type,
            uses,
            address_taken,
            role,
            facts,
        } = self;
        Self {
            id: *id,
            origin: *origin,
            version: *version,
            def_site: *def_site,
            var_type: var_type.clone(),
            uses: uses.clone(),
            address_taken: *address_taken,
            role: *role,
            facts: facts.clone(),
        }
    }
}

impl<T: Target> SsaVariable<T> {
    /// Creates a new SSA variable with a pre-allocated ID and type.
    ///
    /// **Note:** prefer creating variables through `SsaFunction::create_variable`
    /// (in the host crate), which ensures dense ID allocation via
    /// [`FunctionVarAllocator`]. This constructor is `pub` only because the host
    /// crate's `SsaFunction` lives outside `analyssa` and needs to call it.
    ///
    /// # Arguments
    ///
    /// * `id` - The dense variable ID from [`FunctionVarAllocator`]
    /// * `origin` - Where this variable came from in the host
    /// * `version` - SSA version number
    /// * `def_site` - Where this variable is defined
    /// * `var_type` - The type of this variable
    #[must_use]
    pub fn new(
        id: SsaVarId,
        origin: VariableOrigin,
        version: u32,
        def_site: DefSite,
        var_type: T::Type,
    ) -> Self {
        Self {
            id,
            origin,
            version,
            def_site,
            var_type,
            uses: Shared::default(),
            address_taken: false,
            role: None,
            facts: T::VariableFacts::default(),
        }
    }

    /// Returns the variable's unique identifier.
    #[must_use]
    pub const fn id(&self) -> SsaVarId {
        self.id
    }

    /// Returns where this variable originated in the CIL.
    #[must_use]
    pub const fn origin(&self) -> VariableOrigin {
        self.origin
    }

    /// Returns the SSA version number.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Returns where this variable is defined.
    ///
    /// # Correctness
    ///
    /// A def site is *metadata about* the definition, not the definition. Every
    /// edit that inserts, removes or reorders an instruction has to restate it,
    /// and one that does not leaves the site naming whatever instruction now
    /// occupies that index - very often a real instruction defining a different
    /// variable. Dereferencing it unchecked therefore does not fail loudly; it
    /// answers with a foreign operation.
    ///
    /// So do not index a block with it. Ask
    /// [`SsaFunction::recorded_definition`](crate::ir::function::SsaFunction::recorded_definition),
    /// which performs the same O(1) dereference and then confirms the
    /// instruction really defines the variable, or
    /// [`SsaFunction::get_definition`](crate::ir::function::SsaFunction::get_definition),
    /// which additionally recovers from a stale site by scanning. This accessor
    /// remains public for the passes that *maintain* def sites and for queries
    /// about the site itself, such as [`DefSite::is_phi`].
    #[must_use]
    pub const fn def_site(&self) -> DefSite {
        self.def_site
    }

    /// Returns whether this is a value the function is entered with: the
    /// first version, defined at entry before any instruction.
    #[must_use]
    pub const fn is_entry_definition(&self) -> bool {
        self.version == 0 && self.def_site.block() == 0 && self.def_site.index().is_none()
    }

    /// Returns the type of this variable.
    ///
    /// Returns the host's "unknown" type if type inference hasn't been performed.
    #[must_use]
    pub fn var_type(&self) -> &T::Type {
        &self.var_type
    }

    /// Updates where this variable is defined.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_def_site(&mut self, site: DefSite) -> bool {
        replace_changed(&mut self.def_site, site)
    }

    /// Sets the type of this variable.
    ///
    /// This is typically called during type inference or when resolving
    /// phi node types.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_type(&mut self, var_type: T::Type) -> bool {
        replace_changed(&mut self.var_type, var_type)
    }

    /// Returns `true` if the variable's type is known (not the host's "unknown" type).
    #[must_use]
    pub fn has_known_type(&self) -> bool {
        !T::is_unknown(&self.var_type)
    }

    /// Returns all use sites for this variable.
    #[must_use]
    pub fn uses(&self) -> &[UseSite] {
        &self.uses
    }

    /// Returns `true` if this variable's address has been taken.
    #[must_use]
    pub const fn is_address_taken(&self) -> bool {
        self.address_taken
    }

    /// Returns `true` if this variable has no uses (dead).
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.uses.is_empty()
    }

    /// Returns the number of uses for this variable.
    #[must_use]
    pub fn use_count(&self) -> usize {
        self.uses.len()
    }

    /// Drops the use sites for which `keep` returns `false`.
    ///
    /// Lets a caller that knows exactly which uses it rewrote keep this list
    /// exact without a whole-function rescan - the difference between an O(1)
    /// index update and an O(function) walk per replacement.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn retain_uses<F>(&mut self, keep: F) -> bool
    where
        F: FnMut(&UseSite) -> bool,
    {
        let before = self.uses.len();
        self.uses.retain(keep);
        self.uses.len() != before
    }

    /// Adds a use site for this variable.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable. Always: a use is
    /// one more whether or not the site is listed already.
    pub fn add_use(&mut self, use_site: UseSite) -> bool {
        self.uses.push(use_site);
        true
    }

    /// Sets this variable's use sites to `uses`.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_uses(&mut self, uses: Vec<UseSite>) -> bool {
        if *self.uses == uses {
            return false;
        }
        self.uses.replace(uses);
        true
    }

    /// Clears all use sites for this variable.
    ///
    /// This is used when recomputing use information after SSA transformations
    /// that may have invalidated the use tracking.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn clear_uses(&mut self) -> bool {
        if self.uses.is_empty() {
            return false;
        }
        self.uses.replace(Vec::new());
        true
    }

    /// Releases the capacity the use list grew past its length.
    ///
    /// Uses are appended one at a time, so the list ends up with up to twice the
    /// room it holds. Cheap to call once the uses have stopped changing.
    pub fn shrink_to_fit(&mut self) {
        if let Some(uses) = self.uses.unshared_mut() {
            uses.shrink_to_fit();
        }
    }

    /// Marks this variable as having its address taken.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_address_taken(&mut self) -> bool {
        replace_changed(&mut self.address_taken, true)
    }

    /// Records that this value's slot no longer has its address taken.
    ///
    /// The pair to [`Self::set_address_taken`], for the refresh that re-derives
    /// the flag from the function: an edit that removed the last address-taking
    /// operation makes the slot an ordinary value again, and a flag that only
    /// ever went one way would keep pessimizing it.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn clear_address_taken(&mut self) -> bool {
        replace_changed(&mut self.address_taken, false)
    }

    /// Returns what the host declared this value to be, if anything.
    #[must_use]
    pub const fn role(&self) -> Option<VariableRole> {
        self.role
    }

    /// Records what the host declares this value to be.
    ///
    /// # Arguments
    ///
    /// * `role` - The fact the front end states about the value.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_role(&mut self, role: VariableRole) -> bool {
        replace_changed(&mut self.role, Some(role))
    }

    /// Withdraws what the host declared this value to be: the pair to
    /// [`Self::set_role`], for a host that learns the declaration no longer
    /// holds (a value it called a save turns out to be passed).
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn clear_role(&mut self) -> bool {
        replace_changed(&mut self.role, None)
    }

    /// Returns what the host knows about this value.
    #[must_use]
    pub const fn facts(&self) -> &T::VariableFacts {
        &self.facts
    }

    /// Returns what the host knows about this value, for updating.
    pub const fn facts_mut(&mut self) -> &mut T::VariableFacts {
        &mut self.facts
    }

    /// Replaces what the host knows about this value.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_facts(&mut self, facts: T::VariableFacts) -> bool {
        replace_changed(&mut self.facts, facts)
    }

    /// Sets the origin of this variable.
    ///
    /// This is used during local variable optimization to update indices
    /// after unused locals are removed.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_origin(&mut self, origin: VariableOrigin) -> bool {
        replace_changed(&mut self.origin, origin)
    }

    /// Sets the variable's ID.
    ///
    /// Used during variable compaction to reassign dense IDs.
    ///
    /// # Returns
    ///
    /// Whether it changed the variable.
    pub fn set_id(&mut self, id: SsaVarId) -> bool {
        replace_changed(&mut self.id, id)
    }
}

/// Puts `value` in `slot`, and says whether it differed from what was there.
fn replace_changed<V: PartialEq>(slot: &mut V, value: V) -> bool {
    if *slot == value {
        return false;
    }
    *slot = value;
    true
}

impl<T: Target> fmt::Display for SsaVariable<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}_{}", self.origin, self.version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{function::SsaFunction, variable::SsaVariable as GenericSsaVariable},
        testing::{MockTarget, MockType},
    };

    type SsaVariable = GenericSsaVariable<MockTarget>;

    /// An id round-trips: the index it is built from is the index it reports.
    #[test]
    fn test_ssa_var_id_creation() {
        let id = SsaVarId::from_index(42);
        assert_eq!(id.index(), 42);
    }

    /// Both `Display` and `Debug` render an id as `v<index>`.
    #[test]
    fn test_ssa_var_id_display() {
        let id = SsaVarId::from_index(0);
        let expected = format!("v{}", id.index());
        assert_eq!(format!("{id}"), expected);
        assert_eq!(format!("{id:?}"), expected);
    }

    /// Ids compare equal exactly when they carry the same index.
    #[test]
    fn test_ssa_var_id_equality() {
        let id1 = SsaVarId::from_index(10);
        let id2 = SsaVarId::from_index(10);
        let id3 = SsaVarId::from_index(20);

        assert_eq!(id1, id2);
        assert_ne!(id1, id3);
    }

    /// An argument origin reports itself as an argument, exposes its index, and
    /// renders as `arg<n>`.
    #[test]
    fn test_variable_origin_argument() {
        let origin = VariableOrigin::Argument(0);
        assert!(origin.is_argument());
        assert!(!origin.is_local());
        assert!(!origin.is_phi());
        assert_eq!(origin.argument_index(), Some(0));
        assert_eq!(origin.local_index(), None);
        assert_eq!(format!("{origin}"), "arg0");
    }

    /// A local origin reports itself as a local, exposes its index, and renders
    /// as `loc<n>`.
    #[test]
    fn test_variable_origin_local() {
        let origin = VariableOrigin::Local(3);
        assert!(!origin.is_argument());
        assert!(origin.is_local());
        assert!(!origin.is_phi());
        assert_eq!(origin.argument_index(), None);
        assert_eq!(origin.local_index(), Some(3));
        assert_eq!(format!("{origin}"), "loc3");
    }

    /// A phi origin reports itself as phi and renders as `phi`.
    #[test]
    fn test_variable_origin_phi() {
        let origin = VariableOrigin::Phi;
        assert!(!origin.is_argument());
        assert!(!origin.is_local());
        assert!(origin.is_phi());
        assert_eq!(format!("{origin}"), "phi");
    }

    /// An instruction def site records its block and instruction index and is
    /// not a phi definition.
    #[test]
    fn test_def_site_instruction() {
        let site = DefSite::instruction(2, 5);
        assert_eq!(site.block(), 2);
        assert_eq!(site.index(), Some(5));
        assert!(!site.is_phi());
    }

    /// A phi def site records its block, carries no instruction index, and
    /// reports itself as a phi definition.
    #[test]
    fn test_def_site_phi() {
        let site = DefSite::phi(3);
        assert_eq!(site.block(), 3);
        assert_eq!(site.index(), None);
        assert!(site.is_phi());
    }

    /// An instruction use site records its block and index and is not a phi
    /// operand.
    #[test]
    fn test_use_site_instruction() {
        let site = UseSite::instruction(1, 4);
        assert_eq!(site.block(), 1);
        assert_eq!(site.index(), 4);
        assert!(!site.is_phi_operand());
    }

    /// A phi-operand use site records its block and phi index and is flagged as
    /// a phi operand.
    #[test]
    fn test_use_site_phi_operand() {
        let site = UseSite::phi_operand(2, 0);
        assert_eq!(site.block(), 2);
        assert_eq!(site.index(), 0);
        assert!(site.is_phi_operand());
    }

    /// A freshly created variable exposes its origin, version, and def site and
    /// starts with no uses, no address taken, and thus dead.
    #[test]
    fn test_ssa_variable_creation() {
        let var = SsaVariable::new(
            SsaVarId::from_index(0),
            VariableOrigin::Argument(0),
            0,
            DefSite::phi(0),
            MockType::Unknown,
        );

        // ID is now auto-allocated
        assert_eq!(var.origin(), VariableOrigin::Argument(0));
        assert_eq!(var.version(), 0);
        assert!(var.def_site().is_phi());
        assert!(var.uses().is_empty());
        assert!(!var.is_address_taken());
        assert!(var.is_dead());
    }

    /// Adding use sites makes a variable no longer dead and grows its use list.
    #[test]
    fn test_ssa_variable_add_use() {
        let mut var = SsaVariable::new(
            SsaVarId::from_index(0),
            VariableOrigin::Local(0),
            1,
            DefSite::instruction(0, 0),
            MockType::Unknown,
        );

        assert!(var.is_dead());

        var.add_use(UseSite::instruction(0, 5));
        var.add_use(UseSite::instruction(1, 2));

        assert!(!var.is_dead());
        assert_eq!(var.uses().len(), 2);
    }

    /// Shrinking a variable releases the room its use list grew past its
    /// uses and keeps the uses.
    #[test]
    fn test_ssa_variable_shrink_to_fit() {
        let mut var = SsaVariable::new(
            SsaVarId::from_index(0),
            VariableOrigin::Local(0),
            1,
            DefSite::instruction(0, 0),
            MockType::Unknown,
        );
        for index in 0..3 {
            var.add_use(UseSite::instruction(0, index));
        }
        assert!(var.uses.capacity() > 3);

        var.shrink_to_fit();

        assert_eq!(var.uses.capacity(), 3);
        assert_eq!(
            var.uses(),
            [
                UseSite::instruction(0, 0),
                UseSite::instruction(0, 1),
                UseSite::instruction(0, 2),
            ]
        );
    }

    /// Shrinking a function reaches the use list of every variable in it.
    #[test]
    fn a_function_shrinks_the_use_lists_of_its_variables() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let ids: Vec<SsaVarId> = (0..2)
            .map(|index| {
                ssa.create_variable(
                    VariableOrigin::Local(index),
                    1,
                    DefSite::instruction(0, 0),
                    MockType::Unknown,
                )
            })
            .collect();
        for id in &ids {
            for index in 0..3 {
                if let Some(variable) = ssa.variable_mut(*id) {
                    variable.add_use(UseSite::instruction(0, index));
                }
            }
        }
        assert!(
            ssa.variables()
                .iter()
                .all(|variable| variable.uses.capacity() > 3)
        );

        ssa.shrink_to_fit();

        assert!(
            ssa.variables()
                .iter()
                .all(|variable| variable.uses.capacity() == 3)
        );
    }

    /// `set_address_taken` flips the address-taken flag from false to true.
    #[test]
    fn test_ssa_variable_address_taken() {
        let mut var = SsaVariable::new(
            SsaVarId::from_index(0),
            VariableOrigin::Local(1),
            0,
            DefSite::phi(0),
            MockType::Unknown,
        );

        assert!(!var.is_address_taken());
        var.set_address_taken();
        assert!(var.is_address_taken());
    }

    /// A declared role is withdrawn by `clear_role`, and nothing else of the
    /// variable changes with it.
    #[test]
    fn a_declared_role_is_withdrawn() {
        let mut var = SsaVariable::new(
            SsaVarId::from_index(0),
            VariableOrigin::Local(1),
            0,
            DefSite::phi(0),
            MockType::Unknown,
        );
        var.set_role(VariableRole::EntryStackPointer);
        assert_eq!(var.role(), Some(VariableRole::EntryStackPointer));
        var.clear_role();
        assert_eq!(var.role(), None);
        assert_eq!(var.origin(), VariableOrigin::Local(1));
    }

    /// A variable renders as `<origin>_<version>`, for both argument and local
    /// origins.
    #[test]
    fn test_ssa_variable_display() {
        let var = SsaVariable::new(
            SsaVarId::from_index(0),
            VariableOrigin::Argument(2),
            3,
            DefSite::phi(0),
            MockType::Unknown,
        );
        assert_eq!(format!("{var}"), "arg2_3");

        let var2 = SsaVariable::new(
            SsaVarId::from_index(1),
            VariableOrigin::Local(0),
            1,
            DefSite::instruction(1, 2),
            MockType::Unknown,
        );
        assert_eq!(format!("{var2}"), "loc0_1");
    }
}

//! Residual value and hybrid memory domain for specialization.
//!
//! A specialized path carries both statically known values (constants, image
//! addresses, stack offsets) and dynamic residual SSA values. Non-volatile
//! memory cells in private stack frames or tracked objects can hold either
//! static bytes or forwarded residual SSA values, allowing interpreter operand
//! stacks and virtual register files to flow as direct SSA values without
//! losing aliasing or effect soundness.

use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{Hash, Hasher},
    mem,
    ops::Bound,
};

use crate::{
    analysis::execution::{Address, Root, Value, integer::PartialInteger, memory::Memory},
    ir::{ops::AccessQualifiers, value::ConstValue, variable::SsaVarId},
    pointer::PointerSize,
    target::{Endianness, Target},
};

/// A structurally comparable static fact carried in a specialization key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaticAtom<T: Target> {
    /// An exact constant value.
    Const(ConstValue<T>),
    /// An exact address under a root.
    Addr(Address),
    /// An address known to stay within one root.
    Within {
        /// The root the address stays within.
        root: Root,
        /// The pointer width.
        width: PointerSize,
    },
    /// Partially known integer bits.
    Integer(PartialInteger),
}

impl<T: Target> Hash for StaticAtom<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        mem::discriminant(self).hash(state);
        match self {
            Self::Const(constant) => constant.hash(state),
            Self::Addr(address) => address.hash(state),
            Self::Within { root, width } => {
                root.hash(state);
                width.hash(state);
            }
            Self::Integer(partial) => {
                if let Some(bits) = partial.bits() {
                    bits.width().hash(state);
                    bits.zeros().hash(state);
                    bits.ones().hash(state);
                }
                partial.may_reference_stack().hash(state);
                partial.of_numbers_alone().hash(state);
            }
        }
    }
}

impl<T: Target> StaticAtom<T> {
    /// Projects an execution [`Value`] into a static key atom, or `None` when
    /// it holds no concrete or partial static fact worth specializing on.
    #[must_use]
    pub fn from_value(value: &Value<T>) -> Option<Self> {
        match value {
            Value::Const(constant) => Some(Self::Const(constant.clone())),
            Value::Addr(address) => Some(Self::Addr(*address)),
            Value::Within { root, width } => Some(Self::Within {
                root: *root,
                width: *width,
            }),
            Value::Integer(bits) => Some(Self::Integer(bits.clone())),
            Value::StackDerived | Value::Unknown => None,
        }
    }

    /// Converts this atom back into an execution [`Value`].
    #[must_use]
    pub fn to_value(&self) -> Value<T> {
        match self {
            Self::Const(constant) => Value::Const(constant.clone()),
            Self::Addr(address) => Value::Addr(*address),
            Self::Within { root, width } => Value::Within {
                root: *root,
                width: *width,
            },
            Self::Integer(bits) => Value::Integer(bits.clone()),
        }
    }
}

/// What specialization knows about one SSA variable along a path.
#[derive(Debug, Clone)]
pub enum SpecValue<T: Target> {
    /// A statically decided constant or address, with an optional already-emitted
    /// residual SSA variable for materializing non-constant addresses.
    Static {
        /// The static value.
        value: Value<T>,
        /// Residual variable holding this value if one was already emitted.
        residual: Option<SsaVarId>,
    },
    /// A dynamic value represented by a residual SSA variable, optionally
    /// refined by partial static knowledge.
    Dynamic {
        /// The residual SSA variable in the specialized function.
        var: SsaVarId,
        /// Optional abstract refinement (known bits, address provenance).
        refined: Value<T>,
    },
}

impl<T: Target> SpecValue<T> {
    /// Creates a static value with no residual materialization yet.
    #[must_use]
    pub const fn static_value(value: Value<T>) -> Self {
        Self::Static {
            value,
            residual: None,
        }
    }

    /// Creates a static value backed by an existing residual SSA variable.
    #[must_use]
    pub const fn static_with_residual(value: Value<T>, residual: SsaVarId) -> Self {
        Self::Static {
            value,
            residual: Some(residual),
        }
    }

    /// Creates a dynamic value with no static refinement.
    #[must_use]
    pub const fn dynamic(var: SsaVarId) -> Self {
        Self::Dynamic {
            var,
            refined: Value::Unknown,
        }
    }

    /// Creates a dynamic value carrying an abstract static refinement.
    #[must_use]
    pub const fn dynamic_refined(var: SsaVarId, refined: Value<T>) -> Self {
        Self::Dynamic { var, refined }
    }

    /// Returns the execution [`Value`] view used by scalar and branch evaluation.
    #[must_use]
    pub fn as_value(&self) -> Value<T> {
        match self {
            Self::Static { value, .. } => value.clone(),
            Self::Dynamic { refined, .. } => refined.clone(),
        }
    }

    /// Returns whether this value is statically decided (exact constant or address).
    #[must_use]
    pub const fn is_static(&self) -> bool {
        matches!(self, Self::Static { .. })
    }

    /// Returns the static atom when this value is static, or `None` when dynamic.
    #[must_use]
    pub fn static_atom(&self) -> Option<StaticAtom<T>> {
        match self {
            Self::Static { value, .. } => StaticAtom::from_value(value),
            Self::Dynamic { .. } => None,
        }
    }

    /// Returns the residual variable if this value already has one.
    #[must_use]
    pub const fn residual_var(&self) -> Option<SsaVarId> {
        match self {
            Self::Static { residual, .. } => *residual,
            Self::Dynamic { var, .. } => Some(*var),
        }
    }
}

/// Identifies one typed memory cell by its start address and byte width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellKey {
    /// Start address of the cell.
    pub address: Address,
    /// Byte width of the cell.
    pub width: usize,
}

impl CellKey {
    /// Constructs a cell key for `width` bytes starting at `address`.
    #[must_use]
    pub const fn new(address: Address, width: usize) -> Self {
        Self { address, width }
    }

    /// Returns whether this cell overlaps the byte span `[address, address + width)`.
    #[must_use]
    pub fn overlaps(&self, address: Address, width: usize) -> bool {
        if self.address.root() != address.root()
            || self.address.pointer_size() != address.pointer_size()
            || self.width == 0
            || width == 0
        {
            return false;
        }
        let a_start = self.address.linear_coordinate();
        let b_start = address.linear_coordinate();
        let Some(a_len) = i128::try_from(self.width).ok() else {
            return true;
        };
        let Some(b_len) = i128::try_from(width).ok() else {
            return true;
        };
        let (Some(a_end), Some(b_end)) = (a_start.checked_add(a_len), b_start.checked_add(b_len))
        else {
            return true;
        };
        a_start < b_end && b_start < a_end
    }

    /// Returns whether this cell is strictly inside the private stack.
    #[must_use]
    pub const fn is_private_stack(&self, stack_escaped: bool) -> bool {
        if stack_escaped {
            return false;
        }
        let width_i64 = self.width as i64;
        match self.address.root() {
            Root::Stack | Root::StackFrame(_) => {
                matches!(self.address.offset().checked_add(width_i64), Some(end) if end <= 0)
            }
            Root::StackAligned { at, .. } => match at.checked_add(self.address.offset()) {
                Some(hi) => matches!(hi.checked_add(width_i64), Some(end) if end <= 0),
                None => false,
            },
            Root::Symbol
            | Root::Number
            | Root::Heap(_)
            | Root::StackDerived { .. }
            | Root::Opaque { .. } => false,
        }
    }

    /// Returns whether an unresolved access through `root` may alias this cell.
    #[must_use]
    pub const fn may_alias(&self, root: Option<Root>, stack_escaped: bool) -> bool {
        match (self.address.root(), root) {
            (cell_root, Some(access_root))
                if matches!(
                    (cell_root, access_root),
                    (
                        Root::Symbol,
                        Root::Stack
                            | Root::StackFrame(_)
                            | Root::StackAligned { .. }
                            | Root::Heap(_)
                    ) | (
                        Root::Stack | Root::StackFrame(_) | Root::StackAligned { .. },
                        Root::Symbol | Root::Heap(_)
                    ) | (
                        Root::Heap(_),
                        Root::Symbol
                            | Root::Stack
                            | Root::StackFrame(_)
                            | Root::StackAligned { .. }
                    )
                ) =>
            {
                false
            }
            (Root::Heap(a), Some(Root::Heap(b))) => a == b,
            (Root::StackFrame(a), Some(Root::StackFrame(b))) => a == b,
            (_, Some(Root::Opaque { .. } | Root::Number)) => !self.is_private_stack(stack_escaped),
            (_, None) => !self.is_private_stack(stack_escaped),
            _ => true,
        }
    }
}

/// One live dynamic SSA value forwarded through memory.
#[derive(Debug, Clone)]
pub struct ResidualCell<T: Target> {
    /// The residual SSA variable stored in this cell.
    pub var: SsaVarId,
    /// The SSA type of the stored value.
    pub ty: T::Type,
    /// The byte order the store used.
    pub endian: Option<Endianness>,
    /// Whether an actual residual `StoreIndirect` has already been emitted.
    pub materialized: bool,
    /// Optional residual pointer variable for flushing if not stack-derived.
    pub addr_residual: Option<SsaVarId>,
    /// Access qualifiers of the original store.
    pub access: AccessQualifiers,
    /// Original instruction metadata for provenance on flush.
    pub original: T::OriginalInstruction,
}

/// One tracked static store in memory (either buffered on the private stack
/// or already materialized into non-private storage).
#[derive(Debug, Clone)]
pub struct PendingStatic<T: Target> {
    /// Static value stored in the cell.
    pub value: Value<T>,
    /// The SSA type of the stored value.
    pub ty: T::Type,
    /// Whether an actual residual `StoreIndirect` has already been emitted.
    pub materialized: bool,
    /// Optional residual pointer variable for flushing if not stack-derived.
    pub addr_residual: Option<SsaVarId>,
    /// Access qualifiers of the original store.
    pub access: AccessQualifiers,
    /// Original instruction metadata for provenance on flush.
    pub original: T::OriginalInstruction,
}

/// One buffered store that must be materialized into the residual block before
/// an aliasing, escaping, or volatile operation executes.
#[derive(Debug, Clone)]
pub struct FlushStore<T: Target> {
    /// Where to store.
    pub key: CellKey,
    /// Either a residual variable or a static value to materialize.
    pub payload: FlushPayload<T>,
    /// SSA type of the stored value.
    pub ty: T::Type,
    /// Optional residual pointer variable.
    pub addr_residual: Option<SsaVarId>,
    /// Access qualifiers of the store.
    pub access: AccessQualifiers,
    /// Original instruction metadata.
    pub original: T::OriginalInstruction,
}

/// Payload of a flushed store.
#[derive(Debug, Clone)]
pub enum FlushPayload<T: Target> {
    /// Emit a store of this already-live residual SSA variable.
    Residual(SsaVarId),
    /// Materialize this static value and emit a store of it.
    Static(Value<T>),
}

/// Hybrid memory state combining static execution byte memory with forwarded
/// residual SSA cells.
#[derive(Debug, Clone)]
pub struct HybridMemory<T: Target> {
    /// Static byte/object/alias memory shared with `StaticExecution`.
    base: Memory,
    /// Forwarded dynamic SSA values keyed by `(address, width)`.
    cells: BTreeMap<CellKey, ResidualCell<T>>,
    /// Tracked static stores (private buffered or already materialized).
    pending_static: BTreeMap<CellKey, PendingStatic<T>>,
    /// Roots invalidated by unresolved writes or unknown calls on this path,
    /// ensuring paths with differing clobber histories never conflate in `SpecKey`.
    clobbered_roots: BTreeSet<Option<Root>>,
    /// Whether any private stack pointer has escaped.
    stack_escaped: bool,
    /// Upper bound on byte width of any cell inserted into `cells` or `pending_static`,
    /// used to narrow overlap queries via `BTreeMap::range`.
    max_width: usize,
}

impl<T: Target> HybridMemory<T> {
    /// Creates an empty hybrid memory backed by `base`.
    #[must_use]
    pub const fn new(base: Memory) -> Self {
        Self {
            base,
            cells: BTreeMap::new(),
            pending_static: BTreeMap::new(),
            clobbered_roots: BTreeSet::new(),
            stack_escaped: false,
            max_width: 0,
        }
    }

    /// Computes conservative `(lower, upper)` `BTreeMap::range` bounds covering
    /// every [`CellKey`] that can overlap `[address, address + width)`.
    fn overlap_bounds(
        address: Address,
        width: usize,
        max_width: usize,
    ) -> (Bound<CellKey>, Bound<CellKey>) {
        let root = address.root();
        let ptr_size = address.pointer_size();
        let coord = address.linear_coordinate();
        let min_coord = if root.unsigned_offsets() {
            0i128
        } else {
            let shift = 64u32.saturating_sub(ptr_size.bits());
            i128::from(i64::MIN >> shift)
        };
        let max_coord = if root.unsigned_offsets() {
            let mask = if ptr_size.bits() >= 64 {
                u64::MAX
            } else {
                (1u64 << ptr_size.bits()).saturating_sub(1)
            };
            i128::from(mask)
        } else {
            let shift = 64u32.saturating_sub(ptr_size.bits());
            i128::from(i64::MAX >> shift)
        };
        let lower_coord = coord
            .saturating_sub(i128::try_from(max_width).unwrap_or(i128::MAX))
            .max(min_coord);
        let lower_offset = if root.unsigned_offsets() {
            u64::try_from(lower_coord).unwrap_or(0).cast_signed()
        } else {
            i64::try_from(lower_coord).unwrap_or(i64::MIN)
        };
        let lower = Bound::Included(CellKey::new(Address::new(root, lower_offset, ptr_size), 0));

        let upper_coord = coord.saturating_add(i128::try_from(width).unwrap_or(i128::MAX));
        let upper = if upper_coord <= max_coord {
            let upper_offset = if root.unsigned_offsets() {
                u64::try_from(upper_coord).unwrap_or(u64::MAX).cast_signed()
            } else {
                i64::try_from(upper_coord).unwrap_or(i64::MAX)
            };
            Bound::Excluded(CellKey::new(Address::new(root, upper_offset, ptr_size), 0))
        } else {
            let max_offset = if root.unsigned_offsets() {
                u64::try_from(max_coord).unwrap_or(u64::MAX).cast_signed()
            } else {
                i64::try_from(max_coord).unwrap_or(i64::MAX)
            };
            Bound::Included(CellKey::new(
                Address::new(root, max_offset, ptr_size),
                usize::MAX,
            ))
        };
        (lower, upper)
    }

    /// Collects keys from `map` overlapping `[address, address + width)` using a
    /// bounded `BTreeMap::range` scan.
    fn overlapping_keys<V>(
        map: &BTreeMap<CellKey, V>,
        address: Address,
        width: usize,
        max_width: usize,
    ) -> Vec<CellKey> {
        if map.is_empty() || width == 0 {
            return Vec::new();
        }
        let bounds = Self::overlap_bounds(address, width, max_width);
        map.range(bounds)
            .map(|(&key, _)| key)
            .filter(|key| key.overlaps(address, width))
            .collect()
    }

    /// Purges all tracked cells and static byte backing under `root` (for
    /// example, when an inlined callee's private `Root::StackFrame` returns).
    pub fn purge_root(&mut self, root: Root) {
        self.cells.retain(|key, _| key.address.root() != root);
        self.pending_static
            .retain(|key, _| key.address.root() != root);
        self.base.store_unknown_within(root);
    }

    /// Borrows the underlying static execution [`Memory`].
    #[must_use]
    pub const fn base(&self) -> &Memory {
        &self.base
    }

    /// Mutably borrows the underlying static execution [`Memory`].
    pub const fn base_mut(&mut self) -> &mut Memory {
        &mut self.base
    }

    /// Returns whether the private stack has escaped.
    #[must_use]
    pub const fn stack_escaped(&self) -> bool {
        self.stack_escaped
    }

    /// Returns whether `address` lies inside private non-escaped stack storage.
    #[must_use]
    pub const fn is_private_stack(&self, address: Address) -> bool {
        CellKey::new(address, 1).is_private_stack(self.stack_escaped)
    }

    /// Borrows all live forwarded dynamic cells in canonical key order.
    #[must_use]
    pub const fn cells(&self) -> &BTreeMap<CellKey, ResidualCell<T>> {
        &self.cells
    }

    /// Mutably borrows all live forwarded dynamic cells.
    pub const fn cells_mut(&mut self) -> &mut BTreeMap<CellKey, ResidualCell<T>> {
        &mut self.cells
    }

    /// Looks up an exact matching forwarded residual cell for a load.
    #[must_use]
    pub fn load_cell(
        &self,
        address: Address,
        width: usize,
        endian: Option<Endianness>,
    ) -> Option<&ResidualCell<T>> {
        let key = CellKey::new(address, width);
        let cell = self.cells.get(&key)?;
        if width <= 1 || cell.endian == endian {
            Some(cell)
        } else {
            None
        }
    }

    /// Flushes any unmaterialized cells that partially overlap `[address, address + width)`
    /// before reading memory when an exact cell hit did not occur.
    pub fn flush_for_read(&mut self, address: Address, width: usize) -> Vec<FlushStore<T>> {
        let mut flushes = Vec::new();
        let overlap_cells = Self::overlapping_keys(&self.cells, address, width, self.max_width);
        for key in overlap_cells {
            if let Some(cell) = self.cells.get_mut(&key)
                && !cell.materialized
            {
                cell.materialized = true;
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Residual(cell.var),
                    ty: cell.ty.clone(),
                    addr_residual: cell.addr_residual,
                    access: cell.access,
                    original: cell.original.clone(),
                });
            }
        }
        let overlap_static =
            Self::overlapping_keys(&self.pending_static, address, width, self.max_width);
        for key in overlap_static {
            if let Some(pending) = self.pending_static.get_mut(&key)
                && !pending.materialized
            {
                pending.materialized = true;
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Static(pending.value.clone()),
                    ty: pending.ty.clone(),
                    addr_residual: pending.addr_residual,
                    access: pending.access,
                    original: pending.original.clone(),
                });
            }
        }
        flushes
    }

    /// Records a dynamic residual store at `(address, width)`, returning any
    /// partially overlapping unmaterialized stores that must be flushed first.
    ///
    /// Exact overwrites replace the previous buffered store cleanly without
    /// flushing it.
    pub fn store_dynamic(
        &mut self,
        address: Address,
        width: usize,
        cell: ResidualCell<T>,
    ) -> Vec<FlushStore<T>> {
        let target = CellKey::new(address, width);
        let mut flushes = Vec::new();

        // Flush partial overlaps and discard exact overwrites in dynamic cells.
        let overlap_cells = Self::overlapping_keys(&self.cells, address, width, self.max_width);
        for key in overlap_cells {
            if let Some(old) = self.cells.remove(&key)
                && key != target
                && !old.materialized
            {
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Residual(old.var),
                    ty: old.ty,
                    addr_residual: old.addr_residual,
                    access: old.access,
                    original: old.original,
                });
            }
        }

        // Flush partial overlaps and discard exact overwrites in static cells.
        let overlap_static =
            Self::overlapping_keys(&self.pending_static, address, width, self.max_width);
        for key in overlap_static {
            if let Some(old) = self.pending_static.remove(&key)
                && key != target
                && !old.materialized
            {
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Static(old.value),
                    ty: old.ty,
                    addr_residual: old.addr_residual,
                    access: old.access,
                    original: old.original,
                });
            }
        }

        // Invalidate the static byte backing so stale static bytes cannot shadow
        // the newly written dynamic residual cell.
        self.base.store_unknown(address, width);
        self.max_width = self.max_width.max(width);
        self.cells.insert(target, cell);
        flushes
    }

    /// Records a static store at `(address, width)` in private stack (buffered)
    /// or non-private memory (already emitted), returning any partially
    /// overlapping unmaterialized stores that must be flushed first.
    pub fn store_static(
        &mut self,
        address: Address,
        width: usize,
        pending: Option<PendingStatic<T>>,
    ) -> Vec<FlushStore<T>> {
        let target = CellKey::new(address, width);
        let mut flushes = Vec::new();

        let overlap_cells = Self::overlapping_keys(&self.cells, address, width, self.max_width);
        for key in overlap_cells {
            if let Some(old) = self.cells.remove(&key)
                && key != target
                && !old.materialized
            {
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Residual(old.var),
                    ty: old.ty,
                    addr_residual: old.addr_residual,
                    access: old.access,
                    original: old.original,
                });
            }
        }

        let overlap_static =
            Self::overlapping_keys(&self.pending_static, address, width, self.max_width);
        for key in overlap_static {
            if let Some(old) = self.pending_static.remove(&key)
                && key != target
                && !old.materialized
            {
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Static(old.value),
                    ty: old.ty,
                    addr_residual: old.addr_residual,
                    access: old.access,
                    original: old.original,
                });
            }
        }

        if let Some(entry) = pending {
            self.max_width = self.max_width.max(width);
            self.pending_static.insert(target, entry);
        }
        flushes
    }

    /// Marks the private stack as escaped and flushes every unmaterialized
    /// private-stack store so external observers see exact memory.
    pub fn escape_stack(&mut self) -> Vec<FlushStore<T>> {
        self.stack_escaped = true;
        self.base.escape_stack();
        self.flush_all_buffered()
    }

    /// Flushes every unmaterialized buffered store (both dynamic and static),
    /// keeping materialized cells available for forwarding unless invalidated.
    pub fn flush_all_buffered(&mut self) -> Vec<FlushStore<T>> {
        let mut flushes = Vec::new();
        for (&key, cell) in &mut self.cells {
            if !cell.materialized {
                cell.materialized = true;
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Residual(cell.var),
                    ty: cell.ty.clone(),
                    addr_residual: cell.addr_residual,
                    access: cell.access,
                    original: cell.original.clone(),
                });
            }
        }
        for (&key, entry) in &mut self.pending_static {
            if !entry.materialized {
                entry.materialized = true;
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Static(entry.value.clone()),
                    ty: entry.ty.clone(),
                    addr_residual: entry.addr_residual,
                    access: entry.access,
                    original: entry.original.clone(),
                });
            }
        }
        flushes
    }

    /// Flushes and invalidates all cells that may alias an unresolved write
    /// through `root`, returning stores that must be emitted before the write.
    pub fn invalidate_aliasing(&mut self, root: Option<Root>) -> Vec<FlushStore<T>> {
        let mut flushes = Vec::new();
        let escaped = self.stack_escaped;

        let alias_cells: Vec<CellKey> = self
            .cells
            .keys()
            .copied()
            .filter(|key| key.may_alias(root, escaped))
            .collect();
        for key in alias_cells {
            if let Some(cell) = self.cells.remove(&key)
                && !cell.materialized
            {
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Residual(cell.var),
                    ty: cell.ty,
                    addr_residual: cell.addr_residual,
                    access: cell.access,
                    original: cell.original,
                });
            }
        }

        let alias_static: Vec<CellKey> = self
            .pending_static
            .keys()
            .copied()
            .filter(|key| key.may_alias(root, escaped))
            .collect();
        for key in alias_static {
            if let Some(entry) = self.pending_static.remove(&key)
                && !entry.materialized
            {
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Static(entry.value),
                    ty: entry.ty,
                    addr_residual: entry.addr_residual,
                    access: entry.access,
                    original: entry.original,
                });
            }
        }

        self.clobbered_roots.insert(root);
        match root {
            Some(r) => self.base.store_unknown_within(r),
            None => self.base.clobber_data(),
        }
        flushes
    }

    /// Flushes and removes specific demoted memory cells so paths with
    /// differing static or dynamic memory contents converge in real memory.
    pub fn flush_demoted(&mut self, demoted: &BTreeSet<CellKey>) -> Vec<FlushStore<T>> {
        let mut flushes = Vec::new();
        for &key in demoted {
            if let Some(cell) = self.cells.remove(&key)
                && !cell.materialized
            {
                flushes.push(FlushStore {
                    key,
                    payload: FlushPayload::Residual(cell.var),
                    ty: cell.ty,
                    addr_residual: cell.addr_residual,
                    access: cell.access,
                    original: cell.original,
                });
            }
            if let Some(entry) = self.pending_static.remove(&key) {
                if !entry.materialized {
                    flushes.push(FlushStore {
                        key,
                        payload: FlushPayload::Static(entry.value),
                        ty: entry.ty,
                        addr_residual: entry.addr_residual,
                        access: entry.access,
                        original: entry.original,
                    });
                }
                self.base.store_unknown(key.address, key.width);
            }
        }
        flushes
    }

    /// Projects tracked static cells into canonical sorted atoms for
    /// specialization key comparison.
    #[must_use]
    pub fn static_key_entries(&self) -> Vec<(CellKey, StaticAtom<T>)> {
        let mut entries = Vec::new();
        for (&key, pending) in &self.pending_static {
            if let Some(atom) = StaticAtom::from_value(&pending.value) {
                entries.push((key, atom));
            }
        }
        entries
    }

    /// Returns the sorted set of roots clobbered on this path for key comparison.
    #[must_use]
    pub fn clobbered_roots(&self) -> Vec<Option<Root>> {
        self.clobbered_roots.iter().copied().collect()
    }

    /// Returns the sorted shape of live forwarded residual cells (their keys
    /// and materialization flags) for specialization key comparison.
    #[must_use]
    pub fn dynamic_cell_keys(&self) -> Vec<(CellKey, bool)> {
        self.cells
            .iter()
            .map(|(&key, cell)| (key, cell.materialized))
            .collect()
    }
}

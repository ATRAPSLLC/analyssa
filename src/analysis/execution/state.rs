//! Everything one path of a static execution knows: its activations, its
//! memory, and the counters that keep the names it mints distinct.
//!
//! Two states are compared on what they know - their activations and their
//! memory - and never on their counters: a counter only has to keep names
//! apart within one path, and two paths that know the same things are the same
//! state whatever they have numbered.
//!
//! A state is copied at each block a path reaches once it has alternatives,
//! and below the running activation nothing changes while it runs. The
//! activations are therefore held shared: a copy shares every frame, and the
//! first write to the running one after a copy copies that frame alone, whose
//! values are themselves held in shared pages.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

use crate::{
    analysis::execution::{
        RootCongruence,
        access::Numbers,
        alignment::RootCongruences,
        bank::Bank,
        dependence::{Carried, Dependence},
        facts::StorageObject,
        frame::Frame,
        marks::Marks,
        memory::{Holder, Memory, MemoryRefusal, Writing},
        provenance::Origin,
        reads::Unread,
        refine::Refined,
        renaming::{Rename, Renaming},
        retention::Tally,
        span::Span,
        thrown::Exceptions,
        value::{Address, Root, Value},
    },
    ir::{
        AccessMode, CallInputKey, CallLocation, CallMemory, CallOutput, SsaOp,
        function::SsaFunction, variable::SsaVarId,
    },
    pointer::PointerSize,
    target::{Target, TypeLayout},
};

/// A value one activation passes another, with what else is known of it
/// ([`Carried`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Passed<T: Target> {
    /// The value.
    pub value: Value<T>,
    /// What else is known of it.
    pub carried: Carried,
}

impl<T: Target> Rename for Passed<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self { value, carried } = self;
        value.rename(renaming);
        carried.span.rename(renaming);
    }
}

/// One managed heap allocation tracked by static execution: an array, a
/// structured object, an immutable byte buffer, or a typed by-reference local cell.
#[derive(Debug, Clone, PartialEq)]
pub enum ManagedObject<T: Target> {
    /// A managed array with indexed element slots.
    Array(Vec<Value<T>>),
    /// A managed object with named field slots.
    Object(HashMap<T::FieldRef, Value<T>>),
    /// An immutable byte buffer (e.g. decoded hex/Base64 payload).
    Bytes(Box<[u8]>),
    /// A single value cell allocated for a by-reference local variable.
    Cell(Value<T>),
}

impl<T: Target> Rename for ManagedObject<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        match self {
            Self::Array(elements) => {
                for element in elements {
                    element.rename(renaming);
                }
            }
            Self::Object(fields) => {
                for value in fields.values_mut() {
                    value.rename(renaming);
                }
            }
            Self::Bytes(_) => {}
            Self::Cell(value) => value.rename(renaming),
        }
    }
}

/// Copy-on-write store for high-level managed state: static/global fields,
/// managed heap objects keyed by `Root::Heap` identifier, and per-activation
/// local by-reference cells.
#[derive(Debug, Clone, PartialEq)]
pub struct ManagedStore<T: Target> {
    /// Known static/global field values; unknown fields are omitted.
    static_fields: HashMap<T::FieldRef, Value<T>>,
    /// Managed heap objects keyed by `Root::Heap(id)` block number.
    objects: BTreeMap<u32, ManagedObject<T>>,
    /// Mapping from `(activation, local_index)` to the `Root::Heap(id)` of its cell.
    local_cells: BTreeMap<(u32, u32), u32>,
}

impl<T: Target> Default for ManagedStore<T> {
    fn default() -> Self {
        Self {
            static_fields: HashMap::new(),
            objects: BTreeMap::new(),
            local_cells: BTreeMap::new(),
        }
    }
}

impl<T: Target> ManagedStore<T> {
    /// Returns whether no managed state is currently recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.static_fields.is_empty() && self.objects.is_empty() && self.local_cells.is_empty()
    }

    /// Joins two managed stores by retaining only facts known on both paths.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        let mut static_fields = HashMap::new();
        for (field, left) in &self.static_fields {
            if let Some(right) = other.static_fields.get(field) {
                let joined = left.join(right);
                if !matches!(joined, Value::Unknown) {
                    static_fields.insert(field.clone(), joined);
                }
            }
        }
        let mut objects = BTreeMap::new();
        for (&id, left) in &self.objects {
            if let Some(right) = other.objects.get(&id) {
                match (left, right) {
                    (ManagedObject::Array(l), ManagedObject::Array(r)) if l.len() == r.len() => {
                        let elements = l.iter().zip(r).map(|(a, b)| a.join(b)).collect();
                        objects.insert(id, ManagedObject::Array(elements));
                    }
                    (ManagedObject::Object(l), ManagedObject::Object(r)) => {
                        let mut fields = HashMap::new();
                        for (field, lv) in l {
                            if let Some(rv) = r.get(field) {
                                let joined = lv.join(rv);
                                if !matches!(joined, Value::Unknown) {
                                    fields.insert(field.clone(), joined);
                                }
                            }
                        }
                        objects.insert(id, ManagedObject::Object(fields));
                    }
                    (ManagedObject::Bytes(l), ManagedObject::Bytes(r)) if l == r => {
                        objects.insert(id, ManagedObject::Bytes(l.clone()));
                    }
                    (ManagedObject::Cell(l), ManagedObject::Cell(r)) => {
                        objects.insert(id, ManagedObject::Cell(l.join(r)));
                    }
                    _ => {}
                }
            }
        }
        let mut local_cells = BTreeMap::new();
        for (&key, &left_id) in &self.local_cells {
            if other.local_cells.get(&key) == Some(&left_id) && objects.contains_key(&left_id) {
                local_cells.insert(key, left_id);
            }
        }
        Self {
            static_fields,
            objects,
            local_cells,
        }
    }
}

impl<T: Target> Rename for ManagedStore<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        for value in self.static_fields.values_mut() {
            value.rename(renaming);
        }
        if !self.objects.is_empty() {
            let old = std::mem::take(&mut self.objects);
            for (mut id, mut object) in old {
                renaming.heap(&mut id);
                object.rename(renaming);
                self.objects.insert(id, object);
            }
        }
        if !self.local_cells.is_empty() {
            let old = std::mem::take(&mut self.local_cells);
            for ((mut activation, local_index), mut id) in old {
                renaming.activation(&mut activation);
                renaming.heap(&mut id);
                self.local_cells.insert((activation, local_index), id);
            }
        }
    }
}

/// What one path knows.
#[derive(Debug, Clone)]
pub struct State<T: Target> {
    /// The activations, outermost first, each shared with the copies of this
    /// state until one of them writes it.
    frames: Vec<Arc<Frame<T>>>,
    /// The memory.
    memory: Memory,
    /// High-level managed state: static fields, arrays, objects, and by-ref local cells.
    managed: Arc<ManagedStore<T>>,
    /// Physical state retained independently of source SSA namespaces.
    machine: Option<Bank<T>>,
    /// The next run number a named definition takes.
    next_run: u64,
    /// The next heap block's number.
    next_heap: u64,
    /// The next activation's number.
    next_activation: u64,
    /// Whether the calling environment or an exclusive load may hold a reservation.
    ///
    /// Granule size and asynchronous loss are not attested, so a possible
    /// reservation never establishes successful store-conditional execution.
    reservation_possible: bool,
    /// Whether an identity namespace has reached its representable end.
    identity_exhausted: bool,
    /// The C++ exceptions the run has thrown and not yet finished handling.
    exceptions: Exceptions<T>,
    /// What the last return handed its caller beside its result, under the
    /// keys a call receives each by ([`SsaOp::Return`]'s `results`), until the
    /// call it returns to takes them ([`Self::take_handed`]).
    ///
    /// [`SsaOp::Return`]: crate::ir::SsaOp::Return
    handed: Vec<(CallInputKey, Passed<T>)>,
    /// How the machine registers' values depend on the process launch,
    /// where they do ([`Self::publish_machine`]).
    machine_dependence: Arc<BTreeMap<CallInputKey, Dependence>>,
    /// The spans of the machine registers' values, where they have one
    /// ([`Self::publish_machine`]).
    machine_spans: Arc<BTreeMap<CallInputKey, Span>>,
}

impl<T: Target> PartialEq for State<T> {
    fn eq(&self, other: &Self) -> bool {
        self.frames == other.frames
            && self.memory == other.memory
            && (Arc::ptr_eq(&self.managed, &other.managed) || self.managed == other.managed)
            && self.machine == other.machine
            && self.reservation_possible == other.reservation_possible
            && self.identity_exhausted == other.identity_exhausted
            && self.exceptions == other.exceptions
            && self.handed == other.handed
            && (Arc::ptr_eq(&self.machine_dependence, &other.machine_dependence)
                || self.machine_dependence == other.machine_dependence)
            && (Arc::ptr_eq(&self.machine_spans, &other.machine_spans)
                || self.machine_spans == other.machine_spans)
    }
}

impl<T: Target> State<T> {
    /// Counts what this state holds ([`Tally`]): itself, its activations and
    /// its memory, each shared part once however many states share it.
    pub fn tally(&self, tally: &mut Tally) {
        tally.held.states = tally.held.states.saturating_add(1);
        for frame in &self.frames {
            if tally.first(Arc::as_ptr(frame)) {
                tally.held.frames = tally.held.frames.saturating_add(1);
            }
        }
        self.memory.tally(tally);
    }

    /// A state entering `frame`, the outermost activation, with nothing in
    /// memory.
    pub fn new(frame: Frame<T>) -> Self {
        let next_activation = u64::from(frame.activation()).saturating_add(1);
        Self {
            frames: vec![Arc::new(frame)],
            memory: Memory::default(),
            managed: Arc::new(ManagedStore::default()),
            machine: None,
            next_run: 1,
            next_heap: 0,
            next_activation,
            reservation_possible: true,
            identity_exhausted: false,
            exceptions: Exceptions::default(),
            handed: Vec::new(),
            machine_dependence: Arc::new(BTreeMap::new()),
            machine_spans: Arc::new(BTreeMap::new()),
        }
    }

    /// Hands the activation's caller `values` beside its result, under the
    /// keys the call receives each by, replacing what an earlier return
    /// handed.
    pub fn hand_back(&mut self, values: Vec<(CallInputKey, Passed<T>)>) {
        self.handed = values;
    }

    /// Takes what the last return handed its caller beside its result
    /// ([`Self::hand_back`]), leaving nothing: a call that reaches no
    /// return, an unanswered or a modelled one, finds none.
    pub fn take_handed(&mut self) -> Vec<(CallInputKey, Passed<T>)> {
        std::mem::take(&mut self.handed)
    }

    /// Number of return-handed values awaiting collection by the caller.
    #[must_use]
    pub fn handed_len(&self) -> usize {
        self.handed.len()
    }

    /// Returns whether execution can no longer mint distinct identities.
    pub const fn identity_exhausted(&self) -> bool {
        self.identity_exhausted
    }

    /// The innermost activation, the one running.
    pub fn frame(&self) -> Option<&Frame<T>> {
        self.frames.last().map(Arc::as_ref)
    }

    /// The innermost activation, to run it: copied first when a copy of this
    /// state shares it.
    pub fn frame_mut(&mut self) -> Option<&mut Frame<T>> {
        self.frames.last_mut().map(Arc::make_mut)
    }

    /// The activations, outermost first.
    pub fn frames(&self) -> &[Arc<Frame<T>>] {
        &self.frames
    }

    /// Returns the unique live activation that backs this entire stack span.
    pub fn stack_owner(&self, address: Address, len: usize) -> Option<u32> {
        let mut matches = self
            .frames
            .iter()
            .filter(|frame| frame.covers_stack(address, len));
        let activation = matches.next()?.activation();
        matches.next().is_none().then_some(activation)
    }

    /// The frame of the one live activation whose promised writable range
    /// holds `address` ([`Frame::frame_object`]); `None` where none or several
    /// do.
    pub fn frame_object(&self, address: Address) -> Option<StorageObject> {
        let activation = self.stack_owner(address, 1)?;
        self.frames
            .iter()
            .find(|frame| frame.activation() == activation)?
            .frame_object()
    }

    /// The object `address` lies in, where its extent is proven: the one the
    /// host's table states with an exact extent
    /// ([`Memory::stated_object`]), or else the frame of the live activation
    /// holding it ([`Self::frame_object`]). A recovered extent proves nothing.
    pub fn proven_object(&self, address: Address) -> Option<StorageObject> {
        self.memory
            .stated_object(address)
            .filter(|object| object.source.exact())
            .or_else(|| self.frame_object(address))
    }

    /// How many activations are open.
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    /// What `value` holds in the running activation.
    pub fn value(&self, value: SsaVarId) -> Value<T> {
        self.frame()
            .map_or(Value::Unknown, |frame| frame.value(value))
    }

    /// Returns whether a reservation may exist, without assuming its granule or success.
    pub const fn reservation_possible(&self) -> bool {
        self.reservation_possible
    }

    /// Updates the thread's reservation abstraction after exclusive or unknown effects.
    pub fn set_reservation_possible(&mut self, possible: bool) {
        self.reservation_possible = possible;
    }

    /// The memory.
    pub const fn memory(&self) -> &Memory {
        &self.memory
    }

    /// The memory, to write it.
    pub const fn memory_mut(&mut self) -> &mut Memory {
        &mut self.memory
    }

    /// Reads the value of a static/global field, or `Value::Unknown` if unset.
    #[must_use]
    pub fn static_field(&self, field: &T::FieldRef) -> Value<T> {
        self.managed
            .static_fields
            .get(field)
            .cloned()
            .unwrap_or(Value::Unknown)
    }

    /// Writes `value` into static/global field `field` (omitting `Value::Unknown`).
    pub fn set_static_field(&mut self, field: T::FieldRef, value: Value<T>) {
        if matches!(value, Value::Unknown) {
            if self.managed.static_fields.contains_key(&field) {
                Arc::make_mut(&mut self.managed)
                    .static_fields
                    .remove(&field);
            }
        } else {
            Arc::make_mut(&mut self.managed)
                .static_fields
                .insert(field, value);
        }
    }

    /// Allocates a managed array of `len` elements initialized to `Value::Unknown`.
    pub fn allocate_managed_array(&mut self, len: usize) -> Option<Address> {
        self.allocate_managed_array_with(vec![Value::Unknown; len])
    }

    /// Allocates a managed array pre-populated with `elements`.
    pub fn allocate_managed_array_with(&mut self, elements: Vec<Value<T>>) -> Option<Address> {
        let address = self.fresh_heap()?;
        let Root::Heap(id) = address.root() else {
            return None;
        };
        Arc::make_mut(&mut self.managed)
            .objects
            .insert(id, ManagedObject::Array(elements));
        Some(address)
    }

    /// Allocates an empty managed object with named fields.
    pub fn allocate_managed_object(&mut self) -> Option<Address> {
        let address = self.fresh_heap()?;
        let Root::Heap(id) = address.root() else {
            return None;
        };
        Arc::make_mut(&mut self.managed)
            .objects
            .insert(id, ManagedObject::Object(HashMap::new()));
        Some(address)
    }

    /// Allocates an immutable managed byte buffer.
    pub fn allocate_managed_bytes(&mut self, bytes: Vec<u8>) -> Option<Address> {
        let address = self.fresh_heap()?;
        let Root::Heap(id) = address.root() else {
            return None;
        };
        Arc::make_mut(&mut self.managed)
            .objects
            .insert(id, ManagedObject::Bytes(bytes.into_boxed_slice()));
        Some(address)
    }

    /// Reads the raw bytes of a managed byte buffer at `address`, if known.
    #[must_use]
    pub fn managed_bytes(&self, address: Address) -> Option<&[u8]> {
        if address.offset() != 0 {
            return None;
        }
        let Root::Heap(id) = address.root() else {
            return None;
        };
        match self.managed.objects.get(&id)? {
            ManagedObject::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Returns the length of a managed array at `address`, if known.
    #[must_use]
    pub fn managed_array_len(&self, address: Address) -> Option<usize> {
        if address.offset() != 0 {
            return None;
        }
        let Root::Heap(id) = address.root() else {
            return None;
        };
        match self.managed.objects.get(&id)? {
            ManagedObject::Array(elements) => Some(elements.len()),
            _ => None,
        }
    }

    /// Returns the elements slice of a managed array at `address`, if known.
    #[must_use]
    pub fn managed_array_elements(&self, address: Address) -> Option<&[Value<T>]> {
        if address.offset() != 0 {
            return None;
        }
        let Root::Heap(id) = address.root() else {
            return None;
        };
        match self.managed.objects.get(&id)? {
            ManagedObject::Array(elements) => Some(elements.as_slice()),
            _ => None,
        }
    }

    /// Reads element `index` of a managed array at `address`.
    #[must_use]
    pub fn managed_array_get(&self, address: Address, index: usize) -> Option<Value<T>> {
        self.managed_array_elements(address)?.get(index).cloned()
    }

    /// Writes `value` into element `index` of a managed array at `address`.
    /// Returns `true` when `address` is a known managed array and `index` is in bounds.
    pub fn managed_array_set(&mut self, address: Address, index: usize, value: Value<T>) -> bool {
        if address.offset() != 0 {
            return false;
        }
        let Root::Heap(id) = address.root() else {
            return false;
        };
        let Some(ManagedObject::Array(elements)) = self.managed.objects.get(&id) else {
            return false;
        };
        if index >= elements.len() {
            return false;
        }
        if let Some(ManagedObject::Array(elements)) =
            Arc::make_mut(&mut self.managed).objects.get_mut(&id)
            && let Some(slot) = elements.get_mut(index)
        {
            *slot = value;
            return true;
        }
        false
    }

    /// Fills every element of a managed array at `address` with `value`.
    pub fn managed_array_fill(&mut self, address: Address, value: Value<T>) -> bool {
        if address.offset() != 0 {
            return false;
        }
        let Root::Heap(id) = address.root() else {
            return false;
        };
        if !matches!(self.managed.objects.get(&id), Some(ManagedObject::Array(_))) {
            return false;
        }
        if let Some(ManagedObject::Array(elements)) =
            Arc::make_mut(&mut self.managed).objects.get_mut(&id)
        {
            for slot in elements.iter_mut() {
                *slot = value.clone();
            }
            return true;
        }
        false
    }

    /// Clobbers all elements of a managed array at `address` to `Value::Unknown`.
    pub fn clobber_managed_array(&mut self, address: Address) {
        let _ = self.managed_array_fill(address, Value::Unknown);
    }

    /// Reads field `field` from a managed object at `address`.
    #[must_use]
    pub fn managed_field_get(&self, address: Address, field: &T::FieldRef) -> Option<Value<T>> {
        if address.offset() != 0 {
            return None;
        }
        let Root::Heap(id) = address.root() else {
            return None;
        };
        match self.managed.objects.get(&id)? {
            ManagedObject::Object(fields) => {
                Some(fields.get(field).cloned().unwrap_or(Value::Unknown))
            }
            _ => None,
        }
    }

    /// Writes `value` to field `field` of a managed object at `address`.
    pub fn managed_field_set(
        &mut self,
        address: Address,
        field: T::FieldRef,
        value: Value<T>,
    ) -> bool {
        if address.offset() != 0 {
            return false;
        }
        let Root::Heap(id) = address.root() else {
            return false;
        };
        if !matches!(
            self.managed.objects.get(&id),
            Some(ManagedObject::Object(_))
        ) {
            return false;
        }
        if let Some(ManagedObject::Object(fields)) =
            Arc::make_mut(&mut self.managed).objects.get_mut(&id)
        {
            if matches!(value, Value::Unknown) {
                fields.remove(&field);
            } else {
                fields.insert(field, value);
            }
            return true;
        }
        false
    }

    /// Returns (creating on first use) the address of the managed by-reference
    /// cell backing `local_index` in the running activation.
    pub fn local_cell_address(
        &mut self,
        local_index: u32,
        ptr_size: PointerSize,
    ) -> Option<Address> {
        let activation = self.frame()?.activation();
        if let Some(&id) = self.managed.local_cells.get(&(activation, local_index)) {
            return Some(Address::new(Root::Heap(id), 0, ptr_size));
        }
        let address = self.fresh_heap()?;
        let Root::Heap(id) = address.root() else {
            return None;
        };
        let store = Arc::make_mut(&mut self.managed);
        store
            .objects
            .insert(id, ManagedObject::Cell(Value::Unknown));
        store.local_cells.insert((activation, local_index), id);
        Some(Address::new(Root::Heap(id), 0, ptr_size))
    }

    /// Reads the value from a managed by-reference cell at `address`, if `address`
    /// identifies one.
    #[must_use]
    pub fn managed_cell_get(&self, address: Address) -> Option<Value<T>> {
        if address.offset() != 0 {
            return None;
        }
        let Root::Heap(id) = address.root() else {
            return None;
        };
        match self.managed.objects.get(&id)? {
            ManagedObject::Cell(value) => Some(value.clone()),
            _ => None,
        }
    }

    /// Writes `value` into a managed by-reference cell at `address`, returning
    /// `true` when `address` identifies one.
    pub fn managed_cell_set(&mut self, address: Address, value: Value<T>) -> bool {
        if address.offset() != 0 {
            return false;
        }
        let Root::Heap(id) = address.root() else {
            return false;
        };
        if !matches!(self.managed.objects.get(&id), Some(ManagedObject::Cell(_))) {
            return false;
        }
        if let Some(ManagedObject::Cell(slot)) =
            Arc::make_mut(&mut self.managed).objects.get_mut(&id)
        {
            *slot = value;
            return true;
        }
        false
    }

    /// Removes local cell mappings owned by a returning activation.
    fn release_local_cells(&mut self, activation: u32) {
        if !self
            .managed
            .local_cells
            .keys()
            .any(|(act, _)| *act == activation)
        {
            return;
        }
        let store = Arc::make_mut(&mut self.managed);
        let removed: Vec<u32> = store
            .local_cells
            .iter()
            .filter_map(|((act, _), id)| (*act == activation).then_some(*id))
            .collect();
        store.local_cells.retain(|(act, _), _| *act != activation);
        for id in removed {
            store.objects.remove(&id);
        }
    }

    /// Clobbers all managed state (static fields and heap objects) while keeping
    /// local-cell identities intact (resetting their held values to `Unknown`).
    pub fn clobber_all_managed(&mut self) {
        if self.managed.is_empty() {
            return;
        }
        let store = Arc::make_mut(&mut self.managed);
        store.static_fields.clear();
        let local_ids: BTreeSet<u32> = store.local_cells.values().copied().collect();
        store.objects.retain(|id, _| local_ids.contains(id));
        for object in store.objects.values_mut() {
            if let ManagedObject::Cell(slot) = object {
                *slot = Value::Unknown;
            }
        }
    }

    /// Clobbers only the managed state a call's declared [`CallMemory`] may write.
    ///
    /// Returns `true` when the call's writes were completely accounted for by
    /// managed fields alone (no unmanaged memory or escaped heap writes), so
    /// the caller may preserve byte memory and unrelated static fields.
    pub fn clobber_managed_for_call(
        &mut self,
        memory: Option<&CallMemory<T>>,
        arguments: &[Value<T>],
    ) -> bool {
        let Some(CallMemory::Only(accesses)) = memory else {
            self.clobber_all_managed();
            return false;
        };
        let mut writes_unmanaged = false;
        let mut writes_escaped = false;
        let mut fields_written: Vec<&T::FieldRef> = Vec::new();
        let mut pointee_args: Vec<usize> = Vec::new();
        for access in accesses {
            let writes = matches!(
                access.access,
                AccessMode::Write | AccessMode::MayWrite | AccessMode::Update
            );
            if !writes {
                continue;
            }
            match &access.location {
                CallLocation::Field(field) => fields_written.push(field),
                CallLocation::Pointee { arg, .. } => {
                    writes_unmanaged = true;
                    if let Ok(index) = usize::try_from(*arg) {
                        pointee_args.push(index);
                    }
                }
                CallLocation::Escaped => {
                    writes_unmanaged = true;
                    writes_escaped = true;
                }
                CallLocation::Frame { .. } => {
                    writes_unmanaged = true;
                }
            }
        }
        if writes_escaped {
            self.clobber_all_managed();
            return false;
        }
        if !fields_written.is_empty() && !self.managed.static_fields.is_empty() {
            let store = Arc::make_mut(&mut self.managed);
            for field in fields_written {
                store.static_fields.remove(field);
            }
        }
        for arg_idx in pointee_args {
            if let Some(Value::Addr(addr)) = arguments.get(arg_idx)
                && let Root::Heap(id) = addr.root()
                && self.managed.objects.contains_key(&id)
            {
                let store = Arc::make_mut(&mut self.managed);
                match store.objects.get_mut(&id) {
                    Some(ManagedObject::Cell(slot)) => *slot = Value::Unknown,
                    Some(ManagedObject::Array(elems)) => {
                        for elem in elems.iter_mut() {
                            *elem = Value::Unknown;
                        }
                    }
                    Some(ManagedObject::Object(fields)) => fields.clear(),
                    Some(ManagedObject::Bytes(_)) | None => {}
                }
            }
        }
        !writes_unmanaged
    }

    /// Returns the number of retained physical locations.
    fn machine_len(&self) -> usize {
        self.machine.as_ref().map_or(0, Bank::len)
    }

    /// Bounds storage for the retained cells and the proposed additions.
    pub fn machine_storage_bytes(&self, additional: usize) -> usize {
        self.machine_len()
            .saturating_add(additional)
            .saturating_mul(Bank::<T>::entry_bytes())
    }

    /// Returns whether a physical location already owns bank storage.
    pub fn has_machine(&self, key: CallInputKey) -> bool {
        self.machine.as_ref().is_some_and(|bank| bank.contains(key))
    }

    /// Publishes one actual source value without modifying any existing SSA
    /// definition, with what else is known of it ([`Carried`]).
    pub fn publish_machine(
        &mut self,
        key: CallInputKey,
        value: Value<T>,
        layout: TypeLayout,
        pointer: PointerSize,
        Carried { dependence, span }: Carried,
    ) {
        if dependence == Dependence::Fixed {
            if self.machine_dependence.contains_key(&key) {
                Arc::make_mut(&mut self.machine_dependence).remove(&key);
            }
        } else if self.machine_dependence.get(&key) != Some(&dependence) {
            Arc::make_mut(&mut self.machine_dependence).insert(key, dependence);
        }
        match span {
            Some(span) => {
                if self.machine_spans.get(&key) != Some(&span) {
                    Arc::make_mut(&mut self.machine_spans).insert(key, span);
                }
            }
            None => {
                if self.machine_spans.contains_key(&key) {
                    Arc::make_mut(&mut self.machine_spans).remove(&key);
                }
            }
        }
        if self.machine.is_none() && value == Value::Unknown {
            return;
        }
        self.machine
            .get_or_insert_with(Bank::default)
            .publish(key, value, layout, pointer);
        if self.machine.as_ref().is_some_and(|bank| bank.len() == 0) {
            self.machine = None;
        }
    }

    /// Returns a physical value only under the same representation, in the reader's type.
    pub fn machine_value(
        &self,
        key: CallInputKey,
        layout: TypeLayout,
        pointer: PointerSize,
    ) -> Option<Value<T>> {
        self.machine.as_ref()?.get(key, layout, pointer)
    }

    /// Forgets physical values when the selected implementation supplies no machine contract.
    pub fn clear_machine(&mut self) {
        self.machine = None;
        if !self.machine_dependence.is_empty() {
            Arc::make_mut(&mut self.machine_dependence).clear();
        }
        if !self.machine_spans.is_empty() {
            Arc::make_mut(&mut self.machine_spans).clear();
        }
    }

    /// Returns an unused definition identity, refusing namespace exhaustion.
    pub fn fresh_run(&mut self) -> Option<u32> {
        let Ok(run) = u32::try_from(self.next_run) else {
            self.identity_exhausted = true;
            return None;
        };
        self.next_run = self.next_run.saturating_add(1);
        Some(run)
    }

    /// Returns an unused heap identity, refusing namespace exhaustion.
    pub fn fresh_heap(&mut self) -> Option<Address> {
        let Ok(block) = u32::try_from(self.next_heap) else {
            self.identity_exhausted = true;
            return None;
        };
        self.next_heap = self.next_heap.saturating_add(1);
        Some(Address::of_root(Root::Heap(block)))
    }

    /// Whether this state, which a path comes back round with, is the one it
    /// held at `mark` up to the numbers it took since: every activation, run
    /// and block taken after the mark renamed to the one taken as many before
    /// it ([`Renaming`]), every older one kept, and the renaming a bijection
    /// that keeps their order. A path holding such a state does from here
    /// what it did from the mark, under its own numbers.
    ///
    /// The frames are compared first, the memory only where they agree: a
    /// round that changes a value its function holds differs there. Each
    /// activation the mark does not hold itself is renamed and compared on
    /// its own first, the innermost first, so the first that differs settles
    /// it without renaming the rest.
    pub fn recurs_as(&self, mark: &Self) -> bool {
        if self.frames.len() != mark.frames.len()
            || self.reservation_possible != mark.reservation_possible
            || self.identity_exhausted != mark.identity_exhausted
            || self.handed.len() != mark.handed.len()
            || (!Arc::ptr_eq(&self.machine_dependence, &mark.machine_dependence)
                && self.machine_dependence != mark.machine_dependence)
        {
            return false;
        }
        // Reject frames that differ in any field or value shape invariant under
        // renaming (innermost first) before comparing full state or cloning.
        let shape_differs = self
            .frames
            .iter()
            .zip(&mark.frames)
            .rev()
            .any(|(now, held)| !Arc::ptr_eq(now, held) && !now.same_renaming_shape(held));
        if shape_differs {
            return false;
        }
        if self == mark {
            return true;
        }
        let counters = |state: &Self| [state.next_activation, state.next_run, state.next_heap];
        let mut renaming = Renaming::since(counters(mark), counters(self));
        if renaming.is_identity() {
            return false;
        }
        // An activation renames to the same whatever else is renamed, so
        // one that differs from the mark's, renamed, settles it, the
        // innermost first. One the mark holds itself is as it was then and
        // took no number since.
        let differs = self
            .frames
            .iter()
            .zip(&mark.frames)
            .rev()
            .filter(|(now, held)| !Arc::ptr_eq(now, held))
            .any(|(now, held)| {
                let mut renamed = Frame::clone(now);
                renamed.rename(&mut Renaming::since(counters(mark), counters(self)));
                renamed != **held
            });
        if differs {
            return false;
        }
        let Self {
            frames,
            memory,
            managed,
            machine,
            next_run: _,
            next_heap: _,
            next_activation: _,
            reservation_possible,
            identity_exhausted,
            exceptions,
            handed,
            machine_dependence,
            machine_spans,
        } = self;
        let mut renamed_frames = frames.clone();
        renamed_frames.rename(&mut renaming);
        if !renaming.holds() || renamed_frames != mark.frames {
            return false;
        }
        let (mut memory, mut managed, mut machine, mut exceptions, mut handed, mut machine_spans) = (
            memory.clone(),
            ManagedStore::clone(managed),
            machine.clone(),
            exceptions.clone(),
            handed.clone(),
            machine_spans.clone(),
        );
        memory.rename(&mut renaming);
        if !managed.is_empty() {
            managed.rename(&mut renaming);
        }
        machine.rename(&mut renaming);
        exceptions.rename(&mut renaming);
        handed.rename(&mut renaming);
        if !machine_spans.is_empty() {
            machine_spans.rename(&mut renaming);
        }
        renaming.holds()
            && memory == mark.memory
            && managed == *mark.managed
            && machine == mark.machine
            && *reservation_possible == mark.reservation_possible
            && *identity_exhausted == mark.identity_exhausted
            && exceptions == mark.exceptions
            && handed == mark.handed
            && *machine_dependence == mark.machine_dependence
            && machine_spans == mark.machine_spans
    }

    /// The number this state gives the next activation it enters.
    #[must_use]
    pub const fn next_activation(&self) -> u64 {
        self.next_activation
    }

    /// Returns an unused activation identity, refusing namespace exhaustion.
    pub fn fresh_activation(&mut self) -> Option<u32> {
        let Ok(activation) = u32::try_from(self.next_activation) else {
            self.identity_exhausted = true;
            return None;
        };
        self.next_activation = self.next_activation.saturating_add(1);
        Some(activation)
    }

    /// Defines a value after admitting its entry and fresh identity.
    pub fn define(&mut self, value: SsaVarId, held: Value<T>) -> bool {
        let Some(run) = self.fresh_run() else {
            return false;
        };
        if let Some(frame) = self.frame_mut() {
            frame.define(value, held, run);
            return true;
        }
        true
    }

    /// Defines a call's outputs (an [`SsaOp::CallClobber`]'s) from the
    /// physical cells `machine` binds them to, each read in its own layout
    /// (`layout_of`); an output no cell binds, or one the bank holds in no
    /// matching representation, is unknown.
    ///
    /// # Errors
    ///
    /// [`MemoryRefusal::MachineState`] where a binding names no output or
    /// binds one twice.
    ///
    /// [`SsaOp::CallClobber`]: crate::ir::SsaOp::CallClobber
    pub fn define_call_outputs(
        &mut self,
        outputs: &[SsaVarId],
        machine: Option<&[CallOutput]>,
        layout_of: impl Fn(SsaVarId) -> Option<TypeLayout>,
        pointer: PointerSize,
    ) -> Result<(), MemoryRefusal> {
        let mut bound = BTreeMap::new();
        for output in machine.into_iter().flatten() {
            let index = usize::try_from(output.index).map_err(|_| MemoryRefusal::MachineState)?;
            let Some(variable) = outputs.get(index) else {
                return Err(MemoryRefusal::MachineState);
            };
            if bound.insert(*variable, output.key).is_some() {
                return Err(MemoryRefusal::MachineState);
            }
        }
        for output in outputs {
            let read = bound.get(output).and_then(|key| {
                layout_of(*output).and_then(|layout| self.machine_value(*key, layout, pointer))
            });
            let spanned = read.is_some();
            self.define(*output, read.unwrap_or(Value::Unknown));
            if let Some(dependence) = bound
                .get(output)
                .and_then(|key| self.machine_dependence.get(key))
            {
                self.set_dependence(*output, *dependence);
            }
            // A register reads back only in the representation it was
            // published in, and then spans what it was published spanning.
            if spanned
                && let Some(span) = bound
                    .get(output)
                    .and_then(|key| self.machine_spans.get(key))
                    .copied()
                && let Some(frame) = self.frame_mut()
            {
                frame.set_span(*output, Some(span));
            }
        }
        Ok(())
    }

    /// Whether control may come back to an activation the running one
    /// returns to: it has a caller, and no call stated never to return
    /// entered it. A transfer to code the run cannot know hands control on
    /// for good only where it may not: code that may return past it would
    /// go on where the run does not follow.
    #[must_use]
    pub fn returns_to_caller(&self) -> bool {
        self.frames.len() > 1 && !self.frame().is_some_and(Frame::entered_never_returning)
    }

    /// How `value` of the running activation depends on the process launch.
    #[must_use]
    pub fn dependence(&self, value: SsaVarId) -> Dependence {
        self.frame()
            .map_or(Dependence::Fixed, |frame| frame.dependence(value))
    }

    /// What else is known of `value` of the running activation
    /// ([`Carried`]): how it depends on the launch, and its span.
    #[must_use]
    pub fn carried(&self, value: SsaVarId) -> Carried {
        self.frame().map_or_else(Carried::default, |frame| Carried {
            dependence: frame.dependence(value),
            span: frame.span(value),
        })
    }

    /// States how `value` of the running activation depends on the process
    /// launch.
    pub fn set_dependence(&mut self, value: SsaVarId, dependence: Dependence) {
        if let Some(frame) = self.frame_mut() {
            frame.set_dependence(value, dependence);
        }
    }

    /// States what else is known of `value` of the running activation
    /// ([`Carried`]): how it depends on the launch, and its span.
    pub fn set_carried(&mut self, value: SsaVarId, carried: Carried) {
        if let Some(frame) = self.frame_mut() {
            frame.set_dependence(value, carried.dependence);
            frame.set_span(value, carried.span);
        }
    }

    /// Begins running `op`, one of the running activation's own operations:
    /// how what it writes depends on the process launch ([`Writing`]). Where
    /// the launch decided the activation runs it ([`Frame::governed`]),
    /// everything it writes varies. Otherwise each access goes through an
    /// address moving as the value naming it does, a store writes what its
    /// value holds of the launch, and an operation computing what it writes
    /// from what it reads as well writes a fixed content only where both are
    /// fixed. An operand that is neither an address nor a stored value but
    /// depends on the launch (an index, a count) makes every access vary. An
    /// operation naming no access is opaque: whatever it reads of the launch
    /// makes what it writes vary. A run that begins in no launch derives
    /// nothing from one.
    pub fn begin_operation(&mut self, op: &SsaOp<T>) {
        if !self.memory.has_launch() {
            return;
        }
        let Some(frame) = self.frame() else {
            return;
        };
        let writing = if frame.governed().is_some() {
            Writing {
                content: Dependence::Varies,
                ..Writing::default()
            }
        } else {
            let mut accessed = false;
            let mut combines = false;
            let mut reads_at: Option<Dependence> = None;
            let mut writes_at: Option<Dependence> = None;
            let mut content: Option<Dependence> = None;
            let mut named = BTreeSet::new();
            op.for_each_addressed_access(|access| {
                accessed = true;
                named.insert(access.addr);
                let at = frame.dependence(access.addr);
                if access.reads {
                    reads_at = Some(reads_at.map_or(at, |held| held.join(at)));
                }
                if access.writes {
                    writes_at = Some(writes_at.map_or(at, |held| held.join(at)));
                    let stored = access.value.map_or(Dependence::Fixed, |value| {
                        named.insert(value);
                        frame.dependence(value)
                    });
                    content = Some(content.map_or(stored, |held| held.join(stored)));
                    combines |= access.reads && access.value.is_some();
                }
            });
            let mut others = Dependence::Fixed;
            op.for_each_use(|used| {
                if !named.contains(&used) {
                    others = others.join(frame.dependence(used));
                }
            });
            if !accessed {
                let mut fixed = true;
                op.for_each_use(|used| fixed &= frame.dependence(used) == Dependence::Fixed);
                Writing::opaque(fixed)
            } else if others != Dependence::Fixed {
                Writing {
                    reads_at: Dependence::Varies,
                    writes_at: Dependence::Varies,
                    content: Dependence::Varies,
                    ..Writing::default()
                }
            } else {
                Writing {
                    reads_at: reads_at.unwrap_or_default(),
                    writes_at: writes_at.unwrap_or_default(),
                    content: content.unwrap_or_default(),
                    combines,
                    opaque: false,
                }
            }
        };
        self.memory.begin_operation(writing);
    }

    /// Begins running the call `op` as an opaque operation: a routine the
    /// run models or does not follow, whose results and writes vary where
    /// an input does, the launch decided the call runs, or it reads
    /// anything of the launch ([`Writing::opaque`]).
    pub fn begin_call(&mut self, op: &SsaOp<T>) {
        if !self.memory.has_launch() {
            return;
        }
        let Some(frame) = self.frame() else {
            return;
        };
        let mut fixed = frame.governed().is_none();
        op.for_each_use(|used| fixed &= frame.dependence(used) == Dependence::Fixed);
        self.memory.begin_operation(Writing::opaque(fixed));
    }

    /// Ends the operation [`Self::begin_operation`] began, stating how each
    /// value `op` defined depends on the launch. Where the launch decided the
    /// operation runs, each varies. A load defines what it read
    /// ([`Memory::operation_read`]); an operation reading memory otherwise
    /// defines a fixed value only where what it read and its operands are
    /// fixed. Any other defines what its operands make of its result
    /// ([`Dependence::of_result`]), its flags as [`Dependence::of_flags`]
    /// states, and anything else it defines varies unless every operand is
    /// fixed. An operation that read anything of the launch without naming
    /// the access defines what varies.
    pub fn end_operation(&mut self, op: &SsaOp<T>) {
        if !self.memory.has_launch() {
            return;
        }
        let Some(frame) = self.frame() else {
            return;
        };
        let read = self.memory.operation_read();
        let governed = frame.governed().is_some();
        let mut reads = false;
        op.for_each_addressed_access(|access| reads |= access.reads);
        let used = |value: SsaVarId| frame.dependence(value);
        let constant = |value: SsaVarId| Dependence::integer(&frame.value(value));
        let mut fixed = true;
        op.for_each_use(|value| fixed &= used(value) == Dependence::Fixed);
        let result = if governed {
            Dependence::Varies
        } else if reads {
            if Self::loads(op) {
                read
            } else if read == Dependence::Fixed && fixed {
                Dependence::Fixed
            } else {
                Dependence::Varies
            }
        } else if read != Dependence::Fixed {
            Dependence::Varies
        } else {
            Dependence::of_result(op, used, constant)
        };
        let (dest, flags) = (op.dest(), op.flags_dest());
        let defined: Vec<(SsaVarId, Dependence)> = op
            .defs()
            .map(|def| {
                let dependence = if Some(def) == dest {
                    result
                } else if Some(def) == flags {
                    Dependence::of_flags(result)
                } else if fixed && read == Dependence::Fixed && !governed {
                    Dependence::Fixed
                } else {
                    Dependence::Varies
                };
                (def, dependence)
            })
            .collect();
        for (def, dependence) in defined {
            self.set_dependence(def, dependence);
        }
        self.memory.begin_operation(Writing::default());
    }

    /// Whether `op` defines as its result the value it reads from memory,
    /// as a load does, or the old value an atomic update read.
    fn loads(op: &SsaOp<T>) -> bool {
        matches!(
            op,
            SsaOp::LoadIndirect { .. }
                | SsaOp::LoadField { .. }
                | SsaOp::LoadElement { .. }
                | SsaOp::LoadStaticField { .. }
                | SsaOp::LoadObj { .. }
                | SsaOp::VectorLoad { .. }
                | SsaOp::VectorBroadcastLoad { .. }
                | SsaOp::AtomicLoad { .. }
                | SsaOp::AtomicExchange { .. }
                | SsaOp::AtomicLockRmw { .. }
                | SsaOp::AtomicCmpXchg { .. }
        )
    }

    /// The never-written bits `value` carries in the running activation.
    pub fn marks(&self, value: SsaVarId) -> Option<&Marks> {
        self.frame().and_then(|frame| frame.marks(value))
    }

    /// States the never-written bits `value` carries in the running
    /// activation, `None` for none.
    pub fn set_marks(&mut self, value: SsaVarId, marks: Option<Marks>) {
        if (marks.is_some() || self.marks(value).is_some())
            && let Some(frame) = self.frame_mut()
        {
            frame.set_marks(value, marks);
        }
    }

    /// Where the pointer `value` holds in the running activation was formed,
    /// where it was formed anywhere.
    pub fn formed(&self, value: SsaVarId) -> Option<Origin> {
        self.frame()?.formed(value)
    }

    /// States where the pointer `value` holds in the running activation was
    /// formed, `None` for nowhere.
    pub fn set_formed(&mut self, value: SsaVarId, object: Option<Origin>) {
        if let Some(frame) = self.frame_mut() {
            frame.set_formed(value, object);
        }
    }

    /// Narrows the span of `value` in the running activation to `span`
    /// ([`Span`]), and the span memory keeps of the store it equals, where
    /// the store still holds it ([`Frame::kept`]).
    pub fn narrow_span(&mut self, value: SsaVarId, span: Span) {
        let Some(frame) = self.frame_mut() else {
            return;
        };
        frame.set_span(value, Some(span));
        let holder = Holder {
            activation: frame.activation(),
            value,
        };
        if let Some((at, width)) = frame.kept(value) {
            self.memory.narrow_span(at, width, holder, span);
        }
    }

    /// States that `value` of the running activation was just stored in
    /// `width` bytes at `at`, and keeps the span it has in memory as that of
    /// the store, with `value` known to equal what the store holds, so a
    /// comparison narrowing it narrows the store's span too. A value held
    /// exactly keeps none: what memory holds says it
    /// ([`Memory::held_span`]), and where paths that stored different ones
    /// meet, memory's join keeps their hull ([`Memory::join`]).
    pub fn store_span(&mut self, value: SsaVarId, at: Address, width: usize) {
        let Some(frame) = self.frame() else {
            return;
        };
        let (span, activation) = (frame.span(value), frame.activation());
        if frame.kept(value) != Some((at, width))
            && let Some(frame) = self.frame_mut()
        {
            frame.set_kept(value, Some((at, width)));
        }
        self.memory
            .keep_span(at, width, span, Holder { activation, value });
    }

    /// States the span memory keeps of the store of `width` bytes at `at` as
    /// that of `value`, which a load of it just defined in the running
    /// activation, with `value` known to equal what the store holds. A value
    /// held exactly says all a span would; one the load could only name,
    /// the bytes having joined to none known, says nothing.
    pub fn load_span(&mut self, value: SsaVarId, at: Address, width: usize) {
        let held = self.value(value);
        let Some(frame) = self.frame() else {
            return;
        };
        let named = matches!(&held, Value::Addr(address)
            if address.names_itself(frame.activation(), value));
        if !named && frame.held_span(value, &held).is_some() {
            return;
        }
        let holder = Holder {
            activation: frame.activation(),
            value,
        };
        if let Some(span) = self.memory.load_span(at, width, holder)
            && let Some(frame) = self.frame_mut()
        {
            frame.set_span(value, Some(span));
            frame.set_kept(value, Some((at, width)));
        }
    }

    /// States what the conditions this path took establish of `value` in
    /// the running activation, `None` for nothing.
    pub fn refine(&mut self, value: SsaVarId, refined: Option<Refined<T>>) {
        if let Some(frame) = self.frame_mut() {
            frame.refine(value, refined);
        }
    }

    /// Lets the running activation forget what `unread` lets it forget of
    /// the values nothing reads again ([`Frame::forget_unread`]), copying it
    /// only where it knows any.
    pub fn forget_unread(&mut self, unread: &Unread<'_>) {
        if let Some(frame) = self.frames.last_mut()
            && frame.knows_unread(unread)
        {
            Arc::make_mut(frame).forget_unread(unread);
        }
    }

    /// Opens `frame`, a callee executed in place, as the running activation.
    pub fn call(&mut self, frame: Frame<T>) {
        self.frames.push(Arc::new(frame));
        self.bound_stated_frame();
    }

    /// Bounds the stack objects the host states for the root
    /// ([`Memory::set_stated_frame_floor`]) to the root function's own frame:
    /// above the entry of the shallowest live callee on its stack, whose
    /// storage the root's layout does not describe, and nowhere once the
    /// root's activation runs a body other than the root's (body 0), by a
    /// tail call or a continuation.
    fn bound_stated_frame(&mut self) {
        let floor = match self.frames.first() {
            Some(root) if root.body() == 0 => self
                .frames
                .iter()
                .skip(1)
                .map(|frame| frame.entry_stack_address())
                .filter(|entry| entry.root() == Root::Stack)
                .map(|entry| entry.offset())
                .min()
                .unwrap_or(i64::MIN),
            Some(_) => i64::MAX,
            None => i64::MIN,
        };
        self.memory.set_stated_frame_floor(floor);
    }

    /// Replaces a retired caller with its admitted tail callee at the same depth.
    ///
    /// The explorer closes the caller's loop visits and releases its stack before
    /// this transfer. The replacement retains the enclosing caller's continuation
    /// without allocating another frame-vector entry. Returns `None` without a
    /// running activation with the new frame's bound input values.
    pub fn tail_call(&mut self, frame: Frame<T>) -> Option<()> {
        *self.frames.last_mut()? = Arc::new(frame);
        self.bound_stated_frame();
        Some(())
    }

    /// Changes source bodies at the same physical depth without releasing any storage.
    pub fn continue_source(
        &mut self,
        ssa: &SsaFunction<T>,
        body: usize,
        stack: Address,
        bound: Vec<(SsaVarId, Value<T>)>,
    ) -> Option<()> {
        let run = self.fresh_run()?;
        self.frame_mut()?
            .continue_source(ssa, body, stack, bound, run);
        self.bound_stated_frame();
        Some(())
    }

    /// Releases the running activation's storage while retaining values for ABI binding.
    ///
    /// Detached storage belongs only to its activation. An ABI-shared stack loses
    /// only the bytes below this frame's entry, preserving the enclosing caller's
    /// storage. Policy refusal returns `None` and prevents publication of the path.
    pub fn release_stack(&mut self) -> Option<()> {
        let frame = self.frames.last()?;
        if frame.stack_root() == Root::Stack {
            self.memory.release_below(frame.release_entry_stack());
        } else {
            self.memory.release_activation(
                frame.stack_root(),
                frame.release_entry_stack(),
                frame.activation(),
            );
        }
        Some(())
    }

    /// Closes the running activation after releasing its stack contents.
    ///
    /// Returns the closed frame on success. Policy refusal returns `None` with
    /// the frame still suspended; the explorer discards that path's observations.
    ///
    /// `handed_back` are the values the activation hands its caller beside
    /// those it states as handed ([`Self::take_handed`]): its result and the
    /// registers it leaves. A pointer among them into its frame is one that
    /// survives it ([`Memory::end_frame`]).
    pub fn return_from(&mut self, handed_back: &[&Value<T>]) -> Option<Frame<T>> {
        self.release_stack()?;
        let frame = self.frames.pop().map(Arc::unwrap_or_clone);
        if let Some(frame) = &frame {
            let entry = (frame.stack_root() == Root::Stack).then(|| frame.release_entry_stack());
            let handed: Vec<Address> = handed_back
                .iter()
                .copied()
                .chain(self.handed.iter().map(|(_, passed)| &passed.value))
                .filter_map(Value::address)
                .collect();
            self.memory.end_frame(frame.activation(), entry, &handed);
            self.release_local_cells(frame.activation());
        }
        self.bound_stated_frame();
        frame
    }

    /// States that `value`, handed back by an activation that returned,
    /// points into that activation's frame where it does
    /// ([`Memory::returned_frame`]): an access through it is a use of
    /// storage that ended.
    pub fn bind_returned(&mut self, value: SsaVarId) {
        let frame = self
            .value(value)
            .address()
            .and_then(|address| self.memory.returned_frame(address));
        if let Some(frame) = frame {
            self.set_formed(value, Some(Origin::Object(frame)));
        }
    }

    /// The C++ exceptions the run has thrown and not yet finished handling.
    #[must_use]
    pub const fn exceptions(&self) -> &Exceptions<T> {
        &self.exceptions
    }

    /// The C++ exceptions, to throw, catch and finish with one.
    pub const fn exceptions_mut(&mut self) -> &mut Exceptions<T> {
        &mut self.exceptions
    }

    /// Returns what both of two states know, when every activation of one
    /// stands where the other's does; `None` when they do not, or where an
    /// activation of one holds an address the other's holds a number no
    /// mapping holds for ([`Frame::join`]).
    ///
    /// # Arguments
    ///
    /// * `other` - The state on another path.
    /// * `numbers` - How the program's numbers lie in its memory.
    pub fn join(&self, other: &Self, numbers: Numbers<'_>) -> Option<Self> {
        // Paths handling different exceptions stay apart: a handler's
        // `__cxa_end_catch` acts on the exception its own path caught. So do
        // paths a return handed different values to, which the call it
        // returns to has yet to take.
        if self.frames.len() != other.frames.len()
            || !self.memory.same_instruction_sources(&other.memory)
            || self.exceptions != other.exceptions
            || self.handed != other.handed
            || !self
                .frames
                .iter()
                .zip(&other.frames)
                .rev()
                .all(|(left, right)| Arc::ptr_eq(left, right) || left.same_activation(right))
        {
            return None;
        }

        // An activation both paths hold alike joins to itself, kept shared.
        let mut frames = Vec::with_capacity(self.frames.len());
        for (left, right) in self.frames.iter().zip(&other.frames) {
            if Arc::ptr_eq(left, right) || left == right {
                frames.push(Arc::clone(left));
            } else {
                frames.push(Arc::new(left.join(right, numbers)?));
            }
        }
        // A value stored whole keeps a span as a value an activation holds
        // does, widened to the offsets the activations hold.
        let offsets = |root| {
            let mut offsets: Vec<i64> = frames
                .iter()
                .flat_map(|frame| frame.offsets_held(root))
                .collect();
            offsets.sort_unstable();
            offsets.dedup();
            offsets
        };
        let mut memory = self
            .memory
            .join(&other.memory, Some(numbers), |left, right| {
                numbers.spans(left, right, offsets)
            });
        let machine = self
            .machine
            .as_ref()
            .zip(other.machine.as_ref())
            .map(|(left, right)| left.join(right, numbers));
        // A heap object whose address a value held on either path names, and
        // the joined value does not, is one the execution stops following.
        if memory.holds_heap_privately_any() {
            let mut lost = Vec::new();
            for ((left, right), joined) in self.frames.iter().zip(&other.frames).zip(&frames) {
                lost.extend(Frame::heap_roots_lost(left, right, joined));
            }
            if let (Some(left), Some(right), Some(joined)) =
                (&self.machine, &other.machine, &machine)
            {
                lost.extend(Bank::heap_roots_lost(left, right, joined));
            }
            for root in lost {
                memory.escape_heap(root);
            }
        }
        // A register's span holds where both paths state one: their join,
        // as a value's.
        let machine_spans = if Arc::ptr_eq(&self.machine_spans, &other.machine_spans)
            || self.machine_spans.is_empty()
        {
            Arc::clone(&self.machine_spans)
        } else if other.machine_spans.is_empty() {
            Arc::clone(&other.machine_spans)
        } else {
            Arc::new(
                self.machine_spans
                    .iter()
                    .filter_map(|(key, left)| {
                        let right = other.machine_spans.get(key)?;
                        Some((*key, numbers.spans(left, right, offsets)?))
                    })
                    .collect(),
            )
        };
        let machine_dependence = if Arc::ptr_eq(&self.machine_dependence, &other.machine_dependence)
        {
            Arc::clone(&self.machine_dependence)
        } else {
            Arc::new(
                self.machine_dependence
                    .keys()
                    .chain(other.machine_dependence.keys())
                    .map(|key| {
                        let held = |dependence: &BTreeMap<CallInputKey, Dependence>| {
                            dependence.get(key).copied().unwrap_or_default()
                        };
                        (
                            *key,
                            held(&self.machine_dependence).join(held(&other.machine_dependence)),
                        )
                    })
                    .collect(),
            )
        };

        let managed = if Arc::ptr_eq(&self.managed, &other.managed) || self.managed == other.managed
        {
            Arc::clone(&self.managed)
        } else {
            Arc::new(self.managed.join(&other.managed))
        };

        Some(Self {
            frames,
            memory,
            managed,
            machine,
            next_run: self.next_run.max(other.next_run),
            next_heap: self.next_heap.max(other.next_heap),
            next_activation: self.next_activation.max(other.next_activation),
            reservation_possible: self.reservation_possible || other.reservation_possible,
            identity_exhausted: self.identity_exhausted || other.identity_exhausted,
            exceptions: self.exceptions.clone(),
            handed: self.handed.clone(),
            machine_spans,
            machine_dependence,
        })
    }

    /// Whether this state can join `other` ([`Self::join`] returns `Some`),
    /// checked without joining their memories.
    #[must_use]
    pub fn can_join(&self, other: &Self, numbers: Numbers<'_>) -> bool {
        self.frames.len() == other.frames.len()
            && self.memory.same_instruction_sources(&other.memory)
            && self.exceptions == other.exceptions
            && self.handed == other.handed
            && self
                .frames
                .iter()
                .zip(&other.frames)
                .rev()
                .all(|(left, right)| Arc::ptr_eq(left, right) || left.can_join(right, numbers))
    }

    /// Whether this state covers `other`: what both know ([`Self::join`]) is
    /// what this one knows already, so a path holding `other` can do nothing
    /// a path holding this one does not.
    ///
    /// Each activation's join is checked first, the innermost first, where
    /// two rounds of one loop differ: one that would change settles it,
    /// without joining the memories, and one both states share covers
    /// itself unread.
    ///
    /// # Arguments
    ///
    /// * `other` - The state on another path.
    /// * `numbers` - How the program's numbers lie in its memory.
    #[must_use]
    pub fn covers(&self, other: &Self, numbers: Numbers<'_>) -> bool {
        self.frames.len() == other.frames.len()
            && self.memory.same_instruction_sources(&other.memory)
            && self.exceptions == other.exceptions
            && self.handed == other.handed
            && self
                .frames
                .iter()
                .zip(&other.frames)
                .rev()
                .all(|(left, right)| Arc::ptr_eq(left, right) || left.covers(right, numbers))
            && self
                .join(other, numbers)
                .is_some_and(|joined| joined == *self)
    }

    /// Proves a nonempty stack span lies wholly in a live activation's frame:
    /// the extent the host attests or the activation reserved itself, or the
    /// frame it reserved below a realigned base. For a realigned address,
    /// otherwise every place the realigned base may lie: the window's lowest
    /// through its highest, in the frame it was realigned from.
    ///
    /// The function's own frame is storage the IR already treats as never
    /// faulting ([`VariableRole::EntryStackPointer`]): the memory pass deletes
    /// a store there nothing reads, and a load nothing uses. So an access in
    /// it needs no further alignment proof than the frame's.
    ///
    /// [`VariableRole::EntryStackPointer`]: crate::ir::variable::VariableRole::EntryStackPointer
    #[must_use]
    pub fn frame_backed(&self, address: Address, len: usize) -> bool {
        match address.root() {
            Root::Stack | Root::StackFrame(_) => self
                .frames()
                .iter()
                .any(|frame| frame.covers_stack(address, len)),
            Root::StackAligned { .. } => {
                if self
                    .frames()
                    .iter()
                    .any(|frame| frame.covers_realigned(address, len))
                {
                    return true;
                }
                let Some((frame, window)) = address.root().realigned_window() else {
                    return false;
                };
                let spread = window.end().saturating_sub(*window.start());
                let (Some(low), Some(len)) = (
                    window.start().checked_add(address.offset()),
                    usize::try_from(spread)
                        .ok()
                        .and_then(|spread| len.checked_add(spread)),
                ) else {
                    return false;
                };
                self.frames().iter().any(|stack| {
                    stack.covers_stack(Address::new(frame, low, address.pointer_size()), len)
                })
            }
            Root::Symbol
            | Root::Number
            | Root::Heap(_)
            | Root::Opaque { .. }
            | Root::StackDerived { .. } => false,
        }
    }
}

impl<T: Target> RootCongruences for State<T> {
    /// Borrows live root evidence without changing its physical origin or precision.
    fn root_congruence(&self, root: Root) -> Option<RootCongruence> {
        self.frames
            .iter()
            .rev()
            .find_map(|frame| frame.root_congruence(root))
            .or_else(|| self.memory.alignment(root))
    }
}

#[cfg(test)]
mod tests {
    use std::process;

    use super::*;
    use crate::{
        analysis::{
            context::AnalysisContext,
            execution::{
                ExtentSource, FindingKind, KernelError, ObjectExtents, ObjectKind, StorageObject,
            },
            range::IntervalRange,
        },
        ir::{
            function::SsaFunction,
            ops::CallOutput,
            value::ConstValue,
            variable::{DefSite, VariableOrigin},
        },
        pointer::PointerSize,
        testing::{MACHINE, MockTarget, MockType},
    };

    /// A program with no image and no numbers reserved.
    const PLAIN: AnalysisContext<'static> = AnalysisContext::new(MACHINE);

    /// A function with no body worth running: the frames here only carry
    /// values.
    fn empty() -> SsaFunction<MockTarget> {
        SsaFunction::new(0, 0)
    }

    fn stack(offset: i64) -> Address {
        Address::new(Root::Stack, offset, PointerSize::Bit64)
    }

    /// A root frame that saves a register 8 bytes below its entry: every
    /// address below it lies in an object reaching up to that save, as a
    /// host states a root's frame (`ExtentSource::SaveArea`).
    #[derive(Debug)]
    struct SavesAtEight;

    impl ObjectExtents for SavesAtEight {
        fn object(&self, address: Address) -> Option<StorageObject> {
            (address.root() == Root::Stack && address.offset() < -8).then(|| StorageObject {
                start: address.offset(),
                bytes: (-8 - address.offset()).cast_unsigned(),
                kind: ObjectKind::Frame,
                source: ExtentSource::SaveArea,
            })
        }
    }

    /// **A machine register spans what it was published spanning.** A
    /// failed call's result published to a register with its span, -4095 to
    /// -1, is read back by a call's output in the representation it was
    /// published in with that span; read through another representation, it
    /// is no value and spans nothing. Two paths publishing the register
    /// with spans keep their join, which holds the numbers of each; a path
    /// publishing it with none leaves the joined register none.
    #[test]
    fn a_machine_register_spans_what_it_was_published_spanning() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        let output = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U64,
        );
        let pointer = PointerSize::Bit64;
        let wide = TypeLayout::of::<MockTarget>(&MockType::U64, pointer);
        let narrow = TypeLayout::of::<MockTarget>(&MockType::U32, pointer);
        let key = CallInputKey::new(3);
        let failure = KernelError::Negated.returned::<MockTarget>(pointer);
        let span = |low| Span::numbers(IntervalRange::new(Some(low), Some(-1)));
        let published = |low: Option<i64>| {
            let mut state = State::new(Frame::enter_at(&ssa, 0, 0, stack(0), vec![], pointer));
            state.publish_machine(
                key,
                failure.clone(),
                wide,
                pointer,
                Carried {
                    dependence: Dependence::Fixed,
                    span: low.map(span),
                },
            );
            state
        };
        let read = |mut state: State<MockTarget>, layout: TypeLayout| {
            let outputs = [CallOutput { key, index: 0 }];
            assert!(
                state
                    .define_call_outputs(&[output], Some(&outputs), |_| Some(layout), pointer)
                    .is_ok()
            );
            state.frame().and_then(|frame| frame.span(output))
        };
        assert_eq!(read(published(Some(-4095)), wide), Some(span(-4095)));
        assert_eq!(read(published(Some(-4095)), narrow), None);
        let joined = |left, right| {
            published(left)
                .join(&published(right), Numbers::new(&PLAIN))
                .unwrap_or_else(|| process::abort())
        };
        assert_eq!(
            read(joined(Some(-4095), Some(-4095)), wide),
            Some(span(-4095))
        );
        for (left, right) in [(-4095, -100), (-100, -4095)] {
            let held = read(joined(Some(left), Some(right)), wide).map(|span| span.range());
            assert!(
                held.is_some_and(|range| range.min <= Some(-4095) && range.max >= Some(-1)),
                "{left} {right}: {held:?}"
            );
        }
        assert_eq!(read(joined(Some(-4095), None), wide), None);
        assert_eq!(read(joined(None, Some(-4095)), wide), None);
    }

    /// **The objects a host states of a root's frame are the root
    /// function's, and hold only where its frame lies.** A read from 40 bytes
    /// below entry up across the root's save at 8 runs past the root's local
    /// while the root runs. Once it calls a function entered 24 bytes below
    /// entry, the same bytes lie in the callee's storage, which the root's
    /// layout does not describe, as UPX's second stage reads up through every
    /// activation into the process's arguments: nothing is past an extent
    /// there, though the root's own local still is; returned, the root's
    /// objects hold again. Once the root's activation goes on in another
    /// body, its frame is laid out as that body lays it out, and none holds.
    #[test]
    fn a_root_frame_object_holds_only_where_the_root_frame_lies() {
        let ssa = empty();
        let frame = |body, activation, entry| {
            Frame::enter_at(
                &ssa,
                body,
                activation,
                stack(entry),
                vec![],
                PointerSize::Bit64,
            )
        };
        let mut state = State::new(frame(0, 0, 0));
        state
            .memory_mut()
            .set_object_extents(Arc::new(SavesAtEight));
        let past = Some(FindingKind::PastExtent(ExtentSource::SaveArea));
        assert_eq!(state.memory().access_finding(stack(-40), 48), past);

        state.call(frame(1, 1, -24));
        assert_eq!(state.memory().access_finding(stack(-40), 48), None);
        assert_eq!(state.memory().stated_object(stack(-40)), None);
        assert_eq!(state.memory().access_finding(stack(-16), 16), past);

        assert!(state.return_from(&[]).is_some());
        assert_eq!(state.memory().access_finding(stack(-40), 48), past);

        assert!(state.continue_source(&ssa, 1, stack(0), vec![]).is_some());
        assert_eq!(state.memory().access_finding(stack(-16), 16), None);
    }

    /// **A state recurs as its mark up to the runs taken since, never by
    /// merging two of them.** The mark holds `x` and `y` as one unknown; a
    /// round that names `x` afresh holds it again up to that run. A state
    /// that still holds the mark's unknown as `y` while `x` is new holds two
    /// values where the mark held one, though renaming `x` would make it
    /// read as the mark: it does not recur.
    #[test]
    fn a_state_recurs_up_to_new_runs_but_never_by_merging_two() {
        let ssa = empty();
        let (x, y) = (SsaVarId::from_index(1), SsaVarId::from_index(2));
        let mut mark = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        mark.define(x, Value::Unknown);
        let named = mark
            .frame()
            .map(|frame| frame.value(x))
            .unwrap_or(Value::Unknown);
        mark.define(y, Value::Unknown);

        let mut round = mark.clone();
        round.define(x, Value::Unknown);
        round.define(y, Value::Unknown);
        assert_ne!(round, mark);
        assert!(round.recurs_as(&mark));

        let mut aliased = mark.clone();
        if let Some(frame) = aliased.frame_mut() {
            frame.define(y, named.clone(), 0);
        }
        // Two runs taken since the mark land the new `x` on the mark's run
        // for it, which the state still holds as `y`.
        let mut merged = aliased.clone();
        merged.define(x, Value::Unknown);
        merged.fresh_run();
        assert!(merged.frame().is_some_and(|frame| frame.value(y) == named));
        assert!(
            !merged.recurs_as(&aliased),
            "the old unknown and the new one would merge"
        );
    }

    /// **A caller the mark holds itself recurs as it was, and an activation
    /// that differs renamed settles that the state does not recur.** The
    /// mark has entered a callee from a caller holding an unknown; each
    /// defines `x`. A round in which the callee names `x` afresh recurs,
    /// the caller shared with the mark; one in which it holds a constant
    /// there does not, nor one whose caller was written since.
    #[test]
    fn a_caller_the_mark_holds_recurs_as_it_was() {
        let ssa = empty();
        let x = SsaVarId::from_index(1);
        let mut mark = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        mark.define(x, Value::Unknown);
        let activation = mark.fresh_activation().unwrap_or_else(|| process::abort());
        mark.call(Frame::enter(
            &ssa,
            0,
            activation,
            -16,
            vec![],
            PointerSize::Bit64,
        ));
        mark.define(x, Value::Unknown);

        let mut round = mark.clone();
        round.define(x, Value::Unknown);
        assert!(
            round
                .frames()
                .first()
                .zip(mark.frames().first())
                .is_some_and(|(now, held)| Arc::ptr_eq(now, held))
        );
        assert!(round.recurs_as(&mark));

        let mut constant = mark.clone();
        constant.define(x, Value::Const(ConstValue::I32(3)));
        assert!(!constant.recurs_as(&mark));

        let mut caller = mark.clone();
        caller.fresh_run();
        if let Some(frame) = caller.frames.first_mut() {
            Arc::make_mut(frame).define(x, Value::Const(ConstValue::I32(4)), 0);
        }
        caller.define(x, Value::Unknown);
        assert!(!caller.recurs_as(&mark));
    }

    /// **A state covers another only where joining it in changes nothing,
    /// its memory included.** States whose activations agree cover each
    /// other while their memories agree. Where one stored a byte the other
    /// did not, the join keeps no byte there: the one without it covers the
    /// other, and the one with it does not, though their activations agree.
    /// An activation holding another number is not covered either way.
    #[test]
    fn a_state_covers_another_only_where_joining_it_changes_nothing() {
        let ssa = empty();
        let x = SsaVarId::from_index(1);
        let numbers = Numbers::new(&PLAIN);
        let mut plain = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        plain.define(x, Value::Const(ConstValue::I32(1)));
        assert!(plain.covers(&plain.clone(), numbers));

        let mut stored = plain.clone();
        stored.memory_mut().store_bytes(stack(-8), &[7]);
        assert!(plain.covers(&stored, numbers));
        assert!(
            !stored.covers(&plain, numbers),
            "the join keeps no byte where one path stored none"
        );

        let mut other = plain.clone();
        other.define(x, Value::Const(ConstValue::I32(2)));
        assert!(!plain.covers(&other, numbers));
        assert!(!other.covers(&plain, numbers));
    }

    /// **Where two paths stored different values exactly, their join keeps
    /// the hull as the store's span; where both hold one alike, none.** Two
    /// rounds store 3 and 7 in a byte a value is kept in; a byte in another
    /// page, which both still share as stored before them, holds 5 on each.
    /// The joined memory keeps the span from 3 to 7 for the first, which a
    /// load of it reads, and none for the second.
    #[test]
    fn a_join_keeps_the_hull_of_bytes_stored_apart() {
        let ssa = empty();
        let (x, y) = (SsaVarId::from_index(1), SsaVarId::from_index(2));
        let mut base = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        base.define(y, Value::Const(ConstValue::I8(5)));
        base.memory_mut().store_bytes(stack(-0x200), &[5]);
        base.store_span(y, stack(-0x200), 1);
        let round = |byte: i8| {
            let mut state = base.clone();
            state.define(x, Value::Const(ConstValue::I8(byte)));
            state
                .memory_mut()
                .store_bytes(stack(-8), &[byte.cast_unsigned()]);
            state.store_span(x, stack(-8), 1);
            state
        };
        let (left, right) = (round(3), round(7));
        let mut joined = left
            .join(&right, Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        let holder = |value| Holder {
            activation: 0,
            value,
        };
        // The two numbers the paths stored, and none between them.
        let held = joined.memory_mut().load_span(stack(-8), 1, holder(x));
        assert_eq!(held.and_then(|span| span.bounds()), Some((3, 7)));
        assert_eq!(
            held.and_then(|span| span.meet(&IntervalRange::new(Some(4), Some(6)))),
            None
        );
        assert_eq!(
            joined.memory_mut().load_span(stack(-0x200), 1, holder(y)),
            None
        );
    }

    /// **A store one path alone keeps a value in keeps its hull in their
    /// join, whichever path it is.** Both paths store into one byte, 3 and
    /// 7, but only the second keeps a value as equal to its store. Joined
    /// either way round, the memory keeps the span from 3 to 7 there, which
    /// a load of it reads.
    #[test]
    fn a_store_one_path_alone_keeps_keeps_its_hull_in_their_join() {
        let ssa = empty();
        let x = SsaVarId::from_index(1);
        let base = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        let round = |byte: i8, kept: bool| {
            let mut state = base.clone();
            state.define(x, Value::Const(ConstValue::I8(byte)));
            state
                .memory_mut()
                .store_bytes(stack(-8), &[byte.cast_unsigned()]);
            if kept {
                state.store_span(x, stack(-8), 1);
            }
            state
        };
        let (plain, keeping) = (round(3, false), round(7, true));
        for (left, right) in [(&plain, &keeping), (&keeping, &plain)] {
            let mut joined = left
                .join(right, Numbers::new(&PLAIN))
                .unwrap_or_else(|| process::abort());
            let held = joined.memory_mut().load_span(
                stack(-8),
                1,
                Holder {
                    activation: 0,
                    value: x,
                },
            );
            assert_eq!(held.and_then(|span| span.bounds()), Some((3, 7)));
            assert_eq!(
                held.and_then(|span| span.meet(&IntervalRange::new(Some(4), Some(6)))),
                None
            );
        }
    }

    /// **An activation two paths hold alike stays one in their join.** Two
    /// states built apart hold equal activations, none shared: the join keeps
    /// the first state's activation itself, made anew by no join, and covers
    /// either way.
    #[test]
    fn an_activation_both_paths_hold_alike_stays_shared_in_their_join() {
        let ssa = empty();
        let x = SsaVarId::from_index(1);
        let numbers = Numbers::new(&PLAIN);
        let built = || {
            let mut state = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
            state.define(x, Value::Const(ConstValue::I32(1)));
            state
        };
        let (left, right) = (built(), built());
        let (Some(first), Some(second)) = (left.frames().first(), right.frames().first()) else {
            process::abort()
        };
        assert!(!Arc::ptr_eq(first, second));
        assert_eq!(first, second);
        let joined = left
            .join(&right, numbers)
            .unwrap_or_else(|| process::abort());
        assert!(
            joined
                .frames()
                .first()
                .is_some_and(|frame| Arc::ptr_eq(frame, first))
        );
        assert!(left.covers(&right, numbers));
        assert!(right.covers(&left, numbers));
    }

    /// Every name a path mints is new.
    #[test]
    fn fresh_names_are_distinct() {
        let ssa = empty();
        let mut state = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        assert_ne!(state.fresh_run(), state.fresh_run());
        assert_ne!(state.fresh_heap(), state.fresh_heap());
        assert_ne!(state.fresh_activation(), Some(0));
    }

    /// A returned callee's frame is dead; its caller's is not.
    #[test]
    fn returning_releases_the_callee_frame() {
        let ssa = empty();
        let mut state = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        state.memory_mut().store_bytes(stack(-8), &[1]);
        let activation = state.fresh_activation().unwrap_or_else(|| process::abort());
        state.call(Frame::enter(
            &ssa,
            0,
            activation,
            -16,
            vec![],
            PointerSize::Bit64,
        ));
        state.memory_mut().store_bytes(stack(-24), &[2]);
        assert_eq!(state.depth(), 2);
        state.return_from(&[]);
        assert_eq!(state.depth(), 1);
        assert_eq!(state.memory().known_run(stack(-8), 1, None), vec![1]);
        assert!(state.memory().known_run(stack(-24), 1, None).is_empty());
    }

    /// Two states are the same when they know the same things, whatever they
    /// have numbered; they join only at one depth.
    #[test]
    fn sameness_ignores_counters_and_joins_need_one_depth() {
        let ssa = empty();
        let base = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        let mut counted = base.clone();
        counted.fresh_run();
        assert!(base.eq(&counted));
        let mut left = base.clone();
        let mut right = base.clone();
        left.memory_mut().store_bytes(stack(-2), &[1, 2]);
        right.memory_mut().store_bytes(stack(-2), &[1, 3]);
        let joined = left
            .join(&right, Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_eq!(joined.memory().known_run(stack(-2), 2, None), vec![1]);
        let activation = right.fresh_activation().unwrap_or_else(|| process::abort());
        right.call(Frame::enter(
            &ssa,
            0,
            activation,
            -8,
            vec![],
            PointerSize::Bit64,
        ));
        assert!(left.join(&right, Numbers::new(&PLAIN)).is_none());
    }
    /// Every identity namespace stops at its last representable value instead of reusing it.
    #[test]
    fn identity_namespaces_refuse_wrap() {
        for namespace in 0..3 {
            let ssa = empty();
            let mut state = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
            let start = u64::from(u32::MAX).saturating_sub(1);
            match namespace {
                0 => state.next_run = start,
                1 => state.next_heap = start,
                _ => state.next_activation = start,
            }

            let mut next = || match namespace {
                0 => state.fresh_run().map(u64::from),
                1 => state.fresh_heap().and_then(|address| match address.root() {
                    Root::Heap(id) => Some(u64::from(id)),
                    _ => None,
                }),
                _ => state.fresh_activation().map(u64::from),
            };
            assert_eq!(next(), Some(start));
            assert_eq!(next(), Some(u64::from(u32::MAX)));
            assert_eq!(next(), None);
            assert_eq!(next(), None);
            assert!(state.identity_exhausted());
        }
    }

    /// State copies walk empty activations too and preserve every naming counter.
    #[test]
    fn state_copies_and_agreement_cooperate_across_empty_frames() {
        let ssa = empty();
        let mut state = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        for activation in 1..1024 {
            state.call(Frame::enter(
                &ssa,
                0,
                activation,
                0,
                vec![],
                PointerSize::Bit64,
            ));
        }
        state.next_run = 19;
        state.next_heap = 23;
        state.next_activation = 1024;
        let copied = state.clone();
        assert_eq!(
            (copied.next_run, copied.next_heap, copied.next_activation),
            (19, 23, 1024)
        );
        assert!(state.eq(&copied));
    }

    /// The state copy reaches memory, and its comparison ignores counters, not bytes.
    #[test]
    fn state_copy_and_agreement_include_memory_without_counter_aliasing() {
        let ssa = empty();
        let mut state = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        let bytes: Vec<_> = (0..4096).map(|index| index as u8).collect();
        state.memory_mut().store_bytes(stack(-4096), &bytes);
        let copied = state.clone();
        assert_eq!(copied.memory().known_run(stack(-4096), 4096, None), bytes);

        let mut independent = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        independent.memory_mut().store_bytes(stack(-4096), &bytes);
        let mut changed = copied;
        changed.next_run = 100;
        changed.next_heap = 100;
        changed.next_activation = 100;
        assert!(state.eq(&changed));
        changed.memory_mut().store_bytes(stack(-1), &[0]);
        assert!(!(state.eq(&changed)));
    }

    /// A copy of a state shares every activation; running the innermost one
    /// copies it alone, and its callers stay shared. The original keeps what
    /// its innermost activation held.
    #[test]
    fn a_copy_shares_its_callers_and_copies_the_frame_it_runs() {
        let ssa = SsaFunction::<MockTarget>::new(0, 0);
        let mut state = State::new(Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64));
        for activation in 1..8 {
            state.call(Frame::enter(
                &ssa,
                0,
                activation,
                -16,
                vec![],
                PointerSize::Bit64,
            ));
        }
        let value = SsaVarId::from_index(0);
        assert!(state.define(value, Value::Const(ConstValue::I32(1))));
        let mut copy = state.clone();
        assert!(copy.define(value, Value::Const(ConstValue::I32(2))));

        let (callers, running) = state.frames().split_at(7);
        let (copied_callers, copied_running) = copy.frames().split_at(7);
        assert!(
            callers
                .iter()
                .zip(copied_callers)
                .all(|(left, right)| Arc::ptr_eq(left, right))
        );
        assert!(!Arc::ptr_eq(&running[0], &copied_running[0]));
        assert_eq!(state.value(value).integer(), Some(1));
        assert_eq!(copy.value(value).integer(), Some(2));
    }
}

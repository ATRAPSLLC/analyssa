//! Execution-local admission of known and unresolved memory writes before their effects.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Range,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub use crate::model::{InstructionPermissions, ProtectionEncoding};
use crate::{
    analysis::{
        execution::{
            Address, MemoryRefusal, Root,
            renaming::{Rename, Renaming},
        },
        image::{ImageData, Mutability},
    },
    pointer::PointerSize,
};

/// A host-local identity for one instruction source within a root trial.
///
/// Hosts use the same identity for every entry and known write affecting that
/// source. Distinct sources require distinct identities; overlapping sources
/// may each be affected by the same write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstructionSourceId(u128);

impl InstructionSourceId {
    /// Creates an identity in the host's instruction-source namespace.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value as u128)
    }

    /// Creates an active-version identity distinct from every fixed-source identity.
    ///
    /// The value is local to this host's bounded version registry. Entering it
    /// requires a fresh source-state check rather than a whole-run fixed predicate.
    #[must_use]
    pub const fn versioned(value: u64) -> Self {
        Self((1u128 << 64) | value as u128)
    }

    /// Creates an original-image identity protected by exact instruction fetches.
    ///
    /// It is distinct from both whole-run fixed predicates and the recovered
    /// version registry. Hosts must verify actual retained fetch coverage and
    /// initial instruction contents before admitting this contract.
    #[must_use]
    pub const fn fetched(value: u64) -> Self {
        Self((2u128 << 64) | value as u128)
    }
}

/// Path-local history of entered and written instruction sources.
///
/// Cloning an execution path clones this history; it is part of memory-state
/// equality and hashing. Restoration or unknown memory clobbers do not erase
/// a known write. Source identities, rather than individual store events, bound
/// storage by the host's finite set of available instruction sources. Active
/// versions count live activations separately, after a fresh byte check at each
/// entry; retiring an activation preserves its historical source events.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct InstructionSources {
    /// Bit zero records entry; bit one records any known write.
    states: BTreeMap<InstructionSourceId, u8>,
    /// Live activation counts for source versions checked at each entry.
    active: BTreeMap<InstructionSourceId, usize>,
    /// Whether a proven local fence covers all reaching instruction writes.
    synchronized: bool,
    /// What the path's protection changes left on the storage they named.
    protections: Protections,
    /// How many writes changed code an activation had entered, numbering
    /// each ([`Self::record_change`]).
    generation: u64,
    /// For each source such a write changed and each byte range it wrote,
    /// in the coordinates the source's instructions name, the number of the
    /// last write to it: one entry per range however often it is written.
    changes: BTreeMap<(InstructionSourceId, u64, u64), u64>,
    /// The most bytes one recorded range spans: a range ending past a byte
    /// starts no further before it.
    widest: u64,
}

/// What a path's protection changes left on the storage they named: the
/// permissions that may be in force over each range a change installed them
/// on, and every byte any change covered. A later change over part of a range
/// replaces that part; the rest keeps what it held. Where paths met, a range
/// holds what each path held there ([`InForce`]): their join cuts wherever
/// either path's ranges start or end, so over a range holding more than one
/// way each path that met held one way throughout, and such a range never
/// becomes one with a neighbour. A path learning which way holds there
/// learns it for the whole range ([`Self::narrow`]).
///
/// A range's end is exclusive and wider than an offset, so a range reaching
/// its root's last offset (a block whose size the run does not know, covered
/// to the end of its root) has one.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
struct Protections {
    /// What may be in force, by the start of the disjoint range it holds
    /// over, with its end in the same root's coordinates: never the
    /// storage's own alone, which a byte no range holds has.
    current: BTreeMap<Address, (i128, InForce)>,
    /// Every range a change covered, by start, with its end: disjoint and
    /// never adjacent.
    changed: BTreeMap<Address, i128>,
}

impl Rename for InForce {
    fn rename(&mut self, _: &mut Renaming) {}
}

impl Rename for Protections {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self { current, changed } = self;
        current.rename(renaming);
        changed.rename(renaming);
    }
}

impl Rename for InstructionSources {
    /// Sources are named by the code they hold, not by a path's numbers;
    /// only the protections a path installed are placed under its roots.
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            states: _,
            active: _,
            synchronized: _,
            protections,
            generation: _,
            changes: _,
            widest: _,
        } = self;
        protections.rename(renaming);
    }
}

impl Protections {
    /// The exclusive end of the `len` bytes from `start`: no further than
    /// just past its root's last offset, where the bytes end.
    fn end(start: Address, len: u64) -> i128 {
        i128::from(start.offset())
            .saturating_add(i128::from(len))
            .min(i128::from(i64::MAX).saturating_add(1))
    }

    /// The offset `end` names, as a key at or before it: an end just past the
    /// root's last offset names that offset.
    fn at_most(root: Address, end: i128) -> Address {
        let offset = i64::try_from(end).unwrap_or(i64::MAX);
        Address::new(root.root(), offset, root.pointer_size())
    }

    /// The ranges of `map` that overlap `start..end` in `start`'s root, by
    /// start, with their ends.
    fn overlapping<V: Copy>(
        map: &BTreeMap<Address, (i128, V)>,
        start: Address,
        end: i128,
    ) -> Vec<(Address, i128, V)> {
        let before = map.range(..start).next_back().filter(|(key, (until, _))| {
            key.root() == start.root() && *until > i128::from(start.offset())
        });
        let from = map
            .range(start..)
            .take_while(|(key, _)| key.root() == start.root() && i128::from(key.offset()) < end);
        before
            .into_iter()
            .chain(from)
            .map(|(key, (until, value))| (*key, *until, *value))
            .collect()
    }

    /// Installs `permissions` over `len` bytes from `start`, replacing what
    /// was in force there and keeping it on either side.
    fn set(&mut self, start: Address, len: u64, permissions: InstructionPermissions) {
        if len == 0 {
            return;
        }
        self.put(start, Self::end(start, len), InForce::from(permissions));
        self.cover(start, Self::end(start, len));
    }

    /// States that `in_force` holds over `start..end`, replacing what held
    /// there and keeping it on either side.
    fn put(&mut self, start: Address, end: i128, in_force: InForce) {
        for (key, until, held) in Self::overlapping(&self.current, start, end) {
            self.current.remove(&key);
            if key.offset() < start.offset() {
                self.current.insert(key, (i128::from(start.offset()), held));
            }
            // A range reaching past `end` holds an offset after it.
            if until > end {
                self.current
                    .insert(Self::at_most(start, end), (until, held));
            }
        }
        if in_force == InForce::OWN {
            return;
        }
        if in_force.definite().is_none() {
            self.current.insert(start, (end, in_force));
            return;
        }
        // A range holding what its neighbour just before or after it holds
        // is one with it, so equal paths hold equal ranges.
        let (mut from, mut to) = (start, end);
        if let Some((key, (until, held))) = self.current.range(..start).next_back()
            && key.root() == start.root()
            && *until == i128::from(start.offset())
            && *held == in_force
        {
            from = *key;
            self.current.remove(&from);
        }
        let next = Self::at_most(start, end);
        if let Some((until, held)) = self.current.get(&next).copied()
            && i128::from(next.offset()) == end
            && held == in_force
        {
            to = until;
            self.current.remove(&next);
        }
        self.current.insert(from, (to, in_force));
    }

    /// Keeps of what may be in force over the range holding `address` the
    /// ways `kept` holds: a path that learned which way its permissions there
    /// hold, over the whole range, as each path that met held one way over
    /// all of it.
    fn narrow(&mut self, address: Address, kept: InForce) {
        if let Some((start, end, held)) =
            Self::overlapping(&self.current, address, Self::end(address, 1)).first()
        {
            self.put(*start, *end, held.intersection(kept));
        }
    }

    /// Whether some byte holds more than one way.
    fn undecided(&self) -> bool {
        self.current
            .values()
            .any(|(_, in_force)| in_force.definite().is_none())
    }

    /// Adds `start..end` to the bytes a change covered, joining the ranges
    /// it meets or touches.
    fn cover(&mut self, start: Address, end: i128) {
        let (mut from, mut to) = (start, end);
        // The ranges are disjoint, so walking back from the last one starting
        // at or before `end`, each ends before the next: the first to end
        // before `start` leaves every earlier one apart.
        let last = Self::at_most(start, end);
        let meets: Vec<(Address, i128)> = self
            .changed
            .range(..=last)
            .rev()
            .take_while(|(key, until)| {
                key.root() == start.root() && **until >= i128::from(start.offset())
            })
            .map(|(key, until)| (*key, *until))
            .collect();
        for (key, until) in meets {
            self.changed.remove(&key);
            if key.offset() < from.offset() {
                from = key;
            }
            to = to.max(until);
        }
        self.changed.insert(from, to);
    }

    /// What may be in force at `address`.
    fn at(&self, address: Address) -> InForce {
        Self::overlapping(&self.current, address, Self::end(address, 1))
            .first()
            .map_or(InForce::OWN, |(_, _, in_force)| *in_force)
    }

    /// The `len` bytes from `address`, cut where what may be in force
    /// changes: each piece's start, length and what may be in force over it.
    fn over(&self, address: Address, len: u64) -> Vec<(Address, u64, InForce)> {
        let end = Self::end(address, len);
        let mut pieces = Vec::new();
        let mut at = i128::from(address.offset());
        let piece = |from: i128, to: i128, permissions| {
            (
                Self::at_most(address, from),
                u64::try_from(to.saturating_sub(from)).unwrap_or(0),
                permissions,
            )
        };
        for (key, until, in_force) in Self::overlapping(&self.current, address, end) {
            let from = i128::from(key.offset().max(address.offset()));
            if from > at {
                pieces.push(piece(at, from, InForce::OWN));
            }
            let to = until.min(end);
            pieces.push(piece(from, to, in_force));
            at = to;
        }
        if at < end {
            pieces.push(piece(at, end, InForce::OWN));
        }
        pieces
    }

    /// Whether a change covered any of the `len` bytes from `address`.
    fn changed(&self, address: Address, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        // Of disjoint ranges, the last one starting before `end` reaches
        // furthest: the span meets a range only if it meets that one.
        let last = Self::at_most(address, Self::end(address, len).saturating_sub(1));
        self.changed
            .range(..=last)
            .next_back()
            .is_some_and(|(key, until)| {
                key.root() == address.root() && *until > i128::from(address.offset())
            })
    }

    /// Forgets what is in force anywhere under `root`, as a change somewhere
    /// there nobody can place leaves it: every byte of the root is one a
    /// change covered, from its lowest offset to its last.
    fn forget(&mut self, root: Root, width: PointerSize) {
        self.current.retain(|key, _| key.root() != root);
        self.changed.retain(|key, _| key.root() != root);
        let lowest = if root.unsigned_offsets() { 0 } else { i64::MIN };
        let first = Address::new(root, lowest, width);
        self.changed
            .insert(first, Self::end(Address::new(root, i64::MAX, width), 1));
    }

    /// Joins `other`: over each byte, every way either path holds may be in
    /// force, and every byte either changed stays changed.
    fn merge(&mut self, other: &Self) {
        if self.current != other.current {
            // Every place what either holds starts or ends, by root: between
            // two in a row, each side holds one way of its own.
            let mut cuts: BTreeMap<Root, (PointerSize, BTreeSet<i128>)> = BTreeMap::new();
            for (start, (end, _)) in self.current.iter().chain(&other.current) {
                let (_, root) = cuts
                    .entry(start.root())
                    .or_insert_with(|| (start.pointer_size(), BTreeSet::new()));
                root.insert(i128::from(start.offset()));
                root.insert(*end);
            }
            let mut joined = Self {
                current: BTreeMap::new(),
                changed: BTreeMap::new(),
            };
            for (root, (width, offsets)) in cuts {
                for (&from, &to) in offsets.iter().zip(offsets.iter().skip(1)) {
                    let start = Self::at_most(Address::new(root, 0, width), from);
                    let held = self.at(start).union(other.at(start));
                    joined.put(start, to, held);
                }
            }
            self.current = joined.current;
        }
        for (start, end) in &other.changed {
            self.cover(*start, *end);
        }
    }
}

/// The permissions that may be in force over a byte: on each path that met,
/// the storage's own, where no protection change installed any, or those a
/// change installed. A path no join reached holds one; paths that met holding
/// different ones hold each.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InForce(u16);

impl InForce {
    /// The storage's own permissions alone: no change installed any.
    pub const OWN: Self = Self(1);

    /// The bit standing for `member`: bit zero the storage's own, and one
    /// bit above it for each set of installed permissions.
    const fn bit(member: Option<InstructionPermissions>) -> u16 {
        match member {
            None => 1,
            Some(permissions) => {
                let index = (permissions.readable as u16)
                    | ((permissions.writable as u16) << 1)
                    | ((permissions.executable as u16) << 2);
                2 << index
            }
        }
    }

    /// The permissions `member` stands for at `bit`.
    const fn member(bit: u16) -> Option<InstructionPermissions> {
        match bit {
            0 => None,
            index => {
                let index = index.saturating_sub(1);
                Some(InstructionPermissions {
                    readable: index & 1 != 0,
                    writable: index & 2 != 0,
                    executable: index & 4 != 0,
                })
            }
        }
    }

    /// Every way either may hold.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The ways both may hold.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// The one way that holds, where one does: `Some(None)` for the
    /// storage's own, `Some(Some(_))` for installed permissions.
    #[must_use]
    pub const fn definite(self) -> Option<Option<InstructionPermissions>> {
        if self.0.is_power_of_two() {
            Some(Self::member(self.0.trailing_zeros() as u16))
        } else {
            None
        }
    }

    /// Each way that may hold, `None` for the storage's own.
    pub fn members(self) -> impl Iterator<Item = Option<InstructionPermissions>> {
        (0..9_u16)
            .filter(move |bit| self.0 & (1 << bit) != 0)
            .map(Self::member)
    }

    /// What every way that may hold fares alike under `outcome`, or `None`
    /// where two fare apart: an access to bytes held so is decided without
    /// knowing which way the path took, and one they fare apart under splits
    /// the path ([`MemoryRefusal::UndecidedProtection`]).
    pub fn decide<R: PartialEq>(
        self,
        outcome: impl Fn(Option<InstructionPermissions>) -> R,
    ) -> Option<R> {
        let mut ways = self.members().map(outcome);
        let first = ways.next()?;
        ways.all(|other| other == first).then_some(first)
    }

    /// Whether every way that may hold is one `allows` admits.
    pub fn all(self, allows: impl Fn(Option<InstructionPermissions>) -> bool) -> bool {
        self.members().all(allows)
    }

    /// Each way alone, apart: what a path holding them all splits into.
    pub fn each(self) -> impl Iterator<Item = Self> {
        self.members().map(Self::from)
    }
}

/// The installed permissions alone, or the storage's own for `None`.
impl From<Option<InstructionPermissions>> for InForce {
    fn from(member: Option<InstructionPermissions>) -> Self {
        Self(Self::bit(member))
    }
}

/// The installed permissions alone.
impl From<InstructionPermissions> for InForce {
    fn from(permissions: InstructionPermissions) -> Self {
        Self::from(Some(permissions))
    }
}

impl fmt::Debug for InForce {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_set().entries(self.members()).finish()
    }
}

impl InstructionSources {
    /// Returns whether this trial has recorded any instruction-source events.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Retains every source event without cloning the existing destination map.
    pub fn merge(&mut self, other: &Self) {
        self.synchronized &= other.synchronized;
        self.protections.merge(&other.protections);
        for (source, state) in &other.states {
            *self.states.entry(*source).or_default() |= state;
        }
        for (source, count) in &other.active {
            let active = self.active.entry(*source).or_default();
            *active = (*active).max(*count);
        }
        self.generation = self.generation.max(other.generation);
        for (change, generation) in &other.changes {
            let changed = self.changes.entry(*change).or_default();
            *changed = (*changed).max(*generation);
        }
    }

    /// Retains every source event while combining normal-exit observations.
    pub fn union(&self, other: &Self) -> Self {
        let mut joined = self.clone();
        joined.merge(other);
        joined
    }

    /// Records a local instruction fence that makes preceding stores visible.
    pub fn synchronize_fetch(&mut self) {
        self.synchronized = true;
    }

    /// Withdraws the fence guarantee before a write requiring synchronization.
    ///
    /// An instruction-write guard calls this before the write takes effect.
    /// Writes proven unrelated to synchronized instruction storage need not
    /// withdraw the guarantee.
    pub fn dirty_fetch(&mut self) {
        self.synchronized = false;
    }

    /// Returns whether the reaching instruction writes are synchronized.
    pub const fn fetch_synchronized(&self) -> bool {
        self.synchronized
    }

    /// Installs `permissions` over the `len` bytes from `start` a guard
    /// admitted a change of: they replace what was in force there.
    pub fn set_permissions(
        &mut self,
        start: Address,
        len: u64,
        permissions: InstructionPermissions,
    ) {
        self.protections.set(start, len, permissions);
    }

    /// Forgets the permissions any change left in force under `root`, whose
    /// addresses are `width` wide, as a change there nobody can place does:
    /// the storage's own permissions hold again, and every byte of the root
    /// is one a change covered ([`Self::protection_changed`]).
    pub fn forget_permissions(&mut self, root: Root, width: PointerSize) {
        self.protections.forget(root, width);
    }

    /// What may be in force at `address`: the storage's own permissions,
    /// or those a change installed, on each path that met.
    #[must_use]
    pub fn permissions(&self, address: Address) -> InForce {
        self.protections.at(address)
    }

    /// The `len` bytes from `address`, cut where what may be in force
    /// changes: each piece's start, length and what may be in force over it.
    #[must_use]
    pub fn permissions_over(&self, address: Address, len: u64) -> Vec<(Address, u64, InForce)> {
        self.protections.over(address, len)
    }

    /// What holds in force at `address`, the first of the `len` bytes a
    /// protection change names, where one way does: the storage's own
    /// (`None`) or the permissions installed there. Where paths that met hold
    /// more than one, the refusal the path splits on
    /// ([`MemoryRefusal::UndecidedProtection`]).
    ///
    /// # Errors
    /// Returns the undecided bytes where more than one way holds.
    pub fn held_permissions(
        &self,
        address: Address,
        len: u64,
    ) -> Result<Option<InstructionPermissions>, MemoryRefusal> {
        self.permissions(address)
            .definite()
            .ok_or(MemoryRefusal::UndecidedProtection { address, len })
    }

    /// Keeps of what may be in force at `address` the ways `kept` holds, one
    /// of those that may hold there, over the whole range paths that met left
    /// holding them: each of those paths held one way throughout it. The
    /// path one of the ways that met there splits into
    /// ([`MemoryRefusal::UndecidedProtection`]).
    pub fn narrow_permissions(&mut self, address: Address, kept: InForce) {
        self.protections.narrow(address, kept);
    }

    /// Whether some byte may hold more than one set of permissions, where
    /// paths that met held different ones.
    #[must_use]
    pub fn undecided_permissions(&self) -> bool {
        self.protections.undecided()
    }

    /// Whether `other` holds this history but for what its protection
    /// changes left in force: paths that may join ([`Self::union`]).
    #[must_use]
    pub fn joins(&self, other: &Self) -> bool {
        let Self {
            states,
            active,
            synchronized,
            protections: _,
            generation,
            changes,
            widest,
        } = self;
        *synchronized == other.synchronized
            && *generation == other.generation
            && *widest == other.widest
            && *states == other.states
            && *active == other.active
            && *changes == other.changes
    }

    /// Whether a change ever covered any of the `len` bytes from `address`
    /// on this path: what was read-only there may have been written.
    #[must_use]
    pub fn protection_changed(&self, address: Address, len: u64) -> bool {
        self.protections.changed(address, len)
    }

    /// Enters an activation whose exact source version was checked in reaching state.
    ///
    /// Earlier writes do not disqualify freshly checked bytes. A host's write
    /// guard protects this version while [`Self::is_active`] is true; every normal
    /// return or tail retirement balances one [`Self::retire_active`] call.
    pub fn enter_active(&mut self, source: InstructionSourceId) -> bool {
        let current = self.active.get(&source).copied().unwrap_or(0);
        let Some(next) = current.checked_add(1) else {
            return false;
        };
        self.active.insert(source, next);
        *self.states.entry(source).or_default() |= 1;
        true
    }

    /// Retires one checked activation, preserving enclosing uses of the same version.
    ///
    /// Returns `false` for an unmatched retirement. Fixed-source predicates and
    /// historical entry/write evidence remain unchanged.
    pub fn retire_active(&mut self, source: InstructionSourceId) -> bool {
        let Some(count) = self.active.get_mut(&source) else {
            return false;
        };
        if *count > 1 {
            *count = count.saturating_sub(1);
        } else {
            self.active.remove(&source);
        }
        true
    }

    /// Returns whether a live activation currently depends on this source version.
    #[must_use]
    pub fn is_active(&self, source: InstructionSourceId) -> bool {
        self.active.contains_key(&source)
    }

    /// Admits a fixed source only when no preceding known write touched it.
    ///
    /// Successful entry remains recorded after the activation returns, because
    /// a whole-run fixed-source predicate also constrains later writes.
    pub fn enter(&mut self, source: InstructionSourceId) -> bool {
        let state = self.states.entry(source).or_default();
        if *state & 2 != 0 {
            return false;
        }
        *state |= 1;
        true
    }

    /// Returns whether this path has entered the source.
    #[must_use]
    pub fn has_entered(&self, source: InstructionSourceId) -> bool {
        self.states.get(&source).is_some_and(|state| state & 1 != 0)
    }

    /// Returns whether this trial recorded a known write affecting the source.
    ///
    /// Restoring bytes, returning from an activation and clobbering data do not
    /// erase the event. A final union may contain both an entry and a write
    /// from different paths; the publication owner checks their conjunction.
    #[must_use]
    pub fn has_written(&self, source: InstructionSourceId) -> bool {
        self.states.get(&source).is_some_and(|state| state & 2 != 0)
    }

    /// Records a write admitted by a version-aware instruction-fetch guard.
    ///
    /// The host must protect every future fetch or reject overlap with an active
    /// version before using this method. The event survives retirement and joins;
    /// fresh admission still checks reaching bytes. Fixed-source identities cannot
    /// use this contract to weaken their whole-run predicates.
    ///
    /// # Errors
    /// Returns [`MemoryRefusal::InstructionSource`] for a fixed-source identity.
    pub fn record_version_write(
        &mut self,
        source: InstructionSourceId,
    ) -> Result<(), MemoryRefusal> {
        if !matches!(source.0 >> 64, 1 | 2) {
            return Err(MemoryRefusal::InstructionSource);
        }
        *self.states.entry(source).or_default() |= 2;
        Ok(())
    }

    /// Records a write that changed `bytes` of `source`, code an activation
    /// has entered and may still run, in the coordinates the source's
    /// instructions name: those bytes are now something its lift is not. An
    /// activation that may still run them goes on in a lift of what they
    /// hold now ([`Self::changed_within`]); entering the source again is
    /// refused ([`Self::enter`]), so no later activation runs the old lift.
    pub fn record_change(&mut self, source: InstructionSourceId, bytes: Range<u64>) {
        *self.states.entry(source).or_default() |= 2;
        self.generation = self.generation.saturating_add(1);
        self.widest = self.widest.max(bytes.end.saturating_sub(bytes.start));
        self.changes
            .insert((source, bytes.start, bytes.end), self.generation);
    }

    /// The number of the last write that changed entered code, `0` before
    /// any.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Scalar summary of the fields [`Self::joins`] requires to match exactly,
    /// computed in O(1) without allocating, to partition arrivals by source
    /// history before checking full map equality.
    #[must_use]
    pub fn join_summary(&self) -> (bool, u64, u64, usize, usize, usize) {
        (
            self.synchronized,
            self.generation,
            self.widest,
            self.states.len(),
            self.active.len(),
            self.changes.len(),
        )
    }

    /// Whether a write numbered after `since` changed any of `bytes` of
    /// `source`, in the coordinates the source's instructions name. Only the
    /// ranges that can reach `bytes` are visited: those starting at most the
    /// widest range's length before them.
    #[must_use]
    pub fn changed_within(
        &self,
        source: InstructionSourceId,
        since: u64,
        bytes: Range<u64>,
    ) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let first = bytes.start.saturating_sub(self.widest);
        self.changes
            .range((source, first, 0)..(source, bytes.end, 0))
            .any(|((_, start, end), generation)| {
                *generation > since && *start < bytes.end && bytes.start < *end
            })
    }

    /// Records a known write and reports whether it contradicts an entered fixed source.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryRefusal::InstructionSource`] when the source was already
    /// entered. A write to an unentered source remains recorded for later entry.
    pub fn record_write(&mut self, source: InstructionSourceId) -> Result<(), MemoryRefusal> {
        let state = self.states.entry(source).or_default();
        *state |= 2;
        if *state & 1 != 0 {
            Err(MemoryRefusal::InstructionSource)
        } else {
            Ok(())
        }
    }
}

/// The path a write is checked on: what it may write, the permissions its
/// protection changes installed over a byte, else the image's own; and its
/// instruction-source history, where a guard records what a write may have
/// changed. A guard asks it whether a write whose place nobody knows may
/// reach the storage the guard watches.
pub struct WritePath<'a> {
    /// The path's instruction-source history, holding the permissions its
    /// protection changes installed.
    sources: &'a mut InstructionSources,
    /// The image whose own permissions hold where no change installed any.
    image: Option<&'a dyn ImageData>,
    /// The width of the path's addresses.
    width: PointerSize,
}

impl fmt::Debug for WritePath<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WritePath")
            .field("sources", &self.sources)
            .field("width", &self.width)
            .finish_non_exhaustive()
    }
}

impl<'a> WritePath<'a> {
    /// The path with history `sources` over `image`, whose addresses are
    /// `width` wide.
    #[must_use]
    pub const fn new(
        sources: &'a mut InstructionSources,
        image: Option<&'a dyn ImageData>,
        width: PointerSize,
    ) -> Self {
        Self {
            sources,
            image,
            width,
        }
    }

    /// The width of the path's addresses.
    #[must_use]
    pub const fn width(&self) -> PointerSize {
        self.width
    }

    /// The path's instruction-source history.
    #[must_use]
    pub const fn sources(&self) -> &InstructionSources {
        self.sources
    }

    /// The path's instruction-source history, to record in.
    pub const fn sources_mut(&mut self) -> &mut InstructionSources {
        self.sources
    }

    /// Whether the path may write none of the `len` bytes from `address`,
    /// so a write anywhere among them faults, whichever way may be in force
    /// over each: where a protection change installed permissions over a
    /// byte, those say; elsewhere an image byte's own, a byte no region holds
    /// being none it denies. A span that wraps the address space is not;
    /// neither is any byte nothing was installed over outside the image the
    /// path knows, whose own permissions the write guard judges.
    #[must_use]
    pub fn writes_none(&self, address: Address, len: usize) -> bool {
        let Ok(span) = u64::try_from(len) else {
            return false;
        };
        if len == 0 || address.linear_prefix_len(len) != len {
            return false;
        }
        let image = self.image.zip(address.image_address());
        self.sources
            .permissions_over(address, span)
            .into_iter()
            .all(|(piece, bytes, in_force)| {
                in_force.all(|held| match (held, image) {
                    (Some(permissions), _) => !permissions.writable,
                    (None, None) => false,
                    (None, Some((image, at))) => {
                        let mut from = at.wrapping_add(
                            piece
                                .offset()
                                .wrapping_sub(address.offset())
                                .cast_unsigned(),
                        );
                        let end = from.saturating_add(bytes);
                        while from < end {
                            match image.region(from) {
                                Some(region)
                                    if region.mutability == Mutability::ReadOnly
                                        && region.end > from =>
                                {
                                    from = region.end;
                                }
                                _ => return false,
                            }
                        }
                        true
                    }
                })
            })
    }
}

/// Where a write whose footprint nobody can place may land, as far as the
/// execution knows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WriteReach {
    /// From this address, its extent or direction unknown.
    From(Address),
    /// Somewhere among the bytes under `start`'s root from `start` up to the
    /// offset `end`, or to the end of the root where no end is known: a
    /// pointer whose offsets the paths that met keep
    /// ([`Span`](crate::analysis::execution::Span)), the write's
    /// length past the highest.
    Between {
        /// The lowest byte the write may reach.
        start: Address,
        /// The offset past the highest byte it may reach, where one is known.
        end: Option<i64>,
    },
    /// Somewhere under this root, at an offset nobody knows: an address
    /// under it ([`Value::Within`](crate::analysis::execution::Value::Within)),
    /// or a number computed from numbers alone, under the root the program's
    /// numbers name.
    Within(Root),
    /// Anywhere the path may write.
    Anywhere,
}

impl WriteReach {
    /// The root the write stays under, where the execution knows one.
    #[must_use]
    pub const fn root(self) -> Option<Root> {
        match self {
            Self::From(address) | Self::Between { start: address, .. } => Some(address.root()),
            Self::Within(root) => Some(root),
            Self::Anywhere => None,
        }
    }

    /// The address the write starts from, where the execution knows one.
    #[must_use]
    pub const fn address(self) -> Option<Address> {
        match self {
            Self::From(address) => Some(address),
            Self::Between { .. } | Self::Within(_) | Self::Anywhere => None,
        }
    }

    /// The bytes the write may reach, from the lowest up to the offset past
    /// the highest where that is known, when the execution keeps them
    /// ([`Self::Between`]).
    #[must_use]
    pub const fn between(self) -> Option<(Address, Option<i64>)> {
        match self {
            Self::Between { start, end } => Some((start, end)),
            Self::From(_) | Self::Within(_) | Self::Anywhere => None,
        }
    }
}

/// A host's execution-local constraint on memory-write footprints.
///
/// The executor checks the full destination before storing any byte, changing
/// aliases or exposing a stack address. Scalar stores, block operations,
/// atomics, ABI staging and call-model writes use the same guard. Empty writes
/// do not call it. Unresolved physical footprints use
/// [`Self::check_unresolved_write`] without inventing destinations.
///
/// A guard maps destinations to its finite instruction-source identities and
/// records changes in the supplied path-local history. It must not keep
/// mutable write history shared between paths or independent root trials.
/// Refused preflights can remain recorded: an execution with a memory refusal
/// publishes no observations. This interface supplies no image bytes; a check
/// of a write nobody can place asks its [`WritePath`] what the path may write,
/// and records there what the write may have changed.
pub trait MemoryWriteGuard: fmt::Debug + Send + Sync {
    /// Checks a possible write whose complete physical footprint is unavailable.
    ///
    /// `reach` and `len` preserve independently known inputs: where the
    /// write starts, or the root it stays under, and how many bytes it
    /// writes. They do not describe a checked linear range when direction,
    /// layout or placement is unresolved. A known empty write does not invoke this method. The default
    /// permits ordinary conservative value execution. A source-effect audit
    /// can refuse rather than treating unknown writes as evaluated effects,
    /// or admit one where its `path` shows the path may write none of the
    /// storage it watches, recording there what the write may change. Checked destinations with unknown payloads use
    /// [`Self::check_write`].
    ///
    /// # Errors
    ///
    /// Returns the semantic reason the configured policy cannot admit the
    /// missing footprint, such as [`MemoryRefusal::UnresolvedWrite`].
    fn check_unresolved_write(
        &self,
        _path: &mut WritePath<'_>,
        _reach: WriteReach,
        _len: Option<usize>,
    ) -> Result<(), MemoryRefusal> {
        Ok(())
    }

    /// Checks the writes of a routine the host states writes no code, to
    /// data whose place is unresolved: what the program let escape, which
    /// the routine may write without the program naming where.
    ///
    /// The routine's own statement rules out code, so a guard that refuses
    /// unresolved writes only because they may reach code admits these. The
    /// default asks [`Self::check_unresolved_write`], so a guard refuses them
    /// unless it says why data cannot matter to it.
    ///
    /// # Errors
    ///
    /// Returns the semantic reason the configured policy cannot admit them.
    fn check_unresolved_data_write(&self, path: &mut WritePath<'_>) -> Result<(), MemoryRefusal> {
        self.check_unresolved_write(path, WriteReach::Anywhere, None)
    }

    /// Checks alias authority for an exact numeric write span.
    ///
    /// The default treats a numeric address as an unresolved alias. A host may
    /// admit the span under an established physical mapping. Incomplete write
    /// footprints still use [`Self::check_unresolved_write`].
    ///
    /// # Errors
    /// Returns a refusal when the mapping does not establish the required write.
    fn check_numeric_write(
        &self,
        path: &mut WritePath<'_>,
        address: Address,
        len: usize,
    ) -> Result<(), MemoryRefusal> {
        self.check_unresolved_write(path, WriteReach::From(address), Some(len))
    }

    /// Applies an established protection change to exactly one declared
    /// mapping, returning the permissions the mapping held before it, where
    /// those are established.
    ///
    /// The host validates the extent, supported permissions and writable-storage
    /// contract before changing path-local state. The transition preserves bytes.
    /// For stack storage the executor supplies the unique live activation, if
    /// it can prove backing for the entire span.
    ///
    /// # Errors
    /// Returns an instruction-source refusal when no exact transition is known.
    fn change_instruction_permissions(
        &self,
        _sources: &mut InstructionSources,
        _address: Address,
        _len: usize,
        _stack_owner: Option<u32>,
        _permissions: InstructionPermissions,
    ) -> Result<Option<InstructionPermissions>, MemoryRefusal> {
        Err(MemoryRefusal::InstructionSource)
    }

    /// Checks a known whole destination before any write or pointer escape.
    ///
    /// The address retains its target pointer width. A guard must account for
    /// wrapping spans, including writes covering a complete narrow address
    /// space. Returning success permits the executor's ordinary memory checks
    /// and operation semantics; it does not supply unknown values.
    ///
    /// # Errors
    ///
    /// Returns the semantic reason this execution cannot admit the write.
    fn check_write(
        &self,
        sources: &mut InstructionSources,
        address: Address,
        len: usize,
    ) -> Result<(), MemoryRefusal>;

    /// Checks fresh pages over the known whole `len` bytes at `address`, as a
    /// mapping the kernel places there makes them (`mmap` with `MAP_FIXED`,
    /// `munmap`): what they held goes, code among it, so the host learns of
    /// it as of a write, but whatever protection they had admits it.
    ///
    /// Judged as a write by default ([`Self::check_write`]), which refuses
    /// what a write would; a host that judges a write by the protection of
    /// the pages it lands in judges a mapping apart.
    ///
    /// # Errors
    ///
    /// Returns the semantic reason this execution cannot follow the change.
    fn check_mapping(
        &self,
        sources: &mut InstructionSources,
        address: Address,
        len: usize,
    ) -> Result<(), MemoryRefusal> {
        self.check_write(sources, address, len)
    }
}

/// Checks unresolved physical aliases before the guard sees a placed write.
///
/// Numeric addresses without a symbol mapping and opaque or stack-derived
/// identities can name image storage. Concrete stack frames and fresh heap
/// allocations retain the memory model's disjoint storage domains.
pub fn check_write(
    guard: &dyn MemoryWriteGuard,
    sources: &mut InstructionSources,
    image: Option<&dyn ImageData>,
    address: Address,
    len: usize,
) -> Result<(), MemoryRefusal> {
    if len == 0 {
        return Ok(());
    }
    let mut path = WritePath::new(sources, image, address.pointer_size());
    match address.root() {
        Root::Number => guard.check_numeric_write(&mut path, address, len)?,
        Root::Opaque { .. } | Root::StackDerived { .. } => {
            guard.check_unresolved_write(&mut path, WriteReach::From(address), Some(len))?;
        }
        _ => {}
    }
    guard.check_write(path.sources_mut(), address, len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PointerSize, analysis::execution::Root};

    /// **A protection change holds over exactly the bytes it names.** A
    /// change over a page's middle splits what was in force around it; each
    /// piece of a span reads what holds there, and the storage's own
    /// permissions where nothing was installed. Every byte any change covered
    /// stays changed, even once a later change restores what it was. At a
    /// join, what both paths hold over a range stays in force alone, and a
    /// range they hold apart holds each way either holds, every changed byte
    /// staying changed; narrowing a range to one way decides it again, and
    /// ranges in a row holding the same are one.
    #[test]
    fn a_protection_change_holds_over_exactly_the_bytes_it_names() {
        let at = |offset| Address::new(Root::Symbol, offset, PointerSize::Bit64);
        let rw = InstructionPermissions::readable(true, false);
        let rx = InstructionPermissions::readable(false, true);
        let mut history = InstructionSources::default();
        assert!(!history.protection_changed(at(0x2000), 0x1000));
        history.set_permissions(at(0x2000), 0x1000, rw);
        history.set_permissions(at(0x2400), 0x100, rx);
        assert_eq!(history.permissions(at(0x23ff)), InForce::from(Some(rw)));
        assert_eq!(history.permissions(at(0x2400)), InForce::from(Some(rx)));
        assert_eq!(history.permissions(at(0x2500)), InForce::from(Some(rw)));
        assert_eq!(history.permissions(at(0x3000)), InForce::OWN);
        assert_eq!(
            history.permissions_over(at(0x1ff0), 0x420),
            vec![
                (at(0x1ff0), 0x10, InForce::OWN),
                (at(0x2000), 0x400, InForce::from(rw)),
                (at(0x2400), 0x10, InForce::from(rx)),
            ]
        );
        assert!(history.protection_changed(at(0x2fff), 1));
        assert!(!history.protection_changed(at(0x3000), 0x10));
        assert!(!history.protection_changed(at(0x1000), 0x1000));

        let mut other = InstructionSources::default();
        other.set_permissions(at(0x2000), 0x1000, rw);
        other.set_permissions(at(0x5000), 0x10, rx);
        let mut joined = history.union(&other);
        let either = InForce::from(rw).union(InForce::from(rx));
        assert_eq!(joined.permissions(at(0x2000)), InForce::from(rw));
        assert_eq!(joined.permissions(at(0x2400)), either);
        assert_eq!(joined.permissions(at(0x2500)), InForce::from(rw));
        assert_eq!(
            joined.permissions(at(0x5000)),
            InForce::OWN.union(InForce::from(rx))
        );
        assert_eq!(joined.permissions(at(0x3000)), InForce::OWN);
        assert_eq!(
            joined.permissions_over(at(0x23f0), 0x20),
            vec![
                (at(0x23f0), 0x10, InForce::from(rw)),
                (at(0x2400), 0x10, either)
            ]
        );
        assert!(joined.protection_changed(at(0x2400), 1));
        assert!(joined.protection_changed(at(0x5008), 1));
        assert!(joined.undecided_permissions());
        assert_eq!(history.union(&other), other.union(&history));

        // Narrowed to the ways one side held, the join holds what it does.
        joined.narrow_permissions(at(0x2480), InForce::from(rx));
        joined.narrow_permissions(at(0x5008), InForce::OWN);
        assert!(!joined.undecided_permissions());
        assert_eq!(
            joined.permissions_over(at(0x1000), 0x5000),
            history.permissions_over(at(0x1000), 0x5000)
        );
        let mut decided = other.union(&history);
        decided.narrow_permissions(at(0x2400), InForce::from(rw));
        assert_eq!(
            decided.permissions_over(at(0x2000), 0x1000),
            vec![(at(0x2000), 0x1000, InForce::from(rw))]
        );
        let same = other.union(&other.clone());
        assert_eq!(same.permissions(at(0x2000)), InForce::from(Some(rw)));

        // A way taken over a range paths that met hold apart holds over all
        // of it, as each of them held one way throughout; where the paths cut
        // their ranges apart, each range is taken apart. Here one path held
        // rx then rw over two bytes, the other rw then rx.
        let mut changed = InstructionSources::default();
        changed.set_permissions(at(0x8000), 0x10, rx);
        let mut whole = changed.union(&InstructionSources::default());
        whole.narrow_permissions(at(0x8008), InForce::from(rx));
        assert_eq!(
            whole.permissions_over(at(0x8000), 0x10),
            vec![(at(0x8000), 0x10, InForce::from(rx))]
        );
        let mut crossed = InstructionSources::default();
        crossed.set_permissions(at(0x8000), 1, rx);
        crossed.set_permissions(at(0x8001), 1, rw);
        let mut other = InstructionSources::default();
        other.set_permissions(at(0x8000), 1, rw);
        other.set_permissions(at(0x8001), 1, rx);
        let mut crossed = crossed.union(&other);
        assert_eq!(
            crossed.permissions_over(at(0x8000), 2),
            vec![(at(0x8000), 1, either), (at(0x8001), 1, either)]
        );
        crossed.narrow_permissions(at(0x8000), InForce::from(rx));
        assert_eq!(crossed.permissions(at(0x8001)), either);
    }

    /// **A protection change reaching its root's last offset holds there.**
    /// A block whose size the run does not know is protected from its start
    /// to the end of its root: the change holds at its far bytes and the last
    /// one, a span from inside it to the end reads it in force throughout,
    /// and a later change over the block's start keeps it past that.
    #[test]
    fn a_protection_change_to_the_end_of_its_root_holds() {
        let at = |offset| Address::new(Root::Heap(1), offset, PointerSize::Bit64);
        let none = InstructionPermissions::NO_ACCESS;
        let rw = InstructionPermissions::readable(true, false);
        let whole = at(0).linear_prefix_len(usize::MAX);
        let mut history = InstructionSources::default();
        history.set_permissions(at(0), u64::try_from(whole).unwrap_or(u64::MAX), none);
        assert_eq!(history.permissions(at(0x10000)), InForce::from(Some(none)));
        assert_eq!(history.permissions(at(i64::MAX)), InForce::from(Some(none)));
        assert_eq!(
            history.permissions_over(at(i64::MAX - 1), 2),
            vec![(at(i64::MAX - 1), 2, InForce::from(none))]
        );
        assert!(history.protection_changed(at(i64::MAX), 1));

        history.set_permissions(at(0), 0x1000, rw);
        assert_eq!(history.permissions(at(0xfff)), InForce::from(Some(rw)));
        assert_eq!(history.permissions(at(0x1000)), InForce::from(Some(none)));
        assert_eq!(history.permissions(at(i64::MAX)), InForce::from(Some(none)));
    }

    #[test]
    fn changes_are_found_by_the_bytes_they_reach_and_their_number() {
        let source = InstructionSourceId::new(0x1000);
        let other = InstructionSourceId::new(0x2000);
        let mut history = InstructionSources::default();
        assert!(!history.changed_within(source, 0, 0..u64::MAX));
        // A wide write long before the bytes asked about still reaches them.
        history.record_change(source, 0x10..0x30);
        history.record_change(source, 0x40..0x41);
        history.record_change(other, 0x20..0x28);
        assert_eq!(history.generation(), 3);
        assert!(history.changed_within(source, 0, 0x2f..0x31));
        assert!(history.changed_within(source, 0, 0x40..0x41));
        assert!(!history.changed_within(source, 0, 0x30..0x40));
        assert!(!history.changed_within(source, 0, 0x41..0x50));
        assert!(!history.changed_within(source, 0, 0x20..0x20));
        // Only writes numbered after `since` count, and only the source's own.
        assert!(!history.changed_within(source, 2, 0x10..0x30));
        assert!(history.changed_within(source, 1, 0x40..0x41));
        assert!(history.changed_within(other, 2, 0x27..0x28));
        // A range written again carries the later number.
        history.record_change(source, 0x10..0x30);
        assert!(history.changed_within(source, 3, 0x2f..0x30));
    }

    #[test]
    fn active_versions_balance_nested_entries_without_weakening_fixed_sources() {
        let fixed = InstructionSourceId::new(0);
        let version = InstructionSourceId::versioned(0);
        assert_ne!(fixed, version);
        let mut history = InstructionSources::default();
        assert!(history.enter(fixed));
        assert!(history.enter_active(version));
        assert!(history.enter_active(version));
        let other_path = history.clone();
        assert!(history.retire_active(version));
        assert!(history.is_active(version));
        assert!(history.retire_active(version));
        assert!(!history.is_active(version));
        assert!(other_path.is_active(version));
        assert!(!history.retire_active(version));
        assert!(history.has_entered(version));
        assert_eq!(
            history.record_write(fixed),
            Err(MemoryRefusal::InstructionSource)
        );
    }

    #[test]
    fn instruction_fence_is_required_on_every_path_after_writes() {
        let mut left = InstructionSources::default();
        assert!(!left.fetch_synchronized());
        left.synchronize_fetch();
        let mut right = left.clone();
        assert!(left.union(&right).fetch_synchronized());
        right.dirty_fetch();
        assert!(!left.union(&right).fetch_synchronized());
        assert!(left.fetch_synchronized());
        right.synchronize_fetch();
        assert!(right.union(&left).fetch_synchronized());
    }

    #[test]
    fn refreshed_versions_and_joins_keep_path_local_active_counts() {
        let source = InstructionSourceId::versioned(1);
        let mut history = InstructionSources::default();
        history.record_write(source).expect("unentered write");
        assert!(
            history.enter_active(source),
            "freshly verified bytes follow earlier writes"
        );
        let mut other = history.clone();
        assert!(other.enter_active(source));
        history.merge(&other);
        assert!(history.retire_active(source));
        assert!(history.is_active(source));
        assert!(history.retire_active(source));
        assert!(!history.is_active(source));
        assert!(history.has_written(source));
        assert!(history.enter_active(source));
    }
    #[test]
    fn checked_version_writes_retain_events_without_weakening_fixed_predicates() {
        let fixed = InstructionSourceId::new(7);
        let version = InstructionSourceId::versioned(7);
        let mut history = InstructionSources::default();
        assert!(history.enter(fixed));
        assert_eq!(
            history.record_version_write(fixed),
            Err(MemoryRefusal::InstructionSource)
        );
        assert!(!history.has_written(fixed));
        assert!(history.enter_active(version));
        assert_eq!(history.record_version_write(version), Ok(()));
        assert!(history.has_entered(version));
        assert!(history.has_written(version));
        assert!(history.retire_active(version));
        assert!(history.has_written(version));
        assert_eq!(
            history.record_write(fixed),
            Err(MemoryRefusal::InstructionSource)
        );
    }
    #[test]
    fn fetched_image_sources_have_distinct_balanced_write_histories() {
        let source = InstructionSourceId::fetched(7);
        assert_ne!(source, InstructionSourceId::new(7));
        assert_ne!(source, InstructionSourceId::versioned(7));
        let mut history = InstructionSources::default();
        assert!(history.enter_active(source));
        assert_eq!(history.record_version_write(source), Ok(()));
        assert!(history.has_written(source));
        assert!(history.retire_active(source));
        assert!(!history.is_active(source));
        assert!(history.has_entered(source));
        assert!(history.has_written(source));
    }
}

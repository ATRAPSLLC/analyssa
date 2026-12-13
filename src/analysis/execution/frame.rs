//! One activation of one function: its values and where it stands.
//!
//! A value read before anything in the activation defined it is one of the
//! function's inputs - a parameter, a register live on entry - and reads as an
//! [`Root::Opaque`] address named by the value itself. The activation's entry
//! stack pointer and the parameters a caller bound are defined when the frame
//! is made, so they read as what they are.
//!
//! A definition whose result the execution cannot compute is still *one*
//! value on any real run, so it is named rather than forgotten: an opaque root
//! numbered by the run that defined it. A pointer an unmodelled call returns
//! can then be stored through and read back. What is left unnamed -
//! [`Value::Unknown`] - is what two paths disagree on after a join.

use std::{borrow::Cow, ops::Range, slice, sync::Arc};

use crate::{
    analysis::execution::{
        RealignedExtent, ReturnBinding, RootCongruence,
        access::Numbers,
        dependence::Dependence,
        facts::{ExtentSource, ObjectKind, StorageObject},
        marks::Marks,
        provenance::Origin,
        reads::Unread,
        refine::{Facts, Refined},
        renaming::{Rename, Renaming},
        span::Span,
        value::{Address, Root, Value},
    },
    ir::{
        CallInputKey, SsaOp,
        function::SsaFunction,
        phi::{PhiNode, PhiOperand},
        variable::SsaVarId,
        varstore::SharedVarMap,
    },
    pointer::PointerSize,
    target::{Target, TypeLayout},
};

/// How far the process launch decides what an activation runs: from a
/// branch a value depending on the launch decided, to the block that
/// branch's every way out of the body passes through, or to the
/// activation's return where none does, or where its caller entered it so
/// decided. Whatever the activation defines or stores meanwhile varies with
/// the launch: another launch may not have run it, and may have run what
/// this one did not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Governed {
    /// The block the region ends at, its decision's immediate
    /// post-dominator; `None` where it ends as the activation returns.
    pub end: Option<usize>,
    /// The block whose branch opened the region; `None` where the region is
    /// the whole body: a caller entered the activation so decided, or paths
    /// decided at different blocks met.
    pub decision: Option<usize>,
    /// Whether the region is the caller's: the activation runs within its
    /// caller's region, whose end accounts for what another launch's way
    /// does instead of the call, so the activation's own return accounts for
    /// nothing.
    pub inherited: bool,
}

impl Governed {
    /// The region two paths that met are governed by: one where both are
    /// alike, the whole body until its return otherwise.
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        let inherited = self.inherited && other.inherited;
        if self == other {
            self
        } else if self.end == other.end {
            Self {
                end: self.end,
                decision: None,
                inherited,
            }
        } else {
            Self {
                end: None,
                decision: None,
                inherited,
            }
        }
    }
}

/// Where an activation stands: the block it is in and the next instruction
/// it runs. The edge control came in by is not part of it: the block's phis
/// have read it, and nothing after them does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Position {
    /// The block.
    pub block: usize,
    /// The index of the next instruction to run in `block`.
    pub next: usize,
}

/// Where an activation whose code a write changed goes on in a lift of what
/// the code holds now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Resumption {
    /// After the source instruction of the instruction at this `(block,
    /// index)`, whose write changed the code ahead of it in its block, or
    /// the call during which a callee did.
    After(usize, usize),
    /// Where a run of the host block `host` begins, control having entered
    /// `block` from `from` on its way there, by an edge of `from`'s
    /// terminator or not. The activation first runs the pure instructions
    /// `block` begins with: they may define the values the registers there
    /// are stated by.
    Entry {
        /// The block control left.
        from: usize,
        /// Whether it left by an edge of its terminator.
        edge: bool,
        /// The block control entered.
        block: usize,
        /// The host block the run goes on from.
        host: u64,
    },
}

/// How control enters a block: by a terminator of the block it leaves, or by a
/// raise inside a protected block that dispatches to the block's handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Entry {
    /// A terminator of this block transfers control.
    Edge(usize),
    /// An operation of the protected `block`, its instruction `at`, raises
    /// before it completes.
    Raise {
        /// The protected block.
        block: usize,
        /// The raising instruction.
        at: usize,
    },
}

impl Entry {
    /// The block control comes from.
    #[must_use]
    pub const fn from(self) -> usize {
        match self {
            Self::Edge(block) | Self::Raise { block, .. } => block,
        }
    }

    /// The value of `phi` this entry brings: the operand its edge names, or,
    /// for a raise, the one of the values a throw from the protected block
    /// may bring that the merged storage holds where it raises. That is the
    /// latest the block defines before the raising instruction, its own phi,
    /// or else the one value it is entered with. `None` where none is or
    /// several are: the value is not known.
    #[must_use]
    pub fn operand<T: Target>(self, ssa: &SsaFunction<T>, phi: &PhiNode) -> Option<SsaVarId> {
        let (block, at) = match self {
            Self::Edge(previous) => return phi.operand_from(previous).map(PhiOperand::value),
            Self::Raise { block, at } => (block, at),
        };
        let site = |value: SsaVarId| ssa.variable(value).map(|variable| variable.def_site());
        let candidates: Vec<SsaVarId> = phi
            .exceptional_operands()
            .filter(|operand| operand.predecessor() == block)
            .map(PhiOperand::value)
            .collect();
        // A definition at the block's entry stands before every instruction.
        let latest = candidates
            .iter()
            .filter_map(|value| {
                let site = site(*value)?;
                let order = match site.index() {
                    None => 0,
                    Some(index) => index.checked_add(1)?,
                };
                (site.block() == block && order <= at).then_some((order, *value))
            })
            .max_by_key(|(order, _)| *order);
        if let Some((_, value)) = latest {
            return Some(value);
        }
        match candidates
            .iter()
            .filter(|value| site(**value).is_some_and(|site| site.block() != block))
            .collect::<Vec<_>>()
            .as_slice()
        {
            [value] => Some(**value),
            _ => None,
        }
    }
}

/// Separate source-body observations and retired tail-return obligations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CallScope {
    /// Record owning the active body's SSA definitions and call sites.
    pub body: Option<usize>,
    /// First retired caller whose normal return this activation implements.
    pub returns: Option<usize>,
    /// Identity-only mapping to the first retired observation, independent of its admission.
    pub returns_binding: ReturnBinding,
    /// The activation that entered the first retired observation. Its own
    /// writes at the shared return are those of that activation and later ones.
    pub returns_since: u32,
}

/// A machine register's value, with the layout it has where it was read.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldRegister<T: Target> {
    /// The value.
    pub value: Value<T>,
    /// Its layout, where known.
    pub layout: Option<TypeLayout>,
    /// How the value depends on the process launch.
    pub dependence: Dependence,
    /// The numbers, or the offsets under one root, the value may be
    /// ([`Span`]), `None` for none beyond what it says.
    pub span: Option<Span>,
}

/// One activation of one function.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame<T: Target> {
    /// Which function, as the explorer numbers the bodies it runs.
    body: usize,
    /// The activation's number, unique within one execution.
    activation: u32,
    /// Fresh default definition run for inputs in this source namespace.
    entry_run: u32,
    /// Entry coordinate owning the physical stack lifetime across source continuations.
    release_entry_stack: i64,
    /// Selected call observation inheriting this activation's return continuation.
    observation: Option<CallScope>,
    /// Actual result mapping to the live continuation, including retired tail boundaries.
    return_binding: ReturnBinding,
    /// Actual or formal target required to resume this frame's caller.
    expected_return: Option<Value<T>>,
    /// What each machine register holds that the code this activation runs
    /// does not name, under the host's key for it: the caller's registers as
    /// the call left them, a callee's as it returned them, a lift's this one
    /// continued from as it left them. Absent where nothing is known.
    registers: Registers<T>,
    /// Target pointer width for named opaque coordinates.
    ptr_size: PointerSize,
    /// What each value holds. A value with no entry is not yet defined here.
    values: SharedVarMap<Value<T>>,
    /// The bits of each value that came from memory no write had reached;
    /// a value with no entry, or `None`, carries none.
    marks: SharedVarMap<Option<Marks>>,
    /// How each value depends on the process launch ([`Dependence`]); a
    /// value with no entry is the same in every launch.
    dependence: SharedVarMap<Dependence>,
    /// How far the launch decides what the activation runs, where it does.
    governed: Option<Governed>,
    /// The numbers, or the offsets under one root, each value may be where
    /// paths that held different ones met ([`Span`]); a value with no entry,
    /// or `None`, holds what its value says alone.
    spans: SharedVarMap<Option<Span>>,
    /// The store in memory each value equals, by where it starts and how
    /// many bytes it wrote: the one that stored it, or the one a load that
    /// defined it read. Memory keeps whether the store still holds it
    /// ([`Memory::narrow_span`]); a value with no entry, or `None`, is known
    /// to equal none.
    ///
    /// [`Memory::narrow_span`]: crate::analysis::execution::memory::Memory::narrow_span
    kept: SharedVarMap<Option<(Address, usize)>>,
    /// Where each value, a pointer, was formed ([`Origin`]); a value with no
    /// entry, or `None`, was formed nowhere.
    formed: SharedVarMap<Option<Origin>>,
    /// What the conditions this path took establish of values it defined
    /// before them: read in place of what the value holds, until the value is
    /// defined again. A value with no entry, or `None`, is not refined.
    refined: SharedVarMap<Option<Refined<T>>>,
    /// Whether unnamed incoming values may alias caller-supplied private storage.
    unbound_stack_aliases: bool,
    /// The stack offset the activation was entered with.
    entry_stack: i64,
    /// Object holding this activation's stack storage.
    stack_root: Root,
    /// Established physical low bits of this same stack root's base.
    stack_congruence: Option<RootCongruence>,
    /// Writable backing promised by the host relative to this activation's entry stack.
    stack_extent: Option<Range<i64>>,
    /// Writable backing promised by the host below a realigned base, with the
    /// masked stack pointer in this frame's own coordinates, which a source
    /// continuation keeps.
    realigned_extent: Option<RealignedExtent>,
    /// The number of the last code-changing write
    /// ([`InstructionSources::generation`](crate::analysis::execution::InstructionSources::generation))
    /// before the lift this activation runs was made: a later one may have
    /// changed code it has yet to run.
    code_generation: u64,
    /// Where the activation goes on in a lift of what the code holds now,
    /// once it has finished what it still runs of the lift it runs.
    resuming: Option<Resumption>,
    /// Whether a call stated never to return entered the activation, or a
    /// tail call out of one such: it never returns to its caller.
    entered_never_returning: bool,
    /// Where it stands.
    position: Position,
}

/// What the machine registers hold, by the host's key for each, in key
/// order: each register once, absent where nothing is known. Shared between
/// the copies of the activations holding it, so a copy costs nothing and two
/// copies compare equal without reading it, until one is set apart from the
/// other.
#[derive(Debug, Clone)]
pub struct Registers<T: Target> {
    /// The registers, in key order, each once.
    held: Arc<[(CallInputKey, HeldRegister<T>)]>,
}

impl<T: Target> Default for Registers<T> {
    fn default() -> Self {
        Self {
            held: Arc::from([]),
        }
    }
}

impl<T: Target> PartialEq for Registers<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.held, &other.held) || self.held == other.held
    }
}

/// Registers in any order; where a key comes twice, the later holds.
impl<T: Target> FromIterator<(CallInputKey, HeldRegister<T>)> for Registers<T> {
    fn from_iter<I: IntoIterator<Item = (CallInputKey, HeldRegister<T>)>>(registers: I) -> Self {
        let mut held: Vec<(CallInputKey, HeldRegister<T>)> = registers.into_iter().collect();
        held.sort_by_key(|(key, _)| *key);
        held.dedup_by(|later, kept| {
            let same = later.0 == kept.0;
            if same {
                std::mem::swap(later, kept);
            }
            same
        });
        Self { held: held.into() }
    }
}

/// Renamed apart from the copies sharing it only where a number it holds
/// is renamed: one holding none stays shared.
impl<T: Target> Rename for Registers<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        let mut renamed = self.held.to_vec();
        for (_, held) in &mut renamed {
            held.rename(renaming);
        }
        if *renamed != *self.held {
            self.held = renamed.into();
        }
    }
}

impl<T: Target> Registers<T> {
    /// What the register `key` holds, where known.
    #[must_use]
    pub fn get(&self, key: &CallInputKey) -> Option<&HeldRegister<T>> {
        self.held
            .binary_search_by(|(held, _)| held.cmp(key))
            .ok()
            .and_then(|slot| self.held.get(slot))
            .map(|(_, held)| held)
    }

    /// The registers, in key order.
    pub fn iter(&self) -> slice::Iter<'_, (CallInputKey, HeldRegister<T>)> {
        self.held.iter()
    }

    /// How many registers hold something known.
    #[must_use]
    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// Records that the register `key` holds `held`, over what it held.
    pub fn insert(&mut self, key: CallInputKey, held: HeldRegister<T>) {
        match self.held.binary_search_by(|(at, _)| at.cmp(&key)) {
            Ok(slot) => {
                if let Some((_, register)) = Arc::make_mut(&mut self.held).get_mut(slot) {
                    *register = held;
                }
            }
            Err(slot) => {
                let mut registers = self.held.to_vec();
                registers.insert(slot, (key, held));
                self.held = registers.into();
            }
        }
    }

    /// What each register holds, to change in place.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut HeldRegister<T>> {
        Arc::make_mut(&mut self.held)
            .iter_mut()
            .map(|(_, held)| held)
    }

    /// What two paths' registers hold where they meet: each register both
    /// hold alike, and nothing known of the rest.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        if Arc::ptr_eq(&self.held, &other.held) {
            return self.clone();
        }
        let mut theirs = other.held.iter().peekable();
        let held: Vec<(CallInputKey, HeldRegister<T>)> = self
            .held
            .iter()
            .filter(|(key, held)| {
                while theirs.next_if(|(at, _)| at < key).is_some() {}
                theirs
                    .next_if(|(at, register)| at == key && register == held)
                    .is_some()
            })
            .cloned()
            .collect();
        if *held == *self.held {
            return self.clone();
        }
        Self { held: held.into() }
    }
}

impl<T: Target> Rename for HeldRegister<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            value,
            layout: _,
            dependence: _,
            span,
        } = self;
        value.rename(renaming);
        span.rename(renaming);
    }
}

impl<T: Target> Rename for Frame<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            body: _,
            activation,
            entry_run,
            release_entry_stack: _,
            observation: _,
            return_binding: _,
            expected_return,
            registers,
            ptr_size: _,
            values,
            marks: _,
            dependence: _,
            governed: _,
            spans,
            kept,
            formed,
            refined,
            unbound_stack_aliases: _,
            entry_stack: _,
            stack_root,
            stack_congruence: _,
            stack_extent: _,
            realigned_extent: _,
            code_generation: _,
            resuming: _,
            entered_never_returning: _,
            position: _,
        } = self;
        renaming.activation(activation);
        renaming.run(entry_run);
        expected_return.rename(renaming);
        registers.rename(renaming);
        values.for_each_mut(|value| value.rename(renaming));
        formed.for_each_mut(|origin| origin.rename(renaming));
        refined.for_each_mut(|refined| refined.rename(renaming));
        spans.for_each_mut(|span| span.rename(renaming));
        kept.for_each_mut(|kept| kept.rename(renaming));
        stack_root.rename(renaming);
    }
}

impl<T: Target> Frame<T> {
    /// Returns `true` when `self` and `other` agree on every field and value
    /// shape invariant under [`Rename`], without cloning or allocating.
    #[must_use]
    pub fn same_renaming_shape(&self, other: &Self) -> bool {
        self.body == other.body
            && self.position == other.position
            && self.code_generation == other.code_generation
            && self.entry_stack == other.entry_stack
            && self.release_entry_stack == other.release_entry_stack
            && self.governed == other.governed
            && self.resuming == other.resuming
            && self.entered_never_returning == other.entered_never_returning
            && self.unbound_stack_aliases == other.unbound_stack_aliases
            && self.ptr_size == other.ptr_size
            && self.observation == other.observation
            && self.return_binding == other.return_binding
            && self.stack_extent == other.stack_extent
            && self.realigned_extent == other.realigned_extent
            && self.stack_congruence == other.stack_congruence
            && self.expected_return.is_some() == other.expected_return.is_some()
            && self.registers.held.len() == other.registers.held.len()
            && self.values.len() == other.values.len()
            && self.spans.len() == other.spans.len()
            && self.kept.len() == other.kept.len()
            && self.formed.len() == other.formed.len()
            && self.refined.len() == other.refined.len()
            && self.marks == other.marks
            && self.dependence == other.dependence
            && self
                .values
                .all_entries_match(&other.values, Value::same_renaming_shape)
    }

    /// The heap objects the values the frame holds are addresses into, each
    /// with the value.
    pub fn heap_roots(&self) -> impl Iterator<Item = (SsaVarId, Root)> + '_ {
        self.values
            .iter()
            .filter_map(|(value, held)| Some((value, held.heap_root()?)))
    }

    /// The heap objects a value `left` or `right` holds is an address into
    /// that the same value of `joined`, their join, is not: the execution
    /// stops following them there.
    pub fn heap_roots_lost(left: &Self, right: &Self, joined: &Self) -> Vec<Root> {
        [left, right]
            .into_iter()
            .flat_map(Self::heap_roots)
            .filter(|(value, root)| joined.defined(*value).heap_root() != Some(*root))
            .map(|(_, root)| root)
            .collect()
    }

    /// Enters a frame on a shared or detached stack object.
    ///
    /// Missing host bindings remain named inputs in the new activation.
    pub fn enter_at(
        ssa: &SsaFunction<T>,
        body: usize,
        activation: u32,
        stack: Address,
        bound: Vec<(SsaVarId, Value<T>)>,
        ptr_size: PointerSize,
    ) -> Self {
        let values = SharedVarMap::new(ssa.var_id_bound());
        let mut frame = Self {
            body,
            activation,
            entry_run: 0,
            release_entry_stack: stack.offset(),
            observation: None,
            return_binding: ReturnBinding::Identity,
            expected_return: None,
            registers: Registers::default(),
            ptr_size,
            values,
            marks: SharedVarMap::new(ssa.var_id_bound()),
            dependence: SharedVarMap::new(ssa.var_id_bound()),
            governed: None,
            spans: SharedVarMap::new(ssa.var_id_bound()),
            kept: SharedVarMap::new(ssa.var_id_bound()),
            formed: SharedVarMap::new(ssa.var_id_bound()),
            refined: SharedVarMap::new(ssa.var_id_bound()),
            unbound_stack_aliases: false,
            entry_stack: stack.offset(),
            stack_root: stack.root(),
            stack_congruence: None,
            stack_extent: None,
            realigned_extent: None,
            code_generation: 0,
            resuming: None,
            entered_never_returning: false,
            position: Position { block: 0, next: 0 },
        };
        if let Some(pointer) = ssa.entry_stack_pointer() {
            frame.values.insert(pointer, Value::Addr(stack));
        }
        for (value, held) in bound {
            frame.values.insert(value, held);
        }
        frame
    }

    /// States how the values bound on entry depend on the process launch,
    /// each as `dependence` states, and that its caller entered the
    /// activation `governed` by the launch, the region its whole body, or
    /// not.
    #[must_use]
    pub fn with_dependence(
        mut self,
        dependence: impl IntoIterator<Item = (SsaVarId, Dependence)>,
        governed: Option<Governed>,
    ) -> Self {
        for (value, held) in dependence {
            self.set_dependence(value, held);
        }
        self.governed = governed;
        self
    }

    /// Records whether a call stated never to return entered the activation
    /// ([`Self::entered_never_returning`]).
    #[must_use]
    pub const fn with_never_returning(mut self, entered: bool) -> Self {
        self.entered_never_returning = entered;
        self
    }

    /// Whether a call stated never to return entered the activation, or a
    /// tail call out of one such: it never returns to its caller.
    #[must_use]
    pub const fn entered_never_returning(&self) -> bool {
        self.entered_never_returning
    }

    /// Retains the actual result contract independently of observation selection.
    pub const fn with_return_binding(mut self, binding: ReturnBinding) -> Self {
        self.return_binding = binding;
        self
    }

    /// Returns the result contract carried by this activation's live continuation.
    pub const fn return_binding(&self) -> ReturnBinding {
        self.return_binding
    }

    /// Retains established root-base evidence independently of the entry offset.
    pub const fn with_stack_congruence(mut self, congruence: Option<RootCongruence>) -> Self {
        self.stack_congruence = congruence;
        self
    }

    /// Returns the known low bits of `root`'s base where `root` is this
    /// frame's stack root.
    pub fn root_congruence(&self, root: Root) -> Option<RootCongruence> {
        (root == self.stack_root)
            .then_some(self.stack_congruence)
            .flatten()
    }

    /// Retains a host's nonwrapping writable range for this activation's lifetime.
    pub fn with_stack_extent(mut self, extent: Option<Range<i64>>) -> Self {
        self.stack_extent = extent.filter(|range| {
            range.start < range.end
                && [range.start, range.end.saturating_sub(1)]
                    .into_iter()
                    .all(|offset| {
                        self.entry_stack.checked_add(offset).is_some_and(|at| {
                            Address::new(self.stack_root, at, self.ptr_size).offset() == at
                        })
                    })
        });
        self
    }

    /// Retains a host's writable range below one realigned base for this
    /// activation's lifetime, its masked stack pointer moved from entry-relative
    /// into this frame's coordinates.
    pub fn with_realigned_extent(mut self, extent: Option<RealignedExtent>) -> Self {
        self.realigned_extent = extent.and_then(|extent| {
            (extent.range.start < extent.range.end).then_some(RealignedExtent {
                at: self.entry_stack.checked_add(extent.at)?,
                range: extent.range,
            })
        });
        self
    }

    /// Proves a nonempty access under a realigned base is wholly inside the
    /// writable range this activation reserved below it: the base is this
    /// frame's stack pointer realigned where the extent names.
    pub fn covers_realigned(&self, address: Address, len: usize) -> bool {
        let (Some(extent), Root::StackAligned { frame, at, .. }) =
            (&self.realigned_extent, address.root())
        else {
            return false;
        };
        frame.map_or(Root::Stack, Root::StackFrame) == self.stack_root
            && at == extent.at
            && address.pointer_size() == self.ptr_size
            && address.offset() >= extent.range.start
            && i64::try_from(len)
                .ok()
                .and_then(|len| address.offset().checked_add(len))
                .is_some_and(|end| end <= extent.range.end)
    }

    /// This activation's frame as an object of storage in its stack root: the
    /// range the host promises writable throughout it ([`Self::with_stack_extent`]),
    /// which nothing in the frame reaches past; `None` without one.
    pub fn frame_object(&self) -> Option<StorageObject> {
        let extent = self.stack_extent.as_ref()?;
        Some(StorageObject {
            start: self.entry_stack.checked_add(extent.start)?,
            bytes: u64::try_from(extent.end.checked_sub(extent.start)?).ok()?,
            kind: ObjectKind::Frame,
            source: ExtentSource::Attested,
        })
    }

    /// Proves a nonempty access is wholly inside this live activation's writable range.
    pub fn covers_stack(&self, address: Address, len: usize) -> bool {
        let Some(extent) = &self.stack_extent else {
            return false;
        };
        if address.root() != self.stack_root || address.pointer_size() != self.ptr_size {
            return false;
        }
        address
            .offset()
            .checked_sub(self.entry_stack)
            .is_some_and(|start| {
                start >= extent.start
                    && i64::try_from(len)
                        .ok()
                        .and_then(|len| start.checked_add(len))
                        .is_some_and(|end| end <= extent.end)
            })
    }

    /// Associates this continuation with one selected call's observation record.
    pub const fn with_observation(mut self, observation: Option<CallScope>) -> Self {
        self.observation = observation;
        self
    }

    /// Returns the selected call whose return continuation this frame carries.
    pub const fn observation(&self) -> Option<CallScope> {
        self.observation
    }

    /// Retains possible caller-stack aliases in inputs the host did not bind.
    ///
    /// Known bindings remain exact. Missing values retain their individual
    /// activation/value identities and relative offsets, without inventing an
    /// actual pointer. Definitions computed later use their own provenance.
    pub const fn with_stack_input_aliases(mut self, possible: bool) -> Self {
        self.unbound_stack_aliases = possible;
        self
    }

    /// Enters an isolated semantic fixture.
    #[cfg(test)]
    pub fn enter(
        ssa: &SsaFunction<T>,
        body: usize,
        activation: u32,
        entry_stack: i64,
        bound: Vec<(SsaVarId, Value<T>)>,
        ptr_size: PointerSize,
    ) -> Self {
        Self::enter_at(
            ssa,
            body,
            activation,
            Address::new(Root::Stack, entry_stack, ptr_size),
            bound,
            ptr_size,
        )
    }

    /// Returns the object holding this activation's stack.
    pub const fn stack_root(&self) -> Root {
        self.stack_root
    }

    /// Returns the stack coordinate released when the physical activation ends.
    pub const fn release_entry_stack(&self) -> i64 {
        self.release_entry_stack
    }

    /// What each machine register the running code does not name holds.
    #[must_use]
    pub const fn registers(&self) -> &Registers<T> {
        &self.registers
    }

    /// Records what each machine register the running code does not name
    /// holds.
    pub fn set_registers(&mut self, registers: Registers<T>) {
        self.registers = registers;
    }

    /// The number of the last code-changing write before the lift this
    /// activation runs was made.
    #[must_use]
    pub const fn code_generation(&self) -> u64 {
        self.code_generation
    }

    /// Records that the lift this activation runs is of the code as the
    /// code-changing writes up to `generation` left it.
    pub const fn set_code_generation(&mut self, generation: u64) {
        self.code_generation = generation;
    }

    /// Where this activation goes on in a lift of the code as it is now,
    /// once it has finished what it still runs of the lift it runs.
    #[must_use]
    pub const fn resuming(&self) -> Option<Resumption> {
        self.resuming
    }

    /// Records where this activation goes on in a lift of the code as it is
    /// now, or clears it.
    pub const fn set_resuming(&mut self, at: Option<Resumption>) {
        self.resuming = at;
    }

    /// Replaces only this activation's source namespace, retaining memory ownership and return.
    pub fn continue_source(
        &mut self,
        ssa: &SsaFunction<T>,
        body: usize,
        stack: Address,
        bound: Vec<(SsaVarId, Value<T>)>,
        entry_run: u32,
    ) {
        let previous_entry = self.entry_stack;
        self.entry_stack = stack.offset();
        self.stack_extent = self.stack_extent.take().and_then(|extent| {
            Some(
                extent
                    .start
                    .checked_add(previous_entry)?
                    .checked_sub(self.entry_stack)?
                    ..extent
                        .end
                        .checked_add(previous_entry)?
                        .checked_sub(self.entry_stack)?,
            )
        });
        self.body = body;
        self.entry_run = entry_run;
        self.resuming = None;
        // Missing machine state may hold a pointer the prefix formed into this
        // same private stack. Explicitly supplied values retain their own roots.
        self.unbound_stack_aliases = true;
        self.values = SharedVarMap::new(ssa.var_id_bound());
        self.marks = SharedVarMap::new(ssa.var_id_bound());
        self.dependence = SharedVarMap::new(ssa.var_id_bound());
        self.spans = SharedVarMap::new(ssa.var_id_bound());
        self.kept = SharedVarMap::new(ssa.var_id_bound());
        // The blocks of the lift a launch decision's region ended at are no
        // blocks of this one: it ends where the activation returns.
        self.governed = self.governed.map(|held| Governed {
            end: None,
            decision: None,
            inherited: held.inherited,
        });
        self.formed = SharedVarMap::new(ssa.var_id_bound());
        self.refined = SharedVarMap::new(ssa.var_id_bound());
        if let Some(pointer) = ssa.entry_stack_pointer() {
            self.values.insert(pointer, Value::Addr(stack));
        }
        for (value, held) in bound {
            self.values.insert(value, held);
        }
        self.observation = self.observation.map(|scope| CallScope {
            body: None,
            returns: scope.body.or(scope.returns),
            returns_binding: if scope.body.is_some() {
                ReturnBinding::Identity
            } else {
                scope.returns_binding
            },
            returns_since: if scope.body.is_some() {
                self.activation
            } else {
                scope.returns_since
            },
        });
        self.position = Position { block: 0, next: 0 };
    }

    /// Which function this is an activation of.
    pub const fn body(&self) -> usize {
        self.body
    }

    /// The activation's number.
    pub const fn activation(&self) -> u32 {
        self.activation
    }

    /// Fresh default definition run for inputs in this activation.
    pub const fn entry_run(&self) -> u32 {
        self.entry_run
    }

    /// Target pointer width for this activation's coordinates.
    pub const fn ptr_size(&self) -> PointerSize {
        self.ptr_size
    }

    /// Writable backing promised by the host relative to the entry stack.
    pub fn stack_extent(&self) -> Option<Range<i64>> {
        self.stack_extent.clone()
    }

    /// Writable backing promised by the host below a realigned base.
    pub fn realigned_extent(&self) -> Option<RealignedExtent> {
        self.realigned_extent.clone()
    }

    /// The stack offset the activation was entered with.
    pub const fn entry_stack(&self) -> i64 {
        self.entry_stack
    }

    /// Returns the activation's entry coordinate independently of SSA value liveness.
    pub fn entry_stack_address(&self) -> Address {
        Address::new(self.stack_root, self.entry_stack, self.ptr_size)
    }

    /// Where the activation stands.
    pub const fn position(&self) -> Position {
        self.position
    }

    /// Moves the activation to `position`.
    pub const fn move_to(&mut self, position: Position) {
        self.position = position;
    }

    /// Returns whether both frames name the same target-width activation and
    /// position, and go on alike from there: in the same lift, or resuming
    /// in a lift of changed code from the same place, and returning or not.
    pub fn same_activation(&self, other: &Self) -> bool {
        self.body == other.body
            && self.activation == other.activation
            && self.entry_run == other.entry_run
            && self.release_entry_stack == other.release_entry_stack
            && self.observation == other.observation
            && self.return_binding == other.return_binding
            && self.expected_return == other.expected_return
            && self.ptr_size == other.ptr_size
            && self.stack_root == other.stack_root
            && self.stack_extent == other.stack_extent
            && self.realigned_extent == other.realigned_extent
            && self.entry_stack == other.entry_stack
            && self.position == other.position
            && self.resuming == other.resuming
            && self.entered_never_returning == other.entered_never_returning
    }

    /// Borrows the expected physical return target across source replacements.
    pub fn expected_return(&self) -> Option<&Value<T>> {
        self.expected_return.as_ref()
    }

    /// Installs the obligation established before this physical activation runs.
    pub fn set_expected_return(&mut self, expected: Option<Value<T>>) {
        self.expected_return = expected;
    }

    /// Borrows one supplied value without scanning the body's variable table.
    pub fn held_value(&self, value: SsaVarId) -> Option<&Value<T>> {
        self.refinement(value)
            .map(Refined::value)
            .or_else(|| self.values.get(value))
    }

    /// What the activation knows `value` of `ssa`, its body, holds: the
    /// value it holds, or for an input it holds none of, the input it names
    /// ([`Self::value`]); `None` for a value it defined and forgot
    /// ([`Self::forget_unread`]), or never defined.
    #[must_use]
    pub fn known(&self, ssa: &SsaFunction<T>, value: SsaVarId) -> Option<Value<T>> {
        if let Some(held) = self.held_value(value) {
            return Some(held.clone());
        }
        ssa.variable(value)
            .is_some_and(|variable| variable.is_entry_definition())
            .then(|| self.value(value))
    }

    /// What `value` holds: as the conditions this path took refine it, as
    /// defined, or the input it names.
    pub fn value(&self, value: SsaVarId) -> Value<T> {
        if let Some(refined) = self.refinement(value) {
            return refined.value().clone();
        }
        self.defined(value)
    }

    /// What `value` holds as defined, or the input it names, whatever the
    /// conditions this path took establish of it.
    fn defined(&self, value: SsaVarId) -> Value<T> {
        self.defined_as(value, self.values.get(value)).into_owned()
    }

    /// What `value` holds as defined, `held` being its entry in this
    /// activation's values: that entry, or the input it names where none.
    fn defined_as<'a>(&self, value: SsaVarId, held: Option<&'a Value<T>>) -> Cow<'a, Value<T>> {
        held.map_or_else(
            || Cow::Owned(self.named(value, self.entry_run, self.unbound_stack_aliases)),
            Cow::Borrowed,
        )
    }

    /// Defines `value` as `held`, naming it by `run` when nothing more is
    /// known about it.
    ///
    /// # Arguments
    ///
    /// * `value` - The value defined.
    /// * `held` - What it holds.
    /// * `run` - A number no other definition in this execution was given.
    pub fn define(&mut self, value: SsaVarId, held: Value<T>, run: u32) {
        let held = match held {
            Value::Unknown => self.named(value, run, false),
            Value::StackDerived => Value::Addr(Address::new(
                Root::StackDerived {
                    activation: self.activation,
                    value,
                    run,
                },
                0,
                self.ptr_size,
            )),
            other => other,
        };
        self.values.insert(value, held);
        // A new definition carries no marks until its operation states them,
        // and no condition taken before it says anything of it. It varies
        // with the launch where the launch decided it ran, until its
        // operation states how it depends on its inputs.
        self.set_marks(value, None);
        self.set_dependence(
            value,
            if self.governed.is_some() {
                Dependence::Varies
            } else {
                Dependence::Fixed
            },
        );
        self.set_span(value, None);
        self.set_kept(value, None);
        self.set_formed(value, None);
        self.refine(value, None);
    }

    /// Enters `block` by `entry`, defining every phi there from the operand
    /// that entry brings ([`Entry::operand`]), and unknown where it brings
    /// none. Returns the region of the launch's decision ([`Governed`]) the
    /// block ends, where it ends one.
    ///
    /// Every operand is read before any phi is written: the phis of a block
    /// take their values together, so one phi reading another at the same
    /// block reads its value from before the edge.
    pub fn arrive(&mut self, ssa: &SsaFunction<T>, block: usize, entry: Entry) -> Option<Governed> {
        type Arrival<T> = (
            SsaVarId,
            Value<T>,
            Option<Marks>,
            Option<Origin>,
            Dependence,
            Option<Span>,
        );
        let arrivals: Vec<Arrival<T>> = ssa
            .block(block)
            .map(|target| {
                target
                    .phi_nodes()
                    .iter()
                    .map(|phi| {
                        let operand = entry.operand(ssa, phi);
                        let held = operand.map_or(Value::Unknown, |operand| self.value(operand));
                        let marks = operand.and_then(|operand| self.marks(operand).cloned());
                        let formed = operand.and_then(|operand| self.formed(operand));
                        let dependence =
                            operand.map_or(Dependence::Varies, |operand| self.dependence(operand));
                        let span = operand.and_then(|operand| self.span(operand));
                        (phi.result(), held, marks, formed, dependence, span)
                    })
                    .collect()
            })
            .unwrap_or_default();
        // A phi of the block a launch decision's region ends at takes its
        // value by the way the decision went: it varies, as its region does.
        let governed = self.governed.is_some();
        for (result, held, marks, formed, dependence, span) in arrivals {
            self.values.insert(result, held);
            self.set_marks(result, marks);
            self.set_dependence(
                result,
                if governed {
                    Dependence::Varies
                } else {
                    dependence
                },
            );
            self.set_span(result, span);
            self.set_formed(result, formed);
            self.refine(result, None);
        }
        let closed = self.governed.filter(|governed| governed.end == Some(block));
        if closed.is_some() {
            self.governed = None;
        }
        self.position = Position { block, next: 0 };
        closed
    }

    /// Whether joining `other` into this frame changes nothing: the join
    /// [`Self::join`] makes equals this frame. A frame covers an equal one,
    /// the join of a frame with itself being that frame. Otherwise a value
    /// the join would change, or two paths the join keeps apart, settle it
    /// without making the join: only the values the two frames do not share
    /// are read, nothing is allocated, and the first such value ends the
    /// reading.
    pub fn covers(&self, other: &Self, numbers: Numbers<'_>) -> bool {
        if !self.same_activation(other) {
            return false;
        }
        if self == other {
            return true;
        }
        let reserved = numbers.reserved();
        let address_apart = |left: &Value<T>, right: &Value<T>| {
            left.region().is_some()
                && right.integer_bits().is_some()
                && right.lies_within(reserved, self.ptr_size)
        };
        self.values.all_unshared(&other.values, |value| {
            let (left, right) = (self.defined(value), other.defined(value));
            if left == right {
                return true;
            }
            if !reserved.is_empty()
                && (address_apart(&left, &right) || address_apart(&right, &left))
            {
                return false;
            }
            numbers.join(&left, &right) == left
        }) && self
            .join(other, numbers)
            .is_some_and(|joined| joined == *self)
    }

    /// Whether the activation knows anything `unread` lets it forget
    /// ([`Self::forget_unread`]).
    #[must_use]
    pub fn knows_unread(&self, unread: &Unread<'_>) -> bool {
        let forgets = |value: SsaVarId| unread.forgets(value);
        let learned = |value: SsaVarId| unread.forgets_learned(value);
        self.values.iter().any(|(value, _)| forgets(value))
            || self.marks.iter().any(|(value, _)| forgets(value))
            || self.dependence.iter().any(|(value, _)| forgets(value))
            || self.formed.iter().any(|(value, _)| forgets(value))
            || self.spans.iter().any(|(value, _)| learned(value))
            || self.kept.iter().any(|(value, _)| learned(value))
            || self.refined.iter().any(|(value, _)| learned(value))
    }

    /// Forgets what `unread` lets the activation forget of the values
    /// nothing reads again. A value its body defined it holds no more than
    /// one a path to here never defined ([`Self::holds`]), so paths that
    /// defined it and paths that did not meet alike. A value it was entered
    /// with it holds as entered, with how it depends on the launch, the bits
    /// it carries unwritten and where it was formed, and forgets what its
    /// path learned since: the conditions it took, the span they narrowed it
    /// to, and the store found to equal it. The low bits of the base of a
    /// root such a value named stay, as the root outlives the value
    /// ([`Self::root_congruence`]).
    pub fn forget_unread(&mut self, unread: &Unread<'_>) {
        let keep = |value| !unread.forgets(value);
        let keep_learned = |value| !unread.forgets_learned(value);
        self.values.retain(keep);
        self.marks.retain(keep);
        self.dependence.retain(keep);
        self.formed.retain(keep);
        self.spans.retain(keep_learned);
        self.kept.retain(keep_learned);
        self.refined.retain(keep_learned);
    }

    /// Whether this activation can join `other` ([`Self::join`] returns
    /// `Some`): they stand at one place in one function, and no value holds an
    /// address on one path where the other holds a reserved number.
    #[must_use]
    pub fn can_join(&self, other: &Self, numbers: Numbers<'_>) -> bool {
        if !self.same_activation(other) {
            return false;
        }
        let reserved = numbers.reserved();
        if reserved.is_empty() || self == other {
            return true;
        }
        let address_apart = |left: &Value<T>, right: &Value<T>| {
            left.region().is_some()
                && right.integer_bits().is_some()
                && right.lies_within(reserved, self.ptr_size)
        };
        self.values.all_unshared(&other.values, |value| {
            let (left, right) = (self.defined(value), other.defined(value));
            left == right || !(address_apart(&left, &right) || address_apart(&right, &left))
        })
    }

    /// Returns what both of two activations hold, when they stand at one
    /// place in one function; `None` when they do not, or when one holds an
    /// address where the other holds partly known bits every number of which
    /// lies in the numbers no mapping of the program ever holds
    /// ([`Numbers::reserved`]). Such
    /// a value is no address the program can use (the error a failed system
    /// call returns in place of the block it maps, of which the run knows only
    /// that it is one): joined, the address would be lost for it, so the paths
    /// stay apart, and the first access through it faults. A constant joins
    /// as any other: a program holds -1 as a sentinel as often as an error.
    /// Each value joins as [`Numbers::join`] says, a number as wide as a
    /// pointer read as the address it names.
    ///
    /// # Arguments
    ///
    /// * `other` - The same activation on another path.
    /// * `numbers` - How the program's numbers lie in its memory.
    pub fn join(&self, other: &Self, numbers: Numbers<'_>) -> Option<Self> {
        if !self.same_activation(other) {
            return None;
        }
        // What each path defined joins as defined, so a value one path's
        // conditions refined keeps the identity both paths gave it. A page of
        // values both paths still share joins to itself unread.
        let reserved = numbers.reserved();
        let address_apart = |left: &Value<T>, right: &Value<T>| {
            left.region().is_some()
                && right.integer_bits().is_some()
                && right.lies_within(reserved, self.ptr_size)
        };
        // Where two paths held different values, the joined one may be any
        // between them: its span keeps what lies between, as a span either
        // held already does ([`Span`]).
        let combine =
            |left: Span, right: Span| numbers.spans(&left, &right, |root| self.offsets_held(root));
        let mut spanned = Vec::new();
        // A value both paths hold alike joins to itself ([`Numbers::join`]),
        // which the union keeps without asking.
        let values = self
            .values
            .union_with(&other.values, |value, held, theirs| {
                let (left, right) = (
                    self.defined_as(value, held),
                    other.defined_as(value, theirs),
                );
                let (left, right) = (left.as_ref(), right.as_ref());
                if !reserved.is_empty()
                    && left != right
                    && (address_apart(left, right) || address_apart(right, left))
                {
                    return None;
                }
                if left != right
                    && let Some(span) = self
                        .held_span(value, left)
                        .zip(other.held_span(value, right))
                        .and_then(|(left, right)| combine(left, right))
                {
                    spanned.push((value, span));
                }
                Some(numbers.join(left, right))
            })?;
        let mut spans = self.spans.empty_union(&other.spans);
        for (value, _) in self.spans.iter().chain(other.spans.iter()) {
            let (left, right) = (self.defined(value), other.defined(value));
            if let Some(span) = self
                .held_span(value, &left)
                .zip(other.held_span(value, &right))
                .and_then(|(left, right)| combine(left, right))
            {
                spans.insert(value, Some(span));
            }
        }
        for (value, span) in spanned {
            spans.insert(value, Some(span));
        }
        let marks = self.marks.empty_union(&other.marks);
        // A value depends on the launch one way where both paths say so, and
        // varies where they say apart.
        // Only what the two paths do not share is read, and only a value
        // whose dependence the join changes is written.
        let mut dependence = self.dependence.clone();
        self.dependence.all_unshared(&other.dependence, |value| {
            let held = self.dependence(value);
            let joined = held.join(other.dependence(value));
            if joined != held {
                dependence.insert(value, joined);
            }
            true
        });
        // The launch decides what runs as far as it does on either path; two
        // regions apart make one of the whole body ([`Governed::join`]).
        let governed = match (self.governed, other.governed) {
            (None, None) => None,
            (Some(one), None) | (None, Some(one)) => Some(one),
            (Some(left), Some(right)) => Some(left.join(right)),
        };
        let kept = self.kept.empty_union(&other.kept);
        let formed = self.formed.empty_union(&other.formed);
        let refined = self.refined.empty_union(&other.refined);
        let mut joined = Self {
            values,
            marks,
            dependence,
            governed,
            spans,
            kept,
            formed,
            refined,
            unbound_stack_aliases: self.unbound_stack_aliases || other.unbound_stack_aliases,
            body: self.body,
            activation: self.activation,
            entry_run: self.entry_run,
            release_entry_stack: self.release_entry_stack,
            observation: self.observation,
            return_binding: self.return_binding,
            expected_return: self.expected_return.clone(),
            registers: self.registers.join(&other.registers),
            ptr_size: self.ptr_size,
            entry_stack: self.entry_stack,
            stack_root: self.stack_root,
            stack_congruence: self
                .stack_congruence
                .zip(other.stack_congruence)
                .and_then(|(left, right)| left.meet(right)),
            stack_extent: self.stack_extent.clone(),
            realigned_extent: self.realigned_extent.clone(),
            // Made before the earlier of the two: a write after it may have
            // changed the code on the other path.
            code_generation: self.code_generation.min(other.code_generation),
            resuming: self.resuming,
            entered_never_returning: self.entered_never_returning,
            position: self.position,
        };
        // A bit stays marked where both paths marked it.
        if self.marks.shares(&other.marks) {
            joined.marks = self.marks.clone();
        } else {
            for (value, marks) in self.marks.iter() {
                let both = marks
                    .as_ref()
                    .zip(other.marks(value))
                    .and_then(|(left, right)| left.join(right));
                joined.set_marks(value, both);
            }
        }
        // A value equals a store where it does on both paths: memory keeps
        // it as a holder of the store only where both paths do.
        if self.kept.shares(&other.kept) {
            joined.kept = self.kept.clone();
        } else {
            for (value, kept) in self.kept.iter() {
                let both = kept.filter(|kept| other.kept(value) == Some(*kept));
                joined.set_kept(value, both);
            }
        }
        // A pointer stays formed into the object both paths formed it into.
        if self.formed.shares(&other.formed) {
            joined.formed = self.formed.clone();
        } else {
            for (value, formed) in self.formed.iter() {
                let both = formed.filter(|object| other.formed(value) == Some(*object));
                joined.set_formed(value, both);
            }
        }
        // A refinement stays where both paths established it.
        if self.refined.shares(&other.refined) {
            joined.refined = self.refined.clone();
        } else {
            for (value, refined) in self.refined.iter() {
                let both = refined
                    .as_ref()
                    .filter(|refined| other.refinement(value) == Some(*refined))
                    .cloned();
                joined.refine(value, both);
            }
        }
        Some(joined)
    }

    /// What the conditions this path took establish of `value`, where they
    /// establish anything.
    pub fn refinement(&self, value: SsaVarId) -> Option<&Refined<T>> {
        self.refined.get(value).and_then(Option::as_ref)
    }

    /// States what the conditions this path took establish of `value`,
    /// `None` for nothing.
    pub fn refine(&mut self, value: SsaVarId, refined: Option<Refined<T>>) {
        if refined.is_some() || self.refinement(value).is_some() {
            self.refined.insert(value, refined);
        }
    }

    /// What the conditions this path took establish, as the facts of each
    /// value they refine, in the order of the values: two paths that agree
    /// here agree on everything their conditions established.
    pub fn refinements(&self) -> Vec<(SsaVarId, Facts)> {
        self.refined
            .iter()
            .filter_map(|(value, refined)| Some((value, refined.as_ref()?.facts().clone())))
            .collect()
    }

    /// Where the pointer `value` holds was formed, where it was formed
    /// anywhere.
    pub fn formed(&self, value: SsaVarId) -> Option<Origin> {
        self.formed.get(value).copied().flatten()
    }

    /// States where the pointer `value` holds was formed, `None` for
    /// nowhere.
    pub fn set_formed(&mut self, value: SsaVarId, object: Option<Origin>) {
        if object.is_some() || self.formed(value).is_some() {
            self.formed.insert(value, object);
        }
    }

    /// The numbers, or the offsets under one root, `value` may be where
    /// paths that held different ones met ([`Span`]).
    #[must_use]
    pub fn span(&self, value: SsaVarId) -> Option<Span> {
        self.spans.get(value).copied().flatten()
    }

    /// States the span `value` holds ([`Self::span`]), `None` for none.
    pub fn set_span(&mut self, value: SsaVarId, span: Option<Span>) {
        if span.is_some() || self.span(value).is_some() {
            self.spans.insert(value, span);
        }
    }

    /// The store in memory `value` equals, by where it starts and how many
    /// bytes it wrote ([`Self::set_kept`]).
    #[must_use]
    pub fn kept(&self, value: SsaVarId) -> Option<(Address, usize)> {
        self.kept.get(value).copied().flatten()
    }

    /// States that `value` equals the store of `width` bytes at `at`, as the
    /// value stored or the value a load of it defined; `None` for none.
    pub fn set_kept(&mut self, value: SsaVarId, kept: Option<(Address, usize)>) {
        if kept.is_some() || self.kept(value).is_some() {
            self.kept.insert(value, kept);
        }
    }

    /// The span `op`'s operands give the value it defined, once it has run
    /// ([`Span`]), with that value: a pointer stepped by an index, a sum or
    /// a difference with a value either side spans, a copy, a pointer read
    /// as an integer as wide or an integer read as a pointer, and a
    /// conversion every number of the span survives. `None` where no operand
    /// spans more than its value says. `width_of` gives each value's integer
    /// width, where it has one.
    #[must_use]
    pub fn carried_span(
        &self,
        op: &SsaOp<T>,
        width_of: impl Fn(SsaVarId) -> Option<u32>,
    ) -> Option<(SsaVarId, Span)> {
        let span = |value: SsaVarId| {
            self.values
                .get(value)
                .and_then(|held| self.held_span(value, held))
        };
        let spanned = |values: &[SsaVarId]| values.iter().any(|value| self.span(*value).is_some());
        match op {
            SsaOp::PtrAdd {
                dest,
                base,
                index,
                stride,
                offset,
                ..
            } if spanned(&[*base]) || index.is_some_and(|index| spanned(&[index])) => span(*base)
                .and_then(|base| {
                    let index = index.and_then(span);
                    base.stepped(index.as_ref(), *stride, *offset)
                })
                .map(|span| (*dest, span)),
            SsaOp::Add {
                dest, left, right, ..
            } if spanned(&[*left, *right]) => span(*left)
                .zip(span(*right))
                .and_then(|(left, right)| left.plus(&right))
                .map(|span| (*dest, span)),
            SsaOp::Sub {
                dest, left, right, ..
            } if spanned(&[*left, *right]) => span(*left)
                .zip(span(*right))
                .and_then(|(left, right)| left.minus(&right))
                .map(|span| (*dest, span)),
            SsaOp::Copy { dest, src }
            | SsaOp::IntToPtr {
                dest, operand: src, ..
            } => self.span(*src).map(|span| (*dest, span)),
            // A pointer read as an integer as wide holds the same number.
            SsaOp::PtrToInt { dest, operand, .. }
                if width_of(*dest) == Some(self.ptr_size.bits()) =>
            {
                self.span(*operand).map(|span| (*dest, span))
            }
            SsaOp::IntConv { dest, operand, .. } => self
                .span(*operand)
                .zip(width_of(*dest))
                .and_then(|(span, bits)| span.converted(bits))
                .map(|span| (*dest, span)),
            _ => None,
        }
    }

    /// The offsets of the addresses under `root` this activation holds,
    /// ascending: where a span of offsets a loop grows widens to, a loop
    /// walking a pointer to an end it holds among them
    /// ([`Span::widen`]).
    pub fn offsets_held(&self, root: Root) -> Vec<i64> {
        let mut offsets: Vec<i64> = self
            .values
            .iter()
            .filter_map(|(_, held)| match held {
                Value::Addr(address) if address.root() == root => Some(address.offset()),
                _ => None,
            })
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        offsets
    }

    /// The span `value`, holding `held`, has: the one stated for it, else
    /// the one `held` says exactly ([`Span::of`]).
    pub fn held_span(&self, value: SsaVarId, held: &Value<T>) -> Option<Span> {
        self.span(value).or_else(|| Span::of(held, self.ptr_size))
    }

    /// How `value` depends on the process launch.
    #[must_use]
    pub fn dependence(&self, value: SsaVarId) -> Dependence {
        self.dependence.get(value).copied().unwrap_or_default()
    }

    /// States how `value` depends on the process launch.
    pub fn set_dependence(&mut self, value: SsaVarId, dependence: Dependence) {
        if dependence != Dependence::Fixed || self.dependence(value) != Dependence::Fixed {
            self.dependence.insert(value, dependence);
        }
    }

    /// How far the launch decides what the activation runs, where it does.
    #[must_use]
    pub const fn governed(&self) -> Option<Governed> {
        self.governed
    }

    /// States that a decision depending on the launch, at `decision`, a
    /// block whose region of the body ends at `end` (its immediate
    /// post-dominator, `None` where control may leave the body first),
    /// decides what the activation runs: a region already open ends there
    /// or later, as its end post-dominates the decision, covers this one,
    /// and stays.
    pub fn govern(&mut self, decision: usize, end: Option<usize>) {
        if self.governed.is_none() {
            self.governed = Some(Governed {
                end,
                decision: Some(decision),
                inherited: false,
            });
        }
    }

    /// States that the launch decides all the activation runs from here on:
    /// its whole body is the region, until it returns.
    pub fn govern_body(&mut self) {
        self.governed = Some(Governed {
            end: None,
            decision: None,
            inherited: false,
        });
    }

    /// Ends the region of the launch's decision the activation is in, as
    /// it returns.
    pub fn end_governed(&mut self) -> Option<Governed> {
        self.governed.take()
    }

    /// Whether the activation holds a value for `value`: one it defined and
    /// has not forgotten ([`Self::forget_unread`]), or an input it entered
    /// with.
    #[must_use]
    pub fn holds(&self, value: SsaVarId) -> bool {
        self.values.get(value).is_some()
    }

    /// The never-written bits `value` carries, where it carries any.
    pub fn marks(&self, value: SsaVarId) -> Option<&Marks> {
        self.marks.get(value).and_then(Option::as_ref)
    }

    /// States the never-written bits `value` carries, `None` for none.
    pub fn set_marks(&mut self, value: SsaVarId, marks: Option<Marks>) {
        if marks.is_some() || self.marks(value).is_some() {
            self.marks.insert(value, marks);
        }
    }

    /// Names unknown bits while preserving their admitted private-stack provenance.
    fn named(&self, value: SsaVarId, run: u32, stack_aliases: bool) -> Value<T> {
        let root = if stack_aliases {
            Root::StackDerived {
                activation: self.activation,
                value,
                run,
            }
        } else {
            Root::Opaque {
                activation: self.activation,
                value,
                run,
            }
        };
        Value::Addr(Address::new(root, 0, self.ptr_size))
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, collections::BTreeMap, ops::RangeInclusive, process, slice};

    use super::*;
    use crate::{
        analysis::{context::AnalysisContext, dataflow::LivenessResult, range::IntervalRange},
        ir::{
            VarSet,
            function::{SsaDefSpec, SsaFunctionBuilder},
            integer::IntegerBits,
            ops::SsaOp,
            value::ConstValue,
            variable::{DefSite, VariableOrigin, VariableRole},
        },
        testing::{MACHINE, MockTarget, MockType},
    };

    /// A program with no image and no numbers reserved.
    const PLAIN: AnalysisContext<'static> = AnalysisContext::new(MACHINE);

    /// Ends the test: a fixture the builder rejects is a broken test.
    fn abort<E, R>(_: E) -> R {
        process::abort()
    }

    /// A loop header whose two phis swap on the back edge, with a stack
    /// pointer and a parameter live on entry.
    ///
    /// Returns the function, the stack pointer, the parameter and the phis.
    fn swapping_loop() -> (
        SsaFunction<MockTarget>,
        SsaVarId,
        SsaVarId,
        SsaVarId,
        SsaVarId,
    ) {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let (stack, parameter) = {
            let ssa = builder.function_mut();
            let stack = ssa.create_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            if let Some(variable) = ssa.variable_mut(stack) {
                variable.set_role(VariableRole::EntryStackPointer);
            }
            let parameter = ssa.create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::I32,
            );
            (stack, parameter)
        };
        let (one, two) = builder
            .in_block(0, |b| {
                let one = b.const_i32(SsaDefSpec::tmp(MockType::I32), 1)?;
                let two = b.const_i32(SsaDefSpec::tmp(MockType::I32), 2)?;
                b.jump(1)?;
                Ok((one, two))
            })
            .unwrap_or_else(abort);
        let (first, second) = builder
            .in_block(1, |b| {
                let first = b.empty_phi(SsaDefSpec::tmp(MockType::I32))?;
                let second = b.empty_phi(SsaDefSpec::tmp(MockType::I32))?;
                Ok((first, second))
            })
            .unwrap_or_else(abort);
        for (result, from_entry, from_back_edge) in [(first, one, second), (second, two, first)] {
            builder
                .add_phi_operand(1, result, 0, from_entry)
                .unwrap_or_else(abort);
            builder
                .add_phi_operand(1, result, 1, from_back_edge)
                .unwrap_or_else(abort);
        }
        builder
            .in_block(1, |b| b.branch(parameter, 1, 2))
            .unwrap_or_else(abort);
        builder.in_block(2, |b| b.ret(None)).unwrap_or_else(abort);
        (
            builder.finish().unwrap_or_else(abort),
            stack,
            parameter,
            first,
            second,
        )
    }

    /// The entry stack pointer is the stack at the entry offset; a parameter
    /// nothing bound is named by itself.
    #[test]
    fn inputs_read_as_what_they_are() {
        let (ssa, stack, parameter, _, _) = swapping_loop();
        let frame = Frame::enter(&ssa, 0, 3, -64, vec![], PointerSize::Bit64);
        assert_eq!(
            frame.value(stack),
            Value::Addr(Address::new(Root::Stack, -64, PointerSize::Bit64))
        );
        assert_eq!(
            frame.value(parameter),
            Value::Addr(Address::of_root(Root::Opaque {
                activation: 3,
                value: parameter,
                run: 0,
            }))
        );
        let bound = Frame::enter(
            &ssa,
            0,
            3,
            -64,
            vec![(parameter, Value::Const(ConstValue::I32(9)))],
            PointerSize::Bit64,
        );
        assert_eq!(bound.value(parameter), Value::Const(ConstValue::I32(9)));
    }

    /// Phis take their values together: a swap on the back edge swaps.
    #[test]
    fn phis_arrive_together() {
        let (ssa, _, _, first, second) = swapping_loop();
        let mut frame = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        frame.move_to(Position { block: 0, next: 0 });
        for (var, value) in ssa
            .block(0)
            .map(|block| block.instructions().to_vec())
            .unwrap_or_default()
            .iter()
            .filter_map(|instruction| match instruction.op() {
                SsaOp::Const { dest, value } => Some((*dest, value.clone())),
                _ => None,
            })
        {
            frame.define(var, Value::Const(value), 1);
        }
        frame.arrive(&ssa, 1, Entry::Edge(0));
        assert_eq!(frame.value(first), Value::Const(ConstValue::I32(1)));
        assert_eq!(frame.value(second), Value::Const(ConstValue::I32(2)));
        frame.arrive(&ssa, 1, Entry::Edge(1));
        assert_eq!(frame.value(first), Value::Const(ConstValue::I32(2)));
        assert_eq!(frame.value(second), Value::Const(ConstValue::I32(1)));
    }

    /// A definition nothing is known about is named by its run; two
    /// activations at one place agree only where their values do.
    #[test]
    fn unknown_definitions_are_named_and_joins_keep_agreement() {
        let (ssa, _, _, first, second) = swapping_loop();
        let mut left = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        left.define(first, Value::Unknown, 7);
        assert_eq!(
            left.value(first),
            Value::Addr(Address::of_root(Root::Opaque {
                activation: 0,
                value: first,
                run: 7,
            }))
        );
        let mut right = left.clone();
        left.define(second, Value::Const(ConstValue::I32(1)), 8);
        right.define(second, Value::Const(ConstValue::I32(2)), 8);
        let joined = left
            .join(&right, Numbers::new(&PLAIN))
            .unwrap_or_else(|| abort(()));
        assert_eq!(joined.value(first), left.value(first));
        assert_eq!(
            joined.value(second),
            Value::numeric_integer(
                IntegerBits::new(32, 0xffff_fffc, 0).unwrap_or_else(|| abort(()))
            )
        );
        right.move_to(Position { block: 2, next: 0 });
        assert!(left.join(&right, Numbers::new(&PLAIN)).is_none());
    }

    /// **A frame covers another exactly where joining it changes nothing.**
    /// For each pair of what one value holds on two paths (a constant, a
    /// partial integer, an address, nothing known) and a second value the
    /// two hold alike or apart, the frame covers the other just where the
    /// join equals it: the early reading of the values that differ agrees
    /// with the join it spares. Two frames at different places cover
    /// neither.
    #[test]
    fn a_frame_covers_another_where_the_join_changes_nothing() {
        let (ssa, _, _, first, second) = swapping_loop();
        let numbers = Numbers::new(&PLAIN);
        let held = [
            Value::Const(ConstValue::I32(1)),
            Value::Const(ConstValue::I32(2)),
            Value::numeric_integer(
                IntegerBits::new(32, 0xffff_fffc, 0).unwrap_or_else(|| abort(())),
            ),
            Value::Addr(Address::new(Root::Heap(0), 8, PointerSize::Bit64)),
            Value::Unknown,
        ];
        let mut covering = 0;
        for left_first in &held {
            for right_first in &held {
                for apart in [false, true] {
                    let mut left = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
                    left.define(first, left_first.clone(), 7);
                    left.define(second, Value::Const(ConstValue::I32(5)), 8);
                    let mut right = left.clone();
                    right.define(first, right_first.clone(), 7);
                    if apart {
                        right.define(second, Value::Const(ConstValue::I32(6)), 8);
                    }
                    let joined = left
                        .join(&right, numbers)
                        .is_some_and(|joined| joined == left);
                    assert_eq!(
                        left.covers(&right, numbers),
                        joined,
                        "{left_first:?} {right_first:?} apart {apart}"
                    );
                    covering += usize::from(joined);
                }
            }
        }
        assert!(covering > 0, "some pair covers");
        let mut elsewhere = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        elsewhere.move_to(Position { block: 2, next: 0 });
        let here = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        assert!(!here.covers(&elsewhere, numbers));
    }

    /// **A frame joined with a copy of itself is that frame, shared.** Its
    /// values, marks, formed pointers and refinements are the copy's own
    /// maps, read and made anew by no join; one defined differently on one
    /// side makes the values anew, and keeps what both agree on.
    #[test]
    fn a_frame_joined_with_its_copy_shares_its_maps() {
        let (ssa, _, _, first, second) = swapping_loop();
        let mut frame = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        frame.define(first, Value::Const(ConstValue::I32(3)), 7);
        frame.define(second, Value::Unknown, 8);
        let joined = frame
            .join(&frame.clone(), Numbers::new(&PLAIN))
            .unwrap_or_else(|| abort(()));
        assert_eq!(joined, frame);
        assert!(joined.values.shares(&frame.values));
        assert!(joined.marks.shares(&frame.marks));
        assert!(joined.formed.shares(&frame.formed));
        assert!(joined.refined.shares(&frame.refined));
        let mut other = frame.clone();
        other.define(first, Value::Const(ConstValue::I32(4)), 9);
        let joined = frame
            .join(&other, Numbers::new(&PLAIN))
            .unwrap_or_else(|| abort(()));
        assert!(!joined.values.shares(&frame.values));
        assert_eq!(
            joined.value(first),
            Value::numeric_integer(
                IntegerBits::new(32, 0xffff_fff8, 0).unwrap_or_else(|| abort(()))
            )
        );
        assert_eq!(joined.value(second), frame.value(second));
    }

    /// **A frame joined with an equal one is that frame.** Two frames built
    /// apart hold the same values, spans, marks, kept stores, formed
    /// pointers, dependence on the launch and governed region, sharing no
    /// map: each covers the other, plainly and widening, and the join is the
    /// first, its dependence on the launch its own map, written by no join.
    #[test]
    fn a_frame_joined_with_an_equal_one_is_that_frame() {
        let (ssa, _, _, first, second) = swapping_loop();
        let address = Address::new(Root::Heap(0), 8, PointerSize::Bit64);
        let built = || {
            let mut frame = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
            frame.define(first, Value::Addr(address), 7);
            frame.define(second, Value::Unknown, 8);
            frame.set_span(
                first,
                Some(Span::offsets(
                    Root::Heap(0),
                    IntervalRange::new(Some(0), Some(16)),
                )),
            );
            frame.set_marks(second, Marks::all(32));
            frame.set_kept(first, Some((address, 8)));
            frame.set_formed(first, Some(Origin::Object(address)));
            frame.set_dependence(second, Dependence::Varies);
            frame.govern(1, Some(2));
            frame
        };
        let (left, right) = (built(), built());
        assert_eq!(left, right);
        assert!(!left.values.shares(&right.values));
        assert!(!left.dependence.shares(&right.dependence));
        for widening in [false, true] {
            let numbers = Numbers::new(&PLAIN).widening(widening);
            let joined = left.join(&right, numbers).unwrap_or_else(|| abort(()));
            assert_eq!(joined, left, "widening {widening}");
            assert!(joined.dependence.shares(&left.dependence));
            assert!(left.covers(&right, numbers), "widening {widening}");
            assert!(right.covers(&left, numbers), "widening {widening}");
        }
    }

    /// An address and partly known bits every number of which lies in a
    /// reserved range are never two values of one usable pointer: the
    /// activations holding them stay apart, under every root. Without the
    /// reservation, with a number outside it, with a constant in it (a
    /// sentinel -1 as much as an error), or with two reserved numbers, they
    /// join as before.
    #[test]
    fn an_address_never_joins_a_reserved_number() {
        const PAGE: RangeInclusive<u64> = 0xffff_ffff_ffff_f000..=u64::MAX;
        let paged = AnalysisContext::new(MACHINE).with_reserved(slice::from_ref(&PAGE));
        let (ssa, _, _, first, _) = swapping_loop();
        let heap = Value::Addr(Address::new(Root::Heap(0), 0, PointerSize::Bit64));
        let within = Value::Within {
            root: Root::Stack,
            width: PointerSize::Bit64,
        };
        let error = Value::Const(ConstValue::I64(-12));
        let pinned = Value::partial_integer(
            IntegerBits::new(64, 0, 0xffff_ffff_ffff_f000).unwrap_or_else(|| abort(())),
            false,
        );
        let number = Value::Const(ConstValue::I64(5));
        let frame = |held: &Value<MockTarget>| {
            let mut frame = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
            frame.define(first, held.clone(), 1);
            frame
        };
        for (left, right, apart) in [
            (&heap, &pinned, true),
            (&pinned, &heap, true),
            (&within, &pinned, true),
            (&heap, &error, false),
            (&heap, &number, false),
            (&error, &pinned, false),
        ] {
            let (left, right) = (frame(left), frame(right));
            assert_eq!(
                left.join(&right, Numbers::new(&paged)).is_none(),
                apart,
                "{left:?} {right:?}"
            );
            assert!(left.join(&right, Numbers::new(&PLAIN)).is_some());
        }
    }

    /// Declares many variables without executable instructions for storage-policy fixtures.
    fn sparse_body(count: usize) -> (SsaFunction<MockTarget>, SsaVarId) {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        let mut last = SsaVarId::PLACEHOLDER;
        for _ in 0..count {
            last = ssa.create_variable(
                VariableOrigin::EntryLiveIn,
                0,
                DefSite::entry(),
                MockType::U8,
            );
        }
        (ssa, last)
    }

    /// Entry role lookup finds the declared pointer even after a large sparse prefix.
    #[test]
    fn entry_role_lookup_finds_the_declared_pointer() {
        let (mut ssa, last) = sparse_body(4096);
        ssa.variable_mut(last)
            .unwrap()
            .set_role(VariableRole::EntryStackPointer);
        assert_eq!(ssa.entry_stack_pointer(), Some(last));
    }

    /// Copies and comparisons stop in sparse storage before reaching its tail payload.
    #[test]
    fn frame_copies_and_agreement_check_sparse_storage() {
        let (ssa, last) = sparse_body(4096);
        let mut frame = Frame::enter(&ssa, 0, 7, -16, vec![], PointerSize::Bit64);
        frame.define(
            last,
            Value::Const(ConstValue::DecryptedString("decoded".into())),
            19,
        );
        let original = frame.clone();
        let copied = frame.clone();
        assert_eq!(copied, original);
        assert_eq!(copied.value(last), frame.value(last));
        assert!(copied.eq(&frame));
    }

    /// Target width is part of frame identity even when both value maps are empty.
    #[test]
    fn frame_identity_includes_target_pointer_width() {
        let ssa = SsaFunction::<MockTarget>::new(0, 0);
        let narrow = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit32);
        let wide = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        assert!(!(narrow.eq(&wide)));
        assert!(narrow.join(&wide, Numbers::new(&PLAIN)).is_none());
    }
    /// Missing-input alias provenance survives snapshots and joins without
    /// tainting explicit bindings or independently computed unknown definitions.
    #[test]
    fn unbound_stack_input_provenance_survives_frame_copies_and_joins() {
        let mut body = SsaFunction::<MockTarget>::new(1, 0);
        let input = body.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        let ordinary = Frame::enter(&body, 0, 1, 0, vec![], PointerSize::Bit64);
        let possible = ordinary.clone().with_stack_input_aliases(true);
        assert!(!ordinary.value(input).may_reference_stack());
        assert!(possible.value(input).may_reference_stack());
        assert!(!(ordinary.eq(&possible)));
        let copied = possible.clone();
        assert!(copied.value(input).may_reference_stack());
        for (left, right) in [(&ordinary, &possible), (&possible, &ordinary)] {
            let mut joined = left
                .join(right, Numbers::new(&PLAIN))
                .expect("same activation");
            assert!(joined.value(input).may_reference_stack());
            let address = joined.value(input).address().expect("named input");
            assert_eq!(
                address.root(),
                Root::StackDerived {
                    activation: 1,
                    value: input,
                    run: 0
                }
            );
            joined.define(input, Value::Const(ConstValue::I64(7)), 1);
            assert_eq!(joined.value(input).constant(), Some(&ConstValue::I64(7)));
            joined.define(input, Value::Unknown, 2);
            assert!(!joined.value(input).may_reference_stack());
        }
    }
    /// Physical low-bit evidence participates in equality and meets across alternative paths.
    #[test]
    fn joins_keep_only_common_root_congruence_without_changing_identity() {
        let function = SsaFunction::<MockTarget>::new(0, 0);
        let empty = Frame::enter_at(
            &function,
            0,
            0,
            Address::new(Root::Stack, 0, PointerSize::Bit64),
            vec![],
            PointerSize::Bit64,
        );
        let first = empty
            .clone()
            .with_stack_congruence(RootCongruence::from_low_bits(4, 8));
        let second = empty
            .clone()
            .with_stack_congruence(RootCongruence::from_low_bits(4, 12));
        assert_ne!(first, empty);
        assert_eq!(
            first
                .join(&first, Numbers::new(&PLAIN))
                .unwrap()
                .root_congruence(Root::Stack),
            RootCongruence::from_low_bits(4, 8)
        );
        for (left, right) in [(&first, &second), (&second, &first)] {
            let joined = left.join(right, Numbers::new(&PLAIN)).unwrap();
            assert_eq!(
                joined.root_congruence(Root::Stack),
                RootCongruence::from_low_bits(2, 0)
            );
            assert_eq!(joined.entry_stack_address().offset(), 0);
            assert!(joined.root_congruence(Root::StackFrame(0)).is_none());
        }
        for (left, right) in [(&empty, &first), (&first, &empty)] {
            assert!(
                left.join(right, Numbers::new(&PLAIN))
                    .unwrap()
                    .root_congruence(Root::Stack)
                    .is_none()
            );
        }
    }

    /// Joins retain a shared live return contract and refuse a different contract.
    #[test]
    fn live_return_bindings_are_preserved_and_distinguish_joins() {
        let (ssa, _, parameter, _, _) = swapping_loop();
        let baseline = Frame::enter(
            &ssa,
            0,
            3,
            0,
            vec![(parameter, Value::Const(ConstValue::I32(7)))],
            PointerSize::Bit64,
        );
        for binding in [
            ReturnBinding::Identity,
            ReturnBinding::Word(32),
            ReturnBinding::Unknown,
            ReturnBinding::Discard,
        ] {
            let first = baseline.clone().with_return_binding(binding);
            let mut alternative = first.clone();
            alternative.define(parameter, Value::Const(ConstValue::I32(9)), 1);
            for (left, right) in [(&first, &alternative), (&alternative, &first)] {
                let joined = left
                    .join(right, Numbers::new(&PLAIN))
                    .unwrap_or_else(|| process::abort());
                assert_eq!(joined.return_binding(), binding);
                assert_eq!(
                    joined.value(parameter),
                    Value::numeric_integer(
                        IntegerBits::new(32, 0xffff_fff0, 1).unwrap_or_else(|| process::abort())
                    )
                );
            }
            let different =
                first
                    .clone()
                    .with_return_binding(if binding == ReturnBinding::Unknown {
                        ReturnBinding::Word(32)
                    } else {
                        ReturnBinding::Unknown
                    });
            assert_ne!(first, different);
            assert!(first.join(&different, Numbers::new(&PLAIN)).is_none());
            assert!(different.join(&first, Numbers::new(&PLAIN)).is_none());
        }
    }

    /// **Paths that go on differently stay apart.** An activation that goes
    /// on in a lift of changed code, from one place or another, and one
    /// that goes on in the lift it runs do not join, nor do one a call
    /// stated never to return entered and one it did not; frames that agree
    /// join to what they agree on.
    #[test]
    fn frames_that_go_on_differently_do_not_join() {
        let (ssa, _, parameter, _, _) = swapping_loop();
        let baseline = Frame::enter(
            &ssa,
            0,
            3,
            0,
            vec![(parameter, Value::Const(ConstValue::I32(7)))],
            PointerSize::Bit64,
        );
        let resuming = |at| {
            let mut frame = baseline.clone();
            frame.set_resuming(at);
            frame
        };
        let entry = Resumption::Entry {
            from: 0,
            edge: true,
            block: 1,
            host: 0x1000,
        };
        let frames = [
            resuming(None),
            resuming(Some(Resumption::After(0, 0))),
            resuming(Some(entry)),
            baseline.clone().with_never_returning(true),
        ];
        for (index, left) in frames.iter().enumerate() {
            for (other, right) in frames.iter().enumerate() {
                let joined = left.join(right, Numbers::new(&PLAIN));
                if index == other {
                    let joined = joined.unwrap_or_else(|| process::abort());
                    assert_eq!(joined.resuming(), left.resuming());
                    assert_eq!(
                        joined.entered_never_returning(),
                        left.entered_never_returning()
                    );
                } else {
                    assert!(joined.is_none(), "{index} with {other}");
                }
            }
        }
    }

    /// Retired observation segments remain distinct even when the live binding agrees.
    #[test]
    fn observation_return_bindings_distinguish_frame_joins() {
        let (ssa, _, _, _, _) = swapping_loop();
        let scope = CallScope {
            body: None,
            returns: Some(2),
            returns_binding: ReturnBinding::Word(32),
            returns_since: 0,
        };
        let first = Frame::enter(&ssa, 0, 3, 0, vec![], PointerSize::Bit64)
            .with_return_binding(ReturnBinding::Unknown)
            .with_observation(Some(scope));
        let same = first
            .join(&first, Numbers::new(&PLAIN))
            .unwrap_or_else(|| process::abort());
        assert_eq!(same.return_binding(), ReturnBinding::Unknown);
        assert_eq!(same.observation(), Some(scope));
        let different = first.clone().with_observation(Some(CallScope {
            returns_binding: ReturnBinding::Unknown,
            ..scope
        }));
        assert_ne!(first, different);
        assert!(first.join(&different, Numbers::new(&PLAIN)).is_none());
        assert!(different.join(&first, Numbers::new(&PLAIN)).is_none());
    }

    /// Source namespaces retain stack lifetime and permissions while separating unknown inputs.
    #[test]
    fn continuations_preserve_physical_storage_and_freshen_unbound_value_identity() {
        let (ssa, stack, parameter, _, _) = swapping_loop();
        let mut frame = Frame::enter(&ssa, 0, 3, -64, vec![], PointerSize::Bit64)
            .with_stack_extent(Some(-32..16))
            .with_return_binding(ReturnBinding::Word(32))
            .with_observation(Some(CallScope {
                body: Some(0),
                returns: Some(1),
                returns_binding: ReturnBinding::Word(32),
                returns_since: 0,
            }));
        let original_input = frame.value(parameter);
        for (body, offset, run) in [(7, -80, 9), (8, -48, 10)] {
            let position = Address::new(Root::Stack, offset, PointerSize::Bit64);
            let prior_input = frame.value(parameter);
            frame.continue_source(&ssa, body, position, vec![], run);
            assert_eq!(frame.body(), body);
            assert_eq!(frame.activation(), 3);
            assert_eq!(frame.release_entry_stack(), -64);
            assert_eq!(frame.entry_stack_address(), position);
            assert_eq!(frame.value(stack), Value::Addr(position));
            assert_ne!(frame.value(parameter), original_input);
            assert_ne!(frame.value(parameter), prior_input);
            assert_eq!(frame.return_binding(), ReturnBinding::Word(32));
            assert_eq!(
                frame.observation(),
                // The continued activation's own record is retired into its
                // continuation, entered by this same activation.
                Some(CallScope {
                    body: None,
                    returns: Some(0),
                    returns_binding: ReturnBinding::Identity,
                    returns_since: 3,
                })
            );
            assert!(frame.covers_stack(Address::new(Root::Stack, -96, PointerSize::Bit64), 48));
            for offset in [-97, -48] {
                assert!(
                    !frame.covers_stack(Address::new(Root::Stack, offset, PointerSize::Bit64), 1)
                );
            }
        }
    }

    /// **A pointer's span crosses a cast that keeps its bits.** A pointer
    /// at stack offsets -16 through -10 read as a 64-bit integer, and that
    /// integer read back as a pointer, lie at the same offsets; read as a
    /// 32-bit integer it keeps no span, the cast cutting its bits. The
    /// oracle is the casts' bit-for-bit identity at the pointer width.
    #[test]
    fn a_pointers_span_crosses_a_cast_that_keeps_its_bits() {
        let ssa = SsaFunction::<MockTarget>::new(0, 0);
        let mut frame = Frame::enter(&ssa, 0, 0, 0, vec![], PointerSize::Bit64);
        let [pointer, number, back, cut] = [0, 1, 2, 3].map(SsaVarId::from_index);
        let span = Span::offsets(Root::Stack, IntervalRange::new(Some(-16), Some(-10)));
        frame.set_span(pointer, Some(span));
        let width = |value| match value {
            value if value == number => Some(64),
            value if value == cut => Some(32),
            _ => None,
        };
        let read = SsaOp::PtrToInt {
            dest: number,
            operand: pointer,
            target: MockType::I64,
        };
        assert_eq!(frame.carried_span(&read, width), Some((number, span)));
        frame.set_span(number, Some(span));
        let back_op = SsaOp::IntToPtr {
            dest: back,
            operand: number,
            target: MockType::Ptr,
        };
        assert_eq!(frame.carried_span(&back_op, width), Some((back, span)));
        let cut_op = SsaOp::PtrToInt {
            dest: cut,
            operand: pointer,
            target: MockType::I32,
        };
        assert_eq!(frame.carried_span(&cut_op, width), None);
    }

    /// **Registers read, set and meet as a map of them does.** Random
    /// registers, keys coming twice among them, some holding addresses in
    /// heap blocks and some in the image: built, set, met and renamed, they
    /// hold what a map built and changed alike holds, the later of a key's
    /// two coming in holding; a copy, a meeting with a copy, and a renaming
    /// that renames nothing they hold all share the original's registers,
    /// and setting the original leaves its copies as they were.
    #[test]
    fn registers_read_set_and_meet_as_a_map_of_them_does() {
        let seed = Cell::new(0x2545_f491_4f6c_dd1d_u64);
        let next = |bound: u64| {
            let mut state = seed.get();
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            seed.set(state);
            state % bound
        };
        let width = PointerSize::Bit64;
        let held = |heap: bool| {
            let root = if heap {
                Root::Heap(u32::try_from(next(4)).unwrap_or(0))
            } else {
                Root::Symbol
            };
            HeldRegister::<MockTarget> {
                value: Value::Addr(Address::new(
                    root,
                    i64::try_from(next(3)).unwrap_or(0),
                    width,
                )),
                layout: None,
                dependence: Dependence::Fixed,
                span: None,
            }
        };
        let key = |number: u64| CallInputKey::new(u32::try_from(number).unwrap_or(0));
        let mut renamed = 0;
        for trial in 0..400 {
            let heap = trial % 2 == 0;
            let random = |count: u64| -> Vec<(CallInputKey, HeldRegister<MockTarget>)> {
                (0..count)
                    .map(|_| (key(next(10)), held(heap && next(2) == 0)))
                    .collect()
            };
            let left = random(8);
            let right = random(8);
            let model: BTreeMap<_, _> = left.iter().cloned().collect();
            let other: BTreeMap<_, _> = right.iter().cloned().collect();
            let mut registers: Registers<MockTarget> = left.into_iter().collect();
            let theirs: Registers<MockTarget> = right.into_iter().collect();
            let listed =
                |registers: &Registers<MockTarget>| registers.iter().cloned().collect::<Vec<_>>();
            assert_eq!(
                listed(&registers),
                model.clone().into_iter().collect::<Vec<_>>(),
                "trial {trial}"
            );
            assert_eq!(registers.len(), model.len());
            let original = listed(&registers);
            for number in 0..10 {
                assert_eq!(
                    registers.get(&key(number)),
                    model.get(&key(number)),
                    "trial {trial}"
                );
            }
            let met: BTreeMap<_, _> = model
                .iter()
                .filter(|(key, held)| other.get(key) == Some(*held))
                .map(|(key, held)| (*key, held.clone()))
                .collect();
            assert_eq!(
                listed(&registers.join(&theirs)),
                met.into_iter().collect::<Vec<_>>(),
                "trial {trial}"
            );
            let copy = registers.clone();
            assert!(Arc::ptr_eq(&copy.join(&registers).held, &registers.held));
            assert_eq!(copy, registers);
            let mut renaming = Renaming::since([0, 0, 2], [0, 0, 3]);
            let mut renaming_model = renaming;
            let mut renamed_copy = copy.clone();
            renamed_copy.rename(&mut renaming);
            let mut renamed_model = model.clone();
            renamed_model.rename(&mut renaming_model);
            assert_eq!(
                listed(&renamed_copy),
                renamed_model.clone().into_iter().collect::<Vec<_>>()
            );
            assert_eq!(
                Arc::ptr_eq(&renamed_copy.held, &registers.held),
                renamed_model == model,
                "trial {trial}"
            );
            renamed += usize::from(renamed_model != model);
            let mut model = model;
            for _ in 0..next(4) {
                let (number, value) = (next(12), held(false));
                registers.insert(key(number), value.clone());
                model.insert(key(number), value);
                assert_eq!(
                    listed(&registers),
                    model.clone().into_iter().collect::<Vec<_>>(),
                    "trial {trial}"
                );
            }
            for value in registers.values_mut() {
                value.dependence = Dependence::Varies;
            }
            for value in model.values_mut() {
                value.dependence = Dependence::Varies;
            }
            assert_eq!(
                listed(&registers),
                model.into_iter().collect::<Vec<_>>(),
                "trial {trial}"
            );
            assert_eq!(listed(&copy), original, "trial {trial}");
        }
        assert!(renamed > 0, "no trial renamed a register");
    }

    /// **An activation forgets a value its body defined whole, and of one
    /// it was entered with what its path learned.** A frame entered with 9
    /// for its argument, launch-dependent, narrowed on its path to a span,
    /// defines a 7; where nothing reads either again, it forgets the 7,
    /// which it then knows no more than a value never defined, and of the
    /// argument the span alone: it still holds the 9 it was given, as
    /// dependent on the launch, where forgotten it would name an input
    /// nobody knows. Another argument it was given no value for it knows as
    /// the input it names throughout. The oracle is the definitions.
    #[test]
    fn an_activation_forgets_what_it_defined_and_what_it_learned() {
        let mut body = SsaFunction::<MockTarget>::new(2, 2);
        let mut entry = |index| {
            body.create_variable(
                VariableOrigin::Argument(index),
                0,
                DefSite::entry(),
                MockType::I64,
            )
        };
        let (given, unbound) = (entry(0), entry(1));
        let defined = body.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I64,
        );
        let nine = Value::Const(ConstValue::I64(9));
        let mut frame = Frame::enter(
            &body,
            0,
            1,
            0,
            vec![(given, nine.clone())],
            PointerSize::Bit64,
        );
        frame.set_dependence(given, Dependence::Varies);
        frame.set_span(
            given,
            Some(Span::numbers(IntervalRange::new(Some(0), Some(9)))),
        );
        frame.define(defined, Value::Const(ConstValue::I64(7)), 1);
        assert_eq!(frame.known(&body, unbound), Some(frame.value(unbound)));
        assert_eq!(
            frame.known(&body, defined),
            Some(Value::Const(ConstValue::I64(7)))
        );
        let mut entered = VarSet::new(body.variable_count());
        entered.insert(given);
        entered.insert(unbound);
        let unread = Unread::new(LivenessResult::new(body.variable_count()), &entered);
        assert!(frame.knows_unread(&unread));
        frame.forget_unread(&unread);
        assert!(!frame.knows_unread(&unread));
        assert_eq!(frame.known(&body, defined), None);
        assert!(!frame.holds(defined));
        assert_eq!(frame.known(&body, given), Some(nine));
        assert_eq!(frame.dependence(given), Dependence::Varies);
        assert_eq!(frame.span(given), None);
        assert_eq!(frame.known(&body, unbound), Some(frame.value(unbound)));
    }
}

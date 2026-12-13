//! Direct resolution of dispatcher edges.
//!
//! # Overview
//!
//! Control-flow flattening replaces every original edge `A -> B` with a pair of
//! edges through a dispatcher: `A` assigns the state value encoding `B` and
//! jumps to the dispatcher, which switches on that value and transfers to `B`.
//! Undoing it recovers, for each edge feeding the dispatcher, the state value
//! travelling along it, and plans a direct edge to the block the dispatcher
//! selects.
//!
//! Because SSA already indexes each phi's operands by predecessor, reading the
//! state arriving from `A` is a per-edge lookup rather than an exponential path
//! enumeration. State-dependent encodings (where each case derives the next
//! state from the current one) are resolved by a state-value fixed point seeded
//! with every constant or initial state.
//!
//! # Merge points
//!
//! Several original edges may meet at a phi one or more blocks above the
//! switch. An operand that is not constant is followed to the phi it depends on
//! and case-split across that phi's predecessors, provided every block between
//! that merge and the dispatcher performs only state plumbing
//! ([`pure_chain_between`]).
//!
//! # Partial results
//!
//! Any edge whose state cannot be resolved stays routed through the dispatcher,
//! preserving correctness while degrading only recovery coverage. Resolution is
//! a pure read of the function; the rewire module applies the edits.

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::{
    BitSet, PointerSize,
    analysis::{cfg::SsaCfg, consts::Machine},
    host::SsaStore,
    interrupt::Interrupt,
    ir::{
        function::{SsaFunction, StorageSlots},
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp, SwitchCases},
        phi::PhiNode,
        value::ConstValue,
        variable::{SsaVarId, VariableOrigin},
        varstore::VarSet,
    },
    passes::unflattening::dispatcher::Dispatcher,
    target::Target,
};

/// Maximum definition-chain hops followed when folding a state value.
const MAX_FOLD_DEPTH: usize = 24;

/// Maximum blocks walked along a dispatcher's overflow-check chain.
pub const MAX_OVERFLOW_CHAIN: usize = 4096;

/// Maximum nesting of state merge points followed above the dispatcher.
const MAX_MERGE_DEPTH: usize = 8;

/// Maximum blocks on a state-plumbing chain between a merge point and the
/// dispatcher.
pub const MAX_CHAIN_LEN: usize = 16;

/// Maximum distinct states explored by the propagation fixed point.
const MAX_PROPAGATED_STATES: usize = 4096;

/// Maximum blocks visited in one dispatched case's region.
const MAX_REGION: usize = 4096;

/// Maximum nested callee evaluations followed while folding a state value.
const MAX_CALL_DEPTH: usize = 4;

/// One edge to rewire so it bypasses the dispatcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rewire {
    /// Block whose terminator is edited.
    pub from: usize,
    /// Successor currently named by that terminator.
    pub old: usize,
    /// Block the dispatcher would have transferred control to.
    pub new: usize,
    /// State value travelling along the edge.
    pub state: i64,
    /// The last dispatch block before [`Self::new`]: the dispatcher itself for
    /// a switch-selected state, or the overflow-check link that matched or fell
    /// through.
    pub exit: usize,
}

/// Where the dispatcher sends a state, and the last block it passes on the way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dispatch {
    /// The block control lands on.
    pub target: usize,
    /// The dispatch block the transfer into [`Self::target`] leaves from.
    pub exit: usize,
}

/// Summary of one dispatcher's edge resolution, for reporting.
#[derive(Debug, Clone, Default)]
pub struct ResolutionStats {
    /// Edges resolved to a dispatch target.
    pub resolved: usize,
    /// Edges whose state could not be determined.
    pub unresolved: usize,
    /// Edges dropped because another edge from the same block wanted a
    /// different target.
    pub conflicts: usize,
    /// Entries recovered from the dispatcher's overflow-check chain.
    pub overflow_entries: usize,
    /// Distinct entries in the dispatch table (switch cases plus overflow).
    pub table_size: usize,
    /// Counts of why edges failed to resolve.
    pub reasons: UnresolvedReasons,
}

/// Counts of why edges could not be resolved.
#[derive(Debug, Clone, Default)]
pub struct UnresolvedReasons {
    /// The state folded, but named no executable target block.
    pub no_target: usize,
    /// The state is not constant and depends on no skippable merge phi.
    pub not_constant: usize,
    /// The state merges at a phi, but blocks between it and the dispatcher
    /// carry program behaviour and cannot be skipped.
    pub impure_chain: usize,
}

/// Maps a state value to the block the dispatcher transfers control to.
///
/// Built once per dispatcher from the switch case table plus any equality
/// overflow chain hanging off the default arm.
pub struct DispatchTable {
    /// Switch case table matching selector values to targets.
    cases: SwitchCases,
    /// The variable the switch dispatches on.
    switch_var: SsaVarId,
    /// The phi carrying the raw state into the dispatcher.
    state_var: SsaVarId,
    /// Bit width of [`Self::state_var`] for overflow comparison normalization.
    state_width: u32,
    /// The dispatcher block, which a switch-selected transfer leaves from.
    block: usize,
    /// Raw state bit pattern (masked to [`Self::state_width`]) to dispatch
    /// target, recovered from the overflow-check chain.
    overflow: BTreeMap<u64, Dispatch>,
    /// Where an unmatched state ends up at the end of the overflow chain.
    fallthrough: Option<Dispatch>,
    /// Blocks that hold instructions and can therefore be executed.
    ///
    /// Earlier rounds may leave unreachable machinery as empty husks still
    /// named by the switch table; rewiring into an empty block is invalid.
    executable: BitSet,
}

impl DispatchTable {
    /// Builds the dispatch table for `dispatcher`.
    ///
    /// `state_var` is the phi whose value a lookup supplies; the switch operand
    /// is evaluated from it so the selector matches what the dispatcher itself
    /// computes.
    pub fn build<T: Target>(
        ssa: &SsaFunction<T>,
        dispatcher: &Dispatcher,
        state_var: SsaVarId,
        folder: &mut StateFolder<'_, T>,
        interrupt: Option<&dyn Interrupt>,
    ) -> Self {
        let mut executable = BitSet::new(ssa.block_count());
        for (idx, block) in ssa.blocks().iter().enumerate() {
            if !block.instructions().is_empty() {
                executable.insert(idx);
            }
        }
        let state_width = ssa.bit_width(state_var).unwrap_or(32);
        let mut table = Self {
            cases: dispatcher.cases.clone(),
            switch_var: dispatcher.switch_var,
            state_var,
            state_width,
            block: dispatcher.block,
            overflow: BTreeMap::new(),
            fallthrough: None,
            executable,
        };
        let slots = ssa.storage_slots();
        table.walk_overflow_chain(ssa, dispatcher.default, folder, &slots, interrupt);
        table
    }

    /// Returns whether control can be sent to `block`.
    fn is_executable(&self, block: usize) -> bool {
        block < self.executable.len() && self.executable.contains(block)
    }

    /// Walks an equality or inequality comparison chain on the dispatcher's
    /// default arm.
    ///
    /// Each link must have a pure body (no side effects or storage-slot writes)
    /// and compare the dispatcher's state variable (or a copy of it) against a
    /// constant. The walk stops at the first block that is not such a link;
    /// that block becomes [`Self::fallthrough`].
    fn walk_overflow_chain<T: Target>(
        &mut self,
        ssa: &SsaFunction<T>,
        default: usize,
        folder: &mut StateFolder<'_, T>,
        slots: &StorageSlots,
        interrupt: Option<&dyn Interrupt>,
    ) {
        let mut current = default;
        let mut previous = self.block;
        let mut seen = BitSet::new(ssa.block_count());

        for _ in 0..MAX_OVERFLOW_CHAIN {
            if interrupt.is_some_and(Interrupt::interrupted) {
                return;
            }
            if current >= ssa.block_count() || !seen.insert(current) {
                return;
            }
            let Some(block) = ssa.block(current) else {
                return;
            };
            let Some((terminator, body)) = block.instructions().split_last() else {
                self.fallthrough = Some(Dispatch {
                    target: current,
                    exit: previous,
                });
                return;
            };

            let body_is_pure = body
                .iter()
                .all(|instr| instr.is_pure() && !slots.written_by(ssa, instr.op()));
            if !body_is_pure {
                self.fallthrough = Some(Dispatch {
                    target: current,
                    exit: previous,
                });
                return;
            }

            let (left, right, matched, next) = match terminator.op() {
                SsaOp::BranchCmp {
                    left,
                    right,
                    cmp: CmpKind::Eq,
                    true_target,
                    false_target,
                    ..
                } => (*left, *right, *true_target, *false_target),
                SsaOp::BranchCmp {
                    left,
                    right,
                    cmp: CmpKind::Ne,
                    true_target,
                    false_target,
                    ..
                } => (*left, *right, *false_target, *true_target),
                _ => {
                    self.fallthrough = Some(Dispatch {
                        target: current,
                        exit: previous,
                    });
                    return;
                }
            };

            // Exactly one side must fold to a constant while the other side is
            // the dispatcher's state variable (or a copy of it). A comparison
            // on an unrelated user variable in the default block is program
            // logic, not an overflow dispatch link.
            let left_const = folder.fold_value(left);
            let right_const = folder.fold_value(right);
            let Some((probe, tested)) = (match (left_const, right_const) {
                (Some(v), None) => Some((v, right)),
                (None, Some(v)) => Some((v, left)),
                _ => None,
            }) else {
                self.fallthrough = Some(Dispatch {
                    target: current,
                    exit: previous,
                });
                return;
            };

            let root = folder.copy_root(tested);
            if root != self.state_var && root != self.switch_var {
                self.fallthrough = Some(Dispatch {
                    target: current,
                    exit: previous,
                });
                return;
            }

            self.overflow
                .entry(probe.bits_at(self.state_width))
                .or_insert(Dispatch {
                    target: matched,
                    exit: current,
                });
            previous = current;
            current = next;
        }
    }

    /// Returns where the dispatcher sends `state` and the dispatch block it
    /// leaves from.
    pub fn lookup<T: Target>(
        &self,
        folder: &mut StateFolder<'_, T>,
        state: StateValue,
    ) -> Option<Dispatch> {
        let dispatch = if let Some(&dispatch) = self.overflow.get(&state.bits_at(self.state_width))
        {
            dispatch
        } else {
            let selector = folder.fold_with(self.switch_var, self.state_var, state)?;
            let width = if selector.width <= 1 {
                32
            } else {
                selector.width
            };
            self.cases
                .select(u128::from(selector.value.cast_unsigned()), width)
                .map(|target| Dispatch {
                    target,
                    exit: self.block,
                })
                .or(self.fallthrough)?
        };

        self.is_executable(dispatch.target).then_some(dispatch)
    }

    /// Number of distinct entries this table can dispatch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cases.len().saturating_add(self.overflow.len())
    }

    /// Number of entries recovered from the overflow chain.
    #[must_use]
    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }
}

/// A folded integer state value together with its declared width and
/// signedness.
///
/// Preserving the exact width (`1`, `8`, `16`, `32`, or `64` bits) keeps
/// constant folding faithful across every target architecture without
/// target-specific widening assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateValue {
    /// Two's-complement value (sign-extended if signed, zero-extended if
    /// unsigned, from [`Self::width`] bits).
    pub value: i64,
    /// Declared width in bits (`1` for boolean, `8`, `16`, `32`, or `64`).
    pub width: u32,
    /// Whether the carrier is signed.
    pub signed: bool,
}

impl StateValue {
    /// Constructs a state value at `width` bits with `signed` semantics.
    #[must_use]
    pub fn new(value: i64, width: u32, signed: bool) -> Self {
        let normalized = normalize_i64(value, width, signed);
        Self {
            value: normalized,
            width,
            signed,
        }
    }

    /// Returns the low `width` bits of this value as an unsigned pattern.
    #[must_use]
    pub fn bits_at(self, width: u32) -> u64 {
        let bits = self.value.cast_unsigned();
        if width == 0 {
            0
        } else if width >= 64 {
            bits
        } else {
            bits & ((1u64 << width).saturating_sub(1))
        }
    }

    /// Converts this state value into a target [`ConstValue`].
    #[must_use]
    pub fn to_const<T: Target>(self, ptr_size: PointerSize) -> ConstValue<T> {
        if self.width == 1 {
            return if self.value != 0 {
                ConstValue::True
            } else {
                ConstValue::False
            };
        }
        ConstValue::integer(self.width, self.signed, self.value)
            .or_else(|| ConstValue::integer(ptr_size.bits(), self.signed, self.value))
            .unwrap_or(ConstValue::I64(self.value))
    }

    /// Extracts an integer state value from `value`, preserving its width and
    /// signedness.
    #[must_use]
    pub fn from_const<T: Target>(value: &ConstValue<T>, ptr_size: PointerSize) -> Option<Self> {
        match value {
            ConstValue::True => Some(Self {
                value: 1,
                width: 1,
                signed: false,
            }),
            ConstValue::False => Some(Self {
                value: 0,
                width: 1,
                signed: false,
            }),
            ConstValue::I8(v) => Some(Self {
                value: i64::from(*v),
                width: 8,
                signed: true,
            }),
            ConstValue::U8(v) => Some(Self {
                value: i64::from(*v),
                width: 8,
                signed: false,
            }),
            ConstValue::I16(v) => Some(Self {
                value: i64::from(*v),
                width: 16,
                signed: true,
            }),
            ConstValue::U16(v) => Some(Self {
                value: i64::from(*v),
                width: 16,
                signed: false,
            }),
            ConstValue::I32(v) => Some(Self {
                value: i64::from(*v),
                width: 32,
                signed: true,
            }),
            ConstValue::U32(v) => Some(Self {
                value: i64::from(*v),
                width: 32,
                signed: false,
            }),
            ConstValue::I64(v) => Some(Self {
                value: *v,
                width: 64,
                signed: true,
            }),
            ConstValue::U64(v) => Some(Self {
                value: v.cast_signed(),
                width: 64,
                signed: false,
            }),
            ConstValue::NativeInt(v) => Some(Self::new(*v, ptr_size.bits(), true)),
            ConstValue::NativeUInt(v) => Some(Self::new(v.cast_signed(), ptr_size.bits(), false)),
            _ => None,
        }
    }
}

/// Truncates `value` to `width` bits and sign- or zero-extends it into `i64`.
fn normalize_i64(value: i64, width: u32, signed: bool) -> i64 {
    if width == 0 {
        return 0;
    }
    if width >= 64 {
        return value;
    }
    if width == 1 {
        return i64::from((value & 1) != 0);
    }
    let mask = (1u64 << width).saturating_sub(1);
    let masked = value.cast_unsigned() & mask;
    if signed {
        let sign_bit = 1u64 << width.saturating_sub(1);
        if (masked & sign_bit) != 0 {
            (masked | !mask).cast_signed()
        } else {
            masked.cast_signed()
        }
    } else {
        masked.cast_signed()
    }
}

/// What a variable's defining instruction contributes to a fold.
enum Folded<'s, T: Target> {
    /// The definition is directly this value.
    Value(StateValue),
    /// The value passes through unchanged from another variable.
    Forward(SsaVarId),
    /// Pure operation evaluated via [`Machine::evaluate`].
    Computed(&'s SsaOp<T>),
    /// Direct call to a peer method with argument variables.
    Call(&'s T::MethodRef, &'s [SsaVarId]),
    /// Not a foldable definition.
    Opaque,
}

/// Returns whether `op` is a pure integer computation foldable from its
/// operands alone.
fn is_computed<T: Target>(op: &SsaOp<T>) -> bool {
    matches!(
        op,
        SsaOp::Add { .. }
            | SsaOp::Sub { .. }
            | SsaOp::Mul { .. }
            | SsaOp::Div { .. }
            | SsaOp::Rem { .. }
            | SsaOp::AddOvf { .. }
            | SsaOp::SubOvf { .. }
            | SsaOp::MulOvf { .. }
            | SsaOp::And { .. }
            | SsaOp::Or { .. }
            | SsaOp::Xor { .. }
            | SsaOp::Shl { .. }
            | SsaOp::Shr { .. }
            | SsaOp::Rol { .. }
            | SsaOp::Ror { .. }
            | SsaOp::BSwap { .. }
            | SsaOp::Neg { .. }
            | SsaOp::Not { .. }
            | SsaOp::Ceq { .. }
            | SsaOp::Clt { .. }
            | SsaOp::Cgt { .. }
            | SsaOp::IntConv { .. }
            | SsaOp::Select { .. }
    )
}

/// Variables pinned for the current query.
///
/// Two slots cover one propagated state plus one branch of a case-split inner
/// merge phi. Both are part of the memo key so folds under distinct pinnings
/// coexist without clearing the cache.
type Bindings = [Option<(SsaVarId, StateValue)>; 2];

/// Folds SSA values to concrete integer state values by walking definition
/// chains, with optional peer-callee evaluation via [`SsaStore`].
pub struct StateFolder<'a, T: Target> {
    /// Function being folded.
    ssa: &'a SsaFunction<T>,
    /// Memoized results keyed by `(bindings, var)`.
    memo: FxHashMap<(Bindings, SsaVarId), Option<StateValue>>,
    /// Active pinned variables for the current query.
    bindings: Bindings,
    /// Argument values when evaluating a pure helper callee.
    arguments: Vec<StateValue>,
    /// Peer SSA store for folding direct calls to pure state helpers.
    callees: Option<&'a dyn SsaStore<T>>,
    /// Current callee nesting depth.
    call_depth: usize,
    /// Machine semantics for constant evaluation.
    machine: Machine,
}

impl<'a, T: Target> StateFolder<'a, T> {
    /// Creates a folder over `ssa` using `machine`.
    #[must_use]
    pub fn new(ssa: &'a SsaFunction<T>, machine: Machine) -> Self {
        Self {
            ssa,
            memo: FxHashMap::default(),
            bindings: [None, None],
            arguments: Vec::new(),
            callees: None,
            call_depth: 0,
            machine,
        }
    }

    /// Creates a folder that may also fold pure direct calls via `callees`.
    #[must_use]
    pub fn with_callees(
        ssa: &'a SsaFunction<T>,
        machine: Machine,
        callees: &'a dyn SsaStore<T>,
    ) -> Self {
        Self {
            callees: Some(callees),
            ..Self::new(ssa, machine)
        }
    }

    /// Evaluates a direct call to `method` with concrete `arguments` when the
    /// callee's body is available and depends solely on its arguments.
    fn fold_call(&self, method: &T::MethodRef, arguments: Vec<StateValue>) -> Option<StateValue> {
        if self.call_depth >= MAX_CALL_DEPTH {
            return None;
        }
        let callee = self.callees?.clone_ssa(method)?;
        if !Self::depends_only_on_arguments(&callee) {
            return None;
        }

        // Require a single value-returning exit so the result is path-independent.
        let mut returned = None;
        for (_, _, instr) in callee.iter_instructions() {
            if let SsaOp::Return {
                value: Some(value), ..
            } = instr.op()
                && returned.replace(*value).is_some()
            {
                return None;
            }
        }
        let returned = returned?;

        let mut inner = StateFolder {
            ssa: &callee,
            memo: FxHashMap::default(),
            bindings: [None, None],
            arguments,
            callees: self.callees,
            call_depth: self.call_depth.saturating_add(1),
            machine: self.machine,
        };
        inner.fold_at(returned, 0)
    }

    /// Returns whether `callee` computes its return value purely from its
    /// arguments without side effects, memory reads, or control-flow merges.
    fn depends_only_on_arguments(callee: &SsaFunction<T>) -> bool {
        callee.blocks().iter().all(|block| {
            block.phi_nodes().is_empty()
                && block.instructions().iter().all(|instr| {
                    is_computed(instr.op())
                        || matches!(
                            instr.op(),
                            SsaOp::Const { .. }
                                | SsaOp::Copy { .. }
                                | SsaOp::LoadArg { .. }
                                | SsaOp::Nop
                                | SsaOp::Jump { .. }
                                | SsaOp::Return { .. }
                        )
                })
        })
    }

    /// Folds `var` to an `i64` constant under no pinnings.
    #[cfg(test)]
    pub fn fold(&mut self, var: SsaVarId) -> Option<i64> {
        self.fold_value(var).map(|v| v.value)
    }

    /// Folds `var`, retaining its width and signedness.
    pub fn fold_value(&mut self, var: SsaVarId) -> Option<StateValue> {
        self.bindings = [None, None];
        self.fold_at(var, 0)
    }

    /// Folds `var` under explicit variable pinnings.
    pub fn fold_bound(&mut self, var: SsaVarId, bindings: Bindings) -> Option<StateValue> {
        self.bindings = bindings;
        self.fold_at(var, 0)
    }

    /// Folds `var` with `state_var` pinned to `state`.
    pub fn fold_with(
        &mut self,
        var: SsaVarId,
        state_var: SsaVarId,
        state: StateValue,
    ) -> Option<StateValue> {
        self.bindings = [Some((state_var, state)), None];
        self.fold_at(var, 0)
    }

    /// Recursive memoized fold bounded by [`MAX_FOLD_DEPTH`].
    fn fold_at(&mut self, var: SsaVarId, depth: usize) -> Option<StateValue> {
        if depth > MAX_FOLD_DEPTH {
            return None;
        }
        let key = (self.bindings, var);
        if let Some(&cached) = self.memo.get(&key) {
            return cached;
        }
        // Seed as non-constant before recursing so cycles terminate immediately.
        self.memo.insert(key, None);

        let result = match self.classify(var) {
            Folded::Value(v) => Some(v),
            Folded::Forward(src) => self.fold_at(src, depth.saturating_add(1)),
            Folded::Computed(op) => {
                let ptr_size = self.machine.ptr_size;
                let mut operands: SmallVec<[(SsaVarId, ConstValue<T>); 4]> = SmallVec::new();
                let mut ok = true;
                for used in op.uses() {
                    if let Some(value) = self.fold_at(used, depth.saturating_add(1)) {
                        operands.push((used, value.to_const(ptr_size)));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let lookup = |operand_var: SsaVarId| {
                        operands
                            .iter()
                            .find(|(id, _)| *id == operand_var)
                            .map(|(_, value)| value.clone())
                    };
                    self.machine
                        .evaluate(
                            op,
                            op.dest().and_then(|dest| self.ssa.bit_width(dest)),
                            lookup,
                        )
                        .as_ref()
                        .and_then(|value| StateValue::from_const(value, ptr_size))
                } else {
                    None
                }
            }
            Folded::Call(method, args) => {
                let mut values = Vec::with_capacity(args.len());
                let mut ok = true;
                for &arg in args {
                    if let Some(value) = self.fold_at(arg, depth.saturating_add(1)) {
                        values.push(value);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.fold_call(method, values)
                } else {
                    None
                }
            }
            Folded::Opaque => None,
        };

        self.memo.insert(key, result);
        result
    }

    /// Follows copies from `var` to the underlying variable.
    fn copy_root(&self, var: SsaVarId) -> SsaVarId {
        let mut current = var;
        for _ in 0..MAX_FOLD_DEPTH {
            match self.classify(current) {
                Folded::Forward(src) => current = src,
                _ => break,
            }
        }
        current
    }

    /// Classifies `var`'s defining operation through the guarded
    /// [`SsaFunction::recorded_definition`] lookup.
    fn classify(&self, var: SsaVarId) -> Folded<'a, T> {
        for pinned in self.bindings.iter().flatten() {
            if pinned.0 == var {
                return Folded::Value(pinned.1);
            }
        }
        if !self.arguments.is_empty()
            && let Some(variable) = self.ssa.variable(var)
            && let VariableOrigin::Argument(index) = variable.origin()
            && let Some(&value) = self.arguments.get(usize::from(index))
        {
            return Folded::Value(value);
        }

        let Some(def) = self.ssa.recorded_definition(var) else {
            return Folded::Opaque;
        };
        let op = def.instruction().op();

        match op {
            SsaOp::Const { value, .. } => StateValue::from_const(value, self.machine.ptr_size)
                .map_or(Folded::Opaque, Folded::Value),
            SsaOp::Copy { src, .. } => Folded::Forward(*src),
            SsaOp::Call(call) => call
                .callee
                .direct()
                .map_or(Folded::Opaque, |method| Folded::Call(method, &call.args)),
            SsaOp::LoadArg { arg_index, .. } => self
                .arguments
                .get(usize::from(*arg_index))
                .map_or(Folded::Opaque, |&value| Folded::Value(value)),
            op if is_computed(op) => Folded::Computed(op),
            _ => Folded::Opaque,
        }
    }
}

/// Finds the shallowest phi that `value` depends on via BFS over its defining
/// expression.
fn dependency_phi<'s, T: Target>(
    ssa: &'s SsaFunction<T>,
    folder: &StateFolder<'_, T>,
    value: SsaVarId,
) -> Option<(usize, &'s PhiNode)> {
    let mut frontier = vec![value];
    let mut seen = VarSet::new(ssa.var_id_bound());

    for _ in 0..MAX_FOLD_DEPTH {
        let mut next = Vec::new();
        for var in frontier.drain(..) {
            if !seen.insert(var) {
                continue;
            }
            if let Some(found) = ssa.find_phi_defining(var) {
                return Some(found);
            }
            match folder.classify(var) {
                Folded::Forward(src) => next.push(src),
                Folded::Computed(op) => next.extend(op.uses()),
                Folded::Call(_, args) => next.extend(args.iter().copied()),
                Folded::Value(_) | Folded::Opaque => {}
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    None
}

/// Returns whether every block on the unconditional jump chain from `start` to
/// `end` performs only state plumbing whose results stay inside the chain or
/// the dispatcher.
fn pure_chain_between<T: Target>(
    ssa: &SsaFunction<T>,
    start: usize,
    end: usize,
    non_state: &VarSet,
) -> bool {
    let mut chain: SmallVec<[usize; MAX_CHAIN_LEN]> = SmallVec::new();
    let mut current = start;

    for _ in 0..MAX_CHAIN_LEN {
        if current == end {
            return chain
                .iter()
                .all(|&block| defs_stay_within(ssa, block, &chain, end));
        }
        let Some(block) = ssa.block(current) else {
            return false;
        };
        let Some((terminator, body)) = block.instructions().split_last() else {
            return false;
        };
        if !body.iter().all(|instr| is_skippable(instr, non_state)) {
            return false;
        }
        match terminator.op() {
            SsaOp::Jump { target } => {
                if chain.contains(&current) {
                    return false;
                }
                chain.push(current);
                current = *target;
            }
            _ => return false,
        }
    }
    false
}

/// Returns whether `instr` produces only state-machinery values (or is a pure
/// stack discard / nop) and can therefore be skipped along with its block.
fn is_skippable<T: Target>(instr: &SsaInstruction<T>, non_state: &VarSet) -> bool {
    let mut defs = instr.op().defs();
    match defs.next() {
        Some(first) => {
            instr.is_pure()
                && !non_state.contains(first)
                && defs.all(|def| !non_state.contains(def))
        }
        None => matches!(instr.op(), SsaOp::Nop | SsaOp::Pop { .. }),
    }
}

/// Returns whether every value defined in `block` is read only inside `chain`
/// or `end`.
fn defs_stay_within<T: Target>(
    ssa: &SsaFunction<T>,
    block: usize,
    chain: &[usize],
    end: usize,
) -> bool {
    let Some(ssa_block) = ssa.block(block) else {
        return false;
    };
    ssa_block
        .instructions()
        .iter()
        .flat_map(|instr| instr.op().defs())
        .all(|def| {
            ssa.variable(def).is_none_or(|variable| {
                variable
                    .uses()
                    .iter()
                    .all(|site| site.block() == end || chain.contains(&site.block()))
            })
        })
}

/// Finds the phi at `dispatcher.block` carrying the raw state value.
fn state_phi_at<'s, T: Target>(
    ssa: &'s SsaFunction<T>,
    dispatcher: &Dispatcher,
    folder: &StateFolder<'_, T>,
) -> Option<&'s PhiNode> {
    let block = ssa.block(dispatcher.block)?;
    if let Some(state) = dispatcher.state_phi
        && let Some(phi) = block.phi_nodes().iter().find(|p| p.result() == state)
    {
        return Some(phi);
    }
    if let Some(phi) = block
        .phi_nodes()
        .iter()
        .find(|p| p.result() == dispatcher.switch_var)
    {
        return Some(phi);
    }

    let mut frontier = vec![dispatcher.switch_var];
    let mut seen = VarSet::new(ssa.var_id_bound());
    for _ in 0..MAX_FOLD_DEPTH {
        let mut next = Vec::new();
        for var in frontier.drain(..) {
            if !seen.insert(var) {
                continue;
            }
            if let Some(phi) = block.phi_nodes().iter().find(|p| p.result() == var) {
                return Some(phi);
            }
            match folder.classify(var) {
                Folded::Forward(src) => next.push(src),
                Folded::Computed(op) => next.extend(op.uses()),
                Folded::Call(_, args) => next.extend(args.iter().copied()),
                Folded::Value(_) | Folded::Opaque => {}
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    None
}

/// Definition site used for reverse reachability of non-state values.
#[derive(Clone, Copy)]
enum DefLoc {
    /// Defined by phi at `(block, phi_idx)`.
    Phi(usize, usize),
    /// Defined by instruction at `(block, instr_idx)`.
    Instruction(usize, usize),
}

/// Computes the set of values used by real program behaviour (anything outside
/// `dispatcher_block` that is not pure state machinery).
///
/// The complement of this set is the greatest fixed point of state-only values:
/// variables read only by the dispatcher itself or by pure instructions feeding
/// only state-only values. Computed in O(V + E) via backward reachability from
/// non-machinery roots.
fn non_state_values<T: Target>(ssa: &SsaFunction<T>, dispatcher_block: usize) -> VarSet {
    let mut non_state = VarSet::new(ssa.var_id_bound());
    let mut worklist: Vec<SsaVarId> = Vec::new();
    let mut defs: FxHashMap<SsaVarId, DefLoc> = FxHashMap::default();

    let mark = |var: SsaVarId, non_state: &mut VarSet, worklist: &mut Vec<SsaVarId>| {
        if non_state.insert(var) {
            worklist.push(var);
        }
    };

    for (block_idx, block) in ssa.iter_blocks() {
        if block_idx == dispatcher_block {
            continue;
        }
        for (phi_idx, phi) in block.phi_nodes().iter().enumerate() {
            defs.insert(phi.result(), DefLoc::Phi(block_idx, phi_idx));
        }
        for (instr_idx, instr) in block.instructions().iter().enumerate() {
            let mut has_def = false;
            for def in instr.op().defs() {
                has_def = true;
                defs.insert(def, DefLoc::Instruction(block_idx, instr_idx));
            }
            let is_discard = matches!(instr.op(), SsaOp::Nop | SsaOp::Pop { .. });
            // Any impure instruction (terminators, calls, stores, throws) or
            // non-discard defless instruction is real program behaviour.
            if !instr.is_pure() || (!has_def && !is_discard) {
                for def in instr.op().defs() {
                    non_state.insert(def);
                }
                for used in instr.op().uses() {
                    mark(used, &mut non_state, &mut worklist);
                }
            }
        }
    }

    while let Some(var) = worklist.pop() {
        let Some(&loc) = defs.get(&var) else {
            continue;
        };
        match loc {
            DefLoc::Phi(block_idx, phi_idx) => {
                if let Some(phi) = ssa
                    .block(block_idx)
                    .and_then(|block| block.phi_nodes().get(phi_idx))
                {
                    for operand in phi.operands() {
                        mark(operand.value(), &mut non_state, &mut worklist);
                    }
                }
            }
            DefLoc::Instruction(block_idx, instr_idx) => {
                if let Some(instr) = ssa
                    .block(block_idx)
                    .and_then(|block| block.instruction(instr_idx))
                {
                    for used in instr.op().uses() {
                        mark(used, &mut non_state, &mut worklist);
                    }
                }
            }
        }
    }

    non_state
}

/// Returns whether `dispatcher_block` computes nothing read by real program
/// behaviour outside the state machine.
fn dispatcher_is_transparent<T: Target>(
    ssa: &SsaFunction<T>,
    dispatcher_block: usize,
    non_state: &VarSet,
) -> bool {
    let Some(block) = ssa.block(dispatcher_block) else {
        return false;
    };
    let Some((_terminator, body)) = block.instructions().split_last() else {
        return false;
    };
    body.iter()
        .flat_map(|instr| instr.op().defs())
        .all(|def| !non_state.contains(def))
}

/// Computes blocks reachable from `start` without entering `stop`, up to
/// `budget` blocks.
fn region_from<T: Target>(
    ssa: &SsaFunction<T>,
    start: usize,
    stop: usize,
    budget: usize,
) -> BitSet {
    let mut seen = BitSet::new(ssa.block_count());
    if start == stop || start >= ssa.block_count() {
        return seen;
    }
    let mut frontier = vec![start];
    let mut visited_count = 0usize;
    while let Some(current) = frontier.pop() {
        if current == stop || current >= ssa.block_count() || !seen.insert(current) {
            continue;
        }
        visited_count = visited_count.saturating_add(1);
        if visited_count > budget {
            break;
        }
        if let Some(op) = ssa.block(current).and_then(|b| b.control_terminator()) {
            frontier.extend(op.successors());
        }
    }
    seen
}

/// Borrowed state for resolving operands of state merge points above a
/// dispatcher.
struct MergeResolver<'a, 'f, T: Target> {
    /// Function being read.
    ssa: &'a SsaFunction<T>,
    /// Dispatch table for the current dispatcher.
    table: &'a DispatchTable,
    /// Constant folder.
    folder: &'f mut StateFolder<'a, T>,
    /// Dispatcher block index.
    dispatcher_block: usize,
    /// Values used by real program behaviour.
    non_state: &'a VarSet,
    /// Visited merge blocks to avoid re-entering cycles.
    visited: BitSet,
    /// Resolved edges collected so far.
    rewires: Vec<Rewire>,
    /// Concrete states observed, used to seed propagation.
    states: Vec<StateValue>,
    /// Dispatcher predecessors whose edge has not yet resolved.
    unresolved: BTreeSet<usize>,
    /// Diagnostic failure counts.
    reasons: UnresolvedReasons,
}

impl<'a, 'f, T: Target> MergeResolver<'a, 'f, T> {
    /// Resolves every operand of `phi` at `merge_block`.
    ///
    /// Failures are attributed to `root` (the dispatcher edge the merge feeds).
    fn resolve(
        &mut self,
        merge_block: usize,
        phi: &PhiNode,
        depth: usize,
        root: Option<usize>,
        outer: Option<(SsaVarId, StateValue)>,
    ) {
        if merge_block >= self.visited.len() || !self.visited.insert(merge_block) {
            return;
        }

        let operands: Vec<(usize, SsaVarId)> = phi
            .operands()
            .iter()
            .map(|op| (op.predecessor(), op.value()))
            .collect();

        for (pred, value) in operands {
            let blame = root.unwrap_or(pred);

            if let Some(state) = self.folder.fold_bound(value, [outer, None]) {
                if let Some(dispatch) = self.table.lookup(self.folder, state) {
                    self.states.push(state);
                    self.rewires.push(Rewire {
                        from: pred,
                        old: merge_block,
                        new: dispatch.target,
                        state: state.value,
                        exit: dispatch.exit,
                    });
                } else {
                    self.unresolved.insert(blame);
                    self.reasons.no_target = self.reasons.no_target.saturating_add(1);
                }
                continue;
            }

            let Some((inner_block, inner_phi)) = dependency_phi(self.ssa, self.folder, value)
            else {
                self.unresolved.insert(blame);
                self.reasons.not_constant = self.reasons.not_constant.saturating_add(1);
                continue;
            };
            if depth >= MAX_MERGE_DEPTH
                || inner_block == merge_block
                || !pure_chain_between(self.ssa, inner_block, self.dispatcher_block, self.non_state)
            {
                self.unresolved.insert(blame);
                self.reasons.impure_chain = self.reasons.impure_chain.saturating_add(1);
                continue;
            }

            // When `value` forwards `inner_phi` directly through copies,
            // recurse so multi-level merge chains resolve cleanly up to
            // `MAX_MERGE_DEPTH`.
            if self.folder.copy_root(value) == inner_phi.result() {
                self.resolve(
                    inner_block,
                    inner_phi,
                    depth.saturating_add(1),
                    Some(blame),
                    outer,
                );
                continue;
            }

            // Otherwise `value` computes an encoding over `inner_phi`:
            // case-split each predecessor branch through the encoding.
            let inner_operands: Vec<(usize, SsaVarId)> = inner_phi
                .operands()
                .iter()
                .map(|op| (op.predecessor(), op.value()))
                .collect();
            let phi_result = inner_phi.result();
            let mut split_any = false;

            for (source, operand) in inner_operands {
                let Some(branch) = self.folder.fold_bound(operand, [outer, None]) else {
                    continue;
                };
                let Some(state) = self
                    .folder
                    .fold_bound(value, [outer, Some((phi_result, branch))])
                else {
                    continue;
                };
                let Some(dispatch) = self.table.lookup(self.folder, state) else {
                    continue;
                };
                self.states.push(state);
                self.rewires.push(Rewire {
                    from: source,
                    old: inner_block,
                    new: dispatch.target,
                    state: state.value,
                    exit: dispatch.exit,
                });
                split_any = true;
            }

            if !split_any {
                self.unresolved.insert(blame);
                self.reasons.not_constant = self.reasons.not_constant.saturating_add(1);
            }
        }
    }
}

/// Resolves every edge feeding `dispatcher` to its target block.
///
/// Pure read of `ssa`; [`crate::passes::unflattening::rewire::apply_rewires`]
/// performs the mutation.
pub fn resolve_dispatch_edges<T: Target>(
    ssa: &SsaFunction<T>,
    dispatcher: &Dispatcher,
    machine: Machine,
    callees: Option<&dyn SsaStore<T>>,
    interrupt: Option<&dyn Interrupt>,
) -> (Vec<Rewire>, ResolutionStats) {
    let mut folder = match callees {
        Some(callees) => StateFolder::with_callees(ssa, machine, callees),
        None => StateFolder::new(ssa, machine),
    };
    let mut stats = ResolutionStats::default();

    let Some(phi) = state_phi_at(ssa, dispatcher, &folder) else {
        stats.unresolved = SsaCfg::from_ssa(ssa)
            .block_predecessors(dispatcher.block)
            .len();
        return (Vec::new(), stats);
    };

    let non_state = non_state_values(ssa, dispatcher.block);
    let table = DispatchTable::build(ssa, dispatcher, phi.result(), &mut folder, interrupt);
    stats.overflow_entries = table.overflow_len();
    stats.table_size = table.len();

    // Pass one: read constant and merged states directly out of the phi graph.
    let (mut rewires, states, mut unresolved, reasons) = {
        let mut resolver = MergeResolver {
            ssa,
            table: &table,
            folder: &mut folder,
            dispatcher_block: dispatcher.block,
            non_state: &non_state,
            visited: BitSet::new(ssa.block_count()),
            rewires: Vec::new(),
            states: Vec::new(),
            unresolved: BTreeSet::new(),
            reasons: UnresolvedReasons::default(),
        };
        resolver.resolve(dispatcher.block, phi, 0, None, None);
        (
            resolver.rewires,
            resolver.states,
            resolver.unresolved,
            resolver.reasons,
        )
    };
    stats.reasons = reasons;

    // Pass two: propagate concrete states through state-dependent encodings.
    if !unresolved.is_empty() {
        let (recovered, covered) = propagate_states(
            ssa,
            &table,
            dispatcher,
            phi,
            &mut folder,
            &states,
            &non_state,
            interrupt,
        );
        for pred in covered {
            unresolved.remove(&pred);
        }
        rewires.extend(recovered);
    }

    let rewires = drop_conflicts(rewires, &mut stats);
    stats.unresolved = unresolved.len();

    // A dispatcher that decodes non-state values in its own body may only be
    // bypassed wholesale: leaving any edge routed through it leaves surviving
    // paths dependent on its body definitions.
    if stats.unresolved > 0 && !dispatcher_is_transparent(ssa, dispatcher.block, &non_state) {
        log::debug!(
            "CFF resolve b{}: {} edge(s) unresolved and the dispatcher decodes state \
             in its body, so none are rewired",
            dispatcher.block,
            stats.unresolved
        );
        stats.resolved = 0;
        return (Vec::new(), stats);
    }

    stats.resolved = rewires.len();
    (rewires, stats)
}

/// Resolves state-dependent encodings by propagating concrete states through
/// the dispatcher's case regions.
#[allow(clippy::too_many_arguments)]
fn propagate_states<T: Target>(
    ssa: &SsaFunction<T>,
    table: &DispatchTable,
    dispatcher: &Dispatcher,
    phi: &PhiNode,
    folder: &mut StateFolder<'_, T>,
    seeds: &[StateValue],
    non_state: &VarSet,
    interrupt: Option<&dyn Interrupt>,
) -> (Vec<Rewire>, BTreeSet<usize>) {
    let state_var = phi.result();
    let state_width = ssa.bit_width(state_var).unwrap_or(32);
    let state_signed = ssa
        .variable(state_var)
        .is_none_or(|v| T::is_signed(v.var_type()));
    let operands: Vec<(usize, SsaVarId)> = phi
        .operands()
        .iter()
        .map(|op| (op.predecessor(), op.value()))
        .collect();

    let mut worklist: Vec<StateValue> = seeds.to_vec();
    if let Some(initial) = dispatcher.initial_state {
        worklist.push(StateValue::new(initial, state_width, state_signed));
    }
    for &(_, value) in &operands {
        if let Some(state) = folder.fold_value(value) {
            worklist.push(state);
        }
    }

    let mut merged: Vec<Rewire> = Vec::new();
    let mut covered: BTreeSet<usize> = BTreeSet::new();
    let mut reaching: BTreeMap<usize, BTreeSet<u64>> = BTreeMap::new();
    let mut outcome: BTreeMap<(usize, u64), StateValue> = BTreeMap::new();
    let mut seen: BTreeSet<u64> = BTreeSet::new();

    while let Some(state) = worklist.pop() {
        if interrupt.is_some_and(Interrupt::interrupted) {
            break;
        }
        let state_bits = state.bits_at(state_width);
        if seen.len() >= MAX_PROPAGATED_STATES || !seen.insert(state_bits) {
            continue;
        }
        let Some(Dispatch { target, .. }) = table.lookup(folder, state) else {
            continue;
        };

        let region = region_from(ssa, target, dispatcher.block, MAX_REGION);

        for &(pred, value) in &operands {
            if pred >= region.len() || !region.contains(pred) {
                continue;
            }
            reaching.entry(pred).or_default().insert(state_bits);
            if let Some(next) = folder.fold_with(value, state_var, state) {
                outcome.insert((pred, state_bits), next);
                worklist.push(next);
                continue;
            }

            let Some((inner_block, inner_phi)) = dependency_phi(ssa, folder, value) else {
                continue;
            };
            if inner_block == dispatcher.block
                || !pure_chain_between(ssa, inner_block, dispatcher.block, non_state)
            {
                continue;
            }
            let inner: Vec<(usize, SsaVarId)> = inner_phi
                .operands()
                .iter()
                .map(|op| (op.predecessor(), op.value()))
                .collect();
            let phi_result = inner_phi.result();
            let pinned = Some((state_var, state));
            for (source, operand) in inner {
                let Some(branch) = folder.fold_bound(operand, [pinned, None]) else {
                    continue;
                };
                let Some(next) = folder.fold_bound(value, [pinned, Some((phi_result, branch))])
                else {
                    continue;
                };
                let Some(dispatch) = table.lookup(folder, next) else {
                    continue;
                };
                merged.push(Rewire {
                    from: source,
                    old: inner_block,
                    new: dispatch.target,
                    state: next.value,
                    exit: dispatch.exit,
                });
                covered.insert(pred);
                worklist.push(next);
            }
        }
    }

    let mut rewires: Vec<Rewire> = merged;
    for (pred, states) in reaching {
        for state_bits in states {
            let Some(&next) = outcome.get(&(pred, state_bits)) else {
                continue;
            };
            let Some(dispatch) = table.lookup(folder, next) else {
                continue;
            };
            covered.insert(pred);
            rewires.push(Rewire {
                from: pred,
                old: dispatcher.block,
                new: dispatch.target,
                state: next.value,
                exit: dispatch.exit,
            });
        }
    }

    (rewires, covered)
}

/// Combines rewires across all dispatchers in a function and drops conflicts.
#[must_use]
pub fn merge_rewires(per_dispatcher: Vec<Vec<Rewire>>) -> (Vec<Rewire>, usize) {
    let mut stats = ResolutionStats::default();
    let combined: Vec<Rewire> = per_dispatcher.into_iter().flatten().collect();
    let merged = drop_conflicts(combined, &mut stats);
    (merged, stats.conflicts)
}

/// Drops rewires that disagree about where an edge `(from, old)` should go.
fn drop_conflicts(rewires: Vec<Rewire>, stats: &mut ResolutionStats) -> Vec<Rewire> {
    let mut chosen: BTreeMap<(usize, usize), Rewire> = BTreeMap::new();
    let mut conflicted: BTreeSet<(usize, usize)> = BTreeSet::new();

    for rewire in rewires {
        let key = (rewire.from, rewire.old);
        match chosen.get(&key) {
            Some(existing) if existing.new != rewire.new => {
                conflicted.insert(key);
            }
            Some(_) => {}
            None => {
                chosen.insert(key, rewire);
            }
        }
    }

    for key in &conflicted {
        chosen.remove(key);
        stats.conflicts = stats.conflicts.saturating_add(1);
        stats.unresolved = stats.unresolved.saturating_add(1);
    }

    chosen.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::context::AnalysisContext,
        events::NullListener,
        ir::{block::SsaBlock, ops::AccessQualifiers, phi::PhiOperand, variable::DefSite},
        passes::unflattening::rewire::apply_rewires,
        scheduling::PassEnv,
        testing::{MACHINE, MockTarget, MockType},
    };

    fn define(
        ssa: &mut SsaFunction<MockTarget>,
        block: usize,
        var_type: MockType,
        make: impl FnOnce(SsaVarId) -> SsaOp<MockTarget>,
    ) -> SsaVarId {
        let index = ssa.block(block).map_or(0, |b| b.instructions().len());
        let var = ssa.create_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(block, index),
            var_type,
        );
        let op = make(var);
        if let Some(b) = ssa.block_mut(block) {
            b.add_instruction(SsaInstruction::synthetic(op));
        }
        var
    }

    fn constant_i32(ssa: &mut SsaFunction<MockTarget>, block: usize, value: i32) -> SsaVarId {
        define(ssa, block, MockType::I32, |dest| SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        })
    }

    fn terminate(ssa: &mut SsaFunction<MockTarget>, block: usize, op: SsaOp<MockTarget>) {
        if let Some(b) = ssa.block_mut(block) {
            b.add_instruction(SsaInstruction::synthetic(op));
        }
    }

    fn constant_state_cff() -> (SsaFunction<MockTarget>, Dispatcher) {
        let mut ssa = SsaFunction::new(0, 0);
        for index in 0..5 {
            ssa.add_block(SsaBlock::new(index));
        }

        let entry_state = constant_i32(&mut ssa, 0, 1);
        terminate(&mut ssa, 0, SsaOp::Jump { target: 2 });

        let case3_state = constant_i32(&mut ssa, 3, 0);
        terminate(&mut ssa, 3, SsaOp::Jump { target: 2 });

        let state = ssa.create_variable(VariableOrigin::Phi, 1, DefSite::phi(2), MockType::I32);
        let mut phi = PhiNode::new(state, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(entry_state, 0));
        phi.add_operand(PhiOperand::new(case3_state, 3));
        if let Some(block) = ssa.block_mut(2) {
            block.add_phi(phi);
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Switch {
                value: state,
                cases: SwitchCases::dense(vec![4, 3]),
                default: 1,
            }));
        }

        terminate(&mut ssa, 4, SsaOp::returns(None));
        terminate(&mut ssa, 1, SsaOp::returns(None));
        ssa.recompute_uses();

        let dispatcher =
            Dispatcher::new(2, state, SwitchCases::dense(vec![4, 3]), 1).with_state_phi(state);
        (ssa, dispatcher)
    }

    #[test]
    fn folds_arithmetic_at_32_bit_width() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        ssa.add_block(SsaBlock::new(0));

        let left = constant_i32(&mut ssa, 0, 1_975_223_132);
        let right = constant_i32(&mut ssa, 0, 3);
        let product = define(&mut ssa, 0, MockType::I32, |dest| SsaOp::Mul {
            dest,
            left,
            right,
            flags: None,
        });

        let mut folder = StateFolder::new(&ssa, MACHINE);
        assert_eq!(folder.fold(product), Some(1_630_702_100));
    }

    #[test]
    fn folds_arithmetic_at_16_bit_width() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        ssa.add_block(SsaBlock::new(0));

        let left = define(&mut ssa, 0, MockType::I16, |dest| SsaOp::Const {
            dest,
            value: ConstValue::I16(20_000),
        });
        let right = define(&mut ssa, 0, MockType::I16, |dest| SsaOp::Const {
            dest,
            value: ConstValue::I16(3),
        });
        let product = define(&mut ssa, 0, MockType::I16, |dest| SsaOp::Mul {
            dest,
            left,
            right,
            flags: None,
        });

        let mut folder = StateFolder::new(&ssa, MACHINE);
        assert_eq!(
            folder.fold_value(product),
            Some(StateValue::new(
                i64::from(20_000i16.wrapping_mul(3)),
                16,
                true
            ))
        );
    }

    #[test]
    fn a_narrowing_conversion_truncates_the_state() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        ssa.add_block(SsaBlock::new(0));
        let wide = constant_i32(&mut ssa, 0, 0x1234);
        let byte = define(&mut ssa, 0, MockType::U8, |dest| SsaOp::IntConv {
            dest,
            operand: wide,
            target: MockType::U8,
            overflow_check: false,
            unsigned: false,
        });

        assert_eq!(StateFolder::new(&ssa, MACHINE).fold(byte), Some(0x34));
    }

    #[test]
    fn widening_an_int32_to_uint64_zero_extends_it() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        ssa.add_block(SsaBlock::new(0));
        let minus_one = constant_i32(&mut ssa, 0, -1);
        let widened = define(&mut ssa, 0, MockType::U64, |dest| SsaOp::IntConv {
            dest,
            operand: minus_one,
            target: MockType::U64,
            overflow_check: false,
            unsigned: true,
        });

        assert_eq!(
            StateFolder::new(&ssa, MACHINE).fold_value(widened),
            Some(StateValue::new(0xFFFF_FFFF, 64, false))
        );
    }

    #[test]
    fn a_division_that_throws_is_no_state() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        ssa.add_block(SsaBlock::new(0));
        let min = constant_i32(&mut ssa, 0, i32::MIN);
        let minus_one = constant_i32(&mut ssa, 0, -1);
        let quotient = define(&mut ssa, 0, MockType::I32, |dest| SsaOp::Div {
            dest,
            left: min,
            right: minus_one,
            unsigned: false,
            flags: None,
        });

        assert_eq!(StateFolder::new(&ssa, MACHINE).fold(quotient), None);
    }

    #[test]
    fn folds_through_copy_chains() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        ssa.add_block(SsaBlock::new(0));

        let base = constant_i32(&mut ssa, 0, 42);
        let first = define(&mut ssa, 0, MockType::I32, |dest| SsaOp::Copy {
            dest,
            src: base,
        });
        let second = define(&mut ssa, 0, MockType::I32, |dest| SsaOp::Copy {
            dest,
            src: first,
        });

        let mut folder = StateFolder::new(&ssa, MACHINE);
        assert_eq!(folder.fold(second), Some(42));
        assert_eq!(folder.copy_root(second), base);
    }

    #[test]
    fn dispatch_table_reads_the_overflow_chain() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        for index in 0..10 {
            ssa.add_block(SsaBlock::new(index));
        }
        for index in [2, 9] {
            terminate(&mut ssa, index, SsaOp::returns(None));
        }

        let state =
            ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::entry(), MockType::I32);
        let probe = constant_i32(&mut ssa, 0, 700);
        terminate(
            &mut ssa,
            0,
            SsaOp::BranchCmp {
                left: state,
                right: probe,
                cmp: CmpKind::Eq,
                unsigned: false,
                true_target: 2,
                false_target: 3,
            },
        );
        terminate(&mut ssa, 3, SsaOp::returns(None));

        let dispatcher = Dispatcher::new(1, state, SwitchCases::dense(vec![9]), 0);
        let mut folder = StateFolder::new(&ssa, MACHINE);
        let table = DispatchTable::build(&ssa, &dispatcher, state, &mut folder, None);

        assert_eq!(table.overflow_len(), 1);
        assert_eq!(
            table.lookup(&mut folder, StateValue::new(700, 32, true)),
            Some(Dispatch { target: 2, exit: 0 })
        );
        assert_eq!(
            table.lookup(&mut folder, StateValue::new(0, 32, true)),
            Some(Dispatch { target: 9, exit: 1 })
        );
        assert_eq!(
            table.lookup(&mut folder, StateValue::new(123, 32, true)),
            Some(Dispatch { target: 3, exit: 0 })
        );
    }

    #[test]
    fn default_block_testing_unrelated_variable_is_not_an_overflow_link() {
        let mut ssa = SsaFunction::<MockTarget>::new(1, 1);
        for index in 0..5 {
            ssa.add_block(SsaBlock::new(index));
        }
        for index in [2, 3, 4] {
            terminate(&mut ssa, index, SsaOp::returns(None));
        }

        let user_arg = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let state =
            ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::entry(), MockType::I32);
        let probe = constant_i32(&mut ssa, 0, 99);
        // Default block tests `user_arg == 99`, NOT `state == 99`.
        terminate(
            &mut ssa,
            0,
            SsaOp::BranchCmp {
                left: user_arg,
                right: probe,
                cmp: CmpKind::Eq,
                unsigned: false,
                true_target: 2,
                false_target: 3,
            },
        );

        let dispatcher = Dispatcher::new(1, state, SwitchCases::dense(vec![4]), 0);
        let mut folder = StateFolder::new(&ssa, MACHINE);
        let table = DispatchTable::build(&ssa, &dispatcher, state, &mut folder, None);

        assert_eq!(table.overflow_len(), 0);
        // State 99 must fall through to block 0 (where `user_arg == 99` runs),
        // never jump straight to block 2.
        assert_eq!(
            table.lookup(&mut folder, StateValue::new(99, 32, true)),
            Some(Dispatch { target: 0, exit: 1 })
        );
    }

    #[test]
    fn resolves_constant_state_edges() {
        let (ssa, dispatcher) = constant_state_cff();
        let (rewires, stats) = resolve_dispatch_edges(&ssa, &dispatcher, MACHINE, None, None);

        assert_eq!(stats.unresolved, 0);
        assert_eq!(stats.resolved, 2);

        let mut targets: Vec<(usize, usize)> = rewires.iter().map(|r| (r.from, r.new)).collect();
        targets.sort_unstable();
        assert_eq!(targets, vec![(0, 3), (3, 4)]);
    }

    #[test]
    fn applying_rewires_bypasses_the_dispatcher() {
        let (mut ssa, dispatcher) = constant_state_cff();
        let (rewires, _) = resolve_dispatch_edges(&ssa, &dispatcher, MACHINE, None, None);
        let env = PassEnv::<MockTarget>::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));

        assert_eq!(
            apply_rewires(
                &mut ssa,
                &rewires,
                &BTreeSet::from([dispatcher.block]),
                &env
            )
            .ok(),
            Some(2)
        );
        assert!(SsaCfg::from_ssa(&ssa).block_predecessors(2).is_empty());
        assert!(ssa.block(2).is_some_and(|b| b.instructions().is_empty()));
    }

    #[test]
    fn emptied_dispatch_targets_are_not_rewired_into() {
        let (mut ssa, dispatcher) = constant_state_cff();
        if let Some(block) = ssa.block_mut(3) {
            block.clear();
        }

        let (rewires, stats) = resolve_dispatch_edges(&ssa, &dispatcher, MACHINE, None, None);
        assert!(rewires.iter().all(|r| r.new != 3));
        assert_eq!(stats.unresolved, 2);

        let env = PassEnv::<MockTarget>::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));
        let _ = apply_rewires(
            &mut ssa,
            &rewires,
            &BTreeSet::from([dispatcher.block]),
            &env,
        );

        for rewire in &rewires {
            let successors = ssa
                .block(rewire.from)
                .and_then(|b| b.control_terminator())
                .map(SsaOp::successors)
                .unwrap_or_default();
            assert!(!successors.contains(&3));
        }
    }

    #[test]
    fn conflicting_edges_are_dropped() {
        let mut stats = ResolutionStats::default();
        let kept = drop_conflicts(
            vec![
                Rewire {
                    from: 5,
                    old: 2,
                    new: 7,
                    state: 1,
                    exit: 2,
                },
                Rewire {
                    from: 5,
                    old: 2,
                    new: 9,
                    state: 2,
                    exit: 2,
                },
                Rewire {
                    from: 6,
                    old: 2,
                    new: 7,
                    state: 1,
                    exit: 2,
                },
            ],
            &mut stats,
        );

        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].from, 6);
        assert_eq!(stats.conflicts, 1);
    }

    #[test]
    fn unresolved_edges_leave_the_dispatcher_in_place() {
        let (mut ssa, dispatcher) = constant_state_cff();
        if let Some(instr) = ssa
            .block_mut(0)
            .and_then(|block| block.instructions_mut().first_mut())
        {
            let dest = instr.op().defs().next().unwrap();
            instr.set_op(SsaOp::LoadStaticField {
                dest,
                field: 1,
                access: AccessQualifiers::FLAT,
            });
        }

        let (rewires, stats) = resolve_dispatch_edges(&ssa, &dispatcher, MACHINE, None, None);
        assert_eq!(stats.unresolved, 1);

        let env = PassEnv::<MockTarget>::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));
        let applied = apply_rewires(
            &mut ssa,
            &rewires,
            &BTreeSet::from([dispatcher.block]),
            &env,
        );
        assert!(applied.is_ok(), "{applied:?}\n{ssa}");
        assert_eq!(SsaCfg::from_ssa(&ssa).block_predecessors(2), [0]);
        assert!(ssa.block(2).is_some_and(|b| !b.instructions().is_empty()));
    }
}

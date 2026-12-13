//! Lightweight concrete single-path SSA stepper.
//!
//! [`ConcreteStepper`] evaluates SSA operations concretely along a single path
//! using the shared [`Machine`] scalar/vector/control kernel and sparse hash
//! storage. It is designed for bounded concrete execution (jump
//! threading path simulation, CFF entry-to-dispatcher stepping, pure callee
//! folding, and differential testing) without carrying symbolic expression
//! trees, speculative memory tables, or undo journals.
//!
//! For full multi-path abstract interpretation with memory, call models, and
//! joins, see [`crate::analysis::execution::StaticExecution`]. For symbolic
//! expression trees used by constraint solvers, see
//! [`crate::analysis::symbolic::SymbolicEvaluator`].

use std::borrow::Cow;

use rustc_hash::FxHashMap;

use crate::{
    PointerSize,
    analysis::consts::{
        Machine, OperandLayout, TypeQueries, comparison_stable,
        scalar::{OperationLayout, nonreturn_terminal},
    },
    ir::{
        evaluation::Evaluation,
        function::SsaFunction,
        integer::IntegerBits,
        ops::{CmpKind, SsaOp},
        value::ConstValue,
        variable::{DefSite, SsaVarId},
    },
    target::Target,
};

/// Result of resolving a block's terminating control-flow instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlFlow {
    /// Control transfers concretely to the named successor block.
    Continue(usize),
    /// Control terminates the function (return, throw, trap, unreachable, etc.).
    Terminal,
    /// The next block cannot be determined from the currently known concrete values.
    Unknown,
}

impl ControlFlow {
    /// Returns the concrete successor block if control continues, otherwise `None`.
    #[must_use]
    pub const fn target(self) -> Option<usize> {
        match self {
            Self::Continue(target) => Some(target),
            Self::Terminal | Self::Unknown => None,
        }
    }
}

/// Trace of blocks visited during bounded concrete execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionTrace {
    /// Sequence of block indices visited in execution order.
    blocks: Vec<usize>,
    /// Whether execution terminated cleanly at a terminal instruction (`Return`, etc.).
    completed: bool,
    /// Whether execution stopped because it reached `max_steps`.
    hit_limit: bool,
}

impl ExecutionTrace {
    /// Returns `true` if execution reached a terminal instruction within the step limit.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.completed
    }

    /// Returns `true` if execution stopped because the step limit was reached.
    #[must_use]
    pub const fn hit_limit(&self) -> bool {
        self.hit_limit
    }

    /// Returns the last block index visited during execution, if any.
    #[must_use]
    pub fn last_block(&self) -> Option<usize> {
        self.blocks.last().copied()
    }

    /// Returns the sequence of block indices visited during execution.
    #[must_use]
    pub fn blocks(&self) -> &[usize] {
        &self.blocks
    }
}

/// Concrete single-path SSA interpreter backed by [`Machine`].
///
/// Tracks concrete [`ConstValue`] bindings (and known [`IntegerBits`] for
/// flag-producing operations) per SSA variable along a single concrete path.
#[derive(Debug)]
pub struct ConcreteStepper<'a, T: Target> {
    ssa: &'a SsaFunction<T>,
    machine: Machine,
    values: FxHashMap<SsaVarId, ConstValue<T>>,
    bits: FxHashMap<SsaVarId, IntegerBits>,
    predecessor: Option<usize>,
    strict_phi: bool,
    execution: Evaluation<()>,
    halted: bool,
}

impl<'a, T: Target> ConcreteStepper<'a, T> {
    /// Creates a new concrete stepper for `ssa` running under `machine`.
    #[must_use]
    pub fn new(ssa: &'a SsaFunction<T>, machine: Machine) -> Self {
        Self {
            ssa,
            machine,
            values: FxHashMap::default(),
            bits: FxHashMap::default(),
            predecessor: None,
            strict_phi: false,
            execution: Evaluation::Value(()),
            halted: false,
        }
    }

    /// Configures strict PHI resolution: when enabled, a PHI resolves only if
    /// `predecessor` is set and matches an operand whose value is concrete.
    #[must_use]
    pub const fn with_strict_phi(mut self, strict: bool) -> Self {
        self.strict_phi = strict;
        self
    }

    /// Binds `var` to a concrete constant value.
    pub fn set_concrete(&mut self, var: SsaVarId, value: ConstValue<T>) {
        if let Some(bits) = self
            .machine
            .constant_integer_bits(&value, OperandLayout::of(self.ssa, var))
        {
            self.bits.insert(var, bits);
        } else {
            self.bits.remove(&var);
        }
        self.values.insert(var, value);
    }

    /// Clears any concrete or partial-bit binding for `var`.
    pub fn set_unknown(&mut self, var: SsaVarId) {
        self.values.remove(&var);
        self.bits.remove(&var);
    }

    /// Returns the known integer bits for `var` at `layout`, falling back to
    /// any concrete constant bound to `var`.
    fn bits_for(&self, var: SsaVarId, layout: OperandLayout) -> Option<IntegerBits> {
        self.bits.get(&var).copied().or_else(|| {
            self.machine
                .constant_integer_bits(self.get_concrete(var)?, layout)
        })
    }

    /// Returns the concrete constant bound to `var`, if known.
    #[must_use]
    pub fn get_concrete(&self, var: SsaVarId) -> Option<&ConstValue<T>> {
        self.values.get(&var)
    }

    /// Returns `true` if `var` currently holds a concrete constant value.
    #[must_use]
    pub fn is_concrete(&self, var: SsaVarId) -> bool {
        self.get_concrete(var).is_some()
    }

    /// Sets the predecessor block index used when evaluating PHI nodes.
    pub fn set_predecessor(&mut self, pred: Option<usize>) {
        self.predecessor = pred;
    }

    /// Returns the execution status recorded so far (`Evaluation::Value(())`,
    /// `Evaluation::Trap(_)`, or `Evaluation::Unsupported`).
    #[must_use]
    pub const fn execution_outcome(&self) -> &Evaluation<()> {
        &self.execution
    }

    /// Evaluates a comparison between two typed constant values.
    #[must_use]
    pub fn evaluate_comparison(
        left: &ConstValue<T>,
        right: &ConstValue<T>,
        cmp: CmpKind,
        unsigned: bool,
        ptr_size: PointerSize,
    ) -> Option<bool> {
        left.relation(right, cmp, unsigned, ptr_size)
    }

    /// Evaluates all PHI nodes at the entry of `block_idx` simultaneously.
    ///
    /// Reading all incoming operands before writing results preserves standard
    /// parallel-copy PHI semantics across loop back-edges.
    pub fn evaluate_phis(&mut self, block_idx: usize) {
        if self.halted {
            return;
        }
        let Some(block) = self.ssa.block(block_idx) else {
            return;
        };
        if block.phi_nodes().is_empty() {
            return;
        }

        let updates: Vec<(SsaVarId, Option<ConstValue<T>>, Option<IntegerBits>)> = block
            .phi_nodes()
            .iter()
            .map(|phi| {
                if let Some(pred) = self.predecessor {
                    let found = phi.operands().iter().find(|op| op.predecessor() == pred);
                    let value = found.and_then(|op| self.get_concrete(op.value()).cloned());
                    let bits = found.and_then(|op| self.bits.get(&op.value()).copied());
                    (phi.result(), value, bits)
                } else if self.strict_phi {
                    (phi.result(), None, None)
                } else {
                    let mut first: Option<&ConstValue<T>> = None;
                    let mut uniform = !phi.operands().is_empty();
                    for op in phi.operands() {
                        match (first, self.get_concrete(op.value())) {
                            (_, None) => {
                                uniform = false;
                                break;
                            }
                            (None, Some(v)) => first = Some(v),
                            (Some(prev), Some(v)) if prev == v => {}
                            (Some(_), Some(_)) => {
                                uniform = false;
                                break;
                            }
                        }
                    }
                    let value = uniform.then(|| first.cloned()).flatten();
                    (phi.result(), value, None)
                }
            })
            .collect();

        for (dest, value, bits) in updates {
            match (value, bits) {
                (Some(v), _) => self.set_concrete(dest, v),
                (None, Some(b)) => {
                    self.values.remove(&dest);
                    self.bits.insert(dest, b);
                }
                (None, None) => self.set_unknown(dest),
            }
        }
    }

    /// Evaluates a single SSA operation concretely and returns its primary
    /// concrete result, if one was computed.
    pub fn evaluate_op(&mut self, op: &SsaOp<T>) -> Option<&ConstValue<T>> {
        let _ = self.evaluate_op_outcome(op);
        op.dest().and_then(|dest| self.get_concrete(dest))
    }

    /// Evaluates a single SSA operation concretely and returns its [`Evaluation`] outcome.
    pub fn evaluate_op_outcome(&mut self, op: &SsaOp<T>) -> Evaluation<Option<ConstValue<T>>> {
        if self.halted {
            return match self.execution {
                Evaluation::Trap(trap) => Evaluation::Trap(trap),
                Evaluation::Unsupported => Evaluation::Unsupported,
                Evaluation::Unknown | Evaluation::Value(()) => Evaluation::Unknown,
            };
        }

        if let Some(outcome) = nonreturn_terminal(op) {
            self.execution = outcome.clone();
            self.halted = true;
            return match outcome {
                Evaluation::Trap(trap) => Evaluation::Trap(trap),
                Evaluation::Unsupported => Evaluation::Unsupported,
                Evaluation::Unknown | Evaluation::Value(()) => Evaluation::Unknown,
            };
        }

        if matches!(op, SsaOp::Nop) {
            return Evaluation::Value(None);
        }

        // Fast-path Copy when source and destination share the exact same type,
        // preserving either a concrete value or partial integer bits.
        if let SsaOp::Copy { dest, src } = op {
            let same_type = self.ssa.variable(*src).map(|v| v.var_type())
                == self.ssa.variable(*dest).map(|v| v.var_type());
            if same_type {
                if let Some(v) = self.get_concrete(*src).cloned() {
                    self.set_concrete(*dest, v.clone());
                    return Evaluation::Value(Some(v));
                }
                if let Some(bits) = self.bits.get(src).copied() {
                    self.values.remove(dest);
                    self.bits.insert(*dest, bits);
                    return Evaluation::Value(None);
                }
            }
        }

        // Fast-path Select when the condition is a concrete boolean; when the
        // condition is unknown, fall through so `evaluate_integer_bits` can join
        // known bits shared by both arms.
        if let SsaOp::Select {
            dest,
            condition,
            true_val,
            false_val,
        } = op
            && let Some(cond) = self.get_concrete(*condition).and_then(ConstValue::as_bool)
        {
            let src = if cond { *true_val } else { *false_val };
            if let Some(v) = self.get_concrete(src).cloned() {
                self.set_concrete(*dest, v.clone());
                return Evaluation::Value(Some(v));
            }
            if let Some(bits) = self.bits.get(&src).copied() {
                self.values.remove(dest);
                self.bits.insert(*dest, bits);
                return Evaluation::Value(None);
            }
            self.set_unknown(*dest);
            return Evaluation::Value(None);
        }

        // Multi-result operations (WideDiv, AddWithCarry, flag-producing ops, etc.)
        if op.folds_results() {
            if let Some(outcome) = self
                .machine
                .evaluate_results_control(op, |var| self.get_concrete(var).cloned())
            {
                match outcome {
                    Evaluation::Value(results) => {
                        for (dest, value) in results {
                            self.set_concrete(dest, value);
                        }
                        return Evaluation::Value(None);
                    }
                    Evaluation::Trap(trap) => {
                        self.execution = if matches!(self.execution, Evaluation::Value(())) {
                            Evaluation::Trap(trap)
                        } else {
                            Evaluation::Unknown
                        };
                        self.halted = true;
                        for def in op.defs() {
                            self.set_unknown(def);
                        }
                        return Evaluation::Trap(trap);
                    }
                    Evaluation::Unsupported => {
                        self.execution = Evaluation::Unsupported;
                        self.halted = true;
                        for def in op.defs() {
                            self.set_unknown(def);
                        }
                        return Evaluation::Unsupported;
                    }
                    Evaluation::Unknown => {
                        if matches!(self.execution, Evaluation::Value(())) {
                            self.execution = Evaluation::Unknown;
                        }
                    }
                }
            }
            if let Some(results) = self.machine.evaluate_results_with_operand_layouts(
                op,
                |var| self.get_concrete(var).cloned(),
                |var| OperandLayout::of(self.ssa, var),
            ) {
                let primary = op.dest();
                let mut primary_value = None;
                for def in op.defs() {
                    match results.iter().find(|(folded, _)| *folded == def) {
                        Some((_, value)) => {
                            self.set_concrete(def, value.clone());
                            if Some(def) == primary {
                                primary_value = Some(value.clone());
                            }
                        }
                        None => self.set_unknown(def),
                    }
                }
                return Evaluation::Value(primary_value);
            }
        }

        let layout = OperationLayout::of(self.ssa, op, self.machine);

        // Literal constant definition normalized to its declared destination layout.
        if let SsaOp::Const { dest, value } = op {
            return match self
                .machine
                .normalize_literal(value.clone(), layout.destination)
            {
                Some(normalized) => {
                    self.set_concrete(*dest, normalized.clone());
                    Evaluation::Value(Some(normalized))
                }
                None => {
                    self.set_unknown(*dest);
                    Evaluation::Value(None)
                }
            };
        }

        // Control-sensitive evaluation (checked arithmetic, division/remainder, floats, vectors).
        let outcome = self.machine.evaluate_control_with_operand_layouts(
            op,
            layout.destination,
            |var| self.get_concrete(var).cloned(),
            |var| layout.operand(self.ssa, var),
        );

        if let Some(outcome) = outcome {
            match outcome {
                Evaluation::Value(value) => {
                    if let Some(dest) = op.dest() {
                        self.set_concrete(dest, value.clone());
                    }
                    return Evaluation::Value(Some(value));
                }
                Evaluation::Trap(trap) => {
                    self.execution = if matches!(self.execution, Evaluation::Value(())) {
                        Evaluation::Trap(trap)
                    } else {
                        Evaluation::Unknown
                    };
                    self.halted = true;
                    for def in op.defs() {
                        self.set_unknown(def);
                    }
                    return Evaluation::Trap(trap);
                }
                Evaluation::Unsupported => {
                    self.execution = Evaluation::Unsupported;
                    self.halted = true;
                    for def in op.defs() {
                        self.set_unknown(def);
                    }
                    return Evaluation::Unsupported;
                }
                Evaluation::Unknown => {
                    let normal = layout.scalar.is_some_and(|(descriptor, operands)| {
                        descriptor.returns_normally_with_count(
                            operands[1].and_then(|var| self.get_concrete(var)),
                        )
                    });
                    if !normal && matches!(self.execution, Evaluation::Value(())) {
                        self.execution = Evaluation::Unknown;
                    }
                }
            }
        } else if op.may_throw() && matches!(self.execution, Evaluation::Value(())) {
            self.execution = Evaluation::Unknown;
        }

        // General concrete evaluation via Machine (arithmetic, bitwise, shifts, comparisons, conversions).
        if let Some(dest) = op.dest() {
            if let Some(value) = self.machine.evaluate_with_operand_layouts(
                op,
                layout.destination,
                |var| self.get_concrete(var).cloned(),
                |var| layout.operand(self.ssa, var),
            ) {
                self.set_concrete(dest, value.clone());
                return Evaluation::Value(Some(value));
            }

            // Identical-operand algebraic identities (`x - x == 0`, `x ^ x == 0`).
            if let Some((descriptor, [Some(lhs), Some(rhs)])) = layout.scalar
                && lhs == rhs
                && let Some(value) = descriptor.identical_result()
            {
                self.set_concrete(dest, value.clone());
                return Evaluation::Value(Some(value));
            }
        }

        // Partial known-bits transfer (e.g. `(unknown | 9) & 15 == 9`).
        let types = TypeQueries::ordinary(self.machine.ptr_size);
        if let Some(dest) = op.dest()
            && let Some(bits) = self.machine.evaluate_integer_bits(
                op,
                layout.destination,
                |var, op_layout| self.bits_for(var, op_layout),
                |var| layout.operand(self.ssa, var),
                &types,
            )
        {
            if bits.value().is_some()
                && let Some(value) = self.machine.known_result(op, bits, layout.destination)
            {
                self.set_concrete(dest, value.clone());
                return Evaluation::Value(Some(value));
            }
            if !bits.is_unknown() {
                for def in op.defs() {
                    self.set_unknown(def);
                }
                self.bits.insert(dest, bits);
                return Evaluation::Value(None);
            }
        }

        // Clear any defs that could not be concretely evaluated (e.g. loads, calls, unknown operands).
        for def in op.defs() {
            self.set_unknown(def);
        }
        Evaluation::Value(None)
    }

    /// Evaluates all PHI nodes and non-terminator instructions in `block_idx`.
    pub fn evaluate_block(&mut self, block_idx: usize) {
        if self.halted {
            return;
        }
        self.evaluate_phis(block_idx);
        let Some(block) = self.ssa.block(block_idx) else {
            return;
        };
        for instr in block.instructions() {
            if self.halted || instr.op().is_terminator() {
                break;
            }
            let _ = self.evaluate_op_outcome(instr.op());
        }
    }

    /// Normalizes a constant to the declared comparison layout of `var`.
    fn comparison_constant<'v>(
        &self,
        var: SsaVarId,
        value: &'v ConstValue<T>,
    ) -> Option<Cow<'v, ConstValue<T>>> {
        OperandLayout::of(self.ssa, var)
            .read_comparison_ref(value, self.machine.ptr_size)
            .filter(|v| comparison_stable(v.as_ref(), self.machine.float))
    }

    /// Resolves the terminating instruction of `block_idx` into its next [`ControlFlow`].
    #[must_use]
    pub fn next_block(&self, block_idx: usize) -> ControlFlow {
        if self.halted {
            return ControlFlow::Terminal;
        }
        let Some(block) = self.ssa.block(block_idx) else {
            return ControlFlow::Unknown;
        };
        let terminator = block
            .instructions()
            .iter()
            .rev()
            .find(|instr| instr.op().is_terminator());

        let Some(instr) = terminator else {
            let next_idx = block_idx.saturating_add(1);
            return if next_idx < self.ssa.block_count() {
                ControlFlow::Continue(next_idx)
            } else {
                ControlFlow::Unknown
            };
        };

        match instr.op() {
            SsaOp::Jump { target } | SsaOp::Leave { target } => ControlFlow::Continue(*target),
            SsaOp::Branch {
                condition,
                true_target,
                false_target,
            } => match self.get_concrete(*condition).and_then(ConstValue::as_bool) {
                Some(true) => ControlFlow::Continue(*true_target),
                Some(false) => ControlFlow::Continue(*false_target),
                None => ControlFlow::Unknown,
            },
            SsaOp::BranchCmp {
                left,
                right,
                cmp,
                unsigned,
                true_target,
                false_target,
            } => {
                let (Some(l), Some(r)) = (self.get_concrete(*left), self.get_concrete(*right))
                else {
                    return ControlFlow::Unknown;
                };
                let (Some(l), Some(r)) = (
                    self.comparison_constant(*left, l),
                    self.comparison_constant(*right, r),
                ) else {
                    return ControlFlow::Unknown;
                };
                match self.machine.compare_values(&l, &r, *cmp, *unsigned) {
                    Some(true) => ControlFlow::Continue(*true_target),
                    Some(false) => ControlFlow::Continue(*false_target),
                    None => ControlFlow::Unknown,
                }
            }
            SsaOp::Switch {
                value,
                cases,
                default,
            } => match self
                .get_concrete(*value)
                .and_then(|selector| self.comparison_constant(*value, selector))
                .and_then(|selector| selector.scalar_integer_pattern(self.machine.ptr_size))
            {
                Some((bits, width)) => {
                    ControlFlow::Continue(cases.select(bits, width).unwrap_or(*default))
                }
                None => ControlFlow::Unknown,
            },
            SsaOp::Return { .. }
            | SsaOp::Throw { .. }
            | SsaOp::Rethrow
            | SsaOp::EndFinally
            | SsaOp::EndFilter { .. }
            | SsaOp::InterruptReturn
            | SsaOp::Unreachable => ControlFlow::Terminal,
            _ => ControlFlow::Unknown,
        }
    }

    /// Executes concretely starting from `start_block` until reaching
    /// `stop_block` (if any), a terminal/unknown terminator, or `max_steps` blocks.
    pub fn execute(
        &mut self,
        start_block: usize,
        stop_block: Option<usize>,
        max_steps: usize,
    ) -> ExecutionTrace {
        let mut blocks = Vec::new();
        let mut current = start_block;
        let mut completed = false;
        let mut hit_limit = false;

        for step in 0..max_steps {
            if current >= self.ssa.block_count() {
                break;
            }
            blocks.push(current);
            if stop_block == Some(current) {
                break;
            }
            self.evaluate_block(current);
            match self.next_block(current) {
                ControlFlow::Continue(next) => {
                    self.set_predecessor(Some(current));
                    current = next;
                    if step.saturating_add(1) == max_steps {
                        hit_limit = true;
                    }
                }
                ControlFlow::Terminal => {
                    completed = !self.halted;
                    break;
                }
                ControlFlow::Unknown => break,
            }
        }

        ExecutionTrace {
            blocks,
            completed,
            hit_limit,
        }
    }

    /// Executes concretely starting from block `0` for at most `max_steps` blocks.
    pub fn execute_from_entry(&mut self, max_steps: usize) -> ExecutionTrace {
        self.execute(0, None, max_steps)
    }

    /// Demand-driven backward trace that attempts to evaluate `var` concretely by
    /// evaluating its definition chain (without executing unrelated instructions).
    pub fn resolve_with_trace(&mut self, var: SsaVarId) -> Option<ConstValue<T>> {
        const MAX_TRACE_NODES: usize = 256;
        if let Some(value) = self.get_concrete(var) {
            return Some(value.clone());
        }

        let mut stack: Vec<(SsaVarId, bool)> = vec![(var, false)];
        let mut visiting: Vec<SsaVarId> = Vec::new();
        let mut steps = 0usize;

        while let Some((current, expanded)) = stack.pop() {
            if self.is_concrete(current) {
                continue;
            }
            steps = steps.saturating_add(1);
            if steps > MAX_TRACE_NODES {
                break;
            }

            if expanded {
                visiting.retain(|v| *v != current);
                if let Some(op) = self.ssa.get_definition(current) {
                    let _ = self.evaluate_op_outcome(op);
                } else if let Some((block_idx, phi)) = self.ssa.find_phi_defining(current) {
                    // Resolve uniform concrete phi operand
                    let _ = block_idx;
                    let mut first: Option<ConstValue<T>> = None;
                    let mut uniform = !phi.operands().is_empty();
                    for operand in phi.operands() {
                        match (&first, self.get_concrete(operand.value())) {
                            (_, None) => {
                                uniform = false;
                                break;
                            }
                            (None, Some(v)) => first = Some(v.clone()),
                            (Some(prev), Some(v)) if prev == v => {}
                            (Some(_), Some(_)) => {
                                uniform = false;
                                break;
                            }
                        }
                    }
                    if uniform && let Some(v) = first {
                        self.set_concrete(current, v);
                    }
                }
                continue;
            }

            if visiting.contains(&current) {
                continue;
            }
            visiting.push(current);
            stack.push((current, true));

            if let Some(op) = self.ssa.get_definition(current) {
                op.for_each_use(|u| {
                    if !self.is_concrete(u) && !visiting.contains(&u) {
                        stack.push((u, false));
                    }
                });
            } else if let Some(variable) = self.ssa.variable(current)
                && variable.def_site() != DefSite::entry()
                && let Some((_, phi)) = self.ssa.find_phi_defining(current)
            {
                for operand in phi.operands() {
                    let u = operand.value();
                    if !self.is_concrete(u) && !visiting.contains(&u) {
                        stack.push((u, false));
                    }
                }
            }
        }

        self.get_concrete(var).cloned()
    }
}

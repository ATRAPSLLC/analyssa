//! Control-flow flattening (CFF) detection via structural analysis.
//!
//! Identifies CFF dispatchers from graph properties rather than target-specific
//! opcode patterns:
//!
//! 1. **Dispatcher terminator**: A [`SsaOp::Switch`] with multiple incoming
//!    edges (back edges from case blocks).
//! 2. **Dominator pattern**: The dispatcher dominates its case blocks and
//!    covers most of the function.
//! 3. **State variable**: A phi-backed integer variable controls the switch
//!    (possibly through a transform such as modulo or XOR-modulo).
//! 4. **Transitive back edges**: Case blocks reach back to the dispatcher
//!    within the dispatcher's dominated region.

use std::{cmp::Ordering, collections::VecDeque, sync::Arc};

use crate::{
    BitSet,
    analysis::{
        cfg::SsaCfg,
        consts::Machine,
        stepper::{ConcreteStepper, ControlFlow},
    },
    graph::{NodeId, algorithms::DominatorTree},
    ir::{
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp, SwitchCases},
        variable::{SsaVarId, VariableOrigin},
        varstore::VarSet,
    },
    passes::unflattening::{
        dispatcher::{Dispatcher, DispatcherInfo, analyze_switch_dispatcher},
        statevar::{StateVariable, identify_state_variable},
    },
    target::Target,
};

/// Maximum depth walked when tracing an entry state back to a constant.
const MAX_STATE_TRACE_DEPTH: usize = 20;

/// Maximum blocks stepped when evaluating the entry-to-dispatcher path.
const MAX_ENTRY_EVAL_STEPS: usize = 30;

/// Confidence scoring weights for CFF dispatcher detection.
///
/// Each weight corresponds to a structural signal combined by [`CffDetector`]
/// to assess how likely a candidate basic block is a CFF dispatcher. The final
/// score is the sum of all weighted signals, capped at `1.0`.
#[derive(Debug, Clone)]
pub struct DetectionWeights {
    /// Base score for having at least 3 case blocks.
    pub case_count_base: f64,
    /// Bonus per threshold tier for case count (at least 5 and at least 10).
    pub case_count_bonus: f64,
    /// Weight for a state variable with a dispatcher phi node.
    pub state_variable: f64,
    /// Weight for the state variable being updated in most case blocks.
    pub state_update_coverage: f64,
    /// Weight for the dispatcher having many predecessors (back edges).
    pub predecessor_ratio: f64,
    /// Weight for back-edge reachability ratio (cases that reach dispatcher).
    pub back_edge_ratio: f64,
    /// Weight for having exit blocks leaving the flattened region.
    pub exit_blocks: f64,
    /// Bonus for a switch-based dispatcher.
    pub switch_bonus: f64,
    /// Bonus for a modulo transform on the switch operand.
    pub modulo_bonus: f64,
    /// Weight for dominance ratio (dispatcher dominates case blocks).
    pub dominance_ratio: f64,
    /// Weight for method coverage ratio (fraction of all blocks dominated).
    pub method_coverage: f64,
}

impl Default for DetectionWeights {
    fn default() -> Self {
        Self {
            case_count_base: 0.10,
            case_count_bonus: 0.05,
            state_variable: 0.15,
            state_update_coverage: 0.10,
            predecessor_ratio: 0.10,
            back_edge_ratio: 0.10,
            exit_blocks: 0.05,
            switch_bonus: 0.10,
            modulo_bonus: 0.10,
            dominance_ratio: 0.20,
            method_coverage: 0.10,
        }
    }
}

/// Configuration for CFF detection and unflattening.
///
/// Holds detection thresholds and scoring weights. The execution [`Machine`]
/// is supplied by the caller's [`AnalysisContext`](crate::analysis::AnalysisContext)
/// or passed explicitly to [`CffDetector`].
#[derive(Debug, Clone)]
pub struct UnflattenConfig {
    /// Minimum confidence score to accept a primary dispatcher (0.0 - 1.0).
    pub min_confidence: f64,

    /// Multiplier applied to [`Self::min_confidence`] for secondary dispatchers
    /// (such as exception-handler CFF) once a method already has at least one
    /// dispatcher meeting [`Self::min_confidence`].
    ///
    /// Handler dispatchers dominate fewer blocks of the method and therefore
    /// score lower on method coverage; accepting them at
    /// `min_confidence * secondary_confidence_factor` avoids leaving handler
    /// switches flattened when the main body is unflattened. Set to `1.0` to
    /// disable the secondary tier.
    pub secondary_confidence_factor: f64,

    /// Maximum BFS depth for back-edge transitive reachability scoring.
    pub max_backedge_depth: usize,

    /// Confidence scoring weights for dispatcher candidates.
    pub confidence_weights: DetectionWeights,
}

impl Default for UnflattenConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.6,
            secondary_confidence_factor: 0.75,
            max_backedge_depth: 10,
            confidence_weights: DetectionWeights::default(),
        }
    }
}

impl UnflattenConfig {
    /// Creates an aggressive configuration with a lower confidence threshold
    /// and deeper transitive back-edge search.
    #[must_use]
    pub fn aggressive() -> Self {
        Self {
            min_confidence: 0.4,
            max_backedge_depth: 15,
            ..Self::default()
        }
    }

    /// Filters detected dispatchers using the primary and secondary confidence
    /// tiers.
    ///
    /// When at least one dispatcher meets [`Self::min_confidence`], any
    /// additional dispatcher meeting
    /// `min_confidence * secondary_confidence_factor` is also retained.
    #[must_use]
    pub fn filter_dispatchers(&self, dispatchers: Vec<Dispatcher>) -> Vec<Dispatcher> {
        let has_primary = dispatchers
            .iter()
            .any(|d| d.confidence >= self.min_confidence);
        let threshold = if has_primary {
            self.min_confidence * self.secondary_confidence_factor
        } else {
            self.min_confidence
        };
        dispatchers
            .into_iter()
            .filter(|d| d.confidence >= threshold)
            .collect()
    }
}

/// Entry point into a CFF region.
///
/// A flattened function can have multiple entry points when distinct paths
/// enter the dispatcher with different initial states.
#[derive(Debug, Clone)]
pub struct EntryPoint {
    /// Index of the entry block (before or at the dispatcher).
    pub block: usize,

    /// Initial state value at this entry point, if known.
    pub initial_state: Option<i64>,

    /// Condition to reach this entry (`None` for unconditional entry).
    pub condition: Option<EntryCondition>,

    /// SSA variable holding the initial state, if identifiable.
    pub state_var: Option<SsaVarId>,
}

/// Condition for reaching an entry point.
#[derive(Debug, Clone)]
pub enum EntryCondition {
    /// Entry is taken when a comparison with a constant holds.
    Compare {
        /// The variable being compared.
        var: SsaVarId,
        /// The constant comparison value.
        value: i64,
        /// `true` for equality (`==`), `false` for inequality (`!=`).
        is_equal: bool,
    },

    /// Entry is a switch case value.
    SwitchCase(i64),

    /// Entry depends on a boolean variable.
    Boolean {
        /// The boolean condition variable.
        var: SsaVarId,
        /// `true` if entered when truthy, `false` when falsy.
        when_true: bool,
    },

    /// Entry depends on an argument value.
    Argument {
        /// Argument index.
        index: u16,
        /// Expected value, if known.
        expected: Option<i64>,
    },
}

impl EntryPoint {
    /// Creates an unconditional entry point for `block`.
    #[must_use]
    pub fn new(block: usize) -> Self {
        Self {
            block,
            initial_state: None,
            condition: None,
            state_var: None,
        }
    }

    /// Creates an entry point with a known initial state.
    #[must_use]
    pub fn with_state(block: usize, initial_state: i64) -> Self {
        Self {
            block,
            initial_state: Some(initial_state),
            condition: None,
            state_var: None,
        }
    }

    /// Sets the condition for this entry point.
    #[must_use]
    pub fn with_condition(mut self, condition: EntryCondition) -> Self {
        self.condition = Some(condition);
        self
    }

    /// Sets the state variable for this entry point.
    #[must_use]
    pub fn with_state_var(mut self, var: SsaVarId) -> Self {
        self.state_var = Some(var);
        self
    }

    /// Returns `true` if this entry point has no guarding condition.
    #[must_use]
    pub fn is_unconditional(&self) -> bool {
        self.condition.is_none()
    }

    /// Returns `true` if the initial state is known.
    #[must_use]
    pub fn has_known_state(&self) -> bool {
        self.initial_state.is_some()
    }
}

/// Detected CFF pattern with full structural analysis metadata.
#[derive(Debug, Clone)]
pub struct CffPattern<T: Target> {
    /// Index of the dispatcher block.
    pub dispatcher_block: usize,

    /// Dispatcher classification and targets.
    pub dispatcher: DispatcherInfo,

    /// Identified state variable, if found.
    pub state_var: Option<StateVariable<T>>,

    /// Blocks targeted by the dispatcher.
    pub case_blocks: BitSet,

    /// Separate entry block before the dispatcher, if identified.
    pub entry_block: Option<usize>,

    /// All entry points into the CFF region.
    pub entry_points: Vec<EntryPoint>,

    /// Exit blocks leaving the CFF region.
    pub exit_blocks: BitSet,

    /// Confidence score (0.0 - 1.0).
    pub confidence: f64,
}

impl<T: Target> CffPattern<T> {
    /// Returns the number of case entries in the dispatcher.
    #[must_use]
    pub fn case_count(&self) -> usize {
        self.dispatcher.case_count()
    }

    /// Returns `true` if the dispatcher uses a modulo state transform.
    #[must_use]
    pub fn is_modulo_dispatched(&self) -> bool {
        matches!(
            &self.dispatcher,
            DispatcherInfo::Switch { transform, .. } if transform.modulo_divisor().is_some()
        )
    }

    /// Returns `true` if this pattern has multiple entry points.
    #[must_use]
    pub fn has_multiple_entries(&self) -> bool {
        self.entry_points.len() > 1
    }

    /// Returns the number of entry points.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entry_points.len()
    }

    /// Returns the primary entry point (first entry, if any).
    #[must_use]
    pub fn primary_entry(&self) -> Option<&EntryPoint> {
        self.entry_points.first()
    }

    /// Returns entry points with known initial states.
    #[must_use]
    pub fn entries_with_states(&self) -> Vec<&EntryPoint> {
        self.entry_points
            .iter()
            .filter(|e| e.has_known_state())
            .collect()
    }

    /// Returns all known initial states across entry points.
    #[must_use]
    pub fn initial_states(&self) -> Vec<i64> {
        self.entry_points
            .iter()
            .filter_map(|e| e.initial_state)
            .collect()
    }
}

/// Structural CFF detection engine over an [`SsaFunction`].
pub struct CffDetector<'a, T: Target> {
    /// Function under inspection.
    ssa: &'a SsaFunction<T>,
    /// Terminator-derived CFG built once and shared across queries.
    cfg: SsaCfg<'a, T>,
    /// Execution machine used for entry-path evaluation.
    machine: Machine,
    /// Thresholds and scoring weights.
    config: UnflattenConfig,
    /// Lazily computed dominator tree from block 0.
    dom_tree: Option<Arc<DominatorTree>>,
}

impl<'a, T: Target> CffDetector<'a, T> {
    /// Creates a new CFF detector with default configuration.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function to analyze.
    /// * `machine` - The machine semantics for entry-path evaluation.
    #[must_use]
    pub fn new(ssa: &'a SsaFunction<T>, machine: Machine) -> Self {
        Self {
            ssa,
            cfg: SsaCfg::from_ssa(ssa),
            machine,
            config: UnflattenConfig::default(),
            dom_tree: None,
        }
    }

    /// Creates a new CFF detector with explicit configuration.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function to analyze.
    /// * `machine` - The machine semantics for entry-path evaluation.
    /// * `config` - Detection thresholds and scoring weights.
    #[must_use]
    pub fn with_config(
        ssa: &'a SsaFunction<T>,
        machine: Machine,
        config: &UnflattenConfig,
    ) -> Self {
        Self {
            ssa,
            cfg: SsaCfg::from_ssa(ssa),
            machine,
            config: config.clone(),
            dom_tree: None,
        }
    }

    /// Computes or returns the cached dominator tree.
    fn get_dom_tree(&mut self) -> &DominatorTree {
        let Self { cfg, dom_tree, .. } = self;
        dom_tree.get_or_insert_with(|| cfg.dominators())
    }

    /// Detects the highest-confidence CFF dispatcher in the function.
    ///
    /// Returns `Some(Dispatcher)` if at least one candidate passes structural
    /// analysis, regardless of [`UnflattenConfig::min_confidence`].
    pub fn detect_best(&mut self) -> Option<Dispatcher> {
        let pattern = self.detect()?;
        let dispatcher = Self::pattern_to_dispatcher(&pattern)?;
        Some(self.attach_switch_instr(dispatcher))
    }

    /// Detects all CFF dispatchers in the function, sorted by confidence
    /// (highest first, breaking ties by block index).
    ///
    /// Returns all candidates without applying [`UnflattenConfig::min_confidence`];
    /// use [`Self::detect_dispatchers`] to apply the configured confidence tiers.
    pub fn detect_all_dispatchers(&mut self) -> Vec<Dispatcher> {
        let patterns = self.detect_all();
        patterns
            .iter()
            .filter_map(Self::pattern_to_dispatcher)
            .map(|dispatcher| self.attach_switch_instr(dispatcher))
            .collect()
    }

    /// Detects all CFF dispatchers meeting the configured confidence thresholds
    /// ([`UnflattenConfig::filter_dispatchers`]).
    pub fn detect_dispatchers(&mut self) -> Vec<Dispatcher> {
        let all = self.detect_all_dispatchers();
        self.config.filter_dispatchers(all)
    }

    /// Records the switch instruction's [`InstrId`](crate::ir::instruction::InstrId)
    /// on `dispatcher` so [`Dispatcher::refresh`] can relocate it after
    /// intervening block renumbering.
    fn attach_switch_instr(&self, dispatcher: Dispatcher) -> Dispatcher {
        match self.ssa.block(dispatcher.block).and_then(|block| {
            block
                .instructions()
                .iter()
                .rev()
                .find(|instr| matches!(instr.op(), SsaOp::Switch { .. }))
                .and_then(SsaInstruction::id)
        }) {
            Some(id) => dispatcher.with_switch_instr(id),
            None => dispatcher,
        }
    }

    /// Detects all CFF patterns in the function, sorted deterministically by
    /// confidence descending then block index ascending.
    pub fn detect_all(&mut self) -> Vec<CffPattern<T>> {
        if self.ssa.block_count() < 4 {
            return Vec::new();
        }

        let candidates = self.find_dispatcher_candidates();
        if candidates.is_empty() {
            return Vec::new();
        }

        let _ = self.get_dom_tree();
        let Some(dom_tree) = self.dom_tree.as_ref() else {
            return Vec::new();
        };

        let mut patterns: Vec<CffPattern<T>> = candidates
            .into_iter()
            .filter_map(|block_idx| self.analyze_candidate_with_dom(block_idx, dom_tree))
            .collect();

        patterns.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.dispatcher_block.cmp(&b.dispatcher_block))
        });

        patterns
    }

    /// Detects the highest-confidence CFF pattern in the function.
    pub fn detect(&mut self) -> Option<CffPattern<T>> {
        self.detect_all().into_iter().next()
    }

    /// Converts a [`CffPattern`] to a [`Dispatcher`].
    fn pattern_to_dispatcher(pattern: &CffPattern<T>) -> Option<Dispatcher> {
        match &pattern.dispatcher {
            DispatcherInfo::Switch {
                block,
                switch_var,
                cases,
                default,
                transform,
            } => {
                let mut dispatcher = Dispatcher::new(*block, *switch_var, cases.clone(), *default);

                if let Some(phi_var) = pattern.state_var.as_ref().and_then(|sv| sv.dispatcher_var) {
                    dispatcher = dispatcher.with_state_phi(phi_var);
                }

                dispatcher = dispatcher
                    .with_transform(transform.clone())
                    .with_confidence(pattern.confidence);

                if let Some(state) = pattern.primary_entry().and_then(|e| e.initial_state) {
                    dispatcher = dispatcher.with_initial_state(state);
                }

                Some(dispatcher)
            }
            DispatcherInfo::IfElseChain {
                head_block,
                state_var,
                comparisons,
                default,
            } => {
                let cases = SwitchCases::keyed(
                    comparisons
                        .iter()
                        .map(|&(key, target)| (i64::from(key), target)),
                )
                .ok()?;
                let default_block = default.unwrap_or(*head_block);

                let mut dispatcher = Dispatcher::new(*head_block, *state_var, cases, default_block);
                if let Some(phi_var) = pattern.state_var.as_ref().and_then(|sv| sv.dispatcher_var) {
                    dispatcher = dispatcher.with_state_phi(phi_var);
                }
                Some(dispatcher.with_confidence(pattern.confidence))
            }
            DispatcherInfo::ComputedJump {
                block,
                target_var,
                jump_table,
                ..
            } => {
                let default_block = jump_table.first().copied().unwrap_or(0);
                let mut dispatcher = Dispatcher::new(
                    *block,
                    *target_var,
                    SwitchCases::dense(jump_table.clone()),
                    default_block,
                );
                if let Some(phi_var) = pattern.state_var.as_ref().and_then(|sv| sv.dispatcher_var) {
                    dispatcher = dispatcher.with_state_phi(phi_var);
                }
                Some(dispatcher.with_confidence(pattern.confidence))
            }
        }
    }

    /// Finds candidate dispatcher blocks in O(blocks).
    fn find_dispatcher_candidates(&self) -> Vec<usize> {
        (0..self.ssa.block_count())
            .filter(|&block_idx| self.is_dispatcher_candidate(block_idx))
            .collect()
    }

    /// Returns whether `var` originates from a function argument, following
    /// `Copy` chains with cycle protection.
    fn is_argument_derived(&self, mut var: SsaVarId) -> bool {
        let mut visited = VarSet::new(self.ssa.var_id_bound());
        loop {
            if !visited.insert(var) {
                return false;
            }
            let Some(variable) = self.ssa.variable(var) else {
                return false;
            };
            if matches!(variable.origin(), VariableOrigin::Argument(_)) {
                return true;
            }
            match self.ssa.get_definition(var) {
                Some(SsaOp::Copy { src, .. }) => var = *src,
                _ => return false,
            }
        }
    }

    /// Checks whether `block_idx` is a switch-based dispatcher candidate.
    ///
    /// Rejects switches directly on a function argument (immutable user
    /// switches, never CFF state variables) and requires at least two
    /// incoming edges (back edges from case blocks; a self-edge counts as one).
    fn is_dispatcher_candidate(&self, block_idx: usize) -> bool {
        let Some(block) = self.ssa.block(block_idx) else {
            return false;
        };
        let Some(SsaOp::Switch { value, .. }) = block.control_terminator() else {
            return false;
        };
        if self.is_argument_derived(*value) {
            return false;
        }
        self.cfg.block_predecessors(block_idx).len() >= 2
    }

    /// Analyzes one dispatcher candidate against `dom_tree`.
    fn analyze_candidate_with_dom(
        &self,
        block_idx: usize,
        dom_tree: &DominatorTree,
    ) -> Option<CffPattern<T>> {
        let dispatcher = analyze_switch_dispatcher(self.ssa, block_idx)?;
        let state_var = identify_state_variable(self.ssa, block_idx, dispatcher.dispatch_var());

        let mut case_blocks = BitSet::new(self.ssa.block_count());
        for target in dispatcher.all_targets() {
            if target < self.ssa.block_count() {
                case_blocks.insert(target);
            }
        }

        let exit_blocks = self.find_exit_blocks(block_idx, &case_blocks);
        let entry_block = self.find_entry_block(block_idx);
        let entry_points = self.find_entry_points(block_idx, &case_blocks, state_var.as_ref());

        let confidence = self.compute_confidence(
            block_idx,
            &dispatcher,
            state_var.as_ref(),
            &case_blocks,
            &exit_blocks,
            dom_tree,
        );

        Some(CffPattern {
            dispatcher_block: block_idx,
            dispatcher,
            state_var,
            case_blocks,
            entry_block,
            entry_points,
            exit_blocks,
            confidence,
        })
    }

    /// Finds blocks that exit the CFF structure.
    fn find_exit_blocks(&self, dispatcher_block: usize, case_blocks: &BitSet) -> BitSet {
        let mut exits = BitSet::new(self.ssa.block_count());
        for case_block in case_blocks.iter() {
            for &succ in self.cfg.block_successors(case_block) {
                if succ != dispatcher_block
                    && !case_blocks.contains(succ)
                    && succ < self.ssa.block_count()
                {
                    exits.insert(succ);
                }
            }
        }
        exits
    }

    /// Finds the legacy single entry block (block 0 when it precedes the
    /// dispatcher).
    fn find_entry_block(&self, dispatcher_block: usize) -> Option<usize> {
        if dispatcher_block == 0 {
            return None;
        }
        self.cfg
            .block_predecessors(dispatcher_block)
            .iter()
            .copied()
            .find(|&pred| pred == 0)
    }

    /// Finds all entry points into the CFF region.
    fn find_entry_points(
        &self,
        dispatcher_block: usize,
        case_blocks: &BitSet,
        state_var: Option<&StateVariable<T>>,
    ) -> Vec<EntryPoint> {
        let mut entries = Vec::new();
        let preds = self.cfg.block_predecessors(dispatcher_block);

        let entry_blocks: Vec<usize> = preds
            .iter()
            .filter(|&&pred| !case_blocks.contains(pred))
            .copied()
            .collect();

        if entry_blocks.is_empty() {
            let mut entry = EntryPoint::new(dispatcher_block);
            if let Some(dispatcher_var) = state_var.and_then(|sv| sv.dispatcher_var)
                && let Some(initial) = self.initial_state_from_state_phi(dispatcher_var)
            {
                entry.initial_state = Some(initial);
            }
            entries.push(entry);
            return entries;
        }

        for &entry_block in &entry_blocks {
            let mut entry = EntryPoint::new(entry_block);

            if let Some(initial) =
                self.extract_initial_state(entry_block, dispatcher_block, state_var)
            {
                entry.initial_state = Some(initial);
            }

            if entry_blocks.len() > 1
                && let Some(condition) = self.extract_entry_condition(entry_block)
            {
                entry.condition = Some(condition);
            }

            if let Some(ssa_var) = state_var.and_then(|sv| sv.var.as_ssa_var()) {
                entry.state_var = Some(ssa_var);
            }

            entries.push(entry);
        }

        entries
    }

    /// Extracts the initial state value from an entry block via three
    /// strategies:
    ///
    /// 1. Direct constant or copy-of-constant assignment in `block_idx`.
    /// 2. Tracing the dispatcher state phi operand arriving from `block_idx`.
    /// 3. Evaluating the path from block 0 to `dispatcher_block` with
    ///    [`ConcreteStepper`].
    fn extract_initial_state(
        &self,
        block_idx: usize,
        dispatcher_block: usize,
        state_var: Option<&StateVariable<T>>,
    ) -> Option<i64> {
        let block = self.ssa.block(block_idx)?;
        let sv = state_var?;

        if let Some(ssa_var) = sv.var.as_ssa_var() {
            for instr in block.instructions() {
                match instr.op() {
                    SsaOp::Const { dest, value } if *dest == ssa_var => {
                        return value.as_i64();
                    }
                    SsaOp::Copy { dest, src } if *dest == ssa_var => {
                        if let Some(SsaOp::Const { value, .. }) = self.ssa.get_definition(*src) {
                            return value.as_i64();
                        }
                    }
                    _ => {}
                }
            }
        }

        let dispatcher_var = sv.dispatcher_var?;

        if let Some(disp_block) = self.ssa.block(dispatcher_block) {
            for phi in disp_block.phi_nodes() {
                if phi.result() == dispatcher_var {
                    if let Some(op) = phi
                        .operands()
                        .iter()
                        .find(|op| op.predecessor() == block_idx)
                        && let Some(val) = self.trace_to_constant(op.value(), MAX_STATE_TRACE_DEPTH)
                    {
                        return Some(val);
                    }
                    break;
                }
            }
        }

        self.evaluate_entry_to_dispatcher(dispatcher_block, dispatcher_var)
    }

    /// Recovers the initial state from the dispatcher's state phi when the
    /// setup block is itself a case target (common in nested/handler CFF).
    fn initial_state_from_state_phi(&self, dispatcher_var: SsaVarId) -> Option<i64> {
        let (_, phi) = self.ssa.find_phi_defining(dispatcher_var)?;
        for op in phi.operands() {
            if let Some(val) = self.trace_to_constant(op.value(), MAX_STATE_TRACE_DEPTH) {
                return Some(val);
            }
        }
        None
    }

    /// Traces `var` backward through `Const`, `Copy`, and phi operands to find
    /// a constant integer value.
    ///
    /// Uses an explicit stack and [`VarSet`] so every variable is visited at
    /// most once regardless of phi fan-in.
    fn trace_to_constant(&self, var: SsaVarId, max_depth: usize) -> Option<i64> {
        let mut stack: Vec<(SsaVarId, usize)> = vec![(var, max_depth)];
        let mut visited = VarSet::new(self.ssa.var_id_bound());

        while let Some((v, depth)) = stack.pop() {
            if depth == 0 || !visited.insert(v) {
                continue;
            }

            if let Some(def) = self.ssa.get_definition(v) {
                match def {
                    SsaOp::Const { value, .. } => {
                        if let Some(i) = value.as_i64() {
                            return Some(i);
                        }
                    }
                    SsaOp::Copy { src, .. } => {
                        stack.push((*src, depth.saturating_sub(1)));
                    }
                    _ => {}
                }
                continue;
            }

            if let Some((_, phi)) = self.ssa.find_phi_defining(v) {
                for op in phi.operands().iter().rev() {
                    stack.push((op.value(), depth.saturating_sub(1)));
                }
            }
        }

        None
    }

    /// Evaluates the path from block 0 to `dispatcher_block` using
    /// [`ConcreteStepper`].
    ///
    /// When an opaque branch prevents the evaluator from choosing a successor,
    /// picks the unvisited successor closest to `dispatcher_block` in the CFG.
    fn evaluate_entry_to_dispatcher(
        &self,
        dispatcher_block: usize,
        dispatcher_var: SsaVarId,
    ) -> Option<i64> {
        let mut evaluator = ConcreteStepper::new(self.ssa, self.machine);
        let mut current = 0usize;
        let mut visited = BitSet::new(self.ssa.block_count());
        let mut distances: Option<Vec<Option<usize>>> = None;

        for _ in 0..MAX_ENTRY_EVAL_STEPS {
            if current >= self.ssa.block_count() || !visited.insert(current) {
                break;
            }

            evaluator.evaluate_block(current);

            if current == dispatcher_block {
                return evaluator
                    .get_concrete(dispatcher_var)
                    .and_then(|v| v.as_i64());
            }

            match evaluator.next_block(current) {
                ControlFlow::Continue(next) if !visited.contains(next) => {
                    evaluator.set_predecessor(Some(current));
                    current = next;
                }
                _ => {
                    let dist = distances
                        .get_or_insert_with(|| distances_to_block(&self.cfg, dispatcher_block));
                    let next = self
                        .cfg
                        .block_successors(current)
                        .iter()
                        .copied()
                        .filter(|&s| !visited.contains(s))
                        .min_by_key(|&s| dist.get(s).copied().flatten().unwrap_or(usize::MAX));
                    if let Some(next) = next {
                        evaluator.set_predecessor(Some(current));
                        current = next;
                    } else {
                        break;
                    }
                }
            }
        }

        None
    }

    /// Extracts the guarding condition for reaching `entry_block` from a
    /// branching predecessor.
    fn extract_entry_condition(&self, entry_block: usize) -> Option<EntryCondition> {
        for &pred in self.cfg.block_predecessors(entry_block) {
            let Some(pred_block) = self.ssa.block(pred) else {
                continue;
            };
            let Some(terminator) = pred_block.control_terminator() else {
                continue;
            };

            match terminator {
                SsaOp::Branch {
                    condition,
                    true_target,
                    false_target,
                } => {
                    let is_true_branch = *true_target == entry_block;
                    let is_false_branch = *false_target == entry_block;
                    if !is_true_branch && !is_false_branch {
                        continue;
                    }
                    if let Some(SsaOp::Ceq { left, right, .. }) =
                        self.ssa.get_definition(*condition)
                        && let Some((var, value)) = self.const_comparison_pair(*left, *right)
                    {
                        return Some(EntryCondition::Compare {
                            var,
                            value,
                            is_equal: is_true_branch,
                        });
                    }
                    return Some(EntryCondition::Boolean {
                        var: *condition,
                        when_true: is_true_branch,
                    });
                }
                SsaOp::BranchCmp {
                    left,
                    right,
                    cmp: CmpKind::Eq | CmpKind::Ne,
                    true_target,
                    false_target,
                    ..
                } => {
                    let is_true_branch = *true_target == entry_block;
                    let is_false_branch = *false_target == entry_block;
                    if !is_true_branch && !is_false_branch {
                        continue;
                    }
                    let is_eq_cmp = matches!(
                        terminator,
                        SsaOp::BranchCmp {
                            cmp: CmpKind::Eq,
                            ..
                        }
                    );
                    if let Some((var, value)) = self.const_comparison_pair(*left, *right) {
                        return Some(EntryCondition::Compare {
                            var,
                            value,
                            is_equal: is_true_branch == is_eq_cmp,
                        });
                    }
                }
                _ => {}
            }
        }

        None
    }

    /// If one of `(left, right)` is defined by an integer constant and the
    /// other is not, returns `(variable, constant_value)`.
    fn const_comparison_pair(&self, left: SsaVarId, right: SsaVarId) -> Option<(SsaVarId, i64)> {
        let left_const = match self.ssa.get_definition(left) {
            Some(SsaOp::Const { value, .. }) => value.as_i64(),
            _ => None,
        };
        let right_const = match self.ssa.get_definition(right) {
            Some(SsaOp::Const { value, .. }) => value.as_i64(),
            _ => None,
        };
        match (left_const, right_const) {
            (None, Some(val)) => Some((left, val)),
            (Some(val), None) => Some((right, val)),
            _ => None,
        }
    }

    /// Computes confidence score for a dispatcher candidate.
    ///
    /// Combines case count, state variable evidence, predecessor count,
    /// transitive back-edge ratio (via a single reverse BFS), exit blocks,
    /// switch presence, modulo transform, case dominance, and method coverage.
    fn compute_confidence(
        &self,
        dispatcher_block: usize,
        dispatcher: &DispatcherInfo,
        state_var: Option<&StateVariable<T>>,
        case_blocks: &BitSet,
        exit_blocks: &BitSet,
        dom_tree: &DominatorTree,
    ) -> f64 {
        let mut score = 0.0;
        let case_count = case_blocks.count();
        let w = &self.config.confidence_weights;

        // Signal 1: Number of case blocks.
        if case_count >= 3 {
            score += w.case_count_base;
        }
        if case_count >= 5 {
            score += w.case_count_bonus;
        }
        if case_count >= 10 {
            score += w.case_count_bonus;
        }

        // Signal 2: State variable with phi node and update coverage.
        if let Some(sv) = state_var {
            if sv.dispatcher_var.is_some() {
                score += w.state_variable;
            }
            if sv.def_count() >= case_count.saturating_sub(1) {
                score += w.state_update_coverage;
            }
        }

        // Signal 3: Dispatcher predecessor count.
        let pred_count = self.cfg.block_predecessors(dispatcher_block).len();
        if pred_count >= (case_count >> 1) {
            score += w.predecessor_ratio;
        }

        // Signal 4: Case blocks transitively reaching the dispatcher within
        // its dominated region, computed in a single reverse BFS.
        let dispatcher_node = NodeId::new(dispatcher_block);
        let reaching = blocks_reaching_dispatcher(
            &self.cfg,
            dispatcher_block,
            dispatcher_node,
            dom_tree,
            self.config.max_backedge_depth,
        );
        let back_edge_count = case_blocks.iter().filter(|&b| reaching.contains(b)).count();
        #[allow(clippy::cast_precision_loss)]
        let back_edge_ratio = back_edge_count as f64 / case_count.max(1) as f64;
        score += back_edge_ratio * w.back_edge_ratio;

        // Signal 5: Exit blocks leaving the flattened region.
        if !exit_blocks.is_empty() {
            score += w.exit_blocks;
        }

        // Signal 6: Switch instruction presence.
        if matches!(dispatcher, DispatcherInfo::Switch { .. }) {
            score += w.switch_bonus;
        }

        // Signal 7: Modulo transform on switch operand.
        if dispatcher.transform().modulo_divisor().is_some() {
            score += w.modulo_bonus;
        }

        // Signal 8: Dispatcher dominates its case blocks.
        let dominated_count = case_blocks
            .iter()
            .filter(|&case_block| {
                case_block == dispatcher_block
                    || dom_tree.dominates(dispatcher_node, NodeId::new(case_block))
            })
            .count();
        #[allow(clippy::cast_precision_loss)]
        let dominance_ratio = dominated_count as f64 / case_count.max(1) as f64;
        score += dominance_ratio * w.dominance_ratio;

        // Signal 9: Fraction of all blocks in the function dominated by the
        // dispatcher.
        let total_blocks = self.ssa.block_count();
        if total_blocks > 0 {
            let dominated_total = (0..total_blocks)
                .filter(|&b| {
                    b == dispatcher_block || dom_tree.dominates(dispatcher_node, NodeId::new(b))
                })
                .count();
            #[allow(clippy::cast_precision_loss)]
            let coverage = dominated_total as f64 / total_blocks as f64;
            score += coverage * w.method_coverage;
        }

        score.min(1.0)
    }
}

/// Computes the set of blocks that can reach `dispatcher_block` in at most
/// `max_depth` edges (at least 1), where every strictly intermediate block is
/// dominated by `dispatcher_block`.
///
/// Uses a single reverse BFS from `dispatcher_block` rather than one forward
/// BFS per case block.
fn blocks_reaching_dispatcher<T: Target>(
    cfg: &SsaCfg<'_, T>,
    dispatcher_block: usize,
    dispatcher_node: NodeId,
    dom_tree: &DominatorTree,
    max_depth: usize,
) -> BitSet {
    let count = cfg.block_count();
    let mut reachable = BitSet::new(count);
    let mut expanded = BitSet::new(count);
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    if dispatcher_block < count {
        expanded.insert(dispatcher_block);
        queue.push_back((dispatcher_block, 0));
    }

    while let Some((node, dist)) = queue.pop_front() {
        let next_dist = dist.saturating_add(1);
        for &pred in cfg.block_predecessors(node) {
            if pred >= count {
                continue;
            }
            reachable.insert(pred);
            if next_dist < max_depth
                && pred != dispatcher_block
                && dom_tree.dominates(dispatcher_node, NodeId::new(pred))
                && expanded.insert(pred)
            {
                queue.push_back((pred, next_dist));
            }
        }
    }

    reachable
}

/// Computes shortest reverse-CFG distances in edges to `target`.
fn distances_to_block<T: Target>(cfg: &SsaCfg<'_, T>, target: usize) -> Vec<Option<usize>> {
    let count = cfg.block_count();
    let mut dist = vec![None; count];
    if let Some(slot) = dist.get_mut(target) {
        *slot = Some(0);
    } else {
        return dist;
    }

    let mut queue = VecDeque::new();
    queue.push_back(target);

    while let Some(node) = queue.pop_front() {
        let Some(d) = dist.get(node).copied().flatten() else {
            continue;
        };
        let next_d = d.saturating_add(1);
        for &pred in cfg.block_predecessors(node) {
            if let Some(slot) = dist.get_mut(pred)
                && slot.is_none()
            {
                *slot = Some(next_d);
                queue.push_back(pred);
            }
        }
    }

    dist
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{passes::unflattening::dispatcher::StateTransform, testing::MockTarget};

    #[test]
    fn test_cff_pattern_case_count() {
        let pattern: CffPattern<MockTarget> = CffPattern {
            dispatcher_block: 0,
            dispatcher: DispatcherInfo::Switch {
                block: 0,
                switch_var: SsaVarId::from_index(0),
                cases: SwitchCases::dense(vec![1, 2, 3, 4, 5]),
                default: 6,
                transform: StateTransform::Modulo(5),
            },
            state_var: None,
            case_blocks: {
                let mut cb = BitSet::new(7);
                for i in [1, 2, 3, 4, 5, 6] {
                    cb.insert(i);
                }
                cb
            },
            entry_block: None,
            entry_points: vec![EntryPoint::with_state(0, 42)],
            exit_blocks: BitSet::new(7),
            confidence: 0.8,
        };

        assert_eq!(pattern.case_count(), 5);
        assert!(pattern.is_modulo_dispatched());
        assert_eq!(pattern.entry_count(), 1);
        assert!(!pattern.has_multiple_entries());
    }

    #[test]
    fn test_entry_point() {
        let entry = EntryPoint::new(0);
        assert!(entry.is_unconditional());
        assert!(!entry.has_known_state());

        let entry_with_state = EntryPoint::with_state(1, 100);
        assert!(entry_with_state.has_known_state());
        assert_eq!(entry_with_state.initial_state, Some(100));

        let var = SsaVarId::from_index(0);
        let entry_with_condition = EntryPoint::new(2).with_condition(EntryCondition::Boolean {
            var,
            when_true: true,
        });
        assert!(!entry_with_condition.is_unconditional());
    }

    #[test]
    fn test_cff_pattern_multiple_entries() {
        let pattern: CffPattern<MockTarget> = CffPattern {
            dispatcher_block: 1,
            dispatcher: DispatcherInfo::Switch {
                block: 1,
                switch_var: SsaVarId::from_index(0),
                cases: SwitchCases::dense(vec![2, 3]),
                default: 4,
                transform: StateTransform::Identity,
            },
            state_var: None,
            case_blocks: {
                let mut cb = BitSet::new(7);
                for i in [2, 3, 4] {
                    cb.insert(i);
                }
                cb
            },
            entry_block: None,
            entry_points: vec![EntryPoint::with_state(0, 10), EntryPoint::with_state(5, 20)],
            exit_blocks: {
                let mut eb = BitSet::new(7);
                eb.insert(6);
                eb
            },
            confidence: 0.7,
        };

        assert!(pattern.has_multiple_entries());
        assert_eq!(pattern.entry_count(), 2);
        assert_eq!(pattern.initial_states(), vec![10, 20]);

        let primary = pattern.primary_entry().unwrap();
        assert_eq!(primary.block, 0);
        assert_eq!(primary.initial_state, Some(10));
    }

    #[test]
    fn filter_dispatchers_applies_secondary_tier_only_with_primary() {
        let config = UnflattenConfig::default();
        let high = Dispatcher::new(1, SsaVarId::from_index(0), SwitchCases::dense(vec![2]), 3)
            .with_confidence(0.8);
        let secondary = Dispatcher::new(4, SsaVarId::from_index(1), SwitchCases::dense(vec![5]), 6)
            .with_confidence(0.5);
        let low = Dispatcher::new(7, SsaVarId::from_index(2), SwitchCases::dense(vec![8]), 9)
            .with_confidence(0.4);

        // Without a primary dispatcher, the secondary one is rejected.
        assert!(
            config
                .filter_dispatchers(vec![secondary.clone(), low.clone()])
                .is_empty()
        );
        // With a primary dispatcher, the secondary tier (0.6 * 0.75 = 0.45)
        // admits `secondary` (0.5) while still rejecting `low` (0.4).
        let kept = config.filter_dispatchers(vec![high, secondary, low]);
        let blocks: Vec<usize> = kept.iter().map(|d| d.block).collect();
        assert_eq!(blocks, vec![1, 4]);
    }
}

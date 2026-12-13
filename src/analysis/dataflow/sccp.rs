//! Sparse Conditional Constant Propagation (SCCP).
//!
//! SCCP is a powerful constant propagation algorithm that combines sparse
//! analysis (working on SSA def-use chains directly) with conditional
//! propagation (using constant branch conditions to prune unreachable paths).
//!
//! # Algorithm (Wegman & Zadeck 1991)
//!
//! SCCP maintains two lattice structures:
//!
//! 1. **Value lattice** ([`ScalarValue`]): Three-level lattice per variable
//!    - `Top`: No information yet (value might be anything)
//!    - `Constant(c)`: Known compile-time constant
//!    - `Bottom`: Not constant (multiple possible values or varying)
//!
//! 2. **CFG reachability**: Tracks which edges `(from, to)` are executable.
//!    Only executable edges contribute to phi evaluation.
//!
//! ## Worklists
//!
//! The algorithm uses dual worklists:
//! - **SSA worklist**: Variables whose lattice value changed → triggers
//!   re-evaluation of all uses of that variable
//! - **CFG worklist**: Edges that became executable → triggers block discovery
//!   and phi re-evaluation
//!
//! ## Edge-Based Phi Evaluation (Key Insight)
//!
//! Phi nodes are evaluated based on which **edges** are executable, not which
//! blocks are reachable. Consider:
//!
//! ```text
//!        B0
//!       /  \
//!      B1  B2
//!       \  /
//!        B3: y = phi(x from B1, x from B2)
//! ```
//!
//! If the branch in B0 evaluates to a constant `true`, only edge B0→B1 is
//! executable. Even though B3 is reachable via B1→B3, the phi should only
//! consider the operand from B1. This gives `y = 5` (if B1 assigns 5) instead
//! of `y = Bottom` (which would result from merging B1's 5 with B2's unknown).
//!
//! ## Back Edge Handling
//!
//! For loop back edges, phi operands are treated as `Bottom` (unknown/varying).
//! This prevents incorrect constant propagation where a phi appears constant
//! using the first-iteration value but actually varies across iterations
//! (e.g., a Fibonacci counter). Without this, SCCP would incorrectly conclude
//! that `b = phi(1, temp)` is always `1` when `temp = 1` in the first iteration.
//!
//! ## Argument Initialization
//!
//! Argument variables (version 0, defined at function entry) start as `Bottom`
//! rather than `Top`. This is critical because arguments are external inputs
//! that could be anything, and without this distinction, branch conditions
//! depending on arguments would stay at `Top` forever (since no instruction
//! defines them), preventing the branch from ever adding edges.
//!
//! # Differences from Generic Solver
//!
//! Unlike the generic framework solver, SCCP doesn't use block-level transfer
//! functions. Instead, it processes individual SSA instructions and phi nodes
//! directly, which is more efficient for sparse analyses and enables the
//! edge-based precision.
//!
//! # Reference
//!
//! Wegman & Zadeck, "Constant Propagation with Conditional Branches",
//! ACM TOPLAS 1991.

use std::{collections::BTreeMap, mem};

use crate::{
    analysis::{
        congruence::Congruence,
        consts::{Destination, Machine, OperandLayout},
        dataflow::{
            lattice::MeetSemiLattice,
            propagation::{Cause, Domain, Flow, Revision},
        },
        range::ValueRange,
    },
    bitset::BitSet,
    graph::{RootedGraph, Successors},
    ir::{
        function::SsaFunction, instruction::SsaInstruction, ops::SsaOp, phi::PhiNode,
        value::ConstValue, variable::SsaVarId,
    },
    target::Target,
};

/// Sparse Conditional Constant Propagation analysis.
///
/// This analysis computes which SSA variables have constant values,
/// taking into account that some branches may never be taken.
///
/// # Example
///
/// ```rust
/// use analyssa::{
///     analysis::{
///         SsaCfg,
///         dataflow::{ConstantPropagation, ScalarValue},
///     },
///     ir::SsaVarId,
///     testing,
/// };
///
/// // `const_i32_return(42)` is `v0 = 42; return v0`.
/// let ssa = testing::const_i32_return(42);
/// let graph = SsaCfg::from_ssa(&ssa);
///
/// let mut sccp = ConstantPropagation::new(testing::MACHINE);
/// let results = sccp.analyze(&ssa, &graph);
///
/// // Check if a variable is constant.
/// let var_id = SsaVarId::from_index(0);
/// assert!(matches!(
///     results.get_value(var_id),
///     Some(ScalarValue::Constant(_))
/// ));
/// ```
pub struct ConstantPropagation<T: Target> {
    /// The values the run finds, and the machine it computes them on.
    constants: Constants<T>,
}

impl<T: Target> ConstantPropagation<T> {
    /// Creates a new constant propagation analysis.
    ///
    /// # Arguments
    ///
    /// * `machine` - The machine the analysed function computes on.
    #[must_use]
    pub fn new(machine: Machine) -> Self {
        Self {
            constants: Constants {
                values: BTreeMap::new(),
                machine,
            },
        }
    }

    /// Runs the SCCP algorithm on the given SSA function.
    ///
    /// The run is [`Flow`]'s, over the constants lattice: the values and the
    /// executable blocks it settles on are moved out into a [`SccpResult`],
    /// leaving `self` reusable. The CFG is taken by generic reference rather
    /// than a concrete type so the same analysis runs over a block-level
    /// `ControlFlowGraph`, over [`SsaCfg`](crate::analysis::SsaCfg) and over
    /// its narrow terminator view; only [`RootedGraph`] (for the entry) and
    /// [`Successors`] (for the successors of a terminator that names none) are
    /// required.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function whose variables and instructions are evaluated.
    /// * `cfg` - The control flow graph supplying the entry and successor edges.
    ///
    /// # Returns
    ///
    /// The lattice value for every variable and the set of executable blocks.
    pub fn analyze<G>(&mut self, ssa: &SsaFunction<T>, cfg: &G) -> SccpResult<T>
    where
        G: RootedGraph + Successors,
    {
        let mut flow = Flow::start(ssa, cfg, &mut self.constants);
        // The constants lattice is three levels deep, so the run always
        // settles, and nothing stops it.
        flow.settle(ssa, cfg, &mut self.constants);
        SccpResult {
            values: mem::take(&mut self.constants.values),
            executable_blocks: flow.into_blocks(),
        }
    }
}

/// The constants lattice ([`ScalarValue`]) and its transfer: what
/// [`ConstantPropagation`] runs.
struct Constants<T: Target> {
    /// Current value for each SSA variable.
    values: BTreeMap<SsaVarId, ScalarValue<T>>,
    /// The machine the analysed function computes on.
    machine: Machine,
}

impl<T: Target> Domain<T> for Constants<T> {
    /// A value nothing in the body defines (an argument, a register live on
    /// entry, a local the entry holds) is an input: computed, and unknown
    /// forever, so it starts at `Bottom`. Every other value starts at `Top`
    /// until its definition is evaluated. Starting an input at `Top` would
    /// stall a branch on it: a terminator waits for an uncomputed operand,
    /// and an input is never computed.
    fn start(&mut self, ssa: &SsaFunction<T>) {
        self.values.clear();
        let defined = ssa.body_definitions();
        for var in ssa.variables() {
            let initial_value = if defined.contains(var.id().index()) {
                ScalarValue::Top
            } else {
                ScalarValue::Bottom
            };
            self.values.insert(var.id(), initial_value);
        }
    }

    fn reach_phi(&mut self, phi: &PhiNode, block: usize, _ssa: &SsaFunction<T>, flow: &mut Flow) {
        let value = self.evaluate_phi(phi, block, flow);
        self.update_value(phi.result(), &value, flow);
    }

    /// The phi is evaluated whole again: it meets what it held, so an operand
    /// the revision does not bring changes nothing.
    fn revise_phi(
        &mut self,
        phi: &PhiNode,
        block: usize,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
        _revision: Revision,
    ) {
        self.reach_phi(phi, block, ssa, flow);
    }

    fn evaluate(
        &mut self,
        instr: &SsaInstruction<T>,
        _block: usize,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
        _cause: Cause,
    ) -> bool {
        self.update_instruction_defs(instr, ssa, flow)
    }

    fn computed(&self, var: SsaVarId) -> bool {
        !matches!(self.get_value(var), ScalarValue::Top)
    }

    /// A constant is proved to be itself; nothing is proved of any other
    /// value.
    fn known(&self, var: SsaVarId) -> Option<(ValueRange, Congruence)> {
        match self.get_value(var) {
            ScalarValue::Constant(constant) => constant
                .as_i64()
                .map(|value| (ValueRange::constant(value), Congruence::exact(value))),
            ScalarValue::Top | ScalarValue::Bottom => None,
        }
    }
}

impl<T: Target> Constants<T> {
    /// Evaluates a phi node to get its current value.
    ///
    /// This is the key to SCCP's precision: we only consider operands from
    /// **executable edges**, not just reachable blocks. This allows us to
    /// propagate constants through conditional branches more precisely.
    ///
    /// For example, if we have:
    /// ```text
    /// B0: if (true) goto B1 else goto B2
    /// B1: x = 5; goto B3
    /// B2: x = 10; goto B3
    /// B3: y = phi(x from B1, x from B2)
    /// ```
    /// Even though B3 is reachable, only the edge B1→B3 is executable (because
    /// the branch condition is constant true). So y = 5, not bottom.
    ///
    /// # Arguments
    ///
    /// * `phi` - The phi node to evaluate
    /// * `block_id` - The block containing this phi node (needed to check edge executability)
    /// * `flow` - The run, for which edges are executable
    fn evaluate_phi(&self, phi: &PhiNode, block_id: usize, flow: &Flow) -> ScalarValue<T> {
        let mut result = ScalarValue::Top;
        let mut has_executable_operand = false;

        for operand in phi.operands() {
            let pred = operand.predecessor();

            // The key SCCP insight: only consider this operand if the specific
            // edge (pred -> block_id) is executable, not just if pred is reachable.
            if !flow.edge(pred, block_id) {
                continue;
            }

            has_executable_operand = true;

            // A loop's back edge is an edge like any other. What it carries is
            // the value its operand holds over every trip at once: the lattice
            // only falls, and each fall revisits the phi, so a value that
            // differs on a later trip (a Fibonacci loop's `b = phi(1, a + b)`)
            // is `Bottom` by the fixpoint, and one the loop carries unchanged
            // (`x = phi(c, x)`) stays `c`.
            result = result.meet(&self.get_value(operand.value()));

            // Early exit if already bottom
            if result.is_bottom() {
                break;
            }
        }

        // If no operands were from executable edges, return Top (no information yet)
        if !has_executable_operand {
            return ScalarValue::Top;
        }

        result
    }

    /// Evaluates an SSA instruction to get its result value.
    ///
    /// This performs abstract interpretation of the instruction, computing
    /// what value the result would have given the current lattice values
    /// of the operands. Delegates to [`Machine::evaluate_with_operand_layouts`]
    /// for arithmetic dispatch, each operand read as its type declares it,
    /// while handling lattice Top/Bottom propagation locally. A `None`
    /// from the shared evaluator is disambiguated by whether any operand was `Top`:
    /// an unresolved operand keeps the result at `Top` (still unknown), whereas a
    /// genuinely non-constant operand drives it to `Bottom`.
    ///
    /// # Arguments
    ///
    /// * `op` - The instruction operation to abstractly evaluate.
    /// * `dest` - What `op`'s destination declares, if known.
    /// * `ssa` - The function declaring the operands' types.
    ///
    /// # Returns
    ///
    /// The lattice value of the instruction's result.
    fn evaluate_instruction(
        &self,
        op: &SsaOp<T>,
        dest: Destination,
        ssa: &SsaFunction<T>,
    ) -> ScalarValue<T> {
        // Copy propagates the source's lattice value directly.
        if let SsaOp::Copy { src, .. } = op {
            return self.get_value(*src);
        }

        // Delegate arithmetic to the shared constant evaluator.
        // Track whether any operand was Top (unknown) vs Bottom (varying)
        // so the lattice result is correct.
        let mut saw_top = false;
        // Each operand is read as its type declares it, as the constant
        // evaluator reads it: a vector's elements at their declared width.
        let result = self.machine.evaluate_with_operand_layouts(
            op,
            dest,
            |var| match self.get_value(var) {
                ScalarValue::Constant(c) => Some(c),
                ScalarValue::Top => {
                    saw_top = true;
                    None
                }
                ScalarValue::Bottom => None,
            },
            |var| OperandLayout::of(ssa, var),
        );

        match result {
            Some(c) => ScalarValue::Constant(c),
            // If the shared evaluator returned None but an operand was Top,
            // the result is still unknown (Top), not varying (Bottom).
            None if saw_top => ScalarValue::Top,
            None => ScalarValue::Bottom,
        }
    }

    /// Evaluates an instruction and records the lattice value of each result.
    ///
    /// An operation whose results fold one by one (the double-width
    /// arithmetic, the exact float functions of several results, a
    /// computation's data and status: [`SsaOp::folds_results`]) gives
    /// each result that folds its own value, its operands read as their types
    /// declare them ([`Machine::evaluate_results_with_operand_layouts`]), and
    /// each other result the value of an unknown. Any other instruction's primary
    /// destination receives the evaluated value, and its further defs (a flags
    /// output) are forced to `Bottom`, since SCCP models the primary result
    /// alone for it.
    ///
    /// # Arguments
    ///
    /// * `instr` - The instruction whose defined variables are updated.
    /// * `ssa` - The function declaring the destination's type.
    /// * `flow` - The run, told of each value that moved.
    ///
    /// # Returns
    ///
    /// Whether the primary result of an instruction that models it alone
    /// moved: its flags are read through it ([`Domain::evaluate`]). Each
    /// result of one that folds them one by one is a value of its own.
    fn update_instruction_defs(
        &mut self,
        instr: &SsaInstruction<T>,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
    ) -> bool {
        if instr.op().folds_results() {
            let mut saw_top = false;
            let mut saw_bottom = false;
            let results = self
                .machine
                .evaluate_results_with_operand_layouts(
                    instr.op(),
                    |var| match self.get_value(var) {
                        ScalarValue::Constant(c) => Some(c),
                        ScalarValue::Top => {
                            saw_top = true;
                            None
                        }
                        ScalarValue::Bottom => {
                            saw_bottom = true;
                            None
                        }
                    },
                    |var| OperandLayout::of(ssa, var),
                )
                .unwrap_or_default();
            // A varying operand makes a result that does not fold vary; an
            // operand not yet reached leaves it unknown; constants the
            // arithmetic has no value for (a zero divisor) vary.
            let unknown = if saw_top && !saw_bottom {
                ScalarValue::Top
            } else {
                ScalarValue::Bottom
            };
            for def in instr.defs() {
                match results.iter().find(|(result, _)| *result == def) {
                    Some((_, value)) => {
                        self.update_value(def, &ScalarValue::Constant(value.clone()), flow)
                    }
                    None => self.update_value(def, &unknown, flow),
                };
            }
            return false;
        }
        let primary = instr.op().dest();
        let value =
            self.evaluate_instruction(instr.op(), Destination::of_operation(ssa, instr.op()), ssa);
        let mut moved = false;
        for def in instr.defs() {
            if Some(def) == primary {
                moved |= self.update_value(def, &value, flow);
            } else {
                self.update_value(def, &ScalarValue::Bottom, flow);
            }
        }
        moved
    }

    /// Gets the current value of a variable.
    fn get_value(&self, var: SsaVarId) -> ScalarValue<T> {
        self.values.get(&var).cloned().unwrap_or_default()
    }

    /// Meets a new value into a variable, recording it moved if it changed.
    ///
    /// The stored value is replaced by `old.meet(new)` rather than by `new`
    /// outright, so a variable can only ever descend the lattice
    /// (`Top -> Constant -> Bottom`). That monotonicity is what guarantees the
    /// fixpoint terminates. The variable is recorded moved only when the meet
    /// actually changed it, avoiding redundant re-evaluation.
    ///
    /// # Arguments
    ///
    /// * `var` - The variable to update.
    /// * `new_value` - The newly computed value to meet into the current one.
    /// * `flow` - The run, told of the move.
    ///
    /// # Returns
    ///
    /// Whether the value changed.
    fn update_value(&mut self, var: SsaVarId, new_value: &ScalarValue<T>, flow: &mut Flow) -> bool {
        let old_value = self.values.get(&var).cloned().unwrap_or_default();
        let final_value = old_value.meet(new_value);
        if final_value == old_value {
            return false;
        }
        self.values.insert(var, final_value);
        flow.moved(var);
        true
    }
}

/// Scalar value in the SCCP lattice.
///
/// This forms a simple three-level lattice:
/// - Top: No information (might be any value)
/// - Constant: Known compile-time constant
/// - Bottom: Not a constant (multiple possible values)
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ScalarValue<T: Target> {
    /// No information yet (top of lattice).
    #[default]
    Top,
    /// Known constant value.
    Constant(ConstValue<T>),
    /// Multiple possible values (bottom of lattice).
    Bottom,
}

impl<T: Target> ScalarValue<T> {
    /// Returns `true` if this is the top element.
    #[must_use]
    pub const fn is_top(&self) -> bool {
        matches!(self, Self::Top)
    }

    /// Returns `true` if this is the bottom element.
    #[must_use]
    pub const fn is_bottom(&self) -> bool {
        matches!(self, Self::Bottom)
    }

    /// Returns `true` if this is a known constant.
    #[must_use]
    pub const fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }

    /// Returns the constant value if this is a constant.
    #[must_use]
    pub const fn as_constant(&self) -> Option<&ConstValue<T>> {
        match self {
            Self::Constant(c) => Some(c),
            _ => None,
        }
    }
}

impl<T: Target> MeetSemiLattice for ScalarValue<T> {
    fn meet(&self, other: &Self) -> Self {
        match (self, other) {
            // Top meets anything yields the other
            (Self::Top, x) | (x, Self::Top) => x.clone(),

            // Same constants stay constant
            (Self::Constant(a), Self::Constant(b)) if a == b => Self::Constant(a.clone()),

            // Different constants or anything with bottom yields bottom
            _ => Self::Bottom,
        }
    }

    fn is_bottom(&self) -> bool {
        matches!(self, Self::Bottom)
    }
}

/// Results of SCCP analysis.
#[derive(Debug, Clone)]
pub struct SccpResult<T: Target> {
    /// Value for each SSA variable.
    values: BTreeMap<SsaVarId, ScalarValue<T>>,
    /// Blocks determined to be executable.
    executable_blocks: BitSet,
}

impl<T: Target> SccpResult<T> {
    /// Creates an empty SCCP result.
    ///
    /// This is useful for testing or when no analysis has been performed.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            values: BTreeMap::new(),
            executable_blocks: BitSet::new(0),
        }
    }

    /// Gets the value of an SSA variable.
    #[must_use]
    pub fn get_value(&self, var: SsaVarId) -> Option<&ScalarValue<T>> {
        self.values.get(&var)
    }

    /// Returns `true` if a variable is known to be constant.
    #[must_use]
    pub fn is_constant(&self, var: SsaVarId) -> bool {
        self.values
            .get(&var)
            .is_some_and(|v| matches!(v, ScalarValue::Constant(_)))
    }

    /// Returns the constant value of a variable if known.
    #[must_use]
    pub fn constant_value(&self, var: SsaVarId) -> Option<&ConstValue<T>> {
        self.values.get(&var).and_then(|v| match v {
            ScalarValue::Constant(c) => Some(c),
            _ => None,
        })
    }

    /// Returns `true` if a block is executable (reachable).
    ///
    /// An out-of-range `block` index (past the analyzed `block_count`) is
    /// reported `false` rather than panicking - terminator targets may be
    /// dangling and callers should treat unknown blocks as unreachable.
    #[must_use]
    pub fn is_block_executable(&self, block: usize) -> bool {
        block < self.executable_blocks.len() && self.executable_blocks.contains(block)
    }

    /// Returns an iterator over all constant variables.
    pub fn constants(&self) -> impl Iterator<Item = (SsaVarId, &ConstValue<T>)> {
        self.values.iter().filter_map(|(var, val)| match val {
            ScalarValue::Constant(c) => Some((*var, c)),
            _ => None,
        })
    }

    /// Returns an iterator over all executable blocks.
    pub fn executable_blocks(&self) -> impl Iterator<Item = usize> + '_ {
        self.executable_blocks.iter()
    }

    /// Returns the number of variables found to be constant.
    #[must_use]
    pub fn constant_count(&self) -> usize {
        self.values
            .values()
            .filter(|v| matches!(v, ScalarValue::Constant(_)))
            .count()
    }

    /// Returns the number of executable blocks.
    #[must_use]
    pub fn executable_block_count(&self) -> usize {
        self.executable_blocks.count()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{
        analysis::{cfg::SsaCfg, dataflow::lattice::MeetSemiLattice},
        ir::{
            SwitchCases,
            block::SsaBlock,
            exception::{BlockRange, SsaExceptionHandler},
            function::SsaFunction,
            instruction::SsaInstruction,
            lanes::VectorConst,
            ops::{
                CmpKind, Computation, FlagCondition, FlagsMask, Kernel, LaneControl, SsaOp,
                VectorBinaryKind, VectorElement, VectorPredicateLayout, VectorRounding,
                VectorStatus,
            },
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::{DefSite, SsaVarId, VariableOrigin},
        },
        target::VectorTailPolicy,
        testing::{MACHINE, MockTarget, MockType},
    };

    type Sv = ScalarValue<MockTarget>;

    /// **Each result of the double-width arithmetic has its own value.** A
    /// product of constants is two constants; a division by a zero constant
    /// has no value and both its results vary.
    #[test]
    fn each_wide_result_has_its_own_value() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        for index in 0..8u16 {
            ssa.create_variable(
                VariableOrigin::Local(index),
                0,
                DefSite::instruction(0, usize::from(index)),
                MockType::I32,
            );
        }
        let var = SsaVarId::from_index;
        let mut b0 = SsaBlock::new(0);
        for op in [
            SsaOp::Const {
                dest: var(0),
                value: ConstValue::I32(-3),
            },
            SsaOp::Const {
                dest: var(1),
                value: ConstValue::I32(5),
            },
            SsaOp::WideMul {
                low: var(2),
                high: var(3),
                left: var(0),
                right: var(1),
                unsigned: false,
            },
            SsaOp::Const {
                dest: var(4),
                value: ConstValue::I32(0),
            },
            SsaOp::WideDiv {
                quotient: var(5),
                remainder: var(6),
                high: var(0),
                low: var(1),
                divisor: var(4),
                unsigned: false,
            },
            SsaOp::returns(Some(var(2))),
        ] {
            b0.add_instruction(SsaInstruction::synthetic(op));
        }
        ssa.add_block(b0);
        ssa.recompute_uses();

        let cfg = SsaCfg::from_ssa(&ssa);
        let mut sccp: ConstantPropagation<MockTarget> = ConstantPropagation::new(MACHINE);
        let result = sccp.analyze(&ssa, &cfg);
        assert_eq!(result.constant_value(var(2)), Some(&ConstValue::I32(-15)));
        assert_eq!(result.constant_value(var(3)), Some(&ConstValue::I32(-1)));
        assert_eq!(result.get_value(var(5)), Some(&Sv::Bottom));
        assert_eq!(result.get_value(var(6)), Some(&Sv::Bottom));
    }

    /// **A computation over lanes gives its status a value where its data
    /// has none.** `vfadd.vv` of two doubles at a length of one leaves its
    /// agnostic tail element unspecified, so its data is no constant; the one
    /// element executed, `1 + 2^-60`, is inexact, so its status is 1.
    #[test]
    fn a_lane_status_folds_where_the_data_does_not() {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        let types = [
            MockType::U64,
            MockType::U64,
            MockType::V2F64,
            MockType::V2F64,
            MockType::V2F64,
            MockType::V2F64,
            MockType::U8,
        ];
        for (index, var_type) in (0u16..).zip(types) {
            ssa.create_variable(
                VariableOrigin::Local(index),
                0,
                DefSite::instruction(0, usize::from(index)),
                var_type,
            );
        }
        let var = SsaVarId::from_index;
        let doubles = |values: [f64; 2]| {
            ConstValue::Vector(
                VectorConst::from_lanes(64, values.map(|value| u128::from(value.to_bits())))
                    .unwrap(),
            )
        };
        let mut b0 = SsaBlock::new(0);
        for op in [
            SsaOp::Const {
                dest: var(0),
                value: ConstValue::U64(0),
            },
            SsaOp::Const {
                dest: var(1),
                value: ConstValue::U64(1),
            },
            SsaOp::Const {
                dest: var(3),
                value: doubles([1.0, 1.0]),
            },
            SsaOp::Const {
                dest: var(4),
                value: doubles([2.0f64.powi(-60), 1.0]),
            },
            SsaOp::compute(
                Computation {
                    kernel: Kernel::Binary(VectorBinaryKind::Add),
                    element: VectorElement::float(64),
                    predicate: VectorPredicateLayout::Packed,
                    rounding: VectorRounding::None,
                    status: VectorStatus::FloatingExceptions,
                    canonical_nan: true,
                    lanes: Some(LaneControl {
                        mask_tail: false,
                        tail: VectorTailPolicy::Agnostic,
                        inactive: None,
                        no_passthrough: false,
                    }),
                },
                vec![var(5), var(6)],
                vec![var(0), var(1), var(2), var(3), var(4)],
            ),
            SsaOp::returns(Some(var(6))),
        ] {
            b0.add_instruction(SsaInstruction::synthetic(op));
        }
        ssa.add_block(b0);
        ssa.recompute_uses();

        let cfg = SsaCfg::from_ssa(&ssa);
        let mut sccp: ConstantPropagation<MockTarget> = ConstantPropagation::new(MACHINE);
        let result = sccp.analyze(&ssa, &cfg);
        assert_eq!(result.constant_value(var(6)), Some(&ConstValue::U8(1)));
        assert_eq!(result.constant_value(var(5)), None);
    }

    /// `B0: jump B1` / `B1 (try): leave B3` / `B2 (finally): endfinally` /
    /// `B3: y = 5; ret y`.
    ///
    /// A `leave` runs the `finally` and `endfinally` resumes at the leave's
    /// target: code after a `try`/`finally` runs. Read as a terminator with no
    /// successors, `endfinally` left every block after it unexecutable, and a
    /// value merging with that code was folded to the constant from before it.
    #[test]
    fn code_after_a_finally_is_executable() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let y = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(3, 0),
            MockType::I32,
        );
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);
        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::Leave { target: 3 }));
        ssa.add_block(b1);
        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(SsaInstruction::synthetic(SsaOp::EndFinally));
        ssa.add_block(b2);
        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: y,
            value: ConstValue::I32(5),
        }));
        b3.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(y))));
        ssa.add_block(b3);
        ssa.set_exception_handlers(vec![SsaExceptionHandler {
            flags: 2,
            try_offset: 0,
            try_length: 0,
            handler_offset: 0,
            handler_length: 0,
            class_token_or_filter: 0,
            protected_range: BlockRange::new(1, 2),
            handler_range: BlockRange::new(2, 3),
            filter_range: None,
            selector: None,
            guards_itself: false,
        }]);
        ssa.recompute_uses();

        let cfg = SsaCfg::from_ssa(&ssa);
        let result = ConstantPropagation::<MockTarget>::new(MACHINE).analyze(&ssa, &cfg);

        assert!(result.is_block_executable(3), "the leave's target runs");
        assert_eq!(result.constant_value(y), Some(&ConstValue::I32(5)));
    }
    type Cv = ConstValue<MockTarget>;

    /// **A branch on an input runs both arms.** A register live on entry and
    /// a version-0 local the entry holds are defined by nothing in the body:
    /// inputs, unknown from the start. A branch on either may go either way,
    /// so both of its arms are executable; an input left as "not yet
    /// computed" would stall the branch and leave neither.
    #[test]
    fn a_branch_on_an_input_runs_both_arms() {
        for origin in [VariableOrigin::EntryLiveIn, VariableOrigin::Local(0)] {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
            let input = ssa.create_variable(origin, 0, DefSite::entry(), MockType::Bool);
            let mut b0 = SsaBlock::new(0);
            b0.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
                condition: input,
                true_target: 1,
                false_target: 2,
            }));
            ssa.add_block(b0);
            for arm in [1, 2] {
                let mut block = SsaBlock::new(arm);
                block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
                ssa.add_block(block);
            }
            ssa.recompute_uses();

            let cfg = SsaCfg::from_ssa(&ssa);
            let result = ConstantPropagation::<MockTarget>::new(MACHINE).analyze(&ssa, &cfg);
            assert!(
                result.is_block_executable(1) && result.is_block_executable(2),
                "{origin:?}: both arms run"
            );
        }
    }

    /// A merge whose arms produce the *same* constant must fold to that
    /// constant. This is the whole point of SCCP's phi handling.
    ///
    /// `B0: branch -> B1, B2` / `B1: x = 7` / `B2: y = 7` / `B3: p = phi(x, y)`.
    /// Classifying an edge as a back edge by "the target was already executable"
    /// is true of the *second* incoming edge of any join, so `p`'s second operand
    /// gets substituted with Bottom and the merge collapses.
    #[test]
    fn a_diamond_whose_arms_agree_folds_to_that_constant() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let mk = |ssa: &mut SsaFunction<MockTarget>, o: u16, b: usize, i: usize| {
            ssa.create_variable(
                VariableOrigin::Local(o),
                0,
                DefSite::instruction(b, i),
                MockType::I32,
            )
        };
        let cond = mk(&mut ssa, 0, 0, 0);
        let x = mk(&mut ssa, 1, 1, 0);
        let y = mk(&mut ssa, 2, 2, 0);
        let p = ssa.create_variable(VariableOrigin::Local(3), 0, DefSite::phi(3), MockType::I32);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: cond,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition: cond,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);

        for (block_id, var) in [(1usize, x), (2usize, y)] {
            let mut block = SsaBlock::new(block_id);
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                dest: var,
                value: ConstValue::I32(7),
            }));
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 3 }));
            ssa.add_block(block);
        }

        let mut b3 = SsaBlock::new(3);
        let mut phi = PhiNode::new(p, VariableOrigin::Local(3));
        phi.add_operand(PhiOperand::new(x, 1));
        phi.add_operand(PhiOperand::new(y, 2));
        b3.add_phi(phi);
        b3.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(p))));
        ssa.add_block(b3);
        ssa.recompute_uses();

        let cfg = SsaCfg::from_ssa(&ssa);
        let result = ConstantPropagation::<MockTarget>::new(MACHINE).analyze(&ssa, &cfg);

        assert_eq!(
            result.constant_value(p),
            Some(&ConstValue::I32(7)),
            "both arms of the diamond produce 7, so the merge is 7"
        );
    }

    /// **A value a loop changes each trip is not its first trip's.** `B0: c =
    /// 1; jump B1` / `B1: p = phi(c@B0, t@B1); t = p + c; jump B1`: the back
    /// edge brings `t`, which falls to `Bottom` once it is computed of `p`, and
    /// takes `p` with it.
    #[test]
    fn a_loop_carried_phi_is_not_constant() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 3);
        let c = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let p = ssa.create_variable(VariableOrigin::Local(1), 0, DefSite::phi(1), MockType::I32);
        let t = ssa.create_variable(
            VariableOrigin::Local(2),
            0,
            DefSite::instruction(1, 0),
            MockType::I32,
        );

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: c,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(p, VariableOrigin::Local(1));
        phi.add_operand(PhiOperand::new(c, 0));
        phi.add_operand(PhiOperand::new(t, 1));
        b1.add_phi(phi);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::Add {
            dest: t,
            left: p,
            right: c,
            flags: None,
        }));
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b1);
        ssa.recompute_uses();

        let cfg = SsaCfg::from_ssa(&ssa);
        let result = ConstantPropagation::<MockTarget>::new(MACHINE).analyze(&ssa, &cfg);

        assert_eq!(
            result.constant_value(p),
            None,
            "p takes 1 then 2 then 3 ... and must not be folded to its first value"
        );
    }

    /// **A value a loop carries unchanged keeps its constant.** `B0: c = 7;
    /// jump B1` / `B1: x = phi(c@B0, x@B2); branch n, B2, B3` / `B2: jump B1` /
    /// `B3: return x`, `n` an argument: `x` is 7 on every trip, which taking
    /// the back edge's operand as unknown would have lost.
    #[test]
    fn a_value_a_loop_carries_unchanged_keeps_its_constant() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 2);
        let n = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let c = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let x = ssa.create_variable(VariableOrigin::Local(1), 0, DefSite::phi(1), MockType::I32);
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: c,
            value: ConstValue::I32(7),
        }));
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);
        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(x, VariableOrigin::Local(1));
        phi.add_operand(PhiOperand::new(c, 0));
        phi.add_operand(PhiOperand::new(x, 2));
        b1.add_phi(phi);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition: n,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);
        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b2);
        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(x))));
        ssa.add_block(b3);
        ssa.recompute_uses();
        let cfg = SsaCfg::from_ssa(&ssa);
        let result = ConstantPropagation::<MockTarget>::new(MACHINE).analyze(&ssa, &cfg);
        assert_eq!(result.constant_value(x), Some(&ConstValue::I32(7)));
        assert!(result.is_block_executable(2) && result.is_block_executable(3));
    }

    /// **Every conditional terminator is decided as the range fixpoint decides
    /// it.** `B0: a = 3; b = 5; if (a < b) goto B1 else B2`: only `B1` runs.
    /// `switch (s)` with `s = -1` takes its default, a negative selector read
    /// unsigned lying past every case; with `s = 1`, its second case.
    #[test]
    fn every_conditional_terminator_is_decided_by_the_one_decider() {
        let build = |terminator: &dyn Fn(SsaVarId, SsaVarId) -> SsaOp<MockTarget>| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
            let (a, b) = (
                ssa.create_variable(
                    VariableOrigin::Local(0),
                    0,
                    DefSite::instruction(0, 0),
                    MockType::I32,
                ),
                ssa.create_variable(
                    VariableOrigin::Local(1),
                    0,
                    DefSite::instruction(0, 1),
                    MockType::I32,
                ),
            );
            (ssa, a, b, terminator(a, b))
        };
        let run = |terminator: &dyn Fn(SsaVarId, SsaVarId) -> SsaOp<MockTarget>,
                   values: [i32; 2]| {
            let (mut ssa, a, b, terminator) = build(terminator);
            let mut b0 = SsaBlock::new(0);
            for (dest, value) in [(a, values[0]), (b, values[1])] {
                b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                    dest,
                    value: ConstValue::I32(value),
                }));
            }
            b0.add_instruction(SsaInstruction::synthetic(terminator));
            ssa.add_block(b0);
            for index in 1..4 {
                let mut block = SsaBlock::new(index);
                block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
                ssa.add_block(block);
            }
            ssa.recompute_uses();
            let cfg = SsaCfg::from_ssa(&ssa);
            let result = ConstantPropagation::<MockTarget>::new(MACHINE).analyze(&ssa, &cfg);
            (1..4)
                .filter(|block| result.is_block_executable(*block))
                .collect::<Vec<_>>()
        };
        let compare = |left, right| SsaOp::BranchCmp {
            left,
            right,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 1,
            false_target: 2,
        };
        assert_eq!(run(&compare, [3, 5]), vec![1]);
        assert_eq!(run(&compare, [5, 3]), vec![2]);
        let switch = |selector, _| SsaOp::Switch {
            value: selector,
            cases: SwitchCases::dense(vec![1, 2]),
            default: 3,
        };
        assert_eq!(run(&switch, [-1, 0]), vec![3], "a negative selector");
        assert_eq!(run(&switch, [1, 0]), vec![2]);
    }

    /// Pins the SCCP value lattice: `Top` is the identity, equal constants
    /// survive, and unequal constants or any `Bottom` fall to `Bottom`.
    #[test]
    fn test_scalar_value_meet() {
        // Top meets anything yields the other
        assert_eq!(
            Sv::Top.meet(&Sv::Constant(Cv::I32(5))),
            Sv::Constant(Cv::I32(5))
        );

        // Same constants stay constant
        assert_eq!(
            Sv::Constant(Cv::I32(5)).meet(&Sv::Constant(Cv::I32(5))),
            Sv::Constant(Cv::I32(5))
        );

        // Different constants become bottom
        assert_eq!(
            Sv::Constant(Cv::I32(5)).meet(&Sv::Constant(Cv::I32(10))),
            Sv::Bottom
        );

        // Bottom meets anything yields bottom
        assert_eq!(Sv::Bottom.meet(&Sv::Constant(Cv::I32(5))), Sv::Bottom);
    }

    /// The `is_top`/`is_constant`/`is_bottom`/`as_constant` accessors report the
    /// correct lattice level for each `ScalarValue` variant.
    #[test]
    fn test_scalar_value_accessors() {
        let top: Sv = Sv::Top;
        let const_val: Sv = Sv::Constant(Cv::I32(42));
        let bottom: Sv = Sv::Bottom;

        assert!(top.is_top());
        assert!(!top.is_constant());
        assert!(!top.is_bottom());

        assert!(!const_val.is_top());
        assert!(const_val.is_constant());
        assert!(!const_val.is_bottom());
        assert_eq!(const_val.as_constant(), Some(&ConstValue::I32(42)));

        assert!(!bottom.is_top());
        assert!(!bottom.is_constant());
        assert!(bottom.is_bottom());
    }

    /// The `SccpResult` query surface reports constants, constant values,
    /// executable blocks, and counts, and treats out-of-range blocks as unreachable.
    #[test]
    fn test_sccp_result() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let v2 = SsaVarId::from_index(2);

        let mut values: BTreeMap<SsaVarId, Sv> = BTreeMap::new();
        values.insert(v0, Sv::Constant(Cv::I32(42)));
        values.insert(v1, Sv::Bottom);
        values.insert(v2, Sv::Top);

        let mut executable_blocks = BitSet::new(3);
        executable_blocks.insert(0);
        executable_blocks.insert(1);

        let result = SccpResult {
            values,
            executable_blocks,
        };

        assert!(result.is_constant(v0));
        assert!(!result.is_constant(v1));
        assert!(!result.is_constant(v2));

        assert_eq!(result.constant_value(v0), Some(&ConstValue::I32(42)));
        assert_eq!(result.constant_value(v1), None);

        assert!(result.is_block_executable(0));
        assert!(result.is_block_executable(1));
        assert!(!result.is_block_executable(2));
        // Out-of-range index is reported unreachable, never a panic.
        assert!(!result.is_block_executable(9_999));

        assert_eq!(result.constant_count(), 1);
        assert_eq!(result.executable_block_count(), 2);
    }

    /// A terminator whose target block was never recovered is treated as
    /// unreachable rather than panicking on an out-of-range bitset index.
    #[test]
    fn out_of_range_branch_targets_do_not_panic() {
        // A terminator may reference a block that was never recovered. SCCP's
        // `executable_blocks` bitset is sized to `block_count`, so an
        // out-of-range target index must be treated as unreachable rather than
        // reaching the asserting `BitSet::contains`. The condition is an
        // unconstrained argument (`Bottom`), so both edges - including the
        // dangling one - are explored.
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let cond = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition: cond,
            true_target: 1,
            // Block 99 does not exist - only blocks 0 and 1 are present.
            false_target: 99,
        }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(b1);
        ssa.recompute_uses();

        let cfg = SsaCfg::from_ssa(&ssa);
        let mut sccp: ConstantPropagation<MockTarget> = ConstantPropagation::new(MACHINE);
        let result = sccp.analyze(&ssa, &cfg);

        // Real blocks reachable, the dangling target never marked executable.
        assert!(result.is_block_executable(0));
        assert!(result.is_block_executable(1));
        assert!(!result.is_block_executable(99));
    }

    /// **A branch on a word the code composes of flag bits takes the edge its
    /// bit states.** `InsertFlag` sets the zero flag in a word of none: the
    /// word is `8`, and read as the result of the arithmetic that set flags,
    /// a nonzero value, `jz` would not be taken. The word describes no
    /// result: the zero bit is set, and `jz` is taken. A word of no flags
    /// set, `0`, read as a zero result, took `jz`; its zero bit is clear.
    #[test]
    fn a_composed_flags_word_takes_the_edge_its_bit_states() {
        let run = |ops: Vec<SsaOp<MockTarget>>, types: &[MockType]| {
            let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
            for (index, ty) in types.iter().enumerate() {
                ssa.create_variable(
                    VariableOrigin::Local(u16::try_from(index).unwrap_or(u16::MAX)),
                    0,
                    DefSite::instruction(0, index),
                    *ty,
                );
            }
            let mut b0 = SsaBlock::new(0);
            for op in ops {
                b0.add_instruction(SsaInstruction::synthetic(op));
            }
            ssa.add_block(b0);
            for index in [1, 2] {
                let mut block = SsaBlock::new(index);
                block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
                ssa.add_block(block);
            }
            ssa.recompute_uses();
            let cfg = SsaCfg::from_ssa(&ssa);
            let mut sccp: ConstantPropagation<MockTarget> = ConstantPropagation::new(MACHINE);
            let result = sccp.analyze(&ssa, &cfg);
            (result.is_block_executable(1), result.is_block_executable(2))
        };
        let var = SsaVarId::from_index;
        let composed = run(
            vec![
                SsaOp::Const {
                    dest: var(0),
                    value: ConstValue::U64(0),
                },
                SsaOp::Const {
                    dest: var(1),
                    value: ConstValue::True,
                },
                SsaOp::InsertFlag {
                    dest: var(2),
                    base: var(0),
                    bit: var(1),
                    mask: FlagsMask::ZERO,
                },
                SsaOp::BranchFlags {
                    flags: var(2),
                    condition: FlagCondition::Zero,
                    true_target: 1,
                    false_target: 2,
                },
            ],
            &[MockType::U64, MockType::Bool, MockType::U64],
        );
        assert_eq!(composed, (true, false), "the set zero bit takes jz");
        let cleared = run(
            vec![
                SsaOp::Const {
                    dest: var(0),
                    value: ConstValue::U64(0),
                },
                SsaOp::Const {
                    dest: var(1),
                    value: ConstValue::False,
                },
                SsaOp::InsertFlag {
                    dest: var(2),
                    base: var(0),
                    bit: var(1),
                    mask: FlagsMask::ZERO,
                },
                SsaOp::BranchFlags {
                    flags: var(2),
                    condition: FlagCondition::Zero,
                    true_target: 1,
                    false_target: 2,
                },
            ],
            &[MockType::U64, MockType::Bool, MockType::U64],
        );
        assert_eq!(
            cleared,
            (false, true),
            "the clear zero bit of a zero word falls through jz"
        );
    }
}

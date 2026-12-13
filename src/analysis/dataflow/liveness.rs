//! Live variable analysis using the dataflow framework.
//!
//! A variable is *live* at a program point if there exists a path from that
//! point to a use of the variable without passing through a definition of the
//! variable. In SSA form, since each variable is defined exactly once, this
//! simplifies to: a variable is live if it will be used on some future path.
//!
//! # Uses
//!
//! - **Dead code elimination**: If a definition's result is never live, it's dead
//! - **Register allocation**: Variables live simultaneously need different registers
//! - **Debugging**: Determine which variables can be inspected at a breakpoint
//!
//! # Algorithm
//!
//! This is a backward data flow analysis using the generic framework:
//!
//! ## Dataflow Equations
//!
//! | Set | Definition |
//! |-----|------------|
//! | `USE[B]` | Variables used in B before any definition |
//! | `DEF[B]` | Variables defined in B (phi nodes + instruction defs) |
//! | `OUT[B]` | `∪ { IN(s) for s in succ(B) ∪ handlers(B) }` |
//! | `IN[B]` | `USE[B] ∪ (OUT[B] \\ DEF[B])` |
//!
//! `handlers(B)` are the handler and filter entries a throw from inside `B`
//! reaches ([`FunctionRoots::exceptional_successors`]): a value a handler reads
//! is live across every block of its protected region, not only its guard.
//!
//! [`FunctionRoots::exceptional_successors`]: crate::analysis::exceptions::FunctionRoots::exceptional_successors
//!
//! ## PHI Operand Handling
//!
//! PHI operand uses are placed at the END of the predecessor block (ECMA-335 /
//! standard SSA semantics: phi copies execute at the predecessor's outgoing edge).
//! This ensures backward dataflow correctly propagates liveness from the predecessor
//! back through all intermediate blocks to the definition.
//!
//! ## Lattice
//!
//! The `LivenessResult` lattice uses `MeetSemiLattice` with:
//! - **Meet = union**: A variable is live if it's live on ANY successor path
//!   (may analysis - over-approximate liveness)
//! - **Boundary**: At function exit, no variables are live
//! - **Initial**: All blocks start with empty live sets

use std::collections::BTreeMap;

use crate::{
    analysis::dataflow::{
        framework::{DataFlowAnalysis, Direction},
        lattice::MeetSemiLattice,
    },
    bitset::BitSet,
    ir::{block::SsaBlock, function::SsaFunction, variable::SsaVarId},
    target::Target,
};

/// Live variable analysis.
///
/// Computes which variables are live at each program point.
/// A variable is live if its value may be used on some path from
/// that point forward.
///
/// # Example
///
/// ```rust
/// use analyssa::{
///     analysis::{
///         SsaCfg,
///         context::AnalysisContext,
///         dataflow::{DataFlowSolver, LiveVariables},
///     },
///     ir::SsaVarId,
///     testing,
/// };
///
/// // Block 1 defines the loop counter phi; block 2 returns it.
/// let ssa = testing::loop_counter_fixture();
/// let graph = SsaCfg::from_ssa(&ssa);
///
/// let analysis = LiveVariables::new(&ssa);
/// let solver = DataFlowSolver::new(analysis);
/// let results = solver
///     .solve(&ssa, &graph, &AnalysisContext::new(testing::MACHINE))
///     .unwrap();
///
/// // The counter is live on entry to block 2, because block 2 returns it.
/// let counter = SsaVarId::from_index(1);
/// let live_in = results.in_state(2).unwrap();
/// assert!(live_in.variables().any(|var| var == counter));
///
/// // Nothing is live after the return terminator.
/// assert_eq!(results.out_state(2).unwrap().variables().count(), 0);
/// ```
#[derive(Debug, Clone)]
pub struct LiveVariables {
    /// Number of variables in the function.
    num_vars: usize,
    /// USE sets for each block (variables used before definition).
    use_sets: Vec<BitSet>,
    /// DEF sets for each block (variables defined).
    def_sets: Vec<BitSet>,
    /// Values consumed by a successor's phi on each block's outgoing edges.
    ///
    /// `phi_out[b]` holds every variable that some successor of `b` reads as a
    /// phi operand on the edge from `b` - *including* ones `b` itself defines.
    /// See [`LiveVariables::live_out`] for why this cannot be recovered from the
    /// solver's `out_state`.
    phi_out: Vec<BitSet>,
    /// Values read at an instruction by a reader its operands do not show
    /// ([`LiveVariables::read_at`]), by `(block, index)`.
    read: BTreeMap<(usize, usize), Vec<SsaVarId>>,
}

impl LiveVariables {
    /// Precomputes the per-block USE and DEF sets that drive the backward solve.
    ///
    /// Runs in two phases. The first walks each block in isolation, recording
    /// every variable defined by a phi or an instruction into DEF and every use
    /// that occurs before a definition in the same block into USE - the classic
    /// upward-exposed use set. The second phase relocates phi-operand uses: an
    /// operand `v` on the edge from predecessor `p` is a use at the *end* of `p`,
    /// not at the phi, so it is added to `p`'s USE set (unless `p` already defines
    /// it) and unconditionally recorded in `phi_out[p]`. Keeping those two notions
    /// apart is what later lets [`LiveVariables::live_out`] recover a value that
    /// crosses an edge purely as a phi operand.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function whose blocks supply the USE/DEF/phi sets.
    ///
    /// # Returns
    ///
    /// An analysis primed for the dataflow solver.
    #[must_use]
    pub fn new<T: Target>(ssa: &SsaFunction<T>) -> Self {
        let num_vars = ssa.variable_count();
        let num_blocks = ssa.block_count();

        let mut use_sets = Vec::with_capacity(num_blocks);
        let mut def_sets = Vec::with_capacity(num_blocks);

        // Phase 1: Initialize use/def sets without PHI operands
        for block in ssa.blocks() {
            let mut uses = BitSet::new(num_vars);
            let mut defs = BitSet::new(num_vars);

            // Process phi nodes: they define variables
            for phi in block.phi_nodes() {
                if let Some(def_idx) = ssa.var_index(phi.result()) {
                    defs.insert(def_idx);
                }
            }

            // Process instructions in forward order
            for instr in block.instructions() {
                // Uses first (before def, since this is the "USE before DEF" set)
                instr.for_each_use(|use_var| {
                    if let Some(var_idx) = ssa.var_index(use_var)
                        && !defs.contains(var_idx)
                    {
                        uses.insert(var_idx);
                    }
                });

                // Then definition
                for def in instr.defs() {
                    if let Some(def_idx) = ssa.var_index(def) {
                        defs.insert(def_idx);
                    }
                }
            }

            use_sets.push(uses);
            def_sets.push(defs);
        }

        // Phase 2: Add PHI operand uses to their PREDECESSOR blocks.
        // A PHI operand `v<-B_pred` means variable v is used at the END
        // of B_pred (ECMA-335 / SSA semantics: phi copies happen at the
        // predecessor's outgoing edge). Placing the use in the predecessor
        // ensures backward dataflow propagates liveness from the predecessor
        // back through all intermediate blocks to the definition.
        let mut live = Self {
            num_vars,
            use_sets,
            def_sets,
            phi_out: vec![BitSet::new(num_vars); num_blocks],
            read: BTreeMap::new(),
        };
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                for op in phi.operands() {
                    live.read_on_exit(ssa, op.predecessor(), op.value());
                }
            }
        }
        live
    }

    /// Records that `value` is read on every edge out of `block`, after the
    /// block's last instruction, as a successor's phi reads its operand:
    /// live out of `block`, and live into it unless `block` defines it.
    ///
    /// Call it before the solve, for a reader the function's instructions do
    /// not show, such as an observer of the values an edge carries.
    pub fn read_on_exit<T: Target>(&mut self, ssa: &SsaFunction<T>, block: usize, value: SsaVarId) {
        let Some(index) = ssa.var_index(value) else {
            return;
        };
        // Recorded unconditionally, unlike the USE insert below: the value
        // crosses the edge whether or not `block` defines it, and a value
        // `block` defines is precisely the case the USE set must exclude but
        // live-out must not.
        if let Some(slot) = self.phi_out.get_mut(block) {
            slot.insert(index);
        }
        let defined = self
            .def_sets
            .get(block)
            .is_some_and(|set| set.contains(index));
        if !defined && let Some(slot) = self.use_sets.get_mut(block) {
            slot.insert(index);
        }
    }

    /// Records that `value` is read at instruction `index` of `block`, as one
    /// of its operands is: live into the block unless the block defines it
    /// before, and live from `index` back ([`Self::live_from`]). An `index`
    /// past the last instruction reads it on the block's way out
    /// ([`Self::read_on_exit`]).
    ///
    /// Call it before the solve, for a reader the function's instructions do
    /// not show, such as one that takes the registers a transfer hands on.
    pub fn read_at<T: Target>(
        &mut self,
        ssa: &SsaFunction<T>,
        (block, index): (usize, usize),
        value: SsaVarId,
    ) {
        let Some(var) = ssa.var_index(value) else {
            return;
        };
        let Some(held) = ssa.block(block) else {
            return;
        };
        if index >= held.instructions().len() {
            self.read_on_exit(ssa, block, value);
            return;
        }
        let defined = held.phi_nodes().iter().any(|phi| phi.result() == value)
            || held
                .instructions()
                .iter()
                .take(index)
                .any(|instruction| instruction.defs().any(|def| def == value));
        if !defined && let Some(slot) = self.use_sets.get_mut(block) {
            slot.insert(var);
        }
        self.read.entry((block, index)).or_default().push(value);
    }

    /// Returns the values that may be read at or after instruction `index`
    /// of `block`: its phis have run, and the instructions from `index` on
    /// have yet to. Walks back from what is live out of the block
    /// ([`Self::live_out`]), each instruction from the last to `index`
    /// ending what it defines and reading what it uses, and what is read at
    /// it besides ([`Self::read_at`]).
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function these sets were made of.
    /// * `block` - The block.
    /// * `index` - The first instruction still to run; past the last, what
    ///   leaves the block.
    /// * `out_state` - The solver's raw `out_state` for the block.
    #[must_use]
    pub fn live_from<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        block: usize,
        index: usize,
        out_state: &LivenessResult,
    ) -> LivenessResult {
        let mut live = self.live_out(block, out_state);
        let instructions = ssa
            .block(block)
            .map_or(&[][..], |block| block.instructions());
        for (at, instruction) in instructions.iter().enumerate().skip(index).rev() {
            for def in instruction.defs() {
                live.remove(def);
            }
            instruction.for_each_use(|used| live.add(used));
            for read in self.read.get(&(block, at)).into_iter().flatten() {
                live.add(*read);
            }
        }
        live
    }

    /// Returns the values live on `block`'s outgoing edges.
    ///
    /// **Use this rather than the solver's raw `out_state`.** `out_state` is the
    /// meet of the successors' IN sets, and a value consumed *only* by a
    /// successor's phi never appears there: phi-operand uses are relocated into
    /// the predecessor's USE set, which feeds `IN[pred]`, not `OUT[pred]`. The
    /// value is genuinely live across the edge - the phi copy reads it - so raw
    /// `out_state` under-approximates liveness, which is the unsafe direction
    /// for a may-analysis and would let a register allocator reuse a live
    /// register.
    ///
    /// This computes `OUT[B] = out_state(B) ∪ PhiUses(B)`, where `PhiUses(B)` is
    /// every value some successor reads as a phi operand on an edge from `B`.
    ///
    /// # Arguments
    ///
    /// * `block` - The block whose outgoing-edge liveness is wanted.
    /// * `out_state` - The solver's raw `out_state` for that block.
    ///
    /// # Returns
    ///
    /// The live-out set with phi-operand uses folded back in.
    #[must_use]
    pub fn live_out(&self, block: usize, out_state: &LivenessResult) -> LivenessResult {
        let mut live = out_state.live.clone();
        if let Some(phi_uses) = self.phi_out.get(block) {
            live.union_with(phi_uses);
        }
        LivenessResult { live }
    }

    /// Returns the values a successor's phi reads on `block`'s outgoing edges.
    #[must_use]
    pub fn phi_out_set(&self, block: usize) -> Option<&BitSet> {
        self.phi_out.get(block)
    }

    /// Returns the number of variables being tracked.
    #[must_use]
    pub const fn num_variables(&self) -> usize {
        self.num_vars
    }

    /// Returns the USE set for a block.
    #[must_use]
    pub fn use_set(&self, block: usize) -> Option<&BitSet> {
        self.use_sets.get(block)
    }

    /// Returns the DEF set for a block.
    #[must_use]
    pub fn def_set(&self, block: usize) -> Option<&BitSet> {
        self.def_sets.get(block)
    }
}

impl<T: Target> DataFlowAnalysis<T> for LiveVariables {
    type Lattice = LivenessResult;
    const DIRECTION: Direction = Direction::Backward;

    /// Boundary value at function exit: nothing is live.
    fn boundary(&self, _ssa: &SsaFunction<T>) -> Self::Lattice {
        // At function exit, no variables are live
        // (unless we're tracking return values, which we could add)
        LivenessResult {
            live: BitSet::new(self.num_vars),
        }
    }

    /// Initial value for interior blocks: an empty live set.
    fn initial(&self, _ssa: &SsaFunction<T>) -> Self::Lattice {
        // Initially, no variables are live
        LivenessResult {
            live: BitSet::new(self.num_vars),
        }
    }

    /// Backward transfer for one block: `IN = USE ∪ (OUT \ DEF)`.
    ///
    /// A variable is live on entry if the block uses it, or if it is live on exit
    /// and the block does not redefine it.
    fn transfer(
        &self,
        block_id: usize,
        _block: &SsaBlock<T>,
        output: &Self::Lattice,
        _ssa: &SsaFunction<T>,
    ) -> Self::Lattice {
        // For backward analysis: IN = USE ∪ (OUT - DEF)
        let mut result = output.live.clone();

        // Remove definitions (OUT - DEF)
        if let Some(d) = self.def_sets.get(block_id) {
            result.difference_with(d);
        }

        // Add uses (USE ∪ ...)
        if let Some(u) = self.use_sets.get(block_id) {
            result.union_with(u);
        }

        LivenessResult { live: result }
    }
}

/// Result of live variable analysis for a single program point.
#[derive(Debug, Clone, PartialEq)]
pub struct LivenessResult {
    /// Bit vector of live variables (indexed by `SsaVarId`).
    live: BitSet,
}

impl LivenessResult {
    /// Creates a new empty result.
    #[must_use]
    pub fn new(num_vars: usize) -> Self {
        Self {
            live: BitSet::new(num_vars),
        }
    }

    /// Creates a result in which every one of `num_vars` variables is live:
    /// the answer of a liveness that knows nothing, which keeps every value
    /// apart from every other.
    #[must_use]
    pub fn all(num_vars: usize) -> Self {
        Self {
            live: BitSet::full(num_vars),
        }
    }

    /// Returns `true` if the given variable is live at this point.
    #[must_use]
    pub fn is_live(&self, var: SsaVarId) -> bool {
        let idx = var.index();
        idx < self.live.len() && self.live.contains(idx)
    }

    /// Returns an iterator over all live variables.
    pub fn variables(&self) -> impl Iterator<Item = SsaVarId> + '_ {
        self.live.iter().map(SsaVarId::from_index)
    }

    /// Returns the number of live variables.
    #[must_use]
    pub fn count(&self) -> usize {
        self.live.count()
    }

    /// Returns `true` if no variables are live.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    /// Marks a variable as live.
    pub fn add(&mut self, var: SsaVarId) {
        let idx = var.index();
        if idx < self.live.len() {
            self.live.insert(idx);
        }
    }

    /// Marks a variable as not live.
    pub fn remove(&mut self, var: SsaVarId) {
        let idx = var.index();
        if idx < self.live.len() {
            self.live.remove(idx);
        }
    }

    /// Returns the underlying bit set.
    #[must_use]
    pub const fn as_bitset(&self) -> &BitSet {
        &self.live
    }
}

impl MeetSemiLattice for LivenessResult {
    /// Meet is union (a variable is live if it's live on ANY successor path).
    fn meet(&self, other: &Self) -> Self {
        let mut result = self.live.clone();
        result.union_with(&other.live);
        Self { live: result }
    }

    /// Union in place - no temporary set per predecessor.
    fn meet_into(&mut self, other: &Self) {
        self.live.union_with(&other.live);
    }

    fn is_bottom(&self) -> bool {
        // Bottom is when all variables are live (full set).
        self.live.is_full()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            SsaBlock, SsaInstruction,
            ops::SsaOp,
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    /// A value consumed *only* by a successor's phi is live across the edge, but
    /// never appears in the solver's `out_state`: phi-operand uses are relocated
    /// into the predecessor's USE set, which feeds `IN[pred]`, not `OUT[pred]`.
    /// Under-approximating live-out is the unsafe direction - a register
    /// allocator reading it would reuse a register that is still live.
    #[test]
    fn live_out_includes_values_a_successor_phi_consumes() {
        // B0 defines `v` and jumps to B1, whose phi is `v`'s only consumer.
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let value = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let merged =
            ssa.create_variable(VariableOrigin::Local(1), 0, DefSite::phi(1), MockType::I32);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: value,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(merged, VariableOrigin::Local(1));
        phi.add_operand(PhiOperand::new(value, 0));
        b1.add_phi(phi);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(merged))));
        ssa.add_block(b1);
        ssa.recompute_uses();

        let analysis = LiveVariables::new(&ssa);
        let var_idx = ssa.var_index(value).expect("value is registered");

        assert!(
            analysis
                .phi_out_set(0)
                .is_some_and(|set| set.contains(var_idx)),
            "the phi operand crosses the B0->B1 edge"
        );

        // The raw successor-meet does not see it: B1's IN excludes `value`
        // because the phi *defines* rather than uses it there.
        let bare = LivenessResult {
            live: BitSet::new(analysis.num_variables()),
        };
        assert!(
            !bare.live.contains(var_idx),
            "precondition: the bare out_state does not contain it"
        );

        // `live_out` adds it back.
        let live_out = analysis.live_out(0, &bare);
        assert!(
            live_out.is_live(value),
            "live_out must report a value the successor's phi consumes"
        );
    }

    /// **What may be read from a position is what the rest of the block
    /// reads before defining it, and what leaves the block.** B0 runs
    /// `a = 1; b = 2; c = a + b; d = c + a`, then jumps to B1, whose phis
    /// take `m` from `d` and `n` from `a`, and which returns `m` alone. From
    /// each instruction of B0 the oracle is read off the listing by hand; in
    /// B1, after its phis, `m` is read and `n`, defined there, is not. A value
    /// an outside reader takes on B0's exit ([`LiveVariables::read_on_exit`])
    /// is read from every position of B0 after it is defined; one it takes
    /// at an instruction ([`LiveVariables::read_at`]) is read up to that
    /// instruction and not after, and is read into the block only where the
    /// block does not define it first.
    #[test]
    fn what_may_be_read_from_a_position_is_what_the_rest_reads() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 6);
        let local = |ssa: &mut SsaFunction<MockTarget>, index: u16, site: DefSite| {
            ssa.create_variable(VariableOrigin::Local(index), 0, site, MockType::I32)
        };
        let a = local(&mut ssa, 0, DefSite::instruction(0, 0));
        let b = local(&mut ssa, 1, DefSite::instruction(0, 1));
        let c = local(&mut ssa, 2, DefSite::instruction(0, 2));
        let d = local(&mut ssa, 3, DefSite::instruction(0, 3));
        let m = local(&mut ssa, 4, DefSite::phi(1));
        let n = local(&mut ssa, 5, DefSite::phi(1));
        let mut b0 = SsaBlock::new(0);
        for (dest, value) in [(a, 1), (b, 2)] {
            b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                dest,
                value: ConstValue::I32(value),
            }));
        }
        for (dest, left, right) in [(c, a, b), (d, c, a)] {
            b0.add_instruction(SsaInstruction::synthetic(SsaOp::Add {
                dest,
                left,
                right,
                flags: None,
            }));
        }
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);
        let mut b1 = SsaBlock::new(1);
        for (result, operand, index) in [(m, d, 4), (n, a, 5)] {
            let mut phi = PhiNode::new(result, VariableOrigin::Local(index));
            phi.add_operand(PhiOperand::new(operand, 0));
            b1.add_phi(phi);
        }
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(m))));
        ssa.add_block(b1);
        ssa.recompute_uses();

        let mut analysis = LiveVariables::new(&ssa);
        let nothing = LivenessResult::new(analysis.num_variables());
        let read = |analysis: &LiveVariables, block: usize, index: usize| {
            let mut read: Vec<SsaVarId> = analysis
                .live_from(&ssa, block, index, &nothing)
                .variables()
                .collect();
            read.sort();
            read
        };
        assert_eq!(read(&analysis, 0, 0), []);
        assert_eq!(read(&analysis, 0, 2), [a, b]);
        assert_eq!(read(&analysis, 0, 3), [a, c]);
        assert_eq!(read(&analysis, 0, 4), [a, d], "both cross to B1's phis");
        assert_eq!(
            read(&analysis, 1, 0),
            [m],
            "a phi result read, not one unread"
        );

        analysis.read_at(&ssa, (0, 3), b);
        assert_eq!(read(&analysis, 0, 3), [a, b, c], "read as an operand is");
        assert_eq!(read(&analysis, 0, 4), [a, d], "and not after");
        let index = |value: SsaVarId| ssa.var_index(value).unwrap_or(usize::MAX);
        assert!(!analysis.use_sets[0].contains(index(b)), "B0 defines it");
        analysis.read_at(&ssa, (1, 0), n);
        analysis.read_at(&ssa, (1, 0), a);
        assert!(!analysis.use_sets[1].contains(index(n)), "a phi defines it");
        assert!(analysis.use_sets[1].contains(index(a)), "read into B1");
        assert_eq!(read(&analysis, 1, 0), [a, m, n]);

        analysis.read_on_exit(&ssa, 0, b);
        assert_eq!(read(&analysis, 0, 2), [a, b]);
        assert_eq!(read(&analysis, 0, 4), [a, b, d]);
        assert_eq!(
            read(&analysis, 0, 5),
            [a, b, d],
            "past the last instruction"
        );
        assert_eq!(read(&analysis, 0, 1), [a], "b is not yet defined");
    }

    /// Exercises the `LivenessResult` set operations: add, remove, membership, count.
    #[test]
    fn test_liveness_result() {
        let mut result = LivenessResult::new(10);
        assert!(result.is_empty());

        result.add(SsaVarId::from_index(0));
        result.add(SsaVarId::from_index(5));

        assert!(!result.is_empty());
        assert_eq!(result.count(), 2);
        assert!(result.is_live(SsaVarId::from_index(0)));
        assert!(result.is_live(SsaVarId::from_index(5)));
        assert!(!result.is_live(SsaVarId::from_index(1)));

        result.remove(SsaVarId::from_index(0));
        assert!(!result.is_live(SsaVarId::from_index(0)));
        assert_eq!(result.count(), 1);
    }

    /// The meet of two liveness sets is their union.
    #[test]
    fn test_liveness_meet() {
        let mut a = LivenessResult::new(10);
        let mut b = LivenessResult::new(10);

        a.add(SsaVarId::from_index(0));
        a.add(SsaVarId::from_index(1));
        b.add(SsaVarId::from_index(1));
        b.add(SsaVarId::from_index(2));

        let result = a.meet(&b);
        assert!(result.is_live(SsaVarId::from_index(0)));
        assert!(result.is_live(SsaVarId::from_index(1)));
        assert!(result.is_live(SsaVarId::from_index(2)));
        assert_eq!(result.count(), 3);
    }

    /// `variables()` yields exactly the live variables, whatever their index spread.
    #[test]
    fn test_liveness_iterator() {
        let mut result = LivenessResult::new(100);
        result.add(SsaVarId::from_index(5));
        result.add(SsaVarId::from_index(42));
        result.add(SsaVarId::from_index(99));

        let vars: Vec<_> = result.variables().collect();
        assert_eq!(vars.len(), 3);
        assert!(vars.contains(&SsaVarId::from_index(5)));
        assert!(vars.contains(&SsaVarId::from_index(42)));
        assert!(vars.contains(&SsaVarId::from_index(99)));
    }
}

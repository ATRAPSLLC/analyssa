//! Conditional propagation: the sparse fixpoint that finds, together, which
//! edges of a function run and what its values are on them.
//!
//! Wegman and Zadeck's algorithm runs over a lattice of values. An edge is
//! executable when its block is and its terminator can take it; a value is
//! what its definition gives from its operands, a phi joining only the
//! operands of its executable edges. [`Flow`] holds what the run found of the
//! flow - the executable edges and blocks, and the work its two worklists
//! hold - and drives a [`Domain`], the lattice and its transfer: constant
//! propagation's constants
//! ([`ConstantPropagation`](crate::analysis::dataflow::ConstantPropagation))
//! and the range analysis's intervals and residues.
//!
//! What the flow decides is decided here, so no two domains can decide it
//! differently:
//!
//! - A block is executable once an executable edge reaches it, the entry from
//!   the start. A newly reached block's phis are evaluated before the
//!   definitions that read them, and its terminator after both: a terminator
//!   decided from a definition computed against a phi with no value yet would
//!   take an edge the run can never take back.
//! - A conditional terminator is decided by [`taken_target_known`] from what
//!   the domain proves of its operands: a decided one takes its one edge, an
//!   undecided one every edge. One that reads an operand the domain has not
//!   computed yet waits, since that computation is a change and decides it
//!   again; a flag test reads the operation that set its flags, and is decided
//!   again whenever that operation's result moves.
//! - A block inside a protected region reaches every handler a throw from it
//!   can reach, whatever its terminator. The handlers are the function's own
//!   ([`FunctionRoots`]), not the graph's, so the answer does not depend on
//!   which graph the caller passes.

use std::{collections::VecDeque, sync::Arc};

use rustc_hash::FxHashSet;

use crate::{
    analysis::{
        congruence::Congruence, decide::taken_target_known, exceptions::FunctionRoots,
        range::ValueRange,
    },
    bitset::BitSet,
    graph::{NodeId, RootedGraph, Successors},
    ir::{
        block::SsaBlock,
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{SsaOp, SsaUses},
        phi::PhiNode,
        variable::SsaVarId,
    },
    target::Target,
};

/// Why a value is computed again, which decides whether the revision can be
/// the ascent a widening domain cuts short.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cause {
    /// A block or an edge became executable for the first time. Each does so
    /// once, so revisions for this reason are finite without any widening,
    /// however many there are: a merge with hundreds of predecessors is
    /// revised once per predecessor as they are reached, and that is breadth,
    /// not a loop.
    Reached,
    /// An operand's value moved. Around a cycle this repeats once per trip,
    /// and it is the only way a value can keep growing.
    Moved,
}

/// Which operands of a phi a revision brings: what changed since it was last
/// evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Revision {
    /// The edge from this block just became executable.
    Edge(usize),
    /// This value, an operand, moved.
    Moved(SsaVarId),
}

impl Revision {
    /// Why the phi is computed again ([`Cause`]).
    #[must_use]
    pub const fn cause(self) -> Cause {
        match self {
            Self::Edge(_) => Cause::Reached,
            Self::Moved(_) => Cause::Moved,
        }
    }

    /// Whether `operand`, arriving from `predecessor`, is one the revision
    /// brings.
    #[must_use]
    pub fn brings(self, predecessor: usize, operand: SsaVarId) -> bool {
        match self {
            Self::Edge(from) => from == predecessor,
            Self::Moved(var) => var == operand,
        }
    }
}

/// A lattice of values and its transfer, run by [`Flow`].
///
/// A domain records each value it computes and calls [`Flow::moved`] for one
/// whose value changed, so its readers are computed again.
pub trait Domain<T: Target> {
    /// Starts a run over `ssa`, forgetting every value: what a value nothing
    /// in the function defines holds is the domain's to state.
    fn start(&mut self, ssa: &SsaFunction<T>);

    /// Evaluates `phi`, in `block`, which was just reached: from every
    /// operand whose edge `flow` holds executable.
    fn reach_phi(&mut self, phi: &PhiNode, block: usize, ssa: &SsaFunction<T>, flow: &mut Flow);

    /// Evaluates `phi`, in `block`, again: what `revision` brings it.
    fn revise_phi(
        &mut self,
        phi: &PhiNode,
        block: usize,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
        revision: Revision,
    );

    /// Evaluates `instr`, in `block`, recording each value it defines.
    ///
    /// # Returns
    ///
    /// Whether its primary result moved: the flags it sets beside it are
    /// decided from that result, so their readers are computed again too.
    fn evaluate(
        &mut self,
        instr: &SsaInstruction<T>,
        block: usize,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
        cause: Cause,
    ) -> bool;

    /// Whether `var` holds a value yet: a terminator reading one that does not
    /// waits for it.
    fn computed(&self, var: SsaVarId) -> bool;

    /// What is proved of `var`, as [`taken_target_known`] reads it.
    fn known(&self, var: SsaVarId) -> Option<(ValueRange, Congruence)>;

    /// Whether the run stops at its `steps`th step: out of budget, or
    /// interrupted. A stopped run is no fixpoint.
    fn stops(&mut self, steps: usize) -> bool {
        let _ = steps;
        false
    }
}

/// What a run found of a function's flow: the edges and blocks found
/// executable, and the work left to do.
#[derive(Debug, Default)]
pub struct Flow {
    /// The edges `(from, to)` found executable.
    edges: FxHashSet<(usize, usize)>,
    /// The blocks found executable.
    blocks: BitSet,
    /// The values that moved, whose readers are computed again.
    moved: VecDeque<SsaVarId>,
    /// The values [`Self::moved`] holds: a value that moves again before its
    /// readers are computed is queued once, and they then read where it
    /// stands.
    queued: BitSet,
    /// The edges found executable and not yet followed.
    pending: VecDeque<(usize, usize)>,
    /// The function's exception entry points, where it has any.
    roots: Option<Arc<FunctionRoots>>,
}

impl Flow {
    /// Starts a run over `ssa` with `domain`: every value forgotten, the entry
    /// reached, its phis and definitions evaluated, and its terminator decided.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `cfg` - Its graph, for the entry and for the successors of a
    ///   terminator that names none.
    /// * `domain` - The lattice the run computes.
    pub fn start<T, G, D>(ssa: &SsaFunction<T>, cfg: &G, domain: &mut D) -> Self
    where
        T: Target,
        G: RootedGraph + Successors,
        D: Domain<T>,
    {
        let mut flow = Self {
            edges: FxHashSet::default(),
            blocks: BitSet::new(ssa.block_count()),
            moved: VecDeque::new(),
            queued: BitSet::new(ssa.variable_count()),
            pending: VecDeque::new(),
            roots: Some(FunctionRoots::kept(ssa)).filter(|roots| roots.has_flow_roots()),
        };
        domain.start(ssa);
        let entry = cfg.entry().index();
        flow.blocks.insert(entry);
        match ssa.block(entry) {
            Some(block) => flow.enter(entry, block, ssa, cfg, domain),
            None => {
                for successor in cfg.successors(cfg.entry()) {
                    flow.take(entry, successor.index());
                }
            }
        }
        flow
    }

    /// Runs to the fixpoint: follows every executable edge found and computes
    /// again every reader of a value that moved, until neither is left.
    ///
    /// # Returns
    ///
    /// Whether the fixpoint was reached: `false` when the domain stopped the
    /// run ([`Domain::stops`]), which leaves values that hold too little.
    pub fn settle<T, G, D>(&mut self, ssa: &SsaFunction<T>, cfg: &G, domain: &mut D) -> bool
    where
        T: Target,
        G: RootedGraph + Successors,
        D: Domain<T>,
    {
        let mut steps: usize = 0;
        loop {
            while let Some((from, to)) = self.pending.pop_front() {
                steps = steps.saturating_add(1);
                if domain.stops(steps) {
                    return false;
                }
                if self.edges.insert((from, to)) {
                    self.follow(from, to, ssa, cfg, domain);
                }
            }
            let Some(var) = self.moved.pop_front() else {
                return true;
            };
            self.queued.remove(var.index());
            steps = steps.saturating_add(1);
            if domain.stops(steps) {
                return false;
            }
            self.readers(var, ssa, cfg, domain);
        }
    }

    /// Records that `var` moved: its readers are computed again, once
    /// however often it moves before they are. A value past those the run
    /// was sized for is queued each time.
    pub fn moved(&mut self, var: SsaVarId) {
        if var.index() >= self.queued.len() || self.queued.insert(var.index()) {
            self.moved.push_back(var);
        }
    }

    /// Whether the edge from `from` to `to` is executable.
    #[must_use]
    pub fn edge(&self, from: usize, to: usize) -> bool {
        self.edges.contains(&(from, to))
    }

    /// Whether `block` is executable. A block past the function, which a
    /// terminator may name and the verifier tolerates, is not.
    #[must_use]
    pub fn reached(&self, block: usize) -> bool {
        self.blocks.contains(block)
    }

    /// Whether no work is left: every executable edge followed, and every
    /// reader of a value that moved computed again.
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.moved.is_empty() && self.pending.is_empty()
    }

    /// The executable blocks.
    #[must_use]
    pub const fn blocks(&self) -> &BitSet {
        &self.blocks
    }

    /// The executable blocks, the flow given up.
    #[must_use]
    pub fn into_blocks(self) -> BitSet {
        self.blocks
    }

    /// Takes the terminator of `block`, at `block_id`, as the values it reads
    /// decide it, and every handler a throw from the block reaches.
    ///
    /// # Arguments
    ///
    /// * `block_id` - The block's index.
    /// * `block` - The block.
    /// * `ssa` - The function, for what set a flags value.
    /// * `cfg` - The graph, for the successors of a terminator that names
    ///   none.
    /// * `domain` - What is known of the values.
    pub fn leave<T, G, D>(
        &mut self,
        block_id: usize,
        block: &SsaBlock<T>,
        ssa: &SsaFunction<T>,
        cfg: &G,
        domain: &D,
    ) where
        T: Target,
        G: RootedGraph + Successors,
        D: Domain<T>,
    {
        match block.control_terminator() {
            Some(
                op @ (SsaOp::Branch { .. }
                | SsaOp::BranchCmp { .. }
                | SsaOp::BranchFlags { .. }
                | SsaOp::Switch { .. }),
            ) => {
                // A flag test reads the operation that set its flags, or the
                // word the code composed of flag bits. With neither recorded
                // nothing will compute what it reads, and every edge is taken.
                let read = match op {
                    SsaOp::BranchFlags { flags, .. } => match ssa.flag_source(*flags) {
                        Some(source) => Some(SsaUses::from_slice(&[source])),
                        None if ssa.recorded_definition(*flags).is_some() => {
                            Some(SsaUses::from_slice(&[*flags]))
                        }
                        None => None,
                    },
                    _ => Some(op.uses()),
                };
                match read {
                    Some(read) if read.iter().any(|var| !domain.computed(*var)) => {}
                    Some(_) => match taken_target_known(op, ssa, &mut |var| domain.known(var)) {
                        Some(target) => self.take(block_id, target),
                        None => {
                            for target in op.successors() {
                                self.take(block_id, target);
                            }
                        }
                    },
                    None => {
                        for target in op.successors() {
                            self.take(block_id, target);
                        }
                    }
                }
            }
            Some(SsaOp::Jump { target }) => self.take(block_id, *target),
            Some(
                SsaOp::Return { .. }
                | SsaOp::Throw { .. }
                | SsaOp::Rethrow
                | SsaOp::EndFilter { .. }
                | SsaOp::InterruptReturn
                | SsaOp::Unreachable,
            ) => {}
            // `endfinally` resumes where the `leave` that ran the finally was
            // going, which the graph states; any other terminator's successors
            // are the graph's too.
            _ => {
                for successor in cfg.successors(NodeId::new(block_id)) {
                    self.take(block_id, successor.index());
                }
            }
        }
        if let Some(roots) = &self.roots {
            for &handler in roots.exceptional_successors(block_id) {
                if !self.edges.contains(&(block_id, handler)) {
                    self.pending.push_back((block_id, handler));
                }
            }
        }
    }

    /// Computes again `instr`, in the block at `block_id`, and what reads
    /// what it moved; a terminator is taken again.
    ///
    /// # Arguments
    ///
    /// * `instr` - The instruction.
    /// * `block_id` - Its block's index.
    /// * `ssa` - The function.
    /// * `cfg` - The graph.
    /// * `domain` - The lattice.
    /// * `cause` - Why it is computed again.
    pub fn revise<T, G, D>(
        &mut self,
        instr: &SsaInstruction<T>,
        block_id: usize,
        ssa: &SsaFunction<T>,
        cfg: &G,
        domain: &mut D,
        cause: Cause,
    ) where
        T: Target,
        G: RootedGraph + Successors,
        D: Domain<T>,
    {
        if domain.evaluate(instr, block_id, ssa, self, cause) {
            let primary = instr.op().dest();
            for def in instr.defs() {
                if Some(def) != primary {
                    self.moved(def);
                }
            }
        }
        if instr.is_terminator()
            && let Some(block) = ssa.block(block_id)
        {
            self.leave(block_id, block, ssa, cfg, domain);
        }
    }

    /// Queues the edge from `from` to `to`, unless it is executable already.
    fn take(&mut self, from: usize, to: usize) {
        if !self.edges.contains(&(from, to)) {
            self.pending.push_back((from, to));
        }
    }

    /// Enters `block`, just reached: its phis, its definitions, then its
    /// terminator.
    fn enter<T, G, D>(
        &mut self,
        block_id: usize,
        block: &SsaBlock<T>,
        ssa: &SsaFunction<T>,
        cfg: &G,
        domain: &mut D,
    ) where
        T: Target,
        G: RootedGraph + Successors,
        D: Domain<T>,
    {
        for phi in block.phi_nodes() {
            domain.reach_phi(phi, block_id, ssa, self);
        }
        for instr in block.instructions() {
            if domain.evaluate(instr, block_id, ssa, self, Cause::Reached) {
                let primary = instr.op().dest();
                for def in instr.defs() {
                    if Some(def) != primary {
                        self.moved(def);
                    }
                }
            }
        }
        self.leave(block_id, block, ssa, cfg, domain);
    }

    /// Follows the edge from `from` to `to`, just found executable: enters
    /// `to` where it is newly reached, and otherwise brings its phis what
    /// arrives along the edge.
    fn follow<T, G, D>(
        &mut self,
        from: usize,
        to: usize,
        ssa: &SsaFunction<T>,
        cfg: &G,
        domain: &mut D,
    ) where
        T: Target,
        G: RootedGraph + Successors,
        D: Domain<T>,
    {
        let Some(block) = ssa.block(to) else {
            return;
        };
        if self.blocks.contains(to) {
            for phi in block.phi_nodes() {
                if phi.operand_from(from).is_some() {
                    domain.revise_phi(phi, to, ssa, self, Revision::Edge(from));
                }
            }
        } else {
            self.blocks.insert(to);
            self.enter(to, block, ssa, cfg, domain);
        }
    }

    /// Computes again every reader of `var`, which moved, in an executable
    /// block: each phi and each instruction once, however many of its
    /// operands `var` is.
    fn readers<T, G, D>(&mut self, var: SsaVarId, ssa: &SsaFunction<T>, cfg: &G, domain: &mut D)
    where
        T: Target,
        G: RootedGraph + Successors,
        D: Domain<T>,
    {
        let Some(variable) = ssa.variable(var) else {
            return;
        };
        let mut revised: FxHashSet<(usize, usize, bool)> = FxHashSet::default();
        for site in variable.uses() {
            let block_id = site.block();
            if !self.blocks.contains(block_id)
                || !revised.insert((block_id, site.index(), site.is_phi_operand()))
            {
                continue;
            }
            let Some(block) = ssa.block(block_id) else {
                continue;
            };
            if site.is_phi_operand() {
                if let Some(phi) = block.phi(site.index()) {
                    domain.revise_phi(phi, block_id, ssa, self, Revision::Moved(var));
                }
            } else if let Some(instr) = block.instruction(site.index()) {
                self.revise(instr, block_id, ssa, cfg, domain, Cause::Moved);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{
        analysis::{cfg::SsaCfg, context::AnalysisContext, dataflow::ConstantPropagation, ranges},
        ir::{
            exception::{BlockRange, SsaExceptionHandler},
            value::ConstValue,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MACHINE, MockTarget, MockType},
    };

    /// The blocks a run of each domain finds executable, of `count` blocks.
    fn reached_by_both(ssa: &SsaFunction<MockTarget>, count: usize) -> (Vec<bool>, Vec<bool>) {
        let cfg = SsaCfg::from_ssa(ssa);
        let constants = ConstantPropagation::<MockTarget>::new(MACHINE).analyze(ssa, &cfg);
        let intervals = ranges::analyze(ssa, &AnalysisContext::new(MACHINE), &BTreeMap::new())
            .expect("the ranges settle");
        (
            (0..count)
                .map(|block| constants.is_block_executable(block))
                .collect(),
            (0..count)
                .map(|block| intervals.is_executable(block))
                .collect(),
        )
    }

    /// A local of type `ty` defined by instruction `at` of block `block`.
    fn local(
        ssa: &mut SsaFunction<MockTarget>,
        index: u16,
        block: usize,
        at: usize,
        ty: MockType,
    ) -> SsaVarId {
        ssa.create_variable(
            VariableOrigin::Local(index),
            0,
            DefSite::instruction(block, at),
            ty,
        )
    }

    /// `ssa` with each block of `blocks`, in order, holding its operations.
    fn with_blocks(ssa: &mut SsaFunction<MockTarget>, blocks: Vec<Vec<SsaOp<MockTarget>>>) {
        for (index, ops) in blocks.into_iter().enumerate() {
            let mut block = SsaBlock::new(index);
            for op in ops {
                block.add_instruction(SsaInstruction::synthetic(op));
            }
            ssa.add_block(block);
        }
    }

    /// **A protected block reaches its handler whatever its terminator.**
    /// `B0: jump B1` / `B1 (try): x = 1; jump B3` / `B2 (catch): ret` /
    /// `B3: ret x`: an instruction anywhere in `B1` can throw, so the handler
    /// runs, under either domain, though no terminator names it.
    #[test]
    fn a_protected_block_reaches_its_handler_whatever_its_terminator() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let x = local(&mut ssa, 0, 1, 0, MockType::I32);
        with_blocks(
            &mut ssa,
            vec![
                vec![SsaOp::Jump { target: 1 }],
                vec![
                    SsaOp::Const {
                        dest: x,
                        value: ConstValue::I32(1),
                    },
                    SsaOp::Jump { target: 3 },
                ],
                vec![SsaOp::returns(None)],
                vec![SsaOp::returns(Some(x))],
            ],
        );
        ssa.set_exception_handlers(vec![SsaExceptionHandler {
            flags: 0,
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
        let every = vec![true; 4];
        assert_eq!(reached_by_both(&ssa, 4), (every.clone(), every));
    }

    /// **A constant branch in the entry block takes one arm.** `B0: c = 0;
    /// br c ? B1 : B2` is an opaque predicate placed first: both domains
    /// decide it before taking any edge, so `B1` never runs.
    #[test]
    fn a_constant_branch_in_the_entry_takes_one_arm() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let c = local(&mut ssa, 0, 0, 0, MockType::I32);
        with_blocks(
            &mut ssa,
            vec![
                vec![
                    SsaOp::Const {
                        dest: c,
                        value: ConstValue::I32(0),
                    },
                    SsaOp::Branch {
                        condition: c,
                        true_target: 1,
                        false_target: 2,
                    },
                ],
                vec![SsaOp::returns(None)],
                vec![SsaOp::returns(None)],
            ],
        );
        ssa.recompute_uses();
        let taken = vec![true, false, true];
        assert_eq!(reached_by_both(&ssa, 3), (taken.clone(), taken));
    }

    /// **A branch on a value that cannot be zero takes its true arm.**
    /// `y = (a & 3) - 4` lies in `[-4, -1]`: never zero, so `br y` goes to
    /// `B2` alone under the intervals, as it would on any one of those
    /// values. Constants know nothing of `a`, and take both arms.
    #[test]
    fn a_branch_on_a_value_that_cannot_be_zero_takes_its_true_arm() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 4);
        let a = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let three = local(&mut ssa, 0, 1, 0, MockType::I32);
        let low = local(&mut ssa, 1, 1, 1, MockType::I32);
        let four = local(&mut ssa, 2, 1, 2, MockType::I32);
        let y = local(&mut ssa, 3, 1, 3, MockType::I32);
        with_blocks(
            &mut ssa,
            vec![
                vec![SsaOp::Jump { target: 1 }],
                vec![
                    SsaOp::Const {
                        dest: three,
                        value: ConstValue::I32(3),
                    },
                    SsaOp::And {
                        dest: low,
                        left: a,
                        right: three,
                        flags: None,
                    },
                    SsaOp::Const {
                        dest: four,
                        value: ConstValue::I32(4),
                    },
                    SsaOp::Sub {
                        dest: y,
                        left: low,
                        right: four,
                        flags: None,
                    },
                    SsaOp::Branch {
                        condition: y,
                        true_target: 2,
                        false_target: 3,
                    },
                ],
                vec![SsaOp::returns(None)],
                vec![SsaOp::returns(None)],
            ],
        );
        ssa.recompute_uses();
        assert_eq!(
            reached_by_both(&ssa, 4),
            (vec![true; 4], vec![true, true, true, false])
        );
    }

    /// A domain that counts the instructions it evaluates and moves nothing.
    #[derive(Default)]
    struct Counting {
        evaluated: usize,
    }

    impl Domain<MockTarget> for Counting {
        fn start(&mut self, _ssa: &SsaFunction<MockTarget>) {}

        fn reach_phi(
            &mut self,
            _phi: &PhiNode,
            _block: usize,
            _ssa: &SsaFunction<MockTarget>,
            _flow: &mut Flow,
        ) {
        }

        fn revise_phi(
            &mut self,
            _phi: &PhiNode,
            _block: usize,
            _ssa: &SsaFunction<MockTarget>,
            _flow: &mut Flow,
            _revision: Revision,
        ) {
        }

        fn evaluate(
            &mut self,
            _instr: &SsaInstruction<MockTarget>,
            _block: usize,
            _ssa: &SsaFunction<MockTarget>,
            _flow: &mut Flow,
            _cause: Cause,
        ) -> bool {
            self.evaluated += 1;
            false
        }

        fn computed(&self, _var: SsaVarId) -> bool {
            true
        }

        fn known(&self, _var: SsaVarId) -> Option<(ValueRange, Congruence)> {
            None
        }
    }

    /// **A value's readers are computed again once per move they have not
    /// seen.** `y = x + x` reads `x` twice and `x` moves twice before the run
    /// gets to its readers: `y` is computed again once, reading where `x`
    /// then stands.
    #[test]
    fn a_reader_is_computed_again_once_however_often_its_value_moved() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let x = local(&mut ssa, 0, 0, 0, MockType::I32);
        let y = local(&mut ssa, 1, 0, 1, MockType::I32);
        with_blocks(
            &mut ssa,
            vec![vec![
                SsaOp::Const {
                    dest: x,
                    value: ConstValue::I32(1),
                },
                SsaOp::Add {
                    dest: y,
                    left: x,
                    right: x,
                    flags: None,
                },
                SsaOp::returns(Some(y)),
            ]],
        );
        ssa.recompute_uses();
        let cfg = SsaCfg::from_ssa(&ssa);
        let mut counting = Counting::default();
        let mut flow = Flow::start(&ssa, &cfg, &mut counting);
        assert!(flow.settle(&ssa, &cfg, &mut counting));
        counting.evaluated = 0;
        flow.moved(x);
        flow.moved(x);
        assert!(flow.settle(&ssa, &cfg, &mut counting));
        assert_eq!(counting.evaluated, 1);
    }

    /// A domain whose every evaluation moves its primary result.
    struct Moving;

    impl Domain<MockTarget> for Moving {
        fn start(&mut self, _ssa: &SsaFunction<MockTarget>) {}

        fn reach_phi(
            &mut self,
            _phi: &PhiNode,
            _block: usize,
            _ssa: &SsaFunction<MockTarget>,
            _flow: &mut Flow,
        ) {
        }

        fn revise_phi(
            &mut self,
            _phi: &PhiNode,
            _block: usize,
            _ssa: &SsaFunction<MockTarget>,
            _flow: &mut Flow,
            _revision: Revision,
        ) {
        }

        fn evaluate(
            &mut self,
            _instr: &SsaInstruction<MockTarget>,
            _block: usize,
            _ssa: &SsaFunction<MockTarget>,
            _flow: &mut Flow,
            _cause: Cause,
        ) -> bool {
            true
        }

        fn computed(&self, _var: SsaVarId) -> bool {
            true
        }

        fn known(&self, _var: SsaVarId) -> Option<(ValueRange, Congruence)> {
            None
        }
    }

    /// **A moved result moves the flags it set.** A flag test is decided from
    /// the result of the operation that set its flags, which the flags
    /// variable names by no operand: when the result moves, the run computes
    /// the flags' readers again. A flattened dispatcher's `test state, state`
    /// is decided once its state phi holds only its entry value, and
    /// without this never again.
    #[test]
    fn a_moved_result_moves_the_flags_it_set() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 2);
        let a = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let result = local(&mut ssa, 0, 0, 0, MockType::I32);
        let flags = local(&mut ssa, 1, 0, 0, MockType::I32);
        with_blocks(
            &mut ssa,
            vec![vec![
                SsaOp::And {
                    dest: result,
                    left: a,
                    right: a,
                    flags: Some(flags),
                },
                SsaOp::returns(None),
            ]],
        );
        ssa.recompute_uses();
        let cfg = SsaCfg::from_ssa(&ssa);
        let instruction = ssa
            .block(0)
            .and_then(|block| block.instruction(0))
            .expect("the `and`")
            .clone();
        let mut flow = Flow::default();
        flow.revise(&instruction, 0, &ssa, &cfg, &mut Moving, Cause::Moved);
        assert_eq!(flow.moved, VecDeque::from([flags]));
    }
}

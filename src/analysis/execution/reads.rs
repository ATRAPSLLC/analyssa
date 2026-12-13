//! What each activation of a body may still read.
//!
//! Paths meet where a block has more than one way in: there the execution
//! asks whether what two paths hold is the same, or covers the other. A
//! value nothing reads again cannot make two paths do anything different, so
//! what is held of it decides nothing. An activation forgets such values
//! where it stands to be compared, and what it knows is then of what it may
//! still read: what its instructions read, and what the execution reads of
//! it besides ([`Read`]). Of a value it was entered with it forgets only
//! what its path learned since ([`Unread`]).

use std::cell::OnceCell;

use crate::{
    analysis::{
        SsaCfg,
        context::AnalysisContext,
        dataflow::{AnalysisResults, DataFlowSolver, LiveVariables, LivenessResult},
    },
    ir::{VarSet, function::SsaFunction, variable::SsaVarId},
    target::Target,
};

/// A value the execution reads of an activation where the body's
/// instructions do not show it: an observer of an edge, the registers a
/// transfer hands on, what a closing region reads of where its walks began.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Read {
    /// Read on every edge out of the block, after its last instruction.
    OnExit(usize, SsaVarId),
    /// Read at the instruction `(block, index)`, as one of its operands.
    At((usize, usize), SsaVarId),
}

/// What the activations of one body may still read: what its instructions
/// read, liveness solved over its flow with the handlers a throw reaches,
/// and what the execution reads of them besides ([`Read`]).
#[derive(Debug, Default)]
pub struct Reads {
    /// The liveness, with the sets it was solved from, and the values the
    /// body is entered with; `None` where liveness gave no answer, where any
    /// value may be read.
    live: OnceCell<Option<(LiveVariables, AnalysisResults<LivenessResult>, VarSet)>>,
}

/// What an activation standing somewhere may forget of its values: what
/// nothing reads again of them ([`Reads::at`]). Of a value its body defines
/// it may forget all: held no more, it is as on a path that never defined
/// it. A value it was entered with it holds from entry on every path alike,
/// and forgotten it would read as the input it names rather than what it was
/// given, wherever the execution or its host reads it again (a host naming
/// a caller's entry stack pointer at a call): of such a value it forgets
/// only what its path learned since.
#[derive(Debug)]
pub struct Unread<'a> {
    /// The values the activation may read there or later.
    read: LivenessResult,
    /// The values its body is entered with.
    entered: &'a VarSet,
}

impl<'a> Unread<'a> {
    /// What an activation may forget where it may still `read` what the
    /// set holds, its body entered with the values `entered` holds.
    #[must_use]
    pub const fn new(read: LivenessResult, entered: &'a VarSet) -> Self {
        Self { read, entered }
    }

    /// Whether the activation may forget all it knows of `value`: one its
    /// body defines that nothing reads again.
    #[must_use]
    pub fn forgets(&self, value: SsaVarId) -> bool {
        self.forgets_learned(value) && !self.entered.contains(value)
    }

    /// Whether the activation may forget what its path learned of `value`
    /// since defining or entering with it (the conditions it took, the span
    /// they narrowed it to, the store found equal to it): one nothing reads
    /// again.
    #[must_use]
    pub fn forgets_learned(&self, value: SsaVarId) -> bool {
        !self.read.is_live(value)
    }
}

impl Reads {
    /// What an activation of `ssa`, standing before instruction `index` of
    /// `block` with the block's phis run, may forget there ([`Unread`]); `None`
    /// where liveness gave no answer, any value then. The first question
    /// solves the liveness in `context`, with the reads `besides` gives
    /// ([`Read`]); the rest read it.
    pub fn at<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        (block, index): (usize, usize),
        context: &AnalysisContext<'_>,
        besides: impl FnOnce() -> Vec<Read>,
    ) -> Option<Unread<'_>> {
        let (analysis, results, entered) = self
            .live
            .get_or_init(|| {
                let mut analysis = LiveVariables::new(ssa);
                for read in besides() {
                    match read {
                        Read::OnExit(from, value) => analysis.read_on_exit(ssa, from, value),
                        Read::At(at, value) => analysis.read_at(ssa, at, value),
                    }
                }
                let results = DataFlowSolver::new(analysis.clone())
                    .solve(ssa, &SsaCfg::from_ssa(ssa), context)
                    .ok()?;
                let mut entered = VarSet::new(ssa.variable_count());
                for variable in ssa.variables() {
                    if variable.is_entry_definition() {
                        entered.insert(variable.id());
                    }
                }
                Some((analysis, results, entered))
            })
            .as_ref()?;
        let read = analysis.live_from(ssa, block, index, results.out_state(block)?);
        Some(Unread::new(read, entered))
    }
}

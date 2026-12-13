//! Value range and congruence dataflow analysis over SSA functions.
//! using sparse conditional propagation over [`ValueRange`] intervals and
//! [`Congruence`] residues.
//!
//! # Algorithm
//!
//! Conditional propagation ([`Flow`]) over two facts per variable instead of
//! a constant: an interval and the set of residues modulo 64. The run decides
//! which edges execute and in which order values are computed again; this
//! domain states what each value is.
//!
//! 1. **Start**: every variable starts *uncomputed*, which an operand reads
//!    as `Top` and which lets a value accumulate by joining. A variable that
//!    no instruction or phi defines - an argument, a register live on entry, a
//!    local defined at the entry - is recorded as `Top` outright, since
//!    nothing will ever compute it.
//! 2. **Propagate**: a newly reached block's phis are joined over their
//!    executable predecessors, then its definitions evaluated; a phi whose
//!    operand moved or whose edge became executable joins what that brings.
//!    Facts only grow (joined, then widened once a value looks loop-carried),
//!    so the analysis terminates and a partial fact is never narrower than the
//!    final one. Terminators are decided by the run from the facts proved
//!    here.
//! 3. **Evaluate** each operation's result:
//!    - `Const`, `Copy`, `IntConv` (truncation, sign- and zero-extension).
//!    - `Add`, `Sub`, `Mul`, `Neg` by interval arithmetic; `Shl` and `Shr` by a
//!      constant count below the value's width.
//!    - `And`, `Or`, `Xor` bounded through non-negative operands; `Rem` by a
//!      positive constant over a non-negative dividend.
//!    - `Ceq`, `Clt`, `Cgt` decided from their operands where possible,
//!      otherwise `[0, 1]`; `ArrayLength` non-negative.
//!    - The congruence domain mirrors the arithmetic, bitwise and conversion
//!      operations modulo 64, and decides equalities no interval separates.
//!
//!    Every result is **held in its variable's window**: the machine keeps the
//!    low `w` bits, so a range is reduced to `[-2^(w-1), 2^(w-1)-1]` for a
//!    signed `w`-bit type and `[0, 2^w - 1]` for an unsigned one. Comparisons
//!    and flag tests read their operands in the window the comparison uses,
//!    so one machine value never has two readings.
//! 4. **Hold loop invariants**: where widening left a loop's phis unbounded,
//!    guess each group of them an interval (what enters the loop and what its
//!    branches compare them with), run again with the group held to it and
//!    every read of it refined by the guards it lies under, and keep the run
//!    when every trip keeps the group within its interval: a binary search's
//!    midpoint lies in `[0, 38]` of a 39-entry table, and `i < 10` from `0`
//!    holds `i` in `[0, 10]`. A branch comparing a value stepped from a phi
//!    (a copy, a conversion, a constant added) bounds the phi by the limit
//!    stepped back: `i + 1 != 512` from `0` holds `i` in `[0, 511]`.
//! 5. **Apply results**: simplify conditional terminators whose operands decide
//!    them, replace comparisons whose operands guarantee the result, and delete
//!    a conditional trap whose comparison they decide false, which never
//!    fires - only in blocks the converged analysis proved executable.
//!
//! # Limitations
//!
//! - Does not track non-numeric types (pointers, objects).
//! - A loop-carried bound that keeps growing is widened to infinity, and an
//!   infinite bound held at a known width is the whole window, so loop
//!   counters keep their width but not their trip bound, unless an interval
//!   guessed from what enters the loop and what its branches compare it with
//!   holds on every trip (step 4).
//! - A 64-bit value is held in the signed window only: an unsigned 64-bit
//!   comparison is decided only where both operands are proved non-negative.

use std::{collections::BTreeMap, marker::PhantomData, mem, sync::Arc};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    analysis::{
        cache::RangesOf,
        cfg::SsaCfg,
        congruence::Congruence,
        context::{AnalysisContext, ContextKey},
        dataflow::propagation::{Cause, Domain, Flow, Revision},
        decide::{IntShape, Known, decide_operands},
        guarded::{
            ComparisonOperands, GuardRefinement, Step, comparison_operands, convert,
            stated_relation,
        },
        range::ValueRange,
    },
    bitset::BitSet,
    budget::{Budget, Exhaustion, Unfinished},
    graph::{
        NodeId, RootedGraph, Successors,
        algorithms::{DominatorTree, compute_dominators},
    },
    interrupt::{Interrupt, Probe},
    ir::{
        block::SsaBlock,
        function::SsaFunction,
        instruction::SsaInstruction,
        integer::BitWidth,
        ops::SsaOp,
        phi::{PhiNode, PhiOperand},
        store::Held,
        value::ConstValue,
        variable::SsaVarId,
    },
    target::Target,
};

/// Converged per-variable value ranges for one function.
///
/// Only produced by [`analyze`], and only when the analysis reached its
/// fixpoint - the analysis is optimistic, so a partial run's ranges are too
/// narrow and prove things that are not true. There is deliberately no way to
/// obtain this type from an unconverged run.
#[derive(Debug, Clone, Default)]
pub struct ValueRanges {
    ranges: FxHashMap<SsaVarId, ValueRange>,
    /// Per-variable congruences, computed by the same fixpoint.
    congruences: FxHashMap<SsaVarId, Congruence>,
    /// The blocks the fixpoint proved reachable.
    ///
    /// A range is a fact about a variable *where the variable is live*, and the
    /// analysis only evaluates a block's definitions once an executable edge
    /// reaches it. A block no edge ever reached therefore has no ranges of its
    /// own - what [`Self::get`] answers for a variable used there is whatever a
    /// dominating block left in the map, which says nothing about a point
    /// control never arrives at. Carrying the set lets [`ValueRangePropagationPass`](crate::passes::ranges::ValueRangePropagationPass) rewrite only the
    /// subgraph the analysis actually reasoned over.
    executable: BitSet,
    /// Per block, how many exception-aware edges enter it, in the function
    /// the ranges were computed for. [`Self::range_at`] reads it to tell a
    /// guard's own arm from a critical edge; recorded once here rather than
    /// rebuilt per query, since a caller asks once per block of interest.
    predecessors: Vec<usize>,
}

impl ValueRanges {
    /// Returns the range proved for `var`, if any.
    #[must_use]
    pub fn get(&self, var: SsaVarId) -> Option<&ValueRange> {
        self.ranges.get(&var)
    }

    /// Returns the congruence proved for `var`, if any.
    ///
    /// The independent half of [`Self::get`]: what the value is modulo a power
    /// of two, which an interval says nothing about. Computed by the same
    /// fixpoint over the same executable-edge set, so the two facts describe
    /// the same program points and may be used together (see
    /// [`Congruence`]).
    #[must_use]
    pub fn congruence(&self, var: SsaVarId) -> Option<&Congruence> {
        self.congruences.get(&var)
    }

    /// Returns `true` when the fixpoint proved `block` reachable.
    ///
    /// The ranges are facts only about the blocks this admits (see
    /// [`ValueRanges`]): a rewrite in a block it does not is a rewrite on what
    /// the analysis never evaluated.
    ///
    /// # Arguments
    ///
    /// * `block` - Index of the block to test.
    #[must_use]
    pub fn is_executable(&self, block: usize) -> bool {
        self.executable.contains(block)
    }

    /// What the analysis proved about `var`, both domains at once.
    ///
    /// `None` when no range was recorded for `var`. A variable with a range
    /// but no recorded congruence is unconstrained modulo the modulus, which is
    /// what [`Congruence::TOP`] says.
    #[must_use]
    pub fn known(&self, var: SsaVarId) -> Option<Known<'_>> {
        Some(Known {
            range: self.ranges.get(&var)?,
            congruence: self.congruences.get(&var).copied().unwrap_or_default(),
        })
    }

    /// Returns the number of variables with a recorded range.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Returns `true` when no variable has a recorded range.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Iterates the variables with a recorded range.
    pub fn iter(&self) -> impl Iterator<Item = (SsaVarId, &ValueRange)> {
        self.ranges.iter().map(|(var, range)| (*var, range))
    }

    /// Builds converged [`ValueRanges`] directly from range entries in tests.
    #[cfg(test)]
    #[must_use]
    pub fn from_test_entries(
        entries: impl IntoIterator<Item = (SsaVarId, ValueRange)>,
        executable_blocks: usize,
    ) -> Self {
        let mut executable = BitSet::new(executable_blocks);
        for block in 0..executable_blocks {
            executable.insert(block);
        }
        Self {
            ranges: entries.into_iter().collect(),
            congruences: FxHashMap::default(),
            executable,
            predecessors: Vec::new(),
        }
    }
}

/// Ranges refined by the guards a program point lies under: what the branches
/// that dominate a block, or the edge a value arrives on, prove of a value
/// there, over ranges proved for the whole function.
///
/// The finished [`ValueRanges`] answer a consumer's question at a block; the
/// analysis itself reads its own facts the same way while it checks an
/// assumed loop invariant, so the one reasoning serves both.
pub trait GuardedRanges {
    /// The range proved for `var` over the whole function, if any.
    fn proved(&self, var: SsaVarId) -> Option<&ValueRange>;

    /// The residues proved for `var` over the whole function:
    /// [`Congruence::TOP`] where none are.
    fn congruence(&self, var: SsaVarId) -> Congruence;

    /// Per block, how many edges enter it, which tells a guard's own arm from
    /// a critical edge.
    fn entering(&self) -> &[usize];

    /// Returns `var`'s range as known *at* `block`, refined by the branch
    /// guards that dominate it.
    ///
    /// The whole-function range is a single fact per variable, so it cannot say
    /// that `idx` is bounded only on the path a `cmp idx, N; ja default` guard
    /// admits - which is exactly the fact a switch dispatch depends on. This
    /// walks up the dominator tree from `block`; whenever the path arrives
    /// through one arm of a conditional branch, the comparison driving that
    /// branch is intersected into the result.
    ///
    /// Refinement only applies where the guard is *unambiguous*: every path to
    /// `block` must leave the branch through the same arm. That holds when the
    /// arm's target has the branching block as its only predecessor and
    /// dominates `block`; a target also reached some other way (a critical
    /// edge) or reached through both arms learns nothing from the branch.
    ///
    /// The bound is stated in the window `var`'s range is held in, so a guard
    /// that reads `var` differently - a signed comparison of an unsigned
    /// value, or an unsigned comparison of a possibly negative one - refines
    /// nothing.
    ///
    /// A guard bounds every value an exact step joins to what it compares: a
    /// copy, an integer conversion, or adding or subtracting a constant. A
    /// switch compares the byte it dispatches on, `126 <u c`, and indexes its
    /// table by `c` zero-extended to a word, computed before the comparison;
    /// a loop compares `i + 1` and reads `i`. The compared value's range is
    /// stepped forward into the values computed from it, and back into the
    /// values it is computed from where the step loses nothing.
    #[must_use]
    fn range_at<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        dominators: &DominatorTree,
        var: SsaVarId,
        block: usize,
    ) -> ValueRange {
        self.guarded_at(ssa, dominators, var, block)
    }
}

impl<T: Target> GuardedRanges for RangeAnalysis<'_, T> {
    fn proved(&self, var: SsaVarId) -> Option<&ValueRange> {
        self.ranges.get(&var)
    }

    fn congruence(&self, var: SsaVarId) -> Congruence {
        self.get_congruence(var)
    }

    fn entering(&self) -> &[usize] {
        self.assumed
            .as_ref()
            .map_or(&[], |assumption| assumption.predecessors.as_slice())
    }
}

impl GuardedRanges for ValueRanges {
    fn proved(&self, var: SsaVarId) -> Option<&ValueRange> {
        self.ranges.get(&var)
    }

    fn congruence(&self, var: SsaVarId) -> Congruence {
        self.congruences.get(&var).copied().unwrap_or_default()
    }

    fn entering(&self) -> &[usize] {
        &self.predecessors
    }
}

/// How many edges of `cfg` enter each of its `blocks` blocks.
fn predecessor_counts<G: Successors>(cfg: &G, blocks: usize) -> Vec<usize> {
    let mut counts = vec![0usize; blocks];
    for block in 0..blocks {
        for successor in cfg.successors(NodeId::new(block)) {
            if let Some(count) = counts.get_mut(successor.index()) {
                *count = count.saturating_add(1);
            }
        }
    }
    counts
}

/// Computes value ranges for `ssa` without modifying it.
///
/// This is the query entry point for consumers that want the numeric facts
/// rather than the rewrites - indirect-branch recovery, bounds reasoning, and
/// tests that need to assert on a range directly. A pass reads them through
/// its environment's [`RangeFacts`] instead, which computes this once for
/// every pass that asks.
///
/// # Arguments
///
/// * `ssa` - The SSA function to analyze.
/// * `context` - The host's context: its [`Budget::RangeRounds`] bounds the
///   fixpoint, and its interrupt stops it.
/// * `results` - The range a host states for the result of a call, by the
///   call's destination: what the called function returns, whoever calls
///   it. A call it states nothing of returns anything.
///
/// # Errors
///
/// [`Unfinished::Exhausted`] with the exhaustion of [`Budget::RangeRounds`]
/// when the fixpoint was not reached within it: nothing was proved then,
/// which is not to say that nothing is provable, as a larger budget may
/// converge. [`Unfinished::Interrupted`] when the host's interrupt stopped
/// it.
pub fn analyze<T: Target>(
    ssa: &SsaFunction<T>,
    context: &AnalysisContext<'_>,
    results: &BTreeMap<SsaVarId, ValueRange>,
) -> Result<ValueRanges, Unfinished> {
    let mut analysis =
        RangeAnalysis::new(context.budget().limit(Budget::RangeRounds), context.probe());
    analysis.results = results.clone();
    analysis.analyze(ssa)
}

/// The proved value ranges of a function under one context, as the
/// function keeps them ([`RangesOf`]): computed once per state of the
/// function and key of the context, and shared by every reader.
///
/// The range fixpoint is the heaviest analysis the passes share - range
/// propagation, jump threading, strength reduction and switch pruning all read
/// it - and it is mostly asked of a function no pass changed since it was last
/// computed. The function keeps one answer for all of them.
///
/// It holds no reference to the function, because the passes that read it
/// hold the function mutably: each reader hands the function in, and the
/// function keeps the answer under the state of its parts.
///
/// An unconverged fixpoint is kept as its [`Exhaustion`], so asked again it
/// answers the same without running again. A computation the host's
/// interrupt stopped is no answer of the function's and is not kept.
pub struct RangeFacts<'a> {
    /// The context every computation runs in: its budget and its interrupt.
    context: AnalysisContext<'a>,
    /// What of the context the answers depend on: the context's key, or one
    /// no other context has where it has none ([`ContextKey::unique`]).
    key: ContextKey,
    /// The latest ranges read, held for the readers to come: the function
    /// shares them only while some holder does.
    held: Held,
}

impl<'a> RangeFacts<'a> {
    /// The ranges of the functions read under `context`.
    #[must_use]
    pub fn new(context: AnalysisContext<'a>) -> Self {
        Self {
            key: context.key().unwrap_or_else(ContextKey::unique),
            context,
            held: Held::default(),
        }
    }

    /// What of the context the answers depend on.
    #[must_use]
    pub const fn key(&self) -> &ContextKey {
        &self.key
    }

    /// Returns `ssa`'s ranges: the ones it shares of its state under this
    /// context's key, else computed and shared, an unconverged fixpoint
    /// included, and held for the readers after this one.
    ///
    /// # Errors
    ///
    /// The exhaustion of a fixpoint that did not converge within the budget,
    /// which means "no facts", or the interruption.
    pub fn get<T: Target>(&self, ssa: &SsaFunction<T>) -> Result<Arc<ValueRanges>, Unfinished> {
        RangesOf::of(ssa, &self.context, Some(&self.key), Some(&self.held))
    }
}

/// Folds a comparison whose operands' proved ranges force its result.
///
/// Returns the constant a `Clt`, `Cgt`, or `Ceq` must produce when the two
/// operand ranges cannot overlap the way the comparison tests - a `Clt` whose
/// left maximum is below its right minimum is always true, a `Ceq` on disjoint
/// ranges is always false, and so on. Only these three comparison ops are
/// recognized; anything else, or operands whose ranges are too wide to decide,
/// yields `None`.
///
/// # Arguments
///
/// * `op` - The instruction operation to test.
/// * `result` - Converged ranges queried for both operands.
/// * `ssa` - The function, for the operands' widths.
///
/// # Returns
///
/// `Some((dest, value))` with the boolean the comparison is proved to yield, or
/// `None` when it cannot be decided.
/// Simplifies a comparison operation whose result is decided by `ranges`.
#[must_use]
pub fn try_simplify_comparison<T: Target>(
    op: &SsaOp<T>,
    result: &ValueRanges,
    ssa: &SsaFunction<T>,
) -> Option<(SsaVarId, bool)> {
    let ComparisonOperands {
        dest,
        left,
        right,
        cmp,
        unsigned,
    } = comparison_operands(op)?;
    let value = decide_operands(
        ssa,
        cmp,
        unsigned,
        (left, result.known(left)?),
        (right, result.known(right)?),
    )?;
    Some((dest, value))
}

/// The range domain of conditional propagation ([`Flow`]): [`ValueRange`]
/// intervals and [`Congruence`] residues where constant propagation keeps
/// constants, and the loop invariants that tighten what widening left
/// unbounded.
struct RangeAnalysis<'p, T: Target> {
    /// Per-variable computed ranges.
    ranges: FxHashMap<SsaVarId, ValueRange>,
    /// Per-variable computed congruences - the same fixpoint, the other domain.
    ///
    /// Kept beside the intervals rather than folded into them: they answer
    /// independent questions (magnitude against residue), they widen
    /// differently, and a value may be `Top` in one while precise in the other.
    /// One revision step writes both, so the two can never describe different
    /// iterations of the analysis.
    congruences: FxHashMap<SsaVarId, Congruence>,
    /// Number of times each variable's range has grown because an operand
    /// moved, driving the switch to widening once a value looks loop-carried.
    update_counts: FxHashMap<SsaVarId, u32>,
    /// Rounds over the function the caller allows before giving up
    /// ([`Budget::RangeRounds`]).
    rounds: usize,
    /// The steps a run over the function may take: its rounds, each as many
    /// steps as the function has blocks and values, and some to spare.
    steps: usize,
    /// What the fixpoint asks, every so many steps, whether to stop.
    probe: Probe<'p>,
    /// Whether the probe stopped the fixpoint.
    interrupted: bool,
    /// The loop invariant a run is checking: phis held to assumed intervals,
    /// and what their reads are refined by ([`Self::analyze`]).
    assumed: Option<Assumption>,
    /// The guarded ranges of the assumed phis the instruction being evaluated
    /// reads, which [`Self::get_range`] answers for them.
    guarded: FxHashMap<SsaVarId, ValueRange>,
    /// The range the host states for each call's result ([`analyze`]).
    results: BTreeMap<SsaVarId, ValueRange>,
    _phantom: PhantomData<T>,
}

/// Intervals a run holds some loop phis to, with what refines their reads.
///
/// A loop-carried interval is widened to infinity: plain intervals would need
/// a round per trip. Its real bound is often an invariant intervals can only
/// check, not find: a binary search's `lo` and `hi` stay within `[0, 39]`
/// because the body runs only while `lo < hi`, so the midpoint stays below
/// `hi`. A run holding them to `[0, 39]`, each read refined by the guards it
/// lies under, shows whether the body keeps them there.
#[derive(Debug)]
struct Assumption {
    /// Each assumed phi's interval.
    held: FxHashMap<SsaVarId, ValueRange>,
    /// Every phi's result: the only values such a run widens. Every cycle
    /// passes through a phi, so that alone ends the ascent, and a value
    /// computed from a held phi keeps the bound the phi gives it.
    phis: FxHashSet<SsaVarId>,
    /// The dominator tree a read's guards are found by.
    dominators: DominatorTree,
    /// Per block, how many edges enter it.
    predecessors: Vec<usize>,
}

/// Loop phis that may share one invariant interval, and the interval guessed
/// for them.
///
/// Two phis are one group where one carries the other in, or a branch
/// compares them; the guess is the hull of what enters the loop's headers
/// from outside and of the bounded values a branch compares a member with.
#[derive(Debug, Clone)]
struct Invariant {
    /// Each member phi, by its block and result.
    members: Vec<(usize, SsaVarId)>,
    /// The interval every member is assumed to stay within.
    range: ValueRange,
}

/// One side of a relation a loop's branch states, read as the phi it is
/// stepped from ([`Step`]).
#[derive(Debug)]
struct Compared {
    /// The compared value itself.
    side: SsaVarId,
    /// The phi the steps start from, or `side` where none leads to one.
    root: SsaVarId,
    /// The steps from `root` to `side`, the first reading `root`.
    steps: Vec<Step>,
}

/// Growths of one variable's range, each caused by an operand moving, before
/// the analysis starts widening instead of joining.
///
/// A value that keeps growing as its operands move is loop-carried: each trip
/// round the loop grows it by one step, so taking the exact range would need as
/// many rounds as the loop has trips. Widening drops the growing bound to
/// infinity, which reaches the fixpoint in a bounded number of steps at the cost
/// of precision on that bound.
///
/// Only growth counts (see [`Cause`]). Counting every revision widened any
/// merge with more than a few predecessors, loop or not - a flattened
/// dispatcher's state, a finite set of constants, read as unbounded - and
/// counted revisions that changed nothing at all.
const WIDEN_AFTER_REVISIONS: u32 = 3;

impl<T: Target> Domain<T> for RangeAnalysis<'_, T> {
    /// Forgets every value, sizes the run's step budget from its rounds, and
    /// records as [`ValueRange::top`] each value nothing in the body defines.
    ///
    /// Every other value starts uncomputed. Absent is read as the least
    /// informative value for an operand ([`Self::get_range`]) and as "the
    /// first computation stands on its own" by [`Self::update_value`], which
    /// is what lets a value accumulate by joining: a value seeded `Top` would
    /// stay `Top`. A value nothing defines (an argument, a register live on
    /// entry, a local the rebuild placed at the entry) is the exception: no
    /// transfer ever computes it, and a terminator waits for an uncomputed
    /// operand, so a branch on one would wait for ever and the run would
    /// settle with the arms behind it never executable. Recorded as `Top`,
    /// it is computed and unconstrained, which is what it is.
    fn start(&mut self, ssa: &SsaFunction<T>) {
        self.ranges.clear();
        self.congruences.clear();
        self.update_counts.clear();
        let work = ssa
            .block_count()
            .saturating_add(ssa.variable_count())
            .saturating_add(16);
        self.steps = self.rounds.saturating_mul(work).saturating_add(64);
        let defined = ssa.body_definitions();
        for index in (0..ssa.variable_count()).filter(|index| !defined.contains(*index)) {
            let var = SsaVarId::from_index(index);
            self.ranges.insert(var, ValueRange::top());
            self.congruences.insert(var, Congruence::TOP);
        }
    }

    fn reach_phi(&mut self, phi: &PhiNode, block: usize, ssa: &SsaFunction<T>, flow: &mut Flow) {
        self.update_phi(phi, block, ssa, flow);
    }

    /// Only what the revision brings is joined: the result holds every other
    /// executable operand already ([`Self::join_phi_operands`]).
    fn revise_phi(
        &mut self,
        phi: &PhiNode,
        block: usize,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
        revision: Revision,
    ) {
        self.join_phi_operands(phi, block, ssa, revision.cause(), flow, |operand| {
            revision.brings(operand.predecessor(), operand.value())
        });
    }

    fn evaluate(
        &mut self,
        instr: &SsaInstruction<T>,
        block: usize,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
        cause: Cause,
    ) -> bool {
        self.update_instruction_defs(instr, block, ssa, cause, flow)
    }

    fn computed(&self, var: SsaVarId) -> bool {
        self.is_computed(var)
    }

    fn known(&self, var: SsaVarId) -> Option<(ValueRange, Congruence)> {
        Some((self.get_range(var), self.get_congruence(var)))
    }

    fn stops(&mut self, steps: usize) -> bool {
        self.stops_at(steps)
    }
}

impl<'p, T: Target> RangeAnalysis<'p, T> {
    /// Creates an analysis with empty state and the given step budget.
    ///
    /// The values start empty, and each run starts them again
    /// ([`Domain::start`]), so one instance can be reused across functions.
    ///
    /// # Arguments
    ///
    /// * `rounds` - Rounds over the function the caller allows; each run
    ///   scales this into a concrete step budget.
    /// * `probe` - What the fixpoint asks, every so many steps, whether to
    ///   stop.
    fn new(rounds: usize, probe: Probe<'p>) -> Self {
        Self {
            ranges: FxHashMap::default(),
            congruences: FxHashMap::default(),
            update_counts: FxHashMap::default(),
            rounds,
            steps: 0,
            probe,
            interrupted: false,
            assumed: None,
            guarded: FxHashMap::default(),
            results: BTreeMap::new(),
            _phantom: PhantomData,
        }
    }

    /// Runs the analysis over `ssa` and returns the computed ranges.
    ///
    /// Builds the exception-aware CFG once, runs conditional propagation over
    /// it to the fixpoint ([`Flow`]), then tightens the loop phis widening
    /// left unbounded wherever an invariant interval holds
    /// ([`Self::hold_loop_invariants`]). The ranges are moved out of `self`,
    /// which the next run starts again.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function to analyze; not modified.
    ///
    /// # Errors
    ///
    /// [`Unfinished::Exhausted`] with the exhaustion of [`Budget::RangeRounds`]
    /// when the fixpoint was not reached: the analysis is optimistic, so what
    /// it holds then proves things that are not true, and none of it is
    /// returned. It needed at least one round more than it had.
    /// [`Unfinished::Interrupted`] where the probe stopped any fixpoint the
    /// analysis ran, the loop invariants' included: what it holds then is
    /// as unproved, and the run it is part of fails.
    fn analyze(&mut self, ssa: &SsaFunction<T>) -> Result<ValueRanges, Unfinished> {
        let eh = SsaCfg::from_ssa(ssa);
        let mut flow = Flow::start(ssa, &eh, self);
        if !flow.settle(ssa, &eh, self) {
            if self.interrupted {
                return Err(Unfinished::Interrupted);
            }
            return Err(Unfinished::Exhausted(Exhaustion {
                budget: Budget::RangeRounds,
                limit: self.rounds,
                demand: self.rounds.saturating_add(1),
            }));
        }
        self.hold_loop_invariants(ssa, &eh, &mut flow);
        if self.interrupted {
            return Err(Unfinished::Interrupted);
        }
        Ok(ValueRanges {
            ranges: mem::take(&mut self.ranges),
            congruences: mem::take(&mut self.congruences),
            executable: flow.into_blocks(),
            predecessors: predecessor_counts(&eh, ssa.block_count()),
        })
    }

    /// Tightens the loop phis widening left unbounded wherever an invariant
    /// interval holds.
    ///
    /// Each group of loop phis a widened function's loops move is guessed an
    /// interval
    /// ([`Self::loop_invariants`]), and a run of the whole analysis holds every
    /// member to its group's interval, reading an assumed phi as the guards
    /// it lies under refine it. A group whose members' operands then all stay
    /// within its interval keeps it: the interval holds on entering the loop
    /// by construction and every trip keeps it, so it always holds, and every
    /// range the run drew from it is sound. A group an operand leaves is
    /// dropped and the rest run again; with none left, or a run that does not
    /// settle, the widened ranges stand.
    fn hold_loop_invariants<G>(&mut self, ssa: &SsaFunction<T>, cfg: &G, flow: &mut Flow)
    where
        G: RootedGraph + Successors,
    {
        let dominators = compute_dominators(cfg, cfg.entry());
        let mut invariants = self.loop_invariants(ssa, &dominators, flow);
        if invariants.is_empty() {
            return;
        }
        let widened = (
            mem::take(&mut self.ranges),
            mem::take(&mut self.congruences),
            mem::take(flow),
        );
        let mut assumption = Assumption {
            held: FxHashMap::default(),
            phis: ssa
                .iter_blocks()
                .flat_map(|(_, block)| block.phi_nodes().iter().map(PhiNode::result))
                .collect(),
            dominators,
            predecessors: predecessor_counts(cfg, ssa.block_count()),
        };
        loop {
            assumption.held = invariants
                .iter()
                .flat_map(|invariant| {
                    invariant
                        .members
                        .iter()
                        .map(|(_, var)| (*var, invariant.range.clone()))
                })
                .collect();
            self.assumed = Some(assumption);
            *flow = Flow::start(ssa, cfg, self);
            let mut settled = flow.settle(ssa, cfg, self);
            let mut sweeps = 0usize;
            while settled {
                self.sweep_assumed(ssa, cfg, flow);
                if flow.is_settled() {
                    break;
                }
                sweeps = sweeps.saturating_add(1);
                settled = sweeps <= self.rounds && flow.settle(ssa, cfg, self);
            }
            let guessed = invariants.len();
            if settled {
                self.narrow(ssa, flow);
            }
            if settled {
                invariants.retain(|invariant| self.holds(ssa, invariant, flow));
            }
            let Some(checked) = self.assumed.take() else {
                break;
            };
            assumption = checked;
            if settled && invariants.len() == guessed {
                return;
            }
            if !settled || invariants.is_empty() {
                break;
            }
        }
        (self.ranges, self.congruences, *flow) = widened;
    }

    /// The groups of loop phis an invariant interval may hold, each with the
    /// interval guessed for it.
    ///
    /// Only where widening touched the function, which an exact join never
    /// needs. A group is the phis of executable blocks linked to a loop
    /// header's phi its loop moved past what enters it, two linked where one
    /// is the other's operand or a branch compares them. Its
    /// guess is the hull of the values entering the loop's headers from
    /// outside, read in the members' one window, and of the bounded values a
    /// branch compares a member with, stepped back to the member where the
    /// branch compares a value stepped from it: a binary search's `lo` and
    /// `hi` entering as `0` and `39` are guessed `[0, 39]`, `i < 10` guesses
    /// `i` within `[0, 10]`, and `i + 1 != 512` within `[0, 511]`. A group of members held in different windows, or whose
    /// guess is unbounded or one value, is none: a value a loop never changes
    /// is not widened.
    fn loop_invariants(
        &self,
        ssa: &SsaFunction<T>,
        dominators: &DominatorTree,
        flow: &Flow,
    ) -> Vec<Invariant> {
        let mut phis: FxHashMap<SsaVarId, (usize, &PhiNode)> = FxHashMap::default();
        for (block_id, block) in ssa.iter_blocks() {
            if !flow.reached(block_id) {
                continue;
            }
            for phi in block.phi_nodes() {
                phis.insert(phi.result(), (block_id, phi));
            }
        }
        // Without widening every range is the exact join, and no bound is
        // missing.
        if !self
            .update_counts
            .values()
            .any(|growths| *growths > WIDEN_AFTER_REVISIONS)
        {
            return Vec::new();
        }
        // The values entering a loop header from outside it, by the edges
        // the run took.
        let entering = |block_id: usize, phi: &PhiNode| {
            phi.operands()
                .iter()
                .filter(|operand| {
                    !dominators.dominates(NodeId::new(block_id), NodeId::new(operand.predecessor()))
                        && flow.edge(operand.predecessor(), block_id)
                })
                .map(|operand| operand.value())
                .collect::<Vec<_>>()
        };
        let header = |block_id: usize, phi: &PhiNode| {
            phi.operands().iter().any(|operand| {
                dominators.dominates(NodeId::new(block_id), NodeId::new(operand.predecessor()))
            })
        };
        // A header phi its loop moved past what enters it: what the trips
        // carry back made it wider, and widening may have made it unbounded.
        let grown = |var: &SsaVarId| {
            phis.get(var).is_some_and(|(block_id, phi)| {
                header(*block_id, phi) && {
                    let entered: Vec<ValueRange> = entering(*block_id, phi)
                        .into_iter()
                        .map(|value| self.get_range(value))
                        .collect();
                    !entered.is_empty()
                        && ValueRange::join_all(&entered).join(&self.get_range(*var))
                            != ValueRange::join_all(&entered)
                }
            })
        };
        // What links the phis, and what each branch compares.
        let mut links: FxHashMap<SsaVarId, Vec<SsaVarId>> = FxHashMap::default();
        let link =
            |links: &mut FxHashMap<SsaVarId, Vec<SsaVarId>>, one: SsaVarId, other: SsaVarId| {
                links.entry(one).or_default().push(other);
                links.entry(other).or_default().push(one);
            };
        for (result, (_, phi)) in &phis {
            for operand in phi.operands() {
                if phis.contains_key(&operand.value()) {
                    link(&mut links, *result, operand.value());
                }
            }
        }
        // The phis a loop carries: those its headers' phis reach through
        // operands, or that reach them. A phi merging values outside every
        // loop is no member of a loop's invariant, only a bound on one.
        let mut looping: FxHashSet<SsaVarId> = phis
            .iter()
            .filter(|(_, (block_id, phi))| header(*block_id, phi))
            .map(|(result, _)| *result)
            .collect();
        let mut reached: Vec<SsaVarId> = looping.iter().copied().collect();
        while let Some(phi) = reached.pop() {
            for linked in links.get(&phi).into_iter().flatten() {
                if looping.insert(*linked) {
                    reached.push(*linked);
                }
            }
        }
        // A compared value is read as the phi it is stepped from, with the
        // steps that lead from it: a latch compares `i + 1`, which bounds `i`
        // by the limit stepped back.
        let rooted = |side: SsaVarId| {
            let steps = Step::chain(ssa, side, |value| self.get_range(value).as_constant());
            let from = steps
                .iter()
                .rposition(|step| phis.contains_key(&step.from))
                .unwrap_or(steps.len());
            Compared {
                side,
                root: steps.get(from).map_or(side, |step| step.from),
                steps: steps.get(from..).map(<[Step]>::to_vec).unwrap_or_default(),
            }
        };
        let mut relations: Vec<(Compared, Compared)> = Vec::new();
        for (block_id, block) in ssa.iter_blocks() {
            if !flow.reached(block_id) {
                continue;
            }
            let relation = match block.control_terminator() {
                Some(SsaOp::Branch { condition, .. }) => {
                    ssa.get_definition(*condition).and_then(stated_relation)
                }
                Some(terminator) => stated_relation(terminator),
                None => None,
            };
            if let Some((left, right, _, _)) = relation {
                let (left, right) = (rooted(left), rooted(right));
                if looping.contains(&left.root) && looping.contains(&right.root) {
                    link(&mut links, left.root, right.root);
                }
                relations.push((left, right));
            }
        }
        // Each group reached from a widened phi, once.
        let mut grouped: FxHashSet<SsaVarId> = FxHashSet::default();
        let mut invariants = Vec::new();
        let mut seeds: Vec<SsaVarId> = phis.keys().copied().filter(grown).collect();
        seeds.sort_unstable();
        for seed in seeds {
            if !grouped.insert(seed) {
                continue;
            }
            let mut members = vec![seed];
            let mut next = 0;
            while let Some(member) = members.get(next).copied() {
                next = next.saturating_add(1);
                for linked in links.get(&member).into_iter().flatten() {
                    if grouped.insert(*linked) {
                        members.push(*linked);
                    }
                }
            }
            let mut shapes = members.iter().map(|member| IntShape::of_var(ssa, *member));
            let Some(Some(shape)) = shapes.next() else {
                continue;
            };
            if shapes.any(|other| other != Some(shape)) {
                continue;
            }
            let mut parts: Vec<ValueRange> = Vec::new();
            for member in &members {
                let Some((block_id, phi)) = phis.get(member) else {
                    continue;
                };
                if !header(*block_id, phi) {
                    continue;
                }
                for value in entering(*block_id, phi) {
                    if !members.contains(&value) {
                        parts.push(shape.hold(&self.get_range(value)));
                    }
                }
            }
            for (left, right) in &relations {
                let (member, limit) =
                    match (members.contains(&left.root), members.contains(&right.root)) {
                        (true, false) => (left, right),
                        (false, true) => (right, left),
                        _ => continue,
                    };
                // The limit is the compared side as it is, not the phi it
                // may be stepped from.
                let mut range = Some(self.get_range(limit.side));
                for step in member.steps.iter().rev() {
                    range = range.and_then(|range| step.backward(&range, None));
                }
                let Some(range) = range.map(|range| shape.hold(&range)) else {
                    continue;
                };
                if range.min().is_some() && range.max().is_some() {
                    parts.push(range);
                }
            }
            let range = shape.hold(&ValueRange::join_all(&parts));
            let bounded = range
                .min()
                .zip(range.max())
                .is_some_and(|(min, max)| min < max);
            if parts.is_empty() || !bounded {
                continue;
            }
            invariants.push(Invariant {
                members: members
                    .iter()
                    .filter_map(|member| phis.get(member).map(|(block, _)| (*block, *member)))
                    .collect(),
                range,
            });
        }
        invariants
    }

    /// `value` as it arrives over the edge from `from` to `to`: as the guards
    /// dominating `from` refine it, and the branch `from` takes to `to`,
    /// each also refining the values `value` is stepped from
    /// ([`GuardRefinement::guarded_at`]).
    fn arriving(
        &self,
        ssa: &SsaFunction<T>,
        value: SsaVarId,
        from: usize,
        to: usize,
    ) -> ValueRange {
        let Some(assumption) = &self.assumed else {
            return self.get_range(value);
        };
        let taken = ssa
            .block(from)
            .and_then(SsaBlock::control_terminator)
            .and_then(SsaOp::two_way_targets)
            .filter(|(true_target, false_target)| true_target != false_target)
            .and_then(|(true_target, false_target)| {
                if true_target == to {
                    Some(true)
                } else if false_target == to {
                    Some(false)
                } else {
                    None
                }
            });
        // Each value `value` is stepped from is refined on the edge too: a
        // latch compares `i + 1` and carries it back converted.
        self.along_steps(ssa, value, |link| {
            let range = self.guarded_on(ssa, &assumption.dominators, link, from);
            match taken.and_then(|taken| self.refine_leaving(ssa, link, from, taken)) {
                Some(refined) => range.meet(&refined),
                None => range,
            }
        })
    }

    /// Revises every assumed phi and every instruction reading one, in the
    /// executable blocks, once more.
    ///
    /// A guard refines a read by another value's range, and nothing queues a
    /// read again when only that other value moves: a run settled with such a
    /// read stale is no fixpoint. Sweeping until a sweep changes nothing
    /// makes it one.
    fn sweep_assumed<G>(&mut self, ssa: &SsaFunction<T>, cfg: &G, flow: &mut Flow)
    where
        G: RootedGraph + Successors,
    {
        let Some(held) = self
            .assumed
            .as_ref()
            .map(|assumption| assumption.held.keys().copied().collect::<FxHashSet<_>>())
        else {
            return;
        };
        for (block_id, block) in ssa.iter_blocks() {
            if !flow.reached(block_id) {
                continue;
            }
            for phi in block.phi_nodes() {
                if held.contains(&phi.result()) {
                    self.join_phi_operands(phi, block_id, ssa, Cause::Moved, flow, |_| true);
                }
            }
            for instr in block.instructions() {
                if instr.uses().iter().any(|var| held.contains(var)) {
                    flow.revise(instr, block_id, ssa, cfg, self, Cause::Moved);
                }
            }
        }
    }

    /// What the executable operands of `phi` that `select` names bring it,
    /// each as it arrives ([`Self::arriving`]), joined and read in the phi's
    /// window. `None` while no such operand's edge is executable.
    fn arriving_join(
        &self,
        ssa: &SsaFunction<T>,
        phi: &PhiNode,
        block_id: usize,
        select: impl Fn(&PhiOperand) -> bool,
        flow: &Flow,
    ) -> Option<ValueRange> {
        let shape = IntShape::of_var(ssa, phi.result());
        let incoming: Vec<ValueRange> = phi
            .operands()
            .iter()
            .filter(|operand| select(operand) && flow.edge(operand.predecessor(), block_id))
            .map(|operand| {
                let range = self.arriving(ssa, operand.value(), operand.predecessor(), block_id);
                shape.map_or_else(|| range.clone(), |shape| shape.hold(&range))
            })
            .collect();
        (!incoming.is_empty()).then(|| ValueRange::join_all(&incoming))
    }

    /// Narrows a settled run: every value of the executable blocks computed
    /// once more from the settled values and met into what it holds, until a
    /// pass narrows nothing or the rounds run out.
    ///
    /// Values only grow while a run settles, so a phi joined while a guard's
    /// comparand was still unknown keeps what it was read as then: a binary
    /// search's `lo` read `[0, 39]` before `hi` was known keeps `[0, 39]`
    /// though the back edge it arrives on bounds it below `hi`. One more
    /// application of the transfer to a settled state is settled too, and no
    /// wider, so each pass keeps every fact sound and drops what the early
    /// reads added. Edges stay as the run found them.
    fn narrow(&mut self, ssa: &SsaFunction<T>, flow: &Flow) {
        for _ in 0..self.rounds {
            if self.probe.interrupted() {
                break;
            }
            let mut narrowed = false;
            for (block_id, block) in ssa.iter_blocks() {
                if self.probe.interrupted() {
                    return;
                }
                if !flow.reached(block_id) {
                    continue;
                }
                for phi in block.phi_nodes() {
                    let held = self
                        .assumed
                        .as_ref()
                        .and_then(|assumption| assumption.held.get(&phi.result()))
                        .cloned();
                    let Some(range) = self.arriving_join(ssa, phi, block_id, |_| true, flow) else {
                        continue;
                    };
                    let range = held.map_or_else(|| range.clone(), |held| range.meet(&held));
                    narrowed |= self.narrow_to(phi.result(), &range);
                }
                for instr in block.instructions() {
                    let Some(dest) = instr.op().dest() else {
                        continue;
                    };
                    if let Some(assumption) = &self.assumed {
                        let mut scratch = mem::take(&mut self.guarded);
                        scratch.clear();
                        for var in instr.uses() {
                            if assumption.held.contains_key(&var) {
                                let refined =
                                    self.guarded_at(ssa, &assumption.dominators, var, block_id);
                                scratch.insert(var, refined);
                            }
                        }
                        self.guarded = scratch;
                    }
                    let range = self.evaluate_instruction(instr.op(), ssa);
                    self.guarded.clear();
                    narrowed |= self.narrow_to(dest, &range);
                }
            }
            if !narrowed {
                break;
            }
        }
    }

    /// Meets `range` into `var`'s recorded range, as [`Self::narrow`] does;
    /// whether it narrowed.
    fn narrow_to(&mut self, var: SsaVarId, range: &ValueRange) -> bool {
        let Some(old) = self.ranges.get(&var) else {
            return false;
        };
        let narrowed = old.meet(range);
        if narrowed == *old {
            return false;
        }
        self.ranges.insert(var, narrowed);
        true
    }

    /// Whether every operand the run brings `invariant`'s members stays
    /// within its interval: each read where it leaves its block, as the
    /// guards over that block and the branch taken to the member's block
    /// refine it.
    fn holds(&self, ssa: &SsaFunction<T>, invariant: &Invariant, flow: &Flow) -> bool {
        if self.assumed.is_none() {
            return false;
        }
        invariant.members.iter().all(|(block_id, member)| {
            ssa.block(*block_id)
                .and_then(|block| block.find_phi_defining(*member))
                .is_some_and(|phi| {
                    self.arriving_join(ssa, phi, *block_id, |_| true, flow)
                        .is_none_or(|range| invariant.range.join(&range) == invariant.range)
                })
        })
    }

    /// Whether the fixpoint stops at its `steps`th step of `budget`: out of
    /// steps, or the probe tripped ([`Probe::interrupted_at`], recorded in
    /// [`Self::interrupted`]).
    fn stops_at(&mut self, steps: usize) -> bool {
        if steps > self.steps {
            return true;
        }
        self.interrupted |= self.probe.interrupted_at(steps);
        self.interrupted
    }

    /// Recomputes and stores the ranges an instruction defines.
    ///
    /// The primary destination gets the range from
    /// [`Self::evaluate_instruction`]; any secondary definitions - side outputs
    /// the evaluator does not model - are set to [`ValueRange::top`] so nothing
    /// unsound is assumed about them.
    ///
    /// # Arguments
    ///
    /// While a loop invariant is checked, an assumed phi the instruction reads
    /// is read as the guards dominating `block` refine it.
    ///
    /// # Arguments
    ///
    /// * `instr` - The instruction whose definitions to update.
    /// * `block` - The block it lies in.
    /// * `ssa` - The function, needed for operand ranges and destination width.
    /// * `cause` - Whether the block was just reached or an operand moved.
    fn update_instruction_defs(
        &mut self,
        instr: &SsaInstruction<T>,
        block: usize,
        ssa: &SsaFunction<T>,
        cause: Cause,
        flow: &mut Flow,
    ) -> bool {
        let primary = instr.op().dest();
        if let Some(assumption) = &self.assumed {
            let guarded: FxHashMap<SsaVarId, ValueRange> = instr
                .uses()
                .into_iter()
                .filter(|var| assumption.held.contains_key(var))
                .map(|var| {
                    (
                        var,
                        self.guarded_at(ssa, &assumption.dominators, var, block),
                    )
                })
                .collect();
            self.guarded = guarded;
        }
        let range = self.evaluate_instruction(instr.op(), ssa);
        self.guarded.clear();
        let congruence = self
            .evaluate_instruction_congruence(instr.op(), ssa)
            .at_width(operation_width(instr.op(), ssa));
        let mut moved = false;
        for def in instr.defs() {
            if Some(def) == primary {
                moved |= self.update_value(def, &range, congruence, cause, flow);
            } else {
                self.update_value(def, &ValueRange::top(), Congruence::TOP, cause, flow);
            }
        }
        moved
    }

    /// Re-evaluates `phi` in `block_id` and records its result.
    ///
    /// Both domains are held to the result variable's shape: the operands may
    /// be held in other windows (a phi can merge a signed and an unsigned
    /// byte), and a narrow result states no residue.
    fn update_phi(
        &mut self,
        phi: &PhiNode,
        block_id: usize,
        ssa: &SsaFunction<T>,
        flow: &mut Flow,
    ) {
        let shape = IntShape::of_var(ssa, phi.result());
        let joined = self.evaluate_phi(phi, block_id, flow);
        let range = shape.map_or(joined.clone(), |shape| shape.hold(&joined));
        let congruence = self
            .evaluate_phi_congruence(phi, block_id, flow)
            .at_width(ssa.bit_width(phi.result()));
        self.update_value(phi.result(), &range, congruence, Cause::Reached, flow);
    }

    /// Joins into `phi`'s result the executable operands `select` picks.
    ///
    /// **Only what moved.** A phi is revised when one of its operands changes
    /// or one of its incoming edges becomes executable, and in both cases the
    /// other operands contribute nothing new: [`Self::update_value`] joins the
    /// input into what the result already holds, and that already holds every
    /// other executable operand as it currently stands - each was joined in
    /// when its edge became executable and again every time it moved, and
    /// operand values only ever grow. Re-joining the whole phi reaches the same
    /// fixpoint, but costs its operand count on every revision, and the phi
    /// that is revised most - a flattened dispatcher's, whose operands number
    /// in the hundreds and each move several times - made the analysis
    /// quadratic in them: one 600-block method spent 87 million operand visits
    /// and eight seconds there.
    ///
    /// Each selected operand is held to the result's shape on its own rather
    /// than after the join, which is at least as precise: holding a hull wraps
    /// whatever the hull spans, holding each operand only what it spans.
    ///
    /// A phi with no selected executable operand is left alone; nothing
    /// reached it, so nothing revised it.
    ///
    /// # Arguments
    ///
    /// * `phi` - The phi node to revise.
    /// * `block_id` - Block containing the phi, used to test each incoming edge.
    /// * `ssa` - The function, for the result's shape and width.
    /// * `cause` - Whether an edge was reached or an operand moved.
    /// * `select` - Picks the operands whose value or edge is new.
    fn join_phi_operands(
        &mut self,
        phi: &PhiNode,
        block_id: usize,
        ssa: &SsaFunction<T>,
        cause: Cause,
        flow: &mut Flow,
        select: impl Fn(&PhiOperand) -> bool,
    ) {
        let shape = IntShape::of_var(ssa, phi.result());
        // An assumed phi reads each operand as the edge it arrives on refines
        // it: a rotated loop's exit test is what bounds what its back edge
        // carries in. Only the operands `select` names, as for any phi: the
        // value only grows, so the others are in it already, and a guard's
        // comparand moving under an operand that did not is what
        // `Self::sweep_assumed` reads every operand again for.
        if self
            .assumed
            .as_ref()
            .is_some_and(|assumption| assumption.held.contains_key(&phi.result()))
        {
            let Some(range) = self.arriving_join(ssa, phi, block_id, &select, flow) else {
                return;
            };
            let congruence = phi
                .operands()
                .iter()
                .filter(|operand| select(operand) && flow.edge(operand.predecessor(), block_id))
                .fold(Congruence::BOTTOM, |congruence, operand| {
                    congruence.join(self.get_congruence(operand.value()))
                })
                .at_width(ssa.bit_width(phi.result()));
            self.update_value(phi.result(), &range, congruence, cause, flow);
            return;
        }
        // Each distinct value once: a dispatcher's phi carries one unchanged
        // value in from most of its hundreds of predecessors, and reading it
        // once per operand is the same quadratic cost again.
        let mut values: Vec<SsaVarId> = Vec::new();
        for operand in phi.operands() {
            if !select(operand)
                || values.contains(&operand.value())
                || !flow.edge(operand.predecessor(), block_id)
            {
                continue;
            }
            values.push(operand.value());
        }
        if values.is_empty() {
            return;
        }
        let mut incoming: Vec<ValueRange> = Vec::with_capacity(values.len());
        let mut congruence = Congruence::BOTTOM;
        for value in values {
            let range = self.get_range(value);
            incoming.push(shape.map_or_else(|| range.clone(), |shape| shape.hold(&range)));
            congruence = congruence.join(self.get_congruence(value));
        }
        let range = ValueRange::join_all(&incoming);
        let congruence = congruence.at_width(ssa.bit_width(phi.result()));
        self.update_value(phi.result(), &range, congruence, cause, flow);
    }

    /// Joins the ranges flowing into a phi from its executable predecessors.
    ///
    /// Only operands whose incoming edge is executable contribute, so operands
    /// arriving on not-yet-reachable edges add nothing - the optimism that lets
    /// the analysis prove tight ranges. A phi with no executable operand yet
    /// evaluates to `Top` rather than `Bottom`. The operands are joined in one
    /// step ([`ValueRange::join_all`]), so a phi with thousands of operands -
    /// a flattened dispatcher's state - costs one normalisation per evaluation
    /// rather than one per operand.
    ///
    /// # Arguments
    ///
    /// * `phi` - The phi node to evaluate.
    /// * `block_id` - Block containing the phi, used to test each incoming edge.
    ///
    /// # Returns
    ///
    /// The joined range over the reachable operands.
    fn evaluate_phi(&self, phi: &PhiNode, block_id: usize, flow: &Flow) -> ValueRange {
        let mut incoming: Vec<ValueRange> = Vec::new();
        for operand in phi.operands() {
            if !flow.edge(operand.predecessor(), block_id) {
                continue;
            }
            let range = self.get_range(operand.value());
            if range.is_top() {
                return ValueRange::top();
            }
            incoming.push(range);
        }
        if incoming.is_empty() {
            return ValueRange::top();
        }
        ValueRange::join_all(&incoming)
    }

    /// The congruence a phi's result may take, joined over its executable
    /// operands.
    ///
    /// The same walk [`Self::evaluate_phi`] makes, over the same edge set, so
    /// the two facts about the result are drawn from the same set of reachable
    /// predecessors. A phi with no executable operand is unreached and states
    /// nothing.
    fn evaluate_phi_congruence(&self, phi: &PhiNode, block_id: usize, flow: &Flow) -> Congruence {
        let mut result = Congruence::BOTTOM;
        let mut has_executable_operand = false;
        for operand in phi.operands() {
            let pred = operand.predecessor();
            if !flow.edge(pred, block_id) {
                continue;
            }
            has_executable_operand = true;
            result = result.join(self.get_congruence(operand.value()));
            if result.is_top() {
                break;
            }
        }
        if has_executable_operand {
            result
        } else {
            Congruence::TOP
        }
    }

    /// The congruence an operation's result may take.
    ///
    /// Mirrors [`Self::evaluate_instruction`] and is deliberately partial:
    /// every operation this does not model answers [`Congruence::TOP`], which
    /// states nothing. Sound by construction - machine arithmetic is already
    /// modular, so the operations below commute with the reduction exactly (see
    /// [`Congruence`]).
    ///
    /// # The one relational case
    ///
    /// `Mul` whose operands are the **same SSA value** is a square, and a
    /// square is not the pairwise product of two values that happen to have the
    /// same possibilities. Over an unconstrained value the pairwise product is
    /// every residue and the squares are twelve of sixty-four, so this test is
    /// the difference between deciding a quadratic opaque predicate and
    /// answering `Top`. It is the only place this domain relates two operands,
    /// and it does so by identity rather than by reasoning.
    fn evaluate_instruction_congruence(&self, op: &SsaOp<T>, ssa: &SsaFunction<T>) -> Congruence {
        match op {
            SsaOp::Const { value, .. } => Congruence::of_constant(value),
            SsaOp::Copy { src, .. } => self.get_congruence(*src),
            // As for the range: one arm or the other, so what both agree on.
            SsaOp::Select {
                true_val,
                false_val,
                ..
            } => self
                .get_congruence(*true_val)
                .join(self.get_congruence(*false_val)),
            SsaOp::Add { left, right, .. } => {
                self.get_congruence(*left).sum(self.get_congruence(*right))
            }
            SsaOp::Sub { left, right, .. } => self
                .get_congruence(*left)
                .difference(self.get_congruence(*right)),
            SsaOp::Mul { left, right, .. } if left == right => self.get_congruence(*left).square(),
            SsaOp::Mul { left, right, .. } => self
                .get_congruence(*left)
                .product(self.get_congruence(*right)),
            SsaOp::And { left, right, .. } => {
                self.get_congruence(*left).and(self.get_congruence(*right))
            }
            SsaOp::Or { left, right, .. } => {
                self.get_congruence(*left).or(self.get_congruence(*right))
            }
            SsaOp::Xor { left, right, .. } => {
                self.get_congruence(*left).xor(self.get_congruence(*right))
            }
            SsaOp::Neg { operand, .. } => self.get_congruence(*operand).negate(),
            SsaOp::Not { operand, .. } => self.get_congruence(*operand).complement(),
            SsaOp::Shl { value, amount, .. } => match self.shift_count(ssa, *value, *amount) {
                Some(shift) => self.get_congruence(*value).shift_left(shift),
                // A shift by an unknown amount is every shift, and their union
                // is everything the value's residues reach - which is not worth
                // enumerating for the precision it buys. A count of the width or
                // more is undefined and proves nothing.
                None => Congruence::TOP,
            },
            // A conversion keeps the low bits: truncation takes them and both
            // extensions leave them alone. So the residue passes through
            // whenever the *narrower* of the two widths still covers the bits
            // the modulus tracks, and otherwise there is nothing to carry.
            SsaOp::IntConv {
                operand,
                target,
                unsigned,
                ..
            } => Self::through_reinterpretation(
                self.get_congruence(*operand),
                ssa.bit_width(*operand),
                T::bit_width(target),
                *unsigned,
            ),
            // An address is a number and these two only change how it is
            // spelled, so the residue survives both under the same width rule a
            // conversion follows. Not a detail: the lift expresses `x - 1` on a
            // value it has decided is address-like as `PtrAdd offset -1`, so
            // declining here loses the residue of every such subtraction - and
            // an opaque predicate that ends in `- 1` is exactly that shape.
            SsaOp::PtrToInt {
                operand, target, ..
            }
            | SsaOp::IntToPtr {
                operand, target, ..
            } => Self::through_reinterpretation(
                self.get_congruence(*operand),
                ssa.bit_width(*operand),
                T::bit_width(target),
                // An address has no sign to extend: the conversion reinterprets
                // the pattern and never widens it by replicating a bit.
                true,
            ),
            // `base + index * stride + offset`, which is arithmetic this domain
            // computes exactly. An index the analysis knows nothing about
            // contributes `Top` and the whole address follows, which is the same
            // answer declining would give.
            SsaOp::PtrAdd {
                base,
                index,
                stride,
                offset,
                ..
            } => {
                let scaled = match index {
                    Some(index) => self
                        .get_congruence(*index)
                        .product(Congruence::residue(*stride)),
                    None => Congruence::exact(0),
                };
                self.get_congruence(*base)
                    .sum(scaled)
                    .sum(Congruence::exact(*offset))
            }
            _ => Congruence::TOP,
        }
    }

    /// The congruence carried through an operation that only reinterprets bits.
    ///
    /// Two conditions, and the second is narrower than it first looks.
    ///
    /// The **destination** must be at least as wide as the bits the modulus
    /// tracks. Below that the result has been truncated to fewer bits than the
    /// residue describes, and what remains is not determined by the residue that
    /// went in.
    ///
    /// The **source** only matters for a sign-extension. A truncation keeps the
    /// low bits and a zero-extension leaves them alone, so either preserves the
    /// residue whatever the source width was - which is why `unsigned` alone is
    /// enough and the source width need not be known at all. A *sign*-extension
    /// writes ones above the source width, and if the source is narrower than
    /// the modulus those ones land inside the residue; so that case wants a
    /// source width, and declines without one.
    ///
    /// The distinction is load-bearing rather than pedantic. The lift types many
    /// temporaries with nothing the target can give a width for, and requiring a
    /// source width unconditionally left every conversion in an opaque
    /// predicate's chain at `Top` - which is to say, it lost the whole chain.
    fn through_reinterpretation(
        operand: Congruence,
        from: Option<u32>,
        to: Option<u32>,
        unsigned: bool,
    ) -> Congruence {
        let wide_enough = |width: Option<u32>| width.is_some_and(|w| w >= Congruence::MODULUS_BITS);
        if !wide_enough(to) {
            return Congruence::TOP;
        }
        if unsigned || wide_enough(from) {
            return operand;
        }
        Congruence::TOP
    }

    /// Computes the output range of a single operation from its operand ranges.
    ///
    /// This is the transfer function of the analysis. Interval arithmetic runs
    /// on mathematical integers, and the machine keeps only the low bits, so
    /// every result is reduced to the window of the shape it is held in (see
    /// [`IntShape`]); an operation that can carry out of its width answers
    /// [`ValueRange::top`] when that shape is unknown. Shifts, `Rem` and
    /// `ArrayLength` are modeled only where a sound bound is available (a
    /// shift, for instance, only by a constant below the value's width), and
    /// comparisons are decided through [`decide_operands`]. Anything not
    /// modeled returns [`ValueRange::top`].
    ///
    /// # Arguments
    ///
    /// * `op` - The operation to evaluate.
    /// * `ssa` - The function, used to look up the operands' and the
    ///   destination's shapes.
    ///
    /// # Returns
    ///
    /// The range proved for the operation's result, in its destination's
    /// window.
    fn evaluate_instruction(&self, op: &SsaOp<T>, ssa: &SsaFunction<T>) -> ValueRange {
        let shape = IntShape::of_result(ssa, op);
        // A result that may have carried out of its width means nothing until
        // it is reduced to that width, and an unknown width cannot reduce it.
        let wrapped =
            |raw: ValueRange| shape.map_or_else(ValueRange::top, |shape| shape.hold(&raw));
        // A result that cannot leave its operands' bits is still held in its
        // destination's window, which the operands' own need not be.
        let held = |raw: ValueRange| shape.map_or(raw.clone(), |shape| shape.hold(&raw));
        match op {
            SsaOp::Const { value, .. } => {
                // The constant's bits, read as its destination reads them: a
                // `U8(200)` written to a signed byte is `-56`.
                let bits = value.as_i64().or_else(|| {
                    value
                        .as_u64()
                        .map(|bits| i64::from_ne_bytes(bits.to_ne_bytes()))
                });
                bits.map_or_else(ValueRange::top, |bits| held(ValueRange::constant(bits)))
            }
            SsaOp::Copy { src, .. } => held(self.get_range(*src)),
            // A select is one arm or the other, so its range is the join of
            // the two - never wider, and never the top the absence of this rule
            // leaves behind. A compiler that has no sub-register write spells
            // `state = (i < n) ? 2 : 3` as a select of two byte constants
            // inserted into a register, and without this the state of a
            // flattened dispatcher reads as "any byte" instead of the two
            // values it takes.
            //
            // Each arm is read where it is chosen: a condition comparing it
            // bounds it there, as it would on a branch's edge. `(n - 1 < 8191)
            // ? n - 1 : 8191` is how a compiler spells `min(n - 1, 8191)`, and
            // its range is `[0, 8191]` whatever `n` is.
            SsaOp::Select {
                condition,
                true_val,
                false_val,
                ..
            } => {
                let comparison = ssa.get_definition(*condition);
                let arm = |value: SsaVarId, taken: bool| {
                    let range = self.get_range(value);
                    comparison
                        .and_then(|comparison| {
                            self.refine_from_comparison(ssa, comparison, value, taken)
                        })
                        .map_or_else(|| range.clone(), |refined| range.meet(&refined))
                };
                held(arm(*true_val, true).join(&arm(*false_val, false)))
            }
            SsaOp::IntConv {
                operand,
                target,
                unsigned,
                ..
            } => held(convert(
                &self.get_range(*operand),
                IntShape::of_var(ssa, *operand),
                IntShape::of_type::<T>(target),
                *unsigned,
            )),
            SsaOp::Add { left, right, .. } => {
                wrapped(self.get_range(*left).add(&self.get_range(*right)))
            }
            SsaOp::Sub { left, right, .. } => {
                // Two addresses of one image move together wherever it lands,
                // so their distance is a constant though neither is: `cmp r3,
                // r0` over `__TMC_END__` loaded twice is zero.
                let symbol = |var: SsaVarId| ssa.symbol_of(var).and_then(ConstValue::resolved_i64);
                match (symbol(*left), symbol(*right)) {
                    (Some(left), Some(right)) => left
                        .checked_sub(right)
                        .map_or_else(ValueRange::top, |distance| {
                            wrapped(ValueRange::constant(distance))
                        }),
                    _ => wrapped(self.get_range(*left).sub(&self.get_range(*right))),
                }
            }
            SsaOp::Mul { left, right, .. } => {
                wrapped(self.get_range(*left).mul(&self.get_range(*right)))
            }
            SsaOp::Neg { operand, .. } => {
                let value = self.get_range(*operand);
                let negated = match (value.min(), value.max()) {
                    (Some(min), Some(max)) => match (min.checked_neg(), max.checked_neg()) {
                        (Some(neg_min), Some(neg_max)) => {
                            ValueRange::bounded(neg_max.min(neg_min), neg_max.max(neg_min))
                        }
                        _ => ValueRange::top(),
                    },
                    _ => ValueRange::top(),
                };
                wrapped(negated)
            }
            SsaOp::Shl { value, amount, .. } => {
                let val_range = self.get_range(*value);
                if let Some(shift) = self.shift_count(ssa, *value, *amount)
                    && let (Some(min), Some(max)) = (val_range.min(), val_range.max())
                    && let (Some(new_min), Some(new_max)) =
                        (min.checked_shl(shift), max.checked_shl(shift))
                    // A left shift is only a multiply while nothing leaves the
                    // top of the `i64`; verify by shifting back. What leaves the
                    // top of the machine width is the wrap below.
                    && new_min.checked_shr(shift) == Some(min)
                    && new_max.checked_shr(shift) == Some(max)
                {
                    return wrapped(ValueRange::bounded(
                        new_min.min(new_max),
                        new_min.max(new_max),
                    ));
                }
                ValueRange::top()
            }
            SsaOp::Or { left, right, .. } | SsaOp::Xor { left, right, .. } => {
                // For non-negative operands the result cannot exceed the next
                // power of two above either bound, and cannot go negative.
                let l = self.get_range(*left);
                let r = self.get_range(*right);
                let raw = match (l.max(), r.max()) {
                    (Some(l_max), Some(r_max))
                        if l.is_always_non_negative()
                            && r.is_always_non_negative()
                            && l_max >= 0
                            && r_max >= 0 =>
                    {
                        let bound = l_max.max(r_max);
                        // Saturate to all-ones at the width of the larger bound.
                        let bits = i64::BITS.saturating_sub(bound.leading_zeros());
                        match i64::try_from(BitWidth::new(bits).mask()) {
                            Ok(all_ones) => ValueRange::bounded(0, all_ones),
                            Err(_) => ValueRange::non_negative(),
                        }
                    }
                    _ => ValueRange::top(),
                };
                held(raw)
            }
            SsaOp::And { left, right, .. } => {
                // **`x & x` is `x`**, and on x86 it is not a curiosity: `test
                // reg, reg` is how every comparison against zero sets the flags,
                // so this shape carries the range that every flag-tested branch
                // then asks about.
                if left == right {
                    return held(self.get_range(*left));
                }
                let (l, r) = (self.get_range(*left), self.get_range(*right));
                if let (Some(left_value), Some(right_value)) = (l.as_constant(), r.as_constant()) {
                    return held(ValueRange::constant(left_value & right_value));
                }
                // **One rule, and a constant mask is a case of it.** AND only
                // ever clears bits, so an operand that is non-negative and at
                // most `m` bounds the *result* to `[0, m]` whatever the other
                // side holds: its sign bit is clear, so the result's is too, and
                // no bit above `m`'s highest survives. Both sides bounded takes
                // the tighter.
                //
                // Bounding by the mask alone is sound but answers `[0, 1]` for
                // `0 & 1` instead of `0`. AArch64 spells the sign test as
                // `(square >> 31) & 1`, so that imprecision would stand between
                // a bounded square and a folded branch.
                let bound = |range: &ValueRange| {
                    range
                        .is_always_non_negative()
                        .then(|| range.max())
                        .flatten()
                };
                let raw = match (bound(&l), bound(&r)) {
                    (Some(left_bound), Some(right_bound)) => {
                        ValueRange::bounded(0, left_bound.min(right_bound))
                    }
                    (Some(only), None) | (None, Some(only)) => ValueRange::bounded(0, only),
                    // A non-negative operand with no upper bound still clears
                    // the sign bit of the result.
                    (None, None) => {
                        if l.is_always_non_negative() || r.is_always_non_negative() {
                            ValueRange::non_negative()
                        } else {
                            ValueRange::top()
                        }
                    }
                };
                held(raw)
            }
            SsaOp::Shr {
                value,
                amount,
                unsigned,
                ..
            } => {
                // The value as the shift reads it: unsigned for a logical
                // shift, signed for an arithmetic one. Over a non-negative
                // reading the two agree, and both divide by a power of two.
                let read = self.operand_view(ssa, *value, !*unsigned);
                let shift = self.shift_count(ssa, *value, *amount);
                if let Some(shift) = shift
                    && read.is_always_non_negative()
                    && let (Some(min), Some(max)) = (read.min(), read.max())
                {
                    return held(ValueRange::bounded(min >> shift, max >> shift));
                }
                // A logical shift by a constant clears the top bits it shifts
                // in, whatever it reads: a 64-bit `x >> 49` lies in
                // `[0, 2^15 - 1]`, the masking `(x << 49) >> 49` spells.
                if *unsigned
                    && let Some(shift) = shift.filter(|shift| *shift > 0)
                    && let Some(width) = ssa.bit_width(*value)
                {
                    let kept = width.saturating_sub(shift);
                    let max = 1i64
                        .checked_shl(kept)
                        .and_then(|bound| bound.checked_sub(1))
                        .filter(|_| kept < 63)
                        .unwrap_or(i64::MAX);
                    return held(ValueRange::bounded(0, max));
                }
                ValueRange::top()
            }
            SsaOp::Rem {
                left,
                right,
                unsigned,
                ..
            } => {
                // Both operands as the remainder reads them; over a
                // non-negative dividend and a positive divisor both readings
                // agree and the result lies below the divisor.
                let divisor = self.operand_view(ssa, *right, !*unsigned);
                if let Some(n) = divisor.as_constant()
                    && n > 0
                    && self
                        .operand_view(ssa, *left, !*unsigned)
                        .is_always_non_negative()
                {
                    return held(ValueRange::bounded(0, n.saturating_sub(1)));
                }
                ValueRange::top()
            }
            // A length is a non-negative count that fits the type it is held
            // in, so it is bounded by the window's upper half rather than
            // wrapped (which would lose the floor to the unbounded top).
            SsaOp::ArrayLength { .. } => match shape {
                Some(shape) if shape.width < 64 => {
                    ValueRange::non_negative().meet(&ValueRange::window(shape.width, true))
                }
                _ => ValueRange::non_negative(),
            },
            SsaOp::NewArr { .. }
            | SsaOp::NewObj { .. }
            | SsaOp::AllocObj { .. }
            | SsaOp::Box { .. }
            | SsaOp::LoadToken { .. } => ValueRange::top(),
            // **A comparison is worth what it proves, not what its type admits.**
            //
            // `0..=1` is the bound every comparison satisfies, but answering it
            // unconditionally would leave the *fixpoint* unable to see what
            // [`try_simplify_comparison`] can see perfectly well after it: a
            // comparison whose operands settle it is a constant. The two would
            // then answer one question differently, which is precisely what
            // [`decide_comparison`]'s own contract says must not happen - so
            // this asks it.
            //
            // The consequence is not cosmetic. A materialised comparison is how
            // MIPS and RISC-V spell every conditional branch - `slt` into a
            // register, then `bnez` on that register - so without this a branch
            // on one could never be decided however completely its operands
            // were known, and a zero-trip latch that folds on an architecture
            // that compares and branches in one instruction would survive on
            // these two.
            SsaOp::Ceq { .. } | SsaOp::Clt { .. } | SsaOp::Cgt { .. } => {
                let decided = match comparison_operands(op) {
                    Some(ComparisonOperands {
                        left,
                        right,
                        cmp,
                        unsigned,
                        ..
                    }) => {
                        let (left_range, right_range) =
                            (self.get_range(left), self.get_range(right));
                        let left_known = Known {
                            range: &left_range,
                            congruence: self.get_congruence(left),
                        };
                        let right_known = Known {
                            range: &right_range,
                            congruence: self.get_congruence(right),
                        };
                        match decide_operands(
                            ssa,
                            cmp,
                            unsigned,
                            (left, left_known),
                            (right, right_known),
                        ) {
                            Some(true) => ValueRange::constant(1),
                            Some(false) => ValueRange::constant(0),
                            None => ValueRange::bounded(0, 1),
                        }
                    }
                    None => ValueRange::bounded(0, 1),
                };
                held(decided)
            }
            // A call returns what the host states its callee returns.
            SsaOp::Call(call) => call
                .dest
                .and_then(|dest| self.results.get(&dest))
                .map_or_else(ValueRange::top, |stated| held(stated.clone())),
            _ => ValueRange::top(),
        }
    }

    /// `var`'s range read in the `signed` or unsigned window of its own width,
    /// or as recorded when its width is unknown.
    ///
    /// A 64-bit value is held signed whatever is asked (see [`IntShape`]), so
    /// an unsigned question about one is only answered where it is
    /// non-negative - which every caller checks.
    fn operand_view(&self, ssa: &SsaFunction<T>, var: SsaVarId, signed: bool) -> ValueRange {
        let range = self.get_range(var);
        match IntShape::of_var(ssa, var) {
            Some(shape) => range.wrap(shape.width, signed),
            None => range,
        }
    }

    /// The count a shift of `value` by `amount` shifts by, when it is a known
    /// constant below `value`'s width.
    ///
    /// A count of the width or more is undefined in the IR - x86 masks it,
    /// other machines shift everything out - so it proves nothing, and neither
    /// does a count for a value of unknown width.
    fn shift_count(&self, ssa: &SsaFunction<T>, value: SsaVarId, amount: SsaVarId) -> Option<u32> {
        let width = ssa.bit_width(value)?;
        let count = self.get_range(amount).as_constant()?;
        u32::try_from(count).ok().filter(|count| *count < width)
    }

    /// Returns `var`'s current range, or the default when none is recorded.
    ///
    /// A missing entry means the variable has not been reached yet in this run;
    /// the default range is the sound stand-in during the optimistic analysis.
    ///
    /// # Arguments
    ///
    /// * `var` - The variable to look up.
    ///
    /// # Returns
    ///
    /// The recorded range, or the default range when absent.
    fn get_range(&self, var: SsaVarId) -> ValueRange {
        if let Some(guarded) = self.guarded.get(&var) {
            return guarded.clone();
        }
        self.ranges.get(&var).cloned().unwrap_or_default()
    }

    /// Returns `true` once some transfer function has recorded a range for
    /// `var`.
    ///
    /// [`Self::get_range`] answers the least-informative range for a variable
    /// that is absent *and* for one recorded as `Top`, which is the right
    /// reading for an operand - both mean "assume anything" - but the wrong one
    /// for deciding whether to wait. This distinguishes them: a terminator
    /// waits for an operand not computed yet, which is about to be, and
    /// decides one recorded as `Top`, which never moves again, so waiting for
    /// it would leave the arms behind it never executable.
    ///
    /// # Arguments
    ///
    /// * `var` - The variable to look up.
    fn is_computed(&self, var: SsaVarId) -> bool {
        self.ranges.contains_key(&var)
    }

    /// Returns `var`'s current congruence, or [`Congruence::TOP`] when none is
    /// recorded.
    fn get_congruence(&self, var: SsaVarId) -> Congruence {
        self.congruences.get(&var).copied().unwrap_or_default()
    }

    /// Revises both of `var`'s abstract values, widening once the value has
    /// grown often enough to look loop-carried.
    ///
    /// **One step, two domains.** The interval and the congruence describe the
    /// same variable at the same point of the same fixpoint, and revising them
    /// separately would give them separate revision counts and separate
    /// worklist entries - so one could widen while the other did not, and a
    /// consumer reading both would be reading two different iterations.
    ///
    /// Widening differs by domain because their heights do. Without widening a
    /// counted loop needs one round per trip, so a bounded run stops mid-ascent
    /// holding a range that is too narrow - the unsound direction. An interval
    /// widens by dropping the unstable bound to infinity. A congruence is a
    /// subset of sixty-four residues, so *joining* is already a bounded ascent:
    /// the set only grows, at most sixty-four times, and reaches `Top` on its
    /// own. Joining is therefore both the widening and the more precise choice.
    fn update_value(
        &mut self,
        var: SsaVarId,
        new_range: &ValueRange,
        new_congruence: Congruence,
        cause: Cause,
        flow: &mut Flow,
    ) -> bool {
        // The raw entries, not the `get_*` readers: absent here means "never
        // computed", and the first computation stands on its own. Reading the
        // least-informative value that absence means to an *operand* would make
        // every join saturate immediately and both domains would state nothing.
        let computed_range = self.ranges.get(&var).cloned();
        let computed_congruence = self.congruences.get(&var).copied();
        // **Monotone, in both domains: joined or widened, never replaced.**
        //
        // This analysis decides a branch from an *interval*, not from a
        // constant, and that is only sound if an interval can never be narrower
        // than the truth. Replacing the previous value does not give that.
        // A value computed while only some of a block's predecessors are known
        // executable is computed from a partial phi, so it can come out
        // narrower than it will finally be; a branch decided on it prunes an
        // edge, and the pruned edge is the one that would have widened it. The
        // prophecy is self-fulfilling, and the fixpoint settles on an executable
        // set that excludes a reachable arm.
        //
        // Joining removes the question: the value only ever grows, so an early
        // evaluation is an under-approximation the next one repairs, and no
        // decision is ever made on a value that later turns out to have been too
        // tight. Nothing is lost at the fixpoint either - the inputs are
        // monotone too, so the last evaluation is the widest and the join equals
        // it.
        //
        // Widening still applies on top, for the reason it always did: a
        // loop-carried interval grows by one step per trip, so joining alone
        // would need as many rounds as the loop has trips. It is reserved for
        // growth an operand's move caused; see `Cause`.
        let next_range = match &computed_range {
            None => new_range.clone(),
            Some(old) => {
                let joined = old.join(new_range);
                // A run checking an invariant widens phis alone.
                let widens = self
                    .assumed
                    .as_ref()
                    .is_none_or(|assumption| assumption.phis.contains(&var));
                if cause == Cause::Moved && joined != *old {
                    let growths = self.update_counts.entry(var).or_insert(0);
                    *growths = growths.saturating_add(1);
                    if widens && *growths > WIDEN_AFTER_REVISIONS {
                        old.widen(new_range)
                    } else {
                        joined
                    }
                } else {
                    joined
                }
            }
        };
        // An assumed phi stays within its assumed interval, which widening
        // then reaches rather than passing: whether its operands stay within
        // it too is checked once the run settles.
        let next_range = match self
            .assumed
            .as_ref()
            .and_then(|assumption| assumption.held.get(&var))
        {
            Some(held) => next_range.meet(held),
            None => next_range,
        };
        // The congruence needs no widening of its own: it is a subset of
        // sixty-four residues, so joining is already a bounded ascent that
        // reaches `Top` in at most that many steps.
        let next_congruence = match computed_congruence {
            Some(old) => old.join(new_congruence),
            None => new_congruence,
        };
        let mut changed = false;
        if computed_range.as_ref() != Some(&next_range) {
            self.ranges.insert(var, next_range);
            changed = true;
        }
        if computed_congruence != Some(next_congruence) {
            self.congruences.insert(var, next_congruence);
            changed = true;
        }
        if changed {
            flow.moved(var);
        }
        changed
    }
}

/// The width an operation computes in, for the congruence domain: the
/// destination's, or the operands' when the destination has none.
fn operation_width<T: Target>(op: &SsaOp<T>, ssa: &SsaFunction<T>) -> Option<u32> {
    op.dest().and_then(|dest| ssa.bit_width(dest)).or_else(|| {
        op.width_operand(|operand| ssa.bit_width(operand))
            .and_then(|operand| ssa.bit_width(operand))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::range::IntervalRange,
        ir::{
            CmpKind,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MockTarget, MockType},
    };

    fn instr(op: SsaOp<MockTarget>) -> SsaInstruction<MockTarget> {
        SsaInstruction::synthetic(op)
    }

    fn local_at(
        ssa: &mut SsaFunction<MockTarget>,
        idx: u16,
        block: usize,
        instr: usize,
    ) -> SsaVarId {
        ssa.create_variable(
            VariableOrigin::Local(idx),
            0,
            DefSite::instruction(block, instr),
            MockType::I32,
        )
    }

    fn counted_loop(limit: Option<i32>) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 4);
        let unknown = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let start = local_at(&mut ssa, 0, 0, 0);
        let bound = local_at(&mut ssa, 1, 0, 1);
        let counter =
            ssa.create_variable(VariableOrigin::Local(2), 0, DefSite::phi(1), MockType::I32);
        let one = local_at(&mut ssa, 3, 2, 0);
        let next = local_at(&mut ssa, 4, 2, 1);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: start,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(match limit {
            Some(limit) => SsaOp::Const {
                dest: bound,
                value: ConstValue::I32(limit),
            },
            None => SsaOp::Copy {
                dest: bound,
                src: unknown,
            },
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(counter, VariableOrigin::Local(2));
        phi.add_operand(PhiOperand::new(start, 0));
        phi.add_operand(PhiOperand::new(next, 2));
        b1.add_phi(phi);
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: counter,
            right: bound,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        b2.add_instruction(instr(SsaOp::Add {
            dest: next,
            left: counter,
            right: one,
            flags: None,
        }));
        b2.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(Some(counter))));
        ssa.add_block(b3);
        ssa.recompute_uses();
        (ssa, counter, next)
    }

    #[test]
    fn every_ordering_refines_the_arm_it_is_on() {
        let x = SsaVarId::from_index(0);
        let result = ValueRanges::from_test_entries([(x, ValueRange::bounded(0, 100))], 0);
        let limit = ValueRange::constant(36);
        let at_least = |low| Some(ValueRange::Interval(IntervalRange::at_least(low)));
        let at_most = |high| Some(ValueRange::Interval(IntervalRange::at_most(high)));
        let cases = [
            (CmpKind::Lt, true, true, at_most(35)),
            (CmpKind::Lt, true, false, at_least(36)),
            (CmpKind::Le, true, true, at_most(36)),
            (CmpKind::Le, true, false, at_least(37)),
            (CmpKind::Gt, true, true, at_least(37)),
            (CmpKind::Gt, true, false, at_most(36)),
            (CmpKind::Ge, true, true, at_least(36)),
            (CmpKind::Ge, true, false, at_most(35)),
            (CmpKind::Le, false, true, at_least(36)),
            (CmpKind::Le, false, false, at_most(35)),
            (CmpKind::Lt, false, true, at_least(37)),
            (CmpKind::Ge, false, true, at_most(36)),
            (CmpKind::Gt, false, false, at_least(36)),
        ];
        for (cmp, x_is_left, taken, expected) in cases {
            assert_eq!(
                result.refine_against(x, None, &limit, None, cmp, false, taken, x_is_left),
                expected,
                "{cmp} with x {} and the arm {}",
                if x_is_left { "left" } else { "right" },
                if taken { "taken" } else { "not taken" },
            );
        }
    }

    #[test]
    fn a_sweep_revises_a_read_a_guard_left_stale() {
        let (ssa, counter, next) = counted_loop(Some(10));
        let cfg = SsaCfg::from_ssa(&ssa);
        let mut analysis: RangeAnalysis<MockTarget> = RangeAnalysis::new(64, Probe::none());
        analysis.assumed = Some(Assumption {
            held: [(counter, ValueRange::bounded(0, 10))]
                .into_iter()
                .collect(),
            phis: [counter].into_iter().collect(),
            dominators: compute_dominators(&cfg, cfg.entry()),
            predecessors: predecessor_counts(&cfg, ssa.block_count()),
        });
        let mut flow = Flow::start(&ssa, &cfg, &mut analysis);
        assert!(flow.settle(&ssa, &cfg, &mut analysis));
        assert_eq!(analysis.get_range(next), ValueRange::bounded(1, 10));
        analysis.ranges.insert(next, ValueRange::bounded(1, 3));
        analysis.sweep_assumed(&ssa, &cfg, &mut flow);
        assert!(flow.settle(&ssa, &cfg, &mut analysis));
        assert_eq!(analysis.get_range(next), ValueRange::bounded(1, 10));
        analysis.sweep_assumed(&ssa, &cfg, &mut flow);
        assert!(flow.is_settled());
    }

    #[test]
    fn and_is_bounded_by_whichever_side_is_non_negative() {
        let evaluate = |left: ValueRange, right: ValueRange| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
            let a = local_at(&mut ssa, 0, 0, 0);
            let b = local_at(&mut ssa, 1, 0, 1);
            let dest = local_at(&mut ssa, 2, 0, 2);
            let mut analysis: RangeAnalysis<MockTarget> = RangeAnalysis::new(20, Probe::none());
            analysis.ranges.insert(a, left);
            analysis.ranges.insert(b, right);
            analysis.evaluate_instruction(
                &SsaOp::And {
                    dest,
                    left: a,
                    right: b,
                    flags: None,
                },
                &ssa,
            )
        };

        assert_eq!(
            evaluate(ValueRange::constant(5), ValueRange::constant(3)),
            ValueRange::constant(1),
            "two constants give the constant AND, not a bound around it"
        );
        assert_eq!(
            evaluate(ValueRange::bounded(0, 7), ValueRange::bounded(0, 1_000)),
            ValueRange::bounded(0, 7),
            "the tighter non-negative side bounds the result"
        );
        assert_eq!(
            evaluate(ValueRange::top(), ValueRange::bounded(0, 15)),
            ValueRange::bounded(0, 15),
            "a non-negative mask bounds the result whatever the other side is"
        );
        assert!(
            evaluate(ValueRange::top(), ValueRange::bounded(-16, -1)).is_top(),
            "a negative operand clears nothing reliably"
        );
    }

    #[test]
    fn a_moved_result_is_reported_moved() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let operand = local_at(&mut ssa, 0, 0, 0);
        let result = local_at(&mut ssa, 1, 0, 1);
        let flags = local_at(&mut ssa, 2, 0, 1);

        let mut block = SsaBlock::new(0);
        block.add_instruction(instr(SsaOp::LoadArg {
            dest: operand,
            arg_index: 0,
        }));
        block.add_instruction(instr(SsaOp::And {
            dest: result,
            left: operand,
            right: operand,
            flags: Some(flags),
        }));
        block.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(block);
        ssa.recompute_uses();

        let instruction = ssa
            .block(0)
            .and_then(|block| block.instruction(1))
            .expect("the `and`")
            .clone();

        let mut analysis: RangeAnalysis<MockTarget> = RangeAnalysis::new(20, Probe::none());
        let mut flow = Flow::default();
        analysis.ranges.insert(operand, ValueRange::constant(0));
        assert!(analysis.update_instruction_defs(&instruction, 0, &ssa, Cause::Moved, &mut flow));
        analysis.ranges.insert(operand, ValueRange::bounded(0, 1));
        assert!(analysis.update_instruction_defs(&instruction, 0, &ssa, Cause::Moved, &mut flow));
        assert!(!analysis.update_instruction_defs(&instruction, 0, &ssa, Cause::Moved, &mut flow));
    }

    #[test]
    fn and_carries_its_operands_bounds_when_neither_is_constant() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let value = local_at(&mut ssa, 0, 0, 0);
        drop(ssa);
        let analysis: RangeAnalysis<MockTarget> = RangeAnalysis::new(20, Probe::none());
        let self_and = analysis.evaluate_instruction(
            &SsaOp::And {
                dest: value,
                left: value,
                right: value,
                flags: None,
            },
            &SsaFunction::<MockTarget>::new(0, 1),
        );
        assert!(
            self_and.is_top(),
            "an unknown value ANDed with itself is still that unknown value"
        );
    }
}

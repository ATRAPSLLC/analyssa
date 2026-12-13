//! [`FunctionAnalyses`] - the derived analyses of one SSA function, each
//! computed at most once.
//!
//! # Why this exists
//!
//! Several analyses in [`crate::analysis`] are pure functions of a function's
//! SSA: run them twice on the same IR and they return the same thing. The
//! pipeline does exactly that - a driver that re-recovers a function's types
//! because its *seeds* moved re-derives the points-to relation and the alias
//! keys as well, even though the IR it derived them from cannot have changed.
//!
//! # Validity
//!
//! A derived analysis is valid exactly as long as the IR it was derived from is
//! unchanged, and nothing about a `(key, analysis)` pair records that. So the
//! memo **borrows** the function it describes and hands that same borrow back
//! through [`FunctionAnalyses::ir`]: while a handle is alive no `&mut
//! SsaFunction` can exist, so a cached analysis cannot outlive the IR it
//! describes and a consumer cannot pair one function's relation with another's
//! IR. Misuse does not compile rather than being caught by review.
//!
//! The consequence is that a handle cannot span a mutation. Code that rewrites
//! the IR between two analyses builds a second handle afterwards, and that is
//! the honest outcome: those two analyses genuinely describe different
//! programs.
//!
//! # Laziness
//!
//! Nothing is computed until asked for. This is load-bearing, not an
//! optimization: callers exist that return early without ever needing an
//! analysis, and an eager handle would do work the current code skips.

use std::{
    borrow::Borrow,
    collections::BTreeMap,
    marker::PhantomData,
    ptr,
    sync::{Arc, OnceLock, Weak},
};

use crate::{
    analysis::{
        address::{AddressWalk, AliasKey},
        cfg::SsaCfg,
        consts::Machine,
        context::{AnalysisContext, ContextKey},
        dataflow::SparseDenseSchedule,
        defuse::DefUseIndex,
        loops::{LoopForest, detect_loops},
        memory::MemorySsa,
        pointsto::{AliasOracle, CallEscape, PointsTo, analyze_function},
        ranges::{self, ValueRanges},
    },
    budget::{Exhaustion, Unfinished},
    graph::algorithms::DominatorTree,
    ir::{
        function::{AddressTakenSlots, InstrLocations, PartSet, SsaFunction},
        store::{Analysis, Held},
    },
    target::Target,
};

/// The derived analyses of one SSA function, computed on demand and reused.
///
/// Each analysis is a separate slot, so a consumer that needs only one pays
/// only for that one. Slots are [`OnceLock`]s rather than a lock around a map:
/// accessors take `&self`, the type stays `Sync`, and once a slot is filled
/// reads are uncontended.
///
/// A slot holds what its analysis answered under the context, an answer the
/// context's interrupt stopped included: a tripped interrupt stays tripped,
/// so asked again under it the analysis would stop again, and the run these
/// analyses serve fails.
///
/// # Examples
///
/// ```
/// use analyssa::{
///     analysis::{
///         AnalysisContext,
///         cache::{AnalysisKind, FunctionAnalyses},
///     },
///     testing,
/// };
///
/// let ir = testing::const_i32_return(7);
/// let analyses = FunctionAnalyses::new(&ir, &AnalysisContext::new(testing::MACHINE));
/// assert!(!analyses.is_computed(AnalysisKind::PointsTo), "nothing is solved up front");
///
/// let relation = analyses.points_to(); // solves here
/// let again = analyses.points_to(); // same relation, no second solve
/// assert!(std::ptr::eq(relation, again));
/// assert!(analyses.is_computed(AnalysisKind::PointsTo));
/// assert!(!analyses.is_computed(AnalysisKind::DefUse), "other slots stay empty");
/// ```
#[derive(Debug)]
pub struct FunctionAnalyses<'ir, T: Target> {
    /// The function every slot below describes.
    ir: &'ir SsaFunction<T>,
    /// What the analyses run under: the machine, the work budget, what the
    /// called functions do, and the interrupt a long analysis asks.
    context: AnalysisContext<'ir>,
    /// Exception-aware control-flow graph ([`SsaCfg::from_ssa`]).
    cfg: OnceLock<SsaCfg<'ir, T>>,
    /// Exception-aware dominator tree ([`SsaCfg::dominators`]).
    dominators: OnceLock<Arc<DominatorTree>>,
    /// Natural loop forest ([`detect_loops`]).
    loops: OnceLock<LoopForest>,
    /// Inclusion-based points-to relation ([`analyze_function`]).
    points_to: OnceLock<Arc<PointsTo>>,
    /// Which cells a call can write, answered from the points-to relation
    /// ([`CallEscape::of`]).
    call_escape: OnceLock<CallEscape>,
    /// Cell-identity projection of the function's addresses
    /// ([`AddressWalk::alias_keys`](crate::analysis::address::AddressWalk::alias_keys)).
    alias_keys: OnceLock<BTreeMap<u32, AliasKey>>,
    /// Definitions and uses of every value ([`DefUseIndex::build`]).
    def_use: OnceLock<Arc<DefUseIndex<T>>>,
    /// Proved value ranges, or the budget the fixpoint ran out of
    /// ([`ranges::analyze`]).
    ranges: OnceLock<Result<Arc<ValueRanges>, Unfinished>>,
    /// Where each instruction identity currently sits
    /// ([`SsaFunction::instruction_locations`]).
    instr_locations: OnceLock<InstrLocations>,
    /// Which argument and local slots escape
    /// ([`SsaFunction::address_taken_slots`]).
    address_taken: OnceLock<AddressTakenSlots>,
    /// What a sparse/dense solve schedules from the function alone
    /// ([`SparseDenseSchedule::of`]).
    sparse_dense: OnceLock<SparseDenseSchedule>,
    /// The function's memory, read through the points-to relation above
    /// ([`MemorySsa::build_with_cfg`]).
    memory: OnceLock<Arc<MemorySsa<T>>>,
    /// What of the context the analyses depend on ([`AnalysisContext::key`]),
    /// read once: under a key, the points-to relation, the definitions and
    /// uses, the ranges and the memory SSA are the ones the function keeps
    /// ([`AnalysisStore`](crate::ir::store::AnalysisStore)); without one, the
    /// slots above are the only place they are kept.
    key: OnceLock<Option<ContextKey>>,
    /// Where the points-to relation, the definitions and uses, the ranges and
    /// the memory SSA are held past the handle, when its opener holds them
    /// for its readers to come ([`Self::under`]).
    held: Option<&'ir Held>,
    /// Where the handle holds them itself when its opener holds nothing: the
    /// function shares them with every reader while the handle stands.
    /// Declared after the slots holding them, so a dropped handle lets them
    /// go before this lets the function's entries of them go.
    own: Held,
}

impl<'ir, T: Target> FunctionAnalyses<'ir, T> {
    /// Builds an empty set of analyses over `ir`, run under `context`: on its
    /// machine, within its budget, with its called functions' models, and
    /// asking its interrupt.
    ///
    /// Nothing is computed here; each accessor computes its own slot on first
    /// use.
    #[must_use]
    pub const fn new(ir: &'ir SsaFunction<T>, context: &AnalysisContext<'ir>) -> Self {
        Self {
            ir,
            context: *context,
            cfg: OnceLock::new(),
            dominators: OnceLock::new(),
            loops: OnceLock::new(),
            points_to: OnceLock::new(),
            call_escape: OnceLock::new(),
            alias_keys: OnceLock::new(),
            def_use: OnceLock::new(),
            ranges: OnceLock::new(),
            instr_locations: OnceLock::new(),
            address_taken: OnceLock::new(),
            sparse_dense: OnceLock::new(),
            memory: OnceLock::new(),
            key: OnceLock::new(),
            held: None,
            own: Held::new(),
        }
    }

    /// Returns the function these analyses describe.
    ///
    /// Consumers should read the IR through this rather than carrying their own
    /// reference alongside the handle - that is what makes a mismatched pair
    /// unrepresentable.
    #[must_use]
    pub const fn ir(&self) -> &'ir SsaFunction<T> {
        self.ir
    }

    /// Returns what the analyses run under ([`AnalysisContext`]): an analysis
    /// a consumer runs over [`Self::ir`] runs under the same.
    #[must_use]
    pub const fn context(&self) -> &AnalysisContext<'ir> {
        &self.context
    }

    /// Builds an empty set of analyses over `ir`, run under `context` and
    /// shared by the function under `key`, the ones `held` holds for its
    /// owner's readers to come: a key the owner minted for a context with
    /// none of its own ([`ContextKey::unique`]) shares its answers among the
    /// handles it opens.
    #[must_use]
    pub fn under(
        ir: &'ir SsaFunction<T>,
        context: &AnalysisContext<'ir>,
        key: &ContextKey,
        held: &'ir Held,
    ) -> Self {
        let mut analyses = Self::new(ir, context);
        let _ = analyses.key.set(Some(key.clone()));
        analyses.held = Some(held);
        analyses
    }

    /// Who holds the answers the function shares: the opener's holder,
    /// else the handle's own.
    fn holder(&self) -> Option<&Held> {
        Some(self.held.unwrap_or(&self.own))
    }

    /// What of the context the analyses depend on, read once
    /// ([`AnalysisContext::key`]).
    fn key(&self) -> Option<&ContextKey> {
        self.key.get_or_init(|| self.context.key()).as_ref()
    }

    /// Returns the machine the analyses run on.
    #[must_use]
    pub fn machine(&self) -> Machine {
        self.context.machine()
    }

    /// Returns the function's points-to relation, solving on first use.
    ///
    /// See [`analyze_function`] for what the relation models.
    #[must_use]
    pub fn points_to(&self) -> &PointsTo {
        self.shared_points_to()
    }

    /// The points-to relation as the slot shares it, solving on first use.
    fn shared_points_to(&self) -> &Arc<PointsTo> {
        self.points_to
            .get_or_init(|| PointsToOf::of(self.ir, &self.context, self.key(), self.holder()))
    }

    /// Returns which cells the function's calls can write, deriving the oracle
    /// from the points-to relation on first use.
    ///
    /// See [`CallEscape::of`]. A function whose types are recovered many times
    /// asks the same oracle in every solve.
    #[must_use]
    pub fn call_escape(&self) -> &CallEscape {
        self.call_escape
            .get_or_init(|| CallEscape::of(Arc::clone(self.shared_points_to()), self.ir))
    }

    /// Returns the function's alias keys, deriving them on first use.
    ///
    /// See [`AddressWalk::alias_keys`](crate::analysis::address::AddressWalk::alias_keys) for the cell-identity projection.
    #[must_use]
    pub fn alias_keys(&self) -> &BTreeMap<u32, AliasKey> {
        self.alias_keys
            .get_or_init(|| AddressWalk::new(self.ir, self.machine().ptr_size).alias_keys())
    }

    /// Returns the function's definitions and uses, indexing on first use.
    ///
    /// See [`DefUseIndex`]; built without the defining operations.
    #[must_use]
    pub fn def_use(&self) -> &DefUseIndex<T> {
        self.def_use
            .get_or_init(|| DefUseOf::of(self.ir, self.holder()))
    }

    /// Returns the function's proved value ranges, solving on first use.
    ///
    /// The same answer a pass reads from its environment's
    /// [`RangeFacts`](crate::analysis::ranges::RangeFacts): under a context
    /// with a key, both are the one the function keeps ([`RangesOf`]).
    ///
    /// # Errors
    ///
    /// What [`ranges::analyze`] reports: the exhaustion of a fixpoint that did
    /// not converge within the budget, which means "no facts", not "no
    /// constraints", or the interruption.
    pub fn ranges(&self) -> Result<&ValueRanges, Unfinished> {
        self.ranges
            .get_or_init(|| RangesOf::of(self.ir, &self.context, self.key(), self.holder()))
            .as_ref()
            .map(|ranges| &**ranges)
            .map_err(|unfinished| *unfinished)
    }

    /// Returns where every identified instruction currently sits, indexing on
    /// first use.
    ///
    /// One walk answers a whole host table's worth of lookups; see
    /// [`InstrLocations`].
    #[must_use]
    pub fn instr_locations(&self) -> &InstrLocations {
        self.instr_locations
            .get_or_init(|| self.ir.instruction_locations())
    }

    /// Returns which argument and local slots escape, scanning on first use.
    #[must_use]
    pub fn address_taken(&self) -> &AddressTakenSlots {
        self.address_taken
            .get_or_init(|| self.ir.address_taken_slots())
    }

    /// Returns the function's sparse/dense solve schedule, deriving it on first
    /// use.
    ///
    /// See [`SparseDenseSchedule`]; what [`solve_sparse_dense`] takes so a
    /// function solved again under new seeds is not scheduled again.
    ///
    /// [`solve_sparse_dense`]: crate::analysis::dataflow::solve_sparse_dense
    #[must_use]
    pub fn sparse_dense_schedule(&self) -> &SparseDenseSchedule {
        self.sparse_dense
            .get_or_init(|| SparseDenseSchedule::of(self.ir))
    }

    /// Returns the function's exception-aware control-flow graph, building it
    /// on first use.
    #[must_use]
    pub fn cfg(&self) -> &SsaCfg<'ir, T> {
        self.cfg.get_or_init(|| SsaCfg::from_ssa(self.ir))
    }

    /// Returns the function's exception-aware dominator tree, building it on
    /// first use via [`SsaCfg::dominators`].
    #[must_use]
    pub fn dominators(&self) -> &DominatorTree {
        self.dominators.get_or_init(|| self.cfg().dominators())
    }

    /// Returns the function's natural loop forest, computing it on first use
    /// over [`Self::cfg`] and [`Self::dominators`].
    #[must_use]
    pub fn loops(&self) -> &LoopForest {
        self.loops
            .get_or_init(|| detect_loops(self.cfg(), self.dominators()))
    }

    /// Returns the function's memory SSA as a shared [`Arc`], building it on
    /// first use.
    #[must_use]
    pub fn memory_ssa_arc(&self) -> Arc<MemorySsa<T>> {
        Arc::clone(self.memory.get_or_init(|| {
            MemorySsaOf::of(
                self.ir,
                &self.context,
                self.key(),
                self.holder(),
                || Arc::clone(self.shared_points_to()),
                || self.ranges(),
            )
        }))
    }

    /// Returns the function's memory SSA, building it on first use.
    ///
    /// Built over the points-to relation and the ranges these analyses hold
    /// ([`Self::points_to`], [`Self::ranges`]), each solved here only where
    /// the build reads it, so every reader of the function's memory, its
    /// relation and its ranges shares one of each.
    #[must_use]
    pub fn memory_ssa(&self) -> &MemorySsa<T> {
        self.memory.get_or_init(|| {
            MemorySsaOf::of(
                self.ir,
                &self.context,
                self.key(),
                self.holder(),
                || Arc::clone(self.shared_points_to()),
                || self.ranges(),
            )
        })
    }

    /// Returns whether an analysis has been computed, for tests and for
    /// cache accounting.
    #[must_use]
    pub fn is_computed(&self, analysis: AnalysisKind) -> bool {
        match analysis {
            AnalysisKind::PointsTo => self.points_to.get().is_some(),
            AnalysisKind::CallEscape => self.call_escape.get().is_some(),
            AnalysisKind::AliasKeys => self.alias_keys.get().is_some(),
            AnalysisKind::DefUse => self.def_use.get().is_some(),
            AnalysisKind::Ranges => self.ranges.get().is_some(),
            AnalysisKind::InstrLocations => self.instr_locations.get().is_some(),
            AnalysisKind::AddressTaken => self.address_taken.get().is_some(),
            AnalysisKind::SparseDenseSchedule => self.sparse_dense.get().is_some(),
            AnalysisKind::MemorySsa => self.memory.get().is_some(),
        }
    }
}

/// Each question solves what it reads the first time it is asked: a call's
/// the oracle ([`Self::call_escape`]), an overlap's the relation
/// ([`Self::points_to`]).
impl<T: Target> AliasOracle for FunctionAnalyses<'_, T> {
    fn clobbers(&self, key: &AliasKey) -> bool {
        self.call_escape().clobbers(key)
    }

    fn points_to(&self) -> &PointsTo {
        Self::points_to(self)
    }
}

/// A function's points-to relation as the function shares it
/// ([`AnalysisStore::shared`](crate::ir::store::AnalysisStore::shared)), by
/// the key of the context it was solved under: solved once per state of the
/// function and context key while some holder holds it, whichever pass or
/// handle asks.
pub struct PointsToOf;

impl Analysis for PointsToOf {
    type Kept = Option<Weak<PointsTo>>;
    type Key = ContextKey;
    const READS: PartSet = PartSet::COMPUTATION;

    fn holds(kept: &Self::Kept) -> bool {
        kept.as_ref()
            .is_some_and(|shared| shared.strong_count() > 0)
    }
}

impl PointsToOf {
    /// `ir`'s points-to relation under `context`, whose key is `key`: the
    /// one `ir` shares of its state under that key, else solved
    /// ([`analyze_function`]); `holder`, where there is one, holds it, and
    /// `ir` shares a solved one while it does unless the interrupt stopped
    /// it. A context without a key shares nothing.
    #[must_use]
    pub fn of<T: Target>(
        ir: &SsaFunction<T>,
        context: &AnalysisContext<'_>,
        key: Option<&ContextKey>,
        holder: Option<&Held>,
    ) -> Arc<PointsTo> {
        match key {
            Some(key) => ir.analyses().shared::<Self, _>(
                holder,
                ir.state(),
                key,
                || analyze_function(ir, context),
                |relation| !relation.interrupted(),
            ),
            None => analyze_function(ir, context),
        }
    }
}

/// A function's definitions and uses as the function shares them, the
/// defining operations included once a reader asked for them: indexed once
/// per state of the function while some holder holds them.
pub struct DefUseOf<T>(PhantomData<T>);

impl<T: Target> Analysis for DefUseOf<T> {
    type Kept = Option<Weak<DefUseIndex<T>>>;
    type Key = ();
    const READS: PartSet = PartSet::COMPUTATION;

    fn holds(kept: &Self::Kept) -> bool {
        kept.as_ref()
            .is_some_and(|shared| shared.strong_count() > 0)
    }
}

impl<T: Target> DefUseOf<T> {
    /// `ir`'s definitions and uses ([`DefUseIndex::build`]): the ones `ir`
    /// shares of its state, else indexed; `holder`, where there is one,
    /// holds them, and `ir` shares them while it does.
    #[must_use]
    pub fn of(ir: &SsaFunction<T>, holder: Option<&Held>) -> Arc<DefUseIndex<T>> {
        ir.analyses().shared::<Self, _>(
            holder,
            ir.state(),
            &(),
            || Arc::new(DefUseIndex::build(ir)),
            |_| true,
        )
    }

    /// `ir`'s definitions and uses with each value's defining operation
    /// ([`DefUseIndex::build_with_ops`]): the shared index where it holds
    /// them, else one built with them; `holder`, where there is one, holds
    /// the index, and `ir` shares one built here in place of the plain one,
    /// answering every reader of the plain index as well.
    #[must_use]
    pub fn with_ops(ir: &SsaFunction<T>, holder: Option<&Held>) -> Arc<DefUseIndex<T>> {
        let state = ir.state();
        let store = ir.analyses();
        let shared = store
            .find::<Self, _>(state, &(), |kept| kept.as_ref()?.upgrade())
            .filter(|index| index.has_ops());
        let index = shared.unwrap_or_else(|| Arc::new(DefUseIndex::build_with_ops(ir)));
        if let Some(holder) = holder {
            store.share::<Self, _>(holder, state, &(), &index, |kept| {
                if !kept
                    .as_ref()
                    .is_some_and(|kept| ptr::eq(kept.as_ptr(), Arc::as_ptr(&index)))
                {
                    *kept = Some(Arc::downgrade(&index));
                }
            });
        }
        index
    }
}

/// A function's proved value ranges as the function shares them, by the key
/// of the context they were solved under, a fixpoint the budget stopped
/// included: solved once per state of the function and context key while
/// some holder holds them. An exhaustion, a few words, is kept outright.
pub struct RangesOf;

impl Analysis for RangesOf {
    type Kept = Option<Result<Weak<ValueRanges>, Exhaustion>>;
    type Key = ContextKey;
    const READS: PartSet = PartSet::COMPUTATION;

    fn holds(kept: &Self::Kept) -> bool {
        match kept {
            Some(Ok(shared)) => shared.strong_count() > 0,
            Some(Err(_)) => true,
            None => false,
        }
    }
}

impl RangesOf {
    /// `ir`'s value ranges under `context`, whose key is `key`: the ones
    /// `ir` keeps of its state under that key, else solved
    /// ([`ranges::analyze`]). `holder`, where there is one, holds proved
    /// ranges, and `ir` shares solved ones while it does; a fixpoint the
    /// budget stopped is kept outright; nothing the interrupt stopped is
    /// kept. A context without a key keeps nothing.
    ///
    /// # Errors
    ///
    /// The exhaustion of a fixpoint that did not converge within the budget,
    /// which means "no facts", or the interruption.
    pub fn of<T: Target>(
        ir: &SsaFunction<T>,
        context: &AnalysisContext<'_>,
        key: Option<&ContextKey>,
        holder: Option<&Held>,
    ) -> Result<Arc<ValueRanges>, Unfinished> {
        let solve = || ranges::analyze(ir, context, &BTreeMap::new()).map(Arc::new);
        let Some(key) = key else {
            return solve();
        };
        let state = ir.state();
        let store = ir.analyses();
        let answer = store
            .find::<Self, _>(state, key, |kept| match kept.as_ref()? {
                Ok(ranges) => ranges.upgrade().map(Ok),
                Err(exhaustion) => Some(Err(Unfinished::from(*exhaustion))),
            })
            .unwrap_or_else(|| {
                let solved = solve();
                if let Err(Unfinished::Exhausted(exhaustion)) = &solved {
                    store.read::<Self, _>(state, key.clone(), |kept| {
                        *kept = Some(Err(*exhaustion));
                    });
                }
                solved
            });
        if let (Ok(ranges), Some(holder)) = (&answer, holder) {
            store.share::<Self, _>(holder, state, key, ranges, |kept| {
                if !Self::holds(kept) {
                    *kept = Some(Ok(Arc::downgrade(ranges)));
                }
            });
        }
        answer
    }
}

/// A function's memory SSA as the function shares it, by the key of the
/// context it was built under: built once per state of the function and
/// context key while some holder holds it.
pub struct MemorySsaOf<T>(PhantomData<T>);

impl<T: Target> Analysis for MemorySsaOf<T> {
    type Kept = Option<Weak<MemorySsa<T>>>;
    type Key = ContextKey;
    const READS: PartSet = PartSet::COMPUTATION;

    fn holds(kept: &Self::Kept) -> bool {
        kept.as_ref()
            .is_some_and(|shared| shared.strong_count() > 0)
    }
}

impl<T: Target> MemorySsaOf<T> {
    /// `ir`'s memory SSA under `context`, whose key is `key`: the one `ir`
    /// shares of its state under that key, else built over the points-to
    /// relation and the ranges `points_to` and `ranges` give, each asked
    /// only where the build reads it ([`MemorySsa::build_with_cfg`]);
    /// `holder`, where there is one, holds it, and `ir` shares a built one
    /// while it does unless the interrupt stopped it. A context without a
    /// key shares nothing.
    pub fn of<V: Borrow<ValueRanges>>(
        ir: &SsaFunction<T>,
        context: &AnalysisContext<'_>,
        key: Option<&ContextKey>,
        holder: Option<&Held>,
        points_to: impl FnOnce() -> Arc<PointsTo>,
        ranges: impl FnOnce() -> Result<V, Unfinished>,
    ) -> Arc<MemorySsa<T>> {
        let build = || {
            Arc::new(MemorySsa::build_with_cfg(
                &SsaCfg::from_ssa(ir),
                context,
                points_to,
                ranges,
            ))
        };
        match key {
            Some(key) => {
                ir.analyses()
                    .shared::<Self, _>(holder, ir.state(), key, build, |memory| {
                        !memory.interrupted()
                    })
            }
            None => build(),
        }
    }
}

/// Names one of the analyses [`FunctionAnalyses`] holds.
///
/// The "analysis id" half of the `(function, analysis)` key: the cache key
/// selects the function, this selects which of its analyses is meant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnalysisKind {
    /// The inclusion-based points-to relation.
    PointsTo,
    /// Which cells a call can write.
    CallEscape,
    /// The cell-identity alias keys.
    AliasKeys,
    /// The definitions and uses of every value.
    DefUse,
    /// The proved value ranges.
    Ranges,
    /// Where each instruction identity sits.
    InstrLocations,
    /// Which argument and local slots escape.
    AddressTaken,
    /// What a sparse/dense solve schedules from the function alone.
    SparseDenseSchedule,
    /// The function's memory SSA.
    MemorySsa,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::{
            address::AddressBase,
            budget::{Budget, Unfinished, WorkBudget},
            ranges::ValueRanges,
        },
        ir::{instruction::SsaInstruction, ops::SsaOp, variable::SsaVarId},
        testing::{MACHINE, MockTarget, const_i32_return, memory_effect_fixture},
    };

    /// **The cached points-to runs within the host's budget.** A context
    /// allowing no points-to step leaves a relation saturated and exhausted,
    /// where the default budget solves the same function.
    #[test]
    fn the_points_to_relation_runs_within_the_contexts_budget() {
        let ir = memory_effect_fixture();
        let starved = WorkBudget::DEFAULT.with_limit(Budget::PointsToStepsPerConstraint, 0);
        let context = AnalysisContext::new(MACHINE).with_budget(starved);
        let exhaustion = FunctionAnalyses::new(&ir, &context)
            .points_to()
            .exhaustion()
            .map(|exhaustion| exhaustion.budget);
        assert_eq!(exhaustion, Some(Budget::PointsToStepsPerConstraint));

        let unbounded = AnalysisContext::new(MACHINE);
        assert!(
            FunctionAnalyses::new(&ir, &unbounded)
                .points_to()
                .exhaustion()
                .is_none()
        );
    }

    /// Pins that a slot solves on first access and hands back the same
    /// relation (same allocation) on every later call, never re-solving.
    #[test]
    fn an_analysis_is_computed_once_and_reused() {
        let function = memory_effect_fixture();
        let analyses =
            FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));

        assert!(!analyses.is_computed(AnalysisKind::PointsTo));
        let first = analyses.points_to();
        assert!(analyses.is_computed(AnalysisKind::PointsTo));
        let second = analyses.points_to();

        // Same allocation, not merely an equal value: the second call did not
        // re-solve.
        assert!(ptr::eq(first, second));
    }

    /// **A function's call oracle is derived once, from the relation the slot
    /// keeps.** Asking it solves the points-to relation if nothing has, every
    /// later request is the same oracle, and it answers as one built afresh
    /// from that relation does.
    #[test]
    fn the_call_oracle_is_derived_once_from_the_kept_relation() {
        let function = memory_effect_fixture();
        let analyses =
            FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));

        assert!(!analyses.is_computed(AnalysisKind::CallEscape));
        let first = analyses.call_escape();
        assert!(analyses.is_computed(AnalysisKind::CallEscape));
        assert!(analyses.is_computed(AnalysisKind::PointsTo));
        assert!(ptr::eq(first, analyses.call_escape()));

        let fresh = CallEscape::of(Arc::new(analyses.points_to().clone()), &function);
        for value in 0..function.variable_count() {
            let cell = AliasKey {
                base: AddressBase::Value(SsaVarId::from_index(value)),
                index: None,
                stride_bytes: 0,
                offset_bits: 0,
            };
            assert_eq!(first.clobbers(&cell), fresh.clobbers(&cell), "{cell:?}");
        }
    }

    /// **The instruction locations are indexed once, where the function
    /// places them.** The first request indexes every identified
    /// instruction, later ones reuse that index, and it answers as the
    /// function's own walk does.
    #[test]
    fn the_instruction_locations_are_indexed_once() {
        let function = memory_effect_fixture();
        let analyses =
            FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));
        assert!(!analyses.is_computed(AnalysisKind::InstrLocations));
        let first = analyses.instr_locations();
        assert!(analyses.is_computed(AnalysisKind::InstrLocations));
        assert!(ptr::eq(first, analyses.instr_locations()));
        let walked = function.instruction_locations();
        for block in function.blocks() {
            for instruction in block.instructions() {
                if let Some(id) = instruction.id() {
                    assert_eq!(first.get(id), walked.get(id));
                }
            }
        }
    }

    /// **A function's memory is built once, over the relation the slot
    /// keeps.** The first request builds it, later ones are the same memory,
    /// and it is the memory a build of its own solving the relation afresh
    /// makes.
    #[test]
    fn the_memory_is_built_once_over_the_kept_relation() {
        let function = memory_effect_fixture();
        let context = AnalysisContext::new(MACHINE);
        let analyses = FunctionAnalyses::<MockTarget>::new(&function, &context);
        assert!(!analyses.is_computed(AnalysisKind::MemorySsa));
        let first = analyses.memory_ssa();
        assert!(analyses.is_computed(AnalysisKind::MemorySsa));
        assert!(ptr::eq(first, analyses.memory_ssa()));
        assert!(!first.operations().is_empty(), "the fixture touches memory");
        assert_eq!(
            format!("{first:?}"),
            format!("{:?}", MemorySsa::build(&function, &context))
        );
    }

    /// **Analyses the function keeps are built once for every handle under
    /// one key.** Two handles under the same context share the function's
    /// points-to relation, definitions and memory SSA, each the one built
    /// for it; a handle under a key no other context has builds its own, the
    /// same.
    #[test]
    fn handles_under_one_key_share_one_build() {
        let function = memory_effect_fixture();
        let context = AnalysisContext::new(MACHINE);
        assert!(
            context.key().is_some(),
            "a context with nothing to compare apart"
        );
        let first = FunctionAnalyses::new(&function, &context);
        let second = FunctionAnalyses::new(&function, &context);
        assert!(ptr::eq(first.memory_ssa(), second.memory_ssa()));
        assert!(ptr::eq(first.points_to(), second.points_to()));
        assert!(ptr::eq(first.def_use(), second.def_use()));
        assert_eq!(
            format!("{:?}", first.memory_ssa()),
            format!("{:?}", MemorySsa::build(&function, &context))
        );
        let held = Held::default();
        let apart = FunctionAnalyses::under(&function, &context, &ContextKey::unique(), &held);
        assert!(
            !ptr::eq(first.memory_ssa(), apart.memory_ssa()),
            "another key builds its own"
        );
        assert_eq!(
            format!("{:?}", first.memory_ssa()),
            format!("{:?}", apart.memory_ssa())
        );
    }

    /// **A kept analysis describes the function as it stands, however it
    /// changed.** The memory SSA asked of an unchanged function is the one
    /// kept; a write outside the editor, which no pass reports, leaves the
    /// function in another state, and the memory SSA asked of it then is
    /// built again.
    #[test]
    fn a_kept_analysis_follows_a_write_outside_the_editor() {
        let mut function = memory_effect_fixture();
        let context = AnalysisContext::new(MACHINE);
        let key = context.key();
        let ranges = || -> Result<ValueRanges, Unfinished> { Ok(ValueRanges::default()) };
        let holder = Held::new();
        let memory = |function: &SsaFunction<MockTarget>| {
            MemorySsaOf::of(
                function,
                &context,
                key.as_ref(),
                Some(&holder),
                || PointsToOf::of(function, &context, key.as_ref(), Some(&holder)),
                ranges,
            )
        };
        let before = memory(&function);
        assert!(Arc::ptr_eq(&before, &memory(&function)));
        if let Some(block) = function.block_mut(0) {
            block
                .instructions_mut()
                .insert(0, SsaInstruction::synthetic(SsaOp::Nop));
        }
        let after = memory(&function);
        assert!(
            !Arc::ptr_eq(&before, &after),
            "a changed function's analysis is built again"
        );
        assert!(Arc::ptr_eq(&after, &memory(&function)));
    }

    /// **A plain index kept is replaced by one with the defining operations
    /// once a reader asks for them, which every reader then shares.**
    #[test]
    fn a_kept_index_gains_its_operations_once() {
        let function = memory_effect_fixture();
        let holder = Held::new();
        let plain = DefUseOf::of(&function, Some(&holder));
        assert!(!plain.has_ops());
        let with_ops = DefUseOf::with_ops(&function, Some(&holder));
        assert!(with_ops.has_ops());
        assert!(Arc::ptr_eq(&with_ops, &DefUseOf::of(&function, None)));
        assert!(Arc::ptr_eq(&with_ops, &DefUseOf::with_ops(&function, None)));
    }

    /// **A handle leaves nothing of what it shared in the function.** While
    /// it stands, the function shares its points-to relation, definitions,
    /// ranges and memory SSA with every reader; once it is dropped, with no
    /// other holder, the function keeps no entry of them but the relation's,
    /// which the solve the function keeps holds still
    /// ([`SolvedPointsTo`](crate::analysis::pointsto::SolvedPointsTo)).
    #[test]
    fn a_dropped_handle_leaves_no_shared_entry() {
        let function = memory_effect_fixture();
        let context = AnalysisContext::new(MACHINE);
        let store = function.analyses();
        let entries = || {
            [
                store.kept_keys::<PointsToOf>(),
                store.kept_keys::<DefUseOf<MockTarget>>(),
                store.kept_keys::<RangesOf>(),
                store.kept_keys::<MemorySsaOf<MockTarget>>(),
            ]
        };
        let handle = FunctionAnalyses::new(&function, &context);
        let _ = (
            handle.points_to(),
            handle.memory_ssa(),
            handle.def_use(),
            handle.ranges(),
        );
        assert_eq!(entries(), [1; 4], "shared while the handle stands");
        drop(handle);
        assert_eq!(entries(), [1, 0, 0, 0], "nothing left behind");
    }

    /// Pins that the solve schedule is derived on first use and handed back
    /// unchanged after.
    #[test]
    fn the_solve_schedule_is_derived_once() {
        let function = memory_effect_fixture();
        let analyses =
            FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));

        assert!(!analyses.is_computed(AnalysisKind::SparseDenseSchedule));
        let first = analyses.sparse_dense_schedule();
        assert!(analyses.is_computed(AnalysisKind::SparseDenseSchedule));
        assert!(ptr::eq(first, analyses.sparse_dense_schedule()));
    }

    /// Pins that requesting one analysis leaves the other slots uncomputed.
    #[test]
    fn each_analysis_is_independent() {
        let function = memory_effect_fixture();
        let analyses =
            FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));

        let _ = analyses.points_to();

        assert!(analyses.is_computed(AnalysisKind::PointsTo));
        assert!(
            !analyses.is_computed(AnalysisKind::AliasKeys),
            "asking for one analysis must not compute the others"
        );
    }

    /// Pins that [`FunctionAnalyses::ir`] returns the exact function the handle
    /// borrows, so consumers read the IR through the handle rather than a
    /// parallel reference.
    #[test]
    fn the_handle_yields_the_function_it_describes() {
        let function = memory_effect_fixture();
        let analyses =
            FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));

        assert!(ptr::eq(analyses.ir(), &function));
    }

    /// The def-use slot indexes on first access, is reused afterwards, and a
    /// handle built after the IR changes describes the new IR.
    ///
    /// The borrow is the invalidation: a handle cannot outlive a mutation, so
    /// the only index a caller can read after one is a fresh handle's.
    #[test]
    fn the_def_use_index_is_lazy_and_follows_the_ir() {
        let mut function = const_i32_return(42);
        let returned = match function
            .block(0)
            .and_then(|block| block.control_terminator())
        {
            Some(SsaOp::Return {
                value: Some(value), ..
            }) => *value,
            other => panic!("the fixture returns a value: {other:?}"),
        };
        {
            let analyses =
                FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));
            assert!(!analyses.is_computed(AnalysisKind::DefUse));
            let first = analyses.def_use();
            assert!(analyses.is_computed(AnalysisKind::DefUse));
            assert!(
                !analyses.is_computed(AnalysisKind::PointsTo),
                "asking for the index computes nothing else"
            );
            assert!(ptr::eq(first, analyses.def_use()), "indexed once");
            assert_eq!(first.use_count(returned), 1, "the return reads it");
        }

        // Stop returning the value: nothing reads it any more.
        let block = function.block_mut(0).expect("the entry block");
        let last = block.instructions().len().saturating_sub(1);
        block.instructions_mut()[last].set_op(SsaOp::returns(None));

        let analyses =
            FunctionAnalyses::<MockTarget>::new(&function, &AnalysisContext::new(MACHINE));
        assert!(
            !analyses.is_computed(AnalysisKind::DefUse),
            "a new handle starts empty"
        );
        assert!(analyses.def_use().is_unused(returned), "{function}");
    }
}

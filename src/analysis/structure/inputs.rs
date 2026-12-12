//! What a recovery reads beyond the graph, sized to the graph it reads.

use std::{
    cell::{Cell, OnceCell},
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    rc::Rc,
};

use crate::{
    analysis::{
        budget::{Budget, Exhaustion, WorkBudget},
        loops::{LoopForest, detect_loops},
        structure::{
            BlockSet, CaseTest, ProtectedRegion,
            convergence::Continuations,
            cuts::Cuts,
            options::normalised_region,
            regions::{Attempt, Untried},
            split::{Joins, SplitGraph},
            walk::{GraphFacts, KeptFacts, recover},
        },
    },
    graph::{
        GraphBase, NodeId, Predecessors, Successors,
        algorithms::{DominatorTree, compute_dominators},
    },
    interrupt::{Interrupt, Probe},
};

/// The whole recoveries one structuring makes, counted against its budget
/// ([`Budget::StructureRecoveries`]) and asked of its interrupt.
///
/// The first recovery is always made, so there is one to keep; every
/// further one the search would try is asked for first ([`Self::more`]),
/// and once one is refused the search keeps the best it has.
pub struct Recoveries<'a> {
    /// The recoveries the budget allows.
    limit: usize,
    /// The recoveries made so far.
    made: Cell<usize>,
    /// Whether one was refused for the budget.
    refused: Cell<bool>,
    /// What is asked whether the search must stop.
    probe: Probe<'a>,
    /// Whether the interrupt stopped the search.
    interrupted: Cell<bool>,
    /// The loop convergences the recoveries share.
    continuations: Continuations,
    /// The graph facts the recoveries share.
    facts: KeptFacts,
}

impl<'a> Recoveries<'a> {
    /// The recoveries `budget` allows one structuring, stopped by `probe`.
    #[must_use]
    pub fn new(budget: &WorkBudget, probe: Probe<'a>) -> Self {
        Self {
            limit: budget.limit(Budget::StructureRecoveries),
            made: Cell::new(0),
            refused: Cell::new(false),
            probe,
            interrupted: Cell::new(false),
            continuations: Continuations::new(budget.limit(Budget::StructureContinuations)),
            facts: KeptFacts::new(budget.limit(Budget::StructureFactBlocks)),
        }
    }

    /// Counts a recovery made.
    pub fn made(&self) {
        self.made.set(self.made.get().saturating_add(1));
    }

    /// Whether one more recovery may be made: the budget holds one more and
    /// the interrupt has not stopped the search. Once refused, none is.
    pub fn more(&self) -> bool {
        if self.refused.get() || self.interrupted.get() {
            return false;
        }
        if self.probe.interrupted() {
            self.interrupted.set(true);
            return false;
        }
        if self.made.get() >= self.limit {
            self.refused.set(true);
            return false;
        }
        true
    }

    /// The recoveries made so far.
    #[must_use]
    pub fn count(&self) -> usize {
        self.made.get()
    }

    /// The budget's exhaustion, where the search asked for a recovery it
    /// refused.
    #[must_use]
    pub fn exhaustion(&self) -> Option<Exhaustion> {
        self.refused.get().then(|| Exhaustion {
            budget: Budget::StructureRecoveries,
            limit: self.limit,
            demand: self.made.get().saturating_add(1),
        })
    }

    /// Whether the interrupt stopped the search.
    #[must_use]
    pub fn interrupted(&self) -> bool {
        self.interrupted.get()
    }
}

/// What a recovery reads beyond the graph, sized to the graph it reads it
/// for.
#[derive(Clone)]
pub struct Inputs {
    /// See [`StructureOptions::condition_only`](crate::analysis::structure::StructureOptions::condition_only).
    pub condition_only: BlockSet,

    /// See [`StructureOptions::condition_reachability`](crate::analysis::structure::StructureOptions::condition_reachability).
    pub condition_reachability: BlockSet,

    /// See [`StructureOptions::condition_expressible`](crate::analysis::structure::StructureOptions::condition_expressible).
    pub condition_expressible: BlockSet,

    /// See [`StructureOptions::condition_operand`](crate::analysis::structure::StructureOptions::condition_operand).
    pub condition_operand: BlockSet,

    /// See [`StructureOptions::no_return`](crate::analysis::structure::StructureOptions::no_return).
    pub no_return: BlockSet,

    /// See [`StructureOptions::edge_blocks`](crate::analysis::structure::StructureOptions::edge_blocks).
    pub edge_blocks: BlockSet,

    /// See [`StructureOptions::regions`](crate::analysis::structure::StructureOptions::regions).
    pub regions: Vec<ProtectedRegion>,

    /// See [`StructureOptions::case_tests`](crate::analysis::structure::StructureOptions::case_tests).
    pub case_tests: BTreeMap<NodeId, CaseTest>,

    /// See [`StructureOptions::repeated_tests`](crate::analysis::structure::StructureOptions::repeated_tests).
    pub repeated_tests: BTreeMap<NodeId, NodeId>,

    /// See [`StructureOptions::threaded_tests`](crate::analysis::structure::StructureOptions::threaded_tests).
    pub threaded_tests: BTreeMap<(NodeId, usize), NodeId>,

    /// See [`StructureOptions::statements`](crate::analysis::structure::StructureOptions::statements).
    pub statements: Statements,

    /// See [`StructureOptions::max_depth`](crate::analysis::structure::StructureOptions::max_depth), at least 1.
    pub max_depth: usize,

    /// Blocks to take as the join of the branch that dominates one, where
    /// the walk can ([`Structurer::preferred`](crate::analysis::structure::walk::Structurer::preferred)).
    ///
    /// A tail several arms run on to is the join of the conditional they
    /// belong to, but the block the arms meet at is the branch's immediate
    /// post-dominator, and an arm that leaves the loop instead of running on
    /// to the tail makes that the latch rather than the tail. The tail is
    /// then placed inside the first arm that reaches it and every other arm
    /// jumps to it. A recovery is therefore tried again with the tails the
    /// first one jumped to offered as joins, and kept when it reads with
    /// fewer gotos.
    pub preferred_joins: BlockSet,

    /// Whether a block that runs statements besides its test may join a
    /// short-circuit condition ([`MergedCondition::step`](crate::analysis::structure::conditions::MergedCondition::step)), its statements then
    /// written as the comma operands of the test. Off, only a block that
    /// computes nothing but its condition joins one, or one whose one
    /// statement is the assignment its test reads (`(c = *p) != 0`); a
    /// recovery is tried with it on, and kept where it costs less
    /// ([`Attempt::cost`](crate::analysis::structure::regions::Attempt::cost)).
    pub fold_statements: bool,

    /// Whether a branch whose arms meet only where the function ends rejoins
    /// at the end of the region it is in, when an arm runs on to it
    /// ([`Structurer::rejoin`](crate::analysis::structure::walk::Structurer::rejoin)): the arms that return keep their returns, and
    /// the arm that does not falls out of the branch to where the region
    /// ends, rather than jumping there from inside it. Each order of the
    /// polar blocks is recovered with it on as well, finished, and kept where
    /// it costs less ([`structure`](crate::analysis::structure::structure)): where the arm that runs on reaches the
    /// region's end through a loop it enters elsewhere too, the loop placed
    /// in that arm is the better recovery (`pmatch`'s run of `?`s).
    pub fall_out: bool,

    /// Whether a switch resumes at an offered tail most of its arms meet at
    /// that runs on to its join
    /// ([`Structurer::switch_join`](crate::analysis::structure::walk::Structurer::switch_join)).
    /// A trial of its own, kept where the finished recovery costs less for
    /// it ([`structure`](crate::analysis::structure::structure)): where the
    /// arms that skip the tail can fall through into the arm holding it
    /// instead, resuming at the tail makes each of them jump (dash's
    /// `openredirect`, whose `open` the compiler shares across its cases).
    pub switch_tails: bool,

    /// Whether the routes held here ([`Self::routed`]) are taken before the
    /// other trials read the recovery. [`structure`](crate::analysis::structure::structure)
    /// takes the routes the caller proved one unit at a time
    /// ([`Self::route_units`]), each kept only where the finished recovery
    /// costs less for it: a route that pays where it is taken can cost more
    /// once the splits after it have run, and one beside it can cost where
    /// it pays.
    pub route: bool,
}

/// Routes the caller proved that share a block, taken or left together
/// ([`Inputs::route_units`]).
#[derive(Debug, Default)]
pub struct RouteUnit {
    /// The blocks the routes name.
    pub blocks: BTreeSet<NodeId>,

    /// The unit's threaded edges, as [`Inputs::threaded_tests`] holds them.
    pub threaded: BTreeMap<(NodeId, usize), NodeId>,

    /// The unit's repeats, as [`Inputs::repeated_tests`] holds them.
    pub repeated: BTreeMap<NodeId, NodeId>,
}

impl Inputs {
    /// Recovers the graph with these inputs, then tries the refinements that
    /// need a first recovery to read: jumps threaded past a test routed back
    /// through it, the tails the recovery jumped to or repeated offered as
    /// joins, and loops entered at more than one block split. Returns the
    /// best recovery, which says whether any of them kept a block out of a
    /// condition for [`Self::fold_statements`] alone, with the graph it was
    /// made of and the inputs that made it.
    /// These inputs for the graph read with the blocks of `flipped` the other
    /// way round: a case test's successor index exchanged, and a threaded
    /// edge's.
    pub fn reoriented(&self, flipped: &BlockSet) -> Self {
        let mut inputs = self.clone();
        for (node, test) in &mut inputs.case_tests {
            if flipped.contains(*node) && test.holds < 2 {
                test.holds = usize::from(test.holds == 0);
            }
        }
        inputs.threaded_tests = self
            .threaded_tests
            .iter()
            .map(|(&(from, index), &test)| {
                let index = if flipped.contains(from) && index < 2 {
                    usize::from(index == 0)
                } else {
                    index
                };
                ((from, index), test)
            })
            .collect();
        inputs
    }

    /// The recovery kept of `graph`: nesting each block's statements, or,
    /// where that declined a fold and costs anything, folding every block
    /// whose statements a condition can say, whichever costs a reader less
    /// ([`Attempt::cost`]).
    ///
    /// Statements written inside a condition are the cost of a goto, or of
    /// code placed twice, that they save, and only that. Each recovery runs to
    /// the end before the two are compared, since what every later trial
    /// saves depends on it. Where no trial kept a block out for the setting
    /// alone, the folding recovery would make the same choices, and is not
    /// made ([`Untried::fold`]). The recovery returned says what every
    /// recovery made here left untried.
    pub fn best<G>(
        self,
        (graph, facts): (&G, &GraphFacts),
        entry: NodeId,
        offer_joins: bool,
        recoveries: &Recoveries<'_>,
    ) -> (Attempt, SplitGraph, Self)
    where
        G: GraphBase + Successors + Predecessors,
    {
        let folds = self.would_fold_statements();
        let statements = self.statements.clone();
        let mut best = self
            .clone()
            .recovered((graph, facts), entry, offer_joins, recoveries);
        if folds && best.0.untried.fold && best.0.cost(&statements) > (0, 0, 0) && recoveries.more()
        {
            let folding = Self {
                fold_statements: true,
                ..self
            };
            let mut attempt = folding.recovered((graph, facts), entry, offer_joins, recoveries);
            attempt.0.untried |= best.0.untried;
            if attempt.0.cost(&statements) < best.0.cost(&statements) {
                best = attempt;
            } else {
                best.0.untried = attempt.0.untried;
            }
        }
        best
    }

    pub fn recovered<G>(
        self,
        (graph, facts): (&G, &GraphFacts),
        entry: NodeId,
        offer_joins: bool,
        recoveries: &Recoveries<'_>,
    ) -> (Attempt, SplitGraph, Self)
    where
        G: GraphBase + Successors + Predecessors,
    {
        let node_count = graph.node_count();
        let guarded = self.guarded(node_count);
        let mut inputs = self;
        recoveries.made();
        let mut best = recover(graph, entry, &inputs, facts, &recoveries.continuations);
        let mut untried = best.untried;
        // The graph the recovery stands on, its facts with it: the same nodes
        // and edges as `graph` until a route or a split replaces it.
        let mut current = SplitGraph::of(graph);
        let mut current_facts: Option<Rc<GraphFacts>> = None;
        // A jump threaded past a test its condition decides is routed back
        // through the test on the same terms: it is the same program either
        // way, and kept only when it costs a reader less ([`Attempt::cost`]).
        if let Some(rethreaded) = inputs.rethreaded(&current, entry, &guarded)
            && recoveries.more()
        {
            recoveries.made();
            let rethreaded_facts = recoveries.facts.of(&rethreaded, entry);
            let attempt = recover(
                &rethreaded,
                entry,
                &inputs,
                &rethreaded_facts,
                &recoveries.continuations,
            );
            untried |= attempt.untried;
            if attempt.cost(&inputs.statements) < best.cost(&inputs.statements) {
                best = attempt;
                current = rethreaded;
                current_facts = Some(rethreaded_facts);
            }
        }
        // Where they are tried ([`Self::route`]), the routes the caller
        // proved are taken; whether that pays is decided on the recovery
        // finished with them.
        if inputs.route
            && let Some(routed) = inputs.routed(&current, entry, &guarded)
            && recoveries.more()
        {
            recoveries.made();
            let routed_facts = recoveries.facts.of(&routed, entry);
            best = recover(
                &routed,
                entry,
                &inputs,
                &routed_facts,
                &recoveries.continuations,
            );
            untried |= best.untried;
            current = routed;
            current_facts = Some(routed_facts);
        }
        // Where joins are offered (`offer_joins`), each tail the recovery
        // jumped to, or placed again where its arms run on to their region's
        // end, is offered as the join of the conditional that dominates it:
        // taken there, its arms fall into it and an arm that leaves instead
        // prints the transfer it already is. Whether that pays is decided on
        // the recovery finished with it
        // ([`structure`](crate::analysis::structure::structure)). Tried on
        // the graph as it stands, before any split, so the blocks the labels
        // name are the blocks the recovery placed.
        let tails: BTreeSet<NodeId> = best
            .structured
            .labels
            .union(&best.rejoining_tails)
            .copied()
            .collect();
        if offer_joins && !tails.is_empty() && recoveries.more() {
            let joining = inputs.joining(&tails, node_count);
            recoveries.made();
            best = recover(
                &current,
                entry,
                &joining,
                current_facts.as_deref().unwrap_or(facts),
                &recoveries.continuations,
            );
            untried |= best.untried;
            inputs = joining;
        }
        // Each loop entered at more than one block is split on trial, and the
        // split kept only when it pays ([`Self::split_loops`]).
        let (mut best, current, split_untried) =
            inputs.split_loops(best, current, entry, &guarded, recoveries);
        untried |= split_untried;
        best.untried = untried;
        (best, current, inputs)
    }

    /// Splits each loop of `current` entered at more than one block on trial,
    /// keeping a split only when the whole recovery needs fewer gotos for it -
    /// counted as C writes them
    /// ([`Region::gotos`](crate::analysis::structure::regions::Region::gotos)): the copies carry every
    /// goto their own structure needs, so splitting a large region can cost
    /// more than the entry it removes - and the statements its copies print
    /// are worth the gotos it saves ([`Self::split_pays`]). `best` is the
    /// recovery of `current`; returns the recovery kept, its graph, and what
    /// the trials left untried.
    ///
    /// Loops in different segments of the function ([`Cuts`]) are split
    /// together and recovered once, each split judged by the gotos the
    /// recovery writes in its own segment: those kept in the order they were
    /// found, up to the first that does not pay, which is declined, and the
    /// rest tried again with it. A function of many loops entered sideways is
    /// recovered a few times rather than once per loop.
    pub fn split_loops(
        &self,
        mut best: Attempt,
        mut current: SplitGraph,
        entry: NodeId,
        guarded: &BlockSet,
        recoveries: &Recoveries<'_>,
    ) -> (Attempt, SplitGraph, Untried) {
        let mut untried = Untried::default();
        let mut declined = BTreeSet::new();
        while recoveries.more() {
            let cuts: OnceCell<Cuts> = OnceCell::new();
            let segment_of =
                |node: NodeId| cuts.get_or_init(|| Cuts::of(&current, entry)).segment(node);
            let splits = current.splits(entry, guarded, &declined, &segment_of, None);
            declined.extend(splits.refused);
            let Some(graph) = splits.graph else {
                break;
            };
            recoveries.made();
            let mut attempt = recover(
                &graph,
                entry,
                &self.lifted(&graph),
                &recoveries.facts.of(&graph, entry),
                &recoveries.continuations,
            );
            untried |= attempt.untried;
            let kept = match (splits.applied.as_slice(), cuts.get()) {
                ([_], _) | (_, None) => {
                    usize::from(self.split_pays(&best, &attempt, &current, &graph))
                }
                (applied, Some(cuts)) => {
                    // The gotos each recovery writes in each segment.
                    let by_segment = |attempt: &Attempt, original: &dyn Fn(NodeId) -> NodeId| {
                        let mut counts: BTreeMap<Option<usize>, usize> = BTreeMap::new();
                        for jump in attempt.structured.root.jumps() {
                            let segment =
                                jump.and_then(|target| cuts.jump_segment(original(target)));
                            let count = counts.entry(segment).or_default();
                            *count = count.saturating_add(1);
                        }
                        counts
                    };
                    let before = by_segment(&best, &|node| node);
                    let after = by_segment(&attempt, &|node| graph.original(node));
                    let copied = |copies: &Range<usize>| {
                        copies
                            .clone()
                            .map(|node| self.statements.of(graph.original(NodeId::new(node))))
                            .fold(0usize, usize::saturating_add)
                    };
                    if before.get(&None) == after.get(&None) {
                        applied
                            .iter()
                            .position(|split| {
                                let had = before.get(&split.segment).copied().unwrap_or(0);
                                let has = after.get(&split.segment).copied().unwrap_or(0);
                                !had.checked_sub(has).filter(|saved| *saved > 0).is_some_and(
                                    |saved| {
                                        copied(&split.copies)
                                            <= saved.saturating_mul(STATEMENTS_PER_GOTO)
                                    },
                                )
                            })
                            .unwrap_or(applied.len())
                    } else {
                        // Gotos the tree names no block for moved: no segment
                        // owns them, and the batch is judged as one split.
                        if self.split_pays(&best, &attempt, &current, &graph) {
                            applied.len()
                        } else {
                            0
                        }
                    }
                }
            };
            if kept == splits.applied.len() {
                attempt.renumber(&|node| graph.original(node));
                attempt.structured.metrics.split_blocks = graph.copies();
                best = attempt;
                current = graph;
                continue;
            }
            if let Some(split) = splits.applied.get(kept) {
                declined.insert(split.key.clone());
            }
            if kept == 0 {
                continue;
            }
            // The splits before the first declined are kept: their graph is
            // recovered on its own.
            let Some(prefix) = current
                .splits(entry, guarded, &declined, &segment_of, Some(kept))
                .graph
            else {
                break;
            };
            if !recoveries.more() {
                break;
            }
            recoveries.made();
            let mut recovered = recover(
                &prefix,
                entry,
                &self.lifted(&prefix),
                &recoveries.facts.of(&prefix, entry),
                &recoveries.continuations,
            );
            untried |= recovered.untried;
            recovered.renumber(&|node| prefix.original(node));
            recovered.structured.metrics.split_blocks = prefix.copies();
            best = recovered;
            current = prefix;
        }
        (best, current, untried)
    }

    /// Splits each block `best` still reaches by a goto, where several paths
    /// join, on trial: every path but one into it takes a copy of what it
    /// dominates ([`Joins::split`]), and the split is kept only
    /// when the whole recovery of `current` with these inputs needs fewer
    /// gotos for it, worth the statements its copies print
    /// ([`Inputs::split_pays`]).
    ///
    /// A second walk also offers, where that split does not pay, copies that
    /// take along the code past it that ends the function, so they rejoin
    /// nothing; the cheaper of the two walks' recoveries is kept. Each walk
    /// keeps a split the moment it pays, and a copy carrying more takes a
    /// share of the graph's bound and a shape that later splits of the plain
    /// walk would have bettered, so the second walk alone can end with more
    /// gotos than the first. Returns the best recovery.
    ///
    /// The second walk tries what the first did until it keeps a split the
    /// first did not, and takes those trials' outcomes from it
    /// ([`JoinTrials`]). The recovery returned says what every recovery made
    /// here, `best`'s included, left untried ([`Untried`]).
    pub fn split_joins(
        &self,
        best: Attempt,
        current: SplitGraph,
        entry: NodeId,
        recoveries: &Recoveries<'_>,
    ) -> Attempt {
        let mut trials = JoinTrials::default();
        let plain = self.split_walk(
            best.clone(),
            current.clone(),
            entry,
            false,
            (&mut trials, recoveries),
        );
        let ending = self.split_walk(best, current, entry, true, (&mut trials, recoveries));
        let mut kept = if ending.cost(&self.statements) < plain.cost(&self.statements) {
            ending
        } else {
            plain
        };
        kept.untried |= trials.untried;
        kept
    }

    /// One walk of [`Self::split_joins`]: each label `best` names is tried
    /// as the dominated region it begins, and, where `ending` and that does
    /// not pay, with the code past it that ends the function; the first
    /// split that needs fewer gotos, for copies worth them
    /// ([`Inputs::split_pays`]), is kept.
    ///
    /// A sweep tries each label once. A split kept makes another graph,
    /// whose recovery can need a split the graph before declined: an exit
    /// every early return jumps to does not pay while the arms around those
    /// returns still need gotos of their own, and does once their splits are
    /// kept. So a sweep that kept a split is followed by another over every
    /// label, until one keeps none. Each split kept needs fewer gotos than
    /// the graph before it, so the walk ends.
    fn split_walk(
        &self,
        mut best: Attempt,
        mut current: SplitGraph,
        entry: NodeId,
        ending: bool,
        (trials, recoveries): (&mut JoinTrials, &Recoveries<'_>),
    ) -> Attempt {
        let guarded = self.guarded(current.node_count());
        let mut kept = Vec::new();
        let mut untried = best.untried;
        loop {
            let mut tried = BTreeSet::new();
            let mut swept = false;
            loop {
                // The facts of `current` every split there reads, built at
                // the first trial `trials` cannot answer.
                let mut joins: Option<Joins<'_>> = None;
                let mut paid = None;
                'labels: while let Some(target) = best
                    .structured
                    .labels
                    .iter()
                    .copied()
                    .find(|label| !tried.contains(label))
                {
                    tried.insert(target);
                    for carried in [false, ending] {
                        let trial = trials.outcome((kept.clone(), target, carried), || {
                            let joins = joins.get_or_insert_with(|| current.joins(entry));
                            let Some(candidate) = joins.split(target, &guarded, carried) else {
                                return Trial::Unsplit;
                            };
                            // Past the budget no split is tried: one a
                            // recovery has not shown to pay is not kept.
                            if !recoveries.more() {
                                return Trial::Unsplit;
                            }
                            recoveries.made();
                            let mut attempt = recover(
                                &candidate,
                                entry,
                                &self.lifted(&candidate),
                                &recoveries.facts.of(&candidate, entry),
                                &recoveries.continuations,
                            );
                            untried |= attempt.untried;
                            if !self.split_pays(&best, &attempt, &current, &candidate) {
                                return Trial::Declined;
                            }
                            attempt.renumber(&|node| candidate.original(node));
                            attempt.structured.metrics.split_blocks = candidate.copies();
                            Trial::Kept(Box::new((candidate, attempt)))
                        });
                        match trial {
                            Trial::Unsplit => continue,
                            Trial::Declined if !carried && !ending => break,
                            Trial::Declined => {}
                            Trial::Kept(split) => {
                                paid = Some((target, carried, split));
                                break 'labels;
                            }
                        }
                    }
                }
                let Some((target, carried, split)) = paid else {
                    break;
                };
                let (candidate, attempt) = *split;
                kept.push((target, carried));
                best = attempt;
                current = candidate;
                swept = true;
            }
            if !swept {
                trials.untried |= untried;
                return best;
            }
        }
    }

    /// Whether folding statements into conditions
    /// ([`Self::fold_statements`]) would admit a block it does not admit
    /// already: one whose statements can be said in a condition, that does
    /// more than test and is not its test's one operand.
    fn would_fold_statements(&self) -> bool {
        !self.fold_statements
            && self.condition_expressible.iter().any(|node| {
                !self.condition_only.contains(node) && !self.condition_operand.contains(node)
            })
    }

    /// Returns every block a protected region or one of its handlers holds.
    pub fn guarded(&self, node_count: usize) -> BlockSet {
        let mut guarded = BlockSet::new(node_count);
        for region in &self.regions {
            let handlers = region.handlers.iter().flat_map(|handler| {
                let filter = handler.kind.filter().map(|filter| filter.blocks.iter());
                handler.blocks.iter().chain(filter.into_iter().flatten())
            });
            for node in region.blocks.iter().chain(handlers) {
                guarded.insert(node);
            }
        }
        guarded
    }

    /// Returns `graph` with every jump a compiler threaded past a test its
    /// own condition decides routed back through that test, or `None` when
    /// it threads none.
    ///
    /// `if (!(a && b) && c) { x } else if (b) { y }`: a compiler that knows
    /// `b` holds wherever `a && b` does sends that edge straight to `y`,
    /// past the test of `b`, so `y` has two entries and the first reaches it
    /// only by goto. An edge from a test of a value to `target` threads past
    /// `skipped`, a predecessor of `target`, when `skipped` does nothing but
    /// test the same value as it is entered with ([`CaseTest::entered`]) and
    /// every value the edge carries is one `skipped` sends to `target`
    /// ([`CaseTest::decides`]): run on the edge's path, `skipped` computes
    /// nothing and goes where the edge went. The edge keeps the graph's
    /// loops ([`Shape::admits`]), and a test that is the block's other
    /// successor stays skipped, which would leave the block two edges to one
    /// place, as does a block of a protected region or handler (`guarded`),
    /// whose edges are the region's.
    pub fn rethreaded(
        &self,
        graph: &SplitGraph,
        entry: NodeId,
        guarded: &BlockSet,
    ) -> Option<SplitGraph> {
        let mut rethreaded = graph.clone();
        let mut shape = Shape::of(&rethreaded, entry);
        let mut changed = false;
        for (&from, jump) in &self.case_tests {
            if guarded.contains(from) {
                continue;
            }
            for index in 0..2 {
                let targets: Vec<NodeId> = rethreaded.successors(from).collect();
                let (Some(&target), [first, second]) = (targets.get(index), targets.as_slice())
                else {
                    break;
                };
                if first == second {
                    break;
                }
                let through = rethreaded
                    .predecessors(target)
                    .filter(|skipped| {
                        *skipped != from
                            && !targets.contains(skipped)
                            && self.condition_only.contains(*skipped)
                            && !guarded.contains(*skipped)
                    })
                    .filter(|skipped| {
                        let Some(test) = self.case_tests.get(skipped) else {
                            return false;
                        };
                        let sent: Vec<NodeId> = rethreaded.successors(*skipped).collect();
                        test.entered
                            && test.value == jump.value
                            // A test that spells the jump's own comparison is
                            // read as a repeat of it, not as the next arm of a
                            // chain: routing the edge through `x == 0` where
                            // the jump is `x == 0` prints the same question
                            // twice, once answered. Another constant or
                            // another relation reads as the chain it is.
                            && (test.relation != jump.relation
                                || test.constant != jump.constant)
                            && matches!(sent.as_slice(), [one, other] if one != other)
                            && sent
                                .iter()
                                .position(|node| *node == target)
                                .is_some_and(|toward| jump.decides(index, test, toward))
                    })
                    .filter(|skipped| {
                        shape.admits(&rethreaded, &self.condition_reachability, from, *skipped)
                    })
                    .min();
                if let Some(skipped) = through {
                    rethreaded.reroute(from, index, skipped);
                    shape = Shape::of(&rethreaded, entry);
                    changed = true;
                }
            }
        }
        changed.then_some(rethreaded)
    }

    /// Returns `graph` with the routes the caller proved taken, or `None`
    /// when it states none that applies.
    ///
    /// An edge the caller states a compiler threaded past a test the path
    /// decides ([`StructureOptions::threaded_tests`](crate::analysis::structure::StructureOptions::threaded_tests))
    /// goes through that test, where the test goes on to the edge's target,
    /// is not the block's other successor, and the edge keeps the graph's
    /// loops ([`Shape::admits`]). Then a block that ends with the whole of
    /// another block's test
    /// ([`StructureOptions::repeated_tests`](crate::analysis::structure::StructureOptions::repeated_tests))
    /// goes to that block instead, where the two go to the same blocks and
    /// the edge keeps the graph's loops: a threaded edge routed first can
    /// leave its block a repeat of the test it was threaded past. What the
    /// test's rows define the caller has proved harmless on the new path. No
    /// block of a protected region or handler (`guarded`) is routed.
    pub fn routed(
        &self,
        graph: &SplitGraph,
        entry: NodeId,
        guarded: &BlockSet,
    ) -> Option<SplitGraph> {
        let mut routed = graph.clone();
        let mut shape = Shape::of(&routed, entry);
        let mut changed = false;
        for (&(from, index), &test) in &self.threaded_tests {
            if from == test || guarded.contains(from) || guarded.contains(test) {
                continue;
            }
            let sends: Vec<NodeId> = routed.successors(from).collect();
            let Some(&target) = sends.get(index) else {
                continue;
            };
            if sends.contains(&test)
                || !routed.successors(test).any(|next| next == target)
                || !shape.admits(&routed, &self.condition_reachability, from, test)
            {
                continue;
            }
            routed.reroute(from, index, test);
            shape = Shape::of(&routed, entry);
            changed = true;
        }
        for (&from, &test) in &self.repeated_tests {
            if from == test || guarded.contains(from) || guarded.contains(test) {
                continue;
            }
            let mut sends: Vec<NodeId> = routed.successors(from).collect();
            let mut tests: Vec<NodeId> = routed.successors(test).collect();
            sends.sort_unstable();
            tests.sort_unstable();
            if sends.len() != 2
                || sends != tests
                || sends.first() == sends.last()
                || !shape.admits(&routed, &self.condition_reachability, from, test)
            {
                continue;
            }
            routed.repeat(from, test);
            shape = Shape::of(&routed, entry);
            changed = true;
        }
        changed.then_some(routed)
    }

    /// The routes the caller proved, in units that share a block: a threaded
    /// edge with the repeat it can leave its block, and a repeat with the
    /// repeat the other way, in the order of the first block each unit names.
    pub fn route_units(&self) -> Vec<RouteUnit> {
        let mut units: Vec<RouteUnit> = Vec::new();
        let routes = self
            .threaded_tests
            .iter()
            .map(|(&(from, index), &test)| (from, test, Some(index)))
            .chain(
                self.repeated_tests
                    .iter()
                    .map(|(&from, &test)| (from, test, None)),
            );
        for (from, test, index) in routes {
            let (sharing, mut apart): (Vec<_>, Vec<_>) = units
                .into_iter()
                .partition(|unit| unit.blocks.contains(&from) || unit.blocks.contains(&test));
            let mut unit = RouteUnit {
                blocks: BTreeSet::from([from, test]),
                ..RouteUnit::default()
            };
            for shared in sharing {
                unit.blocks.extend(shared.blocks);
                unit.threaded.extend(shared.threaded);
                unit.repeated.extend(shared.repeated);
            }
            match index {
                Some(index) => unit.threaded.insert((from, index), test),
                None => unit.repeated.insert(from, test),
            };
            apart.push(unit);
            units = apart;
        }
        units.sort_by_key(|unit| unit.blocks.first().copied());
        units
    }

    /// Returns the inputs with `joins` offered as conditional joins.
    fn joining(&self, joins: &BTreeSet<NodeId>, node_count: usize) -> Self {
        Self {
            preferred_joins: BlockSet::from_nodes(node_count, joins.iter().copied()),
            ..self.clone()
        }
    }

    /// The statements the copies `split` holds print, each as its original
    /// does.
    fn copied(&self, split: &SplitGraph) -> usize {
        split
            .node_ids()
            .filter(|node| split.original(*node) != *node)
            .map(|node| self.statements.of(split.original(node)))
            .fold(0usize, usize::saturating_add)
    }

    /// Whether the split `candidate`, recovered as `attempt`, is worth more
    /// than the recovery `best` of `current`: it writes fewer gotos, and the
    /// statements its copies add are no more than [`STATEMENTS_PER_GOTO`] for
    /// each goto it saves.
    pub fn split_pays(
        &self,
        best: &Attempt,
        attempt: &Attempt,
        current: &SplitGraph,
        candidate: &SplitGraph,
    ) -> bool {
        let Some(saved) = best
            .gotos()
            .checked_sub(attempt.gotos())
            .filter(|saved| *saved > 0)
        else {
            return false;
        };
        let added = self.copied(candidate).saturating_sub(self.copied(current));
        added <= saved.saturating_mul(STATEMENTS_PER_GOTO)
    }

    /// Returns the inputs for `split`, each copy taking its original's part.
    ///
    /// A copy is the same code as its original, so it tests, computes and
    /// ends the function exactly as the original does. No copy lies in a
    /// protected region ([`SplitGraph::of`]), so the regions keep their
    /// blocks.
    pub fn lifted(&self, split: &SplitGraph) -> Self {
        let count = split.node_count();
        let lift = |set: &BlockSet| {
            BlockSet::from_nodes(
                count,
                split
                    .node_ids()
                    .filter(|node| set.contains(split.original(*node))),
            )
        };
        let mut unused = 0usize;
        Self {
            condition_only: lift(&self.condition_only),
            condition_reachability: lift(&self.condition_reachability),
            condition_expressible: lift(&self.condition_expressible),
            condition_operand: lift(&self.condition_operand),
            no_return: lift(&self.no_return),
            edge_blocks: lift(&self.edge_blocks),
            regions: self
                .regions
                .iter()
                .map(|region| normalised_region(count, region, &mut unused))
                .collect(),
            case_tests: split
                .node_ids()
                .filter_map(|node| {
                    self.case_tests
                        .get(&split.original(node))
                        .map(|test| (node, *test))
                })
                .collect(),
            // A copy of a block repeats the test its original repeats, and
            // goes to that test's original block.
            repeated_tests: split
                .node_ids()
                .filter_map(|node| {
                    self.repeated_tests
                        .get(&split.original(node))
                        .map(|test| (node, *test))
                })
                .collect(),
            // A copy's edges are its original's, threaded past the same test.
            threaded_tests: self
                .threaded_tests
                .iter()
                .flat_map(|(&(from, index), &test)| {
                    split
                        .node_ids()
                        .filter(move |node| split.original(*node) == from)
                        .map(move |node| ((node, index), test))
                })
                .collect(),
            // A copy prints what its original prints.
            statements: Statements(
                split
                    .node_ids()
                    .map(|node| self.statements.of(split.original(node)))
                    .collect(),
            ),
            max_depth: self.max_depth,
            preferred_joins: lift(&self.preferred_joins),
            fold_statements: self.fold_statements,
            fall_out: self.fall_out,
            switch_tails: self.switch_tails,
            route: self.route,
        }
    }
}

/// The statements each block prints
/// ([`StructureOptions::statements`](crate::analysis::structure::StructureOptions::statements)),
/// by node.
#[derive(Clone, Default)]
pub struct Statements(pub Vec<usize>);

impl Statements {
    /// The statements `node` prints: one for a block past the end of the
    /// list.
    pub fn of(&self, node: NodeId) -> usize {
        self.0.get(node.index()).copied().unwrap_or(1)
    }
}

/// How many statements a recovery may place again to save one goto: a split
/// whose copies print more than this for each goto it removes is not kept.
pub const STATEMENTS_PER_GOTO: usize = 16;

/// The dominators and natural loops of a graph, which an edge a recovery
/// adds must keep.
struct Shape {
    /// The graph's dominators from its entry.
    dominators: DominatorTree,

    /// The graph's natural loops.
    loops: LoopForest,
}

impl Shape {
    /// Returns the shape of `graph` entered at `entry`.
    fn of(graph: &SplitGraph, entry: NodeId) -> Self {
        let dominators = compute_dominators(graph, entry);
        let loops = detect_loops(graph, &dominators);
        Self { dominators, loops }
    }

    /// Whether an edge of `graph` from `from` to `to` keeps its loops, and
    /// leaves what every block reaches as it was wherever an answer the
    /// recovery was given depended on it (`decided`).
    ///
    /// `to` runs, as some path from the entry reaches it, so the edge makes
    /// no unreached block code that runs; every loop that holds `to` holds
    /// `from` too, unless `to` is its header, so the edge enters no loop
    /// anywhere but its header; and `to` reaches `from` by no path that
    /// takes no loop's back edge, so the only cycles through the edge are
    /// laps of loops the graph has. Inside a loop, every block reaches every
    /// other through its back edge. An edge to the header of a loop holding
    /// `from`, which dominates `from`, is a back edge of that loop: every
    /// cycle through it is one of the loop's laps.
    ///
    /// An edge `from` does not already reach grows what every block reaching
    /// `from` reaches, since the walk from such a block crosses it. A host
    /// that decided anything from what a block reaches - whether a place a
    /// block defines reaches a reader, which decides whether the recovery may
    /// fold that block into a condition - decided it for the graph it was
    /// given, and growing the set would leave the recovery reading an answer
    /// taken before the edge. So such an edge is admitted only where no block
    /// of `decided` reaches `from`, `from` itself included: elsewhere every
    /// path over the new edge need not stand for one the graph had, and
    /// nothing read from the old one does.
    ///
    /// Copying a block is not this hazard: a copy carries the original's rows
    /// and successors, and a block reaches the copy only through a
    /// predecessor that reached the original, so no block comes to reach
    /// anything it did not.
    fn admits(&self, graph: &SplitGraph, decided: &BlockSet, from: NodeId, to: NodeId) -> bool {
        if !self.dominators.is_reachable(to)
            || (!graph.reaches(from, to) && decided.iter().next().is_some() && {
                // Single reverse DFS from `from` over predecessors instead of
                // `|decided|` forward DFS traversals.
                let mut seen = vec![false; graph.node_count()];
                let mut stack = vec![from];
                let mut hit = false;
                while let Some(node) = stack.pop() {
                    if decided.contains(node) {
                        hit = true;
                        break;
                    }
                    let idx = node.index();
                    if let Some(visited) = seen.get_mut(idx) {
                        if *visited {
                            continue;
                        }
                        *visited = true;
                    }
                    stack.extend(graph.predecessors(node));
                }
                hit
            })
            || self
                .loops
                .loops()
                .iter()
                .any(|info| info.contains(to) && info.header != to && !info.contains(from))
        {
            return false;
        }
        if self.dominators.dominates(to, from)
            && self
                .loops
                .loops()
                .iter()
                .any(|info| info.header == to && info.contains(from))
        {
            return true;
        }
        let mut seen = vec![false; graph.node_count()];
        let mut pending = vec![to];
        while let Some(node) = pending.pop() {
            for next in graph.successors(node) {
                if self.dominators.dominates(next, node) {
                    continue;
                }
                if next == from {
                    return false;
                }
                if let Some(flag) = seen.get_mut(next.index())
                    && !*flag
                {
                    *flag = true;
                    pending.push(next);
                }
            }
        }
        true
    }
}

/// The outcome of each split [`Inputs::split_joins`] tried, by the splits its
/// walk had kept before it, the label it split and whether it carried the
/// code that ends the function.
///
/// What a walk has kept decides everything a trial reads (the graph it splits
/// and the recovery it must better), so a trial a walk makes again after the
/// same kept splits comes to the same outcome, and is not made again.
#[derive(Default)]
pub struct JoinTrials {
    /// Each trial's outcome, by what it was made after and of.
    outcomes: BTreeMap<TrialKey, Trial>,

    /// What the trials' recoveries, and the recoveries the walks began from,
    /// left untried.
    untried: Untried,
}

impl JoinTrials {
    /// Returns the outcome of the trial `key`, from `trial` the first time it
    /// is asked for.
    fn outcome(&mut self, key: TrialKey, trial: impl FnOnce() -> Trial) -> Trial {
        self.outcomes.entry(key).or_insert_with(trial).clone()
    }
}

/// What a join trial is made after and of: the splits its walk kept before
/// it, as each one's label and whether it carried the code that ends the
/// function, then the label it splits and whether it carries that code.
type TrialKey = (Vec<(NodeId, bool)>, NodeId, bool);

/// What trying one split of a join came to.
#[derive(Clone)]
enum Trial {
    /// The join cannot be split ([`Joins::split`] answered `None`).
    Unsplit,

    /// The split does not pay ([`Inputs::split_pays`]).
    Declined,

    /// The split pays: its graph and the recovery of it.
    Kept(Box<(SplitGraph, Attempt)>),
}

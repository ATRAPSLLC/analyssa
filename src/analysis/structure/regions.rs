//! The region tree a recovery returns: its blocks, predicates, regions and
//! counts.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, iter, mem,
    ops::BitOrAssign,
};

use smallvec::{SmallVec, smallvec};

use crate::{
    analysis::{
        budget::Exhaustion,
        structure::inputs::{STATEMENTS_PER_GOTO, Statements},
    },
    bitset::BitSet,
    graph::{NodeId, Successors},
    ir::exception::HandlerKind,
};

/// A set of blocks over a stated index domain.
///
/// The domain is `0..node_count`, and it is part of the value rather than a
/// precondition on the reader: [`BlockSet::contains`] answers for any
/// [`NodeId`] at all, and a node outside the domain is simply not a member.
/// That is what lets a caller hand a set to [`structure`](crate::analysis::structure::structure) without knowing
/// which of the ten places inside the walk will read it.
///
/// A set whose `node_count` disagrees with the graph's is renormalised once, at
/// the [`structure`](crate::analysis::structure::structure) boundary, and the renormalisation is counted in
/// [`StructureMetrics::resized_inputs`]. A non-zero count means a caller built
/// a set for a different function, which is a defect in the caller - the
/// recovery still answers, conservatively.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSet {
    /// Size of the index domain: members lie in `0..node_count`.
    node_count: usize,

    /// Membership, exactly `node_count` bits wide.
    bits: BitSet,
}

impl BlockSet {
    /// Returns the empty set over `0..node_count`.
    #[must_use]
    pub fn new(node_count: usize) -> Self {
        Self {
            node_count,
            bits: BitSet::new(node_count),
        }
    }

    /// Returns the set of every block in `0..node_count`.
    #[must_use]
    pub fn full(node_count: usize) -> Self {
        Self {
            node_count,
            bits: BitSet::full(node_count),
        }
    }

    /// Returns the set of `nodes` over `0..node_count`.
    ///
    /// A node outside the domain is dropped, which is the same answer
    /// [`BlockSet::insert`] gives it.
    #[must_use]
    pub fn from_nodes(node_count: usize, nodes: impl IntoIterator<Item = NodeId>) -> Self {
        let mut set = Self::new(node_count);
        for node in nodes {
            set.insert(node);
        }
        set
    }

    /// Returns `bits` read as a block set over `0..node_count`.
    ///
    /// Zero-extending when `bits` is narrower and truncating when it is wider,
    /// so the result always has exactly the stated domain.
    #[must_use]
    pub fn from_bits(node_count: usize, bits: BitSet) -> Self {
        if bits.len() == node_count {
            return Self { node_count, bits };
        }
        Self::from_nodes(node_count, bits.iter().map(NodeId::new))
    }

    /// Returns the nodes of `graph` reachable from `start` without entering
    /// a node of `excluded`, over `0..node_count`.
    ///
    /// `start` itself is not reached when excluded. Iterative, so a long chain
    /// does not deepen the call stack.
    ///
    /// # Arguments
    ///
    /// * `graph` - The graph whose successor edges are walked.
    /// * `node_count` - The index domain of the result.
    /// * `start` - Where the walk begins.
    /// * `excluded` - Nodes neither visited nor walked through.
    #[must_use]
    pub fn reachable_avoiding<G: Successors>(
        graph: &G,
        node_count: usize,
        start: NodeId,
        excluded: &Self,
    ) -> Self {
        let mut reached = Self::new(node_count);
        let mut stack = vec![start];
        while let Some(node) = stack.pop() {
            if excluded.contains(node) || !reached.insert(node) {
                continue;
            }
            stack.extend(graph.successors(node));
        }
        reached
    }

    /// Returns the size of the index domain.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    /// Returns whether `node` is a member.
    ///
    /// Total: a node outside the domain is not a member.
    #[must_use]
    pub fn contains(&self, node: NodeId) -> bool {
        self.bits.contains(node.index())
    }

    /// Adds `node` and returns whether it was absent.
    ///
    /// A node outside the domain is not added, and the answer is `false`.
    pub fn insert(&mut self, node: NodeId) -> bool {
        self.bits.insert(node.index())
    }

    /// Returns the members in ascending index order.
    pub fn iter(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.bits.iter().map(NodeId::new)
    }

    /// Returns the number of members.
    #[must_use]
    pub fn count(&self) -> usize {
        self.bits.count()
    }
}

/// How a recovered loop tests its continuation condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructuredLoop {
    /// Tested before the body: the header itself branches out of the loop.
    While,

    /// Tested after the body: a single latch branches out of the loop.
    DoWhile,

    /// Not tested at a header or latch. Left by `break`, or never left.
    Endless,
}

/// A condition, possibly spanning several blocks.
///
/// A machine has no `&&`. Source that reads `if (a && b)` compiles to two
/// branches, and recovering it as two nested conditionals is not merely uglier:
/// the block both false arms lead to then has two predecessors and only one
/// place in the tree, so the second reaches it by `goto`. That shape is the
/// commonest source of gotos in recovered machine code: a short-circuit
/// condition is everywhere, and each one leaves a block with exactly two
/// predecessors.
///
/// Recovering the condition as a tree removes the cause rather than the
/// symptom.
///
/// Each fold alternating between [`Predicate::All`] and [`Predicate::Any`]
/// adds one level, as many as the recovery folds, so every walk over a
/// predicate - a copy, a comparison and its `Debug` text among them - keeps
/// what it has yet to do on a stack of its own.
#[derive(Eq)]
pub enum Predicate {
    /// The branch at `block`, negated when its first successor is the arm
    /// *not* taken when the predicate holds.
    Test {
        /// Block whose terminator performs the test.
        block: NodeId,

        /// Whether the test reads inverted.
        negated: bool,
    },

    /// The branch at `block`, as [`Predicate::Test`], with the statements of
    /// `edge` run ahead of it: `edge` stands for one of the branch's edges
    /// ([`StructureOptions::edge_blocks`](crate::analysis::structure::StructureOptions::edge_blocks)), and its statements, which the
    /// caller can equally say at the end of `block`, are said there so the
    /// branch joins a condition its edge would have kept it out of.
    Hoisted {
        /// Block whose terminator performs the test.
        block: NodeId,

        /// Whether the test reads inverted.
        negated: bool,

        /// The edge block whose statements run ahead of the test.
        edge: NodeId,
    },

    /// Every part holds. Parts are evaluated in order and later ones only when
    /// the earlier ones held, which is what the control flow does.
    All(Vec<Predicate>),

    /// Any part holds, with the same short-circuit order.
    Any(Vec<Predicate>),
}

impl Predicate {
    /// The blocks this condition spans, as the statements a region places
    /// in evaluation order.
    ///
    /// The blocks a condition spans are placed by the [`Region::If`] that
    /// holds it, so anything that drops the conditional places them through
    /// this or loses them from the tree.
    #[must_use]
    pub fn statements(&self) -> Region {
        let mut parts = Vec::new();
        self.for_each_block(&mut |block| parts.push(Region::Block(block)));
        Region::sequence(parts)
    }

    /// Calls `visit` for every block that takes part in the condition, in
    /// evaluation order.
    pub fn for_each_block(&self, visit: &mut impl FnMut(NodeId)) {
        let mut pending = vec![self];
        while let Some(predicate) = pending.pop() {
            match predicate {
                Predicate::Test { block, .. } => visit(*block),
                Predicate::Hoisted { block, edge, .. } => {
                    visit(*block);
                    visit(*edge);
                }
                Predicate::All(parts) | Predicate::Any(parts) => {
                    pending.extend(parts.iter().rev());
                }
            }
        }
    }

    /// Returns the condition that holds exactly when this one does not.
    ///
    /// De Morgan rather than a wrapper, so a negated `a && b` reads as
    /// `!a || !b` and keeps its short-circuit order.
    #[must_use]
    pub fn negate(&self) -> Self {
        /// A step of the negation: a part to negate, or a conjunction or
        /// disjunction of the last `parts` negated, which is its dual.
        enum Step<'p> {
            Negate(&'p Predicate),
            Join { any: bool, parts: usize },
        }
        let mut steps = vec![Step::Negate(self)];
        let mut negated: Vec<Predicate> = Vec::new();
        while let Some(step) = steps.pop() {
            match step {
                Step::Negate(Predicate::Test {
                    block,
                    negated: not,
                }) => {
                    negated.push(Predicate::Test {
                        block: *block,
                        negated: !not,
                    });
                }
                Step::Negate(Predicate::Hoisted {
                    block,
                    negated: not,
                    edge,
                }) => negated.push(Predicate::Hoisted {
                    block: *block,
                    negated: !not,
                    edge: *edge,
                }),
                Step::Negate(Predicate::All(parts)) | Step::Negate(Predicate::Any(parts)) => {
                    steps.push(Step::Join {
                        any: matches!(step, Step::Negate(Predicate::All(_))),
                        parts: parts.len(),
                    });
                    steps.extend(parts.iter().rev().map(Step::Negate));
                }
                Step::Join { any, parts } => {
                    let joined = negated.split_off(negated.len().saturating_sub(parts));
                    negated.push(if any {
                        Predicate::Any(joined)
                    } else {
                        Predicate::All(joined)
                    });
                }
            }
        }
        negated.pop().unwrap_or_else(|| self.clone())
    }

    /// Returns the block the condition starts at.
    ///
    /// Evaluation order is the order the parts appear, so this is the block
    /// control reaches first - the one whose statements run whatever the
    /// condition turns out to be.
    #[must_use]
    pub fn head(&self) -> Option<NodeId> {
        let mut predicate = self;
        loop {
            match predicate {
                Predicate::Test { block, .. } | Predicate::Hoisted { block, .. } => {
                    return Some(*block);
                }
                Predicate::All(parts) | Predicate::Any(parts) => predicate = parts.first()?,
            }
        }
    }

    /// How many blocks say their statements inside the condition: each edge
    /// whose statements run ahead of a test ([`Predicate::Hoisted`]), and
    /// each tested block after the one the condition starts at that
    /// computes more than its test (outside `condition_only`). The first
    /// block's statements run whatever the condition turns out to be, so
    /// they are said ahead of it.
    fn statements_said(&self, condition_only: &BlockSet) -> usize {
        let head = self.head();
        let mut said = 0usize;
        let mut pending = vec![self];
        while let Some(predicate) = pending.pop() {
            match predicate {
                Predicate::Hoisted { .. } => said = said.saturating_add(1),
                Predicate::Test { block, .. } => {
                    if Some(*block) != head && !condition_only.contains(*block) {
                        said = said.saturating_add(1);
                    }
                }
                Predicate::All(parts) | Predicate::Any(parts) => pending.extend(parts.iter()),
            }
        }
        said
    }

    /// States this condition in the order given of the blocks the recovery
    /// read the other way round (`flipped`): a test of one of them negated.
    fn reorient(&mut self, flipped: &BlockSet) {
        let mut pending = vec![self];
        while let Some(predicate) = pending.pop() {
            match predicate {
                Predicate::Test { block, negated } | Predicate::Hoisted { block, negated, .. } => {
                    if flipped.contains(*block) {
                        *negated = !*negated;
                    }
                }
                Predicate::All(parts) | Predicate::Any(parts) => pending.extend(parts.iter_mut()),
            }
        }
    }

    /// Replaces every block the condition names by `original` of it.
    fn renumber(&mut self, original: &impl Fn(NodeId) -> NodeId) {
        let mut pending = vec![self];
        while let Some(predicate) = pending.pop() {
            match predicate {
                Predicate::Test { block, .. } => *block = original(*block),
                Predicate::Hoisted { block, edge, .. } => {
                    *block = original(*block);
                    *edge = original(*edge);
                }
                Predicate::All(parts) | Predicate::Any(parts) => pending.extend(parts.iter_mut()),
            }
        }
    }

    /// Returns the number of tests the condition performs.
    #[must_use]
    pub fn tests(&self) -> usize {
        let mut tests = 0usize;
        let mut pending = vec![self];
        while let Some(predicate) = pending.pop() {
            match predicate {
                Predicate::Test { .. } | Predicate::Hoisted { .. } => {
                    tests = tests.saturating_add(1);
                }
                Predicate::All(parts) | Predicate::Any(parts) => pending.extend(parts.iter()),
            }
        }
        tests
    }
}

/// A recovered `if`/`else`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IfRegion {
    /// The condition, which may span several blocks.
    pub predicate: Predicate,

    /// Statements executed when the condition holds.
    pub then_branch: Region,

    /// Statements executed otherwise, if that arm is not empty.
    pub else_branch: Option<Region>,
}

/// A recovered loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopRegion {
    /// Header block: the single entry, which dominates the whole body.
    pub header: NodeId,

    /// Where the continuation condition is tested.
    pub kind: StructuredLoop,

    /// The condition under which the loop continues.
    ///
    /// Tested at the header for [`StructuredLoop::While`] and at the latch for
    /// [`StructuredLoop::DoWhile`]. `None` for [`StructuredLoop::Endless`],
    /// which tests nowhere a loop form can express.
    pub predicate: Option<Predicate>,

    /// The loop body.
    pub body: Region,

    /// Block control resumes at after the loop, if the loop is left at all.
    pub follow: Option<NodeId>,
}

/// One arm of a recovered multi-way branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchCase {
    /// Successor indices of the switch head that select this arm.
    ///
    /// Several indices share one arm when several case values branch to the
    /// same block, which is how `case 1: case 2:` reaches the front end.
    pub selectors: Vec<usize>,

    /// First block of the arm.
    pub target: NodeId,

    /// Statements of the arm.
    pub body: Region,

    /// The values that select this arm in a switch over a value rather than a
    /// table - `case 'a':` - which a tree of comparisons recovers
    /// ([`CaseTest`]). Empty for a table's arm, which [`Self::selectors`]
    /// names.
    pub values: Vec<i64>,

    /// Whether this arm is the switch's `default`: every value no other arm
    /// names takes it.
    pub default: bool,

    /// Whether the arm runs on into the next arm of [`SwitchRegion::cases`]
    /// rather than leaving the switch: C's fall-through, where the arm's
    /// last block runs on to the next arm's first and nothing else reaches
    /// that block but the dispatch.
    pub falls_through: bool,
}

/// The relation a block's branch tests between one value and a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseRelation {
    /// `value == constant`.
    Equal,
    /// `value != constant`.
    NotEqual,
    /// `value < constant`.
    Less {
        /// Whether the values compare as signed.
        signed: bool,
    },
    /// `value <= constant`.
    LessOrEqual {
        /// Whether the values compare as signed.
        signed: bool,
    },
    /// `value > constant`.
    Greater {
        /// Whether the values compare as signed.
        signed: bool,
    },
    /// `value >= constant`.
    GreaterOrEqual {
        /// Whether the values compare as signed.
        signed: bool,
    },
}

impl CaseRelation {
    /// Whether an ordering compares signed; `None` for an equality.
    #[must_use]
    pub const fn signed(self) -> Option<bool> {
        match self {
            Self::Equal | Self::NotEqual => None,
            Self::Less { signed }
            | Self::LessOrEqual { signed }
            | Self::Greater { signed }
            | Self::GreaterOrEqual { signed } => Some(signed),
        }
    }
}

/// What a block's branch tests when it compares one value with a constant:
/// the step a compiler lowers a sparse `switch` to.
///
/// gcc and clang lower `switch (c) { case 'a': .. case 'v': .. }` over values
/// too sparse for a table into a binary search of such tests. The tree is a
/// `switch` when every test reads one value, the blocks between the tests do
/// nothing else, and every path that matches no `case` ends in one block, the
/// `default`; [`StructureOptions::case_tests`](crate::analysis::structure::StructureOptions::case_tests) is how the caller, which reads
/// the instructions, states each test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaseTest {
    /// The tested value, as the caller identifies it: two blocks whose keys
    /// are equal test the same value.
    pub value: u64,

    /// The relation the branch tests.
    pub relation: CaseRelation,

    /// The constant the value is compared with.
    pub constant: i64,

    /// The successor index the branch takes when the relation holds.
    pub holds: usize,

    /// Whether the branch tests the value the block is entered with: nothing
    /// in the block writes it before the branch.
    ///
    /// Only such a test reads, on entry, the value the test before it read:
    /// a test below another in a `switch` tree, and a test a jump threaded
    /// past, whose outcome the jump's own condition decides. A block that
    /// computes the value it tests - a root computing `c - 'a'`, or a
    /// variable that holds another value in each block - tests a value of
    /// its own.
    pub entered: bool,
}

/// How the comparisons of one value read it: as a signed or an unsigned
/// 64-bit number.
///
/// An ordering states which ([`CaseRelation::signed`]); an equality compares
/// alike under either, so a tree or a pair of tests holding no ordering is
/// read signed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reading {
    /// Whether the value and the constants it is compared with are signed.
    pub signed: bool,
}

impl Reading {
    /// The number `constant` is under this reading.
    pub fn value(self, constant: i64) -> i128 {
        if self.signed {
            i128::from(constant)
        } else {
            i128::from(constant.cast_unsigned())
        }
    }

    /// The least and the greatest value the compared value can hold under
    /// this reading.
    pub fn bounds(self) -> (i128, i128) {
        if self.signed {
            (i128::from(i64::MIN), i128::from(i64::MAX))
        } else {
            (0, i128::from(u64::MAX))
        }
    }
}

impl CaseTest {
    /// Returns the values the tested value can hold on the edge in position
    /// `index` of the block's successors, as ranges under `reading`.
    fn values(&self, index: usize, reading: Reading) -> Vec<(i128, i128)> {
        let (floor, ceiling) = reading.bounds();
        let constant = reading.value(self.constant);
        let below = constant.saturating_sub(1);
        let above = constant.saturating_add(1);
        let ranges = match (self.relation, index == self.holds) {
            (CaseRelation::Equal, true) | (CaseRelation::NotEqual, false) => {
                vec![(constant, constant)]
            }
            (CaseRelation::Equal, false) | (CaseRelation::NotEqual, true) => {
                vec![(floor, below), (above, ceiling)]
            }
            (CaseRelation::Less { .. }, true) | (CaseRelation::GreaterOrEqual { .. }, false) => {
                vec![(floor, below)]
            }
            (CaseRelation::Less { .. }, false) | (CaseRelation::GreaterOrEqual { .. }, true) => {
                vec![(constant, ceiling)]
            }
            (CaseRelation::LessOrEqual { .. }, true) | (CaseRelation::Greater { .. }, false) => {
                vec![(floor, constant)]
            }
            (CaseRelation::LessOrEqual { .. }, false) | (CaseRelation::Greater { .. }, true) => {
                vec![(above, ceiling)]
            }
        };
        ranges
            .into_iter()
            .filter(|(low, high)| low <= high)
            .collect()
    }

    /// Whether every value this test's block sends along the edge in
    /// position `index` is one `skipped`, a test of the same value, sends to
    /// its successor in position `toward`: run on that edge, `skipped` goes
    /// where the edge goes.
    ///
    /// Two orderings that compare under different signedness decide nothing
    /// of each other; an equality compares alike under either.
    #[must_use]
    pub fn decides(&self, index: usize, skipped: &Self, toward: usize) -> bool {
        let reading = Reading {
            signed: match (self.relation.signed(), skipped.relation.signed()) {
                (Some(one), Some(other)) if one != other => return false,
                (Some(signed), _) | (_, Some(signed)) => signed,
                (None, None) => true,
            },
        };
        let sent = skipped.values(toward, reading);
        self.values(index, reading)
            .iter()
            .all(|(low, high)| sent.iter().any(|(from, to)| from <= low && high <= to))
    }
}

/// A recovered multi-way branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchRegion {
    /// Block whose terminator performs the dispatch.
    pub head: NodeId,

    /// The arms, ordered by their lowest selector index as the recovery read
    /// the head's successors ([`StructureOptions::polar`](crate::analysis::structure::StructureOptions::polar)).
    pub cases: Vec<SwitchCase>,

    /// Block control resumes at after the switch, if the arms rejoin.
    pub follow: Option<NodeId>,

    /// The test blocks below the head a switch over a value consumed: each
    /// only narrows the value toward its case, so its work is the dispatch's.
    /// Empty for a table.
    pub tests: Vec<NodeId>,
}

/// One handler attached to a protected region, as recovered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandlerRegion {
    /// What the handler does.
    pub kind: HandlerKind,

    /// First block of the handler body.
    pub entry: NodeId,

    /// The filter expression, for [`HandlerKind::Filter`].
    pub filter: Option<Region>,

    /// The handler body.
    pub body: Region,
}

/// A recovered protected region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TryRegion {
    /// First block of the protected body.
    pub entry: NodeId,

    /// The protected body.
    pub body: Region,

    /// Handlers attached to the region, in declaration order.
    pub handlers: Vec<HandlerRegion>,

    /// Block control resumes at when the body completes normally.
    pub follow: Option<NodeId>,
}

/// The filter expression of a filter handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandlerFilter {
    /// First block of the filter expression.
    pub entry: NodeId,

    /// Blocks belonging to the filter expression.
    pub blocks: BlockSet,
}

/// What a handler to recover does, carrying the filter where it has one.
///
/// Split from [`HandlerKind`], which describes a *recovered* handler, because
/// the input has one more thing to say and one fewer way to say it wrongly: a
/// filter expression exists exactly for [`ProtectedHandlerKind::Filter`], so a
/// filter without an expression and an expression on a `finally` are both
/// unrepresentable rather than reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtectedHandlerKind {
    /// Runs for a matching exception type.
    Catch,

    /// Runs the given filter expression first, and the body only if it accepts.
    Filter(HandlerFilter),

    /// Runs on every exit from the region, raising or not.
    Finally,

    /// Runs only when the region raises, without catching.
    Fault,
}

impl ProtectedHandlerKind {
    /// Returns what the recovered handler does.
    #[must_use]
    pub const fn kind(&self) -> HandlerKind {
        match self {
            ProtectedHandlerKind::Catch => HandlerKind::Catch,
            ProtectedHandlerKind::Filter(_) => HandlerKind::Filter,
            ProtectedHandlerKind::Finally => HandlerKind::Finally,
            ProtectedHandlerKind::Fault => HandlerKind::Fault,
        }
    }

    /// Returns the filter expression, for a filter handler.
    #[must_use]
    pub const fn filter(&self) -> Option<&HandlerFilter> {
        match self {
            ProtectedHandlerKind::Filter(filter) => Some(filter),
            ProtectedHandlerKind::Catch
            | ProtectedHandlerKind::Finally
            | ProtectedHandlerKind::Fault => None,
        }
    }
}

/// A handler to recover, described by the blocks it occupies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtectedHandler {
    /// What the handler does, and its filter expression where it has one.
    pub kind: ProtectedHandlerKind,

    /// First block of the handler body.
    pub entry: NodeId,

    /// Blocks belonging to the handler body.
    pub blocks: BlockSet,
}

impl ProtectedHandler {
    /// The body of a handler whose extent the exception table does not
    /// record: what its entry reaches that neither the protected code nor the
    /// function entry reaches.
    ///
    /// A handler is entered by the runtime, so its own blocks are unreachable
    /// from the function entry. That is what bounds the walk, and it cuts both
    /// ways: a block the walk finds that the function entry also reaches is
    /// tail code the handler shares with the ordinary path, not the handler.
    /// An unbounded walk runs off the end of the handler into that code and
    /// attributes it to the handler.
    ///
    /// # Arguments
    ///
    /// * `graph` - The graph whose successor edges are walked.
    /// * `node_count` - The index domain of the result.
    /// * `handler_entry` - The handler's first block.
    /// * `protected` - The blocks the handler's region protects.
    /// * `entry_reach` - The blocks the function entry reaches, the same for
    ///   every handler of a function.
    ///
    /// # Returns
    ///
    /// The inferred body, empty when the handler entry is itself protected or
    /// reached from the function entry.
    #[must_use]
    pub fn inferred_body<G: Successors>(
        graph: &G,
        node_count: usize,
        handler_entry: NodeId,
        protected: &BlockSet,
        entry_reach: &BlockSet,
    ) -> BlockSet {
        let excluded = BlockSet::from_nodes(node_count, protected.iter().chain(entry_reach.iter()));
        BlockSet::reachable_avoiding(graph, node_count, handler_entry, &excluded)
    }
}

/// A protected region to recover, described by the blocks it occupies.
///
/// Ranges come from the binary's own exception tables, which is why they are an
/// input rather than something structuring infers: the blocks a `try` covers are
/// recorded by the compiler and cannot be recovered from control flow, because
/// the edge into a handler is taken by the runtime and appears nowhere in the
/// code.
///
/// Two regions may share an entry block - `try { try {} catch {} } finally {}`
/// is the ordinary ECMA-335 and JVM encoding of nested clauses - and both open.
/// The one covering more blocks opens outside the other; ties resolve so that
/// the later-declared region is the outer one, matching the innermost-first
/// clause order those tables are written in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtectedRegion {
    /// First block of the protected body.
    pub entry: NodeId,

    /// Blocks belonging to the protected body.
    pub blocks: BlockSet,

    /// Handlers attached to this region, in declaration order.
    pub handlers: Vec<ProtectedHandler>,
}

/// A node of the recovered statement tree.
///
/// A copy, a comparison and its `Debug` text walk the tree on a stack of
/// their own, so a tree as deep as the graph nests is copied, compared and
/// printed on any thread's stack.
#[derive(Eq)]
pub enum Region {
    /// No statements. Produced by an arm that falls straight to the join.
    Empty,

    /// The statements of one basic block.
    Block(NodeId),

    /// Statements executed in order.
    Seq(Vec<Region>),

    /// A two-way branch.
    If(Box<IfRegion>),

    /// A loop.
    Loop(Box<LoopRegion>),

    /// A multi-way branch.
    Switch(Box<SwitchRegion>),

    /// A protected region and its handlers.
    Try(Box<TryRegion>),

    /// Leave the loop with the named header.
    Break(NodeId),

    /// Go on to the next test of the loop with the named header, as C's
    /// `continue` does: the header's for a loop tested there or nowhere, the
    /// latch's for a [`StructuredLoop::DoWhile`].
    Continue(NodeId),

    /// Transfer to a block that structuring could not reach in tree order.
    ///
    /// The target is recorded in [`Structured::labels`], so a printer knows to
    /// give it a label.
    Goto(NodeId),

    /// Leave the `switch` whose dispatch is the named block, as C's `break`
    /// inside one does. Apart from [`Region::Break`], since the block a
    /// switch dispatches from can also be the header of the loop around it.
    SwitchBreak(NodeId),
}

/// The loops and `switch`es open at a point of a [`Region`] tree, innermost
/// last: what decides whether a transfer the tree names binds to its
/// construct as C's bare `break;` or `continue;` does, or is a `goto` to
/// where that construct resumes ([`Region::jumps`]).
///
/// C binds a bare `break` to the innermost enclosing loop or `switch`, and a
/// bare `continue` to the innermost loop only: tracking loops alone would
/// print a `break` in a `switch` arm inside a loop bare, which leaves the
/// `switch`, and `for (;;) { switch (x) { case 0: break; } }` would read as
/// an infinite loop where the program leaves it.
///
/// One answer for every walker of a tree: the labels a tree needs are the
/// targets of the transfers this says are gotos, and a printer that wrote a
/// transfer some other way than this decides would name a label nothing
/// prints.
#[derive(Debug, Clone, Default)]
pub struct Nesting(Vec<Open>);

/// A loop or `switch` open at a point of a tree ([`Nesting`]).
#[derive(Debug, Clone, Copy)]
enum Open {
    /// A loop, by the header a [`Region::Break`] or [`Region::Continue`]
    /// names it by, and where control resumes after it.
    Loop(NodeId, Option<NodeId>),
    /// A `switch`, by the block a [`Region::SwitchBreak`] names it by, and
    /// where control resumes after it.
    Switch(NodeId, Option<NodeId>),
}

impl Nesting {
    /// Opens the loop `header` names, which control leaves for `follow`
    /// where the recovery found one.
    pub fn enter_loop(&mut self, header: NodeId, follow: Option<NodeId>) {
        self.0.push(Open::Loop(header, follow));
    }

    /// Opens the `switch` `head` names, which captures a bare `break` but
    /// not a `continue`, and which control leaves for `follow` where its arms
    /// meet.
    pub fn enter_switch(&mut self, head: NodeId, follow: Option<NodeId>) {
        self.0.push(Open::Switch(head, follow));
    }

    /// Closes the innermost construct.
    pub fn leave(&mut self) {
        self.0.pop();
    }

    /// Whether a bare `break;` here leaves the loop `header` names: it is
    /// the innermost construct, no `switch` between them capturing the
    /// `break`.
    #[must_use]
    pub fn breaks_here(&self, header: NodeId) -> bool {
        matches!(self.0.last(), Some(Open::Loop(open, _)) if *open == header)
    }

    /// Whether a bare `break;` here leaves the `switch` `head` names: it is
    /// the innermost construct.
    #[must_use]
    pub fn breaks_switch_here(&self, head: NodeId) -> bool {
        matches!(self.0.last(), Some(Open::Switch(open, _)) if *open == head)
    }

    /// Whether a bare `continue;` here goes on with the loop `header` names:
    /// it is the innermost loop, whatever `switch` lies between.
    #[must_use]
    pub fn continues_here(&self, header: NodeId) -> bool {
        self.0
            .iter()
            .rev()
            .find_map(|open| match open {
                Open::Loop(open, _) => Some(*open),
                Open::Switch(..) => None,
            })
            .is_some_and(|open| open == header)
    }

    /// Where control resumes after the open loop `header` names, the target
    /// a `break` of it a bare `break;` cannot write goes to. `None` where the
    /// recovery found none, or no open loop is named so.
    #[must_use]
    pub fn follow_of(&self, header: NodeId) -> Option<NodeId> {
        self.0.iter().rev().find_map(|open| match open {
            Open::Loop(open, follow) if *open == header => *follow,
            _ => None,
        })
    }

    /// Where control resumes after the open `switch` `head` names. `None`
    /// where its arms meet nowhere, or no open `switch` is named so.
    #[must_use]
    pub fn switch_follow_of(&self, head: NodeId) -> Option<NodeId> {
        self.0.iter().rev().find_map(|open| match open {
            Open::Switch(open, follow) if *open == head => *follow,
            _ => None,
        })
    }

    /// Where `region` goes as a `goto`, where C can write it only as one: a
    /// goto, to its target; a `break` naming a loop other than the innermost
    /// construct, to that loop's follow; a `switch`'s `break` with another
    /// construct between, to the switch's follow; and a `continue` naming a
    /// loop other than the innermost one, to its header. The inner `None` is
    /// a transfer to a construct the tree names no follow of. `None` for a
    /// transfer written bare, and for any region but a transfer.
    #[must_use]
    pub fn jump(&self, region: &Region) -> Option<Option<NodeId>> {
        match region {
            Region::Goto(target) => Some(Some(*target)),
            Region::Break(header) => (!self.breaks_here(*header)).then(|| self.follow_of(*header)),
            Region::SwitchBreak(head) => {
                (!self.breaks_switch_here(*head)).then(|| self.switch_follow_of(*head))
            }
            Region::Continue(header) => (!self.continues_here(*header)).then_some(Some(*header)),
            Region::Empty
            | Region::Block(_)
            | Region::Seq(_)
            | Region::If(_)
            | Region::Loop(_)
            | Region::Switch(_)
            | Region::Try(_) => None,
        }
    }
}

impl Region {
    /// The simplest region equivalent to `sequence` placed in order.
    ///
    /// Nested sequences are flattened. A `Seq` inside a `Seq` is never a real
    /// nesting level - it only records that one part of the walk returned
    /// several statements - and leaving it in would make the tree's shape
    /// depend on how the walk was decomposed rather than on the code.
    #[must_use]
    pub fn sequence(sequence: Vec<Self>) -> Self {
        let mut flattened: Vec<Self> = Vec::with_capacity(sequence.len());
        for region in sequence {
            match region {
                Region::Empty => {}
                Region::Seq(inner) => {
                    flattened.extend(inner.into_iter().filter(|part| *part != Region::Empty));
                }
                other => flattened.push(other),
            }
        }
        match flattened.len() {
            0 => Region::Empty,
            1 => flattened.pop().unwrap_or(Region::Empty),
            _ => Region::Seq(flattened),
        }
    }

    /// Calls `visit` for every block placed in this region, in printed order.
    ///
    /// A [`Region::Goto`] target is not a placement: the block is placed
    /// wherever structuring reached it, and the goto only transfers there.
    pub fn for_each_block(&self, visit: &mut impl FnMut(NodeId)) {
        /// What is left to visit, last first.
        enum Pending<'r> {
            Region(&'r Region),
            Predicate(&'r Predicate),
            Block(NodeId),
        }
        let mut pending = vec![Pending::Region(self)];
        while let Some(next) = pending.pop() {
            let region = match next {
                Pending::Block(node) => {
                    visit(node);
                    continue;
                }
                Pending::Predicate(predicate) => {
                    predicate.for_each_block(visit);
                    continue;
                }
                Pending::Region(region) => region,
            };
            match region {
                Region::Empty
                | Region::Break(_)
                | Region::Continue(_)
                | Region::Goto(_)
                | Region::SwitchBreak(_) => {}
                Region::Block(node) => visit(*node),
                Region::Seq(regions) => pending.extend(regions.iter().rev().map(Pending::Region)),
                Region::If(inner) => {
                    pending.extend(inner.else_branch.iter().map(Pending::Region));
                    pending.push(Pending::Region(&inner.then_branch));
                    pending.push(Pending::Predicate(&inner.predicate));
                }
                Region::Loop(inner) => {
                    pending.push(Pending::Region(&inner.body));
                    if inner.kind == StructuredLoop::While
                        && let Some(predicate) = &inner.predicate
                    {
                        pending.push(Pending::Predicate(predicate));
                    }
                }
                Region::Switch(inner) => {
                    pending.extend(
                        inner
                            .cases
                            .iter()
                            .rev()
                            .map(|case| Pending::Region(&case.body)),
                    );
                    pending.extend(inner.tests.iter().rev().map(|test| Pending::Block(*test)));
                    pending.push(Pending::Block(inner.head));
                }
                Region::Try(inner) => {
                    for handler in inner.handlers.iter().rev() {
                        pending.push(Pending::Region(&handler.body));
                        pending.extend(handler.filter.iter().map(Pending::Region));
                    }
                    pending.push(Pending::Region(&inner.body));
                }
            }
        }
    }

    /// Returns the block control enters this region at, where it starts with
    /// one: a block, the block a conditional's test starts at
    /// ([`Predicate::head`]), a loop's header, a switch's head or the first
    /// block of a protected body.
    ///
    /// An empty region and a transfer start with no block of their own: the
    /// one runs on to what follows it, the other to where it names.
    #[must_use]
    pub fn head(&self) -> Option<NodeId> {
        let mut region = self;
        loop {
            match region {
                Region::Block(node) => return Some(*node),
                Region::Seq(parts) => {
                    region = parts.iter().find(|part| **part != Region::Empty)?;
                }
                Region::If(inner) => return inner.predicate.head(),
                Region::Loop(inner) => return Some(inner.header),
                Region::Switch(inner) => return Some(inner.head),
                Region::Try(inner) => return Some(inner.entry),
                Region::Empty
                | Region::Goto(_)
                | Region::Break(_)
                | Region::Continue(_)
                | Region::SwitchBreak(_) => return None,
            }
        }
    }

    /// Whether control never runs past the end of this region: every end of
    /// it is a `break`, a goto, a switch's `break`, a `continue` where
    /// `continue_leaves` counts one, or a block `ends` says ends the
    /// function, and a conditional ends where each of its two arms does.
    ///
    /// A `continue` is implicit at a loop body's tail, so a caller that
    /// hoists the code after a conditional out of its `else` by what leaves
    /// does not count one: the hoisting would leave behind a `continue` that
    /// is no longer at the tail and can no longer be dropped.
    ///
    /// # Arguments
    ///
    /// * `ends` - Whether a block ends the function: control leaves it for
    ///   no other block.
    /// * `continue_leaves` - Whether a `continue` counts as leaving.
    #[must_use]
    pub fn leaves(&self, ends: impl Fn(NodeId) -> bool, continue_leaves: bool) -> bool {
        self.tails().into_iter().all(|tail| match tail {
            Region::Break(_) | Region::Goto(_) | Region::SwitchBreak(_) => true,
            Region::Continue(_) => continue_leaves,
            Region::Block(node) => ends(*node),
            Region::Empty
            | Region::Seq(_)
            | Region::If(_)
            | Region::Loop(_)
            | Region::Switch(_)
            | Region::Try(_) => false,
        })
    }

    /// Returns where this region ends: the last part of a sequence, the end
    /// of each arm of a conditional with two, whatever the depth. A
    /// conditional with one arm and an empty sequence end in themselves:
    /// control runs past them.
    fn tails(&self) -> SmallVec<[&Region; 4]> {
        let mut tails = SmallVec::new();
        let mut pending: SmallVec<[&Region; 4]> = smallvec![self];
        while let Some(region) = pending.pop() {
            match region {
                Region::Seq(parts) => match parts.last() {
                    Some(last) => pending.push(last),
                    None => tails.push(region),
                },
                Region::If(inner) => match &inner.else_branch {
                    Some(other) => pending.extend([other, &inner.then_branch]),
                    None => tails.push(region),
                },
                other => tails.push(other),
            }
        }
        tails
    }

    /// Returns how many transfers in the tree C can only write as a goto
    /// ([`Self::jumps`]).
    #[must_use]
    pub fn gotos(&self) -> usize {
        self.jumps().len()
    }

    /// Returns each transfer in the tree C can only write as a goto, by the
    /// block it goes to where the tree names one: a goto, to its target; a
    /// `break` naming a loop other than the innermost one around it - or one
    /// with a `switch` between, which a bare `break` would leave instead - to
    /// that loop's follow; a `continue` naming a loop other than the
    /// innermost one, to its header; and a switch's `break` with a loop or
    /// another switch between, to the switch's follow. A transfer to a loop
    /// or switch that encloses it and has no follow goes nowhere the tree
    /// names.
    #[must_use]
    pub fn jumps(&self) -> Vec<Option<NodeId>> {
        /// What is left to walk, last first: a region, or leaving the loop
        /// or switch the walk entered.
        enum Pending<'r> {
            Region(&'r Region),
            Leave,
        }
        let mut jumps = Vec::new();
        let mut nesting = Nesting::default();
        let mut pending = vec![Pending::Region(self)];
        while let Some(next) = pending.pop() {
            let Pending::Region(region) = next else {
                nesting.leave();
                continue;
            };
            if let Some(jump) = nesting.jump(region) {
                jumps.push(jump);
            }
            match region {
                Region::Empty
                | Region::Block(_)
                | Region::Goto(_)
                | Region::Break(_)
                | Region::SwitchBreak(_)
                | Region::Continue(_) => {}
                Region::Seq(parts) => pending.extend(parts.iter().rev().map(Pending::Region)),
                Region::If(inner) => {
                    pending.extend(inner.else_branch.iter().map(Pending::Region));
                    pending.push(Pending::Region(&inner.then_branch));
                }
                Region::Loop(inner) => {
                    nesting.enter_loop(inner.header, inner.follow);
                    pending.push(Pending::Leave);
                    pending.push(Pending::Region(&inner.body));
                }
                Region::Switch(inner) => {
                    nesting.enter_switch(inner.head, inner.follow);
                    pending.push(Pending::Leave);
                    pending.extend(
                        inner
                            .cases
                            .iter()
                            .rev()
                            .map(|case| Pending::Region(&case.body)),
                    );
                }
                Region::Try(inner) => {
                    for handler in inner.handlers.iter().rev() {
                        pending.push(Pending::Region(&handler.body));
                        pending.extend(handler.filter.iter().map(Pending::Region));
                    }
                    pending.push(Pending::Region(&inner.body));
                }
            }
        }
        jumps
    }

    /// How many blocks the tree's `if` conditions say the statements of:
    /// each edge whose statements run ahead of a test
    /// ([`Predicate::Hoisted`]), and each tested block after a condition's
    /// first that computes more than its test (outside `condition_only`,
    /// [`StructureOptions::condition_only`](crate::analysis::structure::StructureOptions::condition_only)).
    ///
    /// A loop's condition is not counted: `while ((c = *p++) != 0)` says its
    /// header's statements where the header runs them, every iteration.
    #[must_use]
    pub fn statements_in_conditions(&self, condition_only: &BlockSet) -> usize {
        let mut said = 0usize;
        let mut pending = vec![self];
        while let Some(region) = pending.pop() {
            match region {
                Region::Empty
                | Region::Break(_)
                | Region::Continue(_)
                | Region::Goto(_)
                | Region::SwitchBreak(_)
                | Region::Block(_) => {}
                Region::Seq(parts) => pending.extend(parts.iter()),
                Region::If(inner) => {
                    said = said.saturating_add(inner.predicate.statements_said(condition_only));
                    pending.push(&inner.then_branch);
                    pending.extend(inner.else_branch.iter());
                }
                Region::Loop(inner) => pending.push(&inner.body),
                Region::Switch(inner) => pending.extend(inner.cases.iter().map(|case| &case.body)),
                Region::Try(inner) => {
                    pending.push(&inner.body);
                    pending.extend(inner.handlers.iter().map(|handler| &handler.body));
                }
            }
        }
        said
    }

    /// How deep the tree places its blocks, `depth` its own depth: the sum of
    /// each block's depth, an arm one deeper than what holds it, and an `else`
    /// that is one conditional as deep as the `if` whose chain it continues
    /// (`} else if (..) {`).
    fn nesting(&self, depth: usize) -> usize {
        let mut sum = 0usize;
        let mut pending = vec![(self, depth)];
        while let Some((region, depth)) = pending.pop() {
            let deeper = depth.saturating_add(1);
            let mut tested = |predicate: &Predicate| {
                predicate.for_each_block(&mut |_| sum = sum.saturating_add(depth));
            };
            match region {
                Region::Empty
                | Region::Break(_)
                | Region::Continue(_)
                | Region::Goto(_)
                | Region::SwitchBreak(_) => {}
                Region::Block(_) => sum = sum.saturating_add(depth),
                Region::Seq(parts) => pending.extend(parts.iter().map(|part| (part, depth))),
                Region::If(inner) => {
                    tested(&inner.predicate);
                    pending.push((&inner.then_branch, deeper));
                    match &inner.else_branch {
                        Some(chained @ Region::If(_)) => pending.push((chained, depth)),
                        Some(other) => pending.push((other, deeper)),
                        None => {}
                    }
                }
                Region::Loop(inner) => {
                    if let Some(predicate) = &inner.predicate {
                        tested(predicate);
                    }
                    pending.push((&inner.body, deeper));
                }
                Region::Switch(inner) => {
                    sum = sum.saturating_add(depth);
                    pending.extend(inner.cases.iter().map(|case| (&case.body, deeper)));
                }
                Region::Try(inner) => {
                    pending.push((&inner.body, deeper));
                    pending.extend(inner.handlers.iter().map(|handler| (&handler.body, deeper)));
                }
            }
        }
        sum
    }

    /// States this tree in the order given of the blocks the recovery read
    /// the other way round (`flipped`, [`StructureOptions::polar`](crate::analysis::structure::StructureOptions::polar)): a test
    /// of one of them negated, and a switch headed by one with its two
    /// successor indices exchanged.
    fn reorient(&mut self, flipped: &BlockSet) {
        let mut pending = vec![self];
        while let Some(region) = pending.pop() {
            match region {
                Region::Empty
                | Region::Block(_)
                | Region::Break(_)
                | Region::Continue(_)
                | Region::Goto(_)
                | Region::SwitchBreak(_) => {}
                Region::Seq(parts) => pending.extend(parts.iter_mut()),
                Region::If(inner) => {
                    inner.predicate.reorient(flipped);
                    pending.push(&mut inner.then_branch);
                    pending.extend(inner.else_branch.iter_mut());
                }
                Region::Loop(inner) => {
                    if let Some(predicate) = &mut inner.predicate {
                        predicate.reorient(flipped);
                    }
                    pending.push(&mut inner.body);
                }
                Region::Switch(inner) => {
                    let head = flipped.contains(inner.head);
                    for case in &mut inner.cases {
                        if head {
                            for selector in &mut case.selectors {
                                if *selector < 2 {
                                    *selector = usize::from(*selector == 0);
                                }
                            }
                        }
                        pending.push(&mut case.body);
                    }
                }
                Region::Try(inner) => {
                    pending.push(&mut inner.body);
                    pending.extend(inner.handlers.iter_mut().map(|handler| &mut handler.body));
                }
            }
        }
    }

    /// Replaces every block the tree names - placed, tested, jumped to, or
    /// naming a loop - by `original` of it.
    fn renumber(&mut self, original: &impl Fn(NodeId) -> NodeId) {
        let mut pending = vec![self];
        while let Some(region) = pending.pop() {
            match region {
                Region::Empty => {}
                Region::Block(node)
                | Region::Break(node)
                | Region::Continue(node)
                | Region::Goto(node)
                | Region::SwitchBreak(node) => {
                    *node = original(*node);
                }
                Region::Seq(parts) => pending.extend(parts.iter_mut()),
                Region::If(inner) => {
                    inner.predicate.renumber(original);
                    pending.push(&mut inner.then_branch);
                    pending.extend(inner.else_branch.iter_mut());
                }
                Region::Loop(inner) => {
                    inner.header = original(inner.header);
                    if let Some(predicate) = &mut inner.predicate {
                        predicate.renumber(original);
                    }
                    inner.follow = inner.follow.map(original);
                    pending.push(&mut inner.body);
                }
                Region::Switch(inner) => {
                    inner.head = original(inner.head);
                    inner.follow = inner.follow.map(original);
                    for test in &mut inner.tests {
                        *test = original(*test);
                    }
                    for case in &mut inner.cases {
                        case.target = original(case.target);
                        pending.push(&mut case.body);
                    }
                }
                Region::Try(inner) => {
                    inner.entry = original(inner.entry);
                    inner.follow = inner.follow.map(original);
                    pending.push(&mut inner.body);
                    for handler in &mut inner.handlers {
                        handler.entry = original(handler.entry);
                        pending.extend(handler.filter.iter_mut());
                        pending.push(&mut handler.body);
                    }
                }
            }
        }
    }

    /// The parts this region holds, taken out in print order and left
    /// empty in their places: a sequence's parts, an `if`'s arms, a loop's
    /// body, each case's body, and a protected body with each handler's
    /// filter and body. [`Self::put_parts`] puts them back.
    fn take_parts(&mut self) -> Vec<Region> {
        let take = |part: &mut Region| mem::replace(part, Region::Empty);
        match self {
            Region::Empty
            | Region::Block(_)
            | Region::Break(_)
            | Region::Continue(_)
            | Region::Goto(_)
            | Region::SwitchBreak(_) => Vec::new(),
            Region::Seq(parts) => mem::take(parts),
            Region::If(inner) => iter::once(take(&mut inner.then_branch))
                .chain(inner.else_branch.as_mut().map(take))
                .collect(),
            Region::Loop(inner) => vec![take(&mut inner.body)],
            Region::Switch(inner) => inner
                .cases
                .iter_mut()
                .map(|case| take(&mut case.body))
                .collect(),
            Region::Try(inner) => {
                let mut parts = vec![take(&mut inner.body)];
                for handler in &mut inner.handlers {
                    parts.extend(handler.filter.as_mut().map(take));
                    parts.push(take(&mut handler.body));
                }
                parts
            }
        }
    }

    /// Puts back `parts`, as [`Self::take_parts`] took them out.
    fn put_parts(&mut self, parts: Vec<Region>) {
        let mut parts = parts.into_iter();
        let mut put = |part: &mut Region| {
            if let Some(next) = parts.next() {
                *part = next;
            }
        };
        match self {
            Region::Empty
            | Region::Block(_)
            | Region::Break(_)
            | Region::Continue(_)
            | Region::Goto(_)
            | Region::SwitchBreak(_) => {}
            Region::Seq(held) => *held = parts.collect(),
            Region::If(inner) => {
                put(&mut inner.then_branch);
                if let Some(other) = &mut inner.else_branch {
                    put(other);
                }
            }
            Region::Loop(inner) => put(&mut inner.body),
            Region::Switch(inner) => {
                for case in &mut inner.cases {
                    put(&mut case.body);
                }
            }
            Region::Try(inner) => {
                put(&mut inner.body);
                for handler in &mut inner.handlers {
                    if let Some(filter) = &mut handler.filter {
                        put(filter);
                    }
                    put(&mut handler.body);
                }
            }
        }
    }

    /// The parts this region holds, in the order [`Self::take_parts`] takes
    /// them out.
    fn parts(&self) -> Vec<&Region> {
        match self {
            Region::Empty
            | Region::Block(_)
            | Region::Break(_)
            | Region::Continue(_)
            | Region::Goto(_)
            | Region::SwitchBreak(_) => Vec::new(),
            Region::Seq(parts) => parts.iter().collect(),
            Region::If(inner) => iter::once(&inner.then_branch)
                .chain(inner.else_branch.as_ref())
                .collect(),
            Region::Loop(inner) => vec![&inner.body],
            Region::Switch(inner) => inner.cases.iter().map(|case| &case.body).collect(),
            Region::Try(inner) => iter::once(&inner.body)
                .chain(
                    inner
                        .handlers
                        .iter()
                        .flat_map(|handler| handler.filter.iter().chain(iter::once(&handler.body))),
                )
                .collect(),
        }
    }

    /// A copy of this region with every part it holds left empty: what a
    /// copy of the whole tree fills in ([`Clone`]).
    fn shell(&self) -> Region {
        match self {
            Region::Empty => Region::Empty,
            Region::Block(node) => Region::Block(*node),
            Region::Break(node) => Region::Break(*node),
            Region::Continue(node) => Region::Continue(*node),
            Region::Goto(node) => Region::Goto(*node),
            Region::SwitchBreak(node) => Region::SwitchBreak(*node),
            Region::Seq(_) => Region::Seq(Vec::new()),
            Region::If(inner) => Region::If(Box::new(IfRegion {
                predicate: inner.predicate.clone(),
                then_branch: Region::Empty,
                else_branch: inner.else_branch.as_ref().map(|_| Region::Empty),
            })),
            Region::Loop(inner) => Region::Loop(Box::new(LoopRegion {
                header: inner.header,
                kind: inner.kind,
                predicate: inner.predicate.clone(),
                body: Region::Empty,
                follow: inner.follow,
            })),
            Region::Switch(inner) => Region::Switch(Box::new(SwitchRegion {
                head: inner.head,
                cases: inner
                    .cases
                    .iter()
                    .map(|case| SwitchCase {
                        selectors: case.selectors.clone(),
                        target: case.target,
                        body: Region::Empty,
                        values: case.values.clone(),
                        default: case.default,
                        falls_through: case.falls_through,
                    })
                    .collect(),
                follow: inner.follow,
                tests: inner.tests.clone(),
            })),
            Region::Try(inner) => Region::Try(Box::new(TryRegion {
                entry: inner.entry,
                body: Region::Empty,
                handlers: inner
                    .handlers
                    .iter()
                    .map(|handler| HandlerRegion {
                        kind: handler.kind,
                        entry: handler.entry,
                        filter: handler.filter.as_ref().map(|_| Region::Empty),
                        body: Region::Empty,
                    })
                    .collect(),
                follow: inner.follow,
            })),
        }
    }

    /// Whether this region and `other` are alike but for the parts each
    /// holds: the same kind, naming the same blocks, with the same number of
    /// parts in the same places.
    fn alike(&self, other: &Region) -> bool {
        match (self, other) {
            (Region::Empty, Region::Empty) => true,
            (Region::Block(left), Region::Block(right))
            | (Region::Break(left), Region::Break(right))
            | (Region::Continue(left), Region::Continue(right))
            | (Region::Goto(left), Region::Goto(right))
            | (Region::SwitchBreak(left), Region::SwitchBreak(right)) => left == right,
            (Region::Seq(left), Region::Seq(right)) => left.len() == right.len(),
            (Region::If(left), Region::If(right)) => {
                left.predicate == right.predicate
                    && left.else_branch.is_some() == right.else_branch.is_some()
            }
            (Region::Loop(left), Region::Loop(right)) => {
                left.header == right.header
                    && left.kind == right.kind
                    && left.predicate == right.predicate
                    && left.follow == right.follow
            }
            (Region::Switch(left), Region::Switch(right)) => {
                left.head == right.head
                    && left.follow == right.follow
                    && left.tests == right.tests
                    && left.cases.len() == right.cases.len()
                    && left.cases.iter().zip(&right.cases).all(|(left, right)| {
                        left.selectors == right.selectors
                            && left.target == right.target
                            && left.values == right.values
                            && left.default == right.default
                            && left.falls_through == right.falls_through
                    })
            }
            (Region::Try(left), Region::Try(right)) => {
                left.entry == right.entry
                    && left.follow == right.follow
                    && left.handlers.len() == right.handlers.len()
                    && left
                        .handlers
                        .iter()
                        .zip(&right.handlers)
                        .all(|(left, right)| {
                            left.kind == right.kind
                                && left.entry == right.entry
                                && left.filter.is_some() == right.filter.is_some()
                        })
            }
            _ => false,
        }
    }

    /// This region rebuilt from the bottom up: every part rebuilt first, in
    /// print order, and then the region holding them handed to `rebuild`,
    /// whatever the depth of the tree.
    ///
    /// # Arguments
    ///
    /// * `rebuild` - What a region becomes once its parts are rebuilt.
    #[must_use]
    pub fn rebuilt(self, rebuild: &mut impl FnMut(Region) -> Region) -> Region {
        /// What is left to do, last first: a region to take apart, or one
        /// taken apart to put back together from the last `parts` rebuilt.
        enum Step {
            Visit(Region),
            Assemble { shell: Region, parts: usize },
        }
        let mut steps = vec![Step::Visit(self)];
        let mut rebuilt: Vec<Region> = Vec::new();
        while let Some(step) = steps.pop() {
            match step {
                Step::Visit(mut region) => {
                    let parts = region.take_parts();
                    steps.push(Step::Assemble {
                        shell: region,
                        parts: parts.len(),
                    });
                    steps.extend(parts.into_iter().rev().map(Step::Visit));
                }
                Step::Assemble { mut shell, parts } => {
                    let held = rebuilt.split_off(rebuilt.len().saturating_sub(parts));
                    shell.put_parts(held);
                    rebuilt.push(rebuild(shell));
                }
            }
        }
        rebuilt.pop().unwrap_or(Region::Empty)
    }

    /// Leaves out each `goto` that only runs on to the block it names: where
    /// the statement after a conditional is `goto L`, or starts at `L`
    /// ([`Self::head`]), an arm of it ending in `goto L` reaches `L` by
    /// running on, as an arm of an `if` nested at its end does. A loop's
    /// body, a switch's cases and a protected body are tidied within: their
    /// ends do not run on to what follows them.
    fn drop_onward_gotos(&mut self) {
        let region = mem::replace(self, Region::Empty);
        *self = region.rebuilt(&mut |region| match region {
            Region::Seq(parts) => {
                let mut kept: Vec<Region> = Vec::with_capacity(parts.len());
                for part in parts {
                    let onward = match &part {
                        Region::Goto(target) => Some(*target),
                        other => other.head(),
                    };
                    if let Some(target) = onward
                        && let Some(before) = kept.pop()
                    {
                        kept.push(before.ending_without(target));
                    }
                    kept.push(part);
                }
                Region::sequence(kept)
            }
            other => other,
        });
    }

    /// Moves the code between a conditional and a block one of its arms
    /// jumps to into the other arm, where that arm leaves on every path and
    /// some by `goto` the block: `if (c) { a; goto L; } b; L: ..` is
    /// `if (c) { a; } else { b; } L: ..`, the jump become running on, and
    /// likewise with the arms the other way round. Code a jump lands in is
    /// left where it is: moved, the jump would enter an arm. Returns whether
    /// it moved any.
    ///
    /// # Arguments
    ///
    /// * `labels` - The blocks the tree's jumps land at.
    fn sink_into_arms(&mut self, labels: &BTreeSet<NodeId>) -> bool {
        let mut moved = false;
        let region = mem::replace(self, Region::Empty);
        *self = region.rebuilt(&mut |region| {
            let Region::Seq(mut parts) = region else {
                return region;
            };
            let mut at = 0;
            while at < parts.len() {
                let Some((home, into_else)) = Self::sinks_to(&parts, at, labels) else {
                    at = at.saturating_add(1);
                    continue;
                };
                let between: Vec<Region> = parts.drain(at.saturating_add(1)..home).collect();
                let Some(slot) = parts.get_mut(at) else {
                    break;
                };
                let inner = match mem::replace(slot, Region::Empty) {
                    Region::If(inner) => inner,
                    other => {
                        *slot = other;
                        break;
                    }
                };
                let IfRegion {
                    predicate,
                    then_branch,
                    else_branch,
                } = *inner;
                let sunk = if into_else {
                    let mut otherwise: Vec<Region> = else_branch.into_iter().collect();
                    otherwise.extend(between);
                    IfRegion {
                        predicate,
                        then_branch,
                        else_branch: Some(Region::sequence(otherwise)),
                    }
                } else {
                    let mut taken = vec![then_branch];
                    taken.extend(between);
                    IfRegion {
                        predicate,
                        then_branch: Region::sequence(taken),
                        else_branch,
                    }
                };
                let target = parts.get(at.saturating_add(1)).and_then(Region::head);
                let sunk = Region::If(Box::new(sunk));
                let sunk = match target {
                    Some(target) => sunk.ending_without(target),
                    None => sunk,
                };
                if let Some(slot) = parts.get_mut(at) {
                    *slot = sunk;
                }
                moved = true;
            }
            Region::sequence(parts)
        });
        moved
    }

    /// Where the conditional at `at` in `parts` has an arm whose code after
    /// it [`Self::sink_into_arms`] moves into its other arm: the index of the
    /// part that arm jumps to, and whether the code goes into the `else`.
    fn sinks_to(parts: &[Region], at: usize, labels: &BTreeSet<NodeId>) -> Option<(usize, bool)> {
        let Some(Region::If(inner)) = parts.get(at) else {
            return None;
        };
        // The blocks an arm that leaves on every path ends in a goto to.
        let jumped_to = |arm: &Region| -> BTreeSet<NodeId> {
            if !arm.leaves(|_| false, true) {
                return BTreeSet::new();
            }
            arm.tails()
                .into_iter()
                .filter_map(|tail| match tail {
                    Region::Goto(target) => Some(*target),
                    _ => None,
                })
                .collect()
        };
        let from_then = jumped_to(&inner.then_branch);
        let from_else = inner
            .else_branch
            .as_ref()
            .map(jumped_to)
            .unwrap_or_default();
        if from_then.is_empty() && from_else.is_empty() {
            return None;
        }
        let after = at.saturating_add(1);
        for (home, part) in parts.iter().enumerate().skip(after.saturating_add(1)) {
            let Some(target) = part.head() else {
                continue;
            };
            let into_else = from_then.contains(&target);
            if !into_else && !from_else.contains(&target) {
                continue;
            }
            let mut landed = false;
            for between in parts.get(after..home).unwrap_or_default() {
                between.for_each_block(&mut |node| landed |= labels.contains(&node));
            }
            return (!landed).then_some((home, into_else));
        }
        None
    }

    /// This region with a `goto target` it ends in left out, where it ends
    /// in one: running on past its end reaches `target` anyway. An `if`
    /// whose arms are left with nothing keeps its test and the one `goto`; one
    /// whose taken arm is left with nothing asks the other way round.
    fn ending_without(self, target: NodeId) -> Self {
        /// What is left to do, last first: a region whose end to tidy, or a
        /// sequence or an `if` to put back together from what its end, or
        /// its arms, became.
        enum Step {
            Visit(Region),
            Sequence(Vec<Region>),
            If {
                predicate: Predicate,
                otherwise: bool,
            },
        }
        let mut steps = vec![Step::Visit(self)];
        let mut ended: Vec<Region> = Vec::new();
        while let Some(step) = steps.pop() {
            match step {
                Step::Visit(Region::Goto(to)) if to == target => ended.push(Region::Empty),
                Step::Visit(Region::Seq(mut parts)) => match parts.pop() {
                    Some(last) => {
                        steps.push(Step::Sequence(parts));
                        steps.push(Step::Visit(last));
                    }
                    None => ended.push(Region::sequence(parts)),
                },
                Step::Visit(Region::If(inner)) => {
                    let IfRegion {
                        predicate,
                        then_branch,
                        else_branch,
                    } = *inner;
                    steps.push(Step::If {
                        predicate,
                        otherwise: else_branch.is_some(),
                    });
                    steps.extend(else_branch.map(Step::Visit));
                    steps.push(Step::Visit(then_branch));
                }
                Step::Visit(other) => ended.push(other),
                Step::Sequence(mut parts) => {
                    parts.extend(ended.pop());
                    ended.push(Region::sequence(parts));
                }
                Step::If {
                    predicate,
                    otherwise,
                } => {
                    let else_branch = if otherwise { ended.pop() } else { None }
                        .filter(|other| *other != Region::Empty);
                    let then_branch = ended.pop().unwrap_or(Region::Empty);
                    let kept = match (then_branch, else_branch) {
                        (Region::Empty, None) => IfRegion {
                            predicate,
                            then_branch: Region::Goto(target),
                            else_branch: None,
                        },
                        (Region::Empty, Some(other)) => IfRegion {
                            predicate: predicate.negate(),
                            then_branch: other,
                            else_branch: None,
                        },
                        (then_branch, else_branch) => IfRegion {
                            predicate,
                            then_branch,
                            else_branch,
                        },
                    };
                    ended.push(Region::If(Box::new(kept)));
                }
            }
        }
        ended.pop().unwrap_or(Region::Empty)
    }
}

impl Clone for Predicate {
    fn clone(&self) -> Self {
        /// What is left to copy, last first: a part, or a conjunction or
        /// disjunction of the last `parts` copied.
        enum Step<'p> {
            Visit(&'p Predicate),
            Join { any: bool, parts: usize },
        }
        let mut steps = vec![Step::Visit(self)];
        let mut copied: Vec<Predicate> = Vec::new();
        while let Some(step) = steps.pop() {
            match step {
                Step::Visit(Predicate::Test { block, negated }) => copied.push(Predicate::Test {
                    block: *block,
                    negated: *negated,
                }),
                Step::Visit(Predicate::Hoisted {
                    block,
                    negated,
                    edge,
                }) => copied.push(Predicate::Hoisted {
                    block: *block,
                    negated: *negated,
                    edge: *edge,
                }),
                Step::Visit(Predicate::All(parts)) => {
                    steps.push(Step::Join {
                        any: false,
                        parts: parts.len(),
                    });
                    steps.extend(parts.iter().rev().map(Step::Visit));
                }
                Step::Visit(Predicate::Any(parts)) => {
                    steps.push(Step::Join {
                        any: true,
                        parts: parts.len(),
                    });
                    steps.extend(parts.iter().rev().map(Step::Visit));
                }
                Step::Join { any, parts } => {
                    let joined = copied.split_off(copied.len().saturating_sub(parts));
                    copied.push(if any {
                        Predicate::Any(joined)
                    } else {
                        Predicate::All(joined)
                    });
                }
            }
        }
        copied.pop().unwrap_or(Predicate::All(Vec::new()))
    }
}

impl PartialEq for Predicate {
    fn eq(&self, other: &Self) -> bool {
        let mut pending = vec![(self, other)];
        while let Some(pair) = pending.pop() {
            match pair {
                (
                    Predicate::Test { block, negated },
                    Predicate::Test {
                        block: other_block,
                        negated: other_negated,
                    },
                ) => {
                    if block != other_block || negated != other_negated {
                        return false;
                    }
                }
                (
                    Predicate::Hoisted {
                        block,
                        negated,
                        edge,
                    },
                    Predicate::Hoisted {
                        block: other_block,
                        negated: other_negated,
                        edge: other_edge,
                    },
                ) => {
                    if block != other_block || negated != other_negated || edge != other_edge {
                        return false;
                    }
                }
                (Predicate::All(parts), Predicate::All(others))
                | (Predicate::Any(parts), Predicate::Any(others)) => {
                    if parts.len() != others.len() {
                        return false;
                    }
                    pending.extend(parts.iter().zip(others));
                }
                _ => return false,
            }
        }
        true
    }
}

/// A piece of a tree's `Debug` text ([`write_tree`]), written in order: text,
/// a line break to a depth of indentation, a field formatted by its own
/// `Debug`, or a region or a predicate laid out when it is reached.
enum Piece<'r> {
    Text(&'static str),
    Line(usize),
    Field(&'r dyn fmt::Debug, usize),
    Region(&'r Region, usize),
    Predicate(&'r Predicate, usize),
}

/// The pieces of a value written as `#[derive(Debug)]` writes one: `name`,
/// then `fields` between `open` and `close` (`(`/`)`, ` {`/`}` or `[`/`]`),
/// each named where its name is given, at `depth`.
fn composite<'r>(
    name: &'static str,
    (open, close): (&'static str, &'static str),
    fields: Vec<(Option<&'static str>, Vec<Piece<'r>>)>,
    depth: usize,
    pretty: bool,
) -> Vec<Piece<'r>> {
    let mut pieces = vec![Piece::Text(name)];
    if fields.is_empty() {
        if open == "[" {
            pieces.push(Piece::Text("[]"));
        }
        return pieces;
    }
    let named = open == " {";
    pieces.push(Piece::Text(match (pretty, named) {
        (false, true) => " { ",
        _ => open,
    }));
    let count = fields.len();
    for (index, (field, value)) in fields.into_iter().enumerate() {
        if pretty {
            pieces.push(Piece::Line(depth.saturating_add(1)));
        } else if index > 0 {
            pieces.push(Piece::Text(", "));
        }
        if let Some(field) = field {
            pieces.push(Piece::Text(field));
            pieces.push(Piece::Text(": "));
        }
        pieces.extend(value);
        if pretty {
            pieces.push(Piece::Text(","));
        }
        if !pretty && index.saturating_add(1) == count && named {
            pieces.push(Piece::Text(" "));
        }
    }
    if pretty {
        pieces.push(Piece::Line(depth));
    }
    pieces.push(Piece::Text(close));
    pieces
}

/// The pieces of `region` at `depth`, its parts laid out when reached.
fn region_pieces<'r>(region: &'r Region, depth: usize, pretty: bool) -> Vec<Piece<'r>> {
    let inner = depth.saturating_add(1);
    let field = |value: &'r dyn fmt::Debug| vec![Piece::Field(value, inner)];
    let tuple = |name, value: Vec<Piece<'r>>| {
        composite(name, ("(", ")"), vec![(None, value)], depth, pretty)
    };
    let optional = |value: Option<&'r Region>, at: usize| match value {
        Some(part) => composite(
            "Some",
            ("(", ")"),
            vec![(None, vec![Piece::Region(part, at.saturating_add(1))])],
            at,
            pretty,
        ),
        None => vec![Piece::Text("None")],
    };
    match region {
        Region::Empty => vec![Piece::Text("Empty")],
        Region::Block(node) => tuple("Block", field(node)),
        Region::Break(node) => tuple("Break", field(node)),
        Region::Continue(node) => tuple("Continue", field(node)),
        Region::Goto(node) => tuple("Goto", field(node)),
        Region::SwitchBreak(node) => tuple("SwitchBreak", field(node)),
        Region::Seq(parts) => tuple(
            "Seq",
            composite(
                "",
                ("[", "]"),
                parts
                    .iter()
                    .map(|part| (None, vec![Piece::Region(part, inner.saturating_add(1))]))
                    .collect(),
                inner,
                pretty,
            ),
        ),
        Region::If(branch) => tuple(
            "If",
            composite(
                "IfRegion",
                (" {", "}"),
                vec![
                    (
                        Some("predicate"),
                        vec![Piece::Predicate(&branch.predicate, inner.saturating_add(1))],
                    ),
                    (
                        Some("then_branch"),
                        vec![Piece::Region(&branch.then_branch, inner.saturating_add(1))],
                    ),
                    (
                        Some("else_branch"),
                        optional(branch.else_branch.as_ref(), inner.saturating_add(1)),
                    ),
                ],
                inner,
                pretty,
            ),
        ),
        Region::Loop(looped) => tuple(
            "Loop",
            composite(
                "LoopRegion",
                (" {", "}"),
                vec![
                    (
                        Some("header"),
                        vec![Piece::Field(&looped.header, inner.saturating_add(1))],
                    ),
                    (
                        Some("kind"),
                        vec![Piece::Field(&looped.kind, inner.saturating_add(1))],
                    ),
                    (
                        Some("predicate"),
                        match &looped.predicate {
                            Some(predicate) => composite(
                                "Some",
                                ("(", ")"),
                                vec![(
                                    None,
                                    vec![Piece::Predicate(predicate, inner.saturating_add(2))],
                                )],
                                inner.saturating_add(1),
                                pretty,
                            ),
                            None => vec![Piece::Text("None")],
                        },
                    ),
                    (
                        Some("body"),
                        vec![Piece::Region(&looped.body, inner.saturating_add(1))],
                    ),
                    (
                        Some("follow"),
                        vec![Piece::Field(&looped.follow, inner.saturating_add(1))],
                    ),
                ],
                inner,
                pretty,
            ),
        ),
        Region::Switch(switch) => {
            let cases = composite(
                "",
                ("[", "]"),
                switch
                    .cases
                    .iter()
                    .map(|case| {
                        let at = inner.saturating_add(2);
                        let here = |value: &'r dyn fmt::Debug| {
                            vec![Piece::Field(value, at.saturating_add(1))]
                        };
                        (
                            None,
                            composite(
                                "SwitchCase",
                                (" {", "}"),
                                vec![
                                    (Some("selectors"), here(&case.selectors)),
                                    (Some("target"), here(&case.target)),
                                    (
                                        Some("body"),
                                        vec![Piece::Region(&case.body, at.saturating_add(1))],
                                    ),
                                    (Some("values"), here(&case.values)),
                                    (Some("default"), here(&case.default)),
                                    (Some("falls_through"), here(&case.falls_through)),
                                ],
                                at,
                                pretty,
                            ),
                        )
                    })
                    .collect(),
                inner.saturating_add(1),
                pretty,
            );
            tuple(
                "Switch",
                composite(
                    "SwitchRegion",
                    (" {", "}"),
                    vec![
                        (
                            Some("head"),
                            vec![Piece::Field(&switch.head, inner.saturating_add(1))],
                        ),
                        (Some("cases"), cases),
                        (
                            Some("follow"),
                            vec![Piece::Field(&switch.follow, inner.saturating_add(1))],
                        ),
                        (
                            Some("tests"),
                            vec![Piece::Field(&switch.tests, inner.saturating_add(1))],
                        ),
                    ],
                    inner,
                    pretty,
                ),
            )
        }
        Region::Try(protected) => {
            let handlers = composite(
                "",
                ("[", "]"),
                protected
                    .handlers
                    .iter()
                    .map(|handler| {
                        let at = inner.saturating_add(2);
                        (
                            None,
                            composite(
                                "HandlerRegion",
                                (" {", "}"),
                                vec![
                                    (
                                        Some("kind"),
                                        vec![Piece::Field(&handler.kind, at.saturating_add(1))],
                                    ),
                                    (
                                        Some("entry"),
                                        vec![Piece::Field(&handler.entry, at.saturating_add(1))],
                                    ),
                                    (
                                        Some("filter"),
                                        optional(handler.filter.as_ref(), at.saturating_add(1)),
                                    ),
                                    (
                                        Some("body"),
                                        vec![Piece::Region(&handler.body, at.saturating_add(1))],
                                    ),
                                ],
                                at,
                                pretty,
                            ),
                        )
                    })
                    .collect(),
                inner.saturating_add(1),
                pretty,
            );
            tuple(
                "Try",
                composite(
                    "TryRegion",
                    (" {", "}"),
                    vec![
                        (
                            Some("entry"),
                            vec![Piece::Field(&protected.entry, inner.saturating_add(1))],
                        ),
                        (
                            Some("body"),
                            vec![Piece::Region(&protected.body, inner.saturating_add(1))],
                        ),
                        (Some("handlers"), handlers),
                        (
                            Some("follow"),
                            vec![Piece::Field(&protected.follow, inner.saturating_add(1))],
                        ),
                    ],
                    inner,
                    pretty,
                ),
            )
        }
    }
}

/// The pieces of `predicate` at `depth`, its parts laid out when reached.
fn predicate_pieces<'r>(predicate: &'r Predicate, depth: usize, pretty: bool) -> Vec<Piece<'r>> {
    let inner = depth.saturating_add(1);
    let parts = |name, parts: &'r [Predicate]| {
        composite(
            name,
            ("(", ")"),
            vec![(
                None,
                composite(
                    "",
                    ("[", "]"),
                    parts
                        .iter()
                        .map(|part| (None, vec![Piece::Predicate(part, inner.saturating_add(1))]))
                        .collect(),
                    inner,
                    pretty,
                ),
            )],
            depth,
            pretty,
        )
    };
    match predicate {
        Predicate::Test { block, negated } => composite(
            "Test",
            (" {", "}"),
            vec![
                (Some("block"), vec![Piece::Field(block, inner)]),
                (Some("negated"), vec![Piece::Field(negated, inner)]),
            ],
            depth,
            pretty,
        ),
        Predicate::Hoisted {
            block,
            negated,
            edge,
        } => composite(
            "Hoisted",
            (" {", "}"),
            vec![
                (Some("block"), vec![Piece::Field(block, inner)]),
                (Some("negated"), vec![Piece::Field(negated, inner)]),
                (Some("edge"), vec![Piece::Field(edge, inner)]),
            ],
            depth,
            pretty,
        ),
        Predicate::All(all) => parts("All", all),
        Predicate::Any(any) => parts("Any", any),
    }
}

/// Writes `first` as `#[derive(Debug)]` would, `{:#?}` laid out over lines,
/// keeping the regions and predicates it has yet to write on a stack of its
/// own.
fn write_tree(f: &mut fmt::Formatter<'_>, first: Piece<'_>) -> fmt::Result {
    let pretty = f.alternate();
    let mut pending = vec![first];
    while let Some(piece) = pending.pop() {
        match piece {
            Piece::Text(text) => f.write_str(text)?,
            Piece::Line(depth) => {
                f.write_str("\n")?;
                for _ in 0..depth {
                    f.write_str("    ")?;
                }
            }
            Piece::Field(value, depth) => {
                if pretty {
                    let text = format!("{value:#?}");
                    let indent = "    ".repeat(depth);
                    f.write_str(&text.replace('\n', &format!("\n{indent}")))?;
                } else {
                    write!(f, "{value:?}")?;
                }
            }
            Piece::Region(region, depth) => {
                pending.extend(region_pieces(region, depth, pretty).into_iter().rev());
            }
            Piece::Predicate(predicate, depth) => {
                pending.extend(predicate_pieces(predicate, depth, pretty).into_iter().rev());
            }
        }
    }
    Ok(())
}

impl fmt::Debug for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_tree(f, Piece::Region(self, 0))
    }
}

impl fmt::Debug for Predicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_tree(f, Piece::Predicate(self, 0))
    }
}

impl Clone for Region {
    fn clone(&self) -> Self {
        /// What is left to copy, last first: a region, or a copy of one
        /// waiting for the last `parts` copied.
        enum Step<'r> {
            Visit(&'r Region),
            Assemble { shell: Region, parts: usize },
        }
        let mut steps = vec![Step::Visit(self)];
        let mut copied: Vec<Region> = Vec::new();
        while let Some(step) = steps.pop() {
            match step {
                Step::Visit(region) => {
                    let parts = region.parts();
                    steps.push(Step::Assemble {
                        shell: region.shell(),
                        parts: parts.len(),
                    });
                    steps.extend(parts.into_iter().rev().map(Step::Visit));
                }
                Step::Assemble { mut shell, parts } => {
                    let held = copied.split_off(copied.len().saturating_sub(parts));
                    shell.put_parts(held);
                    copied.push(shell);
                }
            }
        }
        copied.pop().unwrap_or(Region::Empty)
    }
}

impl PartialEq for Region {
    fn eq(&self, other: &Self) -> bool {
        let mut pending = vec![(self, other)];
        while let Some((left, right)) = pending.pop() {
            if !left.alike(right) {
                return false;
            }
            pending.extend(left.parts().into_iter().zip(right.parts()));
        }
        true
    }
}

/// Counts describing how well a graph structured.
///
/// These exist to be measured over a corpus. [`StructureMetrics::gotos`] is the
/// quality signal: it is zero for control flow that a structured language
/// expresses directly, and rises with irreducibility, multi-exit loops and
/// case fall-through.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StructureMetrics {
    /// Basic blocks placed in the tree.
    pub blocks: usize,

    /// Blocks the walk never reached, and which are therefore absent from the
    /// tree. Unreachable code, not a structuring failure.
    pub unreached: usize,

    /// Transfers the recovered tree writes that C can only write as a goto
    /// ([`Region::gotos`]): every [`Region::Goto`], and every `break` or
    /// `continue` no bare `break` or `continue` where it stands could write.
    pub gotos: usize,

    /// Loops recovered.
    pub loops: usize,

    /// Loops recovered as [`StructuredLoop::Endless`].
    pub endless_loops: usize,

    /// Two-way branches recovered.
    pub ifs: usize,

    /// Two-way branches recovered with both arms non-empty.
    pub if_elses: usize,

    /// Multi-way branches recovered.
    pub switches: usize,

    /// Of [`Self::switches`], those over a value recovered from a tree of
    /// comparisons ([`CaseTest`]) rather than from a dispatch table.
    pub value_switches: usize,

    /// Conditions recovered as spanning more than one block.
    pub merged_conditions: usize,

    /// Protected regions recovered.
    pub tries: usize,

    /// Handlers recovered across all protected regions.
    pub handlers: usize,

    /// `break` transfers emitted.
    pub breaks: usize,

    /// `continue` transfers emitted.
    pub continues: usize,

    /// Switch arms that run on into the next arm
    /// ([`SwitchCase::falls_through`]).
    pub fall_throughs: usize,

    /// Placements of a tail beyond its first.
    ///
    /// Straight-line code that ends the function, or runs on to the block
    /// the region reaching it resumes at, is repeated rather than jumped to,
    /// so this counts the blocks of every goto that became a duplicated tail
    /// instead. See [`Structured::blocks`] for what that means
    /// for placement.
    pub replicated_tails: usize,

    /// Blocks copied so that every loop is entered at one block.
    ///
    /// A loop entered at two blocks is no natural loop, and reaching its
    /// second entry takes a goto; copying what that entry runs before it
    /// reaches the first gives the outside path its own blocks. A copy is
    /// placed under its original's id, so this is how many placements beyond
    /// the first that allows. See [`Structured::blocks`].
    pub split_blocks: usize,

    /// Caller-supplied [`BlockSet`]s renormalised at the [`structure`](crate::analysis::structure::structure)
    /// boundary because their `node_count` disagreed with the graph's.
    ///
    /// Zero for every well-formed input. A non-zero count is the loud signal
    /// that a caller built a set for a different function: the recovery still
    /// answers, but a block the caller meant to include may have been dropped.
    pub resized_inputs: usize,

    /// Recoveries cut short by [`StructureOptions::max_depth`](crate::analysis::structure::StructureOptions::max_depth).
    ///
    /// Counts both the nesting bound - a walk abandoned at the limit, which
    /// leaves its blocks reachable by goto or flattened inside their protected
    /// region - and a condition whose folding stopped at the limit.
    pub depth_limited: usize,

    /// Whole recoveries the search made, its first included
    /// ([`Budget::StructureRecoveries`](crate::analysis::budget::Budget::StructureRecoveries)).
    pub recoveries: usize,

    /// The budget the search ran out of before it was done, where it did:
    /// the recovery is the best one made, as total as any.
    pub exhausted: Option<Exhaustion>,

    /// Whether the search stopped at the interrupt
    /// ([`StructureOptions::interrupt`](crate::analysis::structure::StructureOptions::interrupt))
    /// before it was done: the recovery is the best one made so far, as
    /// total as any, and is no answer of the search. The interrupt is the
    /// host's, the run it stopped fails, and the caller discards the
    /// recovery with it.
    pub interrupted: bool,
}

/// A structured control-flow recovery.
///
/// # Depth
///
/// The recovery descends at most [`StructureOptions::max_depth`](crate::analysis::structure::StructureOptions::max_depth) nested
/// regions, and each descent contributes at most two levels to the tree - the
/// construct and the sequence below it - so no tree this module returns nests
/// deeper than `2 * max_depth + 4`. No [`Predicate`] it returns nests deeper
/// than `max_depth` folds either.
///
/// That bound is what makes every recursive traversal of the result safe on a
/// bounded machine stack - including the ones the caller does not write, the
/// derived `Drop`, `Clone`, `PartialEq` and `Debug`, as well as
/// [`Region::for_each_block`].
///
/// A recovery that would have exceeded the bound degrades instead: see
/// [`StructureMetrics::depth_limited`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Structured {
    /// The statement tree.
    pub root: Region,

    /// Blocks a transfer C can only write as a goto goes to, which need a
    /// label when printed ([`Region::jumps`]).
    ///
    /// Exactly those of [`Structured::root`], and nothing else: a goto's
    /// target, and the follow or header of a loop or switch a `break` or
    /// `continue` names past the one a bare transfer would bind to. A block
    /// the walk placed at top level because no region owned it is reached by
    /// falling into it, not by jumping, so it needs no label.
    pub labels: BTreeSet<NodeId>,

    /// Quality counts for the recovery.
    pub metrics: StructureMetrics,

    /// The blocks the recovery routed to another block's test they end with
    /// ([`StructureOptions::repeated_tests`](crate::analysis::structure::StructureOptions::repeated_tests)),
    /// by that test: each goes on to the test, which runs the rows the block
    /// ends with, so the block's own copy of them is no statement of its
    /// own. Printed in the block as well, they run twice on its path.
    pub repeats: BTreeMap<NodeId, NodeId>,
}

impl Structured {
    /// The recovery `root`, its gotos and the labels they need stated from
    /// the tree ([`Region::jumps`]) over `metrics`' other counts.
    #[must_use]
    pub fn new(root: Region, metrics: StructureMetrics) -> Self {
        let jumps = root.jumps();
        Self {
            labels: jumps.iter().flatten().copied().collect(),
            metrics: StructureMetrics {
                gotos: jumps.len(),
                ..metrics
            },
            root,
            repeats: BTreeMap::new(),
        }
    }

    /// Leaves out each `goto` that only runs on to the block it names, and
    /// states the gotos and labels left: `if (c) { b; goto L; } goto L;` is
    /// `if (c) b; goto L;`, and `if (c) { b; goto L; } L: ..` is
    /// `if (c) b; L: ..`, inside nested `if` arms too. A loop's
    /// body, a switch's cases and a protected body keep a `goto` they end in,
    /// since their ends do not run on to what follows them.
    ///
    /// [`structure`](crate::analysis::structure::structure) does this to the
    /// recovery it keeps, once it is kept: the recoveries it weighs are
    /// compared as the walk wrote them.
    pub fn drop_onward_gotos(&mut self) {
        self.root.drop_onward_gotos();
        let jumps = self.root.jumps();
        self.labels = jumps.iter().flatten().copied().collect();
        self.metrics.gotos = jumps.len();
    }

    /// Moves the code between a conditional and a block one of its arms
    /// jumps to into the other arm, wherever that arm leaves on every path
    /// and some by `goto` the block, until none is left to move, and states
    /// the gotos and labels left: `if (c) { a; goto L; } b; L: ..` is
    /// `if (c) { a; } else { b; } L: ..`. Code a jump lands in stays where it
    /// is, so that no jump enters an arm.
    ///
    /// [`structure`](crate::analysis::structure::structure) does this to the
    /// recovery it keeps, before [`Self::drop_onward_gotos`].
    pub fn sink_into_arms(&mut self) {
        loop {
            let labels: BTreeSet<NodeId> = self.root.jumps().iter().flatten().copied().collect();
            if !self.root.sink_into_arms(&labels) {
                break;
            }
        }
        let jumps = self.root.jumps();
        self.labels = jumps.iter().flatten().copied().collect();
        self.metrics.gotos = jumps.len();
    }

    /// Returns every block placed in the tree, in printed order.
    ///
    /// Every block reachable from the entry appears at least once, which is the
    /// invariant a caller checks to know the tree accounts for the whole graph.
    /// A block appears more than once only when it lies on straight-line code
    /// that ends the function or its region and was replicated rather than
    /// jumped to, which [`StructureMetrics::replicated_tails`] counts, or was
    /// copied to give a loop one entry, which
    /// [`StructureMetrics::split_blocks`] counts.
    #[must_use]
    pub fn blocks(&self) -> Vec<NodeId> {
        let mut blocks = Vec::new();
        self.root.for_each_block(&mut |node| blocks.push(node));
        blocks
    }
}

/// One recovery the search weighs against the others: the tree, and what the
/// walk learned that the next trial reads.
#[derive(Debug, Clone)]
pub struct Attempt {
    /// The recovered tree.
    pub structured: Structured,

    /// Blocks the tree places again at an arrival, as the start of
    /// straight-line code that runs on to the block its region resumes at
    /// rather than ending the function.
    ///
    /// Each is a tail the arms of a conditional run on to, which the search
    /// offers as that conditional's join on its next trial along with the
    /// tree's labels: taken there, the code is placed once.
    pub rejoining_tails: BTreeSet<NodeId>,

    /// The settings the recovery ran without that would have chosen
    /// otherwise somewhere in it.
    pub untried: Untried,
}

/// The settings a recovery, or every recovery of a search, ran without that
/// would have chosen otherwise somewhere in it. Where one would not, the
/// recovery with it on makes every choice this one made, on every graph it
/// was made of, and is not made.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Untried {
    /// A block was kept out of a condition only because statements were not
    /// to be folded into conditions
    /// ([`Inputs::fold_statements`](crate::analysis::structure::inputs::Inputs::fold_statements)).
    pub fold: bool,

    /// A branch's arms met only where the function ends while an arm ran on
    /// to the end of the region the branch is in, where a recovery rejoining
    /// them there ([`Inputs::fall_out`](crate::analysis::structure::inputs::Inputs::fall_out))
    /// takes that end as their join. Said with the setting on as well.
    pub fall_out: bool,
}

impl BitOrAssign for Untried {
    /// Joins what another recovery of the same search said.
    fn bitor_assign(&mut self, other: Self) {
        self.fold |= other.fold;
        self.fall_out |= other.fall_out;
    }
}

impl Attempt {
    /// The recovery of a graph whose entry reaches nothing: an empty tree,
    /// every one of the `node_count` blocks unreached.
    pub fn unreached(node_count: usize) -> Self {
        Self {
            structured: Structured {
                root: Region::Empty,
                labels: BTreeSet::new(),
                metrics: StructureMetrics {
                    unreached: node_count,
                    ..StructureMetrics::default()
                },
                repeats: BTreeMap::new(),
            },
            rejoining_tails: BTreeSet::new(),
            untried: Untried::default(),
        }
    }

    /// How many transfers the tree writes that C can only write as a goto.
    pub fn gotos(&self) -> usize {
        self.structured.root.gotos()
    }

    /// The statements the tree prints more than once, as `statements` counts
    /// them per block: each placement of a block after its first, as a tail
    /// placed in each arm, a latch's statements before a `continue`, or a
    /// copy a split made ([`Structured::blocks`]).
    pub fn repeated_statements(&self, statements: &Statements) -> usize {
        let mut placed = BTreeSet::new();
        self.structured
            .blocks()
            .into_iter()
            .filter(|node| !placed.insert(*node))
            .map(|node| statements.of(node))
            .fold(0usize, usize::saturating_add)
    }

    /// What the recovery costs a reader, least first: each goto it writes at
    /// [`STATEMENTS_PER_GOTO`] statements plus the statements it prints more
    /// than once ([`Self::repeated_statements`]), then the gotos alone, then
    /// the blocks it places more than once.
    ///
    /// Code placed again is worth the gotos it saves at that rate wherever
    /// it is placed, so two finished recoveries are weighed as a split or a
    /// tail is: one that needs no goto only for copies printing more than
    /// the gotos they removed costs more than the one that writes them.
    pub fn cost(&self, statements: &Statements) -> (usize, usize, usize) {
        let metrics = &self.structured.metrics;
        let gotos = self.gotos();
        (
            gotos
                .saturating_mul(STATEMENTS_PER_GOTO)
                .saturating_add(self.repeated_statements(statements)),
            gotos,
            metrics
                .replicated_tails
                .saturating_add(metrics.split_blocks),
        )
    }

    /// How the recovery ranks against another of the same graph, least
    /// first: its cost with blocks printing `statements` ([`Self::cost`]),
    /// then how many blocks its conditions say the
    /// statements of ([`Region::statements_in_conditions`], over the blocks
    /// computing only their test, `condition_only`), then how deep it places
    /// its blocks, then how often it places a block after one the code lays
    /// out later.
    ///
    /// Statements written inside a condition are the cost of a goto, or of
    /// code placed twice, that they save, and only that: of two recoveries
    /// that cost alike, the one nesting the statements is kept, whichever
    /// trial put them in the other's conditions (folding a block, or
    /// hoisting an edge's). Returned as the cost and the tie-breaks after
    /// it, so a caller can weigh a choice of its own between the two.
    pub fn rank(
        &self,
        condition_only: &BlockSet,
        statements: &Statements,
    ) -> ((usize, usize, usize), (usize, usize, usize)) {
        (
            self.cost(statements),
            (
                self.structured
                    .root
                    .statements_in_conditions(condition_only),
                self.structured.root.nesting(0),
                self.descents(),
            ),
        )
    }

    /// How many times the tree places a block after one the code lays out
    /// later: the blocks in the order the tree places them, counted where one
    /// has a lower id than the one before it.
    ///
    /// Of two recoveries that cost alike, the one that reads the code in the
    /// order it is laid out reads as a compiler of it wrote it: `if (a > 0 &&
    /// b > 0) return a + b;` ahead of the `return 0` after it, and `else if`
    /// for the test the `else` falls into.
    fn descents(&self) -> usize {
        self.structured
            .blocks()
            .windows(2)
            .filter(|pair| matches!(pair, [before, after] if after < before))
            .count()
    }

    /// Replaces every block the tree and its rejoining tails name by
    /// `original` of it, and states its gotos and labels again
    /// ([`Structured::new`]): a `break` or `continue` binds to its loop by the
    /// header's block, and a split copy of a header is renumbered to the
    /// block its original is.
    pub fn renumber(&mut self, original: &impl Fn(NodeId) -> NodeId) {
        let mut root = mem::replace(&mut self.structured.root, Region::Empty);
        root.renumber(original);
        self.structured = Structured::new(root, self.structured.metrics);
        self.rejoining_tails = self
            .rejoining_tails
            .iter()
            .map(|tail| original(*tail))
            .collect();
    }

    /// Restates the tree for the graph with the branches of `flipped`
    /// reversed back.
    pub fn reorient(&mut self, flipped: &BlockSet) {
        self.structured.root.reorient(flipped);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The region tree's types as `#[derive(Debug)]` writes them: the text
    /// [`write_tree`] is to match.
    mod derived {
        use crate::{
            analysis::structure::StructuredLoop, graph::NodeId, ir::exception::HandlerKind,
        };

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub enum Region {
            Empty,
            Block(NodeId),
            Seq(Vec<Region>),
            If(Box<IfRegion>),
            Loop(Box<LoopRegion>),
            Switch(Box<SwitchRegion>),
            Try(Box<TryRegion>),
            Break(NodeId),
            Continue(NodeId),
            Goto(NodeId),
            SwitchBreak(NodeId),
        }

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub enum Predicate {
            Test {
                block: NodeId,
                negated: bool,
            },
            Hoisted {
                block: NodeId,
                negated: bool,
                edge: NodeId,
            },
            All(Vec<Predicate>),
            Any(Vec<Predicate>),
        }

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub struct IfRegion {
            pub predicate: Predicate,
            pub then_branch: Region,
            pub else_branch: Option<Region>,
        }

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub struct LoopRegion {
            pub header: NodeId,
            pub kind: StructuredLoop,
            pub predicate: Option<Predicate>,
            pub body: Region,
            pub follow: Option<NodeId>,
        }

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub struct SwitchRegion {
            pub head: NodeId,
            pub cases: Vec<SwitchCase>,
            pub follow: Option<NodeId>,
            pub tests: Vec<NodeId>,
        }

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub struct SwitchCase {
            pub selectors: Vec<usize>,
            pub target: NodeId,
            pub body: Region,
            pub values: Vec<i64>,
            pub default: bool,
            pub falls_through: bool,
        }

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub struct TryRegion {
            pub entry: NodeId,
            pub body: Region,
            pub handlers: Vec<HandlerRegion>,
            pub follow: Option<NodeId>,
        }

        #[derive(Debug)]
        #[expect(dead_code, reason = "their derived `Debug` is all that reads them")]
        pub struct HandlerRegion {
            pub kind: HandlerKind,
            pub entry: NodeId,
            pub filter: Option<Region>,
            pub body: Region,
        }
    }

    fn mirror_predicate(predicate: &Predicate) -> derived::Predicate {
        match predicate {
            Predicate::Test { block, negated } => derived::Predicate::Test {
                block: *block,
                negated: *negated,
            },
            Predicate::Hoisted {
                block,
                negated,
                edge,
            } => derived::Predicate::Hoisted {
                block: *block,
                negated: *negated,
                edge: *edge,
            },
            Predicate::All(parts) => {
                derived::Predicate::All(parts.iter().map(mirror_predicate).collect())
            }
            Predicate::Any(parts) => {
                derived::Predicate::Any(parts.iter().map(mirror_predicate).collect())
            }
        }
    }

    fn mirror(region: &Region) -> derived::Region {
        match region {
            Region::Empty => derived::Region::Empty,
            Region::Block(node) => derived::Region::Block(*node),
            Region::Break(node) => derived::Region::Break(*node),
            Region::Continue(node) => derived::Region::Continue(*node),
            Region::Goto(node) => derived::Region::Goto(*node),
            Region::SwitchBreak(node) => derived::Region::SwitchBreak(*node),
            Region::Seq(parts) => derived::Region::Seq(parts.iter().map(mirror).collect()),
            Region::If(inner) => derived::Region::If(Box::new(derived::IfRegion {
                predicate: mirror_predicate(&inner.predicate),
                then_branch: mirror(&inner.then_branch),
                else_branch: inner.else_branch.as_ref().map(mirror),
            })),
            Region::Loop(inner) => derived::Region::Loop(Box::new(derived::LoopRegion {
                header: inner.header,
                kind: inner.kind,
                predicate: inner.predicate.as_ref().map(mirror_predicate),
                body: mirror(&inner.body),
                follow: inner.follow,
            })),
            Region::Switch(inner) => derived::Region::Switch(Box::new(derived::SwitchRegion {
                head: inner.head,
                cases: inner
                    .cases
                    .iter()
                    .map(|case| derived::SwitchCase {
                        selectors: case.selectors.clone(),
                        target: case.target,
                        body: mirror(&case.body),
                        values: case.values.clone(),
                        default: case.default,
                        falls_through: case.falls_through,
                    })
                    .collect(),
                follow: inner.follow,
                tests: inner.tests.clone(),
            })),
            Region::Try(inner) => derived::Region::Try(Box::new(derived::TryRegion {
                entry: inner.entry,
                body: mirror(&inner.body),
                handlers: inner
                    .handlers
                    .iter()
                    .map(|handler| derived::HandlerRegion {
                        kind: handler.kind,
                        entry: handler.entry,
                        filter: handler.filter.as_ref().map(mirror),
                        body: mirror(&handler.body),
                    })
                    .collect(),
                follow: inner.follow,
            })),
        }
    }

    /// **A region tree's `Debug` text is the one `#[derive(Debug)]` writes.**
    /// A tree holding every kind of region and predicate - an empty
    /// sequence, an `if` with and without an `else`, nested conditions, a
    /// loop with and without a test, a switch with an empty arm list and one
    /// with values, a protected region with a filter - prints, compact and
    /// laid out over lines, as the same tree of types deriving `Debug` does;
    /// and a copy of it compares equal to it, and unequal once one block
    /// in it changes.
    #[test]
    fn a_region_trees_debug_text_is_the_derived_one() {
        let node = NodeId::new;
        let test = |block, negated| Predicate::Test {
            block: node(block),
            negated,
        };
        let tree = Region::Seq(vec![
            Region::Empty,
            Region::Seq(Vec::new()),
            Region::If(Box::new(IfRegion {
                predicate: Predicate::All(vec![
                    test(1, false),
                    Predicate::Any(vec![
                        test(2, true),
                        Predicate::Hoisted {
                            block: node(3),
                            negated: false,
                            edge: node(4),
                        },
                    ]),
                ]),
                then_branch: Region::Block(node(5)),
                else_branch: Some(Region::Goto(node(6))),
            })),
            Region::Loop(Box::new(LoopRegion {
                header: node(7),
                kind: StructuredLoop::While,
                predicate: Some(test(7, false)),
                body: Region::Seq(vec![Region::Break(node(7)), Region::Continue(node(7))]),
                follow: Some(node(8)),
            })),
            Region::Loop(Box::new(LoopRegion {
                header: node(9),
                kind: StructuredLoop::Endless,
                predicate: None,
                body: Region::Empty,
                follow: None,
            })),
            Region::Switch(Box::new(SwitchRegion {
                head: node(10),
                cases: vec![SwitchCase {
                    selectors: vec![0, 2],
                    target: node(11),
                    body: Region::SwitchBreak(node(10)),
                    values: vec![-1, 3],
                    default: false,
                    falls_through: true,
                }],
                follow: Some(node(12)),
                tests: vec![node(13)],
            })),
            Region::Switch(Box::new(SwitchRegion {
                head: node(14),
                cases: Vec::new(),
                follow: None,
                tests: Vec::new(),
            })),
            Region::Try(Box::new(TryRegion {
                entry: node(15),
                body: Region::If(Box::new(IfRegion {
                    predicate: test(15, true),
                    then_branch: Region::Empty,
                    else_branch: None,
                })),
                handlers: vec![HandlerRegion {
                    kind: HandlerKind::Catch,
                    entry: node(16),
                    filter: Some(Region::Block(node(17))),
                    body: Region::Block(node(16)),
                }],
                follow: Some(node(18)),
            })),
        ]);
        let mirrored = mirror(&tree);
        assert_eq!(format!("{tree:?}"), format!("{mirrored:?}"));
        assert_eq!(format!("{tree:#?}"), format!("{mirrored:#?}"));
        let copy = tree.clone();
        assert_eq!(copy, tree);
        let mut changed = tree.clone();
        changed.renumber(&|block| if block == node(17) { node(19) } else { block });
        assert_ne!(changed, tree);
    }
}

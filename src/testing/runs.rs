//! The oracle every structuring recovery is checked against: a recovered
//! tree, run, takes the blocks its graph takes ([`assert_runs_as_the_graph`]).
//! The structuring tests check each recovery they make with it, and the fuzz
//! target each recovery of a graph it draws.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    analysis::structure::{
        CaseRelation, CaseTest, HandlerKind, LoopRegion, Predicate, Region, StructureOptions,
        Structured, StructuredLoop, SwitchRegion, TryRegion,
    },
    graph::{NodeId, Successors},
};

/// How a transfer leaves the part of a tree [`Run`] was running.
enum Flow {
    /// On to whatever follows the part.
    Next,
    /// Out of the loop with this header.
    Break(NodeId),
    /// Out of the switch with this head.
    Leave(NodeId),
    /// To the next test of the loop with this header.
    Continue(NodeId),
    /// To the block this label names, wherever the tree places it.
    Goto(NodeId),
    /// The function ended, or the run reached its length.
    Stop,
}

/// Whether `relation` holds between `value` and `constant`, an ordering
/// read signed or unsigned as it states.
fn relation_holds(relation: CaseRelation, value: i64, constant: i64) -> bool {
    let (value, constant) = match relation.signed() {
        Some(false) => (
            i128::from(value.cast_unsigned()),
            i128::from(constant.cast_unsigned()),
        ),
        _ => (i128::from(value), i128::from(constant)),
    };
    match relation {
        CaseRelation::Equal => value == constant,
        CaseRelation::NotEqual => value != constant,
        CaseRelation::Less { .. } => value < constant,
        CaseRelation::LessOrEqual { .. } => value <= constant,
        CaseRelation::Greater { .. } => value > constant,
        CaseRelation::GreaterOrEqual { .. } => value >= constant,
    }
}

/// Which successor each test of one run takes, alike for a run of a
/// recovered tree ([`Run`]) and a walk of its graph ([`walk_graph`]): a
/// value test ([`CaseTest`]) by the value it compares, every other test
/// as `choose` names for that block's `n`th test.
///
/// A value is one of the constants its tests compare it with or one to
/// either side, as `choose` names. A test that reads the value its block
/// is entered with reads the one the last test of that value read, so
/// every test of a `switch` tree reads one value; a test that computes
/// the value it tests draws one of its own on each visit.
struct Choices<'c> {
    /// The successor, counted modulo the block's successors, a block's
    /// `n`th free test takes, and which of a value's candidates a draw
    /// takes.
    choose: &'c dyn Fn(NodeId, usize) -> usize,
    /// The value test each block's branch makes.
    case_tests: &'c BTreeMap<NodeId, CaseTest>,
    /// The values each tested value can hold: its constants and the
    /// values to either side of each.
    candidates: BTreeMap<u64, Vec<i64>>,
    /// The value each tested value holds now.
    current: BTreeMap<u64, i64>,
    /// Tests evaluated so far, per block.
    visits: Vec<usize>,
}

impl<'c> Choices<'c> {
    /// The choices of a run taking `choose`'s free choices and testing
    /// values as `case_tests` states.
    fn new(
        choose: &'c dyn Fn(NodeId, usize) -> usize,
        case_tests: &'c BTreeMap<NodeId, CaseTest>,
        blocks: usize,
    ) -> Self {
        let mut candidates: BTreeMap<u64, Vec<i64>> = BTreeMap::new();
        for test in case_tests.values() {
            candidates.entry(test.value).or_default().extend([
                test.constant.wrapping_sub(1),
                test.constant,
                test.constant.wrapping_add(1),
            ]);
        }
        for values in candidates.values_mut() {
            values.sort_unstable();
            values.dedup();
        }
        Self {
            choose,
            case_tests,
            candidates,
            current: BTreeMap::new(),
            visits: vec![0; blocks],
        }
    }

    /// The visit this is of `block`'s test, counting from zero.
    fn visit(&mut self, block: NodeId) -> usize {
        let Some(count) = self.visits.get_mut(block.index()) else {
            return 0;
        };
        let visit = *count;
        *count = count.saturating_add(1);
        visit
    }

    /// The value `test`, `block`'s on its `visit`th test, compares.
    fn value(&mut self, block: NodeId, visit: usize, test: &CaseTest) -> i64 {
        let held = self.current.get(&test.value).copied();
        let value = match held {
            Some(held) if test.entered => held,
            _ => {
                // A value no test has read yet is drawn for the value,
                // one a test computes for the test's visit.
                let draw = if test.entered {
                    (self.choose)(
                        NodeId::new(0),
                        usize::MAX.wrapping_sub(usize::try_from(test.value).unwrap_or(0)),
                    )
                } else {
                    (self.choose)(block, visit)
                };
                let candidates = self
                    .candidates
                    .get(&test.value)
                    .map_or(&[][..], Vec::as_slice);
                draw.checked_rem(candidates.len())
                    .and_then(|at| candidates.get(at))
                    .copied()
                    .unwrap_or(0)
            }
        };
        self.current.insert(test.value, value);
        value
    }

    /// The position among `block`'s `successors` its next test takes.
    fn successor(&mut self, block: NodeId, successors: usize) -> usize {
        let visit = self.visit(block);
        match self.case_tests.get(&block).copied() {
            Some(test) if successors == 2 => {
                let value = self.value(block, visit, &test);
                let holds = test.holds % 2;
                if relation_holds(test.relation, value, test.constant) {
                    holds
                } else {
                    holds ^ 1
                }
            }
            _ => (self.choose)(block, visit)
                .checked_rem(successors)
                .unwrap_or(0),
        }
    }
}

/// The successors of each block of a graph, read once for every run of
/// it: those that are blocks of the graph, since one past its last block
/// is no edge, as [`structure`](crate::analysis::structure::structure)
/// reads it.
struct Adjacency(Vec<Vec<NodeId>>);

impl Adjacency {
    /// The successors of each block of `graph`.
    fn of(graph: &impl Successors) -> Self {
        Self(
            (0..graph.node_count())
                .map(|from| {
                    graph
                        .successors(NodeId::new(from))
                        .filter(|next| next.index() < graph.node_count())
                        .collect()
                })
                .collect(),
        )
    }

    /// The successors of `node`; none for a block the graph does not
    /// have.
    fn of_node(&self, node: NodeId) -> &[NodeId] {
        self.0.get(node.index()).map_or(&[], Vec::as_slice)
    }
}

/// Where `target`'s label stands in `region`, as the path of the parts
/// to descend through (a [`Region::Seq`]'s part, an `if`'s arm by `0`
/// for `then` and `1` for `else`, a loop's or a protected region's body
/// by `0` and a handler by its position after it, a switch's arm by its
/// position): the first place a printer
/// writes it, the block itself or the `if`, loop or `switch` it heads.
/// `None` where the tree places it nowhere a label can stand.
fn label_site(region: &Region, target: NodeId) -> Option<Vec<usize>> {
    let within = |index: usize, part: &Region| {
        label_site(part, target).map(|mut path| {
            path.insert(0, index);
            path
        })
    };
    match region {
        Region::Block(block) => (*block == target).then(Vec::new),
        Region::Seq(parts) => parts
            .iter()
            .enumerate()
            .find_map(|(index, part)| within(index, part)),
        Region::If(branch) => {
            if branch.predicate.head() == Some(target) {
                return Some(Vec::new());
            }
            within(0, &branch.then_branch).or_else(|| {
                branch
                    .else_branch
                    .as_ref()
                    .and_then(|other| within(1, other))
            })
        }
        Region::Loop(inner) => {
            if inner.header == target {
                return Some(Vec::new());
            }
            within(0, &inner.body)
        }
        Region::Switch(switch) => {
            if switch.head == target {
                return Some(Vec::new());
            }
            switch
                .cases
                .iter()
                .enumerate()
                .find_map(|(index, case)| within(index, &case.body))
        }
        Region::Try(protected) => within(0, &protected.body).or_else(|| {
            protected
                .handlers
                .iter()
                .enumerate()
                .find_map(|(index, handler)| within(index.saturating_add(1), &handler.body))
        }),
        Region::Empty
        | Region::Break(_)
        | Region::Continue(_)
        | Region::SwitchBreak(_)
        | Region::Goto(_) => None,
    }
}

/// A recovered tree run as a printer writes it, recording each block
/// whose statements run, in the order they run, every test taking the
/// successor its [`Choices`] name.
///
/// A table `switch` takes the arm whose selectors name the successor its
/// head takes, the `default` where none does; a `switch` over a value
/// the arm whose values hold the value its head tests, the `default`
/// where none does; and either runs on through each arm that falls
/// through until one leaves. A `goto` goes on where its label stands
/// ([`label_site`]), and a protected region runs its body, then the
/// `finally` its body falls into where it completes: a run raises
/// nothing, so it reaches no other handler.
///
/// A test the recovery routes an edge to is decided by the edge: a block
/// ending with another's test goes on to that test
/// ([`Structured::repeats`]), and an edge a path threaded past a test
/// goes through it ([`StructureOptions::threaded_tests`]). The test then
/// goes where the block's own branch or the edge went, and its rows are
/// the block's own or define nothing the edge's target reads, so they
/// are no statements of their own there.
///
/// A block's statements run where the tree places it, and where its test
/// is evaluated: a conditional prints its head's statements before it
/// and a merged condition each later block's inside its operand. A
/// `do`/`while`'s latch is the one exception, placed at the end of the
/// body while the loop's test only reads its branch. A block folded into
/// a condition has no statements of its own and is recorded nowhere; its
/// tests still decide which blocks run after it. The independent half is
/// [`walk_graph`]: two recoveries that agree with the graph on every
/// choice run the same program.
struct Run<'g> {
    /// The successors of each block of the graph the tree was recovered
    /// from.
    graph: &'g Adjacency,
    /// The successor each test takes.
    choices: Choices<'g>,
    /// The blocks the recovery routed to the test they end with, by that
    /// test.
    repeats: &'g BTreeMap<NodeId, NodeId>,
    /// The tests each edge of a block a path threaded past goes through.
    threaded: &'g BTreeMap<(NodeId, usize), NodeId>,
    /// The tests the last block run or edge taken is routed through, in
    /// order, each with the block it goes on to: each decided for the
    /// next test, where that is the one routed to, and all dropped by
    /// anything else run first.
    routed: Vec<(NodeId, NodeId)>,
    /// The blocks folded into a condition: those of the condition-only
    /// set that branch, the only ones a printer folds.
    folded: BTreeSet<NodeId>,
    /// The blocks run, in order.
    trace: Vec<NodeId>,
    /// The longest trace recorded.
    limit: usize,
    /// Tests evaluated, loop iterations begun and gotos taken so far.
    evaluated: usize,
    /// Whether the run reached a block that ends the function.
    ended: bool,
    /// A `goto` whose label the tree places nowhere a label can stand.
    unlabelled: Option<NodeId>,
}

impl Run<'_> {
    /// Records that `node`'s statements run; `false` once the run is as
    /// long as it may get.
    fn record(&mut self, node: NodeId) -> bool {
        self.routed.clear();
        if self.trace.len() >= self.limit {
            return false;
        }
        self.trace.push(node);
        true
    }

    /// Counts one step that may record nothing - a test, a lap begun, a
    /// `goto` taken - and says whether the run is as long as it may get:
    /// a tree going round without recording never reaches its length.
    fn stepped(&mut self) -> bool {
        self.evaluated = self.evaluated.saturating_add(1);
        self.evaluated > self.limit.saturating_mul(4)
    }

    /// Runs `root`, the whole tree, going on where each `goto` it takes
    /// names.
    fn program(&mut self, root: &Region) {
        let mut flow = self.region(root);
        while let Some(Flow::Goto(target)) = flow {
            if self.stepped() {
                return;
            }
            let Some(path) = label_site(root, target) else {
                self.unlabelled = Some(target);
                return;
            };
            flow = self.resume(root, &path);
        }
    }

    /// Runs `region` from the part `path` names ([`label_site`]) on to
    /// its end, as a jump to a label there does; the whole of it for an
    /// empty path. `None` for a path naming no part.
    fn resume(&mut self, region: &Region, path: &[usize]) -> Option<Flow> {
        let Some((&first, rest)) = path.split_first() else {
            return self.region(region);
        };
        match region {
            Region::Seq(parts) => {
                match self.resume(parts.get(first)?, rest)? {
                    Flow::Next => {}
                    other => return Some(other),
                }
                for part in parts.iter().skip(first.saturating_add(1)) {
                    match self.region(part)? {
                        Flow::Next => {}
                        other => return Some(other),
                    }
                }
                Some(Flow::Next)
            }
            Region::If(branch) => match first {
                0 => self.resume(&branch.then_branch, rest),
                _ => self.resume(branch.else_branch.as_ref()?, rest),
            },
            Region::Loop(inner) => self.lap(inner, Some(rest)),
            Region::Switch(switch) => self.arms(switch, first, Some(rest)),
            Region::Try(protected) => match first.checked_sub(1) {
                None => match self.resume(&protected.body, rest)? {
                    Flow::Next => self.finally(protected),
                    other => Some(other),
                },
                Some(handler) => self.resume(&protected.handlers.get(handler)?.body, rest),
            },
            Region::Empty
            | Region::Block(_)
            | Region::Break(_)
            | Region::Continue(_)
            | Region::SwitchBreak(_)
            | Region::Goto(_) => None,
        }
    }

    /// Runs `inner` lap after lap until it is left, the first lap from
    /// where `resumed` names in its body when it is entered by a jump
    /// into it.
    fn lap(&mut self, inner: &LoopRegion, mut resumed: Option<&[usize]>) -> Option<Flow> {
        loop {
            let body = match resumed.take() {
                Some(path) => self.resume(&inner.body, path)?,
                None => {
                    if self.stepped() {
                        return Some(Flow::Stop);
                    }
                    if inner.kind == StructuredLoop::While {
                        match inner.predicate.as_ref().map(|test| self.holds(test, true)) {
                            Some(None) => return Some(Flow::Stop),
                            Some(Some(false)) => return Some(Flow::Next),
                            _ => {}
                        }
                    }
                    self.region(&inner.body)?
                }
            };
            match body {
                Flow::Break(header) if header == inner.header => return Some(Flow::Next),
                Flow::Next => {}
                Flow::Continue(header) if header == inner.header => {}
                other => return Some(other),
            }
            if inner.kind == StructuredLoop::DoWhile {
                match inner.predicate.as_ref().map(|test| self.holds(test, false)) {
                    Some(None) => return Some(Flow::Stop),
                    Some(Some(false)) => return Some(Flow::Next),
                    _ => {}
                }
            }
        }
    }

    /// Runs `switch`'s arms from the one at `first` on, through each that
    /// falls through, the first from where `resumed` names in it when it
    /// is entered by a jump into it.
    fn arms(
        &mut self,
        switch: &SwitchRegion,
        first: usize,
        mut resumed: Option<&[usize]>,
    ) -> Option<Flow> {
        for case in switch.cases.iter().skip(first) {
            let flow = match resumed.take() {
                Some(path) => self.resume(&case.body, path)?,
                None => self.region(&case.body)?,
            };
            match flow {
                Flow::Next if case.falls_through => {}
                Flow::Next => return Some(Flow::Next),
                Flow::Leave(target) if target == switch.head => return Some(Flow::Next),
                other => return Some(other),
            }
        }
        Some(Flow::Next)
    }

    /// Runs the `finally` of `protected` its body falls into, as the body
    /// completes: one some block of the body goes on to.
    fn finally(&mut self, protected: &TryRegion) -> Option<Flow> {
        let mut body = BTreeSet::new();
        protected.body.for_each_block(&mut |block| {
            body.insert(block);
        });
        let fallen = protected.handlers.iter().find(|handler| {
            handler.kind == HandlerKind::Finally
                && body
                    .iter()
                    .any(|block| self.graph.of_node(*block).contains(&handler.entry))
        });
        match fallen {
            Some(handler) => self.region(&handler.body),
            None => Some(Flow::Next),
        }
    }

    /// The position of the arm `switch` dispatches to: the one whose
    /// values hold the value its head tests, for a `switch` over a value,
    /// or whose selectors name the successor its head takes, for a table;
    /// the `default` where no arm is named; `None` where none is taken.
    fn dispatched(&mut self, switch: &SwitchRegion) -> Option<usize> {
        let head = switch.head;
        self.routed.clear();
        let named = if switch.cases.iter().any(|case| !case.values.is_empty()) {
            let test = self.choices.case_tests.get(&head).copied()?;
            let visit = self.choices.visit(head);
            let value = self.choices.value(head, visit, &test);
            switch
                .cases
                .iter()
                .position(|case| case.values.contains(&value))
        } else {
            let arms = self.graph.of_node(head).len();
            let taken = self.choices.successor(head, arms);
            switch
                .cases
                .iter()
                .position(|case| case.selectors.contains(&taken))
        };
        named.or_else(|| switch.cases.iter().position(|case| case.default))
    }

    /// Runs `region`; `None` for a jump to a part a run cannot find.
    fn region(&mut self, region: &Region) -> Option<Flow> {
        match region {
            Region::Empty => Some(Flow::Next),
            Region::Block(node) => {
                if !self.folded.contains(node) && !self.record(*node) {
                    return Some(Flow::Stop);
                }
                let successors = self.graph.of_node(*node);
                // A block that ends the function ends the run there.
                if successors.is_empty() {
                    self.ended = true;
                    return Some(Flow::Stop);
                }
                // A block routed to the test it ends with branches there:
                // the test goes where the block's own branch goes, through
                // the test that edge is threaded past where it is one.
                if let Some(test) = self.repeats.get(node).copied() {
                    let taken = self.choices.successor(*node, successors.len());
                    if let Some(target) = successors.get(taken).copied() {
                        self.routed = match self.threaded.get(&(*node, taken)).copied() {
                            Some(through) => vec![(test, through), (through, target)],
                            None => vec![(test, target)],
                        };
                    }
                }
                Some(Flow::Next)
            }
            Region::Seq(parts) => {
                for part in parts {
                    match self.region(part)? {
                        Flow::Next => {}
                        other => return Some(other),
                    }
                }
                Some(Flow::Next)
            }
            Region::If(branch) => match self.holds(&branch.predicate, true) {
                None => Some(Flow::Stop),
                Some(true) => self.region(&branch.then_branch),
                Some(false) => match &branch.else_branch {
                    Some(other) => self.region(other),
                    None => Some(Flow::Next),
                },
            },
            Region::Loop(inner) => self.lap(inner, None),
            Region::Switch(switch) => {
                // The dispatch takes its arm and runs on through each arm
                // that falls through; none taken runs on past the switch.
                if !self.folded.contains(&switch.head) && !self.record(switch.head) {
                    return Some(Flow::Stop);
                }
                match self.dispatched(switch) {
                    Some(first) => self.arms(switch, first, None),
                    None => Some(Flow::Next),
                }
            }
            Region::Try(protected) => match self.region(&protected.body)? {
                Flow::Next => self.finally(protected),
                other => Some(other),
            },
            Region::Break(header) => Some(Flow::Break(*header)),
            Region::Continue(header) => Some(Flow::Continue(*header)),
            Region::SwitchBreak(head) => Some(Flow::Leave(*head)),
            Region::Goto(target) => Some(Flow::Goto(*target)),
        }
    }

    /// Whether `predicate` holds, evaluating its tests in short-circuit
    /// order, each running its block's statements where `runs` says so;
    /// `None` once the run is as long as it may get.
    fn holds(&mut self, predicate: &Predicate, runs: bool) -> Option<bool> {
        match predicate {
            Predicate::Test { block, negated } | Predicate::Hoisted { block, negated, .. } => {
                let successors = self.graph.of_node(*block);
                // A test an edge is routed to goes where the edge went,
                // running nothing of its own there.
                if self.routed.first().is_some_and(|(test, _)| test == block) {
                    let (_, target) = self.routed.remove(0);
                    if self.stepped() {
                        return None;
                    }
                    return Some((Some(&target) == successors.first()) != *negated);
                }
                if runs && !self.folded.contains(block) && !self.record(*block) {
                    return None;
                }
                self.routed.clear();
                if self.stepped() {
                    return None;
                }
                // The test holds where the branch reaches the block its
                // first successor names, by whichever edge.
                let taken = self.choices.successor(*block, successors.len());
                self.routed = self
                    .threaded
                    .get(&(*block, taken))
                    .zip(successors.get(taken))
                    .map(|(test, target)| (*test, *target))
                    .into_iter()
                    .collect();
                Some((successors.get(taken) == successors.first()) != *negated)
            }
            Predicate::All(parts) => {
                for part in parts {
                    if !self.holds(part, runs)? {
                        return Some(false);
                    }
                }
                Some(true)
            }
            Predicate::Any(parts) => {
                for part in parts {
                    if self.holds(part, runs)? {
                        return Some(true);
                    }
                }
                Some(false)
            }
        }
    }
}

/// The blocks a run of `graph` from `entry` passes, at most `limit` of
/// them and none of the `folded` ones, every test taking the successor
/// `choices` names; and whether the run reached a block that ends the
/// function.
fn walk_graph(
    graph: &Adjacency,
    entry: NodeId,
    choices: &mut Choices<'_>,
    folded: &BTreeSet<NodeId>,
    limit: usize,
) -> (Vec<NodeId>, bool) {
    let mut trace = Vec::new();
    let mut node = entry;
    // A cycle of folded blocks records nothing; it is stopped as long.
    for _ in 0..limit.saturating_mul(4) {
        if trace.len() >= limit {
            break;
        }
        if !folded.contains(&node) {
            trace.push(node);
        }
        let successors = graph.of_node(node);
        node = match successors {
            [] => return (trace, true),
            [only] => *only,
            _ => {
                let taken = choices.successor(node, successors.len());
                let Some(next) = successors.get(taken) else {
                    break;
                };
                *next
            }
        };
    }
    (trace, false)
}

/// Asserts that `recovered`, recovered from `graph` under `options`,
/// runs the blocks `graph` does under every one of a spread of choices:
/// which successor each free test takes, and which value each value test
/// compares.
pub fn assert_runs_as_the_graph<G: Successors>(
    graph: &G,
    entry: NodeId,
    options: &StructureOptions<'_>,
    recovered: &Structured,
) {
    // Neither run records a test folded into a condition, nor a block
    // standing for an edge: what it writes a hoisting test says ahead of
    // itself, on every way out, which the caller states is the edge's
    // statements wherever they are said.
    let adjacency = Adjacency::of(graph);
    let folded: BTreeSet<NodeId> = options
        .condition_only
        .iter()
        .filter(|node| adjacency.of_node(*node).len() > 1)
        .chain(options.edge_blocks.iter())
        .collect();
    let edges: Vec<(usize, usize)> = (0..graph.node_count())
        .flat_map(|from| {
            adjacency
                .of_node(NodeId::new(from))
                .iter()
                .map(move |to| (from, to.index()))
        })
        .collect();
    let limit = 64;
    for seed in 0..64_usize {
        // Each test's choices spread over its successors as the seed,
        // the block and the visit vary, every bit of each mixed into
        // every bit of the choice, so loops are both left and gone round
        // and each branch of a test is taken on its first visit as well as
        // its later ones.
        let choose = |node: NodeId, count: usize| {
            let word = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
            let mut mixed = word(seed)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(word(node.index()).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .wrapping_add(word(count).wrapping_mul(0x94d0_49bb_1331_11eb));
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            usize::try_from((mixed ^ (mixed >> 31)) >> 33).unwrap_or(0)
        };
        let blocks = graph.node_count();
        let mut walked = Choices::new(&choose, &options.case_tests, blocks);
        let (expected, ended) = walk_graph(&adjacency, entry, &mut walked, &folded, limit);
        let mut run = Run {
            graph: &adjacency,
            choices: Choices::new(&choose, &options.case_tests, blocks),
            repeats: &recovered.repeats,
            threaded: &options.threaded_tests,
            routed: Vec::new(),
            folded: folded.clone(),
            trace: Vec::new(),
            limit,
            evaluated: 0,
            ended: false,
            unlabelled: None,
        };
        run.program(&recovered.root);
        assert!(
            run.unlabelled.is_none(),
            "seed {seed}: a goto to {:?}, which the tree places nowhere a label can \
             stand {edges:?}:\n{:#?}",
            run.unlabelled,
            recovered.root
        );
        // Each run stops at its own bound, so the shorter is a prefix of
        // the longer, and one that ends the function runs no shorter than
        // the other: both that end it run the same blocks.
        let shared = run.trace.len().min(expected.len());
        let ended_early = (run.ended && expected.len() > run.trace.len())
            || (ended && run.trace.len() > expected.len());
        assert!(
            !ended_early,
            "seed {seed}: one run ended the function before the other {edges:?}, \
             folding {folded:?}: {:?} {:?}\n{:#?}",
            run.trace, expected, recovered.root
        );
        assert_eq!(
            run.trace.get(..shared),
            expected.get(..shared),
            "seed {seed}: the tree runs other blocks than the graph {edges:?}, \
             folding {folded:?}:\n{:#?}",
            recovered.root
        );
    }
}

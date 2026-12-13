//! Post-dominance and control dependence.
//!
//! Both are the forward algorithms run backwards: a node `p` post-dominates `n`
//! when every path from `n` to the exit passes through `p`, which is dominance
//! on the reversed graph, and control dependence is the dominance frontier of
//! that same reversed graph. This module therefore contributes the *graph* -
//! [`ReverseGraph`] - and leaves [`crate::graph::algorithms::compute_dominators`] and
//! [`compute_dominance_frontiers`] to do the work they already do.
//!
//! # Why a virtual exit
//!
//! Dominance needs a single root. A real control-flow graph rarely has a single
//! sink: a function returns from several places, and one that does not return at
//! all has none. Both cases are ordinary, not pathological - an infinite server
//! loop and a `noreturn` call are as real as a single `ret`.
//!
//! So the reversed graph is rooted at a **virtual exit**, numbered one past the
//! last real node, and every *terminal* strongly connected component gets one
//! edge to it.
//!
//! An SCC is terminal when no member has a successor that is in range and
//! outside the component. A terminal singleton with no successors is exactly a
//! real sink, so that case covers multiple returns; every other terminal SCC is
//! a region that reaches no sink at all - an infinite loop. Since the
//! condensation is a finite DAG every node reaches some terminal SCC, and
//! inside an SCC every member reaches every other, so one edge per terminal SCC
//! makes every real node backwards-reachable from the exit. One rule, both
//! cases.
//!
//! # What is a convention rather than a theorem
//!
//! Post-dominance *inside* a region that reaches no sink is genuinely
//! undefined: with `1 <-> 2` and no way out, seeding at 1 or at 2 swaps their
//! immediate post-dominators, and neither answer is more correct. The seed
//! *set* is a graph invariant - independent of edge insertion order and of
//! Tarjan's traversal - but the representative is a convention: the lowest id
//! in the component. [`ReverseGraph::exit_seeds`] exposes what was chosen. For
//! a graph where every node reaches a sink the seeds are exactly the sinks.
//!
//! # Complexity
//!
//! Reversal, Tarjan and terminal-component seeding each take O(V + E).
//! Post-dominance then uses the canonical Lengauer-Tarjan computation.
//!
//! # Reading the results
//!
//! The virtual exit is a real node of [`ReverseGraph`], but it is *not* an
//! answer: [`PostDominatorTree`] and [`ControlDependences`] are indexed by the
//! original nodes only, carry exactly `node_count` rows, and never hand back
//! the exit. Reach for [`PostDominatorTree::as_dominator_tree`] on the rare
//! occasion the exit itself is the question.

use std::sync::OnceLock;

use crate::graph::{
    Adjacency, NodeId,
    algorithms::{
        dominators::{DominatorTree, compute_dominance_frontiers, compute_dominators},
        scc::strongly_connected_components,
    },
    traits::{GraphBase, Predecessors, Successors},
};

/// A control-flow graph reversed and rooted at a virtual exit.
///
/// Node ids are the original graph's, plus one more - [`Self::virtual_exit`] -
/// standing for "control left the function".
#[derive(Debug, Clone)]
pub struct ReverseGraph {
    /// Reverse adjacency: the row of `n` holds the nodes `n` reaches
    /// *backwards*.
    edges: Adjacency<NodeId>,
    /// The synthetic root, `graph.node_count()`.
    virtual_exit: NodeId,
    /// One node per terminal SCC, ascending; see [`ReverseGraph::exit_seeds`].
    exit_seeds: Vec<NodeId>,
    /// The exact inverse of [`Self::edges`], worked out where a question
    /// asks for it ([`compute_dominance_frontiers`] of the post-dominators).
    predecessors: OnceLock<Adjacency>,
}

impl ReverseGraph {
    /// Builds the reversed, exit-rooted view of `graph`.
    ///
    /// # Arguments
    ///
    /// * `graph` - The forward control-flow graph.
    #[must_use]
    pub fn new<G: Successors>(graph: &G) -> Self {
        let count = graph.node_count();
        let virtual_exit = NodeId::new(count);
        let components = strongly_connected_components(graph);
        let mut scc_of = vec![usize::MAX; count];
        for (index, component) in components.iter().enumerate() {
            for member in component {
                if let Some(slot) = scc_of.get_mut(member.index()) {
                    *slot = index;
                }
            }
        }
        let mut seeded = vec![false; count];
        for (index, component) in components.iter().enumerate() {
            let mut leaves = false;
            let mut seed = None;
            for member in component {
                seed = Some(seed.map_or(*member, |known: NodeId| known.min(*member)));
                for successor in graph.successors(*member) {
                    if successor.index() < count
                        && scc_of.get(successor.index()).copied() != Some(index)
                    {
                        leaves = true;
                        break;
                    }
                }
                if leaves {
                    break;
                }
            }
            if !leaves
                && let Some(seed) = seed
                && let Some(slot) = seeded.get_mut(seed.index())
            {
                *slot = true;
            }
        }
        let seeds: Vec<NodeId> = seeded
            .iter()
            .enumerate()
            .filter(|(_, seed)| **seed)
            .map(|(index, _)| NodeId::new(index))
            .collect();
        // Each edge reversed, sources ascending, then the virtual exit's edge
        // to each seed, in one buffer.
        let edges = Adjacency::from_walk(count.saturating_add(1), virtual_exit, |visit| {
            for index in 0..count {
                for successor in graph.successors(NodeId::new(index)) {
                    if successor.index() < count {
                        visit(successor.index(), NodeId::new(index));
                    }
                }
            }
            for seed in &seeds {
                visit(count, *seed);
            }
        });
        Self {
            edges,
            virtual_exit,
            exit_seeds: seeds,
            predecessors: OnceLock::new(),
        }
    }

    /// The nodes the virtual exit was given an edge to: one per terminal
    /// strongly connected component.
    ///
    /// Post-dominance *inside* a region that reaches no sink is genuinely
    /// undefined, so which member represents the region is a convention, not a
    /// theorem - choosing member 2 instead of 1 of a `1 <-> 2` cycle swaps their
    /// immediate post-dominators. The convention is "the lowest id in the
    /// component", which depends on the caller's numbering and nothing else.
    /// This exposes it so a caller can see what was chosen.
    #[must_use]
    pub fn exit_seeds(&self) -> &[NodeId] {
        &self.exit_seeds
    }

    /// The number of real nodes, excluding the virtual exit.
    #[must_use]
    pub const fn real_node_count(&self) -> usize {
        self.virtual_exit.index()
    }

    /// The synthetic node standing for "control left the function".
    #[must_use]
    pub const fn virtual_exit(&self) -> NodeId {
        self.virtual_exit
    }

    /// Post-dominance over the graph this was reversed from.
    ///
    /// Prefer the free [`compute_post_dominators`] unless you already hold a
    /// `ReverseGraph` - to read [`Self::exit_seeds`], say, or because you want
    /// control dependences from the same reversal. This method and
    /// [`Self::control_dependences`] exist so that wanting both costs one
    /// reversal rather than two; the free functions are the ordinary entry
    /// points, matching every other algorithm in this module.
    #[must_use]
    pub fn post_dominators(&self) -> PostDominatorTree {
        PostDominatorTree {
            tree: compute_dominators(self, self.virtual_exit()),
            node_count: self.real_node_count(),
        }
    }

    /// Post-dominance and control dependence together, from one reversal.
    ///
    /// Returned as a pair rather than offering a
    /// `control_dependences(&self, tree)` that takes a caller-supplied tree:
    /// that signature reintroduces an unchecked precondition of exactly the
    /// kind this type removes.
    #[must_use]
    pub fn control_dependences(&self) -> (PostDominatorTree, ControlDependences) {
        let post_dominators = self.post_dominators();
        let frontiers = compute_dominance_frontiers(self, post_dominators.as_dominator_tree());
        let real = self.real_node_count();

        // Rebuild at real-node width rather than truncating the row count and
        // leaving each row `node_count + 1` bits wide: `BitSet` combinators
        // assert equal width, so a wide row handed to a caller aborts against
        // any real-node-width operand -- the same hazard one level down. The
        // copy is exact because the source rows provably hold no bit for the
        // virtual exit: a node enters a frontier row only when it has two or
        // more predecessors, or is the tree's entry and has one, and the exit
        // is the entry and has none in the reversed graph.
        let rows = (0..real)
            .map(|node| {
                frontiers
                    .of(node)
                    .iter()
                    .copied()
                    .filter(|controller| *controller < real)
                    .collect()
            })
            .collect();

        (post_dominators, ControlDependences { rows })
    }
}

impl GraphBase for ReverseGraph {
    fn node_count(&self) -> usize {
        self.edges.node_count()
    }

    fn node_ids(&self) -> impl Iterator<Item = NodeId> {
        (0..self.edges.node_count()).map(NodeId::new)
    }
}

impl Successors for ReverseGraph {
    fn successors(&self, node: NodeId) -> impl Iterator<Item = NodeId> {
        self.edges.row(node.index()).iter().copied()
    }
}

impl Predecessors for ReverseGraph {
    fn predecessors(&self, node: NodeId) -> impl Iterator<Item = NodeId> {
        self.predecessors
            .get_or_init(|| Adjacency::predecessors_of(self))
            .row(node.index())
            .iter()
            .copied()
            .map(NodeId::new)
    }
}

/// Post-dominance over a graph's real nodes.
///
/// Wraps the dominator tree of the reversed graph and keeps the virtual exit
/// out of every answer, so a caller never has to check for a node id one past
/// the end. When control can leave the function from a block without passing
/// through any other, that block simply has no immediate post-dominator -
/// see [`Self::leaves_function`].
#[derive(Debug, Clone)]
pub struct PostDominatorTree {
    /// Dominance over the reversed, exit-rooted graph.
    tree: DominatorTree,
    /// How many of its nodes are real.
    node_count: usize,
}

impl PostDominatorTree {
    /// The synthetic node standing for "control left the function".
    #[must_use]
    pub const fn virtual_exit(&self) -> NodeId {
        NodeId::new(self.node_count)
    }

    /// The number of real nodes.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    /// The nearest node that post-dominates `node`, if it is a real one.
    ///
    /// `None` when `node` is out of range or is the virtual exit, and when the
    /// nearest post-dominator is the virtual exit - that is, when control can
    /// leave the function from `node` without passing through any other block.
    /// This is the single guard that keeps the exit out of caller answers.
    #[must_use]
    pub fn immediate_post_dominator(&self, node: NodeId) -> Option<NodeId> {
        if node.index() >= self.node_count {
            return None;
        }
        let idom = self.tree.immediate_dominator(node)?;
        (idom.index() < self.node_count).then_some(idom)
    }

    /// Whether every path from `b` to the exit passes through `a`.
    #[must_use]
    pub fn post_dominates(&self, a: NodeId, b: NodeId) -> bool {
        a.index() < self.node_count && b.index() < self.node_count && self.tree.dominates(a, b)
    }

    /// [`Self::post_dominates`], excluding the reflexive case.
    #[must_use]
    pub fn strictly_post_dominates(&self, a: NodeId, b: NodeId) -> bool {
        a != b && self.post_dominates(a, b)
    }

    /// Whether control can leave the function from `node` without passing
    /// through any other block.
    #[must_use]
    pub fn leaves_function(&self, node: NodeId) -> bool {
        node.index() < self.node_count && self.immediate_post_dominator(node).is_none()
    }

    /// Every real node, for exhaustive assertions.
    #[cfg(test)]
    fn node_ids_for_test(&self) -> impl Iterator<Item = NodeId> {
        (0..self.node_count).map(NodeId::new)
    }

    /// The underlying tree over the reversed graph, virtual exit included.
    ///
    /// For callers that genuinely need the exit - a totality check, say.
    #[must_use]
    pub const fn as_dominator_tree(&self) -> &DominatorTree {
        &self.tree
    }
}

/// Control dependences over a graph's real nodes.
///
/// Carries exactly `node_count` rows, each the nodes controlling one,
/// ascending: as large as the dependences are, where a bit per node for
/// every node is the square of the graph.
#[derive(Debug, Clone)]
pub struct ControlDependences {
    /// One row per real node.
    rows: Vec<Vec<usize>>,
}

impl ControlDependences {
    /// The number of real nodes, which is also the number of rows.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.rows.len()
    }

    /// The nodes whose branch decides whether `node` executes, ascending.
    #[must_use]
    pub fn controllers(&self, node: NodeId) -> Option<&[usize]> {
        self.rows.get(node.index()).map(Vec::as_slice)
    }

    /// Whether `node`'s execution is decided by a branch in `on`.
    #[must_use]
    pub fn is_control_dependent(&self, node: NodeId, on: NodeId) -> bool {
        self.controllers(node)
            .is_some_and(|row| row.binary_search(&on.index()).is_ok())
    }

    /// Whether `node` is control dependent on itself.
    ///
    /// # Self-dependence
    ///
    /// This really happens, and it is not a defect. Under
    /// Ferrante-Ottenstein-Warren a loop header with a conditional exit lies in
    /// its own post-dominance frontier: the header's own branch decides whether
    /// the header runs again. A consumer that walks [`Self::controllers`] as a
    /// parent pointer into a chain of enclosing conditions will not terminate -
    /// use [`Self::strict_controllers`], which drops the self-edge.
    #[must_use]
    pub fn is_self_dependent(&self, node: NodeId) -> bool {
        self.is_control_dependent(node, node)
    }

    /// [`Self::controllers`] without the self-edge, so a walk terminates.
    pub fn strict_controllers(&self, node: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        self.controllers(node)
            .into_iter()
            .flatten()
            .copied()
            .map(NodeId::new)
            .filter(move |controller| *controller != node)
    }

    /// Every row, indexed by node.
    #[must_use]
    pub fn rows(&self) -> &[Vec<usize>] {
        &self.rows
    }
}

/// Computes the post-dominator tree of `graph`.
///
/// Reverses `graph` and computes dominance on the result. To get control
/// dependences as well, build a [`ReverseGraph`] once and call
/// [`ReverseGraph::control_dependences`], which returns both from a single
/// reversal.
///
/// # Arguments
///
/// * `graph` - The forward control-flow graph.
#[must_use]
pub fn compute_post_dominators<G: Successors>(graph: &G) -> PostDominatorTree {
    ReverseGraph::new(graph).post_dominators()
}

/// Computes the control dependences of `graph`, one row per node.
///
/// `result.controllers(n)` holds the nodes whose branch decides whether `n`
/// executes - the post-dominance frontier of `n`. A node with an empty row runs
/// whenever the function does. See
/// [`ControlDependences::is_self_dependent`] for why a node can appear in its
/// own row.
///
/// This discards the post-dominator tree it had to compute on the way. Call
/// [`ReverseGraph::control_dependences`] instead when you want both.
///
/// # Arguments
///
/// * `graph` - The forward control-flow graph.
#[must_use]
pub fn control_dependences<G: Successors>(graph: &G) -> ControlDependences {
    ReverseGraph::new(graph).control_dependences().1
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::graph::DirectedGraph;

    /// Builds a graph from an edge list over `n` nodes.
    fn graph(n: usize, edges: &[(usize, usize)]) -> DirectedGraph<'static, (), ()> {
        let mut g = DirectedGraph::new();
        let ids: Vec<NodeId> = (0..n).map(|_| g.add_node(())).collect();
        for (from, to) in edges {
            g.add_edge(ids[*from], ids[*to], ()).expect("edge");
        }
        g
    }

    /// A diamond: both arms are post-dominated by the join, and the branch is
    /// what decides whether either arm runs.
    #[test]
    fn diamond_post_dominates_at_the_join_and_makes_both_arms_control_dependent() {
        // 0 -> {1, 2} -> 3
        let g = graph(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]);
        let pd = compute_post_dominators(&g);
        // 3 post-dominates 0, 1 and 2; the arms post-dominate nothing but
        // themselves.
        assert!(pd.post_dominates(NodeId::new(3), NodeId::new(0)));
        assert!(pd.post_dominates(NodeId::new(3), NodeId::new(1)));
        assert!(!pd.post_dominates(NodeId::new(1), NodeId::new(0)));

        let cd = control_dependences(&g);
        assert!(
            cd.is_control_dependent(NodeId::new(1), NodeId::new(0)),
            "arm 1 is control dependent on the branch"
        );
        assert!(
            cd.is_control_dependent(NodeId::new(2), NodeId::new(0)),
            "arm 2 is control dependent on the branch"
        );
        assert!(
            cd.controllers(NodeId::new(3))
                .is_some_and(<[usize]>::is_empty),
            "the join runs whenever the function does: {:?}",
            cd.controllers(NodeId::new(3))
        );
    }

    /// Two returns. Post-dominance is undefined without a single sink, so the
    /// virtual exit is what makes this answerable at all.
    #[test]
    fn several_returns_share_the_virtual_exit() {
        // 0 -> {1, 2}, both terminal.
        let g = graph(3, &[(0, 1), (0, 2)]);
        let pd = compute_post_dominators(&g);
        // Neither return post-dominates the entry - the other path avoids it.
        assert!(!pd.post_dominates(NodeId::new(1), NodeId::new(0)));
        assert!(!pd.post_dominates(NodeId::new(2), NodeId::new(0)));
        // But the virtual exit does, which is the whole point of adding it --
        // and it is reachable only through the underlying tree, never as an
        // ordinary post-dominance answer.
        assert!(
            pd.as_dominator_tree()
                .dominates(pd.virtual_exit(), NodeId::new(0))
        );
        assert!(pd.leaves_function(NodeId::new(1)));
        assert!(pd.leaves_function(NodeId::new(2)));
    }

    /// A function that never returns still has to be analysable: an infinite
    /// loop reaches no sink, so nothing would post-dominate it.
    #[test]
    fn an_exit_less_loop_still_reaches_the_virtual_exit() {
        // 0 -> 1 -> 2 -> 1, with no way out.
        let g = graph(3, &[(0, 1), (1, 2), (2, 1)]);
        let pd = compute_post_dominators(&g);
        // Deliberately asked of the underlying tree: totality is a statement
        // about the virtual exit, which is exactly what `PostDominatorTree`
        // keeps out of ordinary answers.
        let exit = pd.virtual_exit();
        for node in 0..3 {
            assert!(
                pd.as_dominator_tree().dominates(exit, NodeId::new(node)),
                "node {node} is unreachable from the exit, so the tree is partial"
            );
        }
    }

    /// An exit-less region gets **one** edge from the virtual exit, not one per
    /// node inside it.
    ///
    /// `0 -> 1 -> 2 -> 1` has no sink at all, so the whole graph is stranded.
    /// Seeding per node makes nodes 0 and 1 both children of the virtual exit,
    /// which flattens the tree: node 1 stops post-dominating node 0 even though
    /// it is node 0's only successor, and node 1 is reported control dependent
    /// on a block with one unconditional successor and no branch - impossible
    /// under Ferrante-Ottenstein-Warren.
    #[test]
    fn an_exit_less_loop_gets_one_edge_for_the_whole_region() {
        let g = graph(3, &[(0, 1), (1, 2), (2, 1)]);
        let pd = compute_post_dominators(&g);

        assert!(
            pd.post_dominates(NodeId::new(1), NodeId::new(0)),
            "node 1 is node 0's only successor, so it post-dominates it"
        );
        assert!(
            !control_dependences(&g).is_control_dependent(NodeId::new(1), NodeId::new(0)),
            "node 0 has one unconditional successor; it decides nothing"
        );
    }

    /// The shape the structurer degrades on: a diamond whose join is followed
    /// by a loop that never exits. Per-node seeding gave all four nodes their
    /// own exit edge, so nothing post-dominated anything and the diamond lost
    /// its join.
    #[test]
    fn a_diamond_before_an_infinite_loop_still_finds_its_join() {
        // 0 -> {1, 2}; 1 -> 3; 2 -> 3; 3 -> 3.
        let g = graph(4, &[(0, 1), (0, 2), (1, 3), (2, 3), (3, 3)]);
        let reversed = ReverseGraph::new(&g);
        assert_eq!(
            reversed.exit_seeds(),
            &[NodeId::new(3)],
            "the self-loop is the one terminal component"
        );

        let pd = compute_post_dominators(&g);
        assert!(
            pd.post_dominates(NodeId::new(3), NodeId::new(0)),
            "block 3 is the join both arms reach"
        );
    }

    #[test]
    fn two_disjoint_exit_less_regions_get_one_edge_each() {
        // 0 -> {1, 3}; 1 <-> 2; 3 <-> 4. Two cycles, neither reaching a sink.
        let g = graph(5, &[(0, 1), (0, 3), (1, 2), (2, 1), (3, 4), (4, 3)]);
        let reversed = ReverseGraph::new(&g);
        assert_eq!(reversed.exit_seeds(), &[NodeId::new(1), NodeId::new(3)]);
    }

    /// The common case must be untouched, ordering included.
    #[test]
    fn a_returning_function_seeds_exactly_its_sinks() {
        let g = graph(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]);
        let reversed = ReverseGraph::new(&g);
        assert_eq!(
            reversed.exit_seeds(),
            &[NodeId::new(3)],
            "one sink, and it is the only seed"
        );

        let two_returns = graph(3, &[(0, 1), (0, 2)]);
        assert_eq!(
            ReverseGraph::new(&two_returns).exit_seeds(),
            &[NodeId::new(1), NodeId::new(2)]
        );
    }

    /// The seed set is a property of the graph, not of the order its edges
    /// happened to be added or of Tarjan's traversal.
    #[test]
    fn seeding_is_independent_of_edge_order() {
        let forward = graph(5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 2)]);
        let shuffled = graph(5, &[(4, 2), (2, 3), (0, 1), (3, 4), (1, 2)]);
        assert_eq!(
            ReverseGraph::new(&forward).exit_seeds(),
            ReverseGraph::new(&shuffled).exit_seeds()
        );
    }

    /// One seed for a 20 000-node chain ending in a self-loop.
    ///
    /// The seed count is what the cost scales on: an edge per seed leaves
    /// Lengauer-Tarjan with a root of that out-degree, so pinning it at 1 pins
    /// the shape of the work as well as the answer.
    #[test]
    fn a_long_chain_into_a_self_loop_is_seeded_once() {
        const NODES: usize = 20_000;
        let mut edges: Vec<(usize, usize)> = (0..NODES - 1).map(|i| (i, i + 1)).collect();
        edges.push((NODES - 1, NODES - 1));
        let g = graph(NODES, &edges);

        let reversed = ReverseGraph::new(&g);
        assert_eq!(reversed.exit_seeds().len(), 1);
        assert_eq!(reversed.real_node_count(), NODES);
    }

    /// An irreducible graph - two entries into one cycle - is not a shape any
    /// compiler in the corpus emits, and is exactly what hand-written or
    /// obfuscated code does. It must answer, not panic or diverge.
    #[test]
    fn an_irreducible_cycle_is_answered_rather_than_refused() {
        // 0 -> {1, 2}; 1 <-> 2; 2 -> 3.
        let g = graph(4, &[(0, 1), (0, 2), (1, 2), (2, 1), (2, 3)]);
        let pd = compute_post_dominators(&g);
        assert!(pd.post_dominates(NodeId::new(3), NodeId::new(0)));
        let cd = control_dependences(&g);
        assert_eq!(cd.node_count(), 4, "one row per node, and no more");
    }

    /// A single block is the degenerate case every caller hits on a leaf.
    #[test]
    fn a_single_block_post_dominates_only_itself() {
        let g = graph(1, &[]);
        let pd = compute_post_dominators(&g);
        assert!(
            pd.post_dominates(NodeId::new(0), NodeId::new(0)),
            "reflexive"
        );
        assert!(
            pd.leaves_function(NodeId::new(0)),
            "control leaves from the only block, so nothing else post-dominates it"
        );
        assert_eq!(pd.immediate_post_dominator(NodeId::new(0)), None);
        assert!(
            control_dependences(&g)
                .controllers(NodeId::new(0))
                .is_some_and(<[usize]>::is_empty)
        );
    }

    /// The virtual exit must not be reachable as an ordinary answer.
    ///
    /// Before the wrapper, two of the three in-crate call sites carried an
    /// `index() >= node_count()` check by hand and the third got away without
    /// one only by accident.
    #[test]
    fn the_virtual_exit_is_not_a_post_dominator_answer() {
        for g in [
            graph(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]),
            graph(3, &[(0, 1), (1, 2), (2, 1)]),
            graph(3, &[(0, 1), (0, 2)]),
        ] {
            let pd = compute_post_dominators(&g);
            let exit = pd.virtual_exit();
            for node in pd.node_ids_for_test() {
                assert_ne!(
                    pd.immediate_post_dominator(node),
                    Some(exit),
                    "the exit leaked out as an immediate post-dominator"
                );
                assert!(!pd.post_dominates(exit, node), "nor as a post-dominator");
                assert!(!pd.post_dominates(node, exit));
            }
            assert_eq!(pd.immediate_post_dominator(exit), None);
        }
    }

    /// Every row is one per node and at real-node width.
    ///
    /// Truncating the row *count* while leaving each row `node_count + 1` bits
    /// wide moves the hazard one level down instead of removing it: `BitSet`
    /// combinators assert equal width, so a wide row aborts against any
    /// real-node-width operand a caller brings.
    #[test]
    fn control_dependences_rows_are_one_per_node_at_real_width() {
        let g = graph(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]);
        let cd = control_dependences(&g);

        assert_eq!(cd.node_count(), 4);
        assert_eq!(cd.rows().len(), 4);
        for row in cd.rows() {
            assert!(
                row.iter().all(|controller| *controller < 4),
                "a row names the virtual exit: {row:?}"
            );
        }
    }

    /// Following immediate post-dominators from any real node reaches the exit
    /// in at most `node_count` steps - the totality the seeding rule buys.
    #[test]
    fn every_node_reaches_the_exit_through_its_post_dominators() {
        let g = graph(6, &[(0, 1), (1, 2), (2, 3), (3, 1), (1, 4), (4, 5), (5, 5)]);
        let pd = compute_post_dominators(&g);

        for start in 0..6 {
            let mut node = NodeId::new(start);
            let mut steps = 0;
            while let Some(next) = pd.immediate_post_dominator(node) {
                node = next;
                steps += 1;
                assert!(steps <= 6, "cycle in the post-dominator chain from {start}");
            }
        }
    }

    /// A loop whose body is conditional: the body is control dependent on the
    /// header, which is what a structurer reads to place the condition.
    #[test]
    fn a_loop_body_is_control_dependent_on_its_header() {
        // 0 -> 1; 1 -> {2, 3}; 2 -> 1 (latch); 3 terminal.
        let g = graph(4, &[(0, 1), (1, 2), (1, 3), (2, 1)]);
        let cd = control_dependences(&g);
        assert!(
            cd.is_control_dependent(NodeId::new(2), NodeId::new(1)),
            "the body depends on the header's test"
        );
        assert!(
            !cd.is_control_dependent(NodeId::new(0), NodeId::new(1)),
            "the entry does not depend on a later branch"
        );
        // Under Ferrante-Ottenstein-Warren the header lies in its own frontier:
        // its branch decides whether it runs again. A consumer walking the row
        // as a parent chain would not terminate, which is what
        // `strict_controllers` exists for.
        assert!(
            cd.is_self_dependent(NodeId::new(1)),
            "the header's own branch decides whether the header repeats"
        );
        assert!(
            !cd.strict_controllers(NodeId::new(1))
                .any(|controller| controller == NodeId::new(1)),
            "the strict walk drops the self-edge, so it terminates"
        );
    }

    /// A graph whose iterator reports each inspected edge independently of the algorithm.
    struct ProbeGraph {
        /// Original adjacency, including intentionally malformed successors.
        rows: Vec<Vec<NodeId>>,
        /// Actual successor items pulled from the borrowed graph.
        reads: Cell<usize>,
    }

    impl GraphBase for ProbeGraph {
        fn node_count(&self) -> usize {
            self.rows.len()
        }
        fn node_ids(&self) -> impl Iterator<Item = NodeId> {
            (0..self.rows.len()).map(NodeId::new)
        }
    }

    impl Successors for ProbeGraph {
        fn successors(&self, node: NodeId) -> impl Iterator<Item = NodeId> {
            self.rows
                .get(node.index())
                .into_iter()
                .flat_map(|row| row.iter())
                .copied()
                .inspect(|_| self.reads.set(self.reads.get().saturating_add(1)))
        }
    }

    /// Exhaustive three-node reachability independently specifies components and exit seeds.
    #[test]
    fn canonical_components_and_exit_seeds_match_exhaustive_reachability() {
        for mask in 0usize..512 {
            let mut rows = vec![Vec::new(); 3];
            let mut reach = [[false; 3]; 3];
            for (from, (row, reachable)) in rows.iter_mut().zip(reach.iter_mut()).enumerate() {
                reachable[from] = true;
                for (to, cell) in reachable.iter_mut().enumerate() {
                    if mask & (1 << (from * 3 + to)) != 0 {
                        row.push(NodeId::new(to));
                        *cell = true;
                    }
                }
                if let Some(first) = row.first().copied() {
                    row.push(first);
                }
                row.extend([NodeId::new(3), NodeId::new(usize::MAX)]);
            }
            for through in 0..3 {
                for from in 0..3 {
                    for to in 0..3 {
                        reach[from][to] |= reach[from][through] && reach[through][to];
                    }
                }
            }
            let graph = ProbeGraph {
                rows,
                reads: Cell::new(0),
            };
            let components = strongly_connected_components(&graph);
            assert_eq!(components.iter().map(Vec::len).sum::<usize>(), 3);
            for (from, forward) in reach.iter().enumerate() {
                for (to, backward) in reach.iter().enumerate() {
                    let together = components.iter().any(|component| {
                        component.contains(&NodeId::new(from))
                            && component.contains(&NodeId::new(to))
                    });
                    assert_eq!(
                        together,
                        forward[to] && backward[from],
                        "graph {mask}, {from}/{to}"
                    );
                }
            }
            let reverse = ReverseGraph::new(&graph);
            let expected: Vec<_> = (0..3)
                .filter(|from| {
                    (0..*from).all(|other| !(reach[*from][other] && reach[other][*from]))
                        && (0..3).all(|to| !reach[*from][to] || reach[to][*from])
                })
                .map(NodeId::new)
                .collect();
            assert_eq!(reverse.exit_seeds(), expected, "graph {mask}");
            for to in 0..3 {
                let expected: Vec<_> = (0..3)
                    .flat_map(|from| {
                        graph.rows[from]
                            .iter()
                            .filter(move |target| target.index() == to)
                            .map(move |_| NodeId::new(from))
                    })
                    .collect();
                assert_eq!(
                    reverse.successors(NodeId::new(to)).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }
}

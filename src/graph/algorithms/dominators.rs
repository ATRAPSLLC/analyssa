//! Dominator tree computation using the Lengauer-Tarjan algorithm.
//!
//! This module provides efficient dominator tree computation for rooted directed
//! graphs. The dominator tree is a fundamental data structure for:
//!
//! - SSA (Static Single Assignment) construction
//! - Loop detection and analysis
//! - Compiler optimizations
//! - Control flow analysis
//!
//! # Theory
//!
//! A node `d` **dominates** a node `n` if every path from the entry node to `n`
//! must pass through `d`. The **immediate dominator** of `n` (idom(n)) is the
//! unique node that strictly dominates `n` but does not strictly dominate any
//! other dominator of `n`.
//!
//! The dominator tree is formed by making each node's immediate dominator its
//! parent. The entry node is the root (it has no dominator).
//!
//! # Algorithm
//!
//! This implementation uses the Lengauer-Tarjan algorithm with path compression,
//! achieving O(V α(V)) time complexity where α is the inverse Ackermann function
//! (effectively constant for all practical inputs).
//!
//! The algorithm proceeds in four phases:
//!
//! 1. **DFS numbering**: Performs a depth-first search from the entry node,
//!    assigning each reachable node a DFS number (dfnum) and recording the
//!    parent in the DFS tree for each node.
//!
//! 2. **Semidominator computation**: For each node `w` in reverse DFS order,
//!    computes the semidominator `semi(w)` using the semidominator theorem.
//!    The semidominator is the node with minimum DFS number reachable from an
//!    ancestor of `w` via a single edge that bypasses tree edges.
//!
//! 3. **Implicit dominators**: Uses the link-eval data structure (a disjoint-set
//!    forest with path compression) to efficiently evaluate semidominator queries.
//!    For each node `v` in the bucket of its semidominator, determines whether
//!    `idom(v) = semi(v)` (immediate) or must be deferred.
//!
//! 4. **Explicit dominators**: Processes nodes in DFS order, resolving any deferred
//!    immediate dominators from phase 3 into their true values.
//!
//! The link-eval data structure provides the O(alpha(V)) factor through path
//! compression. The `compress` method uses an iterative approach to avoid stack
//! overflow on large graphs, instead of the traditional recursive path compression.

use std::{cmp::Reverse, collections::BinaryHeap, mem};

use crate::graph::{Adjacency, NodeId, Predecessors, Successors};

/// Result of dominator tree computation.
///
/// The dominator tree represents the dominance relationships in a control flow
/// graph. Each node (except the entry) has exactly one immediate dominator.
///
/// # Examples
///
/// ```rust
/// use analyssa::graph::{DirectedGraph, NodeId, algorithms::compute_dominators};
///
/// // Simple CFG: entry -> a -> b -> exit
/// let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
/// let entry = graph.add_node("entry");
/// let a = graph.add_node("a");
/// let b = graph.add_node("b");
/// let exit = graph.add_node("exit");
///
/// graph.add_edge(entry, a, ());
/// graph.add_edge(a, b, ());
/// graph.add_edge(b, exit, ());
///
/// let dom_tree = compute_dominators(&graph, entry);
///
/// // entry dominates everything
/// assert!(dom_tree.dominates(entry, exit));
/// // a is the immediate dominator of b
/// assert_eq!(dom_tree.immediate_dominator(b), Some(a));
/// ```
#[derive(Debug, Clone)]
pub struct DominatorTree {
    /// The entry (root) node of the dominator tree
    entry: NodeId,
    /// Immediate dominator for each node (indexed by node ID): `None` for the
    /// entry and for a node the entry does not reach, which have none.
    idom: Vec<Option<NodeId>>,
    /// Pre-computed children for each node: the row of node `i` lists the
    /// nodes whose immediate dominator is `i`, ascending.
    children: Adjacency<NodeId>,
    /// Number of nodes in the graph
    node_count: usize,
    /// DFS entry time of each node in the dominator tree, or [`Self::UNVISITED`]
    /// for nodes unreachable from the entry. Together with `tout` this turns
    /// [`DominatorTree::dominates`] into two integer comparisons; see
    /// [`crate::graph::algorithms::dominators::compute_dfs_intervals`].
    tin: Vec<usize>,
    /// DFS exit time of each node in the dominator tree, or [`Self::UNVISITED`]
    /// for nodes unreachable from the entry.
    tout: Vec<usize>,
}

impl DominatorTree {
    /// Returns the entry (root) node of the dominator tree.
    #[inline]
    pub fn entry(&self) -> NodeId {
        self.entry
    }

    /// Returns the immediate dominator of a node: `None` for the entry node,
    /// for a node the entry does not reach, and for an index out of bounds.
    ///
    /// The immediate dominator is the closest strict dominator of the node.
    #[inline]
    pub fn immediate_dominator(&self, node: NodeId) -> Option<NodeId> {
        self.idom.get(node.index()).copied().flatten()
    }

    /// Marks a node that the dominator-tree DFS never reached, i.e. one
    /// unreachable from the entry.
    const UNVISITED: usize = usize::MAX;

    /// Checks if node `a` dominates node `b`.
    ///
    /// A node dominates itself. The entry node dominates all reachable nodes.
    /// Returns `false` if `b` is unreachable from the entry node.
    ///
    /// # Complexity
    ///
    /// O(1) - two integer comparisons against the dominator tree's DFS
    /// intervals, which [`compute_dominators`] computes once at construction.
    ///
    /// Dominance is ancestry in the dominator tree, and in a DFS numbering `a`
    /// is an ancestor of `b` exactly when `a`'s interval encloses `b`'s. This
    /// used to walk the immediate-dominator chain from `b` to the entry, which
    /// is O(depth); loop detection calls it once per CFG edge, making back-edge
    /// discovery O(E × depth) - near-quadratic on the deep dominator trees that
    /// lifted native code produces, and measurably so (loop-forest construction
    /// grew ~O(n^1.7) in `benches/ssarepair.rs`).
    pub fn dominates(&self, a: NodeId, b: NodeId) -> bool {
        // Reflexive, and deliberately checked before any bounds test so the
        // out-of-bounds behaviour of the previous chain walk is preserved.
        if a == b {
            return true;
        }

        let (Some(&a_in), Some(&b_in)) = (self.tin.get(a.index()), self.tin.get(b.index())) else {
            return false;
        };
        // An unreachable node neither dominates nor is dominated.
        if a_in == Self::UNVISITED || b_in == Self::UNVISITED {
            return false;
        }
        let (Some(&a_out), Some(&b_out)) = (self.tout.get(a.index()), self.tout.get(b.index()))
        else {
            return false;
        };

        a_in <= b_in && b_out <= a_out
    }

    /// Whether the dominator-tree DFS reached `node` from the entry.
    ///
    /// This is the reachability the tree already knows: `compute_dominators`
    /// walks the graph from the entry, and a node it never reached is marked
    /// `UNVISITED`. Callers that need "is this block reachable" alongside a
    /// dominator tree should ask here rather than running a second BFS over the
    /// same graph - and, in particular, rather than inferring it from
    /// `dominates(entry, node)`, which is also `false` for the entry's own
    /// out-of-range neighbours.
    ///
    /// A node outside the tree's node count is not reachable.
    #[inline]
    #[must_use]
    pub fn is_reachable(&self, node: NodeId) -> bool {
        self.tin
            .get(node.index())
            .is_some_and(|&entered| entered != Self::UNVISITED)
    }

    /// Checks if node `a` strictly dominates node `b`.
    ///
    /// Strict dominance excludes self-dominance: a strictly dominates b iff
    /// a dominates b and a ≠ b.
    #[inline]
    pub fn strictly_dominates(&self, a: NodeId, b: NodeId) -> bool {
        a != b && self.dominates(a, b)
    }

    /// Returns an iterator over all dominators of a node, from the node itself
    /// up to (and including) the entry node.
    ///
    /// A node unreachable from the entry has no dominators, so the iterator
    /// yields only that node itself. It never yields the tree's internal
    /// sentinel, which would be a `NodeId` indexing nothing.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use analyssa::graph::{DirectedGraph, NodeId, algorithms::compute_dominators};
    ///
    /// let mut graph: DirectedGraph<(), ()> = DirectedGraph::new();
    /// let entry = graph.add_node(());
    /// let a = graph.add_node(());
    /// let b = graph.add_node(());
    /// graph.add_edge(entry, a, ());
    /// graph.add_edge(a, b, ());
    ///
    /// let dom_tree = compute_dominators(&graph, entry);
    /// let dominators: Vec<NodeId> = dom_tree.dominators(b).collect();
    /// // b is dominated by b, a, and entry
    /// assert_eq!(dominators, vec![b, a, entry]);
    /// ```
    pub fn dominators(&self, node: NodeId) -> DominatorIterator<'_> {
        DominatorIterator {
            tree: self,
            current: Some(node),
        }
    }

    /// The nearest node dominating both `a` and `b`: one of them where it
    /// dominates the other. `None` where either is unreachable from the
    /// entry.
    ///
    /// Walks `a`'s dominators up from `a`, asking each whether it dominates
    /// `b`, which [`Self::dominates`] answers in O(1): O(depth of `a`).
    #[must_use]
    pub fn nearest_common_dominator(&self, a: NodeId, b: NodeId) -> Option<NodeId> {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return None;
        }
        self.dominators(a).find(|&above| self.dominates(above, b))
    }

    /// Returns the depth of a node in the dominator tree.
    ///
    /// The entry node has depth 0. Returns 0 for nodes whose index is out of
    /// bounds or that are unreachable from the entry.
    pub fn depth(&self, node: NodeId) -> usize {
        let mut depth: usize = 0;
        let mut current = node;
        while let Some(idom) = self.immediate_dominator(current) {
            current = idom;
            depth = depth.saturating_add(1);
        }
        if current == self.entry { depth } else { 0 }
    }

    /// Returns all children of a node in the dominator tree.
    ///
    /// Children are nodes whose immediate dominator is the given node.
    ///
    /// # Complexity
    ///
    /// O(1) - children are pre-computed during dominator tree construction.
    pub fn children(&self, node: NodeId) -> &[NodeId] {
        self.children.row(node.index())
    }

    /// Returns the number of nodes in the dominator tree.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.node_count
    }
}

/// Iterator over dominators of a node, from the node up to the entry.
pub struct DominatorIterator<'a> {
    /// Reference to the dominator tree being iterated
    tree: &'a DominatorTree,
    /// Current node in the iteration; `None` when all dominators have been yielded
    current: Option<NodeId>,
}

impl Iterator for DominatorIterator<'_> {
    type Item = NodeId;

    /// Yields the current node, then advances to its immediate dominator.
    ///
    /// The walk climbs immediate-dominator pointers until it yields the entry,
    /// which has none; a node unreachable from the entry has none either, so
    /// the iterator ends after the node itself.
    fn next(&mut self) -> Option<Self::Item> {
        let current = self.current?;

        self.current = self.tree.immediate_dominator(current);
        Some(current)
    }
}

/// Regions of a dominator tree, each the nodes one node dominates, each with
/// a value: which region's value a node takes, the first given among those
/// holding it.
///
/// Built once from the regions, a node's answer is a search, however many
/// regions there are and however deeply they nest: the regions are the
/// dominator tree's subtrees, which are ranges of its entry times
/// ([`DominatorTree::dominates`]), cut once into the pieces between their
/// ends, each piece holding the first region's value that covers it.
#[derive(Debug, Clone)]
pub struct DominatedRegions<'t, V> {
    /// Where each piece starts, as an entry time, in order.
    starts: Vec<usize>,
    /// The value each piece holds: the index into [`Self::values`] of the
    /// first region covering it, `None` where no region does.
    pieces: Vec<Option<usize>>,
    /// The regions' values, in the order the regions were given.
    values: Vec<V>,
    /// The tree, whose entry times place a node.
    tree: &'t DominatorTree,
}

impl<'t, V> DominatedRegions<'t, V> {
    /// Collects `regions`, each a node and the value the nodes it dominates
    /// take, the first given winning where two hold a node.
    ///
    /// A region whose node the tree does not reach holds nothing.
    ///
    /// # Arguments
    ///
    /// * `tree` - The dominator tree the regions are subtrees of.
    /// * `regions` - Each region's dominating node and its value, in the
    ///   order that decides a node two regions hold.
    #[must_use]
    pub fn new(tree: &'t DominatorTree, regions: impl IntoIterator<Item = (NodeId, V)>) -> Self {
        let mut values = Vec::new();
        // Each region as the entry times it covers, inclusive, and its rank.
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        for (node, value) in regions {
            let rank = values.len();
            values.push(value);
            if let (Some(&start), Some(&end)) =
                (tree.tin.get(node.index()), tree.tout.get(node.index()))
                && start != DominatorTree::UNVISITED
            {
                spans.push((start, end, rank));
            }
        }
        // The pieces: cut at every region's start and just past its end.
        let mut starts: Vec<usize> = spans
            .iter()
            .flat_map(|&(start, end, _)| [start, end.saturating_add(1)])
            .collect();
        starts.sort_unstable();
        starts.dedup();
        // Swept in order: a region enters at its start, and leaves once a
        // piece starts past its end; the first-ranked region still in holds
        // the piece.
        spans.sort_unstable();
        let mut entering = spans.iter().peekable();
        let mut held: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
        let pieces = starts
            .iter()
            .map(|&piece| {
                while let Some(&&(start, end, rank)) = entering.peek() {
                    if start > piece {
                        break;
                    }
                    held.push(Reverse((rank, end)));
                    entering.next();
                }
                while held.peek().is_some_and(|Reverse((_, end))| *end < piece) {
                    held.pop();
                }
                held.peek().map(|Reverse((rank, _))| *rank)
            })
            .collect();
        Self {
            starts,
            pieces,
            values,
            tree,
        }
    }

    /// Returns the value of the first region holding `node`, `None` where no
    /// region holds it.
    #[must_use]
    pub fn at(&self, node: NodeId) -> Option<&V> {
        let &time = self.tree.tin.get(node.index())?;
        if time == DominatorTree::UNVISITED {
            return None;
        }
        let piece = self
            .starts
            .partition_point(|&start| start <= time)
            .checked_sub(1)?;
        let rank = (*self.pieces.get(piece)?)?;
        self.values.get(rank)
    }
}

/// Computes the dominator tree of `graph` from `entry` using the Lengauer-Tarjan algorithm.
///
/// This algorithm efficiently computes the immediate dominator for every node
/// reachable from the entry node.
///
/// # Arguments
///
/// * `graph` - The graph to analyze.
/// * `entry` - The entry node, the root of the tree.
///
/// # Returns
///
/// A `DominatorTree` containing the dominator relationships.
///
/// # Complexity
///
/// - Time: O(V α(V)) where α is the inverse Ackermann function
/// - Space: O(V)
///
/// # Algorithm Overview
///
/// The Lengauer-Tarjan algorithm works in several phases:
///
/// 1. **DFS numbering**: Assign DFS numbers to nodes and compute the DFS tree
/// 2. **Semidominators**: Compute semidominators using the Semidominator Theorem
/// 3. **Implicit idom**: Compute implicit immediate dominators
/// 4. **Explicit idom**: Convert implicit to explicit immediate dominators
///
/// # Examples
///
/// ```rust
/// use analyssa::graph::{DirectedGraph, NodeId, algorithms::compute_dominators};
///
/// // Diamond CFG:
/// //      entry
/// //      /   \
/// //     a     b
/// //      \   /
/// //       exit
/// let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
/// let entry = graph.add_node("entry");
/// let a = graph.add_node("a");
/// let b = graph.add_node("b");
/// let exit = graph.add_node("exit");
///
/// graph.add_edge(entry, a, ());
/// graph.add_edge(entry, b, ());
/// graph.add_edge(a, exit, ());
/// graph.add_edge(b, exit, ());
///
/// let dom_tree = compute_dominators(&graph, entry);
///
/// // Entry dominates all nodes
/// assert!(dom_tree.dominates(entry, a));
/// assert!(dom_tree.dominates(entry, b));
/// assert!(dom_tree.dominates(entry, exit));
///
/// // a and b don't dominate exit (there are alternative paths)
/// assert!(!dom_tree.strictly_dominates(a, exit));
/// assert!(!dom_tree.strictly_dominates(b, exit));
///
/// // exit's immediate dominator is entry (not a or b)
/// assert_eq!(dom_tree.immediate_dominator(exit), Some(entry));
/// ```
pub fn compute_dominators<G>(graph: &G, entry: NodeId) -> DominatorTree
where
    G: Successors,
{
    let node_count = graph.node_count();

    if node_count == 0 {
        return DominatorTree {
            entry,
            idom: Vec::new(),
            children: Adjacency::default(),
            node_count: 0,
            tin: Vec::new(),
            tout: Vec::new(),
        };
    }
    let predecessors = Adjacency::predecessors_of(graph);
    let mut lt = LengauerTarjan::new(node_count, entry);
    lt.compute(graph, &predecessors);
    // Each node under its immediate dominator, ascending, in one buffer.
    let children = Adjacency::from_walk(node_count, entry, |visit| {
        for (index, parent) in lt.idom.iter().enumerate() {
            if index != entry.index() {
                visit(parent.index(), NodeId::new(index));
            }
        }
    });
    let (tin, tout) = compute_dfs_intervals(entry, &children, node_count);
    // The algorithm's sentinel for a node it never reached stays inside it:
    // the tree states "no immediate dominator" for such a node, as for the
    // entry.
    let idom = lt
        .idom
        .iter()
        .enumerate()
        .map(|(index, parent)| {
            let reached = tin
                .get(index)
                .is_some_and(|time| *time != DominatorTree::UNVISITED);
            (index != entry.index() && reached && parent.index() < node_count).then_some(*parent)
        })
        .collect();
    DominatorTree {
        entry,
        idom,
        children,
        node_count,
        tin,
        tout,
    }
}

/// Assigns each node its DFS entry and exit time in the dominator tree.
///
/// The pair `(tin, tout)` is what makes [`DominatorTree::dominates`] O(1): `a`
/// dominates `b` exactly when `a` is an ancestor of `b` in this tree, and in a
/// DFS numbering that is `tin[a] <= tin[b] && tout[b] <= tout[a]`.
///
/// Nodes unreachable from `entry` keep [`DominatorTree::UNVISITED`] in both
/// arrays, which `dominates` rejects.
///
/// The traversal uses an explicit stack rather than recursion: a lifted
/// function can have tens of thousands of blocks in one dominator chain, which
/// would overflow the native stack. Nodes are marked on entry, so a malformed
/// `children` array containing a self-edge or cycle terminates rather than
/// looping forever.
///
/// # Arguments
///
/// * `entry` - Root of the dominator tree, where the DFS begins.
/// * `children` - Dominator-tree children indexed by node id, as built by
///   [`compute_dominators`].
/// * `node_count` - Node count of the graph; sizes both output arrays.
///
/// # Returns
///
/// The parallel `(tin, tout)` arrays: DFS entry and exit times indexed by node
/// id, with [`DominatorTree::UNVISITED`] left in place for unreachable nodes.
fn compute_dfs_intervals(
    entry: NodeId,
    children: &Adjacency<NodeId>,
    node_count: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut tin = vec![DominatorTree::UNVISITED; node_count];
    let mut tout = vec![DominatorTree::UNVISITED; node_count];
    if entry.index() >= node_count {
        return (tin, tout);
    }

    let mut timer: usize = 0;
    if let Some(slot) = tin.get_mut(entry.index()) {
        *slot = timer;
    }
    timer = timer.saturating_add(1);

    // (node, index of the next child to descend into)
    let mut stack = Vec::new();
    stack.push((entry, 0usize));
    while let Some(&(node, next_child)) = stack.last() {
        let kids = children.row(node.index());
        if let Some(&child) = kids.get(next_child) {
            if let Some(top) = stack.last_mut() {
                top.1 = next_child.saturating_add(1);
            }
            if tin.get(child.index()).copied() == Some(DominatorTree::UNVISITED) {
                if let Some(slot) = tin.get_mut(child.index()) {
                    *slot = timer;
                }
                timer = timer.saturating_add(1);
                stack.push((child, 0));
            }
        } else {
            if let Some(slot) = tout.get_mut(node.index()) {
                *slot = timer;
            }
            timer = timer.saturating_add(1);
            stack.pop();
        }
    }

    (tin, tout)
}

/// Internal state for the Lengauer-Tarjan algorithm.
struct LengauerTarjan {
    /// Entry node
    entry: NodeId,
    /// DFS number for each node (0 = not visited)
    dfnum: Vec<usize>,
    /// Node with each DFS number (inverse of dfnum)
    vertex: Vec<NodeId>,
    /// Parent in DFS tree
    parent: Vec<NodeId>,
    /// Semidominator (by DFS number, stored as node ID)
    semi: Vec<NodeId>,
    /// Immediate dominator (final result)
    idom: Vec<NodeId>,
    /// Ancestor in the forest for link-eval
    ancestor: Vec<NodeId>,
    /// Best node on path to ancestor (for path compression)
    best: Vec<NodeId>,
    /// The first node of each node's bucket (the nodes whose semidominator
    /// it is), the sentinel for an empty one.
    bucket: Vec<NodeId>,
    /// The node after each node in the bucket it is in, the sentinel for the
    /// last: a node is in one bucket at a time, so one link each holds every
    /// bucket.
    bucket_next: Vec<NodeId>,
    /// The forest path [`Self::compress`] walks, kept between calls.
    path: Vec<NodeId>,
    /// Current DFS counter
    dfs_counter: usize,
}

impl LengauerTarjan {
    /// Sentinel NodeId representing "uninitialized" or "out-of-graph" values.
    #[inline]
    fn sentinel() -> NodeId {
        NodeId::new(usize::MAX)
    }

    /// Reads `slice[i]`, falling back to the sentinel for an out-of-range index.
    #[inline]
    fn get_node(slice: &[NodeId], i: usize) -> NodeId {
        slice.get(i).copied().unwrap_or(Self::sentinel())
    }

    /// Reads the DFS number of `n`, or 0 (the "unvisited" marker) when out of range.
    #[inline]
    fn get_dfnum(&self, n: NodeId) -> usize {
        self.dfnum.get(n.index()).copied().unwrap_or(0)
    }

    /// Writes `value` into `slice[i]`, silently ignoring an out-of-range index.
    #[inline]
    fn set_node(slice: &mut [NodeId], i: usize, value: NodeId) {
        if let Some(slot) = slice.get_mut(i) {
            *slot = value;
        }
    }

    /// Allocates the Lengauer-Tarjan working state for an `n`-node graph.
    ///
    /// Every array is sized to `n` so node ids index directly. `semi` and `best`
    /// start at the identity (each node is its own semidominator and its own
    /// best-on-path until link-eval refines them); `dfnum` starts at 0 to mark
    /// every node unvisited; and `vertex`, `parent`, `idom`, and `ancestor` start
    /// at the sentinel so an unset entry is distinguishable from a real node id.
    ///
    /// # Arguments
    ///
    /// * `n` - Node count of the graph, sizing every working array.
    /// * `entry` - The root node the DFS and dominance computation start from.
    ///
    /// # Returns
    ///
    /// Freshly initialized solver state ready for [`LengauerTarjan::compute`].
    fn new(n: usize, entry: NodeId) -> Self {
        let sentinel = NodeId::new(usize::MAX);
        Self {
            entry,
            dfnum: vec![0; n],
            vertex: vec![sentinel; n],
            parent: vec![sentinel; n],
            semi: (0..n).map(NodeId::new).collect::<Vec<_>>(),
            idom: vec![sentinel; n],
            ancestor: vec![sentinel; n],
            best: (0..n).map(NodeId::new).collect::<Vec<_>>(),
            bucket: vec![sentinel; n],
            bucket_next: vec![sentinel; n],
            path: Vec::new(),
            dfs_counter: 0,
        }
    }

    /// Runs the four phases of Lengauer-Tarjan, leaving the immediate dominator
    /// of every reachable node in `self.idom`.
    ///
    /// Phase 1 numbers nodes by DFS. Phase 2 walks nodes in reverse DFS order and
    /// computes each `w`'s semidominator from its predecessors via the link-eval
    /// forest, dropping `w` into the bucket of that semidominator. Phase 3, still
    /// in the same reverse pass, drains the bucket of `parent(w)`: a bucket node
    /// `v` whose evaluated semidominator equals its own semidominator gets its
    /// final idom immediately, otherwise idom is left pointing at the evaluated
    /// node `u` as a deferral. Phase 4 sweeps forward in DFS order and resolves
    /// every deferred idom by following `u` to `idom(u)`, which is now known.
    /// Finally the entry is set to dominate itself.
    ///
    /// Interleaving phases 2 and 3 in one reverse pass is what keeps the link-eval
    /// forest consistent: `w` is linked into the forest only after its own
    /// semidominator is fixed, so evaluating its parent's bucket sees the correct
    /// minima.
    ///
    /// # Arguments
    ///
    /// * `graph` - The graph whose dominators are being computed.
    /// * `predecessors` - Pre-computed predecessor lists indexed by node id, as
    ///   produced by [`Adjacency::predecessors_of`].
    fn compute<G: Successors>(&mut self, graph: &G, predecessors: &Adjacency) {
        // Phase 1: DFS numbering
        self.dfs(graph, self.entry);

        // Process nodes in reverse DFS order (excluding entry)
        for i in (1..self.dfs_counter).rev() {
            let w = Self::get_node(&self.vertex, i);
            let parent_w = Self::get_node(&self.parent, w.index());

            // Phase 2: Compute semidominators
            // semi(w) = min { v : v -> w is a CFG edge and dfnum(v) < dfnum(w) } ∪
            //           { semi(u) : u -> w via tree edges where dfnum(u) > dfnum(w) }
            for &v in predecessors.row(w.index()) {
                let v = NodeId::new(v);
                if self.get_dfnum(v) == 0 {
                    // v is unreachable from entry, skip
                    continue;
                }
                let u = self.eval(v);
                let semi_u = Self::get_node(&self.semi, u.index());
                let semi_w = Self::get_node(&self.semi, w.index());
                if self.get_dfnum(semi_u) < self.get_dfnum(semi_w) {
                    Self::set_node(&mut self.semi, w.index(), semi_u);
                }
            }

            // Add w to bucket of its semidominator
            let semi_w = Self::get_node(&self.semi, w.index());
            let first = Self::get_node(&self.bucket, semi_w.index());
            Self::set_node(&mut self.bucket_next, w.index(), first);
            Self::set_node(&mut self.bucket, semi_w.index(), w);

            // Link w into the forest
            self.link(parent_w, w);

            // Phase 3: Implicitly compute immediate dominators
            // Process bucket of parent(w)
            // Emptied as it is taken: each node in it is decided on its own.
            let mut next = Self::get_node(&self.bucket, parent_w.index());
            Self::set_node(&mut self.bucket, parent_w.index(), Self::sentinel());
            while next != Self::sentinel() {
                let v = next;
                next = Self::get_node(&self.bucket_next, v.index());
                let u = self.eval(v);
                let semi_u = Self::get_node(&self.semi, u.index());
                let semi_v = Self::get_node(&self.semi, v.index());
                if semi_u == semi_v {
                    // idom(v) = semi(v) = parent(w)
                    Self::set_node(&mut self.idom, v.index(), parent_w);
                } else {
                    // idom(v) = idom(u) (will be computed later)
                    Self::set_node(&mut self.idom, v.index(), u);
                }
            }
        }

        // Phase 4: Explicitly compute immediate dominators
        for i in 1..self.dfs_counter {
            let w = Self::get_node(&self.vertex, i);
            let idom_w = Self::get_node(&self.idom, w.index());
            let semi_w = Self::get_node(&self.semi, w.index());
            if idom_w != semi_w {
                let idom_idom = Self::get_node(&self.idom, idom_w.index());
                Self::set_node(&mut self.idom, w.index(), idom_idom);
            }
        }

        // Entry node dominates itself
        Self::set_node(&mut self.idom, self.entry.index(), self.entry);
    }

    /// DFS traversal to assign DFS numbers and build the DFS tree.
    ///
    /// Numbers reachable nodes 1, 2, 3, ... in visitation order into `dfnum`,
    /// records the inverse mapping in `vertex`, and stores each node's DFS-tree
    /// parent in `parent`. The traversal is an explicit stack rather than
    /// recursion so a CFG with a very deep spanning tree cannot overflow the
    /// native stack; a node is claimed the first time it is popped (guarded by
    /// its still-zero `dfnum`), so revisits pushed by other predecessors are
    /// skipped.
    ///
    /// # Arguments
    ///
    /// * `graph` - The graph to traverse.
    /// * `start` - Node to root the search at (the entry).
    fn dfs<G: Successors>(&mut self, graph: &G, start: NodeId) {
        let mut stack = vec![start];
        while let Some(node) = stack.pop() {
            let idx = node.index();

            if self.dfnum.get(idx).copied().unwrap_or(0) != 0 {
                continue;
            }

            self.dfs_counter = self.dfs_counter.saturating_add(1);
            if let Some(slot) = self.dfnum.get_mut(idx) {
                *slot = self.dfs_counter;
            }
            // dfs_counter is at least 1 here, so subtracting 1 is safe.
            let vertex_idx = self.dfs_counter.saturating_sub(1);
            Self::set_node(&mut self.vertex, vertex_idx, node);

            for succ in graph.successors(node) {
                if self.get_dfnum(succ) == 0 {
                    Self::set_node(&mut self.parent, succ.index(), node);
                    stack.push(succ);
                }
            }
        }
    }

    /// Link v as a child of w in the spanning forest.
    fn link(&mut self, w: NodeId, v: NodeId) {
        Self::set_node(&mut self.ancestor, v.index(), w);
    }

    /// Evaluate: find the node with minimum semidominator on the path to the root.
    ///
    /// This is the query half of the link-eval structure. A node not yet linked
    /// into the forest (ancestor is the sentinel) is its own answer; otherwise
    /// [`LengauerTarjan::compress`] flattens the ancestor path and refreshes
    /// `best`, and the compressed `best[v]` is the node carrying the minimum
    /// semidominator on the path from `v` up to the forest root.
    ///
    /// # Arguments
    ///
    /// * `v` - Node to evaluate.
    ///
    /// # Returns
    ///
    /// The node with the minimum-DFS-number semidominator on `v`'s path to the
    /// root, or `v` itself when `v` is not yet linked.
    fn eval(&mut self, v: NodeId) -> NodeId {
        let sentinel = Self::sentinel();
        if Self::get_node(&self.ancestor, v.index()) == sentinel {
            return v;
        }
        self.compress(v);
        Self::get_node(&self.best, v.index())
    }

    /// Path compression for the forest (iterative).
    ///
    /// Collects the ancestor chain from `v` up to the forest root, then walks
    /// back down to update `best` and `ancestor` for every node on the path.
    /// This avoids O(V) recursion depth that can overflow the stack on large
    /// CFF-obfuscated CFGs (500+ blocks).
    fn compress(&mut self, v: NodeId) {
        let sentinel = Self::sentinel();

        // Phase 1: collect the path from v upward until we reach a node
        // whose ancestor is the forest root (ancestor == sentinel).
        let mut path = mem::take(&mut self.path);
        path.clear();
        let mut u = v;
        loop {
            let anc_u = Self::get_node(&self.ancestor, u.index());
            let anc_anc_u = Self::get_node(&self.ancestor, anc_u.index());
            if anc_anc_u == sentinel {
                break;
            }
            path.push(u);
            u = anc_u;
        }

        // Phase 2: walk the path in reverse (top-down) to propagate best
        // values and flatten ancestor pointers - same semantics as the
        // recursive version's post-order updates.
        for &node in path.iter().rev() {
            let ancestor_node = Self::get_node(&self.ancestor, node.index());
            let best_ancestor = Self::get_node(&self.best, ancestor_node.index());
            let best_node = Self::get_node(&self.best, node.index());

            let semi_ba = Self::get_node(&self.semi, best_ancestor.index());
            let semi_bn = Self::get_node(&self.semi, best_node.index());
            if self.get_dfnum(semi_ba) < self.get_dfnum(semi_bn) {
                Self::set_node(&mut self.best, node.index(), best_ancestor);
            }

            let new_anc = Self::get_node(&self.ancestor, ancestor_node.index());
            Self::set_node(&mut self.ancestor, node.index(), new_anc);
        }
        self.path = path;
    }
}

/// The dominance frontier of every node of a graph: for each, the nodes
/// where a path from a node it dominates meets one it does not, ascending,
/// each once.
///
/// As large as the frontiers are: a row per node and an entry per member,
/// where a bit per node for every node is the square of the graph however
/// little the frontiers hold.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DominanceFrontiers {
    /// Each node's frontier, ascending.
    rows: Vec<Vec<usize>>,
}

impl DominanceFrontiers {
    /// The frontier of `node`, ascending: empty for a node with none, or
    /// one the graph does not have.
    #[must_use]
    pub fn of(&self, node: usize) -> &[usize] {
        self.rows.get(node).map_or(&[], Vec::as_slice)
    }

    /// Whether `member` is in the frontier of `node`.
    #[must_use]
    pub fn contains(&self, node: usize, member: usize) -> bool {
        self.of(node).binary_search(&member).is_ok()
    }

    /// How many nodes the graph has, each with a row.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.rows.len()
    }

    /// The frontiers `rows` state, one per node, each put in ascending order
    /// and its repeats dropped: the frontiers of several trees over one graph
    /// merged, each node's from the tree it lies in.
    #[must_use]
    pub fn from_rows(mut rows: Vec<Vec<usize>>) -> Self {
        for row in &mut rows {
            row.sort_unstable();
            row.dedup();
        }
        Self { rows }
    }
}

/// Computes dominance frontiers for all nodes.
///
/// The dominance frontier of a node `n` is the set of all nodes `m` such that:
/// - `n` dominates a predecessor of `m`, but
/// - `n` does not strictly dominate `m`
///
/// Dominance frontiers are essential for placing φ-functions in SSA construction.
///
/// The tree's entry is entered from outside the graph as well as by its
/// predecessors: an edge back to it makes it a join of the two, in the
/// frontier of every node from that edge's source up to and including the
/// entry, which dominates the source and does not strictly dominate itself.
///
/// # Arguments
///
/// * `graph` - The control flow graph.
/// * `dom_tree` - The precomputed dominator tree.
///
/// # Returns
///
/// Each node's frontier ([`DominanceFrontiers`]).
///
/// # Complexity
///
/// - Time: Θ(V + E + Σ|DF(v)|). The runner walk visits one node per frontier
///   membership it records, so the total is the summed frontier size, not
///   `O(V + E)` - a spine `b1→b2→…→bn` where every `bi` also branches to one
///   common join is Θ(V²).
/// - Space: Θ(V + Σ|DF(v)|): an entry per membership.
///
/// # Examples
///
/// ```rust
/// use analyssa::graph::{DirectedGraph, NodeId, algorithms::{compute_dominators, compute_dominance_frontiers}};
///
/// // Diamond CFG with join point
/// let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
/// let entry = graph.add_node("entry");
/// let left = graph.add_node("left");
/// let right = graph.add_node("right");
/// let join = graph.add_node("join");
///
/// graph.add_edge(entry, left, ());
/// graph.add_edge(entry, right, ());
/// graph.add_edge(left, join, ());
/// graph.add_edge(right, join, ());
///
/// let dom_tree = compute_dominators(&graph, entry);
/// let frontiers = compute_dominance_frontiers(&graph, &dom_tree);
///
/// // The dominance frontier of 'left' includes 'join' (where paths merge)
/// assert!(frontiers.contains(left.index(), join.index()));
/// // The dominance frontier of 'right' includes 'join'
/// assert!(frontiers.contains(right.index(), join.index()));
/// ```
pub fn compute_dominance_frontiers<G>(graph: &G, dom_tree: &DominatorTree) -> DominanceFrontiers
where
    G: Predecessors,
{
    let n = graph.node_count();
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];

    // For each join point - a node with several predecessors, or the entry
    // with any, entered from outside too - walk up the dominator tree from
    // each predecessor.
    for node_idx in 0..n {
        let node = NodeId::new(node_idx);
        let joining = if node == dom_tree.entry() { 1 } else { 2 };
        if graph.predecessors(node).take(joining).count() < joining {
            continue;
        }

        // A block the entry does not reach is in no frontier, and contributes
        // none: no path from the entry runs through it.
        if !dom_tree.is_reachable(node) {
            continue;
        }

        // For each predecessor, walk up its dominators until we reach idom(node)
        let idom_node = dom_tree.immediate_dominator(node);

        for pred in graph
            .predecessors(node)
            .filter(|pred| dom_tree.is_reachable(*pred))
        {
            let mut runner = Some(pred);
            while let Some(at) = runner.filter(|at| Some(*at) != idom_node) {
                if let Some(row) = rows.get_mut(at.index()) {
                    row.push(node.index());
                }
                runner = dom_tree.immediate_dominator(at);
            }
        }
    }
    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
    }

    DominanceFrontiers { rows }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, collections::BTreeSet};

    use crate::{
        analysis::cfg::SsaCfg,
        graph::{
            Adjacency, DirectedGraph, GraphBase, NodeId, Successors,
            algorithms::dominators::{
                DominatedRegions, DominatorTree, LengauerTarjan, compute_dominance_frontiers,
                compute_dominators,
            },
        },
        ir::{SsaFunction, SsaVarId, block::SsaBlock, instruction::SsaInstruction, ops::SsaOp},
        testing::MockTarget,
    };

    /// A single-instruction block, for edge-shape fixtures.
    fn block(id: usize, op: SsaOp<MockTarget>) -> SsaBlock<MockTarget> {
        let mut block = SsaBlock::new(id);
        block.add_instruction(SsaInstruction::synthetic(op));
        block
    }

    /// The dominance test exactly as it was implemented before DFS intervals:
    /// walk the immediate-dominator chain from `b` up to the entry.
    ///
    /// Kept verbatim as the oracle for
    /// `dfs_interval_dominance_matches_chain_walk`. The replacement is an
    /// asymptotic change to a predicate that five analyses and the verifier
    /// depend on, so "the existing tests still pass" is too weak a claim -
    /// equivalence is checked over every node pair of every graph below,
    /// including the out-of-bounds and unreachable arguments the original had
    /// specific behaviour for.
    fn dominates_by_chain_walk(tree: &DominatorTree, a: NodeId, b: NodeId) -> bool {
        if a == b {
            return true;
        }
        if b.index() >= tree.node_count {
            return false;
        }
        let mut current = b;
        while current != tree.entry {
            let Some(idom) = tree.idom.get(current.index()).copied().flatten() else {
                return false;
            };
            if idom == a {
                return true;
            }
            if idom == current {
                return false;
            }
            current = idom;
        }
        a == tree.entry
    }

    /// One dominance test case: a label, a node count, and an edge list.
    type DominanceCase = (&'static str, usize, Vec<(usize, usize)>);

    /// Builds a graph from an edge list over `node_count` nodes.
    fn graph_from(node_count: usize, edges: &[(usize, usize)]) -> DirectedGraph<'static, (), ()> {
        let mut graph: DirectedGraph<'static, (), ()> = DirectedGraph::new();
        for _ in 0..node_count {
            graph.add_node(());
        }
        for &(from, to) in edges {
            let _ = graph.add_edge(NodeId::new(from), NodeId::new(to), ());
        }
        graph
    }

    /// A deterministic LCG, so the generated cases are reproducible across runs.
    fn next_rand(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    /// An unreachable node has no immediate dominator, and the tree stores an
    /// internal sentinel there. Walking the chain must stop rather than hand the
    /// caller a `NodeId` that indexes nothing - `dominates` already tests for
    /// the sentinel instead of trusting it.
    #[test]
    fn dominators_of_an_unreachable_node_yield_only_itself() {
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let reachable = graph.add_node("reachable");
        let orphan = graph.add_node("orphan");
        let _ = graph.add_edge(entry, reachable, ());

        let tree = compute_dominators(&graph, entry);

        let chain: Vec<NodeId> = tree.dominators(orphan).collect();
        assert_eq!(
            chain,
            vec![orphan],
            "an unreachable node dominates only itself and must not yield a sentinel"
        );
        for node in &chain {
            assert!(
                node.index() < graph.node_count(),
                "every yielded id must index a real node, got {node:?}"
            );
        }

        // The reachable chain is unaffected.
        assert_eq!(
            tree.dominators(reachable).collect::<Vec<_>>(),
            vec![reachable, entry]
        );
    }

    /// **A node the entry does not reach has no immediate dominator and no
    /// frontier.** `orphan` joins `entry`'s successor `join` with `side`; it
    /// is unreachable, so it has no immediate dominator, belongs to no
    /// frontier and holds none: `join`'s frontier membership comes from the
    /// reachable paths alone, and `orphan`'s own join (`side`, entered from
    /// `orphan` and `entry`) is no one's frontier through it.
    #[test]
    fn an_unreachable_node_has_no_dominator_and_no_frontier() {
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let left = graph.add_node("left");
        let right = graph.add_node("right");
        let join = graph.add_node("join");
        let orphan = graph.add_node("orphan");
        let lost = graph.add_node("lost");
        for (from, to) in [
            (entry, left),
            (entry, right),
            (left, join),
            (right, join),
            (orphan, join),
            (orphan, lost),
            (lost, orphan),
        ] {
            let _ = graph.add_edge(from, to, ());
        }
        let tree = compute_dominators(&graph, entry);
        assert_eq!(tree.immediate_dominator(orphan), None);
        assert_eq!(tree.immediate_dominator(lost), None);
        assert_eq!(tree.immediate_dominator(join), Some(entry));
        assert_eq!(tree.depth(orphan), 0);
        assert_eq!(tree.depth(join), 1);

        let frontiers = compute_dominance_frontiers(&graph, &tree);
        for index in 0..frontiers.node_count() {
            for unreachable in [orphan.index(), lost.index()] {
                assert!(
                    !frontiers.contains(index, unreachable),
                    "node {index}'s frontier names unreachable {unreachable}"
                );
            }
        }
        for unreachable in [orphan, lost] {
            assert!(
                frontiers.of(unreachable.index()).is_empty(),
                "unreachable {unreachable:?} holds a frontier"
            );
        }
        assert!(frontiers.contains(left.index(), join.index()));
    }

    /// **The immediate dominators are what the dominator sets say.** Two
    /// thousand graphs of up to twelve nodes drawn from a fixed sequence, the
    /// dominator sets of each computed by the textbook fixpoint (a node's set
    /// is itself and the meet of its predecessors' sets), independently of
    /// Lengauer-Tarjan: every reachable node but the entry has as immediate
    /// dominator the strict dominator with the most dominators of its own,
    /// every other node none, and each node's children are the nodes so
    /// dominated, ascending.
    #[test]
    fn immediate_dominators_are_what_the_dominator_sets_say() {
        let mut state = 0x5eed_u64;
        for _ in 0..2000 {
            let count = usize::try_from(next_rand(&mut state) % 12).unwrap_or(0) + 1;
            let mut edges = Vec::new();
            for from in 0..count {
                for _ in 0..next_rand(&mut state) % 3 {
                    let to = usize::try_from(next_rand(&mut state)).unwrap_or(0) % count;
                    edges.push((from, to));
                }
            }
            let graph = graph_from(count, &edges);
            let tree = compute_dominators(&graph, NodeId::new(0));

            // Reachability, then the fixpoint over the reachable nodes.
            let mut reached = vec![false; count];
            let mut stack = vec![0usize];
            while let Some(node) = stack.pop() {
                if !reached[node] {
                    reached[node] = true;
                    stack.extend(
                        edges
                            .iter()
                            .filter(|(from, _)| *from == node)
                            .map(|(_, to)| *to),
                    );
                }
            }
            let all: BTreeSet<usize> = (0..count).filter(|node| reached[*node]).collect();
            let mut sets: Vec<BTreeSet<usize>> = (0..count)
                .map(|node| {
                    if node == 0 {
                        BTreeSet::from([0])
                    } else {
                        all.clone()
                    }
                })
                .collect();
            let mut changed = true;
            while changed {
                changed = false;
                for node in (1..count).filter(|node| reached[*node]) {
                    let mut meet: Option<BTreeSet<usize>> = None;
                    for (from, _) in edges
                        .iter()
                        .filter(|(from, to)| *to == node && reached[*from])
                    {
                        meet = Some(match meet {
                            None => sets[*from].clone(),
                            Some(so_far) => so_far.intersection(&sets[*from]).copied().collect(),
                        });
                    }
                    let mut set = meet.unwrap_or_default();
                    set.insert(node);
                    if set != sets[node] {
                        sets[node] = set;
                        changed = true;
                    }
                }
            }

            for node in 0..count {
                let expected = (node != 0 && reached[node])
                    .then(|| {
                        sets[node]
                            .iter()
                            .copied()
                            .filter(|dominator| *dominator != node)
                            .max_by_key(|dominator| sets[*dominator].len())
                    })
                    .flatten()
                    .map(NodeId::new);
                assert_eq!(
                    tree.immediate_dominator(NodeId::new(node)),
                    expected,
                    "{node} in {edges:?}"
                );
                let children: Vec<NodeId> = (0..count)
                    .filter(|child| *child != 0 && reached[*child])
                    .filter(|child| {
                        sets[*child]
                            .iter()
                            .copied()
                            .filter(|dominator| dominator != child)
                            .max_by_key(|dominator| sets[*dominator].len())
                            == Some(node)
                    })
                    .map(NodeId::new)
                    .collect();
                assert_eq!(
                    tree.children(NodeId::new(node)),
                    children.as_slice(),
                    "children of {node} in {edges:?}"
                );
            }
        }
    }

    /// The O(1) interval test must agree with the O(depth) chain walk on every
    /// node pair: self-pairs, unreachable nodes, and indices past the end of
    /// the graph included.
    #[test]
    fn dfs_interval_dominance_matches_chain_walk() {
        let mut cases: Vec<DominanceCase> = vec![
            ("empty", 0, vec![]),
            ("single", 1, vec![]),
            ("self_loop", 1, vec![(0, 0)]),
            ("chain", 4, vec![(0, 1), (1, 2), (2, 3)]),
            ("diamond", 4, vec![(0, 1), (0, 2), (1, 3), (2, 3)]),
            ("loop", 3, vec![(0, 1), (1, 2), (2, 1)]),
            (
                "nested_loops",
                5,
                vec![(0, 1), (1, 2), (2, 3), (3, 2), (3, 4), (4, 1)],
            ),
            // Irreducible: two distinct entries into the same cycle, the case
            // that makes naive dominance reasoning wrong.
            (
                "irreducible",
                5,
                vec![(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 3)],
            ),
            // Blocks 3 and 4 are unreachable from the entry.
            ("unreachable", 5, vec![(0, 1), (1, 2), (3, 4)]),
            // An unreachable self-loop, which drove the original walk's
            // `idom == current` guard.
            ("unreachable_self_loop", 3, vec![(0, 1), (2, 2)]),
        ];

        // Generated graphs: dense enough to produce deep dominator trees and
        // plenty of back edges.
        let mut state = 0x5DEE_CE66_D1BB_1A3Fu64;
        for case in 0..40 {
            let node_count = 2 + (next_rand(&mut state) as usize % 12);
            let edge_count = 1 + (next_rand(&mut state) as usize % 24);
            let mut edges = Vec::new();
            for _ in 0..edge_count {
                let from = next_rand(&mut state) as usize % node_count;
                let to = next_rand(&mut state) as usize % node_count;
                edges.push((from, to));
            }
            let name: &'static str = Box::leak(format!("generated_{case}").into_boxed_str());
            cases.push((name, node_count, edges));
        }

        for (name, node_count, edges) in cases {
            let graph = graph_from(node_count, &edges);
            let tree = compute_dominators(&graph, NodeId::new(0));

            // Probe two indices past the end to cover out-of-bounds arguments.
            let probe = node_count.saturating_add(2);
            for a in 0..probe {
                for b in 0..probe {
                    let (a, b) = (NodeId::new(a), NodeId::new(b));
                    assert_eq!(
                        tree.dominates(a, b),
                        dominates_by_chain_walk(&tree, a, b),
                        "dominates({}, {}) disagrees with the chain walk in case {name}",
                        a.index(),
                        b.index()
                    );
                }
            }
        }
    }

    /// **A node takes the value of the first region given whose block
    /// dominates it.** Over the named shapes and forty generated graphs, each
    /// given regions of nodes drawn at random (repeated, unreachable and out
    /// of range among them), every node's answer, two past the end included,
    /// is the first region in the order given whose node reaches and
    /// dominates it.
    #[test]
    fn a_node_takes_the_first_dominating_regions_value() {
        let mut cases: Vec<(usize, Vec<(usize, usize)>)> = vec![
            (4, vec![(0, 1), (0, 2), (1, 3), (2, 3)]),
            (5, vec![(0, 1), (1, 2), (2, 3), (3, 2), (3, 4), (4, 1)]),
            (5, vec![(0, 1), (1, 2), (3, 4)]),
        ];
        let mut state = 0x0DD5_EED5_1234_ABCDu64;
        for _ in 0..40 {
            let node_count = 2 + (next_rand(&mut state) as usize % 12);
            let edge_count = 1 + (next_rand(&mut state) as usize % 24);
            let edges = (0..edge_count)
                .map(|_| {
                    (
                        next_rand(&mut state) as usize % node_count,
                        next_rand(&mut state) as usize % node_count,
                    )
                })
                .collect();
            cases.push((node_count, edges));
        }
        let mut answered = 0usize;
        for (node_count, edges) in cases {
            let graph = graph_from(node_count, &edges);
            let tree = compute_dominators(&graph, NodeId::new(0));
            let probe = node_count.saturating_add(2);
            let region_count = 1 + (next_rand(&mut state) as usize % 6);
            let regions: Vec<NodeId> = (0..region_count)
                .map(|_| NodeId::new(next_rand(&mut state) as usize % probe))
                .collect();
            let found = DominatedRegions::new(
                &tree,
                regions
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(rank, node)| (node, rank)),
            );
            for node in (0..probe).map(NodeId::new) {
                let expected = regions.iter().position(|&region| {
                    tree.is_reachable(region)
                        && tree.is_reachable(node)
                        && tree.dominates(region, node)
                });
                assert_eq!(
                    found.at(node).copied(),
                    expected,
                    "node {} in {edges:?} given {regions:?}",
                    node.index()
                );
                answered = answered.saturating_add(usize::from(expected.is_some()));
            }
        }
        assert!(answered > 0, "some node lies in a region");
    }

    /// Dominance must remain a partial order: reflexive, antisymmetric, and
    /// transitive. The interval encoding makes these structural, but a bug in
    /// the DFS numbering would break them, and the oracle above cannot catch a
    /// fault the old implementation shared.
    #[test]
    fn dfs_interval_dominance_is_a_partial_order() {
        let graph = graph_from(
            8,
            &[
                (0, 1),
                (0, 2),
                (1, 3),
                (2, 3),
                (3, 4),
                (4, 5),
                (5, 4),
                (5, 6),
                (6, 7),
                (7, 3),
            ],
        );
        let tree = compute_dominators(&graph, NodeId::new(0));
        let nodes: Vec<NodeId> = (0..8).map(NodeId::new).collect();

        for &a in &nodes {
            assert!(tree.dominates(a, a), "not reflexive at {}", a.index());
            for &b in &nodes {
                if a != b && tree.dominates(a, b) {
                    assert!(
                        !tree.dominates(b, a),
                        "not antisymmetric: {} and {}",
                        a.index(),
                        b.index()
                    );
                }
                for &c in &nodes {
                    if tree.dominates(a, b) && tree.dominates(b, c) {
                        assert!(
                            tree.dominates(a, c),
                            "not transitive: {} -> {} -> {}",
                            a.index(),
                            b.index(),
                            c.index()
                        );
                    }
                }
            }
        }
    }

    /// An empty graph yields a zero-node tree instead of panicking.
    #[test]
    fn test_dominator_empty_graph() {
        let graph: DirectedGraph<(), ()> = DirectedGraph::new();
        // With empty graph, we need a valid entry - this is a degenerate case
        let entry = NodeId::new(0);
        let dom_tree = compute_dominators(&graph, entry);
        assert_eq!(dom_tree.node_count(), 0);
    }

    /// A single-node graph: the entry dominates itself, has no idom, and is at depth 0.
    #[test]
    fn test_dominator_single_node() {
        let mut graph: DirectedGraph<(), ()> = DirectedGraph::new();
        let entry = graph.add_node(());

        let dom_tree = compute_dominators(&graph, entry);

        assert_eq!(dom_tree.entry(), entry);
        assert_eq!(dom_tree.immediate_dominator(entry), None);
        assert!(dom_tree.dominates(entry, entry));
        assert_eq!(dom_tree.depth(entry), 0);
    }

    /// A straight-line chain: each node's idom is its predecessor and depth grows by one.
    #[test]
    fn test_dominator_linear_chain() {
        // entry -> a -> b -> c
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let a = graph.add_node("a");
        let b = graph.add_node("b");
        let c = graph.add_node("c");

        graph.add_edge(entry, a, ()).unwrap();
        graph.add_edge(a, b, ()).unwrap();
        graph.add_edge(b, c, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // Check immediate dominators
        assert_eq!(dom_tree.immediate_dominator(entry), None);
        assert_eq!(dom_tree.immediate_dominator(a), Some(entry));
        assert_eq!(dom_tree.immediate_dominator(b), Some(a));
        assert_eq!(dom_tree.immediate_dominator(c), Some(b));

        // Check dominance relationships
        assert!(dom_tree.dominates(entry, a));
        assert!(dom_tree.dominates(entry, b));
        assert!(dom_tree.dominates(entry, c));
        assert!(dom_tree.dominates(a, b));
        assert!(dom_tree.dominates(a, c));
        assert!(dom_tree.dominates(b, c));

        // Check non-dominance
        assert!(!dom_tree.dominates(c, b));
        assert!(!dom_tree.dominates(b, a));

        // Check depths
        assert_eq!(dom_tree.depth(entry), 0);
        assert_eq!(dom_tree.depth(a), 1);
        assert_eq!(dom_tree.depth(b), 2);
        assert_eq!(dom_tree.depth(c), 3);
    }

    /// A diamond: the fork point immediately dominates both arms and the join.
    #[test]
    fn test_dominator_diamond() {
        // Diamond CFG:
        //      entry
        //      /   \
        //     a     b
        //      \   /
        //       exit
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let a = graph.add_node("a");
        let b = graph.add_node("b");
        let exit = graph.add_node("exit");

        graph.add_edge(entry, a, ()).unwrap();
        graph.add_edge(entry, b, ()).unwrap();
        graph.add_edge(a, exit, ()).unwrap();
        graph.add_edge(b, exit, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // entry is immediate dominator of a, b, and exit
        assert_eq!(dom_tree.immediate_dominator(a), Some(entry));
        assert_eq!(dom_tree.immediate_dominator(b), Some(entry));
        assert_eq!(dom_tree.immediate_dominator(exit), Some(entry));

        // a and b don't dominate exit (alternative paths exist)
        assert!(!dom_tree.strictly_dominates(a, exit));
        assert!(!dom_tree.strictly_dominates(b, exit));

        // entry dominates all
        assert!(dom_tree.dominates(entry, a));
        assert!(dom_tree.dominates(entry, b));
        assert!(dom_tree.dominates(entry, exit));
    }

    /// An if/then/else with a merge: the condition dominates the merge and exit, neither arm does.
    #[test]
    fn test_dominator_if_then_else() {
        // if-then-else:
        //      entry
        //        |
        //       cond
        //      /    \
        //   then    else
        //      \    /
        //       merge
        //        |
        //       exit
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let cond = graph.add_node("cond");
        let then_b = graph.add_node("then");
        let else_b = graph.add_node("else");
        let merge = graph.add_node("merge");
        let exit = graph.add_node("exit");

        graph.add_edge(entry, cond, ()).unwrap();
        graph.add_edge(cond, then_b, ()).unwrap();
        graph.add_edge(cond, else_b, ()).unwrap();
        graph.add_edge(then_b, merge, ()).unwrap();
        graph.add_edge(else_b, merge, ()).unwrap();
        graph.add_edge(merge, exit, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // Check dominator chain
        assert_eq!(dom_tree.immediate_dominator(cond), Some(entry));
        assert_eq!(dom_tree.immediate_dominator(then_b), Some(cond));
        assert_eq!(dom_tree.immediate_dominator(else_b), Some(cond));
        assert_eq!(dom_tree.immediate_dominator(merge), Some(cond));
        assert_eq!(dom_tree.immediate_dominator(exit), Some(merge));

        // cond dominates merge and exit
        assert!(dom_tree.dominates(cond, merge));
        assert!(dom_tree.dominates(cond, exit));

        // then/else don't dominate merge
        assert!(!dom_tree.strictly_dominates(then_b, merge));
        assert!(!dom_tree.strictly_dominates(else_b, merge));
    }

    /// A loop: the header dominates the body, and the back edge does not make the body dominate the header.
    #[test]
    fn test_dominator_loop() {
        // Simple loop:
        //      entry
        //        |
        //        v
        //   +-> header
        //   |    |
        //   |    v
        //   +-- body
        //        |
        //        v
        //       exit
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let header = graph.add_node("header");
        let body = graph.add_node("body");
        let exit = graph.add_node("exit");

        graph.add_edge(entry, header, ()).unwrap();
        graph.add_edge(header, body, ()).unwrap();
        graph.add_edge(body, header, ()).unwrap(); // back edge
        graph.add_edge(body, exit, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // header dominates body and exit
        assert!(dom_tree.dominates(header, body));
        // body does not dominate header (despite the back edge)
        assert!(!dom_tree.strictly_dominates(body, header));
    }

    /// The dominator iterator walks from a node up to and including the entry.
    #[test]
    fn test_dominator_iterator() {
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let a = graph.add_node("a");
        let b = graph.add_node("b");
        let c = graph.add_node("c");

        graph.add_edge(entry, a, ()).unwrap();
        graph.add_edge(a, b, ()).unwrap();
        graph.add_edge(b, c, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // Iterate dominators of c
        let dominators: Vec<NodeId> = dom_tree.dominators(c).collect();
        assert_eq!(dominators, vec![c, b, a, entry]);

        // Iterate dominators of entry
        let dominators: Vec<NodeId> = dom_tree.dominators(entry).collect();
        assert_eq!(dominators, vec![entry]);
    }

    /// Dominator-tree children list every node whose immediate dominator is the given one.
    #[test]
    fn test_dominator_children() {
        // Diamond CFG
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let a = graph.add_node("a");
        let b = graph.add_node("b");
        let exit = graph.add_node("exit");

        graph.add_edge(entry, a, ()).unwrap();
        graph.add_edge(entry, b, ()).unwrap();
        graph.add_edge(a, exit, ()).unwrap();
        graph.add_edge(b, exit, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // entry has children: a, b, exit
        let mut children = dom_tree.children(entry).to_vec();
        children.sort_by_key(|n| n.index());
        assert_eq!(children, vec![a, b, exit]);

        // a, b, exit have no children
        assert!(dom_tree.children(a).is_empty());
        assert!(dom_tree.children(b).is_empty());
        assert!(dom_tree.children(exit).is_empty());
    }

    /// A diamond's two arms each carry the join in their dominance frontier; entry and join have none.
    #[test]
    fn test_dominance_frontier_diamond() {
        // Diamond CFG - classic case for dominance frontiers
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let left = graph.add_node("left");
        let right = graph.add_node("right");
        let join = graph.add_node("join");

        graph.add_edge(entry, left, ()).unwrap();
        graph.add_edge(entry, right, ()).unwrap();
        graph.add_edge(left, join, ()).unwrap();
        graph.add_edge(right, join, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);
        let frontiers = compute_dominance_frontiers(&graph, &dom_tree);

        // entry has no dominance frontier
        assert!(frontiers.of(entry.index()).is_empty());

        // left's dominance frontier is {join}
        assert!(frontiers.contains(left.index(), join.index()));
        assert_eq!(frontiers.of(left.index()).len(), 1);

        // right's dominance frontier is {join}
        assert!(frontiers.contains(right.index(), join.index()));
        assert_eq!(frontiers.of(right.index()).len(), 1);

        // join has no dominance frontier (no successors)
        assert!(frontiers.of(join.index()).is_empty());
    }

    /// A loop body has its header in its dominance frontier, via the back edge.
    #[test]
    fn test_dominance_frontier_loop() {
        // Loop with header
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let header = graph.add_node("header");
        let body = graph.add_node("body");
        let exit = graph.add_node("exit");

        graph.add_edge(entry, header, ()).unwrap();
        graph.add_edge(header, body, ()).unwrap();
        graph.add_edge(body, header, ()).unwrap(); // back edge
        graph.add_edge(header, exit, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);
        let frontiers = compute_dominance_frontiers(&graph, &dom_tree);

        // body's dominance frontier includes header (the loop header)
        assert!(frontiers.contains(body.index(), header.index()));
    }

    /// **An edge back to the entry makes the entry a join.** The entry is
    /// entered from outside the graph as well: in `0 -> 1 -> 2 -> 0` with `1
    /// -> 3`, a value defined in `2` meets the entry's own at `0`, so `0` is
    /// in the frontier of `2`, of `1` above it and of `0` itself, which
    /// dominates the edge's source and does not strictly dominate itself. One
    /// predecessor counted as no join, the back edge's values reached no phi.
    #[test]
    fn an_edge_back_to_the_entry_makes_the_entry_a_join() {
        let graph = graph_from(4, &[(0, 1), (1, 2), (2, 0), (1, 3)]);
        let tree = compute_dominators(&graph, NodeId::new(0));
        let rows = compute_dominance_frontiers(&graph, &tree);
        let actual: Vec<Vec<usize>> = (0..rows.node_count())
            .map(|node| rows.of(node).to_vec())
            .collect();
        assert_eq!(actual, vec![vec![0], vec![0], vec![0], vec![]]);
    }

    /// Nested joins land in the dominance frontiers of the blocks that reach them along one arm.
    #[test]
    fn test_dominance_frontier_nested_if() {
        // Nested if structure:
        //       entry
        //         |
        //        if1
        //       /   \
        //      a     b
        //     / \     \
        //    c   d     e
        //     \ /     /
        //     join1  /
        //       \   /
        //       join2
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let if1 = graph.add_node("if1");
        let a = graph.add_node("a");
        let b = graph.add_node("b");
        let c = graph.add_node("c");
        let d = graph.add_node("d");
        let e = graph.add_node("e");
        let join1 = graph.add_node("join1");
        let join2 = graph.add_node("join2");

        graph.add_edge(entry, if1, ()).unwrap();
        graph.add_edge(if1, a, ()).unwrap();
        graph.add_edge(if1, b, ()).unwrap();
        graph.add_edge(a, c, ()).unwrap();
        graph.add_edge(a, d, ()).unwrap();
        graph.add_edge(b, e, ()).unwrap();
        graph.add_edge(c, join1, ()).unwrap();
        graph.add_edge(d, join1, ()).unwrap();
        graph.add_edge(e, join2, ()).unwrap();
        graph.add_edge(join1, join2, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);
        let frontiers = compute_dominance_frontiers(&graph, &dom_tree);

        // c and d have join1 in their dominance frontier
        assert!(frontiers.contains(c.index(), join1.index()));
        assert!(frontiers.contains(d.index(), join1.index()));

        // join1 and e have join2 in their dominance frontier
        assert!(frontiers.contains(join1.index(), join2.index()));
        assert!(frontiers.contains(e.index(), join2.index()));
    }

    /// Strict dominance excludes the reflexive self-case that plain dominance allows.
    #[test]
    fn test_strictly_dominates() {
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let a = graph.add_node("a");

        graph.add_edge(entry, a, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // entry dominates itself but doesn't strictly dominate itself
        assert!(dom_tree.dominates(entry, entry));
        assert!(!dom_tree.strictly_dominates(entry, entry));

        // entry strictly dominates a
        assert!(dom_tree.strictly_dominates(entry, a));
    }

    /// A multi-path CFG: a re-convergence point is dominated by the shared ancestor, not either arm.
    #[test]
    fn test_dominator_complex_cfg() {
        // More complex CFG with multiple paths and joins
        //
        //        entry
        //          |
        //          a
        //         / \
        //        b   c
        //        |   |
        //        d   e
        //         \ / \
        //          f   g
        //          |
        //          h
        let mut graph: DirectedGraph<&str, ()> = DirectedGraph::new();
        let entry = graph.add_node("entry");
        let a = graph.add_node("a");
        let b = graph.add_node("b");
        let c = graph.add_node("c");
        let d = graph.add_node("d");
        let e = graph.add_node("e");
        let f = graph.add_node("f");
        let g = graph.add_node("g");
        let h = graph.add_node("h");

        graph.add_edge(entry, a, ()).unwrap();
        graph.add_edge(a, b, ()).unwrap();
        graph.add_edge(a, c, ()).unwrap();
        graph.add_edge(b, d, ()).unwrap();
        graph.add_edge(c, e, ()).unwrap();
        graph.add_edge(d, f, ()).unwrap();
        graph.add_edge(e, f, ()).unwrap();
        graph.add_edge(e, g, ()).unwrap();
        graph.add_edge(f, h, ()).unwrap();

        let dom_tree = compute_dominators(&graph, entry);

        // a dominates everything below it
        assert!(dom_tree.dominates(a, b));
        assert!(dom_tree.dominates(a, c));
        assert!(dom_tree.dominates(a, d));
        assert!(dom_tree.dominates(a, e));
        assert!(dom_tree.dominates(a, f));
        assert!(dom_tree.dominates(a, g));
        assert!(dom_tree.dominates(a, h));

        // f's immediate dominator is a (not d or e, since there are multiple paths)
        assert_eq!(dom_tree.immediate_dominator(f), Some(a));

        // g's immediate dominator is e (only one path to g)
        assert_eq!(dom_tree.immediate_dominator(g), Some(e));
    }

    /// The generic predecessor derivation agrees with `SsaCfg`'s stored one.
    ///
    /// [`Adjacency::predecessors_of`] is deliberately a second derivation: it is
    /// generic over any [`Successors`] graph, including ones that store no
    /// predecessors of their own. It cannot disagree with a stored relation
    /// built by inverting the same [`Successors`] impl in the same node order -
    /// but "cannot disagree" is worth asserting rather than assuming, because
    /// phi *placement* reads the frontier built from this one while phi
    /// *validation* reads `SsaCfg`'s, and a divergence would desynchronise them.
    #[test]
    fn the_generic_predecessors_agree_with_the_stored_cfg_relation() {
        // A doubled arm and a self-loop: the two shapes where a relation that
        // deduplicated, or dropped self-edges, would part company with this one.
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        ssa.add_block(block(
            0,
            SsaOp::Branch {
                condition: SsaVarId::from_index(0),
                true_target: 1,
                false_target: 1,
            },
        ));
        ssa.add_block(block(
            1,
            SsaOp::Branch {
                condition: SsaVarId::from_index(0),
                true_target: 1,
                false_target: 2,
            },
        ));
        ssa.add_block(block(2, SsaOp::returns(None)));

        let cfg = SsaCfg::from_ssa(&ssa);
        let ours = Adjacency::predecessors_of(&cfg);

        for block_idx in 0..cfg.block_count() {
            assert_eq!(
                ours.row(block_idx).to_vec(),
                cfg.block_predecessors(block_idx).to_vec(),
                "the two derivations disagree at B{block_idx}"
            );
        }
    }

    /// Link-eval compresses a long ancestor chain without native recursion.
    #[test]
    fn link_eval_compresses_long_paths_iteratively() {
        let mut lt = LengauerTarjan::new(4096, NodeId::new(0));
        for index in 0..4096 {
            lt.dfnum[index] = index + 1;
            if index > 0 {
                lt.ancestor[index] = NodeId::new(index - 1);
            }
        }
        lt.compress(NodeId::new(4095));
        assert_eq!(lt.ancestor.last(), Some(&NodeId::new(0)));
    }

    /// Counts actual edge fetches independently of the dominator computation.
    struct CountedChain {
        nodes: usize,
        inspected: Cell<usize>,
    }
    impl GraphBase for CountedChain {
        fn node_count(&self) -> usize {
            self.nodes
        }
        fn node_ids(&self) -> impl Iterator<Item = NodeId> {
            (0..self.nodes).map(NodeId::new)
        }
    }
    impl Successors for CountedChain {
        fn successors(&self, node: NodeId) -> impl Iterator<Item = NodeId> {
            let next = node.index().saturating_add(1);
            (next < self.nodes)
                .then_some(NodeId::new(next))
                .into_iter()
                .inspect(|_| self.inspected.set(self.inspected.get().saturating_add(1)))
        }
    }

    /// A long chain is processed iteratively with two complete edge scans.
    #[test]
    fn dominator_construction_scans_each_edge_twice() {
        let graph = CountedChain {
            nodes: 4096,
            inspected: Cell::new(0),
        };
        let tree = compute_dominators(&graph, NodeId::new(0));
        assert_eq!(
            tree.immediate_dominator(NodeId::new(4095)),
            Some(NodeId::new(4094))
        );
        assert_eq!(graph.inspected.get(), 8190);
    }

    /// **Frontiers read the predecessors of the graph they are asked of.** A
    /// tree computed from a graph where block 3 has one way in, asked of a
    /// graph of as many nodes where 2 also reaches 3, puts 3 in the frontier
    /// of 2 and of 0: the join is the asked graph's, whatever graph the tree
    /// came from.
    #[test]
    fn frontiers_read_the_predecessors_of_the_graph_asked() {
        let single = graph_from(4, &[(0, 1), (1, 3), (0, 2)]);
        let joined = graph_from(4, &[(0, 1), (1, 3), (0, 2), (2, 3)]);
        let tree = compute_dominators(&single, NodeId::new(0));
        let frontiers = compute_dominance_frontiers(&joined, &tree);
        assert!(frontiers.contains(2, 3));
        assert!(frontiers.contains(0, 3));
        assert!(
            !frontiers.contains(1, 3),
            "3's immediate dominator in the tree"
        );
    }

    /// Literal loop and join frontiers preserve duplicate-edge semantics and lazy rows.
    #[test]
    fn canonical_frontiers_match_literal_loop_and_join_oracles() {
        let graph = graph_from(
            8,
            &[
                (0, 1),
                (0, 2),
                (1, 3),
                (1, 3),
                (2, 3),
                (3, 4),
                (4, 3),
                (3, 5),
                (5, 6),
                (6, 5),
            ],
        );
        let tree = compute_dominators(&graph, NodeId::new(0));
        let rows = compute_dominance_frontiers(&graph, &tree);
        let actual: Vec<Vec<usize>> = (0..rows.node_count())
            .map(|node| rows.of(node).to_vec())
            .collect();
        let expected: Vec<Vec<usize>> = vec![
            vec![],
            vec![3],
            vec![3],
            vec![3],
            vec![3],
            vec![5],
            vec![5],
            vec![],
        ];
        assert_eq!(actual, expected);
        assert!(rows.of(0).is_empty());
        assert!(rows.of(7).is_empty());
    }

    /// **Two nodes meet at the nearest node dominating both.** In a diamond
    /// `0 -> 1, 2 -> 3` with `3 -> 4`, the arms meet at `0`, an arm and the
    /// join at `0`, the join and what follows it at the join, and a node
    /// nothing reaches meets nothing.
    #[test]
    fn two_nodes_meet_at_the_nearest_node_dominating_both() {
        let mut graph: DirectedGraph<(), ()> = DirectedGraph::new();
        let nodes: Vec<NodeId> = (0..6).map(|_| graph.add_node(())).collect();
        for (from, to) in [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)] {
            graph.add_edge(nodes[from], nodes[to], ()).unwrap();
        }
        let tree = compute_dominators(&graph, nodes[0]);
        assert_eq!(
            tree.nearest_common_dominator(nodes[1], nodes[2]),
            Some(nodes[0])
        );
        assert_eq!(
            tree.nearest_common_dominator(nodes[1], nodes[3]),
            Some(nodes[0])
        );
        assert_eq!(
            tree.nearest_common_dominator(nodes[3], nodes[4]),
            Some(nodes[3])
        );
        assert_eq!(
            tree.nearest_common_dominator(nodes[4], nodes[3]),
            Some(nodes[3])
        );
        assert_eq!(tree.nearest_common_dominator(nodes[1], nodes[5]), None);
    }
}

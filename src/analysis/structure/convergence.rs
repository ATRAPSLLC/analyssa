//! Post-dominance over the paths that reach a goal, and only those.

use std::{
    cell::RefCell,
    collections::{VecDeque, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    rc::Rc,
};

use crate::{
    analysis::structure::BlockSet,
    bitset::BitSet,
    graph::{
        Adjacency, GraphBase, NodeId, Successors,
        algorithms::{PostDominatorTree, compute_post_dominators},
    },
};

/// Post-dominance over the paths that reach a goal, and only those: the paths
/// of a loop body that come round again, or the paths of a function that
/// return.
///
/// A path that ends anywhere else - leaves the loop, calls a function that does
/// not return - is a `break` or a statement that ends its arm on its own, so it
/// has no say in where the paths that continue meet. Post-dominance over the
/// whole graph lets it veto every join it does not pass through.
///
/// Only the blocks a goal is reachable from take part, so building one costs
/// the size of the paths it covers and not the size of the graph: a function
/// of many loops builds one per loop.
pub struct Convergence {
    /// Post-dominance over [`ConvergingGraph`], whose node `i` is
    /// `members[i]`.
    tree: PostDominatorTree,

    /// The blocks a goal is reachable from, goals included, ascending.
    members: Vec<NodeId>,
}

/// The synthetic node a path back to a loop's header reaches, a goal when the
/// caller makes it one. Numbered past every block of every graph, so that a
/// convergence answers alike for a graph with more blocks than the one it
/// was built over ([`Continuations`]).
const REPEAT: NodeId = NodeId::new(usize::MAX);

impl Convergence {
    /// Builds the convergence of the paths over `nodes` toward `goals`.
    ///
    /// `nodes` ascend without repeating. `step` maps each successor of a node
    /// to the node the path continues at: the successor itself, the repeat
    /// node, or `None` where the path ends without reaching a goal. A goal
    /// that is neither among `nodes` nor the repeat node takes no part.
    fn toward<G: Successors>(
        graph: &G,
        node_count: usize,
        nodes: impl Iterator<Item = NodeId>,
        step: impl Fn(NodeId) -> Option<NodeId>,
        goals: impl Iterator<Item = NodeId>,
    ) -> Self {
        let walked: Vec<NodeId> = nodes.filter(|node| node.index() < node_count).collect();
        debug_assert!(
            walked.is_sorted_by(|a, b| a < b),
            "the nodes of a convergence ascend without repeating"
        );
        let mut slots = walked.clone();
        slots.push(REPEAT);
        let slot_of = |node: NodeId| slots.binary_search(&node).ok();

        let edges = Adjacency::from_rows(slots.len(), |from, row| {
            if let Some(node) = walked.get(from) {
                row.extend(
                    graph
                        .successors(*node)
                        .filter_map(&step)
                        .filter_map(slot_of),
                );
            }
        });
        let predecessors = edges.inverse();

        let mut reaches = BitSet::new(slots.len());
        let mut walk: Vec<usize> = goals.filter_map(slot_of).collect();
        while let Some(slot) = walk.pop() {
            if reaches.insert(slot) {
                walk.extend(predecessors.row(slot));
            }
        }

        // Renumber the blocks a goal is reachable from densely, keeping their
        // order, and keep only the edges between them: a block no goal is
        // reachable from has no edge in the converging graph, and the others
        // have none to it.
        let mut position = vec![0usize; slots.len()];
        let mut members = Vec::new();
        for (slot, node) in slots.iter().enumerate() {
            if reaches.contains(slot) {
                if let Some(entry) = position.get_mut(slot) {
                    *entry = members.len();
                }
                members.push(*node);
            }
        }
        let converging: Vec<Vec<NodeId>> = (0..edges.node_count())
            .filter(|slot| reaches.contains(*slot))
            .map(|slot| {
                edges
                    .row(slot)
                    .iter()
                    .filter(|to| reaches.contains(**to))
                    .filter_map(|to| position.get(*to).copied().map(NodeId::new))
                    .collect()
            })
            .collect();
        Self {
            tree: compute_post_dominators(&ConvergingGraph { edges: converging }),
            members,
        }
    }

    /// Builds the convergence of the loop headed at `header` over `body`: the
    /// paths that come round to the header again.
    pub fn of_loop<G: Successors>(
        graph: &G,
        node_count: usize,
        header: NodeId,
        body: &BitSet,
    ) -> Self {
        Self::toward(
            graph,
            node_count,
            body.iter().map(NodeId::new),
            |successor| {
                if successor == header {
                    Some(REPEAT)
                } else {
                    body.contains(successor.index()).then_some(successor)
                }
            },
            [REPEAT].into_iter(),
        )
    }

    /// Builds the convergence of a whole function: the paths that end at a
    /// block with no successor outside `no_return`.
    pub fn of_function<G: Successors>(graph: &G, node_count: usize, no_return: &BlockSet) -> Self {
        let nodes = (0..node_count).map(NodeId::new);
        let goals = (0..node_count)
            .map(NodeId::new)
            .filter(|node| graph.successors(*node).next().is_none() && !no_return.contains(*node));
        Self::toward(graph, node_count, nodes, Some, goals)
    }

    /// Returns whether a path from `node` reaches a goal.
    pub fn reaches(&self, node: NodeId) -> bool {
        self.members.binary_search(&node).is_ok()
    }

    /// Returns the nearest block every path from `node` to a goal passes
    /// through, if one does before the goal.
    pub fn meet(&self, node: NodeId) -> Option<NodeId> {
        let position = self.members.binary_search(&node).ok()?;
        let meet = self.members.get(
            self.tree
                .immediate_post_dominator(NodeId::new(position))?
                .index(),
        )?;
        (*meet != REPEAT).then_some(*meet)
    }
}

/// The loop convergences one structuring has built, kept for its later
/// recoveries, at most [`Budget::StructureContinuations`](crate::analysis::budget::Budget::StructureContinuations)
/// of them.
///
/// A loop's convergence ([`Convergence::of_loop`]) reads nothing but the
/// loop's header, its body and the successors of its blocks. A recovery of
/// another graph - one split elsewhere, or tried with other settings - asks
/// for the convergence of a loop those leave as it was, and is answered with
/// the one built before.
pub struct Continuations {
    /// How many convergences are kept.
    capacity: usize,

    /// The convergences kept, the one asked for most recently last.
    kept: RefCell<VecDeque<Continuation>>,
}

/// One kept loop convergence and what it was built from.
struct Continuation {
    /// A hash of what it was built from ([`Continuations::fingerprint`]).
    fingerprint: u64,

    /// The loop's header.
    header: NodeId,

    /// The loop's blocks, ascending.
    body: Vec<NodeId>,

    /// The successors of each of `body`'s blocks, in order.
    successors: Vec<Vec<NodeId>>,

    /// The convergence.
    convergence: Rc<Convergence>,
}

impl Continuations {
    /// Keeps at most `capacity` loop convergences.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            kept: RefCell::new(VecDeque::new()),
        }
    }

    /// Returns the convergence of the loop headed at `header` over `body` in
    /// `graph` ([`Convergence::of_loop`]): the one kept for a loop with the
    /// same header and blocks whose blocks have the same successors, or one
    /// built and kept.
    pub fn of_loop<G: Successors>(
        &self,
        graph: &G,
        node_count: usize,
        header: NodeId,
        body: &BitSet,
    ) -> Rc<Convergence> {
        let fingerprint = Self::fingerprint(graph, header, body);
        let mut kept = self.kept.borrow_mut();
        if let Some(position) = kept.iter().position(|continuation| {
            continuation.fingerprint == fingerprint && continuation.built_from(graph, header, body)
        }) && let Some(continuation) = kept.remove(position)
        {
            let convergence = Rc::clone(&continuation.convergence);
            kept.push_back(continuation);
            return convergence;
        }
        let convergence = Rc::new(Convergence::of_loop(graph, node_count, header, body));
        if self.capacity > 0 {
            if kept.len() >= self.capacity {
                kept.pop_front();
            }
            kept.push_back(Continuation {
                fingerprint,
                header,
                body: body.iter().map(NodeId::new).collect(),
                successors: body
                    .iter()
                    .map(|block| graph.successors(NodeId::new(block)).collect())
                    .collect(),
                convergence: Rc::clone(&convergence),
            });
        }
        convergence
    }

    /// A hash of what the convergence of the loop at `header` over `body`
    /// reads: the header, and each block of the body with its successors.
    fn fingerprint<G: Successors>(graph: &G, header: NodeId, body: &BitSet) -> u64 {
        let mut hasher = DefaultHasher::new();
        header.hash(&mut hasher);
        for block in body.iter() {
            block.hash(&mut hasher);
            for successor in graph.successors(NodeId::new(block)) {
                successor.hash(&mut hasher);
            }
            // Where one block's successors end and the next's begin.
            usize::MAX.hash(&mut hasher);
        }
        hasher.finish()
    }
}

impl Continuation {
    /// Whether this was built for the loop at `header` over `body` in a graph
    /// whose blocks of `body` have the successors they have in `graph`.
    fn built_from<G: Successors>(&self, graph: &G, header: NodeId, body: &BitSet) -> bool {
        if self.header != header || !self.body.iter().map(|node| node.index()).eq(body.iter()) {
            return false;
        }
        self.body
            .iter()
            .zip(&self.successors)
            .all(|(block, kept)| graph.successors(*block).eq(kept.iter().copied()))
    }
}

/// The graph a [`Convergence`] is computed over: only the edges between blocks
/// a goal is reachable from.
pub struct ConvergingGraph {
    /// Successors per block a goal is reachable from, in
    /// [`Convergence::members`] order.
    pub edges: Vec<Vec<NodeId>>,
}

impl GraphBase for ConvergingGraph {
    fn node_count(&self) -> usize {
        self.edges.len()
    }

    fn node_ids(&self) -> impl Iterator<Item = NodeId> {
        (0..self.edges.len()).map(NodeId::new)
    }
}

impl Successors for ConvergingGraph {
    fn successors(&self, node: NodeId) -> impl Iterator<Item = NodeId> {
        self.edges
            .get(node.index())
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .copied()
    }
}

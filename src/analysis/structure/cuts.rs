//! The blocks every way through a function passes and no cycle holds: the
//! function's cuts, which divide it into segments run one after another.
//!
//! Control enters each segment at its cut and leaves it to the next cut, so a
//! loop split ([`SplitGraph::splits`]) copies blocks of one segment only. The
//! loop-split search ([`Inputs::recovered`]) splits the loops of different
//! segments together and judges each split by the gotos the recovery writes
//! in its own segment ([`Cuts::jump_segment`]): one recovery for a batch of
//! splits, where trying them one at a time would recover the function once
//! for each.
//!
//! The walk is not wholly local to a segment: a switch can place the code past
//! the next cut inside one of its cases, and whether it does depends on what
//! that code is. A batch therefore judges each split with the others of its
//! batch applied, which can keep a split that, tried alone, would not pay.
//!
//! [`SplitGraph::splits`]: crate::analysis::structure::split::SplitGraph::splits
//! [`Inputs::recovered`]: crate::analysis::structure::inputs::Inputs::recovered

use crate::graph::{
    GraphBase, NodeId, Predecessors, Successors,
    algorithms::{compute_dominators, compute_post_dominators, strongly_connected_components},
};

/// The segments of one graph between its cuts ([`Self::of`]).
#[derive(Debug, Clone)]
pub struct Cuts {
    /// The segment each block lies in, named by the cut it begins at: the
    /// nearest cut dominating the block, the block itself where it is one.
    /// `None` for a block no way from the entry reaches, or none dominates.
    segment: Vec<Option<usize>>,

    /// The segment before each block's own: for a cut, the one that runs into
    /// it.
    before: Vec<Option<usize>>,
}

impl Cuts {
    /// The cuts of `graph` entered at `entry`: each block every way from the
    /// entry to the function's end passes (it post-dominates the entry) that
    /// no cycle holds, so that every way into it comes from the segment before
    /// it and none comes back.
    #[must_use]
    pub fn of<G>(graph: &G, entry: NodeId) -> Self
    where
        G: GraphBase + Successors + Predecessors,
    {
        let count = graph.node_count();
        let dominators = compute_dominators(graph, entry);
        let post_dominators = compute_post_dominators(graph);
        let mut cyclic = vec![false; count];
        for component in strongly_connected_components(graph) {
            let looping = match component.as_slice() {
                [single] => graph.successors(*single).any(|next| next == *single),
                _ => true,
            };
            if looping {
                for node in component {
                    if let Some(flag) = cyclic.get_mut(node.index()) {
                        *flag = true;
                    }
                }
            }
        }
        let is_cut = |node: NodeId| {
            dominators.is_reachable(node)
                && !cyclic.get(node.index()).copied().unwrap_or(true)
                && post_dominators.post_dominates(node, entry)
        };
        let mut segment = vec![None; count];
        let mut before = vec![None; count];
        // The dominator tree from the entry down, so each block's dominator is
        // placed before it.
        let mut walk = vec![entry];
        while let Some(node) = walk.pop() {
            let inherited = dominators
                .immediate_dominator(node)
                .and_then(|parent| segment.get(parent.index()).copied().flatten());
            if let Some(slot) = segment.get_mut(node.index()) {
                *slot = if is_cut(node) {
                    Some(node.index())
                } else {
                    inherited
                };
            }
            if let Some(slot) = before.get_mut(node.index()) {
                *slot = inherited;
            }
            walk.extend(dominators.children(node).iter().copied());
        }
        Self { segment, before }
    }

    /// The segment `node` lies in; `None` where no cut dominates it.
    #[must_use]
    pub fn segment(&self, node: NodeId) -> Option<usize> {
        self.segment.get(node.index()).copied().flatten()
    }

    /// The segment a jump to `target` is written in: the target's own, but for
    /// a cut, the segment before it, from which every way into a cut comes.
    #[must_use]
    pub fn jump_segment(&self, target: NodeId) -> Option<usize> {
        if self.segment(target) == Some(target.index()) {
            self.before.get(target.index()).copied().flatten()
        } else {
            self.segment(target)
        }
    }
}

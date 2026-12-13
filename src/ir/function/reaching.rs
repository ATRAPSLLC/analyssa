//! The one SSA construction: phis placed for a set of keys, and every read
//! answered with the definition that reaches it.
//!
//! A *key* stands for one variable being put into SSA form: a rename group, a
//! location a block-at-a-time front end reads and writes, or a value an edit
//! disturbed. [`SsaFunction::construct_ssa`],
//! [`SsaFunction::construct_at_boundaries`] and
//! [`SsaFunction::reconstruct_values`] each state where their keys are defined
//! and read; this module does the rest, the same way for all three:
//!
//! - [`Graph::of`] reads dominance over every edge, a throw's to its handler
//!   included, as a forest rooted at each place control enters the function.
//! - [`Graph::place`] puts phis at the iterated dominance frontier of each
//!   key's definitions, pruned to where the key is live, and at each handler
//!   entry whose protected blocks define it.
//! - [`Graph::walk`] walks the forest once, answering each read through the
//!   caller's [`Visitor`] from what reaches it, and states each placed phi's
//!   operands.
//!
//! # Exception edges
//!
//! A throw leaves its block from wherever in the block it happened, so a
//! handler may see what the block was entered with or any value the block
//! defined before the throw. A handler entry is therefore a merge over
//! program points, not over the exits of its predecessors: its phi takes an
//! exceptional operand for the value each throwing block was entered with and
//! one for each value it defines ([`Scope::define`]). What holds from the
//! block's very start ([`Scope::hold`]) is the value it was entered with.
//!
//! A handler is dominated by a protected block that is its only way in, so no
//! dominance frontier places its merge: a handler gets a phi for every key a
//! block that throws to it defines, wherever the key is live. That phi is a
//! barrier for the names bound before it ([`Scope::resolve`]): a definition
//! that dominates the handler may not have run when the throw happened.

use std::{
    collections::{BTreeMap, BTreeSet},
    iter,
};

use rustc_hash::FxHashMap;

use crate::{
    BitSet,
    analysis::{
        cfg::SsaCfg,
        liveness::{GroupAccesses, Liveness},
    },
    graph::{
        Adjacency, NodeId, RootedGraph,
        algorithms::{
            DominanceFrontiers, DominatorTree, compute_dominance_frontiers, compute_dominators,
        },
    },
    interrupt::{Interrupted, Probe},
    ir::{function::SsaFunction, ops::SsaOp, phi::PhiEdge, variable::SsaVarId},
    target::Target,
};

/// The graph facts one construction reads.
#[derive(Debug, Clone)]
pub struct Graph {
    /// The blocks control can reach.
    live: BitSet,
    /// The roots of the dominator forest, the entry first.
    roots: Vec<usize>,
    /// Dominance from the function's entry: the first tree of the forest,
    /// over every block the entry reaches.
    entry_dominators: Option<DominatorTree>,
    /// Each block's children in the dominator forest, in block order.
    children: Adjacency,
    /// Each block's dominance frontier.
    frontiers: DominanceFrontiers,
    /// Each block's live predecessors whose terminator transfers to it, once
    /// each.
    transfers: Adjacency,
    /// Each block's live successors its terminator transfers to, once each,
    /// with the block's position among the successor's [`Self::transfers`]:
    /// the phi operand slot its transfer fills.
    successors: Adjacency<(usize, usize)>,
    /// Each block's live predecessors over every edge, a throw's included.
    predecessors: Adjacency,
    /// Each live handler or filter entry, with the live blocks that throw to
    /// it.
    throws: Vec<(usize, Vec<usize>)>,
    /// Each block's handler and filter entries, as indices into `throws`.
    throws_to: Adjacency,
    /// The live handler and filter entries.
    handlers: BitSet,
    /// The target of each live block that ends in a `leave`.
    leaves: BTreeMap<usize, usize>,
}

/// The entries and exits a walk is asked for, as `(block, key)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Asked {
    /// What a key holds once a block's phis and [`Visitor::enter`] ran, ahead
    /// of the block's own reads and definitions.
    pub entries: BTreeSet<(usize, u32)>,
    /// What a key holds when a block exits.
    pub exits: BTreeSet<(usize, u32)>,
}

/// One phi operand a walk states: the predecessor, the kind of edge, and the
/// value it carries, `None` where nothing reaches.
pub type Operand<V> = (usize, PhiEdge, Option<V>);

/// What a walk established ([`Graph::walk`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Walked<V> {
    /// Each placed phi's operands, by the placement's index: a normal operand
    /// for each live predecessor transferring to its block, in predecessor
    /// order, then for each live block throwing to it the value the block was
    /// entered with and each value it defines, in order.
    pub phis: Vec<Vec<Operand<V>>>,
    /// The values [`Asked::entries`] names, where something reaches.
    pub entries: BTreeMap<(usize, u32), V>,
    /// The values [`Asked::exits`] names, where something reaches.
    pub exits: BTreeMap<(usize, u32), V>,
    /// The blocks the walk visited: every live block, unless it was
    /// interrupted.
    pub visited: BitSet,
    /// Whether the visitor stopped the walk ([`Visitor::interrupted`]): what
    /// it established then covers the blocks visited before.
    pub interrupted: bool,
}

/// The caller's side of a walk ([`Graph::walk`]): what its phis define, and
/// what each block reads and defines.
pub trait Visitor {
    /// What a definition is: a value the function has, or one the caller
    /// names until it exists.
    type Value: Copy + Eq;

    /// States what keys hold on entry to the function ([`Scope::arrive`]),
    /// before the walk enters any block. Nothing by default.
    fn start(&mut self, scope: &mut Scope<Self::Value>) {
        let _ = scope;
    }

    /// Whether the walk is to stop before entering another block. Never, by
    /// default.
    fn interrupted(&mut self) -> bool {
        false
    }

    /// The value the phi placed for `key` at `block` defines.
    fn phi(&mut self, block: usize, key: u32) -> Self::Value;

    /// States what holds from the very start of `block`, ahead of any point a
    /// throw out of it can see: a phi the caller keeps. Nothing by default.
    fn enter(&mut self, block: usize, scope: &mut Scope<Self::Value>) {
        let _ = (block, scope);
    }

    /// Answers `block`'s reads and states its definitions, in program order.
    fn block(&mut self, block: usize, scope: &mut Scope<Self::Value>);

    /// The value the transfer from `from` to `to` carries for `key`, where
    /// the caller states one; otherwise the edge carries what `from` exits
    /// holding.
    fn carried(
        &mut self,
        from: usize,
        to: usize,
        key: u32,
        scope: &Scope<Self::Value>,
    ) -> Option<Self::Value> {
        let _ = (from, to, key, scope);
        None
    }
}

/// What each key holds at one point of a walk, and which names stand for
/// which values there.
///
/// Changes are undone when the walk leaves the part of the forest the block
/// that made them dominates, so a block costs what it changes rather than a
/// copy of every key's value.
#[derive(Debug, Clone)]
pub struct Scope<V> {
    /// What each key holds, in scope and on entry to the function.
    keys: KeyMap<Held<V>>,
    /// Each name's bindings in scope, innermost last, with the key and depth
    /// each was bound at.
    names: FxHashMap<SsaVarId, Vec<(V, u32, usize)>>,
    /// Per key, the depths of the handler phis in scope.
    barriers: FxHashMap<u32, Vec<usize>>,
    /// What each change replaced, to undo it.
    undo: Vec<Undo<V>>,
    /// The definitions the block being visited made that a throw out of it
    /// can see, in order.
    defined: Vec<(u32, V)>,
    /// Whether the block being visited throws to a handler that merges a
    /// key: only then is [`Self::defined`] read.
    throwing: bool,
}

/// What a [`Scope`] keeps per key: in a table for the small numbers every
/// construction gives its keys (groups, locations, values counted from zero),
/// in a map for a key past it, which a front end's own numbering may name.
#[derive(Debug, Clone)]
struct KeyMap<T> {
    /// The entries of the keys below [`KeyMap::TABLE`], by key.
    table: Vec<T>,
    /// The entries of the keys past it.
    map: FxHashMap<u32, T>,
}

impl<T: Copy + Default> KeyMap<T> {
    /// The keys below this have their entries in the table.
    const TABLE: u32 = 1 << 16;

    /// An empty map: every key's entry is the default.
    fn new() -> Self {
        Self {
            table: Vec::new(),
            map: FxHashMap::default(),
        }
    }

    /// Returns `key`'s entry.
    fn get(&self, key: u32) -> T {
        if key < Self::TABLE {
            usize::try_from(key)
                .ok()
                .and_then(|index| self.table.get(index))
                .copied()
                .unwrap_or_default()
        } else {
            self.map.get(&key).copied().unwrap_or_default()
        }
    }

    /// Returns `key`'s entry to change, the default where it had none.
    fn slot(&mut self, key: u32) -> &mut T {
        let index = usize::try_from(key).ok().filter(|_| key < Self::TABLE);
        match index {
            Some(index) => {
                if self.table.len() <= index {
                    self.table.resize(index.saturating_add(1), T::default());
                }
                // In range: the table now reaches past `index`.
                match self.table.get_mut(index) {
                    Some(slot) => slot,
                    None => self.map.entry(key).or_default(),
                }
            }
            None => self.map.entry(key).or_default(),
        }
    }
}

/// What a [`Scope`] keeps of one key.
#[derive(Debug, Clone, Copy)]
struct Held<V> {
    /// Its newest value in scope.
    value: Option<V>,
    /// How many values it was given in scope: the depth a name is bound at
    /// and a barrier stands at.
    depth: usize,
    /// What it holds on entry to the function, where something said
    /// ([`Scope::arrive`]).
    arrived: Option<V>,
}

impl<V> Held<V> {
    /// What the key holds: its newest value in scope, or its value on entry.
    fn reaching(self) -> Option<V> {
        self.value.or(self.arrived)
    }
}

impl<V> Default for Held<V> {
    fn default() -> Self {
        Self {
            value: None,
            depth: 0,
            arrived: None,
        }
    }
}

/// One change to a [`Scope`], undone in reverse.
#[derive(Debug, Clone)]
enum Undo<V> {
    /// A key was given a value; it held `before`.
    Set {
        /// The key.
        key: u32,
        /// What it held before.
        before: Option<V>,
    },
    /// A name was bound.
    Bind(SsaVarId),
    /// A handler phi became a barrier for a key.
    Barrier(u32),
}

impl<V: Copy> Scope<V> {
    /// An empty scope: nothing holds anything.
    fn new() -> Self {
        Self {
            keys: KeyMap::new(),
            names: FxHashMap::default(),
            barriers: FxHashMap::default(),
            undo: Vec::new(),
            defined: Vec::new(),
            throwing: false,
        }
    }

    /// Returns what `key` holds here: its newest value in scope, or the
    /// value it holds on entry to the function ([`Self::arrive`]).
    #[must_use]
    pub fn reaching(&self, key: u32) -> Option<V> {
        self.keys.get(key).reaching()
    }

    /// Returns what each key below `count` holds here, in key order: what
    /// [`Self::reaching`] answers of each, read off side by side for a
    /// caller that records every key at every block.
    pub fn reaching_each(&self, count: u32) -> impl Iterator<Item = Option<V>> + '_ {
        // The keys the table holds, read off in order; a key past its end
        // holds nothing.
        let tabled = count.min(KeyMap::<Held<V>>::TABLE);
        let wanted = usize::try_from(tabled).unwrap_or(usize::MAX);
        let table = self.keys.table.get(..wanted).unwrap_or(&self.keys.table);
        let unheld = wanted.saturating_sub(table.len());
        table
            .iter()
            .map(|held| held.reaching())
            .chain(iter::repeat_n(None, unheld))
            .chain((tabled..count).map(|key| self.reaching(key)))
    }

    /// Defines `key` as `value` from here on: a definition the block makes,
    /// which a throw out of the block after this point sees.
    pub fn define(&mut self, key: u32, value: V) {
        self.set(key, value);
        if self.throwing {
            self.defined.push((key, value));
        }
    }

    /// Makes `key` hold `value` from the very start of the block
    /// ([`Visitor::enter`]): a throw out of the block sees it as the value the
    /// block was entered with, not as a definition the block makes.
    pub fn hold(&mut self, key: u32, value: V) {
        self.set(key, value);
    }

    /// States that `key` holds `value` on entry to the function, unless
    /// something said so already, and returns the value it holds there.
    ///
    /// Every point no definition of the key reaches sees this value, in every
    /// part of the walk, so it is not undone.
    pub fn arrive(&mut self, key: u32, value: V) -> V {
        *self.keys.slot(key).arrived.get_or_insert(value)
    }

    /// Binds `name` to `value`, a value `key` was given here: a read of the
    /// name resolves to it wherever this point dominates the read, and no
    /// handler phi of the key stands between ([`Self::resolve`]).
    pub fn bind(&mut self, name: SsaVarId, value: V, key: u32) {
        let depth = self.keys.get(key).depth;
        self.names
            .entry(name)
            .or_default()
            .push((value, key, depth));
        self.undo.push(Undo::Bind(name));
    }

    /// Returns the value `name` is bound to here, if a binding is in scope
    /// and no handler phi of its key was placed after it: the throw may have
    /// happened before the bound definition ran.
    #[must_use]
    pub fn resolve(&self, name: SsaVarId) -> Option<V> {
        let &(value, key, depth) = self.names.get(&name)?.last()?;
        let barrier = self.barriers.get(&key).and_then(|depths| depths.last());
        barrier
            .is_none_or(|barrier| depth > *barrier)
            .then_some(value)
    }

    /// Gives `key` the value `value`, recording what it replaced.
    fn set(&mut self, key: u32, value: V) {
        let slot = self.keys.slot(key);
        let before = slot.value.replace(value);
        slot.depth = slot.depth.saturating_add(1);
        self.undo.push(Undo::Set { key, before });
    }

    /// Makes the newest value of `key`, a handler's phi, a barrier for the
    /// names bound before it.
    fn barrier(&mut self, key: u32) {
        let depth = self.keys.get(key).depth;
        self.barriers.entry(key).or_default().push(depth);
        self.undo.push(Undo::Barrier(key));
    }

    /// Undoes every change past the first `mark`.
    fn undo_to(&mut self, mark: usize) {
        while self.undo.len() > mark {
            let Some(change) = self.undo.pop() else {
                break;
            };
            match change {
                Undo::Set { key, before } => {
                    let slot = self.keys.slot(key);
                    slot.value = before;
                    slot.depth = slot.depth.saturating_sub(1);
                }
                Undo::Bind(name) => {
                    if let Some(bindings) = self.names.get_mut(&name) {
                        bindings.pop();
                    }
                }
                Undo::Barrier(key) => {
                    if let Some(depths) = self.barriers.get_mut(&key) {
                        depths.pop();
                    }
                }
            }
        }
    }
}

/// What a walk gathers for one placed phi, as its operands in the order the
/// walk met them.
struct Gathered<V> {
    /// The value each live predecessor's transfer carries, `None` where
    /// nothing reaches, by the predecessor's position among the block's
    /// transfers; an empty slot is a predecessor the walk did not visit.
    carried: Vec<Option<Operand<V>>>,
    /// For each live block throwing to the phi's block, what the key held on
    /// entry to it and each value it defined, in order.
    thrown: Vec<Operand<V>>,
}

impl Graph {
    /// Reads the graph facts of `ssa` a construction needs.
    ///
    /// Dominance runs over every edge, a throw's to its handler included, and
    /// is a forest: each place control enters the function roots a tree of
    /// the live blocks no earlier root reaches, the entry's first. Rooting at
    /// the entry alone left a region only a handler or a preservation root
    /// leads into unwalked.
    #[must_use]
    pub fn of<T: Target>(ssa: &SsaFunction<T>) -> Self {
        Self::of_cfg(&SsaCfg::from_ssa(ssa))
    }

    /// Reads the graph facts of the function `cfg` is the flow view of
    /// ([`Self::of`]), for a caller that has the view at hand.
    #[must_use]
    pub fn of_cfg<T: Target>(cfg: &SsaCfg<'_, T>) -> Self {
        let ssa = cfg.ssa();
        let entries = cfg.roots();
        let block_count = cfg.block_count();
        let live = entries.live_blocks(cfg);
        let is_live = |block: usize| block < block_count && live.contains(block);

        let mut roots = Vec::new();
        let mut trees = Vec::new();
        // The tree that claimed each block, by its position in `trees`.
        let mut claimed_by = vec![usize::MAX; block_count];
        let mut frontier_rows = vec![Vec::new(); block_count];
        for root in entries.entries() {
            if !is_live(root) || claimed_by.get(root).is_some_and(|tree| *tree != usize::MAX) {
                continue;
            }
            let tree = compute_dominators(cfg, NodeId::new(root));
            let tree_frontiers = compute_dominance_frontiers(cfg, &tree);
            for block in live.iter() {
                if let Some(slot) = claimed_by.get_mut(block)
                    && *slot == usize::MAX
                    && tree.is_reachable(NodeId::new(block))
                {
                    *slot = trees.len();
                    if let Some(row) = frontier_rows.get_mut(block) {
                        row.extend_from_slice(tree_frontiers.of(block));
                    }
                }
            }
            trees.push(tree);
            roots.push(root);
        }
        let mut scratch: Vec<usize> = Vec::new();
        let children = Adjacency::from_rows(block_count, |block, row| {
            let Some(tree) = claimed_by.get(block).and_then(|index| trees.get(*index)) else {
                return;
            };
            scratch.clear();
            scratch.extend(
                tree.children(NodeId::new(block))
                    .iter()
                    .map(|child| child.index())
                    .filter(|&child| claimed_by.get(child) == claimed_by.get(block)),
            );
            scratch.sort_unstable();
            row.extend_from_slice(&scratch);
        });

        // Once each, in order: a predecessor transferring here on two of its
        // edges owes one operand.
        let transfers = Adjacency::from_rows(block_count, |block, row| {
            if !is_live(block) {
                return;
            }
            scratch.clear();
            for &pred in cfg.terminator_predecessors(block) {
                if is_live(pred) && !scratch.contains(&pred) {
                    scratch.push(pred);
                }
            }
            row.extend_from_slice(&scratch);
        });
        let successors = Adjacency::from_walk(block_count, (0, 0), |visit| {
            for block in 0..block_count {
                for (slot, &pred) in transfers.row(block).iter().enumerate() {
                    visit(pred, (block, slot));
                }
            }
        });
        let predecessors = Adjacency::from_rows(block_count, |block, row| {
            if is_live(block) {
                row.extend(
                    cfg.block_predecessors(block)
                        .iter()
                        .copied()
                        .filter(|&pred| is_live(pred)),
                );
            }
        });

        let mut handlers = BitSet::new(block_count);
        let mut throws: Vec<(usize, Vec<usize>)> = Vec::new();
        for root in entries.flow_roots() {
            if !is_live(root.block) || handlers.contains(root.block) {
                continue;
            }
            handlers.insert(root.block);
            let sources: Vec<usize> = entries
                .exceptional_predecessors(root.block)
                .iter()
                .copied()
                .filter(|&source| is_live(source))
                .collect();
            throws.push((root.block, sources));
        }
        let throws_to = Adjacency::from_walk(block_count, 0, |visit| {
            for (throw, (_, sources)) in throws.iter().enumerate() {
                for &source in sources {
                    visit(source, throw);
                }
            }
        });

        let leaves = live
            .iter()
            .filter_map(|block| {
                ssa.block(block)
                    .and_then(|this| match this.control_terminator() {
                        Some(SsaOp::Leave { target }) => Some((block, *target)),
                        _ => None,
                    })
            })
            .collect();

        let entry_dominators = (roots.first() == Some(&RootedGraph::entry(cfg).index()))
            .then(|| trees.into_iter().next())
            .flatten();
        Self {
            live,
            roots,
            entry_dominators,
            children,
            frontiers: DominanceFrontiers::from_rows(frontier_rows),
            transfers,
            successors,
            predecessors,
            throws,
            throws_to,
            handlers,
            leaves,
        }
    }

    /// Dominance from the function's entry, over every block the entry
    /// reaches: the first tree of the forest the construction walks. `None`
    /// where the entry reaches no live block.
    #[must_use]
    pub fn entry_dominators(&self) -> Option<&DominatorTree> {
        self.entry_dominators.as_ref()
    }

    /// Returns where each key in `accesses` that `solved` admits is live: the
    /// blocks it is live into.
    ///
    /// A throw can happen anywhere in its block, before the block's own
    /// definitions included, so a key live into a handler is live into every
    /// block that throws to it ([`Liveness::through_throws`]).
    ///
    /// # Arguments
    ///
    /// * `accesses` - Each key's reads and definitions, by block.
    /// * `solved` - Whether a key's liveness is asked; one not asked is live
    ///   nowhere.
    #[must_use]
    pub fn liveness(
        &self,
        accesses: BTreeMap<u32, GroupAccesses>,
        solved: impl Fn(u32) -> bool,
    ) -> BTreeMap<u32, BTreeSet<usize>> {
        let mut liveness = Liveness::solve(accesses, &self.predecessors, solved);
        if !self.throws.is_empty() {
            liveness.through_throws(&self.throws, &self.predecessors);
        }
        liveness.into_live_in()
    }

    /// Returns where phis go for the keys `defs` defines, as `(block, key)`:
    /// key by key, each key's blocks in order, then the handler entries no
    /// frontier reached.
    ///
    /// A key gets a phi at the iterated dominance frontier of the blocks
    /// defining it, and at each handler entry a block that throws to it
    /// defines it in, which is itself a definition the frontiers spread. A
    /// block ending in `leave` defines what it holds at its target too: the
    /// transfer runs the regions' finallys first, so no edge of its own shows
    /// it. Only where the key is live, when `live_in` says: a key without a
    /// set of its own is live wherever a phi would go.
    ///
    /// # Arguments
    ///
    /// * `defs` - Each key's defining blocks.
    /// * `live_in` - The blocks each key is live into, or `None` to place
    ///   unpruned.
    /// * `probe` - What placement asks, every so many frontier steps, whether
    ///   to stop.
    ///
    /// # Errors
    ///
    /// [`Interrupted`] where the probe stopped placement.
    pub fn place(
        &self,
        defs: &BTreeMap<u32, BTreeSet<usize>>,
        live_in: Option<&BTreeMap<u32, BTreeSet<usize>>>,
        probe: Probe<'_>,
    ) -> Result<Vec<(usize, u32)>, Interrupted> {
        let live_at = |key: u32, block: usize| {
            live_in.is_none_or(|live| live.get(&key).is_none_or(|blocks| blocks.contains(&block)))
        };
        let is_live =
            |block: usize| block < self.children.node_count() && self.live.contains(block);

        let mut rooted: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        if !self.throws.is_empty() {
            // Each block's handlers, so a key asks only those of the blocks
            // that define it.
            for (key, blocks) in defs {
                let mut handlers: BTreeSet<usize> = BTreeSet::new();
                for &block in blocks {
                    for &throw in self.throws_to.row(block) {
                        if let Some((handler, _)) = self.throws.get(throw) {
                            handlers.insert(*handler);
                        }
                    }
                }
                for handler in handlers {
                    if live_at(*key, handler) {
                        rooted.entry(*key).or_default().push(handler);
                    }
                }
            }
        }

        let mut placements: Vec<(usize, u32)> = Vec::new();
        // The handler entries each key's frontier did not reach.
        let mut unplaced: Vec<(usize, u32)> = Vec::new();
        let mut steps = 0usize;
        // Which key last reached each block, through a frontier and from the
        // worklist: one array of each serves every key, stamped with the
        // key's position, with no set to allocate per key.
        let block_count = self.children.node_count();
        let mut reached = vec![usize::MAX; block_count];
        let mut queued = vec![usize::MAX; block_count];
        let mut frontier: Vec<usize> = Vec::new();
        let mut pending: Vec<usize> = Vec::new();
        for (stamp, (key, blocks)) in defs.iter().enumerate() {
            let handlers = rooted.get(key).into_iter().flatten().copied();
            pending.clear();
            for block in blocks.iter().copied().chain(handlers) {
                if let Some(slot) = queued.get_mut(block)
                    && *slot != stamp
                {
                    *slot = stamp;
                    pending.push(block);
                }
            }
            frontier.clear();
            while let Some(block) = pending.pop() {
                steps = steps.saturating_add(1);
                if probe.interrupted_at(steps) {
                    return Err(Interrupted);
                }
                let leave = self.leaves.get(&block).copied();
                for target in self.frontiers.of(block).iter().copied().chain(leave) {
                    if !is_live(target) {
                        continue;
                    }
                    if let Some(slot) = reached.get_mut(target)
                        && *slot != stamp
                    {
                        *slot = stamp;
                        frontier.push(target);
                    }
                    if let Some(slot) = queued.get_mut(target)
                        && *slot != stamp
                    {
                        *slot = stamp;
                        pending.push(target);
                    }
                }
            }
            frontier.sort_unstable();
            for &block in &frontier {
                if live_at(*key, block) {
                    placements.push((block, *key));
                }
            }
            for &handler in rooted.get(key).into_iter().flatten() {
                let placed = frontier.binary_search(&handler).is_ok() && live_at(*key, handler);
                if !placed {
                    unplaced.push((handler, *key));
                }
            }
        }
        unplaced.sort_unstable_by_key(|&(handler, key)| (key, handler));
        unplaced.dedup();
        placements.extend(unplaced);
        Ok(placements)
    }

    /// Walks the dominator forest once with `visitor`, giving each phi
    /// `placements` names its value, and returns each placed phi's operands
    /// and the entries and exits `asked` names.
    ///
    /// Per block: its placed phis, each a barrier for its key's names at a
    /// handler entry; then [`Visitor::enter`]; then [`Visitor::block`]. A
    /// transfer carries what its block exits holding ([`Visitor::carried`]);
    /// a throw what the block was entered with and each value it defined.
    /// The walk keeps its own stack, so a deep tree costs no call depth.
    ///
    /// # Arguments
    ///
    /// * `placements` - The phis placed, as [`Self::place`] returns them.
    /// * `asked` - The entries and exits the caller reads.
    /// * `visitor` - The caller's side of the walk.
    pub fn walk<W: Visitor>(
        &self,
        placements: &[(usize, u32)],
        asked: &Asked,
        visitor: &mut W,
    ) -> Walked<W::Value> {
        /// A step of the walk.
        enum Step {
            /// A block entered.
            Enter(usize),
            /// The part of the forest a block dominates left: the undo log
            /// back to this length.
            Leave(usize),
        }
        let block_count = self.children.node_count();
        // Each block's placed phis, as their positions in `placements` and
        // their keys, in placement order.
        let at_block: Adjacency<(usize, u32)> =
            Adjacency::from_walk(block_count, (0, 0), |visit| {
                for (index, &(block, key)) in placements.iter().enumerate() {
                    visit(block, (index, key));
                }
            });
        let mut gathered: Vec<Gathered<W::Value>> = placements
            .iter()
            .map(|&(block, _)| Gathered {
                carried: (0..self.transfers.row(block).len()).map(|_| None).collect(),
                thrown: Vec::new(),
            })
            .collect();
        let mut entries = BTreeMap::new();
        let mut exits = BTreeMap::new();
        let mut visited = BitSet::new(block_count);
        let mut interrupted = false;
        let mut scope = Scope::new();
        visitor.start(&mut scope);
        let mut steps: Vec<Step> = Vec::new();
        for &root in &self.roots {
            if interrupted {
                break;
            }
            steps.push(Step::Enter(root));
            while let Some(step) = steps.pop() {
                let block = match step {
                    Step::Leave(mark) => {
                        scope.undo_to(mark);
                        continue;
                    }
                    Step::Enter(block) => block,
                };
                if block >= block_count || visited.contains(block) {
                    continue;
                }
                if visitor.interrupted() {
                    interrupted = true;
                    break;
                }
                visited.insert(block);
                let mark = scope.undo.len();
                let is_handler = self.handlers.contains(block);
                for &(_, key) in at_block.row(block) {
                    let value = visitor.phi(block, key);
                    scope.set(key, value);
                    if is_handler {
                        scope.barrier(key);
                    }
                }
                visitor.enter(block, &mut scope);

                // What each handler this block throws to merges, as the block
                // is entered.
                let owed = || {
                    self.throws_to
                        .row(block)
                        .iter()
                        .filter_map(|&throw| self.throws.get(throw))
                        .flat_map(|(handler, _)| at_block.row(*handler).iter().copied())
                };
                for (index, key) in owed() {
                    if let Some(phi) = gathered.get_mut(index) {
                        phi.thrown
                            .push((block, PhiEdge::Exceptional, scope.reaching(key)));
                    }
                }
                for &(_, key) in asked.entries.range((block, 0)..=(block, u32::MAX)) {
                    if let Some(value) = scope.reaching(key) {
                        entries.insert((block, key), value);
                    }
                }

                scope.defined.clear();
                scope.throwing = owed().next().is_some();
                visitor.block(block, &mut scope);

                for (index, key) in owed() {
                    if let Some(phi) = gathered.get_mut(index) {
                        phi.thrown.extend(
                            scope
                                .defined
                                .iter()
                                .filter(|(defined, _)| *defined == key)
                                .map(|(_, value)| (block, PhiEdge::Exceptional, Some(*value))),
                        );
                    }
                }
                for &(to, slot) in self.successors.row(block) {
                    for &(index, key) in at_block.row(to) {
                        let value = visitor
                            .carried(block, to, key, &scope)
                            .or_else(|| scope.reaching(key));
                        if let Some(operand) = gathered
                            .get_mut(index)
                            .and_then(|phi| phi.carried.get_mut(slot))
                        {
                            *operand = Some((block, PhiEdge::Normal, value));
                        }
                    }
                }
                for &(_, key) in asked.exits.range((block, 0)..=(block, u32::MAX)) {
                    if let Some(value) = scope.reaching(key) {
                        exits.insert((block, key), value);
                    }
                }

                steps.push(Step::Leave(mark));
                for &child in self.children.row(block).iter().rev() {
                    steps.push(Step::Enter(child));
                }
            }
        }

        let phis = gathered
            .into_iter()
            .map(|phi| {
                // In predecessor order, then by throwing block, each block's
                // own in the order it held them; the walk met the throws in
                // its order.
                let Gathered {
                    carried,
                    mut thrown,
                } = phi;
                if thrown.len() > 1 {
                    thrown.sort_by_key(|(source, _, _)| *source);
                }
                // Collected in place: the slots' own buffer holds the
                // operands.
                let mut operands: Vec<Operand<_>> = carried.into_iter().flatten().collect();
                operands.append(&mut thrown);
                operands
            })
            .collect();
        Walked {
            phis,
            entries,
            exits,
            visited,
            interrupted,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{Asked, Graph, Scope, Visitor};
    use crate::{
        interrupt::Probe,
        ir::{
            exception::{BlockRange, SsaExceptionHandler},
            function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
            phi::PhiEdge,
            variable::SsaVarId,
        },
        testing::{MockTarget, MockType},
    };

    /// What a test block does, in order.
    #[derive(Clone, Copy)]
    enum Action {
        /// Defines the key as the value, a definition a throw sees.
        Define(u32, usize),
        /// Holds the key as the value from the block's start.
        Hold(u32, usize),
        /// Reads the key, recording what reaches it.
        Read(u32),
        /// Binds the name to the value for the key.
        Bind(usize, usize, u32),
        /// Resolves the name, recording what it is bound to.
        Resolve(usize),
    }

    /// A visitor that does what each block's script says and records what
    /// it read; a phi's value is `1000 + block * 10 + key`.
    #[derive(Default)]
    struct Script {
        /// The script each block runs from its start.
        enter: BTreeMap<usize, Vec<Action>>,
        /// The script each block runs.
        blocks: BTreeMap<usize, Vec<Action>>,
        /// What each read and resolve saw, by block, in order.
        seen: BTreeMap<usize, Vec<Option<usize>>>,
    }

    impl Script {
        fn run(&mut self, block: usize, actions: &[Action], scope: &mut Scope<usize>) {
            for action in actions {
                match *action {
                    Action::Define(key, value) => scope.define(key, value),
                    Action::Hold(key, value) => scope.hold(key, value),
                    Action::Read(key) => {
                        self.seen
                            .entry(block)
                            .or_default()
                            .push(scope.reaching(key));
                    }
                    Action::Bind(name, value, key) => {
                        scope.bind(SsaVarId::from_index(name), value, key);
                    }
                    Action::Resolve(name) => {
                        self.seen
                            .entry(block)
                            .or_default()
                            .push(scope.resolve(SsaVarId::from_index(name)));
                    }
                }
            }
        }
    }

    impl Visitor for Script {
        type Value = usize;

        fn phi(&mut self, block: usize, key: u32) -> usize {
            1000 + block * 10 + key as usize
        }

        fn enter(&mut self, block: usize, scope: &mut Scope<usize>) {
            let actions = self.enter.get(&block).cloned().unwrap_or_default();
            self.run(block, &actions, scope);
        }

        fn block(&mut self, block: usize, scope: &mut Scope<usize>) {
            let actions = self.blocks.get(&block).cloned().unwrap_or_default();
            self.run(block, &actions, scope);
        }
    }

    /// `B0` branches to `B1` and `B2`, which join at `B3`.
    fn diamond() -> SsaFunction<MockTarget> {
        let spec = || SsaDefSpec::<MockTarget>::tmp(MockType::I32);
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder.ensure_block(3);
        builder
            .in_block(0, |block| {
                let condition = block.const_i32(spec(), 1)?;
                block.branch(condition, 1, 2)
            })
            .expect("B0 builds");
        for arm in [1, 2] {
            builder
                .in_block(arm, |block| block.jump(3))
                .expect("an arm builds");
        }
        builder
            .in_block(3, |block| block.ret(None))
            .expect("B3 builds");
        builder.finish().expect("the diamond is well-formed")
    }

    /// `B0` is protected and jumps to `B2`; `B1` is its handler. Both
    /// return.
    fn protected() -> SsaFunction<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder.ensure_block(2);
        builder
            .in_block(0, |block| block.jump(2))
            .expect("B0 builds");
        for block_idx in [1, 2] {
            builder
                .in_block(block_idx, |block| block.ret(None))
                .expect("the block builds");
        }
        let mut ssa = builder.finish().expect("the function is well-formed");
        ssa.set_exception_handlers(vec![SsaExceptionHandler {
            flags: 0,
            try_offset: 0,
            try_length: 0,
            handler_offset: 0,
            handler_length: 0,
            class_token_or_filter: 0,
            protected_range: BlockRange::new(0, 1),
            handler_range: BlockRange::new(1, 2),
            filter_range: None,
            selector: None,
            guards_itself: false,
        }]);
        ssa
    }

    /// Where `graph` places phis for `defs`, uninterrupted.
    fn place(
        graph: &Graph,
        defs: &BTreeMap<u32, BTreeSet<usize>>,
        live_in: Option<&BTreeMap<u32, BTreeSet<usize>>>,
    ) -> Vec<(usize, u32)> {
        graph
            .place(defs, live_in, Probe::none())
            .expect("nothing interrupts placement")
    }

    /// The defining blocks of key 0.
    fn defined_in(blocks: &[usize]) -> BTreeMap<u32, BTreeSet<usize>> {
        BTreeMap::from([(0, blocks.iter().copied().collect())])
    }

    /// A key defined on one arm of a diamond gets its phi at the join, and
    /// only where it is live when the liveness says.
    #[test]
    fn a_phi_goes_at_the_join_where_the_key_is_live() {
        let graph = Graph::of(&diamond());
        let defs = defined_in(&[1]);
        assert_eq!(place(&graph, &defs, None), vec![(3, 0)]);
        let dead = BTreeMap::from([(0, BTreeSet::new())]);
        assert!(place(&graph, &defs, Some(&dead)).is_empty(), "read nowhere");
        let live = BTreeMap::from([(0, BTreeSet::from([3]))]);
        assert_eq!(place(&graph, &defs, Some(&live)), vec![(3, 0)]);
    }

    /// A handler that a single protected block dominates is in no frontier,
    /// yet merges what the block held: the key the block defines gets a phi
    /// there.
    #[test]
    fn a_handler_merges_what_a_block_throwing_to_it_defines() {
        let graph = Graph::of(&protected());
        assert_eq!(place(&graph, &defined_in(&[0]), None), vec![(1, 0)]);
        assert!(
            place(&graph, &defined_in(&[2]), None).is_empty(),
            "a block outside the region throws nothing to the handler"
        );
    }

    /// A transfer carries what its block exits holding; a throw what the
    /// block was entered with and each value it defines, but not what it holds
    /// from its start as a definition of its own.
    #[test]
    fn operands_state_each_transfer_and_every_value_a_throw_may_bring() {
        let ssa = diamond();
        let graph = Graph::of(&ssa);
        let mut script = Script::default();
        script.blocks.insert(0, vec![Action::Define(0, 5)]);
        script
            .blocks
            .insert(1, vec![Action::Define(0, 7), Action::Read(0)]);
        script.blocks.insert(3, vec![Action::Read(0)]);
        let placements = place(&graph, &defined_in(&[0, 1]), None);
        let walked = graph.walk(&placements, &Asked::default(), &mut script);
        assert_eq!(placements, vec![(3, 0)]);
        assert_eq!(
            walked.phis,
            vec![vec![
                (1, PhiEdge::Normal, Some(7)),
                (2, PhiEdge::Normal, Some(5)),
            ]]
        );
        assert_eq!(script.seen.get(&1), Some(&vec![Some(7)]));
        assert_eq!(
            script.seen.get(&3),
            Some(&vec![Some(1030)]),
            "the join's phi"
        );

        let graph = Graph::of(&protected());
        let mut script = Script::default();
        script.enter.insert(0, vec![Action::Hold(0, 3)]);
        script
            .blocks
            .insert(0, vec![Action::Define(0, 4), Action::Define(0, 6)]);
        script.blocks.insert(1, vec![Action::Read(0)]);
        let placements = place(&graph, &defined_in(&[0]), None);
        let walked = graph.walk(&placements, &Asked::default(), &mut script);
        assert_eq!(
            walked.phis,
            vec![vec![
                (0, PhiEdge::Exceptional, Some(3)),
                (0, PhiEdge::Exceptional, Some(4)),
                (0, PhiEdge::Exceptional, Some(6)),
            ]],
            "the value held from the start, then each definition"
        );
        assert_eq!(script.seen.get(&1), Some(&vec![Some(1010)]));
    }

    /// A block's changes reach only the blocks it dominates; a value a key
    /// arrives as reaches everywhere nothing defines it.
    #[test]
    fn a_change_reaches_only_what_its_block_dominates() {
        let graph = Graph::of(&diamond());
        let mut script = Script::default();
        script.blocks.insert(0, vec![Action::Read(1)]);
        script
            .blocks
            .insert(1, vec![Action::Define(0, 7), Action::Read(0)]);
        script
            .blocks
            .insert(2, vec![Action::Read(0), Action::Read(1)]);
        let walked = graph.walk(&[], &Asked::default(), &mut script);
        assert_eq!(script.seen.get(&1), Some(&vec![Some(7)]));
        assert_eq!(
            script.seen.get(&2),
            Some(&vec![None, None]),
            "a sibling's definition does not reach"
        );
        assert_eq!(walked.visited.iter().collect::<Vec<_>>(), vec![0, 1, 2, 3]);

        let mut script = Script::default();
        script.blocks.insert(2, vec![Action::Read(1)]);
        let mut arrive = Arrive(&mut script);
        graph.walk(&[], &Asked::default(), &mut arrive);
        assert_eq!(script.seen.get(&2), Some(&vec![Some(9)]));
    }

    /// A [`Script`] whose key 1 arrives as 9.
    struct Arrive<'s>(&'s mut Script);

    impl Visitor for Arrive<'_> {
        type Value = usize;

        fn start(&mut self, scope: &mut Scope<usize>) {
            scope.arrive(1, 9);
        }

        fn phi(&mut self, block: usize, key: u32) -> usize {
            self.0.phi(block, key)
        }

        fn block(&mut self, block: usize, scope: &mut Scope<usize>) {
            self.0.block(block, scope);
        }
    }

    /// A name bound in a protected block does not reach its handler past the
    /// handler's phi for the key: the throw may have happened before the
    /// binding's definition ran. It still reaches a block the binding
    /// dominates on the ordinary path.
    #[test]
    fn a_handler_phi_is_a_barrier_for_the_names_bound_before_it() {
        let graph = Graph::of(&protected());
        let mut script = Script::default();
        script
            .blocks
            .insert(0, vec![Action::Define(0, 4), Action::Bind(40, 4, 0)]);
        script.blocks.insert(1, vec![Action::Resolve(40)]);
        script.blocks.insert(2, vec![Action::Resolve(40)]);
        let placements = place(&graph, &defined_in(&[0]), None);
        graph.walk(&placements, &Asked::default(), &mut script);
        assert_eq!(script.seen.get(&1), Some(&vec![None]), "behind the barrier");
        assert_eq!(script.seen.get(&2), Some(&vec![Some(4)]));
    }

    /// The entries and exits a caller asks for are what the key holds once
    /// a block's phis ran, and when it exits.
    #[test]
    fn asked_entries_and_exits_are_answered() {
        let graph = Graph::of(&diamond());
        let mut script = Script::default();
        script.blocks.insert(1, vec![Action::Define(0, 7)]);
        let placements = place(&graph, &defined_in(&[1]), None);
        let asked = Asked {
            entries: BTreeSet::from([(1, 0), (3, 0)]),
            exits: BTreeSet::from([(1, 0), (2, 0)]),
        };
        let walked = graph.walk(&placements, &asked, &mut script);
        assert_eq!(walked.entries, BTreeMap::from([((3, 0), 1030)]));
        assert_eq!(walked.exits, BTreeMap::from([((1, 0), 7)]));
    }
}

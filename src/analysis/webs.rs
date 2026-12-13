//! Webs: the SSA values that can be one variable, and the interference test
//! that decides them.
//!
//! A host that turns SSA back into variables - a lowering that coalesces
//! values into locals, an identity that names a register's successive values
//! as one - asks one question of every pair it would merge: may these two be
//! one variable? [`Gathering`] answers it for a whole function at once: it
//! joins each phi operand the caller accepts into the phi result's web, then
//! offers the values of each storage [`Group`] to each other first-fit, under
//! one interference test. The caller only says what to join, what it folds
//! into its uses, and which values it knows cannot be one variable whatever
//! their lives (two whose types admit no one type, say).
//!
//! # Why the obvious shortcut is wrong
//!
//! "Coalesce when the operand's only use is the phi" is unsound, and it is
//! unsound in exactly the case that matters - a loop:
//!
//! ```text
//! P:  v = 1
//!     ... use r ...      <- r still live after v's definition
//!     goto J
//! J:  r = phi(..., v@P)
//! ```
//!
//! `v` is single-use, but `r` is live past `v`'s definition inside `P`, so the
//! two overlap. Merging them puts two simultaneously-live values in one local:
//! wrong code, silently, and the SSA stays structurally valid so the verifier
//! sees nothing. The interference test is not optional.
//!
//! # The test
//!
//! Chaitin's condition, which is exact in SSA because each value has exactly
//! one definition: **two values interfere when one is live at the other's
//! definition point.** Liveness is [`LiveVariables`]', which places a phi
//! operand's use at the *predecessor's outgoing edge* rather than at the join -
//! the convention this depends on, and the one a def-use index does not use.
//!
//! A group kept in memory ([`Group::in_memory`]) adds one more definition: an
//! instruction that may write memory may write it, so a value still read after
//! one is not the group's there ([`Gathered::detached`]). An abstract local
//! shared with values outside the physical group cannot use its storage name:
//! those other definitions would introduce writes to the slot.

use std::{iter::once, mem};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::{
    analysis::{
        DefUseIndex, SsaCfg,
        budget::Unfinished,
        context::AnalysisContext,
        dataflow::{AnalysisResults, DataFlowSolver, LiveVariables, LivenessResult},
    },
    bitset::BitSet,
    classes::Classes,
    ir::{
        SsaFunction,
        ops::CallEffects,
        phi::PhiOperand,
        variable::{SsaVarId, UseSite},
    },
    target::Target,
};

/// Liveness, solved once per function.
type Liveness = AnalysisResults<LivenessResult>;

/// The webs under construction: the classes, and the members of each.
struct Webs {
    /// Which class each value is in.
    classes: Classes,
    /// Each class's members, stored at its root.
    ///
    /// Inline capacity one: a class is a singleton until it merges, and it is
    /// still a singleton for most values when the pass finishes - one heap
    /// allocation per SSA value, in every function, bought nothing.
    members: Vec<SmallVec<[SsaVarId; 1]>>,
    /// Each class's kinds ([`Conflicts::kinds`]), stored at its root: the web
    /// conflicts with another wherever two of their kinds do.
    kinds: Vec<SmallVec<[u32; 1]>>,
    /// Whether a class holds a value that interferes with every other
    /// ([`Interference::universal`]), stored at its root.
    universal: Vec<bool>,
    /// Whether a class holds a value that is a variable of its own
    /// ([`Gathering::anchored`]), stored at its root.
    anchored: Vec<bool>,
    /// What probing each class costs, stored at its root: its members and
    /// their neighbours ([`Interference::neighbours`]) together.
    weights: Vec<usize>,
    /// The neighbours the joins have looked at, counted for the tests: the
    /// work a gathering does, which the machine's load does not change.
    #[cfg(test)]
    looked_at: usize,
}

impl Webs {
    /// Creates `count` singleton webs, each of its value's kind and
    /// universality as `interference` decides them, and anchored where
    /// `anchored` names it.
    fn new<T: Target>(
        count: usize,
        interference: &Interference<'_, T>,
        anchored: &[usize],
    ) -> Self {
        let mut held = vec![false; count];
        for &value in anchored {
            if let Some(flag) = held.get_mut(value) {
                *flag = true;
            }
        }
        Self {
            classes: Classes::new(count),
            members: (0..count)
                .map(|index| SmallVec::from_buf([SsaVarId::from_index(index)]))
                .collect(),
            kinds: (0..count)
                .map(|index| interference.kind(index).into_iter().collect())
                .collect(),
            universal: (0..count)
                .map(|index| interference.universal.get(index).copied().unwrap_or(false))
                .collect(),
            anchored: held,
            weights: (0..count)
                .map(|index| {
                    interference
                        .neighbours
                        .get(index)
                        .map_or(0, Vec::len)
                        .saturating_add(1)
                })
                .collect(),
            #[cfg(test)]
            looked_at: 0,
        }
    }

    /// Whether a storage group may offer `b`'s web to `a`'s: always, unless
    /// either holds a variable of its own ([`Gathering::anchored`]), which
    /// takes in only a web one of whose members is computed from one of its
    /// own, or one of whose own is computed from a member of the other.
    fn derives<T: Target>(&mut self, a: usize, b: usize, defuse: &DefUseIndex<T>) -> bool {
        let (left, right) = (self.classes.find(a), self.classes.find(b));
        if left == right {
            return true;
        }
        let anchored = |root: usize| self.anchored.get(root).copied().unwrap_or(false);
        if !anchored(left) && !anchored(right) {
            return true;
        }
        // A value is in the other web where its class's root is that web's:
        // the members are kept at the root, and nothing else is.
        let Self {
            classes, members, ..
        } = self;
        let mut reads = |readers: usize, read: usize| {
            members.get(readers).into_iter().flatten().any(|member| {
                defuse.def_op(*member).is_some_and(|op| {
                    let mut found = false;
                    op.for_each_use(|used| found |= classes.find(used.index()) == read);
                    found
                })
            })
        };
        reads(left, right) || reads(right, left)
    }

    /// Puts `a` and `b` in one web unless the two webs interfere.
    ///
    /// Webs are compared whole: a value that would come to share a local with
    /// three others is checked against all three, not only the one it was
    /// offered. Two webs interfere where a kind of one conflicts with a kind
    /// of the other, where either holds a value that interferes with every
    /// other, or where a member of the lighter has a neighbour in the heavier
    /// ([`Interference::neighbours`]), a web's weight being its members and
    /// their neighbours together ([`Self::weights`]). Each member and
    /// neighbour is on the lighter side of a merge at most logarithmically
    /// often, so the merges cost the interference's size, not the square of
    /// the webs'; and a join refused costs no more than the lighter web, so a
    /// value offered to a web that interferes with thousands of others asks
    /// its own few neighbours, not the web's thousands.
    ///
    /// # Arguments
    ///
    /// * `a` - Index of a value in the first web.
    /// * `b` - Index of a value in the second web.
    /// * `interference` - The function's interference probe.
    ///
    /// # Returns
    ///
    /// Whether the two values now share a web, including when they already did.
    fn join<T: Target>(
        &mut self,
        a: usize,
        b: usize,
        interference: &mut Interference<'_, T>,
    ) -> bool {
        let (left, right) = (self.classes.find(a), self.classes.find(b));
        if left == right {
            return true;
        }
        if self.universal.get(left).copied().unwrap_or(false)
            || self.universal.get(right).copied().unwrap_or(false)
        {
            return false;
        }
        let kinds = |root: usize| self.kinds.get(root).cloned().unwrap_or_default();
        let (left_kinds, right_kinds) = (kinds(left), kinds(right));
        if left_kinds.iter().any(|a| {
            right_kinds
                .iter()
                .any(|b| interference.kinds_conflict(Some(*a), Some(*b)))
        }) {
            return false;
        }
        let weight = |root: usize| self.weights.get(root).copied().unwrap_or(0);
        let (lighter, heavier) = if weight(left) <= weight(right) {
            (left, right)
        } else {
            (right, left)
        };
        let Self {
            classes,
            members,
            #[cfg(test)]
            looked_at,
            ..
        } = self;
        for member in members.get(lighter).into_iter().flatten() {
            let neighbours = interference
                .neighbours
                .get(member.index())
                .map_or(&[][..], Vec::as_slice);
            for &neighbour in neighbours {
                #[cfg(test)]
                {
                    *looked_at = looked_at.saturating_add(1);
                }
                if classes.find(neighbour as usize) == heavier {
                    return false;
                }
            }
        }
        self.force_join(a, b);
        true
    }

    /// Returns the representative of `value`'s web.
    fn find(&mut self, value: usize) -> usize {
        self.classes.find(value)
    }

    /// Puts `a` and `b` in one web without asking whether they interfere.
    ///
    /// `a`'s root stays the web's representative; the members, the kinds and
    /// the universality of the other move to it, the smaller list into the
    /// larger.
    fn force_join(&mut self, a: usize, b: usize) {
        let (left, right) = (self.classes.find(a), self.classes.find(b));
        if left == right {
            return;
        }
        self.classes.union(left, right);
        let mut moved = self
            .members
            .get_mut(right)
            .map(mem::take)
            .unwrap_or_default();
        if let Some(into) = self.members.get_mut(left) {
            if into.len() < moved.len() {
                mem::swap(into, &mut moved);
            }
            into.extend(moved);
        }
        let moved = self.kinds.get_mut(right).map(mem::take).unwrap_or_default();
        if let Some(into) = self.kinds.get_mut(left) {
            for kind in moved {
                if !into.contains(&kind) {
                    into.push(kind);
                }
            }
        }
        if self.universal.get(right).copied().unwrap_or(false)
            && let Some(flag) = self.universal.get_mut(left)
        {
            *flag = true;
        }
        if self.anchored.get(right).copied().unwrap_or(false)
            && let Some(flag) = self.anchored.get_mut(left)
        {
            *flag = true;
        }
        let moved = self.weights.get_mut(right).map(mem::take).unwrap_or(0);
        if let Some(into) = self.weights.get_mut(left) {
            *into = into.saturating_add(moved);
        }
    }
}

/// What the lowering makes of the SSA, as far as sharing a local depends on it.
///
/// Two values may share a local only if neither is still to be read where the
/// other's local is written - a question about the listing, which the SSA
/// answers only for a value that becomes a row and is read where it is used.
/// Two decisions of the lowering move the answer, and both are recorded here.
/// A folded computation is rendered where its result is used, so its operands
/// are read there - possibly blocks later than the SSA reads them. And a phi
/// result is written again by the copy placed before each predecessor's
/// terminator, a copy that runs whichever successor is then taken.
struct Listing {
    /// For each value, the folded computations that read it, directly or
    /// through another fold. Each stands in for the value wherever it is live.
    readers: Vec<SmallVec<[SsaVarId; 2]>>,
    /// For each phi result, the predecessors its copies are placed in, each
    /// with the operand it copies.
    copies: FxHashMap<SsaVarId, SmallVec<[(usize, SsaVarId); 2]>>,
    /// For each block, the index of the terminator its copies are placed
    /// before; `None` for a block that falls through, whose copies close it.
    terminators: Vec<Option<usize>>,
    /// Every instruction that may write memory, as `(block, instruction)`
    /// in block and instruction order: each may change what a slot kept in
    /// memory holds. A call whose stated effects write nothing
    /// ([`CallEffects::writes_memory`]) is none: `strlen` of a buffer leaves
    /// every slot as it found it.
    memory_writes: Vec<(usize, usize)>,
}

impl Listing {
    /// Records what the lowering makes of `ssa`.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function being lowered.
    /// * `defuse` - Its definitions and uses.
    /// * `rowless` - For each value index, whether the lowering folds it into its
    ///   use; a missing entry is a value with a row of its own.
    fn of<T: Target>(ssa: &SsaFunction<T>, defuse: &DefUseIndex<T>, rowless: &[bool]) -> Self {
        let count = ssa.variable_count();
        // The folded computation a use sits in, when it sits in one. A phi
        // operand is read by a copy, which is a row.
        let folded_user = |site: &UseSite| -> Option<SsaVarId> {
            if site.is_phi_operand() {
                return None;
            }
            let user = ssa
                .blocks()
                .get(site.block())?
                .instructions()
                .get(site.index())?
                .op()
                .defs()
                .next()?;
            rowless
                .get(user.index())
                .copied()
                .unwrap_or(false)
                .then_some(user)
        };
        let readers = (0..count)
            .map(|index| {
                let mut found: SmallVec<[SsaVarId; 2]> = SmallVec::new();
                // A folded value is rendered at every use it has - one, or
                // each memory access that shares one address - and a use
                // folded in turn is rendered at its own uses, so the
                // computations rendered around this one are every fold
                // reachable through the uses, not one path.
                let mut pending: SmallVec<[SsaVarId; 2]> =
                    SmallVec::from_elem(SsaVarId::from_index(index), 1);
                while let Some(value) = pending.pop() {
                    for site in defuse.uses_of(value).unwrap_or_default() {
                        if let Some(reader) = folded_user(site)
                            && !found.contains(&reader)
                        {
                            found.push(reader);
                            pending.push(reader);
                        }
                    }
                }
                found
            })
            .collect();
        let copies = ssa
            .blocks()
            .iter()
            .flat_map(|block| block.phi_nodes())
            .map(|phi| {
                let copied = phi
                    .operands()
                    .iter()
                    .map(|operand| (operand.predecessor(), operand.value()))
                    .collect();
                (phi.result(), copied)
            })
            .collect();
        let terminators = ssa
            .blocks()
            .iter()
            .map(|block| {
                let instructions = block.instructions();
                instructions
                    .last()
                    .filter(|last| last.op().is_terminator())
                    .map(|_| instructions.len().saturating_sub(1))
            })
            .collect();
        let memory_writes = ssa
            .blocks()
            .iter()
            .enumerate()
            .flat_map(|(block, instructions)| {
                instructions
                    .instructions()
                    .iter()
                    .enumerate()
                    .filter(|(_, instruction)| {
                        let op = instruction.op();
                        op.effects().writes_memory()
                            && op
                                .as_call()
                                .and_then(|call| call.effects.as_ref())
                                .is_none_or(CallEffects::writes_memory)
                    })
                    .map(move |(index, _)| (block, index))
            })
            .collect();
        Self {
            readers,
            copies,
            terminators,
            memory_writes,
        }
    }

    /// Returns the folded computations that read `value`.
    fn readers(&self, value: SsaVarId) -> &[SsaVarId] {
        self.readers
            .get(value.index())
            .map_or(&[], |readers| readers.as_slice())
    }
}

/// A write of a value's local that [`Interference::decide`] asks about.
#[derive(Clone, Copy)]
enum Write {
    /// The value's definition; `at_top` for one at the top of its block, a
    /// phi result or an entry value.
    Definition {
        /// The value, by index.
        value: usize,
        /// Whether it is defined at the block's top.
        at_top: bool,
    },
    /// A phi result's copy of `operand`, before the block's terminator.
    Copy {
        /// The phi result, by index.
        value: usize,
        /// The operand copied on this edge.
        operand: SsaVarId,
    },
}

impl Write {
    /// The value whose local is written, by index.
    fn value(self) -> usize {
        match self {
            Self::Definition { value, .. } | Self::Copy { value, .. } => value,
        }
    }
}

/// One component's candidates in one block ([`Interference::decide`]): the
/// values that may be still to be read where a write of the component's
/// locals there happens, each with where in the block it can be.
#[derive(Default)]
struct Candidates {
    /// Values no instruction of the block defines, live past it or read in
    /// it, each with the last instruction that reads it there (`usize::MAX`
    /// for one live past the block).
    top: Vec<(SsaVarId, usize)>,
    /// Values live into the block, neither read in it nor live past it:
    /// asked by a write at its top alone.
    into: Vec<SsaVarId>,
    /// Values an instruction of the block defines, as `(defining
    /// instruction, value, last read)`, sorted by definition before a
    /// component's writes ask them.
    born: Vec<(usize, SsaVarId, usize)>,
    /// Values still read where the copies before the block's terminator run.
    late: Vec<SsaVarId>,
    /// The copies the block holds, as `(phi result, operand)`.
    copied: Vec<(SsaVarId, SsaVarId)>,
}

/// The interference test, decided once for every pair a gathering can ask.
///
/// Chaitin's condition, asked of the listing: two values interfere when either
/// is still to be read where the other's local is written. Merging two webs
/// asks it of every pair of their members, and the webs keep growing - over a
/// function of tens of thousands of values a register's web holds thousands,
/// and asking pair by pair is quadratic in them. So the answer is decided
/// once, value by value, as the values still to be read at each place a
/// value's local is written ([`Self::neighbours`]), and a merge asks only the
/// smaller web's neighbours whether they lie in the other.
///
/// Only pairs that could come to share a web are recorded: two values a
/// storage group, a phi operand offered to its result or a set that must
/// share links, directly or through others ([`Gathering::run`]'s
/// components). No other pair is ever asked.
struct Interference<'a, T: Target> {
    /// The analysis whose phi-out sets the probe consults.
    analysis: &'a LiveVariables,

    /// The solved liveness.
    live: &'a Liveness,

    /// Definitions and uses.
    defuse: &'a DefUseIndex<T>,

    /// Where the lowering reads and writes what the SSA does not say.
    listing: &'a Listing,

    /// What keeps two values apart whatever their lives.
    conflicts: Option<Conflicts<'a>>,

    /// Each value's neighbours: the values that interfere with it on its
    /// liveness, by index, sorted.
    neighbours: Vec<Vec<u32>>,

    /// Values with no definition the probe can place, which interfere with
    /// every other: merging blind is the failure this type exists to prevent.
    universal: Vec<bool>,

    /// Answers to whether two kinds conflict, keyed by the pair in order.
    kind_conflicts: FxHashMap<(u32, u32), bool>,

    /// For each value, whether it is still to be read after an instruction
    /// that may write memory ([`Self::outlives_a_memory_write`]), found the
    /// first time a value is asked.
    outlasting: Option<Vec<bool>>,

    /// The writes that are no reason a value kept in memory is not its
    /// place: those that store it there, and those that cannot change it.
    spared: Spared,

    /// The candidates asked about, counted for the tests.
    #[cfg(test)]
    asked: usize,
}

impl<'a, T: Target> Interference<'a, T> {
    /// Decides the interference among the values each component holds.
    ///
    /// # Arguments
    ///
    /// * `analysis` - The liveness analysis, for its phi-out sets.
    /// * `live` - The solved liveness.
    /// * `defuse` - Definitions and uses.
    /// * `listing` - What the lowering makes of the SSA.
    /// * `conflicts` - What keeps two values apart whatever their lives.
    /// * `component` - Each value index's component: only two values of one
    ///   component are ever asked about.
    /// * `spared` - The writes that are no reason a value kept in memory is
    ///   not its place ([`Group::holds`], [`Group::apart`]).
    fn new(
        analysis: &'a LiveVariables,
        live: &'a Liveness,
        defuse: &'a DefUseIndex<T>,
        listing: &'a Listing,
        conflicts: Option<Conflicts<'a>>,
        component: &[usize],
        spared: Spared,
    ) -> Self {
        let mut interference = Self {
            analysis,
            live,
            defuse,
            listing,
            conflicts,
            neighbours: vec![Vec::new(); component.len()],
            universal: vec![false; component.len()],
            kind_conflicts: FxHashMap::default(),
            outlasting: None,
            spared,
            #[cfg(test)]
            asked: 0,
        };
        interference.decide(component);
        interference
    }

    /// Records every interfering pair within a component
    /// ([`Self::neighbours`]).
    ///
    /// `who` is still to be read where `at`'s local is written when `who`, or a
    /// folded computation that reads it and stands in for it, is live there
    /// ([`Self::live_at_definition`], and after its copies in a predecessor,
    /// [`Self::read_after_copies`]). Only a value
    /// live out of the writing block, read by a successor's phi on its
    /// outgoing edge, live into it or read in it can be: those are the
    /// candidates each write is asked about.
    ///
    /// A write asks only the candidates of its own component that can be live
    /// where it happens. The writes are taken block by block, and each
    /// block's candidates are filed once by the components its writes are in
    /// ([`Candidates`]), from whichever is smaller: the values live there, or
    /// the members of those components and the folds that stand in for them.
    /// A component's writes in the block are then taken in order, and each
    /// asks the candidates defined before it and read after it: a loop
    /// header's thousands of phis, each a component of its own, each ask the
    /// few values of theirs, and a register's thousands of values in one
    /// block each ask what is live where it is written.
    fn decide(&mut self, component: &[usize]) {
        let count = component.len();
        // How many values each component holds: one alone is never asked.
        let mut sizes: FxHashMap<usize, usize> = FxHashMap::default();
        for &root in component {
            let size = sizes.entry(root).or_insert(0usize);
            *size = size.saturating_add(1);
        }
        let shared = |value: usize| {
            component
                .get(value)
                .is_some_and(|root| sizes.get(root).copied().unwrap_or(0) > 1)
        };
        // The values each fold stands in for: `who` is read wherever a fold
        // that reads it is.
        let mut stands_for: Vec<SmallVec<[u32; 2]>> = vec![SmallVec::new(); count];
        for who in 0..count {
            for reader in self.listing.readers(SsaVarId::from_index(who)) {
                if let (Some(slot), Ok(who)) =
                    (stands_for.get_mut(reader.index()), u32::try_from(who))
                {
                    slot.push(who);
                }
            }
        }
        // The components a candidate is asked for: its own, and those of the
        // values it stands in for.
        let roots_of = |reader: SsaVarId| -> SmallVec<[usize; 2]> {
            let stood = stands_for
                .get(reader.index())
                .map_or(&[][..], |values| values.as_slice());
            let mut roots: SmallVec<[usize; 2]> = once(reader.index())
                .chain(stood.iter().map(|&who| who as usize))
                .filter_map(|value| component.get(value).copied())
                .collect();
            roots.sort_unstable();
            roots.dedup();
            roots
        };
        // Each shared component's members, and what reading them with the
        // folds that stand in for them costs.
        let mut members: FxHashMap<usize, Vec<SsaVarId>> = FxHashMap::default();
        let mut weights: FxHashMap<usize, usize> = FxHashMap::default();
        for value in (0..count).filter(|&value| shared(value)) {
            if let Some(&root) = component.get(value) {
                let at = SsaVarId::from_index(value);
                members.entry(root).or_default().push(at);
                let weight = weights.entry(root).or_insert(0);
                *weight = weight
                    .saturating_add(1)
                    .saturating_add(self.listing.readers(at).len());
            }
        }
        // Each block's readers: every value an instruction there reads, a phi
        // operand aside, read on its incoming edge.
        let blocks = self.listing.terminators.len();
        let mut read_in: Vec<Vec<u32>> = vec![Vec::new(); blocks];
        for value in 0..count {
            let Ok(index) = u32::try_from(value) else {
                continue;
            };
            for site in self
                .defuse
                .uses_of(SsaVarId::from_index(value))
                .unwrap_or_default()
            {
                if !site.is_phi_operand()
                    && let Some(readers) = read_in.get_mut(site.block())
                    && readers.last() != Some(&index)
                {
                    readers.push(index);
                }
            }
        }
        // The copies each block holds, of every successor's phis: they run
        // together before its terminator, whichever edge it takes.
        let mut copied_in: Vec<Vec<(SsaVarId, SsaVarId)>> = vec![Vec::new(); blocks];
        for (&result, copies) in &self.listing.copies {
            for &(predecessor, operand) in copies {
                if let Some(held) = copied_in.get_mut(predecessor) {
                    held.push((result, operand));
                }
            }
        }
        // The writes of each shared value's local, by the block they are in:
        // its definition, and for a phi result the copy in each predecessor.
        let mut writes: Vec<Vec<Write>> = vec![Vec::new(); blocks];
        for value in (0..count).filter(|&value| shared(value)) {
            let at = SsaVarId::from_index(value);
            let Some(def) = self.defuse.def_site(at) else {
                if let Some(flag) = self.universal.get_mut(value) {
                    *flag = true;
                }
                continue;
            };
            if let Some(held) = writes.get_mut(def.block()) {
                held.push(Write::Definition {
                    value,
                    at_top: def.index().is_none(),
                });
            }
            for &(predecessor, operand) in self.listing.copies.get(&at).into_iter().flatten() {
                if let Some(held) = writes.get_mut(predecessor) {
                    held.push(Write::Copy { value, operand });
                }
            }
        }
        let mut seen = vec![usize::MAX; count];
        let mut stamp = 0usize;
        // Which block filed each candidate last, so a value reached from two
        // sources is filed once.
        let mut filed = vec![usize::MAX; count];
        // Which block last wanted each component, so whether a write of the
        // block is in a component is a lookup, however many the block holds.
        let mut wanted_in = vec![usize::MAX; count];
        let mut edges: Vec<(u32, u32)> = Vec::new();
        let mut asked: FxHashMap<usize, Candidates> = FxHashMap::default();
        for (block, held) in writes.iter_mut().enumerate() {
            if held.is_empty() {
                continue;
            }
            // The block's writes, component by component, each component's
            // in the order they happen: its top, its instructions, its copies.
            let order = |write: &Write| match *write {
                Write::Definition { value, .. } => {
                    let at = self.defuse.def_site(SsaVarId::from_index(value));
                    (
                        component.get(value).copied(),
                        at.and_then(|site| site.index())
                            .map_or(0, |index| index.saturating_add(1)),
                    )
                }
                Write::Copy { value, .. } => (component.get(value).copied(), usize::MAX),
            };
            held.sort_by_key(order);
            let mut wanted: SmallVec<[usize; 4]> = held
                .iter()
                .filter_map(|write| component.get(write.value()).copied())
                .collect();
            wanted.dedup();
            for &root in &wanted {
                if let Some(mark) = wanted_in.get_mut(root) {
                    *mark = block;
                }
            }
            let is_wanted = |root: usize| wanted_in.get(root) == Some(&block);
            let at_top = held
                .iter()
                .any(|write| matches!(write, Write::Definition { at_top: true, .. }));
            asked.clear();
            let readers = read_in.get(block).map_or(&[][..], Vec::as_slice);
            let live_out = self.live.out_state(block);
            let phi_out = self.analysis.phi_out_set(block);
            let live_in = self.live.in_state(block).filter(|_| at_top);
            // Where the copies run: before the terminator, or closing a block
            // that falls through, where only what is live past it is read.
            let copies_at = self
                .listing
                .terminators
                .get(block)
                .copied()
                .flatten()
                .unwrap_or(usize::MAX);
            let live_cost = live_out
                .map_or(0, LivenessResult::count)
                .saturating_add(phi_out.map_or(0, BitSet::count))
                .saturating_add(live_in.map_or(0, LivenessResult::count))
                .saturating_add(readers.len());
            let member_cost = wanted
                .iter()
                .map(|root| weights.get(root).copied().unwrap_or(0))
                .fold(0usize, usize::saturating_add);
            let mut found: Vec<SsaVarId> = Vec::new();
            if member_cost <= live_cost {
                // The members and their folds.
                for &root in &wanted {
                    for &member in members.get(&root).into_iter().flatten() {
                        found.push(member);
                        found.extend_from_slice(self.listing.readers(member));
                    }
                }
            } else {
                // The values live there.
                found.extend(live_out.into_iter().flat_map(LivenessResult::variables));
                found.extend(
                    phi_out
                        .into_iter()
                        .flat_map(BitSet::iter)
                        .map(SsaVarId::from_index),
                );
                found.extend(
                    readers
                        .iter()
                        .map(|&value| SsaVarId::from_index(value as usize)),
                );
                found.extend(live_in.into_iter().flat_map(LivenessResult::variables));
            }
            for reader in found {
                self.count_asked();
                let Some(mark) = filed.get_mut(reader.index()) else {
                    continue;
                };
                if *mark == block {
                    continue;
                }
                *mark = block;
                let last = if live_out.is_some_and(|state| state.is_live(reader))
                    || phi_out.is_some_and(|set| set.contains(reader.index()))
                {
                    Some(usize::MAX)
                } else {
                    self.defuse.last_read_in_block(reader, block)
                };
                let into = last.is_none() && live_in.is_some_and(|state| state.is_live(reader));
                if last.is_none() && !into {
                    continue;
                }
                let born = self
                    .defuse
                    .def_site(reader)
                    .filter(|site| site.block() == block)
                    .and_then(|site| site.index());
                for root in roots_of(reader) {
                    if !is_wanted(root) {
                        continue;
                    }
                    let candidates = asked.entry(root).or_default();
                    match (last, born) {
                        (None, _) => candidates.into.push(reader),
                        (Some(last), None) => candidates.top.push((reader, last)),
                        (Some(last), Some(born)) => candidates.born.push((born, reader, last)),
                    }
                    if last.is_some_and(|last| last >= copies_at) {
                        candidates.late.push(reader);
                    }
                }
            }
            for &(other, operand) in copied_in.get(block).into_iter().flatten() {
                self.count_asked();
                for root in roots_of(other) {
                    if is_wanted(root) {
                        asked.entry(root).or_default().copied.push((other, operand));
                    }
                }
            }
            let mut empty = Candidates::default();
            let mut written = 0usize;
            while let Some(first) = held.get(written) {
                let root = component.get(first.value()).copied();
                let end = held
                    .get(written..)
                    .map_or(0, |rest| {
                        rest.partition_point(|write| component.get(write.value()).copied() == root)
                    })
                    .saturating_add(written);
                let writes_of = held.get(written..end).unwrap_or_default();
                written = end;
                let Some(root) = root else {
                    continue;
                };
                let candidates = asked.get_mut(&root).unwrap_or(&mut empty);
                // Filed as they were found; swept in the order they are
                // defined.
                candidates.born.sort_unstable();
                let candidates = &*candidates;
                // What is live at the instruction being written, as the
                // writes go down the block: the values from above, and each
                // defined in the block once its definition is passed, each
                // until its last read is.
                let mut live: Vec<(SsaVarId, usize)> = candidates.top.clone();
                let mut born = candidates.born.iter().peekable();
                for write in writes_of {
                    let value = write.value();
                    let at = SsaVarId::from_index(value);
                    let Ok(at_index) = u32::try_from(value) else {
                        continue;
                    };
                    let record = |reader: SsaVarId, edges: &mut Vec<(u32, u32)>| {
                        let Ok(reader_index) = u32::try_from(reader.index()) else {
                            return;
                        };
                        let stood = stands_for
                            .get(reader.index())
                            .map_or(&[][..], |values| values.as_slice());
                        for &who in once(&reader_index).chain(stood) {
                            if who != at_index && component.get(who as usize) == Some(&root) {
                                edges.push((who.min(at_index), who.max(at_index)));
                            }
                        }
                    };
                    stamp = stamp.wrapping_add(1);
                    let asks: SmallVec<[SsaVarId; 8]> = match *write {
                        Write::Definition { at_top: true, .. } => candidates
                            .top
                            .iter()
                            .map(|&(reader, _)| reader)
                            .chain(candidates.into.iter().copied())
                            .collect(),
                        Write::Definition { .. } => {
                            let position = self
                                .defuse
                                .def_site(at)
                                .and_then(|site| site.index())
                                .unwrap_or(0);
                            while let Some(&&(defined, reader, last)) = born.peek() {
                                if defined > position {
                                    break;
                                }
                                live.push((reader, last));
                                born.next();
                            }
                            live.retain(|&(_, last)| last > position);
                            live.iter().map(|&(reader, _)| reader).collect()
                        }
                        Write::Copy { .. } => candidates.late.iter().copied().collect(),
                    };
                    for reader in asks {
                        self.count_asked();
                        if let Some(mark) = seen.get_mut(reader.index()) {
                            if *mark == stamp {
                                continue;
                            }
                            *mark = stamp;
                        }
                        let still_read = match *write {
                            Write::Definition { .. } => self.live_at_definition(reader, at),
                            Write::Copy { operand, .. } => {
                                reader != operand && self.read_after_copies(reader, block)
                            }
                        };
                        if still_read {
                            record(reader, &mut edges);
                        }
                    }
                    if let Write::Copy { operand, .. } = *write {
                        // Another phi result copied in the same block is
                        // written at the same point, and its local must hold
                        // its own operand on its edge while this one holds
                        // this operand on this one: one local for both holds
                        // whichever copy ran last on every edge, unless both
                        // copy one value.
                        for &(other, other_operand) in &candidates.copied {
                            self.count_asked();
                            if other != at && other_operand != operand {
                                record(other, &mut edges);
                            }
                        }
                    }
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        for (a, b) in edges {
            if let Some(list) = self.neighbours.get_mut(a as usize) {
                list.push(b);
            }
            if let Some(list) = self.neighbours.get_mut(b as usize) {
                list.push(a);
            }
        }
        for list in &mut self.neighbours {
            list.sort_unstable();
        }
    }

    /// Counts one candidate asked about, for the tests: the work deciding
    /// the interference does, which the machine's load does not change.
    fn count_asked(&mut self) {
        #[cfg(test)]
        {
            self.asked = self.asked.saturating_add(1);
        }
    }

    /// Returns whether `a` and `b` may not be one variable.
    ///
    /// Two reasons, both a C variable's: one of them is still to be read where
    /// the other's local is written, or the caller knows they are not one
    /// ([`Gathering::conflicts`]). A register that holds a table's address and
    /// then the value read through it holds the two at different times, and
    /// still holds two variables.
    #[cfg(test)]
    fn interferes(&mut self, a: SsaVarId, b: SsaVarId) -> bool {
        a != b
            && (self.kinds_conflict(self.kind(a.index()), self.kind(b.index()))
                || self.universal.get(a.index()).copied().unwrap_or(false)
                || self.universal.get(b.index()).copied().unwrap_or(false)
                || self.neighbours.get(a.index()).is_some_and(|list| {
                    u32::try_from(b.index()).is_ok_and(|b| list.binary_search(&b).is_ok())
                }))
    }

    /// The kind the caller gives `value` ([`Conflicts::kinds`]), `None` where
    /// it gives none.
    fn kind(&self, value: usize) -> Option<u32> {
        self.conflicts?.kinds.get(value).copied()
    }

    /// Whether a value of kind `a` and one of kind `b` may not share a web.
    fn kinds_conflict(&mut self, a: Option<u32>, b: Option<u32>) -> bool {
        let (Some(conflicts), Some(a), Some(b)) = (self.conflicts, a, b) else {
            return false;
        };
        *self
            .kind_conflicts
            .entry((a.min(b), a.max(b)))
            .or_insert_with(|| (conflicts.conflict)(a, b))
    }

    /// Returns whether `who` is live just after `at` is defined.
    ///
    /// Precise to the instruction inside the defining block. A value read by
    /// the very instruction that defines `at` dies there - `x = x + 1` reads the
    /// old value and writes the new - and a value defined later in the block
    /// does not exist yet; counting either as live keeps apart values that are
    /// one variable on the page. Past the block the solved liveness answers,
    /// including the values a successor's phi reads on the outgoing edge, which
    /// the copies before the terminator read.
    ///
    /// "Later in the block" includes every instruction when `at` is defined at
    /// the block's top - an entry value, or a phi result. The value a stack slot
    /// arrives with and the value the body then stores back into it
    /// (`arg_0 = arg_0 + 1`) are one variable, but asking whether the stored
    /// value is live at the top of the entry block used to answer from its reads
    /// further down that block, before it was ever defined: the two were kept
    /// apart, and the arrival lost the slot's name to a temporary nothing
    /// assigns (measured on `dash-riscv64`).
    fn live_at_definition(&self, who: SsaVarId, at: SsaVarId) -> bool {
        let Some(def) = self.defuse.def_site(at) else {
            return true;
        };
        let block = def.block();
        let born_later = self.defuse.def_site(who).is_some_and(|site| {
            site.block() == block
                && site
                    .index()
                    .is_some_and(|index| def.index().is_none_or(|position| index > position))
        });
        if born_later {
            return false;
        }
        let live_past_block = self
            .live
            .out_state(block)
            .is_some_and(|state| state.is_live(who))
            || self
                .analysis
                .phi_out_set(block)
                .is_some_and(|phi_uses| phi_uses.contains(who.index()));
        if live_past_block {
            return true;
        }
        // A phi operand is recorded at the *join*, because that is where the
        // operand syntactically sits, but it is read on the incoming edge - so
        // only instruction uses count as reads inside the block.
        match def.index() {
            // Defined at the top of the block: live there when it enters live
            // or anything in the block reads it.
            None => {
                self.live
                    .in_state(block)
                    .is_some_and(|state| state.is_live(who))
                    || self.defuse.last_read_in_block(who, block).is_some()
            }
            Some(position) => self
                .defuse
                .last_read_in_block(who, block)
                .is_some_and(|last| last > position),
        }
    }

    /// Returns whether `who` is still to be read after an instruction that
    /// may write memory runs: whether, kept in a slot a pointer can write, it
    /// could be read after the slot no longer holds it.
    ///
    /// A folded computation that reads `who` stands in for it, as it does for
    /// the pairwise test. An instruction that defines `who` is not one it
    /// outlives: a call's result is what the call leaves. Decided for every
    /// value the first time one is asked ([`Self::outlasting`]).
    fn outlives_a_memory_write(&mut self, who: SsaVarId) -> bool {
        if self.outlasting.is_none() {
            self.outlasting = Some(self.find_outlasting());
        }
        let outlasting = self.outlasting.as_deref().unwrap_or_default();
        once(who)
            .chain(self.listing.readers(who).iter().copied())
            .any(|reader| outlasting.get(reader.index()).copied().unwrap_or(false))
    }

    /// Finds, for each value, whether it is live just after some instruction
    /// that may write memory: defined before it, and read after it in its
    /// block or live out of the block.
    ///
    /// Each block's writes are asked once of what is live out of it, and each
    /// value's reads once of the writes before them in their block, where
    /// each value asking every write is the product of the two.
    fn find_outlasting(&mut self) -> Vec<bool> {
        let (listing, live, analysis, defuse) =
            (self.listing, self.live, self.analysis, self.defuse);
        let writes = listing.memory_writes.as_slice();
        let spared = mem::take(&mut self.spared);
        let mut outlasting = vec![false; self.universal.len()];
        // Live past a block that writes, it outlasts the block's last write
        // unless it is defined there at or after it.
        let mut first = 0usize;
        while let Some(&(block, _)) = writes.get(first) {
            let end = writes
                .get(first..)
                .map_or(0, |rest| rest.partition_point(|&(at, _)| at == block))
                .saturating_add(first);
            let in_block = writes.get(first..end).unwrap_or_default();
            let past = live
                .out_state(block)
                .into_iter()
                .flat_map(LivenessResult::variables)
                .chain(
                    analysis
                        .phi_out_set(block)
                        .into_iter()
                        .flat_map(BitSet::iter)
                        .map(SsaVarId::from_index),
                );
            for who in past {
                self.count_asked();
                // The block's last write but those that spare `who`.
                let Some(&(_, last)) = in_block
                    .iter()
                    .rev()
                    .find(|&&write| !spared.spares(who, write))
                else {
                    continue;
                };
                let born_late = defuse.def_site(who).is_some_and(|site| {
                    site.block() == block && site.index().is_some_and(|defined| defined >= last)
                });
                if !born_late && let Some(flag) = outlasting.get_mut(who.index()) {
                    *flag = true;
                }
            }
            first = end;
        }
        // Read in a block after a write there that follows its definition.
        for (value, flag) in outlasting.iter_mut().enumerate() {
            if *flag {
                continue;
            }
            let who = SsaVarId::from_index(value);
            let defined = defuse.def_site(who);
            for site in defuse
                .uses_of(who)
                .unwrap_or_default()
                .iter()
                .filter(|site| !site.is_phi_operand())
            {
                self.count_asked();
                let block = site.block();
                // The first write the read could follow: past the definition
                // when the value is defined in the block.
                let from = defined
                    .filter(|def| def.block() == block)
                    .and_then(|def| def.index())
                    .map_or(0, |index| index.saturating_add(1));
                let at = writes.partition_point(|&write| write < (block, from));
                let between = writes.get(at..).unwrap_or_default().iter().take_while(
                    |&&(write_block, index)| write_block == block && index < site.index(),
                );
                if between.clone().any(|&write| !spared.spares(who, write)) {
                    *flag = true;
                    break;
                }
            }
        }
        self.spared = spared;
        outlasting
    }

    /// Returns whether `who` is live just after instruction `index` of
    /// `block`: defined before it, and read after it in the block or live out
    /// of the block. The question [`Self::find_outlasting`] answers for every
    /// value at once, asked of one value and one instruction, for the tests.
    #[cfg(test)]
    fn live_after(&self, who: SsaVarId, block: usize, index: usize) -> bool {
        let born_there_or_later = self.defuse.def_site(who).is_some_and(|site| {
            site.block() == block && site.index().is_some_and(|defined| defined >= index)
        });
        if born_there_or_later {
            return false;
        }
        self.live
            .out_state(block)
            .is_some_and(|state| state.is_live(who))
            || self
                .analysis
                .phi_out_set(block)
                .is_some_and(|phi_uses| phi_uses.contains(who.index()))
            || self
                .defuse
                .last_read_in_block(who, block)
                .is_some_and(|last| last > index)
    }

    /// Returns whether `who` is still read after the copies placed in
    /// `predecessor`: its terminator reads it, or it leaves the block live
    /// along any edge, since the copies run on all of them.
    fn read_after_copies(&self, who: SsaVarId, predecessor: usize) -> bool {
        self.live
            .out_state(predecessor)
            .is_some_and(|state| state.is_live(who))
            || self
                .listing
                .terminators
                .get(predecessor)
                .copied()
                .flatten()
                .is_some_and(|terminator| {
                    self.defuse
                        .last_read_in_block(who, predecessor)
                        .is_some_and(|last| last >= terminator)
                })
    }

    /// Decides which phi results the lowering writes through a temporary: a
    /// result still read after its own copy in some predecessor.
    ///
    /// A copy that shares the result's local is never emitted, so it cannot
    /// overwrite anything and needs no temporary.
    ///
    /// # Arguments
    ///
    /// * `representative` - The finished coalescing, by value index.
    ///
    /// # Returns
    ///
    /// Whether each value index is a staged phi result.
    fn staged(&self, representative: &[usize]) -> Vec<bool> {
        let class = |value: SsaVarId| {
            representative
                .get(value.index())
                .copied()
                .unwrap_or(value.index())
        };
        let mut staged = vec![false; representative.len()];
        for (&result, copies) in &self.listing.copies {
            let needed = copies.iter().any(|&(predecessor, operand)| {
                class(operand) != class(result)
                    && once(result)
                        .chain(self.listing.readers(result).iter().copied())
                        .any(|reader| {
                            reader != operand && self.read_after_copies(reader, predecessor)
                        })
            });
            if needed && let Some(slot) = staged.get_mut(result.index()) {
                *slot = true;
            }
        }
        staged
    }
}

/// The values each phi a throw reaches must share with its result, for
/// [`Gathering::must_share`]: the phi's result and every value an exceptional
/// operand names ([`PhiOperand::exceptional`](crate::ir::PhiOperand::exceptional)),
/// one set per such phi, as value indices.
///
/// No copy runs on an exceptional edge: a throw leaves the protected block
/// wherever it happens, holding whatever the merged storage holds there, so
/// the handler reads the place the protected code wrote, and a copy placed at
/// the block's end would run on the normal path alone. A constant among them
/// is written into that place where it is defined.
#[must_use]
pub fn exceptional_shares<T: Target>(ssa: &SsaFunction<T>) -> Vec<Vec<usize>> {
    ssa.blocks()
        .iter()
        .flat_map(|block| block.phi_nodes())
        .filter_map(|phi| {
            let mut set: Vec<usize> = phi
                .operands()
                .iter()
                .filter(|operand| operand.is_exceptional())
                .map(|operand| operand.value().index())
                .collect();
            if set.is_empty() {
                return None;
            }
            set.push(phi.result().index());
            set.sort_unstable();
            set.dedup();
            (set.len() > 1).then_some(set)
        })
        .collect()
}

/// One gathering of values into webs: what is offered, and where it is read.
///
/// The engine both consumers run. The lowering's coalescing and the register
/// identity differ in the values the listing folds, in the storage groups they
/// offer, and in which phi operands may join their result - never in how a join
/// is decided.
pub struct Gathering<'g> {
    /// For each value index, whether the lowering renders it without a row of
    /// its own - folded into its use - so that its operands are read where it is.
    /// Empty when nothing is lowered.
    pub rowless: &'g [bool],
    /// The values kept in one place, each group offered to itself first-fit in
    /// the order given, after the phi joins.
    pub groups: Vec<Group>,
    /// What keeps two values from sharing a web however their lives fall -
    /// two whose recovered types admit no one type, say. `None` constrains
    /// nothing.
    pub conflicts: Option<Conflicts<'g>>,
    /// Sets of value indices that must be one variable, each one web before
    /// anything else is offered.
    ///
    /// They are joined without asking the interference test - the host knows
    /// the values are never live together in a way liveness cannot show, or
    /// that sharing one place is the only lowering there is. The values a
    /// throw delivers to a handler's phi are the case: no copy runs on an
    /// exceptional edge, so the handler reads the place the protected code
    /// wrote, and liveness, which puts an exceptional operand's use at the end
    /// of the throwing block, reports versions of one variable as overlapping
    /// when they hold the place one after the other. Everything offered
    /// afterwards is tested against the whole web, these members included.
    pub must_share: &'g [Vec<usize>],
    /// Value indices each of which is a variable of its own: its web takes in
    /// what a storage group alone offers only where one of the two is
    /// computed from the other, a member's definition reading a member of
    /// the other web.
    ///
    /// A parameter is the case. A register a parameter arrives in holds,
    /// after the parameter's last read, whatever the function computes next,
    /// and the parameter's update (`x = x + 1`, `p = p->next`) is the
    /// parameter again where an unrelated value is not: joined, the
    /// unrelated value's type declared the parameter. A phi still joins its
    /// operands as it would.
    pub anchored: &'g [usize],
}

/// What a caller knows keeps two values apart whatever their lives: each
/// value's kind, and which two kinds admit no one variable.
///
/// A conflict is a question of kinds, never of the values that carry them,
/// so a web is compared with another by the kinds each holds, however many
/// values carry them: a register's thousands of values over a large function
/// are a few types.
#[derive(Clone, Copy)]
pub struct Conflicts<'g> {
    /// Each value's kind, by value index; a value past the end has none and
    /// conflicts with nothing.
    pub kinds: &'g [u32],
    /// Whether a value of one kind and a value of another may not share a
    /// web; asked of a kind and itself too, for two values of one kind.
    pub conflict: &'g dyn Fn(u32, u32) -> bool,
}

/// Values kept in one place, offered to one another.
pub struct Group {
    /// The values, by index, in the order they are offered.
    pub values: Vec<usize>,
    /// Whether the place is a frame slot kept in memory, which a pointer may
    /// write where no access names it.
    ///
    /// A value read out of such a slot is its content only until something
    /// that may write memory runs; one still read after that is not the slot
    /// there, and is not offered to it ([`Gathered::detached`]). A shared
    /// abstract local also withholds this physical name if any member belongs
    /// outside this group or any physical member is stale. This preserves the
    /// abstract coalescing without introducing physical writes.
    pub in_memory: bool,
    /// The writes that store a member whole into the place, each by the
    /// member's index and the write's block and instruction: after one, the
    /// place holds that member, so the write is no reason the member is not
    /// the place there ([`Self::in_memory`]). A stack protector's canary,
    /// loaded and stored into its cell at once and compared at the end, is
    /// the cell throughout.
    pub holds: Vec<(usize, (usize, usize))>,
    /// The writes that cannot change the place, by block and instruction: a
    /// store the alias relation keeps apart from it, a global's or another
    /// slot's, which no member is any less the place after
    /// ([`Self::in_memory`]). A write the list does not name may change it.
    pub apart: Vec<(usize, usize)>,
}

/// The writes that are no reason a value kept in memory is not its place
/// there ([`Group::in_memory`]): those storing the value whole into it
/// ([`Group::holds`]), and those that cannot change it ([`Group::apart`]).
#[derive(Debug, Default)]
struct Spared {
    /// The writes storing each value into its place, by the value's index.
    holds: FxHashMap<usize, SmallVec<[(usize, usize); 1]>>,
    /// Each value's group, by the value's index, where the group names
    /// writes apart from its place: an index into [`Self::apart`].
    group: FxHashMap<usize, usize>,
    /// Each such group's writes apart from its place, sorted.
    apart: Vec<Vec<(usize, usize)>>,
}

impl Spared {
    /// The writes each value of `groups` kept in memory is spared.
    fn of(groups: &[Group]) -> Self {
        let mut spared = Self::default();
        for group in groups.iter().filter(|group| group.in_memory) {
            for &(value, at) in &group.holds {
                spared.holds.entry(value).or_default().push(at);
            }
            if group.apart.is_empty() {
                continue;
            }
            let mut apart = group.apart.clone();
            apart.sort_unstable();
            apart.dedup();
            let index = spared.apart.len();
            spared.apart.push(apart);
            for &value in &group.values {
                spared.group.insert(value, index);
            }
        }
        spared
    }

    /// Whether the write at `at` is no reason `who` is not its place.
    fn spares(&self, who: SsaVarId, at: (usize, usize)) -> bool {
        self.holds
            .get(&who.index())
            .is_some_and(|sites| sites.contains(&at))
            || self
                .group
                .get(&who.index())
                .and_then(|group| self.apart.get(*group))
                .is_some_and(|apart| apart.binary_search(&at).is_ok())
    }
}

/// The webs a [`Gathering`] found.
///
/// The empty value is the gathering that shares nothing: every value its own
/// web, nothing staged, nothing detached.
#[derive(Debug, Clone, Default)]
pub struct Gathered {
    /// Value index -> the index of the representative of its web.
    pub representative: Vec<usize>,
    /// Value index -> whether the value is a phi result the lowering writes
    /// through a temporary: one still read after its own copy in some
    /// predecessor, which no choice of webs can keep the copy from overwriting.
    pub staged: Vec<bool>,
    /// Value index -> whether the value's physical storage cannot name its
    /// shared abstract local. A stale content, a web member outside the physical
    /// group, or conflicting physical groups withhold the name. Sharing an
    /// abstract local does not authorize writes to addressable storage.
    pub detached: Vec<bool>,
    /// Why liveness gave no answer, where it did not: the webs were then
    /// gathered as though every value were live everywhere, which shares
    /// what the host requires and nothing more.
    pub unfinished: Option<Unfinished>,
    /// The neighbours the gathering's joins looked at, for the tests.
    #[cfg(test)]
    looked_at: usize,
    /// The candidates deciding the interference asked about, for the tests.
    #[cfg(test)]
    asked: usize,
}

impl Gathered {
    /// Returns the representative of `value`'s web: the value whose variable
    /// it shares.
    #[must_use]
    pub fn representative(&self, value: usize) -> usize {
        self.representative.get(value).copied().unwrap_or(value)
    }

    /// Returns whether the phi result `value` is written through a temporary.
    ///
    /// A phi's copies stand before each predecessor's terminator and run on
    /// every edge out of it. A result that is itself still read there - by the
    /// terminator, or along another edge - would be overwritten while the
    /// program still holds it, and no choice of webs can prevent that, because
    /// the conflict is between the result and itself. Such a result is copied
    /// into a temporary on every incoming edge and moved into its own variable
    /// where the phi stands.
    #[must_use]
    pub fn is_staged(&self, value: usize) -> bool {
        self.staged.get(value).copied().unwrap_or(false)
    }

    /// Returns whether `value` must withhold its physical storage name.
    ///
    /// Its shared abstract local contains a stale physical member or values
    /// outside that physical group, so the local cannot stand for its storage.
    #[must_use]
    pub fn is_detached(&self, value: usize) -> bool {
        self.detached.get(value).copied().unwrap_or(false)
    }

    /// The copies taking `ssa` out of SSA form places, as
    /// `(predecessor block, phi result, operand)` in phi order: the order the
    /// blocks, their phis and the phis' operands come in. Grouped by
    /// predecessor, each group is one
    /// [`ParallelCopy`](crate::analysis::copies::ParallelCopy).
    ///
    /// An operand that shares its result's web needs no copy: it would read
    /// and write one variable. A staged result is filled on every incoming
    /// edge, since it is moved out of its temporary where the phi stands
    /// whichever edge was taken - an operand sharing its web included.
    #[must_use]
    pub fn phi_copies<T: Target>(&self, ssa: &SsaFunction<T>) -> Vec<(usize, SsaVarId, SsaVarId)> {
        let mut copies = Vec::new();
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                let result = phi.result();
                for operand in phi.operands() {
                    let value = operand.value();
                    if !self.is_staged(result.index())
                        && self.representative(result.index()) == self.representative(value.index())
                    {
                        continue;
                    }
                    copies.push((operand.predecessor(), result, value));
                }
            }
        }
        copies
    }
}

impl Gathering<'_> {
    /// Gathers `ssa`'s values into webs.
    ///
    /// Each set [`Self::must_share`] names is one web first. Then each phi
    /// operand `joins_phi` accepts joins its result's web, and each group's
    /// values join the first web of the group they interfere with nothing in.
    /// Webs are compared whole: a value that would come to share a web with
    /// three others is checked against all three.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function whose values are gathered.
    /// * `defuse` - Its definitions and uses.
    /// * `context` - The host's context the liveness solve runs in: its
    ///   budget bounds it and its interrupt stops it
    ///   ([`Gathered::unfinished`]).
    /// * `joins_phi` - Given a phi result's index, an operand and the operand's
    ///   index, whether the operand is offered to the result's web.
    #[must_use]
    pub fn run<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        defuse: &DefUseIndex<T>,
        context: &AnalysisContext<'_>,
        joins_phi: impl Fn(usize, SsaVarId, usize) -> bool,
    ) -> Gathered {
        let count = ssa.variable_count();
        // A function with no phi and no group of two has nothing to gather, and
        // everything below - the exception-aware CFG, the liveness solve, one web
        // per value - is work whose answer is already known to be the identity.
        // This is a guard, not an optimisation: it belongs before the analysis,
        // not inside it.
        let has_phi = ssa
            .blocks()
            .iter()
            .any(|block| !block.phi_nodes().is_empty());
        if count == 0
            || (!has_phi
                && self.must_share.iter().all(|set| set.len() < 2)
                && self
                    .groups
                    .iter()
                    .all(|group| group.values.len() < 2 && !group.in_memory))
        {
            return Gathered {
                representative: (0..count).collect(),
                staged: vec![false; count],
                detached: vec![false; count],
                unfinished: None,
                #[cfg(test)]
                looked_at: 0,
                #[cfg(test)]
                asked: 0,
            };
        }

        // The exception-aware view, not the bare terminator relation: a handler
        // entry is reached by the runtime rather than by a terminator, so solving
        // over `SsaCfg` alone would treat handler code as unreachable and report
        // nothing live across it.
        let graph = SsaCfg::from_ssa(ssa);
        // Two instances: the solver consumes the analysis, and the OUT states it
        // returns are the *terminator* liveness - they do not include the values a
        // successor's phi reads on this block's outgoing edges. Those are exactly
        // the values a join must see, so `phi_out_set` is consulted alongside
        // them; see `Interference::live_at_definition`.
        let analysis = LiveVariables::new(ssa);
        // A liveness that gives no answer is every value live everywhere: every
        // pair interferes, and only what the host requires shares.
        let (live, unfinished) =
            match DataFlowSolver::new(LiveVariables::new(ssa)).solve(ssa, &graph, context) {
                Ok(live) => (live, None),
                Err(unfinished) => {
                    let all = LivenessResult::all(count);
                    let blocks = ssa.block_count();
                    (
                        AnalysisResults::new(vec![all.clone(); blocks], vec![all; blocks]),
                        Some(unfinished),
                    )
                }
            };
        let listing = Listing::of(ssa, defuse, self.rowless);
        // What could come to share a web: values a must-share set, an offered
        // phi operand or a storage group links, directly or through others.
        // Interference is decided within each, and asked nowhere else.
        // Phi webs chain: a result coalesced with an operand may itself be
        // another phi's operand, so the classes merge rather than being
        // decided pairwise.
        let mut components = Classes::new(count);
        let mut link = |a: usize, b: usize| {
            components.union(a, b);
        };
        for set in self.must_share {
            for pair in set.windows(2) {
                if let [a, b] = pair {
                    link(*a, *b);
                }
            }
        }
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                let Some(result) = ssa.var_index(phi.result()) else {
                    continue;
                };
                for operand in phi.operands() {
                    if let Some(index) = ssa.var_index(operand.value())
                        && joins_phi(result, operand.value(), index)
                    {
                        link(result, index);
                    }
                }
            }
        }
        for group in &self.groups {
            for pair in group.values.windows(2) {
                if let [a, b] = pair {
                    link(*a, *b);
                }
            }
        }
        let component: Vec<usize> = (0..count).map(|value| components.find(value)).collect();
        let mut interference = Interference::new(
            &analysis,
            &live,
            defuse,
            &listing,
            self.conflicts,
            &component,
            Spared::of(&self.groups),
        );
        let mut webs = Webs::new(count, &interference, self.anchored);

        // The sets the host requires first, unconditionally.
        for set in self.must_share {
            if let Some((&first, rest)) = set.split_first() {
                for &value in rest {
                    webs.force_join(first, value);
                }
            }
        }

        // Phi webs next: a phi copy is a row, and a storage group only decides a
        // name.
        //
        // A phi's operands are offered in the order of what refusing one costs,
        // and one costs more than the rest: an operand arriving from a block
        // with no instruction of its own.
        //
        // A refused operand leaves a copy in the block it arrives from. Where
        // that block holds nothing but its terminator - an edge the lift split,
        // between two blocks that have instructions of their own - the copy is
        // the only reason the block is written at all, and it reaches the
        // listing as a block of no size holding a copy and a jump. Refusing any
        // other operand costs its copy alone, written among rows that are there
        // anyway.
        //
        // Offered last, such an operand meets the class an earlier operand has
        // joined and is refused by what that class has brought in - a value it
        // interferes with, or one whose recovered type cannot be its own -
        // rather than by anything it is related to. That is how a loop counter
        // and its own decrement came to sit in two webs, with the decrement's
        // copy in a block of no size on the back edge: the entering operand had
        // joined first, and its own class held a pointer the decrement's
        // integer could not share a local with.
        //
        // Preferring every loop-carried operand, or every operand on a critical
        // edge, moves copies elsewhere instead of removing them - measured on
        // the fixtures; this is the condition that pays.
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                let Some(result) = ssa.var_index(phi.result()) else {
                    continue;
                };
                // False sorts first: the operand whose refusal writes a block.
                let cheaper = |operand: &&PhiOperand| {
                    ssa.blocks().get(operand.predecessor()).is_none_or(|from| {
                        from.instructions().len() > usize::from(from.control_terminator().is_some())
                    })
                };
                let mut operands: Vec<&PhiOperand> = phi.operands().iter().collect();
                // Stable, so operands whose edges cost alike keep the order the
                // phi states them in and the webs stay a function of the IR.
                operands.sort_by_key(cheaper);
                for operand in operands {
                    let Some(index) = ssa.var_index(operand.value()) else {
                        continue;
                    };
                    if joins_phi(result, operand.value(), index) {
                        webs.join(result, index, &mut interference);
                    }
                }
            }
        }
        // A value no operation defines, no phi merges and nothing reads is not in
        // the program: an entry placeholder SSA construction rewrote to its key's
        // one entry value, or an arrival every read of which the optimizer
        // removed. It keeps its storage origin all the same. Offered to its
        // storage's group it founds a web - it comes first in value order - and
        // the value that really arrives in that storage, defined at the same
        // point and live there, is refused by a value no row writes: measured
        // on `dash-riscv64`, the live arrival then lost the slot's name to the
        // web the dead one founded and printed as a temporary nothing assigns.
        let mut detached = vec![false; count];
        for group in &self.groups {
            let mut firsts: Vec<usize> = Vec::new();
            for &value in group
                .values
                .iter()
                .filter(|value| !defuse.is_absent(SsaVarId::from_index(**value)))
            {
                if group.in_memory
                    && interference.outlives_a_memory_write(SsaVarId::from_index(value))
                {
                    if let Some(flag) = detached.get_mut(value) {
                        *flag = true;
                    }
                    continue;
                }
                if !firsts.iter().any(|&first| {
                    webs.derives(first, value, defuse) && webs.join(first, value, &mut interference)
                }) {
                    firsts.push(value);
                }
            }
        }

        let representative: Vec<usize> = (0..count).map(|value| webs.find(value)).collect();
        self.detach_memory_webs(&representative, &mut detached);
        let staged = interference.staged(&representative);
        Gathered {
            representative,
            staged,
            detached,
            unfinished,
            #[cfg(test)]
            looked_at: webs.looked_at,
            #[cfg(test)]
            asked: interference.asked,
        }
    }

    /// Detaches physical names unless every member of the shared local can use them.
    ///
    /// Liveness permits sharing an abstract local across unrelated definitions.
    /// A physical slot also retains bytes between its explicit accesses, so an
    /// unrelated definition in that local would introduce a write to the slot.
    /// A stale member likewise cannot regain its physical name through a phi.
    /// Keep the abstract coalescing and withhold the physical name instead.
    fn detach_memory_webs(&self, representative: &[usize], detached: &mut [bool]) {
        if !self.groups.iter().any(|group| group.in_memory) {
            return;
        }
        // Zero means no physical group; MAX means overlapping physical groups.
        // A group id is one plus its index in an allocated vector, so it can
        // reach neither sentinel. Only functions with physical groups pay for
        // these two dense arrays and the linear membership pass.
        let mut owners = vec![0usize; representative.len()];
        for (index, group) in self
            .groups
            .iter()
            .enumerate()
            .filter(|(_, group)| group.in_memory)
        {
            let id = index.saturating_add(1);
            for &value in &group.values {
                if let Some(owner) = owners.get_mut(value) {
                    *owner = if *owner == 0 || *owner == id {
                        id
                    } else {
                        usize::MAX
                    };
                }
            }
        }
        let mut invalid = vec![false; representative.len()];
        for ((&owner, &root), &stale) in owners.iter().zip(representative).zip(detached.iter()) {
            if (stale || owners.get(root) != Some(&owner))
                && let Some(flag) = invalid.get_mut(root)
            {
                *flag = true;
            }
        }
        for (index, group) in self
            .groups
            .iter()
            .enumerate()
            .filter(|(_, group)| group.in_memory)
        {
            let id = index.saturating_add(1);
            for &value in &group.values {
                let Some(&root) = representative.get(value) else {
                    continue;
                };
                if (owners.get(root) != Some(&id) || invalid.get(root).copied().unwrap_or(true))
                    && let Some(flag) = detached.get_mut(value)
                {
                    *flag = true;
                }
            }
        }
    }
}

/// Partitions `items` greedily: each joins the first group none of whose
/// members it conflicts with, or opens a new one.
///
/// For a partition with no liveness to consult - storage a host knows only by
/// which pairs cannot share it, say two values of different types in one
/// slot. The result depends on the order of `items`, which is the caller's to
/// make canonical.
///
/// A conflict is a question of the items, so a group holds each distinct item
/// once: partitioning values by their kinds ([`Conflicts::kinds`]) asks each
/// group of the few kinds it holds, not of every value that carries them.
///
/// # Arguments
///
/// * `items` - What to partition, in the order groups are filled.
/// * `conflict` - Whether two items may not share a group.
///
/// # Returns
///
/// Each item's group, by position in `items`; groups are numbered from 0 in
/// the order they open.
pub fn first_fit_partition<K: Copy + PartialEq>(
    items: &[K],
    conflict: impl Fn(K, K) -> bool,
) -> Vec<usize> {
    let mut groups: Vec<Vec<K>> = Vec::new();
    let mut assignment = Vec::with_capacity(items.len());
    for &item in items {
        let group = groups
            .iter()
            .position(|members| members.iter().all(|&member| !conflict(member, item)))
            .unwrap_or(groups.len());
        if group == groups.len() {
            groups.push(Vec::new());
        }
        if let Some(members) = groups.get_mut(group)
            && !members.contains(&item)
        {
            members.push(item);
        }
        assignment.push(group);
    }
    assignment
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            AccessMode, CallAccess, CallData, CallLocation, CallMemory, Callee, PointeeExtent,
            SsaDefSpec, SsaFunctionBuilder, SsaOp,
            block::SsaBlock,
            instruction::SsaInstruction,
            ops::AccessQualifiers,
            value::ConstValue,
            variable::{DefSite, VariableOrigin},
        },
        testing::{self, MACHINE, MockTarget, MockType},
    };

    /// A folded value is rendered at every use it has, and a use folded in
    /// turn at its own: what such a fold reads is read by each of them.
    ///
    /// ```text
    /// base = arg0
    /// one  = 1
    /// addr = base + one     folded: the address both accesses share
    /// store [addr], one
    /// read = load [addr]    folded into its use
    /// sum  = read + one
    /// return sum
    /// ```
    ///
    /// `base` is read where `sum` is rendered, through `read`, though `addr`
    /// has two uses.
    #[test]
    fn a_shared_fold_is_read_wherever_each_use_is_rendered() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let (base, addr, read) = builder
            .in_block(0, |block| {
                let base = block.load_arg(SsaDefSpec::argument(0, MockType::I32), 0)?;
                let one = block.const_i32(SsaDefSpec::tmp(MockType::I32), 1)?;
                let addr = block.add(SsaDefSpec::tmp(MockType::I32), base, one)?;
                block.store_indirect(addr, one, MockType::I32)?;
                let read =
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), addr, MockType::I32)?;
                let sum = block.add(SsaDefSpec::tmp(MockType::I32), read, one)?;
                block.ret(Some(sum))?;
                Ok((base, addr, read))
            })
            .expect("the block builds");
        let ssa = builder.finish().expect("the function builds");
        let defuse = DefUseIndex::build_with_ops(&ssa);
        let mut rowless = vec![false; ssa.variable_count()];
        rowless[addr.index()] = true;
        rowless[read.index()] = true;

        let listing = Listing::of(&ssa, &defuse, &rowless);
        let readers = listing.readers(base);
        assert!(
            readers.contains(&addr) && readers.contains(&read),
            "{readers:?}"
        );
    }

    /// Each item takes the first group it fits; one conflicting with every
    /// group opens a new one.
    #[test]
    fn first_fit_fills_the_earliest_group_that_admits_the_item() {
        // Even and odd items conflict; items of one parity may share.
        let groups = first_fit_partition(&[0u8, 1, 2, 3, 4], |a, b| a % 2 != b % 2);
        assert_eq!(groups, [0, 1, 0, 1, 0]);
        assert!(first_fit_partition::<u8>(&[], |_, _| true).is_empty());
    }

    /// A phi result and its back-edge operand interfere when both are live at
    /// the block's exit - which is the case the unsound shortcut gets wrong.
    ///
    /// `loop_counter_fixture` is the shape:
    ///
    /// ```text
    /// B1: counter = phi(zero@B0, next@B1)
    ///     next    = counter + 1
    ///     branch keep_going -> B1, B2
    /// B2: return counter
    /// ```
    ///
    /// `next`'s only use is the phi, so "coalesce when the operand is
    /// single-use" would merge it with `counter`. They overlap: `counter` is
    /// live out of B1 because B2 returns it, and `next` is live out of B1
    /// because the back edge carries it into the phi. One local for both is
    /// wrong code, and the SSA stays well-formed - nothing downstream would
    /// report it.
    #[test]
    fn a_loop_counter_and_its_increment_cannot_share_a_local() {
        let ssa = testing::loop_counter_fixture();
        let graph = SsaCfg::from_ssa(&ssa);
        let analysis = LiveVariables::new(&ssa);
        let live = DataFlowSolver::new(LiveVariables::new(&ssa))
            .solve(&ssa, &graph, &AnalysisContext::new(MACHINE))
            .expect("converges");
        let defuse = DefUseIndex::build_with_ops(&ssa);

        let (counter, back_edge) = ssa
            .blocks()
            .iter()
            .find_map(|block| {
                let phi = block.phi_nodes().first()?;
                let operand = phi
                    .operands()
                    .iter()
                    .find(|operand| operand.predecessor() == block.id())?;
                Some((phi.result(), operand.value()))
            })
            .expect("the fixture carries a self-referencing phi");

        assert!(
            Interference::new(
                &analysis,
                &live,
                &defuse,
                &Listing::of(&ssa, &defuse, &[]),
                None,
                &vec![0; ssa.variable_count()],
                Spared::default()
            )
            .interferes(counter, back_edge),
            "both are live at the loop block's exit, so they need separate locals"
        );
    }

    /// **Two phi results copied in one block on different edges interfere.**
    /// A block that ends in a branch holds the copies of every successor's
    /// phis, and runs them all whichever edge it takes:
    ///
    /// ```text
    /// B0: start = arg0
    ///     branch start < 3 -> B1, B2
    /// B1: p = phi(start@B0, n@B1)
    ///     n = p + 1
    ///     t = p + 3
    ///     branch n < t -> B1, B2      copies: p = n (to B1), r = t (to B2)
    /// B2: r = phi(start@B0, t@B1)
    ///     return r
    /// ```
    ///
    /// One local for `p` and `r` is written `n` and then `t` before the
    /// branch, and the back edge carries `t` into the loop where `n` belongs
    /// (`dash-arm` `sub_d9b8`: `reg_0 = var_5; reg_0 = reg_14;` in its loop).
    /// In SSA they never meet: each is defined in its own block. Where both
    /// copies write one value, `r = n` here, one local holds it either way.
    #[test]
    fn phi_results_copied_in_one_block_on_different_edges_interfere() {
        let fixture = |exit_takes_next: bool| {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 2);
            builder.ensure_block(2);
            let start = builder
                .in_block(0, |block| {
                    let start = block.load_arg(SsaDefSpec::argument(0, MockType::I32), 0)?;
                    let three = block.const_i32(SsaDefSpec::tmp(MockType::I32), 3)?;
                    let small = block.clt(SsaDefSpec::tmp(MockType::I32), start, three, false)?;
                    block.branch(small, 1, 2)?;
                    Ok(start)
                })
                .expect("B0 builds");
            let (p, n, t) = builder
                .in_block(1, |block| {
                    let p = block.empty_phi(SsaDefSpec::local(0, MockType::I32))?;
                    let one = block.const_i32(SsaDefSpec::tmp(MockType::I32), 1)?;
                    let n = block.add(SsaDefSpec::tmp(MockType::I32), p, one)?;
                    let three = block.const_i32(SsaDefSpec::tmp(MockType::I32), 3)?;
                    let t = block.add(SsaDefSpec::tmp(MockType::I32), p, three)?;
                    let more = block.clt(SsaDefSpec::tmp(MockType::I32), n, t, false)?;
                    block.branch(more, 1, 2)?;
                    Ok((p, n, t))
                })
                .expect("B1 builds");
            let r = builder
                .in_block(2, |block| {
                    let r = block.empty_phi(SsaDefSpec::local(1, MockType::I32))?;
                    block.ret(Some(r))?;
                    Ok(r)
                })
                .expect("B2 builds");
            builder.add_phi_operand(1, p, 0, start).expect("operand");
            builder.add_phi_operand(1, p, 1, n).expect("operand");
            builder.add_phi_operand(2, r, 0, start).expect("operand");
            builder
                .add_phi_operand(2, r, 1, if exit_takes_next { n } else { t })
                .expect("operand");
            (builder.finish().expect("the function builds"), p, r)
        };
        for (exit_takes_next, expected) in [(false, true), (true, false)] {
            let (ssa, p, r) = fixture(exit_takes_next);
            let graph = SsaCfg::from_ssa(&ssa);
            let analysis = LiveVariables::new(&ssa);
            let live = DataFlowSolver::new(LiveVariables::new(&ssa))
                .solve(&ssa, &graph, &AnalysisContext::new(MACHINE))
                .expect("converges");
            let defuse = DefUseIndex::build_with_ops(&ssa);
            assert_eq!(
                Interference::new(
                    &analysis,
                    &live,
                    &defuse,
                    &Listing::of(&ssa, &defuse, &[]),
                    None,
                    &vec![0; ssa.variable_count()],
                    Spared::default()
                )
                .interferes(p, r),
                expected,
                "the exit copies {}",
                if exit_takes_next { "n" } else { "t" }
            );
        }
    }

    /// **A phi operand whose copy would be a block of its own is offered
    /// first.** A loop counter entered from a value of another kind: the
    /// decrement arrives on the back edge, from a block that holds nothing but
    /// its jump, and the entering operand carries a recovered type the
    /// decrement's cannot be joined with - a register that held a pointer
    /// before the loop counted with it. Offered in the order the phi states
    /// them, the entering operand joins and the decrement is then refused by
    /// the type it brought, which leaves the decrement's copy on the back edge,
    /// in a block with nothing else in it. Offered first, the decrement joins
    /// and the entering operand is refused instead, whose copy goes in the
    /// entering block among the rows already there.
    ///
    /// The control is the same function with the entering operand's kind made
    /// to agree: then nothing is refused and both operands share the web
    /// whatever the order, so the test cannot pass by the gathering joining
    /// everything.
    #[test]
    fn a_phi_operand_whose_copy_would_be_a_block_of_its_own_is_offered_first() {
        let spec = || SsaDefSpec::<MockTarget>::tmp(MockType::I32);
        let fixture = || {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 4);
            for block in 1..4 {
                builder.ensure_block(block);
            }
            let entered = builder
                .in_block(0, |block| {
                    let held = block.load_arg(SsaDefSpec::argument(0, MockType::I32), 0)?;
                    let one = block.const_i32(spec(), 1)?;
                    // A row of its own, so a copy left here has rows to sit
                    // among - and so that it is no constant, which is never
                    // coalesced.
                    let entered = block.add(spec(), held, one)?;
                    block.jump(1)?;
                    Ok(entered)
                })
                .expect("B0 builds");
            let (counter, decrement) = builder
                .in_block(1, |block| {
                    let counter = block.empty_phi(SsaDefSpec::local(0, MockType::I32))?;
                    let step = block.const_i32(spec(), -1)?;
                    let decrement = block.add(spec(), counter, step)?;
                    let zero = block.const_i32(spec(), 0)?;
                    let going = block.clt(spec(), zero, decrement, false)?;
                    block.branch(going, 2, 3)?;
                    Ok((counter, decrement))
                })
                .expect("B1 builds");
            // The back edge's block holds nothing but its jump: a copy left
            // here is the only reason it would be written at all.
            builder
                .in_block(2, |block| block.jump(1))
                .expect("B2 builds");
            builder
                .in_block(3, |block| block.ret(Some(decrement)))
                .expect("B3 builds");
            builder
                .add_phi_operand(1, counter, 0, entered)
                .expect("the loop is entered");
            builder
                .add_phi_operand(1, counter, 2, decrement)
                .expect("the loop carries its counter");
            (
                builder.finish().expect("the function builds"),
                entered,
                counter,
                decrement,
            )
        };
        // Kind 1 is the entering operand's, kind 2 the decrement's, and the two
        // cannot be one variable; in the control every value is of one kind.
        for conflicting in [true, false] {
            let (ssa, entered, counter, decrement) = fixture();
            let mut kinds = vec![0u32; ssa.variable_count()];
            if conflicting {
                for (value, kind) in [(entered, 1), (decrement, 2)] {
                    if let Some(slot) = ssa.var_index(value).and_then(|at| kinds.get_mut(at)) {
                        *slot = kind;
                    }
                }
            }
            let defuse = DefUseIndex::build_with_ops(&ssa);
            let conflict = |a: u32, b: u32| a != 0 && b != 0 && a != b;
            let gathered = Gathering {
                rowless: &[],
                groups: Vec::new(),
                conflicts: Some(Conflicts {
                    kinds: &kinds,
                    conflict: &conflict,
                }),
                must_share: &[],
                anchored: &[],
            }
            .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
                true
            });
            let web = |value: SsaVarId| {
                ssa.var_index(value)
                    .and_then(|index| gathered.representative.get(index).copied())
                    .expect("every value has a web")
            };
            assert_eq!(
                web(counter),
                web(decrement),
                "the counter and its decrement share a web, conflicting {conflicting}"
            );
            assert_eq!(
                web(counter) == web(entered),
                !conflicting,
                "the entering operand is the one refused, conflicting {conflicting}"
            );
        }
    }

    /// **A variable of its own takes in only what is computed from it.** A
    /// register holds a parameter, then its update `p + 1`, and after the
    /// update's last read a value computed from neither. The parameter is
    /// anchored ([`Gathering::anchored`]): its update, which reads it, joins
    /// its web, and the unrelated value, which only the register relates to
    /// either, keeps a web of its own. The control: with nothing anchored
    /// the unrelated value joins the web, so the test cannot pass by the
    /// gathering keeping everything apart.
    #[test]
    fn a_variable_of_its_own_takes_in_only_what_is_computed_from_it() {
        let spec = || SsaDefSpec::<MockTarget>::tmp(MockType::I32);
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 4);
        let (parameter, update, unrelated) = builder
            .in_block(0, |block| {
                let parameter = block.load_arg(SsaDefSpec::argument(0, MockType::I32), 0)?;
                let one = block.const_i32(spec(), 1)?;
                let update = block.add(spec(), parameter, one)?;
                let doubled = block.add(spec(), update, update)?;
                let seven = block.const_i32(spec(), 7)?;
                let unrelated = block.add(spec(), seven, one)?;
                let sum = block.add(spec(), doubled, unrelated)?;
                block.ret(Some(sum))?;
                Ok((parameter, update, unrelated))
            })
            .expect("B0 builds");
        let ssa = builder.finish().expect("the function builds");
        let index = |value: SsaVarId| ssa.var_index(value).expect("a value of the function");
        let defuse = DefUseIndex::build_with_ops(&ssa);
        for anchoring in [true, false] {
            let anchored = [index(parameter)];
            let gathered = Gathering {
                rowless: &[],
                groups: vec![Group {
                    values: [parameter, update, unrelated]
                        .into_iter()
                        .map(index)
                        .collect(),
                    in_memory: false,
                    holds: Vec::new(),
                    apart: Vec::new(),
                }],
                conflicts: None,
                must_share: &[],
                anchored: if anchoring { &anchored } else { &[] },
            }
            .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
                true
            });
            let web = |value: SsaVarId| {
                gathered
                    .representative
                    .get(index(value))
                    .copied()
                    .expect("every value has a web")
            };
            assert_eq!(
                web(parameter),
                web(update),
                "the update reads the parameter, anchored {anchoring}"
            );
            assert_eq!(
                web(unrelated) == web(parameter),
                !anchoring,
                "only the register relates the unrelated value, anchored {anchoring}"
            );
        }
    }

    /// **A register's thousands of values gather in work linear in what
    /// interferes.** Every value of a chain of 3,000 diamonds offered as one
    /// storage group, the shape of a register reused across a large function:
    /// each value joins the first web it interferes with nothing in, which
    /// holds nearly every value before it, so asking pair by pair is quadratic
    /// in the group (tens of millions of probes here), and asking the smaller
    /// web's neighbours is not: the neighbours the joins look at are counted. The webs are the ones liveness says:
    /// each diamond's arms join its phi, and no two values live at once share
    /// one.
    #[test]
    fn a_large_storage_group_gathers_in_time_linear_in_its_interference() {
        let ssa = testing::diamond_chain_fixture(3_000);
        let defuse = DefUseIndex::build_with_ops(&ssa);
        let values: Vec<usize> = (0..ssa.variable_count()).collect();
        let gathered = Gathering {
            rowless: &[],
            groups: vec![Group {
                values,
                in_memory: false,
                holds: Vec::new(),
                apart: Vec::new(),
            }],
            conflicts: None,
            must_share: &[],
            anchored: &[],
        }
        .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
            true
        });
        // Each value is on the smaller side of a merge at most log2 of the
        // values times: sixteen covers the 18,000 values here.
        let count = ssa.variable_count();
        assert!(
            gathered.looked_at <= count.saturating_mul(16),
            "{} neighbours looked at for {count} values",
            gathered.looked_at
        );
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                for operand in phi.operands() {
                    assert_eq!(
                        gathered.representative(phi.result().index()),
                        gathered.representative(operand.value().index()),
                        "an arm joins its phi"
                    );
                }
            }
        }
        let webs: std::collections::BTreeSet<usize> = (0..ssa.variable_count())
            .map(|value| gathered.representative(value))
            .collect();
        assert!(
            webs.len() < ssa.variable_count() / 4,
            "{} webs for {} values",
            webs.len(),
            ssa.variable_count()
        );
    }

    /// A must-share set is one web whatever the interference test says, and the
    /// plain run still keeps the pair apart.
    #[test]
    fn a_must_share_set_is_one_web() {
        let ssa = testing::loop_counter_fixture();
        let defuse = DefUseIndex::build_with_ops(&ssa);
        let (counter, back_edge) = ssa
            .blocks()
            .iter()
            .find_map(|block| {
                let phi = block.phi_nodes().first()?;
                let operand = phi
                    .operands()
                    .iter()
                    .find(|operand| operand.predecessor() == block.id())?;
                Some((phi.result(), operand.value()))
            })
            .expect("the fixture carries a self-referencing phi");
        let gathering = Gathering {
            rowless: &[],
            groups: Vec::new(),
            conflicts: None,
            must_share: &[],
            anchored: &[],
        };

        let apart = gathering.run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
            true
        });
        assert_ne!(
            apart.representative(counter.index()),
            apart.representative(back_edge.index()),
            "the two interfere, so the phi join is refused"
        );

        let shared = [vec![counter.index(), back_edge.index()]];
        let forced = Gathering {
            must_share: &shared,
            anchored: &[],
            ..gathering
        }
        .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
            true
        });
        assert_eq!(
            forced.representative(counter.index()),
            forced.representative(back_edge.index())
        );
    }

    /// A phi a throw reaches shares its result with each value the throw
    /// hands it, and only those: ordinary operands are copied at their
    /// edge's end, and a throw handing the phi its own result adds nothing.
    /// Handed to the gathering, the set is one web though its values
    /// interfere.
    #[test]
    fn a_throw_hands_its_value_to_the_phi_it_reaches() {
        let mut ssa = testing::loop_counter_fixture();
        assert!(
            exceptional_shares(&ssa).is_empty(),
            "control: ordinary operands share nothing"
        );
        let (counter, next) = ssa
            .blocks()
            .iter()
            .find_map(|block| {
                let phi = block.phi_nodes().first()?;
                let operand = phi
                    .operands()
                    .iter()
                    .find(|operand| operand.predecessor() == block.id())?;
                Some((phi.result(), operand.value()))
            })
            .expect("the fixture carries a self-referencing phi");
        let phi = ssa
            .block_mut(1)
            .and_then(|block| block.phi_nodes_mut().first_mut())
            .expect("the loop header's phi");
        assert!(phi.add_exceptional_operand(1, counter));
        assert_eq!(
            exceptional_shares(&ssa),
            Vec::<Vec<usize>>::new(),
            "a throw handing the phi its own result shares nothing more"
        );
        let phi = ssa
            .block_mut(1)
            .and_then(|block| block.phi_nodes_mut().first_mut())
            .expect("the loop header's phi");
        assert!(phi.add_exceptional_operand(1, next));
        let mut expected = vec![counter.index(), next.index()];
        expected.sort_unstable();
        let shares = exceptional_shares(&ssa);
        assert_eq!(shares, vec![expected]);

        let defuse = DefUseIndex::build_with_ops(&ssa);
        let gathered = Gathering {
            rowless: &[],
            groups: Vec::new(),
            conflicts: None,
            must_share: &shares,
            anchored: &[],
        }
        .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
            true
        });
        assert_eq!(
            gathered.representative(counter.index()),
            gathered.representative(next.index()),
            "the handed value and the phi are one web"
        );
    }

    /// Values that never overlap do coalesce.
    ///
    /// The guard above only proves the check says "no" somewhere; one that
    /// never says "yes" would pass with the interference test hardwired true,
    /// and the copies this exists to remove would all survive.
    ///
    /// The pair has to be genuinely unrelated, and this is where the original
    /// version of this test went wrong: it asserted `!interferes(counter,
    /// counter)`, which `interferes` answers from its own `a != b` guard
    /// before consulting liveness at all. The assertion held no matter what
    /// [`live_at_definition_of`] did, so the regression it names would have
    /// sailed through. `zero` is defined in B0 and reaches B1 only along the
    /// phi edge; `limit` is defined in B1 and dies there. Neither is live where
    /// the other is defined, and answering that requires the liveness logic.
    #[test]
    fn an_unrelated_pair_does_not_interfere() {
        let ssa = testing::loop_counter_fixture();
        let graph = SsaCfg::from_ssa(&ssa);
        let analysis = LiveVariables::new(&ssa);
        let live = DataFlowSolver::new(LiveVariables::new(&ssa))
            .solve(&ssa, &graph, &AnalysisContext::new(MACHINE))
            .expect("converges");
        let defuse = DefUseIndex::build_with_ops(&ssa);

        // B0's only definition: the phi's entry operand.
        let zero = ssa
            .blocks()
            .first()
            .and_then(|block| block.instructions().iter().find_map(|i| i.op().dest()))
            .expect("B0 defines the loop's initial value");
        // B1's comparison bound - the last constant defined in the loop body.
        let limit = ssa
            .blocks()
            .get(1)
            .and_then(|block| {
                block
                    .instructions()
                    .iter()
                    .rev()
                    .find(|i| matches!(i.op(), SsaOp::Const { .. }))
                    .and_then(|i| i.op().dest())
            })
            .expect("the loop body defines its comparison bound");

        assert_ne!(zero, limit, "the two are distinct values");
        assert!(
            !Interference::new(
                &analysis,
                &live,
                &defuse,
                &Listing::of(&ssa, &defuse, &[]),
                None,
                &vec![0; ssa.variable_count()],
                Spared::default()
            )
            .interferes(zero, limit),
            "neither is live where the other is defined, so they may share a local"
        );
        assert!(
            !Interference::new(
                &analysis,
                &live,
                &defuse,
                &Listing::of(&ssa, &defuse, &[]),
                None,
                &vec![0; ssa.variable_count()],
                Spared::default()
            )
            .interferes(zero, zero),
            "a value never interferes with itself"
        );
    }

    /// A shared abstract local does not grant its other definitions physical storage.
    #[test]
    fn memory_web_mixed_storage_detaches_physical_members() {
        let ssa = testing::diamond_chain_fixture(1);
        let phi = ssa.blocks()[3].phi_nodes().first().unwrap();
        let result = phi.result().index();
        let left = phi.operands()[0].value().index();
        let right = phi.operands()[1].value().index();
        let defuse = DefUseIndex::build_with_ops(&ssa);
        let gathered = Gathering {
            rowless: &[],
            groups: vec![Group {
                values: vec![left, result],
                in_memory: true,
                holds: Vec::new(),
                apart: Vec::new(),
            }],
            conflicts: None,
            must_share: &[],
            anchored: &[],
        }
        .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
            true
        });
        assert_eq!(
            gathered.representative(left),
            gathered.representative(right)
        );
        assert_eq!(
            gathered.representative(left),
            gathered.representative(result)
        );
        assert!(gathered.is_detached(left));
        assert!(gathered.is_detached(result));
        assert!(!gathered.is_detached(right));
    }

    /// Values of one physical group keep its name when their entire web belongs to it.
    #[test]
    fn memory_web_one_storage_keeps_its_name() {
        let ssa = testing::diamond_chain_fixture(1);
        let phi = ssa.blocks()[3].phi_nodes().first().unwrap();
        let values: Vec<_> = phi
            .operands()
            .iter()
            .map(|operand| operand.value().index())
            .chain([phi.result().index()])
            .collect();
        let defuse = DefUseIndex::build_with_ops(&ssa);
        let gathered = Gathering {
            rowless: &[],
            groups: vec![Group {
                values: values.clone(),
                in_memory: true,
                holds: Vec::new(),
                apart: Vec::new(),
            }],
            conflicts: None,
            must_share: &[],
            anchored: &[],
        }
        .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
            true
        });
        for value in values {
            assert_eq!(
                gathered.representative(value),
                gathered.representative(phi.result().index())
            );
            assert!(!gathered.is_detached(value));
        }
    }

    /// Distinct or overlapping physical groups cannot name a shared abstract local.
    #[test]
    fn memory_web_distinct_or_overlapping_storage_detaches_each_name() {
        let ssa = testing::diamond_chain_fixture(1);
        let phi = ssa.blocks()[3].phi_nodes().first().unwrap();
        let result = phi.result().index();
        let left = phi.operands()[0].value().index();
        let right = phi.operands()[1].value().index();
        let defuse = DefUseIndex::build_with_ops(&ssa);
        for overlap in [false, true] {
            for reverse in [false, true] {
                let mut groups = vec![
                    Group {
                        values: if overlap {
                            vec![left, right, result]
                        } else {
                            vec![left, result]
                        },
                        in_memory: true,
                        holds: Vec::new(),
                        apart: Vec::new(),
                    },
                    Group {
                        values: vec![right],
                        in_memory: true,
                        holds: Vec::new(),
                        apart: Vec::new(),
                    },
                ];
                if reverse {
                    groups.reverse();
                }
                let gathered = Gathering {
                    rowless: &[],
                    groups,
                    conflicts: None,
                    must_share: &[],
                    anchored: &[],
                }
                .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
                    true
                });
                for value in [left, right, result] {
                    assert!(
                        gathered.is_detached(value),
                        "overlap={overlap} reverse={reverse} value={value}"
                    );
                }
            }
        }
    }

    /// One stale physical member cannot acquire its name from another member of its web.
    #[test]
    fn memory_web_stale_member_detaches_the_whole_storage_name() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let value = builder
            .in_block(0, |block| {
                let one = block.const_i32(SsaDefSpec::tmp(MockType::I32), 1)?;
                let value = block.add(SsaDefSpec::tmp(MockType::I32), one, one)?;
                block.call_void(crate::ir::Callee::Direct(1), vec![])?;
                block.jump(1)?;
                Ok(value)
            })
            .unwrap();
        let result = builder
            .in_block(1, |block| {
                let result = block.phi(SsaDefSpec::tmp(MockType::I32), [(0, value)])?;
                block.ret(Some(result))?;
                Ok(result)
            })
            .unwrap();
        let ssa = builder.finish().unwrap();
        let defuse = DefUseIndex::build_with_ops(&ssa);
        let gathered = Gathering {
            rowless: &[],
            groups: vec![Group {
                values: vec![value.index(), result.index()],
                in_memory: true,
                holds: Vec::new(),
                apart: Vec::new(),
            }],
            conflicts: None,
            must_share: &[],
            anchored: &[],
        }
        .run(&ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| {
            true
        });
        assert_eq!(
            gathered.representative(value.index()),
            gathered.representative(result.index())
        );
        assert!(gathered.is_detached(value.index()));
        assert!(gathered.is_detached(result.index()));
    }

    /// A loop whose header merges `phis` values, each its own local: the
    /// entry seeds them, the latch reads every one and defines its next value,
    /// so each phi result is live beside its latch value across the loop.
    fn header_of(phis: usize) -> SsaFunction<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, phis);
        builder.ensure_block(3);
        let local =
            |at: usize| SsaDefSpec::local(u16::try_from(at).expect("a local"), MockType::I32);
        let seeds = builder
            .in_block(0, |block| {
                let seeds = (0..phis)
                    .map(|at| block.const_i32(local(at), 0))
                    .collect::<Result<Vec<_>, _>>()?;
                block.jump(1)?;
                Ok(seeds)
            })
            .expect("the entry builds");
        let results = builder
            .in_block(1, |block| {
                let results = (0..phis)
                    .map(|at| block.empty_phi(local(at)))
                    .collect::<Result<Vec<_>, _>>()?;
                let limit = block.const_i32(SsaDefSpec::tmp(MockType::I32), 9)?;
                let first = *results.first().expect("a phi");
                let keep = block.clt(SsaDefSpec::tmp(MockType::I32), first, limit, false)?;
                block.branch(keep, 2, 3)?;
                Ok(results)
            })
            .expect("the header builds");
        let nexts = builder
            .in_block(2, |block| {
                let one = block.const_i32(SsaDefSpec::tmp(MockType::I32), 1)?;
                let nexts = results
                    .iter()
                    .enumerate()
                    .map(|(at, &result)| block.add(local(at), result, one))
                    .collect::<Result<Vec<_>, _>>()?;
                block.jump(1)?;
                Ok(nexts)
            })
            .expect("the latch builds");
        for ((&result, &seed), &next) in results.iter().zip(&seeds).zip(&nexts) {
            builder
                .add_phi_operand(1, result, 0, seed)
                .expect("the seed");
            builder
                .add_phi_operand(1, result, 2, next)
                .expect("the next value");
        }
        builder
            .in_block(3, |block| block.ret(results.first().copied()))
            .expect("the exit builds");
        builder.finish().expect("the function builds")
    }

    /// Gathers `ssa` offering `groups`, every phi operand joining its result.
    fn gather(ssa: &SsaFunction<MockTarget>, groups: Vec<Group>) -> Gathered {
        let defuse = DefUseIndex::build_with_ops(ssa);
        Gathering {
            rowless: &[],
            groups,
            conflicts: None,
            must_share: &[],
            anchored: &[],
        }
        .run(ssa, &defuse, &AnalysisContext::new(MACHINE), |_, _, _| true)
    }

    /// **A loop header's phis each ask only the values they could share a
    /// local with.** A header of 1,000 phis, each its own local: the values
    /// live at each phi's definition and copies are thousands, of which a
    /// phi could share a web with two, its seed and its next value. Asking
    /// every live value at every write was quadratic in the phis; the
    /// candidates asked are counted. Each phi joins its seed and its next
    /// value, and no two phis share a web.
    #[test]
    fn a_loop_headers_phis_ask_only_the_values_they_could_share_with() {
        let phis = 1_000;
        let ssa = header_of(phis);
        let gathered = gather(&ssa, Vec::new());
        let count = ssa.variable_count();
        assert!(
            gathered.asked <= count.saturating_mul(8),
            "{} candidates asked for {count} values",
            gathered.asked
        );
        let header = ssa.blocks().get(1).expect("the header");
        let mut webs = Vec::new();
        for phi in header.phi_nodes() {
            let web = gathered.representative(phi.result().index());
            for operand in phi.operands() {
                assert_eq!(
                    gathered.representative(operand.value().index()),
                    web,
                    "{} joins {}",
                    operand.value(),
                    phi.result()
                );
            }
            webs.push(web);
        }
        webs.sort_unstable();
        webs.dedup();
        assert_eq!(webs.len(), phis, "no two phis share a web");
    }

    /// `values` reloads of one slot kept in memory, each stored back through
    /// the pointer before the next: every reload is offered to the slot.
    fn reloads_of(values: usize) -> (SsaFunction<MockTarget>, Vec<usize>) {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let loads = builder
            .in_block(0, |block| {
                let pointer = block.load_arg(SsaDefSpec::argument(0, MockType::Ptr), 0)?;
                let mut loads = Vec::new();
                for _ in 0..values {
                    let load = block.load_indirect(
                        SsaDefSpec::tmp(MockType::I32),
                        pointer,
                        MockType::I32,
                    )?;
                    block.store_indirect(pointer, load, MockType::I32)?;
                    loads.push(load);
                }
                let first = *loads.first().expect("a load");
                let last = *loads.last().expect("a load");
                let total = block.add(SsaDefSpec::tmp(MockType::I32), first, last)?;
                block.ret(Some(total))?;
                Ok(loads)
            })
            .expect("the block builds");
        let ssa = builder.finish().expect("the function builds");
        let loads = loads
            .iter()
            .map(|load| ssa.var_index(*load).expect("a value"))
            .collect();
        (ssa, loads)
    }

    /// **Which reloads of a slot outlive a memory write is decided once, not
    /// asked of every write.** 1,000 reloads of one slot kept in memory, each
    /// stored back: asking every store of every reload was quadratic in
    /// them; the candidates asked are counted. The first and the last reload
    /// are read after a later store, so they are not the slot there, and are
    /// detached; every other reload is read only by its own store.
    #[test]
    fn a_slots_reloads_are_detached_where_read_after_a_later_write() {
        let (ssa, values) = reloads_of(1_000);
        let gathered = gather(
            &ssa,
            vec![Group {
                values: values.clone(),
                in_memory: true,
                holds: Vec::new(),
                apart: Vec::new(),
            }],
        );
        let count = ssa.variable_count();
        assert!(
            gathered.asked <= count.saturating_mul(8),
            "{} candidates asked for {count} values",
            gathered.asked
        );
        let last = values.len().saturating_sub(1);
        for (at, &value) in values.iter().enumerate() {
            assert_eq!(
                gathered.is_detached(value),
                at == 0 || at == last,
                "reload {at}"
            );
        }
    }

    /// **A value stored into its own place is that place after the store.** A
    /// reload stored back into the slot kept in memory it was read from, and
    /// read again at the end with nothing else written, is the slot
    /// throughout: the store is the slot taking it ([`Group::holds`]).
    /// Without the store named, it is one more write the value outlives, and
    /// the value is detached. Of two reloads, each stored back, the first is
    /// still detached where its own store is named: the second's store
    /// changes the slot before the first is read again.
    #[test]
    fn a_value_stored_into_its_own_place_is_that_place_after_the_store() {
        let stores = |ssa: &SsaFunction<MockTarget>, values: &[usize]| {
            ssa.blocks()
                .iter()
                .enumerate()
                .flat_map(|(block, held)| {
                    held.instructions()
                        .iter()
                        .enumerate()
                        .filter_map(move |(at, instruction)| match instruction.op() {
                            SsaOp::StoreIndirect { value, .. } => {
                                Some((value.index(), (block, at)))
                            }
                            _ => None,
                        })
                })
                .filter(|(value, _)| values.contains(value))
                .collect::<Vec<_>>()
        };
        let group = |values: &[usize], holds: Vec<(usize, (usize, usize))>| {
            vec![Group {
                values: values.to_vec(),
                in_memory: true,
                holds,
                apart: Vec::new(),
            }]
        };
        let (ssa, values) = reloads_of(1);
        let value = *values.first().expect("a reload");
        assert!(
            gather(&ssa, group(&values, Vec::new())).is_detached(value),
            "control: the store unnamed"
        );
        assert!(!gather(&ssa, group(&values, stores(&ssa, &values))).is_detached(value));

        let (ssa, values) = reloads_of(2);
        let first = *values.first().expect("a reload");
        assert!(
            gather(&ssa, group(&values, stores(&ssa, &values))).is_detached(first),
            "the second reload's store changes the slot"
        );
    }

    /// **A write apart from a value's place is no reason it is not the place.**
    /// A value read out of a slot kept in memory, stored through another
    /// pointer and read again: where the store is named apart from the slot
    /// ([`Group::apart`]) the value is the slot throughout. Unnamed, the store
    /// may have changed the slot, and the value is detached.
    #[test]
    fn a_write_apart_from_a_values_place_leaves_it_the_place() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
        let value = builder
            .in_block(0, |block| {
                let slot = block.load_arg(SsaDefSpec::argument(0, MockType::Ptr), 0)?;
                let other = block.load_arg(SsaDefSpec::argument(1, MockType::Ptr), 1)?;
                let value =
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), slot, MockType::I32)?;
                block.store_indirect(other, value, MockType::I32)?;
                let total = block.add(SsaDefSpec::tmp(MockType::I32), value, value)?;
                block.ret(Some(total))?;
                Ok(value)
            })
            .expect("the block builds");
        let ssa = builder.finish().expect("the function builds");
        let value = ssa.var_index(value).expect("a value");
        let store = ssa
            .blocks()
            .iter()
            .enumerate()
            .flat_map(|(block, held)| {
                held.instructions()
                    .iter()
                    .enumerate()
                    .filter(|(_, instruction)| {
                        matches!(instruction.op(), SsaOp::StoreIndirect { .. })
                    })
                    .map(move |(at, _)| (block, at))
            })
            .next()
            .expect("the store");
        let group = |apart: Vec<(usize, usize)>| {
            vec![Group {
                values: vec![value],
                in_memory: true,
                holds: Vec::new(),
                apart,
            }]
        };
        assert!(
            gather(&ssa, group(Vec::new())).is_detached(value),
            "control: the store may change the slot"
        );
        assert!(!gather(&ssa, group(vec![store])).is_detached(value));
    }

    /// Values read on both sides of stores in two blocks: `a` and `b` are
    /// loaded and `a` stored in the first, `b` stored in the second, and
    /// their sum read after.
    fn stores_across_blocks() -> SsaFunction<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        builder.ensure_block(1);
        let (pointer, a, b) = builder
            .in_block(0, |block| {
                let pointer = block.load_arg(SsaDefSpec::argument(0, MockType::Ptr), 0)?;
                let a =
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), pointer, MockType::I32)?;
                let b =
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), pointer, MockType::I32)?;
                block.store_indirect(pointer, a, MockType::I32)?;
                block.jump(1)?;
                Ok((pointer, a, b))
            })
            .expect("the first block builds");
        builder
            .in_block(1, |block| {
                block.store_indirect(pointer, b, MockType::I32)?;
                let sum = block.add(SsaDefSpec::tmp(MockType::I32), a, b)?;
                let after =
                    block.load_indirect(SsaDefSpec::tmp(MockType::I32), pointer, MockType::I32)?;
                let total = block.add(SsaDefSpec::tmp(MockType::I32), sum, after)?;
                block.ret(Some(total))
            })
            .expect("the second block builds");
        builder.finish().expect("the function builds")
    }

    /// **Whether a value outlives a memory write, decided for every value at
    /// once, is what asking each write of it answers.** Over reloads of one
    /// slot and over values live across stores in two blocks, every value's
    /// answer agrees with [`Interference::live_after`] asked of every write.
    #[test]
    fn outliving_a_memory_write_agrees_with_asking_each_write() {
        for ssa in [reloads_of(12).0, stores_across_blocks()] {
            let graph = SsaCfg::from_ssa(&ssa);
            let analysis = LiveVariables::new(&ssa);
            let live = DataFlowSolver::new(LiveVariables::new(&ssa))
                .solve(&ssa, &graph, &AnalysisContext::new(MACHINE))
                .expect("converges");
            let defuse = DefUseIndex::build_with_ops(&ssa);
            let listing = Listing::of(&ssa, &defuse, &[]);
            let component = vec![0; ssa.variable_count()];
            let mut interference = Interference::new(
                &analysis,
                &live,
                &defuse,
                &listing,
                None,
                &component,
                Spared::default(),
            );
            let mut outlasting = 0usize;
            for index in 0..ssa.variable_count() {
                let who = SsaVarId::from_index(index);
                let asked = listing
                    .memory_writes
                    .iter()
                    .any(|&(block, at)| interference.live_after(who, block, at));
                assert_eq!(interference.outlives_a_memory_write(who), asked, "{who}");
                outlasting = outlasting.saturating_add(usize::from(asked));
            }
            assert!(outlasting > 0, "some value outlives a write");
        }
    }

    /// **A call whose stated effects only read writes no memory.** A value
    /// loaded through an argument, then a call reading what the argument
    /// points to and writing nothing, then a return of the value: the call is
    /// no write a slot's value could be lost across. The controls: a call
    /// stating nothing, and one stating a write, are writes.
    #[test]
    fn a_call_that_only_reads_writes_no_memory() {
        let writes = |memory: Option<CallMemory<MockTarget>>| {
            let mut ssa = SsaFunction::<MockTarget>::new(1, 2);
            let pointer = ssa.create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::Ptr,
            );
            let loaded = ssa.create_variable(
                VariableOrigin::Local(0),
                0,
                DefSite::instruction(0, 0),
                MockType::I32,
            );
            let mut block = SsaBlock::new(0);
            block.add_instruction(SsaInstruction::synthetic(SsaOp::LoadIndirect {
                dest: loaded,
                addr: pointer,
                value_type: MockType::I32,
                access: AccessQualifiers::FLAT,
            }));
            let call = CallData::new(None, Callee::Direct(7), vec![pointer]);
            let call = match memory {
                Some(memory) => call.with_effects(CallEffects {
                    memory,
                    calls_back: false,
                    ..CallEffects::unknown()
                }),
                None => call,
            };
            block.add_instruction(SsaInstruction::synthetic(SsaOp::from(call)));
            block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(loaded))));
            ssa.add_block(block);
            ssa.recompute_uses();
            let defuse = DefUseIndex::build_with_ops(&ssa);
            Listing::of(&ssa, &defuse, &[]).memory_writes
        };
        let pointee = |access| {
            CallMemory::Only(vec![CallAccess {
                location: CallLocation::Pointee {
                    arg: 0,
                    extent: PointeeExtent::Unbounded,
                },
                access,
            }])
        };
        assert_eq!(writes(Some(pointee(AccessMode::Read))), vec![]);
        assert_eq!(
            writes(None),
            vec![(0, 1)],
            "the control: a call stating nothing"
        );
        assert_eq!(
            writes(Some(pointee(AccessMode::Write))),
            vec![(0, 1)],
            "the control: a call stating a write"
        );
    }

    /// One register holding `late`, numbered first but defined third,
    /// `early`, defined first and read last, and `dead`, defined between them
    /// and never read: the function, the register's values in the order
    /// `early`, `dead`, `late`, and those three values.
    fn numbered_out_of_order() -> (SsaFunction<MockTarget>, Vec<usize>, [SsaVarId; 3]) {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 4);
        let local = |ssa: &mut SsaFunction<MockTarget>, index: u16, at: usize| {
            ssa.create_variable(
                VariableOrigin::Local(index),
                0,
                DefSite::instruction(0, at),
                MockType::I32,
            )
        };
        let late = local(&mut ssa, 0, 2);
        let early = local(&mut ssa, 1, 0);
        let dead = local(&mut ssa, 2, 1);
        let sum = local(&mut ssa, 3, 3);
        let mut block = SsaBlock::new(0);
        for (dest, value) in [(early, 1), (dead, 2), (late, 3)] {
            block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
                dest,
                value: ConstValue::I32(value),
            }));
        }
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Add {
            dest: sum,
            left: early,
            right: late,
            flags: None,
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(sum))));
        ssa.add_block(block);
        ssa.recompute_uses();
        let index = |value: SsaVarId| ssa.var_index(value).expect("a value of the function");
        let group = [early, dead, late].into_iter().map(index).collect();
        (ssa, group, [early, dead, late])
    }

    /// The interference by its definition, for the tests: at every write of
    /// a shared value's local, every value live out of the block, read by a
    /// successor's phi on its edge, read in it or, for a write at its top,
    /// live into it, is asked whether it is still to be read there.
    fn edges_by_every_candidate(
        interference: &Interference<'_, MockTarget>,
        component: &[usize],
    ) -> Vec<(u32, u32)> {
        let count = component.len();
        // How many values each component holds: one alone is never asked.
        let mut sizes: FxHashMap<usize, usize> = FxHashMap::default();
        for &root in component {
            let size = sizes.entry(root).or_insert(0usize);
            *size = size.saturating_add(1);
        }
        let shared = |value: usize| {
            component
                .get(value)
                .is_some_and(|root| sizes.get(root).copied().unwrap_or(0) > 1)
        };
        // The values each fold stands in for: `who` is read wherever a fold
        // that reads it is.
        let mut stands_for: Vec<SmallVec<[u32; 2]>> = vec![SmallVec::new(); count];
        for who in 0..count {
            for reader in interference.listing.readers(SsaVarId::from_index(who)) {
                if let (Some(slot), Ok(who)) =
                    (stands_for.get_mut(reader.index()), u32::try_from(who))
                {
                    slot.push(who);
                }
            }
        }
        // Each block's readers: every value an instruction there reads, a phi
        // operand aside, read on its incoming edge.
        let blocks = interference.listing.terminators.len();
        let mut read_in: Vec<Vec<u32>> = vec![Vec::new(); blocks];
        for value in 0..count {
            let Ok(index) = u32::try_from(value) else {
                continue;
            };
            for site in interference
                .defuse
                .uses_of(SsaVarId::from_index(value))
                .unwrap_or_default()
            {
                if !site.is_phi_operand()
                    && let Some(readers) = read_in.get_mut(site.block())
                    && readers.last() != Some(&index)
                {
                    readers.push(index);
                }
            }
        }
        // The copies each block holds, of every successor's phis: they run
        // together before its terminator, whichever edge it takes.
        let mut copied_in: Vec<Vec<(SsaVarId, SsaVarId)>> = vec![Vec::new(); blocks];
        for (&result, copies) in &interference.listing.copies {
            for &(predecessor, operand) in copies {
                if let Some(held) = copied_in.get_mut(predecessor) {
                    held.push((result, operand));
                }
            }
        }
        let mut seen = vec![usize::MAX; count];
        let mut stamp = 0usize;
        let mut edges: Vec<(u32, u32)> = Vec::new();
        for value in 0..count {
            if !shared(value) {
                continue;
            }
            let at = SsaVarId::from_index(value);
            let Some(def) = interference.defuse.def_site(at) else {
                continue;
            };
            let Ok(at_index) = u32::try_from(value) else {
                continue;
            };
            // The writes of `at`'s local: its definition, and for a phi
            // result the copy in each predecessor.
            let copies = interference
                .listing
                .copies
                .get(&at)
                .cloned()
                .unwrap_or_default();
            let record = |reader: SsaVarId, edges: &mut Vec<(u32, u32)>| {
                let Ok(reader_index) = u32::try_from(reader.index()) else {
                    return;
                };
                let stood = stands_for
                    .get(reader.index())
                    .map_or(&[][..], |values| values.as_slice());
                for &who in once(&reader_index).chain(stood) {
                    if who != at_index && component.get(who as usize) == component.get(value) {
                        edges.push((who.min(at_index), who.max(at_index)));
                    }
                }
            };
            stamp = stamp.wrapping_add(1);
            for reader in candidates(interference, def.block(), def.index().is_none(), &read_in) {
                if let Some(mark) = seen.get_mut(reader.index()) {
                    if *mark == stamp {
                        continue;
                    }
                    *mark = stamp;
                }
                if interference.live_at_definition(reader, at) {
                    record(reader, &mut edges);
                }
            }
            for &(predecessor, operand) in &copies {
                stamp = stamp.wrapping_add(1);
                for reader in candidates(interference, predecessor, false, &read_in) {
                    if let Some(mark) = seen.get_mut(reader.index()) {
                        if *mark == stamp {
                            continue;
                        }
                        *mark = stamp;
                    }
                    if reader != operand && interference.read_after_copies(reader, predecessor) {
                        record(reader, &mut edges);
                    }
                }
                // Another phi result copied in the same block is written at
                // the same point, and its local must hold its own operand on
                // its edge while this one holds this operand on this one: one
                // local for both holds whichever copy ran last on every edge,
                // unless both copy one value.
                for &(other, other_operand) in copied_in.get(predecessor).into_iter().flatten() {
                    if other != at && other_operand != operand {
                        record(other, &mut edges);
                    }
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    /// The values that can be still to be read where a local is written in
    /// `block`, for [`edges_by_every_candidate`].
    fn candidates<'r>(
        interference: &'r Interference<'_, MockTarget>,
        block: usize,
        at_top: bool,
        read_in: &'r [Vec<u32>],
    ) -> impl Iterator<Item = SsaVarId> + 'r {
        let out = interference
            .live
            .out_state(block)
            .into_iter()
            .flat_map(LivenessResult::variables);
        let phi_out = interference
            .analysis
            .phi_out_set(block)
            .into_iter()
            .flat_map(BitSet::iter)
            .map(SsaVarId::from_index);
        let into = interference
            .live
            .in_state(block)
            .filter(|_| at_top)
            .into_iter()
            .flat_map(LivenessResult::variables);
        let read = read_in
            .get(block)
            .into_iter()
            .flatten()
            .map(|value| SsaVarId::from_index(*value as usize));
        out.chain(phi_out).chain(into).chain(read)
    }

    /// **The candidates each write asks are the ones its definition names.**
    /// Over a loop header, a loop, values live across stores, a register
    /// numbered out of the order its values are defined, a slot's reloads, a
    /// register read at each of its definitions and a chain of diamonds
    /// offered as one register, the interference the writes decide, filed by
    /// component and swept down each block, is the one asking every value
    /// live at every write decides.
    #[test]
    fn interference_is_what_asking_every_candidate_decides() {
        let (numbered, numbered_group, _) = numbered_out_of_order();
        let every = |ssa: SsaFunction<MockTarget>| {
            let values: Vec<usize> = (0..ssa.variable_count()).collect();
            (ssa, values)
        };
        let functions = [
            every(header_of(40)),
            (testing::loop_counter_fixture(), Vec::new()),
            every(stores_across_blocks()),
            (numbered, numbered_group),
            reloads_of(30),
            sums_of(30),
            every(testing::diamond_chain_fixture(30)),
        ];
        for (ssa, group) in functions {
            let graph = SsaCfg::from_ssa(&ssa);
            let analysis = LiveVariables::new(&ssa);
            let live = DataFlowSolver::new(LiveVariables::new(&ssa))
                .solve(&ssa, &graph, &AnalysisContext::new(MACHINE))
                .expect("converges");
            let defuse = DefUseIndex::build_with_ops(&ssa);
            let listing = Listing::of(&ssa, &defuse, &[]);
            // The components as a gathering links them: each phi with its
            // operands, and the group's values together.
            let count = ssa.variable_count();
            let mut classes = Classes::new(count);
            for phi in ssa.blocks().iter().flat_map(|block| block.phi_nodes()) {
                for operand in phi.operands() {
                    classes.union(phi.result().index(), operand.value().index());
                }
            }
            for pair in group.windows(2) {
                if let [a, b] = pair {
                    classes.union(*a, *b);
                }
            }
            let component: Vec<usize> = (0..count).map(|value| classes.find(value)).collect();
            let interference = Interference::new(
                &analysis,
                &live,
                &defuse,
                &listing,
                None,
                &component,
                Spared::default(),
            );
            let mut decided: Vec<(u32, u32)> = Vec::new();
            for (value, list) in interference.neighbours.iter().enumerate() {
                let value = u32::try_from(value).expect("an index");
                decided.extend(
                    list.iter()
                        .filter(|&&other| value < other)
                        .map(|&other| (value, other)),
                );
            }
            decided.sort_unstable();
            let expected = edges_by_every_candidate(&interference, &component);
            assert!(
                !expected.is_empty(),
                "some pair interferes in {} blocks",
                ssa.block_count()
            );
            assert_eq!(decided, expected);
        }
    }

    /// **A value written while another is still to be read is kept apart
    /// from it, whatever order the two were numbered in.** In a register
    /// numbered out of the order its values are defined
    /// ([`numbered_out_of_order`]), `dead` is written while `early` is still
    /// to be read, so the two may not share a local, though `late`, defined
    /// after `dead`, may.
    #[test]
    fn a_write_is_kept_apart_from_what_is_live_whatever_their_numbering() {
        let (ssa, group, [early, dead, late]) = numbered_out_of_order();
        let gathered = gather(
            &ssa,
            vec![Group {
                values: group,
                in_memory: false,
                holds: Vec::new(),
                apart: Vec::new(),
            }],
        );
        let web = |value: SsaVarId| {
            gathered.representative(ssa.var_index(value).expect("a value of the function"))
        };
        assert_ne!(web(early), web(dead), "dead is written while early is live");
        assert_eq!(web(dead), web(late), "late is defined after dead's write");
    }

    /// A register that holds `x` and then, one after another, `values` sums
    /// each of which reads `x`: `x` is asked about at every sum's definition.
    fn sums_of(values: usize) -> (SsaFunction<MockTarget>, Vec<usize>) {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        let (x, sums) = builder
            .in_block(0, |block| {
                let x = block.load_arg(SsaDefSpec::argument(0, MockType::I32), 0)?;
                let one = block.const_i32(SsaDefSpec::tmp(MockType::I32), 1)?;
                let sums = (0..values)
                    .map(|_| block.add(SsaDefSpec::tmp(MockType::I32), x, one))
                    .collect::<Result<Vec<_>, _>>()?;
                block.ret(sums.last().copied())?;
                Ok((x, sums))
            })
            .expect("the block builds");
        let ssa = builder.finish().expect("the function builds");
        let group = once(x)
            .chain(sums)
            .map(|value| ssa.var_index(value).expect("a value"))
            .collect();
        (ssa, group)
    }

    /// **A value read at every one of a register's definitions is asked
    /// about each without walking its reads, and offered to each without
    /// walking its neighbours.** `x` and 1,000 sums each reading it, offered
    /// as one register: each sum's definition asks whether `x` is read later
    /// in the block, a search of its reads, and each sum, refused by `x`'s
    /// web, asks its own one neighbour rather than `x`'s thousand; the
    /// neighbours looked at are counted. `x` dies
    /// at the last sum, which reads it as it is written, so the two share a
    /// web; every sum before is written while `x` is still to be read, and
    /// those, each dead where it is written, share another.
    #[test]
    fn a_register_value_read_by_each_of_its_successors_is_kept_apart() {
        let (ssa, values) = sums_of(1_000);
        let gathered = gather(
            &ssa,
            vec![Group {
                values: values.clone(),
                in_memory: false,
                holds: Vec::new(),
                apart: Vec::new(),
            }],
        );
        let count = ssa.variable_count();
        assert!(
            gathered.looked_at <= count.saturating_mul(16),
            "{} neighbours looked at for {count} values",
            gathered.looked_at
        );
        let (&x, sums) = values.split_first().expect("x and the sums");
        let (&last, before) = sums.split_last().expect("the sums");
        assert_eq!(gathered.representative(last), gathered.representative(x));
        let web = gathered.representative(*before.first().expect("a sum"));
        assert!(
            before
                .iter()
                .all(|&sum| gathered.representative(sum) == web)
        );
        assert_ne!(web, gathered.representative(x));
    }
}

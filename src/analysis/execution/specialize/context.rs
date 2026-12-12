//! Context keys, finite value-set tracking, and generalization policy.
//!
//! Each residual block in a specialized function corresponds to one
//! structurally equal [`SpecKey`]: the source `(body, block)` plus the live
//! static variables, live static private-stack cells, dynamic variable/cell
//! phi shapes, and bounded call stack. Dynamic SSA variable ids never appear
//! in the key; they travel as phi operands of the residual block.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    analysis::execution::{
        Root,
        specialize::domain::{CellKey, StaticAtom},
    },
    ir::variable::SsaVarId,
    target::Target,
};

/// Bounded call-site frame identifying one inlined call on the specialization stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallFrameKey {
    /// Body index of the caller.
    pub caller_body: usize,
    /// Block index of the call instruction in the caller.
    pub block: usize,
    /// Instruction index of the call instruction in the caller.
    pub instruction: usize,
}

/// Structural key uniquely identifying one residual block.
///
/// Key equality is strictly structural (`PartialEq`/`Eq`); hashing is used only
/// as a lookup index.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpecKey<T: Target> {
    /// Source body index in the specializer's body table (0 is the root body).
    pub body: usize,
    /// Source basic block index.
    pub block: usize,
    /// Bounded call-site stack leading to this body.
    pub call_stack: Vec<CallFrameKey>,
    /// Live-in static variables at this block, sorted by `SsaVarId`.
    pub static_vars: Vec<(SsaVarId, StaticAtom<T>)>,
    /// Live-in dynamic variables that become block phis, sorted by `SsaVarId`.
    pub dynamic_vars: Vec<SsaVarId>,
    /// Live private-stack static memory cells, sorted by `CellKey`.
    pub static_mem: Vec<(CellKey, StaticAtom<T>)>,
    /// Live forwarded dynamic memory cell shapes, sorted by `CellKey`.
    pub dynamic_cells: Vec<(CellKey, bool)>,
    /// Roots clobbered by unresolved writes or unknown calls on this path.
    pub clobbered_roots: Vec<Option<Root>>,
    /// Whether the private stack has escaped on entry to this context.
    pub stack_escaped: bool,
}

/// Generalization priority tier for diverging static locations.
///
/// Pure guest data (loop induction variables, accumulators) is generalized
/// before address/stack-index variables, and dispatcher control state (`pc`,
/// CFF state variable) is generalized only as a last resort so genuine guest
/// loops inside a VM converge without collapsing the VM dispatcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GeneralizeTier {
    /// Guest data variables and memory cells that neither address memory nor
    /// drive control dispatch.
    Data = 0,
    /// Variables or memory cells that feed memory address arithmetic (e.g. VM
    /// stack pointer `sp`) without directly driving control dispatch.
    Address = 1,
    /// Variables or memory cells that feed a control dispatcher (`Switch`,
    /// `IndirectBranch`, indirect `Call`), generalized only when nothing else
    /// diverges.
    Dispatch = 2,
}

/// One static location at a `(body, block)` that can be demoted to dynamic
/// when per-block context splitting exceeds its budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GeneralizeTarget {
    /// Force this SSA variable dynamic (materialized into a residual phi).
    Var(SsaVarId),
    /// Force this memory cell flushed to residual memory.
    Mem(CellKey),
}

/// Per-`(body, block)` set of locations demoted from static to dynamic across
/// generalization restarts.
#[derive(Debug, Clone, Default)]
pub struct Demoted {
    /// SSA variables forced dynamic on entry to `(body, block)`.
    vars: BTreeMap<(usize, usize), BTreeSet<SsaVarId>>,
    /// Memory cells forced flushed on entry to `(body, block)`.
    mem: BTreeMap<(usize, usize), BTreeSet<CellKey>>,
}

impl Demoted {
    /// Returns whether `var` is demoted on entry to `(body, block)`.
    #[must_use]
    pub fn is_var_demoted(&self, body: usize, block: usize, var: SsaVarId) -> bool {
        self.vars
            .get(&(body, block))
            .is_some_and(|set| set.contains(&var))
    }

    /// Returns the set of memory cells forced flushed on entry to `(body, block)`.
    #[must_use]
    pub fn mem_demoted(&self, body: usize, block: usize) -> Option<&BTreeSet<CellKey>> {
        self.mem.get(&(body, block))
    }

    /// Records a newly generalized location at `(body, block)`, returning
    /// `true` if it was not already demoted.
    pub fn demote(&mut self, body: usize, block: usize, target: GeneralizeTarget) -> bool {
        match target {
            GeneralizeTarget::Var(var) => self.vars.entry((body, block)).or_default().insert(var),
            GeneralizeTarget::Mem(cell) => self.mem.entry((body, block)).or_default().insert(cell),
        }
    }

    /// Returns how many distinct locations have been generalized.
    #[must_use]
    pub fn count(&self) -> usize {
        let vars: usize = self.vars.values().map(BTreeSet::len).sum();
        let mem: usize = self.mem.values().map(BTreeSet::len).sum();
        vars.saturating_add(mem)
    }
}

/// Distinct static atoms observed per variable at each `(body, block)` site.
type SiteVarValues<T> = BTreeMap<(usize, usize), BTreeMap<SsaVarId, Vec<StaticAtom<T>>>>;

/// Distinct static atoms observed per memory cell at each `(body, block)` site.
type SiteMemValues<T> = BTreeMap<(usize, usize), BTreeMap<CellKey, Vec<StaticAtom<T>>>>;

/// Tracks distinct static values observed per location at each `(body, block)`
/// so generalization demotes the actual diverging variable or memory cell.
#[derive(Debug)]
pub struct ValueTracker<T: Target> {
    /// Number of distinct residual contexts created per `(body, block)`.
    contexts_per_block: BTreeMap<(usize, usize), usize>,
    /// Distinct static atoms observed per variable at each `(body, block)` site.
    var_values: SiteVarValues<T>,
    /// Distinct static atoms observed per memory cell at each `(body, block)` site.
    mem_values: SiteMemValues<T>,
    /// Maximum distinct contexts allowed per `(body, block)` before demoting.
    per_block_limit: usize,
}

impl<T: Target> ValueTracker<T> {
    /// Creates a new tracker enforcing `per_block_limit` distinct contexts per block.
    #[must_use]
    pub const fn new(per_block_limit: usize) -> Self {
        Self {
            contexts_per_block: BTreeMap::new(),
            var_values: BTreeMap::new(),
            mem_values: BTreeMap::new(),
            per_block_limit,
        }
    }

    /// Records a newly created `key` and returns the best location to generalize
    /// if `(key.body, key.block)` exceeds `per_block_limit`.
    pub fn record(
        &mut self,
        key: &SpecKey<T>,
        tier_of: impl Fn(usize, &GeneralizeTarget) -> GeneralizeTier,
    ) -> Option<GeneralizeTarget> {
        let site = (key.body, key.block);
        let count = self.contexts_per_block.entry(site).or_insert(0);
        *count = count.saturating_add(1);

        let cap = self.per_block_limit.saturating_add(2);
        if !key.static_vars.is_empty() {
            let site_vars = self.var_values.entry(site).or_default();
            for (var, atom) in &key.static_vars {
                let seen = site_vars.entry(*var).or_default();
                if seen.len() < cap && !seen.contains(atom) {
                    seen.push(atom.clone());
                }
            }
        }
        if !key.static_mem.is_empty() {
            let site_mem = self.mem_values.entry(site).or_default();
            for (cell, atom) in &key.static_mem {
                let seen = site_mem.entry(*cell).or_default();
                if seen.len() < cap && !seen.contains(atom) {
                    seen.push(atom.clone());
                }
            }
        }

        if *count > self.per_block_limit {
            self.pick_diverging(key.body, key.block, &tier_of)
        } else {
            None
        }
    }

    /// Picks the best diverging `(body, block, target)` across all blocks when
    /// the global context budget trips before any single block reaches
    /// `per_block_limit`.
    pub fn pick_global_diverging(
        &self,
        tier_of: impl Fn(usize, &GeneralizeTarget) -> GeneralizeTier,
    ) -> Option<(usize, usize, GeneralizeTarget)> {
        let mut best: Option<(GeneralizeTier, usize, usize, usize, usize, GeneralizeTarget)> = None;
        for (&(body, block), &site_count) in &self.contexts_per_block {
            if site_count <= 1 {
                continue;
            }
            if let Some((tier, card, target)) = self.best_for_site(body, block, &tier_of) {
                let better = match &best {
                    None => true,
                    Some((best_tier, best_card, best_site_count, _, _, _)) => {
                        tier < *best_tier
                            || (tier == *best_tier
                                && (card > *best_card
                                    || (card == *best_card && site_count > *best_site_count)))
                    }
                };
                if better {
                    best = Some((tier, card, site_count, body, block, target));
                }
            }
        }
        best.map(|(_, _, _, body, block, target)| (body, block, target))
    }

    /// Selects the static variable or memory cell at `(body, block)` with the
    /// lowest [`GeneralizeTier`] and highest observed cardinality (> 1),
    /// breaking ties deterministically.
    fn pick_diverging(
        &self,
        body: usize,
        block: usize,
        tier_of: &impl Fn(usize, &GeneralizeTarget) -> GeneralizeTier,
    ) -> Option<GeneralizeTarget> {
        self.best_for_site(body, block, tier_of)
            .map(|(_, _, target)| target)
    }

    /// Returns `(tier, cardinality, target)` for the best diverging location at
    /// `(body, block)`.
    fn best_for_site(
        &self,
        body: usize,
        block: usize,
        tier_of: &impl Fn(usize, &GeneralizeTarget) -> GeneralizeTier,
    ) -> Option<(GeneralizeTier, usize, GeneralizeTarget)> {
        let mut best: Option<(GeneralizeTier, usize, GeneralizeTarget)> = None;

        let site = (body, block);
        if let Some(site_vars) = self.var_values.get(&site) {
            for (&var, values) in site_vars {
                if values.len() <= 1 {
                    continue;
                }
                let target = GeneralizeTarget::Var(var);
                let tier = tier_of(body, &target);
                let better = match &best {
                    None => true,
                    Some((best_tier, best_len, _)) => {
                        tier < *best_tier || (tier == *best_tier && values.len() > *best_len)
                    }
                };
                if better {
                    best = Some((tier, values.len(), target));
                }
            }
        }

        if let Some(site_mem) = self.mem_values.get(&site) {
            for (&cell, values) in site_mem {
                if values.len() <= 1 {
                    continue;
                }
                let target = GeneralizeTarget::Mem(cell);
                let tier = tier_of(body, &target);
                let better = match &best {
                    None => true,
                    Some((best_tier, best_len, _)) => {
                        tier < *best_tier || (tier == *best_tier && values.len() > *best_len)
                    }
                };
                if better {
                    best = Some((tier, values.len(), target));
                }
            }
        }

        best
    }
}

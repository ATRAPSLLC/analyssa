//! What operations before a row made on every way to it.
//!
//! A key is made before a row when, on every way control reaches the row, an
//! operation made it and nothing since cleared what was made. It is a
//! must-analysis over the exception-aware control flow: nothing is made at
//! the entry, and nothing at a handler's start either, since a throw from
//! anywhere in a block reaches it ahead of whatever the rest of the block
//! makes. Faultless reads ask it which cells an access already made
//! ([`FaultlessReads`](crate::analysis::FaultlessReads)), and memory SSA which
//! static fields an access already had a type initializer run for
//! ([`Initializers`](crate::analysis::Initializers)).

use std::hash::Hash;

use rustc_hash::FxHashSet;

use crate::{
    analysis::cfg::SsaCfg,
    graph::{RootedGraph, algorithms::reverse_postorder},
    ir::{SsaFunction, SsaOp},
    target::Target,
};

/// What one operation does to the keys made ([`EveryWay`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Made<K> {
    /// It undoes everything made before it.
    Cleared,
    /// It makes this key.
    Key(K),
    /// Neither.
    Nothing,
}

/// The keys made on every way into each block of one function, as a step
/// function says what each operation makes ([`Made`]).
#[derive(Debug, Clone)]
pub struct EveryWay<K> {
    /// The keys made on every way into each block: `None` for a block no way
    /// enters.
    entered: Vec<Option<FxHashSet<K>>>,
}

impl<K: Clone + Eq + Hash> EveryWay<K> {
    /// The keys made on every way into each block of `ssa`, `step` saying what
    /// the operation at each row makes.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function.
    /// * `step` - What the operation at row `row` of `block` makes.
    #[must_use]
    pub fn of<T: Target>(
        ssa: &SsaFunction<T>,
        step: impl Fn(&SsaOp<T>, usize, usize) -> Made<K>,
    ) -> Self {
        let cfg = SsaCfg::from_ssa(ssa);
        Self::of_with_cfg(ssa, &cfg, step)
    }

    /// The keys made on every way into each block of `ssa`, reusing an existing
    /// `cfg` and precomputing per-block `(clears, gen)` summaries once so
    /// fixpoint iterations do not rescan instructions.
    #[must_use]
    pub fn of_with_cfg<T: Target>(
        ssa: &SsaFunction<T>,
        cfg: &SsaCfg<'_, T>,
        step: impl Fn(&SsaOp<T>, usize, usize) -> Made<K>,
    ) -> Self {
        let count = ssa.block_count();
        let entry = cfg.entry().index();
        let order = reverse_postorder(cfg, cfg.entry());
        // Precompute per-block transfer summaries once: whether the block
        // clears incoming keys, and the keys made after its last clear.
        let mut summaries: Vec<(bool, FxHashSet<K>)> = Vec::with_capacity(count);
        for block_idx in 0..count {
            let mut clears = false;
            let mut made = FxHashSet::default();
            if let Some(body) = ssa.block(block_idx) {
                for (row, instruction) in body.instructions().iter().enumerate() {
                    match step(instruction.op(), block_idx, row) {
                        Made::Cleared => {
                            clears = true;
                            made.clear();
                        }
                        Made::Key(key) => {
                            made.insert(key);
                        }
                        Made::Nothing => {}
                    }
                }
            }
            summaries.push((clears, made));
        }

        let mut entered: Vec<Option<FxHashSet<K>>> = vec![None; count];
        let mut left: Vec<Option<FxHashSet<K>>> = vec![None; count];
        let mut changed = true;
        while changed {
            changed = false;
            for node in &order {
                let block = node.index();
                let into = if block == entry || !cfg.exceptional_predecessors(block).is_empty() {
                    Some(FxHashSet::default())
                } else {
                    cfg.predecessor_blocks(block)
                        .filter_map(|from| left.get(from).and_then(Option::as_ref))
                        .fold(None, |acc: Option<FxHashSet<K>>, other| match acc {
                            None => Some(other.clone()),
                            Some(mut met) => {
                                met.retain(|key| other.contains(key));
                                Some(met)
                            }
                        })
                };
                let Some(into) = into else {
                    continue;
                };
                let made = match summaries.get(block) {
                    Some((true, gen_set)) => gen_set.clone(),
                    Some((false, gen_set)) => {
                        let mut out = into.clone();
                        out.extend(gen_set.iter().cloned());
                        out
                    }
                    None => into.clone(),
                };
                let (Some(entering), Some(leaving)) = (entered.get_mut(block), left.get_mut(block))
                else {
                    continue;
                };
                if entering.as_ref() != Some(&into) || leaving.as_ref() != Some(&made) {
                    *entering = Some(into);
                    *leaving = Some(made);
                    changed = true;
                }
            }
        }
        Self { entered }
    }

    /// Whether `key` is made on every way to row `row` of `block`: by a row of
    /// the block before it with nothing clearing it since, or on every way
    /// into the block with nothing before the row clearing it.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function this was computed for.
    /// * `step` - The step function it was computed with.
    /// * `block` / `row` - The row.
    /// * `key` - The key asked about.
    #[must_use]
    pub fn before<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        step: impl Fn(&SsaOp<T>, usize, usize) -> Made<K>,
        block: usize,
        row: usize,
        key: &K,
    ) -> bool {
        let Some(rows) = ssa.block(block).map(|body| body.instructions()) else {
            return false;
        };
        for (at, instruction) in rows.iter().enumerate().take(row).rev() {
            match step(instruction.op(), block, at) {
                Made::Cleared => return false,
                Made::Key(made) if made == *key => return true,
                Made::Key(_) | Made::Nothing => {}
            }
        }
        self.entered
            .get(block)
            .and_then(Option::as_ref)
            .is_some_and(|made| made.contains(key))
    }
}

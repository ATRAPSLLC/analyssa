//! The identities a path took since a mark, renamed to the ones it held there.
//!
//! A path takes a fresh number for every activation it enters, every run of
//! a definition that names a value nobody knows ([`Root::Opaque`]), and every
//! block a model allocates ([`Root::Heap`]). A loop that does any of these
//! comes back round with a state that differs from the one it held a cycle
//! before only in those numbers: each round takes as many as the last, in
//! the same order. [`Renaming`] maps the numbers a state took since a mark
//! down by how many were taken in between, and leaves the older ones as they
//! are, so the renamed state equals the mark's exactly when the two do the
//! same from there on.
//!
//! The mapping is a bijection that keeps the numbers' order only where no
//! older number lies at or above the lowest a renamed one lands on: two
//! numbers would then merge, or swap places in every map keyed by them.
//! [`Renaming::holds`] says whether it does.
//!
//! [`Root::Opaque`]: crate::analysis::execution::value::Root::Opaque
//! [`Root::Heap`]: crate::analysis::execution::value::Root::Heap

use std::{collections::BTreeMap, mem, rc::Rc, sync::Arc};

use crate::{
    Runs,
    ir::{CallInputKey, variable::SsaVarId},
};

/// How one kind of number is renamed.
#[derive(Debug, Clone, Copy)]
struct Shift {
    /// The first number taken after the mark.
    from: u64,
    /// How many were taken since.
    by: u64,
    /// The lowest number a renamed one landed on.
    lowest: Option<u64>,
    /// The highest number taken before the mark that was met.
    kept: Option<u64>,
    /// Whether a number taken since the mark had no number to land on.
    under: bool,
}

impl Shift {
    /// Renames from a mark whose next number was `from` to a state whose
    /// next number is `now`.
    const fn new(from: u64, now: u64) -> Self {
        Self {
            from,
            by: now.saturating_sub(from),
            lowest: None,
            kept: None,
            under: false,
        }
    }

    /// Renames `number`.
    fn rename(&mut self, number: &mut u32) {
        let held = u64::from(*number);
        if held < self.from {
            self.kept = Some(self.kept.map_or(held, |kept| kept.max(held)));
            return;
        }
        match held
            .checked_sub(self.by)
            .and_then(|lands| u32::try_from(lands).ok())
        {
            Some(lands) => {
                let lands64 = u64::from(lands);
                self.lowest = Some(self.lowest.map_or(lands64, |lowest| lowest.min(lands64)));
                *number = lands;
            }
            None => self.under = true,
        }
    }

    /// Whether every number met keeps its order and stays apart.
    fn holds(&self) -> bool {
        !self.under
            && match (self.kept, self.lowest) {
                (Some(kept), Some(lowest)) => kept < lowest,
                _ => true,
            }
    }
}

/// The numbers a state took since a mark, renamed to the mark's: activations,
/// runs of definitions, and allocated blocks, each by how many of its kind
/// were taken in between.
#[derive(Debug, Clone, Copy)]
pub struct Renaming {
    /// Activation numbers.
    activations: Shift,
    /// Runs of definitions.
    runs: Shift,
    /// Allocated blocks.
    heaps: Shift,
}

impl Renaming {
    /// Renames from a mark whose next activation, run and block were
    /// `mark`, to a state whose next ones are `now`.
    #[must_use]
    pub const fn since(mark: [u64; 3], now: [u64; 3]) -> Self {
        let [activations, runs, heaps] = mark;
        let [activations_now, runs_now, heaps_now] = now;
        Self {
            activations: Shift::new(activations, activations_now),
            runs: Shift::new(runs, runs_now),
            heaps: Shift::new(heaps, heaps_now),
        }
    }

    /// Whether no number was taken since the mark: renaming changes nothing.
    #[must_use]
    pub const fn is_identity(&self) -> bool {
        self.activations.by == 0 && self.runs.by == 0 && self.heaps.by == 0
    }

    /// Renames an activation number.
    pub fn activation(&mut self, number: &mut u32) {
        self.activations.rename(number);
    }

    /// Renames a run of a definition.
    pub fn run(&mut self, number: &mut u32) {
        self.runs.rename(number);
    }

    /// Renames an allocated block's number.
    pub fn heap(&mut self, number: &mut u32) {
        self.heaps.rename(number);
    }

    /// Whether the renaming met so far is a bijection that keeps every
    /// kind's order: no number taken before the mark lies at or above the
    /// lowest a renamed one lands on, and every renamed one lands on a
    /// number.
    #[must_use]
    pub fn holds(&self) -> bool {
        self.activations.holds() && self.runs.holds() && self.heaps.holds()
    }
}

/// A value that holds the numbers a path takes, renamed in place.
///
/// Each implementation visits every number its value holds, every field
/// named, so a field added later is renamed or stated to hold none.
pub trait Rename {
    /// Renames every number this value holds.
    fn rename(&mut self, renaming: &mut Renaming);
}

/// Values that hold no number a path takes.
macro_rules! holds_none {
    ($($held:ty),* $(,)?) => {
        $(impl Rename for $held {
            fn rename(&mut self, _: &mut Renaming) {}
        })*
    };
}

holds_none!(u8, u64, i64, i128, usize, bool, SsaVarId, CallInputKey);

impl<V: Rename> Rename for Option<V> {
    fn rename(&mut self, renaming: &mut Renaming) {
        if let Some(held) = self {
            held.rename(renaming);
        }
    }
}

impl<V: Rename> Rename for Vec<V> {
    fn rename(&mut self, renaming: &mut Renaming) {
        for held in self {
            held.rename(renaming);
        }
    }
}

impl<V: Rename + Clone> Rename for Arc<V> {
    fn rename(&mut self, renaming: &mut Renaming) {
        Arc::make_mut(self).rename(renaming);
    }
}

impl<V: Rename + Clone> Rename for Rc<V> {
    fn rename(&mut self, renaming: &mut Renaming) {
        Rc::make_mut(self).rename(renaming);
    }
}

impl<A: Rename, B: Rename> Rename for (A, B) {
    fn rename(&mut self, renaming: &mut Renaming) {
        self.0.rename(renaming);
        self.1.rename(renaming);
    }
}

impl<A: Rename, B: Rename, C: Rename> Rename for (A, B, C) {
    fn rename(&mut self, renaming: &mut Renaming) {
        self.0.rename(renaming);
        self.1.rename(renaming);
        self.2.rename(renaming);
    }
}

/// A map keyed by values holding numbers is built again under its renamed
/// keys: a renaming that holds keeps their order, but not the map's shape.
impl<K: Rename + Ord, V: Rename> Rename for BTreeMap<K, V> {
    fn rename(&mut self, renaming: &mut Renaming) {
        let held = mem::take(self);
        for (mut key, mut value) in held {
            key.rename(renaming);
            value.rename(renaming);
            self.insert(key, value);
        }
    }
}

/// Runs of coordinates holding numbers are built again under their renamed
/// ends, as a map keyed by them is.
impl<T: Rename + Ord + Copy> Rename for Runs<T> {
    fn rename(&mut self, renaming: &mut Renaming) {
        let held = mem::take(self);
        for run in held.iter() {
            let (mut start, mut end) = (run.start, run.end);
            start.rename(renaming);
            end.rename(renaming);
            self.insert(start..end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Numbers taken since the mark land a cycle before; older ones stay,
    /// and must lie below every one that landed.** A mark whose next run was
    /// 10 and a state whose next is 13: run 12 lands on 9, run 4 stays. A
    /// state that still holds run 9 from before the mark would merge it with
    /// the renamed 12, and a run taken since the mark with nothing three
    /// below it has nowhere to land.
    #[test]
    fn numbers_taken_since_the_mark_land_a_cycle_before() {
        let mut renaming = Renaming::since([1, 10, 0], [1, 13, 0]);
        assert!(!renaming.is_identity());
        let (mut taken, mut older) = (12, 4);
        renaming.run(&mut taken);
        renaming.run(&mut older);
        assert_eq!((taken, older), (9, 4));
        assert!(renaming.holds());

        let mut merged = Renaming::since([1, 10, 0], [1, 13, 0]);
        let (mut taken, mut older) = (12, 9);
        merged.run(&mut taken);
        merged.run(&mut older);
        assert!(!merged.holds(), "the old 9 and the renamed 12 would merge");

        let mut under = Renaming::since([1, 2, 0], [1, 8, 0]);
        let mut taken = 3;
        under.run(&mut taken);
        assert!(!under.holds(), "run 3 lands below zero");

        assert!(Renaming::since([4, 5, 6], [4, 5, 6]).is_identity());
    }
}

//! The low bits of the bases of the roots a run names for want of computing
//! them, which hold for as long as the root is named.

use std::{collections::BTreeMap, mem, sync::Arc};

use crate::analysis::execution::{
    alignment::RootCongruence,
    renaming::{Rename, Renaming},
    value::Root,
};

/// The known low bits of the base of each root a run named for want of
/// computing its address ([`Root::Opaque`]): an address masked to a page
/// names a root whose base is a page's.
///
/// The root names one definition of one value in one activation, so what
/// is known of its base holds wherever the root is named: after the value
/// is redefined, after its activation returns, in memory or in a caller.
/// Two paths that meet know of a root what both know of it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Bases(Arc<BTreeMap<Root, RootCongruence>>);

impl Rename for Bases {
    fn rename(&mut self, renaming: &mut Renaming) {
        if self.0.is_empty() || renaming.is_identity() {
            return;
        }
        let held = Arc::make_mut(&mut self.0);
        *held = mem::take(held)
            .into_iter()
            .map(|(mut root, congruence)| {
                root.rename(renaming);
                (root, congruence)
            })
            .collect();
    }
}

impl Bases {
    /// States the low bits of `root`'s base: the run named it, so this
    /// path knows its base as the operation naming it states.
    pub fn align(&mut self, root: Root, congruence: RootCongruence) {
        if self.0.get(&root) != Some(&congruence) {
            Arc::make_mut(&mut self.0).insert(root, congruence);
        }
    }

    /// The low bits of `root`'s base, where they are known.
    #[must_use]
    pub fn get(&self, root: Root) -> Option<RootCongruence> {
        self.0.get(&root).copied()
    }

    /// What both of two paths know of the roots' bases.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        if Arc::ptr_eq(&self.0, &other.0) {
            return self.clone();
        }
        Self(Arc::new(
            self.0
                .iter()
                .filter_map(|(root, left)| {
                    let right = other.0.get(root)?;
                    Some((*root, left.meet(*right)?))
                })
                .collect(),
        ))
    }
}

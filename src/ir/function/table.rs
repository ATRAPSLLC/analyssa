//! A function's variable table, stamped in two parts.
//!
//! What each value is - its origin, version, definition, type, uses and role -
//! is one part of the function's state ([`Part::Variables`](crate::ir::function::Part::Variables)), and what the host
//! knows about each value is another ([`Part::VariableFacts`](crate::ir::function::Part::VariableFacts)): an analysis
//! that reads no value's facts holds while the host records them. Every write
//! says whether it changed anything, and only a change takes a stamp, so a
//! write that leaves the table as it was is no write.

use std::{
    fmt,
    ops::{Deref, DerefMut},
};

use crate::{
    ir::{
        stamps::Stamp,
        variable::{SsaVarId, SsaVariable},
    },
    target::Target,
};

/// A function's variables, with the stamp of the last write to what they are
/// and the stamp of the last write to what the host knows about them.
///
/// Reading is a plain borrow. A write through [`Self::modify`] or
/// [`Self::modify_facts`] takes a stamp only where it changed something; one
/// through `DerefMut` may change anything, so it takes both.
pub struct VariableTable<T: Target> {
    /// The variables, indexed by id.
    variables: Vec<SsaVariable<T>>,
    /// The write that last changed a variable ([`Part::Variables`](crate::ir::function::Part::Variables)).
    stamp: Stamp,
    /// The write that last changed a variable's facts
    /// ([`Part::VariableFacts`](crate::ir::function::Part::VariableFacts)).
    facts: Stamp,
}

impl<T: Target> VariableTable<T> {
    /// Holds `variables`, as a write that just made them.
    pub fn new(variables: Vec<SsaVariable<T>>) -> Self {
        Self {
            variables,
            stamp: Stamp::fresh(),
            facts: Stamp::fresh(),
        }
    }

    /// The write that last changed what a variable is ([`Part::Variables`](crate::ir::function::Part::Variables)).
    #[must_use]
    pub const fn stamp(&self) -> Stamp {
        self.stamp
    }

    /// The write that last changed what the host knows about a variable
    /// ([`Part::VariableFacts`](crate::ir::function::Part::VariableFacts)).
    #[must_use]
    pub const fn facts_stamp(&self) -> Stamp {
        self.facts
    }

    /// Writes the variable `id` with `write`, which says whether it changed
    /// it, and takes fresh stamps only where it did. `write` may change the
    /// variable's facts too, so a change renews both parts.
    ///
    /// # Returns
    ///
    /// What `write` returned; `false` when there is no variable `id`.
    pub fn modify(
        &mut self,
        id: SsaVarId,
        write: impl FnOnce(&mut SsaVariable<T>) -> bool,
    ) -> bool {
        let Some(variable) = self.variables.get_mut(id.index()) else {
            return false;
        };
        let changed = write(variable);
        if changed {
            self.renew();
        }
        changed
    }

    /// Writes what the host knows about the variable `id` with `write`, which
    /// says whether it changed it, and takes a fresh facts stamp only where it
    /// did: the rest of the table keeps its stamp.
    ///
    /// # Returns
    ///
    /// What `write` returned; `false` when there is no variable `id`.
    pub fn modify_facts(
        &mut self,
        id: SsaVarId,
        write: impl FnOnce(&mut T::VariableFacts) -> bool,
    ) -> bool {
        let Some(variable) = self.variables.get_mut(id.index()) else {
            return false;
        };
        let changed = write(variable.facts_mut());
        if changed {
            self.facts = Stamp::fresh();
        }
        changed
    }

    /// Writes every variable with `write`, handed its index and the variable,
    /// which says whether it changed it, and takes fresh stamps only when one
    /// write did.
    ///
    /// # Returns
    ///
    /// How many variables `write` changed.
    pub fn modify_each(
        &mut self,
        mut write: impl FnMut(usize, &mut SsaVariable<T>) -> bool,
    ) -> usize {
        let mut changed = 0usize;
        for (index, variable) in self.variables.iter_mut().enumerate() {
            if write(index, variable) {
                changed = changed.saturating_add(1);
            }
        }
        if changed > 0 {
            self.renew();
        }
        changed
    }

    /// Writes every variable's structural metadata (not host facts) with
    /// `write`, handed its index and the variable, which says whether it
    /// changed it, and takes only a `Part::Variables` stamp when at least one
    /// variable changed (leaving `Part::VariableFacts` intact).
    ///
    /// # Returns
    ///
    /// How many variables `write` changed.
    pub fn modify_each_metadata(
        &mut self,
        mut write: impl FnMut(usize, &mut SsaVariable<T>) -> bool,
    ) -> usize {
        let mut changed = 0usize;
        for (index, variable) in self.variables.iter_mut().enumerate() {
            if write(index, variable) {
                changed = changed.saturating_add(1);
            }
        }
        if changed > 0 {
            self.stamp = Stamp::fresh();
        }
        changed
    }

    /// Releases the capacity the table and each variable's use list hold past
    /// their contents. What they hold is unchanged, so no stamp is taken.
    pub fn reclaim(&mut self) {
        self.variables.shrink_to_fit();
        for variable in &mut self.variables {
            variable.shrink_to_fit();
        }
    }

    /// Takes fresh stamps for both parts.
    fn renew(&mut self) {
        self.stamp = Stamp::fresh();
        self.facts = Stamp::fresh();
    }
}

impl<T: Target> Clone for VariableTable<T> {
    fn clone(&self) -> Self {
        Self {
            variables: self.variables.clone(),
            stamp: self.stamp,
            facts: self.facts,
        }
    }
}

impl<T: Target> Deref for VariableTable<T> {
    type Target = Vec<SsaVariable<T>>;

    fn deref(&self) -> &Self::Target {
        &self.variables
    }
}

impl<T: Target> DerefMut for VariableTable<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.renew();
        &mut self.variables
    }
}

impl<T: Target> fmt::Debug for VariableTable<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.variables.fmt(f)
    }
}

#[cfg(feature = "serde")]
impl<T: Target> serde::Serialize for VariableTable<T>
where
    SsaVariable<T>: serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.variables.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: Target> serde::Deserialize<'de> for VariableTable<T>
where
    SsaVariable<T>: serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::deserialize(deserializer).map(Self::new)
    }
}

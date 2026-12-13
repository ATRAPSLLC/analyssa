//! The candidates a structural pass passes over because their edits were
//! undone.
//!
//! A pass that rewrites one candidate at a time runs each edit verified
//! ([`PassEnv::edit`]): an edit the verifier refuses leaves the function as it
//! was before that edit. That is
//! the candidate's answer, as a matcher's no is: the pass records it, passes
//! over the candidate and goes on, and every edit made before it stays.

use std::collections::BTreeSet;

use crate::{Result, events::EventKind, scheduling::PassEnv, target::Target};

/// The candidates whose edits were undone since the function last changed,
/// which a pass's search passes over: each is judged again once another edit
/// has given it a new function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declines<K: Ord> {
    /// The candidates passed over, by the key the search knows them by.
    keys: BTreeSet<K>,
}

impl<K: Ord> Declines<K> {
    /// No candidate declined.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            keys: BTreeSet::new(),
        }
    }

    /// Whether the search passes over `key`.
    #[must_use]
    pub fn contains(&self, key: &K) -> bool {
        self.keys.contains(key)
    }

    /// Settles one candidate's edit: an applied edit is recorded as the
    /// restructuring `message` names and clears every decline, since the
    /// function they were judged on is gone; an undone one is recorded
    /// declined, with why, and its key passed over from here.
    ///
    /// # Arguments
    ///
    /// * `env` - The pass's environment, which records the event.
    /// * `outcome` - What the candidate's verified edit session returned
    ///   ([`PassEnv::edit`]).
    /// * `key` - The candidate, or `None` for one the search moves past
    ///   itself.
    /// * `location` - The block the event names.
    /// * `message` - What the edit does.
    ///
    /// # Returns
    ///
    /// Whether the edit was applied.
    pub fn settle<T: Target, R>(
        &mut self,
        env: &PassEnv<'_, T>,
        outcome: Result<R>,
        key: Option<K>,
        location: usize,
        message: String,
    ) -> bool {
        match outcome {
            Ok(_) => {
                env.record(EventKind::ControlFlowRestructured)
                    .location(location)
                    .message(message);
                self.keys.clear();
                true
            }
            Err(error) => {
                env.declined(message, &error).location(location);
                self.keys.extend(key);
                false
            }
        }
    }
}

impl<K: Ord> Default for Declines<K> {
    fn default() -> Self {
        Self::new()
    }
}

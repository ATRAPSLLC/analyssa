//! A value a function shares with its snapshots until one of them writes it.
//!
//! A function's snapshot, taken before an edit session or a pass group runs,
//! is a clone the function is restored from when the edit is refused. The
//! instructions and phis of a block and the uses of a variable are the bulk
//! of a function; held as [`Shared`], a clone of them costs a reference count,
//! and the first write after a clone copies only the one it writes. A
//! snapshot then costs what the function's block and variable headers cost,
//! and every edit session can keep one.

use std::{
    fmt,
    ops::{Deref, DerefMut},
    sync::Arc,
};

/// A value shared between clones until one is written: reading is a plain
/// borrow, a clone shares the value, and a write copies it first when another
/// clone still holds it ([`Arc::make_mut`]).
#[derive(Default, PartialEq, Eq, Hash)]
pub struct Shared<V: Clone>(Arc<V>);

impl<V: Clone> Shared<V> {
    /// Holds `value`, shared with nothing yet.
    pub fn new(value: V) -> Self {
        Self(Arc::new(value))
    }

    /// The value to write in place, where nothing else shares it: what a
    /// write that would only tidy the value (releasing spare capacity) asks
    /// for, so that it copies nothing a snapshot still holds.
    pub fn unshared_mut(&mut self) -> Option<&mut V> {
        Arc::get_mut(&mut self.0)
    }

    /// Replaces the value with `value`, sharing nothing: what a write that
    /// discards the old value does, so that it never copies it first.
    pub fn replace(&mut self, value: V) {
        self.0 = Arc::new(value);
    }
}

impl<V: Clone> Clone for Shared<V> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<V: Clone> Deref for Shared<V> {
    type Target = V;

    fn deref(&self) -> &V {
        &self.0
    }
}

impl<V: Clone> DerefMut for Shared<V> {
    fn deref_mut(&mut self) -> &mut V {
        Arc::make_mut(&mut self.0)
    }
}

impl<V: Clone> From<V> for Shared<V> {
    fn from(value: V) -> Self {
        Self::new(value)
    }
}

impl<V: Clone + fmt::Debug> fmt::Debug for Shared<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(feature = "serde")]
impl<V: Clone + serde::Serialize> serde::Serialize for Shared<V> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, V: Clone + serde::Deserialize<'de>> serde::Deserialize<'de> for Shared<V> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        V::deserialize(deserializer).map(Self::new)
    }
}

#[cfg(test)]
mod tests {
    use super::Shared;

    /// **A clone shares the value until one of them writes it.** Writing the
    /// clone leaves the original as it was, and the original's value is the
    /// one it held.
    #[test]
    fn a_write_copies_only_what_another_clone_holds() {
        let original = Shared::new(vec![1, 2, 3]);
        let mut snapshot = original.clone();
        assert!(std::ptr::eq(original.as_ptr(), snapshot.as_ptr()));
        snapshot.push(4);
        assert_eq!(*original, [1, 2, 3]);
        assert_eq!(*snapshot, [1, 2, 3, 4]);
        assert!(!std::ptr::eq(original.as_ptr(), snapshot.as_ptr()));
    }
}

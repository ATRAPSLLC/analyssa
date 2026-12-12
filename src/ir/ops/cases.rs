//! Switch case tables: which selector value transfers to which block.
//!
//! [`SwitchCases`] is the case table of [`SsaOp::Switch`](crate::ir::ops::SsaOp::Switch).
//! One type serves every dispatch shape a lift meets: an index into a table of
//! targets (a CIL `switch`, a native jump table), a run of consecutive keys from
//! a first key that need not be zero (a Dalvik `packed-switch`), and a sparse set
//! of keys (a Dalvik `sparse-switch`, a lowered `lookupswitch`).

use std::{error::Error, fmt};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{
    encoder::{ContentWriter, Emit},
    ir::content::ContentSink,
    target::Target,
};

/// The cases of a switch: each key a selector can hold and the block it
/// transfers to.
///
/// Keys are held sign-extended to 64 bits. A key matches a selector when the
/// two are equal in the selector's width: both are reduced modulo `2^width`
/// before they are compared, so a 32-bit key `-1` matches the 32-bit selector
/// `0xffff_ffff` whatever signedness the selector is read with. A selector that
/// matches no key takes the switch's default, which is not part of the table.
///
/// The cases are ordered by key and every key appears once; several keys may
/// share a target. The table is held in one canonical form, so two tables with
/// the same cases compare equal however they were built: consecutive keys are
/// held as a first key and a vector of targets, any other set as sorted pairs.
///
/// # Examples
///
/// ```rust
/// use analyssa::ir::ops::SwitchCases;
///
/// // A CIL `switch`: index 0 goes to block 4, index 1 to block 7.
/// let indexed = SwitchCases::dense(vec![4, 7]);
/// assert_eq!(indexed.select(1, 32), Some(7));
/// assert_eq!(indexed.select(2, 32), None);
///
/// // A sparse switch whose keys happen to be consecutive is the same table.
/// let keyed = SwitchCases::keyed(vec![(1, 7), (0, 4)]).expect("distinct keys");
/// assert_eq!(keyed, indexed);
///
/// // A negative key matches the selector's bits in its width.
/// let negative = SwitchCases::keyed(vec![(-1, 9), (100, 3)]).expect("distinct keys");
/// assert_eq!(negative.select(0xffff_ffff, 32), Some(9));
/// assert_eq!(negative.select(0xffff_ffff, 64), None);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(into = "Vec<(i64, usize)>", try_from = "Vec<(i64, usize)>")
)]
pub struct SwitchCases {
    /// The cases in canonical form.
    table: Table,
}

/// How a [`SwitchCases`] holds its cases.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Table {
    /// Consecutive keys `first`, `first + 1`, ... , one target each. Also the
    /// form of the empty table, with `first` zero.
    Dense {
        /// The key of `targets[0]`.
        first: i64,
        /// The target of each key, in key order.
        targets: Vec<usize>,
    },
    /// Keys that are not consecutive, in ascending order, each once.
    Keyed(Vec<(i64, usize)>),
}

/// The error of building a [`SwitchCases`] from pairs that name one key twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DuplicateSwitchKey {
    /// The key named more than once.
    pub key: i64,
}

impl fmt::Display for DuplicateSwitchKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "switch key {} has more than one case", self.key)
    }
}

impl Error for DuplicateSwitchKey {}

impl SwitchCases {
    /// Creates an index table: key `i` transfers to `targets[i]`.
    ///
    /// The shape of a CIL `switch` and of a native jump table indexed from
    /// zero.
    ///
    /// # Arguments
    ///
    /// * `targets` - The target of each index, from index zero.
    #[must_use]
    pub fn dense(targets: Vec<usize>) -> Self {
        Self::dense_from(0, targets)
    }

    /// Creates a table of consecutive keys from `first`: key `first + i`
    /// transfers to `targets[i]`.
    ///
    /// The shape of a Dalvik `packed-switch`, whose first key is any 32-bit
    /// value. Keys past `i64::MAX` cannot be named: `targets` is cut where the
    /// key would overflow.
    ///
    /// # Arguments
    ///
    /// * `first` - The key of `targets[0]`.
    /// * `targets` - The target of each key, in key order.
    #[must_use]
    pub fn dense_from(first: i64, mut targets: Vec<usize>) -> Self {
        let room = u64::try_from(i64::MAX.wrapping_sub(first))
            .ok()
            .and_then(|room| usize::try_from(room.saturating_add(1)).ok())
            .unwrap_or(usize::MAX);
        targets.truncate(room);
        let first = if targets.is_empty() { 0 } else { first };
        Self {
            table: Table::Dense { first, targets },
        }
    }

    /// Creates a table from `(key, target)` pairs in any order.
    ///
    /// The shape of a Dalvik `sparse-switch`. Pairs whose keys turn out to be
    /// consecutive are held as a dense table.
    ///
    /// # Arguments
    ///
    /// * `cases` - Each key and the block it transfers to.
    ///
    /// # Errors
    ///
    /// Returns [`DuplicateSwitchKey`] when one key is named twice: such a
    /// table states two meanings for one value, and which one a machine runs is
    /// for the producer to decide, not this type.
    pub fn keyed(
        cases: impl IntoIterator<Item = (i64, usize)>,
    ) -> Result<Self, DuplicateSwitchKey> {
        let mut cases: Vec<(i64, usize)> = cases.into_iter().collect();
        cases.sort_unstable_by_key(|(key, _)| *key);
        if let Some(&[(key, _), _]) = cases
            .windows(2)
            .find(|pair| matches!(pair, [(left, _), (right, _)] if left == right))
        {
            return Err(DuplicateSwitchKey { key });
        }
        Ok(Self::from_sorted(cases))
    }

    /// Builds the canonical form of sorted, distinct pairs.
    fn from_sorted(cases: Vec<(i64, usize)>) -> Self {
        let consecutive = cases.windows(2).all(
            |pair| matches!(pair, [(left, _), (right, _)] if left.checked_add(1) == Some(*right)),
        );
        match cases.first() {
            Some(&(first, _)) if consecutive => {
                Self::dense_from(first, cases.into_iter().map(|(_, target)| target).collect())
            }
            None => Self::dense(Vec::new()),
            Some(_) => Self {
                table: Table::Keyed(cases),
            },
        }
    }

    /// Returns the number of cases.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.table {
            Table::Dense { targets, .. } => targets.len(),
            Table::Keyed(cases) => cases.len(),
        }
    }

    /// Returns `true` if the table has no case, so every selector takes the
    /// default.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the first key and the targets when the keys are consecutive.
    ///
    /// A producer that emits an index table (a CIL `switch`) reads it here;
    /// `None` means the keys have gaps and need a comparison per key.
    #[must_use]
    pub fn as_dense(&self) -> Option<(i64, &[usize])> {
        match &self.table {
            Table::Dense { first, targets } => Some((*first, targets)),
            Table::Keyed(_) => None,
        }
    }

    /// Returns the targets of an index table: `Some` only when the keys are
    /// consecutive from zero.
    #[must_use]
    pub fn as_indexed(&self) -> Option<&[usize]> {
        self.as_dense()
            .filter(|(first, targets)| *first == 0 || targets.is_empty())
            .map(|(_, targets)| targets)
    }

    /// Iterates over the cases as `(key, target)`, in ascending key order.
    pub fn iter(&self) -> impl Iterator<Item = (i64, usize)> + '_ {
        let (dense, keyed) = match &self.table {
            Table::Dense { first, targets } => (Some((*first, targets)), None),
            Table::Keyed(cases) => (None, Some(cases)),
        };
        let dense = dense
            .into_iter()
            .flat_map(|(first, targets)| (first..).zip(targets.iter().copied()));
        dense.chain(keyed.into_iter().flatten().copied())
    }

    /// Iterates over the keys, in ascending order.
    pub fn keys(&self) -> impl Iterator<Item = i64> + '_ {
        self.iter().map(|(key, _)| key)
    }

    /// Iterates over the case targets in key order; a block several keys
    /// share appears once per key.
    pub fn targets(&self) -> impl Iterator<Item = usize> + '_ {
        self.iter().map(|(_, target)| target)
    }

    /// Iterates mutably over the case targets in key order, to redirect them.
    pub fn targets_mut(&mut self) -> impl Iterator<Item = &mut usize> + '_ {
        let (dense, keyed) = match &mut self.table {
            Table::Dense { targets, .. } => (Some(targets.iter_mut()), None),
            Table::Keyed(cases) => (None, Some(cases.iter_mut().map(|(_, target)| target))),
        };
        dense
            .into_iter()
            .flatten()
            .chain(keyed.into_iter().flatten())
    }

    /// Returns `true` if some case transfers to `block`.
    #[must_use]
    pub fn has_target(&self, block: usize) -> bool {
        match &self.table {
            Table::Dense { targets, .. } => targets.contains(&block),
            Table::Keyed(cases) => cases.iter().any(|(_, target)| *target == block),
        }
    }

    /// Iterates over the keys whose case transfers to `block`, ascending.
    pub fn keys_to(&self, block: usize) -> impl Iterator<Item = i64> + '_ {
        self.iter()
            .filter(move |(_, target)| *target == block)
            .map(|(key, _)| key)
    }

    /// Returns the target of the case whose key equals the selector, `None`
    /// when the selector takes the default.
    ///
    /// The selector is given as its bit pattern and width, as
    /// [`ConstValue::scalar_integer_pattern`](crate::ir::ConstValue::scalar_integer_pattern)
    /// reports it; bits above `width` are ignored, and each key is reduced to
    /// `width` bits before it is compared.
    ///
    /// # Arguments
    ///
    /// * `bits` - The selector's bit pattern.
    /// * `width` - The selector's width in bits, at most 128.
    #[must_use]
    pub fn select(&self, bits: u128, width: u32) -> Option<usize> {
        let mask = Self::mask(width);
        let selector = bits & mask;
        match &self.table {
            Table::Dense { first, targets } => {
                // The offset from the first key, modulo the width: the selector
                // matches key `first + offset` exactly when that offset is in
                // range, because no two keys of a table narrower than the
                // width's period reduce to one residue. A table at least as long
                // as the period names some residues twice; the lowest key wins,
                // as it would in a comparison chain in key order.
                let offset = selector.wrapping_sub(Self::reduce(*first, mask)) & mask;
                usize::try_from(offset)
                    .ok()
                    .and_then(|offset| targets.get(offset))
                    .copied()
            }
            Table::Keyed(cases) => cases
                .iter()
                .find(|(key, _)| Self::reduce(*key, mask) == selector)
                .map(|(_, target)| *target),
        }
    }

    /// Keeps only the cases `keep` accepts, in canonical form afterwards.
    ///
    /// A dropped case's selector takes the default from then on: a pass drops
    /// a case only once it has proven the selector never holds its key.
    ///
    /// # Arguments
    ///
    /// * `keep` - Decides each `(key, target)`.
    pub fn retain(&mut self, mut keep: impl FnMut(i64, usize) -> bool) {
        let kept: Vec<(i64, usize)> = self
            .iter()
            .filter(|(key, target)| keep(*key, *target))
            .collect();
        if kept.len() != self.len() {
            *self = Self::from_sorted(kept);
        }
    }

    /// The mask of the low `width` bits.
    fn mask(width: u32) -> u128 {
        if width >= 128 {
            u128::MAX
        } else {
            (1u128 << width).wrapping_sub(1)
        }
    }

    /// A key's two's-complement bits under `mask`.
    #[allow(clippy::cast_sign_loss)] // two's-complement reinterpretation is the point
    fn reduce(key: i64, mask: u128) -> u128 {
        (i128::from(key) as u128) & mask
    }
}

impl<T: Target> Emit<T> for SwitchCases {
    /// Emits the case count, then each `(key, target)` in key order: one
    /// encoding for both forms, as the canonical form is one table.
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        Emit::<T>::emit(&self.len(), writer)?;
        for case in self.iter() {
            Emit::<T>::emit(&case, writer)?;
        }
        Ok(())
    }
}

impl From<SwitchCases> for Vec<(i64, usize)> {
    fn from(cases: SwitchCases) -> Self {
        cases.iter().collect()
    }
}

impl TryFrom<Vec<(i64, usize)>> for SwitchCases {
    type Error = DuplicateSwitchKey;

    fn try_from(cases: Vec<(i64, usize)>) -> Result<Self, Self::Error> {
        Self::keyed(cases)
    }
}

impl fmt::Display for SwitchCases {
    /// Writes the cases as `[key: target, ...]`, or `[target, ...]` for an
    /// index table.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[")?;
        if let Some(targets) = self.as_indexed() {
            for (i, target) in targets.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{target}")?;
            }
        } else {
            for (i, (key, target)) in self.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{key}: {target}")?;
            }
        }
        f.write_str("]")
    }
}

#[cfg(test)]
mod tests {
    use super::{DuplicateSwitchKey, SwitchCases};

    /// Consecutive keys are held dense whichever constructor built them, so
    /// equal tables compare equal.
    #[test]
    fn consecutive_keys_are_one_canonical_table() {
        let dense = SwitchCases::dense_from(-2, vec![5, 6, 7]);
        let keyed = SwitchCases::keyed(vec![(0, 7), (-2, 5), (-1, 6)]).expect("distinct");
        assert_eq!(dense, keyed);
        assert_eq!(keyed.as_dense(), Some((-2, &[5, 6, 7][..])));
        assert_eq!(keyed.as_indexed(), None, "the keys start below zero");
        assert_eq!(
            SwitchCases::keyed(Vec::new()),
            Ok(SwitchCases::dense(Vec::new()))
        );
    }

    /// A key named twice is refused, not resolved.
    #[test]
    fn a_duplicate_key_is_refused() {
        assert_eq!(
            SwitchCases::keyed(vec![(3, 1), (9, 2), (3, 4)]),
            Err(DuplicateSwitchKey { key: 3 })
        );
    }

    /// Selection compares in the selector's width: a negative key matches its
    /// two's-complement bits, a selector past the table takes the default, and
    /// bits above the width are ignored.
    #[test]
    fn selection_reads_the_selector_in_its_width() {
        let packed = SwitchCases::dense_from(-1, vec![10, 11, 12]);
        assert_eq!(packed.select(0xffff_ffff, 32), Some(10));
        assert_eq!(packed.select(0, 32), Some(11));
        assert_eq!(packed.select(1, 32), Some(12));
        assert_eq!(packed.select(2, 32), None);
        assert_eq!(packed.select(0xffff_fffe, 32), None);
        assert_eq!(
            packed.select(0x1_0000_0000, 32),
            Some(11),
            "bits above the width"
        );
        assert_eq!(packed.select(u128::from(u64::MAX), 64), Some(10));

        let sparse = SwitchCases::keyed(vec![(-100, 1), (7, 2), (1 << 20, 3)]).expect("distinct");
        assert_eq!(sparse.select(0xffff_ff9c, 32), Some(1));
        assert_eq!(sparse.select(7, 8), Some(2));
        assert_eq!(sparse.select(1 << 20, 32), Some(3));
        assert_eq!(
            sparse.select(0, 16),
            Some(3),
            "the key reduces to 0 in 16 bits"
        );
        assert_eq!(sparse.select(1, 16), None);
        assert_eq!(sparse.select(8, 32), None);

        let index = SwitchCases::dense(vec![4, 5]);
        assert_eq!(
            index.select(0xffff_ffff, 32),
            None,
            "an index read unsigned"
        );
    }

    /// A table as long as the selector's period names each residue: the lowest
    /// key wins, as in a comparison chain in key order.
    #[test]
    fn a_table_longer_than_the_width_selects_the_lowest_key() {
        let wide = SwitchCases::dense((0..300).collect());
        assert_eq!(wide.select(5, 8), Some(5));
        assert_eq!(wide.select(255, 8), Some(255));
    }

    /// Retaining cases re-canonicalises: dropping the middle key of a dense
    /// run leaves a keyed table, dropping an end keeps it dense.
    #[test]
    fn retain_keeps_the_canonical_form() {
        let mut middle = SwitchCases::dense(vec![3, 4, 5]);
        middle.retain(|key, _| key != 1);
        assert_eq!(middle.as_dense(), None);
        assert_eq!(middle.iter().collect::<Vec<_>>(), vec![(0, 3), (2, 5)]);
        assert_eq!(middle.select(1, 32), None);

        let mut end = SwitchCases::dense(vec![3, 4, 5]);
        end.retain(|key, _| key < 2);
        assert_eq!(end, SwitchCases::dense(vec![3, 4]));
    }

    /// Redirecting targets keeps keys; the target queries follow.
    #[test]
    fn targets_redirect_in_place() {
        let mut cases = SwitchCases::keyed(vec![(1, 2), (5, 3), (9, 2)]).expect("distinct");
        for target in cases.targets_mut() {
            if *target == 2 {
                *target = 8;
            }
        }
        assert_eq!(cases.targets().collect::<Vec<_>>(), vec![8, 3, 8]);
        assert!(cases.has_target(8));
        assert!(!cases.has_target(2));
        assert_eq!(cases.keys_to(8).collect::<Vec<_>>(), vec![1, 9]);
    }

    /// The display names keys only where they are not indices.
    #[test]
    fn display_shows_keys_where_they_are_not_indices() {
        assert_eq!(SwitchCases::dense(vec![1, 2]).to_string(), "[1, 2]");
        assert_eq!(
            SwitchCases::dense_from(5, vec![1, 2]).to_string(),
            "[5: 1, 6: 2]"
        );
    }
}

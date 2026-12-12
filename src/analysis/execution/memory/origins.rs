//! Path-local validity of initial image bindings, independent of known payload bytes.

use std::ops::RangeInclusive;

use crate::{
    Runs,
    analysis::execution::{Address, Root},
};

/// Canonical image ranges touched by writes, or an unresolved image alias.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct ImageOrigins {
    /// The unsigned image coordinates written, as half-open runs: wide
    /// enough that a write reaching the top address has an end.
    changed: Runs<u128>,
    /// Whether a write may have affected any image cell.
    unknown: bool,
}

impl ImageOrigins {
    /// Records a complete write footprint without retaining events or payloads.
    pub fn write(&mut self, address: Address, len: usize) {
        if len == 0 || self.unknown {
            return;
        }
        match address.root() {
            Root::Symbol => {
                if address.covers_space(len) {
                    self.clobber();
                    return;
                }
                let Some(last) = address.offset_at(len.saturating_sub(1)) else {
                    self.clobber();
                    return;
                };
                let start = address.offset().cast_unsigned();
                let end = last.cast_unsigned();
                let past = |last: u64| u128::from(last).saturating_add(1);
                if start <= end {
                    self.changed.insert(u128::from(start)..past(end));
                } else {
                    let maximum = address.pointer_size().mask_unsigned(u64::MAX);
                    self.changed.insert(u128::from(start)..past(maximum));
                    self.changed.insert(0..past(end));
                }
            }
            Root::Number | Root::Opaque { .. } | Root::StackDerived { .. } => self.clobber(),
            Root::Stack | Root::StackFrame(_) | Root::StackAligned { .. } | Root::Heap(_) => {}
        }
    }

    /// Binds the `len` image bytes at `address` afresh, as a mapping placed
    /// over them does: no write reached them since. A span no image address
    /// holds, or one that wraps, binds nothing.
    pub fn rebind(&mut self, address: Address, len: usize) {
        if len == 0 || address.root() != Root::Symbol || address.linear_prefix_len(len) != len {
            return;
        }
        let Some(last) = address.offset_at(len.saturating_sub(1)) else {
            return;
        };
        if self.unknown {
            // A write nothing placed may have reached any other byte.
            self.unknown = false;
            self.changed
                .insert(0..u128::from(u64::MAX).saturating_add(1));
        }
        self.changed.remove(
            u128::from(address.offset().cast_unsigned())
                ..u128::from(last.cast_unsigned()).saturating_add(1),
        );
    }

    /// Invalidates every initial binding after a possible unplaced image write.
    pub fn clobber(&mut self) {
        self.unknown = true;
        self.changed.clear();
    }

    /// Returns whether the entire linear image cell retains its initial binding.
    pub fn unchanged(&self, address: Address, len: usize) -> bool {
        if self.unknown
            || address.root() != Root::Symbol
            || len == 0
            || address.linear_prefix_len(len) != len
        {
            return false;
        }
        let Some(last) = address.offset_at(len.saturating_sub(1)) else {
            return false;
        };
        let start = u128::from(address.offset().cast_unsigned());
        !self
            .changed
            .overlaps(start..u128::from(last.cast_unsigned()).saturating_add(1))
    }

    /// The unsigned image offsets a write reached, as inclusive stretches in
    /// order, from the one reaching `from` on; `None` where an unplaced write
    /// may have reached any.
    pub fn written(&self, from: u64) -> Option<impl Iterator<Item = RangeInclusive<u64>> + '_> {
        // Every run holds offsets of the image, so each end fits.
        let offset = |coordinate: u128| u64::try_from(coordinate).unwrap_or(u64::MAX);
        (!self.unknown).then(|| {
            self.changed
                .onward(u128::from(from))
                .map(move |run| offset(run.start)..=offset(run.end.saturating_sub(1)))
        })
    }

    /// Combines possibly changed cells from both predecessor paths.
    pub fn union(&self, other: &Self) -> Self {
        let mut joined = self.clone();
        if other.unknown {
            joined.clobber();
        } else if !joined.unknown {
            joined.changed.extend(other.changed.iter());
        }
        joined
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PointerSize;

    fn at(offset: u64) -> Address {
        Address::new(Root::Symbol, offset.cast_signed(), PointerSize::Bit64)
    }

    #[test]
    fn adjacent_ranges_canonicalize_independently_of_order() {
        let mut first = ImageOrigins::default();
        first.write(at(100), 4);
        first.write(at(108), 4);
        first.write(at(104), 4);
        let mut second = ImageOrigins::default();
        second.write(at(100), 12);
        assert_eq!(first, second);
        assert!(first.unchanged(at(92), 8));
        assert!(first.unchanged(at(112), 8));
        assert!(!first.unchanged(at(99), 2));
        assert!(!first.unchanged(at(111), 2));
    }

    #[test]
    fn wrapped_and_high_bit_coordinates_do_not_hide_writes() {
        let mut origins = ImageOrigins::default();
        origins.write(Address::new(Root::Symbol, 252, PointerSize::Bit8), 8);
        assert!(!origins.unchanged(at(0), 4));
        assert!(origins.unchanged(at(4), 248));
        assert!(!origins.unchanged(at(252), 4));
        origins.write(at(i64::MAX as u64), 2);
        assert!(!origins.unchanged(at(1u64 << 63), 1));
        origins.write(at(u64::MAX), 2);
        assert!(!origins.unchanged(at(u64::MAX), 1));
        assert!(!origins.unchanged(at(0), 1));
    }

    #[test]
    fn joins_and_unknown_aliases_retain_invalidations() {
        let mut left = ImageOrigins::default();
        let mut right = ImageOrigins::default();
        left.write(at(100), 8);
        right.write(at(200), 8);
        assert_eq!(left.union(&right), right.union(&left));
        let merged = left.union(&right);
        assert!(!merged.unchanged(at(100), 8));
        assert!(!merged.unchanged(at(200), 8));
        assert!(merged.unchanged(at(300), 8));
        left.write(Address::of_root(Root::Number), 0);
        assert!(left.unchanged(at(300), 8));
        left.write(Address::of_root(Root::Number), 1);
        assert!(!left.union(&right).unchanged(at(300), 8));
    }
}

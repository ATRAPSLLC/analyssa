//! The program's own addresses a mapping replaced: fresh pages over the
//! image, whose bytes no longer read as the image binds them.

use crate::Runs;

/// The ranges of the image's coordinates a mapping replaced with fresh
/// pages, and the part of them that reads zero.
///
/// A fixed mapping (`mmap` with `MAP_FIXED`) zeroes its range; an unmapping
/// leaves its range holding nothing a read may take; two paths that disagree
/// on a byte leave it unknown. A byte a replaced range covers is never read
/// from the image: with no cell, it reads zero where the zeroed part covers
/// it and nothing was written there since, and nothing otherwise.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Remapped {
    /// Every replaced offset, as half-open runs.
    replaced: Runs<i64>,
    /// The replaced offsets that read zero.
    zeroed: Runs<i64>,
}

impl Remapped {
    /// Replaces `start..end`: with zeros where `zeroed`, with nothing a read
    /// takes otherwise.
    pub fn replace(&mut self, start: i64, end: i64, zeroed: bool) {
        self.replaced.insert(start..end);
        if zeroed {
            self.zeroed.insert(start..end);
        } else {
            self.zeroed.remove(start..end);
        }
    }

    /// What the byte at `at` holds where no cell does: `None` where no
    /// mapping replaced it, so the image says; `Some(None)` where one
    /// replaced it with nothing a read takes; `Some(Some(0))` where one
    /// zeroed it.
    #[must_use]
    pub fn fill(&self, at: i64) -> Option<Option<u8>> {
        if self.zeroed.contains(at) {
            Some(Some(0))
        } else if self.replaced.contains(at) {
            Some(None)
        } else {
            None
        }
    }

    /// The first offset at or past `at` a mapping replaced, if any.
    #[must_use]
    pub fn replaced_from(&self, at: i64) -> Option<i64> {
        self.replaced.onward(at).next().map(|run| run.start.max(at))
    }

    /// Whether a mapping replaced any offset of `start..end`.
    #[must_use]
    pub fn overlaps(&self, start: i64, end: i64) -> bool {
        self.replaced.overlaps(start..end)
    }

    /// Forgets which replaced bytes read zero: a write nothing places may
    /// have reached any of them.
    pub fn forget(&mut self) {
        self.zeroed.clear();
    }

    /// What both of two paths hold: every range either replaced, reading
    /// zero only where both say so.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        let mut replaced = self.replaced.clone();
        for run in other.replaced.iter() {
            replaced.insert(run);
        }
        Self {
            replaced,
            zeroed: self.zeroed.intersection(&other.zeroed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Remapped;

    /// **A replaced range reads zero where a mapping zeroed it, nothing
    /// where an unmapping left it, and the image elsewhere.** Joined with a
    /// path that replaced nothing, the range is still no image, but no
    /// longer known to be zero; forgotten, it is no longer zero either.
    #[test]
    fn a_replaced_range_reads_its_fill_and_never_the_image() {
        let mut mapped = Remapped::default();
        mapped.replace(0x1000, 0x3000, true);
        mapped.replace(0x2000, 0x2800, false);
        assert_eq!(mapped.fill(0x0fff), None, "the image says");
        assert_eq!(mapped.fill(0x1000), Some(Some(0)));
        assert_eq!(mapped.fill(0x2400), Some(None), "unmapped");
        assert_eq!(mapped.fill(0x2800), Some(Some(0)));
        assert_eq!(mapped.fill(0x3000), None);
        assert!(mapped.overlaps(0x2fff, 0x4000));
        assert!(!mapped.overlaps(0x3000, 0x4000));

        let joined = mapped.join(&Remapped::default());
        assert_eq!(joined.fill(0x1000), Some(None), "one path read the image");
        assert_eq!(joined, Remapped::default().join(&mapped));
        assert_eq!(mapped.join(&mapped), mapped);

        let mut forgotten = mapped.clone();
        forgotten.forget();
        assert_eq!(forgotten.fill(0x1000), Some(None));
        assert_eq!(forgotten.fill(0x0fff), None);
    }
}

//! A byte image for tests: spans of bytes at addresses, each with a
//! mutability, read as a host's image is read.

use std::borrow::Cow;

use crate::{
    analysis::image::{ImageData, ImageRegion, ImageSnapshotId, Mutability},
    target::Endianness,
};

/// One span of the image: where it starts, what it holds and whether it may
/// be written.
#[derive(Debug, Clone)]
struct Span {
    /// Its first address.
    start: u64,
    /// One past its last address.
    end: u64,
    /// Its bytes, or `None` for a span that is mapped but whose contents the
    /// image does not hold.
    bytes: Option<Vec<u8>>,
    /// Whether the program may write it.
    mutability: Mutability,
}

/// An image made of spans of bytes, for tests that read one.
///
/// Built by adding spans ([`Self::with_span`], [`Self::with_unread_span`]);
/// a read inside one span is served from it, and a read across two or
/// outside every span is unmapped, as a host's image answers. The image is
/// little-endian unless [`Self::big_endian`] says otherwise, has no number
/// offset, snapshot identity or proven addresses unless given them, and
/// serves instruction bytes only from the spans
/// [`Self::with_instruction_bytes`] adds.
///
/// # Examples
///
/// ```
/// use analyssa::{
///     analysis::image::{ImageData, Mutability},
///     testing::BytesImage,
/// };
///
/// let image = BytesImage::new().with_span(0x1000, [1, 2, 3, 4], Mutability::ReadOnly);
/// assert_eq!(image.bytes(0x1001, 2).as_deref(), Some(&[2, 3][..]));
/// assert_eq!(image.bytes(0x1003, 2), None);
/// ```
#[derive(Debug, Clone)]
pub struct BytesImage {
    /// The data spans, ordered by start.
    spans: Vec<Span>,
    /// The spans instruction bytes are read from, ordered by start.
    code: Vec<Span>,
    /// The byte order numbers are read in.
    endianness: Endianness,
    /// The offset the host adds to a number to find the address it names.
    number_offset: Option<i64>,
    /// The identity of the image's contents, when it has one.
    snapshot: Option<ImageSnapshotId>,
    /// The cells the host proves hold an address, as `(cell, width,
    /// address)`.
    addresses: Vec<(u64, u64, u64)>,
}

impl Default for BytesImage {
    fn default() -> Self {
        Self::new()
    }
}

impl BytesImage {
    /// Creates an empty little-endian image: nothing is mapped.
    #[must_use]
    pub fn new() -> Self {
        Self {
            spans: Vec::new(),
            code: Vec::new(),
            endianness: Endianness::Little,
            number_offset: None,
            snapshot: None,
            addresses: Vec::new(),
        }
    }

    /// Adds a span holding `bytes` from `start`, with `mutability`.
    ///
    /// Spans are not to overlap: a read is served from the first span that
    /// holds its address.
    #[must_use]
    pub fn with_span(
        mut self,
        start: u64,
        bytes: impl Into<Vec<u8>>,
        mutability: Mutability,
    ) -> Self {
        let bytes = bytes.into();
        let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        Self::place(
            &mut self.spans,
            Span {
                start,
                end: start.saturating_add(len),
                bytes: Some(bytes),
                mutability,
            },
        );
        self
    }

    /// Adds a span of `len` addresses from `start` that is mapped, with
    /// `mutability`, but whose bytes the image does not hold: a region is
    /// found there, and a read of its bytes finds none.
    #[must_use]
    pub fn with_unread_span(mut self, start: u64, len: u64, mutability: Mutability) -> Self {
        Self::place(
            &mut self.spans,
            Span {
                start,
                end: start.saturating_add(len),
                bytes: None,
                mutability,
            },
        );
        self
    }

    /// Adds `bytes` from `start` as instruction bytes, read by
    /// [`ImageData::instruction_bytes`] and not by [`ImageData::bytes`].
    #[must_use]
    pub fn with_instruction_bytes(mut self, start: u64, bytes: impl Into<Vec<u8>>) -> Self {
        let bytes = bytes.into();
        let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        Self::place(
            &mut self.code,
            Span {
                start,
                end: start.saturating_add(len),
                bytes: Some(bytes),
                mutability: Mutability::ReadOnly,
            },
        );
        self
    }

    /// Reads numbers most significant byte first.
    #[must_use]
    pub const fn big_endian(mut self) -> Self {
        self.endianness = Endianness::Big;
        self
    }

    /// Gives the image the offset the host adds to a number to find the
    /// address it names.
    #[must_use]
    pub const fn with_number_offset(mut self, offset: i64) -> Self {
        self.number_offset = Some(offset);
        self
    }

    /// Gives the image an identity of its contents.
    #[must_use]
    pub const fn with_snapshot(mut self, snapshot: ImageSnapshotId) -> Self {
        self.snapshot = Some(snapshot);
        self
    }

    /// Proves that the `width`-byte cell at `cell` holds `address`, which
    /// [`ImageData::address_at`] then answers.
    #[must_use]
    pub fn with_address(mut self, cell: u64, width: u64, address: u64) -> Self {
        self.addresses.push((cell, width, address));
        self
    }

    /// Inserts `span` among `spans`, keeping them ordered by start.
    fn place(spans: &mut Vec<Span>, span: Span) {
        let at = spans.partition_point(|held| held.start <= span.start);
        spans.insert(at, span);
    }

    /// The span among `spans` holding `address`, if one does.
    fn holding(spans: &[Span], address: u64) -> Option<&Span> {
        let after = spans.partition_point(|span| span.start <= address);
        spans
            .get(..after)?
            .iter()
            .rev()
            .find(|span| address < span.end)
    }

    /// `len` bytes from `address` within one span of `spans`.
    fn read(spans: &[Span], address: u64, len: usize) -> Option<&[u8]> {
        let span = Self::holding(spans, address)?;
        let from = usize::try_from(address.checked_sub(span.start)?).ok()?;
        span.bytes.as_deref()?.get(from..from.checked_add(len)?)
    }
}

impl ImageData for BytesImage {
    fn snapshot_identity(&self) -> Option<ImageSnapshotId> {
        self.snapshot
    }

    fn endianness(&self) -> Endianness {
        self.endianness
    }

    fn region(&self, address: u64) -> Option<ImageRegion> {
        Self::holding(&self.spans, address).map(|span| ImageRegion {
            start: span.start,
            end: span.end,
            mutability: span.mutability,
        })
    }

    /// Mapped where a data span covers the bytes, or the code the loader
    /// maps for execution does, as a module's image maps its code without
    /// serving it as data.
    fn mapped(&self, address: u64, len: u64) -> bool {
        [&self.spans, &self.code].into_iter().any(|spans| {
            Self::holding(spans, address)
                .is_some_and(|span| address.checked_add(len).is_some_and(|end| end <= span.end))
        })
    }

    fn bytes(&self, address: u64, len: usize) -> Option<Cow<'_, [u8]>> {
        Self::read(&self.spans, address, len).map(Cow::Borrowed)
    }

    /// Answered from the spans, as an indexed host answers it: a write that
    /// forgets the whole address space asks once, not once per byte.
    fn read_only_overlap(&self, address: u64, len: u64) -> bool {
        let end = u128::from(address).saturating_add(u128::from(len));
        len != 0
            && self.spans.iter().any(|span| {
                span.mutability == Mutability::ReadOnly
                    && u128::from(span.start) < end
                    && address < span.end
            })
    }

    fn instruction_bytes(&self, address: u64, len: usize) -> Option<&[u8]> {
        Self::read(&self.code, address, len)
    }

    fn number_offset(&self) -> Option<i64> {
        self.number_offset
    }

    fn address_at(&self, address: u64, len: u64) -> Option<u64> {
        self.addresses
            .iter()
            .find(|&&(cell, width, _)| (cell, width) == (address, len))
            .map(|&(_, _, named)| named)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A read is served from the one span that holds it.** Two spans, one
    /// read-only and one writable, and an unread span: each region is found
    /// with its mutability, reads inside a span return its bytes, and a read
    /// across a span's end, outside every span or inside the unread span
    /// returns none; instruction bytes are their own.
    #[test]
    fn a_read_is_served_from_the_span_that_holds_it() {
        let image = BytesImage::new()
            .with_span(0x2000, [5, 6], Mutability::Writable)
            .with_span(0x1000, [1, 2, 3, 4], Mutability::ReadOnly)
            .with_unread_span(0x3000, 8, Mutability::Writable)
            .with_instruction_bytes(0x1000, [0x90]);
        assert_eq!(
            image.region(0x1003),
            Some(ImageRegion {
                start: 0x1000,
                end: 0x1004,
                mutability: Mutability::ReadOnly,
            })
        );
        assert_eq!(image.region(0x1004), None);
        assert_eq!(
            image.region(0x3007).map(|region| region.mutability),
            Some(Mutability::Writable)
        );
        assert_eq!(image.bytes(0x1001, 3).as_deref(), Some(&[2, 3, 4][..]));
        assert_eq!(image.bytes(0x2000, 2).as_deref(), Some(&[5, 6][..]));
        assert_eq!(image.bytes(0x1003, 2), None, "across the span's end");
        assert_eq!(image.bytes(0x0fff, 1), None, "before every span");
        assert_eq!(image.bytes(0x3000, 1), None, "mapped, never read");
        assert!(image.mapped(0x3000, 8));
        assert!(image.read_only_overlap(0x0fff, 2));
        assert!(
            !image.read_only_overlap(0x2000, 0x1000),
            "writable spans only"
        );
        assert!(
            image.read_only_overlap(0, u64::MAX),
            "the whole space, asked once"
        );
        assert!(!image.read_only_overlap(0x1000, 0));
        assert_eq!(image.instruction_bytes(0x1000, 1), Some(&[0x90][..]));
        assert_eq!(image.instruction_bytes(0x1001, 1), None);
        assert_eq!(image.endianness(), Endianness::Little);
        assert_eq!(image.number_offset(), None);
        let proven = BytesImage::new().with_address(0x1000, 8, 0x4000);
        assert_eq!(proven.address_at(0x1000, 8), Some(0x4000));
        assert_eq!(proven.address_at(0x1000, 4), None, "another width");
        let big = BytesImage::new().big_endian().with_number_offset(-4);
        assert_eq!(big.endianness(), Endianness::Big);
        assert_eq!(big.number_offset(), Some(-4));
    }
}

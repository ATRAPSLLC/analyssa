//! What a host knows about the image a program was loaded from: where its
//! regions are, whether each may be written, and the bytes they start with.
//!
//! [`TargetSymbols::symbol_address`](crate::target::TargetSymbols::symbol_address) answers
//! *where* a symbol is; [`ImageData`] answers *what is there*. Both are host
//! knowledge an analysis cannot derive, and a host with nothing to say
//! supplies no image at all, in which case every analysis that could read one
//! behaves as though the program's memory were unknown - which it is.
//!
//! The concept is not native-specific. A static readonly array initialised from
//! a field RVA in a CIL module is initialised data at a stable address, and it
//! is exactly where an obfuscator keeps an encrypted string table.
//!
//! # What an answer promises
//!
//! A region the oracle reports [`Mutability::ReadOnly`] holds its bytes for the
//! whole run: a write to it faults, so no execution continues past one. That is
//! what lets an analysis read those bytes at any point of any function without
//! asking what ran before it. A host must therefore not report a region
//! read-only when the program can change it - data the loader relocates, an
//! import table the loader binds, anything the program remaps writable - and a
//! region whose initial contents are not the file's bytes (zero-initialised
//! storage, say) must not be served at all.

use std::{
    borrow::Cow,
    fmt,
    ops::{Deref, Range},
};

use crate::{
    ir::{instruction::InstrId, value::ConstValue},
    target::{Endianness, Target},
};

/// Whether the program may write a region of the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mutability {
    /// Never written: the bytes the image holds are the bytes every read sees.
    ReadOnly,
    /// May be written, so its bytes are only its contents before any write.
    Writable,
}

/// One region of the image: a half-open extent and whether it may be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageRegion {
    /// First address of the region, in the host's symbol space.
    pub start: u64,
    /// One past its last address.
    pub end: u64,
    /// Whether the program may write it.
    pub mutability: Mutability,
}

impl ImageRegion {
    /// Returns `true` when `[address, address + len)` lies wholly inside.
    #[must_use]
    pub fn covers(&self, address: u64, len: u64) -> bool {
        address >= self.start && address.checked_add(len).is_some_and(|end| end <= self.end)
    }
}

/// An opaque identity of an immutable image provider's complete query universe.
///
/// The provider derives this identity from domain-separated canonical contents,
/// mapping and semantic revisions. Equal identities attest equal positive and
/// negative answers and the same lifetime promises for every [`ImageData`] query.
/// An identity certifies the provider's contract, not the physical running target,
/// unconditional execution truth, or permission to reuse an analysis result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageSnapshotId([u8; 32]);

impl ImageSnapshotId {
    /// Creates an identity from a provider's domain-separated canonical digest.
    ///
    /// Constructing this value does not independently validate the provider's
    /// immutability or completeness contract.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns the opaque identity bytes without interpreting their provider domain.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// An image access an analysis replaces or removes.
///
/// Once a load folds, the load is gone, and with it the only statement that
/// the function read the location: a global whose one access was that load is
/// no longer an object anything accesses. The fold therefore hands the host
/// this record ([`Target::record_image_read`]), which keeps it with the
/// function it describes.
///
/// The instruction is named by identity rather than by the value it defines:
/// its position and its destination's id both move as passes edit and compact
/// the function, and an identity is never reissued.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageRead<T: Target> {
    /// The address read, in the host's symbol space.
    pub address: u64,
    /// How many bytes were read.
    pub len: u64,
    /// The source instruction that read them; `None` for an instruction without an identity.
    /// It may define a constant after folding or be bypassed by a loop residual.
    pub instruction: Option<InstrId>,
    /// The host's record of that instruction as it was lifted.
    ///
    /// The identity names the instruction while it lives; the constant it now
    /// defines is propagated into its users and removed, and with it the only
    /// place the host could still read where in the program the load was. A
    /// cross-reference from the reading instruction to the bytes it read
    /// needs that address after the fold.
    pub original: Option<T::OriginalInstruction>,
    /// The scalar load type, repeated-element type or byte type of a block transfer.
    pub value_type: T::Type,
    /// The constant supplied by this exact read on every visit, when one is known.
    /// Ranged block accesses and discarded reads need not produce one constant.
    ///
    /// Kept because the constant's definition need not outlive the read: a
    /// conversion of it folds into a constant of its own, and the first one,
    /// read by nothing, is removed. The value is still what the cell held,
    /// and any constant equal to it in the function is that value.
    pub value: Option<ConstValue<T>>,
    /// Whether control transfers to the value read
    /// ([`SsaFunction::entered_values`](crate::ir::SsaFunction::entered_values)):
    /// the cell a call or branch goes through, which the read folds into the
    /// transfer's target.
    pub entered: bool,
}

/// A host's view of the image a program was loaded from.
///
/// Addressed in the host's **symbol** space - the one
/// [`TargetSymbols::symbol_address`](crate::target::TargetSymbols::symbol_address) answers
/// in - so an address stated as a symbol reads here directly. An address the
/// program states as a bare integer is in the program's own space, which the
/// host relates to its symbol space through [`Self::number_offset`], or does
/// not.
pub trait ImageData: Send + Sync {
    /// Returns a certificate for this provider's complete immutable answer universe.
    ///
    /// A returned identity covers every positive and negative answer from
    /// [`Self::endianness`], [`Self::region`], [`Self::read_only_overlap`],
    /// [`Self::bytes`], [`Self::instruction_bytes`], [`Self::number_offset`] and
    /// [`Self::address_at`], including
    /// the meaning and lifetime of its mutability promises. Those answers must stay
    /// unchanged for this provider's lifetime. The identity must bind its canonical
    /// data and query semantics; changing either requires a different identity.
    ///
    /// The default is uncertified. Owning a provider through an `Arc`, observing
    /// equal digests before and after execution, or attaching an external label
    /// does not establish this contract. Wrappers that add answers need their own
    /// whole-universe certificate; forwarding only a base identity is insufficient.
    /// Runtime writes still belong to execution state. This certificate alone
    /// neither establishes physical target truth nor authorizes unconditional reuse.
    #[must_use]
    fn snapshot_identity(&self) -> Option<ImageSnapshotId> {
        None
    }

    /// The byte order the image's multi-byte values are stored in.
    fn endianness(&self) -> Endianness;

    /// The region `address` lies in, or `None` when it lies in no region the
    /// host will serve.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    fn region(&self, address: u64) -> Option<ImageRegion>;

    /// Whether the loader maps all `len` bytes at `address` before the
    /// program runs, so no read of them faults - whether or not the host
    /// serves their bytes. A host maps more than it serves: code, whose bytes
    /// a program may rewrite, and zero-filled storage are mapped and never
    /// served. The default is the served regions ([`Self::region`]).
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    /// * `len` - How many bytes.
    #[must_use]
    fn mapped(&self, address: u64, len: u64) -> bool {
        self.region(address)
            .is_some_and(|region| region.covers(address, len))
    }

    /// Returns whether the linear span intersects storage promised immutable for the whole run.
    ///
    /// The span ends at the last representable address rather than wrapping.
    /// Empty spans touch no storage. The default queries each address because
    /// an oracle may refine a writable region with smaller immutable extents;
    /// hosts with an ordered region index can answer without a byte walk.
    #[must_use]
    fn read_only_overlap(&self, address: u64, len: u64) -> bool {
        for offset in 0..len {
            let Some(at) = address.checked_add(offset) else {
                break;
            };
            if self
                .region(at)
                .is_some_and(|region| region.mutability == Mutability::ReadOnly)
            {
                return true;
            }
        }
        false
    }

    /// The `len` bytes starting at `address`, or `None` when the host cannot
    /// serve all of them.
    ///
    /// Borrowed where the host holds the bytes as they are read: a file's,
    /// a loaded copy's. Owned where it puts them together for this read:
    /// storage the loader fills with zeros, which a host need not hold at
    /// its mapped size, and a read across a cell the loader writes. An owned
    /// read costs `len` bytes, so a caller asks for what it reads - an
    /// access's width, a string's next bytes - and one reading a run of
    /// bytes in pieces holds the answer rather than asking again.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    /// * `len` - How many bytes.
    fn bytes(&self, address: u64, len: usize) -> Option<Cow<'_, [u8]>>;

    /// Whether the host serves all `len` bytes at `address`, which
    /// [`Self::bytes`] would answer, asked without reading them: a host that
    /// puts a read together answers from where its bytes lie. The default
    /// reads them.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    /// * `len` - How many bytes.
    #[must_use]
    fn serves(&self, address: u64, len: usize) -> bool {
        self.bytes(address, len)
            .is_some_and(|bytes| bytes.len() == len)
    }

    /// The `len` bytes starting at `address` the loader maps for execution,
    /// as the module holds them before a run writes any: the code a run
    /// fetches where no lifted body holds it (a computed transfer into code
    /// no function starts at). `None` where the host maps no such code
    /// there, the default.
    ///
    /// Apart from [`Self::bytes`], which serves only what a fold may rest
    /// on: code is data a packer or a self-modifying routine rewrites, so it
    /// is no constant of the program, and a run reads what its own writes
    /// left there before these.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    /// * `len` - How many bytes.
    fn instruction_bytes(&self, address: u64, len: usize) -> Option<&[u8]> {
        let _ = (address, len);
        None
    }

    /// The code from `address` on, up to `len` bytes of it, that lies in no
    /// region ([`Self::region`]) and that [`Self::instruction_bytes`] serves
    /// each byte of alone: it stops before the first byte that lies in a
    /// region, and states that region, or that is not served. What a reader
    /// fetching code a byte at a time reads, and asks about: those bytes,
    /// and the one it stops at within `len`. The default asks so, a byte at
    /// a time.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    /// * `len` - How many bytes at most.
    fn instruction_run(&self, address: u64, len: usize) -> InstructionRun<'_> {
        let mut bytes = Vec::new();
        for index in 0..len {
            let Some(at) = u64::try_from(index)
                .ok()
                .and_then(|index| address.checked_add(index))
            else {
                break;
            };
            if let Some(region) = self.region(at) {
                return InstructionRun {
                    bytes: Cow::Owned(bytes),
                    region: Some(region),
                };
            }
            let Some(byte) = self
                .instruction_bytes(at, 1)
                .and_then(|bytes| bytes.first().copied())
            else {
                break;
            };
            bytes.push(byte);
        }
        InstructionRun {
            bytes: Cow::Owned(bytes),
            region: None,
        }
    }

    /// The read-only data from `address` on, up to `len` bytes of it, that lies
    /// in read-only regions ([`Self::region`] with [`Mutability::ReadOnly`])
    /// and that [`Self::bytes`] serves each byte of alone: it stops before the
    /// first byte outside a read-only region or not served. What a reader
    /// fetching read-only data a byte at a time reads, and asks about: those
    /// bytes, and the one it stops at within `len`. The default asks so, a byte
    /// at a time.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    /// * `len` - How many bytes at most.
    fn read_only_run(&self, address: u64, len: usize) -> Cow<'_, [u8]> {
        let mut bytes = Vec::new();
        for index in 0..len {
            let Some(at) = u64::try_from(index)
                .ok()
                .and_then(|index| address.checked_add(index))
            else {
                break;
            };
            let Some(region) = self.region(at) else {
                break;
            };
            if region.mutability != Mutability::ReadOnly {
                break;
            }
            let Some(byte) = self.bytes(at, 1).and_then(|bytes| bytes.first().copied()) else {
                break;
            };
            bytes.push(byte);
        }
        Cow::Owned(bytes)
    }

    /// What to add to an address the program states as a bare integer to reach
    /// the host's symbol space, or `None` when the host does not know.
    ///
    /// `Some(0)` when the two coincide. A host whose symbols are measured from
    /// the module base while the program computes with loaded addresses
    /// answers the negated base. The default is `None`: an integer address then
    /// reads nothing, which costs precision and never a wrong answer.
    fn number_offset(&self) -> Option<i64> {
        None
    }

    /// The address the `len`-byte cell at `address` holds, in the host's
    /// symbol space, when the host proves the cell holds one.
    ///
    /// Bytes say what a cell holds, not what it *is*: `0x00400000` in a global
    /// offset table entry and `0x00400000` in a counter read the same. A host
    /// that knows better - the loader relocates the cell, or the ABI defines
    /// the table it sits in as a table of addresses - says so here, and a load
    /// of it folds to the location it names rather than to a number. `None` by
    /// default, and a cell then folds to its bytes' value.
    ///
    /// # Arguments
    ///
    /// * `address` - The cell's first address, in the host's symbol space.
    /// * `len` - Its width in bytes.
    fn address_at(&self, address: u64, len: u64) -> Option<u64> {
        let _ = (address, len);
        None
    }
}

/// What a host has proven about memory beyond what its image says: writable
/// extents nothing writes, and words outside the image it can serve.
///
/// The facts behind a [`ReadOnlyOverlay`].
pub trait ReadOnlyExtents: Send + Sync {
    /// The extent holding `address` that the host proved nothing writes, if
    /// any.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    fn sealed_extent(&self, address: u64) -> Option<Range<u64>>;

    /// A word outside every region of the image that the host serves anyway,
    /// read-only, with its bytes: a literal the loader leaves in place.
    ///
    /// # Arguments
    ///
    /// * `address` - An address in the host's symbol space.
    fn served_word(&self, address: u64) -> Option<(Range<u64>, &[u8])>;

    /// Whether any extent these facts serve read-only, a sealed extent or a
    /// served word, intersects the `len` bytes at `address`; the span ends at
    /// the last representable address rather than wrapping, and an empty one
    /// touches nothing. A run asks it of whole spans a write forgets, so it
    /// answers from the extents' order, not byte by byte.
    ///
    /// # Arguments
    ///
    /// * `address` - The span's first address.
    /// * `len` - Its length in bytes.
    fn read_only_overlap(&self, address: u64, len: u64) -> bool;

    /// The address the `len`-byte cell at `address` holds, for a served word
    /// that holds one; see [`ImageData::address_at`].
    ///
    /// # Arguments
    ///
    /// * `address` - The cell's first address.
    /// * `len` - Its width in bytes.
    fn served_address(&self, address: u64, len: u64) -> Option<u64>;

    /// The identity of an image whose identity is `base` with these extents
    /// served over it: a certificate, per [`ImageData::snapshot_identity`],
    /// covering every answer the base gives and every answer these extents
    /// add. `None`, the default, leaves the overlay uncertified.
    ///
    /// # Arguments
    ///
    /// * `base` - The certified identity of the image beneath.
    fn overlay_identity(&self, base: ImageSnapshotId) -> Option<ImageSnapshotId> {
        let _ = base;
        None
    }
}

/// Code an image serves from one address on ([`ImageData::instruction_run`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstructionRun<'a> {
    /// The code, a byte for each address from the first.
    pub bytes: Cow<'a, [u8]>,
    /// The region holding the byte the run stops before, where it stops at
    /// one.
    pub region: Option<ImageRegion>,
}

/// An image with a host's proven extents served read-only.
///
/// A load from writable memory folds only to the bytes the memory held before
/// any write, so it does not fold at all; once the host has proven an extent
/// unwritten, its bytes are what every read sees, and the overlay serves it as
/// read-only. Words the host serves outside the image are added the same way.
///
/// It holds both as handles: borrowed (`&dyn ImageData`, `&E`) over a lift
/// that runs while the host's image does, shared (`Arc`) to go on with the
/// functions normalized in it once the host's image is gone.
pub struct ReadOnlyOverlay<I, E> {
    /// The image as the host serves it.
    image: I,
    /// The proven extents.
    extents: E,
}

impl<I, E> ReadOnlyOverlay<I, E>
where
    I: Deref,
    I::Target: ImageData,
    E: Deref,
    E::Target: ReadOnlyExtents,
{
    /// `image`, with `extents` read-only.
    #[must_use]
    pub const fn new(image: I, extents: E) -> Self {
        Self { image, extents }
    }
}

impl<I, E> fmt::Debug for ReadOnlyOverlay<I, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadOnlyOverlay").finish_non_exhaustive()
    }
}

/// Every method is answered here, the defaulted ones included, so that none
/// answers a default in place of the image's override.
#[deny(clippy::missing_trait_methods)]
impl<I, E> ImageData for ReadOnlyOverlay<I, E>
where
    I: Deref + Send + Sync,
    I::Target: ImageData,
    E: Deref + Send + Sync,
    E::Target: ReadOnlyExtents,
{
    /// Certified only when the image beneath is and the extents certify what
    /// they add over it ([`ReadOnlyExtents::overlay_identity`]).
    fn snapshot_identity(&self) -> Option<ImageSnapshotId> {
        self.extents
            .overlay_identity(self.image.snapshot_identity()?)
    }

    fn endianness(&self) -> Endianness {
        self.image.endianness()
    }

    fn region(&self, address: u64) -> Option<ImageRegion> {
        let Some(region) = self.image.region(address) else {
            return self
                .extents
                .served_word(address)
                .map(|(extent, _)| ImageRegion {
                    start: extent.start,
                    end: extent.end,
                    mutability: Mutability::ReadOnly,
                });
        };
        if region.mutability != Mutability::Writable {
            return Some(region);
        }
        let Some(extent) = self.extents.sealed_extent(address) else {
            return Some(region);
        };
        Some(ImageRegion {
            start: region.start.max(extent.start),
            end: region.end.min(extent.end),
            mutability: Mutability::ReadOnly,
        })
    }

    /// Mapped beneath, loader-mapped storage the image never serves
    /// included, or a word the overlay serves outside it, whole.
    fn mapped(&self, address: u64, len: u64) -> bool {
        self.image.mapped(address, len)
            || self
                .extents
                .served_word(address)
                .is_some_and(|(extent, _)| {
                    address
                        .checked_add(len)
                        .is_some_and(|end| end <= extent.end)
                })
    }

    /// Read-only beneath, or a sealed extent or served word the overlay
    /// adds: sealed extents lie in the image's writable data and served
    /// words outside every region, so each is read-only where it lies.
    fn read_only_overlap(&self, address: u64, len: u64) -> bool {
        self.image.read_only_overlap(address, len) || self.extents.read_only_overlap(address, len)
    }

    fn bytes(&self, address: u64, len: usize) -> Option<Cow<'_, [u8]>> {
        if self.image.region(address).is_some() {
            return self.image.bytes(address, len);
        }
        let (extent, bytes) = self.extents.served_word(address)?;
        let end = address.checked_add(u64::try_from(len).ok()?)?;
        if end > extent.end {
            return None;
        }
        let from = usize::try_from(address.checked_sub(extent.start)?).ok()?;
        bytes.get(from..from.checked_add(len)?).map(Cow::Borrowed)
    }

    /// Served beneath, or by a word the overlay serves, answered as
    /// [`Self::bytes`] answers it: a served word's read borrows the facts'
    /// slice, so it puts nothing together.
    fn serves(&self, address: u64, len: usize) -> bool {
        if self.image.region(address).is_some() {
            return self.image.serves(address, len);
        }
        self.bytes(address, len).is_some()
    }

    fn instruction_bytes(&self, address: u64, len: usize) -> Option<&[u8]> {
        self.image.instruction_bytes(address, len)
    }

    /// The image's run, up to the first word the overlay serves: that word
    /// lies in a region of its own ([`Self::region`]). Where it stops, the
    /// region there is the overlay's.
    fn instruction_run(&self, address: u64, len: usize) -> InstructionRun<'_> {
        let mut run = self.image.instruction_run(address, len);
        let at = |index: usize| {
            u64::try_from(index)
                .ok()
                .and_then(|index| address.checked_add(index))
        };
        let count = u64::try_from(run.bytes.len()).unwrap_or(u64::MAX);
        let end = if self.extents.read_only_overlap(address, count) {
            (0..run.bytes.len())
                .find(|index| at(*index).is_some_and(|at| self.extents.served_word(at).is_some()))
                .unwrap_or(run.bytes.len())
        } else {
            run.bytes.len()
        };
        match &mut run.bytes {
            Cow::Borrowed(bytes) => *bytes = bytes.get(..end).unwrap_or_default(),
            Cow::Owned(bytes) => bytes.truncate(end),
        }
        run.region = (end < len)
            .then(|| at(end))
            .flatten()
            .and_then(|stop| self.region(stop));
        run
    }

    /// Read-only data beneath, a sealed writable extent, or a served word of
    /// the overlay, read in runs rather than a byte at a time.
    fn read_only_run(&self, address: u64, len: usize) -> Cow<'_, [u8]> {
        if len == 0 {
            return Cow::Borrowed(&[]);
        }
        if let Some(region) = self.image.region(address) {
            if region.mutability == Mutability::ReadOnly {
                return self.image.read_only_run(address, len);
            }
            if region.mutability == Mutability::Writable
                && let Some(extent) = self.extents.sealed_extent(address)
            {
                let end = region.end.min(extent.end);
                let avail = usize::try_from(end.saturating_sub(address)).unwrap_or(usize::MAX);
                let take = avail.min(len);
                if take == 0 {
                    return Cow::Borrowed(&[]);
                }
                if let Some(bytes) = self.image.bytes(address, take) {
                    return bytes;
                }
                let mut bytes = Vec::new();
                for index in 0..take {
                    let Some(at) = u64::try_from(index)
                        .ok()
                        .and_then(|index| address.checked_add(index))
                    else {
                        break;
                    };
                    let Some(byte) = self
                        .image
                        .bytes(at, 1)
                        .and_then(|slice| slice.first().copied())
                    else {
                        break;
                    };
                    bytes.push(byte);
                }
                return Cow::Owned(bytes);
            }
            return Cow::Borrowed(&[]);
        }
        if let Some((extent, bytes)) = self.extents.served_word(address) {
            let Some(offset) = address
                .checked_sub(extent.start)
                .and_then(|delta| usize::try_from(delta).ok())
            else {
                return Cow::Borrowed(&[]);
            };
            let avail = usize::try_from(extent.end.saturating_sub(address)).unwrap_or(usize::MAX);
            let take = avail.min(len);
            if let Some(slice) = bytes.get(offset..offset.saturating_add(take)) {
                return Cow::Borrowed(slice);
            }
        }
        Cow::Borrowed(&[])
    }

    fn number_offset(&self) -> Option<i64> {
        self.image.number_offset()
    }

    fn address_at(&self, address: u64, len: u64) -> Option<u64> {
        self.image
            .address_at(address, len)
            .or_else(|| self.extents.served_address(address, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::BytesImage;

    /// A two-region image: writable data at `0x1000..0x1010`, nothing else.
    fn data(bytes: [u8; 16]) -> BytesImage {
        BytesImage::new().with_span(0x1000, bytes, Mutability::Writable)
    }

    /// Code the loader maps at `0x3000..0x3004`, never served as data.
    fn code(bytes: [u8; 4]) -> BytesImage {
        BytesImage::new().with_instruction_bytes(0x3000, bytes)
    }

    /// What fetching code a byte at a time from `address` reads of
    /// `image`, up to `len` bytes, and the region of the byte it stops at:
    /// the oracle of [`ImageData::instruction_run`].
    fn fetched(image: &dyn ImageData, address: u64, len: usize) -> (Vec<u8>, Option<ImageRegion>) {
        let mut bytes = Vec::new();
        for at in (address..).take(len) {
            if let Some(region) = image.region(at) {
                return (bytes, Some(region));
            }
            match image.instruction_bytes(at, 1) {
                Some([byte]) => bytes.push(*byte),
                _ => break,
            }
        }
        (bytes, None)
    }

    /// **A run of code is what fetching it a byte at a time reads.** Code
    /// beside writable data, across a sealed extent and through a word the
    /// overlay serves, read from every address around them at every length
    /// up to past them: the image's run and the overlay's are each what
    /// fetching code a byte at a time from that image reads, and stop at the
    /// region it stops at.
    #[test]
    fn a_run_of_code_is_what_fetching_it_a_byte_at_a_time_reads() {
        let image = data([3; 16])
            .with_instruction_bytes(0xff0, (0..16).collect::<Vec<u8>>())
            .with_instruction_bytes(0x1010, (16..32).collect::<Vec<u8>>())
            .with_instruction_bytes(0x1ff8, (32..48).collect::<Vec<u8>>());
        let overlay = ReadOnlyOverlay::new(&image, &Proven([9; 4]));
        let mut stopped = 0;
        for address in (0xfe8..0x1028).chain(0x1ff0..0x2010) {
            for len in 0..40 {
                for image in [&image as &dyn ImageData, &overlay] {
                    let run = image.instruction_run(address, len);
                    let (bytes, region) = fetched(image, address, len);
                    assert_eq!(
                        (run.bytes.as_ref(), run.region),
                        (bytes.as_slice(), region),
                        "{address:#x} {len}"
                    );
                    stopped += usize::from(region.is_some());
                }
            }
        }
        assert!(stopped > 100);
    }

    /// **An overlay fetches the code beneath it.** The extents it proves
    /// read-only are data, and the code the image maps for execution is
    /// what a run fetches where no lifted body holds it: the overlay hands
    /// it on as the image states it, and states none where the image does
    /// not.
    #[test]
    fn an_overlay_fetches_the_code_beneath_it() {
        let code = code([0x90, 0xc3, 0xcc, 0xcc]);
        let overlay = ReadOnlyOverlay::new(&code, &Proven([0; 4]));
        assert_eq!(
            overlay.instruction_bytes(0x3001, 2),
            Some(&[0xc3, 0xcc][..])
        );
        assert_eq!(overlay.bytes(0x3000, 1), None, "code is no data");
        let data = data([0; 16]);
        let plain = ReadOnlyOverlay::new(&data, &Proven([0; 4]));
        assert_eq!(plain.instruction_bytes(0x1000, 1), None, "control: no code");
    }

    /// **An overlay maps what the image beneath maps, and the words it
    /// serves.** The code the loader maps for execution is mapped though no
    /// region serves it as data, and a served word is mapped whole; past its
    /// end, and where nothing lies, nothing is.
    #[test]
    fn an_overlay_maps_what_the_image_beneath_maps() {
        let code = code([0x90, 0xc3, 0xcc, 0xcc]);
        let overlay = ReadOnlyOverlay::new(&code, &Proven([0; 4]));
        assert!(overlay.mapped(0x3000, 4), "the code beneath");
        assert!(overlay.mapped(0x2000, 4), "a served word");
        assert!(!overlay.mapped(0x2002, 4), "past the served word");
        assert!(!overlay.mapped(0x5000, 1), "nothing there");
    }

    /// `0x1004..0x1008` proven unwritten, and a served word at `0x2000`.
    struct Proven([u8; 4]);

    impl ReadOnlyExtents for Proven {
        fn sealed_extent(&self, address: u64) -> Option<Range<u64>> {
            (0x1004..0x1008)
                .contains(&address)
                .then_some(0x1004..0x1008)
        }

        fn served_word(&self, address: u64) -> Option<(Range<u64>, &[u8])> {
            (0x2000..0x2004)
                .contains(&address)
                .then_some((0x2000..0x2004, &self.0[..]))
        }

        fn served_address(&self, address: u64, len: u64) -> Option<u64> {
            (address == 0x2000 && len == 4).then_some(0x1000)
        }

        fn read_only_overlap(&self, address: u64, len: u64) -> bool {
            let end = u128::from(address).saturating_add(u128::from(len));
            [0x1004..0x1008, 0x2000..0x2004]
                .into_iter()
                .any(|extent: Range<u64>| {
                    len != 0 && u128::from(extent.start) < end && address < extent.end
                })
        }
    }

    /// A proven extent of writable data reads read-only, clipped to the
    /// extent; the rest stays writable; a served word is read-only data.
    #[test]
    fn proven_extents_are_served_read_only() {
        let image = data([0; 16]);
        let proven = Proven([1, 2, 3, 4]);
        let overlay = ReadOnlyOverlay::new(&image, &proven);

        let sealed = overlay.region(0x1005).expect("in the image");
        assert_eq!((sealed.start, sealed.end), (0x1004, 0x1008));
        assert_eq!(sealed.mutability, Mutability::ReadOnly);
        assert_eq!(
            overlay.region(0x1000).map(|region| region.mutability),
            Some(Mutability::Writable)
        );
        assert_eq!(overlay.bytes(0x2001, 2).as_deref(), Some(&[2u8, 3][..]));
        assert_eq!(overlay.bytes(0x2002, 4), None, "runs past the word");
        assert!(overlay.serves(0x2001, 2) && !overlay.serves(0x2002, 4));
        assert_eq!(overlay.address_at(0x2000, 4), Some(0x1000));
    }

    /// Facts whose served word at `0x2000` holds fewer bytes than its extent.
    struct Short;

    impl ReadOnlyExtents for Short {
        fn sealed_extent(&self, _: u64) -> Option<Range<u64>> {
            None
        }

        fn served_word(&self, address: u64) -> Option<(Range<u64>, &[u8])> {
            (0x2000..0x2004)
                .contains(&address)
                .then_some((0x2000..0x2004, &[1, 2][..]))
        }

        fn served_address(&self, _: u64, _: u64) -> Option<u64> {
            None
        }

        fn read_only_overlap(&self, _: u64, _: u64) -> bool {
            false
        }
    }

    /// **An overlay serves what it reads.** A served word whose facts hold
    /// fewer bytes than its extent reads nothing past them, and is not
    /// served there either; within them it is.
    #[test]
    fn an_overlay_serves_what_it_reads() {
        let image = data([0; 16]);
        let overlay = ReadOnlyOverlay::new(&image, &Short);
        assert_eq!(overlay.bytes(0x2001, 2), None);
        assert!(!overlay.serves(0x2001, 2));
        assert_eq!(overlay.bytes(0x2000, 2).as_deref(), Some(&[1u8, 2][..]));
        assert!(overlay.serves(0x2000, 2));
    }

    /// A span starting writable can still intersect a smaller immutable overlay or a served word.
    #[test]
    fn readonly_overlap_checks_interior_overlay_and_gap_boundaries() {
        let image = data([0; 16]);
        let proven = Proven([1, 2, 3, 4]);
        let overlay = ReadOnlyOverlay::new(&image, &proven);
        for (start, len, expected) in [
            (0x1000, 0, false),
            (0x1000, 4, false),
            (0x1000, 5, true),
            (0x1003, 6, true),
            (0x1008, 8, false),
            (0x1ffe, 2, false),
            (0x1ffe, 3, true),
            (0x2003, 1, true),
            (0x2004, 1, false),
            (0x2004, u64::MAX, false),
            (0, u64::MAX, true),
            (0x1009, 1 << 60, true),
        ] {
            assert_eq!(
                overlay.read_only_overlap(start, len),
                expected,
                "{start:#x}+{len}"
            );
        }
        assert!(!image.read_only_overlap(0x1000, 16));
    }

    /// An extent is covered only when both of its ends are inside, and an
    /// extent that would wrap the address space is never covered.
    #[test]
    fn a_region_covers_only_whole_extents() {
        let region = ImageRegion {
            start: 0x1000,
            end: 0x1010,
            mutability: Mutability::ReadOnly,
        };
        assert!(region.covers(0x1000, 16));
        assert!(region.covers(0x100c, 4));
        assert!(!region.covers(0x100d, 4), "runs past the end");
        assert!(!region.covers(0x0ffc, 8), "starts before the region");
        assert!(!region.covers(u64::MAX, 2), "wraps");
    }

    /// Immutable storage served by the certified fixture.
    static CERTIFIED_BYTES: [u8; 16] = [0; 16];

    /// A fixed provider whose identity names its complete, immutable test universe.
    fn certified_data() -> BytesImage {
        BytesImage::new()
            .with_span(0x1000, CERTIFIED_BYTES, Mutability::Writable)
            .with_snapshot(ImageSnapshotId::from_bytes([0x5a; 32]))
    }

    /// An overlay cannot certify its additional answers by forwarding the base certificate.
    #[test]
    fn snapshot_certificates_default_to_none_and_do_not_cross_overlays() {
        assert!(data([0; 16]).snapshot_identity().is_none());
        let image = certified_data();
        let identity = image.snapshot_identity();
        assert_eq!(identity, Some(ImageSnapshotId::from_bytes([0x5a; 32])));
        assert_eq!(identity.map(|id| *id.as_bytes()), Some([0x5a; 32]));
        let proven = Proven([1, 2, 3, 4]);
        let overlay = ReadOnlyOverlay::new(&image, &proven);
        assert!(overlay.snapshot_identity().is_none());
        assert_eq!(
            overlay.bytes(0x2000, 4).as_deref(),
            Some([1, 2, 3, 4].as_slice())
        );
        assert!(image.bytes(0x2000, 4).is_none());
    }
}

//! Storage roots and addresses for memory and execution models.
//!
//! An [`Address`] pairs a [`Root`] (the storage space an offset is measured in)
//! with a pointer-width-normalized byte offset.

use std::{cmp::Ordering, ops::RangeInclusive};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{
    ir::{integer::BitWidth, variable::SsaVarId},
    pointer::PointerSize,
};

/// Where an address is measured from.
///
/// The derived order groups each kind of root together, so the bytes under one
/// kind form one contiguous range of an ordered map keyed by `(Root, offset)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Root {
    /// The host's symbol space: an address in the image.
    Symbol,
    /// The program's own integer address space, where the host cannot relate
    /// it to its symbols.
    Number,
    /// The stack. Offset zero is the stack pointer the outermost activation
    /// was entered with, so a callee executed in place addresses its frame and
    /// its stack-passed arguments in the same space as its caller.
    Stack,
    /// A callee-local stack object when the host supplies no shared-stack mapping.
    StackFrame(u32),
    /// One allocation a call model made, by its number. Nothing made before it
    /// can point into it.
    Heap(u32),
    /// Unknown bits derived from a stack address, named by their definition.
    ///
    /// Offsets under this identity remain related, for example after stack
    /// alignment. Unlike an ordinary opaque root, it may alias private stack
    /// storage as well as other address spaces.
    StackDerived {
        /// Activation that computed the value.
        activation: u32,
        /// SSA definition naming its bits.
        value: SsaVarId,
        /// Execution of that definition.
        run: u32,
    },
    /// A stack pointer a mask realigned where nothing states its low bits:
    /// `and sp, -2^bits` of the address `at` under the outermost stack
    /// (`frame` `None`) or a callee-local frame ([`Self::StackFrame`]).
    ///
    /// Clearing the low `bits` bits lowers an address by less than `2^bits`,
    /// so offset zero lies in that frame's window `(at - 2^bits, at]`
    /// ([`Self::realigned_window`]): accesses under this identity are exact
    /// among themselves, may alias that window of the frame, and are private
    /// stack storage like the frame's own. Its base is aligned to `2^bits`.
    /// The same mask of the same address is the same physical value, so no
    /// execution names it.
    StackAligned {
        /// The callee-local frame the masked address lay in, `None` for the
        /// outermost stack.
        frame: Option<u32>,
        /// The masked address's offset in that frame.
        at: i64,
        /// How many low bits the mask clears, from 1 below the pointer width.
        bits: u8,
    },
    /// A value the execution names but cannot compute.
    Opaque {
        /// The activation it was produced in.
        activation: u32,
        /// The SSA value.
        value: SsaVarId,
        /// Which run of its definition: a loop redefines a value, and each run
        /// may be a different address. Zero for a value no instruction in the
        /// function defines.
        run: u32,
    },
}

impl Root {
    /// Returns whether this identity may carry private stack-pointer bits.
    #[must_use]
    pub const fn may_reference_stack(self) -> bool {
        matches!(
            self,
            Self::Stack
                | Self::StackFrame(_)
                | Self::StackDerived { .. }
                | Self::StackAligned { .. }
        )
    }

    /// The frame a realigned stack pointer ([`Self::StackAligned`]) lies in
    /// and the offsets of it its base may be, `(at - 2^bits, at]`; `None` for
    /// any other root.
    #[must_use]
    pub fn realigned_window(self) -> Option<(Self, RangeInclusive<i64>)> {
        let Self::StackAligned { frame, at, bits } = self else {
            return None;
        };
        let below = 1i64.checked_shl(u32::from(bits))?.checked_sub(1)?;
        let frame = frame.map_or(Self::Stack, Self::StackFrame);
        Some((frame, at.checked_sub(below)?..=at))
    }

    /// Whether this identity is the stack's own storage: the outermost stack,
    /// a callee-local frame, or a frame realigned from either. A value merely
    /// derived from a stack address ([`Self::StackDerived`]) may name any
    /// storage and is not.
    #[must_use]
    pub const fn is_stack_storage(self) -> bool {
        matches!(
            self,
            Self::Stack | Self::StackFrame(_) | Self::StackAligned { .. }
        )
    }

    /// Returns whether offsets name unsigned coordinates rather than signed displacements.
    pub const fn unsigned_offsets(self) -> bool {
        matches!(self, Self::Symbol | Self::Number | Self::Heap(_))
    }

    /// Whether an offset under this root lies in a flat space the pointer width
    /// wraps.
    #[must_use]
    pub const fn is_absolute(self) -> bool {
        matches!(self, Self::Symbol | Self::Number)
    }
}

/// An address: a root plus a byte offset from it.
///
/// Ordering groups roots, then orders their unsigned coordinates or signed
/// displacements. The target width breaks ties between otherwise equal addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Address {
    /// What the offset is measured from.
    root: Root,
    /// The offset, in bytes.
    offset: i64,
    /// Target width governing arithmetic under every root.
    coordinate_width: PointerSize,
}

impl Ord for Address {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.root, self.linear_coordinate(), self.coordinate_width).cmp(&(
            other.root,
            other.linear_coordinate(),
            other.coordinate_width,
        ))
    }
}

impl PartialOrd for Address {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Address {
    /// Returns `root + offset`, normalized to the target pointer width.
    ///
    /// Stack and opaque offsets use signed coordinates; image, integer and heap
    /// coordinates use unsigned bit patterns. All roots obey target-width arithmetic.
    ///
    /// # Arguments
    ///
    /// * `root` - What the offset is measured from.
    /// * `offset` - The offset, in bytes.
    /// * `ptr_size` - The width every address wraps at.
    #[must_use]
    pub fn new(root: Root, offset: i64, ptr_size: PointerSize) -> Self {
        let offset = match root {
            Root::Stack
            | Root::StackFrame(_)
            | Root::StackDerived { .. }
            | Root::StackAligned { .. }
            | Root::Opaque { .. } => ptr_size.mask_signed(offset),
            Root::Symbol | Root::Number | Root::Heap(_) => {
                ptr_size.mask_unsigned(offset.cast_unsigned()).cast_signed()
            }
        };
        Self {
            root,
            offset,
            coordinate_width: ptr_size,
        }
    }

    /// Returns the address of `root` itself in a 64-bit coordinate space.
    ///
    /// Use [`Self::new`] to specify another target width.
    ///
    /// # Arguments
    ///
    /// * `root` - What the address is.
    #[must_use]
    pub const fn of_root(root: Root) -> Self {
        Self {
            root,
            offset: 0,
            coordinate_width: PointerSize::Bit64,
        }
    }

    /// Constructs an unnormalized address in tests to exercise defensive bounds checks.
    #[cfg(test)]
    #[must_use]
    pub const fn from_raw_parts(root: Root, offset: i64, coordinate_width: PointerSize) -> Self {
        Self {
            root,
            offset,
            coordinate_width,
        }
    }

    /// Returns the root.
    #[must_use]
    pub const fn root(self) -> Root {
        self.root
    }

    /// Returns the offset from the root, in bytes.
    #[must_use]
    pub const fn offset(self) -> i64 {
        self.offset
    }

    /// Returns the target pointer width governing this address.
    #[must_use]
    pub const fn pointer_size(self) -> PointerSize {
        self.coordinate_width
    }

    /// Returns how many bytes, up to `limit`, fit before linear coordinates wrap.
    ///
    /// Publication uses linear ranges even when execution advances modularly.
    /// A 128-bit target is additionally bounded by this domain's representable
    /// unsigned 64-bit coordinates or signed 64-bit displacements.
    #[must_use]
    pub fn linear_prefix_len(self, limit: usize) -> usize {
        if Self::new(self.root, self.offset, self.coordinate_width) != self {
            return 0;
        }
        let shift = 64u32.saturating_sub(self.coordinate_width.bits());
        let last = if self.root.unsigned_offsets() {
            i128::from(BitWidth::new(self.coordinate_width.bits()).mask())
        } else {
            i128::from(i64::MAX >> shift)
        };
        let remaining = last
            .saturating_sub(self.linear_coordinate())
            .saturating_add(1);
        usize::try_from(remaining).unwrap_or(usize::MAX).min(limit)
    }

    /// Returns the coordinate used to order linear byte ranges.
    #[must_use]
    pub fn linear_coordinate(self) -> i128 {
        if self.root.unsigned_offsets() {
            i128::from(self.offset.cast_unsigned())
        } else {
            i128::from(self.offset)
        }
    }

    /// The address at `coordinate` under this one's root and width, as
    /// [`Self::linear_coordinate`] reads one; `None` for a coordinate the
    /// root's offsets cannot hold.
    #[must_use]
    pub fn at_linear_coordinate(self, coordinate: i128) -> Option<Self> {
        let offset = if self.root.unsigned_offsets() {
            u64::try_from(coordinate).ok()?.cast_signed()
        } else {
            i64::try_from(coordinate).ok()?
        };
        let address = Self::new(self.root, offset, self.coordinate_width);
        (address.linear_coordinate() == coordinate).then_some(address)
    }

    /// Returns whether this byte immediately follows a linear run at `start`.
    pub fn follows(self, start: Self, len: usize) -> bool {
        self.root == start.root
            && self.coordinate_width == start.coordinate_width
            && i128::try_from(len)
                .ok()
                .and_then(|len| start.linear_coordinate().checked_add(len))
                == Some(self.linear_coordinate())
    }

    /// Returns a byte's coordinate, preserving the target address modulus.
    pub fn offset_at(self, index: usize) -> Option<i64> {
        self.displaced(i128::try_from(index).ok()?, self.coordinate_width)
            .map(Self::offset)
    }

    /// Returns whether a span covers an entire finite target address space.
    pub fn covers_space(self, len: usize) -> bool {
        self.coordinate_width.bits() < usize::BITS
            && 1usize
                .checked_shl(self.coordinate_width.bits())
                .is_some_and(|space| len >= space)
    }

    /// Returns this address moved by `delta` bytes at `ptr_size` width.
    ///
    /// Returns `None` when a 128-bit result exceeds the address domain's
    /// representable coordinates: unsigned 64-bit image, integer and heap
    /// offsets, or signed 64-bit stack and opaque offsets. Such a result must
    /// not wrap into a representable address at a narrower width.
    #[must_use]
    pub fn moved(self, delta: i64, ptr_size: PointerSize) -> Option<Self> {
        self.displaced(i128::from(delta), ptr_size)
    }

    /// Applies a signed delta at the target width before coordinate admission.
    pub fn displaced(self, delta: i128, ptr_size: PointerSize) -> Option<Self> {
        self.displaced_bits(delta.cast_unsigned(), ptr_size)
    }

    /// Applies a full-width modular delta before checking the representable address domain.
    pub fn displaced_bits(self, delta: u128, ptr_size: PointerSize) -> Option<Self> {
        if ptr_size.bits() <= 64 {
            return Some(Self::new(
                self.root,
                self.offset.wrapping_add(delta as i64),
                ptr_size,
            ));
        }
        let sum = self.linear_coordinate().cast_unsigned().wrapping_add(delta);
        let offset = if self.root.unsigned_offsets() {
            u64::try_from(sum).ok()?.cast_signed()
        } else {
            i64::try_from(sum.cast_signed()).ok()?
        };
        Some(Self::new(self.root, offset, ptr_size))
    }

    /// The address `self & mask` is where nothing states the stack pointer's
    /// low bits: the base of the realigned frame ([`Root::StackAligned`]) when
    /// `self` lies in the outermost stack or a callee-local frame and `mask`
    /// clears exactly its low bits, at least one and fewer than the pointer
    /// width. `None` for any other address or mask.
    #[must_use]
    pub fn realigned(self, mask: u128) -> Option<Self> {
        let frame = match self.root {
            Root::Stack => None,
            Root::StackFrame(frame) => Some(frame),
            _ => return None,
        };
        let target = self.coordinate_width.mask_unsigned_128(u128::MAX);
        if mask == 0 || mask & !target != 0 {
            return None;
        }
        let cleared = target ^ mask;
        let modulus = cleared.checked_add(1)?;
        if cleared == 0 || !modulus.is_power_of_two() {
            return None;
        }
        let bits = u8::try_from(modulus.trailing_zeros()).ok()?;
        Some(Self::new(
            Root::StackAligned {
                frame,
                at: self.offset,
                bits,
            },
            0,
            self.coordinate_width,
        ))
    }

    /// Returns the address in the host's symbol space, when it is one.
    #[must_use]
    pub const fn image_address(self) -> Option<u64> {
        match self.root {
            Root::Symbol => Some(self.offset.cast_unsigned()),
            Root::Number
            | Root::Stack
            | Root::StackFrame(_)
            | Root::Heap(_)
            | Root::Opaque { .. }
            | Root::StackDerived { .. }
            | Root::StackAligned { .. } => None,
        }
    }

    /// Returns how far `self` lies past `base`, when both share a root.
    ///
    /// Returns `None` for different roots or target widths, and when a
    /// target-width signed distance does not fit a 64-bit displacement.
    ///
    /// # Arguments
    ///
    /// * `base` - The address measured from.
    #[must_use]
    pub fn distance_from(self, base: Self) -> Option<i64> {
        let difference = self.distance_bits_from(base)?;
        i64::try_from(
            self.coordinate_width
                .mask_signed_128(difference.cast_signed()),
        )
        .ok()
    }

    /// Returns a root-relative distance as a full target-width bit pattern.
    pub fn distance_bits_from(self, base: Self) -> Option<u128> {
        if self.root != base.root || self.coordinate_width != base.coordinate_width {
            return None;
        }
        Some(
            self.coordinate_width.mask_unsigned_128(
                self.linear_coordinate()
                    .cast_unsigned()
                    .wrapping_sub(base.linear_coordinate().cast_unsigned()),
            ),
        )
    }

    /// Whether `address` can never be zero.
    #[must_use]
    pub const fn never_null(self) -> bool {
        matches!(self.root(), Root::Heap(_)) && self.offset() == 0
    }

    /// Whether `address` is a value this execution only names: an input,
    /// or what an operation it could not compute left, stack-derived or not.
    #[must_use]
    pub const fn is_named(self) -> bool {
        matches!(self.root(), Root::Opaque { .. } | Root::StackDerived { .. })
    }

    /// Whether `address` is the value `value` of the activation numbered
    /// `activation` as its definition left it, named and nothing more: what
    /// an operation that could not compute it defined ([`Self::is_named`]).
    #[must_use]
    pub fn names_itself(self, activation: u32, value: SsaVarId) -> bool {
        self.offset() == 0
            && matches!(
                self.root(),
                Root::Opaque { activation: named_in, value: named, .. }
                    | Root::StackDerived { activation: named_in, value: named, .. }
                    if named_in == activation && named == value
            )
    }
}

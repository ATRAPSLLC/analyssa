//! The allocator models: what a routine making, resizing, duplicating or
//! ending a heap object does, read from its arguments by position.
//!
//! Every allocator belongs to a family the host names ([`AllocatorFamily`](crate::model::AllocatorFamily)),
//! and an object remembers the family that made it, so a deallocator of
//! another family ends nothing. Each model states its success and its failure
//! as separate alternatives of the call: an allocator that cannot allocate
//! returns a null pointer, raises, or returns a status, as its routine does.

pub use crate::model::{
    AllocatedProtection, Allocation, AllocationFlags, Condition, Conditions, Deallocation,
    Delivery, Duplication, FixedPlacement, FreeResult, LengthPrefix, Limit, NullSource, Operand,
    Pages, Reallocation, Test,
};
use crate::{
    analysis::execution::{
        FlagTests, ModelCall, ModelControl, ModelValue,
        alignment::RootCongruence,
        memory::{Allocator, BlockSize, FreeOutcome},
        provenance::Pointer,
        value::{Address, Root, Value},
        writeguard::InstructionPermissions,
    },
    ir::value::ConstValue,
    target::Target,
};

impl Operand {
    /// The argument the operand reads, or whose cell it reads.
    #[must_use]
    pub const fn argument(self) -> usize {
        match self {
            Self::Argument(index) | Self::Through { through: index } => index,
        }
    }

    /// The operand as an unsigned count at the pointer width, when it holds a
    /// known integer.
    pub fn count<T: Target>(self, call: &mut ModelCall<'_, T>) -> Option<u128> {
        match self {
            Self::Argument(index) => call.count(index),
            Self::Through { through } => call.cell(through)?.native_count(call.ptr_size()),
        }
    }

    /// The value the operand reads, where the call has it.
    pub fn value<T: Target>(self, call: &mut ModelCall<'_, T>) -> Option<Value<T>> {
        match self {
            Self::Argument(index) => call.argument(index).cloned(),
            Self::Through { through } => call.cell(through),
        }
    }

    /// The operand as an address, when it holds one; a null pointer is the
    /// constant zero, which names no address.
    pub fn address<T: Target>(self, call: &mut ModelCall<'_, T>) -> Option<Address> {
        match self {
            Self::Argument(index) => call.address(index),
            Self::Through { through } => {
                let value = call.cell(through)?;
                call.access.address_of(&value, None)
            }
        }
    }

    /// The heap the operand names: the block its handle is, where the
    /// execution made it (`HeapCreate`'s); `None` for a handle it cannot
    /// name, as the process heap's.
    pub fn heap<T: Target>(self, call: &mut ModelCall<'_, T>) -> Option<Root> {
        self.address(call)
            .filter(|handle| matches!(handle.root(), Root::Heap(_)))
            .map(|handle| handle.root())
    }

    /// The cell a [`Self::Through`] operand reads, which a routine writing it
    /// back writes; `None` for an argument.
    pub fn cell<T: Target>(self, call: &ModelCall<'_, T>) -> Option<Pointer> {
        match self {
            Self::Argument(_) => None,
            Self::Through { through } => call.pointer(through),
        }
    }
}

impl Condition {
    /// Whether the call's value passes the test; `None` where it is
    /// unknown.
    fn passes<T: Target>(self, call: &mut ModelCall<'_, T>) -> Option<bool> {
        let value = self.operand.count(call)?;
        let mask = call.ptr_size().mask_unsigned_128(u128::MAX);
        let value = value & mask;
        Some(match self.test {
            Test::Equals(expected) => value == (expected as i128 as u128) & mask,
            Test::AllSet(bits) => value & u128::from(bits) == u128::from(bits),
            Test::NoneSet(bits) => value & u128::from(bits) == 0,
        })
    }
}

impl Conditions {
    /// Whether a call is known to meet every requirement.
    pub fn hold<T: Target>(&self, call: &mut ModelCall<'_, T>) -> bool {
        self.iter()
            .all(|condition| condition.passes(call) == Some(true))
    }

    /// Whether a call is known to miss a requirement.
    pub fn miss<T: Target>(&self, call: &mut ModelCall<'_, T>) -> bool {
        self.iter()
            .any(|condition| condition.passes(call) == Some(false))
    }
}

impl Pages {
    /// The block `bytes` requested makes; `None` where rounding overflows.
    fn block(self, bytes: u64) -> Option<BlockSize> {
        let mask = self.size.checked_sub(1)?;
        let granted = bytes.checked_add(mask)? & !mask;
        Some(if self.exact {
            BlockSize::exact(granted)
        } else {
            BlockSize::at_least(granted)
        })
    }
}

/// How a call places a block ([`FixedPlacement`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placed {
    /// Where the allocator chooses.
    Chosen,
    /// At the address the operand reads, over whatever is there.
    Replacing(Operand),
    /// At the address the operand reads, where nothing is mapped.
    Exclusive(Operand),
}

impl AllocationFlags {
    /// The tests the model makes of the flags: whether any bit zeroing the
    /// block, asking for what no model states, or placing the block over
    /// whatever is mapped, or only where nothing is, is set. Each group
    /// leaves out the bits of the groups before it, so they are disjoint.
    fn groups(self) -> Vec<u64> {
        let placing = self
            .placing
            .map_or([0, 0], |placing| [placing.replacing, placing.exclusive]);
        let mut taken = 0;
        let mut groups = Vec::new();
        for group in [self.zeroing, self.unmodeled, placing[0], placing[1]] {
            let group = group & !taken;
            taken |= group;
            if group != 0 {
                groups.push(group);
            }
        }
        groups
    }

    /// The call's flags, where they are a constant that asks for nothing no
    /// model states.
    fn flags<T: Target>(self, call: &ModelCall<'_, T>) -> Option<u64> {
        let flags = u64::try_from(call.count(self.argument)?).ok()?;
        (flags & self.unmodeled == 0).then_some(flags)
    }

    /// Whether the call's flags zero what it allocates, or `None` where they
    /// are no constant or ask for what no model states.
    fn zeroing<T: Target>(self, call: &ModelCall<'_, T>) -> Option<bool> {
        self.flags(call).map(|flags| flags & self.zeroing != 0)
    }

    /// Where the call's flags place the block, or `None` where they are no
    /// constant or ask for what no model states.
    fn placed<T: Target>(self, call: &ModelCall<'_, T>) -> Option<Placed> {
        let flags = self.flags(call)?;
        Some(match self.placing {
            Some(placing) if flags & placing.exclusive != 0 => Placed::Exclusive(placing.address),
            Some(placing) if flags & placing.replacing != 0 => Placed::Replacing(placing.address),
            _ => Placed::Chosen,
        })
    }
}

impl Delivery {
    /// Whether the cell an [`Self::Out`] delivery writes is named, so the
    /// call can be modeled at all.
    fn names_its_cell<T: Target>(self, call: &ModelCall<'_, T>) -> bool {
        match self {
            Self::Returned
            | Self::ReturnedOrRaises
            | Self::ReturnedOrEnds
            | Self::ReturnedOr { .. }
            | Self::Kernel(_) => true,
            Self::Out { out, .. } => call.address(out).is_some(),
        }
    }

    /// Hands over `object` as a successful call does: the address of the
    /// block it made, or the one a placed block went to, which the run may
    /// know only as an address under a root.
    fn deliver<T: Target>(self, call: &mut ModelCall<'_, T>, object: Value<T>) {
        match self {
            Self::Returned
            | Self::ReturnedOrRaises
            | Self::ReturnedOrEnds
            | Self::ReturnedOr { .. } => {
                call.return_value(object);
            }
            Self::Kernel(_) => {
                call.set_failed(false);
                call.return_value(object);
            }
            Self::Out { out, .. } => {
                let (Some(cell), Value::Addr(object)) = (call.pointer(out), object) else {
                    call.set_control(ModelControl::Unsupported);
                    return;
                };
                call.write_address(cell, object);
                call.return_value(Value::Const(ConstValue::I32(0)));
            }
        }
    }

    /// Ends the call as an allocator that cannot allocate does.
    fn fail<T: Target>(self, call: &mut ModelCall<'_, T>) {
        match self {
            Self::Returned => {
                call.return_value(Value::Const(ConstValue::native(call.ptr_size(), 0)))
            }
            Self::ReturnedOr { failure } => {
                call.return_value(Value::Const(ConstValue::native(call.ptr_size(), failure)))
            }
            Self::Kernel(error) => {
                call.set_failed(true);
                call.return_value_in(error.returned(call.ptr_size()), error.span());
            }
            Self::ReturnedOrRaises => call.set_control(ModelControl::Trap),
            Self::ReturnedOrEnds => call.set_control(ModelControl::NoReturn),
            Self::Out { failure, .. } => {
                call.return_value(Value::Const(ConstValue::I32(failure)));
            }
        }
    }
}

impl Allocation {
    /// The flags argument the model reads only through tests of its bits
    /// ([`CallModel::flag_tests`](crate::analysis::execution::CallModel::flag_tests)),
    /// with the bits a condition tests of it, a requirement or one of
    /// success: one group of them for a condition that none is set, one for
    /// each bit of a condition that all are. `None` where it reads none, or
    /// reads the argument whole: a condition that it equals a value, or a
    /// size, count, alignment, protection, address or heap it also is.
    #[must_use]
    pub fn flag_tests(self) -> Option<FlagTests> {
        let flags = self.flags?;
        let argument = flags.argument;
        let whole = [
            Some(self.size),
            self.protection.map(|protection| protection.operand),
            self.heap,
        ]
        .into_iter()
        .flatten()
        .any(|operand| operand == Operand::Argument(argument))
            || self.count == Some(argument)
            || self.alignment == Some(argument)
            || flags
                .placing
                .is_some_and(|placing| placing.address == Operand::Argument(argument));
        if whole {
            return None;
        }
        let mut groups = flags.groups();
        for condition in self.requires.iter().chain(self.fails_unless.iter()) {
            if condition.operand != Operand::Argument(argument) {
                continue;
            }
            let taken = groups.iter().fold(0, |taken, group| taken | group);
            match condition.test {
                Test::NoneSet(bits) => groups.push(bits & !taken),
                Test::AllSet(bits) => groups.extend(
                    (0..u64::BITS)
                        .map(|bit| 1_u64 << bit)
                        .filter(|bit| bits & bit & !taken != 0),
                ),
                Test::Equals(_) => return None,
            }
        }
        groups.retain(|group| *group != 0);
        Some(FlagTests { argument, groups })
    }

    /// Makes the object, or ends the call unmodeled where its arguments do
    /// not say what the routine does.
    pub fn allocate<T: Target>(self, call: &mut ModelCall<'_, T>) {
        let Some((zeroed, permissions)) = self.admits(call) else {
            call.set_control(ModelControl::Unsupported);
            return;
        };
        if self.fails_unless.miss(call) {
            self.delivery.fail(call);
            return;
        }
        let (address, exclusive) = match self
            .flags
            .map_or(Some(Placed::Chosen), |flags| flags.placed(call))
        {
            Some(Placed::Chosen) => (None, false),
            Some(Placed::Replacing(address)) => (Some(address), false),
            Some(Placed::Exclusive(address)) => (Some(address), true),
            None => {
                call.set_control(ModelControl::Unsupported);
                return;
            }
        };
        if let Some(address) = address {
            // Pages under a protection the run does not know are pages it
            // cannot place.
            match permissions {
                Some(permissions) => self.place(call, address, exclusive, zeroed, permissions),
                None => call.set_control(ModelControl::HandOff),
            }
            return;
        }
        let Some(permissions) = permissions else {
            call.set_control(ModelControl::Unsupported);
            return;
        };
        // A block readable and writable, as one is unless the call says
        // otherwise, needs no protection installed.
        let installs =
            (permissions != InstructionPermissions::readable(true, false)).then_some(permissions);
        let size = match self.bytes(call) {
            Some(Some(bytes)) => match self.pages {
                Some(pages) => match pages.block(bytes) {
                    Some(block) => block,
                    None => {
                        self.delivery.fail(call);
                        return;
                    }
                },
                None => BlockSize::exact(bytes),
            },
            Some(None) => {
                self.delivery.fail(call);
                return;
            }
            None => BlockSize::UNSTATED,
        };
        // The protection holds over every byte the block may hold: its
        // extent, where the run knows it, and otherwise all its fresh root
        // holds from the block's start, in which no other object lies.
        let protected = match installs {
            Some(permissions) => match size.extent.map(usize::try_from) {
                Some(Ok(0) | Err(_)) => {
                    call.set_control(ModelControl::Unsupported);
                    return;
                }
                Some(Ok(len)) => Some((Some(len), permissions)),
                None => Some((None, permissions)),
            },
            None => None,
        };
        let allocator = Allocator {
            family: Some(self.family),
            heap: self.heap.and_then(|heap| heap.heap(call)),
        };
        let object = call.allocate_block(size, zeroed, allocator);
        // A page allocator's block starts on a page, an aligned one at its
        // alignment.
        if let Some(alignment) = self
            .start_alignment(call)
            .and_then(|bytes| RootCongruence::from_low_bits(bytes.trailing_zeros(), 0))
        {
            call.state.memory_mut().align(object.root(), alignment);
        }
        if let Some((len, permissions)) = protected
            && call
                .protect_code(
                    object,
                    len.unwrap_or_else(|| object.linear_prefix_len(usize::MAX)),
                    permissions,
                )
                .is_none()
        {
            return;
        }
        self.delivery.deliver(call, Value::Addr(object));
        // A size read through a cell is the routine's to update: it writes
        // back the size it granted, whole pages for a page allocator.
        if let Some(cell) = self.size.cell(call) {
            match size.extent.filter(|_| size.guaranteed > 0) {
                Some(granted) => call.write_count(cell, granted),
                None => call.write_unknown(cell, call.ptr_size().bytes()),
            }
        }
    }

    /// Fails the call as the routine does when it cannot allocate, or ends it
    /// unmodeled where its arguments do not say what the routine does.
    pub fn fail<T: Target>(self, call: &mut ModelCall<'_, T>) {
        if self.admits(call).is_none() {
            call.set_control(ModelControl::Unsupported);
            return;
        }
        self.delivery.fail(call);
    }

    /// Whether the model states what the call does, and if so whether its
    /// object is zero and the protection it installs, `None` where the
    /// protection is a value the run does not know: the call meets every
    /// requirement, states no protection the model cannot read, passes flags
    /// and an alignment the model reads, and names the cell an out delivery
    /// writes.
    fn admits<T: Target>(
        self,
        call: &mut ModelCall<'_, T>,
    ) -> Option<(bool, Option<InstructionPermissions>)> {
        if !self.requires.hold(call) || !self.aligned(call) || !self.delivery.names_its_cell(call) {
            return None;
        }
        let installs = match self.protection {
            Some(protection) => match protection.operand.count(call) {
                Some(value) => Some(
                    u64::try_from(value)
                        .ok()
                        .and_then(|value| protection.encoding.decode(value))?,
                ),
                None => None,
            },
            None => Some(InstructionPermissions::readable(true, false)),
        };
        Some((self.zeroing(call)?, installs))
    }

    /// Places the block at the address `address` reads, over whatever is
    /// there or, `exclusive`, only where nothing is ([`FixedPlacement`]):
    /// fresh pages under `permissions`, zero where `zeroed`, delivered as the
    /// address. The address is one of the image's, or lies in a live block
    /// the model's family made, whose start is on a page ([`Self::maps_in`]):
    /// at an offset the run knows, or, in a block, one nobody knows
    /// ([`ModelCall::replace_pages_within`]), as it is of a length nobody
    /// knows.
    ///
    /// Pages the run cannot place hand control on, changing nothing
    /// ([`ModelControl::HandOff`]): at an address nobody can name or one in
    /// other storage, as UPX's loader maps an interpreter's segments where
    /// its file says, and of a length nobody knows over the image. An
    /// address known to lie off a page fails the call, as `EINVAL`, and so
    /// does an exclusive range something is known to be mapped in, as
    /// `EEXIST`. Where the run does not know, this is the call that
    /// succeeded: the one that failed is the model's other alternative.
    fn place<T: Target>(
        self,
        call: &mut ModelCall<'_, T>,
        address: Operand,
        exclusive: bool,
        zeroed: bool,
        permissions: InstructionPermissions,
    ) {
        let Some(pages) = self.pages else {
            call.set_control(ModelControl::Unsupported);
            return;
        };
        // A length the run does not know is one the call that succeeded
        // granted whole pages for, how many nobody can say.
        let len = match self.bytes(call) {
            Some(Some(bytes)) => {
                let len = pages
                    .block(bytes)
                    .and_then(|block| usize::try_from(block.guaranteed).ok())
                    .filter(|len| *len > 0);
                if len.is_none() {
                    self.delivery.fail(call);
                    return;
                }
                len
            }
            Some(None) => {
                self.delivery.fail(call);
                return;
            }
            None => None,
        };
        let Some(at) = address.address(call) else {
            let value = address.value(call);
            match value
                .as_ref()
                .and_then(|value| call.access.confined_root(value, None))
            {
                Some(root @ Root::Heap(_)) if self.maps_in(call, root) => {
                    if call.replace_pages_within(root)
                        && let Some(value) = value
                    {
                        self.delivery.deliver(call, value);
                    }
                }
                _ => call.set_control(ModelControl::HandOff),
            }
            return;
        };
        if !self.maps_in(call, at.root()) {
            call.set_control(ModelControl::HandOff);
            return;
        }
        // The image's coordinates are absolute, and a block of the family
        // starts on a page: either way the offset says where the page is.
        let page = pages.size.saturating_sub(1);
        let on_page = match at.root() {
            Root::Symbol => at.image_address().is_some_and(|start| start & page == 0),
            _ => at.offset().cast_unsigned() & page == 0,
        };
        if !on_page
            || (exclusive
                && call
                    .access
                    .maps_any(call.state.memory(), at, len.unwrap_or(1), pages.size))
        {
            self.delivery.fail(call);
            return;
        }
        let placed = match (len, at.root()) {
            (Some(len), _) => call.replace_pages(at, len, permissions, zeroed),
            (None, Root::Heap(_)) => call.replace_pages_within(at.root()),
            (None, _) => {
                call.set_control(ModelControl::HandOff);
                false
            }
        };
        if placed {
            self.delivery.deliver(call, Value::Addr(at));
        }
    }

    /// Whether the model places pages under `root`: the image's addresses,
    /// or a live block its own family made, which a page allocator starts on
    /// a page.
    fn maps_in<T: Target>(self, call: &ModelCall<'_, T>, root: Root) -> bool {
        match root {
            Root::Symbol => true,
            Root::Heap(_) => call
                .made_by(Address::new(root, 0, call.ptr_size()))
                .is_some_and(|made| made.family == Some(self.family)),
            _ => false,
        }
    }

    /// Whether the object is zero, or `None` where the flags leave the call
    /// unmodeled.
    fn zeroing<T: Target>(self, call: &ModelCall<'_, T>) -> Option<bool> {
        match self.flags {
            Some(flags) => Some(self.zeroed || flags.zeroing(call)?),
            None => Some(self.zeroed),
        }
    }

    /// The power of two the block's start is a multiple of, where the
    /// allocator states one: its smallest page, or the larger of it and the
    /// alignment argument.
    fn start_alignment<T: Target>(self, call: &ModelCall<'_, T>) -> Option<u128> {
        let page = self.pages.map(|pages| u128::from(pages.size));
        let argument = self
            .alignment
            .and_then(|index| call.count(index))
            .filter(|bytes| bytes.is_power_of_two());
        page.max(argument).filter(|bytes| *bytes > 1)
    }

    /// Whether the alignment argument, where there is one, is a known power
    /// of two.
    fn aligned<T: Target>(self, call: &ModelCall<'_, T>) -> bool {
        self.alignment
            .is_none_or(|index| call.count(index).is_some_and(u128::is_power_of_two))
    }

    /// The object's size: `None` where an argument is unknown, and
    /// `Some(None)` where the product overflows the pointer width, which
    /// fails the call.
    fn bytes<T: Target>(self, call: &mut ModelCall<'_, T>) -> Option<Option<u64>> {
        let size = self.size.count(call)?;
        let count = match self.count {
            Some(index) => call.count(index)?,
            None => 1,
        };
        Some(
            size.checked_mul(count)
                .filter(|bytes| call.ptr_size().mask_unsigned_128(*bytes) == *bytes)
                .map(|bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
        )
    }
}

/// What a reallocation's old pointer names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Old {
    /// A null pointer, which allocates afresh.
    Null,
    /// A live object of the family, at its start, and the bytes it holds.
    Object(Address, u64),
    /// Anything else: an address the execution cannot name, which may be
    /// any object of the family, or one no allocator defines, which the
    /// deallocation judges ([`ModelCall::deallocate`]).
    Unnamed,
}

impl Reallocation {
    /// The flags argument the model reads only through tests of its bits
    /// ([`CallModel::flag_tests`](crate::analysis::execution::CallModel::flag_tests)):
    /// `None` where it reads none, or reads the argument whole as the
    /// pointer, size, count or heap it also is.
    #[must_use]
    pub fn flag_tests(self) -> Option<FlagTests> {
        let flags = self.flags?;
        let argument = flags.argument;
        let whole = [self.pointer, self.size].contains(&argument)
            || self.count == Some(argument)
            || self.heap == Some(Operand::Argument(argument));
        (!whole).then(|| FlagTests {
            argument,
            groups: flags.groups(),
        })
    }

    /// What the old pointer names; ends the call unmodeled and returns
    /// `None` where the arguments do not say what the routine does.
    fn old<T: Target>(self, call: &mut ModelCall<'_, T>) -> Option<Old> {
        let null = call
            .argument(self.pointer)
            .and_then(Value::constant)
            .is_some_and(ConstValue::is_zero);
        let old = if self
            .flags
            .is_some_and(|flags| flags.zeroing(call).is_none())
        {
            None
        } else if null {
            self.null_allocates.then_some(Old::Null)
        } else {
            Some(
                call.address(self.pointer)
                    .and_then(|old| {
                        let (size, _) = call.object(old)?;
                        let made = call.made_by(old)?;
                        self.allocator(call)
                            .admits(made.family, made.heap)
                            .then_some(Old::Object(old, size))
                    })
                    .unwrap_or(Old::Unnamed),
            )
        };
        if old.is_none() {
            call.set_control(ModelControl::Unsupported);
        }
        old
    }

    /// Moves the object to one of the new size. An old pointer the
    /// execution cannot name is deallocated as `free` deallocates it, and
    /// every byte of the new object may come from it: written, unknown.
    pub fn reallocate<T: Target>(self, call: &mut ModelCall<'_, T>) {
        let Some(old) = self.old(call) else {
            return;
        };
        let size = match self.as_allocation().bytes(call) {
            Some(Some(0)) if old != Old::Null => {
                call.set_control(ModelControl::Unsupported);
                return;
            }
            Some(Some(size)) => Some(size),
            Some(None) => {
                call.return_value(Value::Const(ConstValue::native(call.ptr_size(), 0)));
                return;
            }
            None => None,
        };
        let allocator = self.allocator(call);
        // The old object ends before the new one is made: one the execution
        // cannot name may be any live object, and the new one is none.
        if old == Old::Unnamed
            && call.deallocate(self.pointer, 0, allocator) == FreeOutcome::Unknown
        {
            call.invalidate_lifetimes();
        }
        let object = call.allocate_block(size, false, allocator);
        match old {
            Old::Null => {}
            Old::Object(old, held) => {
                // A new size the call does not state keeps no byte known.
                let kept = usize::try_from(held.min(size.unwrap_or(0))).unwrap_or(usize::MAX);
                if kept > 0 {
                    call.copy(object, self.pointer, kept);
                }
                call.free(old, allocator);
            }
            Old::Unnamed => {
                if let Some(len) = size.and_then(|size| usize::try_from(size).ok())
                    && len > 0
                {
                    call.write_unknown(object, len);
                }
            }
        }
        call.return_value(Value::Addr(object));
    }

    /// Fails the call, leaving the old object as it was.
    pub fn fail<T: Target>(self, call: &mut ModelCall<'_, T>) {
        if self.old(call).is_some() {
            call.return_value(Value::Const(ConstValue::native(call.ptr_size(), 0)));
        }
    }

    /// The allocator its blocks belong to: its family, in the heap its handle
    /// names where it takes one.
    fn allocator<T: Target>(self, call: &mut ModelCall<'_, T>) -> Allocator {
        Allocator {
            family: Some(self.family),
            heap: self.heap.and_then(|heap| heap.heap(call)),
        }
    }

    /// The allocation its size and count arguments describe.
    const fn as_allocation(self) -> Allocation {
        Allocation {
            family: self.family,
            size: Operand::Argument(self.size),
            count: self.count,
            alignment: None,
            zeroed: false,
            flags: None,
            delivery: Delivery::Returned,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        }
    }
}

impl Limit {
    /// The argument that counts the units.
    #[must_use]
    pub const fn argument(self) -> usize {
        match self {
            Self::AtMost(index) | Self::Exactly(index) => index,
        }
    }
}

/// What a duplicator's copy holds.
enum Copied {
    /// The string's units, as bytes.
    Known(Vec<u8>),
    /// This many units, whose values nobody knows.
    Unknown(usize),
    /// This many units nobody wrote.
    Unwritten(usize),
    /// Units nobody can count.
    Unsized,
}

impl Duplication {
    /// Copies the string into a new object.
    pub fn duplicate<T: Target>(self, call: &mut ModelCall<'_, T>) {
        if self
            .limit
            .is_some_and(|limit| call.count(limit.argument()).is_none())
        {
            call.set_control(ModelControl::Unsupported);
            return;
        }
        let null = call
            .argument(self.source)
            .and_then(Value::constant)
            .is_some_and(ConstValue::is_zero);
        if null && self.null_source == NullSource::Null {
            call.return_value(Value::Const(ConstValue::native(call.ptr_size(), 0)));
            return;
        }
        let Some(copied) = self.copied(call, null) else {
            call.set_control(ModelControl::Unsupported);
            return;
        };
        let width = self.unit.bytes();
        let prefix = self.prefix.map_or(0, |prefix| usize::from(prefix.bytes));
        let units = match &copied {
            Copied::Known(bytes) => Some(self.unit.units_in(bytes.len())),
            Copied::Unknown(units) | Copied::Unwritten(units) => Some(*units),
            Copied::Unsized => None,
        };
        let string = units.and_then(|units| self.unit.span(units));
        let size = string
            .and_then(|bytes| bytes.checked_add(width))
            .and_then(|bytes| bytes.checked_add(prefix));
        if units.is_some() && size.is_none() {
            call.set_control(ModelControl::Unsupported);
            return;
        }
        let block = call.allocate_block(
            size.map(|bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
            false,
            Some(self.family),
        );
        let Some(at) = i64::try_from(prefix)
            .ok()
            .and_then(|prefix| block.moved(prefix, call.ptr_size()))
        else {
            call.set_control(ModelControl::Unsupported);
            return;
        };
        if let (Some(header), Some(bytes)) = (self.prefix, string) {
            call.write_integer(
                block,
                u64::try_from(bytes).unwrap_or(u64::MAX),
                usize::from(header.bytes),
            );
        }
        let terminator = string.and_then(|bytes| {
            i64::try_from(bytes)
                .ok()
                .and_then(|bytes| at.moved(bytes, call.ptr_size()))
        });
        match copied {
            Copied::Known(mut bytes) => {
                bytes.resize(bytes.len().saturating_add(width), 0);
                call.write(at, &bytes);
            }
            Copied::Unknown(_) | Copied::Unwritten(_) => {
                if let (Copied::Unknown(_), Some(bytes)) = (&copied, string) {
                    call.write_unknown(at, bytes);
                }
                if let Some(end) = terminator {
                    call.write(end, &vec![0; width]);
                }
            }
            Copied::Unsized => {}
        }
        call.return_value(Value::Addr(at));
    }

    /// What the copy holds, `None` where its count overflows the address
    /// space.
    fn copied<T: Target>(self, call: &mut ModelCall<'_, T>, null: bool) -> Option<Copied> {
        let limit = match self.limit {
            Some(limit) => Some((limit, usize::try_from(call.count(limit.argument())?).ok()?)),
            None => None,
        };
        if null && self.null_source == NullSource::Unwritten {
            return Some(match limit {
                Some((Limit::Exactly(_), units)) => Copied::Unwritten(units),
                // Nothing to copy, and nothing says how many units the block
                // holds but the terminator.
                Some((Limit::AtMost(_), _)) | None => Copied::Unwritten(0),
            });
        }
        let Some(source) = call.pointer(self.source) else {
            return Some(match limit {
                Some((Limit::Exactly(_), units)) => Copied::Unknown(units),
                Some((Limit::AtMost(_), _)) | None => Copied::Unsized,
            });
        };
        let bytes = match limit {
            None => call.read_string(source, self.unit, call.access.string_limit()),
            // At most `limit` units are read: a terminator among them ends
            // the copy, and without one it holds all `limit` of them.
            Some((Limit::AtMost(_), units)) => {
                let units = call
                    .string_length(source, self.unit, units)
                    .unwrap_or(units);
                call.read(source, self.unit.span(units)?)
            }
            Some((Limit::Exactly(_), units)) => {
                let read = call.read(source, self.unit.span(units)?);
                return Some(read.map_or(Copied::Unknown(units), Copied::Known));
            }
        };
        Some(bytes.map_or(Copied::Unsized, Copied::Known))
    }
}

impl FreeResult {
    /// The kind of value the routine returns.
    #[must_use]
    pub const fn kind(self) -> ModelValue {
        match self {
            Self::Nothing => ModelValue::Nothing,
            Self::One | Self::Zero => ModelValue::Int32,
            Self::Null => ModelValue::Pointer,
            Self::Kernel => ModelValue::Offset,
        }
    }

    /// Returns what the routine returns when it succeeds.
    pub fn deliver<T: Target>(self, call: &mut ModelCall<'_, T>) {
        match self {
            Self::Nothing => {}
            Self::One => call.return_value(Value::Const(ConstValue::I32(1))),
            Self::Null => call.return_value(Value::Const(ConstValue::native(call.ptr_size(), 0))),
            Self::Zero => call.return_value(Value::Const(ConstValue::I32(0))),
            Self::Kernel => {
                call.set_failed(false);
                call.return_value(Value::Const(ConstValue::native(call.ptr_size(), 0)));
            }
        }
    }
}

impl Deallocation {
    /// Ends the object's lifetime.
    ///
    /// What the pointer names decides the effect ([`FreeOutcome`]): the
    /// start of a live object of the family ends, a null pointer does
    /// nothing, and an address the execution cannot name may end any
    /// object. A deallocation no allocator defines (an object already ended,
    /// an interior pointer, the stack or the image, another family's object)
    /// is a finding ([`FreeOutcome::fault`]) and ends nothing; the call
    /// returns as any other. Releasing pages (`munmap`) at an address
    /// nobody can name hands control on, changing nothing
    /// ([`ModelControl::HandOff`]): the pages may hold the code the run
    /// would execute next.
    pub fn free<T: Target>(self, call: &mut ModelCall<'_, T>) {
        if !self.requires.hold(call) {
            call.set_control(ModelControl::Unsupported);
            return;
        }
        let object = self.pointer.address(call).and_then(|address| {
            address.displaced(i128::from(self.header).wrapping_neg(), call.ptr_size())
        });
        let held = object.and_then(|address| call.object(address));
        if let Some((operand, pages)) = self.whole {
            // Pages at an address nobody can name, which may hold any code
            // the run would execute next, are pages it cannot place.
            if object.is_none() && self.pointer.count(call) != Some(0) {
                call.set_control(ModelControl::HandOff);
                return;
            }
            let covers = held
                .zip(operand.count(call))
                .is_some_and(|((size, _), len)| {
                    let len = u64::try_from(len).unwrap_or(u64::MAX);
                    let len = pages
                        .and_then(|pages| pages.block(len))
                        .map_or(len, |block| block.guaranteed);
                    len >= size
                });
            // Pages of the image's addresses, the program's own or ones a
            // fixed mapping placed there, are no object, and the pages of
            // part of a block the family made are part of one: releasing
            // them unmaps them, and the rest stays.
            let pages_of = object.filter(|address| match address.root() {
                Root::Symbol => true,
                Root::Heap(_) => {
                    !covers
                        && call
                            .made_by(Address::new(address.root(), 0, call.ptr_size()))
                            .is_some_and(|made| made.family == Some(self.family))
                }
                _ => false,
            });
            if let Some(address) = pages_of {
                self.unmap(call, address, operand, pages);
                return;
            }
            if !covers {
                call.set_control(ModelControl::Unsupported);
                return;
            }
        }
        let allocator = Allocator {
            family: Some(self.family),
            heap: self.heap.and_then(|heap| heap.heap(call)),
        };
        let outcome = match self.pointer {
            Operand::Argument(index) => call.deallocate(index, self.header, allocator),
            Operand::Through { .. } => match object {
                Some(address) => call.free(address, allocator),
                None => {
                    call.set_control(ModelControl::Unsupported);
                    return;
                }
            },
        };
        if outcome == FreeOutcome::Unknown {
            call.invalidate_lifetimes();
        }
        if let Some(cell) = self.released.and_then(|operand| operand.cell(call)) {
            match held {
                Some((size, _)) => call.write_count(cell, size),
                None => call.write_unknown(cell, call.ptr_size().bytes()),
            }
        }
        self.result.deliver(call);
    }

    /// Unmaps the pages from `address` the length `operand` reads spans,
    /// rounded up to whole `pages`, in the image's addresses or in a block
    /// the family made, which starts on a page: they hold nothing a read
    /// takes, and no access may touch them ([`ModelCall::replace_pages`]).
    /// Pages of a length or a page size the call does not state hand control
    /// on, changing nothing ([`ModelControl::HandOff`]); an address on no
    /// page, or a length that overflows, is unmodeled.
    fn unmap<T: Target>(
        self,
        call: &mut ModelCall<'_, T>,
        address: Address,
        operand: Operand,
        pages: Option<Pages>,
    ) {
        // Pages of a length nobody knows are pages the run cannot place.
        let (Some(pages), Some(len)) = (pages, operand.count(call)) else {
            call.set_control(ModelControl::HandOff);
            return;
        };
        let page = pages.size.saturating_sub(1);
        let aligned = match address.root() {
            Root::Symbol => address
                .image_address()
                .is_some_and(|start| start & page == 0),
            _ => address.offset().cast_unsigned() & page == 0,
        };
        let len = u64::try_from(len)
            .ok()
            .and_then(|len| pages.block(len))
            .and_then(|block| usize::try_from(block.guaranteed).ok())
            .filter(|_| aligned);
        let Some(len) = len else {
            call.set_control(ModelControl::Unsupported);
            return;
        };
        if call.replace_pages(address, len, InstructionPermissions::NO_ACCESS, false) {
            self.result.deliver(call);
        }
    }
}

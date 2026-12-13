//! Execution semantics for built-in [`LibraryModel`] routines and [`ModelCall`] helpers.
//!
//! Separated from [`super::host`] so the host trait definitions stay focused on
//! the host-executor boundary while OS, libc, Win32/NT, Itanium EH, and Java
//! runtime model semantics live in their own module.

use std::cmp::Ordering;

use crate::{
    analysis::{
        execution::{
            ArgumentSet, BitOp32Kind, CallModel, Computation, FlagTests, KernelError, LibraryModel,
            MathUnaryKind, ModelCall, ModelControl, ModelValue, ProtectionResult, RoutineFacts,
            SliceKind, StringBound, StringResult, TextEncoding, TrimKind, ValuePredicate,
            allocation::{
                Allocation, Conditions, Deallocation, Delivery, Duplication, Operand, Pages,
                Reallocation,
            },
            memory::{BlockSize, MemoryRefusal, StringUnit, Through},
            provenance::Pointer,
            span::Span,
            thrown::Thrown,
            value::{Address, Value},
        },
        handed::Reach,
        range::IntervalRange,
    },
    ir::{
        AccessMode, CallAccess, CallLocation, CallMemory, Capture, FloatBits, PointeeExtent,
        integer::{IntegerBits, IntegerType},
        value::ConstValue,
    },
    pointer::PointerSize,
    target::{Endianness, Target},
};

impl ProtectionResult {
    /// The numbers the routine returns beyond what [`Self::returned`] says,
    /// on success or on failure: a kernel's failure's
    /// ([`KernelError::span`]), and none for any other.
    #[must_use]
    pub const fn span(self, succeeded: bool) -> Option<Span> {
        match (self, succeeded) {
            (Self::Kernel(error), false) => Some(error.span()),
            _ => None,
        }
    }

    /// The value the routine returns, on success or on failure, at
    /// `pointer`'s width where it returns at the pointer width.
    #[must_use]
    pub fn returned<T: Target>(self, succeeded: bool, pointer: PointerSize) -> Value<T> {
        let int = |value| Value::Const(ConstValue::I32(value));
        match (self, succeeded) {
            (Self::ZeroOrMinusOne | Self::NtStatus { .. }, true) | (Self::OneOrZero, false) => {
                int(0)
            }
            (Self::ZeroOrMinusOne, false) => int(-1),
            (Self::OneOrZero, true) => int(1),
            (Self::NtStatus { failure }, false) => int(failure),
            (Self::Kernel(_), true) => Value::Const(ConstValue::native(pointer, 0)),
            (Self::Kernel(error), false) => error.returned(pointer),
        }
    }

    /// The kind of value the routine returns.
    #[must_use]
    pub const fn kind(self) -> ModelValue {
        match self {
            Self::Kernel(_) => ModelValue::Offset,
            Self::ZeroOrMinusOne | Self::OneOrZero | Self::NtStatus { .. } => ModelValue::Int32,
        }
    }
}

impl KernelError {
    /// The numbers a failed call returns: -4095 to -1 where the `errno` is
    /// negated, 1 to 4095 where it is not, as [`Self::returned`]'s bits
    /// alone cannot say.
    #[must_use]
    pub const fn span(self) -> Span {
        Span::numbers(match self {
            Self::Negated => IntervalRange::new(Some(-4095), Some(-1)),
            Self::Flagged => IntervalRange::new(Some(1), Some(4095)),
        })
    }

    /// The value a failed call returns at `pointer`'s width. An `errno` is
    /// no one number, only one whose bits from 12 up are all set where it is
    /// negated and all clear where it is not.
    #[must_use]
    pub fn returned<T: Target>(self, pointer: PointerSize) -> Value<T> {
        let width = pointer.bits();
        let above = IntegerType::new(width, false).map_or(0, IntegerType::mask) & !0xfff;
        let (zeros, ones) = match self {
            Self::Negated => (0, above),
            Self::Flagged => (above, 0),
        };
        IntegerBits::new(width, zeros, ones)
            .map_or(Value::Unknown, |bits| Value::partial_integer(bits, false))
    }
}

impl<T: Target> CallModel<T> for LibraryModel {
    fn call(&self, call: &mut ModelCall<'_, T>) {
        match *self {
            Self::Copy => call.copy_arguments(),
            Self::Fill => call.fill_arguments(),
            Self::Length { unit, bound } => {
                let Some(string) = call.pointer(0) else {
                    call.trace.taint();
                    return;
                };
                let length = match bound {
                    None => call.string_length(string, unit, call.access.string_limit()),
                    // At most the bound's units, all of them where none ends
                    // the string.
                    Some(bound) => call
                        .count(usize::from(bound))
                        .and_then(|count| usize::try_from(count).ok())
                        .and_then(|count| call.read_bounded_string(string, unit, count))
                        .map(|(bytes, _)| unit.units_in(bytes.len())),
                };
                if let Some(length) = length.and_then(|length| i64::try_from(length).ok()) {
                    call.return_value(Value::Const(ConstValue::native(call.ptr_size(), length)));
                }
            }
            Self::CopyString {
                unit,
                bound,
                result,
            } => call.copy_string(unit, bound, result, false),
            Self::AppendString {
                unit,
                bound,
                result,
            } => call.copy_string(unit, bound, result, true),
            Self::CopyUntil { stop, bound } => {
                call.copy_until(usize::from(stop), usize::from(bound))
            }
            Self::Allocate(allocation) => allocation.allocate(call),
            Self::Reallocate(reallocation) => reallocation.reallocate(call),
            Self::Duplicate(duplication) => duplication.duplicate(call),
            Self::Free(deallocation) => deallocation.free(call),
            Self::NoWrites | Self::ReadsArguments | Self::ReadsState => {}
            Self::Computes(computation) => execute_computation(computation, call),
            Self::WritesData(writes) => writes.write(call),
            Self::Identity { argument } => match call.argument(argument).cloned() {
                Some(value) => call.return_value(value),
                None => call.set_control(ModelControl::Unsupported),
            },
            Self::NoReturn => call.set_control(ModelControl::NoReturn),
            Self::Throw {
                object,
                type_info,
                destructor,
            } => {
                let thrown = match (call.argument(object), call.argument(destructor)) {
                    (Some(object), Some(destructor)) => {
                        Thrown::new(object.clone(), call.address(type_info), destructor.clone())
                    }
                    _ => {
                        call.set_control(ModelControl::Unsupported);
                        return;
                    }
                };
                call.exceptions_mut().throw(thrown);
                call.set_control(ModelControl::Trap);
            }
            Self::Rethrow => {
                let control = if call.exceptions_mut().rethrow() {
                    ModelControl::Trap
                } else {
                    ModelControl::NoReturn
                };
                call.set_control(control);
            }
            Self::Resume => {
                let control = if call.exceptions().in_flight().is_some() {
                    ModelControl::Trap
                } else {
                    ModelControl::Unsupported
                };
                call.set_control(control);
            }
            Self::BeginCatch => {
                let caught = call
                    .exceptions_mut()
                    .begin_catch()
                    .map(|thrown| thrown.object.clone());
                match caught {
                    Some(object) => call.return_value(object),
                    None => call.set_control(ModelControl::Unsupported),
                }
            }
            Self::EndCatch { family } => match call.exceptions_mut().end_catch() {
                Some(thrown) if thrown.destroys_nothing() => {
                    if let Value::Addr(object) = thrown.object {
                        let _ = call.free(object, Some(family));
                    }
                }
                _ => call.set_control(ModelControl::Unsupported),
            },
            Self::CreateHeap { family, base } => {
                let null = base.is_none_or(|index| {
                    call.argument(index)
                        .and_then(Value::constant)
                        .is_some_and(ConstValue::is_zero)
                });
                if null {
                    let handle = call.allocate_block(BlockSize::UNSTATED, false, Some(family));
                    call.return_value(Value::Addr(handle));
                    return;
                }
                let Some((index, memory)) =
                    base.and_then(|index| Some((index, call.address(index)?)))
                else {
                    call.set_control(ModelControl::Unsupported);
                    return;
                };
                call.forget_through(index, false);
                call.return_value(Value::Addr(memory));
            }
            Self::DestroyHeap {
                handle,
                family,
                result,
            } => {
                let named = handle.address(call);
                call.destroy_heap(named);
                let own = named.filter(|named| {
                    call.made_by(*named)
                        .is_some_and(|made| made.family == Some(family))
                });
                if let Some(own) = own {
                    let _ = call.free(own, Some(family));
                }
                result.deliver(call);
            }
            Self::ProtectCode { .. } => self.protect(call, true),
        }
    }

    fn tracks_all_memory_accesses(&self) -> bool {
        matches!(
            self,
            Self::Copy
                | Self::Fill
                | Self::Length { .. }
                | Self::CopyString { .. }
                | Self::AppendString { .. }
                | Self::CopyUntil { .. }
                | Self::Computes(_)
                | Self::Identity { .. }
                | Self::ProtectCode { .. }
        )
    }

    fn observation_bound(
        &self,
        argument: usize,
        arguments: &[Value<T>],
        ptr_size: PointerSize,
    ) -> Option<usize> {
        if !matches!(self, Self::Copy | Self::Fill) || arguments.len() != 3 {
            return None;
        }
        let bytes = usize::try_from(arguments.get(2)?.native_count(ptr_size)?).ok()?;
        match (self, argument) {
            (Self::Copy, 0 | 1) | (Self::Fill, 0) => Some(bytes),
            (_, 0..=2) => Some(0),
            _ => None,
        }
    }

    fn alternatives(&self) -> usize {
        match self {
            Self::Allocate(_)
            | Self::Reallocate(_)
            | Self::Duplicate(_)
            | Self::CreateHeap { .. }
            | Self::ProtectCode { .. } => 2,
            _ => 1,
        }
    }

    fn flag_tests(&self) -> Vec<FlagTests> {
        match self {
            Self::Allocate(allocation) => allocation.flag_tests().into_iter().collect(),
            Self::Reallocate(reallocation) => reallocation.flag_tests().into_iter().collect(),
            _ => Vec::new(),
        }
    }

    fn call_alternative(&self, alternative: usize, call: &mut ModelCall<'_, T>) {
        match (self, alternative) {
            (Self::Allocate(allocation), 1) => allocation.fail(call),
            (Self::Reallocate(reallocation), 1) => reallocation.fail(call),
            (Self::Duplicate(_) | Self::CreateHeap { .. }, 1) => {
                call.return_value(Value::Const(ConstValue::native(call.ptr_size(), 0)));
            }
            (Self::ProtectCode { .. }, 1) => self.protect(call, false),
            _ => self.call(call),
        }
    }

    fn only_memory(&self) -> bool {
        matches!(
            self,
            Self::Copy
                | Self::Fill
                | Self::Length { .. }
                | Self::CopyString { .. }
                | Self::AppendString { .. }
                | Self::CopyUntil { .. }
                | Self::Computes(_)
        )
    }
}

impl LibraryModel {
    /// The memory a call to the routine touches, and how: the bytes its
    /// pointer arguments reach, what it ends, and the routine's own state it
    /// may set (an allocator's `errno`); nothing else. A pointer of
    /// `pointer`'s width is what an allocator hands back through an out
    /// argument.
    ///
    /// What the model says the routine does, read as accesses: a block copy
    /// or a fill replaces exactly the bytes its size argument counts, so a
    /// store to them before it is dead; a string's bytes run to its
    /// terminator, which no extent states, so a string written may leave
    /// bytes past it as they were; ending an object (`free`, the old block
    /// of a `realloc`) changes what its bytes hold without saying to what. A
    /// routine that writes nothing ([`Self::NoWrites`]) may still read
    /// anything the program let escape (`getenv` reads the environment),
    /// unless it reads only its arguments ([`Self::ReadsArguments`]), or
    /// those and the runtime's state ([`Self::ReadsState`]), and
    /// one that never returns has no footprint a caller sees past it. The
    /// runtime's error state an allocator or a confined routine may set is
    /// the cell the host names ([`RoutineFacts::error`]); a confined routine
    /// ([`DataWrites::confined`](crate::model::DataWrites::confined)) touches what its arguments reach, as the
    /// host declares them ([`RoutineFacts::reached`]), and the runtime's
    /// storage it returns ([`RoutineFacts::storage`]), and nothing else.
    #[must_use]
    pub fn memory<T: Target>(
        &self,
        pointer: PointerSize,
        routine: &RoutineFacts<'_, T>,
    ) -> CallMemory<T> {
        let pointee = |arg: usize, extent: PointeeExtent, access: AccessMode| CallAccess {
            location: CallLocation::Pointee {
                arg: u32::try_from(arg).unwrap_or(u32::MAX),
                extent,
            },
            access,
        };
        // A count of bytes.
        let counted = |arg: usize| PointeeExtent::InArgument {
            index: u32::try_from(arg).unwrap_or(u32::MAX),
            element_bytes: 1,
        };
        // A count of a string's units.
        let units = |arg: u8, unit: StringUnit| PointeeExtent::InArgument {
            index: u32::from(arg),
            element_bytes: u32::try_from(unit.bytes()).unwrap_or(u32::MAX),
        };
        let escaped = |access: AccessMode| CallAccess {
            location: CallLocation::Escaped,
            access,
        };
        // The runtime's error state, which the routine may set.
        let error = || CallAccess {
            location: routine.error.map_or(CallLocation::Escaped, |field| {
                CallLocation::Field(field.clone())
            }),
            access: AccessMode::MayWrite,
        };
        let word = PointeeExtent::Bytes(u64::try_from(pointer.bytes()).unwrap_or(u64::MAX));
        // The pointer-width cell an operand read through points at.
        let cell = |operand: Operand, access: AccessMode| match operand {
            Operand::Argument(_) => None,
            Operand::Through { through } => Some(pointee(through, word, access)),
        };
        let required = |requires: Conditions| {
            requires
                .iter()
                .filter_map(|condition| cell(condition.operand, AccessMode::Read))
                .collect::<Vec<_>>()
        };
        let accesses = match *self {
            Self::Copy => vec![
                pointee(0, counted(2), AccessMode::Write),
                pointee(1, counted(2), AccessMode::Read),
            ],
            Self::Fill => vec![pointee(0, counted(2), AccessMode::Write)],
            Self::Length { unit, bound } => vec![pointee(
                0,
                bound.map_or(PointeeExtent::Unbounded, |bound| units(bound, unit)),
                AccessMode::Read,
            )],
            // A padded copy writes exactly its bound's units; a terminated
            // one at most them and reads all of its source; an unbounded one
            // runs to the source's terminator.
            Self::CopyString { unit, bound, .. } => match bound {
                Some(StringBound::Pads(bound)) => vec![
                    pointee(0, units(bound, unit), AccessMode::Write),
                    pointee(1, units(bound, unit), AccessMode::Read),
                ],
                Some(StringBound::Appends(bound)) => vec![
                    pointee(0, PointeeExtent::Unbounded, AccessMode::MayWrite),
                    pointee(1, units(bound, unit), AccessMode::Read),
                ],
                Some(StringBound::Terminates(bound) | StringBound::Totals(bound)) => vec![
                    pointee(0, units(bound, unit), AccessMode::MayWrite),
                    pointee(1, PointeeExtent::Unbounded, AccessMode::Read),
                ],
                None => vec![
                    pointee(0, PointeeExtent::Unbounded, AccessMode::MayWrite),
                    pointee(1, PointeeExtent::Unbounded, AccessMode::Read),
                ],
            },
            // An append writes where the destination's string ends, which
            // only `strlcat`'s bound keeps within its units.
            Self::AppendString { unit, bound, .. } => {
                let (dest, src) = match bound {
                    Some(StringBound::Totals(bound)) => {
                        (units(bound, unit), PointeeExtent::Unbounded)
                    }
                    Some(StringBound::Pads(bound) | StringBound::Appends(bound)) => {
                        (PointeeExtent::Unbounded, units(bound, unit))
                    }
                    Some(StringBound::Terminates(_)) | None => {
                        (PointeeExtent::Unbounded, PointeeExtent::Unbounded)
                    }
                };
                vec![
                    pointee(0, dest, AccessMode::Read),
                    pointee(0, dest, AccessMode::MayWrite),
                    pointee(1, src, AccessMode::Read),
                ]
            }
            Self::CopyUntil { bound, .. } => vec![
                pointee(0, counted(usize::from(bound)), AccessMode::MayWrite),
                pointee(1, counted(usize::from(bound)), AccessMode::Read),
            ],
            Self::Allocate(Allocation {
                delivery,
                size,
                requires,
                protection,
                ..
            }) => {
                let mut accesses = vec![error()];
                if let Delivery::Out { out, .. } = delivery {
                    accesses.push(pointee(out, word, AccessMode::MayWrite));
                }
                accesses.extend(cell(size, AccessMode::Read));
                accesses.extend(cell(size, AccessMode::MayWrite));
                accesses.extend(
                    protection.and_then(|protection| cell(protection.operand, AccessMode::Read)),
                );
                accesses.extend(required(requires));
                accesses
            }
            Self::Reallocate(Reallocation { pointer: old, .. }) => vec![
                pointee(old, PointeeExtent::Unbounded, AccessMode::Read),
                pointee(old, PointeeExtent::Unbounded, AccessMode::MayWrite),
                escaped(AccessMode::MayWrite),
            ],
            Self::Duplicate(Duplication {
                source,
                limit,
                unit,
                ..
            }) => vec![
                pointee(
                    source,
                    limit.map_or(PointeeExtent::Unbounded, |limit| {
                        PointeeExtent::InArgument {
                            index: u32::try_from(limit.argument()).unwrap_or(u32::MAX),
                            element_bytes: u32::try_from(unit.bytes()).unwrap_or(u32::MAX),
                        }
                    }),
                    AccessMode::Read,
                ),
                error(),
            ],
            Self::Free(Deallocation {
                pointer: object,
                requires,
                whole,
                released,
                ..
            }) => {
                let mut accesses = match object {
                    // The object behind a cell is one no argument names.
                    Operand::Argument(index) => {
                        vec![pointee(
                            index,
                            PointeeExtent::Unbounded,
                            AccessMode::MayWrite,
                        )]
                    }
                    Operand::Through { .. } => vec![escaped(AccessMode::MayWrite)],
                };
                accesses.extend(cell(object, AccessMode::Read));
                accesses.extend(whole.and_then(|(operand, _)| cell(operand, AccessMode::Read)));
                accesses.extend(released.and_then(|operand| cell(operand, AccessMode::MayWrite)));
                accesses.extend(required(requires));
                accesses
            }
            Self::NoWrites => vec![escaped(AccessMode::Read)],
            // What its arguments reach, as the host declares them, and only
            // read: a pointee declared read and written is read once; and the
            // runtime's state where it reports it.
            Self::ReadsArguments | Self::Computes(_) | Self::ReadsState => {
                let mut accesses: Vec<CallAccess<T>> = Vec::new();
                for reached in routine.reached {
                    let access = CallAccess {
                        location: reached.location.clone(),
                        access: AccessMode::Read,
                    };
                    if !accesses.contains(&access) {
                        accesses.push(access);
                    }
                }
                if matches!(self, Self::ReadsState) {
                    accesses.push(CallAccess {
                        access: AccessMode::Read,
                        ..error()
                    });
                }
                accesses
            }
            // What its pointers reach of what the program let escape is all
            // the program can name, a pointer into the frame escaped with it,
            // and the runtime's storage it hands back, which a later call
            // overwrites under what the program read of it.
            Self::WritesData(writes) if writes.confined => routine
                .reached
                .iter()
                .cloned()
                .chain([error()])
                .chain(writes.returns_storage.then(|| CallAccess {
                    location: routine.storage.map_or(CallLocation::Escaped, |field| {
                        CallLocation::Field(field.clone())
                    }),
                    access: AccessMode::MayWrite,
                }))
                .collect(),
            // What it may write of what escaped, and through each pointer it
            // is handed, which it may keep nothing of
            // ([`Self::captures`]): reached only as the call states.
            Self::WritesData(_) => routine
                .reached
                .iter()
                .cloned()
                .chain([escaped(AccessMode::Read), escaped(AccessMode::MayWrite)])
                .collect(),
            Self::Identity { .. } => Vec::new(),
            // The handle is a fresh block, as an allocator's is, or the
            // memory handed it, which the heap's bookkeeping overwrites.
            Self::CreateHeap { base, .. } => {
                let mut accesses = vec![error()];
                accesses.extend(
                    base.map(|index| {
                        pointee(index, PointeeExtent::Unbounded, AccessMode::MayWrite)
                    }),
                );
                accesses
            }
            // Every block of the heap ends, wherever it escaped to.
            Self::DestroyHeap { handle, .. } => {
                let mut accesses = vec![escaped(AccessMode::MayWrite)];
                accesses.extend(cell(handle, AccessMode::Read));
                accesses
            }
            Self::ProtectCode {
                address,
                size,
                previous,
                requires,
                ..
            } => {
                let mut accesses = required(requires);
                for operand in [address, size] {
                    accesses.extend(cell(operand, AccessMode::Read));
                    accesses.extend(cell(operand, AccessMode::MayWrite));
                }
                accesses
                    .extend(previous.map(|index| {
                        pointee(index, PointeeExtent::Bytes(4), AccessMode::MayWrite)
                    }));
                accesses
            }
            Self::NoReturn => return CallMemory::Unknown,
            // The runtime's own state is all a throw, a resumed unwind or a
            // handler's taking of its exception writes: the exception's
            // header before its object, and the thread's chain of them.
            Self::Throw { .. } | Self::Rethrow | Self::Resume | Self::BeginCatch => Vec::new(),
            // The handled exception ends, wherever its object escaped.
            Self::EndCatch { .. } => vec![escaped(AccessMode::MayWrite)],
        };
        CallMemory::Only(accesses)
    }

    /// The argument the routine's result points into, where it returns an
    /// address in what it was handed: a copy's, a fill's and a string copy's
    /// or append's destination, a reallocation's block, an identity's
    /// argument, and what a data writer's producer states
    /// ([`DataWrites::result_into`](crate::model::DataWrites::result_into)).
    #[must_use]
    pub fn result_into(&self) -> Option<usize> {
        match self {
            Self::Copy
            | Self::Fill
            | Self::CopyUntil { .. }
            | Self::CopyString {
                result: StringResult::Destination | StringResult::End,
                ..
            }
            | Self::AppendString {
                result: StringResult::Destination | StringResult::End,
                ..
            } => Some(0),
            Self::Reallocate(Reallocation { pointer, .. }) => Some(*pointer),
            Self::Identity { argument } => Some(*argument),
            Self::WritesData(writes) => writes.result_into.map(usize::from),
            _ => None,
        }
    }

    /// What a call to the routine with `arguments` arguments may keep of the
    /// pointers it is handed ([`Capture`]): past the call, where a later one
    /// reaches what it stored. What its result points into
    /// ([`Self::result_into`]) is returned, not kept: the address goes where
    /// the result goes.
    ///
    /// A copy, a fill, a string copy or append, a length, a duplicate, an
    /// allocation, a release, a reallocation and an identity keep nothing.
    /// A routine that writes data keeps
    /// what its producer states it retains and the functions it keeps, and
    /// may keep anything where nothing states what it retains. Every other
    /// routine may keep anything: nothing states what a clock's or a
    /// lookup's result points into (`strchr`'s).
    #[must_use]
    pub fn captures(&self, arguments: usize) -> Capture {
        let all_but = |kept: &dyn Fn(usize) -> bool| {
            let spared: Vec<u32> = (0..arguments)
                .filter(|argument| !kept(*argument))
                .filter_map(|argument| u32::try_from(argument).ok())
                .collect();
            if spared.len() == arguments {
                Capture::Nothing
            } else if spared.is_empty() {
                Capture::Any
            } else {
                Capture::AnyBut(spared)
            }
        };
        match self {
            Self::Copy
            | Self::Fill
            | Self::CopyString { .. }
            | Self::AppendString { .. }
            | Self::CopyUntil { .. }
            | Self::Length { .. }
            | Self::Duplicate(_)
            | Self::Allocate(_)
            | Self::Free(_)
            | Self::Reallocate(_)
            | Self::Identity { .. } => all_but(&|_| false),
            Self::WritesData(writes) => match writes.retained {
                Some(retained) => all_but(&|argument| {
                    retained.contains(argument) || writes.kept.contains(argument)
                }),
                None => Capture::Any,
            },
            _ => Capture::Any,
        }
    }

    /// The arguments a call to the routine writes nothing through: every
    /// one where it writes nothing ([`Self::NoWrites`],
    /// [`Self::ReadsArguments`]), a data writer's read-only ones
    /// ([`DataWrites::read_only`](crate::model::DataWrites::read_only)), and none stated by any other model, whose
    /// footprint names each argument it reaches ([`Self::memory`]).
    #[must_use]
    pub const fn read_only(&self) -> ArgumentSet {
        match self {
            Self::NoWrites | Self::ReadsArguments | Self::Computes(_) | Self::ReadsState => {
                ArgumentSet::ALL
            }
            Self::WritesData(writes) => writes.read_only,
            _ => ArgumentSet::EMPTY,
        }
    }

    /// How a call to the routine reaches through the pointers it reads
    /// through its argument at `argument` ([`Handed::elements`]): a data
    /// writer handed a `va_list` there it keeps nothing of reads and writes
    /// through the arguments the list holds, from where each points up, as
    /// its format says (`%s` reads a string, `%n` writes an integer). What
    /// every other routine does with the pointers it reads, a copy's among
    /// them, nothing states.
    ///
    /// [`Handed::elements`]: crate::analysis::handed::Handed::elements
    #[must_use]
    pub fn elements(&self, argument: usize) -> Reach {
        match self {
            Self::WritesData(writes)
                if writes.list.map(usize::from) == Some(argument)
                    && writes
                        .retained
                        .is_some_and(|retained| !retained.contains(argument)) =>
            {
                Reach::Upward(Some(AccessMode::Update))
            }
            _ => Reach::Unbounded,
        }
    }

    /// The arguments the model reads, by position, where it names every
    /// position up to the last one it reads; `None` where it skips one (as
    /// `HeapAlloc`'s heap), whose kind only a signature states, or reads
    /// none it names.
    #[must_use]
    pub fn arguments(&self) -> Option<Vec<ModelValue>> {
        // An operand read through a cell is a pointer argument, whatever the
        // cell holds.
        let operand = |operand: Operand, kind: ModelValue| match operand {
            Operand::Argument(index) => (index, kind),
            Operand::Through { through } => (through, ModelValue::Pointer),
        };
        let named: Vec<(usize, ModelValue)> = match *self {
            Self::Copy => vec![
                (0, ModelValue::Pointer),
                (1, ModelValue::Pointer),
                (2, ModelValue::Size),
            ],
            Self::Fill => vec![
                (0, ModelValue::Pointer),
                (1, ModelValue::Int32),
                (2, ModelValue::Size),
            ],
            Self::Length { bound, .. } => {
                let mut named = vec![(0, ModelValue::Pointer)];
                named.extend(bound.map(|bound| (usize::from(bound), ModelValue::Size)));
                named
            }
            Self::CopyString { bound, .. } | Self::AppendString { bound, .. } => {
                let mut named = vec![(0, ModelValue::Pointer), (1, ModelValue::Pointer)];
                named.extend(bound.map(|bound| (usize::from(bound.argument()), ModelValue::Size)));
                named
            }
            Self::CopyUntil { stop, bound } => vec![
                (0, ModelValue::Pointer),
                (1, ModelValue::Pointer),
                (usize::from(stop), ModelValue::Int32),
                (usize::from(bound), ModelValue::Size),
            ],
            Self::Allocate(allocation) => {
                let mut named = vec![operand(allocation.size, ModelValue::Size)];
                named.extend(allocation.count.map(|index| (index, ModelValue::Size)));
                named.extend(allocation.alignment.map(|index| (index, ModelValue::Size)));
                named.extend(
                    allocation
                        .flags
                        .map(|flags| (flags.argument, ModelValue::Int32)),
                );
                if let Delivery::Out { out, .. } = allocation.delivery {
                    named.push((out, ModelValue::Pointer));
                }
                named.extend(
                    allocation
                        .protection
                        .map(|protection| operand(protection.operand, ModelValue::Int32)),
                );
                named
            }
            Self::Reallocate(reallocation) => {
                let mut named = vec![
                    (reallocation.pointer, ModelValue::Pointer),
                    (reallocation.size, ModelValue::Size),
                ];
                named.extend(reallocation.count.map(|index| (index, ModelValue::Size)));
                named.extend(
                    reallocation
                        .flags
                        .map(|flags| (flags.argument, ModelValue::Int32)),
                );
                named
            }
            Self::Duplicate(duplication) => {
                let mut named = vec![(duplication.source, ModelValue::Pointer)];
                named.extend(
                    duplication
                        .limit
                        .map(|limit| (limit.argument(), ModelValue::Size)),
                );
                named
            }
            Self::Free(deallocation) => {
                let mut named = vec![operand(deallocation.pointer, ModelValue::Pointer)];
                named.extend(deallocation.size.map(|index| (index, ModelValue::Size)));
                named.extend(
                    deallocation
                        .whole
                        .map(|(released, _)| operand(released, ModelValue::Size)),
                );
                named.extend(
                    deallocation
                        .released
                        .map(|released| operand(released, ModelValue::Size)),
                );
                named
            }
            Self::Identity { argument } => vec![(argument, ModelValue::Pointer)],
            Self::DestroyHeap { handle, .. } => vec![operand(handle, ModelValue::Pointer)],
            Self::CreateHeap { .. } => return None,
            Self::NoWrites
            | Self::ReadsArguments
            | Self::Computes(_)
            | Self::ReadsState
            | Self::WritesData(_)
            | Self::NoReturn => {
                return None;
            }
            Self::Throw {
                object,
                type_info,
                destructor,
            } => vec![
                (object, ModelValue::Pointer),
                (type_info, ModelValue::Pointer),
                (destructor, ModelValue::Pointer),
            ],
            Self::Resume | Self::BeginCatch => vec![(0, ModelValue::Pointer)],
            Self::Rethrow | Self::EndCatch { .. } => return None,
            Self::ProtectCode {
                address,
                size,
                protection,
                previous,
                ..
            } => {
                let mut named = vec![
                    operand(address, ModelValue::Pointer),
                    operand(size, ModelValue::Size),
                    (protection, ModelValue::Int32),
                ];
                named.extend(previous.map(|index| (index, ModelValue::Pointer)));
                named
            }
        };
        let mut arguments: Vec<Option<ModelValue>> = Vec::new();
        for (index, kind) in named {
            if arguments.len() <= index {
                arguments.resize(index.checked_add(1)?, None);
            }
            *arguments.get_mut(index)? = Some(kind);
        }
        arguments.into_iter().collect()
    }

    /// Whether the model states what becomes of the function the routine
    /// takes at argument `parameter`. A model runs no program code, so a
    /// routine that calls a function it is handed back runs its model only
    /// where the model accounts for that function: a throw's destructor is
    /// not called by the throw but by whatever finishes with the exception,
    /// and finishing ([`Self::EndCatch`]) declines an exception that has one.
    /// A routine that writes data keeps the functions its statement names
    /// without calling them ([`DataWrites::kept`](crate::model::DataWrites::kept)). No other model accounts
    /// for a callback.
    #[must_use]
    pub const fn accounts_for_callback(&self, parameter: usize) -> bool {
        match self {
            Self::Throw { destructor, .. } => *destructor == parameter,
            Self::WritesData(writes) => writes.kept.contains(parameter),
            Self::Copy
            | Self::Fill
            | Self::CopyString { .. }
            | Self::AppendString { .. }
            | Self::CopyUntil { .. }
            | Self::Identity { .. }
            | Self::Length { .. }
            | Self::Allocate(_)
            | Self::Reallocate(_)
            | Self::Duplicate(_)
            | Self::Free(_)
            | Self::NoWrites
            | Self::ReadsArguments
            | Self::Computes(_)
            | Self::ReadsState
            | Self::CreateHeap { .. }
            | Self::DestroyHeap { .. }
            | Self::NoReturn
            | Self::ProtectCode { .. }
            | Self::Rethrow
            | Self::Resume
            | Self::BeginCatch
            | Self::EndCatch { .. } => false,
        }
    }

    /// The argument, by position, the routine returns when it returns
    /// normally: the destination a copy, a fill or a string copy or append
    /// writes, which `memcpy(p, s, n)` hands back as `p` is. `None` where the
    /// result is a value of its own, as an allocation's object or a
    /// length is.
    #[must_use]
    pub const fn returned_argument(&self) -> Option<usize> {
        match self {
            Self::Copy
            | Self::Fill
            | Self::CopyString {
                result: StringResult::Destination,
                ..
            }
            | Self::AppendString {
                result: StringResult::Destination,
                ..
            } => Some(0),
            Self::Identity { argument } => Some(*argument),
            Self::CopyString { .. }
            | Self::AppendString { .. }
            | Self::CopyUntil { .. }
            | Self::Length { .. }
            | Self::Allocate(_)
            | Self::Reallocate(_)
            | Self::Duplicate(_)
            | Self::Free(_)
            | Self::NoWrites
            | Self::ReadsArguments
            | Self::Computes(_)
            | Self::ReadsState
            | Self::WritesData(_)
            | Self::CreateHeap { .. }
            | Self::DestroyHeap { .. }
            | Self::NoReturn
            | Self::ProtectCode { .. }
            | Self::Throw { .. }
            | Self::Rethrow
            | Self::Resume
            | Self::BeginCatch
            | Self::EndCatch { .. } => None,
        }
    }

    /// What the routine returns, where the model states it.
    #[must_use]
    pub const fn returns(&self) -> Option<ModelValue> {
        match self {
            Self::CopyString {
                result: StringResult::Length,
                ..
            }
            | Self::AppendString {
                result: StringResult::Length,
                ..
            } => Some(ModelValue::Size),
            Self::Copy
            | Self::Fill
            | Self::CopyString { .. }
            | Self::AppendString { .. }
            | Self::CopyUntil { .. }
            | Self::Reallocate(_)
            | Self::Duplicate(_)
            | Self::Identity { .. }
            | Self::CreateHeap { .. } => Some(ModelValue::Pointer),
            Self::DestroyHeap { result, .. } => Some(result.kind()),
            Self::Allocate(Allocation {
                delivery: Delivery::Out { .. },
                ..
            }) => Some(ModelValue::Int32),
            Self::ProtectCode { result, .. } => Some(result.kind()),
            Self::Allocate(_) => Some(ModelValue::Pointer),
            Self::Length { .. } => Some(ModelValue::Size),
            Self::Free(Deallocation { result, .. }) => Some(result.kind()),
            Self::BeginCatch => Some(ModelValue::Pointer),
            Self::EndCatch { .. } => Some(ModelValue::Nothing),
            Self::Computes(_) => Some(ModelValue::Int32),
            Self::NoWrites
            | Self::ReadsArguments
            | Self::ReadsState
            | Self::WritesData(_)
            | Self::NoReturn
            | Self::Throw { .. }
            | Self::Rethrow
            | Self::Resume => None,
        }
    }

    /// Executes a protection outcome, updating the extent's cells and
    /// reporting its previous access only on success.
    fn protect<T: Target>(self, call: &mut ModelCall<'_, T>, succeeded: bool) {
        let Self::ProtectCode {
            address,
            size,
            protection,
            encoding,
            result,
            previous,
            requires,
            pages,
        } = self
        else {
            return;
        };
        if !requires.hold(call) {
            call.set_control(ModelControl::Unsupported);
            return;
        }
        // Whichever way it returns, the call states it: a kernel that reports
        // a failure apart from its result flags it.
        call.set_failed(!succeeded);
        if !succeeded {
            let returned = result.returned(false, call.ptr_size());
            match result.span(false) {
                Some(span) => call.return_value_in(returned, span),
                None => call.return_value(returned),
            }
            return;
        }
        let range = call.protection_range(address, size, pages);
        // A protection nobody knows may take away the access the code the
        // run executes next needs, or grant it: pages under it are pages the
        // run cannot place. One the encoding spells no access of is unmodeled.
        let installed = match call.count(protection) {
            Some(value) => u64::try_from(value)
                .ok()
                .and_then(|value| encoding.decode(value))
                .ok_or(ModelControl::Unsupported),
            None => Err(ModelControl::HandOff),
        };
        let report = match previous.map(|index| call.pointer(index)) {
            Some(None) => {
                call.set_control(ModelControl::Unsupported);
                return;
            }
            Some(Some(cell)) => Some(cell),
            None => None,
        };
        let ((base, len), installed) = match (range, installed) {
            (Ok(range), Ok(installed)) => (range, installed),
            (Err(control), _) | (_, Err(control)) => {
                call.set_control(control);
                return;
            }
        };
        let Some(held) = call.protect_code(base, len, installed) else {
            return;
        };
        if let Some(cell) = address.cell(call) {
            call.write_address(cell, base);
        }
        if let Some(cell) = size.cell(call) {
            call.write_count(cell, u64::try_from(len).unwrap_or(u64::MAX));
        }
        if let Some(cell) = report {
            match (held, call.access.byte_order()) {
                (Some(held), Some(order)) => {
                    let value = u32::try_from(encoding.encode(held)).unwrap_or(u32::MAX);
                    let bytes = match order {
                        Endianness::Little => value.to_le_bytes(),
                        Endianness::Big => value.to_be_bytes(),
                    };
                    call.write(cell, &bytes);
                }
                _ => call.write_unknown(cell, 4),
            }
        }
        call.return_value(result.returned(true, call.ptr_size()));
    }
}

impl<T: Target> ModelCall<'_, T> {
    /// Reads the protection extent, rounding to exact pages when the
    /// physical address is known.
    ///
    /// An extent the run cannot place - at an address nobody can name or one
    /// it only names ([`Address::is_named`]), which may be any storage, of a
    /// length nobody knows, or on pages it cannot say where they start - is
    /// [`ModelControl::HandOff`]: the change may reach the code it executes
    /// next. An empty, wrapping or overflowing extent, or pages of no exact
    /// power-of-two size, are [`ModelControl::Unsupported`].
    fn protection_range(
        &mut self,
        address: Operand,
        size: Operand,
        pages: Option<Pages>,
    ) -> Result<(Address, usize), ModelControl> {
        let invalid = ModelControl::Unsupported;
        let base = address
            .address(self)
            .filter(|base| !base.is_named())
            .ok_or(ModelControl::HandOff)?;
        let len = size
            .count(self)
            .or_else(|| {
                let Operand::Argument(index) = size else {
                    return None;
                };
                let value = self.argument(index)?.address()?;
                self.access.physical_address_bits(value).map(u128::from)
            })
            .ok_or(ModelControl::HandOff)?;
        let len = usize::try_from(len).map_err(|_| invalid)?;
        let Some(pages) = pages else {
            return Ok((base, len));
        };
        if !pages.exact || !pages.size.is_power_of_two() || len == 0 {
            return Err(invalid);
        }
        let physical = self
            .access
            .physical_address_bits(base)
            .ok_or(ModelControl::HandOff)?;
        let rounded = || {
            let mask = pages.size.checked_sub(1)?;
            let below = physical & mask;
            let base = base.moved(i64::try_from(below).ok()?.checked_neg()?, self.ptr_size())?;
            let len = u64::try_from(len)
                .ok()?
                .checked_add(below)?
                .checked_add(mask)?
                & !mask;
            let len = usize::try_from(len).ok()?;
            let physical_end = u128::from(physical & !mask).checked_add(len as u128)?;
            let address_limit =
                u128::from(self.ptr_size().mask_unsigned(u64::MAX)).checked_add(1)?;
            (physical_end <= address_limit && base.linear_prefix_len(len) == len)
                .then_some((base, len))
        };
        rounded().ok_or(invalid)
    }
    /// Reads a native byte count; `None` for one the run does not know or the
    /// target cannot hold. A count longer than a model writes byte by byte
    /// ([`ModelCall::writes_exactly`]) is the count still: the write makes
    /// its destination's bytes unknown, where it is placed and judged.
    fn checked_size(&mut self, index: usize) -> Option<usize> {
        usize::try_from(self.count(index)?).ok()
    }
    /// Records the destination returned on every modeled normal return, and
    /// returns it where it is exact.
    ///
    /// Unknown source bytes or sizes affect memory knowledge independently of
    /// this pointer. A destination under one root at an offset nobody knows
    /// ([`Value::Within`]) is returned as it is; any other missing destination
    /// establishes no return value.
    fn returned_destination(&mut self) -> Option<Pointer> {
        let Some(destination) = self.pointer(0) else {
            if let Some(within @ Value::Within { .. }) = self.argument(0).cloned() {
                self.return_value(within);
            }
            return None;
        };
        self.return_value(Value::Addr(destination.address()));
        Some(destination)
    }
    /// Copies source bytes as observed before the self, including unknown bytes.
    ///
    /// Snapshot semantics implement `memmove` and every defined `memcpy` self.
    /// Overlapping `memcpy` arguments have no defined C result; this model does
    /// not use that case to infer a forward-copy result.
    fn copy_arguments(&mut self) {
        let destination = self.returned_destination();
        let Some(len) = self.checked_size(2) else {
            self.clobber_through(0, None);
            return;
        };
        if len == 0 {
            return;
        }
        let Some(dest) = destination else {
            self.clobber_through(0, Some(len));
            return;
        };
        self.copy(dest, 1, len);
    }
    /// Fills the destination, retaining its normal return when size or bytes are unknown.
    fn fill_arguments(&mut self) {
        let destination = self.returned_destination();
        let Some(len) = self.checked_size(2) else {
            self.clobber_through(0, None);
            return;
        };
        if len == 0 {
            return;
        }
        let Some(dest) = destination else {
            self.clobber_through(0, Some(len));
            return;
        };
        match self.integer(1) {
            Some(byte) => self.fill(dest, byte.to_le_bytes()[0], len),
            None => self.write_unknown(dest, len),
        }
    }
    /// Checks the first unit a normal string-copy return must write, then
    /// forgets the unknown tail: the rest of the object the destination
    /// points into ([`ModelCall::forget_from`]).
    fn unknown_string(&mut self, destination: Pointer, unit: StringUnit) {
        self.through(Through {
            reads: None,
            writes: destination.object(),
            storing: None,
        });
        if self
            .access
            .preflight_block_write(
                self.state.memory_mut(),
                &Value::<T>::Addr(destination.address()),
                unit.bytes(),
                1,
                Some(false),
                false,
            )
            .is_err()
        {
            return;
        }
        self.forget_from(destination, false);
    }
    /// Copies or appends a string of `unit`s as a routine bounded by `bound`
    /// does ([`StringBound`]), and returns what `result` names
    /// ([`StringResult`]).
    ///
    /// An append's offset comes from a scan without retained storage. A
    /// source nobody knows, or a bound nobody knows, forgets what the call
    /// may write: the bound's units where it is known, and from where the
    /// call writes to the end of the destination's object where it is not
    /// ([`ModelCall::forget_from`]).
    fn copy_string(
        &mut self,
        unit: StringUnit,
        bound: Option<StringBound>,
        result: StringResult,
        append: bool,
    ) {
        let Some(dest) = self.returned_destination() else {
            self.clobber_through(0, None);
            return;
        };
        if result != StringResult::Destination {
            // What the routine returns is stated once it is known.
            self.return_value(Value::Unknown);
        }
        let width = unit.bytes();
        let limit = self.access.string_limit();
        let count = bound.map(|bound| {
            self.count(usize::from(bound.argument()))
                .and_then(|count| usize::try_from(count).ok())
        });
        let Some(count) = count.map_or(Some(None), |count| count.map(Some)) else {
            self.forget_from(dest, false);
            return;
        };
        let moved = |pointer: Pointer, units: usize, ptr_size: PointerSize| {
            unit.span(units)
                .and_then(|bytes| i64::try_from(bytes).ok())
                .and_then(|bytes| pointer.moved(bytes, ptr_size))
        };
        // Where the copy starts, and the units before it an append keeps.
        let (at, kept) = if append {
            let existing = match (bound, count) {
                // `strlcat` reads at most its bound's units of the
                // destination: where none of them ends it, it appends
                // nothing and returns the bound and the source's length.
                (Some(StringBound::Totals(_)), Some(count)) => {
                    match self.read_bounded_string(dest, unit, count) {
                        Some((bytes, true)) => Some(unit.units_in(bytes.len())),
                        Some((_, false)) => {
                            let length = self
                                .pointer(1)
                                .and_then(|src| self.string_length(src, unit, limit));
                            if result == StringResult::Length {
                                self.return_length(
                                    length.map(|length| count.saturating_add(length)),
                                );
                            }
                            return;
                        }
                        None => None,
                    }
                }
                _ => self.string_length(dest, unit, limit),
            };
            let Some(existing) = existing else {
                self.forget_from(dest, false);
                return;
            };
            let Some(at) = moved(dest, existing, self.ptr_size()) else {
                self.state.memory_mut().refuse(MemoryRefusal::AddressRange);
                self.trace.taint();
                return;
            };
            (at, existing)
        } else {
            (dest, 0)
        };
        // The units of the source it copies, how many it writes after them
        // as terminators, and the length it returns as `strlcpy` and
        // `strlcat` do.
        let copied = match self.pointer(1) {
            None => None,
            Some(src) => match (bound, count) {
                (None, _) => self
                    .read_string(src, unit, limit)
                    .map(|string| (string, 1, None)),
                (Some(StringBound::Pads(_)), Some(count)) => self
                    .read_bounded_string(src, unit, count)
                    .map(|(string, _)| {
                        let pads = count.saturating_sub(unit.units_in(string.len()));
                        (string, pads, None)
                    }),
                (Some(StringBound::Appends(_)), Some(count)) => self
                    .read_bounded_string(src, unit, count)
                    .map(|(string, _)| (string, 1, None)),
                (Some(StringBound::Terminates(_) | StringBound::Totals(_)), Some(count)) => {
                    self.read_string(src, unit, limit).map(|mut string| {
                        let length = unit.units_in(string.len());
                        let room = count.saturating_sub(kept).saturating_sub(1);
                        string.truncate(room.min(length).saturating_mul(width));
                        let terminators = usize::from(count > kept);
                        (string, terminators, Some(kept.saturating_add(length)))
                    })
                }
                (Some(_), None) => None,
            },
        };
        let Some((mut string, terminators, length)) = copied else {
            // What it writes nobody knows: its bound's units where the bound
            // is known, all of the destination from `at` where it is not.
            match (bound, count) {
                (Some(StringBound::Pads(_) | StringBound::Terminates(_)), Some(count)) => {
                    if let Some(bytes) = unit.span(count) {
                        self.write_unknown(at, bytes);
                    }
                }
                (Some(StringBound::Appends(_)), Some(count)) => {
                    if let Some(bytes) = unit.span(count.saturating_add(1)) {
                        self.write_unknown(at, bytes);
                    }
                }
                (Some(StringBound::Totals(_)), Some(count)) => {
                    if let Some(bytes) = unit.span(count.saturating_sub(kept)) {
                        self.write_unknown(at, bytes);
                    }
                }
                _ => self.unknown_string(at, unit),
            }
            return;
        };
        let written = unit.units_in(string.len());
        string.resize(
            string
                .len()
                .saturating_add(terminators.saturating_mul(width)),
            0,
        );
        self.write(at, &string);
        match result {
            StringResult::Destination => {}
            // The terminator it wrote, or past its bound where it wrote none.
            StringResult::End => {
                if let Some(end) = moved(at, written, self.ptr_size()) {
                    self.return_value(Value::Addr(end.address()));
                }
            }
            StringResult::Length => {
                self.return_length(length.or_else(|| Some(kept.saturating_add(written))))
            }
        }
    }

    /// Says the call returns `length` units, where it is known.
    fn return_length(&mut self, length: Option<usize>) {
        if let Some(length) = length.and_then(|length| i64::try_from(length).ok()) {
            self.return_value(Value::Const(ConstValue::native(self.ptr_size(), length)));
        }
    }

    /// Copies bytes up to and including the first equal to the byte argument
    /// `stop` holds, at most the count argument `bound` holds, and returns
    /// the byte past it in the destination or null where it is not among
    /// them (`memccpy`). A count, a stop byte or source bytes nobody knows
    /// forget what it may write, and what it returns.
    fn copy_until(&mut self, stop: usize, bound: usize) {
        let Some(dest) = self.pointer(0) else {
            self.clobber_through(0, None);
            return;
        };
        let count = self
            .count(bound)
            .and_then(|count| usize::try_from(count).ok());
        let Some(count) = count else {
            self.forget_from(dest, false);
            return;
        };
        let byte = self.integer(stop).map(|value| value.to_le_bytes()[0]);
        let read = match (self.pointer(1), byte) {
            (Some(src), Some(byte)) => self
                .read_through(src, byte, count)
                .map(|bytes| (bytes, byte)),
            _ => None,
        };
        let Some((bytes, byte)) = read else {
            self.write_unknown(dest, count);
            return;
        };
        let found = bytes
            .last()
            .filter(|last| **last == byte)
            .map(|_| bytes.len());
        self.write(dest, &bytes);
        let returned = match found {
            Some(past) => i64::try_from(past)
                .ok()
                .and_then(|past| dest.moved(past, self.ptr_size()))
                .map(|past| Value::Addr(past.address())),
            None => Some(Value::Const(ConstValue::native(self.ptr_size(), 0))),
        };
        if let Some(returned) = returned {
            self.return_value(returned);
        }
    }
}

/// Windows-1252 (CP1252) Unicode mapping for bytes `0x80..=0x9F`.
const CP1252_HIGH: [u16; 32] = [
    0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039,
    0x0152, 0x008D, 0x017D, 0x008F, 0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
    0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
];

/// Decodes a single Windows-1252 byte to its Unicode scalar value.
fn cp1252_to_char(byte: u8) -> char {
    if (0x80..=0x9F).contains(&byte) {
        let index = usize::from(byte.saturating_sub(0x80));
        let code = CP1252_HIGH.get(index).copied().unwrap_or(u16::from(byte));
        char::from_u32(u32::from(code)).unwrap_or(char::REPLACEMENT_CHARACTER)
    } else {
        char::from(byte)
    }
}

/// Encodes a Unicode scalar value to its Windows-1252 byte, if representable.
fn cp1252_from_char(ch: char) -> Option<u8> {
    let code = u32::from(ch);
    if code <= 0x7F || (0xA0..=0xFF).contains(&code) {
        return u8::try_from(code).ok();
    }
    let code16 = u16::try_from(code).ok()?;
    for (idx, &entry) in CP1252_HIGH.iter().enumerate() {
        if entry == code16 {
            return u8::try_from(idx.saturating_add(0x80)).ok();
        }
    }
    None
}

/// Decodes a byte buffer into a UTF-8 `String` under `encoding`.
fn decode_bytes_with_encoding(bytes: &[u8], encoding: TextEncoding) -> Option<String> {
    match encoding {
        TextEncoding::Windows1252 | TextEncoding::AutoItFlag => {
            Some(bytes.iter().copied().map(cp1252_to_char).collect())
        }
        TextEncoding::Latin1 => Some(bytes.iter().copied().map(char::from).collect()),
        TextEncoding::Utf8 => Some(String::from_utf8_lossy(bytes).into_owned()),
        TextEncoding::Utf16Le => {
            let mut units = Vec::with_capacity(bytes.len() / 2);
            for &[lo, hi] in bytes.as_chunks::<2>().0 {
                units.push(u16::from_le_bytes([lo, hi]));
            }
            Some(String::from_utf16_lossy(&units))
        }
        TextEncoding::Utf16Be => {
            let mut units = Vec::with_capacity(bytes.len() / 2);
            for &[hi, lo] in bytes.as_chunks::<2>().0 {
                units.push(u16::from_be_bytes([hi, lo]));
            }
            Some(String::from_utf16_lossy(&units))
        }
    }
}

/// Encodes a UTF-8 string into bytes under `encoding`.
fn encode_string_with_encoding(text: &str, encoding: TextEncoding) -> Vec<u8> {
    match encoding {
        TextEncoding::Windows1252 | TextEncoding::AutoItFlag => text
            .chars()
            .map(|ch| cp1252_from_char(ch).unwrap_or(b'?'))
            .collect(),
        TextEncoding::Latin1 => text
            .chars()
            .map(|ch| u8::try_from(u32::from(ch)).unwrap_or(b'?'))
            .collect(),
        TextEncoding::Utf8 => text.as_bytes().to_vec(),
        TextEncoding::Utf16Le => {
            let mut out = Vec::with_capacity(text.len().saturating_mul(2));
            for unit in text.encode_utf16() {
                out.extend_from_slice(&unit.to_le_bytes());
            }
            out
        }
        TextEncoding::Utf16Be => {
            let mut out = Vec::with_capacity(text.len().saturating_mul(2));
            for unit in text.encode_utf16() {
                out.extend_from_slice(&unit.to_be_bytes());
            }
            out
        }
    }
}

/// Resolves an optional encoding flag override (1=CP1252, 2=UTF16LE, 3=UTF16BE, 4=UTF8).
fn encoding_from_flag(default: TextEncoding, flag: Option<i64>) -> Option<TextEncoding> {
    match flag {
        None => Some(default),
        Some(1) => Some(TextEncoding::Windows1252),
        Some(2) => Some(TextEncoding::Utf16Le),
        Some(3) => Some(TextEncoding::Utf16Be),
        Some(4) => Some(TextEncoding::Utf8),
        Some(_) => None,
    }
}

/// Decodes a single ASCII hex digit into its nibble (`0..=15`).
const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte.saturating_sub(b'0')),
        b'a'..=b'f' => Some(byte.saturating_sub(b'a').saturating_add(10)),
        b'A'..=b'F' => Some(byte.saturating_sub(b'A').saturating_add(10)),
        _ => None,
    }
}

/// Decodes a hexadecimal string (with optional `0x`/`0X` prefix) into bytes.
fn decode_hex(text: &str) -> Option<Vec<u8>> {
    let trimmed = text.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let bytes = hex.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &[hi, lo] in bytes.as_chunks::<2>().0 {
        let hi_v = hex_nibble(hi)?;
        let lo_v = hex_nibble(lo)?;
        out.push((hi_v << 4) | lo_v);
    }
    Some(out)
}

/// Encodes raw bytes as hexadecimal text.
fn encode_hex(bytes: &[u8], uppercase: bool) -> String {
    let digits: &[u8; 16] = if uppercase {
        b"0123456789ABCDEF"
    } else {
        b"0123456789abcdef"
    };
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &byte in bytes {
        let hi = usize::from(byte >> 4);
        let lo = usize::from(byte & 0x0F);
        if let Some(&c) = digits.get(hi) {
            out.push(char::from(c));
        }
        if let Some(&c) = digits.get(lo) {
            out.push(char::from(c));
        }
    }
    out
}

/// Decodes standard RFC 4648 Base64 text (ignoring ASCII whitespace) into bytes.
fn decode_base64(text: &str) -> Option<Vec<u8>> {
    const fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b.saturating_sub(b'A')),
            b'a'..=b'z' => Some(b.saturating_sub(b'a').saturating_add(26)),
            b'0'..=b'9' => Some(b.saturating_sub(b'0').saturating_add(52)),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let cleaned: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if cleaned.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity(cleaned.len().saturating_mul(3) / 4);
    let mut i = 0usize;
    while i < cleaned.len() {
        let rem = cleaned.len().saturating_sub(i);
        if rem < 2 {
            return None;
        }
        let b0 = *cleaned.get(i)?;
        let b1 = *cleaned.get(i.saturating_add(1))?;
        let b2 = cleaned.get(i.saturating_add(2)).copied().unwrap_or(b'=');
        let b3 = cleaned.get(i.saturating_add(3)).copied().unwrap_or(b'=');
        let v0 = val(b0)?;
        let v1 = val(b1)?;
        out.push((v0 << 2) | (v1 >> 4));
        if b2 != b'=' {
            let v2 = val(b2)?;
            out.push((v1 << 4) | (v2 >> 2));
            if b3 != b'=' {
                let v3 = val(b3)?;
                out.push((v2 << 6) | v3);
            }
        }
        i = i.saturating_add(4);
    }
    Some(out)
}

/// Encodes raw bytes as standard RFC 4648 Base64 text.
fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3).saturating_mul(4));
    for chunk in bytes.chunks(3) {
        let b0 = chunk.first().copied().unwrap_or(0);
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        let idx0 = usize::try_from((n >> 18) & 0x3F).unwrap_or(0);
        let idx1 = usize::try_from((n >> 12) & 0x3F).unwrap_or(0);
        let idx2 = usize::try_from((n >> 6) & 0x3F).unwrap_or(0);
        let idx3 = usize::try_from(n & 0x3F).unwrap_or(0);
        if let Some(&c) = TABLE.get(idx0) {
            out.push(char::from(c));
        }
        if let Some(&c) = TABLE.get(idx1) {
            out.push(char::from(c));
        }
        if chunk.len() > 1 {
            if let Some(&c) = TABLE.get(idx2) {
                out.push(char::from(c));
            }
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            if let Some(&c) = TABLE.get(idx3) {
                out.push(char::from(c));
            }
        } else {
            out.push('=');
        }
    }
    out
}

/// Executes a pure [`Computation`] library model on known constant arguments.
///
/// When any required argument is unknown or outside supported bounds, leaves
/// the call's return value unset (unknown) without mutating memory.
fn execute_computation<T: Target>(computation: Computation, call: &mut ModelCall<'_, T>) {
    match computation {
        Computation::StringHash { .. } => {
            if let Some(text) = call.string_arg(0)
                && let Some(hash) = computation.string_hash(text.as_ref())
            {
                call.return_value(Value::Const(ConstValue::I32(hash.cast_signed())));
            }
        }
        Computation::StringEquals { .. } => {
            if let (Some(left), Some(right)) = (call.string_arg(0), call.string_arg(1)) {
                call.return_value(Value::Const(ConstValue::I32(i32::from(left == right))));
            }
        }
        Computation::StringCompare { case_sensitive } => {
            if let (Some(left), Some(right)) =
                (call.coerced_string_arg(0), call.coerced_string_arg(1))
            {
                let sensitive = if call.argument_count() > 2 {
                    let Some(flag) = call.integer_coerced(2, true) else {
                        return;
                    };
                    flag != 0
                } else {
                    case_sensitive
                };
                let ord = if sensitive {
                    left.as_ref().cmp(right.as_ref())
                } else {
                    left.to_ascii_lowercase().cmp(&right.to_ascii_lowercase())
                };
                let cmp = match ord {
                    Ordering::Less => -1i64,
                    Ordering::Equal => 0i64,
                    Ordering::Greater => 1i64,
                };
                call.return_value(Value::Const(ConstValue::I64(cmp)));
            }
        }
        Computation::StringConcat => {
            let count = call.argument_count();
            let limit = call.buffer_limit();
            let mut out = String::new();
            for idx in 0..count {
                let Some(part) = call.coerced_string_arg(idx) else {
                    return;
                };
                if out.len().saturating_add(part.len()) > limit {
                    let demand = out.len().saturating_add(part.len());
                    call.set_control(ModelControl::Exhausted(
                        crate::analysis::budget::Exhaustion {
                            budget: crate::analysis::budget::Budget::ExecutionBufferBytes,
                            limit,
                            demand,
                        },
                    ));
                    return;
                }
                out.push_str(part.as_ref());
            }
            call.return_string(out);
        }
        Computation::StringLength { unit } => {
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            let len = match unit {
                StringUnit::Byte => text.len(),
                StringUnit::Wide16 => text.encode_utf16().count(),
                StringUnit::Wide32 => text.chars().count(),
            };
            if let Ok(len) = i64::try_from(len) {
                call.return_value(Value::Const(ConstValue::I64(len)));
            }
        }
        Computation::StringSlice { index_base, kind } => {
            execute_string_slice(call, index_base, kind);
        }
        Computation::StringReverse => {
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            let reversed: String = text.chars().rev().collect();
            call.return_string(reversed);
        }
        Computation::StringCase { upper } => {
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            let converted = if upper {
                text.to_uppercase()
            } else {
                text.to_lowercase()
            };
            call.return_string(converted);
        }
        Computation::StringReplace { case_sensitive } => {
            execute_string_replace(call, case_sensitive);
        }
        Computation::StringFind {
            index_base,
            case_sensitive,
        } => {
            execute_string_find(call, index_base, case_sensitive);
        }
        Computation::StringTrim { kind } => {
            execute_string_trim(call, kind);
        }
        Computation::StringSplit { count_header } => {
            execute_string_split(call, count_header);
        }
        Computation::CharFromCode { encoding } => {
            let Some(code) = call.integer_coerced(0, true) else {
                return;
            };
            let out = match encoding {
                TextEncoding::Windows1252 | TextEncoding::AutoItFlag => {
                    let byte = code.to_le_bytes().first().copied().unwrap_or(0);
                    if byte == 0 {
                        String::new()
                    } else {
                        cp1252_to_char(byte).to_string()
                    }
                }
                TextEncoding::Latin1 => {
                    let byte = code.to_le_bytes().first().copied().unwrap_or(0);
                    if byte == 0 {
                        String::new()
                    } else {
                        char::from(byte).to_string()
                    }
                }
                TextEncoding::Utf8 | TextEncoding::Utf16Le | TextEncoding::Utf16Be => {
                    let unit = u32::try_from(code & 0x10_FFFF).ok();
                    match unit.and_then(char::from_u32) {
                        Some('\0') | None => String::new(),
                        Some(ch) => ch.to_string(),
                    }
                }
            };
            call.return_string(out);
        }
        Computation::CodeFromChar { encoding } => {
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            let code = match text.chars().next() {
                None => 0i64,
                Some(ch) => match encoding {
                    TextEncoding::Windows1252 | TextEncoding::AutoItFlag => {
                        i64::from(cp1252_from_char(ch).unwrap_or(b'?'))
                    }
                    TextEncoding::Latin1 => i64::from(u8::try_from(u32::from(ch)).unwrap_or(b'?')),
                    TextEncoding::Utf8 | TextEncoding::Utf16Le | TextEncoding::Utf16Be => {
                        i64::from(u32::from(ch))
                    }
                },
            };
            call.return_value(Value::Const(ConstValue::I64(code)));
        }
        Computation::IntToRadix { radix, uppercase } => {
            if radix != 16 {
                return;
            }
            let Some(val) = call.integer_coerced(0, true) else {
                return;
            };
            let explicit_len = if call.argument_count() > 1 {
                let Some(len) = call.integer_coerced(1, true) else {
                    return;
                };
                usize::try_from(len.clamp(0, 16)).ok()
            } else {
                None
            };
            let bits = val.cast_unsigned();
            let width =
                explicit_len.unwrap_or_else(|| if i32::try_from(val).is_ok() { 8 } else { 16 });
            let full = if uppercase {
                format!("{bits:016X}")
            } else {
                format!("{bits:016x}")
            };
            let start = full.len().saturating_sub(width);
            if let Some(slice) = full.get(start..) {
                call.return_string(slice.to_string());
            }
        }
        Computation::RadixToInt { radix } => {
            if !matches!(radix, 2..=36) {
                return;
            }
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            let trimmed = text.trim();
            let stripped = if radix == 16 {
                trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                    .unwrap_or(trimmed)
            } else {
                trimmed
            };
            if let Ok(parsed) = u64::from_str_radix(stripped, u32::from(radix)) {
                call.return_value(Value::Const(ConstValue::I64(parsed.cast_signed())));
            }
        }
        Computation::ToString => {
            if let Some(text) = call.coerced_string_arg(0) {
                call.return_string(text.into_owned());
            }
        }
        Computation::ToInt => {
            if let Some(val) = call.integer_coerced(0, true) {
                call.return_value(Value::Const(ConstValue::I64(val)));
            }
        }
        Computation::BytesFromValue => {
            if let Some(bytes) = call.bytes_arg(0) {
                call.return_bytes(bytes.to_vec());
                return;
            }
            let Some(arg) = call.argument(0) else {
                return;
            };
            if let Some(text) = call.resolve_string_value(arg) {
                let bytes =
                    if text.trim_start().starts_with("0x") || text.trim_start().starts_with("0X") {
                        let Some(decoded) = decode_hex(text.as_ref()) else {
                            return;
                        };
                        decoded
                    } else {
                        text.as_bytes().to_vec()
                    };
                call.return_bytes(bytes);
                return;
            }
            if let Some(int) = arg.integer() {
                if let Ok(v32) = i32::try_from(int) {
                    call.return_bytes(v32.to_le_bytes().to_vec());
                } else {
                    call.return_bytes(int.to_le_bytes().to_vec());
                }
            }
        }
        Computation::BytesLength => {
            let len = if let Some(bytes) = call.bytes_arg(0) {
                bytes.len()
            } else if let Some(text) = call.coerced_string_arg(0) {
                text.len()
            } else {
                return;
            };
            if let Ok(len) = i64::try_from(len) {
                call.return_value(Value::Const(ConstValue::I64(len)));
            }
        }
        Computation::BytesSlice { index_base } => {
            let owned_bytes;
            let bytes: &[u8] = if let Some(b) = call.bytes_arg(0) {
                b
            } else if let Some(text) = call.coerced_string_arg(0) {
                owned_bytes = text.as_bytes().to_vec();
                &owned_bytes
            } else {
                return;
            };
            let Some(raw_start) = call.integer_coerced(1, true) else {
                return;
            };
            let base = i64::from(index_base);
            if raw_start < base {
                call.return_bytes(Vec::new());
                return;
            }
            let start = usize::try_from(raw_start.saturating_sub(base)).unwrap_or(usize::MAX);
            if start >= bytes.len() {
                call.return_bytes(Vec::new());
                return;
            }
            let end = if call.argument_count() > 2 {
                let Some(count) = call.integer_coerced(2, true) else {
                    return;
                };
                if count < 0 {
                    bytes.len()
                } else {
                    start
                        .saturating_add(usize::try_from(count).unwrap_or(usize::MAX))
                        .min(bytes.len())
                }
            } else {
                bytes.len()
            };
            if let Some(slice) = bytes.get(start..end) {
                call.return_bytes(slice.to_vec());
            }
        }
        Computation::BytesToString { encoding } => {
            let flag = if call.argument_count() > 1 {
                let Some(f) = call.integer_coerced(1, true) else {
                    return;
                };
                Some(f)
            } else {
                None
            };
            let Some(effective) = encoding_from_flag(encoding, flag) else {
                return;
            };
            let owned_bytes;
            let bytes: &[u8] = if let Some(b) = call.bytes_arg(0) {
                b
            } else if let Some(text) = call.coerced_string_arg(0) {
                owned_bytes = text.as_bytes().to_vec();
                &owned_bytes
            } else {
                return;
            };
            if let Some(decoded) = decode_bytes_with_encoding(bytes, effective) {
                call.return_string(decoded);
            }
        }
        Computation::StringToBytes { encoding } => {
            let flag = if call.argument_count() > 1 {
                let Some(f) = call.integer_coerced(1, true) else {
                    return;
                };
                Some(f)
            } else {
                None
            };
            let Some(effective) = encoding_from_flag(encoding, flag) else {
                return;
            };
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            call.return_bytes(encode_string_with_encoding(text.as_ref(), effective));
        }
        Computation::HexDecode => {
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            if let Some(bytes) = decode_hex(text.as_ref()) {
                call.return_bytes(bytes);
            }
        }
        Computation::HexEncode { uppercase } => {
            let Some(bytes) = call.bytes_arg(0) else {
                return;
            };
            call.return_string(encode_hex(bytes, uppercase));
        }
        Computation::Base64Decode => {
            let Some(text) = call.coerced_string_arg(0) else {
                return;
            };
            if let Some(bytes) = decode_base64(text.as_ref()) {
                call.return_bytes(bytes);
            }
        }
        Computation::Base64Encode => {
            let owned;
            let bytes: &[u8] = if let Some(b) = call.bytes_arg(0) {
                b
            } else if let Some(text) = call.coerced_string_arg(0) {
                owned = text.as_bytes().to_vec();
                &owned
            } else {
                return;
            };
            call.return_string(encode_base64(bytes));
        }
        Computation::Mod => {
            if let (Some(a), Some(b)) =
                (call.integer_coerced(0, true), call.integer_coerced(1, true))
            {
                if let Some(rem) = a.checked_rem(b) {
                    call.return_value(Value::Const(ConstValue::I64(rem)));
                } else if b == -1 {
                    call.return_value(Value::Const(ConstValue::I64(0)));
                }
            } else if let (Some(a), Some(b)) =
                (call.float_coerced(0, true), call.float_coerced(1, true))
                && b != 0.0
            {
                let r = a % b;
                if r.is_finite() {
                    call.return_value(Value::Const(ConstValue::Float(FloatBits::from(r))));
                }
            }
        }
        Computation::BitOp32 { kind } => {
            execute_bitop32(call, kind);
        }
        Computation::MathUnary { kind } => {
            execute_math_unary(call, kind);
        }
        Computation::Predicate { kind } => {
            execute_predicate(call, kind);
        }
    }
}

/// Evaluates [`Computation::StringSlice`].
fn execute_string_slice<T: Target>(call: &mut ModelCall<'_, T>, index_base: u8, kind: SliceKind) {
    let Some(text) = call.coerced_string_arg(0) else {
        return;
    };
    let chars: Vec<char> = text.chars().collect();
    let result: String = match kind {
        SliceKind::Mid => {
            let Some(raw_start) = call.integer_coerced(1, true) else {
                return;
            };
            let base = i64::from(index_base);
            if raw_start < base {
                String::new()
            } else {
                let start = usize::try_from(raw_start.saturating_sub(base)).unwrap_or(usize::MAX);
                if start >= chars.len() {
                    String::new()
                } else {
                    let end = if call.argument_count() > 2 {
                        let Some(count) = call.integer_coerced(2, true) else {
                            return;
                        };
                        if count < 0 {
                            chars.len()
                        } else {
                            start
                                .saturating_add(usize::try_from(count).unwrap_or(usize::MAX))
                                .min(chars.len())
                        }
                    } else {
                        chars.len()
                    };
                    chars
                        .get(start..end)
                        .map(|slice| slice.iter().collect())
                        .unwrap_or_default()
                }
            }
        }
        SliceKind::Left => {
            let Some(n) = call.integer_coerced(1, true) else {
                return;
            };
            let take = usize::try_from(n.max(0))
                .unwrap_or(usize::MAX)
                .min(chars.len());
            chars
                .get(..take)
                .map(|slice| slice.iter().collect())
                .unwrap_or_default()
        }
        SliceKind::Right => {
            let Some(n) = call.integer_coerced(1, true) else {
                return;
            };
            let take = usize::try_from(n.max(0))
                .unwrap_or(usize::MAX)
                .min(chars.len());
            let start = chars.len().saturating_sub(take);
            chars
                .get(start..)
                .map(|slice| slice.iter().collect())
                .unwrap_or_default()
        }
        SliceKind::TrimLeft => {
            let Some(n) = call.integer_coerced(1, true) else {
                return;
            };
            let skip = usize::try_from(n.max(0))
                .unwrap_or(usize::MAX)
                .min(chars.len());
            chars
                .get(skip..)
                .map(|slice| slice.iter().collect())
                .unwrap_or_default()
        }
        SliceKind::TrimRight => {
            let Some(n) = call.integer_coerced(1, true) else {
                return;
            };
            let drop_n = usize::try_from(n.max(0))
                .unwrap_or(usize::MAX)
                .min(chars.len());
            let keep = chars.len().saturating_sub(drop_n);
            chars
                .get(..keep)
                .map(|slice| slice.iter().collect())
                .unwrap_or_default()
        }
        SliceKind::Range => {
            let Some(raw_start) = call.integer_coerced(1, true) else {
                return;
            };
            let base = i64::from(index_base);
            let start = usize::try_from(raw_start.saturating_sub(base).max(0))
                .unwrap_or(usize::MAX)
                .min(chars.len());
            let end = if call.argument_count() > 2 {
                let Some(raw_end) = call.integer_coerced(2, true) else {
                    return;
                };
                usize::try_from(raw_end.saturating_sub(base).max(0))
                    .unwrap_or(usize::MAX)
                    .min(chars.len())
            } else {
                chars.len()
            };
            if start >= end {
                String::new()
            } else {
                chars
                    .get(start..end)
                    .map(|slice| slice.iter().collect())
                    .unwrap_or_default()
            }
        }
    };
    call.return_string(result);
}

/// Evaluates [`Computation::StringReplace`].
fn execute_string_replace<T: Target>(call: &mut ModelCall<'_, T>, default_case_sensitive: bool) {
    let (Some(text), Some(find), Some(repl)) = (
        call.coerced_string_arg(0),
        call.coerced_string_arg(1),
        call.coerced_string_arg(2),
    ) else {
        return;
    };
    let occurrence = if call.argument_count() > 3 {
        let Some(occ) = call.integer_coerced(3, true) else {
            return;
        };
        occ
    } else {
        0
    };
    let case_sensitive = if call.argument_count() > 4 {
        let Some(flag) = call.integer_coerced(4, true) else {
            return;
        };
        flag != 0
    } else {
        default_case_sensitive
    };
    if find.is_empty() {
        call.return_string(text.into_owned());
        return;
    }
    let result = if case_sensitive && occurrence == 0 {
        text.replace(find.as_ref(), repl.as_ref())
    } else if case_sensitive && occurrence > 0 {
        let limit = usize::try_from(occurrence).unwrap_or(usize::MAX);
        text.replacen(find.as_ref(), repl.as_ref(), limit)
    } else {
        // General case-insensitive or negative-occurrence replacement on char indices.
        let haystack: Vec<char> = text.chars().collect();
        let needle: Vec<char> = find.chars().collect();
        let cmp = |a: char, b: char| {
            if case_sensitive {
                a == b
            } else {
                a.eq_ignore_ascii_case(&b)
            }
        };
        let mut match_starts = Vec::new();
        let mut i = 0usize;
        while i.saturating_add(needle.len()) <= haystack.len() {
            let matched = haystack
                .get(i..i.saturating_add(needle.len()))
                .is_some_and(|window| window.iter().zip(needle.iter()).all(|(&a, &b)| cmp(a, b)));
            if matched {
                match_starts.push(i);
                i = i.saturating_add(needle.len());
            } else {
                i = i.saturating_add(1);
            }
        }
        let selected: Vec<usize> = if occurrence == 0 {
            match_starts
        } else if occurrence > 0 {
            let take = usize::try_from(occurrence).unwrap_or(usize::MAX);
            match_starts.into_iter().take(take).collect()
        } else {
            let take = usize::try_from(occurrence.saturating_neg()).unwrap_or(usize::MAX);
            let skip = match_starts.len().saturating_sub(take);
            match_starts.into_iter().skip(skip).collect()
        };
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;
        for start in selected {
            if let Some(prefix) = haystack.get(cursor..start) {
                for &ch in prefix {
                    out.push(ch);
                }
            }
            out.push_str(repl.as_ref());
            cursor = start.saturating_add(needle.len());
        }
        if let Some(tail) = haystack.get(cursor..) {
            for &ch in tail {
                out.push(ch);
            }
        }
        out
    };
    call.return_string(result);
}

/// Evaluates [`Computation::StringFind`].
fn execute_string_find<T: Target>(
    call: &mut ModelCall<'_, T>,
    index_base: u8,
    default_case_sensitive: bool,
) {
    let (Some(text), Some(needle)) = (call.coerced_string_arg(0), call.coerced_string_arg(1))
    else {
        return;
    };
    let case_sensitive = if call.argument_count() > 2 {
        let Some(flag) = call.integer_coerced(2, true) else {
            return;
        };
        flag != 0
    } else {
        default_case_sensitive
    };
    let occurrence = if call.argument_count() > 3 {
        let Some(occ) = call.integer_coerced(3, true) else {
            return;
        };
        occ
    } else {
        1
    };
    let start_arg = if call.argument_count() > 4 {
        let Some(st) = call.integer_coerced(4, true) else {
            return;
        };
        Some(st)
    } else {
        None
    };
    let miss = if index_base == 1 { 0i64 } else { -1i64 };
    if occurrence == 0 {
        call.return_value(Value::Const(ConstValue::I64(miss)));
        return;
    }
    let haystack: Vec<char> = text.chars().collect();
    let sub: Vec<char> = needle.chars().collect();
    if sub.is_empty() {
        call.return_value(Value::Const(ConstValue::I64(i64::from(index_base))));
        return;
    }
    let cmp = |a: char, b: char| {
        if case_sensitive {
            a == b
        } else {
            a.eq_ignore_ascii_case(&b)
        }
    };
    let base = i64::from(index_base);
    let mut matches = Vec::new();
    let max_i = haystack.len().saturating_sub(sub.len());
    if sub.len() <= haystack.len() {
        for i in 0..=max_i {
            if haystack
                .get(i..i.saturating_add(sub.len()))
                .is_some_and(|w| w.iter().zip(sub.iter()).all(|(&a, &b)| cmp(a, b)))
            {
                matches.push(i);
            }
        }
    }
    let found = if occurrence > 0 {
        let min_start = start_arg.map_or(0usize, |s| {
            usize::try_from(s.saturating_sub(base).max(0)).unwrap_or(usize::MAX)
        });
        let target = usize::try_from(occurrence.saturating_sub(1)).unwrap_or(usize::MAX);
        matches
            .into_iter()
            .filter(|&pos| pos >= min_start)
            .nth(target)
    } else {
        let max_start = start_arg.map_or(haystack.len(), |s| {
            usize::try_from(s.saturating_sub(base).max(0)).unwrap_or(usize::MAX)
        });
        let target =
            usize::try_from(occurrence.saturating_neg().saturating_sub(1)).unwrap_or(usize::MAX);
        matches
            .into_iter()
            .filter(|&pos| pos <= max_start)
            .rev()
            .nth(target)
    };
    let result = match found.and_then(|pos| i64::try_from(pos).ok()) {
        Some(pos) => pos.saturating_add(base),
        None => miss,
    };
    call.return_value(Value::Const(ConstValue::I64(result)));
}

/// Evaluates [`Computation::StringTrim`].
fn execute_string_trim<T: Target>(call: &mut ModelCall<'_, T>, kind: TrimKind) {
    let Some(text) = call.coerced_string_arg(0) else {
        return;
    };
    let result = match kind {
        TrimKind::Leading => text.trim_start().to_string(),
        TrimKind::Trailing => text.trim_end().to_string(),
        TrimKind::Both => text.trim().to_string(),
        TrimKind::StripCr => text.replace('\r', ""),
        TrimKind::WhitespaceFlags => {
            let flag = if call.argument_count() > 1 {
                let Some(f) = call.integer_coerced(1, true) else {
                    return;
                };
                f
            } else {
                3
            };
            if (flag & 8) != 0 {
                text.chars().filter(|ch| !ch.is_whitespace()).collect()
            } else {
                let mut slice: &str = text.as_ref();
                if (flag & 1) != 0 {
                    slice = slice.trim_start();
                }
                if (flag & 2) != 0 {
                    slice = slice.trim_end();
                }
                if (flag & 4) != 0 {
                    let mut out = String::with_capacity(slice.len());
                    let mut prev_space = false;
                    for ch in slice.chars() {
                        if ch.is_whitespace() {
                            if !prev_space {
                                out.push(' ');
                                prev_space = true;
                            }
                        } else {
                            out.push(ch);
                            prev_space = false;
                        }
                    }
                    out
                } else {
                    slice.to_string()
                }
            }
        }
    };
    call.return_string(result);
}

/// Evaluates [`Computation::StringSplit`].
fn execute_string_split<T: Target>(call: &mut ModelCall<'_, T>, default_count_header: bool) {
    let (Some(text), Some(delims)) = (call.coerced_string_arg(0), call.coerced_string_arg(1))
    else {
        return;
    };
    let flag = if call.argument_count() > 2 {
        let Some(f) = call.integer_coerced(2, true) else {
            return;
        };
        f
    } else {
        0
    };
    let entire_delim = (flag & 1) != 0;
    let include_count = default_count_header && (flag & 2) == 0;
    let parts: Vec<String> = if delims.is_empty() {
        text.chars().map(|c| c.to_string()).collect()
    } else if entire_delim {
        text.split(delims.as_ref()).map(str::to_string).collect()
    } else {
        let chars: Vec<char> = delims.chars().collect();
        text.split(|c| chars.contains(&c))
            .map(str::to_string)
            .collect()
    };
    let mut elements = Vec::with_capacity(parts.len().saturating_add(usize::from(include_count)));
    if include_count {
        let count = i64::try_from(parts.len()).unwrap_or(i64::MAX);
        elements.push(Value::Const(ConstValue::I64(count)));
    }
    for part in parts {
        elements.push(Value::Const(ConstValue::DecryptedString(
            part.into_boxed_str(),
        )));
    }
    if let Some(addr) = call.allocate_managed_array(elements) {
        call.return_value(Value::Addr(addr));
    }
}

/// Evaluates [`Computation::BitOp32`].
fn execute_bitop32<T: Target>(call: &mut ModelCall<'_, T>, kind: BitOp32Kind) {
    let to_i32 = |v: i64| {
        i32::from_le_bytes(
            v.to_le_bytes()
                .first_chunk::<4>()
                .copied()
                .unwrap_or([0; 4]),
        )
    };
    match kind {
        BitOp32Kind::Not => {
            if let Some(v) = call.integer_coerced(0, true) {
                call.return_value(Value::Const(ConstValue::I64(i64::from(!to_i32(v)))));
            }
        }
        BitOp32Kind::And | BitOp32Kind::Or | BitOp32Kind::Xor => {
            let count = call.argument_count();
            if count < 2 {
                return;
            }
            let Some(first) = call.integer_coerced(0, true) else {
                return;
            };
            let mut acc = to_i32(first);
            for idx in 1..count {
                let Some(next) = call.integer_coerced(idx, true) else {
                    return;
                };
                let v = to_i32(next);
                acc = match kind {
                    BitOp32Kind::And => acc & v,
                    BitOp32Kind::Or => acc | v,
                    BitOp32Kind::Xor => acc ^ v,
                    _ => acc,
                };
            }
            call.return_value(Value::Const(ConstValue::I64(i64::from(acc))));
        }
        BitOp32Kind::Shift => {
            let (Some(v), Some(shift)) =
                (call.integer_coerced(0, true), call.integer_coerced(1, true))
            else {
                return;
            };
            let val = to_i32(v);
            let res = if shift >= 0 {
                let n = u32::try_from(shift).unwrap_or(32);
                if n >= 32 {
                    if val < 0 { -1 } else { 0 }
                } else {
                    val >> n
                }
            } else {
                let n = u32::try_from(shift.saturating_neg()).unwrap_or(32);
                if n >= 32 { 0 } else { val.wrapping_shl(n) }
            };
            call.return_value(Value::Const(ConstValue::I64(i64::from(res))));
        }
        BitOp32Kind::Rotate => {
            let (Some(v), Some(shift)) =
                (call.integer_coerced(0, true), call.integer_coerced(1, true))
            else {
                return;
            };
            let width_mode = if call.argument_count() > 2 {
                let Some(size) = call.coerced_string_arg(2) else {
                    return;
                };
                match size.to_ascii_uppercase().as_str() {
                    "B" => 8u32,
                    "D" => 32u32,
                    "W" | "" => 16u32,
                    _ => return,
                }
            } else {
                16u32
            };
            let bits = to_i32(v).cast_unsigned();
            let amount = shift
                .unsigned_abs()
                .checked_rem(u64::from(width_mode))
                .and_then(|r| u32::try_from(r).ok())
                .unwrap_or(0);
            let res: i64 = match width_mode {
                8 => {
                    let b = bits.to_le_bytes().first().copied().unwrap_or(0);
                    let r = if shift >= 0 {
                        b.rotate_left(amount)
                    } else {
                        b.rotate_right(amount)
                    };
                    i64::from(r)
                }
                16 => {
                    let w = u16::from_le_bytes(
                        bits.to_le_bytes()
                            .first_chunk::<2>()
                            .copied()
                            .unwrap_or([0; 2]),
                    );
                    let r = if shift >= 0 {
                        w.rotate_left(amount)
                    } else {
                        w.rotate_right(amount)
                    };
                    i64::from(r)
                }
                _ => {
                    let r = if shift >= 0 {
                        bits.rotate_left(amount)
                    } else {
                        bits.rotate_right(amount)
                    };
                    i64::from(r.cast_signed())
                }
            };
            call.return_value(Value::Const(ConstValue::I64(res)));
        }
    }
}

/// Evaluates [`Computation::MathUnary`].
fn execute_math_unary<T: Target>(call: &mut ModelCall<'_, T>, kind: MathUnaryKind) {
    let Some(val) = call.float_coerced(0, true) else {
        return;
    };
    if !val.is_finite() {
        return;
    }
    match kind {
        MathUnaryKind::Abs => {
            if let Some(int) = call.integer(0)
                && let Some(abs) = int.checked_abs()
            {
                call.return_value(Value::Const(ConstValue::I64(abs)));
                return;
            }
            call.return_value(Value::Const(ConstValue::Float(FloatBits::from(val.abs()))));
        }
        MathUnaryKind::Floor => {
            #[allow(clippy::cast_possible_truncation)]
            call.return_value(Value::Const(ConstValue::I64(val.floor() as i64)));
        }
        MathUnaryKind::Ceiling => {
            #[allow(clippy::cast_possible_truncation)]
            call.return_value(Value::Const(ConstValue::I64(val.ceil() as i64)));
        }
        MathUnaryKind::Round => {
            let digits = if call.argument_count() > 1 {
                let Some(d) = call.integer_coerced(1, true) else {
                    return;
                };
                d
            } else {
                0
            };
            if digits == 0 {
                #[allow(clippy::cast_possible_truncation)]
                call.return_value(Value::Const(ConstValue::I64(val.round() as i64)));
            } else if let Ok(exp) = i32::try_from(digits.clamp(-15, 15)) {
                let factor = 10.0_f64.powi(exp);
                let rounded = (val * factor).round() / factor;
                if rounded.is_finite() {
                    call.return_value(Value::Const(ConstValue::Float(FloatBits::from(rounded))));
                }
            }
        }
    }
}

/// Evaluates [`Computation::Predicate`].
fn execute_predicate<T: Target>(call: &mut ModelCall<'_, T>, kind: ValuePredicate) {
    let Some(arg) = call.argument(0) else {
        return;
    };
    let result = match (kind, arg) {
        (ValuePredicate::IsArray, Value::Addr(_)) => call.managed_array_elements(0).is_some(),
        (ValuePredicate::IsArray, Value::Const(_)) => false,
        (ValuePredicate::IsString, Value::Const(c)) => {
            matches!(c, ConstValue::String(_) | ConstValue::DecryptedString(_))
        }
        (ValuePredicate::IsBytes, _) => call.bytes_arg(0).is_some(),
        (ValuePredicate::IsBool, Value::Const(c)) => {
            matches!(c, ConstValue::True | ConstValue::False)
        }
        (ValuePredicate::IsInt, Value::Const(c)) => matches!(
            c,
            ConstValue::I8(_)
                | ConstValue::I16(_)
                | ConstValue::I32(_)
                | ConstValue::I64(_)
                | ConstValue::U8(_)
                | ConstValue::U16(_)
                | ConstValue::U32(_)
                | ConstValue::U64(_)
                | ConstValue::NativeInt(_)
                | ConstValue::NativeUInt(_)
        ),
        (ValuePredicate::IsFloat, Value::Const(c)) => matches!(c, ConstValue::Float(_)),
        (ValuePredicate::IsNumber, Value::Const(c)) => matches!(
            c,
            ConstValue::I8(_)
                | ConstValue::I16(_)
                | ConstValue::I32(_)
                | ConstValue::I64(_)
                | ConstValue::U8(_)
                | ConstValue::U16(_)
                | ConstValue::U32(_)
                | ConstValue::U64(_)
                | ConstValue::NativeInt(_)
                | ConstValue::NativeUInt(_)
                | ConstValue::Float(_)
        ),
        _ => return,
    };
    call.return_value(Value::Const(ConstValue::I64(i64::from(result))));
}

//! Declarative library and runtime routine models.
//!
//! These pure value descriptors state what common runtime, allocator, memory,
//! string, and OS routines do without depending on the static-execution engine
//! itself. That lets lower layers such as [`crate::target::Target`] reference
//! [`LibraryModel`] without creating an upward dependency on
//! [`crate::analysis::execution`].

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// The code unit a string is written in: a `char`, or a `wchar_t` of the
/// platform's width.
///
/// A string ends at its first unit whose bytes are all zero, and its length
/// counts units: `wcslen` returns characters, not bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum StringUnit {
    /// One byte: `char`.
    #[default]
    Byte,
    /// Two bytes: Windows' `wchar_t`, UTF-16 code units.
    Wide16,
    /// Four bytes: the `wchar_t` of glibc and most Unix systems.
    Wide32,
}

impl StringUnit {
    /// The bytes one unit takes.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Wide16 => 2,
            Self::Wide32 => 4,
        }
    }

    /// The bytes `units` units take, `None` past the address space.
    #[must_use]
    pub const fn span(self, units: usize) -> Option<usize> {
        units.checked_mul(self.bytes())
    }

    /// The whole units `bytes` bytes hold.
    #[must_use]
    pub const fn units_in(self, bytes: usize) -> usize {
        match bytes.checked_div(self.bytes()) {
            Some(units) => units,
            None => 0,
        }
    }
}

/// The allocator an object belongs to, by the identity its host gives each
/// family: `malloc`'s, a Windows heap's, C++'s `new` and `new[]`.
///
/// A deallocator of another family does not end an object's lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AllocatorFamily(pub u16);

/// Permissions installed by an established instruction-storage transition.
///
/// A mapping that admits any access admits reads: no encoding here grants a
/// write or a fetch without them. One that admits none
/// ([`Self::NO_ACCESS`], `PROT_NONE`, `PAGE_NOACCESS`) faults every access.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InstructionPermissions {
    /// Whether the mapping admits reads.
    pub readable: bool,
    /// Whether the mapping admits ordinary writes.
    pub writable: bool,
    /// Whether the mapping admits instruction fetch after visibility checks.
    pub executable: bool,
}

impl InstructionPermissions {
    /// A mapping no access may touch.
    pub const NO_ACCESS: Self = Self {
        readable: false,
        writable: false,
        executable: false,
    };

    /// Readable bytes, written and fetched as `writable` and `executable` say.
    #[must_use]
    pub const fn readable(writable: bool, executable: bool) -> Self {
        Self {
            readable: true,
            writable,
            executable,
        }
    }
}

/// How a protection routine spells the access it installs, as its operating
/// system defines the argument.
///
/// An access that admits anything admits reads; one that admits nothing
/// (`PROT_NONE`, `PAGE_NOACCESS`) is [`InstructionPermissions::NO_ACCESS`].
/// One that grants a write or a fetch without reads, or adds a modifier such
/// as a guard page, states nothing [`InstructionPermissions`] can hold and
/// decodes to none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ProtectionEncoding {
    /// POSIX `PROT_READ` (1), `PROT_WRITE` (2) and `PROT_EXEC` (4) as bits,
    /// as `mprotect` takes them.
    Posix,
    /// Windows `PAGE_*` constants: one access value (`PAGE_READONLY` 0x02,
    /// `PAGE_READWRITE` 0x04, `PAGE_WRITECOPY` 0x08, `PAGE_EXECUTE_READ`
    /// 0x20, `PAGE_EXECUTE_READWRITE` 0x40, `PAGE_EXECUTE_WRITECOPY` 0x80) in
    /// the low byte and modifiers above it, as `VirtualProtect` takes them.
    Windows,
}

impl ProtectionEncoding {
    /// The permissions `value` installs, or `None` where it grants a write
    /// or a fetch without reads, names a modifier, or is no access value of
    /// this encoding.
    #[must_use]
    pub const fn decode(self, value: u64) -> Option<InstructionPermissions> {
        let (writable, executable) = match self {
            Self::Posix => {
                if value == 0 {
                    return Some(InstructionPermissions::NO_ACCESS);
                }
                if value & !0b111 != 0 || value & 1 == 0 {
                    return None;
                }
                (value & 2 != 0, value & 4 != 0)
            }
            Self::Windows => match value {
                0x01 => return Some(InstructionPermissions::NO_ACCESS),
                0x02 => (false, false),
                0x04 | 0x08 => (true, false),
                0x20 => (false, true),
                0x40 | 0x80 => (true, true),
                _ => return None,
            },
        };
        Some(InstructionPermissions::readable(writable, executable))
    }

    /// The value this encoding spells `permissions` with: the one a
    /// protection routine reports as a mapping's previous access.
    #[must_use]
    pub const fn encode(self, permissions: InstructionPermissions) -> u64 {
        let InstructionPermissions {
            readable,
            writable,
            executable,
        } = permissions;
        if !readable {
            return match self {
                Self::Posix => 0,
                Self::Windows => 0x01,
            };
        }
        match self {
            Self::Posix => 1 | if writable { 2 } else { 0 } | if executable { 4 } else { 0 },
            Self::Windows => match (writable, executable) {
                (false, false) => 0x02,
                (true, false) => 0x04,
                (false, true) => 0x20,
                (true, true) => 0x40,
            },
        }
    }
}

/// A call's arguments by position, as a set: bit `n` is argument `n`.
/// Arguments past the sixty-fourth are never members.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ArgumentSet(u64);

impl ArgumentSet {
    /// No argument.
    pub const EMPTY: Self = Self(0);

    /// Every argument, up to the sixty-fourth.
    pub const ALL: Self = Self(u64::MAX);

    /// The set with `argument` added; past the sixty-fourth, the set as it is.
    #[must_use]
    pub const fn with(self, argument: u8) -> Self {
        if argument < 64 {
            Self(self.0 | 1 << argument)
        } else {
            self
        }
    }

    /// Whether `argument` is a member.
    #[must_use]
    pub const fn contains(self, argument: usize) -> bool {
        argument < 64 && self.0 & 1 << argument != 0
    }

    /// The members as bits: bit `n` set where argument `n` is one.
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Whether no argument is a member.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl FromIterator<u8> for ArgumentSet {
    fn from_iter<I: IntoIterator<Item = u8>>(arguments: I) -> Self {
        arguments.into_iter().fold(Self::EMPTY, Self::with)
    }
}

/// What a routine that writes data but no code may write
/// ([`LibraryModel::WritesData`]),
/// by its arguments. An argument no field names is a pointer it may write
/// through, which is what an argument it declares nothing of may be.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DataWrites {
    /// The arguments it writes nothing through: pointers to what it only
    /// reads (`fprintf`'s format, `stat`'s path), and every argument that is
    /// no pointer (`getcwd`'s size).
    pub read_only: ArgumentSet,
    /// The pointers it declares to objects of a type that holds no code
    /// (`FILE *`, `struct stat *`): one whose value nobody knows points at
    /// data the program let escape, where any other unknown pointer may
    /// reach anything.
    pub typed: ArgumentSet,
    /// The argument holding its `printf` format, a string of `char`s, where
    /// it takes one. The arguments after it are written through only where
    /// the format names a `%n` conversion, or where nobody knows the format.
    /// A wide format (`wprintf`'s) is no format here: its routine states
    /// none, and is written through as any other.
    pub format: Option<u8>,
    /// The argument holding the `va_list` the format's arguments come
    /// through (`vfprintf`), where they do not follow it. What a `%n` writes
    /// through such an argument nobody can place, so a format that may name
    /// one is a write that may reach anything.
    pub list: Option<u8>,
    /// The functions it is handed that it keeps without calling (`signal`'s
    /// handler): what becomes of each is that it is stored, so the call runs
    /// as this model ([`LibraryModel::accounts_for_callback`]), and nothing
    /// is written through it.
    ///
    /// [`LibraryModel::accounts_for_callback`]: crate::analysis::execution::LibraryModel::accounts_for_callback
    #[cfg_attr(feature = "serde", serde(default))]
    pub kept: ArgumentSet,
    /// Whether it reaches memory only through its arguments and, of its own
    /// state, sets only the runtime's error (`errno`) and the storage it
    /// returns ([`Self::returns_storage`]): `read`, `getcwd`, `stat`. It
    /// writes nothing else the program let escape and ends no object;
    /// `fprintf` writes its stream's buffer and `fclose` ends it, so neither
    /// is confined.
    #[cfg_attr(feature = "serde", serde(default))]
    pub confined: bool,
    /// The pointers it may keep past the call, by argument, where its
    /// producer states which: what it stores for a later call to reach
    /// (`strtok`'s string, `setvbuf`'s buffer). `None` where nothing states
    /// it, and it may keep any. A function it keeps ([`Self::kept`]) is kept
    /// whatever this says.
    #[cfg_attr(feature = "serde", serde(default))]
    pub retained: Option<ArgumentSet>,
    /// The argument its result points into, where it returns an address in
    /// what it was handed (`stpcpy`'s end of the copy, `strtok_r`'s token).
    #[cfg_attr(feature = "serde", serde(default))]
    pub result_into: Option<u8>,
    /// Whether its result points into storage of the runtime's own, which a
    /// later call overwrites: `getpwnam`'s and `getpwuid`'s shared record,
    /// `strerror`'s text, `asctime`'s string. Confined
    /// ([`Self::confined`]), it writes that storage
    /// ([`RoutineFacts::storage`]) beside what its arguments reach and the
    /// error state, and nothing the program owns: a frame cell keeps its
    /// store across it, a read through an earlier result does not.
    ///
    /// [`RoutineFacts::storage`]: crate::analysis::execution::RoutineFacts::storage
    #[cfg_attr(feature = "serde", serde(default))]
    pub returns_storage: bool,
}

/// Where a model reads one of its values: an argument, or the pointer-width
/// cell an argument points at.
///
/// `malloc(n)` reads its size from argument 0; `NtAllocateVirtualMemory`
/// reads its size from the `SIZE_T` its fourth argument points at, and writes
/// the size it grants back there. Written as the argument's position, or as
/// `{"through": position}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize), serde(untagged))]
pub enum Operand {
    /// The argument at this position.
    Argument(usize),
    /// The pointer-width cell the argument at this position points at.
    Through {
        /// The argument pointing at the cell.
        through: usize,
    },
}

/// What one of a routine's values must be for the model to state what the
/// call does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Test {
    /// Equal to this integer at the pointer width: `VirtualAlloc`'s address
    /// null, `NtAllocateVirtualMemory`'s process the current one's handle,
    /// `-1`.
    Equals(i64),
    /// Every one of these bits set: `MEM_COMMIT`.
    AllSet(u64),
    /// None of these bits set: `MAP_FIXED`.
    NoneSet(u64),
}

/// One requirement a model states of a call: the value `operand` reads must
/// pass `test`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Condition {
    /// Where the value is read.
    pub operand: Operand,
    /// What it must be.
    pub test: Test,
}

/// The requirements a model states of a call, at most [`Conditions::CAPACITY`]
/// of them, all of which a call must meet for the model to run; a call that
/// fails one, or whose value is unknown, does what no model here states.
/// Written as a list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(into = "Vec<Condition>", try_from = "Vec<Condition>")
)]
pub struct Conditions([Option<Condition>; Conditions::CAPACITY]);

impl Conditions {
    /// The most requirements one model states.
    pub const CAPACITY: usize = 4;

    /// No requirement.
    pub const NONE: Self = Self([None; Self::CAPACITY]);

    /// These requirements; `None` where there are more than
    /// [`Self::CAPACITY`].
    #[must_use]
    pub fn of<const N: usize>(conditions: [Condition; N]) -> Option<Self> {
        Self::try_from(Vec::from(conditions)).ok()
    }

    /// Whether there is no requirement.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.0.iter().all(Option::is_none)
    }

    /// The requirements, in order.
    pub fn iter(&self) -> impl Iterator<Item = Condition> + '_ {
        self.0.iter().flatten().copied()
    }
}

impl TryFrom<Vec<Condition>> for Conditions {
    type Error = &'static str;

    /// The requirements a list states, refused past [`Conditions::CAPACITY`].
    fn try_from(conditions: Vec<Condition>) -> Result<Self, Self::Error> {
        if conditions.len() > Self::CAPACITY {
            return Err("a model states at most four requirements");
        }
        let mut held = [None; Self::CAPACITY];
        for (slot, condition) in held.iter_mut().zip(conditions) {
            *slot = Some(condition);
        }
        Ok(Self(held))
    }
}

impl From<Conditions> for Vec<Condition> {
    /// The requirements, in order.
    fn from(conditions: Conditions) -> Self {
        conditions.iter().collect()
    }
}

/// The pages an allocator grants: a size rounds up to whole pages of `size`
/// bytes, every one of which the block holds; exactly that where the
/// platform's page size is fixed (`exact`), and at least that otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pages {
    /// The smallest page size, a power of two.
    pub size: u64,
    /// Whether the platform's page size is always `size`.
    pub exact: bool,
}

/// The protection an allocator installs on what it makes, read from the
/// operand the routine takes it in, spelled as its operating system does
/// (`VirtualAlloc`'s `flProtect`, `mmap`'s `prot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AllocatedProtection {
    /// Where the protection is read.
    pub operand: Operand,
    /// How it spells an access.
    pub encoding: ProtectionEncoding,
}

/// A flags argument an allocator reads, and what its bits do.
///
/// `HeapAlloc(heap, flags, n)` zeroes its bytes for `HEAP_ZERO_MEMORY` and
/// raises rather than returning null for `HEAP_GENERATE_EXCEPTIONS`;
/// `LocalAlloc(flags, n)` zeroes for `LMEM_ZEROINIT` and returns a movable
/// handle rather than a pointer for `LMEM_MOVEABLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AllocationFlags {
    /// Which argument holds the flags.
    pub argument: usize,
    /// The bits that zero the bytes the call allocates.
    pub zeroing: u64,
    /// The bits under which the routine does what no model here states: a
    /// call passing any of them is unmodeled.
    pub unmodeled: u64,
    /// The bits that place the block at an address the call hands, where
    /// the routine places it there ([`FixedPlacement`]).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub placing: Option<FixedPlacement>,
}

/// The flag bits under which an allocator places its block at an address
/// the call hands it rather than one it chooses, and where that address is
/// read: `mmap`'s `MAP_FIXED` and `MAP_FIXED_NOREPLACE` and its first
/// argument. Without them the address is a hint the kernel may ignore.
///
/// A placed block is pages of the program's own addresses, the image's
/// coordinates: the range must start on a page and spans the pages the size
/// rounds up to ([`Pages`]), and what it held is replaced by the block's
/// fresh pages ([`ModelCall::replace_pages`](crate::analysis::execution::ModelCall::replace_pages)). Its address is what the call
/// delivers. A misaligned address fails the call, as `EINVAL`; an exclusive
/// placement over a range anything is mapped in fails it, as `EEXIST`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FixedPlacement {
    /// Where the address is read.
    pub address: Operand,
    /// The bits that place the block at the address over whatever the range
    /// held (`MAP_FIXED`).
    pub replacing: u64,
    /// The bits that place it there only where nothing is mapped, failing
    /// the call otherwise (`MAP_FIXED_NOREPLACE`).
    pub exclusive: u64,
}

/// How an allocator hands over the object it makes, and what it does when it
/// cannot make one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Delivery {
    /// Returns the object, or a null pointer (`malloc`, `operator new` with
    /// `nothrow`).
    Returned,
    /// Returns the object, or raises (`operator new`).
    ReturnedOrRaises,
    /// Returns the object, or ends the program without raising
    /// (`__cxa_allocate_exception`, which calls `std::terminate`).
    ReturnedOrEnds,
    /// Returns the object, or this integer at the pointer width, as a
    /// pointer (`mmap`'s `MAP_FAILED`, minus one).
    ReturnedOr {
        /// The value a failed call returns.
        failure: i64,
    },
    /// Returns the object, or the error the kernel reports, as a system call
    /// does (`mmap` entered by its trap); a kernel that flags its failure
    /// apart from the result flags the failed call, and clears the flag on
    /// the call that succeeds ([`crate::analysis::execution::ModelCall::set_failed`]).
    Kernel(KernelError),
    /// Writes the object to the pointer cell argument `out` points at and
    /// returns a signed 32-bit zero, or returns `failure` and writes nothing
    /// (`posix_memalign`, whose failure is `ENOMEM`).
    Out {
        /// Which argument points at the cell receiving the object.
        out: usize,
        /// The status a failed call returns.
        failure: i32,
    },
}

/// An allocator: `malloc(n)`, `calloc(count, n)`, `aligned_alloc(alignment,
/// n)`, `posix_memalign(&p, alignment, n)`, `HeapAlloc(heap, flags, n)`,
/// `operator new(n)`, `VirtualAlloc(NULL, n, MEM_COMMIT, PAGE_READWRITE)`,
/// `NtAllocateVirtualMemory(-1, &p, 0, &n, MEM_COMMIT, PAGE_READWRITE)`.
///
/// Its object holds the size's bytes, times the count argument's where there
/// is one; a product that overflows the pointer width fails the call. A page
/// allocator rounds the size up to whole pages ([`Pages`]), and a size read
/// through a cell is written back there as the size granted. Its bytes are
/// zero where the allocator zeroes them, always or for a flag, and unknown
/// otherwise. An alignment argument must be a known power of two, as every
/// such routine requires of a call that succeeds. A call failing one of the
/// model's requirements ([`Conditions`]: an address to place the block at, a
/// process other than the current one) is unmodeled; one known to fail a
/// condition of its success (a mapping's offset off a page) fails, as the
/// routine does. One installing a protection other than read and write
/// installs it over every byte its block may hold, as a protection change
/// does ([`ModelCall::protect_code`](crate::analysis::execution::ModelCall::protect_code)), so the code the program writes there
/// runs; one whose block can hold no byte is unmodeled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Allocation {
    /// The family the object belongs to.
    pub family: AllocatorFamily,
    /// Where the size is read, in bytes or of each element.
    pub size: Operand,
    /// Which argument holds the element count, when there is one.
    pub count: Option<usize>,
    /// Which argument holds the alignment, when there is one.
    pub alignment: Option<usize>,
    /// Whether every object it makes is zero (`calloc`).
    pub zeroed: bool,
    /// The flags argument it reads, when it reads one.
    pub flags: Option<AllocationFlags>,
    /// How it hands the object over, and fails.
    pub delivery: Delivery,
    /// What a call must state for the model to run.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Conditions::is_none")
    )]
    pub requires: Conditions,
    /// What a call must meet to succeed: one known to miss a condition fails
    /// as the routine does when it cannot allocate (`mmap`'s offset off a
    /// page, `EINVAL`), and one whose value is unknown may do either, the
    /// model's two alternatives.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Conditions::is_none")
    )]
    pub fails_unless: Conditions,
    /// The pages it grants, for a page allocator.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub pages: Option<Pages>,
    /// The protection it installs, where it takes one.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub protection: Option<AllocatedProtection>,
    /// The heap handle it allocates in, where it takes one (`HeapAlloc`'s
    /// first argument): its block belongs to that heap.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub heap: Option<Operand>,
}

/// A reallocator: `realloc(pointer, n)`, `reallocarray(pointer, count, n)`,
/// `HeapReAlloc(heap, flags, pointer, n)`.
///
/// On success the old object ends and a new one holds its bytes up to the
/// smaller of the two sizes, every byte past them unknown; on failure the
/// call returns a null pointer and the old object survives unchanged. A null
/// pointer allocates afresh where the routine says so, as `realloc` does. A
/// size of zero for a live object does what each C library chooses, so is
/// unmodeled; so is a pointer to no live object of the family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Reallocation {
    /// The family the old and the new object belong to.
    pub family: AllocatorFamily,
    /// Which argument holds the old object.
    pub pointer: usize,
    /// Which argument holds the new size, in bytes or of each element.
    pub size: usize,
    /// Which argument holds the element count, when there is one.
    pub count: Option<usize>,
    /// The flags argument it reads, when it reads one; its zeroing bits are
    /// not read, since the bytes it zeroes past the old object's are unknown
    /// here (a joined object's extent is the least its paths hold).
    pub flags: Option<AllocationFlags>,
    /// Whether a null old pointer makes a new object, as `realloc` does.
    pub null_allocates: bool,
    /// The heap handle it reallocates in, where it takes one
    /// (`HeapReAlloc`'s first argument): the old block must be that heap's,
    /// and the new one is.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub heap: Option<Operand>,
}

/// A string duplicator: `strdup(source)`, `strndup(source, limit)`,
/// `wcsdup(source)`, `SysAllocString(source)`, `SysAllocStringLen(source,
/// length)`.
///
/// The new object holds the string's units, as many as its [`Limit`] says
/// where it has one, and a terminator, after the count a [`LengthPrefix`]
/// states where it has one; a string the call cannot read makes an object of
/// unknown size, unless the limit is an exact count. On failure the call
/// returns a null pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Duplication {
    /// The family the copy belongs to.
    pub family: AllocatorFamily,
    /// Which argument holds the string.
    pub source: usize,
    /// How many units it copies, where an argument says.
    pub limit: Option<Limit>,
    /// The unit the string is written in.
    #[cfg_attr(feature = "serde", serde(default))]
    pub unit: StringUnit,
    /// The count the block holds before the string, where it holds one: the
    /// pointer returned points past it.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub prefix: Option<LengthPrefix>,
    /// What a null source does.
    #[cfg_attr(feature = "serde", serde(default))]
    pub null_source: NullSource,
}

/// How many units of its source a duplicator copies, by the argument that
/// counts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Limit {
    /// At most as many as the argument says: a terminator among them ends
    /// the copy (`strndup`).
    AtMost(usize),
    /// Exactly as many as the argument says, whatever they hold
    /// (`SysAllocStringLen`).
    Exactly(usize),
}

/// The count of a string's bytes, its terminator not among them, that a
/// block holds before the string: a `BSTR`'s 32-bit length. The pointer the
/// routine returns points past it, at the string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LengthPrefix {
    /// The bytes the count takes, in the target's byte order.
    pub bytes: u8,
}

/// What a duplicator handed a null source does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum NullSource {
    /// Reads through it as through any pointer (`strdup`).
    #[default]
    Reads,
    /// Allocates nothing and returns a null pointer (`SysAllocString`).
    Null,
    /// Copies nothing: the block's units are ones nobody wrote
    /// (`SysAllocStringLen`).
    Unwritten,
}

/// What a deallocator returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FreeResult {
    /// Nothing (`free`, `operator delete`).
    Nothing,
    /// One, a Windows `BOOL` (`HeapFree`).
    One,
    /// A null pointer (`LocalFree`, `GlobalFree`).
    Null,
    /// A signed 32-bit zero, a success status (`munmap`'s `0`,
    /// `NtFreeVirtualMemory`'s `STATUS_SUCCESS`).
    Zero,
    /// Zero at the pointer width, as a system call that succeeds returns
    /// (`munmap` entered by its trap); a kernel that flags its failure apart
    /// clears the flag ([`crate::analysis::execution::ModelCall::set_failed`]).
    Kernel,
}

/// A deallocator: `free(pointer)`, `free_sized(pointer, n)`,
/// `operator delete(pointer, n)`, `HeapFree(heap, flags, pointer)`,
/// `LocalFree(pointer)`, `VirtualFree(pointer, 0, MEM_RELEASE)`,
/// `munmap(pointer, n)`, `NtFreeVirtualMemory(-1, &pointer, &n, MEM_RELEASE)`.
///
/// It ends the lifetime of the object of its family the pointer names; a
/// null pointer does nothing. A pointer to no live object of the family,
/// another family's object included, leaves the call unmodeled, and an
/// unknown one may end any object. A size argument is read by the
/// deallocators that take one but is not checked against the object here; a
/// routine releasing an extent (`munmap`) releases the whole object or the
/// call is unmodeled, and one reporting the extent it released
/// (`NtFreeVirtualMemory`) writes the object's size back through its cell. A
/// call failing one of the model's requirements ([`Conditions`]) is
/// unmodeled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Deallocation {
    /// The family whose objects it ends.
    pub family: AllocatorFamily,
    /// Where the object is read.
    pub pointer: Operand,
    /// How many bytes before the pointer the object begins: a `BSTR`'s
    /// length prefix (`SysFreeString`'s 4). A null pointer still does
    /// nothing.
    #[cfg_attr(feature = "serde", serde(default))]
    pub header: u64,
    /// Which argument holds the object's size, when it takes one.
    pub size: Option<usize>,
    /// What it returns.
    pub result: FreeResult,
    /// What a call must state for the model to run.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Conditions::is_none")
    )]
    pub requires: Conditions,
    /// The extent a call releases, which must cover the whole object, in
    /// the pages it is granted in where it has them.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub whole: Option<(Operand, Option<Pages>)>,
    /// The cell the routine writes the released object's size back to.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub released: Option<Operand>,
    /// The heap handle it releases in, where it takes one (`HeapFree`'s
    /// first argument): another heap's block is another allocator's.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub heap: Option<Operand>,
}

/// How a string-slice computation interprets its length or boundary arguments
/// ([`Computation::StringSlice`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SliceKind {
    /// Substring starting at `arg1` (with optional count `arg2`, defaulting to
    /// the remainder of the string): `StringMid`, `Mid`, `Copy`, `substr`.
    Mid,
    /// First `arg1` characters: `StringLeft`, `Left`.
    Left,
    /// Last `arg1` characters: `StringRight`, `Right`.
    Right,
    /// Drops the first `arg1` characters: `StringTrimLeft`.
    TrimLeft,
    /// Drops the last `arg1` characters: `StringTrimRight`.
    TrimRight,
    /// Half-open `[arg1, arg2)` range (with optional `arg2`): `substring`, `slice`.
    Range,
}

/// How a string-trim computation strips characters ([`Computation::StringTrim`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum TrimKind {
    /// Strips leading whitespace.
    Leading,
    /// Strips trailing whitespace.
    Trailing,
    /// Strips both leading and trailing whitespace.
    Both,
    /// Strips carriage-return (`\r`) characters (`StringStripCR`).
    StripCr,
    /// Bitmask-controlled whitespace stripping (`arg1`: 1=leading, 2=trailing,
    /// 4=double-spaces, 8=all whitespace; AutoIt `StringStripWS`).
    WhitespaceFlags,
}

/// Text encoding used by byte/character conversion computations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum TextEncoding {
    /// Windows ANSI codepage 1252 (`Asc`/`Chr`, VB/NSIS/AutoIt ANSI).
    Windows1252,
    /// ISO-8859-1 / Latin-1 (1:1 byte to Unicode scalar `0..=255`).
    Latin1,
    /// UTF-8 byte encoding.
    Utf8,
    /// UTF-16 little-endian byte encoding.
    Utf16Le,
    /// UTF-16 big-endian byte encoding.
    Utf16Be,
    /// Encoding selected dynamically by an optional integer flag argument
    /// (`1`=ANSI/Windows-1252, `2`=UTF-16LE, `3`=UTF-16BE, `4`=UTF-8; AutoIt
    /// `BinaryToString`/`StringToBinary`).
    AutoItFlag,
}

/// 32-bit signed bitwise operation kind ([`Computation::BitOp32`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum BitOp32Kind {
    /// Variadic bitwise AND (`arg0 & arg1 & ...`).
    And,
    /// Variadic bitwise OR (`arg0 | arg1 | ...`).
    Or,
    /// Variadic bitwise XOR (`arg0 ^ arg1 ^ ...`).
    Xor,
    /// Unary bitwise NOT (`!arg0`).
    Not,
    /// Shift by signed `arg1` (positive = arithmetic right, negative = left).
    Shift,
    /// Rotate `arg0` by optional `arg1` (default 1) in width `arg2` (`B`/`W`/`D`).
    Rotate,
}

/// Unary mathematical helper ([`Computation::MathUnary`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MathUnaryKind {
    /// Absolute value.
    Abs,
    /// Floor to integer.
    Floor,
    /// Ceiling to integer.
    Ceiling,
    /// Round (optional decimal places in `arg1`).
    Round,
}

/// Type/sentinel predicate evaluated on `arg0` ([`Computation::Predicate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ValuePredicate {
    /// True when `arg0` is a string constant.
    IsString,
    /// True when `arg0` is an integer constant.
    IsInt,
    /// True when `arg0` is a float constant.
    IsFloat,
    /// True when `arg0` is a boolean constant.
    IsBool,
    /// True when `arg0` is a byte-buffer constant.
    IsBytes,
    /// True when `arg0` is a managed array reference.
    IsArray,
    /// True when `arg0` is an integer or float constant.
    IsNumber,
}

/// What a routine that writes nothing computes from the values or strings its
/// arguments hold ([`LibraryModel::Computes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Computation {
    /// The polynomial hash of the receiver (argument `0`): the sum of its
    /// units, each times `multiplier` to the power of the number of units
    /// after it, wrapped to 32 bits. Java's `String.hashCode` hashes UTF-16
    /// units with `31`.
    StringHash {
        /// The unit the string is written in.
        unit: StringUnit,
        /// The factor each unit is weighed by per unit after it.
        multiplier: u32,
    },
    /// Whether the receiver (argument `0`) and argument `1` are strings of
    /// the same units: `1` where they are, `0` where they are not, or where
    /// argument `1` is no string. Java's `String.equals`.
    StringEquals {
        /// The unit the strings are written in.
        unit: StringUnit,
    },
    /// Lexicographic string comparison returning `-1`, `0`, or `1`.
    StringCompare {
        /// Whether comparison is case-sensitive.
        case_sensitive: bool,
    },
    /// Concatenates all arguments (`0..n`) into a string (coercing scalar
    /// numbers/booleans to their canonical string representation).
    StringConcat,
    /// Length of string `arg0` in `unit` code units.
    StringLength {
        /// Code unit counted (`Byte`, `Wide16`, or `Wide32`).
        unit: StringUnit,
    },
    /// Substring/slicing of string `arg0` using `index_base` (0 or 1).
    StringSlice {
        /// Starting index origin (`0` for C/JS/Python/Java, `1` for AutoIt/VB/Pascal).
        index_base: u8,
        /// Slice semantics.
        kind: SliceKind,
    },
    /// Reverses the Unicode scalar values of string `arg0`.
    StringReverse,
    /// Converts ASCII/Unicode case of string `arg0`.
    StringCase {
        /// `true` for uppercase, `false` for lowercase.
        upper: bool,
    },
    /// Replaces occurrences of `arg1` with `arg2` in `arg0` (optional count in `arg3`).
    StringReplace {
        /// Default case sensitivity when not overridden.
        case_sensitive: bool,
    },
    /// Finds `arg1` in `arg0`, returning `index_base`-based position (`0` on miss
    /// when `index_base == 1`, `-1` when `index_base == 0`).
    StringFind {
        /// Starting index origin (`0` or `1`).
        index_base: u8,
        /// Default case sensitivity.
        case_sensitive: bool,
    },
    /// Whitespace or character stripping on string `arg0`.
    StringTrim {
        /// Trimming mode.
        kind: TrimKind,
    },
    /// Splits string `arg0` by delimiter `arg1` into a managed array.
    StringSplit {
        /// When `true`, element `0` holds the element count (AutoIt default).
        count_header: bool,
    },
    /// Converts character code `arg0` to a single-character string.
    CharFromCode {
        /// Encoding mapping the numeric code to a character.
        encoding: TextEncoding,
    },
    /// Returns the numeric code of the first character of string `arg0` (`0` if empty).
    CodeFromChar {
        /// Encoding mapping the first character to its numeric code.
        encoding: TextEncoding,
    },
    /// Formats integer `arg0` in base `radix` (optional fixed width in `arg1`).
    IntToRadix {
        /// Output radix (e.g. `16`).
        radix: u8,
        /// `true` for uppercase hex digits (`A-F`).
        uppercase: bool,
    },
    /// Parses string `arg0` in base `radix` to a 64-bit integer.
    RadixToInt {
        /// Input radix (`10` or `16`).
        radix: u8,
    },
    /// Converts `arg0` (integer, float, bool, bytes, or string) to a string.
    ToString,
    /// Converts `arg0` (integer, float, bool, or numeric string) to a 64-bit integer.
    ToInt,
    /// Coerces `arg0` (bytes, `"0x..."` hex string, or UTF-8 string) to raw bytes.
    BytesFromValue,
    /// Byte length of `arg0` (bytes or UTF-8 string).
    BytesLength,
    /// Byte slice of `arg0` starting at `arg1` with optional length `arg2`.
    BytesSlice {
        /// Starting index origin (`0` or `1`).
        index_base: u8,
    },
    /// Decodes byte buffer `arg0` to a string using `encoding`.
    BytesToString {
        /// Decoding scheme.
        encoding: TextEncoding,
    },
    /// Encodes string `arg0` to a byte buffer using `encoding`.
    StringToBytes {
        /// Encoding scheme.
        encoding: TextEncoding,
    },
    /// Decodes hexadecimal string `arg0` (optional `0x` prefix) to raw bytes.
    HexDecode,
    /// Encodes raw bytes `arg0` to a hexadecimal string.
    HexEncode {
        /// `true` for uppercase hex digits.
        uppercase: bool,
    },
    /// Decodes standard Base64 string `arg0` to raw bytes.
    Base64Decode,
    /// Encodes raw bytes `arg0` to a standard Base64 string.
    Base64Encode,
    /// Remainder/modulo of `arg0` by `arg1` (integer or float).
    Mod,
    /// 32-bit signed bitwise operation (for indirect/builtin bitwise calls).
    BitOp32 {
        /// Operation kind.
        kind: BitOp32Kind,
    },
    /// Pure unary math operation (`Abs`, `Floor`, `Ceiling`, `Round`).
    MathUnary {
        /// Operation kind.
        kind: MathUnaryKind,
    },
    /// Pure value-type predicate returning boolean (`0`/`1`).
    Predicate {
        /// Predicate kind.
        kind: ValuePredicate,
    },
}

impl Computation {
    /// The hash a [`Self::StringHash`] computes of `text`, written in its
    /// unit (UTF-8 bytes, UTF-16 units or code points); `None` for another
    /// computation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use analyssa::analysis::execution::{Computation, StringUnit};
    ///
    /// let java = Computation::StringHash {
    ///     unit: StringUnit::Wide16,
    ///     multiplier: 31,
    /// };
    /// assert_eq!(java.string_hash("alpha"), Some(92_909_918));
    /// ```
    #[must_use]
    pub fn string_hash(self, text: &str) -> Option<u32> {
        let Self::StringHash { unit, multiplier } = self else {
            return None;
        };
        let step = |hash: u32, unit: u32| hash.wrapping_mul(multiplier).wrapping_add(unit);
        Some(match unit {
            StringUnit::Byte => text.bytes().map(u32::from).fold(0, step),
            StringUnit::Wide16 => text.encode_utf16().map(u32::from).fold(0, step),
            StringUnit::Wide32 => text.chars().map(u32::from).fold(0, step),
        })
    }
}

/// How a string routine bounds what it writes, by the argument holding the
/// bound, in units ([`LibraryModel::CopyString`],
/// [`LibraryModel::AppendString`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum StringBound {
    /// It writes exactly that many units: the string, then terminators to
    /// fill them, and none past them where the source fills them all
    /// (`strncpy`, `stpncpy`).
    Pads(u8),
    /// It copies at most one unit fewer than that many and then a
    /// terminator, where the bound is not zero; it pads nothing, and reads
    /// the whole source (`strlcpy`).
    Terminates(u8),
    /// It appends at most that many units of the source, then a terminator
    /// (`strncat`).
    Appends(u8),
    /// The whole result holds at most one unit fewer than that many and its
    /// terminator; it appends nothing where the destination already holds
    /// that many before its terminator (`strlcat`).
    Totals(u8),
}

impl StringBound {
    /// The argument, by position, holding the bound.
    #[must_use]
    pub const fn argument(self) -> u8 {
        match self {
            Self::Pads(argument)
            | Self::Terminates(argument)
            | Self::Appends(argument)
            | Self::Totals(argument) => argument,
        }
    }
}

/// What a string routine returns ([`LibraryModel::CopyString`],
/// [`LibraryModel::AppendString`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum StringResult {
    /// The destination it was handed (`strcpy`, `strncat`).
    #[default]
    Destination,
    /// Where its copy ends in the destination: the terminator it wrote, or
    /// past its bound where it wrote none there (`stpcpy`, `stpncpy`).
    End,
    /// The length the result would have had, untruncated: `strlcpy`'s
    /// source's, and `strlcat`'s destination's, at most the bound, and its
    /// source's together.
    Length,
}

/// The C library's memory, string and allocation functions, and the platform
/// functions that do the same.
///
/// Each variant names the arguments it reads by position, so one model covers
/// every spelling of a function: `malloc(n)` allocates the size argument `0`
/// holds and `HeapAlloc(heap, flags, n)` the one `2` holds
/// ([`Allocation`]).
///
/// Copy, fill and string-writing models retain a known destination as their
/// normal return value even when unknown inputs require forgetting the bytes.
/// String length scans retain no byte buffer; string copies retain each byte
/// and their terminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum LibraryModel {
    /// `memcpy(dest, src, n)` and `memmove`: copies `n` bytes, returns `dest`.
    Copy,
    /// `memset(dest, byte, n)`: fills `n` bytes, returns `dest`.
    Fill,
    /// `strlen(s)` and `wcslen`: returns the length of a string, in units;
    /// `strnlen(s, n)` and `wcsnlen` read at most a bound's units, and
    /// return it where none of them ends the string.
    Length {
        /// The unit the string is written in.
        unit: StringUnit,
        /// The argument holding the most units it reads, where one bounds it.
        #[cfg_attr(feature = "serde", serde(default))]
        bound: Option<u8>,
    },
    /// `strcpy(dest, src)` and `wcscpy`: copies a string and its terminator,
    /// returns `dest`; `stpcpy` returns its end, and `strncpy`, `stpncpy`
    /// and `strlcpy` bound it ([`StringBound`], [`StringResult`]).
    CopyString {
        /// The unit the string is written in.
        unit: StringUnit,
        /// How a bound argument limits what it writes, where one does.
        #[cfg_attr(feature = "serde", serde(default))]
        bound: Option<StringBound>,
        /// What it returns.
        #[cfg_attr(feature = "serde", serde(default))]
        result: StringResult,
    },
    /// `strcat(dest, src)` and `wcscat`: appends a string, returns `dest`;
    /// `strncat` and `strlcat` bound it ([`StringBound`],
    /// [`StringResult`]).
    AppendString {
        /// The unit the string is written in.
        unit: StringUnit,
        /// How a bound argument limits what it writes, where one does.
        #[cfg_attr(feature = "serde", serde(default))]
        bound: Option<StringBound>,
        /// What it returns.
        #[cfg_attr(feature = "serde", serde(default))]
        result: StringResult,
    },
    /// `memccpy(dest, src, c, n)`: copies bytes up to and including the
    /// first equal to the byte argument `stop` holds, at most the count
    /// argument `bound` holds; returns the byte past the copied stop in
    /// `dest`, or null where none of those bytes is it.
    CopyUntil {
        /// The argument holding the byte that ends the copy.
        stop: u8,
        /// The argument holding the most bytes it copies.
        bound: u8,
    },
    /// An allocator: `malloc`, `calloc`, `aligned_alloc`, `posix_memalign`,
    /// `HeapAlloc`, `operator new`.
    Allocate(Allocation),
    /// A reallocator: `realloc`, `reallocarray`, `HeapReAlloc`.
    Reallocate(Reallocation),
    /// A string duplicator: `strdup`, `strndup`.
    Duplicate(Duplication),
    /// A deallocator: `free`, `operator delete`, `HeapFree`, `LocalFree`.
    Free(Deallocation),
    /// A function that preserves memory and object lifetimes, such as a clock.
    ///
    /// Its result is unknown. This does not model `free` or other operations
    /// that end lifetimes, and does not authorize deleting the call. It may
    /// read anything the program let escape: `getenv` reads the environment,
    /// which keeps the strings `putenv` was handed.
    NoWrites,
    /// A function that writes nothing and reads only what its arguments
    /// reach, whose result is a function of those bytes and its arguments
    /// alone: a string or memory scan (`strcmp`, `memchr`), `abs`.
    ///
    /// As [`Self::NoWrites`], with what it reads bounded: the bytes its
    /// pointer arguments reach as the host declares them
    /// ([`crate::analysis::execution::RoutineFacts::reached`]), read only, and nothing the program let
    /// escape otherwise. It sets no error state. As for a
    /// [confined](DataWrites::confined) routine, the host names every pointer
    /// argument it reads through: one it names none of is read through by
    /// none. One that reaches nothing touches no memory, so no memory orders
    /// its call: one its host states pure otherwise
    /// ([`CallEffects::is_pure`](crate::ir::CallEffects::is_pure)) is
    /// merged with an identical call, dropped when its result is unused and
    /// moved freely. A routine reporting what the runtime keeps reads its
    /// state ([`Self::ReadsState`]).
    ReadsArguments,
    /// A function that writes nothing, reads only what its arguments reach,
    /// and computes its result as [`Computation`] states: Java's
    /// `String.hashCode` and `String.equals`.
    ///
    /// As [`Self::ReadsArguments`], with its result stated: a reader can
    /// evaluate the call where it knows the strings, and can read back a
    /// compiler's idiom over it (a `switch` over a string's hash). Its result
    /// is a 32-bit integer.
    Computes(Computation),
    /// A function that writes nothing and reads what its arguments reach and
    /// the runtime's state: the process's credentials and identity
    /// (`getuid`, `getpid`), its locale (`toupper`, `strcasecmp`), its limits
    /// (`getdtablesize`), its last error (`GetLastError`), the time.
    ///
    /// As [`Self::ReadsArguments`], and it reads the runtime's state cell
    /// ([`crate::analysis::execution::RoutineFacts::error`]), which every routine that may change that
    /// state writes, a confined one included, so a call to it stays after a
    /// call that may change its answer (`setuid`, `setlocale`, `fork`) and is
    /// never merged with one across it. It reads nothing of the program's
    /// own: a frame cell keeps its store across it.
    ReadsState,
    /// A function that writes data but no code: `getcwd`, `fprintf`, `stat`.
    ///
    /// It writes through the pointers it is handed but those it only reads,
    /// and data the program let escape, and may end the lifetime of what it
    /// reaches ([`DataWrites::write`]). It writes no instruction, so every
    /// body a run entered stays the code it was checked to be. Its result is
    /// unknown.
    WritesData(DataWrites),
    /// A function that returns one of its arguments and writes nothing:
    /// `LocalLock(h)` and `GlobalLock(h)` of a fixed block return the block.
    Identity {
        /// Which argument it returns.
        argument: usize,
    },
    /// A function that never returns normally, such as process termination.
    NoReturn,
    /// `__cxa_throw(object, type_info, destructor)`: puts `object` in flight
    /// as an exception of the type `type_info` names, which the runtime
    /// destroys with `destructor` once handled, and raises it
    /// ([`Exceptions`](crate::analysis::execution::Exceptions)).
    Throw {
        /// Which argument holds the exception object.
        object: usize,
        /// Which argument holds the address of its `type_info`.
        type_info: usize,
        /// Which argument holds its destructor, or null.
        destructor: usize,
    },
    /// `__cxa_rethrow()`: raises again the exception the innermost handler
    /// caught; with none, ends the program (`std::terminate`).
    Rethrow,
    /// `_Unwind_Resume(exception)`: resumes the raise of the exception in
    /// flight, as a cleanup's landing pad does once it has run.
    Resume,
    /// `__cxa_begin_catch(exception)`: takes the exception in flight into the
    /// handler and returns its object.
    BeginCatch,
    /// `__cxa_end_catch()`: the innermost handler is done with its exception,
    /// which the runtime destroys and frees, a block of `family`. One whose
    /// destructor is not a known null would run program code, which a model
    /// cannot, so its call is unmodeled.
    EndCatch {
        /// The family of the exception's block.
        family: AllocatorFamily,
    },
    /// A heap's creation: `HeapCreate(options, initial, maximum)` returns a
    /// handle, a block of `family`, that names the heap the blocks allocated
    /// with it belong to; null on failure. Where the routine takes a `base`,
    /// as `RtlCreateHeap(flags, base, reserve, commit, lock, parameters)`
    /// does, and is handed memory there, it builds the heap in that memory,
    /// whose bytes its bookkeeping overwrites, and returns the base as the
    /// handle; a null base makes a handle of its own, and a base nobody can
    /// tell from null leaves the call unmodeled.
    CreateHeap {
        /// The family of the handle's block.
        family: AllocatorFamily,
        /// The argument holding the memory the heap is built in, where the
        /// routine takes one.
        base: Option<usize>,
    },
    /// A heap's destruction: `HeapDestroy(heap)` ends the handle and every
    /// block allocated in its heap, and returns what `result` says
    /// (`HeapDestroy` a `BOOL`, `RtlDestroyHeap` null). A handle that is no
    /// block of `family`, the caller's memory a heap was built in, ends
    /// nothing but the heap's blocks.
    DestroyHeap {
        /// Where the handle is read.
        handle: Operand,
        /// The family of the handle's block.
        family: AllocatorFamily,
        /// What the routine returns when it succeeds.
        result: FreeResult,
    },
    /// A host-attested protection routine changing the access of a byte
    /// extent: `mprotect(address, size, protection)` and
    /// `VirtualProtect(address, size, protection, previous)`, and
    /// `NtProtectVirtualMemory(process, &address, &size, protection, previous)`.
    ///
    /// The access installed is the protection argument read in `encoding`.
    /// Pages the run cannot place (an extent at an address nobody can name
    /// or one it only names, or of a length nobody knows) or a protection
    /// nobody knows hand control on, changing nothing
    /// ([`crate::analysis::execution::ModelControl::HandOff`]), as a mapping the run cannot place does:
    /// the change may reach the code it executes next. A protection
    /// `encoding` decodes to nothing the model can hold leaves the call
    /// unmodeled. A successful call writes the access the extent held
    /// before, as `encoding` spells it, to the 32-bit cell `previous` points
    /// at. The routine preserves readable backing and byte contents,
    /// including on failure, and changes nothing when it fails.
    ProtectCode {
        /// Where the extent's base is read; a cell is updated on success.
        address: Operand,
        /// Where the extent's byte count is read; a cell is updated on success.
        size: Operand,
        /// Which argument holds the access to install.
        protection: usize,
        /// How the protection argument spells an access.
        encoding: ProtectionEncoding,
        /// What the routine returns on success and on failure.
        result: ProtectionResult,
        /// Which argument points at the cell receiving the previous access,
        /// where the routine reports one.
        previous: Option<usize>,
        /// What a call must state for either outcome to be modeled.
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "Conditions::is_none")
        )]
        requires: Conditions,
        /// The exact pages the extent covers, rounded outwards on success.
        ///
        /// Rounding requires an exact page size, without which the
        /// successful alternative is unmodeled, and known physical address
        /// bits, without which the pages are ones the run cannot place.
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "Option::is_none")
        )]
        pages: Option<Pages>,
    },
}

/// What one argument or the result of a modeled routine holds, as the model
/// reads or makes it: the kind a host with no declared signature passes or
/// receives it as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelValue {
    /// No value: a result only, of a routine that returns nothing.
    Nothing,
    /// A pointer.
    Pointer,
    /// An unsigned count at the pointer width (`size_t`).
    Size,
    /// A signed 32-bit integer: a fill byte's `int`, a protection's or a
    /// flags `DWORD`, a status.
    Int32,
    /// A signed integer at the pointer width: a kernel's result (`long`).
    Offset,
}

/// What a protection routine returns: a signed 32-bit integer from a library
/// routine, a signed one at the pointer width from a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ProtectionResult {
    /// Zero on success and minus one on failure, as `mprotect` returns.
    ZeroOrMinusOne,
    /// One on success and zero on failure, a Windows `BOOL`, as
    /// `VirtualProtect` returns.
    OneOrZero,
    /// Zero on success and the given failing signed 32-bit `NTSTATUS`.
    NtStatus {
        /// The status a failed call returns.
        failure: i32,
    },
    /// Zero on success at the pointer width, and on failure the error a
    /// kernel reports in its result register, as a system call returns.
    Kernel(KernelError),
}

/// How a kernel reports a failed system call in its result register: the
/// `errno` negated, or the `errno` itself where it flags the failure apart
/// from the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum KernelError {
    /// A negated `errno`, from -4095 to -1, at the pointer width, as Linux
    /// returns one.
    Negated,
    /// The `errno` itself, from 1 to 4095, at the pointer width, as a kernel
    /// that reports the failure apart from the result returns one: Linux on
    /// MIPS in `$a3`, macOS in the carry flag
    /// ([`Placement::Failure`](crate::analysis::execution::Placement::Failure)).
    Flagged,
}

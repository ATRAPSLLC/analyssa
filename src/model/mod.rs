//! Declarative storage-address and library-model vocabulary.
//!
//! This layer holds the pure data types shared across [`crate::target`],
//! [`crate::analysis::pointsto`], [`crate::analysis::context`], and
//! [`crate::analysis::execution`]: storage coordinates ([`Root`], [`Address`])
//! and routine summaries ([`LibraryModel`] and its allocator/memory/string
//! descriptors). Keeping these descriptors below `target` prevents upward
//! dependencies from `target` into `analysis::execution`.

pub mod address;
pub mod library;

pub use address::{Address, Root};
pub use library::{
    AllocatedProtection, Allocation, AllocationFlags, AllocatorFamily, ArgumentSet, BitOp32Kind,
    Computation, Condition, Conditions, DataWrites, Deallocation, Delivery, Duplication,
    FixedPlacement, FreeResult, InstructionPermissions, KernelError, LengthPrefix, LibraryModel,
    Limit, MathUnaryKind, ModelValue, NullSource, Operand, Pages, ProtectionEncoding,
    ProtectionResult, Reallocation, SliceKind, StringBound, StringResult, StringUnit, Test,
    TextEncoding, TrimKind, ValuePredicate,
};

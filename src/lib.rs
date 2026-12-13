//! Target-agnostic SSA IR, analyses, and optimization pipeline.
//!
//! `analyssa` provides a reusable SSA (Static Single Assignment) intermediate representation
//! designed for lifters, deobfuscators, and binary-analysis tooling that need
//! target-specific metadata outside the IR. Hosts implement the [`Target`] trait plus
//! optional scheduler adapter traits to run analyssa analyses and transformation passes
//! over their own method storage.
//!
//! # Architecture
//!
//! The crate is organized into several layers:
//!
//! **Core IR** (`ir`): The SSA representation itself, including blocks
//! ([`crate::ir::SsaBlock`]), instructions ([`crate::ir::SsaInstruction`]), operations ([`crate::ir::SsaOp`]),
//! phi nodes ([`crate::ir::PhiNode`]), constant values ([`crate::ir::ConstValue`]), variables
//! ([`crate::ir::SsaVariable`]), exception handlers ([`crate::ir::SsaExceptionHandler`]), and the
//! function container ([`crate::ir::SsaFunction`]).
//!
//! **Graph Infrastructure** (`graph`): A generic directed graph with node,
//! edge, and indexed-graph abstractions, plus algorithms for dominators,
//! post-dominance and control dependence, strongly-connected components, cycle
//! detection, topological sort, and traversal (BFS/DFS).
//!
//! **Analyses** (`analysis`): A suite of SSA analyses including control-flow
//! graph computation, constant propagation, def-use chains, liveness analysis,
//! memory SSA, pattern matching, phi placement, range analysis, symbolic
//! execution via an abstract evaluator, a dataflow-analysis framework (lattice,
//! solver, SCCP, reaching definitions, dataflow liveness), structured
//! control-flow recovery and its IR bridge
//! ([`crate::analysis::recovery::structure_ssa`]), and a verifier.
//!
//! **Transformation Passes** (`passes`): Optimization and deobfuscation passes
//! including algebraic simplification, block merging, control-flow
//! restructuring, copy propagation, dead code elimination, global value
//! numbering (GVN), loop-invariant code motion (LICM), loop canonicalization,
//! predicate simplification, range propagation, reassociation, strength
//! reduction, and jump threading.
//!
//! **Pass Scheduling** (`scheduling`): A framework for declaring pass
//! capabilities, dependencies, and ordering via [`SsaPass`], [`SsaPassHost`],
//! and [`PassScheduler`], augmented by [`DeobfuscationCapability`] and
//! [`ModificationScope`] for dependency-aware scheduling.
//!
//! **Host Abstractions**: The [`Target`] trait defines the contract between
//! analyssa and the host instruction set. The [`World`] trait provides an
//! interprocedural view of the program under analysis. [`SsaStore`] and
//! [`DirtySet`] provide storage and dirty-tracking.
//!
//! **Utilities**: [`BitSet`] for efficient bit-vector operations in dataflow
//! analyses, [`Runs`] for coordinates held as merged half-open runs,
//! [`PointerSize`] for target pointer width, and event logging
//! ([`Event`], [`EventLog`], [`EventKind`], [`DerivedStats`]) for observing
//! pass transformations.
//!
//! # Feature Flags
//!
//! - **`serde`** (off by default): derives `Serialize`/`Deserialize` across the
//!   IR data model - the operation-kind taxonomy
//!   ([`crate::ir::ops::AtomicRmwOp`], the `Vector*Kind` family,
//!   [`crate::ir::ops::SystemOpKind`], [`crate::ir::ops::SsaOpClass`], …), the
//!   native descriptors ([`crate::ir::ops::NativeInstructionMetadata`],
//!   [`crate::ir::ops::FlagsMask`]), and the SSA graph itself:
//!   [`crate::ir::SsaFunction`] and everything reachable from it
//!   ([`crate::ir::SsaBlock`], [`crate::ir::SsaInstruction`],
//!   [`crate::ir::SsaOp`], [`crate::ir::PhiNode`], [`crate::ir::SsaVariable`],
//!   [`crate::ir::ConstValue`]).
//!
//!   Generic IR types carry `#[serde(bound(...))]`, so `SsaFunction<T>` is
//!   serializable exactly when your [`Target`]'s associated types are. Hosts
//!   that don't serialize the IR are unaffected - the impl simply does not
//!   apply, and no serde bound is forced onto [`Target`].
//!
//!   [`crate::ir::SsaVarId`] serializes as its logical index, not its internal
//!   complement encoding. Maps keyed by [`crate::ir::VariableOrigin`] encode as
//!   `(key, value)` sequences so the IR round-trips in formats that only accept
//!   string map keys (JSON among them).
//!
//!   Not covered: derived views ([`crate::ir::ops::SsaDefs`],
//!   [`crate::ir::ops::MemoryEffect`]), transient pass machinery (builders,
//!   editors, edit reports), and [`crate::ir::ops::SsaFeatureToken`] - its
//!   `&'static str` opcode can serialize but cannot deserialize.
//!
//! # Design Principles
//!
//! - **Target agnosticism**: All IR types are generic over `<T: Target>`;
//!   host-specific metadata is hidden behind associated types.
//! - **Explicit data flow**: Every SSA instruction has explicit operands
//!   (uses) and results (defs), enabling straightforward analysis.
//! - **Thread safety**: Analyses and passes use `&self` with interior
//!   mutability where needed; event logging is lock-free via `boxcar::Vec`.
//! - **Composability**: Passes declare their capabilities and dependencies
//!   through the scheduling framework, supporting automatic ordering.
//!
//! # Usage
//!
//! 1. Implement [`Target`] for your instruction set
//! 2. Implement [`SsaStore`] to manage method storage
//! 3. Optionally implement [`World`] for interprocedural passes
//! 4. Run individual analyses and passes, or use [`PassScheduler`] for
//!    automatic pipeline execution

#![deny(missing_docs)]
#![deny(rustdoc::bare_urls)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(rustdoc::redundant_explicit_links)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::unreachable,
        clippy::todo,
        clippy::unimplemented
    )
)]

pub mod analysis;
pub mod bitset;
pub mod budget;
pub mod capability;
pub mod classes;
mod encoder;
mod error;
pub mod events;
pub mod facts;
pub mod graph;
pub mod heap;
pub mod host;
pub mod image;
pub mod interproc;
pub mod interrupt;
pub mod ir;
pub mod metadata;
pub mod model;
pub mod parallel;
pub mod passes;
mod pointer;
pub mod runs;
pub mod scheduling;
pub mod target;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod vartables;
pub mod world;

pub use bitset::BitSet;
pub use classes::Classes;
pub use error::{Error, Result};
pub use events::{
    DerivedStats, Event, EventBuilder, EventKind, EventListener, EventLog, NullListener,
};
pub use facts::{
    Derivation, FrameObject, FrameSave, FunctionFacts, InstructionFacts, Join, Rewrite,
    StackArguments, Substitution, VariableFacts,
};
pub use host::{DirtySet, SsaStore};
pub use interproc::{CallGraph, SummaryStore, SummaryTransfer};
pub use pointer::PointerSize;
pub use runs::Runs;
pub use scheduling::{
    DeobfuscationCapability, ModificationScope, PassScheduler, PipelineConfig, SsaPass,
    SsaPassHost, Verify,
};
pub use target::{Endianness, Target, TargetManaged, TargetSymbols, TargetTypes, TargetVectors};
#[cfg(any(test, feature = "testing"))]
pub use testing::{MockTarget, MockType};
pub use world::World;

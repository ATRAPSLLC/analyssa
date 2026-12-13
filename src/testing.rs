//! Test fixtures for target-agnostic examples and downstream host tests.
//!
//! These helpers intentionally use [`crate::MockTarget`] so examples and tests
//! can exercise analyssa APIs without depending on a concrete instruction-set host.
//!
//! The module is built for tests only (the `testing` feature): a fixture that
//! cannot be built fails its test at the caller's line, with what went wrong.

#![allow(clippy::panic)] // a fixture that cannot be built fails its test

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{
    PointerSize,
    analysis::{Machine, SsaVerifier, VerifyLevel, image::ImageRead},
    error::Result,
    facts::{
        Derivation, FrameObject, FunctionFacts, InstructionFacts, Join, StackArguments,
        Substitution, VariableFacts,
    },
    interrupt::Interrupt,
    ir::{
        FlagCondition, FlagsMask,
        block::SsaBlock,
        division::DivisionRules,
        exception::{BlockRange, HandlerKind, SsaExceptionHandler},
        float::{FloatFormat, FloatRules},
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder, VectorFaultingLoadSpec},
        instruction::SsaInstruction,
        ops::{
            AccessQualifiers, AtomicAccessWidth, AtomicOrdering, CallInputKey, FenceKind,
            NativeKindedData, SsaOp, SystemOpKind, VectorBinaryKind, VectorCompareKind,
            VectorElement, VectorElementKind, VectorFaultMode, VectorMaskMode, VectorSegmentLayout,
        },
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    target::{
        BooleanStorage, ScalableVectorMaskShape, ScalableVectorShape, Target, TargetManaged,
        TargetSymbols, TargetTypes, TargetVectors, TypeLayout, VectorLaneKind,
        VectorLengthMultiplier, VectorMaskPolicy, VectorMaskShape, VectorShape, VectorTailPolicy,
    },
    world::World,
};

mod differential;
mod image;
mod programs;
mod rewrites;
mod runs;
mod samples;

pub use differential::{
    Baseline, CallSeen, Datum, Differential, Inputs, Memory, Mismatch, Observation, Outcome,
    Verdict,
};
pub use image::BytesImage;
pub use programs::Program;
pub use rewrites::Rewrite;
pub use runs::assert_runs_as_the_graph;
pub use samples::{sample_ops, whole_compute};

/// An interrupt that trips on its `at`th ask, counting from one, and stays
/// tripped; it counts every ask ([`Self::asks`]), so a test can say how soon
/// a loop asked and that it asked no more once told to stop.
#[derive(Debug)]
pub struct TripsAt {
    /// The ask it trips on: `1` is tripped from the start, `usize::MAX` in
    /// effect never.
    at: usize,
    /// Asks so far.
    asks: AtomicUsize,
}

impl TripsAt {
    /// An interrupt that trips on its `at`th ask.
    #[must_use]
    pub const fn new(at: usize) -> Self {
        Self {
            at,
            asks: AtomicUsize::new(0),
        }
    }

    /// How many times it has been asked.
    #[must_use]
    pub fn asks(&self) -> usize {
        self.asks.load(Ordering::Relaxed)
    }
}

impl Interrupt for TripsAt {
    fn interrupted(&self) -> bool {
        self.asks.fetch_add(1, Ordering::Relaxed).saturating_add(1) >= self.at
    }
}

/// A 64-bit machine stating no byte order and no float rule: what an analysis
/// whose test reads neither computes on.
pub const MACHINE: Machine = Machine::new(PointerSize::Bit64, None, FloatRules::NONE)
    .with_division_rules(DivisionRules::CHECKED);

/// Unwraps a fixture-construction [`Result`]; an error fails the test at the
/// caller's line, with the error.
#[track_caller]
fn fixture_result<T>(result: Result<T>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("mock fixture construction failed: {error}"),
    }
}

/// Unwraps a fixture [`Option`]; `None` fails the test at the caller's line,
/// with `message`.
#[track_caller]
fn fixture_option<T>(value: Option<T>, message: &str) -> T {
    match value {
        Some(value) => value,
        None => panic!("{message}"),
    }
}

/// A minimal [`Target`] impl for IR-core unit tests, doctests, and downstream
/// integration tests. Has no dependency on any host metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MockTarget;

/// A [`Target`] that carries host facts, for testing what the IR does with
/// them.
///
/// Identical to [`MockTarget`] in every other respect - it delegates every type
/// question to it - so a test can pair the two and attribute any difference to
/// the facts. The one exception is a symbol from [`FactfulTarget::IMPORTED`]
/// on, which names an import: it has no address in the image, and is bound
/// only where the function's facts say so ([`MockSummary::bound_symbols`]).
///
/// [`MockOrigin`] is shaped like a real host's storage-origin lane: it
/// survives a rename, agrees or gives up on a merge, and is adopted by a
/// survivor that has none of its own. An instruction's original is the address
/// it was lifted from, `0` for one no instruction was, so a test can tell
/// which instruction a row a pass added stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FactfulTarget;

/// Where a value lives, as a host would record it.
///
/// `None` means "not known", which is what a merge of disagreeing operands
/// produces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MockOrigin(pub Option<u8>);

/// What a host records about an instruction: the address it was lifted from,
/// and those of the instructions whose computation it holds
/// ([`InstructionFacts::absorb_computation`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MockSource {
    /// The address the instruction was lifted from; `0` for none.
    pub at: u64,
    /// The addresses of the instructions it absorbed, its own not among them.
    pub absorbed: BTreeSet<u64>,
    /// The addresses of the instructions it stands for, doing their work at
    /// their points too ([`InstructionFacts::absorb_twin`]), its own not
    /// among them.
    pub twins: BTreeSet<u64>,
}

impl MockSource {
    /// The facts of an instruction lifted from `at`, absorbing nothing.
    #[must_use]
    pub const fn at(at: u64) -> Self {
        Self {
            at,
            absorbed: BTreeSet::new(),
            twins: BTreeSet::new(),
        }
    }
}

/// What a host records about a function as a whole.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MockSummary {
    /// A name the host attached to the function.
    pub name: String,
    /// The image reads folds recorded, as `(address, len)`.
    pub image_reads: Vec<(u64, u64)>,
    /// The addresses of the recorded reads whose value control transfers to.
    pub entered_reads: Vec<u64>,
    /// The imports the host proves the loader binds ([`TargetSymbols::symbol_bound`]).
    pub bound_symbols: Vec<u32>,
    /// The records and arrays of the frame the host knows
    /// ([`FunctionFacts::frame_objects`]).
    pub frame_objects: Vec<FrameObject>,
    /// The stack the callers pass the arguments in
    /// ([`FunctionFacts::stack_arguments`]).
    pub stack_arguments: Option<StackArguments>,
}

impl VariableFacts for MockOrigin {
    fn derive(parent: &Self, cause: Derivation) -> Self {
        match cause {
            // A renamed or split value is the same storage under a new id.
            Derivation::Rename | Derivation::LoopSplit | Derivation::EntryValue => *parent,
            // A copy of a value is not the value's storage.
            _ => Self::default(),
        }
    }

    fn join(operands: &mut dyn Iterator<Item = &Self>, _cause: Join) -> Self {
        let mut agreed: Option<Option<u8>> = None;
        for operand in operands {
            match agreed {
                None => agreed = Some(operand.0),
                Some(seen) if seen == operand.0 => {}
                Some(_) => return Self::default(),
            }
        }
        Self(agreed.flatten())
    }

    fn rejoin(&self, operands: &mut dyn Iterator<Item = &Self>, cause: Join) -> Self {
        // A phi placed for a known storage merges that storage, whatever its
        // operands were first bound to.
        if self.0.is_some() {
            *self
        } else {
            Self::join(operands, cause)
        }
    }

    fn absorb(&mut self, replaced: &Self, _cause: Substitution) {
        if self.0.is_none() {
            self.0 = replaced.0;
        }
    }

    fn hold_whole(&mut self, start: &Self, rest: Option<&Self>) {
        if self.0.is_none() && rest.is_none_or(|rest| rest.0.is_some()) {
            self.0 = start.0;
        }
    }
}

impl InstructionFacts for MockSource {
    fn duplicate(&self) -> Self {
        // An address identifies a program point, and a copy is a different
        // point.
        Self::default()
    }

    fn absorb_computation(&mut self, absorbed: &Self) {
        if absorbed.at != 0 && absorbed.at != self.at {
            self.absorbed.insert(absorbed.at);
        }
        self.absorbed
            .extend(absorbed.absorbed.iter().filter(|&&at| at != self.at));
    }

    fn absorb_twin(&mut self, twin: &Self) {
        if twin.at != 0 && twin.at != self.at {
            self.twins.insert(twin.at);
        }
        self.twins
            .extend(twin.twins.iter().filter(|&&at| at != self.at));
        self.absorbed
            .extend(twin.absorbed.iter().filter(|&&at| at != self.at));
    }
}

impl FunctionFacts for MockSummary {
    fn frame_objects(&self) -> &[FrameObject] {
        &self.frame_objects
    }

    fn stack_arguments(&self) -> Option<StackArguments> {
        self.stack_arguments
    }
}

impl FactfulTarget {
    /// The first symbol that names an import, with no address in the image.
    pub const IMPORTED: u32 = 0x8000_0000;

    /// The address a test lifts the instruction at position `index` of block
    /// `block` from ([`Self::lift`]): `(block + 1) * 0x100 + index * 4`, so
    /// no two share one and none is `0`, which stands for no instruction.
    #[must_use]
    pub fn address(block: usize, index: usize) -> u64 {
        let block = u64::try_from(block).unwrap_or(u64::MAX);
        let index = u64::try_from(index).unwrap_or(u64::MAX);
        block
            .saturating_add(1)
            .saturating_mul(0x100)
            .saturating_add(index.saturating_mul(4))
    }

    /// Gives each instruction of `ssa` its own address ([`Self::address`]),
    /// as a host lifting it would.
    pub fn lift(ssa: &mut SsaFunction<Self>) {
        for (block, rows) in ssa.blocks_mut().iter_mut().enumerate() {
            for (index, row) in rows.instructions_mut().iter_mut().enumerate() {
                row.set_original(Self::address(block, index));
            }
        }
    }

    /// The instructions of `ssa` that stand for none ([`Self::lift`]), by
    /// block and position, with their operations: where a pass added a row
    /// without stating whose work it does.
    #[must_use]
    pub fn unsourced(ssa: &SsaFunction<Self>) -> Vec<(usize, usize, SsaOp<Self>)> {
        ssa.blocks()
            .iter()
            .enumerate()
            .flat_map(|(block, rows)| {
                rows.instructions()
                    .iter()
                    .enumerate()
                    .filter(|(_, row)| *row.original() == 0)
                    .map(move |(index, row)| (block, index, row.op().clone()))
            })
            .collect()
    }
}

impl TargetTypes for FactfulTarget {
    type TypeRef = u32;

    type MethodRef = u32;

    type FieldRef = u32;

    type SigRef = u32;

    type SymbolRef = u32;

    type ExceptionKind = u32;

    type Type = MockType;

    type VariableFacts = MockOrigin;

    type InstructionFacts = MockSource;

    type FunctionFacts = MockSummary;

    type OriginalInstruction = u64;

    type LocalSignature = ();

    type Capability = ();
}

impl TargetVectors for FactfulTarget {
    fn vector_shape(t: &Self::Type) -> Option<VectorShape> {
        MockTarget::vector_shape(t)
    }

    fn scalable_vector_shape(t: &Self::Type) -> Option<ScalableVectorShape> {
        MockTarget::scalable_vector_shape(t)
    }

    fn vector_type(shape: VectorShape) -> Option<Self::Type> {
        MockTarget::vector_type(shape)
    }

    fn scalable_vector_type(shape: ScalableVectorShape) -> Option<Self::Type> {
        MockTarget::scalable_vector_type(shape)
    }

    fn vector_lane_type(shape: VectorShape) -> Option<Self::Type> {
        MockTarget::vector_lane_type(shape)
    }

    fn scalable_vector_lane_type(shape: ScalableVectorShape) -> Option<Self::Type> {
        MockTarget::scalable_vector_lane_type(shape)
    }

    fn vector_mask_shape(t: &Self::Type) -> Option<VectorMaskShape> {
        MockTarget::vector_mask_shape(t)
    }

    fn scalable_vector_mask_shape(t: &Self::Type) -> Option<ScalableVectorMaskShape> {
        MockTarget::scalable_vector_mask_shape(t)
    }

    fn vector_mask_type(shape: VectorMaskShape) -> Option<Self::Type> {
        MockTarget::vector_mask_type(shape)
    }

    fn scalable_vector_mask_type(shape: ScalableVectorMaskShape) -> Option<Self::Type> {
        MockTarget::scalable_vector_mask_type(shape)
    }
}

impl TargetManaged for FactfulTarget {
    fn field_member_index(field: &Self::FieldRef) -> Option<u32> {
        MockTarget::field_member_index(field)
    }
}

impl TargetSymbols for FactfulTarget {
    fn symbol_address(symbol: &Self::SymbolRef) -> Option<i64> {
        if *symbol >= Self::IMPORTED {
            return None;
        }
        MockTarget::symbol_address(symbol)
    }

    fn symbol_bound(facts: &Self::FunctionFacts, symbol: &Self::SymbolRef) -> bool {
        facts.bound_symbols.contains(symbol)
    }

    fn symbol_at(address: u64) -> Option<Self::SymbolRef> {
        MockTarget::symbol_at(address)
    }

    fn pointer_type(bytes: u32) -> Option<Self::Type> {
        MockTarget::pointer_type(bytes)
    }
}

impl Target for FactfulTarget {
    fn type_layout(ty: &Self::Type, ptr_size: PointerSize) -> Option<TypeLayout> {
        MockTarget::type_layout(ty, ptr_size)
    }

    fn record_image_read(facts: &mut Self::FunctionFacts, read: ImageRead<Self>) -> bool {
        facts.image_reads.push((read.address, read.len));
        if read.entered {
            facts.entered_reads.push(read.address);
        }
        true
    }

    fn ptr_bytes(&self) -> u32 {
        MockTarget.ptr_bytes()
    }

    fn synthetic_instruction() -> Self::OriginalInstruction {
        0
    }

    fn unknown_type() -> Self::Type {
        MockTarget::unknown_type()
    }

    fn is_boolean(t: &Self::Type) -> bool {
        MockTarget::is_boolean(t)
    }

    fn boolean_storage(t: &Self::Type) -> Option<BooleanStorage> {
        MockTarget::boolean_storage(t)
    }

    fn is_integer(t: &Self::Type) -> bool {
        MockTarget::is_integer(t)
    }

    fn is_floating(t: &Self::Type) -> bool {
        MockTarget::is_floating(t)
    }

    fn is_signed(t: &Self::Type) -> bool {
        MockTarget::is_signed(t)
    }

    fn is_pointer(t: &Self::Type) -> bool {
        MockTarget::is_pointer(t)
    }

    fn is_reference(t: &Self::Type) -> bool {
        MockTarget::is_reference(t)
    }

    fn is_unknown(t: &Self::Type) -> bool {
        MockTarget::is_unknown(t)
    }

    fn admits_copy(from: &Self::Type, to: &Self::Type) -> bool {
        MockTarget::admits_copy(from, to)
    }

    fn bit_width(t: &Self::Type) -> Option<u32> {
        MockTarget::bit_width(t)
    }

    fn integer_type(bits: u32, signed: bool) -> Option<Self::Type> {
        MockTarget::integer_type(bits, signed)
    }

    fn float_type(format: FloatFormat) -> Option<Self::Type> {
        MockTarget::float_type(format)
    }

    fn float_format(t: &Self::Type) -> Option<FloatFormat> {
        MockTarget::float_format(t)
    }

    fn instruction_mnemonic(_instr: &Self::OriginalInstruction) -> &'static str {
        MockTarget::instruction_mnemonic(&())
    }

    fn instruction_rva(instr: &Self::OriginalInstruction) -> u64 {
        *instr
    }

    fn handler_kind(flags: &Self::ExceptionKind) -> HandlerKind {
        MockTarget::handler_kind(flags)
    }

    fn handler_resumes_protected(flags: &Self::ExceptionKind) -> bool {
        MockTarget::handler_resumes_protected(flags)
    }

    fn static_access_runs_initializer(field: &Self::FieldRef) -> bool {
        MockTarget::static_access_runs_initializer(field)
    }
}

/// Tiny stand-in type used to verify the IR core can carry an opaque
/// `T::Type` without depending on a host's type system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MockType {
    /// Unknown or intentionally unspecified type.
    Unknown,
    /// One-bit signed integer test type.
    I1,
    /// 8-bit integer test type.
    I8,
    /// 16-bit integer test type.
    I16,
    /// 32-bit integer test type.
    I32,
    /// 64-bit integer test type.
    I64,
    /// 8-bit unsigned integer test type.
    U8,
    /// 16-bit unsigned integer test type.
    U16,
    /// 32-bit unsigned integer test type.
    U32,
    /// 64-bit unsigned integer test type.
    U64,
    /// 128-bit unsigned integer test type, wider than any scalar constant.
    U128,
    /// 64-bit floating-point test type.
    F64,
    /// bfloat16 test type, the format a width does not name.
    BF16,
    /// x87 80-bit extended test type.
    F80,
    /// Managed-reference test type.
    Ref,
    /// Native-pointer test type.
    Ptr,
    /// 32-bit pointer test type, narrower than the native pointer: what an
    /// address-size override addresses through.
    Ptr32,
    /// 128-bit vector of four 32-bit integer lanes.
    V4I32,
    /// 128-bit vector of two 64-bit floating-point lanes.
    V2F64,
    /// 64-bit vector of sixteen 4-bit integer lanes, as RISC-V's `xperm4`
    /// reads a register.
    V16I4,
    /// 64-bit vector of four 16-bit integer lanes, a narrowing of
    /// [`Self::V4I32`].
    V4I16,
    /// 32-bit vector of four 8-bit integer lanes, a narrowing of
    /// [`Self::V4I16`].
    V4I8,
    /// 512-bit vector of two 256-bit integer lanes: lanes wider than any one
    /// integer, as a move of a wide register states its whole.
    V2I256,
    /// 64-bit vector of one 64-bit integer lane, as AArch64 views a `d`
    /// register's scalar for a lane move.
    V1I64,
    /// 128-bit vector of two 64-bit integer lanes, an AArch64 `q` register's
    /// doubleword lanes.
    V2I64,
    /// 128-bit vector of one 128-bit integer lane, an AArch64 `q` register's
    /// storage.
    V1I128,
    /// 1024-bit vector of 128 byte lanes: a vector of more bytes than a
    /// 64-bit mask has bits, as an x86 AMX tile is (16 rows of 64 bytes).
    V128I8,
    /// Four-lane vector mask represented as one bit per lane.
    Mask4,
    /// Runtime-scalable vector of at least four 32-bit integer lanes.
    NxV4I32,
    /// Runtime-scalable predicate mask of at least four lanes.
    NxMask4,
    /// Runtime-scalable vector of at least eight 32-bit integer lanes.
    NxV8I32,
    /// Logical Boolean test type, distinct from a signed one-bit integer.
    Bool,
}

impl fmt::Display for MockType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown => write!(f, "unknown"),
            Self::I1 => write!(f, "i1"),
            Self::I8 => write!(f, "i8"),
            Self::I16 => write!(f, "i16"),
            Self::I32 => write!(f, "i32"),
            Self::I64 => write!(f, "i64"),
            Self::U8 => write!(f, "u8"),
            Self::U16 => write!(f, "u16"),
            Self::U32 => write!(f, "u32"),
            Self::U64 => write!(f, "u64"),
            Self::U128 => write!(f, "u128"),
            Self::F64 => write!(f, "f64"),
            Self::BF16 => write!(f, "bf16"),
            Self::F80 => write!(f, "f80"),
            Self::Ref => write!(f, "ref"),
            Self::Ptr => write!(f, "ptr"),
            Self::Ptr32 => write!(f, "ptr32"),
            Self::V4I32 => write!(f, "v4i32"),
            Self::V16I4 => write!(f, "v16i4"),
            Self::V4I16 => write!(f, "v4i16"),
            Self::V4I8 => write!(f, "v4i8"),
            Self::V2I256 => write!(f, "v2i256"),
            Self::V1I64 => write!(f, "v1i64"),
            Self::V2I64 => write!(f, "v2i64"),
            Self::V1I128 => write!(f, "v1i128"),
            Self::V128I8 => write!(f, "v128i8"),
            Self::V2F64 => write!(f, "v2f64"),
            Self::Mask4 => write!(f, "mask4"),
            Self::NxV4I32 => write!(f, "nxv4i32"),
            Self::NxV8I32 => write!(f, "nxv8i32"),
            Self::Bool => write!(f, "bool"),
            Self::NxMask4 => write!(f, "nxmask4"),
        }
    }
}

impl TargetTypes for MockTarget {
    type TypeRef = u32;

    type MethodRef = u32;

    type FieldRef = u32;

    type SigRef = u32;

    type SymbolRef = u32;

    type ExceptionKind = u32;

    type Type = MockType;

    type VariableFacts = ();

    type InstructionFacts = ();

    type FunctionFacts = MockSummary;

    type OriginalInstruction = ();

    type LocalSignature = ();

    type Capability = ();
}

impl TargetVectors for MockTarget {
    fn vector_shape(t: &Self::Type) -> Option<VectorShape> {
        match t {
            MockType::V4I32 => VectorShape::new(4, VectorLaneKind::Integer, 32, 128),
            MockType::V16I4 => VectorShape::new(16, VectorLaneKind::Integer, 4, 64),
            MockType::V4I16 => VectorShape::new(4, VectorLaneKind::Integer, 16, 64),
            MockType::V4I8 => VectorShape::new(4, VectorLaneKind::Integer, 8, 32),
            MockType::V2I256 => VectorShape::new(2, VectorLaneKind::Integer, 256, 512),
            MockType::V1I64 => VectorShape::new(1, VectorLaneKind::Integer, 64, 64),
            MockType::V2I64 => VectorShape::new(2, VectorLaneKind::Integer, 64, 128),
            MockType::V1I128 => VectorShape::new(1, VectorLaneKind::Integer, 128, 128),
            MockType::V128I8 => VectorShape::new(128, VectorLaneKind::Integer, 8, 1024),
            MockType::V2F64 => {
                VectorShape::new(2, VectorLaneKind::Float(FloatFormat::Double), 64, 128)
            }
            _ => None,
        }
    }

    fn scalable_vector_shape(t: &Self::Type) -> Option<ScalableVectorShape> {
        match t {
            MockType::NxV4I32 | MockType::NxV8I32 => ScalableVectorShape::new(
                if *t == MockType::NxV4I32 { 4 } else { 8 },
                VectorLaneKind::Integer,
                32,
                VectorLengthMultiplier::one(),
                VectorTailPolicy::Agnostic,
                VectorMaskPolicy::Agnostic,
            ),
            _ => None,
        }
    }

    fn vector_type(shape: VectorShape) -> Option<Self::Type> {
        match shape {
            VectorShape {
                lane_count: 4,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 32,
                total_bits: 128,
            } => Some(MockType::V4I32),
            VectorShape {
                lane_count: 16,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 4,
                total_bits: 64,
            } => Some(MockType::V16I4),
            VectorShape {
                lane_count: 4,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 16,
                total_bits: 64,
            } => Some(MockType::V4I16),
            VectorShape {
                lane_count: 4,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 8,
                total_bits: 32,
            } => Some(MockType::V4I8),
            VectorShape {
                lane_count: 2,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 256,
                total_bits: 512,
            } => Some(MockType::V2I256),
            VectorShape {
                lane_count: 1,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 64,
                total_bits: 64,
            } => Some(MockType::V1I64),
            VectorShape {
                lane_count: 2,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 64,
                total_bits: 128,
            } => Some(MockType::V2I64),
            VectorShape {
                lane_count: 1,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 128,
                total_bits: 128,
            } => Some(MockType::V1I128),
            VectorShape {
                lane_count: 128,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 8,
                total_bits: 1024,
            } => Some(MockType::V128I8),
            VectorShape {
                lane_count: 2,
                lane_kind: VectorLaneKind::Float(FloatFormat::Double),
                lane_bits: 64,
                total_bits: 128,
            } => Some(MockType::V2F64),
            _ => None,
        }
    }

    fn scalable_vector_type(shape: ScalableVectorShape) -> Option<Self::Type> {
        match shape {
            ScalableVectorShape {
                min_lane_count,
                lane_kind: VectorLaneKind::Integer,
                lane_bits: 32,
                length_multiplier,
                tail_policy: VectorTailPolicy::Agnostic,
                mask_policy: VectorMaskPolicy::Agnostic,
            } if length_multiplier == VectorLengthMultiplier::one() => match min_lane_count {
                4 => Some(MockType::NxV4I32),
                8 => Some(MockType::NxV8I32),
                _ => None,
            },
            _ => None,
        }
    }

    fn vector_lane_type(shape: VectorShape) -> Option<Self::Type> {
        match shape.lane_kind {
            VectorLaneKind::Integer if shape.lane_bits == 32 => Some(MockType::I32),
            VectorLaneKind::Float(FloatFormat::Double) => Some(MockType::F64),
            _ => None,
        }
    }

    fn scalable_vector_lane_type(shape: ScalableVectorShape) -> Option<Self::Type> {
        match shape.lane_kind {
            VectorLaneKind::Integer if shape.lane_bits == 32 => Some(MockType::I32),
            VectorLaneKind::Float(FloatFormat::Double) => Some(MockType::F64),
            _ => None,
        }
    }

    fn vector_mask_shape(t: &Self::Type) -> Option<VectorMaskShape> {
        match t {
            MockType::Mask4 => VectorMaskShape::new(4, 1),
            _ => None,
        }
    }

    fn scalable_vector_mask_shape(t: &Self::Type) -> Option<ScalableVectorMaskShape> {
        match t {
            MockType::NxMask4 => ScalableVectorMaskShape::new(4, 1, VectorLengthMultiplier::one()),
            _ => None,
        }
    }

    fn vector_mask_type(shape: VectorMaskShape) -> Option<Self::Type> {
        if shape.lane_count == 4 && shape.lane_bits == 1 {
            Some(MockType::Mask4)
        } else {
            None
        }
    }

    fn scalable_vector_mask_type(shape: ScalableVectorMaskShape) -> Option<Self::Type> {
        if shape.min_lane_count == 4
            && shape.lane_bits == 1
            && shape.length_multiplier == VectorLengthMultiplier::one()
        {
            Some(MockType::NxMask4)
        } else {
            None
        }
    }
}

impl TargetManaged for MockTarget {
    fn field_member_index(field: &Self::FieldRef) -> Option<u32> {
        // The mock field reference *is* its member index, with
        // [`MOCK_FIELD_UNRESOLVED`] reserved to model a host that could not
        // recover one - the case that must fall back to a field-insensitive
        // whole-object alias.
        (*field != MOCK_FIELD_UNRESOLVED).then_some(*field)
    }
}

impl TargetSymbols for MockTarget {
    fn call_stack_input() -> Option<CallInputKey> {
        Some(MOCK_CALL_STACK_INPUT)
    }

    fn symbol_address(symbol: &Self::SymbolRef) -> Option<i64> {
        Some(i64::from(*symbol))
    }

    fn symbol_at(address: u64) -> Option<Self::SymbolRef> {
        u32::try_from(address).ok()
    }

    fn method_at(address: u64) -> Option<Self::MethodRef> {
        u32::try_from(address).ok()
    }

    fn pointer_type(bytes: u32) -> Option<Self::Type> {
        match bytes {
            8 => Some(MockType::Ptr),
            4 => Some(MockType::Ptr32),
            _ => None,
        }
    }
}

impl Target for MockTarget {
    fn type_layout(ty: &Self::Type, ptr_size: PointerSize) -> Option<TypeLayout> {
        Some(TypeLayout::of::<Self>(ty, ptr_size))
    }

    fn ptr_bytes(&self) -> u32 {
        8
    }

    fn synthetic_instruction() -> Self::OriginalInstruction {}

    fn unknown_type() -> Self::Type {
        MockType::Unknown
    }

    fn is_boolean(t: &Self::Type) -> bool {
        matches!(t, MockType::Bool)
    }

    fn boolean_storage(t: &Self::Type) -> Option<BooleanStorage> {
        Self::is_boolean(t).then_some(BooleanStorage::BYTE)
    }

    fn is_integer(t: &Self::Type) -> bool {
        matches!(
            t,
            MockType::Bool
                | MockType::I1
                | MockType::I8
                | MockType::I16
                | MockType::I32
                | MockType::I64
                | MockType::U8
                | MockType::U16
                | MockType::U32
                | MockType::U64
                | MockType::U128
        )
    }

    fn is_floating(t: &Self::Type) -> bool {
        matches!(t, MockType::F64 | MockType::BF16 | MockType::F80)
    }

    fn float_format(t: &Self::Type) -> Option<FloatFormat> {
        match t {
            MockType::F64 => Some(FloatFormat::Double),
            MockType::BF16 => Some(FloatFormat::BFloat16),
            MockType::F80 => Some(FloatFormat::X87Extended),
            _ => None,
        }
    }

    fn is_signed(t: &Self::Type) -> bool {
        matches!(
            t,
            MockType::I1
                | MockType::I8
                | MockType::I16
                | MockType::I32
                | MockType::I64
                | MockType::F64
        )
    }

    fn is_pointer(t: &Self::Type) -> bool {
        matches!(t, MockType::Ptr | MockType::Ptr32)
    }

    fn is_reference(t: &Self::Type) -> bool {
        matches!(t, MockType::Ref)
    }

    fn is_unknown(t: &Self::Type) -> bool {
        matches!(t, MockType::Unknown)
    }

    fn admits_copy(from: &Self::Type, to: &Self::Type) -> bool {
        Self::copy_keeps_bits(from, to)
    }

    fn bit_width(t: &Self::Type) -> Option<u32> {
        match t {
            MockType::I1 | MockType::Bool => Some(1),
            MockType::I8 | MockType::U8 => Some(8),
            MockType::I16 | MockType::U16 => Some(16),
            MockType::I32 | MockType::U32 | MockType::V4I8 | MockType::Ptr32 => Some(32),
            MockType::I64
            | MockType::U64
            | MockType::F64
            | MockType::V16I4
            | MockType::V4I16
            | MockType::V1I64 => Some(64),
            MockType::BF16 => Some(16),
            MockType::F80 => Some(80),
            MockType::V4I32
            | MockType::V2F64
            | MockType::U128
            | MockType::V2I64
            | MockType::V1I128 => Some(128),
            MockType::V2I256 => Some(512),
            MockType::V128I8 => Some(1024),
            MockType::Mask4 | MockType::NxMask4 => Some(4),
            _ => None,
        }
    }

    fn float_type(format: FloatFormat) -> Option<Self::Type> {
        match format {
            FloatFormat::Double => Some(MockType::F64),
            FloatFormat::BFloat16 => Some(MockType::BF16),
            FloatFormat::X87Extended => Some(MockType::F80),
            _ => None,
        }
    }

    fn integer_type(bits: u32, signed: bool) -> Option<Self::Type> {
        Some(match (bits, signed) {
            (8, false) => MockType::U8,
            (8, true) => MockType::I8,
            (16, false) => MockType::U16,
            (16, true) => MockType::I16,
            (32, false) => MockType::U32,
            (32, true) => MockType::I32,
            (64, false) => MockType::U64,
            (64, true) => MockType::I64,
            (128, false) => MockType::U128,
            _ => return None,
        })
    }

    fn instruction_mnemonic(_instr: &Self::OriginalInstruction) -> &'static str {
        "<mock>"
    }

    fn instruction_rva(_instr: &Self::OriginalInstruction) -> u64 {
        0
    }

    fn handler_kind(flags: &Self::ExceptionKind) -> HandlerKind {
        // The mock `ExceptionKind` is a bare `u32`, so it needs a stated
        // convention to mean anything: `0 = Catch, 1 = Filter, 2 = Finally,
        // 3 = Fault`, `4 = a catch's continuation`, and anything else is a
        // catch. Fixtures across the crate spell a plain catch clause
        // `flags: 0`.
        match flags {
            1 => HandlerKind::Filter,
            2 => HandlerKind::Finally,
            3 => HandlerKind::Fault,
            _ => HandlerKind::Catch,
        }
    }

    fn handler_resumes_protected(flags: &Self::ExceptionKind) -> bool {
        *flags == 4
    }

    fn static_access_runs_initializer(field: &Self::FieldRef) -> bool {
        // The mock's static fields are cells no initializer guards, as a
        // script's globals are, except the managed fields of
        // [`MOCK_FIELDS_INITIALIZED`].
        MOCK_FIELDS_INITIALIZED.contains(field)
    }
}

/// Mock [`TargetTypes::FieldRef`] value denoting a field whose member index the host
/// could not recover.
///
/// [`TargetManaged::field_member_index`] maps every other value to itself, so tests
/// use this sentinel to exercise the field-insensitive fallback path.
pub const MOCK_FIELD_UNRESOLVED: u32 = u32::MAX;

/// The implicit input [`MockTarget`] carries the stack pointer a call is made
/// with in ([`TargetSymbols::call_stack_input`]): a stack position, never a value the
/// callee is handed.
pub const MOCK_CALL_STACK_INPUT: CallInputKey = CallInputKey::new(31);

/// Mock [`TargetTypes::FieldRef`] values denoting a managed runtime's static
/// fields, each of a type whose initializer its first access may run.
///
/// [`MockTarget::static_access_runs_initializer`] answers `false` for every
/// other field, as for a script's global (an NSIS `$0`, a PascalScript
/// variable), so a test of a type initializer names its fields from here.
pub const MOCK_FIELDS_INITIALIZED: Range<u32> = 0x4000_0000..0x8000_0000;

/// Minimal [`World`] implementation backed by deterministic collections.
///
/// This is useful for testing interprocedural passes that only need method
/// reachability and dead-method marking.
pub struct MockWorld {
    all: Vec<u32>,
    entries: Vec<u32>,
    callees: BTreeMap<u32, Vec<u32>>,
    dead: RefCell<BTreeSet<u32>>,
}

impl MockWorld {
    /// Creates a mock world from method IDs, entry points, and call edges.
    ///
    /// Groups the flat `edges` list into a per-caller callee map so
    /// [`callees`](World::callees) answers in one lookup; the dead set starts
    /// empty and grows only through [`mark_dead`](World::mark_dead).
    ///
    /// # Arguments
    ///
    /// * `all` - Every method ID the world knows about.
    /// * `entries` - The subset of methods that are entry points (reachability roots).
    /// * `edges` - Call edges as `(caller, callee)` pairs.
    #[must_use]
    pub fn new(
        all: impl IntoIterator<Item = u32>,
        entries: impl IntoIterator<Item = u32>,
        edges: impl IntoIterator<Item = (u32, u32)>,
    ) -> Self {
        let mut callees: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (from, to) in edges {
            callees.entry(from).or_default().push(to);
        }
        Self {
            all: all.into_iter().collect(),
            entries: entries.into_iter().collect(),
            callees,
            dead: RefCell::new(BTreeSet::new()),
        }
    }

    /// Returns the methods marked dead so far.
    #[must_use]
    pub fn dead_set(&self) -> BTreeSet<u32> {
        self.dead.borrow().clone()
    }
}

impl World<MockTarget> for MockWorld {
    fn all_methods(&self) -> Vec<u32> {
        self.all.clone()
    }

    fn entry_points(&self) -> Vec<u32> {
        self.entries.clone()
    }

    fn callees(&self, method: &u32) -> Vec<u32> {
        self.callees.get(method).cloned().unwrap_or_default()
    }

    fn is_dead(&self, method: &u32) -> bool {
        self.dead.borrow().contains(method)
    }

    fn mark_dead(&self, method: &u32) {
        self.dead.borrow_mut().insert(*method);
    }
}

/// Returns a mock `i32` temporary definition specification.
#[must_use]
pub const fn mock_i32() -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(MockType::I32)
}

/// Returns a mock `i64` temporary definition specification.
#[must_use]
pub const fn mock_i64() -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(MockType::I64)
}

/// Returns a mock native pointer temporary definition specification.
#[must_use]
pub const fn mock_ptr() -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(MockType::Ptr)
}

/// Returns a mock managed reference temporary definition specification.
#[must_use]
pub const fn mock_ref() -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(MockType::Ref)
}

/// Returns a mock `v4i32` vector temporary definition specification.
#[must_use]
pub const fn mock_v4i32() -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(MockType::V4I32)
}

/// Returns a mock four-lane vector mask temporary definition specification.
#[must_use]
pub const fn mock_mask4() -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(MockType::Mask4)
}

/// Creates a one-block `MockTarget` SSA function that returns an `i32` constant.
///
/// The smallest well-formed fixture there is - one block, one constant, one
/// return - for tests that need a valid function they do not otherwise inspect.
///
/// # Arguments
///
/// * `value` - The `i32` constant the single block returns.
///
/// # Returns
///
/// A finished one-block SSA function.
#[must_use]
pub fn const_i32_return(value: i32) -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    fixture_result(builder.in_block(0, |block| {
        let dest = block.const_i32(SsaDefSpec::local(0, MockType::I32), value)?;
        block.ret(Some(dest))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Creates a scalar rewrite fixture for optimization pass tests.
///
/// The fixture contains constants, algebraic identities, duplicate expressions,
/// reassociation opportunities, strength-reduction opportunities, copy chains,
/// a dead definition, and a constant branch.
#[must_use]
pub fn scalar_rewrite_fixture() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 12);
    builder.ensure_block(2);
    let copied = fixture_result(builder.in_block(0, |block| {
        let x = block.const_i32(mock_i32(), 7)?;
        let zero = block.const_i32(mock_i32(), 0)?;
        let scale = block.const_i32(mock_i32(), 8)?;
        let c2 = block.const_i32(mock_i32(), 2)?;
        let sum = block.add(mock_i32(), x, zero)?;
        let duplicate_sum = block.add(mock_i32(), zero, x)?;
        let reassoc_inner = block.add(mock_i32(), duplicate_sum, c2)?;
        let reassoc_outer = block.add(mock_i32(), reassoc_inner, scale)?;
        let shifted = block.mul(mock_i32(), reassoc_outer, scale)?;
        let copied = block.copy(mock_i32(), shifted)?;
        let _unused = block.const_i32(mock_i32(), 99)?;
        let branch_const = block.const_bool(mock_i32(), true)?;
        block.branch(branch_const, 1, 2)?;
        let _ = sum;
        Ok(copied)
    }));
    fixture_result(builder.in_block(1, |block| {
        block.ret(Some(copied))?;
        Ok(())
    }));
    fixture_result(builder.in_block(2, |block| {
        let value = block.const_i32(mock_i32(), 0)?;
        block.ret(Some(value))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Creates a diamond CFG fixture with a merge phi.
///
/// The entry branches on a constant to two arms that each define an `i32`, then
/// both jump to a join block whose phi merges the two values and returns the
/// result - the minimal shape that exercises phi placement at a control-flow
/// merge.
#[must_use]
pub fn diamond_phi_fixture() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 4);
    builder.ensure_block(3);
    fixture_result(builder.in_block(0, |block| {
        let condition = block.const_bool(mock_i32(), true)?;
        block.branch(condition, 1, 2)?;
        Ok(())
    }));
    let left = fixture_result(builder.in_block(1, |block| {
        let value = block.const_i32(mock_i32(), 10)?;
        block.jump(3)?;
        Ok(value)
    }));
    let right = fixture_result(builder.in_block(2, |block| {
        let value = block.const_i32(mock_i32(), 20)?;
        block.jump(3)?;
        Ok(value)
    }));
    fixture_result(builder.in_block(3, |block| {
        let merged = block.phi(SsaDefSpec::local(0, MockType::I32), [(1, left), (2, right)])?;
        block.ret(Some(merged))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// [`diamond_phi_fixture`] over a target that carries host facts.
///
/// The same shape, so the only difference between the two is whether the
/// facts machinery has anything to do. That is what makes them comparable:
/// a benchmark of the pair measures the mechanism and nothing else, and the
/// claim it checks is that a host carrying `()` is not charged for it.
#[must_use]
pub fn factful_diamond_phi_fixture() -> SsaFunction<FactfulTarget> {
    /// An `i32` temporary on the facts-carrying target.
    const fn tmp() -> SsaDefSpec<FactfulTarget> {
        SsaDefSpec::tmp(MockType::I32)
    }

    let mut builder = SsaFunctionBuilder::<FactfulTarget>::new(0, 4);
    builder.ensure_block(3);
    fixture_result(builder.in_block(0, |block| {
        let condition = block.const_bool(tmp(), true)?;
        block.branch(condition, 1, 2)?;
        Ok(())
    }));
    let left = fixture_result(builder.in_block(1, |block| {
        let value = block.const_i32(tmp(), 10)?;
        block.jump(3)?;
        Ok(value)
    }));
    let right = fixture_result(builder.in_block(2, |block| {
        let value = block.const_i32(tmp(), 20)?;
        block.jump(3)?;
        Ok(value)
    }));
    fixture_result(builder.in_block(3, |block| {
        let merged = block.phi(SsaDefSpec::local(0, MockType::I32), [(1, left), (2, right)])?;
        block.ret(Some(merged))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Builds a function with one protected region and one handler that rejoins
/// the normal path.
///
/// ```text
///        B0  entry                    clause: try   [1, 2)
///        |                                    handler B2
///        B1  protected (try body)
///       /  \                          B1 -> B3 is the terminator edge;
///      /    B2  handler entry         nothing names B2, so it is reachable
///     |    /                          only because the runtime dispatches.
///      \  /
///        B3  join, return
/// ```
///
/// The shape is the smallest one that distinguishes the questions this crate
/// gets wrong when the exception table is ignored: B2 has no terminator
/// predecessor, B3 is a join with one normal and one exceptional predecessor,
/// and a value defined in B1 is visible at B3 on the normal path but must not
/// be assumed to hold in B2.
#[must_use]
pub fn try_catch_fixture() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 4);
    builder.ensure_block(3);
    fixture_result(builder.in_block(0, |block| {
        block.const_i32(mock_i32(), 1)?;
        block.jump(1)?;
        Ok(())
    }));
    fixture_result(builder.in_block(1, |block| {
        block.const_i32(SsaDefSpec::local(0, MockType::I32), 2)?;
        block.jump(3)?;
        Ok(())
    }));
    fixture_result(builder.in_block(2, |block| {
        block.const_i32(SsaDefSpec::local(0, MockType::I32), 3)?;
        block.jump(3)?;
        Ok(())
    }));
    fixture_result(builder.in_block(3, |block| {
        block.ret(None)?;
        Ok(())
    }));

    let mut ssa = fixture_result(builder.finish());
    ssa.set_exception_handlers(vec![SsaExceptionHandler {
        flags: 0,
        try_offset: 0,
        try_length: 0,
        handler_offset: 0,
        handler_length: 0,
        class_token_or_filter: 0,
        protected_range: BlockRange::new(1, 2),
        handler_range: BlockRange::new(2, 3),
        filter_range: None,
        selector: None,
        guards_itself: false,
    }]);
    ssa
}

/// Creates a loop fixture with a deferred backedge phi operand.
///
/// A counter phi in the loop header takes its initial value from the entry and
/// its incremented value back from the loop body; the backedge operand is added
/// after the body is built - the pattern that exercises phi operands which
/// cannot be filled in at definition time.
#[must_use]
pub fn loop_counter_fixture() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 2);
    builder.ensure_block(2);
    let zero = fixture_result(builder.in_block(0, |block| {
        let zero = block.const_i32(mock_i32(), 0)?;
        block.jump(1)?;
        Ok(zero)
    }));
    let (counter, next) = fixture_result(builder.in_block(1, |block| {
        let counter = block.empty_phi(SsaDefSpec::local(0, MockType::I32))?;
        let one = block.const_i32(mock_i32(), 1)?;
        let next = block.add(mock_i32(), counter, one)?;
        let limit = block.const_i32(mock_i32(), 4)?;
        let keep_going = block.clt(mock_i32(), next, limit, false)?;
        block.branch(keep_going, 1, 2)?;
        Ok((counter, next))
    }));
    fixture_result(builder.add_phi_operand(1, counter, 0, zero));
    fixture_result(builder.add_phi_operand(1, counter, 1, next));
    fixture_result(builder.in_block(2, |block| {
        block.ret(Some(counter))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Builds a single-block function of `instructions` chained additions.
///
/// A size-parameterized fixture for cost curves: the per-instruction terms
/// (snapshot copying, use recomputation) grow with `instructions` while the
/// per-block and phi-placement terms stay fixed, so pairing this with
/// [`diamond_chain_fixture`] separates the two.
///
/// The chain is a genuine def-use dependency - each add consumes the previous
/// result - so no pass can fold it away and the shape survives optimization.
///
/// # Arguments
///
/// * `instructions` - Number of chained additions to emit in the single block.
#[must_use]
pub fn straight_line_fixture(instructions: usize) -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 2);
    fixture_result(builder.in_block(0, |block| {
        let mut acc = block.const_i32(mock_i32(), 1)?;
        let step = block.const_i32(mock_i32(), 1)?;
        for _ in 0..instructions {
            acc = block.add(mock_i32(), acc, step)?;
        }
        block.ret(Some(acc))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Builds a function of `diamonds` sequential diamond regions, each merging
/// through a phi.
///
/// Block count and phi count both grow linearly with `diamonds`, which is the
/// shape that drives the expensive parts of SSA reconstruction - dominance
/// frontiers and phi placement - rather than the flat per-instruction copying
/// that [`straight_line_fixture`] isolates.
///
/// Each diamond branches on a constant and merges the two arms, with one
/// diamond's join block serving as the next diamond's head, giving
/// `3 * diamonds + 1` blocks. The final join block carries the return.
///
/// # Arguments
///
/// * `diamonds` - Number of sequential diamond regions to emit.
#[must_use]
pub fn diamond_chain_fixture(diamonds: usize) -> SsaFunction<MockTarget> {
    let block_count = diamonds.saturating_mul(3).saturating_add(1);
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 2);
    builder.ensure_block(block_count.saturating_sub(1));

    let mut merged: Option<SsaVarId> = None;
    for diamond in 0..diamonds {
        let head = diamond.saturating_mul(3);
        let left_idx = head.saturating_add(1);
        let right_idx = head.saturating_add(2);
        let join_idx = head.saturating_add(3);

        fixture_result(builder.in_block(head, |block| {
            let condition = block.const_bool(mock_i32(), true)?;
            block.branch(condition, left_idx, right_idx)?;
            Ok(())
        }));
        let left = fixture_result(builder.in_block(left_idx, |block| {
            let value = block.const_i32(mock_i32(), 10)?;
            let value = match merged {
                Some(previous) => block.add(mock_i32(), previous, value)?,
                None => value,
            };
            block.jump(join_idx)?;
            Ok(value)
        }));
        let right = fixture_result(builder.in_block(right_idx, |block| {
            let value = block.const_i32(mock_i32(), 20)?;
            let value = match merged {
                Some(previous) => block.add(mock_i32(), previous, value)?,
                None => value,
            };
            block.jump(join_idx)?;
            Ok(value)
        }));
        merged = Some(fixture_result(builder.in_block(join_idx, |block| {
            block.phi(
                SsaDefSpec::local(0, MockType::I32),
                [(left_idx, left), (right_idx, right)],
            )
        })));
    }

    let last = block_count.saturating_sub(1);
    fixture_result(builder.in_block(last, |block| {
        let value = match merged {
            Some(value) => value,
            None => block.const_i32(mock_i32(), 0)?,
        };
        block.ret(Some(value))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Creates a function storing through its argument and then jumping through
/// `blocks` blocks to its return: a memory SSA renaming of two steps a
/// block, so a few hundred blocks ask the interrupt
/// ([`Probe::STEPS`](crate::interrupt::Probe::STEPS)).
#[must_use]
pub fn stored_then_jumps_fixture(blocks: usize) -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let pointer = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::Ptr,
    );
    fixture_result(builder.in_block(0, |block| {
        let value = block.const_i32(mock_i32(), 42)?;
        block.store_indirect(pointer, value, MockType::I32)?;
        block.jump(1)
    }));
    for at in 1..blocks {
        fixture_result(builder.in_block(at, |block| {
            let next = at.saturating_add(1);
            if next < blocks {
                block.jump(next)
            } else {
                block.ret(None)
            }
        }));
    }
    fixture_result(builder.finish())
}

/// Creates a memory fixture with field, indirect, atomic, and fence effects.
#[must_use]
pub fn memory_effect_fixture() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 4);
    fixture_result(builder.in_block(0, |block| {
        let object = block.const_value(mock_ref(), ConstValue::Null)?;
        let addr = block.const_value(mock_ptr(), ConstValue::NativeUInt(0x1000))?;
        let value = block.const_i32(mock_i32(), 100)?;
        block.store_field(object, 1, value)?;
        let loaded = block.load_field(mock_i32(), object, 1)?;
        block.store_indirect(addr, loaded, MockType::I32)?;
        let old = block.atomic_exchange(
            mock_i32(),
            addr,
            value,
            AtomicOrdering::AcqRel,
            AtomicAccessWidth::Bits32,
            AccessQualifiers::FLAT.made_volatile(),
        )?;
        block.fence(FenceKind::Acquire)?;
        block.ret(Some(old))?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Creates a native-effect fixture with flags, a system query of two
/// results, and wide arithmetic.
#[must_use]
pub fn native_effect_fixture() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 4);
    builder.ensure_block(1);
    fixture_result(builder.in_block(0, |block| {
        let left = block.const_i32(mock_i32(), 7)?;
        let right = block.const_i32(mock_i32(), 5)?;
        let (sum, flags) = block.add_with_flags(mock_i32(), mock_i32(), left, right)?;
        let zero = block.read_flags(mock_i32(), flags, FlagsMask::ZERO)?;
        let (_low, _high) = block.wide_mul(mock_i32(), mock_i32(), sum, right, false)?;
        let _identity = block.emit_many_defs(&[mock_i32(), mock_i32()], |outputs| {
            SsaOp::SystemOp(Box::new(NativeKindedData {
                kind: SystemOpKind::CpuId,
                mnemonic: "cpuid".into(),
                metadata: None,
                outputs: outputs.to_vec(),
                inputs: vec![zero],
            }))
        })?;
        block.branch_flags(flags, FlagCondition::Zero, 1, 1)?;
        Ok(())
    }));
    fixture_result(builder.in_block(1, |block| {
        block.ret(None)?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Creates a SIMD fixture covering vector arithmetic, masks, faulting loads, and segments.
#[must_use]
pub fn vector_simd_fixture() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 4);
    fixture_result(builder.in_block(0, |block| {
        let addr = block.const_value(mock_ptr(), ConstValue::NativeUInt(0x3000))?;
        let scalar = block.const_i32(mock_i32(), 9)?;
        let vector = block.vector_splat(mock_v4i32(), scalar, MockType::V4I32)?;
        let loaded = block.vector_load(mock_v4i32(), addr, MockType::V4I32)?;
        let added = block.vector_binary(
            mock_v4i32(),
            vector,
            loaded,
            VectorBinaryKind::Add,
            VectorElement {
                kind: VectorElementKind::Integer,
                bits: 32,
                scalar: false,
                signed: None,
                rounding: None,
            },
        )?;
        let mask = block.vector_compare(
            mock_mask4(),
            added,
            loaded,
            VectorCompareKind::Eq,
            VectorElement::default(),
        )?;
        let (_faulting, fault) = block.vector_faulting_load(VectorFaultingLoadSpec {
            dest_def: mock_v4i32(),
            fault_def: Some(mock_mask4()),
            addr,
            mask: Some(mask),
            passthrough: Some(added),
            vector_type: MockType::V4I32,
            fault_mode: VectorFaultMode::FirstFault,
            mask_mode: VectorMaskMode::Merge,
        })?;
        let segments = block.vector_segment_load(
            &[mock_v4i32(), mock_v4i32()],
            addr,
            Some(mask),
            MockType::V4I32,
            2,
            VectorSegmentLayout::Interleaved,
        )?;
        block.vector_segment_store(
            addr,
            segments,
            Some(mask),
            MockType::V4I32,
            2,
            VectorSegmentLayout::Interleaved,
        )?;
        block.ret(fault)?;
        Ok(())
    }));
    fixture_result(builder.finish())
}

/// Verifies SSA at [`VerifyLevel::Full`] and panics with labeled errors.
pub fn assert_mock_valid_full<T: Target>(ssa: &SsaFunction<T>, label: &str) {
    let errors = SsaVerifier::new(ssa).verify(VerifyLevel::Full);
    assert!(errors.is_empty(), "{label} verifier errors: {errors:?}");
}

/// Verifies SSA at [`VerifyLevel::Standard`] and panics with labeled errors.
pub fn assert_mock_valid_standard<T: Target>(ssa: &SsaFunction<T>, label: &str) {
    let errors = SsaVerifier::new(ssa).verify(VerifyLevel::Standard);
    assert!(errors.is_empty(), "{label} verifier errors: {errors:?}");
}

/// Verifies SSA at [`VerifyLevel::Quick`] and panics with labeled errors.
pub fn assert_mock_valid_quick<T: Target>(ssa: &SsaFunction<T>, label: &str) {
    let errors = SsaVerifier::new(ssa).verify(VerifyLevel::Quick);
    assert!(errors.is_empty(), "{label} verifier errors: {errors:?}");
}

/// Runs a mock pass, validates both Full verifier boundaries, and returns whether it changed SSA.
pub fn run_mock_pass_boundary<F>(ssa: &mut SsaFunction<MockTarget>, label: &str, run: F) -> bool
where
    F: FnOnce(&mut SsaFunction<MockTarget>) -> bool,
{
    assert_mock_valid_full(ssa, &format!("{label} before"));
    let changed = run(ssa);
    ssa.recompute_uses();
    assert_mock_valid_full(ssa, &format!("{label} after"));
    changed
}

/// Runs a mock cleanup pass, validates Quick input and Full output.
pub fn run_mock_cleanup_boundary<F>(ssa: &mut SsaFunction<MockTarget>, label: &str, run: F) -> bool
where
    F: FnOnce(&mut SsaFunction<MockTarget>) -> bool,
{
    assert_mock_valid_quick(ssa, &format!("{label} before"));
    let changed = run(ssa);
    ssa.recompute_uses();
    assert_mock_valid_full(ssa, &format!("{label} after"));
    changed
}

/// Runs a mock cleanup pass for deliberately malformed input and validates Full output.
pub fn run_mock_malformed_cleanup_boundary<F>(
    ssa: &mut SsaFunction<MockTarget>,
    label: &str,
    run: F,
) -> bool
where
    F: FnOnce(&mut SsaFunction<MockTarget>) -> bool,
{
    let changed = run(ssa);
    ssa.recompute_uses();
    assert_mock_valid_full(ssa, &format!("{label} after"));
    changed
}

/// Runs a mock pass over deliberately malformed input, asserting only that it
/// returns.
///
/// The boundary helpers above verify what goes in and what comes out, which is
/// the contract for well-formed IR. A test that hands a pass IR the verifier
/// rejects - a terminator naming no block, a def site naming no instruction -
/// is asserting the other half of the contract: a pass tolerates such a
/// function rather than aborting the process, and is free to leave it exactly
/// as malformed as it found it.
pub fn run_mock_malformed_boundary<F>(ssa: &mut SsaFunction<MockTarget>, run: F) -> bool
where
    F: FnOnce(&mut SsaFunction<MockTarget>) -> bool,
{
    let changed = run(ssa);
    ssa.recompute_uses();
    changed
}

/// Runs a mock normalization pass, validates Standard input and Full output.
pub fn run_mock_normalization_boundary<F>(
    ssa: &mut SsaFunction<MockTarget>,
    label: &str,
    run: F,
) -> bool
where
    F: FnOnce(&mut SsaFunction<MockTarget>) -> bool,
{
    assert_mock_valid_standard(ssa, &format!("{label} before"));
    let changed = run(ssa);
    ssa.recompute_uses();
    assert_mock_valid_full(ssa, &format!("{label} after"));
    changed
}

/// Runs a mock pass, applies lightweight repair, validates, and returns whether it changed SSA.
pub fn run_mock_pass_repaired_boundary<F>(
    ssa: &mut SsaFunction<MockTarget>,
    label: &str,
    run: F,
) -> bool
where
    F: FnOnce(&mut SsaFunction<MockTarget>) -> bool,
{
    assert_mock_valid_full(ssa, &format!("{label} before"));
    let changed = run(ssa);
    if changed {
        ssa.repair_ssa();
    } else {
        ssa.recompute_uses();
    }
    assert_mock_valid_full(ssa, &format!("{label} after repair"));
    changed
}

/// Returns the number of mock SSA instructions matching `predicate`.
pub fn mock_op_count<F>(ssa: &SsaFunction<MockTarget>, mut predicate: F) -> usize
where
    F: FnMut(&SsaOp<MockTarget>) -> bool,
{
    ssa.iter_instructions()
        .filter(|(_, _, instr)| predicate(instr.op()))
        .count()
}

/// Asserts that at least one mock SSA instruction matches `predicate`.
pub fn assert_mock_has_op<F>(ssa: &SsaFunction<MockTarget>, label: &str, predicate: F)
where
    F: FnMut(&SsaOp<MockTarget>) -> bool,
{
    assert!(
        mock_op_count(ssa, predicate) > 0,
        "{label} should be present"
    );
}

/// Asserts that no mock SSA instruction matches `predicate`.
pub fn assert_mock_no_op<F>(ssa: &SsaFunction<MockTarget>, label: &str, predicate: F)
where
    F: FnMut(&SsaOp<MockTarget>) -> bool,
{
    assert_eq!(mock_op_count(ssa, predicate), 0, "{label} should be absent");
}

/// Returns a mock SSA instruction operation by block and instruction index.
#[must_use]
pub fn mock_op_at(ssa: &SsaFunction<MockTarget>, block: usize, instr: usize) -> &SsaOp<MockTarget> {
    fixture_option(
        ssa.block(block)
            .and_then(|ssa_block| ssa_block.instruction(instr))
            .map(|instruction| instruction.op()),
        "mock instruction should exist",
    )
}

/// Returns a mock SSA block terminator operation by block index.
#[must_use]
pub fn mock_terminator_at(ssa: &SsaFunction<MockTarget>, block: usize) -> &SsaOp<MockTarget> {
    fixture_option(
        ssa.block(block)
            .and_then(|ssa_block| ssa_block.control_terminator()),
        "mock terminator should exist",
    )
}

/// A one-block mock function whose variable `i` has type `types[i]`, defined
/// by whichever of `ops(vars)` defines it, or on entry when none does.
///
/// # Returns
///
/// The function and its variables, in `types`' order.
pub fn function_of(
    types: &[MockType],
    ops: impl FnOnce(&[SsaVarId]) -> Vec<SsaOp<MockTarget>>,
) -> (SsaFunction<MockTarget>, Vec<SsaVarId>) {
    let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
    let vars: Vec<SsaVarId> = types
        .iter()
        .enumerate()
        .map(|(index, var_type)| {
            ssa.create_variable(
                VariableOrigin::Local(u16::try_from(index).unwrap_or(u16::MAX)),
                0,
                DefSite::entry(),
                *var_type,
            )
        })
        .collect();
    let mut block: SsaBlock<MockTarget> = SsaBlock::new(0);
    for op in ops(&vars) {
        block.add_instruction(SsaInstruction::synthetic(op));
    }
    ssa.add_block(block);
    ssa.refresh_def_sites();
    ssa.recompute_uses();
    (ssa, vars)
}

/// Appends a synthetic `i32` local definition to a mock SSA function.
pub fn create_i32_local(
    ssa: &mut SsaFunction<MockTarget>,
    block: usize,
    instruction: usize,
) -> SsaVarId {
    ssa.create_variable(
        VariableOrigin::Local(instruction as u16),
        0,
        DefSite::instruction(block, instruction),
        MockType::I32,
    )
}

/// One link of a [`MockConversionChain`]: an `IntConv` reading the variable the
/// previous link defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MockConvLink {
    /// The type this conversion targets, which is also the declared type of the
    /// variable it defines.
    pub target: MockType,
    /// Whether the conversion reads its operand as unsigned (zero-extension
    /// rather than sign-extension).
    pub unsigned: bool,
    /// Whether the conversion checks overflow (CIL `conv.ovf.*`). A checked
    /// conversion has an observable effect and may never be removed.
    pub overflow_check: bool,
}

impl MockConvLink {
    /// Builds an unchecked conversion to `target` with the given signedness.
    #[must_use]
    pub const fn new(target: MockType, unsigned: bool) -> Self {
        Self {
            target,
            unsigned,
            overflow_check: false,
        }
    }

    /// Builds an overflow-checked conversion to `target`.
    #[must_use]
    pub const fn checked(target: MockType, unsigned: bool) -> Self {
        Self {
            target,
            unsigned,
            overflow_check: true,
        }
    }
}

/// A straight-line chain of integer conversions, of any depth, for exercising
/// the conversion-collapse rule.
///
/// [`build`](Self::build) lays out one block:
///
/// ```text
/// 0: v0 = arg0                          // the source, typed `source`
/// 1: v1 = (links[0].target) v0
/// 2: v2 = (links[1].target) v1
/// ...
/// n: vn = (links[n-1].target) v(n-1)    // the outer conversion
/// n+1: return vn
/// ```
///
/// # Variable naming
///
/// [`var`](Self::var) is indexed by *variable*, not by link: `var(i)` is `vi`,
/// so `var(0)` is the source (also spelled [`source`](Self::source)) and link
/// `k` defines `var(k + 1)`. A chain of `n` links therefore has variables
/// `var(0)..=var(n)`, and a walk that stops "at the first link" has reached
/// `var(n - 1)`, not `var(n)`. Every depth assertion in the tree is stated in
/// these terms.
///
/// # Panics
///
/// Aborts the process - like every other fixture in this module - when `links`
/// is empty (there would be no outer conversion) or when [`var`](Self::var) is
/// asked for an index past the chain.
#[derive(Debug, Clone)]
pub struct MockConversionChain {
    /// The built function.
    ssa: SsaFunction<MockTarget>,
    /// `v0..=vn`, in chain order, source first.
    vars: Vec<SsaVarId>,
    /// The outermost conversion, i.e. the instruction at `outer_index`.
    outer: SsaOp<MockTarget>,
    /// Block and instruction index of the outer conversion.
    outer_index: (usize, usize),
}

impl MockConversionChain {
    /// Builds a chain of conversions over a `source`-typed argument, a value
    /// nothing is known of, so no rule folds the chain to a constant.
    ///
    /// See the type documentation for the layout and for what `var(i)` names.
    ///
    /// # Arguments
    ///
    /// * `source` - Type of the chain's source argument, `var(0)`.
    /// * `links` - The conversions to apply in order, innermost first; the last
    ///   link is the outermost conversion a pass examines.
    ///
    /// # Returns
    ///
    /// A built chain exposing the function and per-variable accessors.
    #[must_use]
    pub fn build(source: MockType, links: &[MockConvLink]) -> Self {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 1);
        let mut vars = Vec::with_capacity(links.len().saturating_add(1));
        let mut types = Vec::with_capacity(links.len().saturating_add(1));
        types.push(source);
        types.extend(links.iter().map(|link| link.target));
        for (index, var_type) in types.iter().enumerate() {
            vars.push(ssa.create_variable(
                VariableOrigin::Local(u16::try_from(index).unwrap_or(u16::MAX)),
                0,
                DefSite::instruction(0, index),
                *var_type,
            ));
        }

        let source_var = fixture_option(vars.first().copied(), "the chain has a source variable");
        let mut block: SsaBlock<MockTarget> = SsaBlock::new(0);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::LoadArg {
            dest: source_var,
            arg_index: 0,
        }));

        let mut operand = source_var;
        let mut outer = None;
        for (index, link) in links.iter().enumerate() {
            let dest = fixture_option(
                vars.get(index.saturating_add(1)).copied(),
                "every link defines a variable",
            );
            let op = SsaOp::IntConv {
                dest,
                operand,
                target: link.target,
                overflow_check: link.overflow_check,
                unsigned: link.unsigned,
            };
            block.add_instruction(SsaInstruction::synthetic(op.clone()));
            outer = Some(op);
            operand = dest;
        }
        block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(operand))));
        ssa.add_block(block);
        ssa.recompute_uses();

        Self {
            ssa,
            vars,
            outer: fixture_option(
                outer,
                "a mock conversion chain needs at least one link to have an outer conversion",
            ),
            outer_index: (0, links.len()),
        }
    }

    /// Returns the built function.
    #[must_use]
    pub const fn function(&self) -> &SsaFunction<MockTarget> {
        &self.ssa
    }

    /// Returns the built function for in-place damage - a stale def site, an
    /// extra instruction - that the layout itself cannot express.
    pub const fn function_mut(&mut self) -> &mut SsaFunction<MockTarget> {
        &mut self.ssa
    }

    /// Consumes the fixture and returns the function, for passes that take it
    /// by value.
    #[must_use]
    pub fn into_function(self) -> SsaFunction<MockTarget> {
        self.ssa
    }

    /// Returns the chain's source variable, `var(0)`.
    #[must_use]
    pub fn source(&self) -> SsaVarId {
        self.var(0)
    }

    /// Returns `v{index}`: `var(0)` is the source and link `k` defines
    /// `var(k + 1)`.
    #[must_use]
    pub fn var(&self, index: usize) -> SsaVarId {
        fixture_option(
            self.vars.get(index).copied(),
            "the chain has no variable at that index",
        )
    }

    /// Returns the outermost conversion - the op a pass sees as the candidate.
    #[must_use]
    pub fn outer_op(&self) -> SsaOp<MockTarget> {
        self.outer.clone()
    }

    /// Returns the block and instruction index of the outermost conversion.
    #[must_use]
    pub const fn outer_index(&self) -> (usize, usize) {
        self.outer_index
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Endianness, ir::ConstValue, target::TargetManaged};

    /// The size-parameterized benchmark fixtures must be verifier-valid at every
    /// size, including the degenerate zero case - a benchmark built on invalid
    /// SSA measures repair of garbage rather than of real code.
    #[test]
    fn scaling_fixtures_are_valid_at_every_size() {
        for n in [0usize, 1, 2, 5, 32] {
            let straight = straight_line_fixture(n);
            assert_mock_valid_full(&straight, &format!("straight_line({n})"));

            let diamonds = diamond_chain_fixture(n);
            assert_mock_valid_full(&diamonds, &format!("diamond_chain({n})"));
            assert_eq!(
                diamonds.block_count(),
                n.saturating_mul(3).saturating_add(1),
                "diamond_chain({n}) block count"
            );
        }
    }

    /// Pins that `MockTarget` answers every core `Target` query without
    /// reaching for any host metadata.
    #[test]
    fn mock_target_does_not_pull_in_host_metadata() {
        assert_eq!(MockTarget.ptr_bytes(), 8);
        assert_eq!(MockTarget.endianness(), Endianness::Little);
        assert!(MockTarget::is_integer(&MockType::I32));
        assert!(!MockTarget::is_integer(&MockType::Ref));
        assert!(MockTarget::is_floating(&MockType::F64));
        assert!(MockTarget::is_signed(&MockType::I64));
        assert!(MockTarget::is_pointer(&MockType::Ptr));
        assert!(MockTarget::is_reference(&MockType::Ref));
        assert!(MockTarget::is_unknown(&MockType::Unknown));
        assert_eq!(MockTarget::bit_width(&MockType::I64), Some(64));
        assert_eq!(MockTarget::unknown_type(), MockType::Unknown);
        let _: () = MockTarget::synthetic_instruction();
        assert_eq!(MockTarget::instruction_mnemonic(&()), "<mock>");
        assert_eq!(MockTarget::instruction_rva(&()), 0);
        assert_eq!(MockTarget::handler_kind(&0), HandlerKind::Catch);
        assert_eq!(MockTarget::handler_kind(&1), HandlerKind::Filter);
        assert_eq!(MockTarget::handler_kind(&2), HandlerKind::Finally);
        assert_eq!(MockTarget::handler_kind(&3), HandlerKind::Fault);
    }

    /// Pins that the default `Target` type-inference and constant-conversion
    /// hooks all return `None` for the mock, which supplies none of them.
    #[test]
    fn default_type_hooks_are_absent_and_integer_conversions_share_the_kernel() {
        let value = ConstValue::<MockTarget>::I32(1);

        assert_eq!(MockTarget::result_type_for_const(&value), None);
        assert_eq!(MockTarget::comparison_result_type(), None);
        assert_eq!(MockTarget::arithmetic_result_type(), None);
        assert_eq!(MockTarget::native_int_result_type(), None);
        assert_eq!(MockTarget::ckfinite_result_type(), None);
        assert_eq!(MockTarget::function_ptr_result_type(), None);
        assert_eq!(MockTarget::object_result_type(), None);
        assert_eq!(MockTarget::value_type_from_ref(&1), None);
        assert_eq!(MockTarget::byref_value_type_from_ref(&1), None);
        assert_eq!(MockTarget::byref_class_type_from_ref(&1), None);
        assert_eq!(
            MockTarget::convert_const(&value, &MockType::I64, false, MockTarget.ptr_bytes()),
            Some(ConstValue::I64(1))
        );
        assert_eq!(
            MockTarget::convert_const_checked(
                &value,
                &MockType::I64,
                false,
                MockTarget.ptr_bytes()
            ),
            Some(ConstValue::I64(1))
        );
        assert_eq!(
            MockTarget::evaluate_int_conv(1, &MockType::I64, false, MockTarget.ptr_bytes()),
            Some(ConstValue::I64(1))
        );
    }

    /// Pins `MockWorld`'s method, entry, and edge queries, its default
    /// reverse-topological ordering, and dead-method marking.
    #[test]
    fn mock_world_basic_queries() {
        let world = MockWorld::new([1u32, 2, 3, 4], [1u32], [(1u32, 2), (2, 3)]);

        assert_eq!(world.all_methods(), vec![1, 2, 3, 4]);
        assert_eq!(world.entry_points(), vec![1]);
        assert_eq!(world.callees(&1), vec![2]);
        assert_eq!(world.callees(&2), vec![3]);
        // Components arrive callee-first: with 1 -> 2 -> 3 and 4 isolated,
        // every component is a singleton and 3 must precede 2, which must
        // precede 1. The default derives this from `callees`, so a host gets
        // the ordering without supplying one.
        let components = world.methods_reverse_topological();
        assert_eq!(components.len(), 4, "four singleton components");
        assert!(
            components.iter().all(|component| component.len() == 1),
            "nothing here is mutually recursive"
        );
        let flat: Vec<u32> = components.into_iter().flatten().collect();
        let position = |method: u32| flat.iter().position(|m| *m == method);
        assert!(position(3) < position(2), "callee 3 precedes caller 2");
        assert!(position(2) < position(1), "callee 2 precedes caller 1");
        assert_eq!(flat.len(), 4);
        assert!(world.callees(&4).is_empty());
        assert!(!world.is_dead(&4));

        world.mark_dead(&4);
        assert!(world.is_dead(&4));
        assert_eq!(world.dead_set(), [4u32].into_iter().collect());
    }

    /// Pins that [`const_i32_return`] yields one variable and a two-instruction
    /// block (the constant and the return).
    #[test]
    fn const_i32_return_builds_valid_fixture() {
        let ssa = const_i32_return(42);

        assert_eq!(ssa.variables().len(), 1);
        assert_eq!(
            ssa.block(0).map(|block| block.instructions().len()),
            Some(2)
        );
    }
}

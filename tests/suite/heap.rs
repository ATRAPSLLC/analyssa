//! What a host's rows keep alive on the heap ([`HeapBytes`]).

use std::mem::size_of;

use analyssa::{
    heap::HeapBytes,
    ir::{
        AccessMode, CallAccess, CallEffects, CallInputKey, CallLocation, CallMemory,
        CallTermination, Capture, ElementTable, FloatBits, FloatExceptions, FloatFormat,
        FrameOrigin, PointeeExtent, PointerReach, VectorConst,
        ops::{AccessQualifiers, Computation, Locality, NativeInstructionMetadata, SystemOpKind},
    },
    target::{ScalableVectorMaskShape, ScalableVectorShape},
    testing::MockTarget,
};

/// A type that states the heap it keeps alive.
const fn states_its_heap<T: HeapBytes + ?Sized>() {}

/// **Every analyssa type a host's row reaches states its heap.** A row holds
/// call effects and input keys, vector and float constants, intrinsic
/// computations and system operations, access qualifiers, native metadata and
/// scalable vector shapes;
/// a type added to that set without an implementation does not compile here.
#[test]
fn every_type_a_row_reaches_states_its_heap() {
    states_its_heap::<CallEffects<MockTarget>>();
    states_its_heap::<CallMemory<MockTarget>>();
    states_its_heap::<CallAccess<MockTarget>>();
    states_its_heap::<CallLocation<MockTarget>>();
    states_its_heap::<Capture>();
    states_its_heap::<PointerReach>();
    states_its_heap::<PointeeExtent>();
    states_its_heap::<FrameOrigin>();
    states_its_heap::<AccessMode>();
    states_its_heap::<CallTermination>();
    states_its_heap::<VectorConst>();
    states_its_heap::<ElementTable>();
    states_its_heap::<NativeInstructionMetadata>();
    states_its_heap::<ScalableVectorShape>();
    states_its_heap::<ScalableVectorMaskShape>();
    states_its_heap::<CallInputKey>();
    states_its_heap::<FloatBits>();
    states_its_heap::<FloatFormat>();
    states_its_heap::<FloatExceptions>();
    states_its_heap::<Locality>();
    states_its_heap::<AccessQualifiers>();
    states_its_heap::<Computation>();
    states_its_heap::<SystemOpKind>();
}

/// **A call's effects count every buffer they own.** Effects reaching two
/// fields through a list with room for three, capturing every argument but
/// two out of a list with room for four, and reaching one pointee through a
/// list with room for two, keep exactly those three buffers alive; the
/// accesses, the field references and the reaches own nothing further.
#[test]
fn a_calls_effects_count_every_buffer_they_own() {
    let mut accesses: Vec<CallAccess<MockTarget>> = Vec::with_capacity(3);
    accesses.extend([7, 9].map(|field| CallAccess {
        location: CallLocation::Field(field),
        access: AccessMode::Read,
    }));
    let mut kept: Vec<u32> = Vec::with_capacity(4);
    kept.extend([0, 2]);
    let mut reaches: Vec<PointerReach> = Vec::with_capacity(2);
    reaches.push(PointerReach {
        arg: 1,
        extent: PointeeExtent::Bytes(16),
    });
    let effects = CallEffects::<MockTarget> {
        memory: CallMemory::Only(accesses),
        captures: Capture::AnyBut(kept),
        reaches,
        ..CallEffects::unknown()
    };
    let oracle = 3 * size_of::<CallAccess<MockTarget>>()
        + 4 * size_of::<u32>()
        + 2 * size_of::<PointerReach>();
    assert_eq!(effects.heap_bytes(), oracle);
    assert_eq!(CallEffects::<MockTarget>::unknown().heap_bytes(), 0);
}

/// **A vector constant counts its words, native metadata its text and
/// bytes.** A 256-bit constant holds a word stating its lanes and four
/// 64-bit words of value on the heap; metadata
/// naming its architecture and keeping two raw bytes owns both buffers.
#[test]
fn a_vector_constant_counts_its_words_and_metadata_its_buffers() {
    let vector = VectorConst::zeroed(64, 4).expect("a 256-bit vector");
    assert_eq!(vector.heap_bytes(), (1 + 256 / 64) * 8);
    let architecture = String::from("x86");
    let raw_bytes = vec![0x90u8, 0xc3];
    let metadata = NativeInstructionMetadata {
        address: Some(0x1000),
        architecture: Some(architecture.clone()),
        raw_bytes: raw_bytes.clone(),
    };
    assert_eq!(
        metadata.heap_bytes(),
        architecture.capacity() + raw_bytes.capacity()
    );
    let table = ElementTable::new(2, vec![1, 0, 2, 0]).expect("two 2-byte elements");
    assert_eq!(table.heap_bytes(), 4, "an element table owns its bytes");
}

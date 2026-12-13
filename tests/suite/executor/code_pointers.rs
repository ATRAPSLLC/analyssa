//! The bytes behind a pointer naming code are no byte observation.
//!
//! A function pointer handed to a call (`__libc_start_main`'s `main`, a
//! `qsort` comparator, a thread's start routine, a window procedure), used, or
//! returned names the program's code, not data the program reads. Each test
//! runs twice: under a host that knows a method begins where the pointer
//! points, which observes nothing there, and under a host that knows none,
//! which observes the bytes, so the rule rests on the host's knowledge alone.

use analyssa::{
    analysis::{
        context::AnalysisContext,
        execution::{CallResolver, CodeRelifter, ProcessEnvironment, StaticExecution, StaticFacts},
        image::Mutability,
    },
    ir::{
        Callee,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        value::ConstValue,
    },
    testing::{BytesImage, MACHINE, MockTarget, MockType},
};

/// Where a function of the image begins.
const CODE_AT: u64 = 0x1000;

/// The function's code.
const CODE: &[u8] = b"\x55\x48\x89\xe5\x31\xc0\x5d\xc3";

/// A string literal beside the code, at no method's entry: data, even where
/// it lies among code, as a Delphi literal in its code section does.
const LITERAL_AT: u64 = 0x1010;

/// The literal.
const LITERAL: &[u8] = b"literal\0";

/// Writable memory where the run writes code of its own.
const WRITTEN_AT: u64 = 0x2000;

/// The code the run writes there.
const WRITTEN: [u8; 2] = [0x90, 0xc3];

/// The method the call hands its pointers to, whose body no host knows.
const CONSUMER: u32 = 7;

/// The method a host knowing the code knows at each of its entries.
const METHOD: u32 = 100;

/// A host that knows a method begins at each of `entries`.
struct Host {
    entries: &'static [u64],
}

impl CallResolver<MockTarget> for Host {
    fn method_at(&self, address: u64) -> Option<u32> {
        self.entries.contains(&address).then_some(METHOD)
    }
}

impl ProcessEnvironment<MockTarget> for Host {}

impl CodeRelifter<MockTarget> for Host {}

/// The entries a host knowing the code knows.
const ENTRIES: &[u64] = &[CODE_AT, WRITTEN_AT];

/// The code and the literal, read-only, and writable memory for the run.
fn image() -> BytesImage {
    BytesImage::new()
        .with_span(CODE_AT, CODE, Mutability::ReadOnly)
        .with_span(LITERAL_AT, LITERAL, Mutability::ReadOnly)
        .with_unread_span(WRITTEN_AT, 16, Mutability::Writable)
        .with_number_offset(0)
}

fn tmp(ty: MockType) -> SsaDefSpec<MockTarget> {
    SsaDefSpec::tmp(ty)
}

/// Runs `ssa` under a host knowing `entries`.
fn run(ssa: &SsaFunction<MockTarget>, entries: &'static [u64]) -> StaticFacts<MockTarget> {
    let image = image();
    let context = AnalysisContext::new(MACHINE).with_image(&image);
    let facts = StaticExecution::new(ssa, &context)
        .with_host(&Host { entries })
        .run();
    assert!(facts.is_complete(), "{:?}", facts.completion());
    facts
}

/// `consumer(code, literal)`, as `__libc_start_main(main, ...)` or
/// `qsort(base, n, size, compare)` hands a function on beside data.
fn hands_on_code() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder
        .in_block(0, |b| {
            let code = b.const_value(tmp(MockType::U64), ConstValue::U64(CODE_AT))?;
            let literal = b.const_value(tmp(MockType::U64), ConstValue::U64(LITERAL_AT))?;
            b.call_void(Callee::Direct(CONSUMER), vec![code, literal])?;
            b.ret(None)
        })
        .expect("the test fixture holds");
    builder.finish().expect("the test fixture holds")
}

/// Writes [`WRITTEN`] at [`WRITTEN_AT`], loads its first byte back and
/// returns the pointer: code a run writes, used and handed back.
fn writes_code() -> SsaFunction<MockTarget> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder
        .in_block(0, |b| {
            let at = b.const_value(tmp(MockType::U64), ConstValue::U64(WRITTEN_AT))?;
            let word = b.const_value(
                tmp(MockType::U16),
                ConstValue::U16(u16::from_le_bytes(WRITTEN)),
            )?;
            b.store_indirect(at, word, MockType::U16)?;
            b.load_indirect(tmp(MockType::U8), at, MockType::U8)?;
            b.ret(Some(at))
        })
        .expect("the test fixture holds");
    builder.finish().expect("the test fixture holds")
}

/// The bytes each argument of the call shows, by argument.
fn arguments(facts: &StaticFacts<MockTarget>) -> Vec<(usize, Vec<u8>)> {
    facts
        .calls()
        .into_iter()
        .flat_map(|(_, arguments)| arguments)
        .map(|bytes| (bytes.argument, bytes.bytes.clone()))
        .collect()
}

/// **A function pointer a call is handed shows no bytes; data beside it
/// does.** The call is handed the entry of a function and a literal lying
/// among code; only the literal is observed. The control: a host that knows
/// no method there observes the code's bytes as well.
#[test]
fn a_function_pointer_a_call_is_handed_shows_no_bytes() {
    let ssa = hands_on_code();
    let observed = arguments(&run(&ssa, ENTRIES));
    assert_eq!(observed.len(), 1, "{observed:?}");
    assert!(
        observed
            .iter()
            .any(|(argument, bytes)| *argument == 1 && bytes.starts_with(LITERAL)),
        "{observed:?}"
    );
    let unknown = arguments(&run(&ssa, &[]));
    assert!(
        unknown
            .iter()
            .any(|(argument, bytes)| *argument == 0 && bytes.starts_with(CODE)),
        "the control: {unknown:?}"
    );
}

/// **Code a run writes, used or returned, shows no bytes where a method
/// begins.** The run writes two bytes of code where the host knows a method
/// begins, loads one back and returns the pointer: neither the load nor the
/// return observes them. The control: a host that knows no method there
/// observes both.
#[test]
fn written_code_used_or_returned_shows_no_bytes() {
    let ssa = writes_code();
    let facts = run(&ssa, ENTRIES);
    assert!(facts.uses().is_empty(), "{:?}", facts.uses());
    assert!(facts.returned_bytes().is_none());
    let unknown = run(&ssa, &[]);
    assert!(
        unknown
            .uses()
            .iter()
            .any(|(_, used)| used.iter().any(|bytes| bytes.bytes == WRITTEN)),
        "the control: {:?}",
        unknown.uses()
    );
    assert_eq!(
        unknown.returned_bytes().map(|bytes| bytes.bytes.as_slice()),
        Some(WRITTEN.as_slice()),
        "the control"
    );
}

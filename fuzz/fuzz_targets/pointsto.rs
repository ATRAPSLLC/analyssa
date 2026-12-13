//! Fuzzes points-to analysis ([`PointsTo`]) and [`MemorySsa`] on arbitrary SSA functions.
#![no_main]

mod common;

use analyssa::{
    analysis::{AnalysisContext, memory::MemorySsa, pointsto::analyze_function},
    testing::MACHINE,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some(ssa) = common::from_bytes(data) else {
        return;
    };
    let context = AnalysisContext::new(MACHINE);
    let _ = analyze_function(&ssa, &context);
    let _ = MemorySsa::build(&ssa, &context);
});

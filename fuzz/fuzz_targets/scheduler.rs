//! Fuzzes the default pipeline run to its fixpoint over malformed IR.
//!
//! The pipeline runs its passes in rounds until none rewrites anything, with
//! the repairs and the verification between them that a host relies on. One
//! pass at a time on a copy (`pipeline`) cannot reach what only their
//! interaction does: a round that never settles, or an analysis one pass left
//! stale for the next. The pipeline must return on every input.
#![no_main]

use analyssa::{
    analysis::AnalysisContext,
    events::EventLog,
    scheduling::{FunctionPipeline, PassEnv, presets::normalization_spec},
    testing::{MACHINE, MockTarget},
};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
#[allow(
    dead_code,
    reason = "the module is shared; this target decodes and runs the pipeline"
)]
mod common;

fuzz_target!(|data: &[u8]| {
    let Some(mut ssa) = common::from_bytes(data) else {
        return;
    };
    let log: EventLog<MockTarget> = EventLog::new();
    let env = PassEnv::new(&0u32, &log, AnalysisContext::new(MACHINE));
    let _ = FunctionPipeline::new(normalization_spec::<MockTarget>()).run(&mut ssa, &env);
});

//! Fuzzes static execution over malformed IR.
//!
//! The executor runs whatever a frontend produced, on paths it forks and
//! joins, through memory it models: it must return on every input, its work
//! bounded by the budget it is given. The budget here is small, so a campaign
//! explores shapes rather than long runs.
#![no_main]

use analyssa::{
    analysis::{
        AnalysisContext,
        budget::{Budget, WorkBudget},
        execution::StaticExecution,
    },
    testing::MACHINE,
};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
#[allow(
    dead_code,
    reason = "the module is shared; this target decodes and executes"
)]
mod common;

fuzz_target!(|data: &[u8]| {
    let Some(ssa) = common::from_bytes(data) else {
        return;
    };
    let budget = WorkBudget::DEFAULT
        .with_limit(Budget::ExecutionSteps, 4_096)
        .with_limit(Budget::ExecutionDepth, 8)
        .with_limit(Budget::ExecutionPaths, 64);
    let context = AnalysisContext::new(MACHINE).with_budget(budget);
    let _ = StaticExecution::new(&ssa, &context).run();
});

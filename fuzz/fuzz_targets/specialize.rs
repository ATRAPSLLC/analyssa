//! Fuzzes context-sensitive specialization ([`Specializer`]) on arbitrary SSA functions.
#![no_main]

mod common;

use analyssa::{
    analysis::{
        AnalysisContext,
        budget::{Budget, WorkBudget},
        execution::{SpecializationConfig, Specializer},
    },
    testing::MACHINE,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some(ssa) = common::from_bytes(data) else {
        return;
    };
    let budget = WorkBudget::DEFAULT
        .with_limit(Budget::SpecSteps, 256)
        .with_limit(Budget::SpecContexts, 32);
    let context = AnalysisContext::new(MACHINE).with_budget(budget);
    let _ = Specializer::new(&ssa, &context)
        .with_config(SpecializationConfig {
            require_profitable: false,
            ..SpecializationConfig::default()
        })
        .run();
});

//! Fuzzes the normalization passes over malformed IR.
//!
//! Passes run on whatever a frontend produced, and a frontend fed a hostile
//! binary produces IR no compiler would emit. A pass must not panic on it; the
//! checked-edit boundary is allowed to reject the edit, but the process must
//! survive.
//!
//! Each pass runs on its own copy, so one pass's rewrite cannot mask another's
//! crash.

#![no_main]

use std::collections::BTreeMap;

use analyssa::{
    analysis::budget::WorkBudget, ir::function::SsaConstructOptions, passes, testing::Rewrite,
};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
mod common;

fuzz_target!(|data: &[u8]| {
    let Some(ssa) = common::from_bytes(data) else {
        return;
    };
    for rewrite in Rewrite::all() {
        let _ = rewrite.apply(&ssa);
    }
    let _ = passes::ranges::analyze(&ssa, &WorkBudget::DEFAULT, &BTreeMap::new());

    // The repairs a scheduler applies after a pass, over the same shapes.
    let mut repaired = ssa.clone();
    repaired.repair_ssa();

    let mut rebuilt = ssa.clone();
    let _ = rebuilt.construct_ssa(&SsaConstructOptions::default());

    let mut canonical = ssa.clone();
    canonical.canonicalize();

    let mut entry = ssa.clone();
    let _ = entry.ensure_entry_has_no_predecessors();
});

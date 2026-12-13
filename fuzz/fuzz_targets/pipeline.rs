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

use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
mod common;

fuzz_target!(|data: &[u8]| {
    if let Some(ssa) = common::from_bytes(data) {
        common::exercise(&ssa);
    }
});

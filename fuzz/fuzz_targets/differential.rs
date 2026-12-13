//! Fuzzes the normalization passes for rewrites that change what a function
//! does.
//!
//! The bytes choose a generated program ([`Program::generate`]); every pass
//! runs over it, and the result runs beside the original on the oracle's
//! inputs ([`Differential`]). A difference on any decided row is a wrong
//! rewrite, reported with both runs.

#![no_main]

use analyssa::testing::{Differential, MACHINE, Program, Rewrite};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut seed = [0u8; 8];
    for (slot, byte) in seed.iter_mut().zip(data) {
        *slot = *byte;
    }
    let Ok(ssa) = Program::generate(u64::from_le_bytes(seed)) else {
        return;
    };
    let baseline = Differential::new(MACHINE).baseline(&ssa);
    for rewrite in Rewrite::all() {
        let after = rewrite.apply(&ssa);
        if let Some(mismatch) = baseline.against(&after).mismatches.first() {
            panic!("{} changed what the program does:\n{mismatch}", rewrite.name());
        }
    }
});

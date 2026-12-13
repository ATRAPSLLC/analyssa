//! Fuzzes decoding a function from arbitrary bytes, and verifying it.
//!
//! A host that stores functions reads them back with `serde`, and a stored
//! function is only as sound as the bytes it was read from: none of the
//! invariants construction keeps holds of one decoded. Decoding must fail or
//! give a function, and the verifier must report what is wrong with it at
//! every level rather than crash on it.
#![no_main]

mod common;

use analyssa::{
    analysis::{SsaVerifier, VerifyLevel},
    ir::function::SsaFunction,
    testing::MockTarget,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(ssa) = serde_json::from_slice::<SsaFunction<MockTarget>>(data) else {
        return;
    };
    let _ = ssa.validate_indices();
    for level in [VerifyLevel::Quick, VerifyLevel::Standard, VerifyLevel::Full] {
        let _ = SsaVerifier::new(&ssa).verify(level);
    }
    let _ = ssa.validate();

    let mut repaired = ssa.clone();
    repaired.repair_ssa();
    repaired.canonicalize();
    common::exercise(&repaired);
});

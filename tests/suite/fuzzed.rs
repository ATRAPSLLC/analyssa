//! The inputs fuzzing found crashes with, replayed through the pipeline
//! target's own decoder and passes.
//!
//! Each file under `tests/fixtures/fuzz/pipeline` is a crash the `pipeline`
//! target once found. The suite embeds every corpus file at compile time and
//! runs what the target runs, so a regression fails here on every hermetic
//! test run rather than only when someone fuzzes.

#[path = "../../fuzz/fuzz_targets/common.rs"]
mod fuzzinput;

/// Checked-in crash inputs from the `pipeline` fuzz target.
const CRASH_INPUTS: &[(&str, &[u8])] = &[
    (
        "crash-2a609a31785a686391fc1be25f8df8c604545206",
        include_bytes!("../fixtures/fuzz/pipeline/crash-2a609a31785a686391fc1be25f8df8c604545206"),
    ),
    (
        "crash-a7aec02de0c434eed59d839a202248da497d279f",
        include_bytes!("../fixtures/fuzz/pipeline/crash-a7aec02de0c434eed59d839a202248da497d279f"),
    ),
    (
        "crash-b44ecabc9c546536e70b4967c097d3be8d682287",
        include_bytes!("../fixtures/fuzz/pipeline/crash-b44ecabc9c546536e70b4967c097d3be8d682287"),
    ),
    (
        "crash-d44ba9f86cbb86f8ba178f2248d6f4d880f4cac0",
        include_bytes!("../fixtures/fuzz/pipeline/crash-d44ba9f86cbb86f8ba178f2248d6f4d880f4cac0"),
    ),
    (
        "crash-f2a82fa956d54288e7b10f468bce9e698e49f60c",
        include_bytes!("../fixtures/fuzz/pipeline/crash-f2a82fa956d54288e7b10f468bce9e698e49f60c"),
    ),
];

/// **Every crash the pipeline target found runs to its end.** Each input is
/// decoded and put through the normalization passes and the scheduler's
/// repairs; none panics, and every input still decodes to a function.
#[test]
fn every_pipeline_crash_found_runs_to_its_end() {
    for &(name, bytes) in CRASH_INPUTS {
        let ssa =
            fuzzinput::from_bytes(bytes).unwrap_or_else(|| panic!("{name} no longer decodes"));
        fuzzinput::exercise(&ssa);
    }
}

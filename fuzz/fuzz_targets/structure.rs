//! Fuzzes structured control-flow recovery against the graph it recovers.
//!
//! Recovery is total: every graph yields a region tree. The tree must also
//! run as the graph does: under every spread of choices the run check makes,
//! the blocks the tree runs are the blocks the graph's walk takes
//! ([`assert_runs_as_the_graph`]). The graph is a drawn function's control
//! flow, with whatever dangling targets, self-loops and irreducible cycles the
//! bytes make.
#![no_main]

use analyssa::{
    analysis::{
        SsaCfg,
        structure::{StructureOptions, structure},
    },
    graph::{GraphBase, NodeId},
    testing::assert_runs_as_the_graph,
};
use libfuzzer_sys::fuzz_target;

#[path = "common.rs"]
#[allow(
    dead_code,
    reason = "the module is shared; this target decodes and structures"
)]
mod common;

fuzz_target!(|data: &[u8]| {
    let Some(ssa) = common::from_bytes(data) else {
        return;
    };
    let cfg = SsaCfg::from_ssa(&ssa);
    let options = StructureOptions::bare(cfg.node_count(), &[]);
    let entry = NodeId::new(0);
    let recovered = structure(&cfg, entry, &options);
    assert_runs_as_the_graph(&cfg, entry, &options, &recovered);
});

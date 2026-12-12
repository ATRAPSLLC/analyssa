//! The tests that measure what a piece of work allocates: one binary of their
//! own, because the allocator that measures it is the process's
//! (`measuring`), installed for every test the binary holds.

// A test that cannot go on fails at its own line with what it was missing,
// and the binary's other tests run on. The library's lints keep `expect`,
// `unwrap` and `panic` out of the library, where they would end a host.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

mod boundaries;
mod equalities;
mod folds;
mod frame;
mod measuring;

mod largeids;
mod phis;
mod placeholder;
mod pointsto;
mod predecessors;
mod rebuild;
mod reconstruction;
mod threading;
mod vector_bytes;

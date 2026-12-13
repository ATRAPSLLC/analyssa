//! The points-to solver propagates what a location gained since it was last
//! taken off the worklist, not everything it holds.
//!
//! Each time a location came off the worklist, every constraint on it was
//! replayed against its whole points-to set, cloned: a location gaining one
//! pointee per round, as one a chain of moved pointers each feeds does, paid
//! for its whole set each round, the square of what it ends up holding. The
//! measure is the bytes every allocation of the solve asks for together, at
//! two sizes: doubling the chain may double them, not quadruple them.

use analyssa::{
    analysis::{
        AnalysisContext, Constraint,
        pointsto::{Object, Shift, solve},
    },
    testing::MACHINE,
};

use crate::measuring::{Allocations, measured};

/// Links in the shorter chain.
const LINKS: u32 = 1_000;

/// Links in the longer chain, twice as many.
const LONG_LINKS: u32 = 2_000;

/// A chain of `links` pointers, each the one before it moved a byte on from
/// the first byte of the image, all copied into one pointer that escapes and
/// is read through.
fn chain(links: u32) -> Vec<Constraint> {
    let merged = links.saturating_add(1);
    let read = links.saturating_add(2);
    let mut constraints = vec![Constraint::Points {
        ptr: 0,
        object: Object::Image,
        offset: 0,
    }];
    for link in 1..links {
        constraints.push(Constraint::Offset {
            dst: link,
            src: link.saturating_sub(1),
            by: Shift::Bytes(1),
        });
    }
    for link in 0..links {
        constraints.push(Constraint::Copy {
            dst: merged,
            src: link,
        });
    }
    constraints.push(Constraint::Escape { ptr: merged });
    constraints.push(Constraint::Load {
        dst: read,
        ptr: merged,
    });
    constraints
}

/// **Solving a chain merged into one escaping pointer allocates in proportion
/// to the chain.**
#[test]
fn solving_a_merged_chain_allocates_in_proportion_to_it() {
    let bytes = |links: u32| {
        let constraints = chain(links);
        let context = AnalysisContext::new(MACHINE);
        let (solved, Allocations { total, .. }) = measured(|| solve(&constraints, &context));
        assert_eq!(
            solved.get(links.saturating_add(1)).len(),
            usize::try_from(links).unwrap_or(usize::MAX),
            "the merged pointer holds a byte per link"
        );
        total
    };
    let (short, long) = (bytes(LINKS), bytes(LONG_LINKS));
    assert!(
        long.saturating_mul(2) <= short.saturating_mul(5),
        "{short} bytes for {LINKS} links, {long} for {LONG_LINKS}"
    );
}

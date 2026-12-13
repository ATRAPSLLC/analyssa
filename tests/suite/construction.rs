//! The three SSA constructions agree.
//!
//! `construct_ssa` renames by rename group, `construct_at_boundaries` answers
//! the reads a block-at-a-time front end could not, and `reconstruct_values`
//! repairs the values an edit disturbed. They share one construction, so one
//! function built through each gets the same phis. Each numbers its values its
//! own way, so a phi is compared by what its operands hold: the constant that
//! defines each, or the phi it names.

use std::collections::BTreeMap;

use analyssa::{
    analysis::{SsaVerifier, VerifyLevel},
    ir::{
        block::SsaBlock,
        exception::{BlockRange, SsaExceptionHandler},
        function::{BlockBoundary, SsaConstructOptions, SsaFunction, ValueUpdate},
        instruction::SsaInstruction,
        ops::SsaOp,
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    testing::{MockTarget, MockType},
};

use crate::common::ok_or_fail;

/// What a value is, independent of the id a construction gave it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Held {
    /// The constant that defines it.
    Constant(i32),
    /// The phi at this block.
    Phi(usize),
    /// Neither.
    Other,
}

/// One phi operand: the predecessor, whether a throw brings it, and what it
/// holds.
type Described = (usize, bool, Held);

/// What one construction built: each block's phis, and what each block
/// returns.
#[derive(Debug, PartialEq, Eq)]
struct Built {
    /// Each block's phis, each as its operands in order.
    phis: BTreeMap<usize, Vec<Vec<Described>>>,
    /// What each returning block returns.
    returns: BTreeMap<usize, Held>,
}

impl Built {
    /// Describes `ssa` by what its values hold.
    fn of(ssa: &SsaFunction<MockTarget>) -> Self {
        let mut held: BTreeMap<SsaVarId, Held> = BTreeMap::new();
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                held.insert(phi.result(), Held::Phi(block.id()));
            }
            for instr in block.instructions() {
                if let SsaOp::Const {
                    dest,
                    value: ConstValue::I32(value),
                } = instr.op()
                {
                    held.insert(*dest, Held::Constant(*value));
                }
            }
        }
        let what = |value: SsaVarId| held.get(&value).copied().unwrap_or(Held::Other);
        let mut phis: BTreeMap<usize, Vec<Vec<Described>>> = BTreeMap::new();
        let mut returns = BTreeMap::new();
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                let mut operands: Vec<Described> = phi
                    .operands()
                    .iter()
                    .map(|operand| {
                        (
                            operand.predecessor(),
                            operand.is_exceptional(),
                            what(operand.value()),
                        )
                    })
                    .collect();
                operands.sort_unstable();
                phis.entry(block.id()).or_default().push(operands);
            }
            if let Some(SsaOp::Return {
                value: Some(value), ..
            }) = block.control_terminator()
            {
                returns.insert(block.id(), what(*value));
            }
        }
        Self { phis, returns }
    }
}

fn instr(op: SsaOp<MockTarget>) -> SsaInstruction<MockTarget> {
    SsaInstruction::synthetic(op)
}

/// The values the shape defines and reads: `x` is written as 1 in B0 and
/// as 2 in B1, and read in B3 and B4 as `read_join` and `read_handler`.
struct Values {
    /// `x = 1` in B0.
    entered: SsaVarId,
    /// `x = 2` in B1.
    written: SsaVarId,
    /// What B3 reads `x` as.
    read_join: SsaVarId,
    /// What B4 reads `x` as.
    read_handler: SsaVarId,
}

/// Builds the shape: B0 writes `x = 1` and branches to B1 and B2; B1,
/// protected, writes `x = 2` and jumps to B3; B2 jumps to B3; B3 returns
/// `x`; B4 is B1's handler and returns `x`.
fn shape(ssa: &mut SsaFunction<MockTarget>, values: &Values) {
    let condition = ssa.create_variable(
        VariableOrigin::Phi,
        0,
        DefSite::instruction(0, 1),
        MockType::I32,
    );
    let constant = |dest: SsaVarId, value: i32| {
        instr(SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        })
    };
    let mut b0 = SsaBlock::new(0);
    b0.add_instruction(constant(values.entered, 1));
    b0.add_instruction(constant(condition, 1));
    b0.add_instruction(instr(SsaOp::Branch {
        condition,
        true_target: 1,
        false_target: 2,
    }));
    ssa.add_block(b0);
    let mut b1 = SsaBlock::new(1);
    b1.add_instruction(constant(values.written, 2));
    b1.add_instruction(instr(SsaOp::Jump { target: 3 }));
    ssa.add_block(b1);
    let mut b2 = SsaBlock::new(2);
    b2.add_instruction(instr(SsaOp::Jump { target: 3 }));
    ssa.add_block(b2);
    for (block_idx, read) in [(3, values.read_join), (4, values.read_handler)] {
        let mut block = SsaBlock::new(block_idx);
        block.add_instruction(instr(SsaOp::returns(Some(read))));
        ssa.add_block(block);
    }
    ssa.set_exception_handlers(vec![SsaExceptionHandler {
        flags: 0,
        try_offset: 0,
        try_length: 0,
        handler_offset: 0,
        handler_length: 0,
        class_token_or_filter: 0,
        protected_range: BlockRange::new(1, 2),
        handler_range: BlockRange::new(4, 5),
        filter_range: None,
        selector: None,
        guards_itself: false,
    }]);
    ssa.recompute_uses();
}

/// `x` as a local: its two versions are one rename group, read in B3 and B4
/// under the write in B1, which dominates neither read.
fn renamed() -> SsaFunction<MockTarget> {
    let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
    let entered = ssa.create_variable(
        VariableOrigin::Local(0),
        1,
        DefSite::instruction(0, 0),
        MockType::I32,
    );
    let written = ssa.create_variable(
        VariableOrigin::Local(0),
        2,
        DefSite::instruction(1, 0),
        MockType::I32,
    );
    for version in [entered, written] {
        ssa.set_rename_group(version, 0);
    }
    shape(
        &mut ssa,
        &Values {
            entered,
            written,
            read_join: written,
            read_handler: written,
        },
    );
    ok_or_fail(ssa.construct_ssa(&SsaConstructOptions::renaming_only()));
    ssa
}

/// `x` as a location a front end lifting a block at a time writes in B0 and
/// B1, and reads in B3 and B4 without a write of its own before.
fn bounded() -> SsaFunction<MockTarget> {
    let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
    let mut value =
        |site: DefSite| ssa.create_variable(VariableOrigin::EntryLiveIn, 0, site, MockType::I32);
    let values = Values {
        entered: value(DefSite::instruction(0, 0)),
        written: value(DefSite::instruction(1, 0)),
        read_join: value(DefSite::entry()),
        read_handler: value(DefSite::entry()),
    };
    shape(&mut ssa, &values);
    let blocks = [
        BlockBoundary {
            reads: Vec::new(),
            writes: vec![(0, values.entered)],
        },
        BlockBoundary {
            reads: Vec::new(),
            writes: vec![(0, values.written)],
        },
        BlockBoundary::default(),
        BlockBoundary {
            reads: vec![(0, values.read_join)],
            writes: Vec::new(),
        },
        BlockBoundary {
            reads: vec![(0, values.read_handler)],
            writes: Vec::new(),
        },
    ];
    ssa.construct_at_boundaries(&blocks, |_| MockType::I32);
    // A front end finishes the function once construction is done.
    ssa.refresh_def_sites();
    ssa.recompute_uses();
    ssa
}

/// `x` as the value B0 defines, read in B3 and B4, until an edit makes B1
/// end holding its own write instead.
fn reconstructed() -> SsaFunction<MockTarget> {
    let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
    let entered = ssa.create_variable(
        VariableOrigin::Phi,
        0,
        DefSite::instruction(0, 0),
        MockType::I32,
    );
    let written = ssa.create_variable(
        VariableOrigin::Phi,
        0,
        DefSite::instruction(1, 0),
        MockType::I32,
    );
    shape(
        &mut ssa,
        &Values {
            entered,
            written,
            read_join: entered,
            read_handler: entered,
        },
    );
    ok_or_fail(ssa.reconstruct_values(&[ValueUpdate {
        value: entered,
        definitions: vec![(1, written)],
    }]));
    ssa
}

/// One function, three constructions, the same phis: the join merges B1's
/// write and B0's, and the handler what B1 was entered with and its write.
#[test]
fn the_three_constructions_place_the_same_phis() {
    let expected = Built {
        phis: BTreeMap::from([
            (
                3,
                vec![vec![
                    (1, false, Held::Constant(2)),
                    (2, false, Held::Constant(1)),
                ]],
            ),
            (
                4,
                vec![vec![
                    (1, true, Held::Constant(1)),
                    (1, true, Held::Constant(2)),
                ]],
            ),
        ]),
        returns: BTreeMap::from([(3, Held::Phi(3)), (4, Held::Phi(4))]),
    };
    for (door, ssa) in [
        ("construct_ssa", renamed()),
        ("construct_at_boundaries", bounded()),
        ("reconstruct_values", reconstructed()),
    ] {
        let errors = SsaVerifier::new(&ssa).verify(VerifyLevel::Full);
        assert!(errors.is_empty(), "{door}: {errors:?}\n{ssa}");
        assert_eq!(Built::of(&ssa), expected, "{door}:\n{ssa}");
    }
}

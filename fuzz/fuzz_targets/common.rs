//! Shared IR generator for the fuzz targets.
//!
//! Builds a `SsaFunction<MockTarget>` from arbitrary bytes *without* going
//! through the checked builder, so the result is deliberately allowed to be
//! malformed: dangling branch targets, phi operands naming non-existent
//! predecessors, uses of variables nothing defines, out-of-range definition
//! sites. Those are exactly the shapes a hostile or misread binary produces, and
//! the shapes the verifier exists to report rather than crash on.

#![allow(dead_code)]

use std::{collections::BTreeMap, sync::OnceLock};

use analyssa::{
    analysis::AnalysisContext,
    ir::{
        block::SsaBlock,
        exception::{BlockRange, SsaExceptionHandler},
        function::{SsaConstructOptions, SsaFunction},
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp, SwitchCases},
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    passes,
    testing::{MACHINE, MockTarget, MockType, Rewrite, sample_ops},
};
use arbitrary::{Arbitrary, Unstructured};

/// A compact, fuzzer-friendly description of a function.
#[derive(Debug, Arbitrary)]
pub struct FuzzFunction {
    pub num_args: u8,
    pub num_locals: u8,
    pub blocks: Vec<FuzzBlock>,
    pub handlers: Vec<FuzzHandler>,
}

/// An exception clause, laid out over whatever blocks the ranges happen to
/// name. The exception-aware analyses read these ranges and index block-sized
/// sets with them, so a clause running past the last block is one of the shapes
/// worth generating.
#[derive(Debug, Arbitrary)]
pub struct FuzzHandler {
    pub kind: u32,
    pub try_start: u8,
    pub try_len: u8,
    pub handler_start: u8,
    pub handler_len: u8,
    pub filter_start: u8,
    pub filter_len: u8,
    pub guards_itself: bool,
}

#[derive(Debug, Arbitrary)]
pub struct FuzzBlock {
    pub phis: Vec<FuzzPhi>,
    pub instructions: Vec<FuzzInstr>,
    pub terminator: FuzzTerminator,
}

#[derive(Debug, Arbitrary)]
pub struct FuzzPhi {
    pub result: u8,
    pub operands: Vec<(u8, u8, bool)>,
}

#[derive(Debug, Arbitrary)]
pub enum FuzzInstr {
    Const {
        dest: u8,
        value: i32,
    },
    Add {
        dest: u8,
        left: u8,
        right: u8,
    },
    Sub {
        dest: u8,
        left: u8,
        right: u8,
    },
    Copy {
        dest: u8,
        src: u8,
    },
    Nop,
    /// One operation of every kind the IR has ([`sample_ops`]), the
    /// `index`th, its operands renamed in turn to `operands`: divisions and
    /// shifts, conversions, memory, calls, vectors, floats, atomics, flags
    /// and terminators placed anywhere in a block.
    Sample {
        index: u16,
        operands: Vec<u8>,
    },
}

/// Every operation [`FuzzInstr::Sample`] chooses from, built once.
fn samples() -> &'static [SsaOp<MockTarget>] {
    static SAMPLES: OnceLock<Vec<SsaOp<MockTarget>>> = OnceLock::new();
    SAMPLES.get_or_init(sample_ops)
}

#[derive(Debug, Arbitrary)]
pub enum FuzzTerminator {
    Return {
        value: Option<u8>,
    },
    Jump {
        target: u8,
    },
    Branch {
        condition: u8,
        t: u8,
        f: u8,
    },
    BranchCmp {
        left: u8,
        right: u8,
        cmp: u8,
        unsigned: bool,
        t: u8,
        f: u8,
    },
    Switch {
        value: u8,
        targets: Vec<u8>,
        default: u8,
    },
    Leave {
        target: u8,
    },
    Throw {
        exception: u8,
    },
    Rethrow,
    IndirectBranch {
        target: u8,
        possible: Vec<u8>,
    },
}

fn var(index: u8) -> SsaVarId {
    SsaVarId::from_index(usize::from(index))
}

/// Builds a (possibly malformed) function from the description.
pub fn build(spec: &FuzzFunction) -> SsaFunction<MockTarget> {
    let block_count = spec.blocks.len().max(1);
    let mut ssa: SsaFunction<MockTarget> =
        SsaFunction::new(usize::from(spec.num_args), usize::from(spec.num_locals));

    // Register a bounded pool of variables so most ids resolve, while leaving
    // room for ids that do not - the interesting case.
    for idx in 0..64u16 {
        ssa.create_variable(
            VariableOrigin::Local(idx),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
    }

    for (block_idx, block_spec) in spec.blocks.iter().enumerate() {
        let mut block = SsaBlock::new(block_idx);

        for phi_spec in &block_spec.phis {
            let mut phi = PhiNode::new(var(phi_spec.result), VariableOrigin::Phi);
            for &(value, pred, exceptional) in &phi_spec.operands {
                let operand = if exceptional {
                    PhiOperand::exceptional(var(value), usize::from(pred))
                } else {
                    PhiOperand::new(var(value), usize::from(pred))
                };
                phi.add_operand(operand);
            }
            block.add_phi(phi);
        }

        for instr in &block_spec.instructions {
            let op = match instr {
                FuzzInstr::Const { dest, value } => SsaOp::Const {
                    dest: var(*dest),
                    value: ConstValue::I32(*value),
                },
                FuzzInstr::Add { dest, left, right } => SsaOp::Add {
                    dest: var(*dest),
                    left: var(*left),
                    right: var(*right),
                    flags: None,
                },
                FuzzInstr::Sub { dest, left, right } => SsaOp::Sub {
                    dest: var(*dest),
                    left: var(*left),
                    right: var(*right),
                    flags: None,
                },
                FuzzInstr::Copy { dest, src } => SsaOp::Copy {
                    dest: var(*dest),
                    src: var(*src),
                },
                FuzzInstr::Nop => SsaOp::Nop,
                FuzzInstr::Sample { index, operands } => {
                    let samples = samples();
                    let Some(mut op) = usize::from(*index)
                        .checked_rem(samples.len())
                        .and_then(|at| samples.get(at))
                        .cloned()
                    else {
                        continue;
                    };
                    let mut at = 0usize;
                    op.visit_operands_mut(|_, value| {
                        if let Some(id) = at
                            .checked_rem(operands.len())
                            .and_then(|at| operands.get(at))
                        {
                            *value = var(*id);
                        }
                        at = at.wrapping_add(1);
                    });
                    op
                }
            };
            block.add_instruction(SsaInstruction::synthetic(op));
        }

        let terminator = match &block_spec.terminator {
            FuzzTerminator::Return { value } => SsaOp::returns(value.map(var)),
            FuzzTerminator::Jump { target } => SsaOp::Jump {
                target: usize::from(*target),
            },
            FuzzTerminator::Branch { condition, t, f } => SsaOp::Branch {
                condition: var(*condition),
                true_target: usize::from(*t),
                false_target: usize::from(*f),
            },
            FuzzTerminator::BranchCmp {
                left,
                right,
                cmp,
                unsigned,
                t,
                f,
            } => {
                let kind = match cmp % 6 {
                    0 => CmpKind::Eq,
                    1 => CmpKind::Ne,
                    2 => CmpKind::Lt,
                    3 => CmpKind::Le,
                    4 => CmpKind::Gt,
                    _ => CmpKind::Ge,
                };
                SsaOp::BranchCmp {
                    left: var(*left),
                    right: var(*right),
                    cmp: kind,
                    unsigned: *unsigned,
                    true_target: usize::from(*t),
                    false_target: usize::from(*f),
                }
            }
            FuzzTerminator::Switch {
                value,
                targets,
                default,
            } => SsaOp::Switch {
                value: var(*value),
                cases: SwitchCases::dense(
                    targets.iter().take(8).map(|&t| usize::from(t)).collect(),
                ),
                default: usize::from(*default),
            },
            FuzzTerminator::Leave { target } => SsaOp::Leave {
                target: usize::from(*target),
            },
            FuzzTerminator::Throw { exception } => SsaOp::Throw {
                exception: var(*exception),
            },
            FuzzTerminator::Rethrow => SsaOp::Rethrow,
            FuzzTerminator::IndirectBranch { target, possible } => SsaOp::IndirectBranch {
                target: var(*target),
                resolved_targets: possible.iter().take(8).map(|&t| usize::from(t)).collect(),
                state: Box::default(),
            },
        };
        block.add_instruction(SsaInstruction::synthetic(terminator));
        ssa.add_block(block);
    }

    let handlers: Vec<SsaExceptionHandler<MockTarget>> = spec
        .handlers
        .iter()
        .take(4)
        .map(|handler| {
            let range = |start: u8, len: u8| {
                BlockRange::new(
                    usize::from(start),
                    usize::from(start).saturating_add(usize::from(len)),
                )
            };
            SsaExceptionHandler {
                flags: handler.kind,
                try_offset: 0,
                try_length: 0,
                handler_offset: 0,
                handler_length: 0,
                class_token_or_filter: 0,
                selector: None,
                guards_itself: handler.guards_itself,
                protected_range: range(handler.try_start, handler.try_len),
                handler_range: range(handler.handler_start, handler.handler_len),
                filter_range: range(handler.filter_start, handler.filter_len),
            }
        })
        .collect();
    if !handlers.is_empty() {
        ssa.set_exception_handlers(handlers);
    }

    if block_count > 0 && ssa.block_count() == 0 {
        let mut block = SsaBlock::new(0);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(block);
    }

    ssa.recompute_uses();
    ssa
}

/// Generates a function from raw fuzzer bytes.
pub fn from_bytes(data: &[u8]) -> Option<SsaFunction<MockTarget>> {
    let mut u = Unstructured::new(data);
    let spec = FuzzFunction::arbitrary(&mut u).ok()?;
    // Keep inputs small enough that a campaign explores shapes rather than size.
    if spec.blocks.len() > 32 {
        return None;
    }
    Some(build(&spec))
}

/// Runs the normalization passes and the repairs a scheduler applies after a
/// pass over `ssa`, each on its own copy, so one pass's rewrite cannot mask
/// another's crash.
///
/// A pass must not panic on malformed IR; the checked-edit boundary may
/// reject an edit, but the process survives.
pub fn exercise(ssa: &SsaFunction<MockTarget>) {
    for rewrite in Rewrite::all() {
        let _ = rewrite.apply(ssa);
    }
    let _ = passes::ranges::analyze(ssa, &AnalysisContext::new(MACHINE), &BTreeMap::new());

    let mut repaired = ssa.clone();
    repaired.repair_ssa();

    let mut rebuilt = ssa.clone();
    let _ = rebuilt.construct_ssa(&SsaConstructOptions::default());

    let mut canonical = ssa.clone();
    canonical.canonicalize();

    let mut entry = ssa.clone();
    let _ = entry.ensure_entry_has_no_predecessors();
}

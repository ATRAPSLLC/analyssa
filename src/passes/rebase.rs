//! Rebasing of biased induction variables.
//!
//! A compiler that steps a loop's counter before it uses it, or folds a
//! constant into an address the loop indexes, leaves a counter every use of
//! which adds one constant: aarch64 `-O2` walks `for (i = 0; i < 31; i++)
//! buf[i] = src[i] ^ key` as `j` from 1 to 32, storing to `buf + j - 1` and
//! loading from `(src - 1) + j`, the `- 1` folded into the address constant.
//! The loop is the one its source states only once `j - 1` is named: the
//! counter `i = j - 1` runs from 0, and each use reads it as itself.
//!
//! The pass rebases such a counter by the constant its uses add: a fresh
//! counter `i` starts at the old one's start plus
//! that bias `b` and steps as the old one did, and each use reads `i` in
//! place of `j - b`. A use that added the bias adds nothing (`buf + i`), an
//! address constant the counter indexes takes the bias into the access's
//! offset (`(src - 1) + 1 + i`, one address), and a test against a constant
//! tests the fresh value against the constant plus the bias (`i + 1 != 31`
//! for `j + 1 != 32`). Each rewrite is exact in two's-complement arithmetic:
//! every value a use reads is the old one shifted by `b`, and an equality
//! holds of two values exactly where it holds of both shifted. An order does
//! not where the shift wraps, so a counter an order tests is left as it is,
//! and so is one whose uses disagree, or add nothing; the old
//! counter and its step are read by nothing after the rewrite and go with
//! the dead code.

use rustc_hash::FxHashMap;

use crate::{
    Error, Result,
    analysis::{
        loopanalyzer::SsaLoopAnalysis,
        loops::{InductionUpdateKind, InductionVar, LoopInfo},
    },
    events::EventKind,
    ir::{
        function::{Restating, SsaEditOptions, SsaEditor, SsaFunction},
        instruction::SsaInstruction,
        ops::{CmpKind, SsaOp},
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, SsaVarId},
    },
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::Target,
};

/// How many single-use links [`Rebase::added`] follows from a counter to the
/// constant a use adds: `buf + j`, and then `- 1`.
const CHAIN: usize = 4;

/// A row, by its block and its index there.
type Site = (usize, usize);

/// Where each value is read: the rows reading it, and the phis reading it,
/// by their results.
#[derive(Debug, Default)]
struct Users {
    /// The rows reading each value.
    rows: FxHashMap<SsaVarId, Vec<Site>>,
    /// The phis reading each value.
    phis: FxHashMap<SsaVarId, Vec<SsaVarId>>,
}

impl Users {
    /// Where each value of `ssa` is read.
    fn of<T: Target>(ssa: &SsaFunction<T>) -> Self {
        let mut users = Self::default();
        for (block, index, instruction) in ssa.iter_instructions() {
            for used in instruction.op().uses() {
                users.rows.entry(used).or_default().push((block, index));
            }
        }
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                for operand in phi.operands() {
                    users
                        .phis
                        .entry(operand.value())
                        .or_default()
                        .push(phi.result());
                }
            }
        }
        users
    }
}

/// What one use of a counter adds to it, and the rows a rebase rewrites
/// ([`Rebase::added`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Added {
    /// The row at `at` adds `constant` to what the use at `head` began.
    Constant {
        /// The constant added.
        constant: i64,
        /// The row reading the counter.
        head: Site,
        /// The row adding the constant: `head` itself, or a sum the chain
        /// from it reaches.
        at: Site,
    },
    /// The row at `head` indexes an address constant by the counter, one
    /// byte a step and at no offset: `(src - 1) + j`.
    Address {
        /// The row.
        head: Site,
    },
    /// The row at `head` tests whether the counter equals the constant
    /// `constant`.
    Tested {
        /// The row.
        head: Site,
        /// The value holding the constant.
        constant: SsaVarId,
    },
}

/// One counter to rebase, by how much, and the uses it rewrites.
#[derive(Debug, Clone)]
struct Rebase {
    /// The loop's header block, holding the counter's phi.
    header: usize,
    /// The counter's phi result.
    counter: SsaVarId,
    /// What it starts at, and the block that edge leaves.
    start: (SsaVarId, usize),
    /// Its step, and the block that edge leaves.
    step: (SsaVarId, usize),
    /// Where the step is defined: its block holds every test of it and the
    /// edge back, or leads to them.
    stepping: Site,
    /// The constant each step adds.
    stride: i64,
    /// The constant every use adds.
    bias: i64,
    /// Each use of the counter, and each test of its step.
    uses: Vec<(SsaVarId, Added)>,
}

impl Rebase {
    /// The rebase `induction` of `info` takes, where every use of its counter
    /// adds one constant other than zero, indexes an address constant or
    /// tests it against a constant, at least one use adds the constant, and
    /// nothing but tests reads its step past the phi.
    fn of<T: Target>(
        ssa: &SsaFunction<T>,
        info: &LoopInfo,
        induction: &InductionVar,
        users: &Users,
    ) -> Option<Self> {
        if induction.update_kind != InductionUpdateKind::Add
            || info.contains(induction.init_block)
            || !info.contains(induction.update_block)
        {
            return None;
        }
        let stride = induction.stride?;
        let header = info.header.index();
        let phi = ssa
            .block(header)?
            .phi_nodes()
            .iter()
            .find(|phi| phi.result() == induction.phi_result)?;
        if phi.operands().len() != 2 {
            return None;
        }
        // A phi that reads the counter, or the step anywhere but at the
        // counter's own phi, reads it as no sum.
        if users.phis.contains_key(&induction.phi_result)
            || users
                .phis
                .get(&induction.update_value)
                .is_some_and(|phis| phis.iter().any(|phi| *phi != induction.phi_result))
        {
            return None;
        }
        let mut bias: Option<i64> = None;
        let mut uses = Vec::new();
        for site in users.rows.get(&induction.phi_result)? {
            let op = ssa.block(site.0)?.instruction(site.1)?.op();
            // The step reads the counter, and the fresh counter steps anew.
            if op.dest() == Some(induction.update_value) {
                continue;
            }
            let added = Self::added(ssa, users, *site, induction.phi_result)?;
            if let Added::Constant { constant, .. } = added
                && (constant == 0 || *bias.get_or_insert(constant) != constant)
            {
                return None;
            }
            uses.push((induction.phi_result, added));
        }
        for site in users
            .rows
            .get(&induction.update_value)
            .into_iter()
            .flatten()
        {
            // Only a test reads the step past the phi: whatever else reads it
            // adds the stride as well, which no one bias names.
            let added = Self::added(ssa, users, *site, induction.update_value)?;
            if !matches!(added, Added::Tested { .. }) {
                return None;
            }
            uses.push((induction.update_value, added));
        }
        Some(Self {
            header,
            counter: induction.phi_result,
            start: (induction.init_value, induction.init_block.index()),
            step: (induction.update_value, induction.update_block.index()),
            stepping: ssa.definition_position(induction.update_value)?,
            stride,
            bias: bias?,
            uses,
        })
    }

    /// What the row at `head`, a use of `value`, adds to it: following sums
    /// with values that are no constant, each read only by the next, up to
    /// the first constant ([`CHAIN`] links). `None` where the use is
    /// anything else.
    fn added<T: Target>(
        ssa: &SsaFunction<T>,
        users: &Users,
        head: Site,
        value: SsaVarId,
    ) -> Option<Added> {
        let constant = |var: SsaVarId| ssa.try_constant_value(var).and_then(|c| c.as_i64());
        let address = |var: SsaVarId| {
            matches!(
                ssa.get_definition(var),
                Some(SsaOp::Const {
                    value: ConstValue::Symbol(_),
                    ..
                })
            )
        };
        let mut at = head;
        let mut value = value;
        for _ in 0..CHAIN {
            let op = ssa.block(at.0)?.instruction(at.1)?.op();
            let next = match op {
                SsaOp::Add {
                    dest, left, right, ..
                } => {
                    let other = if *left == value { *right } else { *left };
                    if let Some(constant) = constant(other) {
                        return Some(Added::Constant { constant, head, at });
                    }
                    if address(other) {
                        return None;
                    }
                    *dest
                }
                SsaOp::Sub { left, right, .. } if *left == value => {
                    let constant = constant(*right)?.checked_neg()?;
                    return Some(Added::Constant { constant, head, at });
                }
                SsaOp::PtrAdd {
                    dest,
                    base,
                    index,
                    stride,
                    offset,
                    ..
                } => {
                    let indexed = *index == Some(value) && *base != value && *stride == 1;
                    if !(indexed || (*base == value && index.is_none())) {
                        return None;
                    }
                    if *offset != 0 {
                        return Some(Added::Constant {
                            constant: *offset,
                            head,
                            at,
                        });
                    }
                    if indexed && address(*base) {
                        // Only the row reading the counter itself takes the
                        // bias into its offset.
                        return (at == head).then_some(Added::Address { head });
                    }
                    *dest
                }
                // An equality shifts with both its sides; an order does not
                // where the shift wraps, so a counter an order tests stays.
                SsaOp::BranchCmp {
                    left,
                    right,
                    cmp: CmpKind::Eq | CmpKind::Ne,
                    ..
                }
                | SsaOp::Ceq { left, right, .. } => {
                    // Only the row reading the counter tests it as itself.
                    let other = if *left == value { *right } else { *left };
                    return (at == head && constant(other).is_some()).then_some(Added::Tested {
                        head,
                        constant: other,
                    });
                }
                _ => return None,
            };
            if users.phis.contains_key(&next) {
                return None;
            }
            let [next_at] = users.rows.get(&next)?.as_slice() else {
                return None;
            };
            at = *next_at;
            value = next;
        }
        None
    }

    /// Rewrites the counter: a fresh one starting at the old start plus the
    /// bias and stepping as the old one did, each use reading it as the
    /// module documentation says.
    fn apply<T: Target>(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let Some((ty, origin)) = ssa
            .variable(self.counter)
            .map(|variable| (variable.var_type().clone(), variable.origin()))
        else {
            return Ok(false);
        };
        let bits = |value: i64, ty: &T::Type| {
            ConstValue::<T>::from_bits_of_type(u64::from_ne_bytes(value.to_ne_bytes()), ty)
        };
        let (Some(bias), Some(stride)) = (bits(self.bias, &ty), bits(self.stride, &ty)) else {
            return Ok(false);
        };
        // The constants the tests compare against, plus the bias.
        let mut tested = Vec::new();
        for (_, added) in &self.uses {
            if let Added::Tested { constant, .. } = added {
                let shifted = ssa
                    .try_constant_value(*constant)
                    .and_then(|value| value.as_i64())
                    .and_then(|value| value.checked_add(self.bias));
                let constant_ty = ssa
                    .variable(*constant)
                    .map(|variable| variable.var_type().clone());
                match (shifted, constant_ty) {
                    (Some(shifted), Some(constant_ty)) => match bits(shifted, &constant_ty) {
                        Some(value) => tested.push((*constant, value, constant_ty)),
                        None => return Ok(false),
                    },
                    _ => return Ok(false),
                }
            }
        }
        let header = self.header;
        let (start, entered) = self.start;
        let (step, stepped) = self.step;
        let stepping = self.stepping;
        let offset = self.bias.checked_neg();
        let Some(offset) = offset else {
            return Ok(false);
        };
        let uses = self.uses.clone();
        let counter = self.counter;
        env.edit(ssa, SsaEditOptions::new(), |editor| {
            let fresh = |editor: &mut SsaEditor<'_, T>, site: DefSite, ty: &T::Type| {
                editor.create_fresh_variable(origin, 0, site, ty.clone())
            };
            let rebased = fresh(editor, DefSite::phi(header), &ty);
            let rebased_step = fresh(editor, DefSite::instruction(stepping.0, stepping.1), &ty);
            // Each test's constant, shifted by the bias, by the value it
            // replaces.
            let shifted: Vec<(SsaVarId, SsaVarId, ConstValue<T>)> = tested
                .iter()
                .map(|(constant, value, constant_ty)| {
                    let var = fresh(editor, DefSite::instruction(entered, 0), constant_ty);
                    (*constant, var, value.clone())
                })
                .collect();
            // Every rewrite in place first, while the rows recorded are
            // where they were.
            for (value, added) in &uses {
                let rebased_value = if *value == step {
                    rebased_step
                } else {
                    rebased
                };
                match *added {
                    Added::Constant { head, at, .. } => {
                        let Some(op) = editor
                            .function()
                            .block(at.0)
                            .and_then(|block| block.instruction(at.1))
                            .map(|instruction| instruction.op().clone())
                        else {
                            return Ok(());
                        };
                        // The row adding the bias adds nothing.
                        let mut unbiased = match op {
                            SsaOp::Add {
                                dest, left, right, ..
                            } => {
                                let src = if editor.function().try_constant_value(right).is_some() {
                                    left
                                } else {
                                    right
                                };
                                SsaOp::Copy { dest, src }
                            }
                            SsaOp::Sub { dest, left, .. } => SsaOp::Copy { dest, src: left },
                            SsaOp::PtrAdd {
                                dest,
                                base,
                                index,
                                stride,
                                result_type,
                                ..
                            } => SsaOp::PtrAdd {
                                dest,
                                base,
                                index,
                                stride,
                                offset: 0,
                                result_type,
                            },
                            _ => return Ok(()),
                        };
                        if head == at {
                            unbiased.replace_uses(*value, rebased_value);
                            editor.replace_instruction_op(at.0, at.1, unbiased)?;
                        } else {
                            editor.replace_instruction_op(at.0, at.1, unbiased)?;
                            let Some(mut head_op) = editor
                                .function()
                                .block(head.0)
                                .and_then(|block| block.instruction(head.1))
                                .map(|instruction| instruction.op().clone())
                            else {
                                return Ok(());
                            };
                            head_op.replace_uses(*value, rebased_value);
                            editor.replace_instruction_op(head.0, head.1, head_op)?;
                        }
                    }
                    Added::Address { head } => {
                        let Some(SsaOp::PtrAdd {
                            dest,
                            base,
                            stride,
                            result_type,
                            ..
                        }) = editor
                            .function()
                            .block(head.0)
                            .and_then(|block| block.instruction(head.1))
                            .map(|instruction| instruction.op().clone())
                        else {
                            return Ok(());
                        };
                        editor.replace_instruction_op(
                            head.0,
                            head.1,
                            SsaOp::PtrAdd {
                                dest,
                                base,
                                index: Some(rebased_value),
                                stride,
                                offset,
                                result_type,
                            },
                        )?;
                    }
                    Added::Tested { head, constant } => {
                        let Some(mut op) = editor
                            .function()
                            .block(head.0)
                            .and_then(|block| block.instruction(head.1))
                            .map(|instruction| instruction.op().clone())
                        else {
                            return Ok(());
                        };
                        op.replace_uses(*value, rebased_value);
                        if let Some((_, var, _)) =
                            shifted.iter().find(|(original, ..)| *original == constant)
                        {
                            op.replace_uses(constant, *var);
                        }
                        editor.replace_instruction_op(head.0, head.1, op)?;
                    }
                }
            }
            // Then the rows a rebase adds: the start plus the bias and the
            // shifted constants where the loop is entered from, and the fresh
            // step in the old one's block. Each does, rebased, the work of the
            // instruction that defined what it rebases, and stands there: the
            // start's, each constant's, the old step's. A start no instruction
            // defines, a phi's or the function's input, is no one's.
            let defining = |editor: &SsaEditor<'_, T>, value: SsaVarId| {
                editor
                    .function()
                    .get_definition_instruction(value)
                    .map_or_else(T::synthetic_instruction, |row| row.original().clone())
            };
            let starting = defining(editor, start);
            let bias_const = fresh(editor, DefSite::instruction(entered, 0), &ty);
            let rebased_start = fresh(editor, DefSite::instruction(entered, 0), &ty);
            editor.insert_before_terminator(
                entered,
                SsaInstruction::new(
                    starting.clone(),
                    SsaOp::Const {
                        dest: bias_const,
                        value: bias,
                    },
                ),
            )?;
            editor.insert_before_terminator(
                entered,
                SsaInstruction::new(
                    starting,
                    SsaOp::Add {
                        dest: rebased_start,
                        left: start,
                        right: bias_const,
                        flags: None,
                    },
                ),
            )?;
            for (constant, var, value) in shifted {
                let tested = defining(editor, constant);
                editor.insert_before_terminator(
                    entered,
                    SsaInstruction::new(tested, SsaOp::Const { dest: var, value }),
                )?;
            }
            // The fresh step does the old one's work, in its block, as late
            // as what reads it there allows: ahead of its first test there,
            // or of the block's end, ahead of the edge back and of every test
            // elsewhere as the old step is. Any earlier, it would be live
            // beside the counter it steps wherever that is read after it.
            let Some(block) = editor.function().block(stepping.0) else {
                return Err(Error::new(format!("missing block B{}", stepping.0)));
            };
            let latest = block.ahead_of_readers(rebased_step, stepping.1.saturating_add(1));
            let mut steps = Restating::of(editor.function(), stepping, latest);
            let stride_const = steps.define(editor, &ty, |dest| SsaOp::Const {
                dest,
                value: stride,
            })?;
            steps.insert(
                editor,
                SsaOp::Add {
                    dest: rebased_step,
                    left: rebased,
                    right: stride_const,
                    flags: None,
                },
            )?;
            let mut phi = PhiNode::new(rebased, origin);
            phi.add_operand(PhiOperand::new(rebased_start, entered));
            phi.add_operand(PhiOperand::new(rebased_step, stepped));
            editor.add_phi(header, phi)?;
            Ok(())
        })?;
        env.record(EventKind::InductionRebased)
            .message(format!("counter {counter} rebased by {}", self.bias));
        Ok(true)
    }
}

/// Pass that rebases a loop counter every use of which adds one constant
/// (see the [module documentation](self)).
///
/// # Modification scope
///
/// [`ModificationScope::InstructionsOnly`]: adds a phi, its start and step,
/// and rewrites the rows reading the old counter; no edge changes.
#[derive(Debug, Default, Clone, Copy)]
pub struct InductionRebasePass;

impl InductionRebasePass {
    /// Creates the pass.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl<T> FunctionPass<T> for InductionRebasePass
where
    T: Target,
    T::MethodRef: Send + Sync,
{
    /// Returns this pass's unique short name for logging.
    fn name(&self) -> &'static str {
        "induction-rebase"
    }

    /// Returns this pass's human-readable description.
    fn description(&self) -> &'static str {
        "Rebase a loop counter every use of which adds one constant"
    }

    /// Returns the IR scope this pass may modify.
    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::InstructionsOnly
    }

    /// Rebases the first loop counter every use of which adds one constant
    /// other than zero: each rebase moves the rows the next one would read,
    /// so the rest wait for the pass's next run.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function to rewrite in place.
    /// * `env` - The pass environment: where events are recorded.
    ///
    /// # Returns
    ///
    /// `true` when a counter was rebased.
    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let users = Users::of(ssa);
        let forest = ssa.analyze_loops();
        let rebase = forest.iter().find_map(|info| {
            info.find_induction_vars(ssa)
                .iter()
                .find_map(|induction| Rebase::of(ssa, info, induction, &users))
        });
        match rebase {
            Some(rebase) => rebase.apply(ssa, env),
            None => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::context::AnalysisContext,
        events::EventLog,
        ir::{block::SsaBlock, ops::AccessQualifiers, variable::VariableOrigin},
        testing::{FactfulTarget, MACHINE, MockType, assert_mock_valid_full},
    };

    /// A loop storing `j - 1` while `j`, from 1, is not 32 after its step,
    /// every row at its own address: the entry (block 0) loads the base and
    /// sets the start, the body (block 1) stores, steps and tests, and the
    /// exit (block 2) returns. With `latched`, the body's test continues to
    /// a block of its own (block 3) that jumps back, as a loop whose step and
    /// test are not where the edge back leaves.
    fn counted(latched: bool) -> SsaFunction<FactfulTarget> {
        let mut ssa: SsaFunction<FactfulTarget> = SsaFunction::new(1, 0);
        let value = |ssa: &mut SsaFunction<FactfulTarget>, site, ty| {
            ssa.create_variable(VariableOrigin::Phi, 0, site, ty)
        };
        let row = DefSite::instruction;
        let base = value(&mut ssa, row(0, 0), MockType::Ptr);
        let one = value(&mut ssa, row(0, 1), MockType::I64);
        let counter = value(&mut ssa, DefSite::phi(1), MockType::I64);
        let minus_one = value(&mut ssa, row(1, 0), MockType::I64);
        let index = value(&mut ssa, row(1, 1), MockType::I64);
        let stride = value(&mut ssa, row(1, 3), MockType::I64);
        let next = value(&mut ssa, row(1, 4), MockType::I64);
        let limit = value(&mut ssa, row(1, 5), MockType::I64);
        let back = if latched { 3 } else { 1 };
        let constant = |dest, value| SsaOp::Const {
            dest,
            value: ConstValue::I64(value),
        };
        let mut entry = SsaBlock::new(0);
        for op in [
            SsaOp::LoadArg {
                dest: base,
                arg_index: 0,
            },
            constant(one, 1),
            SsaOp::Jump { target: 1 },
        ] {
            entry.add_instruction(SsaInstruction::synthetic(op));
        }
        ssa.add_block(entry);
        let mut body = SsaBlock::new(1);
        let mut phi = PhiNode::new(counter, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(one, 0));
        phi.add_operand(PhiOperand::new(next, back));
        body.add_phi(phi);
        for op in [
            constant(minus_one, -1),
            SsaOp::Add {
                dest: index,
                left: counter,
                right: minus_one,
                flags: None,
            },
            SsaOp::StoreIndirect {
                addr: base,
                value: index,
                value_type: MockType::I64,
                access: AccessQualifiers::FLAT,
            },
            constant(stride, 1),
            SsaOp::Add {
                dest: next,
                left: counter,
                right: stride,
                flags: None,
            },
            constant(limit, 32),
            SsaOp::BranchCmp {
                left: next,
                right: limit,
                cmp: CmpKind::Ne,
                unsigned: false,
                true_target: back,
                false_target: 2,
            },
        ] {
            body.add_instruction(SsaInstruction::synthetic(op));
        }
        ssa.add_block(body);
        let mut exit = SsaBlock::new(2);
        exit.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(exit);
        if latched {
            let mut latch = SsaBlock::new(3);
            latch.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
            ssa.add_block(latch);
        }
        ssa.recompute_uses();
        FactfulTarget::lift(&mut ssa);
        ssa
    }

    /// `ssa` rebased: the pass reports the change, and what it leaves is
    /// valid SSA.
    fn rebased(mut ssa: SsaFunction<FactfulTarget>) -> SsaFunction<FactfulTarget> {
        let log: EventLog<FactfulTarget> = EventLog::new();
        assert_eq!(
            InductionRebasePass::new().run(
                &mut ssa,
                &PassEnv::new(&0u32, &log, AnalysisContext::new(MACHINE))
            ),
            Ok(true),
            "{ssa}"
        );
        ssa.recompute_uses();
        assert_mock_valid_full(&ssa, "rebased");
        ssa
    }

    /// **A rebased counter's rows stand at what they rebase.** The rebase
    /// starts a fresh counter at `1 - 1`, tests its step against `32 - 1`,
    /// and steps it as `j` stepped. The start and its bias stand at the
    /// constant the old counter started from, the shifted constant at the one
    /// it shifts, and the fresh step and its stride at the old step. Stated
    /// at no instruction, a host placed the start's at the entry's last row
    /// and the step's at the loop's test.
    #[test]
    fn a_rebased_counters_rows_stand_at_what_they_rebase() {
        let ssa = rebased(counted(false));
        let unsourced = FactfulTarget::unsourced(&ssa);
        assert!(
            unsourced.is_empty(),
            "rows of no instruction: {unsourced:?}\n{ssa}"
        );
        let standing = |address: u64| {
            ssa.blocks()
                .iter()
                .flat_map(|block| block.instructions())
                .filter(|row| *row.original() == address)
                .count()
        };
        let address = FactfulTarget::address;
        assert_eq!(
            standing(address(0, 1)),
            3,
            "the start, its bias, its sum\n{ssa}"
        );
        assert_eq!(standing(address(1, 5)), 2, "the limit and its shift\n{ssa}");
        assert_eq!(
            standing(address(1, 4)),
            3,
            "the step, the fresh one, its stride\n{ssa}"
        );
    }

    /// **The fresh step stands right ahead of its test.** The old step's
    /// block holds the test and leads to the edge back: the fresh step is
    /// defined there as late as the test allows, ahead of it and of every
    /// way back, and is live beside no read of the counter it steps. Placed
    /// where the edge back leaves, a test ahead of that read it before it was
    /// defined; placed right after the old step, it was live beside the
    /// counter's reads between them, and leaving SSA kept both.
    #[test]
    fn a_rebased_step_stands_right_ahead_of_its_test() {
        for latched in [false, true] {
            let ssa = rebased(counted(latched));
            let rows = ssa.block(1).map(SsaBlock::instructions).unwrap_or_default();
            let tested = match rows.last().map(SsaInstruction::op) {
                Some(SsaOp::BranchCmp { left, .. }) => Some(*left),
                _ => None,
            };
            let stepped = rows
                .iter()
                .position(|row| tested.is_some() && row.op().dest() == tested);
            assert_eq!(
                stepped,
                rows.len().checked_sub(2),
                "latched {latched}: the step tested stands right ahead of its test\n{ssa}"
            );
        }
    }
}

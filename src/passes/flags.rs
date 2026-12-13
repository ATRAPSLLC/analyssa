//! Rewriting expanded flag conditions and result flag reads into explicit comparisons.
//!
//! A branch on a condition no single flag bit carries is a tree of flag reads
//! a host's lift expands it into; [`fold_flag_conditions`] turns it back into
//! the comparison the program made, from the relations the host recorded, and
//! [`fold_result_flag_reads`] reads the zero and sign flags of an operation
//! that sets them from its result as that result's comparison with zero, and
//! the carry of an addition or a subtraction as the unsigned relation it
//! records.
//!
//! Every row a fold writes states the work of the instruction that left the
//! flags it reads, a `test` or a `cmp`, which nothing reads once the fold is
//! done, and carries that instruction's original: the rows a host lowers
//! stand at the instruction whose work they do. Flags a join left, which no
//! one instruction did, are the reading instruction's.

use std::collections::BTreeSet;

pub use crate::analysis::flags::{
    CompareRelation, ExpandedCondition, FlagConventions, FlagSource, SubtractionCarry, route,
};
use crate::{
    Error, Result,
    analysis::flags::ResultFlag,
    budget::{Allowance, Budget, Rounds},
    facts::Join,
    ir::{
        CmpKind, ConstValue, PhiNode, PhiOperand, SsaBlock, SsaEditOptions, SsaFunction,
        SsaInstruction,
        function::SsaEditor,
        lanes::VectorConst,
        ops::{FlagCondition, FlagsMask, SsaOp},
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    target::{Target, VectorShape},
};

/// One side of the comparison a fold needs, as it must be materialised.
enum Side {
    /// Every edge brings the same value, so the value itself is the operand.
    Same(SsaVarId),
    /// The edges disagree, so the operand is a phi over them.
    Join(Vec<(usize, SsaVarId)>),
}

impl Side {
    /// Each value the side reads, with the block it is read at the end of:
    /// `at`, the comparison's own block, for the one value every edge brings,
    /// and each edge's predecessor for a value one edge brings.
    fn reads(&self, at: usize) -> Vec<(usize, SsaVarId)> {
        match self {
            Self::Same(value) => vec![(at, *value)],
            Self::Join(edges) => edges.clone(),
        }
    }
}

/// The width a comparison whose edges compare at different widths is read at.
///
/// `test dl, dl` on one edge and `cmp dx, cx` on another state one relation
/// once both are read at the wider width: extending both sides of a
/// comparison keeps its order and its equality, a zero extension for an
/// unsigned reading and a sign extension for a signed one, and a float
/// widened to a wider format is the same number.
struct Widening<T: Target> {
    /// The widest operand's type, every narrower operand's extension's.
    target: T::Type,
    /// The width of [`Self::target`].
    bits: u32,
    /// Whether the operands are floats, widened by a float conversion.
    float: bool,
    /// Whether an integer is extended with zeros rather than its sign.
    unsigned: bool,
}

impl<T: Target> Widening<T> {
    /// The widening the fold of `sides` at `block_idx` needs: `Some(None)`
    /// where no side is joined from edges of known, different widths, as the
    /// sides of one comparison are not.
    ///
    /// `None` where the joined values differ and no extension reads them
    /// alike: a value neither of the reading's kind (a float for a float
    /// reading, an integer for another), or a value the terminator it would
    /// be extended ahead of defines.
    fn of(
        ir: &SsaFunction<T>,
        block_idx: usize,
        sides: [&Side; 2],
        float: bool,
        unsigned: bool,
    ) -> Option<Option<Self>> {
        // The edges disagree only on a side joined from them: a side every
        // edge brings as one value is one width on all of them, whatever
        // width the other side's value has.
        let joined: Vec<(usize, SsaVarId)> = sides
            .iter()
            .filter(|side| matches!(side, Side::Join(_)))
            .flat_map(|side| side.reads(block_idx))
            .collect();
        let width = |value: SsaVarId| {
            let ty = ir.variable(value)?.var_type();
            let kind = if float {
                T::is_floating(ty)
            } else {
                T::is_integer(ty)
            };
            Some((T::bit_width(ty)?, ty, kind))
        };
        let widths: Vec<Option<u32>> = joined
            .iter()
            .map(|(_, value)| width(*value).map(|(bits, _, _)| bits))
            .collect();
        // Joined values one width, or of a width not yet known (a join the
        // types have not reached), are joined as they stand, as they always
        // were: only widths known to differ call for an extension.
        if widths.iter().any(Option::is_none)
            || widths.iter().all(|bits| Some(bits) == widths.first())
        {
            return Some(None);
        }
        let mut widest: Option<(u32, &T::Type)> = None;
        for (_, value) in &joined {
            let (bits, ty, kind) = width(*value)?;
            if !kind {
                return None;
            }
            if widest.is_none_or(|(widest, _)| bits > widest) {
                widest = Some((bits, ty));
            }
        }
        let (bits, target) = widest?;
        let reads = sides.iter().flat_map(|side| side.reads(block_idx));
        for (at, value) in reads {
            if width(value).is_none_or(|(width, _, kind)| width == bits || !kind) {
                continue;
            }
            let defined_by_terminator = ir.block(at).is_some_and(|block| {
                block
                    .instructions()
                    .iter()
                    .find(|instruction| instruction.is_terminator())
                    .is_some_and(|terminator| terminator.defs().any(|def| def == value))
            });
            if defined_by_terminator {
                return None;
            }
        }
        Some(Some(Self {
            target: target.clone(),
            bits,
            float,
            unsigned,
        }))
    }

    /// `value` read at this width at the end of `block_idx`: itself where it
    /// already has it, otherwise its extension, placed ahead of the block's
    /// terminator.
    ///
    /// # Errors
    ///
    /// Returns an error if `value` is no variable of the function or the
    /// block does not exist.
    fn extend(
        &self,
        editor: &mut SsaEditor<'_, T>,
        block_idx: usize,
        value: SsaVarId,
        origin: T::OriginalInstruction,
    ) -> Result<SsaVarId> {
        let Some(variable) = editor.function().variable(value) else {
            return Err(Error::new(format!("missing variable {value}")));
        };
        let kind = if self.float {
            T::is_floating(variable.var_type())
        } else {
            T::is_integer(variable.var_type())
        };
        // A value of the reading's kind and a known, narrower width is
        // extended; any other is read as it stands, as a comparison of one
        // value against another always was.
        if !kind || T::bit_width(variable.var_type()).is_none_or(|bits| bits >= self.bits) {
            return Ok(value);
        }
        let source = T::float_format(variable.var_type());
        let Some(block) = editor.function().block(block_idx) else {
            return Err(Error::new(format!("missing block B{block_idx}")));
        };
        let index = block
            .instructions()
            .iter()
            .position(SsaInstruction::is_terminator)
            .unwrap_or_else(|| block.instructions().len());
        let dest = editor.create_fresh_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(block_idx, index),
            self.target.clone(),
        );
        let op = if self.float {
            SsaOp::FloatConv {
                dest,
                operand: value,
                target: self.target.clone(),
                // A wider format holds every number of a narrower one, so the
                // widening rounds nothing.
                rounding: None,
                source,
                environment: None,
            }
        } else {
            SsaOp::int_conv(dest, value, self.target.clone(), self.unsigned)
        };
        editor.insert_before_terminator(block_idx, SsaInstruction::new(origin, op))?;
        Ok(dest)
    }
}

/// One planned terminator rewrite.
struct Fold<T: Target> {
    /// Block whose terminator is replaced.
    block_idx: usize,
    /// The flags value the terminator reads.
    flags: SsaVarId,
    /// The comparison's left operand, and how to materialise it.
    left: Side,
    /// The comparison's right operand, and how to materialise it.
    right: Side,
    /// The comparison the expanded tree stated.
    cmp: CmpKind,
    /// Whether that comparison reads its operands as unsigned.
    unsigned: bool,
    /// The width the operands are read at, where the edges compare at
    /// different widths.
    widening: Option<Widening<T>>,
}

impl<T: Target> Fold<T> {
    /// The original of the instruction that left the flags the comparison
    /// reads at the end of `at`: the block of the test, or a predecessor whose
    /// edge brings the flags phi's operand. `reader`'s, the terminator's,
    /// where a join left them.
    fn origin_at(
        &self,
        ir: &SsaFunction<T>,
        at: usize,
        reader: &T::OriginalInstruction,
    ) -> T::OriginalInstruction {
        let flags = if at == self.block_idx {
            Some(self.flags)
        } else {
            ir.find_phi_defining(self.flags)
                .and_then(|(_, phi)| phi.operand_from(at))
                .map(PhiOperand::value)
        };
        flags
            .and_then(|flags| ir.get_definition_instruction(flags))
            .map_or_else(|| reader.clone(), |left| left.original().clone())
    }

    /// Gives `side` of the comparison a value in the test's block, adding a
    /// phi when the edges disagree, each value read at the fold's width where
    /// the edges compare at different widths; `reader` is the terminator's
    /// original ([`Self::origin_at`]).
    fn materialise(
        &self,
        editor: &mut SsaEditor<'_, T>,
        side: &Side,
        reader: &T::OriginalInstruction,
    ) -> Result<SsaVarId> {
        let block_idx = self.block_idx;
        let edges = match (side, self.widening.as_ref()) {
            (Side::Same(value), None) => return Ok(*value),
            (Side::Same(value), Some(widening)) => {
                let origin = self.origin_at(editor.function(), block_idx, reader);
                return widening.extend(editor, block_idx, *value, origin);
            }
            (Side::Join(edges), None) => edges.clone(),
            (Side::Join(edges), Some(widening)) => {
                let mut extended = Vec::with_capacity(edges.len());
                for &(predecessor, value) in edges {
                    let origin = self.origin_at(editor.function(), predecessor, reader);
                    extended.push((
                        predecessor,
                        widening.extend(editor, predecessor, value, origin)?,
                    ));
                }
                extended
            }
        };
        // The comparison's own operand type, taken from an edge rather than
        // invented: the phi stands for the same value each edge already
        // carries, read at one width.
        let var_type = edges
            .first()
            .and_then(|(_, value)| editor.function().variable(*value))
            .map_or_else(T::unknown_type, |variable| variable.var_type().clone());
        let parents: Vec<SsaVarId> = edges.iter().map(|(_, value)| *value).collect();
        let result = editor.create_variable_joined(
            &parents,
            VariableOrigin::Phi,
            0,
            DefSite::phi(block_idx),
            var_type,
            Join::PlacedPhi,
        );
        let mut phi = PhiNode::new(result, VariableOrigin::Phi);
        for (predecessor, value) in edges {
            phi.add_operand(PhiOperand::new(value, predecessor));
        }
        editor.add_phi(block_idx, phi)?;
        Ok(result)
    }
}

/// Rewrites each expanded condition's branch into the comparison the program
/// made.
///
/// For each recorded branch the flags value its block reads is looked up in
/// `relation`, and the two-way branch becomes a `BranchCmp` of the relation's
/// operands. The expanded tree is pure and becomes unreachable; dead-code
/// elimination removes it.
///
/// # Soundness
///
/// - **Only recorded comparisons.** A flags value folds only when `relation`
///   answers for it, never because its defining op happens to be a `Sub`.
/// - **Only one flags value.** A block reading two different flags values is
///   ambiguous about which produced the condition, and is skipped.
/// - **Never a guarded relation.** A conditional compare holds on one path
///   only, and `SsaOp::BranchCmp` has nowhere to put the guard.
/// - **The reading of the compare's kind.** A float compare's flags read as
///   the float relation the condition states after one
///   ([`ExpandedCondition::float`]), whose `unsigned` is the unordered case;
///   a condition with no float reading, or flags joined from a float and an
///   integer compare, is skipped.
///
/// # A flags value that arrives through a join
///
/// The block that tests the flags is often a loop header, the flags reaching
/// it through a phi: one comparison on the way in, another on the back edge.
/// A join of flags values is a join of relations. When every operand of the
/// phi is a flags value with an unguarded relation, the condition is the
/// comparison of two new phis, one over the left operands and one over the
/// right, placed in the same block and reading the same edges. Either side
/// collapses to the value itself when every edge brings the same one. One
/// unrecorded or guarded operand declines the join whole.
///
/// # Arguments
///
/// * `ir` - The function, rewritten in place.
/// * `conditions` - The branches the lift expanded.
/// * `relation` - The relation a flags value states, where the lift recorded
///   one.
///
/// # Returns
///
/// `true` when at least one terminator was rewritten. All or nothing: a fold
/// that fails partway restores the function as it was.
///
/// # Errors
///
/// The verifier's refusal of the fold, which is undone: the function is as
/// it was before it, for the caller to record.
pub fn fold_flag_conditions<T: Target>(
    ir: &mut SsaFunction<T>,
    conditions: &[ExpandedCondition],
    relation: impl Fn(SsaVarId) -> Option<CompareRelation>,
) -> Result<bool> {
    let mut plan = Vec::new();
    for expanded in conditions {
        let Some(block) = ir.block(expanded.block_idx) else {
            continue;
        };
        if !matches!(block.control_terminator(), Some(SsaOp::Branch { .. })) {
            continue;
        }
        let Some(flags) = sole_flags_read(block) else {
            continue;
        };
        let Some(relations) = relations_of(ir, &relation, flags) else {
            continue;
        };
        // The condition reads a float compare's flags as the float relation
        // its layout states, and an integer one's as the integer relation;
        // flags joined from both kinds state neither.
        let float = relations.iter().all(|(_, relation)| relation.float);
        let reading = if float {
            expanded.float
        } else if relations.iter().all(|(_, relation)| !relation.float) {
            Some((expanded.cmp, expanded.unsigned))
        } else {
            None
        };
        let Some((cmp, unsigned)) = reading else {
            continue;
        };
        let Some((left, right)) = sides_of(&relations) else {
            continue;
        };
        let Some(widening) = Widening::of(ir, expanded.block_idx, [&left, &right], float, unsigned)
        else {
            continue;
        };
        plan.push(Fold {
            block_idx: expanded.block_idx,
            flags,
            left,
            right,
            cmp,
            unsigned,
            widening,
        });
    }
    if plan.is_empty() {
        return Ok(false);
    }
    let mut folded = false;
    let options = SsaEditOptions::new();
    let report = ir.edit(options, |editor| {
        for fold in plan {
            let Some((true_target, false_target)) = editor
                .function()
                .block(fold.block_idx)
                .and_then(|block| block.control_terminator())
                .and_then(SsaOp::two_way_targets)
            else {
                continue;
            };
            let Some(reader) = editor
                .function()
                .block(fold.block_idx)
                .and_then(|block| block.instructions().last())
                .map(|terminator| terminator.original().clone())
            else {
                continue;
            };
            let left = fold.materialise(editor, &fold.left, &reader)?;
            let right = fold.materialise(editor, &fold.right, &reader)?;
            editor.replace_terminator_op(
                fold.block_idx,
                SsaOp::BranchCmp {
                    left,
                    right,
                    cmp: fold.cmp,
                    unsigned: fold.unsigned,
                    true_target,
                    false_target,
                },
            )?;
            folded = true;
        }
        Ok(())
    });
    report.map(|_| folded)
}

/// Rewrites every read of a flag an operation sets from its operands and
/// result into the expression it states.
///
/// ZF is `result == 0` and SF is `result < 0` for every operation that states
/// them from its result, and saying so is what makes the read legible and
/// gives the value analyses a relation to use. A read that reaches the
/// operation through the compositions of the flags value ([`route`]) reads
/// flags the operation stated. Division and remainder are left out; where
/// they state flags at all, the machine leaves ZF and SF undefined. Only an
/// integer result of 8, 16, 32 or 64 bits is compared.
///
/// CF of `sum = left + right` is `sum < left`, unsigned: the addition wrapped
/// exactly when the sum came out below an operand. That holds on every
/// architecture, and it is how a 32-bit target's 64-bit addition reads - `lo =
/// a_lo + b_lo; hi = a_hi + b_hi + (lo < a_lo)` - rather than through a flags
/// value no source names. A subtraction's carry is the borrow, `left < right`,
/// or its complement, `left >= right`, as the conventions say the architecture
/// sets it, and a negation's is that of `0 - x`: `x != 0` borrowing, `x == 0`
/// not; it stays a read where the host does not say.
///
/// OF is the signed overflow, the same on every architecture: an addition
/// overflows where both operands share a sign the result does not,
/// `((left ^ result) & (right ^ result)) < 0`, a subtraction where the
/// operands differ in sign and the result's differs from the minuend's,
/// `((left ^ right) & (left ^ result)) < 0`, and a negation of the least
/// value, `x == MIN`. Where the conventions say a logical operation clears the
/// carry and the overflow (x86), a read of either of an `and`, `or` or `xor`
/// is false; ARM's logical operations take their carry from the shifter and
/// keep their overflow, which stay reads. Where they say the parity and
/// adjust flags are x86's, PF is the even parity of the result's low byte,
/// for every operation that states it from its result but a multiplication,
/// which leaves it undefined, and AF is the carry out of bit 3, bit 4 of
/// `left ^ right ^ result`, of an addition, a subtraction or a negation.
///
/// A multiplication's and a shift's carry and overflow are no expression of
/// their result and operands alone, and stay reads.
///
/// # Arguments
///
/// * `ir` - The function whose flag reads are rewritten.
/// * `conventions` - What the flags mean where architectures disagree.
/// * `allowance` - The compositions each read is followed through
///   ([`Budget::FlagCompositions`]) and the rounds of the rewrite
///   ([`Budget::ResultFlagRounds`]), and where they ran out.
///
/// # Returns
///
/// `true` when at least one read was rewritten.
///
/// # Errors
///
/// The verifier's refusal of the fold, which is undone: the function is as
/// it was before it, for the caller to record.
pub fn fold_result_flag_reads<T: Target>(
    ir: &mut SsaFunction<T>,
    conventions: FlagConventions,
    allowance: &Allowance,
) -> Result<bool> {
    // A read of flags a select chooses is the select of two reads, each a read
    // to fold, so the rewrite runs again while it rewrites anything.
    let mut folded = false;
    let mut rounds = Rounds::new(
        Budget::ResultFlagRounds,
        allowance.limit(Budget::ResultFlagRounds),
    );
    while rounds.next_round() {
        if !fold_result_flag_reads_once(ir, conventions, allowance)? {
            rounds.settle();
            break;
        }
        folded = true;
    }
    if let Some(exhaustion) = rounds.exhausted() {
        allowance.refuse(exhaustion);
    }
    Ok(folded)
}

/// One round of [`fold_result_flag_reads`]: rewrites the reads there are now.
fn fold_result_flag_reads_once<T: Target>(
    ir: &mut SsaFunction<T>,
    conventions: FlagConventions,
    allowance: &Allowance,
) -> Result<bool> {
    let mut plan: Vec<(usize, usize, SsaVarId, ResultFlag, T::OriginalInstruction)> = Vec::new();
    for (block_idx, block) in ir.iter_blocks() {
        for (instr_idx, instruction) in block.instructions().iter().enumerate() {
            let SsaOp::ReadFlags { dest, flags, mask } = instruction.op() else {
                continue;
            };
            if let Some(read) = ResultFlag::read(ir, *flags, *mask, conventions, allowance) {
                let origin =
                    FlagLowering::origin(ir, *flags, *mask, allowance, instruction.original());
                plan.push((block_idx, instr_idx, *dest, read, origin));
            }
        }
    }
    if plan.is_empty() {
        return Ok(false);
    }
    // Last first within a block, so an insertion leaves the planned indices
    // before it where they were.
    plan.sort_by(|a, b| (a.0, b.1).cmp(&(b.0, a.1)));
    let mut folded = false;
    let options = SsaEditOptions::new();
    let report = ir.edit(options, |editor| {
        for (block_idx, instr_idx, dest, read, origin) in plan {
            let mut lowering = FlagLowering {
                editor: &mut *editor,
                block_idx,
                instr_idx,
                inserted: 0,
                origin,
            };
            if lowering.lower(dest, read)? {
                folded = true;
            }
        }
        Ok(())
    });
    report.map(|_| folded)
}

/// Rewrites every branch on one flag an operation sets from its operands and
/// result into a branch on that flag's value, stated as
/// [`fold_result_flag_reads`] states a read of it: x86 `test eax, eax; jne`
/// branches on `eax & eax == 0`, its targets exchanged, and the `and` whose
/// flags it read is left to dead-code elimination where nothing else reads it.
///
/// A branch on flags a select chooses between two operations' (ARM's
/// conditional compares) branches on the select of the two flags' values,
/// and one on a flag set from a boolean ([`SsaOp::InsertFlag`], ARM's `sbcs`
/// carry and overflow, which its borrow-in decides) branches on the boolean.
///
/// The flag's value is computed before the branch, which then branches on it,
/// its targets exchanged for a condition that tests the flag clear. Only where
/// the value can be stated: a branch on a flag of a value that is no integer
/// of 8, 16, 32 or 64 bits, or that no result states (a multiplication's
/// carry), stays a branch on the flags.
///
/// # Arguments
///
/// * `ir` - The function whose flag branches are rewritten.
/// * `conventions` - What the flags mean where architectures disagree.
/// * `allowance` - The compositions each read is followed through
///   ([`Budget::FlagCompositions`]), and where they ran out.
///
/// # Returns
///
/// `true` when at least one branch was rewritten.
///
/// # Errors
///
/// The verifier's refusal of the fold, which is undone: the function is as
/// it was before it, for the caller to record.
pub fn fold_result_flag_branches<T: Target>(
    ir: &mut SsaFunction<T>,
    conventions: FlagConventions,
    allowance: &Allowance,
) -> Result<bool> {
    let mut plan: Vec<(usize, SsaVarId, FlagsMask, ResultFlag, bool, usize, usize)> = Vec::new();
    // Branches on a flag set from a boolean: the block, the boolean, and the
    // targets where it holds and where it does not.
    let mut on_bits: Vec<(usize, SsaVarId, usize, usize)> = Vec::new();
    for (block_idx, block) in ir.iter_blocks() {
        let Some(SsaOp::BranchFlags {
            flags,
            condition,
            true_target,
            false_target,
        }) = block.control_terminator()
        else {
            continue;
        };
        let (mask, when_set) = match condition {
            FlagCondition::Carry => (FlagsMask::CARRY, true),
            FlagCondition::NotCarry => (FlagsMask::CARRY, false),
            FlagCondition::Zero => (FlagsMask::ZERO, true),
            FlagCondition::NotZero => (FlagsMask::ZERO, false),
            FlagCondition::Overflow => (FlagsMask::OVERFLOW, true),
            FlagCondition::NotOverflow => (FlagsMask::OVERFLOW, false),
            FlagCondition::Negative => (FlagsMask::SIGN, true),
            FlagCondition::Positive => (FlagsMask::SIGN, false),
            FlagCondition::ParityEven => (FlagsMask::PARITY, true),
            FlagCondition::ParityOdd => (FlagsMask::PARITY, false),
        };
        // A flag set from a boolean is the boolean.
        if let Some(FlagSource::Bit(bit)) = route(ir, *flags, mask, allowance) {
            let (holds, fails) = if when_set {
                (*true_target, *false_target)
            } else {
                (*false_target, *true_target)
            };
            on_bits.push((block_idx, bit, holds, fails));
            continue;
        }
        // Flags a select chooses (ARM's `cmp r0, #61; cmpne r0, #0; bne`
        // keeps the first compare's flags where `r0` is 61): the branch is on
        // the select of the two flags' values, each a read the read fold
        // states in turn.
        let read = ResultFlag::read(ir, *flags, mask, conventions, allowance);
        if let Some(read) = read {
            plan.push((
                block_idx,
                *flags,
                mask,
                read,
                when_set,
                *true_target,
                *false_target,
            ));
        }
    }
    if plan.is_empty() && on_bits.is_empty() {
        return Ok(false);
    }
    // One session for the whole plan: a session's repair compacts the
    // variables, and the plan names them by the ids they had when it was made.
    let mut folded = false;
    let options = SsaEditOptions::new();
    let report = ir.edit(options, |editor| {
        for (block_idx, bit, holds, fails) in on_bits {
            editor.replace_terminator_op(
                block_idx,
                SsaOp::Branch {
                    condition: bit,
                    true_target: holds,
                    false_target: fails,
                },
            )?;
            folded = true;
        }
        for (block_idx, flags, mask, read, when_set, true_target, false_target) in plan {
            let Some((at, terminator)) = editor.function().block(block_idx).and_then(|block| {
                let terminator = block.instructions().last()?;
                Some((
                    block.instructions().len().saturating_sub(1),
                    terminator.original().clone(),
                ))
            }) else {
                continue;
            };
            // The read stands for the instruction that set the bits it reads,
            // whose work it states: the branch's own where a join left them.
            let origin =
                FlagLowering::origin(editor.function(), flags, mask, allowance, &terminator);
            let bit = editor.create_fresh_variable(
                VariableOrigin::Phi,
                0,
                DefSite::instruction(block_idx, at),
                T::comparison_result_type().unwrap_or_else(T::unknown_type),
            );
            // The read the value is stated in place of, which the lowering
            // replaces with its last step.
            editor.insert_instruction(
                block_idx,
                at,
                SsaInstruction::new(
                    origin.clone(),
                    SsaOp::ReadFlags {
                        dest: bit,
                        flags,
                        mask,
                    },
                ),
            )?;
            let mut lowering = FlagLowering {
                editor: &mut *editor,
                block_idx,
                instr_idx: at,
                inserted: 0,
                origin,
            };
            if !lowering.lower(bit, read)? {
                editor.nop_instruction(block_idx, at)?;
                continue;
            }
            let (true_target, false_target) = if when_set {
                (true_target, false_target)
            } else {
                (false_target, true_target)
            };
            editor.replace_terminator_op(
                block_idx,
                SsaOp::Branch {
                    condition: bit,
                    true_target,
                    false_target,
                },
            )?;
            folded = true;
        }
        Ok(())
    });
    report.map(|_| folded)
}

/// Emits the expression a flag read is rewritten into, before the read, and
/// replaces the read with its last step.
struct FlagLowering<'e, 'f, T: Target> {
    /// The editor of the function.
    editor: &'e mut SsaEditor<'f, T>,
    /// The block of the read.
    block_idx: usize,
    /// The read's index before anything is inserted.
    instr_idx: usize,
    /// How many instructions have been inserted before the read.
    inserted: usize,
    /// The original each step carries: that of the instruction that left the
    /// flags read, or the read's own where a join left them.
    origin: T::OriginalInstruction,
}

impl<T: Target> FlagLowering<'_, '_, T> {
    /// The original of the instruction that set the bits a read of `mask`
    /// takes from `flags`: the operation the read reaches through the
    /// compositions of the value ([`route`]), the one that composed it last
    /// where the read reaches no other, and `reader` where a join left them.
    fn origin(
        ir: &SsaFunction<T>,
        flags: SsaVarId,
        mask: FlagsMask,
        allowance: &Allowance,
        reader: &T::OriginalInstruction,
    ) -> T::OriginalInstruction {
        let source = match route(ir, flags, mask, allowance) {
            Some(FlagSource::Flags(source)) => source,
            Some(FlagSource::Bit(_) | FlagSource::Chosen { .. }) | None => flags,
        };
        ir.get_definition_instruction(source)
            .map_or_else(|| reader.clone(), |set| set.original().clone())
    }

    /// The type of `var`.
    fn type_of(&self, var: SsaVarId) -> Option<T::Type> {
        self.editor
            .function()
            .variable(var)
            .map(|variable| variable.var_type().clone())
    }

    /// A fresh variable of `ty`, defined where the read is.
    fn fresh(&mut self, ty: T::Type) -> SsaVarId {
        let site =
            DefSite::instruction(self.block_idx, self.instr_idx.saturating_add(self.inserted));
        self.editor
            .create_fresh_variable(VariableOrigin::Phi, 0, site, ty)
    }

    /// Inserts `op` before the read.
    fn emit(&mut self, op: SsaOp<T>) -> Result<()> {
        self.editor.insert_instruction(
            self.block_idx,
            self.instr_idx.saturating_add(self.inserted),
            SsaInstruction::new(self.origin.clone(), op),
        )?;
        self.inserted = self.inserted.saturating_add(1);
        Ok(())
    }

    /// A fresh `ty` defined as `value`.
    fn constant(&mut self, ty: T::Type, value: ConstValue<T>) -> Result<SsaVarId> {
        let dest = self.fresh(ty);
        self.emit(SsaOp::Const { dest, value })?;
        Ok(dest)
    }

    /// A fresh `ty` defined by `op` of it.
    fn step(&mut self, ty: &T::Type, op: impl FnOnce(SsaVarId) -> SsaOp<T>) -> Result<SsaVarId> {
        let dest = self.fresh(ty.clone());
        self.emit(op(dest))?;
        Ok(dest)
    }

    /// Replaces the read with `op`.
    fn finish(&mut self, op: SsaOp<T>) -> Result<bool> {
        self.editor.replace_instruction_op(
            self.block_idx,
            self.instr_idx.saturating_add(self.inserted),
            op,
        )?;
        Ok(true)
    }

    /// The vector type of `var` and its shape, where it is a vector.
    fn vector(&self, var: SsaVarId) -> Option<(T::Type, VectorShape)> {
        let ty = self.type_of(var)?;
        let shape = T::vector_shape(&ty)?;
        Some((ty, shape))
    }

    /// The integer type of `var` and its width, where it is an integer of 8,
    /// 16, 32 or 64 bits.
    fn integer(&self, var: SsaVarId) -> Option<(T::Type, u32)> {
        let ty = self.type_of(var).filter(T::is_integer)?;
        let bits = T::bit_width(&ty).filter(|bits| matches!(bits, 8 | 16 | 32 | 64))?;
        Some((ty, bits))
    }

    /// Rewrites the read defining `dest` into `read`'s expression; `false`
    /// where its values are not integers it can state it of.
    fn lower(&mut self, dest: SsaVarId, read: ResultFlag) -> Result<bool> {
        let Some(flag_type) = self.type_of(dest) else {
            return Ok(false);
        };
        match read {
            ResultFlag::Known(value) => self.finish(SsaOp::Const {
                dest,
                value: ConstValue::from_bool(value),
            }),
            ResultFlag::Chosen {
                condition,
                true_flags,
                false_flags,
                mask,
            } => {
                let read = |flags: SsaVarId| {
                    move |bit| SsaOp::ReadFlags {
                        dest: bit,
                        flags,
                        mask,
                    }
                };
                let true_val = self.step(&flag_type, read(true_flags))?;
                let false_val = self.step(&flag_type, read(false_flags))?;
                self.finish(SsaOp::Select {
                    dest,
                    condition,
                    true_val,
                    false_val,
                })
            }
            // A vector is zero where every bit is clear (x86 `ptest`); it has
            // no sign.
            ResultFlag::Zero(result) if self.vector(result).is_some() => {
                let Some((ty, shape)) = self.vector(result) else {
                    return Ok(false);
                };
                let Some(zero) = VectorConst::zeroed(shape.lane_bits, shape.lane_count) else {
                    return Ok(false);
                };
                let zero = self.constant(ty, ConstValue::Vector(zero))?;
                self.finish(SsaOp::Ceq {
                    dest,
                    left: result,
                    right: zero,
                    signaling: false,
                })
            }
            ResultFlag::Zero(result) | ResultFlag::Sign(result) => {
                let Some((ty, bits)) = self.integer(result) else {
                    return Ok(false);
                };
                let zero = self.constant(ty, integer_const(bits, 0))?;
                self.finish(if matches!(read, ResultFlag::Sign(_)) {
                    SsaOp::Clt {
                        dest,
                        left: result,
                        right: zero,
                        unsigned: false,
                        signaling: false,
                    }
                } else {
                    SsaOp::Ceq {
                        dest,
                        left: result,
                        right: zero,
                        signaling: false,
                    }
                })
            }
            ResultFlag::Carry { sum, left } => {
                if self.integer(sum).is_none() {
                    return Ok(false);
                }
                self.finish(SsaOp::Clt {
                    dest,
                    left: sum,
                    right: left,
                    unsigned: true,
                    signaling: false,
                })
            }
            ResultFlag::Borrow {
                left,
                right,
                set_when_borrowing,
            } => {
                if self.integer(left).is_none() {
                    return Ok(false);
                }
                if set_when_borrowing {
                    return self.finish(SsaOp::Clt {
                        dest,
                        left,
                        right,
                        unsigned: true,
                        signaling: false,
                    });
                }
                // `left >= right`: the borrow's comparison, negated.
                let below = self.step(&flag_type, |below| SsaOp::Clt {
                    dest: below,
                    left,
                    right,
                    unsigned: true,
                    signaling: false,
                })?;
                self.finish(SsaOp::BoolNot { dest, value: below })
            }
            ResultFlag::NegationBorrow {
                operand,
                set_when_borrowing,
            } => {
                let Some((ty, bits)) = self.integer(operand) else {
                    return Ok(false);
                };
                let zero = self.constant(ty, integer_const(bits, 0))?;
                self.finish(if set_when_borrowing {
                    SsaOp::Cgt {
                        dest,
                        left: operand,
                        right: zero,
                        unsigned: true,
                        signaling: false,
                    }
                } else {
                    SsaOp::Ceq {
                        dest,
                        left: operand,
                        right: zero,
                        signaling: false,
                    }
                })
            }
            ResultFlag::Overflow {
                left,
                right,
                result,
                subtraction,
            } => {
                let Some((ty, bits)) = self.integer(result) else {
                    return Ok(false);
                };
                let xor = |this: &mut Self, a, b| {
                    this.step(&ty, |dest| SsaOp::Xor {
                        dest,
                        left: a,
                        right: b,
                        flags: None,
                    })
                };
                let (first, second) = if subtraction {
                    (xor(self, left, right)?, xor(self, left, result)?)
                } else {
                    (xor(self, left, result)?, xor(self, right, result)?)
                };
                let both = self.step(&ty, |dest| SsaOp::And {
                    dest,
                    left: first,
                    right: second,
                    flags: None,
                })?;
                let zero = self.constant(ty.clone(), integer_const(bits, 0))?;
                self.finish(SsaOp::Clt {
                    dest,
                    left: both,
                    right: zero,
                    unsigned: false,
                    signaling: false,
                })
            }
            ResultFlag::NegationOverflow(operand) => {
                let Some((ty, bits)) = self.integer(operand) else {
                    return Ok(false);
                };
                let least = i64::MIN >> 64u32.saturating_sub(bits);
                let least = self.constant(ty, integer_const(bits, least))?;
                self.finish(SsaOp::Ceq {
                    dest,
                    left: operand,
                    right: least,
                    signaling: false,
                })
            }
            ResultFlag::Parity(result) => {
                let Some((ty, bits)) = self.integer(result) else {
                    return Ok(false);
                };
                // Fold the low byte's bits into bit 0 with three shifted
                // exclusive-ors: even parity leaves it clear.
                let low = self.constant(ty.clone(), integer_const(bits, 0xff))?;
                let mut folded = self.step(&ty, |dest| SsaOp::And {
                    dest,
                    left: result,
                    right: low,
                    flags: None,
                })?;
                for by in [4, 2, 1] {
                    let amount = self.constant(ty.clone(), integer_const(bits, by))?;
                    let shifted = self.step(&ty, |dest| SsaOp::Shr {
                        dest,
                        value: folded,
                        amount,
                        unsigned: true,
                        flags: None,
                    })?;
                    folded = self.step(&ty, |dest| SsaOp::Xor {
                        dest,
                        left: folded,
                        right: shifted,
                        flags: None,
                    })?;
                }
                let one = self.constant(ty.clone(), integer_const(bits, 1))?;
                let odd = self.step(&ty, |dest| SsaOp::And {
                    dest,
                    left: folded,
                    right: one,
                    flags: None,
                })?;
                let zero = self.constant(ty, integer_const(bits, 0))?;
                self.finish(SsaOp::Ceq {
                    dest,
                    left: odd,
                    right: zero,
                    signaling: false,
                })
            }
            ResultFlag::Adjust {
                left,
                right,
                result,
            } => {
                let Some((ty, bits)) = self.integer(result) else {
                    return Ok(false);
                };
                let mut mixed = self.step(&ty, |dest| SsaOp::Xor {
                    dest,
                    left,
                    right: result,
                    flags: None,
                })?;
                if let Some(right) = right {
                    mixed = self.step(&ty, |dest| SsaOp::Xor {
                        dest,
                        left: mixed,
                        right,
                        flags: None,
                    })?;
                }
                let four = self.constant(ty.clone(), integer_const(bits, 4))?;
                let shifted = self.step(&ty, |dest| SsaOp::Shr {
                    dest,
                    value: mixed,
                    amount: four,
                    unsigned: true,
                    flags: None,
                })?;
                let one = self.constant(ty.clone(), integer_const(bits, 1))?;
                let bit = self.step(&ty, |dest| SsaOp::And {
                    dest,
                    left: shifted,
                    right: one,
                    flags: None,
                })?;
                let zero = self.constant(ty, integer_const(bits, 0))?;
                self.finish(SsaOp::Cgt {
                    dest,
                    left: bit,
                    right: zero,
                    unsigned: true,
                    signaling: false,
                })
            }
        }
    }
}

/// The integer constant `value` of `bits` bits, its low bits kept.
fn integer_const<T: Target>(bits: u32, value: i64) -> ConstValue<T> {
    match bits {
        8 => ConstValue::I8(value as i8),
        16 => ConstValue::I16(value as i16),
        32 => ConstValue::I32(value as i32),
        _ => ConstValue::I64(value),
    }
}

/// The relation each edge into `flags` states, one entry per edge.
///
/// A flags value with a recorded relation answers directly, with no edge to
/// name. A flags value that is a phi answers for each of its operands the
/// one relation the operand states ([`single_relation`]). `None` where any
/// operand states nothing, or states a guarded relation, or arrives on an
/// exceptional edge: a throw brings flags from the middle of a protected
/// block, and the comparison's operands, joined as values a terminator
/// brings, would say they arrive from its end.
fn relations_of<T: Target>(
    ir: &SsaFunction<T>,
    relation: &impl Fn(SsaVarId) -> Option<CompareRelation>,
    flags: SsaVarId,
) -> Option<Vec<(Option<usize>, CompareRelation)>> {
    if let Some(recorded) = relation(flags) {
        return (!recorded.conditional).then(|| vec![(None, recorded)]);
    }
    let (_, phi) = ir.find_phi_defining(flags)?;
    let mut resolved = Vec::new();
    for operand in phi.operands() {
        if operand.is_exceptional() {
            return None;
        }
        let stated = single_relation(ir, relation, operand.value(), flags)?;
        resolved.push((Some(operand.predecessor()), stated));
    }
    (!resolved.is_empty()).then_some(resolved)
}

/// The one relation `value`, an operand of the flags phi `join`, brings it:
/// its recorded relation, or that of the one operand of each phi it is
/// through, a nest of loop headers each entered from one way. A join of
/// several ways contributes its own edges only where the phi it feeds has
/// none to give it, so it is none here; so is a guarded relation, and a
/// chain that comes back to a value it passed, which no well-formed function
/// holds.
fn single_relation<T: Target>(
    ir: &SsaFunction<T>,
    relation: &impl Fn(SsaVarId) -> Option<CompareRelation>,
    value: SsaVarId,
    join: SsaVarId,
) -> Option<CompareRelation> {
    let mut passed = BTreeSet::from([join]);
    let mut current = value;
    loop {
        if let Some(recorded) = relation(current) {
            return (!recorded.conditional).then_some(recorded);
        }
        if !passed.insert(current) {
            return None;
        }
        let (_, phi) = ir.find_phi_defining(current)?;
        let [operand] = phi.operands() else {
            return None;
        };
        current = operand.value();
    }
}

/// How each side of the comparison is materialised, given the per-edge
/// relations.
fn sides_of(relations: &[(Option<usize>, CompareRelation)]) -> Option<(Side, Side)> {
    if let [(None, relation)] = relations {
        return Some((Side::Same(relation.left), Side::Same(relation.right)));
    }
    let mut lefts = Vec::new();
    let mut rights = Vec::new();
    for (predecessor, relation) in relations {
        let predecessor = (*predecessor)?;
        lefts.push((predecessor, relation.left));
        rights.push((predecessor, relation.right));
    }
    Some((side(lefts), side(rights)))
}

/// One side, collapsed to the value itself when every edge brings it.
fn side(edges: Vec<(usize, SsaVarId)>) -> Side {
    let first = edges.first().map(|(_, value)| *value);
    match first {
        Some(value) if edges.iter().all(|(_, other)| *other == value) => Side::Same(value),
        _ => Side::Join(edges),
    }
}

/// The single flags value `block` reads, or `None` when it reads none or more
/// than one.
fn sole_flags_read<T: Target>(block: &SsaBlock<T>) -> Option<SsaVarId> {
    let mut found: Option<SsaVarId> = None;
    for instruction in block.instructions() {
        let SsaOp::ReadFlags { flags, .. } = instruction.op() else {
            continue;
        };
        match found {
            Some(seen) if seen != *flags => return None,
            Some(_) => {}
            None => found = Some(*flags),
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::{
        analysis::{
            budget::WorkBudget,
            verifier::{SsaVerifier, VerifierError, VerifyLevel},
        },
        ir::integer::IntegerBits,
        testing::{MACHINE, MockTarget, MockType},
    };

    /// A function with one block holding `ops`, over `count` variables.
    fn function(count: usize, ops: Vec<SsaOp<MockTarget>>) -> SsaFunction<MockTarget> {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        for _ in 0..count {
            ssa.create_variable(VariableOrigin::Phi, 0, DefSite::phi(0), MockType::Unknown);
        }
        let mut block = SsaBlock::new(0);
        for op in ops {
            block.add_instruction(SsaInstruction::synthetic(op));
        }
        block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(block);
        ssa.recompute_uses();
        ssa
    }

    fn v(index: usize) -> SsaVarId {
        SsaVarId::from_index(index)
    }

    /// The constant the read of `mask` folds to, after `fold_result_flag_reads`
    /// with `conventions`, of the flags `operation` defines from the 32-bit
    /// constants `left` and `right`, each instruction evaluated by
    /// [`Machine::evaluate`](crate::analysis::Machine::evaluate), as a boolean; `None`
    /// where the read stays a read.
    fn folded_flag(
        operation: &str,
        (left, right): (i32, i32),
        mask: FlagsMask,
        conventions: FlagConventions,
    ) -> Option<bool> {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let x = defined_at(&mut ir, 0, 0);
        let y = defined_at(&mut ir, 0, 1);
        let result = defined_at(&mut ir, 0, 2);
        let flags = defined_at(&mut ir, 0, 2);
        let read = defined_at(&mut ir, 0, 3);
        let op = match operation {
            "add" => SsaOp::Add {
                dest: result,
                left: x,
                right: y,
                flags: Some(flags),
            },
            "sub" => SsaOp::Sub {
                dest: result,
                left: x,
                right: y,
                flags: Some(flags),
            },
            "and" => SsaOp::And {
                dest: result,
                left: x,
                right: y,
                flags: Some(flags),
            },
            "xor" => SsaOp::Xor {
                dest: result,
                left: x,
                right: y,
                flags: Some(flags),
            },
            "mul" => SsaOp::Mul {
                dest: result,
                left: x,
                right: y,
                flags: Some(flags),
            },
            _ => SsaOp::Neg {
                dest: result,
                operand: x,
                flags: Some(flags),
            },
        };
        let mut ops = vec![
            SsaOp::Const {
                dest: x,
                value: ConstValue::I32(left),
            },
            SsaOp::Const {
                dest: y,
                value: ConstValue::I32(right),
            },
            op,
        ];
        ops.push(SsaOp::ReadFlags {
            dest: read,
            flags,
            mask,
        });
        ops.push(SsaOp::returns(Some(read)));
        add_block(&mut ir, 0, ops);
        ir.recompute_uses();
        fold_result_flag_reads(&mut ir, conventions, &Allowance::new(WorkBudget::DEFAULT)).ok()?;
        let mut known: HashMap<SsaVarId, ConstValue<MockTarget>> = HashMap::new();
        for instruction in ir.block(0)?.instructions() {
            let op = instruction.op();
            if let (Some(dest), Some(value)) = (
                op.dest(),
                MACHINE.evaluate(op, None, |var| known.get(&var).cloned()),
            ) {
                known.insert(dest, value);
            }
        }
        // The edit renumbers what it leaves unused, so the read is what the
        // block returns.
        let returned =
            ir.block(0)?
                .instructions()
                .iter()
                .find_map(|instruction| match instruction.op() {
                    SsaOp::Return { value, .. } => *value,
                    _ => None,
                })?;
        // A comparison folds to a boolean, or to an integer of 0 or 1.
        match known.get(&returned)? {
            ConstValue::True => Some(true),
            ConstValue::False => Some(false),
            ConstValue::I32(value) => Some(*value != 0),
            _ => None,
        }
    }

    /// **Every arithmetic flag of a constant operation folds to its value.**
    /// The x86 conventions: the zero, sign, carry, overflow, parity and adjust
    /// flags of additions, subtractions and a negation, the carry and
    /// overflow a logical operation clears, against the values Intel's manual
    /// states for each pair: `0x7fffffff + 1` overflows into the sign with
    /// even parity and a carry out of bit 3, `0xffffffff + 1` carries out and
    /// is zero, `3 - 5` borrows, `0x80000000 - 1` overflows, `neg 0x80000000`
    /// overflows and borrows, `0xf0 & 0x0f` is zero.
    #[test]
    fn every_arithmetic_flag_of_a_constant_operation_folds() {
        let x86 = FlagConventions::X86;
        let t = Some(true);
        let f = Some(false);
        for (operation, operands, mask, expected) in [
            ("add", (0x7fff_ffff, 1), FlagsMask::CARRY, &f),
            ("add", (0x7fff_ffff, 1), FlagsMask::OVERFLOW, &t),
            ("add", (0x7fff_ffff, 1), FlagsMask::SIGN, &t),
            ("add", (0x7fff_ffff, 1), FlagsMask::ZERO, &f),
            ("add", (0x7fff_ffff, 1), FlagsMask::PARITY, &t),
            ("add", (0x7fff_ffff, 1), FlagsMask::ADJUST, &t),
            ("add", (-1, 1), FlagsMask::CARRY, &t),
            ("add", (-1, 1), FlagsMask::OVERFLOW, &f),
            ("add", (-1, 1), FlagsMask::ZERO, &t),
            ("add", (i32::MIN, i32::MIN), FlagsMask::CARRY, &t),
            ("add", (i32::MIN, i32::MIN), FlagsMask::OVERFLOW, &t),
            ("add", (i32::MIN, i32::MIN), FlagsMask::ADJUST, &f),
            ("add", (5, 3), FlagsMask::PARITY, &f),
            ("add", (5, 3), FlagsMask::ADJUST, &f),
            ("add", (0xf, 1), FlagsMask::ADJUST, &t),
            ("add", (0xf, 1), FlagsMask::PARITY, &f),
            ("sub", (3, 5), FlagsMask::CARRY, &t),
            ("sub", (3, 5), FlagsMask::OVERFLOW, &f),
            ("sub", (3, 5), FlagsMask::SIGN, &t),
            ("sub", (3, 5), FlagsMask::PARITY, &f),
            ("sub", (3, 5), FlagsMask::ADJUST, &t),
            ("sub", (i32::MIN, 1), FlagsMask::OVERFLOW, &t),
            ("sub", (i32::MIN, 1), FlagsMask::CARRY, &f),
            ("sub", (5, 5), FlagsMask::ZERO, &t),
            ("sub", (5, 5), FlagsMask::PARITY, &t),
            ("neg", (0, 0), FlagsMask::CARRY, &f),
            ("neg", (0, 0), FlagsMask::ZERO, &t),
            ("neg", (5, 0), FlagsMask::CARRY, &t),
            ("neg", (5, 0), FlagsMask::OVERFLOW, &f),
            ("neg", (i32::MIN, 0), FlagsMask::OVERFLOW, &t),
            ("neg", (i32::MIN, 0), FlagsMask::CARRY, &t),
            ("and", (0xf0, 0x0f), FlagsMask::ZERO, &t),
            ("and", (0xf0, 0x0f), FlagsMask::CARRY, &f),
            ("and", (0xf0, 0x0f), FlagsMask::OVERFLOW, &f),
            ("and", (0xf0, 0x0f), FlagsMask::PARITY, &t),
            ("xor", (0x7f, 0), FlagsMask::PARITY, &f),
            ("xor", (-1, 0), FlagsMask::SIGN, &t),
        ] {
            assert_eq!(
                &folded_flag(operation, operands, mask, x86),
                expected,
                "{operation} {operands:?} {mask:?}"
            );
        }
    }

    /// **A flag an architecture defines its own way folds only under its
    /// conventions.** ARM's subtraction carries where it does not borrow (`3 -
    /// 5` clears it, `5 - 3` sets it), and its logical operations keep the
    /// shifter's carry and their overflow, so those reads stay; no
    /// architecture's convention states the parity of ARM's flags, nor any
    /// flag of a multiplication but its zero and sign, which stay reads too.
    #[test]
    fn an_architecture_specific_flag_folds_only_under_its_conventions() {
        let arm = FlagConventions::ARM;
        let x86 = FlagConventions::X86;
        assert_eq!(
            folded_flag("sub", (3, 5), FlagsMask::CARRY, arm),
            Some(false)
        );
        assert_eq!(
            folded_flag("sub", (5, 3), FlagsMask::CARRY, arm),
            Some(true)
        );
        assert_eq!(
            folded_flag("neg", (5, 0), FlagsMask::CARRY, arm),
            Some(false)
        );
        assert_eq!(folded_flag("and", (1, 1), FlagsMask::CARRY, arm), None);
        assert_eq!(folded_flag("and", (1, 1), FlagsMask::OVERFLOW, arm), None);
        assert_eq!(folded_flag("add", (1, 1), FlagsMask::PARITY, arm), None);
        assert_eq!(
            folded_flag("add", (1, 1), FlagsMask::OVERFLOW, arm),
            Some(false)
        );
        assert_eq!(
            folded_flag("sub", (3, 5), FlagsMask::CARRY, FlagConventions::UNSTATED),
            None
        );
        assert_eq!(folded_flag("mul", (2, 3), FlagsMask::CARRY, x86), None);
        assert_eq!(folded_flag("mul", (2, 3), FlagsMask::OVERFLOW, x86), None);
        assert_eq!(folded_flag("mul", (2, 3), FlagsMask::PARITY, x86), None);
        assert_eq!(folded_flag("mul", (0, 3), FlagsMask::ZERO, x86), Some(true));
    }

    /// A value the function was entered with, defined by no instruction.
    fn live_in(ir: &mut SsaFunction<MockTarget>) -> SsaVarId {
        ir.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::I32,
        )
    }

    /// A value defined by instruction `index` of block `block`.
    fn defined_at(ir: &mut SsaFunction<MockTarget>, block: usize, index: usize) -> SsaVarId {
        ir.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(block, index),
            MockType::I32,
        )
    }

    /// Adds `ops` as block `index`.
    fn add_block(ir: &mut SsaFunction<MockTarget>, index: usize, ops: Vec<SsaOp<MockTarget>>) {
        let mut block = SsaBlock::new(index);
        for op in ops {
            block.add_instruction(SsaInstruction::synthetic(op));
        }
        ir.add_block(block);
    }

    /// The `Greater` expansion the lift emits when no single flag bit carries
    /// the condition, over `flags` and `second` (the flags its second read
    /// reads), branching to blocks 1 and 2.
    fn expansion(
        ir: &mut SsaFunction<MockTarget>,
        block: usize,
        start: usize,
        flags: SsaVarId,
        second: SsaVarId,
    ) -> Vec<SsaOp<MockTarget>> {
        let sign = defined_at(ir, block, start);
        let overflow = defined_at(ir, block, start + 1);
        let condition = defined_at(ir, block, start + 2);
        vec![
            SsaOp::ReadFlags {
                dest: sign,
                flags,
                mask: FlagsMask::SIGN,
            },
            SsaOp::ReadFlags {
                dest: overflow,
                flags: second,
                mask: FlagsMask::OVERFLOW,
            },
            SsaOp::Ceq {
                dest: condition,
                left: sign,
                right: overflow,
                signaling: false,
            },
            SsaOp::Branch {
                condition,
                true_target: 1,
                false_target: 2,
            },
        ]
    }

    /// `cmp a, b` followed by the expansion of `a > b`, branching on it.
    ///
    /// `split_flags` gives the second read a *different* flags value, the
    /// ambiguous shape the fold must decline.
    fn expanded_branch(
        split_flags: bool,
    ) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId, SsaVarId) {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let left = live_in(&mut ir);
        let right = live_in(&mut ir);
        let other_flags = live_in(&mut ir);
        // `Sub` defines both its result and its flags output.
        let scratch = defined_at(&mut ir, 0, 0);
        let flags = defined_at(&mut ir, 0, 0);
        let second = if split_flags { other_flags } else { flags };
        let mut entry = vec![SsaOp::Sub {
            dest: scratch,
            left,
            right,
            flags: Some(flags),
        }];
        entry.extend(expansion(&mut ir, 0, 1, flags, second));
        add_block(&mut ir, 0, entry);
        for index in 1..3 {
            add_block(&mut ir, index, vec![SsaOp::returns(None)]);
        }
        (ir, left, right, flags)
    }

    /// The branch of block 0, expanded from `a > b`.
    fn greater_at_entry() -> [ExpandedCondition; 1] {
        [ExpandedCondition {
            block_idx: 0,
            cmp: CmpKind::Gt,
            unsigned: false,
            float: Some((CmpKind::Gt, false)),
        }]
    }

    /// The relation recorded for `flags`, and none for anything else.
    fn recorded(
        flags: SsaVarId,
        left: SsaVarId,
        right: SsaVarId,
        conditional: bool,
    ) -> impl Fn(SsaVarId) -> Option<CompareRelation> {
        move |asked| {
            (asked == flags).then_some(CompareRelation {
                left,
                right,
                conditional,
                float: false,
            })
        }
    }

    /// The condition the lift could not fold across a block boundary becomes
    /// the comparison the program makes.
    #[test]
    fn a_recorded_comparison_folds_into_a_branch_cmp() {
        let (mut ir, left, right, flags) = expanded_branch(false);
        assert!(matches!(
            fold_flag_conditions(
                &mut ir,
                &greater_at_entry(),
                recorded(flags, left, right, false)
            ),
            Ok(true)
        ));
        let terminator = ir.block(0).and_then(SsaBlock::control_terminator);
        assert!(
            matches!(
                terminator,
                Some(SsaOp::BranchCmp {
                    left: l,
                    right: r,
                    cmp: CmpKind::Gt,
                    unsigned: false,
                    true_target: 1,
                    false_target: 2,
                }) if *l == left && *r == right
            ),
            "expected a comparison branch, got {terminator:?}"
        );
    }

    /// A float compare's flags fold by the condition's float reading: the
    /// condition that is a signed greater-than after an integer compare is an
    /// unordered `nle` after this float one, which the branch states, and a
    /// condition with no float reading leaves the flag reads as they are.
    #[test]
    fn a_float_compare_folds_by_its_float_reading() {
        let float = |flags, left, right| {
            move |asked| {
                (asked == flags).then_some(CompareRelation {
                    left,
                    right,
                    conditional: false,
                    float: true,
                })
            }
        };
        let (mut ir, left, right, flags) = expanded_branch(false);
        let unordered = [ExpandedCondition {
            block_idx: 0,
            cmp: CmpKind::Gt,
            unsigned: false,
            float: Some((CmpKind::Lt, true)),
        }];
        assert!(matches!(
            fold_flag_conditions(&mut ir, &unordered, float(flags, left, right)),
            Ok(true)
        ));
        let terminator = ir.block(0).and_then(SsaBlock::control_terminator);
        assert!(
            matches!(
                terminator,
                Some(SsaOp::BranchCmp {
                    cmp: CmpKind::Lt,
                    unsigned: true,
                    ..
                })
            ),
            "expected the float relation, got {terminator:?}"
        );
        let (mut ir, left, right, flags) = expanded_branch(false);
        let no_reading = [ExpandedCondition {
            float: None,
            ..greater_at_entry()[0]
        }];
        assert!(matches!(
            fold_flag_conditions(&mut ir, &no_reading, float(flags, left, right)),
            Ok(false)
        ));
    }

    /// A conditional compare established its relation on one path only, so
    /// the fold declines rather than state it unconditionally.
    #[test]
    fn a_guarded_relation_is_never_folded() {
        let (mut ir, left, right, flags) = expanded_branch(false);
        assert!(matches!(
            fold_flag_conditions(
                &mut ir,
                &greater_at_entry(),
                recorded(flags, left, right, true)
            ),
            Ok(false)
        ));
        assert!(matches!(
            ir.block(0).and_then(SsaBlock::control_terminator),
            Some(SsaOp::Branch { .. })
        ));
    }

    /// Two flags values in one block leave it unsaid which produced the
    /// condition.
    #[test]
    fn two_flags_values_in_a_block_are_ambiguous() {
        let (mut ir, left, right, flags) = expanded_branch(true);
        assert!(matches!(
            fold_flag_conditions(
                &mut ir,
                &greater_at_entry(),
                recorded(flags, left, right, false)
            ),
            Ok(false)
        ));
        assert!(matches!(
            ir.block(0).and_then(SsaBlock::control_terminator),
            Some(SsaOp::Branch { .. })
        ));
    }

    /// Most flag definitions are arithmetic and state no relation, so an
    /// unrecorded flags value folds to nothing.
    #[test]
    fn an_unrecorded_flags_value_does_not_fold() {
        let (mut ir, _, _, _) = expanded_branch(false);
        assert!(matches!(
            fold_flag_conditions(&mut ir, &greater_at_entry(), |_| { None }),
            Ok(false)
        ));
        assert!(matches!(
            ir.block(0).and_then(SsaBlock::control_terminator),
            Some(SsaOp::Branch { .. })
        ));
    }

    /// Flags reaching a loop header through a phi fold into a comparison of
    /// phis over the edges: the left operands differ and join, the right one
    /// is the same on both edges and is used as it is.
    ///
    /// `B0: cmp a, k; jump B3. B4: cmp b, k; jump B3. B3: f = phi(B0: f0,
    /// B4: f1); a > k?` with blocks 1 and 2 the branch's targets.
    #[test]
    fn flags_joined_at_a_phi_fold_into_a_comparison_of_phis() {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let a = live_in(&mut ir);
        let b = live_in(&mut ir);
        let k = live_in(&mut ir);
        let scratch0 = defined_at(&mut ir, 0, 0);
        let f0 = defined_at(&mut ir, 0, 0);
        let scratch1 = defined_at(&mut ir, 4, 0);
        let f1 = defined_at(&mut ir, 4, 0);
        let f = ir.create_variable(VariableOrigin::Phi, 0, DefSite::phi(3), MockType::I32);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::Sub {
                    dest: scratch0,
                    left: a,
                    right: k,
                    flags: Some(f0),
                },
                SsaOp::Jump { target: 3 },
            ],
        );
        add_block(&mut ir, 1, vec![SsaOp::returns(None)]);
        add_block(&mut ir, 2, vec![SsaOp::Jump { target: 4 }]);
        let header = expansion(&mut ir, 3, 0, f, f);
        add_block(&mut ir, 3, header);
        add_block(
            &mut ir,
            4,
            vec![
                SsaOp::Sub {
                    dest: scratch1,
                    left: b,
                    right: k,
                    flags: Some(f1),
                },
                SsaOp::Jump { target: 3 },
            ],
        );
        let mut phi = PhiNode::new(f, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(f0, 0));
        phi.add_operand(PhiOperand::new(f1, 4));
        ir.block_mut(3).unwrap().add_phi(phi);
        ir.recompute_uses();

        let relation = move |flags: SsaVarId| {
            let left = if flags == f0 {
                a
            } else if flags == f1 {
                b
            } else {
                return None;
            };
            Some(CompareRelation {
                left,
                right: k,
                conditional: false,
                float: false,
            })
        };
        let conditions = [ExpandedCondition {
            block_idx: 3,
            cmp: CmpKind::Gt,
            unsigned: false,
            float: None,
        }];
        assert!(matches!(
            fold_flag_conditions(&mut ir, &conditions, relation),
            Ok(true)
        ));
        let header = ir.block(3).unwrap();
        let Some(SsaOp::BranchCmp { left, right, .. }) = header.control_terminator() else {
            panic!("expected a comparison branch in the header");
        };
        assert_eq!(*right, k, "the right side is the same on every edge");
        let joined = header
            .find_phi_defining(*left)
            .expect("the left side is a phi in the header");
        let mut operands: Vec<(usize, SsaVarId)> = joined
            .operands()
            .iter()
            .map(|operand| (operand.predecessor(), operand.value()))
            .collect();
        operands.sort_unstable();
        assert_eq!(operands, [(0, a), (4, b)]);
    }

    /// `B0: sub a, b; jump B3. B4: sub c, d; jump B3. B3: f = phi(B0: f0,
    /// B4: f1); branch on f`, with blocks 1 and 2 the branch's targets: `a`
    /// and `b` of type `narrow`, `c` and `d` of type `wide`, folded as `cmp`
    /// read unsigned or not, or as a float reading. `thrown` has `f1` arrive
    /// on an exceptional edge. Returns the function as folded, whether it
    /// folded, and `[a, b, c, d]`.
    fn folded_across_widths(
        narrow: MockType,
        wide: MockType,
        cmp: CmpKind,
        reading: Option<bool>,
        thrown: bool,
    ) -> (SsaFunction<MockTarget>, bool, [SsaVarId; 4]) {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let mut operand =
            |ty: MockType| ir.create_variable(VariableOrigin::EntryLiveIn, 0, DefSite::entry(), ty);
        let operands = [
            operand(narrow),
            operand(narrow),
            operand(wide),
            operand(wide),
        ];
        let [a, b, c, d] = operands;
        let scratch0 = ir.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            narrow,
        );
        let f0 = defined_at(&mut ir, 0, 0);
        let scratch1 = ir.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(4, 0),
            wide,
        );
        let f1 = defined_at(&mut ir, 4, 0);
        let f = ir.create_variable(VariableOrigin::Phi, 0, DefSite::phi(3), MockType::I32);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::Sub {
                    dest: scratch0,
                    left: a,
                    right: b,
                    flags: Some(f0),
                },
                SsaOp::Jump { target: 3 },
            ],
        );
        add_block(&mut ir, 1, vec![SsaOp::returns(None)]);
        add_block(&mut ir, 2, vec![SsaOp::Jump { target: 4 }]);
        let header = expansion(&mut ir, 3, 0, f, f);
        add_block(&mut ir, 3, header);
        add_block(
            &mut ir,
            4,
            vec![
                SsaOp::Sub {
                    dest: scratch1,
                    left: c,
                    right: d,
                    flags: Some(f1),
                },
                SsaOp::Jump { target: 3 },
            ],
        );
        let mut phi = PhiNode::new(f, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(f0, 0));
        phi.add_operand(if thrown {
            PhiOperand::exceptional(f1, 4)
        } else {
            PhiOperand::new(f1, 4)
        });
        ir.block_mut(3).unwrap().add_phi(phi);
        ir.recompute_uses();

        let float = reading.is_none();
        let relation = move |flags: SsaVarId| {
            let (left, right) = if flags == f0 {
                (a, b)
            } else if flags == f1 {
                (c, d)
            } else {
                return None;
            };
            Some(CompareRelation {
                left,
                right,
                conditional: false,
                float,
            })
        };
        let conditions = [ExpandedCondition {
            block_idx: 3,
            cmp,
            unsigned: reading.unwrap_or(false),
            float: float.then_some((cmp, false)),
        }];
        let folded = fold_flag_conditions(&mut ir, &conditions, relation).expect("folds");
        (ir, folded, operands)
    }

    /// The operands of the comparison block 3 of `ir` branches on, each with
    /// the values it joins by predecessor.
    fn compared_joins(ir: &SsaFunction<MockTarget>) -> [Vec<(usize, SsaVarId)>; 2] {
        let header = ir.block(3).unwrap();
        let Some(SsaOp::BranchCmp { left, right, .. }) = header.control_terminator() else {
            panic!("expected a comparison branch in the header");
        };
        [*left, *right].map(|side| {
            let joined = header
                .find_phi_defining(side)
                .expect("each side is a phi in the header");
            assert_eq!(
                ir.variable(side).unwrap().var_type(),
                &MockType::U16,
                "the phi is as wide as the widest edge"
            );
            let mut operands: Vec<(usize, SsaVarId)> = joined
                .operands()
                .iter()
                .map(|operand| (operand.predecessor(), operand.value()))
                .collect();
            operands.sort_unstable();
            operands
        })
    }

    /// **Edges that compare at different widths are compared at the widest.**
    /// `test dl, dl` on one edge and `cmp dx, cx` on another, joined at a
    /// branch: the comparison reads phis of the operands, and a phi joins
    /// values of one width, so the byte edge's operands are extended in their
    /// predecessor, with zeros for an unsigned reading, which keeps the
    /// order. The verifier finds every phi as wide as its operands.
    #[test]
    fn edges_compared_at_different_widths_are_compared_at_the_widest() {
        let (ir, folded, [a, b, c, d]) =
            folded_across_widths(MockType::U8, MockType::U16, CmpKind::Gt, Some(true), false);
        assert!(folded);
        let [left, right] = compared_joins(&ir);
        for (joined, narrow, wide) in [(left, a, c), (right, b, d)] {
            assert_eq!(joined[1], (4, wide), "the wide edge brings its own value");
            let (predecessor, extended) = joined[0];
            assert_eq!(predecessor, 0);
            let definition = ir
                .block(0)
                .unwrap()
                .instructions()
                .iter()
                .find(|instruction| instruction.def() == Some(extended))
                .expect("the extension is in the predecessor");
            assert!(matches!(
                definition.op(),
                SsaOp::IntConv { operand, target: MockType::U16, unsigned: true, .. }
                    if *operand == narrow
            ));
        }
        let findings = SsaVerifier::new(&ir).verify(VerifyLevel::Standard);
        assert!(
            !findings
                .iter()
                .any(|finding| matches!(finding, VerifierError::PhiWidthMismatch { .. })),
            "{findings:?}"
        );
    }

    /// **A signed reading extends with the sign, and a float is widened.**
    /// `-1 > 0` read signed at eight bits is false, and at sixteen it is
    /// false only of the sign-extended `-1`; a float of a narrower format
    /// widens to the same number. Operands of no kind the reading extends -
    /// an integer under a float reading - are not folded at all.
    #[test]
    fn a_widening_keeps_the_reading_of_the_comparison() {
        let extension = |ir: &SsaFunction<MockTarget>| {
            ir.block(0)
                .unwrap()
                .instructions()
                .iter()
                .find_map(|instruction| match instruction.op() {
                    SsaOp::IntConv { unsigned, .. } => Some(Some(*unsigned)),
                    SsaOp::FloatConv { .. } => Some(None),
                    _ => None,
                })
                .expect("the narrow edge is extended")
        };
        let (signed, folded, _) =
            folded_across_widths(MockType::I8, MockType::I16, CmpKind::Gt, Some(false), false);
        assert!(folded);
        assert_eq!(extension(&signed), Some(false), "a sign extension");
        let (float, folded, _) =
            folded_across_widths(MockType::BF16, MockType::F64, CmpKind::Gt, None, false);
        assert!(folded);
        assert_eq!(extension(&float), None, "a float conversion");
        let (_, folded, _) =
            folded_across_widths(MockType::U8, MockType::F64, CmpKind::Gt, None, false);
        assert!(!folded, "a byte is no float to widen");
    }

    /// **Sides of different widths fold as they stand.** ARM's `cmp r3, #0x5b;
    /// bhi` compares a word against an immediate the lift types narrower:
    /// every edge brings the same two values, so there is no join to widen,
    /// and the branch is the comparison of the two, extended nowhere. Only
    /// sides joined from edges of different widths are widened.
    #[test]
    fn sides_of_different_widths_fold_as_they_stand() {
        let (mut ir, left, right, flags) = expanded_branch(false);
        if let Some(variable) = ir.variable_mut(right) {
            variable.set_type(MockType::U8);
        }
        assert!(matches!(
            fold_flag_conditions(
                &mut ir,
                &greater_at_entry(),
                recorded(flags, left, right, false)
            ),
            Ok(true)
        ));
        assert!(matches!(
            ir.block(0).and_then(SsaBlock::control_terminator),
            Some(SsaOp::BranchCmp { left: l, right: r, .. }) if *l == left && *r == right
        ));
        assert!(
            !ir.blocks()
                .iter()
                .flat_map(SsaBlock::instructions)
                .any(|instruction| matches!(instruction.op(), SsaOp::IntConv { .. })),
            "nothing is extended"
        );
    }

    /// **A join of a width not yet known folds as it stands.** The flags a
    /// dispatcher loop's head and its latch both set by `cmp eax, 2` join
    /// before the types reach the latch's value: the branch still folds into
    /// a comparison of the joined values, and nothing is extended. Only widths
    /// known to differ call for an extension.
    #[test]
    fn a_join_of_a_width_not_yet_known_folds_as_it_stands() {
        let (ir, folded, _) = folded_across_widths(
            MockType::Unknown,
            MockType::U16,
            CmpKind::Gt,
            Some(true),
            false,
        );
        assert!(folded, "{ir}");
        assert!(
            !ir.blocks()
                .iter()
                .flat_map(SsaBlock::instructions)
                .any(|instruction| matches!(instruction.op(), SsaOp::IntConv { .. })),
            "nothing is extended:\n{ir}"
        );
    }

    /// **Flags a throw brings are not folded.** A handler branching on flags
    /// one of its ways brings from the middle of a protected block has no
    /// comparison of phis to branch on: a phi joining the operands would say
    /// they arrive from the block's end. The control, the same join over a
    /// normal edge, folds.
    #[test]
    fn flags_a_throw_brings_are_not_folded() {
        let folded = |thrown| {
            folded_across_widths(
                MockType::U16,
                MockType::U16,
                CmpKind::Gt,
                Some(true),
                thrown,
            )
            .1
        };
        assert!(!folded(true));
        assert!(folded(false));
    }

    /// **The carry of an addition is its unsigned overflow, and of a
    /// subtraction the borrow or its complement.** `lo = x + y` carries
    /// exactly when `lo < x`, unsigned, so the carry read a 32-bit target's
    /// 64-bit addition makes - `hi = a + b + carry` - is that comparison. A
    /// subtraction's carry is `x < y` where it is set on a borrow (x86) and
    /// `x >= y` where it is set without one (ARM). The control states no
    /// convention, and the subtraction's carry stays a read.
    #[test]
    fn the_carry_of_an_addition_is_its_unsigned_overflow() {
        let folded = |subtraction: SubtractionCarry| {
            let mut ir = SsaFunction::<MockTarget>::new(0, 0);
            let x = live_in(&mut ir);
            let y = live_in(&mut ir);
            let sum = defined_at(&mut ir, 0, 0);
            let flags = defined_at(&mut ir, 0, 0);
            let carry = defined_at(&mut ir, 0, 1);
            let difference = defined_at(&mut ir, 0, 2);
            let borrow_flags = defined_at(&mut ir, 0, 2);
            let borrow = defined_at(&mut ir, 0, 3);
            add_block(
                &mut ir,
                0,
                vec![
                    SsaOp::Add {
                        dest: sum,
                        left: x,
                        right: y,
                        flags: Some(flags),
                    },
                    SsaOp::ReadFlags {
                        dest: carry,
                        flags,
                        mask: FlagsMask::CARRY,
                    },
                    SsaOp::Sub {
                        dest: difference,
                        left: x,
                        right: y,
                        flags: Some(borrow_flags),
                    },
                    SsaOp::ReadFlags {
                        dest: borrow,
                        flags: borrow_flags,
                        mask: FlagsMask::CARRY,
                    },
                    SsaOp::returns(Some(carry)),
                ],
            );
            ir.recompute_uses();
            assert!(matches!(
                fold_result_flag_reads(
                    &mut ir,
                    FlagConventions {
                        subtraction,
                        ..FlagConventions::UNSTATED
                    },
                    &Allowance::new(WorkBudget::DEFAULT),
                ),
                Ok(true)
            ));
            let ops: Vec<SsaOp<MockTarget>> = ir
                .block(0)
                .unwrap()
                .instructions()
                .iter()
                .map(|instruction| instruction.op().clone())
                .collect();
            (ops, x, y, sum, carry, borrow)
        };

        let (ops, x, y, sum, carry, borrow) = folded(SubtractionCarry::Unstated);
        assert!(ops.iter().any(|op| matches!(
            op,
            SsaOp::Clt { dest, left, right, unsigned: true, .. }
                if *dest == carry && *left == sum && *right == x
        )));
        assert!(
            ops.iter()
                .any(|op| matches!(op, SsaOp::ReadFlags { dest, .. } if *dest == borrow)),
            "the control: a subtraction's carry stays a read"
        );

        let (ops, _, _, _, _, _) = folded(SubtractionCarry::Borrow);
        assert!(ops.iter().any(|op| matches!(
            op,
            SsaOp::Clt { dest, left, right, unsigned: true, .. }
                if *dest == borrow && *left == x && *right == y
        )));

        // A carry set where nothing is borrowed is `x >= y`: the borrow's
        // comparison, negated.
        let (ops, _, _, _, _, _) = folded(SubtractionCarry::NoBorrow);
        let below = ops.iter().find_map(|op| match op {
            SsaOp::Clt {
                dest,
                left,
                right,
                unsigned: true,
                ..
            } if *left == x && *right == y => Some(*dest),
            _ => None,
        });
        assert!(
            ops.iter().any(|op| matches!(
                op,
                SsaOp::BoolNot { dest, value } if *dest == borrow && Some(*value) == below
            )),
            "{ops:?}"
        );
        assert!(!ops.iter().any(|op| matches!(op, SsaOp::ReadFlags { .. })));
    }

    /// A read of the zero flag of an operation that sets it from its result
    /// is that result's comparison with zero, and a read of the sign flag is
    /// its comparison below zero.
    #[test]
    fn a_result_flag_read_is_a_comparison_with_zero() {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let x = live_in(&mut ir);
        let y = live_in(&mut ir);
        let sum = defined_at(&mut ir, 0, 0);
        let flags = defined_at(&mut ir, 0, 0);
        let zero = defined_at(&mut ir, 0, 1);
        let negative = defined_at(&mut ir, 0, 2);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::Add {
                    dest: sum,
                    left: x,
                    right: y,
                    flags: Some(flags),
                },
                SsaOp::ReadFlags {
                    dest: zero,
                    flags,
                    mask: FlagsMask::ZERO,
                },
                SsaOp::ReadFlags {
                    dest: negative,
                    flags,
                    mask: FlagsMask::SIGN,
                },
                SsaOp::returns(Some(zero)),
            ],
        );
        ir.recompute_uses();

        assert!(matches!(
            fold_result_flag_reads(
                &mut ir,
                FlagConventions::UNSTATED,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(true)
        ));
        let ops: Vec<&SsaOp<MockTarget>> = ir
            .block(0)
            .unwrap()
            .instructions()
            .iter()
            .map(SsaInstruction::op)
            .collect();
        assert!(ops.iter().any(|op| matches!(
            op,
            SsaOp::Ceq { dest, left, .. } if *dest == zero && *left == sum
        )));
        assert!(ops.iter().any(|op| matches!(
            op,
            SsaOp::Clt { dest, left, unsigned: false, .. } if *dest == negative && *left == sum
        )));
        assert!(
            !ops.iter().any(|op| matches!(op, SsaOp::ReadFlags { .. })),
            "{ops:?}"
        );
    }

    /// **A read of flags a select chooses is the select of the reads.** A
    /// shift by a register keeps the flags it inherited where the count is
    /// zero and states its own otherwise: the zero flag of `c ? add : sub` is
    /// `c ? sum == 0 : difference == 0`, each read folded as it would be on
    /// its own, and no flags read is left.
    #[test]
    fn a_flag_read_of_a_choice_is_a_choice_of_reads() {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let (x, y, condition) = (live_in(&mut ir), live_in(&mut ir), live_in(&mut ir));
        let sum = defined_at(&mut ir, 0, 0);
        let added = defined_at(&mut ir, 0, 0);
        let difference = defined_at(&mut ir, 0, 1);
        let subtracted = defined_at(&mut ir, 0, 1);
        let chosen = defined_at(&mut ir, 0, 2);
        let zero = defined_at(&mut ir, 0, 3);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::Add {
                    dest: sum,
                    left: x,
                    right: y,
                    flags: Some(added),
                },
                SsaOp::Sub {
                    dest: difference,
                    left: x,
                    right: y,
                    flags: Some(subtracted),
                },
                SsaOp::Select {
                    dest: chosen,
                    condition,
                    true_val: added,
                    false_val: subtracted,
                },
                SsaOp::ReadFlags {
                    dest: zero,
                    flags: chosen,
                    mask: FlagsMask::ZERO,
                },
                SsaOp::returns(Some(zero)),
            ],
        );
        ir.recompute_uses();

        assert!(matches!(
            fold_result_flag_reads(
                &mut ir,
                FlagConventions::UNSTATED,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(true)
        ));
        let ops: Vec<&SsaOp<MockTarget>> = ir
            .block(0)
            .unwrap()
            .instructions()
            .iter()
            .map(SsaInstruction::op)
            .collect();
        let compares = |var: SsaVarId, result: SsaVarId| {
            ops.iter().any(
                |op| matches!(op, SsaOp::Ceq { dest, left, .. } if *dest == var && *left == result),
            )
        };
        assert!(
            ops.iter().any(|op| matches!(
                op,
                SsaOp::Select { dest, condition: c, true_val, false_val }
                    if *dest == zero && *c == condition
                        && compares(*true_val, sum) && compares(*false_val, difference)
            )),
            "{ops:?}"
        );
        assert!(
            !ops.iter().any(|op| matches!(op, SsaOp::ReadFlags { .. })),
            "{ops:?}"
        );
    }

    /// **Flags a tree of selects chooses are read once each.** Forty
    /// selects, each choosing the last whichever way its condition falls, are
    /// two ways to each flags value below them: read once per value, the
    /// read is the subtraction's zero flag, chosen, where reading every way
    /// would read 2^40 of them.
    #[test]
    fn flags_a_tree_of_selects_chooses_are_read_once_each() {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let x = live_in(&mut ir);
        let condition = live_in(&mut ir);
        let constant = defined_at(&mut ir, 0, 0);
        let difference = defined_at(&mut ir, 0, 1);
        let mut chosen = defined_at(&mut ir, 0, 1);
        let mut ops = vec![
            SsaOp::Const {
                dest: constant,
                value: ConstValue::I32(61),
            },
            SsaOp::Sub {
                dest: difference,
                left: x,
                right: constant,
                flags: Some(chosen),
            },
        ];
        for at in 2..42 {
            let dest = defined_at(&mut ir, 0, at);
            ops.push(SsaOp::Select {
                dest,
                condition,
                true_val: chosen,
                false_val: chosen,
            });
            chosen = dest;
        }
        ops.push(SsaOp::returns(None));
        add_block(&mut ir, 0, ops);
        ir.recompute_uses();
        let read = ResultFlag::read(
            &ir,
            chosen,
            FlagsMask::ZERO,
            FlagConventions::ARM,
            &Allowance::new(WorkBudget::DEFAULT),
        );
        assert!(matches!(read, Some(ResultFlag::Chosen { .. })), "{read:?}");
    }

    /// **A read past its budget of compositions is of the flags it reached,
    /// and says so.** Seventy merges each leave the carry where it was: a
    /// carry read follows them to the first flags within a budget of a
    /// hundred, and to the seventieth from the end of the chain within the
    /// default sixty-four, which the budget reports.
    #[test]
    fn a_read_past_its_budget_of_compositions_says_so() {
        let mut ops = Vec::new();
        for link in 0..70 {
            ops.push(SsaOp::MergeFlags {
                dest: v(link + 2),
                base: v(link + if link == 0 { 0 } else { 1 }),
                update: v(1),
                mask: FlagsMask::ZERO,
            });
        }
        let ssa = function(72, ops);
        let read = |limit: usize| {
            let allowance =
                Allowance::new(WorkBudget::DEFAULT.with_limit(Budget::FlagCompositions, limit));
            (
                route(&ssa, v(71), FlagsMask::CARRY, &allowance),
                allowance.exhausted(),
            )
        };
        assert_eq!(read(100), (Some(FlagSource::Flags(v(0))), vec![]));
        let (reached, exhausted) = read(64);
        assert_eq!(reached, Some(FlagSource::Flags(v(7))));
        assert!(
            matches!(exhausted.as_slice(), [refused] if refused.budget == Budget::FlagCompositions),
            "{exhausted:?}"
        );
    }

    /// **A branch on flags a select chooses branches on the select of their
    /// values.** ARM's `cmp r0, #61; cmpne r0, #0; bne` keeps the first
    /// compare's flags where `r0` is 61 and takes the second's otherwise: the
    /// branch is on the select of `r0 - 61 == 0` and `r0 - 0 == 0`, its
    /// targets exchanged, and no flags are read or branched on once the reads
    /// fold. The control: a branch on flags a select chooses between a
    /// multiplication's carries, which no result states, stays.
    #[test]
    fn a_branch_on_chosen_flags_branches_on_the_chosen_values() {
        let chosen = |multiply: bool| {
            let mut ir = SsaFunction::<MockTarget>::new(0, 0);
            let x = live_in(&mut ir);
            let condition = live_in(&mut ir);
            let constant = defined_at(&mut ir, 0, 0);
            let first = defined_at(&mut ir, 0, 1);
            let first_flags = defined_at(&mut ir, 0, 1);
            let second = defined_at(&mut ir, 0, 2);
            let second_flags = defined_at(&mut ir, 0, 2);
            let flags = defined_at(&mut ir, 0, 3);
            let computed = |dest, flags| {
                if multiply {
                    SsaOp::Mul {
                        dest,
                        left: x,
                        right: constant,
                        flags: Some(flags),
                    }
                } else {
                    SsaOp::Sub {
                        dest,
                        left: x,
                        right: constant,
                        flags: Some(flags),
                    }
                }
            };
            add_block(
                &mut ir,
                0,
                vec![
                    SsaOp::Const {
                        dest: constant,
                        value: ConstValue::I32(61),
                    },
                    computed(first, first_flags),
                    computed(second, second_flags),
                    SsaOp::Select {
                        dest: flags,
                        condition,
                        true_val: second_flags,
                        false_val: first_flags,
                    },
                    SsaOp::BranchFlags {
                        flags,
                        condition: if multiply {
                            FlagCondition::Carry
                        } else {
                            FlagCondition::NotZero
                        },
                        true_target: 1,
                        false_target: 2,
                    },
                ],
            );
            add_block(&mut ir, 1, vec![SsaOp::returns(None)]);
            add_block(&mut ir, 2, vec![SsaOp::returns(None)]);
            ir.recompute_uses();
            ir
        };

        let mut ir = chosen(false);
        assert!(matches!(
            fold_result_flag_branches(
                &mut ir,
                FlagConventions::ARM,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(true)
        ));
        assert!(matches!(
            fold_result_flag_reads(
                &mut ir,
                FlagConventions::ARM,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(true)
        ));
        let ops: Vec<&SsaOp<MockTarget>> = ir
            .block(0)
            .into_iter()
            .flat_map(SsaBlock::instructions)
            .map(SsaInstruction::op)
            .collect();
        let selected =
            ops.iter().find_map(|op| {
                match op {
            SsaOp::Select { dest, true_val, false_val, .. }
                if ops.iter().any(|defining| {
                    matches!(defining, SsaOp::Ceq { dest: zero, .. } if zero == true_val)
                }) && ops.iter().any(|defining| {
                    matches!(defining, SsaOp::Ceq { dest: zero, .. } if zero == false_val)
                }) =>
            {
                Some(*dest)
            }
            _ => None,
        }
            });
        assert!(
            ops.iter().any(|op| matches!(
                op,
                SsaOp::Branch { condition, true_target: 2, false_target: 1 } if Some(*condition) == selected
            )),
            "{ops:?}"
        );
        assert!(
            !ops.iter()
                .any(|op| matches!(op, SsaOp::ReadFlags { .. } | SsaOp::BranchFlags { .. })),
            "{ops:?}"
        );

        let mut ir = chosen(true);
        assert!(matches!(
            fold_result_flag_branches(
                &mut ir,
                FlagConventions::ARM,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(false)
        ));
    }

    /// **A branch on a flag set from a boolean branches on the boolean.**
    /// ARM's `sbcs` sets its carry from its borrow-in, and the lift inserts
    /// the carry it computes ([`SsaOp::InsertFlag`]): `bcs` is a branch on that
    /// boolean, and `bcc` on it with its targets exchanged.
    #[test]
    fn a_branch_on_an_inserted_flag_branches_on_its_boolean() {
        for (condition, holds, fails) in [
            (FlagCondition::Carry, 1, 2),
            (FlagCondition::NotCarry, 2, 1),
        ] {
            let mut ir = SsaFunction::<MockTarget>::new(0, 0);
            let x = live_in(&mut ir);
            let y = live_in(&mut ir);
            let carry = live_in(&mut ir);
            let difference = defined_at(&mut ir, 0, 0);
            let flags = defined_at(&mut ir, 0, 0);
            let inserted = defined_at(&mut ir, 0, 1);
            add_block(
                &mut ir,
                0,
                vec![
                    SsaOp::Sub {
                        dest: difference,
                        left: x,
                        right: y,
                        flags: Some(flags),
                    },
                    SsaOp::InsertFlag {
                        dest: inserted,
                        base: flags,
                        bit: carry,
                        mask: FlagsMask::CARRY,
                    },
                    SsaOp::BranchFlags {
                        flags: inserted,
                        condition,
                        true_target: 1,
                        false_target: 2,
                    },
                ],
            );
            add_block(&mut ir, 1, vec![SsaOp::returns(None)]);
            add_block(&mut ir, 2, vec![SsaOp::returns(None)]);
            ir.recompute_uses();

            assert!(matches!(
                fold_result_flag_branches(
                    &mut ir,
                    FlagConventions::ARM,
                    &Allowance::new(WorkBudget::DEFAULT)
                ),
                Ok(true)
            ));
            assert!(
                matches!(
                    ir.block(0).and_then(SsaBlock::control_terminator),
                    Some(SsaOp::Branch { condition: bit, true_target, false_target })
                        if *bit == carry && *true_target == holds && *false_target == fails
                ),
                "{condition:?}: {:?}",
                ir.block(0).and_then(SsaBlock::control_terminator)
            );
        }
    }

    /// **A branch on a flag an operation states from its result branches on
    /// the result.** x86 `test eax, eax; jne` is a branch on the zero flag of
    /// `and eax, eax`, clear: it branches on `eax & eax == 0` with its targets
    /// exchanged, and nothing reads the `and`'s flags any more. A branch on the
    /// carry of a multiplication, which no result states, stays, and so does
    /// one on the sign of an untyped difference (x86 `cmp dword [ebp+8], 0;
    /// jns`), which no comparison with zero can state.
    #[test]
    fn a_branch_on_a_result_flag_branches_on_the_result() {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let x = live_in(&mut ir);
        let masked = defined_at(&mut ir, 0, 0);
        let flags = defined_at(&mut ir, 0, 0);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::And {
                    dest: masked,
                    left: x,
                    right: x,
                    flags: Some(flags),
                },
                SsaOp::BranchFlags {
                    flags,
                    condition: FlagCondition::NotZero,
                    true_target: 1,
                    false_target: 2,
                },
            ],
        );
        add_block(&mut ir, 1, vec![SsaOp::returns(None)]);
        add_block(&mut ir, 2, vec![SsaOp::returns(None)]);
        ir.recompute_uses();

        assert!(matches!(
            fold_result_flag_branches(
                &mut ir,
                FlagConventions::X86,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(true)
        ));
        let ops: Vec<&SsaOp<MockTarget>> = ir
            .block(0)
            .unwrap()
            .instructions()
            .iter()
            .map(SsaInstruction::op)
            .collect();
        let zero = ops.iter().find_map(|op| match op {
            SsaOp::Ceq { dest, left, .. } if *left == masked => Some(*dest),
            _ => None,
        });
        assert!(
            ops.iter().any(|op| matches!(
                op,
                SsaOp::Branch { condition, true_target: 2, false_target: 1 } if Some(*condition) == zero
            )),
            "{ops:?}"
        );
        assert!(
            !ops.iter()
                .any(|op| matches!(op, SsaOp::ReadFlags { .. } | SsaOp::BranchFlags { .. })),
            "{ops:?}"
        );

        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let x = live_in(&mut ir);
        let product = defined_at(&mut ir, 0, 0);
        let flags = defined_at(&mut ir, 0, 0);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::Mul {
                    dest: product,
                    left: x,
                    right: x,
                    flags: Some(flags),
                },
                SsaOp::BranchFlags {
                    flags,
                    condition: FlagCondition::Carry,
                    true_target: 1,
                    false_target: 2,
                },
            ],
        );
        add_block(&mut ir, 1, vec![SsaOp::returns(None)]);
        add_block(&mut ir, 2, vec![SsaOp::returns(None)]);
        ir.recompute_uses();
        assert!(matches!(
            fold_result_flag_branches(
                &mut ir,
                FlagConventions::X86,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(false)
        ));

        // Nor does a branch on the sign of a result of no integer width,
        // which no comparison with zero can state: it is left as it was.
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let x = live_in(&mut ir);
        let zero = defined_at(&mut ir, 0, 0);
        let difference = ir.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 1),
            MockType::Unknown,
        );
        let flags = defined_at(&mut ir, 0, 1);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::Const {
                    dest: zero,
                    value: ConstValue::I32(0),
                },
                SsaOp::Sub {
                    dest: difference,
                    left: x,
                    right: zero,
                    flags: Some(flags),
                },
                SsaOp::BranchFlags {
                    flags,
                    condition: FlagCondition::Positive,
                    true_target: 1,
                    false_target: 2,
                },
            ],
        );
        add_block(&mut ir, 1, vec![SsaOp::returns(None)]);
        add_block(&mut ir, 2, vec![SsaOp::returns(None)]);
        ir.recompute_uses();
        assert!(matches!(
            fold_result_flag_branches(
                &mut ir,
                FlagConventions::X86,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(false)
        ));
        assert!(
            matches!(
                ir.block(0).and_then(|block| block.control_terminator()),
                Some(SsaOp::BranchFlags { .. })
            ),
            "{ir:?}"
        );
    }

    /// **Every branch a fold plans is stated over the values its plan names.**
    /// Two blocks branch on the zero flag of an `and`, and the block both
    /// reach opens with a phi nothing reads, which an edit session's repair
    /// removes, renumbering every value after it. Folded one session per branch,
    /// the second branch was stated over the ids the first session's repair
    /// had moved: gcc 8's `-O3` `x86_64` `grep` branched on the overflow of a
    /// value no block defined.
    #[test]
    fn every_planned_branch_fold_names_the_values_it_planned() {
        let mut ir = SsaFunction::<MockTarget>::new(0, 0);
        let unread = ir.create_variable(VariableOrigin::Phi, 0, DefSite::phi(2), MockType::I32);
        let x = live_in(&mut ir);
        let first = defined_at(&mut ir, 0, 0);
        let first_flags = defined_at(&mut ir, 0, 0);
        let second = defined_at(&mut ir, 1, 0);
        let second_flags = defined_at(&mut ir, 1, 0);
        add_block(
            &mut ir,
            0,
            vec![
                SsaOp::And {
                    dest: first,
                    left: x,
                    right: x,
                    flags: Some(first_flags),
                },
                SsaOp::BranchFlags {
                    flags: first_flags,
                    condition: FlagCondition::NotZero,
                    true_target: 1,
                    false_target: 2,
                },
            ],
        );
        add_block(
            &mut ir,
            1,
            vec![
                SsaOp::And {
                    dest: second,
                    left: first,
                    right: x,
                    flags: Some(second_flags),
                },
                SsaOp::BranchFlags {
                    flags: second_flags,
                    condition: FlagCondition::Zero,
                    true_target: 2,
                    false_target: 3,
                },
            ],
        );
        add_block(&mut ir, 2, vec![SsaOp::returns(None)]);
        add_block(&mut ir, 3, vec![SsaOp::returns(None)]);
        let mut phi = PhiNode::new(unread, VariableOrigin::Phi);
        phi.add_operand(PhiOperand::new(first, 0));
        phi.add_operand(PhiOperand::new(second, 1));
        ir.block_mut(2).expect("the join").add_phi(phi);
        ir.recompute_uses();

        assert!(matches!(
            fold_result_flag_branches(
                &mut ir,
                FlagConventions::X86,
                &Allowance::new(WorkBudget::DEFAULT)
            ),
            Ok(true)
        ));
        assert_eq!(ir.validate(), Ok(()));
        for block_idx in [0, 1] {
            let block = ir.block(block_idx).expect("the block");
            let anded =
                block
                    .instructions()
                    .iter()
                    .find_map(|instruction| match instruction.op() {
                        SsaOp::And { dest, .. } => Some(*dest),
                        _ => None,
                    });
            let zero = block
                .instructions()
                .iter()
                .find_map(|instruction| match instruction.op() {
                    SsaOp::Ceq { dest, left, .. } if Some(*left) == anded => Some(*dest),
                    _ => None,
                });
            assert!(
                matches!(
                    block.control_terminator(),
                    Some(SsaOp::Branch { condition, .. }) if Some(*condition) == zero
                ),
                "block {block_idx}: {:?}",
                block.instructions()
            );
        }
    }

    /// **An operation's flags word holds each flag it states, as its known
    /// operands and result settle it, under the architecture's conventions.**
    /// `0x8000_0000 + 0x8000_0000` wraps to zero: carry, zero, overflow and,
    /// on x86, an even parity are set, sign and adjust clear. `1 - 2` borrows:
    /// x86 sets the carry, ARM clears it, and a machine stating no convention
    /// leaves it unknown beside the zero and sign it does state. A logical
    /// operation clears carry and overflow on x86 only, and a sum known in no
    /// bit states nothing.
    #[test]
    fn a_flags_word_holds_each_flag_its_operation_states() {
        let bit = |mask: FlagsMask| u128::from(mask.bits());
        let constant = |value: u128| IntegerBits::constant(32, value);
        let word = |conventions: FlagConventions,
                    op: &SsaOp<MockTarget>,
                    values: [Option<IntegerBits>; 3]| {
            conventions.stated_word(op, v(3), 32, |var| {
                values.get(var.index()).copied().flatten()
            })
        };
        let add = SsaOp::Add {
            dest: v(2),
            left: v(0),
            right: v(1),
            flags: Some(v(3)),
        };
        let sum = word(
            FlagConventions::X86,
            &add,
            [constant(0x8000_0000), constant(0x8000_0000), constant(0)],
        )
        .expect("the sum states its flags");
        let set = [
            FlagsMask::CARRY,
            FlagsMask::ZERO,
            FlagsMask::OVERFLOW,
            FlagsMask::PARITY,
        ];
        let clear = [FlagsMask::SIGN, FlagsMask::ADJUST];
        for mask in set {
            assert_ne!(sum.ones() & bit(mask), 0, "{mask} set: {sum:?}");
        }
        for mask in clear {
            assert_ne!(sum.zeros() & bit(mask), 0, "{mask} clear: {sum:?}");
        }
        let sub = SsaOp::Sub {
            dest: v(2),
            left: v(0),
            right: v(1),
            flags: Some(v(3)),
        };
        let borrowing = [constant(1), constant(2), constant(0xffff_ffff)];
        let carry = |conventions| {
            word(conventions, &sub, borrowing).map(|word| {
                (
                    word.ones() & bit(FlagsMask::CARRY) != 0,
                    word.zeros() & bit(FlagsMask::CARRY) != 0,
                )
            })
        };
        assert_eq!(
            carry(FlagConventions::X86),
            Some((true, false)),
            "x86 sets the borrow"
        );
        assert_eq!(
            carry(FlagConventions::ARM),
            Some((false, true)),
            "ARM clears it"
        );
        assert_eq!(
            carry(FlagConventions::UNSTATED),
            Some((false, false)),
            "unstated"
        );
        let unstated = word(FlagConventions::UNSTATED, &sub, borrowing).expect("zero and sign");
        assert_ne!(
            unstated.ones() & bit(FlagsMask::SIGN),
            0,
            "the sign it states"
        );
        let and = SsaOp::And {
            dest: v(2),
            left: v(0),
            right: v(1),
            flags: Some(v(3)),
        };
        let logic = |conventions| {
            word(conventions, &and, [constant(6), constant(3), constant(2)])
                .map(|word| word.zeros() & (bit(FlagsMask::CARRY) | bit(FlagsMask::OVERFLOW)))
        };
        assert_eq!(
            logic(FlagConventions::X86),
            Some(bit(FlagsMask::CARRY) | bit(FlagsMask::OVERFLOW))
        );
        assert_eq!(logic(FlagConventions::ARM), Some(0));
        let nothing = IntegerBits::unknown(32);
        assert_eq!(
            word(FlagConventions::X86, &add, [nothing, nothing, nothing]),
            None
        );
    }
}

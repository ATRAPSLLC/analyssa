//! Value Range Propagation pass - simplifies branches, comparisons, traps, and
//! redundant masks using [`crate::analysis::ranges`].

pub use crate::analysis::ranges::{
    GuardedRanges, RangeFacts, ValueRanges, analyze, try_simplify_comparison,
};
use crate::{
    Result,
    analysis::{
        cfg::SsaCfg,
        decide::{decide_operands, flag_holds},
    },
    events::EventKind,
    ir::{
        function::{SsaEditOptions, SsaFunction},
        ops::{SsaOp, SystemOpKind},
        value::ConstValue,
        variable::SsaVarId,
    },
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::Target,
};

/// Pass that propagates value-range information across the SSA graph.
///
/// Uses sparse conditional
/// range propagation to simplify branches and replace comparisons whose
/// result is provable from operand ranges. The ranges are the environment's
/// ([`PassEnv::ranges`]), computed within the host's
/// [`Budget::RangeRounds`](crate::budget::Budget::RangeRounds) and
/// shared with every other pass that reads them.
///
/// # Modification scope
///
/// [`ModificationScope::CfgModifying`] - can replace conditional branches
/// with unconditional jumps, changing CFG edges.
#[derive(Debug, Default, Clone, Copy)]
pub struct ValueRangePropagationPass;

impl ValueRangePropagationPass {
    /// Creates a new value-range propagation pass.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl<T> FunctionPass<T> for ValueRangePropagationPass
where
    T: Target,
    T::MethodRef: Send + Sync,
{
    /// Returns this pass's unique short name for logging.
    fn name(&self) -> &'static str {
        "value-range-propagation"
    }

    /// Returns this pass's human-readable description.
    fn description(&self) -> &'static str {
        "Propagate value-range information across the SSA graph"
    }

    /// Returns the IR scope this pass may modify.
    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::CfgModifying
    }

    /// Reports whether this pass leaves the SSA form intact for the next pass.
    fn repairs_ssa(&self) -> bool {
        true
    }

    /// Run value-range propagation on `ssa`.
    ///
    /// Reads the function's ranges from `facts`, then simplifies branches and
    /// comparisons based on them. A fixpoint that did not converge proves nothing:
    /// its exhaustion is reported as [`EventKind::BudgetExhausted`] and nothing is
    /// rewritten.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function to rewrite in place.
    /// * `env` - The pass environment: where events are recorded, naming the
    ///   method, and the context, budget and range facts the pass reads.
    ///
    /// # Returns
    ///
    /// `true` if any branch or comparison was simplified.
    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let facts = env.ranges();
        let result = match facts.get(ssa) {
            Ok(result) => result,
            Err(unfinished) => {
                if let Some(exhaustion) = unfinished.exhaustion() {
                    env.exhausted(exhaustion);
                }
                return Ok(false);
            }
        };

        let mut branch_simplifications: Vec<(usize, usize, bool)> = Vec::new();
        let mut comparison_replacements: Vec<(usize, usize, SsaVarId, bool)> = Vec::new();
        let mut traps_never_taken: Vec<(usize, usize)> = Vec::new();
        // Each `and` of a value with a low-bit mask, `x & (2^k - 1)`: where
        // the guards dominating it keep `x` within the mask, it is `x`
        // ([`kept_masks`]).
        let mut masks: Vec<KeptMask> = Vec::new();

        for (block_idx, block) in ssa.iter_blocks() {
            // **Rewrite only what the analysis reached.**
            //
            // Every decision below reads ranges, and a range is only a fact about a
            // block the fixpoint proved executable. In a block it never reached,
            // `get_range` answers with whatever a dominating block last wrote -
            // often an entry constant, because the definitions that would have
            // overwritten it were never evaluated. Folding on that turns "the
            // analysis did not get here" into "the analysis proved this branch",
            // and the two have nothing to do with each other: it is how a stalled
            // propagation became a deleted loop body rather than a missed
            // optimisation.
            //
            // Unreachable blocks are left exactly as they are. Deleting them is
            // real, but it belongs to whichever pass owns reachability, not to a
            // range analysis that happens to have noticed.
            if !result.is_executable(block_idx) {
                continue;
            }

            // A `BranchCmp` states its comparison inline and names no condition
            // variable, so the `Branch` arm below cannot see it - which left every
            // compare-and-branch terminator unexamined however precisely its
            // operands were bounded. A zero-trip loop latch is exactly that shape.
            if let Some(SsaOp::BranchCmp {
                left,
                right,
                cmp,
                unsigned,
                true_target,
                false_target,
            }) = block.control_terminator()
                && let (Some(left_known), Some(right_known)) =
                    (result.known(*left), result.known(*right))
                && let Some(taken) = decide_operands(
                    ssa,
                    *cmp,
                    *unsigned,
                    (*left, left_known),
                    (*right, right_known),
                )
            {
                let target = if taken { *true_target } else { *false_target };
                branch_simplifications.push((block_idx, target, taken));
            }

            // The same question the fixpoint's own `BranchFlags` arm asks, asked
            // again against the settled ranges - the pairing `BranchCmp` above
            // already has, so pruning during the fixpoint and folding after it
            // cannot disagree.
            if let Some(SsaOp::BranchFlags {
                flags,
                condition,
                true_target,
                false_target,
            }) = block.control_terminator()
                && let Some(source) = ssa.flag_source(*flags)
                && let Some(range) = result.get(source)
                && let Some(taken) = flag_holds(ssa, source, range, *condition)
            {
                let target = if taken { *true_target } else { *false_target };
                branch_simplifications.push((block_idx, target, taken));
            }

            if let Some(SsaOp::Branch {
                condition,
                true_target,
                false_target,
            }) = block.control_terminator()
                && let Some(range) = result.get(*condition)
            {
                if let Some(is_true) = range.always_equal_to(0)
                    && is_true
                {
                    branch_simplifications.push((block_idx, *false_target, false));
                }
                if let Some(val) = range.as_constant()
                    && val != 0
                {
                    branch_simplifications.push((block_idx, *true_target, true));
                }
            }

            for (instr_idx, instr) in block.instructions().iter().enumerate() {
                if let Some((dest, value)) = try_simplify_comparison(instr.op(), &result, ssa) {
                    comparison_replacements.push((block_idx, instr_idx, dest, value));
                }
                if let Some(mask) = KeptMask::of(ssa, instr.op(), block_idx, instr_idx) {
                    masks.push(mask);
                }
                // A conditional trap fires where its two inputs compare as it
                // states (`teq`, `fwait`'s pending exceptions against zero); one
                // whose operands decide the comparison false never fires.
                if let SsaOp::SystemOp(data) = instr.op()
                    && let SystemOpKind::Trap { op, .. } = data.kind
                    && let Some((cmp, unsigned)) = op.condition()
                    && let [left, right] = data.inputs.as_slice()
                    && let (Some(left_known), Some(right_known)) =
                        (result.known(*left), result.known(*right))
                    && decide_operands(
                        ssa,
                        cmp,
                        unsigned,
                        (*left, left_known),
                        (*right, right_known),
                    ) == Some(false)
                {
                    traps_never_taken.push((block_idx, instr_idx));
                }
            }
        }

        let kept = kept_masks(ssa, &result, masks);
        let mut changed = false;

        let result = env.edit(ssa, SsaEditOptions::new(), |editor| {
            for mask in kept {
                if editor
                    .function()
                    .block(mask.block)
                    .and_then(|block| block.instruction(mask.instr))
                    .is_none()
                {
                    continue;
                }
                editor.replace_instruction_op(
                    mask.block,
                    mask.instr,
                    SsaOp::Copy {
                        dest: mask.dest,
                        src: mask.operand,
                    },
                )?;
                env.record(EventKind::ConstantFolded)
                    .location(mask.instr)
                    .message("range analysis: mask keeps every bit the guards admit".to_string());
                changed = true;
            }

            for (block_idx, target, is_true) in branch_simplifications {
                let Some(_) = editor.function().block(block_idx) else {
                    continue;
                };

                // Folding a branch removes an edge, which can only *increase*
                // dominance - no new phi can be required, so this needs a phi-operand
                // prune plus `repair_ssa`, and no value reconstruction.
                editor.fold_terminator_pruning_phis(block_idx, SsaOp::Jump { target })?;
                env.record(EventKind::OpaquePredicateRemoved)
                    .location(block_idx)
                    .message(format!(
                        "range analysis: condition always {}",
                        if is_true { "true" } else { "false" }
                    ));
                env.record(EventKind::BranchSimplified)
                    .location(block_idx)
                    .message(format!("simplified to unconditional jump to {target}"));
                changed = true;
            }

            for (block_idx, instr_idx) in traps_never_taken {
                if editor
                    .function()
                    .block(block_idx)
                    .and_then(|block| block.instruction(instr_idx))
                    .is_none()
                {
                    continue;
                }
                editor.nop_instruction(block_idx, instr_idx)?;
                env.record(EventKind::OpaquePredicateRemoved)
                    .location(instr_idx)
                    .message("range analysis: trap condition always false".to_string());
                changed = true;
            }

            for (block_idx, instr_idx, dest, value) in comparison_replacements {
                if editor
                    .function()
                    .block(block_idx)
                    .and_then(|block| block.instruction(instr_idx))
                    .is_none()
                {
                    continue;
                }

                let const_value = ConstValue::from_bool(value);
                editor.replace_instruction_op(
                    block_idx,
                    instr_idx,
                    SsaOp::Const {
                        dest,
                        value: const_value,
                    },
                )?;
                env.record(EventKind::ConstantFolded)
                    .location(instr_idx)
                    .message(format!("range analysis: comparison → {value}"));
                changed = true;
            }
            Ok(())
        });

        if let Err(error) = result {
            env.declined("range-proven rewrites", &error);
            return Ok(false);
        }
        Ok(changed)
    }
}

/// An `and` of a value with a low-bit mask, `x & (2^k - 1)`, at its place in
/// the function: what [`kept_masks`] asks whether the guards dominating it
/// keep `x` within the mask.
#[derive(Debug, Clone, Copy)]
struct KeptMask {
    /// The block holding the `and`.
    block: usize,
    /// Its position in the block.
    instr: usize,
    /// What it defines.
    dest: SsaVarId,
    /// The value masked.
    operand: SsaVarId,
    /// The mask, `2^k - 1`.
    mask: i64,
}

impl KeptMask {
    /// The mask `op`, at `instr` of `block`, applies, where it is an `and`
    /// with a constant `2^k - 1` that states no flags.
    fn of<T: Target>(
        ssa: &SsaFunction<T>,
        op: &SsaOp<T>,
        block: usize,
        instr: usize,
    ) -> Option<Self> {
        let SsaOp::And {
            dest,
            left,
            right,
            flags: None,
        } = op
        else {
            return None;
        };
        let constant = |value: SsaVarId| ssa.get_var_constant(value).and_then(ConstValue::as_i64);
        let (operand, mask) = match (constant(*left), constant(*right)) {
            (None, Some(mask)) => (*left, mask),
            (Some(mask), None) => (*right, mask),
            _ => return None,
        };
        let low = mask > 0
            && mask
                .checked_add(1)
                .is_some_and(|bound| bound.count_ones() == 1);
        low.then_some(Self {
            block,
            instr,
            dest: *dest,
            operand,
            mask,
        })
    }
}

/// The masks of `masks` that keep every bit their operand can have where they
/// stand: the operand's range there, refined by the guards dominating the
/// `and` ([`GuardedRanges::range_at`]), lies within `[0, mask]`. Such an `and`
/// is its operand. A jump table's index the guard bounded below 11, shifted
/// left by 2 and back, is the index masked to 30 bits: the mask keeps it.
/// The dominator tree is built only when some mask is asked.
fn kept_masks<T: Target>(
    ssa: &SsaFunction<T>,
    ranges: &ValueRanges,
    masks: Vec<KeptMask>,
) -> Vec<KeptMask> {
    if masks.is_empty() {
        return masks;
    }
    let cfg = SsaCfg::from_ssa(ssa);
    let dominators = cfg.dominators();
    masks
        .into_iter()
        .filter(|mask| {
            let range = ranges.range_at(ssa, &dominators, mask.operand, mask.block);
            range.min().is_some_and(|low| low >= 0)
                && range.max().is_some_and(|high| high <= mask.mask)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use rustc_hash::FxHashMap;

    use super::*;
    use crate::{
        analysis::{
            AnalysisContext, Congruence,
            decide::{IntShape, decide_comparison, ranges_overlap, taken_target_known},
            guarded::convert,
            range::{IntervalRange, ValueRange},
        },
        budget::{Budget, Exhaustion, Unfinished, WorkBudget},
        events::EventLog,
        ir::{
            CmpKind, SwitchCases,
            block::SsaBlock,
            exception::{BlockRange, SsaExceptionHandler},
            instruction::SsaInstruction,
            ops::{NativeKindedData, TrapOp, native::FlagCondition},
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::{DefSite, SsaVarId, VariableOrigin},
        },
        testing::{
            MACHINE, MockTarget, MockType, TripsAt, mock_terminator_at,
            run_mock_malformed_boundary, run_mock_pass_boundary,
        },
    };

    /// `B0: jump B1` / `B1 (try): leave B3` / `B2 (finally): endfinally` /
    /// `B3: y = 5; ret y`: `endfinally` resumes at the leave's target, so the
    /// range pass reaches B3 and knows `y`.
    #[test]
    fn code_after_a_finally_is_reached() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let y = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(3, 0),
            MockType::I32,
        );
        for (index, op) in [
            SsaOp::Jump { target: 1 },
            SsaOp::Leave { target: 3 },
            SsaOp::EndFinally,
        ]
        .into_iter()
        .enumerate()
        {
            let mut block = SsaBlock::new(index);
            block.add_instruction(SsaInstruction::synthetic(op));
            ssa.add_block(block);
        }
        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: y,
            value: ConstValue::I32(5),
        }));
        b3.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(y))));
        ssa.add_block(b3);
        ssa.set_exception_handlers(vec![SsaExceptionHandler {
            flags: 2,
            try_offset: 0,
            try_length: 0,
            handler_offset: 0,
            handler_length: 0,
            class_token_or_filter: 0,
            protected_range: BlockRange::new(1, 2),
            handler_range: BlockRange::new(2, 3),
            filter_range: None,
            selector: None,
            guards_itself: false,
        }]);
        ssa.recompute_uses();

        let ranges = analyze(
            &ssa,
            &AnalysisContext::new(MACHINE)
                .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 10)),
            &BTreeMap::new(),
        )
        .expect("the analysis converges");
        assert_eq!(ranges.get(y).and_then(ValueRange::as_constant), Some(5));
    }

    /// Overlap detection across disjoint, overlapping, identical, `top`, and
    /// `bottom` range pairs.
    #[test]
    fn ranges_overlap_basics() {
        // Non-overlapping ranges
        let a = ValueRange::bounded(0, 5);
        let b = ValueRange::bounded(10, 15);
        assert!(!ranges_overlap(&a, &b));

        // Overlapping ranges
        let c = ValueRange::bounded(0, 10);
        let d = ValueRange::bounded(5, 15);
        assert!(ranges_overlap(&c, &d));

        // Same range
        let e = ValueRange::bounded(5, 10);
        assert!(ranges_overlap(&e, &e));

        // Top overlaps with everything
        let top = ValueRange::top();
        assert!(ranges_overlap(&top, &a));

        // Bottom doesn't overlap
        let bottom = ValueRange::bottom();
        assert!(!ranges_overlap(&bottom, &a));
    }

    /// The shape of a signed and an unsigned 8-, 32- and 64-bit value.
    fn shape(width: u32, signed: bool) -> Option<IntShape> {
        Some(IntShape { width, signed })
    }

    /// A result that escapes its width is reduced to the width, not erased to
    /// `Top`.
    ///
    /// The destination is a 32-bit machine value, which is never outside the
    /// 32-bit window, and a bound that escaped to infinity says nothing more
    /// precise than that. Erasing it instead is what lets one wrapped increment
    /// poison an induction variable through its phi.
    #[test]
    fn a_result_escaping_its_width_is_held_in_the_window() {
        let unbounded_above = ValueRange::Interval(IntervalRange::new(Some(1), None));
        let held = IntShape {
            width: 32,
            signed: true,
        }
        .hold(&unbounded_above);
        assert_eq!(held.min(), Some(-(1i64 << 31)));
        assert_eq!(held.max(), Some((1i64 << 31) - 1));
        assert!(!held.is_top(), "a held range still carries both bounds");
    }

    /// A result that wraps by a known amount lands where the machine puts it.
    ///
    /// `i32::MAX + 1` is `i32::MIN`, not "somewhere in the window", and the
    /// same byte reads `200` unsigned and `-56` signed.
    #[test]
    fn a_wrapped_result_lands_where_the_machine_puts_it() {
        let signed = IntShape {
            width: 32,
            signed: true,
        };
        assert_eq!(
            signed.hold(&ValueRange::constant(1i64 << 31)),
            ValueRange::constant(-(1i64 << 31))
        );
        let byte = ValueRange::constant(200);
        assert_eq!(
            IntShape {
                width: 8,
                signed: true
            }
            .hold(&byte),
            ValueRange::constant(-56)
        );
        assert_eq!(
            IntShape {
                width: 8,
                signed: false
            }
            .hold(&ValueRange::constant(-56)),
            byte
        );
        // Crossing one window boundary splits into the two pieces either side.
        let crossing = IntShape {
            width: 8,
            signed: true,
        }
        .hold(&ValueRange::bounded(120, 130));
        assert!(crossing.may_contain(127) && crossing.may_contain(-128));
        assert!(!crossing.may_contain(0), "{crossing:?}");
    }

    /// A result that fits its window is returned unchanged, so holding it costs
    /// no precision where nothing wrapped.
    #[test]
    fn a_result_inside_its_width_is_kept() {
        let inside = ValueRange::bounded(0, 10);
        let kept = IntShape {
            width: 32,
            signed: true,
        }
        .hold(&inside);
        assert_eq!(kept, inside);
    }

    /// A 64-bit value keeps finite bounds, and one whose bound escaped `i64` is
    /// unknown.
    ///
    /// Every finite `i64` bound already is a 64-bit machine value, so there is
    /// nothing to reduce - a value known to be `0` stays `0` across every
    /// widening to 64 bits. An infinite bound is different: the interval
    /// arithmetic produces one when a bound overflowed, and the machine value
    /// then wrapped. `[0, i64::MAX] + 1` is `[1, +inf)` as integers, but at
    /// `i64::MAX` the machine sum is `i64::MIN`, so the only sound reading is
    /// the whole window - which at 64 bits is `Top`.
    #[test]
    fn a_full_width_keeps_finite_bounds_and_forgets_escaped_ones() {
        let full = IntShape {
            width: 64,
            signed: true,
        };
        let escaping = ValueRange::Interval(IntervalRange::new(Some(1), None));
        assert!(
            full.hold(&escaping).is_top(),
            "an overflowed bound wrapped, so the sign is unknown"
        );
        let zero = ValueRange::constant(0);
        assert_eq!(full.hold(&zero), zero);
        let bounded = ValueRange::bounded(i64::MIN, 5);
        assert_eq!(full.hold(&bounded), bounded);
    }

    /// Widening with sign extension reads the source signed.
    #[test]
    fn a_sign_extending_widening_preserves_a_signed_range() {
        let value = ValueRange::bounded(-5, 5);
        let widened = convert(&value, shape(32, true), shape(64, true), false);
        assert_eq!(widened, value);
    }

    /// Sign-extending a value whose top bit is set makes it negative, whatever
    /// window the source was held in.
    #[test]
    fn a_sign_extending_widening_of_a_high_bit_is_negative() {
        let high = ValueRange::bounded(0, 1i64 << 31);
        let widened = convert(&high, shape(32, false), shape(64, true), false);
        assert!(widened.may_contain(-(1i64 << 31)), "{widened:?}");
        assert!(!widened.is_always_non_negative());
    }

    /// Widening with zero extension turns a negative source into a large
    /// positive number, so the source interval must **not** be carried over.
    ///
    /// `[-1, -1]` fits in 64 bits, so a width check alone would keep it, but
    /// the zero-extended value is `4294967295`.
    #[test]
    fn a_zero_extending_widening_of_a_negative_source_is_not_the_source_range() {
        let negative = ValueRange::bounded(-1, -1);
        let widened = convert(&negative, shape(32, true), shape(64, true), true);
        assert_eq!(widened, ValueRange::constant((1i64 << 32) - 1));
        let unknown = convert(&ValueRange::top(), shape(32, true), shape(64, true), true);
        assert_eq!(unknown, ValueRange::bounded(0, (1i64 << 32) - 1));
    }

    /// A non-negative source is unchanged by zero extension, so precision is
    /// kept where the two interpretations agree.
    #[test]
    fn a_zero_extending_widening_of_a_non_negative_source_preserves_it() {
        let value = ValueRange::bounded(0, 10);
        let widened = convert(&value, shape(32, true), shape(64, true), true);
        assert_eq!(widened, value);
    }

    /// Narrowing keeps a value that still fits and reduces one that does not
    /// to the target's window - signed or unsigned, as the target is.
    #[test]
    fn a_narrowing_conversion_reads_the_low_bits_in_the_targets_window() {
        let fits = ValueRange::bounded(0, 100);
        assert_eq!(
            convert(&fits, shape(32, true), shape(16, true), false),
            fits
        );
        let escapes = ValueRange::bounded(0, 1 << 20);
        let narrowed = convert(&escapes, shape(32, true), shape(16, true), false);
        assert_eq!(narrowed.min(), Some(-(1i64 << 15)));
        assert_eq!(narrowed.max(), Some((1i64 << 15) - 1));
        // An unsigned byte target reads the low bits unsigned.
        let byte = convert(&ValueRange::top(), shape(32, true), shape(8, false), true);
        assert_eq!(byte, ValueRange::bounded(0, 255));
        assert_eq!(
            convert(
                &ValueRange::constant(200),
                shape(32, true),
                shape(8, true),
                false
            ),
            ValueRange::constant(-56)
        );
    }

    /// **An unknown *destination* width proves nothing; an unknown source one
    /// leaves little.**
    ///
    /// What the source width is needed for is the extension: a sign-extension
    /// depends on where the source's sign bit sits, so it proves nothing
    /// without one (zero excepted, which every extension keeps). A
    /// zero-extension or truncation of a non-negative value is that value
    /// whichever it is, so the destination alone settles it.
    #[test]
    fn a_conversion_keeps_what_it_can_without_a_source_width() {
        let value = ValueRange::bounded(0, 10);
        assert!(convert(&value, shape(32, true), None, false).is_top());
        assert_eq!(convert(&value, None, shape(32, true), true), value);
        assert!(
            convert(&value, None, shape(32, true), false).is_top(),
            "a byte holding 200 sign-extends negative, and nothing here says it is not a byte"
        );
        assert_eq!(
            convert(&ValueRange::constant(0), None, shape(64, true), false),
            ValueRange::constant(0)
        );
        let signed = ValueRange::bounded(-1, 10);
        assert!(convert(&signed, None, shape(32, true), true).is_top());
    }

    /// Builds converged [`ValueRanges`] directly from range entries.
    ///
    /// Every block is executable: these tests exercise the deciding helpers,
    /// not the reachability guard [`ValueRanges::is_executable`] applies in
    /// [`ValueRangePropagationPass`].
    fn make_result(entries: Vec<(SsaVarId, ValueRange)>) -> ValueRanges {
        ValueRanges::from_test_entries(entries, BLOCKS_IN_TEST_RESULT)
    }

    /// An empty store whose fixpoint is given `limit` rounds.
    fn rounds(limit: usize) -> RangeFacts<'static> {
        RangeFacts::new(
            AnalysisContext::new(MACHINE)
                .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, limit)),
        )
    }

    /// A function declaring no variables, so every operand's width is unknown
    /// and a comparison reads the ranges exactly as recorded.
    fn no_variables() -> SsaFunction<MockTarget> {
        SsaFunction::new(0, 0)
    }

    /// How many blocks [`make_result`] marks executable.
    const BLOCKS_IN_TEST_RESULT: usize = 64;

    /// A function of `blocks` blocks, each jumping to the next and the last
    /// returning: a fixpoint of a step per edge, over as many edges as asked.
    fn jumps(blocks: usize) -> SsaFunction<MockTarget> {
        let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
        for index in 0..blocks {
            let mut block = SsaBlock::new(index);
            let next = index.saturating_add(1);
            block.add_instruction(instr(if next < blocks {
                SsaOp::Jump { target: next }
            } else {
                SsaOp::returns(None)
            }));
            ssa.add_block(block);
        }
        ssa.recompute_uses();
        ssa
    }

    /// **An interrupt stops the fixpoint at the step it is asked at, and the
    /// stop is neither an answer nor an exhaustion.** Over five thousand
    /// edges the probe is asked every [`Probe::STEPS`] steps: tripping on its
    /// third ask, the analysis stops there, asks no more, and says it was
    /// interrupted; a store keeps no answer of it, and the pass rewrites
    /// nothing and reports no exhaustion. Never tripping, the same probe is
    /// asked at least as often and the fixpoint converges.
    #[test]
    fn an_interrupted_fixpoint_is_no_answer() {
        let mut ssa = jumps(5000);
        let tripping = TripsAt::new(3);
        let context = AnalysisContext::new(MACHINE).with_interrupt(&tripping);
        assert_eq!(
            analyze(&ssa, &context, &BTreeMap::new()).err(),
            Some(Unfinished::Interrupted)
        );
        assert_eq!(tripping.asks(), 3, "asked no more once it tripped");

        let facts = RangeFacts::new(context);
        assert_eq!(facts.get(&ssa).err(), Some(Unfinished::Interrupted));
        let untripped = TripsAt::new(usize::MAX);
        assert!(
            RangeFacts::new(AnalysisContext::new(MACHINE).with_interrupt(&untripped))
                .get(&ssa)
                .is_ok(),
            "an interruption is not kept: the same key computes again"
        );

        let log: EventLog<MockTarget> = EventLog::new();
        let tripped = TripsAt::new(1);
        let env = PassEnv::new(&0u32, &log, AnalysisContext::new(MACHINE)).with_interrupt(&tripped);
        assert_eq!(ValueRangePropagationPass.run(&mut ssa, &env), Ok(false));
        assert_eq!(log.count_kind(EventKind::BudgetExhausted), 0);

        let never = TripsAt::new(usize::MAX);
        let context = AnalysisContext::new(MACHINE).with_interrupt(&never);
        assert!(analyze(&ssa, &context, &BTreeMap::new()).is_ok());
        assert!(never.asks() >= 3, "asked {} times", never.asks());
    }

    /// A fixpoint the budget stops short proves nothing: no ranges are
    /// returned, the exhaustion says which budget and by how much, a store
    /// keeps that answer, and the pass rewrites nothing and reports it.
    #[test]
    fn an_unconverged_fixpoint_is_an_exhaustion() {
        let (mut ssa, _) = increment_chain();
        let exhaustion = Exhaustion {
            budget: Budget::RangeRounds,
            limit: 0,
            demand: 1,
        };
        assert_eq!(
            analyze(
                &ssa,
                &AnalysisContext::new(MACHINE)
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 0)),
                &BTreeMap::new()
            )
            .err(),
            Some(Unfinished::Exhausted(exhaustion))
        );

        let facts = rounds(0);
        assert_eq!(
            facts.get(&ssa).err(),
            Some(Unfinished::Exhausted(exhaustion))
        );
        let tripping = TripsAt::new(1);
        let asked = RangeFacts::new(
            AnalysisContext::new(MACHINE)
                .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 0))
                .with_interrupt(&tripping),
        );
        assert_eq!(
            asked.get(&ssa).err(),
            Some(Unfinished::Exhausted(exhaustion)),
            "the exhaustion is the kept answer"
        );
        assert_eq!(tripping.asks(), 0, "answered without running again");

        let log: EventLog<MockTarget> = EventLog::new();
        let env = PassEnv::new(&0u32, &log, AnalysisContext::new(MACHINE))
            .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 0));
        assert_eq!(ValueRangePropagationPass.run(&mut ssa, &env), Ok(false));
        assert_eq!(log.count_kind(EventKind::BudgetExhausted), 1);
        assert!(
            analyze(
                &ssa,
                &AnalysisContext::new(MACHINE).with_budget(WorkBudget::DEFAULT),
                &BTreeMap::new()
            )
            .is_ok(),
            "the default budget converges on the same function"
        );
    }

    /// The ranges are computed once and answer every later reader from that
    /// computation, until the function changes.
    #[test]
    fn ranges_answer_from_one_computation_until_the_function_changes() {
        let (mut ssa, counter) = increment_chain();
        let facts = rounds(32);
        let first = facts.get(&ssa).expect("the chain converges");
        let second = facts.get(&ssa).expect("the chain converges");
        assert!(
            Arc::ptr_eq(&first, &second),
            "the second read is the first's"
        );
        assert!(first.get(counter).is_some());

        if let Some(block) = ssa.block_mut(0) {
            block
                .instructions_mut()
                .insert(0, SsaInstruction::synthetic(SsaOp::Nop));
        }
        let third = facts.get(&ssa).expect("the chain converges");
        assert!(
            !Arc::ptr_eq(&first, &third),
            "a changed function computes again"
        );
    }

    /// A `Clt` whose left range is entirely below its right folds to `true`.
    #[test]
    fn try_simplify_clt_always_true() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::bounded(0, 5)),
            (v1, ValueRange::bounded(10, 20)),
        ]);
        let op: SsaOp<MockTarget> = SsaOp::Clt {
            dest,
            left: v0,
            right: v1,
            unsigned: false,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&op, &result, &no_variables()),
            Some((dest, true))
        );
    }

    /// An unsigned ordering is refused where an operand may be negative.
    ///
    /// The regression this guards: `ValueRange` is a signed interval, so the
    /// constant `-1` is *below* `0` here - while the same bits read unsigned
    /// (`0xFFFF_FFFF`) are far above it. Deciding the unsigned comparison from
    /// the signed bound inverts the answer, and this predicate is what a
    /// terminator fold consults, so the wrong answer deletes a live edge.
    #[test]
    fn an_unsigned_ordering_over_a_possibly_negative_range_is_refused() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::constant(-1)),
            (v1, ValueRange::constant(0)),
        ]);
        let signed: SsaOp<MockTarget> = SsaOp::Clt {
            dest,
            left: v0,
            right: v1,
            unsigned: false,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&signed, &result, &no_variables()),
            Some((dest, true)),
            "signed, -1 is below 0"
        );
        let unsigned: SsaOp<MockTarget> = SsaOp::Clt {
            dest,
            left: v0,
            right: v1,
            unsigned: true,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&unsigned, &result, &no_variables()),
            None,
            "unsigned, the same bits are above 0 - the signed bound cannot say"
        );
    }

    /// An unsigned ordering *is* decided where both operands are non-negative,
    /// which is exactly where the signed and unsigned orders coincide.
    #[test]
    fn an_unsigned_ordering_over_non_negative_ranges_is_decided() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::bounded(0, 5)),
            (v1, ValueRange::bounded(10, 20)),
        ]);
        let op: SsaOp<MockTarget> = SsaOp::Clt {
            dest,
            left: v0,
            right: v1,
            unsigned: true,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&op, &result, &no_variables()),
            Some((dest, true))
        );
    }

    /// Equality carries no signedness guard: the two interpretations disagree
    /// about which value is larger, never about whether they are the same.
    #[test]
    fn equality_is_decided_under_either_interpretation() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::constant(-1)),
            (v1, ValueRange::constant(-1)),
        ]);
        assert_eq!(
            decide_comparison(
                CmpKind::Eq,
                true,
                result.known(v0).unwrap(),
                result.known(v1).unwrap()
            ),
            Some(true)
        );
        assert_eq!(
            decide_comparison(
                CmpKind::Ne,
                true,
                result.known(v0).unwrap(),
                result.known(v1).unwrap()
            ),
            Some(false)
        );
        let _ = dest;
    }

    /// A `Cgt` whose left range is entirely above its right folds to `true`.
    #[test]
    fn try_simplify_cgt_always_true() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::bounded(100, 200)),
            (v1, ValueRange::bounded(0, 50)),
        ]);
        let op: SsaOp<MockTarget> = SsaOp::Cgt {
            dest,
            left: v0,
            right: v1,
            unsigned: false,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&op, &result, &no_variables()),
            Some((dest, true))
        );
    }

    /// A `Ceq` on disjoint ranges folds to `false`.
    #[test]
    fn try_simplify_ceq_never() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::bounded(0, 5)),
            (v1, ValueRange::bounded(10, 20)),
        ]);
        let op: SsaOp<MockTarget> = SsaOp::Ceq {
            dest,
            left: v0,
            right: v1,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&op, &result, &no_variables()),
            Some((dest, false))
        );
    }

    /// A `Ceq` on two equal constant ranges folds to `true`.
    #[test]
    fn try_simplify_ceq_constants_equal() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::constant(42)),
            (v1, ValueRange::constant(42)),
        ]);
        let op: SsaOp<MockTarget> = SsaOp::Ceq {
            dest,
            left: v0,
            right: v1,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&op, &result, &no_variables()),
            Some((dest, true))
        );
    }

    fn instr(op: SsaOp<MockTarget>) -> SsaInstruction<MockTarget> {
        SsaInstruction::synthetic(op)
    }

    /// A single block counting from zero in steps of one, and the last count.
    ///
    /// Long enough that the fixpoint's fixed allowance of steps does not cover
    /// it: a budget of no rounds stops it short.
    fn increment_chain() -> (SsaFunction<MockTarget>, SsaVarId) {
        const STEPS: u16 = 100;
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, usize::from(STEPS) + 2);
        let one = local_at(&mut ssa, 0, 0, 0);
        let mut count = local_at(&mut ssa, 1, 0, 1);
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: count,
            value: ConstValue::I32(0),
        }));
        for step in 0..STEPS {
            let next = local_at(&mut ssa, step + 2, 0, usize::from(step) + 2);
            b0.add_instruction(instr(SsaOp::Add {
                dest: next,
                left: count,
                right: one,
                flags: None,
            }));
            count = next;
        }
        b0.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b0);
        ssa.recompute_uses();
        (ssa, count)
    }

    fn local_at(
        ssa: &mut SsaFunction<MockTarget>,
        idx: u16,
        block: usize,
        instr: usize,
    ) -> SsaVarId {
        ssa.create_variable(
            VariableOrigin::Local(idx),
            0,
            DefSite::instruction(block, instr),
            MockType::I32,
        )
    }

    /// A `Copy`-only function yields ranges but triggers no rewrite.
    #[test]
    fn range_propagation_through_copy() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let v0 = local_at(&mut ssa, 0, 0, 0);
        let v1 = local_at(&mut ssa, 1, 0, 1);
        let mut block = SsaBlock::new(0);
        block.add_instruction(instr(SsaOp::Const {
            dest: v0,
            value: ConstValue::I32(10),
        }));
        block.add_instruction(instr(SsaOp::Copy { dest: v1, src: v0 }));
        block.add_instruction(instr(SsaOp::returns(Some(v1))));
        ssa.add_block(block);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "copy range propagation", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(
            !changed,
            "copy-only range propagation should not rewrite SSA"
        );
    }

    /// Range propagation through `Add` produces no rewrite on its own.
    #[test]
    fn range_on_add_propagates() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 3);
        let v0 = local_at(&mut ssa, 0, 0, 0);
        let v1 = local_at(&mut ssa, 1, 0, 1);
        let v2 = local_at(&mut ssa, 2, 0, 2);
        let mut block = SsaBlock::new(0);
        block.add_instruction(instr(SsaOp::Const {
            dest: v0,
            value: ConstValue::I32(5),
        }));
        block.add_instruction(instr(SsaOp::Const {
            dest: v1,
            value: ConstValue::I32(3),
        }));
        block.add_instruction(instr(SsaOp::Add {
            dest: v2,
            left: v0,
            right: v1,
            flags: None,
        }));
        block.add_instruction(instr(SsaOp::returns(Some(v2))));
        ssa.add_block(block);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "add range propagation", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(
            !changed,
            "range propagation through add should not rewrite SSA"
        );
    }

    /// A branch on a constant condition is folded to an unconditional jump.
    #[test]
    fn range_simplifies_branch_with_constant_condition() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 2);
        let v0 = local_at(&mut ssa, 0, 0, 0);
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: v0,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(instr(SsaOp::Branch {
            condition: v0,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b2);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "constant branch range folding", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        // Branch on constant 1 should be simplified to Jump 1
        assert!(changed, "constant branch should be simplified");
        assert!(matches!(
            mock_terminator_at(&ssa, 0),
            SsaOp::Jump { target: 1 }
        ));
    }

    /// `x & -16` clears the low four bits and leaves everything else alone, so
    /// its value is unconstrained. Deriving `[0, 0]` from the mask - which
    /// `mask.max(0)` does for any negative mask - claims the result is the
    /// constant zero, and the pass then folds a live branch to its false arm and
    /// deletes the true arm.
    #[test]
    fn and_with_a_negative_mask_does_not_prove_a_constant() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let x = local_at(&mut ssa, 0, 0, 0);
        let mask = local_at(&mut ssa, 1, 0, 1);
        let masked = local_at(&mut ssa, 2, 0, 2);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::LoadArg {
            dest: x,
            arg_index: 0,
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: mask,
            value: ConstValue::I32(-16),
        }));
        b0.add_instruction(instr(SsaOp::And {
            dest: masked,
            left: x,
            right: mask,
            flags: None,
        }));
        b0.add_instruction(instr(SsaOp::Branch {
            condition: masked,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b2);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        assert!(
            ValueRangePropagationPass
                .run(
                    &mut ssa,
                    &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                        .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20))
                )
                .is_ok()
        );

        assert!(
            matches!(mock_terminator_at(&ssa, 0), SsaOp::Branch { .. }),
            "the branch on `x & -16` must survive; got {:?}",
            mock_terminator_at(&ssa, 0)
        );
    }

    /// The non-negative case must keep folding: `x & 15` really is in `[0, 15]`.
    #[test]
    fn and_with_a_non_negative_mask_still_bounds_the_result() {
        let range = ValueRange::top().and_constant(15);
        assert_eq!(range.min(), Some(0));
        assert_eq!(range.max(), Some(15));

        let unconstrained = ValueRange::top().and_constant(-16);
        assert!(
            unconstrained.as_constant().is_none(),
            "a negative mask must not yield a constant, got {unconstrained:?}"
        );
    }

    /// A straight-line block with no branch is left unchanged.
    #[test]
    fn single_block_no_branch_no_changes() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let v0 = SsaVarId::from_index(0);
        ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let mut block = SsaBlock::new(0);
        block.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: v0,
            value: ConstValue::I32(42),
        }));
        block.add_instruction(SsaInstruction::synthetic(SsaOp::returns(Some(v0))));
        ssa.add_block(block);
        ssa.recompute_uses();
        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "single-block range pass", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(!changed);
    }

    /// A comparison of two known constants folds to a `Const`.
    #[test]
    fn comparison_folding_with_ranges() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 3);
        let v0 = local_at(&mut ssa, 0, 0, 0);
        let v1 = local_at(&mut ssa, 1, 0, 1);
        let v2 = local_at(&mut ssa, 2, 0, 2);
        let mut block = SsaBlock::new(0);
        block.add_instruction(instr(SsaOp::Const {
            dest: v0,
            value: ConstValue::I32(1),
        }));
        block.add_instruction(instr(SsaOp::Const {
            dest: v1,
            value: ConstValue::I32(100),
        }));
        // v0 < v1 is always true since both are constants
        block.add_instruction(instr(SsaOp::Clt {
            dest: v2,
            left: v0,
            right: v1,
            unsigned: false,
            signaling: false,
        }));
        block.add_instruction(instr(SsaOp::returns(Some(v2))));
        ssa.add_block(block);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "comparison range folding", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        // Should fold Clt to Const(true)
        assert!(changed, "range-known comparison should fold");
        assert!(log.has(EventKind::ConstantFolded));
    }

    /// A wide phi holds every operand that reaches it.
    ///
    /// The shape a flattened dispatcher leaves: a switch fanning out to many
    /// arms that all rejoin, one phi taking a different constant from each arm
    /// and another taking the same value from all of them but one. A phi is
    /// revised from only the operands that moved, so this checks that nothing
    /// an arm contributes is lost along the way, whichever order the arms and
    /// their values are discovered in.
    #[test]
    fn a_wide_phi_holds_every_operand_that_reaches_it() {
        const ARMS: usize = 40;
        let default_block = ARMS + 1;
        let merge = ARMS + 2;
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, ARMS + 4);
        let selector = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let seven = local_at(&mut ssa, 0, 0, 0);
        let zero = local_at(&mut ssa, 1, 0, 1);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: seven,
            value: ConstValue::I32(7),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::Switch {
            value: selector,
            cases: SwitchCases::dense((1..=ARMS).collect()),
            default: default_block,
        }));
        ssa.add_block(b0);

        let mut distinct = PhiNode::new(
            ssa.create_variable(
                VariableOrigin::Local(2),
                0,
                DefSite::phi(merge),
                MockType::I32,
            ),
            VariableOrigin::Local(2),
        );
        let mut shared = PhiNode::new(
            ssa.create_variable(
                VariableOrigin::Local(3),
                0,
                DefSite::phi(merge),
                MockType::I32,
            ),
            VariableOrigin::Local(3),
        );
        for arm in 1..=ARMS {
            let index = u16::try_from(arm + 3).expect("few arms");
            let value = local_at(&mut ssa, index, arm, 0);
            let mut block = SsaBlock::new(arm);
            block.add_instruction(instr(SsaOp::Const {
                dest: value,
                value: ConstValue::I32(i32::try_from(arm * 3).expect("small")),
            }));
            block.add_instruction(instr(SsaOp::Jump { target: merge }));
            ssa.add_block(block);
            distinct.add_operand(PhiOperand::new(value, arm));
            shared.add_operand(PhiOperand::new(seven, arm));
        }
        let mut default = SsaBlock::new(default_block);
        default.add_instruction(instr(SsaOp::Jump { target: merge }));
        ssa.add_block(default);
        distinct.add_operand(PhiOperand::new(seven, default_block));
        shared.add_operand(PhiOperand::new(zero, default_block));

        let (distinct_var, shared_var) = (distinct.result(), shared.result());
        let mut exit = SsaBlock::new(merge);
        exit.add_phi(distinct);
        exit.add_phi(shared);
        exit.add_instruction(instr(SsaOp::returns(Some(distinct_var))));
        ssa.add_block(exit);
        ssa.recompute_uses();

        let ranges = analyze(
            &ssa,
            &AnalysisContext::new(MACHINE).with_budget(WorkBudget::DEFAULT),
            &BTreeMap::new(),
        )
        .expect("the analysis converges");
        let distinct = ranges.get(distinct_var).expect("the phi has a range");
        for arm in 1..=ARMS {
            let value = i64::try_from(arm * 3).expect("small");
            assert!(
                distinct.may_contain(value),
                "arm {arm}'s {value} is lost: {distinct:?}"
            );
        }
        assert!(
            distinct.may_contain(7),
            "the default's 7 is lost: {distinct:?}"
        );
        assert_eq!(distinct.min(), Some(3), "{distinct:?}");
        assert_eq!(
            distinct.max(),
            Some(i64::try_from(ARMS * 3).expect("small"))
        );

        let shared = ranges.get(shared_var).expect("the phi has a range");
        assert!(shared.may_contain(0) && shared.may_contain(7), "{shared:?}");
        assert_eq!(
            (shared.min(), shared.max()),
            (Some(0), Some(7)),
            "{shared:?}"
        );
    }

    /// A zero-trip loop's latch prunes its own back edge.
    ///
    /// `for (i = 0; i < 0; i++)` reaches the analysis as a phi joining `0` and
    /// `i + 1` under a `branchcmp i < 0` latch. Only the entry edge is
    /// executable when the terminator is first examined, so the phi is `[0, 0]`
    /// and the comparison is decidably false: the back edge must never be
    /// queued, which leaves the phi at `[0, 0]` and the loop provably dead.
    ///
    /// Falling to the catch-all that enqueues every successor would make the
    /// back edge live, join the increment into the phi, and let widening lift
    /// it to `[0, +inf)` - a counter that reads as `Top` for want of a pruned
    /// edge, not for any lattice defect.
    #[test]
    fn a_zero_trip_latch_prunes_its_back_edge() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let zero = local_at(&mut ssa, 0, 0, 0);
        let bound = local_at(&mut ssa, 1, 0, 1);
        let one = local_at(&mut ssa, 2, 1, 0);
        let next = local_at(&mut ssa, 3, 1, 1);
        let counter =
            ssa.create_variable(VariableOrigin::Local(4), 0, DefSite::phi(2), MockType::I32);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: bound,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 2 }));
        ssa.add_block(b0);

        // The body: `i + 1`, reached only if the latch lets it be.
        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        b1.add_instruction(instr(SsaOp::Add {
            dest: next,
            left: counter,
            right: one,
            flags: None,
        }));
        b1.add_instruction(instr(SsaOp::Jump { target: 2 }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        let mut phi = PhiNode::new(counter, VariableOrigin::Local(4));
        phi.add_operand(PhiOperand::new(zero, 0));
        phi.add_operand(PhiOperand::new(next, 1));
        b2.add_phi(phi);
        b2.add_instruction(instr(SsaOp::BranchCmp {
            left: counter,
            right: bound,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 1,
            false_target: 3,
        }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(Some(counter))));
        ssa.add_block(b3);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "zero-trip latch", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(changed, "the latch is decidably false and must fold");
        let terminator = ssa
            .block(2)
            .and_then(SsaBlock::control_terminator)
            .cloned()
            .expect("block 2 keeps a terminator");
        assert!(
            matches!(terminator, SsaOp::Jump { target: 3 }),
            "the decided latch becomes a jump past the body, got {terminator:?}"
        );
    }

    /// A phi joining constant operands is handled, and the constant branch
    /// before it still folds.
    #[test]
    fn range_propagation_does_not_crash_with_phi() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 4);
        let v0 = local_at(&mut ssa, 0, 0, 0);
        let v1 = local_at(&mut ssa, 1, 1, 0);
        let phi_var =
            ssa.create_variable(VariableOrigin::Local(2), 0, DefSite::phi(2), MockType::I32);
        let cond = local_at(&mut ssa, 3, 0, 1);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: v0,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: cond,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(instr(SsaOp::Branch {
            condition: cond,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::Const {
            dest: v1,
            value: ConstValue::I32(10),
        }));
        b1.add_instruction(instr(SsaOp::Jump { target: 2 }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        let mut phi = PhiNode::new(phi_var, VariableOrigin::Local(2));
        phi.add_operand(PhiOperand::new(v0, 0));
        phi.add_operand(PhiOperand::new(v1, 1));
        b2.add_phi(phi);
        b2.add_instruction(instr(SsaOp::returns(Some(phi_var))));
        ssa.add_block(b2);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "phi range propagation", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(changed, "constant branch before phi should simplify");
    }

    /// An out-of-range branch target is treated as unreachable instead of
    /// panicking.
    #[test]
    fn out_of_range_branch_targets_do_not_panic() {
        // A terminator naming a block the function does not hold is malformed
        // IR - `VerifierError::DanglingBranchTarget` reports it - but a lift
        // that failed to recover a target produces it, and this pass runs
        // before anyone has checked. The `executable_blocks` bitset is sized to
        // `block_count`, so the out-of-range target must be treated as
        // unreachable rather than reach the asserting `BitSet::contains`. Here
        // the condition is an unconstrained argument (range stays `top`), so
        // both the in-range and the out-of-range edge are explored.
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let cond = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Branch {
            condition: cond,
            true_target: 1,
            // Block 99 does not exist - only blocks 0 and 1 are present.
            false_target: 99,
        }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b1);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_malformed_boundary(&mut ssa, |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        // Unconstrained condition → nothing folds, and crucially no panic.
        assert!(!changed, "unconstrained branch must not be simplified");
    }

    /// A masked value squared and compared against zero folds, through the
    /// conversions AArch64 and MIPS reach the comparison by.
    ///
    /// Neither architecture has a flags register, so a masked-square opaque
    /// predicate arrives as `BranchCmp v, 0, Ge` over the square rather than as
    /// the flag test x86 needs a bridge for. **This shape folds**, which is the point
    /// of writing it down: the chain `and` a mask, widen, narrow, multiply,
    /// narrow, compare folds on its own, so a real lift that does not fold
    /// differs in something else - operand types, the mask's own width, or
    /// what defines the value being masked.
    #[test]
    fn a_masked_square_compared_against_zero_folds() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let arg = local_at(&mut ssa, 0, 0, 0);
        let mask = local_at(&mut ssa, 1, 0, 1);
        let masked = local_at(&mut ssa, 2, 0, 2);
        let widened = local_at(&mut ssa, 3, 0, 3);
        let narrowed = local_at(&mut ssa, 4, 0, 4);
        let square = local_at(&mut ssa, 5, 0, 5);
        let result = local_at(&mut ssa, 6, 0, 6);
        let zero = local_at(&mut ssa, 7, 0, 7);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::LoadArg {
            dest: arg,
            arg_index: 0,
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: mask,
            value: ConstValue::I32(0x7fff),
        }));
        b0.add_instruction(instr(SsaOp::And {
            dest: masked,
            left: arg,
            right: mask,
            flags: None,
        }));
        // The two conversions AArch64 reaches its comparison through, and the
        // one MIPS does. Each must keep the masked bound at 64 bits.
        b0.add_instruction(instr(SsaOp::IntConv {
            dest: widened,
            operand: masked,
            target: MockType::I64,
            overflow_check: false,
            unsigned: true,
        }));
        b0.add_instruction(instr(SsaOp::IntConv {
            dest: narrowed,
            operand: widened,
            target: MockType::I32,
            overflow_check: false,
            unsigned: true,
        }));
        b0.add_instruction(instr(SsaOp::Mul {
            dest: square,
            left: narrowed,
            right: narrowed,
            flags: None,
        }));
        b0.add_instruction(instr(SsaOp::IntConv {
            dest: result,
            operand: square,
            target: MockType::I32,
            overflow_check: false,
            unsigned: true,
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::BranchCmp {
            left: result,
            right: zero,
            cmp: CmpKind::Ge,
            unsigned: false,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);

        for index in 1..=2 {
            let mut block = SsaBlock::new(index);
            block.add_instruction(instr(SsaOp::returns(None)));
            ssa.add_block(block);
        }
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        run_mock_pass_boundary(&mut ssa, "masked square against zero", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        let folded = ssa.block(0).and_then(SsaBlock::control_terminator);
        assert!(
            matches!(folded, Some(SsaOp::Jump { target: 1 })),
            "a masked square is non-negative, so `>= 0` holds, got {folded:?}"
        );
    }

    /// **A mask that keeps every bit the guards admit is its operand.** A
    /// jump table's index, bounded by its guard below 11 and shifted left by
    /// 2 and back, is the index masked to 30 bits: on the arm the guard
    /// admits, the mask keeps the index whole and is the index. Without the
    /// guard the index may be any value, and the mask stays. The index is
    /// unsigned, as the guard reads it: an unsigned bound on a value read
    /// signed bounds nothing.
    #[test]
    fn a_mask_that_keeps_every_bit_the_guards_admit_is_its_operand() {
        let masked = |guarded: bool| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 4);
            let index = ssa.create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::U32,
            );
            let bound = local_at(&mut ssa, 0, 0, 0);
            let mask = local_at(&mut ssa, 1, 1, 0);
            let kept = local_at(&mut ssa, 2, 1, 1);
            let mut b0 = SsaBlock::new(0);
            b0.add_instruction(instr(SsaOp::Const {
                dest: bound,
                value: ConstValue::I32(11),
            }));
            b0.add_instruction(instr(if guarded {
                SsaOp::BranchCmp {
                    left: index,
                    right: bound,
                    cmp: CmpKind::Lt,
                    unsigned: true,
                    true_target: 1,
                    false_target: 2,
                }
            } else {
                SsaOp::Jump { target: 1 }
            }));
            ssa.add_block(b0);
            let mut b1 = SsaBlock::new(1);
            b1.add_instruction(instr(SsaOp::Const {
                dest: mask,
                value: ConstValue::I32(0x3fff_ffff),
            }));
            b1.add_instruction(instr(SsaOp::And {
                dest: kept,
                left: index,
                right: mask,
                flags: None,
            }));
            b1.add_instruction(instr(SsaOp::returns(Some(kept))));
            ssa.add_block(b1);
            let mut b2 = SsaBlock::new(2);
            b2.add_instruction(instr(SsaOp::returns(None)));
            ssa.add_block(b2);
            ssa.recompute_uses();
            let log: EventLog<MockTarget> = EventLog::new();
            let method = 0u32;
            ValueRangePropagationPass
                .run(
                    &mut ssa,
                    &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                        .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
                )
                .ok();
            ssa.block(1)
                .and_then(|block| block.instruction(1))
                .map(|instruction| instruction.op().clone())
        };
        assert!(
            matches!(masked(true), Some(SsaOp::Copy { .. })),
            "{:?}",
            masked(true)
        );
        assert!(
            matches!(masked(false), Some(SsaOp::And { .. })),
            "control: no guard bounds the index"
        );
    }

    /// **A branch over two addresses is decided as the addresses are.**
    /// `deregister_tm_clones` loads `__TMC_END__` twice from its pool and
    /// compares the two: the range domain holds no number for a symbol, and
    /// the comparison of the constants decides it, equal. Signed, two
    /// addresses are ordered by nothing a load base keeps, and the branch
    /// stays.
    #[test]
    fn a_branch_over_two_addresses_is_decided_as_the_addresses_are() {
        let decided = |cmp: CmpKind, unsigned: bool, symbols: (u32, u32)| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
            let first = local_at(&mut ssa, 0, 0, 0);
            let second = local_at(&mut ssa, 1, 0, 1);
            let mut b0 = SsaBlock::new(0);
            b0.add_instruction(instr(SsaOp::Const {
                dest: first,
                value: ConstValue::Symbol(symbols.0),
            }));
            b0.add_instruction(instr(SsaOp::Const {
                dest: second,
                value: ConstValue::Symbol(symbols.1),
            }));
            b0.add_instruction(instr(SsaOp::BranchCmp {
                left: second,
                right: first,
                cmp,
                unsigned,
                true_target: 1,
                false_target: 2,
            }));
            ssa.add_block(b0);
            for index in 1..=2 {
                let mut block = SsaBlock::new(index);
                block.add_instruction(instr(SsaOp::returns(None)));
                ssa.add_block(block);
            }
            ssa.recompute_uses();
            let log: EventLog<MockTarget> = EventLog::new();
            let method = 0u32;
            ValueRangePropagationPass
                .run(
                    &mut ssa,
                    &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                        .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
                )
                .ok();
            ssa.block(0).and_then(SsaBlock::control_terminator).cloned()
        };
        assert!(
            matches!(
                decided(CmpKind::Eq, false, (0x250ec, 0x250ec)),
                Some(SsaOp::Jump { target: 1 })
            ),
            "one address twice is equal"
        );
        assert!(
            matches!(
                decided(CmpKind::Lt, true, (0x250ec, 0x25100)),
                Some(SsaOp::Jump { target: 2 })
            ),
            "ordered unsigned as the addresses"
        );
        assert!(
            matches!(
                decided(CmpKind::Lt, false, (0x250ec, 0x25100)),
                Some(SsaOp::BranchCmp { .. })
            ),
            "control: no signed order"
        );
    }

    /// A masked square spelled with a shift pair folds: `(x << 49) >> 49`
    /// keeps the low 15 bits of a 64-bit register, which is how RISC-V's
    /// `slli`/`srli` mask a value, so the logical shift alone bounds it to
    /// `[0, 2^15 - 1]` whatever `x` is, and the square stays below `2^31`.
    #[test]
    fn a_logical_shift_by_a_constant_bounds_what_it_reads() {
        let wide = |ssa: &mut SsaFunction<MockTarget>, idx: u16, at: usize| {
            ssa.create_variable(
                VariableOrigin::Local(idx),
                0,
                DefSite::instruction(0, at),
                MockType::I64,
            )
        };
        let build = |count: i32| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
            let arg = wide(&mut ssa, 0, 0);
            let amount = local_at(&mut ssa, 1, 0, 1);
            let up = wide(&mut ssa, 2, 2);
            let down = wide(&mut ssa, 3, 3);
            let narrowed = local_at(&mut ssa, 4, 0, 4);
            let square = local_at(&mut ssa, 5, 0, 5);
            let zero = local_at(&mut ssa, 6, 0, 6);
            let mut b0 = SsaBlock::new(0);
            b0.add_instruction(instr(SsaOp::LoadArg {
                dest: arg,
                arg_index: 0,
            }));
            b0.add_instruction(instr(SsaOp::Const {
                dest: amount,
                value: ConstValue::I32(count),
            }));
            b0.add_instruction(instr(SsaOp::Shl {
                dest: up,
                value: arg,
                amount,
                flags: None,
            }));
            b0.add_instruction(instr(SsaOp::Shr {
                dest: down,
                value: up,
                amount,
                unsigned: true,
                flags: None,
            }));
            b0.add_instruction(instr(SsaOp::IntConv {
                dest: narrowed,
                operand: down,
                target: MockType::I32,
                overflow_check: false,
                unsigned: true,
            }));
            b0.add_instruction(instr(SsaOp::Mul {
                dest: square,
                left: narrowed,
                right: narrowed,
                flags: None,
            }));
            b0.add_instruction(instr(SsaOp::Const {
                dest: zero,
                value: ConstValue::I32(0),
            }));
            b0.add_instruction(instr(SsaOp::BranchCmp {
                left: square,
                right: zero,
                cmp: CmpKind::Lt,
                unsigned: false,
                true_target: 1,
                false_target: 2,
            }));
            ssa.add_block(b0);
            for index in 1..=2 {
                let mut block = SsaBlock::new(index);
                block.add_instruction(instr(SsaOp::returns(None)));
                ssa.add_block(block);
            }
            ssa.recompute_uses();
            ssa
        };
        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let mut masked = build(49);
        run_mock_pass_boundary(&mut masked, "shift-masked square", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(
            matches!(
                masked.block(0).and_then(SsaBlock::control_terminator),
                Some(SsaOp::Jump { target: 2 })
            ),
            "a 15-bit square is never negative at 32 bits"
        );
        // The control: a shift of zero clears nothing, so the square is free.
        let mut unmasked = build(0);
        run_mock_pass_boundary(&mut unmasked, "unmasked square", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(matches!(
            unmasked.block(0).and_then(SsaBlock::control_terminator),
            Some(SsaOp::BranchCmp { .. })
        ));
    }

    /// A binary search over a table of `entries`, dash's `find_builtin`:
    /// `lo = 0`, `hi = entries`, and while `lo < hi` (unsigned) the midpoint
    /// `mid = (lo + hi) >> 1` halves the interval, `hi = mid` or `lo = mid +
    /// 1` as an unknown comparison decides. Returns the function and `mid`.
    fn binary_search(entries: u32) -> (SsaFunction<MockTarget>, SsaVarId) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 6);
        let compared = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let typed = |ssa: &mut SsaFunction<MockTarget>, index: u16, block: usize, at: usize| {
            ssa.create_variable(
                VariableOrigin::Local(index),
                0,
                DefSite::instruction(block, at),
                MockType::U32,
            )
        };
        let start = typed(&mut ssa, 0, 0, 0);
        let end = typed(&mut ssa, 1, 0, 1);
        let lo = ssa.create_variable(VariableOrigin::Local(2), 0, DefSite::phi(1), MockType::U32);
        let hi = ssa.create_variable(VariableOrigin::Local(3), 0, DefSite::phi(1), MockType::U32);
        let sum = typed(&mut ssa, 4, 2, 0);
        let one_bit = ssa.create_variable(
            VariableOrigin::Local(5),
            0,
            DefSite::instruction(2, 1),
            MockType::U8,
        );
        let mid = typed(&mut ssa, 6, 2, 2);
        let zero = local_at(&mut ssa, 7, 2, 3);
        let one = typed(&mut ssa, 8, 4, 0);
        let above = typed(&mut ssa, 9, 4, 1);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: start,
            value: ConstValue::U32(0),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: end,
            value: ConstValue::U32(entries),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut low = PhiNode::new(lo, VariableOrigin::Local(2));
        low.add_operand(PhiOperand::new(start, 0));
        low.add_operand(PhiOperand::new(lo, 3));
        low.add_operand(PhiOperand::new(above, 4));
        b1.add_phi(low);
        let mut high = PhiNode::new(hi, VariableOrigin::Local(3));
        high.add_operand(PhiOperand::new(end, 0));
        high.add_operand(PhiOperand::new(mid, 3));
        high.add_operand(PhiOperand::new(hi, 4));
        b1.add_phi(high);
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: lo,
            right: hi,
            cmp: CmpKind::Ge,
            unsigned: true,
            true_target: 5,
            false_target: 2,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Add {
            dest: sum,
            left: lo,
            right: hi,
            flags: None,
        }));
        b2.add_instruction(instr(SsaOp::Const {
            dest: one_bit,
            value: ConstValue::U8(1),
        }));
        b2.add_instruction(instr(SsaOp::Shr {
            dest: mid,
            value: sum,
            amount: one_bit,
            unsigned: true,
            flags: None,
        }));
        b2.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b2.add_instruction(instr(SsaOp::BranchCmp {
            left: compared,
            right: zero,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 3,
            false_target: 4,
        }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b3);

        let mut b4 = SsaBlock::new(4);
        b4.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::U32(1),
        }));
        b4.add_instruction(instr(SsaOp::Add {
            dest: above,
            left: mid,
            right: one,
            flags: None,
        }));
        b4.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b4);

        let mut b5 = SsaBlock::new(5);
        b5.add_instruction(instr(SsaOp::returns(Some(lo))));
        ssa.add_block(b5);
        ssa.recompute_uses();
        (ssa, mid)
    }

    /// **A binary search's midpoint lies within the table it halves.** `lo`
    /// and `hi` start at `0` and `39` and only close in, and the body runs
    /// only while `lo < hi`, so `mid = (lo + hi) >> 1` is one of `[0, 38]`:
    /// the index the search reads a 39-entry table at. Widening the bounds
    /// as loop-carried left the midpoint unbounded, and the table the search
    /// reads no object.
    #[test]
    fn a_binary_searchs_midpoint_lies_within_the_table_it_halves() {
        let (ssa, mid) = binary_search(39);
        let ranges = rounds(64).get(&ssa).expect("converges");
        let range = ranges.get(mid).cloned();
        assert_eq!(
            range
                .as_ref()
                .and_then(ValueRange::min)
                .zip(range.as_ref().and_then(ValueRange::max)),
            Some((0, 38)),
            "{range:?}"
        );
    }

    /// The binary search as a compiler rotates it, dash-arm's: the body runs
    /// first, the arms meet in a latch whose phis the exit test compares
    /// (`lo >= hi` unsigned leaves), and `hi` takes `mid + reach` on one arm.
    /// Returns the function and `mid`.
    fn rotated_search(entries: u32, reach: u32) -> (SsaFunction<MockTarget>, SsaVarId) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 6);
        let compared = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let typed = |ssa: &mut SsaFunction<MockTarget>, index: u16, site: DefSite| {
            ssa.create_variable(VariableOrigin::Local(index), 0, site, MockType::U32)
        };
        let start = typed(&mut ssa, 0, DefSite::instruction(0, 0));
        let end = typed(&mut ssa, 1, DefSite::instruction(0, 1));
        let lo = typed(&mut ssa, 2, DefSite::phi(1));
        let hi = typed(&mut ssa, 3, DefSite::phi(1));
        let sum = typed(&mut ssa, 4, DefSite::instruction(1, 0));
        let one_bit = ssa.create_variable(
            VariableOrigin::Local(5),
            0,
            DefSite::instruction(1, 1),
            MockType::U8,
        );
        let mid = typed(&mut ssa, 6, DefSite::instruction(1, 2));
        let zero = local_at(&mut ssa, 7, 1, 3);
        let step = typed(&mut ssa, 8, DefSite::instruction(2, 0));
        let below = typed(&mut ssa, 9, DefSite::instruction(2, 1));
        let one = typed(&mut ssa, 10, DefSite::instruction(3, 0));
        let above = typed(&mut ssa, 11, DefSite::instruction(3, 1));
        let next_lo = typed(&mut ssa, 12, DefSite::phi(4));
        let next_hi = typed(&mut ssa, 13, DefSite::phi(4));

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: start,
            value: ConstValue::U32(0),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: end,
            value: ConstValue::U32(entries),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut low = PhiNode::new(lo, VariableOrigin::Local(2));
        low.add_operand(PhiOperand::new(start, 0));
        low.add_operand(PhiOperand::new(next_lo, 4));
        b1.add_phi(low);
        let mut high = PhiNode::new(hi, VariableOrigin::Local(3));
        high.add_operand(PhiOperand::new(end, 0));
        high.add_operand(PhiOperand::new(next_hi, 4));
        b1.add_phi(high);
        b1.add_instruction(instr(SsaOp::Add {
            dest: sum,
            left: lo,
            right: hi,
            flags: None,
        }));
        b1.add_instruction(instr(SsaOp::Const {
            dest: one_bit,
            value: ConstValue::U8(1),
        }));
        b1.add_instruction(instr(SsaOp::Shr {
            dest: mid,
            value: sum,
            amount: one_bit,
            unsigned: true,
            flags: None,
        }));
        b1.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: compared,
            right: zero,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: step,
            value: ConstValue::U32(reach),
        }));
        b2.add_instruction(instr(SsaOp::Add {
            dest: below,
            left: mid,
            right: step,
            flags: None,
        }));
        b2.add_instruction(instr(SsaOp::Jump { target: 4 }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::U32(1),
        }));
        b3.add_instruction(instr(SsaOp::Add {
            dest: above,
            left: mid,
            right: one,
            flags: None,
        }));
        b3.add_instruction(instr(SsaOp::Jump { target: 4 }));
        ssa.add_block(b3);

        let mut b4 = SsaBlock::new(4);
        let mut latch_low = PhiNode::new(next_lo, VariableOrigin::Local(12));
        latch_low.add_operand(PhiOperand::new(lo, 2));
        latch_low.add_operand(PhiOperand::new(above, 3));
        b4.add_phi(latch_low);
        let mut latch_high = PhiNode::new(next_hi, VariableOrigin::Local(13));
        latch_high.add_operand(PhiOperand::new(below, 2));
        latch_high.add_operand(PhiOperand::new(hi, 3));
        b4.add_phi(latch_high);
        b4.add_instruction(instr(SsaOp::BranchCmp {
            left: next_lo,
            right: next_hi,
            cmp: CmpKind::Ge,
            unsigned: true,
            true_target: 5,
            false_target: 1,
        }));
        ssa.add_block(b4);

        let mut b5 = SsaBlock::new(5);
        b5.add_instruction(instr(SsaOp::returns(Some(next_lo))));
        ssa.add_block(b5);
        ssa.recompute_uses();
        (ssa, mid)
    }

    /// The bounds of `var` the analysis proves for `ssa`.
    fn bounds_of(ssa: &SsaFunction<MockTarget>, var: SsaVarId) -> Option<(i64, i64)> {
        let ranges = rounds(64).get(ssa).expect("converges");
        let range = ranges.get(var)?;
        range.min().zip(range.max())
    }

    /// **The rotated search's midpoint lies within its table too, and a
    /// search that can step past its bounds proves nothing.** The exit test
    /// compares the latch's phis, so the bounds are read on the back edge it
    /// leaves by, `lo < hi`: `mid` is one of `[0, 38]`. Where one arm sets
    /// `hi = mid + 2`, `hi` can reach `40`, past what entered, and the guess
    /// fails: `mid` stays as widening left it.
    #[test]
    fn a_rotated_searchs_midpoint_lies_within_its_table_and_an_escaping_one_proves_nothing() {
        let (ssa, mid) = rotated_search(39, 0);
        assert_eq!(bounds_of(&ssa, mid), Some((0, 38)));
        let (ssa, mid) = rotated_search(39, 2);
        assert!(
            bounds_of(&ssa, mid).is_none_or(|(_, max)| max > 39),
            "{:?}",
            bounds_of(&ssa, mid)
        );
    }

    /// **A search whose one arm leaves straight from its head narrows to its
    /// table.** dash-arm's `find_builtin`: the head computes `mid` and goes
    /// either to the latch at once (`hi = mid`) or through a block setting
    /// `lo = mid + 1`; the latch's exit test, `lo >= hi` unsigned, returns to
    /// the head. The head's `lo` is first joined before the test's `hi` is
    /// known and reads the whole guess then; the narrowed run holds it below
    /// `hi`, and `mid` is one of `[0, 38]`.
    #[test]
    fn a_search_leaving_its_head_straight_for_the_latch_narrows_to_its_table() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 5);
        let compared = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let typed = |ssa: &mut SsaFunction<MockTarget>, index: u16, site: DefSite| {
            ssa.create_variable(VariableOrigin::Local(index), 0, site, MockType::U32)
        };
        let start = typed(&mut ssa, 0, DefSite::instruction(0, 0));
        let end = typed(&mut ssa, 1, DefSite::instruction(0, 1));
        let lo = typed(&mut ssa, 2, DefSite::phi(1));
        let hi = typed(&mut ssa, 3, DefSite::phi(1));
        let sum = typed(&mut ssa, 4, DefSite::instruction(1, 0));
        let one_bit = ssa.create_variable(
            VariableOrigin::Local(5),
            0,
            DefSite::instruction(1, 1),
            MockType::U8,
        );
        let mid = typed(&mut ssa, 6, DefSite::instruction(1, 2));
        let zero = local_at(&mut ssa, 7, 1, 3);
        let one = typed(&mut ssa, 8, DefSite::instruction(2, 0));
        let above = typed(&mut ssa, 9, DefSite::instruction(2, 1));
        let next_lo = typed(&mut ssa, 10, DefSite::phi(3));
        let next_hi = typed(&mut ssa, 11, DefSite::phi(3));

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: start,
            value: ConstValue::U32(0),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: end,
            value: ConstValue::U32(39),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut low = PhiNode::new(lo, VariableOrigin::Local(2));
        low.add_operand(PhiOperand::new(start, 0));
        low.add_operand(PhiOperand::new(next_lo, 3));
        b1.add_phi(low);
        let mut high = PhiNode::new(hi, VariableOrigin::Local(3));
        high.add_operand(PhiOperand::new(end, 0));
        high.add_operand(PhiOperand::new(next_hi, 3));
        b1.add_phi(high);
        b1.add_instruction(instr(SsaOp::Add {
            dest: sum,
            left: lo,
            right: hi,
            flags: None,
        }));
        b1.add_instruction(instr(SsaOp::Const {
            dest: one_bit,
            value: ConstValue::U8(1),
        }));
        b1.add_instruction(instr(SsaOp::Shr {
            dest: mid,
            value: sum,
            amount: one_bit,
            unsigned: true,
            flags: None,
        }));
        b1.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: compared,
            right: zero,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::U32(1),
        }));
        b2.add_instruction(instr(SsaOp::Add {
            dest: above,
            left: mid,
            right: one,
            flags: None,
        }));
        b2.add_instruction(instr(SsaOp::Jump { target: 3 }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        let mut latch_low = PhiNode::new(next_lo, VariableOrigin::Local(10));
        latch_low.add_operand(PhiOperand::new(above, 2));
        latch_low.add_operand(PhiOperand::new(lo, 1));
        b3.add_phi(latch_low);
        let mut latch_high = PhiNode::new(next_hi, VariableOrigin::Local(11));
        latch_high.add_operand(PhiOperand::new(hi, 2));
        latch_high.add_operand(PhiOperand::new(mid, 1));
        b3.add_phi(latch_high);
        b3.add_instruction(instr(SsaOp::BranchCmp {
            left: next_lo,
            right: next_hi,
            cmp: CmpKind::Ge,
            unsigned: true,
            true_target: 4,
            false_target: 1,
        }));
        ssa.add_block(b3);

        let mut b4 = SsaBlock::new(4);
        b4.add_instruction(instr(SsaOp::returns(Some(next_lo))));
        ssa.add_block(b4);
        ssa.recompute_uses();

        assert_eq!(bounds_of(&ssa, mid), Some((0, 38)));
        assert_eq!(bounds_of(&ssa, lo), Some((0, 38)));
        assert_eq!(bounds_of(&ssa, hi), Some((1, 39)));
    }

    /// A counted loop, `for (i = start; i < limit; i++)`: returns the function,
    /// `i` and the body's `i + 1`.
    fn counted_loop(limit: Option<i32>) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId) {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 4);
        let unknown = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let start = local_at(&mut ssa, 0, 0, 0);
        let bound = local_at(&mut ssa, 1, 0, 1);
        let counter =
            ssa.create_variable(VariableOrigin::Local(2), 0, DefSite::phi(1), MockType::I32);
        let one = local_at(&mut ssa, 3, 2, 0);
        let next = local_at(&mut ssa, 4, 2, 1);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: start,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(match limit {
            Some(limit) => SsaOp::Const {
                dest: bound,
                value: ConstValue::I32(limit),
            },
            None => SsaOp::Copy {
                dest: bound,
                src: unknown,
            },
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(counter, VariableOrigin::Local(2));
        phi.add_operand(PhiOperand::new(start, 0));
        phi.add_operand(PhiOperand::new(next, 2));
        b1.add_phi(phi);
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: counter,
            right: bound,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        b2.add_instruction(instr(SsaOp::Add {
            dest: next,
            left: counter,
            right: one,
            flags: None,
        }));
        b2.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(Some(counter))));
        ssa.add_block(b3);
        ssa.recompute_uses();
        (ssa, counter, next)
    }

    /// **A counted loop's counter stays within its bound.** `i < 10` from `0`
    /// holds `i` within `[0, 10]` and its step within `[1, 10]`, where
    /// widening left them unbounded above. Against a bound nothing proves, the
    /// counter stays as widening left it.
    #[test]
    fn a_counted_loops_counter_stays_within_its_bound() {
        let (ssa, counter, next) = counted_loop(Some(10));
        assert_eq!(bounds_of(&ssa, counter), Some((0, 10)));
        assert_eq!(bounds_of(&ssa, next), Some((1, 10)));
        let (ssa, counter, _) = counted_loop(None);
        assert!(
            bounds_of(&ssa, counter).is_none_or(|(_, max)| max > 10),
            "{:?}",
            bounds_of(&ssa, counter)
        );
    }

    /// A bottom-tested loop leaving by equality: `i` counts from `0` by
    /// `step` and the loop runs again while `i + step != limit`. With
    /// `widened`, `i` is a 64-bit phi the body reads truncated to 32 bits and
    /// writes back zero-extended, as an x86-64 lift spells an `int` counter.
    /// Returns the function, `i` and the body's `i + step`.
    fn equality_exit_loop(
        step: i32,
        limit: i32,
        widened: bool,
    ) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId) {
        let wide = if widened {
            MockType::I64
        } else {
            MockType::I32
        };
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 7);
        let start = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            wide,
        );
        let counter = ssa.create_variable(VariableOrigin::Local(1), 0, DefSite::phi(1), wide);
        let low = local_at(&mut ssa, 2, 1, 0);
        let stride = local_at(&mut ssa, 3, 1, 1);
        let next = local_at(&mut ssa, 4, 1, 2);
        let back = ssa.create_variable(
            VariableOrigin::Local(5),
            0,
            DefSite::instruction(1, 3),
            wide,
        );
        let bound = local_at(&mut ssa, 6, 1, 4);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: start,
            value: if widened {
                ConstValue::I64(0)
            } else {
                ConstValue::I32(0)
            },
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(counter, VariableOrigin::Local(1));
        phi.add_operand(PhiOperand::new(start, 0));
        phi.add_operand(PhiOperand::new(back, 1));
        b1.add_phi(phi);
        b1.add_instruction(instr(if widened {
            SsaOp::IntConv {
                dest: low,
                operand: counter,
                target: MockType::I32,
                overflow_check: false,
                unsigned: false,
            }
        } else {
            SsaOp::Copy {
                dest: low,
                src: counter,
            }
        }));
        b1.add_instruction(instr(SsaOp::Const {
            dest: stride,
            value: ConstValue::I32(step),
        }));
        b1.add_instruction(instr(SsaOp::Add {
            dest: next,
            left: low,
            right: stride,
            flags: None,
        }));
        b1.add_instruction(instr(if widened {
            SsaOp::IntConv {
                dest: back,
                operand: next,
                target: MockType::I64,
                overflow_check: false,
                unsigned: true,
            }
        } else {
            SsaOp::Copy {
                dest: back,
                src: next,
            }
        }));
        b1.add_instruction(instr(SsaOp::Const {
            dest: bound,
            value: ConstValue::I32(limit),
        }));
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: next,
            right: bound,
            cmp: CmpKind::Ne,
            unsigned: false,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::returns(Some(low))));
        ssa.add_block(b2);
        ssa.recompute_uses();
        (ssa, counter, next)
    }

    /// **A counter leaving by equality stays below the value it leaves at.**
    /// `i + 1 != 512` from `0` holds `i` within `[0, 511]`, whether the
    /// branch compares the counter's own width or a truncated copy of a
    /// 64-bit phi written back zero-extended. The branch compares `i + 1`,
    /// not the phi, so the bound is guessed through the step, and the back
    /// edge carries the guard through the conversion it writes back by.
    #[test]
    fn a_counter_leaving_by_equality_stays_below_where_it_leaves() {
        for widened in [false, true] {
            let (ssa, counter, next) = equality_exit_loop(1, 512, widened);
            assert_eq!(
                bounds_of(&ssa, counter),
                Some((0, 511)),
                "widened {widened}"
            );
            assert_eq!(bounds_of(&ssa, next), Some((1, 512)), "widened {widened}");
        }
    }

    /// **A guard on a narrowed copy bounds the counter it narrows.** A 64-bit
    /// `i` from `0` runs its body while `(int32_t)i < 10`, as a lift reads a
    /// 32-bit comparison of a register the loop carries whole. The body's `i`
    /// fits 32 bits, so the guard on its low half bounds all of it: `i`
    /// within `[0, 10]`, the body's `i + 1` within `[1, 10]`.
    #[test]
    fn a_guard_on_a_narrowed_copy_bounds_the_counter_it_narrows() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 6);
        let start = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I64,
        );
        let counter =
            ssa.create_variable(VariableOrigin::Local(1), 0, DefSite::phi(1), MockType::I64);
        let low = local_at(&mut ssa, 2, 1, 0);
        let bound = local_at(&mut ssa, 3, 1, 1);
        let one = ssa.create_variable(
            VariableOrigin::Local(4),
            0,
            DefSite::instruction(2, 0),
            MockType::I64,
        );
        let next = ssa.create_variable(
            VariableOrigin::Local(5),
            0,
            DefSite::instruction(2, 1),
            MockType::I64,
        );

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: start,
            value: ConstValue::I64(0),
        }));
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);
        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(counter, VariableOrigin::Local(1));
        phi.add_operand(PhiOperand::new(start, 0));
        phi.add_operand(PhiOperand::new(next, 2));
        b1.add_phi(phi);
        b1.add_instruction(instr(SsaOp::IntConv {
            dest: low,
            operand: counter,
            target: MockType::I32,
            overflow_check: false,
            unsigned: false,
        }));
        b1.add_instruction(instr(SsaOp::Const {
            dest: bound,
            value: ConstValue::I32(10),
        }));
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: low,
            right: bound,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);
        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I64(1),
        }));
        b2.add_instruction(instr(SsaOp::Add {
            dest: next,
            left: counter,
            right: one,
            flags: None,
        }));
        b2.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b2);
        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(Some(low))));
        ssa.add_block(b3);
        ssa.recompute_uses();

        assert_eq!(bounds_of(&ssa, counter), Some((0, 10)));
        assert_eq!(bounds_of(&ssa, next), Some((1, 10)));
    }

    /// **A strided counter leaving by equality stays below where it leaves.**
    /// From `0` by `4`, `i + 4 != 512` holds `i` within `[0, 508]`: every
    /// value `i + 4` takes is a multiple of four, so below `512` it is at
    /// most `508`.
    #[test]
    fn a_strided_counter_leaving_by_equality_stays_below_where_it_leaves() {
        for widened in [false, true] {
            let (ssa, counter, next) = equality_exit_loop(4, 512, widened);
            assert_eq!(
                bounds_of(&ssa, counter),
                Some((0, 508)),
                "widened {widened}"
            );
            assert_eq!(bounds_of(&ssa, next), Some((4, 512)), "widened {widened}");
        }
    }

    /// **A counter that can step over the value it leaves at is unbounded.**
    /// From `0` by `3`, `i + 3` is never `512`: the counter wraps through
    /// its width, and no guessed interval holds.
    #[test]
    fn a_counter_stepping_over_its_exit_value_stays_unbounded() {
        for widened in [false, true] {
            let (ssa, counter, _) = equality_exit_loop(3, 512, widened);
            assert!(
                bounds_of(&ssa, counter).is_none_or(|(_, max)| max > 512),
                "widened {widened}: {:?}",
                bounds_of(&ssa, counter)
            );
        }
    }

    /// **A counter bounded by a value reached late is bounded by all of it.**
    /// `n` is `3` on the short path into the loop and `10` on a longer one,
    /// so the run may read the body's `i < n` while `n` is still `3`; the
    /// counter still reaches `10`, which the run's last reads of the body
    /// under the grown `n` have to say.
    #[test]
    fn a_counter_bounded_by_a_value_reached_late_is_bounded_by_all_of_it() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 8);
        let unknown = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let sign = local_at(&mut ssa, 0, 0, 0);
        let three = local_at(&mut ssa, 1, 1, 0);
        let ten = local_at(&mut ssa, 2, 3, 0);
        let bound =
            ssa.create_variable(VariableOrigin::Local(3), 0, DefSite::phi(4), MockType::I32);
        let start = local_at(&mut ssa, 4, 4, 0);
        let counter =
            ssa.create_variable(VariableOrigin::Local(5), 0, DefSite::phi(5), MockType::I32);
        let one = local_at(&mut ssa, 6, 6, 0);
        let next = local_at(&mut ssa, 7, 6, 1);
        let constant = |dest, value| {
            instr(SsaOp::Const {
                dest,
                value: ConstValue::I32(value),
            })
        };

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(constant(sign, 0));
        b0.add_instruction(instr(SsaOp::BranchCmp {
            left: unknown,
            right: sign,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);
        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(constant(three, 3));
        b1.add_instruction(instr(SsaOp::Jump { target: 4 }));
        ssa.add_block(b1);
        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Jump { target: 3 }));
        ssa.add_block(b2);
        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(constant(ten, 10));
        b3.add_instruction(instr(SsaOp::Jump { target: 4 }));
        ssa.add_block(b3);
        let mut b4 = SsaBlock::new(4);
        let mut merged = PhiNode::new(bound, VariableOrigin::Local(3));
        merged.add_operand(PhiOperand::new(three, 1));
        merged.add_operand(PhiOperand::new(ten, 3));
        b4.add_phi(merged);
        b4.add_instruction(constant(start, 0));
        b4.add_instruction(instr(SsaOp::Jump { target: 5 }));
        ssa.add_block(b4);
        let mut b5 = SsaBlock::new(5);
        let mut phi = PhiNode::new(counter, VariableOrigin::Local(5));
        phi.add_operand(PhiOperand::new(start, 4));
        phi.add_operand(PhiOperand::new(next, 6));
        b5.add_phi(phi);
        b5.add_instruction(instr(SsaOp::BranchCmp {
            left: counter,
            right: bound,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: 6,
            false_target: 7,
        }));
        ssa.add_block(b5);
        let mut b6 = SsaBlock::new(6);
        b6.add_instruction(constant(one, 1));
        b6.add_instruction(instr(SsaOp::Add {
            dest: next,
            left: counter,
            right: one,
            flags: None,
        }));
        b6.add_instruction(instr(SsaOp::Jump { target: 5 }));
        ssa.add_block(b6);
        let mut b7 = SsaBlock::new(7);
        b7.add_instruction(instr(SsaOp::returns(Some(counter))));
        ssa.add_block(b7);
        ssa.recompute_uses();

        let bounds = bounds_of(&ssa, counter);
        assert!(
            bounds.is_none_or(|(min, max)| min <= 0 && max >= 10),
            "the counter reaches 10: {bounds:?}"
        );
        assert_eq!(bounds, Some((0, 10)));
    }

    /// An operation's width is the operation's, not its destination variable's
    /// recovered type.
    ///
    /// `Mul { dest, left, right }` is one width throughout - `WideMul` is the
    /// separate widening op - so when type recovery leaves `dest` `Unknown` the
    /// operands still say what the machine multiplied in. Reading `dest` alone
    /// would make a *missing type* erase a *proved range*: a product of unknown
    /// width is `Top`, so `[0, 32767]` squared would come out unbounded and
    /// every test downstream of it would become undecidable.
    #[test]
    fn an_untyped_destination_takes_its_width_from_its_operands() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let arg = local_at(&mut ssa, 0, 0, 0);
        let mask = local_at(&mut ssa, 1, 0, 1);
        let masked = local_at(&mut ssa, 2, 0, 2);
        // The destination the lift left untyped, which is the whole point.
        let square = ssa.create_variable(
            VariableOrigin::Local(3),
            0,
            DefSite::instruction(0, 3),
            MockType::Unknown,
        );
        let zero = local_at(&mut ssa, 4, 0, 4);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::LoadArg {
            dest: arg,
            arg_index: 0,
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: mask,
            value: ConstValue::I32(0x7fff),
        }));
        b0.add_instruction(instr(SsaOp::And {
            dest: masked,
            left: arg,
            right: mask,
            flags: None,
        }));
        b0.add_instruction(instr(SsaOp::Mul {
            dest: square,
            left: masked,
            right: masked,
            flags: None,
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::BranchCmp {
            left: square,
            right: zero,
            cmp: CmpKind::Ge,
            unsigned: false,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);

        for index in 1..=2 {
            let mut block = SsaBlock::new(index);
            block.add_instruction(instr(SsaOp::returns(None)));
            ssa.add_block(block);
        }
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        run_mock_pass_boundary(&mut ssa, "untyped multiply", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        let folded = ssa.block(0).and_then(SsaBlock::control_terminator);
        assert!(
            matches!(folded, Some(SsaOp::Jump { target: 1 })),
            "the operands are 32-bit, so the product is, and it fits: {folded:?}"
        );
    }

    /// A flag-tested branch is decided from the range of the value that set the
    /// flags.
    ///
    /// The shape is the masked-square opaque predicate and, at `-O0`, every
    /// x86 comparison: mask a value, square it, `test` the square against
    /// itself, branch on the sign bit. The interval domain bounds the square at
    /// `[0, 0x3FFF0001]` and the branch tests a *flags* variable, whose own
    /// range is `Top` by construction - so without the bridge the fold is one
    /// instruction out of reach.
    #[test]
    fn a_sign_flag_branch_is_decided_by_its_producers_range() {
        let folded = flag_branch_over_a_masked_square(FlagCondition::Positive);
        assert!(
            matches!(folded, Some(SsaOp::Jump { target: 1 })),
            "a non-negative square clears the sign bit, got {folded:?}"
        );
        let folded = flag_branch_over_a_masked_square(FlagCondition::Negative);
        assert!(
            matches!(folded, Some(SsaOp::Jump { target: 2 })),
            "and never sets it, got {folded:?}"
        );
        // Carry is not a function of the result's range, so it stays a branch
        // however well the square is bounded.
        let kept = flag_branch_over_a_masked_square(FlagCondition::Carry);
        assert!(
            matches!(kept, Some(SsaOp::BranchFlags { .. })),
            "carry is not decidable from the result, got {kept:?}"
        );
    }

    /// Builds `((arg & 0x7fff) * (arg & 0x7fff))` tested against itself, and
    /// returns the entry block's terminator after the pass.
    fn flag_branch_over_a_masked_square(condition: FlagCondition) -> Option<SsaOp<MockTarget>> {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let arg = local_at(&mut ssa, 0, 0, 0);
        let mask = local_at(&mut ssa, 1, 0, 1);
        let masked = local_at(&mut ssa, 2, 0, 2);
        let mask_flags = local_at(&mut ssa, 3, 0, 2);
        let square = local_at(&mut ssa, 4, 0, 3);
        let square_flags = local_at(&mut ssa, 5, 0, 3);
        let tested = local_at(&mut ssa, 6, 0, 4);
        let test_flags = local_at(&mut ssa, 7, 0, 4);

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::LoadArg {
            dest: arg,
            arg_index: 0,
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: mask,
            value: ConstValue::I32(0x7fff),
        }));
        b0.add_instruction(instr(SsaOp::And {
            dest: masked,
            left: arg,
            right: mask,
            flags: Some(mask_flags),
        }));
        b0.add_instruction(instr(SsaOp::Mul {
            dest: square,
            left: masked,
            right: masked,
            flags: Some(square_flags),
        }));
        // `test reg, reg`: the x86 idiom whose range the flag test reads.
        b0.add_instruction(instr(SsaOp::And {
            dest: tested,
            left: square,
            right: square,
            flags: Some(test_flags),
        }));
        b0.add_instruction(instr(SsaOp::BranchFlags {
            flags: test_flags,
            condition,
            true_target: 1,
            false_target: 2,
        }));
        ssa.add_block(b0);

        for index in 1..=2 {
            let mut block = SsaBlock::new(index);
            block.add_instruction(instr(SsaOp::returns(None)));
            ssa.add_block(block);
        }
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        run_mock_pass_boundary(&mut ssa, "sign flag over a masked square", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        ssa.block(0).and_then(SsaBlock::control_terminator).cloned()
    }

    /// **The distance of two addresses of one image is a constant.** Arm's
    /// `deregister_tm_clones` loads `__TMC_END__` twice and branches on the
    /// zero flag of `cmp r3, r0`: neither load is a number the range domain
    /// holds, but the two move together wherever the image lands, so their
    /// difference is zero and the branch is taken. The lift converts each to
    /// an integer of its width first (`ptrtoint.u32 sym(0x250ec)`). The
    /// control: two different addresses differ, and the branch falls through.
    #[test]
    fn the_distance_of_two_addresses_of_one_image_is_a_constant() {
        let decided = |symbols: (u32, u32), converted: bool| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
            let first = local_at(&mut ssa, 0, 0, 0);
            let second = local_at(&mut ssa, 1, 0, 1);
            let first_int = local_at(&mut ssa, 4, 0, 2);
            let second_int = local_at(&mut ssa, 5, 0, 3);
            let difference = local_at(&mut ssa, 2, 0, 4);
            let flags = local_at(&mut ssa, 3, 0, 4);
            let mut b0 = SsaBlock::new(0);
            b0.add_instruction(instr(SsaOp::Const {
                dest: first,
                value: ConstValue::Symbol(symbols.0),
            }));
            b0.add_instruction(instr(SsaOp::Const {
                dest: second,
                value: ConstValue::Symbol(symbols.1),
            }));
            b0.add_instruction(instr(SsaOp::PtrToInt {
                dest: first_int,
                operand: first,
                target: MockType::I32,
            }));
            b0.add_instruction(instr(SsaOp::PtrToInt {
                dest: second_int,
                operand: second,
                target: MockType::I32,
            }));
            let (left, right) = if converted {
                (second_int, first_int)
            } else {
                (second, first)
            };
            b0.add_instruction(instr(SsaOp::Sub {
                dest: difference,
                left,
                right,
                flags: Some(flags),
            }));
            b0.add_instruction(instr(SsaOp::BranchFlags {
                flags,
                condition: FlagCondition::Zero,
                true_target: 1,
                false_target: 2,
            }));
            ssa.add_block(b0);
            for index in 1..=2 {
                let mut block = SsaBlock::new(index);
                block.add_instruction(instr(SsaOp::returns(None)));
                ssa.add_block(block);
            }
            ssa.recompute_uses();
            let log: EventLog<MockTarget> = EventLog::new();
            let method = 0u32;
            ValueRangePropagationPass
                .run(
                    &mut ssa,
                    &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                        .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
                )
                .ok();
            ssa.block(0).and_then(SsaBlock::control_terminator).cloned()
        };
        for converted in [false, true] {
            assert!(
                matches!(
                    decided((0x250ec, 0x250ec), converted),
                    Some(SsaOp::Jump { target: 1 })
                ),
                "one address twice is no distance (converted: {converted})"
            );
            assert!(
                matches!(
                    decided((0x250ec, 0x25100), converted),
                    Some(SsaOp::Jump { target: 2 })
                ),
                "control: two addresses differ (converted: {converted})"
            );
        }
    }

    /// An unconstrained condition explores **both** arms, so the analysis
    /// reaches what lies past it.
    ///
    /// Waiting on a `Top` condition to sharpen and be re-decided would wait
    /// forever: the lattice ascends and `Top` is its greatest element, so no
    /// later join moves a value already there and nothing re-queues the
    /// terminator. Propagation would stop dead at the first unconstrained
    /// condition, the worklist drain, and the run report convergence with most
    /// of the function never marked executable.
    ///
    /// The probe is a decidable fold *behind* such a branch: `1 == 1` in `b1`
    /// only simplifies if `b1` was reached at all.
    #[test]
    fn an_unconstrained_condition_explores_both_arms() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        // A remainder by a non-constant divisor is *computed* and answers `Top`
        // - unconstrained, rather than merely absent from the map, which is the
        // distinction this test turns on. It is the shape lifted code presents
        // everywhere: a flags read, a load, anything the evaluator cannot bound.
        let num = local_at(&mut ssa, 0, 1, 0);
        let den = local_at(&mut ssa, 1, 1, 1);
        let cond = local_at(&mut ssa, 2, 1, 2);
        let one = local_at(&mut ssa, 3, 2, 0);

        // The branch is not in the entry block, so an edge into its block
        // reaches it as any other block is reached.
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::LoadArg {
            dest: num,
            arg_index: 0,
        }));
        b1.add_instruction(instr(SsaOp::LoadArg {
            dest: den,
            arg_index: 1,
        }));
        b1.add_instruction(instr(SsaOp::Rem {
            dest: cond,
            left: num,
            right: den,
            unsigned: false,
            flags: None,
        }));
        b1.add_instruction(instr(SsaOp::Branch {
            condition: cond,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        b2.add_instruction(instr(SsaOp::BranchCmp {
            left: one,
            right: one,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: 3,
            false_target: 4,
        }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b3);

        let mut b4 = SsaBlock::new(4);
        b4.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b4);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        run_mock_pass_boundary(&mut ssa, "top condition explores both", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        // `1 == 1` behind the unconstrained branch. It folds only if `b2` was
        // reached at all, so the terminator is the probe - not `changed`, which
        // any other rewrite would also set.
        assert!(
            matches!(
                ssa.block(2).and_then(SsaBlock::control_terminator),
                Some(SsaOp::Jump { target: 3 })
            ),
            "a decidable comparison behind an unconstrained branch must fold; \
             leaving it alone means propagation stalled at the branch, got {:?}",
            ssa.block(2).and_then(SsaBlock::control_terminator)
        );
    }

    /// A branch on a function argument explores both arms instead of stalling.
    ///
    /// A terminator waits for an uncomputed operand ([`Flow::leave`]) on the
    /// promise that it is *about to be* computed. A caller-supplied value
    /// never is - nothing in the body defines it - so without the seeding in
    /// the domain's start ([`Domain::start`]) the promise is never kept and propagation
    /// stops dead at the first branch on a parameter. `bnez $a0` is one, and it
    /// is how MIPS and RISC-V spell every conditional branch on a parameter, so
    /// this is not a corner.
    #[test]
    fn a_branch_on_an_argument_does_not_stall() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let arg = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let zero = local_at(&mut ssa, 0, 1, 0);
        let one = local_at(&mut ssa, 1, 2, 0);

        // Again not the entry block, so the branch is reached by an edge.
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: arg,
            right: zero,
            cmp: CmpKind::Ne,
            unsigned: false,
            true_target: 2,
            false_target: 3,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        b2.add_instruction(instr(SsaOp::BranchCmp {
            left: one,
            right: one,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: 3,
            false_target: 4,
        }));
        ssa.add_block(b2);

        let mut b3 = SsaBlock::new(3);
        b3.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b3);

        let mut b4 = SsaBlock::new(4);
        b4.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b4);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        run_mock_pass_boundary(&mut ssa, "argument branch does not stall", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(
            matches!(
                ssa.block(2).and_then(SsaBlock::control_terminator),
                Some(SsaOp::Jump { target: 3 })
            ),
            "the arm behind a branch on an argument must be analyzed; leaving \
             `1 == 1` unfolded means the run stalled on an operand nothing will \
             ever compute, got {:?}",
            ssa.block(2).and_then(SsaBlock::control_terminator)
        );
    }

    /// A block the fixpoint never reached is left alone, however decidable its
    /// operands look.
    ///
    /// `run`'s rewrite loop walks every block, and a range is only a fact about
    /// a block the analysis proved executable. In one it never reached,
    /// a range answers with whatever a dominating block last wrote - here
    /// the two constants of `b0` - because the definitions that would have
    /// overwritten it were never evaluated. Folding on that turns "the analysis
    /// did not get here" into "the analysis proved this branch", which is how a
    /// stalled propagation deleted a live loop body rather than missing an
    /// optimisation.
    #[test]
    fn an_unreached_block_is_not_rewritten() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
        let zero = local_at(&mut ssa, 0, 0, 0);
        let one = local_at(&mut ssa, 1, 0, 1);

        // `b0` returns, so no edge ever leaves it.
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::Const {
            dest: zero,
            value: ConstValue::I32(0),
        }));
        b0.add_instruction(instr(SsaOp::Const {
            dest: one,
            value: ConstValue::I32(1),
        }));
        b0.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b0);

        // No predecessor, and a comparison that `0 != 1` decides outright.
        let mut b1 = SsaBlock::new(1);
        b1.add_instruction(instr(SsaOp::BranchCmp {
            left: zero,
            right: one,
            cmp: CmpKind::Ne,
            unsigned: false,
            true_target: 2,
            false_target: 2,
        }));
        ssa.add_block(b1);

        let mut b2 = SsaBlock::new(2);
        b2.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b2);
        ssa.recompute_uses();

        let log: EventLog<MockTarget> = EventLog::new();
        let method = 0u32;
        let changed = run_mock_pass_boundary(&mut ssa, "unreached block untouched", |ssa| {
            ValueRangePropagationPass.run(
                ssa,
                &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                    .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
            ) == Ok(true)
        });
        assert!(
            !changed,
            "a block no executable edge reaches must not be rewritten from \
             ranges the analysis never established there"
        );
    }

    /// **A conditional trap whose comparison never holds never fires.** A
    /// trap if not equal of 0 against 0 (an `fwait` whose pending exceptions
    /// fold to none) is deleted; one of 0 against 1 always fires and stays,
    /// as does one whose operand is unknown.
    #[test]
    fn a_trap_whose_condition_never_holds_is_deleted() {
        let traps_left = |left: Option<i32>, right: i32| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(0, 1);
            let first = match left {
                Some(_) => local_at(&mut ssa, 0, 0, 0),
                None => ssa.create_variable(
                    VariableOrigin::EntryLiveIn,
                    0,
                    DefSite::entry(),
                    MockType::I32,
                ),
            };
            let second = local_at(&mut ssa, 1, 0, usize::from(left.is_some()));
            let mut b0 = SsaBlock::new(0);
            if let Some(left) = left {
                b0.add_instruction(instr(SsaOp::Const {
                    dest: first,
                    value: ConstValue::I32(left),
                }));
            }
            b0.add_instruction(instr(SsaOp::Const {
                dest: second,
                value: ConstValue::I32(right),
            }));
            b0.add_instruction(instr(SsaOp::SystemOp(Box::new(NativeKindedData {
                kind: SystemOpKind::Trap {
                    op: TrapOp::TrapIfNotEqual,
                    vector: Some(16),
                },
                mnemonic: String::new(),
                metadata: None,
                outputs: Vec::new(),
                inputs: vec![first, second],
            }))));
            b0.add_instruction(instr(SsaOp::returns(None)));
            ssa.add_block(b0);
            ssa.recompute_uses();
            let log: EventLog<MockTarget> = EventLog::new();
            let method = 0u32;
            run_mock_pass_boundary(&mut ssa, "traps", |ssa| {
                ValueRangePropagationPass.run(
                    ssa,
                    &PassEnv::new(&method, &log, AnalysisContext::new(MACHINE))
                        .with_budget(WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 20)),
                ) == Ok(true)
            });
            ssa.blocks()
                .iter()
                .flat_map(|block| block.instructions())
                .filter(|instruction| matches!(instruction.op(), SsaOp::SystemOp(_)))
                .count()
        };
        assert_eq!(traps_left(Some(0), 0), 0);
        assert_eq!(traps_left(Some(0), 1), 1);
        assert_eq!(traps_left(None, 0), 1);
    }

    /// Overlap detection at the boundaries: adjacent, single-point, and
    /// negative ranges.
    #[test]
    fn ranges_overlap_edge_cases() {
        // Exactly adjacent
        let a = ValueRange::bounded(0, 5);
        let b = ValueRange::bounded(6, 10);
        assert!(
            !ranges_overlap(&a, &b),
            "adjacent ranges should not overlap"
        );

        // Single point overlapping
        let c = ValueRange::bounded(5, 5);
        let d = ValueRange::bounded(5, 10);
        assert!(
            ranges_overlap(&c, &d),
            "single point should overlap if same value"
        );

        // Negative ranges
        let e = ValueRange::bounded(-10, -1);
        let f = ValueRange::bounded(-5, 5);
        assert!(
            ranges_overlap(&e, &f),
            "negative ranges should overlap correctly"
        );

        // Non-overlapping negatives
        let g = ValueRange::bounded(-10, -5);
        let h = ValueRange::bounded(-4, 5);
        assert!(
            !ranges_overlap(&g, &h),
            "non-overlapping negatives should not overlap"
        );
    }

    /// A `Clt` whose left range is entirely above its right folds to `false`.
    #[test]
    fn try_simplify_clt_always_false() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::bounded(10, 20)),
            (v1, ValueRange::bounded(0, 5)),
        ]);
        let op: SsaOp<MockTarget> = SsaOp::Clt {
            dest,
            left: v0,
            right: v1,
            unsigned: false,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&op, &result, &no_variables()),
            Some((dest, false))
        );
    }

    /// A `Cgt` whose left range is entirely below its right folds to `false`.
    #[test]
    fn try_simplify_cgt_always_false() {
        let v0 = SsaVarId::from_index(0);
        let v1 = SsaVarId::from_index(1);
        let dest = SsaVarId::from_index(2);
        let result = make_result(vec![
            (v0, ValueRange::bounded(0, 5)),
            (v1, ValueRange::bounded(10, 20)),
        ]);
        let op: SsaOp<MockTarget> = SsaOp::Cgt {
            dest,
            left: v0,
            right: v1,
            unsigned: false,
            signaling: false,
        };
        assert_eq!(
            try_simplify_comparison(&op, &result, &no_variables()),
            Some((dest, false))
        );
    }

    /// A value resolved on a path is decided at its variable's width and
    /// signedness, not at the width of the `i64` it arrives in.
    ///
    /// `0x8000_0000` in a 32-bit register has its sign bit set, and `-1` in a
    /// signed register is the same 32 bits as `0xFFFF_FFFF` in an unsigned
    /// one. Read as plain `i64`s, the first looks non-negative and the second
    /// pair unequal.
    #[test]
    fn a_resolved_value_is_decided_at_its_operands_width() {
        let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(1, 4);
        let input = ssa.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::U32,
        );
        let high = ssa.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::U32,
        );
        let flags = ssa.create_variable(
            VariableOrigin::Local(1),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let signed =
            ssa.create_variable(VariableOrigin::Local(2), 0, DefSite::entry(), MockType::I32);
        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(instr(SsaOp::And {
            dest: high,
            left: input,
            right: input,
            flags: Some(flags),
        }));
        b0.add_instruction(instr(SsaOp::returns(None)));
        ssa.add_block(b0);
        ssa.recompute_uses();

        let values: FxHashMap<SsaVarId, i64> =
            [(high, 0x8000_0000), (input, 0xFFFF_FFFF), (signed, -1)]
                .into_iter()
                .collect();
        let mut known = |var: SsaVarId| {
            values
                .get(&var)
                .map(|value| (ValueRange::constant(*value), Congruence::exact(*value)))
        };

        let sign_test: SsaOp<MockTarget> = SsaOp::BranchFlags {
            flags,
            condition: FlagCondition::Negative,
            true_target: 1,
            false_target: 2,
        };
        assert_eq!(
            taken_target_known(&sign_test, &ssa, &mut known),
            Some(1),
            "bit 31 of a 32-bit result is its sign"
        );
        let equal: SsaOp<MockTarget> = SsaOp::BranchCmp {
            left: signed,
            right: input,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: 1,
            false_target: 2,
        };
        assert_eq!(
            taken_target_known(&equal, &ssa, &mut known),
            Some(1),
            "-1 and 0xFFFF_FFFF are the same 32 bits"
        );
    }

    /// **A select that clamps a value to a limit is bounded by the limit.**
    /// `(n <u 8191) ? n : 8191` is how a compiler spells `min(n, 8191)` over
    /// an unknown unsigned `n`: the arm that takes `n` takes it below 8191,
    /// so the select is `[0, 8191]`, one more `[1, 8192]`, and a mask of it
    /// with `0x3ff8` `[0, 8192]`. The control selects on a condition that
    /// compares something else, and the select stays unbounded.
    #[test]
    fn a_select_clamping_a_value_to_a_limit_is_bounded_by_it() {
        let clamped = |compares_the_arm: bool| {
            let mut ssa: SsaFunction<MockTarget> = SsaFunction::new(2, 8);
            let n = ssa.create_variable(
                VariableOrigin::Argument(0),
                0,
                DefSite::entry(),
                MockType::U32,
            );
            let other = ssa.create_variable(
                VariableOrigin::Argument(1),
                0,
                DefSite::entry(),
                MockType::U32,
            );
            let variable = |ssa: &mut SsaFunction<MockTarget>, idx: u16, at: usize, ty| {
                ssa.create_variable(
                    VariableOrigin::Local(idx),
                    0,
                    DefSite::instruction(0, at),
                    ty,
                )
            };
            let limit = variable(&mut ssa, 0, 0, MockType::U32);
            let below = variable(&mut ssa, 1, 1, MockType::I32);
            let select = variable(&mut ssa, 2, 2, MockType::U32);
            let one = variable(&mut ssa, 3, 3, MockType::U32);
            let more = variable(&mut ssa, 4, 4, MockType::U32);
            let mask = variable(&mut ssa, 5, 5, MockType::U32);
            let masked = variable(&mut ssa, 6, 6, MockType::U32);
            let mut b0 = SsaBlock::new(0);
            for op in [
                SsaOp::Const {
                    dest: limit,
                    value: ConstValue::U32(8191),
                },
                SsaOp::Clt {
                    dest: below,
                    left: if compares_the_arm { n } else { other },
                    right: limit,
                    unsigned: true,
                    signaling: false,
                },
                SsaOp::Select {
                    dest: select,
                    condition: below,
                    true_val: n,
                    false_val: limit,
                },
                SsaOp::Const {
                    dest: one,
                    value: ConstValue::U32(1),
                },
                SsaOp::Add {
                    dest: more,
                    left: select,
                    right: one,
                    flags: None,
                },
                SsaOp::Const {
                    dest: mask,
                    value: ConstValue::U32(0x3ff8),
                },
                SsaOp::And {
                    dest: masked,
                    left: more,
                    right: mask,
                    flags: None,
                },
                SsaOp::returns(Some(masked)),
            ] {
                b0.add_instruction(instr(op));
            }
            ssa.add_block(b0);
            ssa.recompute_uses();
            (
                bounds_of(&ssa, select),
                bounds_of(&ssa, more),
                bounds_of(&ssa, masked),
            )
        };
        assert_eq!(
            clamped(true),
            (Some((0, 8191)), Some((1, 8192)), Some((0, 8192)))
        );
        let (select, _, masked) = clamped(false);
        assert_ne!(select, Some((0, 8191)), "control");
        assert_eq!(masked, Some((0, 0x3ff8)), "control: the mask alone");
    }
}

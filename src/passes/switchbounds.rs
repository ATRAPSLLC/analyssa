//! Prunes unreachable switch cases using a proven bound on the dispatch value.
//!
//! Jump-table recovery reads the table optimistically: the entry count comes
//! from a syntactic guard when one is found nearby, and otherwise from however
//! many consecutive slots happen to land in a code section. Both over-collect,
//! so a recovered dispatch routinely carries cases the program can never reach.
//!
//! This pass removes them, using two facts that only exist together after the
//! foundational analyses landed:
//!
//! - **The index is bounded.** [`crate::analysis::ranges`] proves a range for
//!   the dispatch value, refined by the guards that dominate the dispatch - so
//!   a `cmp idx, N; ja default` above the table bounds it even though the
//!   whole-function range for that value is unconstrained.
//! - **Cases are keyed.** Each case names the selector value that takes it
//!   ([`SwitchCases`]), so a bound on the value names exactly which cases go.
//!   An index table (a jump table, a CIL `switch`) stays an index table: the
//!   indices past the upper bound go, and an index below the lower bound
//!   takes the default instead of leaving the table.
//!
//! # Soundness
//!
//! Every rewrite only ever *removes* successors, and only cases whose key,
//! read in the selector's window, lies outside the proven range. A case is
//! kept whenever anything is uncertain: an unconverged analysis or an
//! unbounded value leaves the dispatch untouched. The default successor is
//! never pruned - it is where a value matching no key goes.
//!
//! No new target is invented: this only narrows what the front end already
//! recovered.

use crate::{
    Result,
    analysis::{SsaCfg, decide::IntShape},
    ir::{SsaEditOptions, SsaFunction, SsaOp, SwitchCases},
    passes::ranges::{GuardedRanges, RangeFacts},
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::Target,
};

/// One dispatch to narrow, and the cases it should keep.
struct Prune {
    /// Block whose terminator is the dispatch.
    block: usize,
    /// The cases that survive.
    cases: SwitchCases,
}

/// Returns the dispatches whose case list a proven index bound shortens.
fn plan_prunes<T: Target>(ir: &SsaFunction<T>, facts: &RangeFacts) -> Vec<Prune> {
    // Nothing below is used outside the `Switch` arm, so a function with no
    // dispatch discards the CFG, the range facts and the dominator tree
    // wholesale. The range fixpoint is a full worklist dataflow with no cheap
    // early-out of its own when no earlier reader computed it, and this pass
    // runs for every lifted function - so on a corpus with few jump tables that
    // is most of its cost. An O(blocks) terminator scan first is semantically
    // identical and skips all three.
    if !(0..ir.block_count()).any(|index| {
        matches!(
            ir.block(index).and_then(|block| block.control_terminator()),
            Some(SsaOp::Switch { .. })
        )
    }) {
        return Vec::new();
    }

    // Dominance over the exception-aware view: a handler entry has no
    // terminator edge into it, so rooting at the entry block alone would leave
    // every guarded block undominated and the range facts unusable there.
    let cfg = SsaCfg::from_ssa(ir);
    let Ok(value_ranges) = facts.get(ir) else {
        // The analysis did not reach its fixpoint, so it proved nothing.
        return Vec::new();
    };
    let dominators = cfg.dominators();

    let mut plan = Vec::new();
    for block_idx in 0..ir.block_count() {
        let Some(block) = ir.block(block_idx) else {
            continue;
        };
        let Some(SsaOp::Switch {
            value,
            cases,
            default,
        }) = block.control_terminator()
        else {
            continue;
        };
        let range = value_ranges.range_at(ir, &dominators, *value, block_idx);
        // A case survives when its key, read as the selector reads it, lies
        // in the selector's proven range. Either bound prunes on its own: a
        // guard like `ja default` above a jump table bounds the index from
        // above even though its lower bound is unknown, which is the common
        // shape, since the index usually arrives as an argument or a load.
        let (low, high) = (range.min(), range.max());
        if low.is_none() && high.is_none() {
            continue;
        }
        let shape = IntShape::of_var(ir, *value);
        let reading = |key: i64| match shape {
            Some(shape) => shape.read(key),
            None => key,
        };
        let reachable = |key: i64| {
            let key = reading(key);
            low.is_none_or(|low| key >= low) && high.is_none_or(|high| key <= high)
        };
        let mut kept = cases.clone();
        if cases.as_indexed().is_some() {
            // An index table stays one, as the producers that read it back (a
            // CIL `switch`, a jump table) need: it ends at the last reachable
            // index, and an index below the bound takes the default, which
            // loses no edge the program can take.
            let last = cases.keys().filter(|key| reachable(*key)).last();
            kept.retain(|key, _| last.is_some_and(|last| key <= last));
            let keys: Vec<i64> = kept.keys().collect();
            for (key, target) in keys.into_iter().zip(kept.targets_mut()) {
                if !reachable(key) {
                    *target = *default;
                }
            }
        } else {
            kept.retain(|key, _| reachable(key));
        }
        if kept != *cases {
            plan.push(Prune {
                block: block_idx,
                cases: kept,
            });
        }
    }
    plan
}

/// Rewrites each planned dispatch, pruning the phi operands of the successors
/// that lose their edge.
fn apply_prunes<T: Target>(
    ir: &mut SsaFunction<T>,
    env: &PassEnv<'_, T>,
    plan: Vec<Prune>,
) -> bool {
    let outcome = env.edit(ir, SsaEditOptions::new(), |editor| {
        let mut pruned = false;
        for prune in plan {
            let Some(block) = editor.function().block(prune.block) else {
                continue;
            };
            let Some(SsaOp::Switch { value, default, .. }) = block.control_terminator() else {
                continue;
            };
            let folded = SsaOp::Switch {
                value: *value,
                cases: prune.cases,
                default: *default,
            };
            editor.fold_terminator_pruning_phis(prune.block, folded)?;
            pruned = true;
        }
        Ok(pruned)
    });
    env.settle(outcome, "switch cases pruned", false)
}

/// Pass that prunes switch cases a proven index bound rules out.
///
/// A pruned
/// case can leave its target unreachable and its phi operands gone, which is
/// work for the structural and value passes; scheduling it inside the fixpoint
/// is what lets them do that work before the function is called normalized.
///
/// # Modification scope
///
/// [`ModificationScope::CfgModifying`] - removes switch successors and the
/// phi operands of the blocks that lose their edge.
#[derive(Debug, Default, Clone, Copy)]
pub struct SwitchBoundsPass;

impl SwitchBoundsPass {
    /// Creates a new switch-bounds pass.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl<T> FunctionPass<T> for SwitchBoundsPass
where
    T: Target,
    T::MethodRef: Send + Sync,
{
    /// Returns this pass's unique short name for logging.
    fn name(&self) -> &'static str {
        "switch-bounds"
    }

    /// Returns this pass's human-readable description.
    fn description(&self) -> &'static str {
        "Prune switch cases a proven index bound rules out"
    }

    /// Returns the IR scope this pass may modify.
    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::CfgModifying
    }

    /// Reports whether this pass leaves the SSA form intact for the next pass.
    fn repairs_ssa(&self) -> bool {
        true
    }

    /// Prunes switch cases a proven index bound rules out.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function to rewrite in place.
    /// * `env` - The pass environment: where events are recorded, naming the
    ///   method, and the context, budget and range facts the pass reads.
    ///
    /// # Returns
    ///
    /// `true` when at least one case was removed; `false` means nothing was
    /// edited.
    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let facts = env.ranges();
        let plan = plan_prunes(ssa, facts);
        if plan.is_empty() {
            return Ok(false);
        }
        Ok(apply_prunes(ssa, env, plan))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::context::AnalysisContext,
        events::NullListener,
        ir::{
            ConstValue, SsaBlock, SsaInstruction,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MACHINE, MockTarget, MockType},
    };

    /// Builds a guarded dispatch whose recovered table over-collected:
    ///
    /// ```text
    /// b0: limit = 2; c = idx > limit; branch c ? b1 : b2
    /// b1: return                          (out-of-range default)
    /// b2: switch idx -> [b3, b4, b5, b6]  (only 0..=2 are reachable)
    /// b3..b6: return
    /// ```
    ///
    /// `idx` is a function-entry live-in with no defining instruction, so
    /// nothing in the body constrains it and only the guard bounds it, and
    /// only on the path through `b2`.
    fn guarded_dispatch(case_count: usize) -> SsaFunction<MockTarget> {
        let targets: Vec<usize> = (0..case_count).map(|case| case.saturating_add(3)).collect();
        dispatch(SwitchCases::dense(targets), true, 2)
    }

    /// Builds the dispatch of [`guarded_dispatch`] over `cases`, guarded by
    /// `idx > limit` (`greater`) or `idx < limit`, whose true arm is the
    /// default. Case bodies are blocks 3 onwards, one per case.
    fn dispatch(cases: SwitchCases, greater: bool, limit: i32) -> SsaFunction<MockTarget> {
        let case_count = cases.len();
        let mut ir = SsaFunction::<MockTarget>::with_capacity(0, 0, 8, 16);
        let idx = ir.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::I32,
        );
        let limit_var = ir.create_variable(
            VariableOrigin::Local(0),
            0,
            DefSite::instruction(0, 0),
            MockType::I32,
        );
        let condition = ir.create_variable(
            VariableOrigin::Local(1),
            0,
            DefSite::instruction(0, 1),
            MockType::I1,
        );

        let mut b0 = SsaBlock::with_capacity(0, 0, 3);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Const {
            dest: limit_var,
            value: ConstValue::I32(limit),
        }));
        b0.add_instruction(SsaInstruction::synthetic(if greater {
            SsaOp::Cgt {
                dest: condition,
                left: idx,
                right: limit_var,
                unsigned: false,
                signaling: false,
            }
        } else {
            SsaOp::Clt {
                dest: condition,
                left: idx,
                right: limit_var,
                unsigned: false,
                signaling: false,
            }
        }));
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Branch {
            condition,
            true_target: 1,
            false_target: 2,
        }));
        ir.add_block(b0);

        let mut b1 = SsaBlock::with_capacity(1, 0, 1);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ir.add_block(b1);

        let mut b2 = SsaBlock::with_capacity(2, 0, 1);
        b2.add_instruction(SsaInstruction::synthetic(SsaOp::Switch {
            value: idx,
            cases,
            default: 1,
        }));
        ir.add_block(b2);

        for case in 0..case_count {
            let mut body = SsaBlock::with_capacity(case.saturating_add(3), 0, 1);
            body.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
            ir.add_block(body);
        }

        ir.recompute_uses();
        ir
    }

    /// Returns the dispatch's surviving case targets.
    fn case_targets(ir: &SsaFunction<MockTarget>) -> Vec<usize> {
        ir.block(2)
            .and_then(|block| block.control_terminator())
            .and_then(|op| match op {
                SsaOp::Switch { cases, .. } => Some(cases.targets().collect()),
                _ => None,
            })
            .unwrap_or_default()
    }

    /// A dominating `idx > 2` guard proves cases 3 and beyond unreachable, so
    /// an over-collected table is narrowed to the cases the program can enter.
    #[test]
    fn a_proven_index_bound_prunes_over_collected_cases() {
        let mut ir = guarded_dispatch(6);
        assert_eq!(case_targets(&ir).len(), 6, "table starts over-collected");

        let changed = SwitchBoundsPass.run(
            &mut ir,
            &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
        ) == Ok(true);

        assert!(changed, "the guard bounds the index at 2");
        assert_eq!(
            case_targets(&ir),
            vec![3, 4, 5],
            "cases 0..=2 survive, in table order"
        );
        assert_eq!(ir.validate(), Ok(()));
    }

    /// With no guard above it, nothing bounds the index and every case stays.
    ///
    /// The negative that proves the pruning is driven by the proof rather than
    /// by the table simply being long: this fixture has the same over-collected
    /// six-case table as the positive, minus the guard.
    #[test]
    fn an_unguarded_dispatch_keeps_every_case() {
        let mut ir = guarded_dispatch(6);
        // Replace the guard with an unconditional jump into the dispatch, so
        // the index reaches it unconstrained.
        if let Some(last) = ir
            .block_mut(0)
            .and_then(|block| block.instructions_mut().last_mut())
        {
            *last = SsaInstruction::synthetic(SsaOp::Jump { target: 2 });
        }
        ir.recompute_uses();

        let changed = SwitchBoundsPass.run(
            &mut ir,
            &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
        ) == Ok(true);
        assert!(!changed, "an unbounded index rules out no case");
        assert_eq!(case_targets(&ir).len(), 6);
    }

    /// The keys of a keyed table, read as the selector reads them, are pruned
    /// by either bound: `idx > 2` keeps the negative keys and drops 50, and
    /// `idx < 0` drops every key below zero.
    #[test]
    fn a_proven_bound_prunes_keyed_cases_on_either_side() {
        let keyed = || {
            SwitchCases::keyed(vec![(-100, 3), (-1, 4), (0, 5), (2, 6), (50, 7)])
                .expect("distinct keys")
        };
        let env = || PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));
        let keys = |ir: &SsaFunction<MockTarget>| {
            ir.block(2)
                .and_then(|block| block.control_terminator())
                .and_then(|op| match op {
                    SsaOp::Switch { cases, .. } => Some(cases.keys().collect::<Vec<_>>()),
                    _ => None,
                })
                .unwrap_or_default()
        };

        let mut above = dispatch(keyed(), true, 2);
        assert_eq!(SwitchBoundsPass.run(&mut above, &env()), Ok(true));
        assert_eq!(keys(&above), vec![-100, -1, 0, 2]);
        assert_eq!(above.validate(), Ok(()));

        let mut below = dispatch(keyed(), false, 0);
        assert_eq!(SwitchBoundsPass.run(&mut below, &env()), Ok(true));
        assert_eq!(keys(&below), vec![0, 2, 50]);
        assert_eq!(below.validate(), Ok(()));
    }

    /// An index table stays an index table under a lower bound: `idx < 2`
    /// sends indices 0 and 1 to the default, which they reach anyway, rather
    /// than turning the table into one keyed from 2.
    #[test]
    fn a_lower_bound_keeps_an_index_table_indexed() {
        let mut ir = dispatch(SwitchCases::dense(vec![3, 4, 5, 6]), false, 2);
        let changed = SwitchBoundsPass.run(
            &mut ir,
            &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
        ) == Ok(true);
        assert!(changed, "the guard bounds the index below");
        let indexed = ir
            .block(2)
            .and_then(|block| block.control_terminator())
            .and_then(|op| match op {
                SsaOp::Switch { cases, .. } => cases.as_indexed().map(<[usize]>::to_vec),
                _ => None,
            });
        assert_eq!(indexed, Some(vec![1, 1, 5, 6]));
        assert_eq!(ir.validate(), Ok(()));
    }

    /// A table already matching the proven bound is left alone - the pass only
    /// ever removes cases the range excludes.
    #[test]
    fn an_exactly_bounded_table_is_untouched() {
        let mut ir = guarded_dispatch(3);
        let changed = SwitchBoundsPass.run(
            &mut ir,
            &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
        ) == Ok(true);

        assert!(!changed, "nothing to prune");
        assert_eq!(case_targets(&ir), vec![3, 4, 5]);
        assert_eq!(ir.validate(), Ok(()));
    }
}

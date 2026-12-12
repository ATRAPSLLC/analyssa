//! Control-flow unflattening pass.
//!
//! Recovers structured control flow from control-flow flattening (CFF), where
//! original branches and loops have been lowered into a state machine driven by
//! a central switch dispatcher.
//!
//! # Algorithm
//!
//! 1. **Detection** ([`CffDetector`]): Identifies switch-based dispatchers via
//!    structural graph analysis (dominance, predecessor count, transitive
//!    back-edge reachability, method coverage, and phi-backed integer state
//!    variables).
//! 2. **Resolution**: Reads the state arriving along each edge directly from
//!    the SSA phi graph (and propagates concrete states through state-dependent
//!    encodings), optionally folding pure helper callees via [`SsaStore`].
//! 3. **Rewiring**: Redirects resolved edges past the dispatcher and repairs
//!    all disturbed values inside one verified [`PassEnv::edit`] session.
//!
//! # Partial Safety
//!
//! Any edge whose state cannot be resolved stays routed through the dispatcher,
//! and any edit session rejected by value reconstruction or SSA verification is
//! rolled back and recorded via [`PassEnv::declined`], leaving the function
//! flattened rather than corrupted.

mod detection;
mod dispatcher;
mod resolve;
mod rewire;
mod statevar;

use std::collections::BTreeSet;

pub use self::{
    detection::{
        CffDetector, CffPattern, DetectionWeights, EntryCondition, EntryPoint, UnflattenConfig,
    },
    dispatcher::{Dispatcher, DispatcherInfo, StateTransform},
    resolve::{ResolutionStats, UnresolvedReasons},
    statevar::{IndexPattern, Location, StateVarRef, StateVariable},
};
use crate::{
    Result,
    host::SsaStore,
    ir::function::SsaFunction,
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::Target,
};

/// Control-flow flattening reconstruction pass.
///
/// Detects switch-based flattening dispatchers according to [`UnflattenConfig`]
/// and rewires their resolved edges directly to their targets. Hosts that run
/// detection in an earlier phase can also call
/// [`Self::run_with_dispatchers`] with pre-detected, refreshed dispatchers.
#[derive(Debug, Clone, Default)]
pub struct UnflatteningPass {
    /// Detection thresholds and scoring weights.
    config: UnflattenConfig,
}

impl UnflatteningPass {
    /// Creates an unflattening pass with default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an unflattening pass with the given detection configuration.
    ///
    /// # Arguments
    ///
    /// * `config` - Detection thresholds and confidence scoring weights.
    #[must_use]
    pub fn with_config(config: UnflattenConfig) -> Self {
        Self { config }
    }

    /// Returns the pass's detection configuration.
    #[must_use]
    pub const fn config(&self) -> &UnflattenConfig {
        &self.config
    }

    /// Rewires `ssa` using pre-detected `dispatchers` under `env`.
    ///
    /// Resolves every dispatcher's edges against the unmodified function
    /// (folding pure helper callees via `env.world()` when available), merges
    /// across dispatchers dropping conflicts, and applies all replayable
    /// rewires atomically in one verified edit session.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function to unflatten in place.
    /// * `dispatchers` - Dispatchers already refreshed against `ssa`.
    /// * `env` - Pass environment supplying machine semantics, peer SSA,
    ///   events, and interrupt status.
    ///
    /// # Returns
    ///
    /// `Ok(true)` if at least one dispatcher edge was rewired, `Ok(false)` if
    /// no edges resolved or the edit session was declined.
    ///
    /// # Errors
    ///
    /// Returns an error only on unexpected internal failures; a declined edit
    /// session is recorded via [`PassEnv::declined`] and returns `Ok(false)`.
    pub fn run_with_dispatchers<T: Target>(
        ssa: &mut SsaFunction<T>,
        dispatchers: &[Dispatcher],
        env: &PassEnv<'_, T>,
    ) -> Result<bool> {
        if dispatchers.is_empty() {
            return Ok(false);
        }

        let machine = env.context().machine();
        let interrupt = env.context().interrupt();
        let callees: Option<&dyn SsaStore<T>> = env.world().map(|host| host as &dyn SsaStore<T>);

        let mut per_dispatcher: Vec<Vec<resolve::Rewire>> = Vec::with_capacity(dispatchers.len());
        for d in dispatchers {
            if interrupt.interrupted() {
                return Ok(false);
            }
            let (rewires, stats) =
                resolve::resolve_dispatch_edges(ssa, d, machine, callees, Some(interrupt));
            log::debug!(
                "CFF resolve b{}: {} edge(s) resolved, {} unresolved, {} conflicting \
                 (table {} incl. {} overflow)",
                d.block,
                stats.resolved,
                stats.unresolved,
                stats.conflicts,
                stats.table_size,
                stats.overflow_entries
            );
            if stats.unresolved > 0 {
                log::debug!(
                    "CFF reasons b{}: no_target={} not_constant={} impure_chain={}",
                    d.block,
                    stats.reasons.no_target,
                    stats.reasons.not_constant,
                    stats.reasons.impure_chain
                );
            }
            per_dispatcher.push(rewires);
        }
        if interrupt.interrupted() {
            return Ok(false);
        }

        let (rewires, conflicts) = resolve::merge_rewires(per_dispatcher);
        if conflicts > 0 {
            log::debug!("CFF resolve: {conflicts} edge(s) dropped across dispatchers");
        }
        if rewires.is_empty() {
            return Ok(false);
        }

        let dispatcher_blocks: BTreeSet<usize> = dispatchers.iter().map(|d| d.block).collect();
        let applied = env.settle(
            rewire::apply_rewires(ssa, &rewires, &dispatcher_blocks, env),
            "cff-unflattening",
            0,
        );
        if applied == 0 {
            return Ok(false);
        }
        log::debug!("CFF: rewired {applied} edge(s) past the dispatcher");
        Ok(true)
    }
}

impl<T: Target> FunctionPass<T> for UnflatteningPass {
    fn name(&self) -> &'static str {
        "cff-unflattening"
    }

    fn description(&self) -> &'static str {
        "Recovers original control flow from flattened state machine patterns"
    }

    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::CfgModifying
    }

    fn repairs_ssa(&self) -> bool {
        true
    }

    fn reads_peer_ssa(&self) -> bool {
        true
    }

    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let mut detector = CffDetector::with_config(ssa, env.context().machine(), &self.config);
        let dispatchers = detector.detect_dispatchers();
        Self::run_with_dispatchers(ssa, &dispatchers, env)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::context::AnalysisContext,
        events::{EventKind, EventLog, NullListener},
        ir::{
            block::SsaBlock,
            instruction::SsaInstruction,
            ops::{CmpKind, SsaOp, SwitchCases},
            phi::{PhiNode, PhiOperand},
            value::ConstValue,
            variable::{DefSite, SsaVarId, VariableOrigin},
        },
        scheduling::PassEnv,
        testing::{Differential, MACHINE, MockTarget, MockType},
    };

    fn create_dispatcher_ssa() -> (SsaFunction<MockTarget>, Dispatcher) {
        let mut ssa = SsaFunction::new(0, 1);
        let state_var =
            ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(1), MockType::I32);
        let switch_var = ssa.create_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(1, 0),
            MockType::I32,
        );

        let mut b0 = SsaBlock::new(0);
        b0.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
        ssa.add_block(b0);

        let mut b1 = SsaBlock::new(1);
        let mut phi = PhiNode::new(state_var, VariableOrigin::Local(0));
        phi.add_operand(PhiOperand::new(state_var, 0));
        b1.add_phi(phi);
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::Copy {
            dest: switch_var,
            src: state_var,
        }));
        b1.add_instruction(SsaInstruction::synthetic(SsaOp::Switch {
            value: switch_var,
            cases: SwitchCases::dense(vec![2, 3]),
            default: 4,
        }));
        ssa.add_block(b1);

        for i in 2..=3 {
            let mut b = SsaBlock::new(i);
            b.add_instruction(SsaInstruction::synthetic(SsaOp::Jump { target: 1 }));
            ssa.add_block(b);
        }

        let mut b4 = SsaBlock::new(4);
        b4.add_instruction(SsaInstruction::synthetic(SsaOp::returns(None)));
        ssa.add_block(b4);
        ssa.recompute_uses();

        let dispatcher = Dispatcher::new(1, switch_var, SwitchCases::dense(vec![2, 3]), 4)
            .with_state_phi(state_var)
            .with_confidence(1.0);

        (ssa, dispatcher)
    }

    #[test]
    fn test_detect_dispatcher_finds_switch_with_back_edge() {
        let (ssa, _) = create_dispatcher_ssa();
        let mut detector = CffDetector::new(&ssa, MACHINE);
        let detected = detector.detect_best();

        assert!(detected.is_some());
        assert_eq!(detected.unwrap().block, 1);
    }

    /// A flattened function whose case updates `lower` and branches to select
    /// the next case; the branches meet at a merge that decodes the next state
    /// and jumps to the dispatcher, and the next cases read `lower`.
    fn skipped_merge_cff(merged: bool) -> (SsaFunction<MockTarget>, Dispatcher) {
        let mut ssa = SsaFunction::new(1, 1);
        for id in 0..9 {
            ssa.add_block(SsaBlock::new(id));
        }
        let var = |ssa: &mut SsaFunction<MockTarget>, origin, site| {
            ssa.create_variable(origin, 0, site, MockType::I32)
        };
        let argument = var(&mut ssa, VariableOrigin::Argument(0), DefSite::entry());
        let local = VariableOrigin::Local(0);
        let temp = VariableOrigin::Phi;
        let lower = var(&mut ssa, local, DefSite::instruction(0, 0));
        let state = var(&mut ssa, temp, DefSite::instruction(0, 1));
        let lower_merged = var(&mut ssa, local, DefSite::phi(1));
        let state_merged = var(&mut ssa, temp, DefSite::phi(1));
        let one = var(&mut ssa, temp, DefSite::instruction(3, 0));
        let computed = var(&mut ssa, temp, DefSite::instruction(3, 1));
        let five = var(&mut ssa, temp, DefSite::instruction(3, 2));
        let small = var(&mut ssa, temp, DefSite::instruction(4, 0));
        let big = var(&mut ssa, temp, DefSite::instruction(5, 0));
        let encoded = var(&mut ssa, temp, DefSite::phi(6));
        let key = var(&mut ssa, temp, DefSite::instruction(6, 0));
        let next = var(&mut ssa, temp, DefSite::instruction(6, 1));
        let hundred = var(&mut ssa, temp, DefSite::instruction(8, 0));
        let sum = var(&mut ssa, temp, DefSite::instruction(8, 1));
        let minus_one = var(&mut ssa, temp, DefSite::instruction(2, 0));
        ssa.set_rename_group(argument, 0);
        for local_version in [lower, lower_merged] {
            ssa.set_rename_group(local_version, 1);
        }

        let constant = |dest, value| SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        };
        let plus = |dest, left, right| SsaOp::Add {
            dest,
            left,
            right,
            flags: None,
        };
        let fill = |ssa: &mut SsaFunction<MockTarget>, id: usize, ops: Vec<SsaOp<MockTarget>>| {
            if let Some(block) = ssa.block_mut(id) {
                for op in ops {
                    block.add_instruction(SsaInstruction::synthetic(op));
                }
            }
        };
        let phi = |result, origin, operands: &[(SsaVarId, usize)]| {
            let mut phi = PhiNode::new(result, origin);
            for &(value, predecessor) in operands {
                phi.add_operand(PhiOperand::new(value, predecessor));
            }
            phi
        };

        fill(
            &mut ssa,
            0,
            vec![
                constant(lower, 0),
                constant(state, 0),
                SsaOp::Jump { target: 1 },
            ],
        );
        fill(
            &mut ssa,
            1,
            vec![SsaOp::Switch {
                value: state_merged,
                cases: SwitchCases::dense(vec![3, 7, 8]),
                default: 2,
            }],
        );
        fill(
            &mut ssa,
            2,
            vec![constant(minus_one, -1), SsaOp::returns(Some(minus_one))],
        );
        fill(
            &mut ssa,
            3,
            vec![
                constant(one, 1),
                plus(computed, argument, one),
                constant(five, 5),
                SsaOp::BranchCmp {
                    left: computed,
                    right: five,
                    cmp: CmpKind::Gt,
                    unsigned: false,
                    true_target: 5,
                    false_target: 4,
                },
            ],
        );
        let update = if merged {
            let joined = var(&mut ssa, temp, DefSite::phi(6));
            let (two, three) = (
                var(&mut ssa, temp, DefSite::instruction(4, 1)),
                var(&mut ssa, temp, DefSite::instruction(5, 1)),
            );
            let (in_small, in_big) = (
                var(&mut ssa, temp, DefSite::instruction(4, 2)),
                var(&mut ssa, temp, DefSite::instruction(5, 2)),
            );
            fill(
                &mut ssa,
                4,
                vec![
                    constant(small, 1 ^ 7),
                    constant(two, 2),
                    plus(in_small, argument, two),
                    SsaOp::Jump { target: 6 },
                ],
            );
            fill(
                &mut ssa,
                5,
                vec![
                    constant(big, 2 ^ 7),
                    constant(three, 3),
                    plus(in_big, argument, three),
                    SsaOp::Jump { target: 6 },
                ],
            );
            if let Some(block) = ssa.block_mut(6) {
                block.add_phi(phi(joined, temp, &[(in_small, 4), (in_big, 5)]));
            }
            joined
        } else {
            fill(
                &mut ssa,
                4,
                vec![constant(small, 1 ^ 7), SsaOp::Jump { target: 6 }],
            );
            fill(
                &mut ssa,
                5,
                vec![constant(big, 2 ^ 7), SsaOp::Jump { target: 6 }],
            );
            computed
        };
        fill(
            &mut ssa,
            6,
            vec![
                constant(key, 7),
                SsaOp::Xor {
                    dest: next,
                    left: encoded,
                    right: key,
                    flags: None,
                },
                SsaOp::Jump { target: 1 },
            ],
        );
        fill(&mut ssa, 7, vec![SsaOp::returns(Some(lower_merged))]);
        fill(
            &mut ssa,
            8,
            vec![
                constant(hundred, 100),
                plus(sum, lower_merged, hundred),
                SsaOp::returns(Some(sum)),
            ],
        );
        if let Some(block) = ssa.block_mut(1) {
            block.add_phi(phi(lower_merged, local, &[(lower, 0), (update, 6)]));
            block.add_phi(phi(state_merged, temp, &[(state, 0), (next, 6)]));
        }
        if let Some(block) = ssa.block_mut(6) {
            block.add_phi(phi(encoded, temp, &[(small, 4), (big, 5)]));
        }
        ssa.recompute_uses();
        let dispatcher = Dispatcher::new(1, state_merged, SwitchCases::dense(vec![3, 7, 8]), 2)
            .with_state_phi(state_merged);
        (ssa, dispatcher)
    }

    /// `B0` enters the dispatcher with `x = a`, `y = 10`, `z = 5` and state 0;
    /// case `B3` swaps `x` and `y` through the dispatcher's phis and moves to
    /// state 1; case `B4` returns `x - y + z`.
    fn swapping_cff() -> (SsaFunction<MockTarget>, Dispatcher) {
        let mut ssa = SsaFunction::new(1, 3);
        for id in 0..5 {
            ssa.add_block(SsaBlock::new(id));
        }
        let var = |ssa: &mut SsaFunction<MockTarget>, origin, site| {
            ssa.create_variable(origin, 0, site, MockType::I32)
        };
        let temp = VariableOrigin::Phi;
        let argument = var(&mut ssa, VariableOrigin::Argument(0), DefSite::entry());
        let ten = var(&mut ssa, temp, DefSite::instruction(0, 0));
        let five = var(&mut ssa, temp, DefSite::instruction(0, 1));
        let zero = var(&mut ssa, temp, DefSite::instruction(0, 2));
        let x = var(&mut ssa, VariableOrigin::Local(0), DefSite::phi(1));
        let y = var(&mut ssa, VariableOrigin::Local(1), DefSite::phi(1));
        let z = var(&mut ssa, VariableOrigin::Local(2), DefSite::phi(1));
        let state = var(&mut ssa, temp, DefSite::phi(1));
        let minus_one = var(&mut ssa, temp, DefSite::instruction(2, 0));
        let one = var(&mut ssa, temp, DefSite::instruction(3, 0));
        let difference = var(&mut ssa, temp, DefSite::instruction(4, 0));
        let result = var(&mut ssa, temp, DefSite::instruction(4, 1));

        let constant = |dest, value| SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        };
        let fill = |ssa: &mut SsaFunction<MockTarget>, id: usize, ops: Vec<SsaOp<MockTarget>>| {
            if let Some(block) = ssa.block_mut(id) {
                for op in ops {
                    block.add_instruction(SsaInstruction::synthetic(op));
                }
            }
        };
        fill(
            &mut ssa,
            0,
            vec![
                constant(ten, 10),
                constant(five, 5),
                constant(zero, 0),
                SsaOp::Jump { target: 1 },
            ],
        );
        fill(
            &mut ssa,
            1,
            vec![SsaOp::Switch {
                value: state,
                cases: SwitchCases::dense(vec![3, 4]),
                default: 2,
            }],
        );
        fill(
            &mut ssa,
            2,
            vec![constant(minus_one, -1), SsaOp::returns(Some(minus_one))],
        );
        fill(
            &mut ssa,
            3,
            vec![constant(one, 1), SsaOp::Jump { target: 1 }],
        );
        fill(
            &mut ssa,
            4,
            vec![
                SsaOp::Sub {
                    dest: difference,
                    left: x,
                    right: y,
                    flags: None,
                },
                SsaOp::Add {
                    dest: result,
                    left: difference,
                    right: z,
                    flags: None,
                },
                SsaOp::returns(Some(result)),
            ],
        );
        if let Some(block) = ssa.block_mut(1) {
            for (result, origin, entry, round) in [
                (x, VariableOrigin::Local(0), argument, y),
                (y, VariableOrigin::Local(1), ten, x),
                (z, VariableOrigin::Local(2), five, z),
                (state, temp, zero, one),
            ] {
                let mut phi = PhiNode::new(result, origin);
                phi.add_operand(PhiOperand::new(entry, 0));
                phi.add_operand(PhiOperand::new(round, 3));
                block.add_phi(phi);
            }
        }
        ssa.recompute_uses();
        let dispatcher =
            Dispatcher::new(1, state, SwitchCases::dense(vec![3, 4]), 2).with_state_phi(state);
        (ssa, dispatcher)
    }

    /// Dispatcher decoding `d = s rem.un 7` in its body where case `B3` reads
    /// `d` only to compute the next state. With `slot_write`, `B3` also writes
    /// an address-taken local slot read via `LoadLocal` in `B4`.
    fn decoded_state_cff(slot_write: bool) -> (SsaFunction<MockTarget>, Dispatcher) {
        let mut ssa = SsaFunction::new(0, 3);
        for id in 0..5 {
            ssa.add_block(SsaBlock::new(id));
        }
        let var = |ssa: &mut SsaFunction<MockTarget>, origin, site| {
            ssa.create_variable(origin, 0, site, MockType::I32)
        };
        let temp = VariableOrigin::Phi;
        let zero = var(&mut ssa, temp, DefSite::instruction(0, 0));
        let seven = var(&mut ssa, temp, DefSite::instruction(0, 1));
        let address = slot_write.then(|| var(&mut ssa, temp, DefSite::instruction(0, 2)));
        let state = var(&mut ssa, temp, DefSite::phi(1));
        let decoded = var(&mut ssa, temp, DefSite::instruction(1, 0));
        let minus_one = var(&mut ssa, temp, DefSite::instruction(2, 0));
        let one = var(&mut ssa, temp, DefSite::instruction(3, 0));
        let next = var(&mut ssa, temp, DefSite::instruction(3, 1));
        let flag = slot_write.then(|| {
            var(
                &mut ssa,
                VariableOrigin::Local(2),
                DefSite::instruction(3, 2),
            )
        });
        let answer = var(&mut ssa, temp, DefSite::instruction(4, 0));

        let constant = |dest, value| SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        };
        let fill = |ssa: &mut SsaFunction<MockTarget>, id: usize, ops: Vec<SsaOp<MockTarget>>| {
            if let Some(block) = ssa.block_mut(id) {
                for op in ops {
                    block.add_instruction(SsaInstruction::synthetic(op));
                }
            }
        };
        let mut entry = vec![constant(zero, 0), constant(seven, 7)];
        if let Some(address) = address {
            entry.push(SsaOp::LoadLocalAddr {
                dest: address,
                local_index: 2,
            });
        }
        entry.push(SsaOp::Jump { target: 1 });
        fill(&mut ssa, 0, entry);
        fill(
            &mut ssa,
            1,
            vec![
                SsaOp::Rem {
                    dest: decoded,
                    left: state,
                    right: seven,
                    unsigned: true,
                    flags: None,
                },
                SsaOp::Switch {
                    value: decoded,
                    cases: SwitchCases::dense(vec![3, 4]),
                    default: 2,
                },
            ],
        );
        fill(
            &mut ssa,
            2,
            vec![constant(minus_one, -1), SsaOp::returns(Some(minus_one))],
        );
        let mut case = vec![
            constant(one, 1),
            SsaOp::Add {
                dest: next,
                left: decoded,
                right: one,
                flags: None,
            },
        ];
        if let Some(flag) = flag {
            case.push(constant(flag, 9));
        }
        case.push(SsaOp::Jump { target: 1 });
        fill(&mut ssa, 3, case);
        let last = if slot_write {
            vec![
                SsaOp::LoadLocal {
                    dest: answer,
                    local_index: 2,
                },
                SsaOp::returns(Some(answer)),
            ]
        } else {
            vec![constant(answer, 42), SsaOp::returns(Some(answer))]
        };
        fill(&mut ssa, 4, last);
        if let Some(block) = ssa.block_mut(1) {
            let mut phi = PhiNode::new(state, temp);
            phi.add_operand(PhiOperand::new(zero, 0));
            phi.add_operand(PhiOperand::new(next, 3));
            block.add_phi(phi);
        }
        ssa.recompute_uses();
        let dispatcher =
            Dispatcher::new(1, decoded, SwitchCases::dense(vec![3, 4]), 2).with_state_phi(state);
        (ssa, dispatcher)
    }

    #[test]
    fn a_decoded_state_only_the_next_state_reads_is_not_replayed() {
        let (ssa, dispatcher) = decoded_state_cff(false);
        let mut unflattened = ssa.clone();
        let log = EventLog::<MockTarget>::new();
        let env = PassEnv::new(&0u32, &log, AnalysisContext::new(MACHINE));

        let changed = UnflatteningPass::run_with_dispatchers(&mut unflattened, &[dispatcher], &env)
            .expect("the dispatch resolves");
        assert!(changed);
        assert!(log.has(EventKind::ControlFlowRestructured));
        assert!(
            unflattened
                .blocks()
                .iter()
                .all(|block| !matches!(block.last_op(), Some(SsaOp::Switch { .. }))),
            "the dispatcher is gone:\n{unflattened}"
        );
        let verdict = Differential::new(MACHINE).compare(&ssa, &unflattened);
        assert!(
            verdict.agrees() && verdict.decided > 0,
            "{verdict:?}\n{unflattened}"
        );
    }

    #[test]
    fn a_cases_write_to_a_slot_read_as_storage_survives() {
        let (ssa, dispatcher) = decoded_state_cff(true);
        let mut unflattened = ssa.clone();
        let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));

        let changed = UnflatteningPass::run_with_dispatchers(&mut unflattened, &[dispatcher], &env)
            .expect("the dispatch resolves");
        assert!(changed);
        let writes = unflattened
            .iter_instructions()
            .filter(|(_, _, instr)| {
                matches!(
                    instr.op(),
                    SsaOp::Const {
                        value: ConstValue::I32(9),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(writes, 1, "the write to local 2 stays\n{unflattened}");
        assert!(
            unflattened
                .blocks()
                .iter()
                .all(|block| !matches!(block.last_op(), Some(SsaOp::Switch { .. }))),
            "the dispatcher is gone:\n{unflattened}"
        );
    }

    #[test]
    fn a_swap_through_the_dispatcher_stays_a_swap() {
        let (ssa, dispatcher) = swapping_cff();
        let mut unflattened = ssa.clone();
        let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));

        let changed = UnflatteningPass::run_with_dispatchers(&mut unflattened, &[dispatcher], &env)
            .expect("the dispatch resolves");
        assert!(changed);
        assert!(
            unflattened
                .blocks()
                .iter()
                .all(|block| !matches!(block.last_op(), Some(SsaOp::Switch { .. }))),
            "the dispatcher is gone:\n{unflattened}"
        );
        let verdict = Differential::new(MACHINE).compare(&ssa, &unflattened);
        assert!(
            verdict.agrees() && verdict.decided > 0,
            "{verdict:?}\n{unflattened}"
        );
    }

    #[test]
    fn a_value_updated_on_a_skipped_merge_reaches_the_next_case() {
        for merged in [false, true] {
            let (ssa, dispatcher) = skipped_merge_cff(merged);
            let mut unflattened = ssa.clone();
            let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));

            let changed =
                UnflatteningPass::run_with_dispatchers(&mut unflattened, &[dispatcher], &env)
                    .expect("the dispatch resolves");
            assert!(changed);
            assert!(
                unflattened
                    .blocks()
                    .iter()
                    .all(|block| !matches!(block.last_op(), Some(SsaOp::Switch { .. }))),
                "the dispatcher is gone:\n{unflattened}"
            );
            let verdict = Differential::new(MACHINE).compare(&ssa, &unflattened);
            assert!(
                verdict.agrees() && verdict.decided > 0,
                "{verdict:?}\n{unflattened}"
            );
        }
    }
}

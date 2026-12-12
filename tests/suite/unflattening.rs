//! Integration tests for target-agnostic control-flow unflattening.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Mutex,
};

use analyssa::{
    EventKind, EventListener, EventLog, NullListener, PipelineConfig,
    analysis::AnalysisContext,
    host::{DirtySet, SsaStore},
    ir::{
        ConstValue, DefSite, PhiNode, PhiOperand, SsaBlock, SsaExceptionHandler, SsaFunction,
        SsaInstruction, SsaOp, SsaVarId, SwitchCases, VariableOrigin,
        exception::BlockRange,
        ops::{CallData, Callee, CmpKind},
    },
    passes::{CffDetector, Dispatcher, UnflattenConfig, UnflatteningPass},
    scheduling::{
        AsSsaPass, Declared, DeobfuscationCapability, FunctionPass, PassEnv, PassScheduler,
        SsaPass, SsaPassHost,
    },
    testing::{Differential, MACHINE, MockTarget, MockType},
    world::World,
};

use crate::common::assert_valid_full;

/// Minimal host implementing [`SsaPassHost`] for peer-callee unflattening tests.
#[derive(Default)]
struct PeerHost {
    ssa: Mutex<BTreeMap<u32, SsaFunction<MockTarget>>>,
    dirty: Mutex<BTreeSet<u32>>,
    processed: Mutex<BTreeSet<u32>>,
    events: EventLog<MockTarget>,
}

impl PeerHost {
    fn insert(&self, method: u32, ssa: SsaFunction<MockTarget>) {
        self.ssa.lock().unwrap().insert(method, ssa);
    }

    fn get(&self, method: u32) -> SsaFunction<MockTarget> {
        self.ssa.lock().unwrap().get(&method).unwrap().clone()
    }
}

impl World<MockTarget> for PeerHost {
    fn all_methods(&self) -> Vec<u32> {
        self.ssa.lock().unwrap().keys().copied().collect()
    }

    fn entry_points(&self) -> Vec<u32> {
        self.all_methods()
    }

    fn callees(&self, _method: &u32) -> Vec<u32> {
        Vec::new()
    }

    fn is_dead(&self, _method: &u32) -> bool {
        false
    }

    fn mark_dead(&self, _method: &u32) {}
}

impl SsaStore<MockTarget> for PeerHost {
    fn contains(&self, method: &u32) -> bool {
        self.ssa.lock().unwrap().contains_key(method)
    }

    fn take_ssa(&self, method: &u32) -> Option<SsaFunction<MockTarget>> {
        self.ssa.lock().unwrap().remove(method)
    }

    fn insert_ssa(&self, method: u32, ssa: SsaFunction<MockTarget>) {
        self.ssa.lock().unwrap().insert(method, ssa);
    }

    fn clone_ssa(&self, method: &u32) -> Option<SsaFunction<MockTarget>> {
        self.ssa.lock().unwrap().get(method).cloned()
    }

    fn iter_methods(&self) -> Vec<u32> {
        self.all_methods()
    }
}

impl DirtySet<MockTarget> for PeerHost {
    fn mark_dirty(&self, method: &u32) {
        self.dirty.lock().unwrap().insert(*method);
    }

    fn is_dirty(&self, method: &u32) -> bool {
        self.dirty.lock().unwrap().contains(method)
    }

    fn dirty_snapshot(&self) -> Vec<u32> {
        self.dirty.lock().unwrap().iter().copied().collect()
    }

    fn clear_dirty_for(&self, method: &u32) {
        self.dirty.lock().unwrap().remove(method);
    }

    fn mark_processed(&self, method: &u32) {
        self.processed.lock().unwrap().insert(*method);
    }

    fn is_processed(&self, method: &u32) -> bool {
        self.processed.lock().unwrap().contains(method)
    }
}

impl SsaPassHost<MockTarget> for PeerHost {
    fn events(&self) -> &dyn EventListener<MockTarget> {
        &self.events
    }

    fn context(&self) -> AnalysisContext<'_> {
        AnalysisContext::new(MACHINE)
    }
}

fn define(
    ssa: &mut SsaFunction<MockTarget>,
    block: usize,
    origin: VariableOrigin,
    var_type: MockType,
    make: impl FnOnce(SsaVarId) -> SsaOp<MockTarget>,
) -> SsaVarId {
    let index = ssa.block(block).map_or(0, |b| b.instructions().len());
    let var = ssa.create_variable(origin, 0, DefSite::instruction(block, index), var_type);
    let op = make(var);
    ssa.block_mut(block)
        .unwrap()
        .add_instruction(SsaInstruction::synthetic(op));
    var
}

fn terminate(ssa: &mut SsaFunction<MockTarget>, block: usize, op: SsaOp<MockTarget>) {
    ssa.block_mut(block)
        .unwrap()
        .add_instruction(SsaInstruction::synthetic(op));
}

fn has_switch(ssa: &SsaFunction<MockTarget>) -> bool {
    ssa.blocks().iter().any(|block| {
        block
            .instructions()
            .iter()
            .any(|instr| matches!(instr.op(), SsaOp::Switch { .. }))
    })
}

/// Builds a 3-case sparse/keyed CFF dispatcher (keys -10, 42, 1000) computing
/// `((arg + 1) * 3) + 5`.
fn sparse_switch_cff() -> SsaFunction<MockTarget> {
    let mut ssa = SsaFunction::new(1, 2);
    for id in 0..6 {
        ssa.add_block(SsaBlock::new(id));
    }

    let arg = ssa.create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I32,
    );
    let acc_phi = ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(1), MockType::I32);
    let state_phi =
        ssa.create_variable(VariableOrigin::Local(1), 0, DefSite::phi(1), MockType::I32);

    // B0: entry -> state = -10, acc = arg
    let init_state = define(&mut ssa, 0, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(-10),
        }
    });
    terminate(&mut ssa, 0, SsaOp::Jump { target: 1 });

    // B2 (key -10): acc1 = acc + 1, next = 42
    let one = define(&mut ssa, 2, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(1),
        }
    });
    let acc1 = define(
        &mut ssa,
        2,
        VariableOrigin::Local(0),
        MockType::I32,
        |dest| SsaOp::Add {
            dest,
            left: acc_phi,
            right: one,
            flags: None,
        },
    );
    let s42 = define(&mut ssa, 2, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(42),
        }
    });
    terminate(&mut ssa, 2, SsaOp::Jump { target: 1 });

    // B3 (key 42): acc2 = acc * 3, next = 1000
    let three = define(&mut ssa, 3, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(3),
        }
    });
    let acc2 = define(
        &mut ssa,
        3,
        VariableOrigin::Local(0),
        MockType::I32,
        |dest| SsaOp::Mul {
            dest,
            left: acc_phi,
            right: three,
            flags: None,
        },
    );
    let s1000 = define(&mut ssa, 3, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(1000),
        }
    });
    terminate(&mut ssa, 3, SsaOp::Jump { target: 1 });

    // B4 (key 1000): ret acc + 5
    let five = define(&mut ssa, 4, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(5),
        }
    });
    let res = define(&mut ssa, 4, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Add {
            dest,
            left: acc_phi,
            right: five,
            flags: None,
        }
    });
    terminate(&mut ssa, 4, SsaOp::returns(Some(res)));

    // B5 (default): ret -1
    let neg1 = define(&mut ssa, 5, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(-1),
        }
    });
    terminate(&mut ssa, 5, SsaOp::returns(Some(neg1)));

    // B1 (dispatcher)
    let mut phi_acc = PhiNode::new(acc_phi, VariableOrigin::Local(0));
    phi_acc.add_operand(PhiOperand::new(arg, 0));
    phi_acc.add_operand(PhiOperand::new(acc1, 2));
    phi_acc.add_operand(PhiOperand::new(acc2, 3));
    let mut phi_state = PhiNode::new(state_phi, VariableOrigin::Local(1));
    phi_state.add_operand(PhiOperand::new(init_state, 0));
    phi_state.add_operand(PhiOperand::new(s42, 2));
    phi_state.add_operand(PhiOperand::new(s1000, 3));
    let b1 = ssa.block_mut(1).unwrap();
    b1.add_phi(phi_acc);
    b1.add_phi(phi_state);
    b1.add_instruction(SsaInstruction::synthetic(SsaOp::Switch {
        value: state_phi,
        cases: SwitchCases::keyed(vec![(-10, 2), (42, 3), (1000, 4)]).unwrap(),
        default: 5,
    }));

    ssa.recompute_uses();
    ssa.assign_instr_ids();
    ssa
}

#[test]
fn unflattens_sparse_keyed_switch_dispatcher_and_preserves_semantics() {
    let before = sparse_switch_cff();
    assert_valid_full(&before, "before");

    let mut after = before.clone();
    let log = EventLog::<MockTarget>::new();
    let env = PassEnv::new(&0u32, &log, AnalysisContext::new(MACHINE));

    let pass = UnflatteningPass::new();
    let changed = pass.run(&mut after, &env).unwrap();

    assert!(
        changed,
        "sparse dispatcher should be detected and unflattened"
    );
    assert!(
        !has_switch(&after),
        "dispatcher switch should vanish:\n{after}"
    );
    assert!(log.has(EventKind::ControlFlowRestructured));
    assert_valid_full(&after, "after");

    let verdict = Differential::new(MACHINE).compare(&before, &after);
    assert!(
        verdict.agrees() && verdict.decided > 0,
        "{verdict:?}\n{after}"
    );
}

#[test]
fn unflattens_64_bit_state_dependent_xor_modulo_dispatcher() {
    // 64-bit state machine:
    //   decoded = (state ^ 0x5555_5555_5555_5555) % 3
    //   entry: state = 0x5555_5555_5555_5555 (decoded = 0 -> B2)
    //   B2: acc = arg + 10; next = decoded ^ 0x5555_5555_5555_5554 (decoded = 1 -> B3)
    //   B3: acc = acc + 20; next = decoded ^ 0x5555_5555_5555_5556 (decoded = 2 -> B4)
    //   B4: ret acc
    let key_val: i64 = 0x5555_5555_5555_5555_u64.cast_signed();
    let mut ssa = SsaFunction::<MockTarget>::new(1, 2);
    for id in 0..6 {
        ssa.add_block(SsaBlock::new(id));
    }

    let arg = ssa.create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I64,
    );
    let acc_phi = ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(1), MockType::I64);
    let state_phi =
        ssa.create_variable(VariableOrigin::Local(1), 0, DefSite::phi(1), MockType::I64);

    let init_state = define(&mut ssa, 0, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(key_val),
        }
    });
    terminate(&mut ssa, 0, SsaOp::Jump { target: 1 });

    // B1: xored = state ^ key; idx = xored rem.un 3; switch idx [B2, B3, B4] B5
    let key = define(&mut ssa, 1, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(key_val),
        }
    });
    let xored = define(&mut ssa, 1, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Xor {
            dest,
            left: state_phi,
            right: key,
            flags: None,
        }
    });
    let three = define(&mut ssa, 1, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(3),
        }
    });
    let idx = define(&mut ssa, 1, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Rem {
            dest,
            left: xored,
            right: three,
            unsigned: true,
            flags: None,
        }
    });
    terminate(
        &mut ssa,
        1,
        SsaOp::Switch {
            value: idx,
            cases: SwitchCases::dense(vec![2, 3, 4]),
            default: 5,
        },
    );

    // B2: acc1 = arg + 10; next = xored ^ (key ^ 1) -> decodes to 1
    let ten = define(&mut ssa, 2, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(10),
        }
    });
    let acc1 = define(
        &mut ssa,
        2,
        VariableOrigin::Local(0),
        MockType::I64,
        |dest| SsaOp::Add {
            dest,
            left: acc_phi,
            right: ten,
            flags: None,
        },
    );
    let k1 = define(&mut ssa, 2, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(key_val ^ 1),
        }
    });
    let next1 = define(&mut ssa, 2, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Xor {
            dest,
            left: xored,
            right: k1,
            flags: None,
        }
    });
    terminate(&mut ssa, 2, SsaOp::Jump { target: 1 });

    // B3: acc2 = acc + 20; next = xored ^ (key ^ 3) -> xored==1, so next^key == 2
    let twenty = define(&mut ssa, 3, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(20),
        }
    });
    let acc2 = define(
        &mut ssa,
        3,
        VariableOrigin::Local(0),
        MockType::I64,
        |dest| SsaOp::Add {
            dest,
            left: acc_phi,
            right: twenty,
            flags: None,
        },
    );
    let k2 = define(&mut ssa, 3, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(key_val ^ 3),
        }
    });
    let next2 = define(&mut ssa, 3, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Xor {
            dest,
            left: xored,
            right: k2,
            flags: None,
        }
    });
    terminate(&mut ssa, 3, SsaOp::Jump { target: 1 });

    terminate(&mut ssa, 4, SsaOp::returns(Some(acc_phi)));
    let zero = define(&mut ssa, 5, VariableOrigin::Phi, MockType::I64, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I64(0),
        }
    });
    terminate(&mut ssa, 5, SsaOp::returns(Some(zero)));

    let mut phi_acc = PhiNode::new(acc_phi, VariableOrigin::Local(0));
    phi_acc.add_operand(PhiOperand::new(arg, 0));
    phi_acc.add_operand(PhiOperand::new(acc1, 2));
    phi_acc.add_operand(PhiOperand::new(acc2, 3));
    let mut phi_state = PhiNode::new(state_phi, VariableOrigin::Local(1));
    phi_state.add_operand(PhiOperand::new(init_state, 0));
    phi_state.add_operand(PhiOperand::new(next1, 2));
    phi_state.add_operand(PhiOperand::new(next2, 3));
    let b1 = ssa.block_mut(1).unwrap();
    b1.add_phi(phi_acc);
    b1.add_phi(phi_state);
    ssa.recompute_uses();
    ssa.assign_instr_ids();
    assert_valid_full(&ssa, "ssa");

    let mut after = ssa.clone();
    let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));
    let changed = UnflatteningPass::new().run(&mut after, &env).unwrap();

    assert!(changed);
    assert!(
        !has_switch(&after),
        "64-bit dispatcher should vanish:\n{after}"
    );
    assert_valid_full(&after, "after");

    let verdict = Differential::new(MACHINE).compare(&ssa, &after);
    assert!(
        verdict.agrees() && verdict.decided > 0,
        "{verdict:?}\n{after}"
    );
}

#[test]
fn folds_peer_callee_state_helper_through_scheduler_with_reads_peer_ssa() {
    // Helper method 2: fn next_state(s: i32) -> i32 { s ^ 3 }
    let mut helper = SsaFunction::<MockTarget>::new(1, 0);
    helper.add_block(SsaBlock::new(0));
    let h_arg = helper.create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I32,
    );
    let h_key = define(&mut helper, 0, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(3),
        }
    });
    let h_res = define(&mut helper, 0, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Xor {
            dest,
            left: h_arg,
            right: h_key,
            flags: None,
        }
    });
    terminate(&mut helper, 0, SsaOp::returns(Some(h_res)));
    helper.recompute_uses();
    helper.assign_instr_ids();
    assert_valid_full(&helper, "helper");

    // Caller method 1:
    //   B0: state = 0 -> B1
    //   B1: switch state [B2, B3, B4, B5] B6
    //   B2 (state 0): next = helper(0) = 3 -> B1
    //   B5 (state 3): next = helper(2) = 1 -> B1
    //   B3 (state 1): next = helper(1) = 2 -> B1
    //   B4 (state 2): ret 42
    let mut caller = SsaFunction::<MockTarget>::new(0, 1);
    for id in 0..7 {
        caller.add_block(SsaBlock::new(id));
    }
    let state_phi =
        caller.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(1), MockType::I32);

    let s0 = define(&mut caller, 0, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(0),
        }
    });
    terminate(&mut caller, 0, SsaOp::Jump { target: 1 });

    // B2: calls helper(state_phi) -> 0 ^ 3 = 3
    let n2 = define(&mut caller, 2, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Call(Box::new(CallData::new(
            Some(dest),
            Callee::Direct(2),
            vec![state_phi],
        )))
    });
    terminate(&mut caller, 2, SsaOp::Jump { target: 1 });

    // B5: calls helper(2) -> 2 ^ 3 = 1
    let c2 = define(&mut caller, 5, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(2),
        }
    });
    let n5 = define(&mut caller, 5, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Call(Box::new(CallData::new(
            Some(dest),
            Callee::Direct(2),
            vec![c2],
        )))
    });
    terminate(&mut caller, 5, SsaOp::Jump { target: 1 });

    // B3: calls helper(state_phi) -> 1 ^ 3 = 2
    let n3 = define(&mut caller, 3, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Call(Box::new(CallData::new(
            Some(dest),
            Callee::Direct(2),
            vec![state_phi],
        )))
    });
    terminate(&mut caller, 3, SsaOp::Jump { target: 1 });

    // B4: ret 42
    let c42 = define(&mut caller, 4, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(42),
        }
    });
    terminate(&mut caller, 4, SsaOp::returns(Some(c42)));

    // B6: default ret -1
    let neg1 = define(&mut caller, 6, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(-1),
        }
    });
    terminate(&mut caller, 6, SsaOp::returns(Some(neg1)));

    let mut phi = PhiNode::new(state_phi, VariableOrigin::Local(0));
    phi.add_operand(PhiOperand::new(s0, 0));
    phi.add_operand(PhiOperand::new(n2, 2));
    phi.add_operand(PhiOperand::new(n3, 3));
    phi.add_operand(PhiOperand::new(n5, 5));
    let b1 = caller.block_mut(1).unwrap();
    b1.add_phi(phi);
    b1.add_instruction(SsaInstruction::synthetic(SsaOp::Switch {
        value: state_phi,
        cases: SwitchCases::dense(vec![2, 3, 4, 5]),
        default: 6,
    }));
    caller.recompute_uses();
    caller.assign_instr_ids();
    assert_valid_full(&caller, "caller");

    // Verify `AsSsaPass` and `Declared` propagate `reads_peer_ssa() == true`.
    let wrapped: Declared<MockTarget, AsSsaPass<UnflatteningPass>> =
        Declared::new(AsSsaPass(UnflatteningPass::new()))
            .providing([DeobfuscationCapability::RestoredControlFlow]);
    assert!(<Declared<MockTarget, AsSsaPass<UnflatteningPass>> as SsaPass<
        MockTarget,
        PeerHost,
    >>::reads_peer_ssa(&wrapped));

    let host = PeerHost::default();
    host.insert(1, caller);
    host.insert(2, helper);

    let config = PipelineConfig {
        include_dead_method_elimination: false,
        include_unflattening: true,
        verify_hard: true,
        ..PipelineConfig::default()
    };
    let mut scheduler = PassScheduler::<MockTarget, PeerHost>::empty(config);
    scheduler.add(Box::new(wrapped));
    scheduler.run_pipeline(&host).unwrap();

    let result = host.get(1);
    assert!(
        !has_switch(&result),
        "callee-encoded dispatcher should vanish:\n{result}"
    );
    assert_valid_full(&result, "result");
    assert!(host.events.has(EventKind::ControlFlowRestructured));
}

#[test]
fn handles_inverted_ne_overflow_chain_on_default_arm() {
    // Dispatcher with 1 switch case (state 0 -> B2) and an inverted Ne overflow
    // link on default (B4: if state != 10 goto B5 else goto B3).
    let mut ssa = SsaFunction::<MockTarget>::new(0, 1);
    for id in 0..6 {
        ssa.add_block(SsaBlock::new(id));
    }

    let state_phi =
        ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(1), MockType::I32);
    let s0 = define(&mut ssa, 0, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(0),
        }
    });
    terminate(&mut ssa, 0, SsaOp::Jump { target: 1 });

    // B2 (case 0): transitions to overflow state 10.
    let s10 = define(&mut ssa, 2, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(10),
        }
    });
    terminate(&mut ssa, 2, SsaOp::Jump { target: 1 });

    // B3 (overflow state 10): ret 77
    let c77 = define(&mut ssa, 3, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(77),
        }
    });
    terminate(&mut ssa, 3, SsaOp::returns(Some(c77)));

    // B4 (default overflow link): if state != 10 goto B5 else goto B3
    let probe = define(&mut ssa, 4, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(10),
        }
    });
    terminate(
        &mut ssa,
        4,
        SsaOp::BranchCmp {
            left: state_phi,
            right: probe,
            cmp: CmpKind::Ne,
            unsigned: false,
            true_target: 5,
            false_target: 3,
        },
    );

    // B5 (fallthrough): ret -1
    let neg1 = define(&mut ssa, 5, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(-1),
        }
    });
    terminate(&mut ssa, 5, SsaOp::returns(Some(neg1)));

    let mut phi = PhiNode::new(state_phi, VariableOrigin::Local(0));
    phi.add_operand(PhiOperand::new(s0, 0));
    phi.add_operand(PhiOperand::new(s10, 2));
    let b1 = ssa.block_mut(1).unwrap();
    b1.add_phi(phi);
    b1.add_instruction(SsaInstruction::synthetic(SsaOp::Switch {
        value: state_phi,
        cases: SwitchCases::dense(vec![2]),
        default: 4,
    }));
    ssa.recompute_uses();
    ssa.assign_instr_ids();
    assert_valid_full(&ssa, "ssa");

    let dispatcher =
        Dispatcher::new(1, state_phi, SwitchCases::dense(vec![2]), 4).with_state_phi(state_phi);
    let mut after = ssa.clone();
    let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));

    let changed = UnflatteningPass::run_with_dispatchers(&mut after, &[dispatcher], &env).unwrap();
    assert!(changed);
    assert!(
        !has_switch(&after),
        "overflow-chained dispatcher should vanish:\n{after}"
    );
    assert_valid_full(&after, "after");

    let verdict = Differential::new(MACHINE).compare(&ssa, &after);
    assert!(
        verdict.agrees() && verdict.decided > 0,
        "{verdict:?}\n{after}"
    );
}

#[test]
fn refuses_split_edge_inside_exception_clause_without_corruption() {
    // B0 enters with state 0; B2 branches conditionally to dispatcher B1 (with
    // state 1) or exit B3, and B2 sits inside a try clause so splitting the
    // B2 -> B1 edge is disallowed.
    let mut ssa = SsaFunction::<MockTarget>::new(1, 1);
    for id in 0..6 {
        ssa.add_block(SsaBlock::new(id));
    }

    let arg = ssa.create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::I32,
    );
    let state_phi =
        ssa.create_variable(VariableOrigin::Local(0), 0, DefSite::phi(1), MockType::I32);

    let s0 = define(&mut ssa, 0, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(0),
        }
    });
    terminate(&mut ssa, 0, SsaOp::Jump { target: 1 });

    // B2: inside try clause, has two successors (B1 and B3) so rewiring B2 -> B1
    // requires a split block, which must be rejected.
    let s1 = define(&mut ssa, 2, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(1),
        }
    });
    terminate(
        &mut ssa,
        2,
        SsaOp::Branch {
            condition: arg,
            true_target: 1,
            false_target: 3,
        },
    );

    let c1 = define(&mut ssa, 3, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(1),
        }
    });
    terminate(&mut ssa, 3, SsaOp::returns(Some(c1)));

    let c2 = define(&mut ssa, 4, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(2),
        }
    });
    terminate(&mut ssa, 4, SsaOp::returns(Some(c2)));

    // B5: exception handler block
    terminate(&mut ssa, 5, SsaOp::returns(None));

    let mut phi = PhiNode::new(state_phi, VariableOrigin::Local(0));
    phi.add_operand(PhiOperand::new(s0, 0));
    phi.add_operand(PhiOperand::new(s1, 2));
    let b1 = ssa.block_mut(1).unwrap();
    b1.add_phi(phi);
    b1.add_instruction(SsaInstruction::synthetic(SsaOp::Switch {
        value: state_phi,
        cases: SwitchCases::dense(vec![2, 4]),
        default: 3,
    }));

    ssa.set_exception_handlers(vec![SsaExceptionHandler {
        flags: 0,
        try_offset: 0,
        try_length: 0,
        handler_offset: 0,
        handler_length: 0,
        class_token_or_filter: 0,
        protected_range: BlockRange::new(2, 3),
        handler_range: BlockRange::new(5, 6),
        filter_range: None,
        selector: None,
        guards_itself: false,
    }]);
    ssa.recompute_uses();
    ssa.assign_instr_ids();

    let dispatcher =
        Dispatcher::new(1, state_phi, SwitchCases::dense(vec![2, 4]), 3).with_state_phi(state_phi);
    let mut after = ssa.clone();
    let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));

    // B0 -> B2 is unsplit and can be rewired; B2 -> B1 needs a split inside the
    // try clause so it stays routed through B1 cleanly.
    let changed = UnflatteningPass::run_with_dispatchers(&mut after, &[dispatcher], &env).unwrap();
    assert!(changed);
    assert!(
        has_switch(&after),
        "B2's unrewirable edge keeps dispatcher B1 live"
    );
    assert_valid_full(&after, "after");
}

#[test]
fn noop_unflattening_does_not_touch_function_state() {
    let mut ssa = SsaFunction::<MockTarget>::new(0, 0);
    ssa.add_block(SsaBlock::new(0));
    let c = define(&mut ssa, 0, VariableOrigin::Phi, MockType::I32, |dest| {
        SsaOp::Const {
            dest,
            value: ConstValue::I32(7),
        }
    });
    terminate(&mut ssa, 0, SsaOp::returns(Some(c)));
    ssa.recompute_uses();
    ssa.assign_instr_ids();

    let before_state = ssa.state();
    let env = PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE));
    let pass = UnflatteningPass::with_config(UnflattenConfig::aggressive());
    let changed = pass.run(&mut ssa, &env).unwrap();
    assert!(!changed);
    assert_eq!(ssa.state(), before_state);

    // Detection also returns empty on a non-flattened function.
    assert!(
        CffDetector::new(&ssa, MACHINE)
            .detect_dispatchers()
            .is_empty()
    );
}

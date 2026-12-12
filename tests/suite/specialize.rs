//! Context-sensitive specialization (partial evaluation) tests.
//!
//! Verifies intra-procedural CFF removal, stack-based and register-based
//! bytecode VM devirtualization, dynamic branches, genuine bytecode loops,
//! finite value-set generalization, rolling-key encoded bytecode, handler
//! callee inlining, and soundness controls (volatile memory, aliasing writes,
//! budgets, and cancellation) against concrete differential execution.

use std::collections::BTreeMap;

use analyssa::{
    PointerSize,
    analysis::{
        Machine,
        budget::{Budget, WorkBudget},
        context::AnalysisContext,
        execution::{
            Address, CallResolver, CodeMemory, CodeRelifter, ProcessEnvironment, Root,
            SpecializationConfig, SpecializationOutcome, SpecializationRefusal, Specializer,
            StaticExecution, Value,
        },
        image::Mutability,
    },
    ir::{
        CallData, Callee, SwitchCases,
        block::SsaBlock,
        float::FloatRules,
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{AccessQualifiers, CmpKind, FlagCondition, SsaOp},
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin, VariableRole},
    },
    target::Endianness,
    testing::{BytesImage, Differential, MockTarget, MockType, TripsAt},
};

/// Test machine with explicit little-endian byte order for memory forwarding.
const LE_MACHINE: Machine = Machine::new(
    PointerSize::Bit64,
    Some(Endianness::Little),
    FloatRules::NONE,
);

/// Fixed read-only address where test bytecode programs live.
const CODE_ADDR: u64 = 0x2000;

/// Helper for assembling valid SSA functions concisely in tests.
struct Builder {
    ssa: SsaFunction<MockTarget>,
    blocks: Vec<SsaBlock<MockTarget>>,
}

impl Builder {
    fn new(args: usize) -> Self {
        Self {
            ssa: SsaFunction::new(args, 0),
            blocks: Vec::new(),
        }
    }

    fn arg(&mut self, index: u16, ty: MockType) -> SsaVarId {
        self.ssa
            .create_variable(VariableOrigin::Argument(index), 0, DefSite::entry(), ty)
    }

    fn entry_sp(&mut self) -> SsaVarId {
        let sp = self.ssa.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        if let Some(var) = self.ssa.variable_mut(sp) {
            var.set_role(VariableRole::EntryStackPointer);
        }
        sp
    }

    fn block(&mut self) -> usize {
        let id = self.blocks.len();
        self.blocks.push(SsaBlock::new(id));
        id
    }

    fn phi(&mut self, block: usize, ty: MockType) -> SsaVarId {
        let var = self
            .ssa
            .create_variable(VariableOrigin::Phi, 0, DefSite::phi(block), ty);
        if let Some(blk) = self.blocks.get_mut(block) {
            blk.add_phi(PhiNode::new(var, VariableOrigin::Phi));
        }
        var
    }

    fn add_phi_operand(&mut self, block: usize, phi_var: SsaVarId, value: SsaVarId, pred: usize) {
        if let Some(blk) = self.blocks.get_mut(block)
            && let Some(phi) = blk.find_phi_defining_mut(phi_var)
        {
            phi.add_operand(PhiOperand::new(value, pred));
        }
    }

    fn val(&mut self, block: usize, ty: MockType) -> SsaVarId {
        let idx = self
            .blocks
            .get(block)
            .map_or(0, |blk| blk.instructions().len());
        self.ssa
            .create_variable(VariableOrigin::Phi, 0, DefSite::instruction(block, idx), ty)
    }

    fn op(&mut self, block: usize, op: SsaOp<MockTarget>) {
        if let Some(blk) = self.blocks.get_mut(block) {
            blk.add_instruction(SsaInstruction::synthetic(op));
        }
    }

    fn i32_const(&mut self, block: usize, value: i32) -> SsaVarId {
        let dest = self.val(block, MockType::I32);
        self.op(
            block,
            SsaOp::Const {
                dest,
                value: ConstValue::I32(value),
            },
        );
        dest
    }

    fn u64_const(&mut self, block: usize, value: u64) -> SsaVarId {
        let dest = self.val(block, MockType::U64);
        self.op(
            block,
            SsaOp::Const {
                dest,
                value: ConstValue::U64(value),
            },
        );
        dest
    }

    fn ptr_add(&mut self, block: usize, base: SsaVarId, offset: i64) -> SsaVarId {
        let dest = self.val(block, MockType::Ptr);
        self.op(
            block,
            SsaOp::PtrAdd {
                dest,
                base,
                index: None,
                stride: 0,
                offset,
                result_type: MockType::Ptr,
            },
        );
        dest
    }

    fn ptr_index(
        &mut self,
        block: usize,
        base: SsaVarId,
        index: SsaVarId,
        stride: u64,
        offset: i64,
    ) -> SsaVarId {
        let dest = self.val(block, MockType::Ptr);
        self.op(
            block,
            SsaOp::PtrAdd {
                dest,
                base,
                index: Some(index),
                stride,
                offset,
                result_type: MockType::Ptr,
            },
        );
        dest
    }

    fn load(&mut self, block: usize, addr: SsaVarId, ty: MockType, volatile: bool) -> SsaVarId {
        let dest = self.val(block, ty);
        self.op(
            block,
            SsaOp::LoadIndirect {
                dest,
                addr,
                value_type: ty,
                access: AccessQualifiers {
                    volatile,
                    ..AccessQualifiers::default()
                },
            },
        );
        dest
    }

    fn store(
        &mut self,
        block: usize,
        addr: SsaVarId,
        value: SsaVarId,
        ty: MockType,
        volatile: bool,
    ) {
        self.op(
            block,
            SsaOp::StoreIndirect {
                addr,
                value,
                value_type: ty,
                access: AccessQualifiers {
                    volatile,
                    ..AccessQualifiers::default()
                },
            },
        );
    }

    fn finish(mut self) -> SsaFunction<MockTarget> {
        for block in self.blocks {
            self.ssa.add_block(block);
        }
        self.ssa.assign_instr_ids();
        self.ssa.recompute_uses();
        assert!(
            self.ssa.validate().is_ok(),
            "constructed test SSA must be valid: {:?}",
            self.ssa.validate()
        );
        self.ssa
    }
}

/// Checks that `orig` and `spec` agree on every concrete spread input via `Differential`.
fn assert_equivalent(orig: &SsaFunction<MockTarget>, spec: &SsaFunction<MockTarget>) {
    let verdict = Differential::new(LE_MACHINE).compare(orig, spec);
    assert!(
        verdict.agrees(),
        "differential mismatch: {:?}",
        verdict.mismatches
    );
    assert!(
        verdict.decided > 0,
        "differential oracle must decide at least one input tuple"
    );
}

/// Switch-based CFF state machine computing `(x + 3) * 2` is completely
/// unflattened with zero remaining dispatchers.
#[test]
fn cff_switch_state_machine_eliminated() {
    let mut b = Builder::new(1);
    let x = b.arg(0, MockType::I32);

    let b0 = b.block();
    let b_disp = b.block();
    let b_s1 = b.block();
    let b_s2 = b.block();
    let b_s3 = b.block();

    // B0: state = 10, acc = x, jump disp
    let s10 = b.i32_const(b0, 10);
    b.op(b0, SsaOp::Jump { target: b_disp });

    // B_disp: switch state { 10 -> s1, 20 -> s2, default -> s3 }
    let state = b.phi(b_disp, MockType::I32);
    let acc = b.phi(b_disp, MockType::I32);
    let cases = SwitchCases::keyed([(10, b_s1), (20, b_s2)]).unwrap();
    b.op(
        b_disp,
        SsaOp::Switch {
            value: state,
            cases,
            default: b_s3,
        },
    );

    // S1: acc1 = acc + 3; state = 20; jump disp
    let c3 = b.i32_const(b_s1, 3);
    let acc1 = b.val(b_s1, MockType::I32);
    b.op(
        b_s1,
        SsaOp::Add {
            dest: acc1,
            left: acc,
            right: c3,
            flags: None,
        },
    );
    let s20 = b.i32_const(b_s1, 20);
    b.op(b_s1, SsaOp::Jump { target: b_disp });

    // S2: acc2 = acc * 2; state = 30; jump disp
    let c2 = b.i32_const(b_s2, 2);
    let acc2 = b.val(b_s2, MockType::I32);
    b.op(
        b_s2,
        SsaOp::Mul {
            dest: acc2,
            left: acc,
            right: c2,
            flags: None,
        },
    );
    let s30 = b.i32_const(b_s2, 30);
    b.op(b_s2, SsaOp::Jump { target: b_disp });

    // S3: return acc
    b.op(
        b_s3,
        SsaOp::Return {
            value: Some(acc),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    b.add_phi_operand(b_disp, state, s10, b0);
    b.add_phi_operand(b_disp, state, s20, b_s1);
    b.add_phi_operand(b_disp, state, s30, b_s2);
    b.add_phi_operand(b_disp, acc, x, b0);
    b.add_phi_operand(b_disp, acc, acc1, b_s1);
    b.add_phi_operand(b_disp, acc, acc2, b_s2);

    let ssa = b.finish();
    let ctx = AnalysisContext::new(LE_MACHINE);
    let outcome = Specializer::new(&ssa, &ctx).with_method(1).run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected CFF specialization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);
    assert_equivalent(&ssa, &spec.function);
}

/// Compare-chain CFF with XOR-encoded state transitions and a dynamic branch
/// inside one case block collapses all dispatchers while preserving the dynamic
/// branch.
#[test]
fn cff_compare_chain_and_encoded_state_with_dynamic_branch() {
    let mut b = Builder::new(2);
    let a = b.arg(0, MockType::I32);
    let y = b.arg(1, MockType::I32);

    let b0 = b.block();
    let b_disp = b.block();
    let b_cmp2 = b.block();
    let b_case0 = b.block();
    let b_c0_t = b.block();
    let b_c0_f = b.block();
    let b_case1 = b.block();
    let b_case2 = b.block();
    let b_exit = b.block();

    // State encoding: raw_state ^ 0x5a gives logical state {1, 2, 3, 4}
    let init = b.i32_const(b0, 1 ^ 0x5a);
    let zero = b.i32_const(b0, 0);
    b.op(b0, SsaOp::Jump { target: b_disp });

    let enc = b.phi(b_disp, MockType::I32);
    let res = b.phi(b_disp, MockType::I32);
    let k5a = b.i32_const(b_disp, 0x5a);
    let st = b.val(b_disp, MockType::I32);
    b.op(
        b_disp,
        SsaOp::Xor {
            dest: st,
            left: enc,
            right: k5a,
            flags: None,
        },
    );
    let c1 = b.i32_const(b_disp, 1);
    b.op(
        b_disp,
        SsaOp::BranchCmp {
            left: st,
            right: c1,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: b_case0,
            false_target: b_cmp2,
        },
    );

    let c2 = b.i32_const(b_cmp2, 2);
    b.op(
        b_cmp2,
        SsaOp::BranchCmp {
            left: st,
            right: c2,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: b_case1,
            false_target: b_case2,
        },
    );

    // Case 1: dynamic branch on a < y choosing encoded state 2 vs 3
    b.op(
        b_case0,
        SsaOp::BranchCmp {
            left: a,
            right: y,
            cmp: CmpKind::Lt,
            unsigned: false,
            true_target: b_c0_t,
            false_target: b_c0_f,
        },
    );
    let next_2 = b.i32_const(b_c0_t, 2 ^ 0x5a);
    b.op(b_c0_t, SsaOp::Jump { target: b_disp });
    let next_3 = b.i32_const(b_c0_f, 3 ^ 0x5a);
    b.op(b_c0_f, SsaOp::Jump { target: b_disp });

    // Case 2: res = y + 10; goto exit via state 4
    let ten = b.i32_const(b_case1, 10);
    let r1 = b.val(b_case1, MockType::I32);
    b.op(
        b_case1,
        SsaOp::Add {
            dest: r1,
            left: y,
            right: ten,
            flags: None,
        },
    );
    let next_exit1 = b.i32_const(b_case1, 4 ^ 0x5a);
    b.op(b_case1, SsaOp::Jump { target: b_disp });

    // Case 3 or 4: if st == 3 compute a + 20 -> state 4, else exit
    let c3 = b.i32_const(b_case2, 3);
    let b_c3 = b.block();
    b.op(
        b_case2,
        SsaOp::BranchCmp {
            left: st,
            right: c3,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: b_c3,
            false_target: b_exit,
        },
    );
    let twenty = b.i32_const(b_c3, 20);
    let r2 = b.val(b_c3, MockType::I32);
    b.op(
        b_c3,
        SsaOp::Add {
            dest: r2,
            left: a,
            right: twenty,
            flags: None,
        },
    );
    let next_exit2 = b.i32_const(b_c3, 4 ^ 0x5a);
    b.op(b_c3, SsaOp::Jump { target: b_disp });

    b.op(
        b_exit,
        SsaOp::Return {
            value: Some(res),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    b.add_phi_operand(b_disp, enc, init, b0);
    b.add_phi_operand(b_disp, enc, next_2, b_c0_t);
    b.add_phi_operand(b_disp, enc, next_3, b_c0_f);
    b.add_phi_operand(b_disp, enc, next_exit1, b_case1);
    b.add_phi_operand(b_disp, enc, next_exit2, b_c3);

    b.add_phi_operand(b_disp, res, zero, b0);
    b.add_phi_operand(b_disp, res, res, b_c0_t);
    b.add_phi_operand(b_disp, res, res, b_c0_f);
    b.add_phi_operand(b_disp, res, r1, b_case1);
    b.add_phi_operand(b_disp, res, r2, b_c3);

    let ssa = b.finish();
    let ctx = AnalysisContext::new(LE_MACHINE);
    let outcome = Specializer::new(&ssa, &ctx).with_method(2).run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected compare-chain CFF specialization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);
    assert_equivalent(&ssa, &spec.function);
}

/// Builds a full stack-based bytecode VM matching `tests/fixtures/obfusc/vm.c`
/// (with `stack[16]`, `sp`, and `pc` kept in private stack slots, plus dynamic
/// `JZ` and `JNZ` opcodes for testing branches and genuine bytecode loops).
///
/// Opcodes:
/// - `0`: HALT -> returns `stack[sp - 1]`
/// - `1`: PUSH_A
/// - `2`: PUSH_B
/// - `3`: ADD
/// - `4`: MUL
/// - `5`: PUSHK (reads next byte as i32)
/// - `6`: SUB
/// - `7`: JZ target (pops top; if == 0, pc = target)
/// - `8`: JGT_LOOP target (peeks top; if > 0, pc = target)
/// - `9`: DUP
fn build_stack_vm(volatile: bool) -> (SsaFunction<MockTarget>, SsaVarId, SsaVarId, SsaVarId) {
    let mut b = Builder::new(3);
    let program = b.arg(0, MockType::Ptr);
    let a = b.arg(1, MockType::I32);
    let b_arg = b.arg(2, MockType::I32);
    let sp_reg = b.entry_sp();

    // Frame layout:
    //   sp - 80 .. sp - 16 : int32_t stack[16]
    //   sp - 12            : int32_t sp
    //   sp - 8             : int32_t pc
    let b0 = b.block();
    let b_loop = b.block();
    let b_halt = b.block();
    let b_push_a = b.block();
    let b_push_b = b.block();
    let b_add = b.block();
    let b_mul = b.block();
    let b_pushk = b.block();
    let b_sub = b.block();
    let b_jz = b.block();
    let b_jz_taken = b.block();
    let b_jgt = b.block();
    let b_jgt_taken = b.block();
    let b_dup = b.block();
    let b_default = b.block();

    // B0: sp = 0; pc = 0; jump loop
    let zero = b.i32_const(b0, 0);
    let sp_slot0 = b.ptr_add(b0, sp_reg, -12);
    let pc_slot0 = b.ptr_add(b0, sp_reg, -8);
    b.store(b0, sp_slot0, zero, MockType::I32, volatile);
    b.store(b0, pc_slot0, zero, MockType::I32, volatile);
    b.op(b0, SsaOp::Jump { target: b_loop });

    // Loop header: op = program[pc]; pc = pc + 1; switch op
    let pc_slot = b.ptr_add(b_loop, sp_reg, -8);
    let pc = b.load(b_loop, pc_slot, MockType::I32, volatile);
    let op_ptr = b.ptr_index(b_loop, program, pc, 1, 0);
    let op_byte = b.load(b_loop, op_ptr, MockType::U8, false);
    let one = b.i32_const(b_loop, 1);
    let pc_next = b.val(b_loop, MockType::I32);
    b.op(
        b_loop,
        SsaOp::Add {
            dest: pc_next,
            left: pc,
            right: one,
            flags: None,
        },
    );
    b.store(b_loop, pc_slot, pc_next, MockType::I32, volatile);

    let cases = SwitchCases::dense(vec![
        b_halt, b_push_a, b_push_b, b_add, b_mul, b_pushk, b_sub, b_jz, b_jgt, b_dup,
    ]);
    b.op(
        b_loop,
        SsaOp::Switch {
            value: op_byte,
            cases,
            default: b_default,
        },
    );

    // OP 0: HALT -> return stack[sp - 1]
    let sp_s = b.ptr_add(b_halt, sp_reg, -12);
    let sp_v = b.load(b_halt, sp_s, MockType::I32, volatile);
    let top_ptr = b.ptr_index(b_halt, sp_reg, sp_v, 4, -84);
    let ret = b.load(b_halt, top_ptr, MockType::I32, volatile);
    b.op(
        b_halt,
        SsaOp::Return {
            value: Some(ret),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    // Helper closure-style macro for push
    for (blk, val) in [(b_push_a, a), (b_push_b, b_arg)] {
        let sp_s = b.ptr_add(blk, sp_reg, -12);
        let sp_v = b.load(blk, sp_s, MockType::I32, volatile);
        let dst = b.ptr_index(blk, sp_reg, sp_v, 4, -80);
        b.store(blk, dst, val, MockType::I32, volatile);
        let c1 = b.i32_const(blk, 1);
        let sp_n = b.val(blk, MockType::I32);
        b.op(
            blk,
            SsaOp::Add {
                dest: sp_n,
                left: sp_v,
                right: c1,
                flags: None,
            },
        );
        b.store(blk, sp_s, sp_n, MockType::I32, volatile);
        b.op(blk, SsaOp::Jump { target: b_loop });
    }

    // Binary ops: ADD, MUL, SUB
    for (blk, kind) in [(b_add, 0u8), (b_mul, 1u8), (b_sub, 2u8)] {
        let sp_s = b.ptr_add(blk, sp_reg, -12);
        let sp_v = b.load(blk, sp_s, MockType::I32, volatile);
        let lhs_ptr = b.ptr_index(blk, sp_reg, sp_v, 4, -88);
        let rhs_ptr = b.ptr_index(blk, sp_reg, sp_v, 4, -84);
        let lhs = b.load(blk, lhs_ptr, MockType::I32, volatile);
        let rhs = b.load(blk, rhs_ptr, MockType::I32, volatile);
        let out = b.val(blk, MockType::I32);
        let bin_op = match kind {
            0 => SsaOp::Add {
                dest: out,
                left: lhs,
                right: rhs,
                flags: None,
            },
            1 => SsaOp::Mul {
                dest: out,
                left: lhs,
                right: rhs,
                flags: None,
            },
            _ => SsaOp::Sub {
                dest: out,
                left: lhs,
                right: rhs,
                flags: None,
            },
        };
        b.op(blk, bin_op);
        b.store(blk, lhs_ptr, out, MockType::I32, volatile);
        let c1 = b.i32_const(blk, 1);
        let sp_n = b.val(blk, MockType::I32);
        b.op(
            blk,
            SsaOp::Sub {
                dest: sp_n,
                left: sp_v,
                right: c1,
                flags: None,
            },
        );
        b.store(blk, sp_s, sp_n, MockType::I32, volatile);
        b.op(blk, SsaOp::Jump { target: b_loop });
    }

    // OP 5: PUSHK -> imm = (i32)program[pc]; pc++; stack[sp++] = imm
    {
        let pc_s = b.ptr_add(b_pushk, sp_reg, -8);
        let pc_v = b.load(b_pushk, pc_s, MockType::I32, volatile);
        let imm_ptr = b.ptr_index(b_pushk, program, pc_v, 1, 0);
        let imm_u8 = b.load(b_pushk, imm_ptr, MockType::U8, false);
        let imm = b.val(b_pushk, MockType::I32);
        b.op(
            b_pushk,
            SsaOp::IntConv {
                dest: imm,
                operand: imm_u8,
                target: MockType::I32,
                overflow_check: false,
                unsigned: true,
            },
        );
        let c1 = b.i32_const(b_pushk, 1);
        let pc_n = b.val(b_pushk, MockType::I32);
        b.op(
            b_pushk,
            SsaOp::Add {
                dest: pc_n,
                left: pc_v,
                right: c1,
                flags: None,
            },
        );
        b.store(b_pushk, pc_s, pc_n, MockType::I32, volatile);

        let sp_s = b.ptr_add(b_pushk, sp_reg, -12);
        let sp_v = b.load(b_pushk, sp_s, MockType::I32, volatile);
        let dst = b.ptr_index(b_pushk, sp_reg, sp_v, 4, -80);
        b.store(b_pushk, dst, imm, MockType::I32, volatile);
        let sp_n = b.val(b_pushk, MockType::I32);
        b.op(
            b_pushk,
            SsaOp::Add {
                dest: sp_n,
                left: sp_v,
                right: c1,
                flags: None,
            },
        );
        b.store(b_pushk, sp_s, sp_n, MockType::I32, volatile);
        b.op(b_pushk, SsaOp::Jump { target: b_loop });
    }

    // OP 7: JZ target -> pops top; if top == 0, pc = target
    {
        let pc_s = b.ptr_add(b_jz, sp_reg, -8);
        let pc_v = b.load(b_jz, pc_s, MockType::I32, volatile);
        let tgt_ptr = b.ptr_index(b_jz, program, pc_v, 1, 0);
        let tgt_u8 = b.load(b_jz, tgt_ptr, MockType::U8, false);
        let tgt = b.val(b_jz, MockType::I32);
        b.op(
            b_jz,
            SsaOp::IntConv {
                dest: tgt,
                operand: tgt_u8,
                target: MockType::I32,
                overflow_check: false,
                unsigned: true,
            },
        );
        let c1 = b.i32_const(b_jz, 1);
        let pc_n = b.val(b_jz, MockType::I32);
        b.op(
            b_jz,
            SsaOp::Add {
                dest: pc_n,
                left: pc_v,
                right: c1,
                flags: None,
            },
        );
        b.store(b_jz, pc_s, pc_n, MockType::I32, volatile);

        let sp_s = b.ptr_add(b_jz, sp_reg, -12);
        let sp_v = b.load(b_jz, sp_s, MockType::I32, volatile);
        let top_ptr = b.ptr_index(b_jz, sp_reg, sp_v, 4, -84);
        let cond_v = b.load(b_jz, top_ptr, MockType::I32, volatile);
        let sp_n = b.val(b_jz, MockType::I32);
        b.op(
            b_jz,
            SsaOp::Sub {
                dest: sp_n,
                left: sp_v,
                right: c1,
                flags: None,
            },
        );
        b.store(b_jz, sp_s, sp_n, MockType::I32, volatile);

        let c0 = b.i32_const(b_jz, 0);
        b.op(
            b_jz,
            SsaOp::BranchCmp {
                left: cond_v,
                right: c0,
                cmp: CmpKind::Eq,
                unsigned: false,
                true_target: b_jz_taken,
                false_target: b_loop,
            },
        );
        b.store(b_jz_taken, pc_s, tgt, MockType::I32, volatile);
        b.op(b_jz_taken, SsaOp::Jump { target: b_loop });
    }

    // OP 8: JGT target -> peeks top; if top > 0, pc = target
    {
        let pc_s = b.ptr_add(b_jgt, sp_reg, -8);
        let pc_v = b.load(b_jgt, pc_s, MockType::I32, volatile);
        let tgt_ptr = b.ptr_index(b_jgt, program, pc_v, 1, 0);
        let tgt_u8 = b.load(b_jgt, tgt_ptr, MockType::U8, false);
        let tgt = b.val(b_jgt, MockType::I32);
        b.op(
            b_jgt,
            SsaOp::IntConv {
                dest: tgt,
                operand: tgt_u8,
                target: MockType::I32,
                overflow_check: false,
                unsigned: true,
            },
        );
        let c1 = b.i32_const(b_jgt, 1);
        let pc_n = b.val(b_jgt, MockType::I32);
        b.op(
            b_jgt,
            SsaOp::Add {
                dest: pc_n,
                left: pc_v,
                right: c1,
                flags: None,
            },
        );
        b.store(b_jgt, pc_s, pc_n, MockType::I32, volatile);

        let sp_s = b.ptr_add(b_jgt, sp_reg, -12);
        let sp_v = b.load(b_jgt, sp_s, MockType::I32, volatile);
        let top_ptr = b.ptr_index(b_jgt, sp_reg, sp_v, 4, -84);
        let cond_v = b.load(b_jgt, top_ptr, MockType::I32, volatile);
        let c0 = b.i32_const(b_jgt, 0);
        b.op(
            b_jgt,
            SsaOp::BranchCmp {
                left: cond_v,
                right: c0,
                cmp: CmpKind::Gt,
                unsigned: false,
                true_target: b_jgt_taken,
                false_target: b_loop,
            },
        );
        b.store(b_jgt_taken, pc_s, tgt, MockType::I32, volatile);
        b.op(b_jgt_taken, SsaOp::Jump { target: b_loop });
    }

    // OP 9: DUP -> stack[sp] = stack[sp - 1]; sp++
    {
        let sp_s = b.ptr_add(b_dup, sp_reg, -12);
        let sp_v = b.load(b_dup, sp_s, MockType::I32, volatile);
        let src = b.ptr_index(b_dup, sp_reg, sp_v, 4, -84);
        let top = b.load(b_dup, src, MockType::I32, volatile);
        let dst = b.ptr_index(b_dup, sp_reg, sp_v, 4, -80);
        b.store(b_dup, dst, top, MockType::I32, volatile);
        let c1 = b.i32_const(b_dup, 1);
        let sp_n = b.val(b_dup, MockType::I32);
        b.op(
            b_dup,
            SsaOp::Add {
                dest: sp_n,
                left: sp_v,
                right: c1,
                flags: None,
            },
        );
        b.store(b_dup, sp_s, sp_n, MockType::I32, volatile);
        b.op(b_dup, SsaOp::Jump { target: b_loop });
    }

    // default: return -1
    let neg1 = b.i32_const(b_default, -1);
    b.op(
        b_default,
        SsaOp::Return {
            value: Some(neg1),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    (b.finish(), program, a, b_arg)
}

/// Evaluates a specialized 2-arg `(a, b) -> i32` residual function by running
/// `Differential` against a direct reference implementation.
fn build_reference_add_mul2() -> SsaFunction<MockTarget> {
    let mut b = Builder::new(3);
    let _p = b.arg(0, MockType::Ptr);
    let a = b.arg(1, MockType::I32);
    let b_arg = b.arg(2, MockType::I32);
    let _sp = b.entry_sp();
    let b0 = b.block();
    let sum = b.val(b0, MockType::I32);
    b.op(
        b0,
        SsaOp::Add {
            dest: sum,
            left: a,
            right: b_arg,
            flags: None,
        },
    );
    let two = b.i32_const(b0, 2);
    let prod = b.val(b0, MockType::I32);
    b.op(
        b0,
        SsaOp::Mul {
            dest: prod,
            left: sum,
            right: two,
            flags: None,
        },
    );
    b.op(
        b0,
        SsaOp::Return {
            value: Some(prod),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    b.finish()
}

/// Full stack-based VM (`vm_run`) specialized on `[PUSH_A, PUSH_B, ADD, PUSHK 2, MUL, HALT]`
/// collapses all fetch/dispatch/stack-memory machinery into straight-line `(a + b) * 2`.
#[test]
fn stack_vm_straight_line_devirtualized() {
    // PUSH_A(1), PUSH_B(2), ADD(3), PUSHK(5), 2, MUL(4), HALT(0)
    let code: [u8; 7] = [1, 2, 3, 5, 2, 4, 0];
    let image = BytesImage::new()
        .with_span(CODE_ADDR, code, Mutability::ReadOnly)
        .with_number_offset(0);
    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);
    let (vm, program_arg, _a, _b) = build_stack_vm(false);
    let code_ptr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);

    let outcome = Specializer::new(&vm, &ctx)
        .with_method(10)
        .with_entry_binding(program_arg, Value::Addr(code_ptr))
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected stack VM devirtualization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);
    assert_eq!(spec.function.block_count(), 1);
    // Verify no memory loads or stores remain in the devirtualized body!
    for (_, _, instr) in spec.function.iter_instructions() {
        assert!(
            !matches!(
                instr.op(),
                SsaOp::LoadIndirect { .. } | SsaOp::StoreIndirect { .. } | SsaOp::Switch { .. }
            ),
            "unexpected residual op in devirtualized VM: {:?}",
            instr.op()
        );
    }

    let reference = build_reference_add_mul2();
    assert_equivalent(&reference, &spec.function);
}

/// Bytecode VM executing a dynamic branch (`if (a == 0) return b + 7; else return a + b;`)
/// eliminates the interpreter switch/loop while keeping the dynamic residual branch.
#[test]
fn stack_vm_dynamic_branch_preserved() {
    // PC 0: PUSH_A(1)
    // PC 1: JZ 7   (7, 7)
    // PC 3: PUSH_A(1), PUSH_B(2), ADD(3), HALT(0)
    // PC 7: PUSH_B(2), PUSHK(5), 7, ADD(3), HALT(0)
    let code: [u8; 12] = [1, 7, 7, 1, 2, 3, 0, 2, 5, 7, 3, 0];
    let image = BytesImage::new()
        .with_span(CODE_ADDR, code, Mutability::ReadOnly)
        .with_number_offset(0);
    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);
    let (vm, program_arg, _, _) = build_stack_vm(false);
    let code_ptr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);

    let outcome = Specializer::new(&vm, &ctx)
        .with_method(11)
        .with_entry_binding(program_arg, Value::Addr(code_ptr))
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected dynamic-branch VM devirtualization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);

    // Build direct reference: if a == 0 { b + 7 } else { a + b }
    let mut b = Builder::new(3);
    let _p = b.arg(0, MockType::Ptr);
    let a = b.arg(1, MockType::I32);
    let y = b.arg(2, MockType::I32);
    let _sp = b.entry_sp();
    let b0 = b.block();
    let bt = b.block();
    let bf = b.block();
    let z = b.i32_const(b0, 0);
    b.op(
        b0,
        SsaOp::BranchCmp {
            left: a,
            right: z,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: bt,
            false_target: bf,
        },
    );
    let c7 = b.i32_const(bt, 7);
    let r_t = b.val(bt, MockType::I32);
    b.op(
        bt,
        SsaOp::Add {
            dest: r_t,
            left: y,
            right: c7,
            flags: None,
        },
    );
    b.op(
        bt,
        SsaOp::Return {
            value: Some(r_t),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    let r_f = b.val(bf, MockType::I32);
    b.op(
        bf,
        SsaOp::Add {
            dest: r_f,
            left: a,
            right: y,
            flags: None,
        },
    );
    b.op(
        bf,
        SsaOp::Return {
            value: Some(r_f),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    let reference = b.finish();
    assert_equivalent(&reference, &spec.function);
}

/// Bytecode VM with a genuine dynamic loop (`while (a > 0) { a = a - 1; } return a;`)
/// eliminates the VM switch while preserving a clean native residual loop backedge.
#[test]
fn stack_vm_genuine_bytecode_loop_preserved() {
    // PC 0: PUSH_A(1)
    // PC 1: JGT 4  (8, 4)
    // PC 3: HALT(0)
    // PC 4: PUSHK(5), 1, SUB(6), JGT 4 (8, 4), HALT(0)
    let code: [u8; 10] = [1, 8, 4, 0, 5, 1, 6, 8, 4, 0];
    let image = BytesImage::new()
        .with_span(CODE_ADDR, code, Mutability::ReadOnly)
        .with_number_offset(0);
    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);
    let (vm, program_arg, _, _) = build_stack_vm(false);
    let code_ptr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);

    let outcome = Specializer::new(&vm, &ctx)
        .with_method(12)
        .with_entry_binding(program_arg, Value::Addr(code_ptr))
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected looping VM devirtualization to succeed, got {outcome:?}");
    };
    // Original had 1 loop + 1 switch (= 2 dispatches); residual has 1 clean native loop, 0 switches!
    assert!(
        spec.metrics.residual_dispatches < spec.metrics.original_dispatches,
        "expected switch removal: {:?}",
        spec.metrics
    );
    for (_, _, instr) in spec.function.iter_instructions() {
        assert!(
            !matches!(instr.op(), SsaOp::Switch { .. }),
            "VM switch must be completely eliminated"
        );
    }

    // Reference: while a > 0 { a = a - 1 } return a
    let mut b = Builder::new(3);
    let _p = b.arg(0, MockType::Ptr);
    let a = b.arg(1, MockType::I32);
    let _y = b.arg(2, MockType::I32);
    let _sp = b.entry_sp();
    let b0 = b.block();
    let bl = b.block();
    let bbody = b.block();
    let bexit = b.block();
    b.op(b0, SsaOp::Jump { target: bl });
    let cur = b.phi(bl, MockType::I32);
    let z = b.i32_const(bl, 0);
    b.op(
        bl,
        SsaOp::BranchCmp {
            left: cur,
            right: z,
            cmp: CmpKind::Gt,
            unsigned: false,
            true_target: bbody,
            false_target: bexit,
        },
    );
    let c1 = b.i32_const(bbody, 1);
    let next = b.val(bbody, MockType::I32);
    b.op(
        bbody,
        SsaOp::Sub {
            dest: next,
            left: cur,
            right: c1,
            flags: None,
        },
    );
    b.op(bbody, SsaOp::Jump { target: bl });
    b.op(
        bexit,
        SsaOp::Return {
            value: Some(cur),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    b.add_phi_operand(bl, cur, a, b0);
    b.add_phi_operand(bl, cur, next, bbody);
    let reference = b.finish();
    assert_equivalent(&reference, &spec.function);
}

/// A dynamic loop carrying a diverging static counter (`i = 0, 1, 2, ...`)
/// triggers finite value-set generalization once `SpecContextsPerBlock` is hit,
/// demoting `i` to a dynamic phi and converging soundly without truncation.
#[test]
fn generalization_demotes_diverging_static_counter() {
    // CFF-wrapped loop: state=1 initializes i=0, n=arg0; state=2 loops while n>0 { i+=1; n-=1 }; state=3 returns i.
    let mut b = Builder::new(1);
    let n_in = b.arg(0, MockType::I32);
    let b0 = b.block();
    let b_disp = b.block();
    let b_loop = b.block();
    let b_step = b.block();
    let b_done = b.block();
    let b_exit = b.block();

    let s1 = b.i32_const(b0, 1);
    let z0 = b.i32_const(b0, 0);
    b.op(b0, SsaOp::Jump { target: b_disp });

    let st = b.phi(b_disp, MockType::I32);
    let i_phi = b.phi(b_disp, MockType::I32);
    let n_phi = b.phi(b_disp, MockType::I32);
    let cases = SwitchCases::keyed([(1, b_loop), (2, b_exit)]).unwrap();
    b.op(
        b_disp,
        SsaOp::Switch {
            value: st,
            cases,
            default: b_exit,
        },
    );

    let zero = b.i32_const(b_loop, 0);
    b.op(
        b_loop,
        SsaOp::BranchCmp {
            left: n_phi,
            right: zero,
            cmp: CmpKind::Gt,
            unsigned: false,
            true_target: b_step,
            false_target: b_done,
        },
    );

    let c1 = b.i32_const(b_step, 1);
    let i_next = b.val(b_step, MockType::I32);
    b.op(
        b_step,
        SsaOp::Add {
            dest: i_next,
            left: i_phi,
            right: c1,
            flags: None,
        },
    );
    let n_next = b.val(b_step, MockType::I32);
    b.op(
        b_step,
        SsaOp::Sub {
            dest: n_next,
            left: n_phi,
            right: c1,
            flags: None,
        },
    );
    let s1_again = b.i32_const(b_step, 1);
    b.op(b_step, SsaOp::Jump { target: b_disp });

    let s2 = b.i32_const(b_done, 2);
    b.op(b_done, SsaOp::Jump { target: b_disp });

    b.op(
        b_exit,
        SsaOp::Return {
            value: Some(i_phi),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    b.add_phi_operand(b_disp, st, s1, b0);
    b.add_phi_operand(b_disp, st, s1_again, b_step);
    b.add_phi_operand(b_disp, st, s2, b_done);
    b.add_phi_operand(b_disp, i_phi, z0, b0);
    b.add_phi_operand(b_disp, i_phi, i_next, b_step);
    b.add_phi_operand(b_disp, i_phi, i_phi, b_done);
    b.add_phi_operand(b_disp, n_phi, n_in, b0);
    b.add_phi_operand(b_disp, n_phi, n_next, b_step);
    b.add_phi_operand(b_disp, n_phi, n_phi, b_done);

    let ssa = b.finish();
    let budget = WorkBudget::DEFAULT.with_limit(Budget::SpecContextsPerBlock, 6);
    let ctx = AnalysisContext::new(LE_MACHINE).with_budget(budget);
    let outcome = Specializer::new(&ssa, &ctx).with_method(13).run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected generalization to converge, got {outcome:?}");
    };
    assert!(spec.metrics.generalizations >= 1);
    assert!(spec.metrics.residual_dispatches < spec.metrics.original_dispatches);
    assert_equivalent(&ssa, &spec.function);
}

/// Host providing helper handler bodies for interprocedural specialization.
struct HandlerHost {
    bodies: BTreeMap<u32, SsaFunction<MockTarget>>,
    addrs: BTreeMap<u64, u32>,
}

impl CallResolver<MockTarget> for HandlerHost {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        self.bodies.get(method)
    }

    fn method_at_address(&self, address: Address, _memory: CodeMemory<'_>) -> Option<u32> {
        let addr = address.image_address()?;
        self.addrs.get(&addr).copied()
    }
}

impl ProcessEnvironment<MockTarget> for HandlerHost {}

impl CodeRelifter<MockTarget> for HandlerHost {}

/// Handler-table VM calling helper functions through an indirect function-pointer
/// table in read-only memory (`handlers[op](acc, x)`) inlines the handlers and
/// eliminates the indirect calls and dispatch loop.
#[test]
fn handler_table_callee_inlining_devirtualized() {
    // Helper 100 (at 0x3000): fn(acc, x) -> acc + x
    let h_add = {
        let mut b = Builder::new(2);
        let acc = b.arg(0, MockType::I32);
        let x = b.arg(1, MockType::I32);
        let b0 = b.block();
        let sum = b.val(b0, MockType::I32);
        b.op(
            b0,
            SsaOp::Add {
                dest: sum,
                left: acc,
                right: x,
                flags: None,
            },
        );
        b.op(
            b0,
            SsaOp::Return {
                value: Some(sum),
                results: Box::default(),
                state: Box::default(),
                transfer: None,
            },
        );
        b.finish()
    };
    // Helper 101 (at 0x3100): fn(acc, x) -> acc ^ x
    let h_xor = {
        let mut b = Builder::new(2);
        let acc = b.arg(0, MockType::I32);
        let x = b.arg(1, MockType::I32);
        let b0 = b.block();
        let out = b.val(b0, MockType::I32);
        b.op(
            b0,
            SsaOp::Xor {
                dest: out,
                left: acc,
                right: x,
                flags: None,
            },
        );
        b.op(
            b0,
            SsaOp::Return {
                value: Some(out),
                results: Box::default(),
                state: Box::default(),
                transfer: None,
            },
        );
        b.finish()
    };

    // Handler table at 0x4000: [0x3000u64, 0x3100u64]
    // Bytecode at 0x2000: [0, 1, 255] -> h_add(acc, x) then h_xor(acc, x) then halt
    let mut table = Vec::new();
    table.extend_from_slice(&0x3000u64.to_le_bytes());
    table.extend_from_slice(&0x3100u64.to_le_bytes());
    let image = BytesImage::new()
        .with_span(CODE_ADDR, [0u8, 1u8, 255u8], Mutability::ReadOnly)
        .with_span(0x4000, table, Mutability::ReadOnly)
        .with_number_offset(0);

    let mut host = HandlerHost {
        bodies: BTreeMap::new(),
        addrs: BTreeMap::new(),
    };
    host.bodies.insert(100, h_add);
    host.bodies.insert(101, h_xor);
    host.addrs.insert(0x3000, 100);
    host.addrs.insert(0x3100, 101);

    // Interpreter: pc=0, acc=a; loop: op = code[pc]; if op == 255 return acc;
    // fptr = table[op]; acc = fptr(acc, b); pc++;
    let mut b = Builder::new(3);
    let prog = b.arg(0, MockType::Ptr);
    let a = b.arg(1, MockType::I32);
    let y = b.arg(2, MockType::I32);
    let b0 = b.block();
    let bl = b.block();
    let bstep = b.block();
    let bexit = b.block();

    let z = b.i32_const(b0, 0);
    b.op(b0, SsaOp::Jump { target: bl });

    let pc = b.phi(bl, MockType::I32);
    let acc = b.phi(bl, MockType::I32);
    let op_ptr = b.ptr_index(bl, prog, pc, 1, 0);
    let op = b.load(bl, op_ptr, MockType::U8, false);
    let halt_k = b.val(bl, MockType::U8);
    b.op(
        bl,
        SsaOp::Const {
            dest: halt_k,
            value: ConstValue::U8(255),
        },
    );
    b.op(
        bl,
        SsaOp::BranchCmp {
            left: op,
            right: halt_k,
            cmp: CmpKind::Eq,
            unsigned: true,
            true_target: bexit,
            false_target: bstep,
        },
    );

    let tbl_base = b.u64_const(bstep, 0x4000);
    let idx = b.val(bstep, MockType::I32);
    b.op(
        bstep,
        SsaOp::IntConv {
            dest: idx,
            operand: op,
            target: MockType::I32,
            overflow_check: false,
            unsigned: true,
        },
    );
    let slot = b.ptr_index(bstep, tbl_base, idx, 8, 0);
    let fptr = b.load(bstep, slot, MockType::U64, false);
    let acc_next = b.val(bstep, MockType::I32);
    b.op(
        bstep,
        SsaOp::Call(Box::new(CallData::new(
            Some(acc_next),
            Callee::Indirect { fptr, signature: 0 },
            vec![acc, y],
        ))),
    );
    let c1 = b.i32_const(bstep, 1);
    let pc_next = b.val(bstep, MockType::I32);
    b.op(
        bstep,
        SsaOp::Add {
            dest: pc_next,
            left: pc,
            right: c1,
            flags: None,
        },
    );
    b.op(bstep, SsaOp::Jump { target: bl });

    b.op(
        bexit,
        SsaOp::Return {
            value: Some(acc),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    b.add_phi_operand(bl, pc, z, b0);
    b.add_phi_operand(bl, pc, pc_next, bstep);
    b.add_phi_operand(bl, acc, a, b0);
    b.add_phi_operand(bl, acc, acc_next, bstep);
    let interp = b.finish();

    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);
    let code_ptr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);
    let outcome = Specializer::new(&interp, &ctx)
        .with_host(&host)
        .with_method(14)
        .with_entry_binding(prog, Value::Addr(code_ptr))
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected handler-table devirtualization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);
    // Verify no residual calls remain.
    for (_, _, instr) in spec.function.iter_instructions() {
        assert!(
            instr.op().as_call().is_none(),
            "all handler calls must be inlined: {:?}",
            instr.op()
        );
    }

    // Reference: (a + b) ^ b
    let mut rb = Builder::new(3);
    let _p = rb.arg(0, MockType::Ptr);
    let ra = rb.arg(1, MockType::I32);
    let ry = rb.arg(2, MockType::I32);
    let rb0 = rb.block();
    let rsum = rb.val(rb0, MockType::I32);
    rb.op(
        rb0,
        SsaOp::Add {
            dest: rsum,
            left: ra,
            right: ry,
            flags: None,
        },
    );
    let rxor = rb.val(rb0, MockType::I32);
    rb.op(
        rb0,
        SsaOp::Xor {
            dest: rxor,
            left: rsum,
            right: ry,
            flags: None,
        },
    );
    rb.op(
        rb0,
        SsaOp::Return {
            value: Some(rxor),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    assert_equivalent(&rb.finish(), &spec.function);
}

/// Soundness control: volatile memory accesses are never forwarded or elided,
/// so a VM whose `pc`/`sp`/`stack` are marked volatile refuses to fold them away.
#[test]
fn volatile_vm_state_is_not_folded_away() {
    let code: [u8; 7] = [1, 2, 3, 5, 2, 4, 0];
    let image = BytesImage::new()
        .with_span(CODE_ADDR, code, Mutability::ReadOnly)
        .with_number_offset(0);
    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);
    let (vm, program_arg, _, _) = build_stack_vm(true);
    let code_ptr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);

    let outcome = Specializer::new(&vm, &ctx)
        .with_method(15)
        .with_entry_binding(program_arg, Value::Addr(code_ptr))
        .run();
    match outcome {
        SpecializationOutcome::Refused(SpecializationRefusal::NotProfitable(_)) => {}
        other => panic!("expected volatile VM to refuse folding (NotProfitable), got {other:?}"),
    }
}

/// Soundness control: exhausting `SpecSteps` or tripping `Interrupt` rolls
/// back cleanly without emitting a partial or truncated residual body.
#[test]
fn budget_exhaustion_and_cancellation_roll_back_cleanly() {
    let code: [u8; 7] = [1, 2, 3, 5, 2, 4, 0];
    let image = BytesImage::new()
        .with_span(CODE_ADDR, code, Mutability::ReadOnly)
        .with_number_offset(0);
    let (vm, program_arg, _, _) = build_stack_vm(false);
    let code_ptr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);

    // Tight step budget refuses with Exhausted(SpecSteps).
    let tight = WorkBudget::DEFAULT.with_limit(Budget::SpecSteps, 5);
    let ctx_tight = AnalysisContext::new(LE_MACHINE)
        .with_image(&image)
        .with_budget(tight);
    let outcome = Specializer::new(&vm, &ctx_tight)
        .with_method(16)
        .with_entry_binding(program_arg, Value::Addr(code_ptr))
        .with_config(SpecializationConfig {
            require_profitable: false,
            ..SpecializationConfig::default()
        })
        .run();
    assert!(
        matches!(
            outcome,
            SpecializationOutcome::Refused(SpecializationRefusal::Exhausted(ex))
                if ex.budget == Budget::SpecSteps
        ),
        "expected SpecSteps exhaustion, got {outcome:?}"
    );

    // Owner interrupt refuses with Cancelled.
    let interrupt = TripsAt::new(1);
    let ctx_cancel = AnalysisContext::new(LE_MACHINE)
        .with_image(&image)
        .with_interrupt(&interrupt);
    let outcome_cancel = Specializer::new(&vm, &ctx_cancel)
        .with_method(17)
        .with_entry_binding(program_arg, Value::Addr(code_ptr))
        .run();
    assert!(
        matches!(
            outcome_cancel,
            SpecializationOutcome::Refused(SpecializationRefusal::Cancelled)
        ),
        "expected Cancelled, got {outcome_cancel:?}"
    );
}

/// Memory-backed CFF: the dispatcher state lives in a stack slot rather than a
/// phi node, with a dynamic branch choosing the next state.
#[test]
fn memory_backed_cff_state_machine_eliminated() {
    let mut b = Builder::new(2);
    let sp = b.entry_sp();
    let a = b.arg(0, MockType::I32);
    let y = b.arg(1, MockType::I32);

    let b0 = b.block();
    let b_disp = b.block();
    let b_s0 = b.block();
    let b_s0_t = b.block();
    let b_s0_f = b.block();
    let b_s1 = b.block();
    let b_s2 = b.block();
    let b_done = b.block();

    let st_slot = b.ptr_add(b0, sp, -8);
    let acc_slot = b.ptr_add(b0, sp, -12);
    let c0 = b.i32_const(b0, 0);
    b.store(b0, st_slot, c0, MockType::I32, false);
    b.store(b0, acc_slot, a, MockType::I32, false);
    b.op(b0, SsaOp::Jump { target: b_disp });

    let st = b.load(b_disp, st_slot, MockType::I32, false);
    b.op(
        b_disp,
        SsaOp::Switch {
            value: st,
            cases: SwitchCases::dense(vec![b_s0, b_s1, b_s2]),
            default: b_done,
        },
    );

    // State 0: dynamic branch on a == 0 -> state 1 else state 2
    let z0 = b.i32_const(b_s0, 0);
    b.op(
        b_s0,
        SsaOp::BranchCmp {
            left: a,
            right: z0,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: b_s0_t,
            false_target: b_s0_f,
        },
    );
    let c1 = b.i32_const(b_s0_t, 1);
    b.store(b_s0_t, st_slot, c1, MockType::I32, false);
    b.op(b_s0_t, SsaOp::Jump { target: b_disp });
    let c2 = b.i32_const(b_s0_f, 2);
    b.store(b_s0_f, st_slot, c2, MockType::I32, false);
    b.op(b_s0_f, SsaOp::Jump { target: b_disp });

    // State 1: acc = y + 9; state = 3
    let k9 = b.i32_const(b_s1, 9);
    let v1 = b.val(b_s1, MockType::I32);
    b.op(
        b_s1,
        SsaOp::Add {
            dest: v1,
            left: y,
            right: k9,
            flags: None,
        },
    );
    b.store(b_s1, acc_slot, v1, MockType::I32, false);
    let c3a = b.i32_const(b_s1, 3);
    b.store(b_s1, st_slot, c3a, MockType::I32, false);
    b.op(b_s1, SsaOp::Jump { target: b_disp });

    // State 2: acc = acc ^ y; state = 3
    let cur = b.load(b_s2, acc_slot, MockType::I32, false);
    let v2 = b.val(b_s2, MockType::I32);
    b.op(
        b_s2,
        SsaOp::Xor {
            dest: v2,
            left: cur,
            right: y,
            flags: None,
        },
    );
    b.store(b_s2, acc_slot, v2, MockType::I32, false);
    let c3b = b.i32_const(b_s2, 3);
    b.store(b_s2, st_slot, c3b, MockType::I32, false);
    b.op(b_s2, SsaOp::Jump { target: b_disp });

    let out = b.load(b_done, acc_slot, MockType::I32, false);
    b.op(
        b_done,
        SsaOp::Return {
            value: Some(out),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    let orig = b.finish();
    let ctx = AnalysisContext::new(LE_MACHINE);
    let outcome = Specializer::new(&orig, &ctx).with_method(18).run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected memory-backed CFF removal to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);

    // Reference: if a == 0 { y + 9 } else { a ^ y }
    let mut rb = Builder::new(2);
    let ra = rb.arg(0, MockType::I32);
    let ry = rb.arg(1, MockType::I32);
    let rb0 = rb.block();
    let rbt = rb.block();
    let rbf = rb.block();
    let rz = rb.i32_const(rb0, 0);
    rb.op(
        rb0,
        SsaOp::BranchCmp {
            left: ra,
            right: rz,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: rbt,
            false_target: rbf,
        },
    );
    let r9 = rb.i32_const(rbt, 9);
    let radd = rb.val(rbt, MockType::I32);
    rb.op(
        rbt,
        SsaOp::Add {
            dest: radd,
            left: ry,
            right: r9,
            flags: None,
        },
    );
    rb.op(
        rbt,
        SsaOp::Return {
            value: Some(radd),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    let rxor = rb.val(rbf, MockType::I32);
    rb.op(
        rbf,
        SsaOp::Xor {
            dest: rxor,
            left: ra,
            right: ry,
            flags: None,
        },
    );
    rb.op(
        rbf,
        SsaOp::Return {
            value: Some(rxor),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    assert_equivalent(&rb.finish(), &spec.function);
}

/// Register/context-struct VM with rolling-key XOR bytecode:
/// `op = code[pc] ^ key; key = (key * 3 + 7) & 0xff`.
/// Computes `r0 = a; r1 = b; r2 = r0 ^ r1; r3 = r0 & r1; r0 = r2 + r3; return r0`.
#[test]
fn register_vm_with_rolling_key_bytecode_devirtualized() {
    // Plain bytecode: [OP_XOR(1), OP_AND(2), OP_ADD_R2_R3(3), OP_HALT(0)]
    // Encrypt with rolling key starting at 0x35: key_next = (key * 3 + 7) & 0xff.
    let plain: [u8; 4] = [1, 2, 3, 0];
    let mut enc = [0u8; 4];
    let mut k: u8 = 0x35;
    for (dst, &p) in enc.iter_mut().zip(plain.iter()) {
        *dst = p ^ k;
        k = k.wrapping_mul(3).wrapping_add(7);
    }

    let mut b = Builder::new(3);
    let sp = b.entry_sp();
    let code_arg = b.arg(0, MockType::Ptr);
    let a = b.arg(1, MockType::I32);
    let y = b.arg(2, MockType::I32);

    let b0 = b.block();
    let b_loop = b.block();
    let b_halt = b.block();
    let b_xor = b.block();
    let b_and = b.block();
    let b_add = b.block();
    let b_bad = b.block();

    // Virtual registers on stack: r0 at sp-16, r1 at sp-12, r2 at sp-8, r3 at sp-4
    let r0_s = b.ptr_add(b0, sp, -16);
    let r1_s = b.ptr_add(b0, sp, -12);
    let r2_s = b.ptr_add(b0, sp, -8);
    let r3_s = b.ptr_add(b0, sp, -4);
    b.store(b0, r0_s, a, MockType::I32, false);
    b.store(b0, r1_s, y, MockType::I32, false);
    let pc0 = b.i32_const(b0, 0);
    let key0 = b.i32_const(b0, 0x35);
    b.op(b0, SsaOp::Jump { target: b_loop });

    let pc = b.phi(b_loop, MockType::I32);
    let key = b.phi(b_loop, MockType::I32);
    let ptr = b.ptr_index(b_loop, code_arg, pc, 1, 0);
    let raw_u8 = b.load(b_loop, ptr, MockType::U8, false);
    let raw = b.val(b_loop, MockType::I32);
    b.op(
        b_loop,
        SsaOp::IntConv {
            dest: raw,
            operand: raw_u8,
            target: MockType::I32,
            overflow_check: false,
            unsigned: true,
        },
    );
    let op = b.val(b_loop, MockType::I32);
    b.op(
        b_loop,
        SsaOp::Xor {
            dest: op,
            left: raw,
            right: key,
            flags: None,
        },
    );
    let c1 = b.i32_const(b_loop, 1);
    let pc_next = b.val(b_loop, MockType::I32);
    b.op(
        b_loop,
        SsaOp::Add {
            dest: pc_next,
            left: pc,
            right: c1,
            flags: None,
        },
    );
    let c3 = b.i32_const(b_loop, 3);
    let kmul = b.val(b_loop, MockType::I32);
    b.op(
        b_loop,
        SsaOp::Mul {
            dest: kmul,
            left: key,
            right: c3,
            flags: None,
        },
    );
    let c7 = b.i32_const(b_loop, 7);
    let kadd = b.val(b_loop, MockType::I32);
    b.op(
        b_loop,
        SsaOp::Add {
            dest: kadd,
            left: kmul,
            right: c7,
            flags: None,
        },
    );
    let mask = b.i32_const(b_loop, 0xff);
    let key_next = b.val(b_loop, MockType::I32);
    b.op(
        b_loop,
        SsaOp::And {
            dest: key_next,
            left: kadd,
            right: mask,
            flags: None,
        },
    );
    b.op(
        b_loop,
        SsaOp::Switch {
            value: op,
            cases: SwitchCases::dense(vec![b_halt, b_xor, b_and, b_add]),
            default: b_bad,
        },
    );

    let out = b.load(b_halt, r0_s, MockType::I32, false);
    b.op(
        b_halt,
        SsaOp::Return {
            value: Some(out),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    let x0 = b.load(b_xor, r0_s, MockType::I32, false);
    let x1 = b.load(b_xor, r1_s, MockType::I32, false);
    let xv = b.val(b_xor, MockType::I32);
    b.op(
        b_xor,
        SsaOp::Xor {
            dest: xv,
            left: x0,
            right: x1,
            flags: None,
        },
    );
    b.store(b_xor, r2_s, xv, MockType::I32, false);
    b.op(b_xor, SsaOp::Jump { target: b_loop });

    let n0 = b.load(b_and, r0_s, MockType::I32, false);
    let n1 = b.load(b_and, r1_s, MockType::I32, false);
    let nv = b.val(b_and, MockType::I32);
    b.op(
        b_and,
        SsaOp::And {
            dest: nv,
            left: n0,
            right: n1,
            flags: None,
        },
    );
    b.store(b_and, r3_s, nv, MockType::I32, false);
    b.op(b_and, SsaOp::Jump { target: b_loop });

    let s2 = b.load(b_add, r2_s, MockType::I32, false);
    let s3 = b.load(b_add, r3_s, MockType::I32, false);
    let sv = b.val(b_add, MockType::I32);
    b.op(
        b_add,
        SsaOp::Add {
            dest: sv,
            left: s2,
            right: s3,
            flags: None,
        },
    );
    b.store(b_add, r0_s, sv, MockType::I32, false);
    b.op(b_add, SsaOp::Jump { target: b_loop });

    let neg1 = b.i32_const(b_bad, -1);
    b.op(
        b_bad,
        SsaOp::Return {
            value: Some(neg1),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    b.add_phi_operand(b_loop, pc, pc0, b0);
    b.add_phi_operand(b_loop, pc, pc_next, b_xor);
    b.add_phi_operand(b_loop, pc, pc_next, b_and);
    b.add_phi_operand(b_loop, pc, pc_next, b_add);
    b.add_phi_operand(b_loop, key, key0, b0);
    b.add_phi_operand(b_loop, key, key_next, b_xor);
    b.add_phi_operand(b_loop, key, key_next, b_and);
    b.add_phi_operand(b_loop, key, key_next, b_add);

    let vm = b.finish();
    let image = BytesImage::new()
        .with_span(CODE_ADDR, enc, Mutability::ReadOnly)
        .with_number_offset(0);
    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);
    let code_ptr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);

    let outcome = Specializer::new(&vm, &ctx)
        .with_method(19)
        .with_entry_binding(code_arg, Value::Addr(code_ptr))
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected rolling-key register VM devirtualization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);
    assert_eq!(spec.function.block_count(), 1);

    // Reference: (a ^ b) + (a & b)
    let mut rb = Builder::new(3);
    let ra = rb.arg(1, MockType::I32);
    let ry = rb.arg(2, MockType::I32);
    let rb0 = rb.block();
    let rx = rb.val(rb0, MockType::I32);
    rb.op(
        rb0,
        SsaOp::Xor {
            dest: rx,
            left: ra,
            right: ry,
            flags: None,
        },
    );
    let rn = rb.val(rb0, MockType::I32);
    rb.op(
        rb0,
        SsaOp::And {
            dest: rn,
            left: ra,
            right: ry,
            flags: None,
        },
    );
    let rs = rb.val(rb0, MockType::I32);
    rb.op(
        rb0,
        SsaOp::Add {
            dest: rs,
            left: rx,
            right: rn,
            flags: None,
        },
    );
    rb.op(
        rb0,
        SsaOp::Return {
            value: Some(rs),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    assert_equivalent(&rb.finish(), &spec.function);
}

/// Pre-decoded bytecode seeded through `with_initial_bytes` (e.g. from an
/// earlier static-execution pass over a decryption stub) devirtualizes without
/// requiring the bytecode to sit in read-only image sections.
#[test]
fn predecoded_bytecode_via_initial_bytes_devirtualized() {
    let code: [u8; 7] = [1, 2, 3, 5, 2, 4, 0];
    // Mark CODE_ADDR as mutable zeros in the image so reads cannot come from
    // immutable image bytes and must be supplied by `with_initial_bytes`.
    let image = BytesImage::new()
        .with_span(CODE_ADDR, [0u8; 7], Mutability::Writable)
        .with_number_offset(0);
    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);
    let (vm, program_arg, _, _) = build_stack_vm(false);
    let buf_addr = Address::new(Root::Symbol, CODE_ADDR.cast_signed(), PointerSize::Bit64);

    let outcome = Specializer::new(&vm, &ctx)
        .with_method(20)
        .with_entry_binding(program_arg, Value::Addr(buf_addr))
        .with_initial_bytes(buf_addr, &code)
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected pre-decoded bytecode devirtualization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);
    assert_eq!(spec.function.block_count(), 1);
    assert_equivalent(&build_reference_add_mul2(), &spec.function);
}

/// Soundness control: an unresolved dynamic store to non-private memory
/// invalidates static cells stored in non-private memory while preserving
/// private stack cells, keeping concrete behavior identical.
#[test]
fn aliasing_dynamic_store_invalidates_static_cells_soundly() {
    // fn(p: ptr, q: ptr, x: i32) -> i32:
    //   *p = 10;
    //   local_slot = 5;
    //   *q = x;          // may alias *p, cannot alias private local_slot
    //   return *p + local_slot;
    let mut b = Builder::new(3);
    let sp = b.entry_sp();
    let p = b.arg(0, MockType::Ptr);
    let q = b.arg(1, MockType::Ptr);
    let x = b.arg(2, MockType::I32);

    let b0 = b.block();
    let c10 = b.i32_const(b0, 10);
    b.store(b0, p, c10, MockType::I32, false);
    let slot = b.ptr_add(b0, sp, -8);
    let c5 = b.i32_const(b0, 5);
    b.store(b0, slot, c5, MockType::I32, false);
    b.store(b0, q, x, MockType::I32, false);
    let pv = b.load(b0, p, MockType::I32, false);
    let lv = b.load(b0, slot, MockType::I32, false);
    let sum = b.val(b0, MockType::I32);
    b.op(
        b0,
        SsaOp::Add {
            dest: sum,
            left: pv,
            right: lv,
            flags: None,
        },
    );
    b.op(
        b0,
        SsaOp::Return {
            value: Some(sum),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    let orig = b.finish();
    let ctx = AnalysisContext::new(LE_MACHINE);
    let outcome = Specializer::new(&orig, &ctx)
        .with_method(21)
        .with_config(SpecializationConfig {
            require_profitable: false,
            ..SpecializationConfig::default()
        })
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected aliasing store specialization to succeed cleanly, got {outcome:?}");
    };
    // The load from `*p` MUST remain in the residual function (because `*q = x`
    // may alias `*p`), while the private stack load of `local_slot` folded to 5.
    let loads = spec
        .function
        .iter_instructions()
        .filter(|(_, _, ins)| matches!(ins.op(), SsaOp::LoadIndirect { .. }))
        .count();
    assert_eq!(loads, 1, "load from potentially-aliased *p must remain");

    // Verify concrete equivalence for both aliasing (p == q) and non-aliasing (p != q)
    // using `StaticExecution` as an independent concrete evaluator.
    for (p_addr, q_addr, x_val, expected) in [
        (0x4000u64, 0x4000u64, 42i32, 47i32),
        (0x4000u64, 0x4010u64, 42i32, 15i32),
        (0x4000u64, 0x4000u64, -5i32, 0i32),
    ] {
        let args = [
            (ConstValue::U64(p_addr), MockType::Ptr),
            (ConstValue::U64(q_addr), MockType::Ptr),
            (ConstValue::I32(x_val), MockType::I32),
        ];
        assert_eq!(
            eval_via_static_exec(&orig, &ctx, &args),
            Some(ConstValue::I32(expected)),
            "orig mismatch for p={p_addr:#x}, q={q_addr:#x}, x={x_val}"
        );
        assert_eq!(
            eval_via_static_exec(&spec.function, &ctx, &args),
            Some(ConstValue::I32(expected)),
            "spec mismatch for p={p_addr:#x}, q={q_addr:#x}, x={x_val}"
        );
    }
}

/// Multi-def flag-producing arithmetic (`Sub { flags: Some(f) }` + `BranchFlags`)
/// folds static dispatcher flag tests while preserving dynamic flag branches.
#[test]
fn flag_producing_branch_flags_specialized_soundly() {
    let mut b = Builder::new(2);
    let a = b.arg(0, MockType::I32);
    let y = b.arg(1, MockType::I32);

    let b0 = b.block();
    let b_disp = b.block();
    let b_s1 = b.block();
    let b_s2 = b.block();
    let b_eq = b.block();
    let b_ne = b.block();

    let s1 = b.i32_const(b0, 1);
    b.op(b0, SsaOp::Jump { target: b_disp });

    let st = b.phi(b_disp, MockType::I32);
    let c1 = b.i32_const(b_disp, 1);
    let diff1 = b.val(b_disp, MockType::I32);
    let fl1 = b.val(b_disp, MockType::I32);
    b.op(
        b_disp,
        SsaOp::Sub {
            dest: diff1,
            left: st,
            right: c1,
            flags: Some(fl1),
        },
    );
    b.op(
        b_disp,
        SsaOp::BranchFlags {
            flags: fl1,
            condition: FlagCondition::Zero,
            true_target: b_s1,
            false_target: b_s2,
        },
    );

    // State 1 transitions statically to state 2.
    let s2 = b.i32_const(b_s1, 2);
    b.op(b_s1, SsaOp::Jump { target: b_disp });

    // State 2 tests dynamic `a - y == 0` via flags.
    let diff2 = b.val(b_s2, MockType::I32);
    let fl2 = b.val(b_s2, MockType::I32);
    b.op(
        b_s2,
        SsaOp::Sub {
            dest: diff2,
            left: a,
            right: y,
            flags: Some(fl2),
        },
    );
    b.op(
        b_s2,
        SsaOp::BranchFlags {
            flags: fl2,
            condition: FlagCondition::Zero,
            true_target: b_eq,
            false_target: b_ne,
        },
    );

    let r_eq = b.i32_const(b_eq, 100);
    b.op(
        b_eq,
        SsaOp::Return {
            value: Some(r_eq),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    b.op(
        b_ne,
        SsaOp::Return {
            value: Some(diff2),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    b.add_phi_operand(b_disp, st, s1, b0);
    b.add_phi_operand(b_disp, st, s2, b_s1);

    let orig = b.finish();
    let ctx = AnalysisContext::new(LE_MACHINE);
    let outcome = Specializer::new(&orig, &ctx)
        .with_method(22)
        .with_config(SpecializationConfig {
            require_profitable: false,
            ..SpecializationConfig::default()
        })
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!("expected flag-branch specialization to succeed, got {outcome:?}");
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);

    // Verify concrete equivalence across equal and unequal `(a, y)` pairs
    // using `StaticExecution` as an independent concrete evaluator.
    for (av, yv, expected) in [(0i32, 0i32, 100i32), (7, 7, 100), (10, 3, 7), (-2, 5, -7)] {
        let args = [
            (ConstValue::I32(av), MockType::I32),
            (ConstValue::I32(yv), MockType::I32),
        ];
        assert_eq!(
            eval_via_static_exec(&orig, &ctx, &args),
            Some(ConstValue::I32(expected)),
            "orig mismatch for a={av}, y={yv}"
        );
        assert_eq!(
            eval_via_static_exec(&spec.function, &ctx, &args),
            Some(ConstValue::I32(expected)),
            "spec mismatch for a={av}, y={yv}"
        );
    }
}

/// Evaluates `callee` concretely on `args` via `StaticExecution` inside a
/// single-block caller wrapper, serving as an independent concrete oracle.
fn eval_via_static_exec(
    callee: &SsaFunction<MockTarget>,
    ctx: &AnalysisContext<'_>,
    args: &[(ConstValue<MockTarget>, MockType)],
) -> Option<ConstValue<MockTarget>> {
    struct SingleCalleeHost<'a>(&'a SsaFunction<MockTarget>);
    impl CallResolver<MockTarget> for SingleCalleeHost<'_> {
        fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
            (*method == 999).then_some(self.0)
        }
    }

    impl ProcessEnvironment<MockTarget> for SingleCalleeHost<'_> {}

    impl CodeRelifter<MockTarget> for SingleCalleeHost<'_> {}

    let mut caller = Builder::new(0);
    let b0 = caller.block();
    let mut arg_vars = Vec::with_capacity(args.len());
    for (constant, ty) in args {
        let v = caller.val(b0, *ty);
        caller.op(
            b0,
            SsaOp::Const {
                dest: v,
                value: constant.clone(),
            },
        );
        arg_vars.push(v);
    }
    let res = caller.val(b0, MockType::I32);
    caller.op(
        b0,
        SsaOp::Call(Box::new(CallData::new(
            Some(res),
            Callee::Direct(999),
            arg_vars,
        ))),
    );
    caller.op(
        b0,
        SsaOp::Return {
            value: Some(res),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );
    let caller_ssa = caller.finish();
    let host = SingleCalleeHost(callee);
    let facts = StaticExecution::new(&caller_ssa, ctx)
        .with_host(&host)
        .run();
    facts.constant(res).cloned()
}

/// A realigned stack frame (`(sp - 8) & -16 - 64`) combined with a `ConstValue::Symbol`
/// read-only lookup table folds completely without flushing private stack slots.
#[test]
fn symbol_const_table_lookup_and_realigned_stack_frame() {
    // Read-only lookup table at symbol address 0x2000: [10u32, 20u32, 30u32].
    let mut table = Vec::new();
    for val in [10u32, 20, 30] {
        table.extend_from_slice(&val.to_le_bytes());
    }
    let image = BytesImage::new().with_span(0x2000, table, Mutability::ReadOnly);
    let ctx = AnalysisContext::new(LE_MACHINE).with_image(&image);

    let mut b = Builder::new(1);
    let dyn_x = b.arg(0, MockType::I32);
    let sp = b.entry_sp();
    let b0 = b.block();
    let b1 = b.block();
    let b2 = b.block();

    // Realign stack: aligned = inttoptr((ptrtoint(sp - 8) & -16) - 64)
    let off8 = b.val(b0, MockType::Ptr);
    b.op(
        b0,
        SsaOp::PtrAdd {
            dest: off8,
            base: sp,
            index: None,
            stride: 0,
            offset: -8,
            result_type: MockType::Ptr,
        },
    );
    let sp_int = b.val(b0, MockType::U64);
    b.op(
        b0,
        SsaOp::PtrToInt {
            dest: sp_int,
            operand: off8,
            target: MockType::U64,
        },
    );
    let mask = b.val(b0, MockType::U64);
    b.op(
        b0,
        SsaOp::Const {
            dest: mask,
            value: ConstValue::U64(!0xFu64),
        },
    );
    let aligned_int = b.val(b0, MockType::U64);
    b.op(
        b0,
        SsaOp::And {
            dest: aligned_int,
            left: sp_int,
            right: mask,
            flags: None,
        },
    );
    let frame_size = b.val(b0, MockType::U64);
    b.op(
        b0,
        SsaOp::Const {
            dest: frame_size,
            value: ConstValue::U64(64),
        },
    );
    let frame_int = b.val(b0, MockType::U64);
    b.op(
        b0,
        SsaOp::Sub {
            dest: frame_int,
            left: aligned_int,
            right: frame_size,
            flags: None,
        },
    );
    let frame = b.val(b0, MockType::Ptr);
    b.op(
        b0,
        SsaOp::IntToPtr {
            dest: frame,
            operand: frame_int,
            target: MockType::Ptr,
        },
    );

    // Store private index=1 and dynamic x into the realigned frame.
    let idx_slot = b.val(b0, MockType::Ptr);
    b.op(
        b0,
        SsaOp::PtrAdd {
            dest: idx_slot,
            base: frame,
            index: None,
            stride: 0,
            offset: 8,
            result_type: MockType::Ptr,
        },
    );
    let one = b.i32_const(b0, 1);
    b.op(
        b0,
        SsaOp::StoreIndirect {
            addr: idx_slot,
            value: one,
            value_type: MockType::I32,
            access: AccessQualifiers::default(),
        },
    );
    let val_slot = b.val(b0, MockType::Ptr);
    b.op(
        b0,
        SsaOp::PtrAdd {
            dest: val_slot,
            base: frame,
            index: None,
            stride: 0,
            offset: 12,
            result_type: MockType::Ptr,
        },
    );
    b.op(
        b0,
        SsaOp::StoreIndirect {
            addr: val_slot,
            value: dyn_x,
            value_type: MockType::I32,
            access: AccessQualifiers::default(),
        },
    );
    b.op(b0, SsaOp::Jump { target: b1 });

    // B1: load index from realigned frame, index ConstValue::Symbol(0x2000) table,
    // add to dynamic x stored in realigned frame, and branch on constant table value.
    let loaded_idx = b.val(b1, MockType::I32);
    b.op(
        b1,
        SsaOp::LoadIndirect {
            dest: loaded_idx,
            addr: idx_slot,
            value_type: MockType::I32,
            access: AccessQualifiers::default(),
        },
    );
    let sym = b.val(b1, MockType::Ptr);
    b.op(
        b1,
        SsaOp::Const {
            dest: sym,
            value: ConstValue::Symbol(0x2000),
        },
    );
    let entry_addr = b.val(b1, MockType::Ptr);
    b.op(
        b1,
        SsaOp::PtrAdd {
            dest: entry_addr,
            base: sym,
            index: Some(loaded_idx),
            stride: 4,
            offset: 0,
            result_type: MockType::Ptr,
        },
    );
    let table_val = b.val(b1, MockType::I32);
    b.op(
        b1,
        SsaOp::LoadIndirect {
            dest: table_val,
            addr: entry_addr,
            value_type: MockType::I32,
            access: AccessQualifiers::default(),
        },
    );
    let loaded_x = b.val(b1, MockType::I32);
    b.op(
        b1,
        SsaOp::LoadIndirect {
            dest: loaded_x,
            addr: val_slot,
            value_type: MockType::I32,
            access: AccessQualifiers::default(),
        },
    );
    let sum = b.val(b1, MockType::I32);
    b.op(
        b1,
        SsaOp::Add {
            dest: sum,
            left: loaded_x,
            right: table_val,
            flags: None,
        },
    );
    let c20 = b.i32_const(b1, 20);
    b.op(
        b1,
        SsaOp::BranchCmp {
            left: table_val,
            right: c20,
            cmp: CmpKind::Eq,
            unsigned: false,
            true_target: b2,
            false_target: b1,
        },
    );

    b.op(
        b2,
        SsaOp::Return {
            value: Some(sum),
            results: Box::default(),
            state: Box::default(),
            transfer: None,
        },
    );

    let orig = b.finish();
    let outcome = Specializer::new(&orig, &ctx)
        .with_config(SpecializationConfig {
            require_profitable: false,
            ..SpecializationConfig::default()
        })
        .run();
    let SpecializationOutcome::Specialized(spec) = outcome else {
        panic!(
            "expected realigned-stack + symbol-table specialization to succeed, got {outcome:?}"
        );
    };
    assert_eq!(spec.metrics.residual_dispatches, 0);
    // No private-stack stores or symbol table loads should survive.
    let mem_ops = spec
        .function
        .iter_instructions()
        .filter(|(_, _, ins)| {
            matches!(
                ins.op(),
                SsaOp::LoadIndirect { .. } | SsaOp::StoreIndirect { .. }
            )
        })
        .count();
    assert_eq!(
        mem_ops, 0,
        "realigned private stack and symbol-table load should fold away completely:\n{}",
        spec.function
    );
    for x in [-5i32, 0, 7, 100] {
        let args = [(ConstValue::I32(x), MockType::I32)];
        assert_eq!(
            eval_via_static_exec(&spec.function, &ctx, &args),
            Some(ConstValue::I32(x + 20))
        );
    }
}

/// Regression test for S2: two sequential inlined callees at the same call
/// depth must receive distinct `Root::StackFrame` identities and purge their
/// private stack frame on return, so the second callee can never observe a
/// stale stack write left behind by the first callee.
#[test]
fn sequential_inlined_callees_isolate_private_stack_frames() {
    // Callee 200: writes 0x1234_5678 into its private stack slot `sp - 8` and returns 1.
    let writer = {
        let mut b = Builder::new(0);
        let sp = b.entry_sp();
        let b0 = b.block();
        let slot = b.ptr_add(b0, sp, -8);
        let secret = b.i32_const(b0, 0x1234_5678);
        b.store(b0, slot, secret, MockType::I32, false);
        let one = b.i32_const(b0, 1);
        b.op(
            b0,
            SsaOp::Return {
                value: Some(one),
                results: Box::default(),
                state: Box::default(),
                transfer: None,
            },
        );
        b.finish()
    };

    // Callee 201: reads its own unwritten private stack slot `sp - 8` and returns it.
    let reader = {
        let mut b = Builder::new(0);
        let sp = b.entry_sp();
        let b0 = b.block();
        let slot = b.ptr_add(b0, sp, -8);
        let loaded = b.load(b0, slot, MockType::I32, false);
        b.op(
            b0,
            SsaOp::Return {
                value: Some(loaded),
                results: Box::default(),
                state: Box::default(),
                transfer: None,
            },
        );
        b.finish()
    };

    // Caller: calls writer(); then calls reader(); returns reader's result.
    let caller = {
        let mut b = Builder::new(0);
        let _sp = b.entry_sp();
        let b0 = b.block();
        let r1 = b.val(b0, MockType::I32);
        b.op(
            b0,
            SsaOp::Call(Box::new(CallData::new(
                Some(r1),
                Callee::Direct(200),
                Vec::new(),
            ))),
        );
        let r2 = b.val(b0, MockType::I32);
        b.op(
            b0,
            SsaOp::Call(Box::new(CallData::new(
                Some(r2),
                Callee::Direct(201),
                Vec::new(),
            ))),
        );
        b.op(
            b0,
            SsaOp::Return {
                value: Some(r2),
                results: Box::default(),
                state: Box::default(),
                transfer: None,
            },
        );
        b.finish()
    };

    let mut host = HandlerHost {
        bodies: BTreeMap::new(),
        addrs: BTreeMap::new(),
    };
    host.bodies.insert(200, writer);
    host.bodies.insert(201, reader);

    let ctx = AnalysisContext::new(LE_MACHINE);
    let outcome = Specializer::new(&caller, &ctx)
        .with_host(&host)
        .with_method(23)
        .with_config(SpecializationConfig {
            require_profitable: false,
            ..SpecializationConfig::default()
        })
        .run();

    // Either the specializer refuses (cannot materialize detached private stack
    // load) OR it produces a residual that does NOT fold `0x1234_5678` from the
    // first callee's returned frame.
    if let SpecializationOutcome::Specialized(spec) = outcome {
        let leaked_secret = spec.function.iter_instructions().any(|(_, _, ins)| {
            matches!(
                ins.op(),
                SsaOp::Const {
                    value: ConstValue::I32(0x1234_5678),
                    ..
                }
            )
        });
        assert!(
            !leaked_secret,
            "second inlined callee leaked first callee's private stack write:\n{}",
            spec.function
        );
    }
}

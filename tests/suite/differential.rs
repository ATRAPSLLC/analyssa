//! Passes judged by what the function does: every pass runs over a corpus of
//! small functions, and each result is run beside the original on a spread of
//! inputs ([`Differential`]). A rewrite that keeps valid SSA and a plausible
//! shape but computes something else differs on some row.

use analyssa::{
    ir::{
        CallData, Callee, SwitchCases,
        block::SsaBlock,
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{AccessQualifiers, CmpKind, SsaOp},
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    testing::{Differential, MACHINE, MockTarget, MockType, Outcome, Program, Rewrite},
};

/// A function under construction: values and blocks added in order.
struct Sketch {
    /// The function.
    ssa: SsaFunction<MockTarget>,
    /// Its blocks so far.
    blocks: Vec<SsaBlock<MockTarget>>,
}

impl Sketch {
    /// An empty function taking `args` arguments.
    fn new(args: usize) -> Self {
        Self {
            ssa: SsaFunction::new(args, 0),
            blocks: Vec::new(),
        }
    }

    /// The function's `index`th argument, a 32-bit integer.
    fn arg(&mut self, index: u16) -> SsaVarId {
        self.ssa.create_variable(
            VariableOrigin::Argument(index),
            0,
            DefSite::entry(),
            MockType::I32,
        )
    }

    /// A new value of type `ty` defined in the current block.
    fn value(&mut self, ty: MockType) -> SsaVarId {
        let block = self.blocks.len().saturating_sub(1);
        let index = self
            .blocks
            .last()
            .map_or(0, |block| block.instructions().len());
        self.ssa.create_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(block, index),
            ty,
        )
    }

    /// Starts the next block.
    fn block(&mut self) -> usize {
        let index = self.blocks.len();
        self.blocks.push(SsaBlock::new(index));
        index
    }

    /// Appends `op` to the current block.
    fn op(&mut self, op: SsaOp<MockTarget>) {
        if let Some(block) = self.blocks.last_mut() {
            block.add_instruction(SsaInstruction::synthetic(op));
        }
    }

    /// Defines a 32-bit constant.
    fn int(&mut self, value: i32) -> SsaVarId {
        let dest = self.value(MockType::I32);
        self.op(SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        });
        dest
    }

    /// Defines `make(dest)`, a 32-bit result.
    fn def(&mut self, make: impl FnOnce(SsaVarId) -> SsaOp<MockTarget>) -> SsaVarId {
        self.def_typed(MockType::I32, make)
    }

    /// Defines `make(dest)`, a result of type `ty`.
    fn def_typed(
        &mut self,
        ty: MockType,
        make: impl FnOnce(SsaVarId) -> SsaOp<MockTarget>,
    ) -> SsaVarId {
        let dest = self.value(ty);
        self.op(make(dest));
        dest
    }

    /// A phi in block `block` over `(value, predecessor)` pairs.
    fn phi(&mut self, block: usize, operands: &[(SsaVarId, usize)]) -> SsaVarId {
        let result =
            self.ssa
                .create_variable(VariableOrigin::Phi, 0, DefSite::phi(block), MockType::I32);
        self.phi_into(block, result, operands);
        result
    }

    /// Adds the phi `result` to block `block`.
    fn phi_into(&mut self, block: usize, result: SsaVarId, operands: &[(SsaVarId, usize)]) {
        let mut phi = PhiNode::new(result, VariableOrigin::Phi);
        for (value, predecessor) in operands {
            phi.add_operand(PhiOperand::new(*value, *predecessor));
        }
        if let Some(block) = self.blocks.get_mut(block) {
            block.add_phi(phi);
        }
    }

    /// A phi result in block `block` whose operands are added later.
    fn phi_result(&mut self, block: usize) -> SsaVarId {
        self.ssa
            .create_variable(VariableOrigin::Phi, 0, DefSite::phi(block), MockType::I32)
    }

    /// The finished function.
    fn finish(mut self) -> SsaFunction<MockTarget> {
        for block in self.blocks {
            self.ssa.add_block(block);
        }
        self.ssa.recompute_uses();
        self.ssa
    }
}

/// `i = 0; do { j = i + 1; } while (switch i: 0..=4 loop); return j`: the
/// switch's cases all loop back and only its default leaves.
fn counted_switch_loop() -> SsaFunction<MockTarget> {
    let mut f = Sketch::new(0);
    f.block();
    let zero = f.int(0);
    f.op(SsaOp::Jump { target: 1 });
    f.block();
    let i = f.phi_result(1);
    let one = f.int(1);
    let j = f.def(|dest| SsaOp::Add {
        dest,
        left: i,
        right: one,
        flags: None,
    });
    f.phi_into(1, i, &[(zero, 0), (j, 1)]);
    f.op(SsaOp::Switch {
        value: i,
        cases: SwitchCases::dense(vec![1; 5]),
        default: 2,
    });
    f.block();
    f.op(SsaOp::returns(Some(j)));
    f.finish()
}

/// `return a < b ? b - a : a - b`.
fn distance() -> SsaFunction<MockTarget> {
    let mut f = Sketch::new(2);
    let a = f.arg(0);
    let b = f.arg(1);
    f.block();
    let less = f.def_typed(MockType::Bool, |dest| SsaOp::Clt {
        dest,
        left: a,
        right: b,
        unsigned: false,
        signaling: false,
    });
    f.op(SsaOp::Branch {
        condition: less,
        true_target: 1,
        false_target: 2,
    });
    f.block();
    let up = f.def(|dest| SsaOp::Sub {
        dest,
        left: b,
        right: a,
        flags: None,
    });
    f.op(SsaOp::Jump { target: 3 });
    f.block();
    let down = f.def(|dest| SsaOp::Sub {
        dest,
        left: a,
        right: b,
        flags: None,
    });
    f.op(SsaOp::Jump { target: 3 });
    f.block();
    let result = f.phi(3, &[(up, 1), (down, 2)]);
    f.op(SsaOp::returns(Some(result)));
    f.finish()
}

/// `s = 0; for (i = 0; i < (n & 15); i++) s += i * 3; return s`.
fn bounded_sum() -> SsaFunction<MockTarget> {
    let mut f = Sketch::new(1);
    let n = f.arg(0);
    f.block();
    let fifteen = f.int(15);
    let bound = f.def(|dest| SsaOp::And {
        dest,
        left: n,
        right: fifteen,
        flags: None,
    });
    let zero = f.int(0);
    f.op(SsaOp::Jump { target: 1 });
    f.block();
    let i = f.phi_result(1);
    let s = f.phi_result(1);
    let more = f.def_typed(MockType::Bool, |dest| SsaOp::Clt {
        dest,
        left: i,
        right: bound,
        unsigned: false,
        signaling: false,
    });
    f.op(SsaOp::Branch {
        condition: more,
        true_target: 2,
        false_target: 3,
    });
    f.block();
    let three = f.int(3);
    let term = f.def(|dest| SsaOp::Mul {
        dest,
        left: i,
        right: three,
        flags: None,
    });
    let next_s = f.def(|dest| SsaOp::Add {
        dest,
        left: s,
        right: term,
        flags: None,
    });
    let one = f.int(1);
    let next_i = f.def(|dest| SsaOp::Add {
        dest,
        left: i,
        right: one,
        flags: None,
    });
    f.op(SsaOp::Jump { target: 1 });
    f.phi_into(1, i, &[(zero, 0), (next_i, 2)]);
    f.phi_into(1, s, &[(zero, 0), (next_s, 2)]);
    f.block();
    f.op(SsaOp::returns(Some(s)));
    f.finish()
}

/// A counter every use of which adds one constant, aarch64's `-O2` shape of
/// `for (i = 0; i < 31; i++) s += i`: `j` runs from 1, the sum adds `j - 1`,
/// and the loop ends where the stepped `j + 1` is 32.
fn biased_walk() -> SsaFunction<MockTarget> {
    let mut f = Sketch::new(0);
    f.block();
    let one = f.int(1);
    let zero = f.int(0);
    f.op(SsaOp::Jump { target: 1 });
    f.block();
    let j = f.phi_result(1);
    let s = f.phi_result(1);
    let minus_one = f.int(-1);
    let i = f.def(|dest| SsaOp::Add {
        dest,
        left: j,
        right: minus_one,
        flags: None,
    });
    let next_s = f.def(|dest| SsaOp::Add {
        dest,
        left: s,
        right: i,
        flags: None,
    });
    let step = f.int(1);
    let next = f.def(|dest| SsaOp::Add {
        dest,
        left: j,
        right: step,
        flags: None,
    });
    let end = f.int(32);
    f.op(SsaOp::BranchCmp {
        left: next,
        right: end,
        cmp: CmpKind::Ne,
        unsigned: false,
        true_target: 1,
        false_target: 2,
    });
    f.phi_into(1, j, &[(one, 0), (next, 1)]);
    f.phi_into(1, s, &[(zero, 0), (next_s, 1)]);
    f.block();
    f.op(SsaOp::returns(Some(next_s)));
    f.finish()
}

/// Identities and their near misses over two arguments:
/// `((a ^ b) ^ b) + (a - a) + ((a << 2) >> 2) + (a * 0) + (b | b)`.
fn identities() -> SsaFunction<MockTarget> {
    let mut f = Sketch::new(2);
    let a = f.arg(0);
    let b = f.arg(1);
    f.block();
    let x = f.def(|dest| SsaOp::Xor {
        dest,
        left: a,
        right: b,
        flags: None,
    });
    let back = f.def(|dest| SsaOp::Xor {
        dest,
        left: x,
        right: b,
        flags: None,
    });
    let gone = f.def(|dest| SsaOp::Sub {
        dest,
        left: a,
        right: a,
        flags: None,
    });
    let two = f.int(2);
    let up = f.def(|dest| SsaOp::Shl {
        dest,
        value: a,
        amount: two,
        flags: None,
    });
    let down = f.def(|dest| SsaOp::Shr {
        dest,
        value: up,
        amount: two,
        unsigned: false,
        flags: None,
    });
    let zero = f.int(0);
    let none = f.def(|dest| SsaOp::Mul {
        dest,
        left: a,
        right: zero,
        flags: None,
    });
    let same = f.def(|dest| SsaOp::Or {
        dest,
        left: b,
        right: b,
        flags: None,
    });
    let mut sum = back;
    for term in [gone, down, none, same] {
        let previous = sum;
        sum = f.def(|dest| SsaOp::Add {
            dest,
            left: previous,
            right: term,
            flags: None,
        });
    }
    f.op(SsaOp::returns(Some(sum)));
    f.finish()
}

/// `*p = a; *p = a + 1; x = *p; y = f(x, a); *q = y; return *p + y` with
/// `p = a & 0xff0`, `q = p + 4`: stores a later store overwrites, a load a
/// store answers, and a call that sees the memory written before it.
fn memory_and_calls() -> SsaFunction<MockTarget> {
    let mut f = Sketch::new(1);
    let a = f.arg(0);
    f.block();
    let mask = f.int(0xff0);
    let p = f.def(|dest| SsaOp::And {
        dest,
        left: a,
        right: mask,
        flags: None,
    });
    let four = f.int(4);
    let q = f.def(|dest| SsaOp::Add {
        dest,
        left: p,
        right: four,
        flags: None,
    });
    f.op(SsaOp::StoreIndirect {
        addr: p,
        value: a,
        value_type: MockType::I32,
        access: AccessQualifiers::default(),
    });
    let one = f.int(1);
    let a1 = f.def(|dest| SsaOp::Add {
        dest,
        left: a,
        right: one,
        flags: None,
    });
    f.op(SsaOp::StoreIndirect {
        addr: p,
        value: a1,
        value_type: MockType::I32,
        access: AccessQualifiers::default(),
    });
    let x = f.def(|dest| SsaOp::LoadIndirect {
        dest,
        addr: p,
        value_type: MockType::I32,
        access: AccessQualifiers::default(),
    });
    let y = f.def(|dest| SsaOp::from(CallData::new(Some(dest), Callee::Direct(7), vec![x, a])));
    f.op(SsaOp::StoreIndirect {
        addr: q,
        value: y,
        value_type: MockType::I32,
        access: AccessQualifiers::default(),
    });
    let z = f.def(|dest| SsaOp::LoadIndirect {
        dest,
        addr: p,
        value_type: MockType::I32,
        access: AccessQualifiers::default(),
    });
    let sum = f.def(|dest| SsaOp::Add {
        dest,
        left: z,
        right: y,
        flags: None,
    });
    f.op(SsaOp::returns(Some(sum)));
    f.finish()
}

/// The corpus every pass is judged over.
fn corpus() -> Vec<(&'static str, SsaFunction<MockTarget>)> {
    vec![
        ("counted switch loop", counted_switch_loop()),
        ("distance", distance()),
        ("bounded sum", bounded_sum()),
        ("biased walk", biased_walk()),
        ("identities", identities()),
        ("memory and calls", memory_and_calls()),
    ]
}

/// **Every pass keeps what every corpus function does.** Each function is
/// decided on most rows (the corpus is written in what the runs model), so
/// the comparison is not vacuous.
#[test]
fn every_pass_keeps_what_the_function_does() {
    let oracle = Differential::new(MACHINE);
    let mut failures = Vec::new();
    for (name, ssa) in corpus() {
        let decided = oracle.compare(&ssa, &ssa).decided;
        assert!(decided > 0, "{name}: no row decided against itself");
        for rewrite in Rewrite::all() {
            let after = rewrite.apply(&ssa);
            let verdict = oracle.compare(&ssa, &after);
            if let Some(mismatch) = verdict.mismatches.first() {
                failures.push(format!("{} on {name}:\n{mismatch}", rewrite.name()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// **A counter every use of which adds one constant is rebased by it.** The
/// biased walk's `j - 1` reads the fresh counter as itself, and the exit test
/// of the stepped `j + 1` against 32 tests the fresh step against 31. The
/// control: a counter an order tests is left as it is, the shift not being
/// exact where it wraps.
#[test]
fn a_counter_every_use_of_which_adds_one_constant_is_rebased() {
    let rebase = Rewrite::all()
        .into_iter()
        .find(|rewrite| rewrite.name() == "rebase")
        .expect("the rebase is registered");
    let exit_constant = |ssa: &SsaFunction<MockTarget>| {
        ssa.blocks()
            .iter()
            .flat_map(|block| block.instructions())
            .find_map(|instruction| match instruction.op() {
                SsaOp::BranchCmp { right, .. } => ssa
                    .try_constant_value(*right)
                    .and_then(|value| value.as_i64()),
                _ => None,
            })
    };
    let copies = |ssa: &SsaFunction<MockTarget>| {
        ssa.blocks()
            .iter()
            .flat_map(|block| block.instructions())
            .filter(|instruction| matches!(instruction.op(), SsaOp::Copy { .. }))
            .count()
    };
    let walk = biased_walk();
    let rebased = rebase.apply(&walk);
    assert_eq!(
        exit_constant(&rebased),
        Some(31),
        "the exit tests the fresh step"
    );
    assert_eq!(copies(&rebased), 1, "`j - 1` reads the fresh counter");
    let mut ordered = walk;
    for block in ordered.blocks_mut() {
        for instruction in block.instructions_mut() {
            if let SsaOp::BranchCmp { cmp, .. } = instruction.op_mut() {
                *cmp = CmpKind::Lt;
            }
        }
    }
    let kept = rebase.apply(&ordered);
    assert_eq!(exit_constant(&kept), Some(32), "an order keeps its counter");
    assert_eq!(copies(&kept), 0);
}

/// **The oracle sees a wrong rewrite.** A "pass" that turns a signed `<` into
/// a signed `>` keeps valid SSA and the same shape; the runs differ.
#[test]
fn a_swapped_comparison_is_seen() {
    let ssa = distance();
    let mut wrong = ssa.clone();
    for block in wrong.blocks_mut() {
        for instruction in block.instructions_mut() {
            if let SsaOp::Clt {
                dest,
                left,
                right,
                unsigned,
                signaling,
            } = *instruction.op()
            {
                instruction.set_op(SsaOp::Cgt {
                    dest,
                    left,
                    right,
                    unsigned,
                    signaling,
                });
            }
        }
    }
    let verdict = Differential::new(MACHINE).compare(&ssa, &wrong);
    assert!(verdict.decided > 0);
    assert!(!verdict.agrees(), "the swapped comparison went unseen");
}

/// **A counting loop runs to its count.** `counted_switch_loop` returns 6:
/// the switch loops while `i` is 0 to 4.
#[test]
fn a_counted_switch_loop_returns_its_count() {
    let observed = Differential::new(MACHINE)
        .observe(&counted_switch_loop(), analyssa::testing::Inputs::row(0));
    assert!(
        matches!(&observed.outcome, Outcome::Returned(values)
            if values.first().cloned().flatten().and_then(|datum| match datum {
                analyssa::testing::Datum::Bits { bits, .. } => Some(bits),
                analyssa::testing::Datum::Other(_) => None,
            }) == Some(6)),
        "{:?}",
        observed.outcome
    );
}

/// **Every pass keeps what generated programs do.** Each seed's program is
/// built as a front end builds a function; every pass runs over it and the
/// result is compared row by row. Most programs are decided and most passes
/// rewrite some of them, so the comparison covers rewrites, not copies.
#[test]
fn every_pass_keeps_what_generated_programs_do() {
    const SEEDS: u64 = 48;
    let oracle = Differential::new(MACHINE);
    let mut failures = Vec::new();
    let mut decided = 0usize;
    let mut rewrites = 0usize;
    for seed in 0..SEEDS {
        let ssa = match Program::generate(seed) {
            Ok(ssa) => ssa,
            Err(error) => {
                failures.push(format!("seed {seed}: construction refused: {error}"));
                continue;
            }
        };
        let baseline = oracle.baseline(&ssa);
        if baseline.decided() == 0 {
            continue;
        }
        decided = decided.saturating_add(1);
        let original = ssa.to_string();
        for rewrite in Rewrite::all() {
            let after = rewrite.apply(&ssa);
            if after.to_string() == original {
                continue;
            }
            rewrites = rewrites.saturating_add(1);
            if let Some(mismatch) = baseline.against(&after).mismatches.first() {
                failures.push(format!("{} on seed {seed}:\n{mismatch}", rewrite.name()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(decided >= 40, "only {decided} of {SEEDS} programs decided");
    assert!(rewrites >= 100, "only {rewrites} rewrites compared");
}

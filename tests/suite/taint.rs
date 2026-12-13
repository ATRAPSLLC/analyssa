//! What [`TaintAnalysis`] taints from a seed: forward through what reads a
//! tainted value, backward into what a tainted value is computed from, across
//! a phi as its [`PhiTaintMode`] says, and not through memory.

use analyssa::{
    Result,
    analysis::{
        AnalysisContext,
        taint::{PhiTaintMode, TaintAnalysis, TaintConfig},
    },
    ir::{
        SsaDefSpec, SsaFunctionBuilder,
        function::SsaFunction,
        ops::{CmpKind, SsaOp},
        variable::{SsaVarId, VariableOrigin},
    },
    testing::{MACHINE, MockTarget, MockType, TripsAt},
};

/// The values of [`diamond`].
struct Values {
    a: SsaVarId,
    b: SsaVarId,
    x: SsaVarId,
    c: SsaVarId,
    e: SsaVarId,
    f: SsaVarId,
    p: SsaVarId,
    q: SsaVarId,
}

/// ```text
/// B0: a = arg0; b = arg1; x = arg2; c = a + b; if (b == 0) goto B1 else B2
/// B1: one = 1; e = a + one; goto B3
/// B2: f = b; goto B3
/// B3: p = phi(B1: e, B2: f); *x = p; q = *x; return q
/// ```
fn diamond() -> Result<(SsaFunction<MockTarget>, Values)> {
    let i32d = || SsaDefSpec::<MockTarget>::tmp(MockType::I32);
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(3, 0);
    let (a, b, x, c) = builder.in_block(0, |block| {
        let a = block.load_arg(i32d(), 0)?;
        let b = block.load_arg(i32d(), 1)?;
        let x = block.load_arg(SsaDefSpec::tmp(MockType::Ptr), 2)?;
        let c = block.add(i32d(), a, b)?;
        let zero = block.const_i32(i32d(), 0)?;
        block.branch_cmp(b, zero, CmpKind::Eq, false, 1, 2)?;
        Ok((a, b, x, c))
    })?;
    let e = builder.in_block(1, |block| {
        let one = block.const_i32(i32d(), 1)?;
        let e = block.add(i32d(), a, one)?;
        block.jump(3)?;
        Ok(e)
    })?;
    let f = builder.in_block(2, |block| {
        let f = block.copy(i32d(), b)?;
        block.jump(3)?;
        Ok(f)
    })?;
    let (p, q) = builder.in_block(3, |block| {
        let p = block.phi(i32d(), [(1, e), (2, f)])?;
        block.store_indirect(x, p, MockType::I32)?;
        let q = block.load_indirect(i32d(), x, MockType::I32)?;
        block.ret(Some(q))?;
        Ok((p, q))
    })?;
    let ssa = builder.finish()?;
    Ok((
        ssa,
        Values {
            a,
            b,
            x,
            c,
            e,
            f,
            p,
            q,
        },
    ))
}

/// Where the first row of `ssa` that `matches` is.
fn row_of(
    ssa: &SsaFunction<MockTarget>,
    matches: impl Fn(&SsaOp<MockTarget>) -> bool,
) -> (usize, usize) {
    ssa.iter_instructions()
        .find(|(_, _, instruction)| matches(instruction.op()))
        .map(|(block, row, _)| (block, row))
        .unwrap_or((usize::MAX, usize::MAX))
}

/// Where the row defining `var` is.
fn definition(ssa: &SsaFunction<MockTarget>, var: SsaVarId) -> (usize, usize) {
    row_of(ssa, |op| op.dest() == Some(var))
}

/// Runs `config` from the seeds `seed` adds, to its fixpoint.
fn run(
    ssa: &SsaFunction<MockTarget>,
    config: TaintConfig,
    seed: impl FnOnce(&mut TaintAnalysis),
) -> TaintAnalysis {
    let mut taint = TaintAnalysis::new(config);
    seed(&mut taint);
    taint.propagate(ssa, &AnalysisContext::new(MACHINE));
    assert_eq!(taint.stats().exhausted, None, "settles within the budget");
    taint
}

/// **Forward taint follows what reads a tainted value, not memory.** From
/// `a`: `c = a + b`, `e = a + 1`, the phi `p` that takes `e`, and the store of
/// `p` are tainted; `f` and `b` are not, and neither is `q`, read back from
/// where `p` was stored: memory is not followed, and its address is clean.
/// Tainted from its address `x` instead, the load is.
#[test]
fn forward_taint_follows_readers_not_memory() -> Result<()> {
    let (ssa, v) = diamond()?;
    let taint = run(&ssa, TaintConfig::forward_only(), |taint| {
        taint.add_tainted_var(v.a);
    });
    for value in [v.a, v.c, v.e, v.p] {
        assert!(taint.is_var_tainted(value), "{value:?}");
    }
    for value in [v.b, v.f, v.q, v.x] {
        assert!(!taint.is_var_tainted(value), "{value:?}");
    }
    let (block, row) = row_of(&ssa, |op| matches!(op, SsaOp::StoreIndirect { .. }));
    assert!(taint.is_instr_tainted(block, row), "the store of p");
    assert!(taint.is_phi_tainted(3, 0));

    let through_address = run(&ssa, TaintConfig::forward_only(), |taint| {
        taint.add_tainted_var(v.x);
    });
    assert!(
        through_address.is_var_tainted(v.q),
        "a load from a tainted address"
    );
    assert!(!through_address.is_var_tainted(v.p));
    Ok(())
}

/// **An interrupt stops propagation between its rounds, and says so.**
/// Tripped from the start, no round runs: nothing past the seed is tainted,
/// the stats say it was interrupted and that no budget ran out.
#[test]
fn an_interrupt_stops_propagation_between_rounds() -> Result<()> {
    let (ssa, v) = diamond()?;
    let mut taint = TaintAnalysis::new(TaintConfig::forward_only());
    taint.add_tainted_var(v.a);
    let tripped = TripsAt::new(1);
    taint.propagate(
        &ssa,
        &AnalysisContext::new(MACHINE).with_interrupt(&tripped),
    );
    assert!(taint.stats().interrupted);
    assert_eq!(taint.stats().exhausted, None);
    assert_eq!(taint.stats().iterations, 0);
    assert_eq!(tripped.asks(), 1);
    assert!(!taint.is_var_tainted(v.c), "no round ran");
    Ok(())
}

/// **Backward taint reaches what a tainted value is computed from.** The phi
/// `p` seeded under the bidirectional configuration, whose phis cross from
/// result to operands: `e` and `f` are tainted, then what they are computed
/// of, `a` and `b`, then forward again what reads those, `c`.
#[test]
fn backward_taint_reaches_every_source() -> Result<()> {
    let (ssa, v) = diamond()?;
    let taint = run(&ssa, TaintConfig::bidirectional(), |taint| {
        taint.add_tainted_phi(3, 0, &ssa);
    });
    for value in [v.p, v.e, v.f, v.a, v.b, v.c] {
        assert!(taint.is_var_tainted(value), "{value:?}");
    }
    assert!(!taint.is_var_tainted(v.q), "memory is not followed");
    Ok(())
}

/// **Each phi mode crosses a phi as it says, whatever the directions.**
/// From the row defining `e`: `TaintIfAnyOperand` takes the phi's result,
/// `NoPropagation` stops at the phi, and `TaintAllOperands` (the
/// bidirectional configuration's) crosses only from result to operands, so a
/// tainted operand leaves the result clean. Seeded at the result,
/// `TaintFromPredecessors` reaches only the operand of the listed
/// predecessor, and `SelectivePhi` only that one, and only of a phi whose
/// origin its filter names.
#[test]
fn each_phi_mode_crosses_a_phi_as_it_says() -> Result<()> {
    let (ssa, v) = diamond()?;
    let (block, row) = definition(&ssa, v.e);
    let from_operand = |phi_mode, backward| {
        run(
            &ssa,
            TaintConfig {
                forward: true,
                backward,
                phi_mode,
            },
            |taint| taint.add_tainted_instr(block, row, &ssa),
        )
    };
    assert!(from_operand(PhiTaintMode::TaintIfAnyOperand, false).is_var_tainted(v.p));
    assert!(!from_operand(PhiTaintMode::NoPropagation, false).is_var_tainted(v.p));
    let all = from_operand(PhiTaintMode::TaintAllOperands, true);
    assert!(all.is_var_tainted(v.a), "backward into e's operands");
    assert!(!all.is_var_tainted(v.p), "no phi crossing from an operand");

    let from_result = |phi_mode| {
        run(
            &ssa,
            TaintConfig {
                forward: false,
                backward: true,
                phi_mode,
            },
            |taint| taint.add_tainted_phi(3, 0, &ssa),
        )
    };
    let listed = from_result(PhiTaintMode::TaintFromPredecessors(
        [2].into_iter().collect(),
    ));
    assert!(listed.is_var_tainted(v.f) && listed.is_var_tainted(v.b));
    assert!(!listed.is_var_tainted(v.e));
    let origin = ssa
        .block(3)
        .and_then(|body| body.phi_nodes().first())
        .map(|phi| phi.origin());
    let selective = |origin_filter| {
        from_result(PhiTaintMode::SelectivePhi {
            predecessors: [2].into_iter().collect(),
            origin_filter,
        })
    };
    let matching = selective(origin);
    assert!(matching.is_var_tainted(v.f) && !matching.is_var_tainted(v.e));
    let other = selective(Some(VariableOrigin::Argument(9)));
    assert!(
        !other.is_var_tainted(v.f),
        "a phi of another origin is not followed"
    );
    Ok(())
}

/// **A store into a tainted array is tainted, with what it stores.**
/// `arr[i] = v` with `arr` tainted, under backward propagation: the store,
/// the index and the value are; forward only, the store is (it reads `arr`)
/// but what it stores is not.
#[test]
fn a_store_into_a_tainted_array_taints_what_it_stores() -> Result<()> {
    let i32d = || SsaDefSpec::<MockTarget>::tmp(MockType::I32);
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
    let (array, index, value) = builder.in_block(0, |block| {
        let array = block.load_arg(SsaDefSpec::tmp(MockType::Ref), 0)?;
        let index = block.const_i32(i32d(), 0)?;
        let value = block.const_i32(i32d(), 7)?;
        block.store_element(array, index, value, MockType::I32)?;
        block.ret(None)?;
        Ok((array, index, value))
    })?;
    let ssa = builder.finish()?;
    let (block, row) = row_of(&ssa, |op| matches!(op, SsaOp::StoreElement { .. }));
    let both = run(&ssa, TaintConfig::bidirectional(), |taint| {
        taint.add_tainted_var(array);
    });
    assert!(both.is_instr_tainted(block, row));
    assert!(both.is_var_tainted(index) && both.is_var_tainted(value));
    let forward = run(&ssa, TaintConfig::forward_only(), |taint| {
        taint.add_tainted_var(array);
    });
    assert!(forward.is_instr_tainted(block, row));
    assert!(!forward.is_var_tainted(value));
    Ok(())
}

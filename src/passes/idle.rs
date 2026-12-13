//! Loops that compute nothing anything reads, and end.
//!
//! A loop whose trips write nothing, call nothing and read nothing that can
//! fail, and none of whose values anything past it reads, changes nothing by
//! how many times it runs: once is as good as all of them, where it ends at
//! all. A frame too large to probe in line is reserved by such a loop:
//! `-fstack-clash-protection`'s `lea r11, [rsp - 0x10000]`, then `sub rsp,
//! 0x1000; or qword [rsp], 0; cmp rsp, r11; jne` steps the stack pointer down
//! a page a trip to the bound and touches each page, which writes it back
//! unchanged. Past it the stack pointer is the bound
//! ([`crate::passes::equalities`]), so nothing reads what the loop computed,
//! and it printed as a walk of the stack pointer doing nothing.
//!
//! So is a counted loop whose body is gone: `-O0`'s `for (i = 0; i <= 7;
//! i++)`, once what it stored is dead and its counter a value, tests the
//! counter at its header and does nothing else.
//!
//! The loop's one way out is taken the first time it is reached: after the
//! first trip at a latch, before any at a header. That is sound where the
//! loop ends, which is proved, not assumed: the test compares a value stepped
//! by a constant each trip with a bound the loop does not change, both
//! measured from one base
//! ([`AddressWalk::normalize`](crate::analysis::address::AddressWalk::normalize)).
//! The values the loop reaches are its orbit, the start plus each multiple of
//! the step, as the value's width wraps them, and it ends where the orbit
//! holds a value the test fails of: a loop going on while
//! the value differs from the bound ends where the bound is in the orbit,
//! and one going on while the value lies on one side of a numeric bound
//! where the orbit holds a value on the other. A loop that reads memory as
//! it walks must end before it wraps round its width, or it reads past the
//! frame that holds its reads. A loop the test would not end, or might not,
//! is kept: deleting it would make a program that runs for ever end.
//!
//! # Scope
//!
//! A loop with one latch and one way out, at the latch or the header. Its
//! reads are of the function's own stack, every byte of what their address
//! points into lying in the frame or the caller's bytes above it
//! ([`Footprint::is_stack`](crate::analysis::pointsto::Footprint::is_stack)), which a
//! frame the function reserved holds, and neither volatile nor ordered;
//! every other operation computes a value and can neither trap nor write.

use std::cell::OnceCell;

use crate::{
    Result,
    analysis::{
        address::{AddressBase, AddressWalk},
        cfg::SsaCfg,
        loops::{LoopInfo, detect_loops},
    },
    ir::{
        function::{SsaEditOptions, SsaFunction},
        ops::{SsaOp, kinds::CmpKind},
        variable::SsaVarId,
    },
    pointer::PointerSize,
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::Target,
};

/// The block `info`'s loop leaves by and the block it leaves to, where the
/// loop computes nothing anything past it reads and ends.
fn idle_exit<T: Target>(
    ssa: &SsaFunction<T>,
    info: &LoopInfo,
    on_stack: impl Fn(SsaVarId) -> bool,
    ptr_size: PointerSize,
) -> Option<(usize, usize)> {
    let latch = info.single_latch()?.index();
    let mut exiting = info.exiting_blocks();
    let leaving = exiting.next()?.index();
    // One way out, tested once a trip: at the latch, or at the header.
    if exiting.next().is_some() || (leaving != latch && leaving != info.header.index()) {
        return None;
    }
    let Some(SsaOp::BranchCmp {
        left,
        right,
        cmp,
        unsigned,
        true_target,
        false_target,
    }) = ssa.block(leaving)?.control_terminator()
    else {
        return None;
    };
    // The loop goes on while `continues` holds of `left` against `right`.
    let (exit, continues) = match (
        info.body.contains(*true_target),
        info.body.contains(*false_target),
    ) {
        (false, true) => (*true_target, cmp.negated()),
        (true, false) => (*false_target, *cmp),
        _ => return None,
    };
    let inside = |block: usize| info.body.contains(block);
    let mut reads = false;
    for block in info.body.iter() {
        let block_ref = ssa.block(block)?;
        for instruction in block_ref.instructions() {
            let op = instruction.op();
            let reads_the_stack = matches!(
                op,
                SsaOp::LoadIndirect { addr, access, .. }
                    if !access.volatile && on_stack(*addr)
            );
            let computes = op.effects().removable_when_unused() && !op.effects().may_throw;
            let controls = matches!(
                op,
                SsaOp::Jump { .. } | SsaOp::BranchCmp { .. } | SsaOp::Branch { .. }
            );
            if !(reads_the_stack || computes || controls) {
                return None;
            }
            reads |= reads_the_stack && !computes;
            // Nothing past the loop reads what it computes.
            if !op.defs().all(|def| read_inside(ssa, def, &inside)) {
                return None;
            }
        }
        if !block_ref
            .phi_nodes()
            .iter()
            .all(|phi| read_inside(ssa, phi.result(), &inside))
        {
            return None;
        }
    }
    let test = Test {
        continues,
        unsigned: *unsigned,
        reads,
    };
    ends(ssa, info, (*left, *right), test, ptr_size).then_some((leaving, exit))
}

/// Whether every read of `value` is in the loop `inside` names: by an
/// instruction of one of its blocks, or a phi of one.
fn read_inside<T: Target>(
    ssa: &SsaFunction<T>,
    value: SsaVarId,
    inside: &impl Fn(usize) -> bool,
) -> bool {
    ssa.variable(value)
        .is_none_or(|variable| variable.uses().iter().all(|site| inside(site.block())))
}

/// A loop's test: the relation of its two operands, in their order, under
/// which the loop goes on, and whether an ordered relation reads them
/// unsigned.
#[derive(Debug, Clone, Copy)]
struct Test {
    /// The relation under which the loop goes on.
    continues: CmpKind,
    /// Whether an ordered relation reads the operands unsigned.
    unsigned: bool,
    /// Whether the loop reads memory: the frame the function reserved holds
    /// its reads only while its walk does not wrap round the address space.
    reads: bool,
}

/// Whether the loop `info` ends at its test of `operands`: one is a value
/// stepped by a constant each trip, the other a bound the loop does not
/// change, both measured from one base, and the value's orbit holds one the
/// test fails of ([`orbit_ends`]), before it wraps where the loop reads
/// memory ([`ends_unwrapped`]). An ordered test is proved only of integers
/// with no base but the number line, whose place in the window the test
/// reads is known.
fn ends<T: Target>(
    ssa: &SsaFunction<T>,
    info: &LoopInfo,
    (left, right): (SsaVarId, SsaVarId),
    test: Test,
    ptr_size: PointerSize,
) -> bool {
    // `value` as a base and a constant displacement in bits, with no index.
    let measured = |value: SsaVarId| {
        let expr = AddressWalk::new(ssa, ptr_size).normalize(value);
        let base = match expr.base {
            base @ (AddressBase::Value(_) | AddressBase::Number) => base,
            _ => return None,
        };
        expr.index.is_none().then_some((base, expr.offset_bits))
    };
    let defined_outside = |value: SsaVarId| {
        ssa.variable(value)
            .is_some_and(|variable| !info.body.contains(variable.def_site().block()))
    };
    let header = info.header.index();
    let reaches = |stepped: SsaVarId, bound: SsaVarId, continues: CmpKind| -> Option<bool> {
        // The compared value is the header phi `cursor` displaced by `shown`.
        let (AddressBase::Value(cursor), shown) = measured(stepped)? else {
            return None;
        };
        let phi = ssa.block(header)?.find_phi_defining(cursor)?;
        let mut start = None;
        let mut step = None;
        for operand in phi.operands() {
            let (base, offset) = measured(operand.value())?;
            if info.body.contains(operand.predecessor()) {
                // Each trip moves the cursor by a constant.
                (base == AddressBase::Value(cursor)
                    && step.replace(offset).is_none_or(|held| held == offset))
                .then_some(())?;
            } else {
                (start
                    .replace((base, offset))
                    .is_none_or(|held| held == (base, offset)))
                .then_some(())?;
            }
        }
        let ((origin, from), step) = (start?, step?);
        // The bound does not change in the loop - it is defined before it,
        // or is a number wherever it is made - and is measured from where the
        // cursor starts.
        let (bound_base, to) = measured(bound)?;
        let unchanged = defined_outside(bound) || bound_base == AddressBase::Number;
        if !unchanged || bound_base != origin || step == 0 {
            return Some(false);
        }
        // The width the value holds: an integer's own, an address's the
        // pointer's.
        let integer = ssa
            .variable(stepped)
            .map(|variable| variable.var_type())
            .filter(|ty| T::is_integer(ty))
            .and_then(T::bit_width);
        let width = integer.unwrap_or_else(|| ptr_size.bits());
        // The displacements are measured in bits, eight to a unit of value.
        let value = |bits: i128| (bits.checked_rem(8) == Some(0)).then_some(bits / 8);
        let first = value(i128::from(from).checked_add(i128::from(shown))?)?;
        let (to, step) = (value(i128::from(to))?, value(i128::from(step))?);
        // An ordered test reads the value's place on the number line, which
        // only an integer measured from no base but that line states.
        let ordered = !matches!(continues, CmpKind::Eq | CmpKind::Ne);
        if ordered && (integer.is_none() || origin != AddressBase::Number) {
            return Some(false);
        }
        let walk = ((first, to, step), continues, (width, test.unsigned));
        Some(if test.reads {
            ends_unwrapped(walk.0, walk.1, walk.2)
        } else {
            orbit_ends(walk.0, walk.1, walk.2)
        })
    };
    let (left_ends, right_ends) = (
        reaches(left, right, test.continues),
        reaches(right, left, test.continues.swapped()),
    );
    left_ends.unwrap_or(false) || right_ends.unwrap_or(false)
}

/// Whether a value that starts at `first` and moves by `step` each trip
/// fails to stand in `continues` to `bound` before it wraps round the
/// `width` bits the test reads it in, `unsigned` or signed: [`orbit_ends`]
/// for a walk that stays in its window, which a loop reading memory as it
/// walks must, or it reads where the frame does not hold.
///
/// It fails at the first trip `k` whose value does; every value up to it
/// lies between the start and that one, in the window, so none wrapped.
fn ends_unwrapped(
    (first, bound, step): (i128, i128, i128),
    continues: CmpKind,
    (width, unsigned): (u32, bool),
) -> bool {
    if width == 0 || width > 126 {
        return false;
    }
    let Some(span) = 1_i128.checked_shl(width) else {
        return false;
    };
    let (low, high) = if unsigned {
        (0, span.saturating_sub(1))
    } else {
        let half = span / 2;
        (half.saturating_neg(), half.saturating_sub(1))
    };
    let read = |value: i128| {
        value
            .checked_sub(low)?
            .checked_rem_euclid(span)?
            .checked_add(low)
    };
    let (Some(first), Some(bound)) = (read(first), read(bound)) else {
        return false;
    };
    let holds = |value: i128| match continues {
        CmpKind::Eq => value == bound,
        CmpKind::Ne => value != bound,
        CmpKind::Lt => value < bound,
        CmpKind::Le => value <= bound,
        CmpKind::Gt => value > bound,
        CmpKind::Ge => value >= bound,
    };
    if !holds(first) {
        return true;
    }
    if step == 0 {
        return false;
    }
    // The trip the value first fails at, where its walk can reach one.
    let trips = match continues {
        CmpKind::Eq => Some(1),
        CmpKind::Ne => bound
            .checked_sub(first)
            .filter(|distance| distance.checked_rem(step) == Some(0))
            .and_then(|distance| distance.checked_div(step)),
        ordered => {
            let past = match ordered {
                CmpKind::Lt | CmpKind::Gt => bound,
                CmpKind::Le => bound.saturating_add(1),
                _ => bound.saturating_sub(1),
            };
            let upwards = matches!(ordered, CmpKind::Lt | CmpKind::Le);
            (upwards == (step > 0))
                .then(|| {
                    let distance = past.saturating_sub(first).abs();
                    let stride = step.abs();
                    distance
                        .saturating_add(stride.saturating_sub(1))
                        .checked_div(stride)
                })
                .flatten()
        }
    };
    let Some(trips) = trips.filter(|trips| *trips >= 0) else {
        return false;
    };
    let last = first.saturating_add(trips.saturating_mul(step));
    !holds(last) && (low..=high).contains(&last)
}

/// Whether a value that starts at `first` and moves by `step` each trip,
/// as an integer of `width` bits wraps, ever fails to stand in `continues`
/// to `bound`, the test reading both `unsigned` or signed: whether the loop
/// going on while it does ends.
///
/// The values the loop reaches are its orbit, `first + k * step` modulo
/// `2^width` for every trip `k`: the residues of `first` modulo `g`, the
/// greatest common divisor of the step and `2^width` (`2^width` itself for a
/// step of a whole turn, whose orbit is `first` alone). A loop going on while
/// the value differs from the bound ends where the bound is in the orbit; one
/// going on while they are equal ends where the value moves at all; an
/// ordered one ends where the values the test fails of, an interval of the
/// window it reads them in, hold one of the orbit.
fn orbit_ends(
    (first, bound, step): (i128, i128, i128),
    continues: CmpKind,
    (width, unsigned): (u32, bool),
) -> bool {
    if width == 0 || width > 126 {
        return false;
    }
    let Some(span) = 1_i128.checked_shl(width) else {
        return false;
    };
    let Some(turn) = step.checked_rem_euclid(span) else {
        return false;
    };
    // The orbit's spacing.
    let mut spacing = (turn, span);
    while spacing.0 != 0 {
        spacing = (spacing.1.checked_rem(spacing.0).unwrap_or(0), spacing.0);
    }
    let spacing = spacing.1;
    let in_orbit = |value: i128| {
        value
            .checked_sub(first)
            .and_then(|distance| distance.checked_rem_euclid(spacing))
            == Some(0)
    };
    let (low, high) = if unsigned {
        (0, span.saturating_sub(1))
    } else {
        let half = span / 2;
        (half.saturating_neg(), half.saturating_sub(1))
    };
    // The bound as the test reads it.
    let Some(bound) = bound
        .checked_sub(low)
        .and_then(|offset| offset.checked_rem_euclid(span))
        .and_then(|offset| offset.checked_add(low))
    else {
        return false;
    };
    // The values the test fails of, where it reads them in order.
    let failing = match continues {
        CmpKind::Ne => return in_orbit(bound),
        CmpKind::Eq => return turn != 0,
        CmpKind::Lt => (bound, high),
        CmpKind::Le => (bound.saturating_add(1), high),
        CmpKind::Gt => (low, bound),
        CmpKind::Ge => (low, bound.saturating_sub(1)),
    };
    let (from, to) = failing;
    if from > to {
        return false;
    }
    // The least value from `from` on that lies in the orbit.
    let Some(nearest) = first
        .checked_sub(from)
        .and_then(|distance| distance.checked_rem_euclid(spacing))
        .and_then(|distance| from.checked_add(distance))
    else {
        return false;
    };
    nearest <= to
}

/// Pass that leaves, after its first trip, a loop that computes nothing
/// anything past it reads and ends.
///
/// A loop whose trips write, call
/// and fail nothing, none of whose values is read past it, and whose one way
/// out its stepped value is proved to reach, runs once as well as all its
/// trips, or none: a frame's stack-probe loop, a counted loop whose body is
/// gone.
///
/// # Modification scope
///
/// [`ModificationScope::CfgModifying`] - folds the loop's exit test into a
/// jump out, removing its back edge.
#[derive(Debug, Default, Clone, Copy)]
pub struct IdleLoopPass;

impl IdleLoopPass {
    /// Creates a new idle-loop pass.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl<T> FunctionPass<T> for IdleLoopPass
where
    T: Target,
    T::MethodRef: Send + Sync,
{
    /// Returns this pass's unique short name for logging.
    fn name(&self) -> &'static str {
        "idle-loop"
    }

    /// Returns this pass's human-readable description.
    fn description(&self) -> &'static str {
        "Leave a loop that computes nothing read past it and ends after one trip"
    }

    /// Returns the IR scope this pass may modify.
    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::CfgModifying
    }

    /// Reports whether this pass leaves the SSA form intact for the next pass.
    fn repairs_ssa(&self) -> bool {
        true
    }

    /// Leaves, after its first trip, every loop that computes nothing anything
    /// past it reads and ends.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function to rewrite in place.
    /// * `env` - The pass environment: where events are recorded, naming the
    ///   method, and the context, budget and range facts the pass reads.
    ///
    /// # Returns
    ///
    /// `true` when a loop was left.
    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let ptr_size = env.context().machine().ptr_size;
        let cfg = SsaCfg::from_ssa(ssa);
        let dominators = cfg.dominators();
        let loops = detect_loops(&cfg, &dominators);
        // The relation is solved for the first read a loop makes, and only
        // where the host declared the stack, which it places nothing in else.
        let relation = OnceCell::new();
        let on_stack = |address: SsaVarId| {
            ssa.entry_stack_pointer().is_some() && {
                let relation = relation.get_or_init(|| env.points_to(ssa));
                !relation.interrupted() && relation.reach(address).is_stack()
            }
        };
        let mut folds: Vec<(usize, usize)> = Vec::new();
        for info in loops.by_depth_descending() {
            if let Some(fold) = idle_exit(ssa, info, on_stack, ptr_size) {
                folds.push(fold);
            }
        }
        if folds.is_empty() {
            return Ok(false);
        }
        let outcome = env.edit(ssa, SsaEditOptions::new(), |editor| {
            for (exiting, exit) in &folds {
                editor.fold_terminator_pruning_phis(*exiting, SsaOp::Jump { target: *exit })?;
            }
            Ok(true)
        });
        Ok(env.settle(outcome, "leaving idle loops", false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::context::AnalysisContext,
        events::NullListener,
        ir::{
            SsaDefSpec, SsaFunctionBuilder,
            value::ConstValue,
            variable::{DefSite, VariableOrigin, VariableRole},
        },
        testing::{MACHINE, MockTarget, MockType, run_mock_pass_boundary},
    };

    /// What a loop's body does besides stepping its cursor.
    #[derive(Clone, Copy, PartialEq)]
    enum Body {
        /// Nothing.
        Idle,
        /// Stores through the cursor.
        Stores,
        /// Its cursor is read past it.
        ReadPast,
        /// Reads the stack through its cursor, which starts at the entry
        /// stack pointer.
        Reads,
        /// Reads through its cursor, which starts at argument 0: memory the
        /// function was handed.
        ReadsHanded,
    }

    /// A loop stepping `cursor` by -16 from argument 0 until it is that less
    /// `distance` (`exit` the comparison it leaves on), its body doing
    /// `body`. Blocks: 0 the entry, 1 the loop, 2 the exit.
    fn stepping(distance: i64, exit: CmpKind, body: Body) -> SsaFunction<MockTarget> {
        let def = || SsaDefSpec::<MockTarget>::tmp(MockType::I64);
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(3, 0);
        let stack = builder.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::I64,
        );
        if let Some(variable) = builder.function_mut().variable_mut(stack) {
            variable.set_role(VariableRole::EntryStackPointer);
        }
        let (start, bound) = builder
            .in_block(0, |block| {
                let start = if body == Body::Reads {
                    block.copy(def(), stack)?
                } else {
                    block.load_arg(def(), 0)?
                };
                let length = block.const_i64(def(), distance)?;
                let bound = block.sub(def(), start, length)?;
                block.jump(1)?;
                Ok((start, bound))
            })
            .expect("entry");
        let cursor = builder
            .in_block(1, |block| block.empty_phi(def()))
            .expect("phi");
        let stepped = builder
            .in_block(1, |block| {
                let sixteen = block.const_i64(def(), 16)?;
                let stepped = block.sub(def(), cursor, sixteen)?;
                if body == Body::Stores {
                    block.store_indirect(stepped, sixteen, MockType::I64)?;
                }
                if matches!(body, Body::Reads | Body::ReadsHanded) {
                    block.load_indirect(def(), stepped, MockType::I64)?;
                }
                let (round, out) = match exit {
                    CmpKind::Ne => (1, 2),
                    _ => (2, 1),
                };
                block.branch_cmp(stepped, bound, exit, false, round, out)?;
                Ok(stepped)
            })
            .expect("loop");
        builder
            .add_phi_operand(1, cursor, 0, start)
            .expect("entry operand");
        builder
            .add_phi_operand(1, cursor, 1, stepped)
            .expect("loop operand");
        builder
            .in_block(2, |block| {
                let returned = if body == Body::ReadPast {
                    stepped
                } else {
                    start
                };
                block.ret(Some(returned))?;
                Ok(())
            })
            .expect("exit");
        builder.finish().expect("finish")
    }

    /// Whether the loop is left after its first trip.
    fn left(distance: i64, exit: CmpKind, body: Body) -> bool {
        let mut ssa = stepping(distance, exit, body);
        run_mock_pass_boundary(&mut ssa, "idle", |ssa| {
            IdleLoopPass.run(
                ssa,
                &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
            ) == Ok(true)
        })
    }

    /// **A loop that computes nothing read past it, and ends, is left after
    /// one trip.** Stepping down 16 a trip to a bound 64 below where it
    /// starts, it ends on its fourth; so does a stack probe reading each step
    /// of its frame. A bound 64 above it, the cursor meets after wrapping
    /// round the address space, which a loop that only computes may, and one
    /// reading as it walks may not: it reads past every frame. The other
    /// controls are kept: a bound no whole number of steps reaches (the loop
    /// never ends), a loop that writes, one reading memory it was handed,
    /// which may be a device's, one whose cursor is read past it, and one
    /// leaving where the cursor is below the bound, which says nothing of
    /// where it ends.
    #[test]
    fn a_loop_that_does_nothing_and_ends_is_left() {
        assert!(left(64, CmpKind::Ne, Body::Idle), "the bound");
        assert!(!left(60, CmpKind::Ne, Body::Idle), "never reached");
        // Away from the bound, the cursor wraps round the address space and
        // meets it there: a loop that only computes ends.
        assert!(
            left(-64, CmpKind::Ne, Body::Idle),
            "round the address space"
        );
        assert!(left(64, CmpKind::Ne, Body::Reads), "reading its frame");
        assert!(
            !left(-64, CmpKind::Ne, Body::Reads),
            "control: reading past every frame"
        );
        assert!(
            !left(64, CmpKind::Ne, Body::ReadsHanded),
            "control: reading memory it was handed"
        );
        assert!(!left(64, CmpKind::Ne, Body::Stores), "a store");
        assert!(!left(64, CmpKind::Ne, Body::ReadPast), "read past it");
        assert!(!left(64, CmpKind::Lt, Body::Idle), "below the bound");
    }

    /// A counter from `0` up by `step` a trip, 32 bits read `unsigned` or
    /// signed, tested at the header: the loop goes on while `i continues
    /// limit`.
    fn counting(
        limit: u32,
        continues: CmpKind,
        step: u32,
        unsigned: bool,
    ) -> SsaFunction<MockTarget> {
        let def = || SsaDefSpec::<MockTarget>::tmp(MockType::U32);
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let zero = builder
            .in_block(0, |block| {
                let zero = block.const_value(def(), ConstValue::U32(0))?;
                block.jump(1)?;
                Ok(zero)
            })
            .expect("entry");
        let cursor = builder
            .in_block(1, |block| block.empty_phi(def()))
            .expect("phi");
        builder
            .in_block(1, |block| {
                let bound = block.const_value(def(), ConstValue::U32(limit))?;
                block.branch_cmp(cursor, bound, continues, unsigned, 2, 3)
            })
            .expect("header");
        let next = builder
            .in_block(2, |block| {
                let stride = block.const_value(def(), ConstValue::U32(step))?;
                let next = block.add(def(), cursor, stride)?;
                block.jump(1)?;
                Ok(next)
            })
            .expect("body");
        builder
            .add_phi_operand(1, cursor, 0, zero)
            .expect("entry operand");
        builder
            .add_phi_operand(1, cursor, 2, next)
            .expect("loop operand");
        builder.in_block(3, |block| block.ret(None)).expect("exit");
        builder.finish().expect("finish")
    }

    /// Whether the counting loop is left.
    fn counted_left(limit: u32, continues: CmpKind, step: u32, unsigned: bool) -> bool {
        let mut ssa = counting(limit, continues, step, unsigned);
        run_mock_pass_boundary(&mut ssa, "idle", |ssa| {
            IdleLoopPass.run(
                ssa,
                &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
            ) == Ok(true)
        })
    }

    /// **A counter tested at the header goes where it ends.** `-O0`'s
    /// `for (i = 0; i <= 7; i++)` with nothing left in its body is a loop
    /// testing at its header, going on while `i <= 7`: `i` reaches `8` in
    /// eight trips, and the loop goes. So does one whose first value fails
    /// the test, and one stepping by `0xffffffff` under `<u 8`, whose first
    /// trip leaves `0xffffffff`. The controls never end, and are kept:
    /// `i <=u 0xffffffff`, which every value meets; `i != 1` from `0` by two,
    /// whose values are all even; and `i <s 8` from `0` by `0x80000000`,
    /// whose two values are both below `8`.
    #[test]
    fn a_counter_tested_at_the_header_goes_where_it_ends() {
        assert!(counted_left(7, CmpKind::Le, 1, true), "i <= 7");
        assert!(counted_left(8, CmpKind::Lt, 3, true), "i < 8 by threes");
        assert!(counted_left(1, CmpKind::Ge, 1, true), "no trip at all");
        assert!(
            counted_left(8, CmpKind::Lt, u32::MAX, true),
            "one trip down to the top"
        );
        assert!(
            !counted_left(u32::MAX, CmpKind::Le, 1, true),
            "control: every value meets it"
        );
        assert!(
            !counted_left(1, CmpKind::Ne, 2, true),
            "control: no even value is one"
        );
        assert!(
            !counted_left(8, CmpKind::Lt, 0x8000_0000, false),
            "control: both values are below eight"
        );
    }

    /// **A loop ends where its orbit holds a value the test fails of.**
    /// Worked by hand, the orbit the residues of the start modulo the
    /// greatest common divisor of the step and the width's turn: up from `0`
    /// by one under `<= 7` meets `8`; under `<=u 255` read as eight bits no
    /// value fails, nor under `<=s 127`, while `<=s 126` fails at `127`; down
    /// from `20` by three under `> 8` meets `8`; a start past the bound fails
    /// at once; down from `0` by one under `<s 8` wraps to the top and fails
    /// there; `>=s -128` read as eight bits fails of no value; `!= 1` from `0`
    /// by two never meets it, `!= 4` does; `<s 8` from `0` by `0x80000000`
    /// reaches only `0` and `-0x80000000`; `== 3` from `3` by a whole turn
    /// never moves.
    #[test]
    fn a_loop_ends_where_its_orbit_fails_the_test() {
        assert!(orbit_ends((0, 7, 1), CmpKind::Le, (32, true)));
        assert!(!orbit_ends((0, 255, 1), CmpKind::Le, (8, true)));
        assert!(!orbit_ends((0, 127, 1), CmpKind::Le, (8, false)));
        assert!(orbit_ends((0, 126, 1), CmpKind::Le, (8, false)));
        assert!(orbit_ends((20, 8, -3), CmpKind::Gt, (32, false)));
        assert!(orbit_ends((10, 8, 1), CmpKind::Lt, (32, false)));
        assert!(orbit_ends((0, 8, -1), CmpKind::Lt, (32, false)));
        assert!(!orbit_ends((-120, -128, -1), CmpKind::Ge, (8, false)));
        assert!(orbit_ends((-120, -127, -1), CmpKind::Ge, (8, false)));
        assert!(!orbit_ends((0, 1, 2), CmpKind::Ne, (32, true)));
        assert!(orbit_ends((0, 4, 2), CmpKind::Ne, (32, true)));
        assert!(!orbit_ends((0, 8, 0x8000_0000), CmpKind::Lt, (32, false)));
        assert!(!orbit_ends((3, 3, 0x1_0000_0000), CmpKind::Eq, (32, true)));
        // Regression for S8: widths > 126 (e.g. 128-bit counters) must fail
        // closed rather than clamping to 126 bits.
        assert!(!ends_unwrapped((0, 7, 1), CmpKind::Le, (128, true)));
        assert!(!orbit_ends((0, 7, 1), CmpKind::Le, (128, true)));
        assert!(!ends_unwrapped((0, 7, 1), CmpKind::Le, (0, true)));
        assert!(!orbit_ends((0, 7, 1), CmpKind::Le, (0, true)));
    }
}

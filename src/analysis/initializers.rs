//! Which static accesses of a function may run a type initializer.
//!
//! A runtime with type initializers runs one on its type's first static
//! access ([`Target::static_access_runs_initializer`]), and an initializer is
//! code: it may write whatever a call may, so `t1 = B.x; _ = A.y; t2 = B.x`
//! reads `B.x` twice where `A`'s initializer writes it. An operation alone
//! cannot tell a first access from a later one, and says it may run one
//! ([`SsaOp::runs_initializer`]); a function can. An access to a field that an
//! access before it reached on every way there finds the type's initializer
//! run already, or running (an access from within it), and runs none: the
//! type is the field's, and the initializer runs once.
//!
//! Memory SSA reads it ([`MemoryLocator::with_initializers`]): an access that
//! may run one is a barrier, every other a plain access of its field.
//!
//! [`MemoryLocator::with_initializers`]: crate::analysis::memory::MemoryLocator::with_initializers

use crate::{
    analysis::{
        cfg::SsaCfg,
        everyway::{EveryWay, Made},
    },
    ir::{SsaFunction, SsaOp},
    target::Target,
};

/// Which static accesses of one function may run a type initializer
/// ([`Self::runs_at`]).
#[derive(Debug, Clone)]
pub struct Initializers<'a, T: Target> {
    /// The function.
    ssa: &'a SsaFunction<T>,
    /// The fields an access reached on every way into each block; `None`
    /// where no access of the function may run an initializer.
    reached: Option<EveryWay<T::FieldRef>>,
}

impl<'a, T: Target> Initializers<'a, T> {
    /// The static accesses of `ssa` that may run a type initializer.
    #[must_use]
    pub fn of(ssa: &'a SsaFunction<T>) -> Self {
        let cfg = SsaCfg::from_ssa(ssa);
        Self::of_with_cfg(ssa, &cfg)
    }

    /// The static accesses of `ssa` that may run a type initializer, reusing
    /// an already-built `cfg`.
    #[must_use]
    pub fn of_with_cfg(ssa: &'a SsaFunction<T>, cfg: &SsaCfg<'_, T>) -> Self {
        let any = ssa
            .iter_instructions()
            .any(|(_, _, instruction)| instruction.op().runs_initializer());
        Self {
            ssa,
            reached: any.then(|| EveryWay::of_with_cfg(ssa, cfg, Self::step)),
        }
    }

    /// Whether `op`, row `row` of `block`, may run a type initializer: a
    /// static access that may run its field's type's
    /// ([`SsaOp::runs_initializer`]), and that no access of the same field
    /// precedes on every way to it.
    #[must_use]
    pub fn runs_at(&self, op: &SsaOp<T>, block: usize, row: usize) -> bool {
        let (Some(field), Some(reached)) = (op.static_field(), &self.reached) else {
            return false;
        };
        op.runs_initializer() && !reached.before(self.ssa, Self::step, block, row, field)
    }

    /// What `op` does to the fields reached: a static access that may run its
    /// type's initializer reaches its field, whether it runs it or finds it
    /// run. Nothing un-runs an initializer, so nothing clears them.
    fn step(op: &SsaOp<T>, _block: usize, _row: usize) -> Made<T::FieldRef> {
        match op.static_field() {
            Some(field) if op.runs_initializer() => Made::Key(field.clone()),
            _ => Made::Nothing,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        analysis::initializers::Initializers,
        ir::{
            block::SsaBlock,
            exception::{BlockRange, SsaExceptionHandler},
            function::SsaFunction,
            instruction::SsaInstruction,
            ops::{AccessQualifiers, SsaOp},
            variable::{DefSite, SsaVarId, VariableOrigin},
        },
        testing::{MOCK_FIELDS_INITIALIZED, MockTarget, MockType},
    };

    /// `A.y`, a field a type initializer guards.
    const A: u32 = MOCK_FIELDS_INITIALIZED.start + 7;
    /// `B.x`, another.
    const B: u32 = MOCK_FIELDS_INITIALIZED.start + 5;
    /// A script's global, which no initializer guards.
    const GLOBAL: u32 = 3;

    /// How a block of [`function`] leaves.
    enum Exit {
        Jump(usize),
        Branch(usize, usize),
        Return,
    }

    /// A function whose block `i` reads the static fields `blocks[i].0`, in
    /// order, and then leaves by `blocks[i].1`.
    fn function(blocks: Vec<(Vec<u32>, Exit)>) -> SsaFunction<MockTarget> {
        let mut ssa = SsaFunction::new(1, 0);
        let condition = SsaVarId::from_index(0);
        for (index, (reads, exit)) in blocks.into_iter().enumerate() {
            let mut block = SsaBlock::new(index);
            for (row, field) in reads.into_iter().enumerate() {
                let dest = ssa.create_variable(
                    VariableOrigin::Local(0),
                    0,
                    DefSite::instruction(index, row),
                    MockType::I32,
                );
                block.add_instruction(SsaInstruction::synthetic(SsaOp::LoadStaticField {
                    dest,
                    field,
                    access: AccessQualifiers::default(),
                }));
            }
            block.add_instruction(SsaInstruction::synthetic(match exit {
                Exit::Jump(target) => SsaOp::Jump { target },
                Exit::Branch(true_target, false_target) => SsaOp::Branch {
                    condition,
                    true_target,
                    false_target,
                },
                Exit::Return => SsaOp::returns(None),
            }));
            ssa.add_block(block);
        }
        ssa.recompute_uses();
        ssa
    }

    /// Which `(block, row)` of `ssa` may run an initializer.
    fn running(ssa: &SsaFunction<MockTarget>) -> Vec<(usize, usize)> {
        let initializers = Initializers::of(ssa);
        ssa.iter_instructions()
            .filter(|(block, row, instruction)| {
                initializers.runs_at(instruction.op(), *block, *row)
            })
            .map(|(block, row, _)| (block, row))
            .collect()
    }

    /// **A second access of a field runs nothing.** The first read of `A.y`
    /// runs `A`'s initializer and the second finds it run; `B.x`'s first read
    /// runs `B`'s, whatever `A`'s did.
    #[test]
    fn a_second_access_of_a_field_runs_nothing() {
        let ssa = function(vec![(vec![A, A, B], Exit::Return)]);
        assert_eq!(running(&ssa), vec![(0, 0), (0, 2)]);
    }

    /// **An access after a join runs an initializer unless every way read its
    /// field.** Where the entry read `A.y`, neither arm's read nor the join's
    /// runs anything; where only one arm read it, the join's read may be the
    /// first.
    #[test]
    fn an_access_after_a_join_runs_an_initializer_unless_every_way_reached_it() {
        let diamond = |entry: u32| {
            function(vec![
                (vec![entry], Exit::Branch(1, 2)),
                (vec![A], Exit::Jump(3)),
                (vec![], Exit::Jump(3)),
                (vec![A], Exit::Return),
            ])
        };
        assert_eq!(running(&diamond(A)), vec![(0, 0)]);
        assert_eq!(running(&diamond(B)), vec![(0, 0), (1, 0), (3, 0)]);
    }

    /// **A loop's access may be the first on the way in.** The header's read of
    /// `A.y` is reached from the entry, which read nothing, as well as round
    /// the loop.
    #[test]
    fn a_loop_s_first_iteration_may_run_an_initializer() {
        let ssa = function(vec![
            (vec![], Exit::Jump(1)),
            (vec![A], Exit::Branch(1, 2)),
            (vec![A], Exit::Return),
        ]);
        assert_eq!(running(&ssa), vec![(1, 0)]);
    }

    /// **A handler's access may be the first.** A throw from the protected
    /// block reaches the handler from anywhere in it, before its read of
    /// `A.y` as much as after.
    #[test]
    fn a_handler_s_access_may_run_an_initializer() {
        let mut ssa = function(vec![
            (vec![], Exit::Jump(1)),
            (vec![A], Exit::Return),
            (vec![A], Exit::Return),
        ]);
        ssa.set_exception_handlers(vec![SsaExceptionHandler {
            flags: 0,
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
        assert_eq!(running(&ssa), vec![(1, 0), (2, 0)]);
    }

    /// **A script's global runs nothing.** No initializer guards it, first
    /// access or not.
    #[test]
    fn a_global_runs_no_initializer() {
        let ssa = function(vec![(vec![GLOBAL, A], Exit::Return)]);
        assert_eq!(running(&ssa), vec![(0, 1)]);
    }
}

//! A run knows the flags an operation states from what it knows of the
//! operation.

use std::error::Error;

use analyssa::{
    analysis::{
        context::AnalysisContext,
        execution::{Completion, StaticExecution, Value},
        flags::FlagConventions,
    },
    ir::{
        FlagCondition, SsaOp,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        value::ConstValue,
    },
    testing::{MACHINE, MockTarget, MockType},
};

/// A root doubling `0x9800_00fe` with `add` and branching on its carry
/// (`add ebx, ebx; jb`): 1 where it carried, 2 where not.
fn root() -> Result<SsaFunction<MockTarget>, Box<dyn Error>> {
    let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
    builder.in_block(0, |block| {
        let buffer =
            block.const_value(SsaDefSpec::tmp(MockType::U32), ConstValue::U32(0x9800_00fe))?;
        let (_, flags) = block.emit_two_defs(
            SsaDefSpec::tmp(MockType::U32),
            SsaDefSpec::tmp(MockType::U32),
            |dest, flags| SsaOp::Add {
                dest,
                left: buffer,
                right: buffer,
                flags: Some(flags),
            },
        )?;
        block.branch_flags(flags, FlagCondition::Carry, 1, 2)
    })?;
    for (block, returned) in [(1, 1), (2, 2)] {
        builder.in_block(block, |block| {
            let value =
                block.const_value(SsaDefSpec::tmp(MockType::U32), ConstValue::U32(returned))?;
            block.ret(Some(value))
        })?;
    }
    Ok(builder.finish()?)
}

/// **A branch on the carry of an addition of known values takes the edge
/// the carry states.** UPX's bit reader doubles its bit buffer and branches
/// on the carry; the run defined the addition's flags as unknown, whatever
/// it knew of the buffer, and every bit test forked. Under x86's conventions
/// the top bit carried out, and the run takes one edge; a machine stating no
/// conventions states the carry all the same, as every architecture sets it.
#[test]
fn a_branch_on_the_carry_of_known_values_takes_its_edge() -> Result<(), Box<dyn Error>> {
    let root = root()?;
    for (conventions, case) in [
        (FlagConventions::X86, "x86"),
        (FlagConventions::UNSTATED, "no conventions"),
    ] {
        let context = AnalysisContext::new(MACHINE.with_flag_conventions(conventions));
        let facts = StaticExecution::new(&root, &context).with_method(0).run();
        assert_eq!(facts.completion(), Completion::Complete, "{case}");
        assert_eq!(
            facts.returned(),
            Some(&Value::Const(ConstValue::U32(1))),
            "{case}: the carry set"
        );
    }
    Ok(())
}

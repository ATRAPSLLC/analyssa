//! The function passes a normalization runs, each applied to a copy of a
//! function: what the differential tests and the fuzz targets judge.

use crate::{
    analysis::context::AnalysisContext,
    events::NullListener,
    ir::function::SsaFunction,
    passes::{
        AlgebraicSimplificationPass, BlockMergingPass, ControlFlowSimplificationPass,
        CopyPropagationPass, DeadCodeEliminationPass, GlobalValueNumberingPass,
        InductionRebasePass, JumpThreadingPass, LicmPass, LoopCanonicalizationPass,
        MemoryOptimizationPass, OpaquePredicatePass, ReassociationPass, StrengthReductionPass,
        ValueRangePropagationPass,
    },
    scheduling::{FunctionPass, PassEnv},
    testing::{MACHINE, MockTarget},
};

/// One function pass, by name.
pub struct Rewrite {
    /// The pass's name.
    name: &'static str,
    /// The pass.
    pass: Box<dyn FunctionPass<MockTarget>>,
}

impl Rewrite {
    /// Every function pass analyssa's normalization runs.
    #[must_use]
    pub fn all() -> Vec<Self> {
        let rewrite = |name, pass: Box<dyn FunctionPass<MockTarget>>| Self { name, pass };
        vec![
            rewrite("gvn", Box::new(GlobalValueNumberingPass)),
            rewrite("dce", Box::new(DeadCodeEliminationPass)),
            rewrite("algebraic", Box::new(AlgebraicSimplificationPass)),
            rewrite("copies", Box::new(CopyPropagationPass)),
            rewrite("memory", Box::new(MemoryOptimizationPass)),
            rewrite("blockmerge", Box::new(BlockMergingPass)),
            rewrite("controlflow", Box::new(ControlFlowSimplificationPass)),
            rewrite("licm", Box::new(LicmPass)),
            rewrite("reassociate", Box::new(ReassociationPass)),
            rewrite(
                "predicates",
                Box::<OpaquePredicatePass<MockTarget>>::default(),
            ),
            rewrite("ranges", Box::new(ValueRangePropagationPass)),
            rewrite("threading", Box::new(JumpThreadingPass)),
            rewrite("strength", Box::new(StrengthReductionPass)),
            rewrite("loopcanon", Box::new(LoopCanonicalizationPass)),
            rewrite("rebase", Box::new(InductionRebasePass)),
        ]
    }

    /// The pass's name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The pass run over a copy of `ssa`: the copy as the pass left it,
    /// whether it reported a change, an error or nothing.
    #[must_use]
    pub fn apply(&self, ssa: &SsaFunction<MockTarget>) -> SsaFunction<MockTarget> {
        let mut copy = ssa.clone();
        let method = 0u32;
        let env = PassEnv::new(&method, &NullListener, AnalysisContext::new(MACHINE));
        let _ = self.pass.run(&mut copy, &env);
        copy
    }
}

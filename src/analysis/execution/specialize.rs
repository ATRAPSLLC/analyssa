//! Context-sensitive SSA specialization (partial evaluation).
//!
//! Specializes a function with respect to statically known state (constants,
//! read-only image bytes, bound entry arguments, private-stack state, and
//! decoded buffers) while preserving dynamic computations as residual SSA
//! operations and phis. Control-flow flattening dispatchers and bytecode VM
//! interpreters are both instances of this single mechanism: static control
//! folds away, dynamic payload arithmetic survives verbatim, and genuine
//! dynamic loops form clean residual backedges.

mod context;
mod domain;
mod driver;
mod emit;

use std::collections::BTreeMap;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{
    analysis::{
        budget::Exhaustion,
        context::AnalysisContext,
        execution::{
            Address, ExecutionHost, Value,
            memory::Memory,
            specialize::{
                context::Demoted,
                driver::{
                    AttemptOutcome, BodyCache, DoneOutcome, Driver, DriverInput, count_dispatches,
                    count_ops,
                },
            },
        },
        verifier::{SsaVerifier, VerifyLevel},
    },
    events::NullListener,
    ir::{function::SsaFunction, value::ConstValue, variable::SsaVarId},
    passes::{
        AlgebraicSimplificationPass, BlockMergingPass, ControlFlowSimplificationPass,
        CopyPropagationPass, DeadCodeEliminationPass, MemoryOptimizationPass,
    },
    scheduling::{FunctionPass, FunctionPipeline, PassEnv, PassGroup, PipelineSpec},
    target::Target,
};

/// Maximum generalization restarts before giving up on a diverging specialization.
const MAX_GENERALIZATION_ROUNDS: usize = 32;

/// Controls what transformations and profitability checks [`Specializer`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SpecializationConfig {
    /// Whether calls to stable host bodies may be specialized inline up to
    /// [`Budget::SpecCallDepth`](crate::analysis::budget::Budget::SpecCallDepth).
    pub allow_call_inlining: bool,
    /// Whether functions containing exception handlers are admitted.
    pub allow_exception_handlers: bool,
    /// Whether post-specialization cleanup passes (copy propagation, DCE,
    /// control-flow simplification, block merging, algebraic simplification)
    /// run before computing profitability metrics.
    pub simplify: bool,
    /// Whether [`Specializer::run`] requires strict dispatch reduction or
    /// size improvement before accepting the specialized body.
    pub require_profitable: bool,
    /// Maximum allowed residual-to-original operation ratio (in percent, e.g.
    /// `400` permits up to 4x expansion when dispatchers are eliminated).
    pub max_expansion_percent: usize,
}

impl Default for SpecializationConfig {
    fn default() -> Self {
        Self {
            allow_call_inlining: true,
            allow_exception_handlers: false,
            simplify: true,
            require_profitable: true,
            max_expansion_percent: 400,
        }
    }
}

/// Structural measurements comparing a function before and after specialization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SpecializationMetrics {
    /// Basic blocks in the original function.
    pub original_blocks: usize,
    /// Instructions plus phi nodes in the original function.
    pub original_ops: usize,
    /// Dispatcher structures (loops, switches, indirect transfers) in the original function.
    pub original_dispatches: usize,
    /// Basic blocks in the specialized residual function.
    pub residual_blocks: usize,
    /// Instructions plus phi nodes in the specialized residual function.
    pub residual_ops: usize,
    /// Dispatcher structures remaining in the specialized residual function.
    pub residual_dispatches: usize,
    /// Distinct `(block, static_state)` residual contexts created.
    pub contexts_created: usize,
    /// Static locations demoted to dynamic across generalization rounds.
    pub generalizations: usize,
    /// Total abstract transfer steps executed.
    pub steps: usize,
}

impl SpecializationMetrics {
    /// Returns whether specialization achieved a strict structural improvement
    /// within `max_expansion_percent`.
    #[must_use]
    pub const fn is_profitable(self, max_expansion_percent: usize) -> bool {
        let eliminated_dispatch = self.residual_dispatches < self.original_dispatches;
        let shrank_ops = self.residual_ops < self.original_ops;
        if !eliminated_dispatch && !shrank_ops {
            return false;
        }
        let allowed_ops = self
            .original_ops
            .saturating_mul(max_expansion_percent)
            .checked_div(100);
        match allowed_ops {
            Some(limit) => {
                let floor = if limit > 64 { limit } else { 64 };
                self.residual_ops <= floor
            }
            None => false,
        }
    }
}

/// Why specialization declined to replace or emit a specialized body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SpecializationRefusal {
    /// The owner's interrupt fired before specialization completed.
    Cancelled,
    /// A configured specialization or residual budget was exceeded.
    Exhausted(Exhaustion),
    /// The source function has no basic blocks.
    EmptyFunction,
    /// The source function has exception handlers and the config excludes them.
    UnsupportedExceptionHandlers,
    /// The host could not attest that the source code is immutable.
    UnstableCode,
    /// A static address or value had no sound residual materialization.
    Unmaterializable,
    /// The source function contained a malformed SSA reference.
    MalformedSource,
    /// Too many generalization rounds were needed without converging.
    GeneralizationLimit,
    /// The constructed residual function failed full SSA verification.
    VerificationFailed,
    /// The residual function was valid but did not satisfy the profitability gate.
    NotProfitable(SpecializationMetrics),
}

/// A verified residual function produced by [`Specializer`].
#[derive(Debug, Clone)]
pub struct SpecializedFunction<T: Target> {
    /// The verified (and optionally simplified) residual SSA function.
    pub function: SsaFunction<T>,
    /// Mapping from kept source entry input variables to residual entry inputs.
    pub kept_inputs: Vec<(SsaVarId, SsaVarId)>,
    /// Structural before/after metrics of the specialization.
    pub metrics: SpecializationMetrics,
    /// Source bodies entered during specialization (root first, followed by
    /// any inlined callees).
    pub entered_bodies: Vec<Option<T::MethodRef>>,
}

/// Outcome of running [`Specializer::run`].
#[derive(Debug, Clone)]
pub enum SpecializationOutcome<T: Target> {
    /// Specialization succeeded, verified cleanly, and met profitability criteria.
    Specialized(Box<SpecializedFunction<T>>),
    /// Specialization stopped or was declined; the original body remains intact.
    Refused(SpecializationRefusal),
}

/// Context-sensitive partial evaluator over typed [`SsaFunction`]s.
pub struct Specializer<'a, T: Target> {
    /// Function to specialize.
    ssa: &'a SsaFunction<T>,
    /// Machine semantics, image oracle, budgets, and interrupt.
    context: &'a AnalysisContext<'a>,
    /// Host supplying callee bodies, models, address lookup, and ABI bindings.
    host: &'a dyn ExecutionHost<T>,
    /// Host method identity of `ssa`, when known.
    method: Option<T::MethodRef>,
    /// Entry values bound statically before specialization starts (e.g. a
    /// fixed bytecode program pointer passed at a call site).
    entry_bindings: BTreeMap<SsaVarId, Value<T>>,
    /// Initial memory state carried into the specialization (e.g. a decoded
    /// buffer written by the caller before invoking the interpreter).
    initial_memory: Memory,
    /// Symbolic constants recorded for static `Root::Symbol` addresses so
    /// residual materializations keep symbolic identity.
    symbol_constants: BTreeMap<Address, (ConstValue<T>, T::Type)>,
    /// Policy and profitability settings.
    config: SpecializationConfig,
}

impl<'a, T: Target> Specializer<'a, T> {
    /// Creates a specializer for `ssa` under `context`, with no bound entry
    /// arguments and opaque calls.
    #[must_use]
    pub fn new(ssa: &'a SsaFunction<T>, context: &'a AnalysisContext<'a>) -> Self {
        Self {
            ssa,
            context,
            host: &(),
            method: None,
            entry_bindings: BTreeMap::new(),
            initial_memory: Memory::default(),
            symbol_constants: BTreeMap::new(),
            config: SpecializationConfig::default(),
        }
    }

    /// Supplies the host answering call bodies, address lookups, and stability.
    #[must_use]
    pub fn with_host(mut self, host: &'a dyn ExecutionHost<T>) -> Self {
        self.host = host;
        self
    }

    /// Names the root function as `method` for host queries.
    #[must_use]
    pub fn with_method(mut self, method: T::MethodRef) -> Self {
        self.method = Some(method);
        self
    }

    /// Binds one entry parameter or live-in variable to a static [`Value`].
    #[must_use]
    pub fn with_entry_binding(mut self, var: SsaVarId, value: Value<T>) -> Self {
        self.entry_bindings.insert(var, value);
        self
    }

    /// Binds multiple entry parameters or live-in variables to static values.
    #[must_use]
    pub fn with_entry_bindings(
        mut self,
        bindings: impl IntoIterator<Item = (SsaVarId, Value<T>)>,
    ) -> Self {
        self.entry_bindings.extend(bindings);
        self
    }

    /// Seeds known immutable or pre-decoded bytes at `address` before entering `ssa`.
    #[must_use]
    pub fn with_initial_bytes(mut self, address: Address, bytes: &[u8]) -> Self {
        self.initial_memory.store_bytes(address, bytes);
        self
    }

    /// Seeds a pointer-sized symbolic or numeric address at `address` before
    /// entering `ssa` (such as a stack-passed pointer argument on `cdecl`).
    #[must_use]
    pub fn with_initial_address(mut self, address: Address, target: Address, width: u8) -> Self {
        self.initial_memory.store_address(address, target, width);
        self
    }

    /// Records the symbolic constant naming `address` so residual instructions
    /// that still reference `address` preserve symbolic identity.
    #[must_use]
    pub fn with_symbol_constant(
        mut self,
        address: Address,
        constant: ConstValue<T>,
        ty: T::Type,
    ) -> Self {
        self.symbol_constants.insert(address, (constant, ty));
        self
    }

    /// Sets the specialization configuration.
    #[must_use]
    pub const fn with_config(mut self, config: SpecializationConfig) -> Self {
        self.config = config;
        self
    }

    /// Runs context-sensitive specialization transactionally, restarting cleanly
    /// if per-block context limits trigger generalization.
    #[must_use]
    pub fn run(self) -> SpecializationOutcome<T> {
        let mut demoted = Demoted::default();
        let mut prior_steps = 0usize;
        let mut body_cache = BodyCache::default();

        for _ in 0..=MAX_GENERALIZATION_ROUNDS {
            let outcome = Driver::run(DriverInput {
                root: self.ssa,
                method: self.method.clone(),
                context: self.context,
                host: self.host,
                config: self.config,
                entry_bindings: &self.entry_bindings,
                initial_memory: self.initial_memory.clone(),
                symbol_constants: &self.symbol_constants,
                demoted: &demoted,
                prior_steps,
                body_cache: &mut body_cache,
            });
            match outcome {
                AttemptOutcome::Done(done) => {
                    let DoneOutcome {
                        mut function,
                        mut kept_inputs,
                        mut metrics,
                        entered_bodies,
                    } = *done;
                    if self.config.simplify {
                        function.reset_variable_remap();
                        simplify_residual(&mut function, self.method.as_ref(), self.context);
                        let remap = function.variable_remap();
                        kept_inputs.retain_mut(|(_, res_var)| match remap.get(*res_var) {
                            Some(new_id) => {
                                *res_var = new_id;
                                true
                            }
                            None => false,
                        });
                        let errors = SsaVerifier::new(&function).verify(VerifyLevel::Full);
                        if !errors.is_empty() {
                            return SpecializationOutcome::Refused(
                                SpecializationRefusal::VerificationFailed,
                            );
                        }
                        metrics.residual_blocks = function.block_count();
                        metrics.residual_ops = count_ops(&function);
                        metrics.residual_dispatches = count_dispatches(&function, self.context);
                    }
                    if self.config.require_profitable
                        && !metrics.is_profitable(self.config.max_expansion_percent)
                    {
                        return SpecializationOutcome::Refused(
                            SpecializationRefusal::NotProfitable(metrics),
                        );
                    }
                    return SpecializationOutcome::Specialized(Box::new(SpecializedFunction {
                        function,
                        kept_inputs,
                        metrics,
                        entered_bodies,
                    }));
                }
                AttemptOutcome::Generalize {
                    body,
                    block,
                    target,
                    steps,
                } => {
                    prior_steps = steps;
                    if !demoted.demote(body, block, target) {
                        return SpecializationOutcome::Refused(
                            SpecializationRefusal::GeneralizationLimit,
                        );
                    }
                }
                AttemptOutcome::Refused(reason) => {
                    return SpecializationOutcome::Refused(reason);
                }
            }
        }

        SpecializationOutcome::Refused(SpecializationRefusal::GeneralizationLimit)
    }
}

/// Runs transactional cleanup passes over a freshly emitted residual function
/// to fold trivial phis, collapse edge trampolines, and simplify residual
/// arithmetic (including MBA expressions exposed after dispatch removal).
fn simplify_residual<T: Target>(
    function: &mut SsaFunction<T>,
    method: Option<&T::MethodRef>,
    context: &AnalysisContext<'_>,
) {
    if let Some(method) = method {
        let passes: Vec<Box<dyn FunctionPass<T>>> = vec![
            Box::new(CopyPropagationPass),
            Box::new(AlgebraicSimplificationPass::new()),
            Box::new(MemoryOptimizationPass),
            Box::new(ControlFlowSimplificationPass),
            Box::new(BlockMergingPass),
            Box::new(DeadCodeEliminationPass),
        ];
        let spec = PipelineSpec::new(vec![PassGroup::new("specialize-cleanup", passes)])
            .verifying(Some(VerifyLevel::Full));
        let mut pipeline = FunctionPipeline::new(spec);
        let listener = NullListener;
        let env = PassEnv::new(method, &listener, *context);
        let _ = pipeline.run(function, &env);
    } else {
        function.repair_ssa();
    }
    function.canonicalize();
}

//! Running a list of passes over one function, to a fixpoint, and saying what
//! happened.
//!
//! [`PassScheduler`](crate::scheduling::PassScheduler) is the whole-program
//! driver: it orders passes by capability, dispatches across methods and tracks
//! which are dirty. A host that has one function and a list of passes needs
//! none of that, and every one that tried wrote the same loop instead - run the
//! group, catch the rollback, iterate until nothing changes, give up at a cap.
//! Written twice it came out twice, with different answers for the same
//! questions: whether an unconverged run is an error, whether a rolled-back
//! group counts as a change, and whether anyone is told at all.
//!
//! The loop is here, the list is data ([`PipelineSpec`]), and what happened
//! comes back as a [`PipelineReport`] rather than a log line. That last part is
//! the one that matters: a group that fails verification is **rolled back and
//! the pass reports no change**, so a pipeline that only returns "changed"
//! cannot tell "there was nothing to do" from "everything it did was thrown
//! away". One of those is a healthy function and the other is a defect in a
//! pass, and a host that cannot see the difference finds out much later.

use std::{collections::BTreeSet, fmt};

use crate::{
    analysis::{VerifyLevel, budget::Budget},
    ir::function::SsaFunction,
    scheduling::{
        env::{FunctionPass, PassEnv, run_pass_with_repair},
        transaction::{GROUP_VERIFY_LEVEL, GroupOutcome, PassTransaction, Verify},
    },
    target::Target,
};

/// How a group's passes are snapshotted and what its failure costs.
///
/// A failure never costs the work of the passes that did not fail: the
/// passes that succeed alone are kept, and the one that failed is named in the
/// report, whatever the policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupPolicy {
    /// One snapshot for the group; if it fails, restore it and re-run the
    /// passes one at a time under their own snapshots.
    ///
    /// The default. The re-run is paid only on a failure, which should not
    /// happen at all, and buys the two things a group-level restore alone
    /// cannot: the work of the passes that succeed alone, which the restore
    /// discarded along with the rest, and the name of the pass whose own run
    /// is rejected. A failing pass stops the group's run where it fails: the
    /// passes after it would only run on what it left.
    #[default]
    Group,
    /// A snapshot per pass, always.
    ///
    /// For a group whose passes are known to be able to break each other, where
    /// the group-level attempt would usually be wasted work.
    PerPass,
    /// No snapshot, no verification, no rollback.
    ///
    /// For passes a host trusts absolutely, or a stage where a later
    /// reconstruction will repair whatever happens. Nothing is checked, so
    /// nothing is reported: a rollback cannot appear in the report for a group
    /// that cannot roll back.
    Unguarded,
}

/// One named group of passes, and what protects it.
pub struct PassGroup<T: Target> {
    /// The group's name, as it appears in the report.
    pub name: &'static str,
    /// The passes, in the order they run.
    pub passes: Vec<Box<dyn FunctionPass<T>>>,
    /// How much its failure is allowed to cost.
    pub policy: GroupPolicy,
}

impl<T: Target> PassGroup<T> {
    /// Builds a group with the default policy.
    ///
    /// # Arguments
    ///
    /// * `name` - The group's name, as it appears in the report.
    /// * `passes` - The passes, in the order they run.
    #[must_use]
    pub fn new(name: &'static str, passes: Vec<Box<dyn FunctionPass<T>>>) -> Self {
        Self {
            name,
            passes,
            policy: GroupPolicy::default(),
        }
    }

    /// Sets the group's policy.
    ///
    /// # Arguments
    ///
    /// * `policy` - How much the group's failure is allowed to cost.
    #[must_use]
    pub fn with_policy(mut self, policy: GroupPolicy) -> Self {
        self.policy = policy;
        self
    }
}

impl<T: Target> fmt::Debug for PassGroup<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PassGroup")
            .field("name", &self.name)
            .field("passes", &self.passes.len())
            .field("policy", &self.policy)
            .finish()
    }
}

/// A pipeline, as data.
///
/// Stated rather than coded, so the *order passes run in* is a value a host can
/// read, print, compare against another host's, and reuse. Two hosts running
/// "the normalization pipeline" should be running the same one, and this is
/// what makes that checkable.
pub struct PipelineSpec<T: Target> {
    /// The groups, in the order they run within one iteration.
    ///
    /// The most iterations of the whole list are the host's
    /// [`Budget::PipelineRounds`], and a run that reaches them without
    /// settling is reported as unconverged rather than treated as finished.
    pub groups: Vec<PassGroup<T>>,
    /// The level a guarded group's result is verified at, or `None` to accept
    /// results unverified.
    pub verify: Option<VerifyLevel>,
    /// Whether to record a per-pass trace in the report.
    ///
    /// Off by default: the trace is one entry per pass per iteration, which a
    /// host wants while diagnosing and not while running.
    pub telemetry: bool,
}

impl<T: Target> PipelineSpec<T> {
    /// Builds a spec from its groups, with no telemetry.
    ///
    /// # Arguments
    ///
    /// * `groups` - The groups, in the order they run.
    #[must_use]
    pub const fn new(groups: Vec<PassGroup<T>>) -> Self {
        Self {
            groups,
            verify: Some(GROUP_VERIFY_LEVEL),
            telemetry: false,
        }
    }

    /// Records a per-pass trace in the report.
    #[must_use]
    pub const fn with_telemetry(mut self) -> Self {
        self.telemetry = true;
        self
    }

    /// Sets the level guarded groups are verified at.
    ///
    /// # Arguments
    ///
    /// * `verify` - The level, or `None` to accept results unverified.
    #[must_use]
    pub const fn verifying(mut self, verify: Option<VerifyLevel>) -> Self {
        self.verify = verify;
        self
    }

    /// Turns the spec into the one a host re-runs to explain a report: it
    /// records the per-pass trace, an entry per pass per iteration, which an
    /// ordinary run does not pay for.
    #[must_use]
    pub const fn diagnose(mut self) -> Self {
        self.telemetry = true;
        self
    }
}

impl<T: Target> fmt::Debug for PipelineSpec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineSpec")
            .field("groups", &self.groups)
            .field("verify", &self.verify)
            .field("telemetry", &self.telemetry)
            .finish()
    }
}

/// Why a group's or a pass's work was discarded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollbackReason {
    /// The result did not verify, or a pass panicked.
    ///
    /// The transaction does not distinguish the two at its boundary: both
    /// restore the function, and both are a defect in a pass rather than a
    /// property of the input.
    Rejected,
    /// A pass returned an error.
    ///
    /// Under every policy but [`GroupPolicy::Unguarded`] the work was
    /// discarded with it; under that one nothing is discarded, and this is the
    /// record that something went wrong anyway.
    Failed,
}

/// One discarded piece of work.
///
/// The record a host needs to answer "why did this method not improve": a
/// pipeline that reports only `changed` cannot tell a function with nothing to
/// do from one where every rewrite was thrown away.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rollback {
    /// The group whose work was discarded.
    pub group: &'static str,
    /// The pass, when isolation identified one.
    ///
    /// `None` for a group rolled back as a whole: re-running its passes one at
    /// a time found none that failed on its own, so it was their combination.
    pub pass: Option<&'static str>,
    /// Which iteration of the fixpoint it happened in, counting from one.
    pub iteration: usize,
    /// Why the work was discarded.
    pub reason: RollbackReason,
}

/// One pass run, when telemetry is on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassRun {
    /// The group the pass belongs to.
    pub group: &'static str,
    /// The pass.
    pub pass: &'static str,
    /// Which iteration it ran in, counting from one.
    pub iteration: usize,
    /// Whether it rewrote the function and the rewrite was kept.
    pub changed: bool,
}

/// What a pipeline run did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PipelineReport {
    /// Iterations entered, counting from one. The last one stops as soon as
    /// every pass has seen the function as it stands, so it need not have run
    /// the whole list.
    pub iterations: usize,
    /// Whether the run settled rather than hitting the cap.
    pub converged: bool,
    /// Whether any group rewrote the function and the rewrite was kept.
    pub changed: bool,
    /// One entry per pass run, when the spec asked for telemetry.
    pub trace: Vec<PassRun>,
    /// Every piece of work that was discarded.
    ///
    /// Empty is the healthy answer. A non-empty list on a corpus is the signal
    /// that a pass is producing IR the verifier rejects - which otherwise shows
    /// up only as a pipeline that quietly improves nothing.
    pub rollbacks: Vec<Rollback>,
    /// Whether the host's interrupt stopped the run before it settled
    /// ([`AnalysisContext::with_interrupt`](crate::analysis::AnalysisContext::with_interrupt)):
    /// the function is then part rewritten, and the caller is to discard
    /// it rather than use it.
    pub interrupted: bool,
}

impl PipelineReport {
    /// Whether the run settled with nothing discarded.
    #[must_use]
    pub fn clean(&self) -> bool {
        self.converged && self.rollbacks.is_empty()
    }

    /// The iterations in which both `first` and `second` rewrote the
    /// function, by pass name, as the trace records them ([`PassRun`]): how
    /// often two opposite passes, one undoing the shape the other makes,
    /// both moved in one round. Two that undo each other move together every
    /// round until the cap, so a count above one or two shows the pair going
    /// round long before the cap would. Zero without telemetry.
    #[must_use]
    pub fn rounds_changed_by_both(&self, first: &str, second: &str) -> usize {
        let changed = |pass: &str| {
            self.trace
                .iter()
                .filter(|run| run.changed && run.pass == pass)
                .map(|run| run.iteration)
                .collect::<BTreeSet<_>>()
        };
        changed(first).intersection(&changed(second)).count()
    }
}

/// A pipeline run under way: what it has reported and how far it has settled.
struct Progress {
    /// The report being built.
    report: PipelineReport,
    /// Whether to record one trace entry per pass run.
    telemetry: bool,
    /// The iteration running, counting from one.
    iteration: usize,
    /// The passes in the pipeline.
    passes: usize,
    /// Passes run since the function last changed, each having left it alone.
    quiet: usize,
}

impl Progress {
    /// Whether every pass has run on the function as it stands and left it
    /// alone. A pass is a function of what it is handed, so running any of them
    /// again would repeat an answer already in hand.
    const fn settled(&self) -> bool {
        self.quiet >= self.passes
    }

    /// Whether the run must stop: `env`'s interrupt has tripped, which marks
    /// the run interrupted. Asked before a pass, and after one, whose outcome
    /// a tripped interrupt explains: a pass stopped part way is no failure to
    /// record, and the run's function is discarded with it.
    fn stopped<T: Target>(&mut self, env: &PassEnv<'_, T>) -> bool {
        if !self.report.interrupted && env.context().interrupted() {
            self.report.interrupted = true;
            self.report.converged = false;
        }
        self.report.interrupted
    }

    /// Notes one pass run and whether it changed the function.
    const fn note(&mut self, changed: bool) {
        self.quiet = if changed {
            0
        } else {
            self.quiet.saturating_add(1)
        };
    }

    /// Records one pass run, when telemetry is on.
    fn trace(&mut self, group: &'static str, pass: &'static str, changed: bool) {
        if self.telemetry {
            self.report.trace.push(PassRun {
                group,
                pass,
                iteration: self.iteration,
                changed,
            });
        }
    }

    /// Records a piece of discarded work in the current iteration.
    fn rollback(
        &mut self,
        group: &'static str,
        pass: Option<&'static str>,
        reason: RollbackReason,
    ) {
        self.report.rollbacks.push(Rollback {
            group,
            pass,
            iteration: self.iteration,
            reason,
        });
    }
}

/// Runs a [`PipelineSpec`] over one function at a time.
///
/// Holds the snapshot buffer between runs, which is the point: a worker makes
/// one of these and reuses it for every function it processes, and the buffer
/// grows once to the largest it has seen.
#[derive(Debug)]
pub struct FunctionPipeline<T: Target> {
    /// The pipeline to run.
    spec: PipelineSpec<T>,
    /// The reusable snapshot buffer.
    transaction: PassTransaction<T>,
}

impl<T: Target> FunctionPipeline<T> {
    /// Builds a pipeline from a spec.
    ///
    /// # Arguments
    ///
    /// * `spec` - The groups, the cap, and what to verify.
    #[must_use]
    pub fn new(spec: PipelineSpec<T>) -> Self {
        Self {
            spec,
            transaction: PassTransaction::new(),
        }
    }

    /// Returns the spec this pipeline runs.
    #[must_use]
    pub const fn spec(&self) -> &PipelineSpec<T> {
        &self.spec
    }

    /// Runs the pipeline over `ir` until it settles or the host's
    /// [`Budget::PipelineRounds`] are spent.
    ///
    /// # Arguments
    ///
    /// * `ir` - The function to rewrite.
    /// * `env` - Events, pointer width, the method, and the program when there
    ///   is one.
    ///
    /// # Returns
    ///
    /// What the run did, including everything it discarded.
    pub fn run(&mut self, ir: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> PipelineReport {
        // The passes read the function's edges and dominators again and
        // again; they are kept until the run ends ([`Analysis::DURING_RUNS`]).
        //
        // [`Analysis::DURING_RUNS`]: crate::ir::store::Analysis::DURING_RUNS
        let _run = ir.analyses().run();
        let mut progress = Progress {
            report: PipelineReport {
                converged: true,
                ..PipelineReport::default()
            },
            telemetry: self.spec.telemetry,
            iteration: 0,
            passes: self
                .spec
                .groups
                .iter()
                .map(|group| group.passes.len())
                .sum(),
            quiet: 0,
        };
        let rounds = env.context().budget().limit(Budget::PipelineRounds).max(1);
        for iteration in 1..=rounds {
            progress.iteration = iteration;
            progress.report.iterations = iteration;
            let mut changed_this_round = false;
            for group in &self.spec.groups {
                if progress.settled() {
                    break;
                }
                // Asked before every group, and before and after every pass:
                // a large function's run is the longest stretch a host's lift
                // has between its own asks.
                if progress.stopped(env) {
                    return progress.report;
                }
                changed_this_round |= GroupRun {
                    transaction: &mut self.transaction,
                    progress: &mut progress,
                    env,
                    verify: self.spec.verify,
                }
                .run_group(group, ir);
                if progress.stopped(env) {
                    return progress.report;
                }
            }
            progress.report.changed |= changed_this_round;
            if !changed_this_round {
                return progress.report;
            }
            // The last allowed iteration still changed something, so the run
            // was cut short rather than finished.
            if iteration == rounds {
                progress.report.converged = false;
            }
        }
        progress.report
    }
}

/// One group's run: the transaction its rewrites go through, the progress of
/// the whole run it adds to, and the environment the passes run under.
struct GroupRun<'a, 'e, T: Target> {
    /// The snapshot and verification each rewrite is kept or undone by.
    transaction: &'a mut PassTransaction<T>,
    /// What the run has done so far.
    progress: &'a mut Progress,
    /// What the passes run under.
    env: &'a PassEnv<'e, T>,
    /// The level a changed result is verified at ([`PipelineSpec::verify`]).
    verify: Option<VerifyLevel>,
}

impl<T: Target> GroupRun<'_, '_, T> {
    /// Runs one group under its policy, returning whether anything was kept.
    fn run_group(&mut self, group: &PassGroup<T>, ir: &mut SsaFunction<T>) -> bool {
        match group.policy {
            GroupPolicy::Unguarded => {
                let mut changed = false;
                for pass in &group.passes {
                    if self.progress.settled() || self.progress.stopped(self.env) {
                        break;
                    }
                    let outcome = run_pass_with_repair(pass.as_ref(), ir, self.env);
                    if self.progress.stopped(self.env) {
                        break;
                    }
                    // Nothing is discarded here - that is what the policy
                    // means - but a pass that failed is still recorded, because
                    // silence is how a host ends up reading a function no pass
                    // finished rewriting as one no pass needed to.
                    if outcome.is_err() {
                        self.progress.rollback(
                            group.name,
                            Some(pass.name()),
                            RollbackReason::Failed,
                        );
                    }
                    let ran = outcome.unwrap_or(false);
                    changed |= ran;
                    self.progress.note(ran);
                    self.progress.trace(group.name, pass.name(), ran);
                }
                changed
            }
            GroupPolicy::PerPass => self.run_each(group, ir),
            GroupPolicy::Group => {
                let quiet_before = self.progress.quiet;
                // What each pass reported, for the trace: a group kept whole
                // still has passes that rewrote nothing, and naming those as
                // changed would point a host at the wrong pass.
                let mut rewrites = Vec::new();
                let verify = self.verify.map_or(Verify::Never, Verify::Changed);
                let (outcome, failure) =
                    GroupOutcome::of(self.transaction.run_guarded::<(), _>(ir, verify, |ir| {
                        let mut changed = false;
                        for pass in &group.passes {
                            if self.progress.settled() {
                                break;
                            }
                            // A failing pass rolls the group back whatever
                            // the verifier would say of what it left, and
                            // stops the group's run: the passes after it
                            // would only run on that.
                            let rewrote = run_pass_with_repair(pass.as_ref(), ir, self.env)
                                .map_err(|_| ())?;
                            changed |= rewrote;
                            self.progress.note(rewrote);
                            if self.progress.telemetry {
                                rewrites.push(rewrote);
                            }
                        }
                        Ok(changed)
                    }));
                let failed = failure.is_some();
                if self.progress.stopped(self.env) {
                    return false;
                }
                match outcome {
                    GroupOutcome::Applied | GroupOutcome::Unchanged => {
                        for (pass, rewrote) in group.passes.iter().zip(rewrites) {
                            self.progress.trace(group.name, pass.name(), rewrote);
                        }
                        matches!(outcome, GroupOutcome::Applied)
                    }
                    // The group as a whole produced something the verifier
                    // rejected, and the function is back as it was. Re-running
                    // the passes one at a time keeps the ones that are fine and
                    // names the one that is not - which is the whole reason to
                    // pay for isolation, and only here, where something has
                    // already gone wrong.
                    GroupOutcome::RolledBack => {
                        // The passes before the group saw the function it is
                        // back to.
                        self.progress.quiet = quiet_before;
                        let reason = if failed {
                            RollbackReason::Failed
                        } else {
                            RollbackReason::Rejected
                        };

                        let before = self.progress.report.rollbacks.len();
                        let changed = self.run_each(group, ir);
                        // Every pass succeeded alone, so what failed was the
                        // combination. Recorded against the group, with no pass
                        // named, because naming one would be a guess.
                        if self.progress.report.rollbacks.len() == before {
                            self.progress.rollback(group.name, None, reason);
                        }
                        changed
                    }
                }
            }
        }
    }
    /// Runs a group's passes each under its own snapshot, until the function
    /// has settled.
    fn run_each(&mut self, group: &PassGroup<T>, ir: &mut SsaFunction<T>) -> bool {
        let mut changed = false;
        for pass in &group.passes {
            if self.progress.settled() || self.progress.stopped(self.env) {
                break;
            }
            let rewrote = self.run_isolated(group, pass.as_ref(), ir);
            changed |= rewrote;
            self.progress.note(rewrote);
        }
        changed
    }
    /// Runs one pass under its own snapshot.
    fn run_isolated(
        &mut self,
        group: &PassGroup<T>,
        pass: &dyn FunctionPass<T>,
        ir: &mut SsaFunction<T>,
    ) -> bool {
        let verify = self.verify.map_or(Verify::Never, Verify::Changed);
        let (outcome, failure) = GroupOutcome::of(self.transaction.run_guarded(ir, verify, |ir| {
            run_pass_with_repair(pass, ir, self.env).map_err(|_| ())
        }));
        let failed = failure.is_some();
        if self.progress.stopped(self.env) {
            return false;
        }
        let changed = outcome.changed();
        self.progress.trace(group.name, pass.name(), changed);
        if !changed && matches!(outcome, GroupOutcome::RolledBack) {
            self.progress.rollback(
                group.name,
                Some(pass.name()),
                if failed {
                    RollbackReason::Failed
                } else {
                    RollbackReason::Rejected
                },
            );
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::{
        Error, Result,
        analysis::{budget::WorkBudget, context::AnalysisContext, ranges::ValueRanges},
        events::NullListener,
        ir::{instruction::SsaInstruction, ops::SsaOp},
        scheduling::{ModificationScope, PassEnv},
        testing::{MACHINE, MockTarget, TripsAt, const_i32_return},
    };

    /// **Two passes moving in one round are counted per round.** `a` and
    /// `b` both rewrite in rounds 1 and 3, `a` alone in round 2, a pass that
    /// left the function alone counts for nothing, and a pair with an unknown
    /// pass moves together in no round.
    #[test]
    fn rounds_changed_by_both_counts_the_rounds_two_passes_moved_in() {
        let run = |pass, iteration, changed| PassRun {
            group: "group",
            pass,
            iteration,
            changed,
        };
        let report = PipelineReport {
            trace: vec![
                run("a", 1, true),
                run("b", 1, true),
                run("a", 2, true),
                run("b", 2, false),
                run("a", 3, true),
                run("b", 3, true),
                run("b", 3, true),
            ],
            ..PipelineReport::default()
        };
        assert_eq!(report.rounds_changed_by_both("a", "b"), 2);
        assert_eq!(report.rounds_changed_by_both("b", "a"), 2);
        assert_eq!(report.rounds_changed_by_both("a", "c"), 0);
    }

    /// Every answer the readers of one pipeline run were given, in order.
    type Reads = Arc<Mutex<Vec<Arc<ValueRanges>>>>;

    /// Reads the environment's range facts and records the answer, then
    /// panics when asked to - a pass that computed facts mid-group and never
    /// finished.
    struct ReadRanges {
        reads: Reads,
        panics: bool,
    }

    impl FunctionPass<MockTarget> for ReadRanges {
        fn name(&self) -> &'static str {
            "read-ranges"
        }

        fn modification_scope(&self) -> ModificationScope {
            ModificationScope::UsesOnly
        }

        fn run(
            &self,
            ssa: &mut SsaFunction<MockTarget>,
            env: &PassEnv<'_, MockTarget>,
        ) -> Result<bool> {
            let ranges = env.ranges().get(ssa).expect("a constant return converges");
            self.reads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(ranges);
            assert!(!self.panics, "read the ranges, then failed");
            Ok(false)
        }
    }

    /// A reader recording into `reads`.
    fn reader(reads: &Reads, panics: bool) -> Box<dyn FunctionPass<MockTarget>> {
        Box::new(ReadRanges {
            reads: Arc::clone(reads),
            panics,
        })
    }

    /// The answers recorded so far.
    fn recorded(reads: &Reads) -> Vec<Arc<ValueRanges>> {
        reads.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Reports a rewrite for its first `limit` runs and nothing after, so a
    /// pipeline over it settles after a known number of iterations.
    ///
    /// The count lives in the pass rather than in the IR because every repair
    /// the driver runs strips nops: a pass that measured its own progress by
    /// what it left in the function would be undone between iterations and
    /// never settle, which is a property of this fixture and not of the
    /// pipeline.
    struct AddNop {
        limit: usize,
        runs: AtomicUsize,
    }

    impl AddNop {
        fn new(limit: usize) -> Self {
            Self {
                limit,
                runs: AtomicUsize::new(0),
            }
        }
    }

    impl FunctionPass<MockTarget> for AddNop {
        fn name(&self) -> &'static str {
            "add-nop"
        }

        fn modification_scope(&self) -> ModificationScope {
            ModificationScope::InstructionsOnly
        }

        fn run(
            &self,
            ssa: &mut SsaFunction<MockTarget>,
            _env: &PassEnv<'_, MockTarget>,
        ) -> Result<bool> {
            if self.runs.fetch_add(1, Ordering::Relaxed) >= self.limit {
                return Ok(false);
            }
            let Some(block) = ssa.block_mut(0) else {
                return Ok(false);
            };
            block
                .instructions_mut()
                .insert(0, SsaInstruction::synthetic(SsaOp::Nop));
            Ok(true)
        }
    }

    /// Leaves the function naming a variable that does not exist, which the
    /// verifier rejects and the transaction therefore restores.
    struct BreakIt;

    impl FunctionPass<MockTarget> for BreakIt {
        fn name(&self) -> &'static str {
            "break-it"
        }

        fn modification_scope(&self) -> ModificationScope {
            ModificationScope::InstructionsOnly
        }

        fn run(
            &self,
            ssa: &mut SsaFunction<MockTarget>,
            _env: &PassEnv<'_, MockTarget>,
        ) -> Result<bool> {
            let Some(block) = ssa.block_mut(0) else {
                return Ok(false);
            };
            block
                .instructions_mut()
                .insert(0, SsaInstruction::synthetic(SsaOp::Jump { target: 99 }));
            Ok(true)
        }
    }

    /// Never rewrites anything.
    struct Idle;

    impl FunctionPass<MockTarget> for Idle {
        fn name(&self) -> &'static str {
            "idle"
        }

        fn modification_scope(&self) -> ModificationScope {
            ModificationScope::UsesOnly
        }

        fn run(
            &self,
            _ssa: &mut SsaFunction<MockTarget>,
            _env: &PassEnv<'_, MockTarget>,
        ) -> Result<bool> {
            Ok(false)
        }
    }

    /// An environment whose pipelines run at most `value` rounds.
    fn rounds(value: usize) -> PassEnv<'static, MockTarget> {
        PassEnv::<MockTarget>::new(&0u32, &NullListener, AnalysisContext::new(MACHINE))
            .with_budget(WorkBudget::DEFAULT.with_limit(Budget::PipelineRounds, value))
    }

    /// Passes reading the ranges of a function nothing changed between them
    /// read one computation, within an iteration and across iterations; a pass
    /// that changes the function makes the next reader compute again.
    #[test]
    fn readers_share_the_ranges_until_a_pass_changes_the_function() {
        let reads = Reads::default();
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "normalize",
            vec![
                reader(&reads, false),
                Box::new(AddNop::new(1)),
                reader(&reads, false),
            ],
        )]);
        let mut ssa = const_i32_return(1);
        let env = rounds(4);

        let report = FunctionPipeline::new(spec).run(&mut ssa, &env);
        assert_eq!(report.iterations, 2, "{report:?}");
        let reads = recorded(&reads);
        let [before, after, second] = reads.as_slice() else {
            panic!(
                "the second iteration stops once the nop pass has seen the function: {}",
                reads.len()
            );
        };
        assert!(
            !Arc::ptr_eq(before, after),
            "the nop pass changed the function between the two reads"
        );
        assert!(
            Arc::ptr_eq(after, second),
            "nothing changed the function between the iterations"
        );
    }

    /// A group rolled back after a pass computed the ranges of what the group
    /// had left leaves no trace of them: the next reader computes again, over
    /// the function as it was restored.
    #[test]
    fn a_rolled_back_group_leaves_no_ranges_behind() {
        let reads = Reads::default();
        let spec = PipelineSpec::new(vec![
            PassGroup::new(
                "breaks",
                vec![Box::new(AddNop::new(1)), reader(&reads, true)],
            ),
            PassGroup::new("reads", vec![reader(&reads, false)]),
        ]);
        let mut ssa = const_i32_return(1);
        let env = rounds(4);

        let report = FunctionPipeline::new(spec).run(&mut ssa, &env);
        assert!(!report.rollbacks.is_empty(), "{report:?}");
        let reads = recorded(&reads);
        let [mid_group, restored, ..] = reads.as_slice() else {
            panic!("both readers ran: {}", reads.len());
        };
        assert!(
            !Arc::ptr_eq(mid_group, restored),
            "the second group read the ranges of a function the first group's rollback discarded"
        );
    }

    /// **A run reads the ranges of the function as it stands.** Ranges read
    /// before the run describe the function then: changed since, however
    /// the caller changed it, the run computes them again; unchanged, the
    /// run reads the ones the function keeps.
    #[test]
    fn a_run_reads_the_ranges_of_the_function_as_it_stands() {
        let run = |change: bool| {
            let reads = Reads::default();
            let spec =
                PipelineSpec::new(vec![PassGroup::new("reads", vec![reader(&reads, false)])]);
            let mut ssa = const_i32_return(1);
            let env = rounds(1);
            let held = env.ranges().get(&ssa).expect("a constant return converges");
            if change && let Some(block) = ssa.block_mut(0) {
                block
                    .instructions_mut()
                    .insert(0, SsaInstruction::synthetic(SsaOp::Nop));
            }
            let _ = FunctionPipeline::new(spec).run(&mut ssa, &env);
            let reads = recorded(&reads);
            reads.first().is_some_and(|read| Arc::ptr_eq(&held, read))
        };
        assert!(!run(true), "a changed function's ranges are computed again");
        assert!(run(false), "an unchanged function's are the ones it keeps");
    }

    /// **A group's result is verified at the level its spec states.** A pass
    /// that leaves a jump to a block that does not exist is rolled back under
    /// the default level, and kept where the spec verifies nothing.
    #[test]
    fn a_group_is_verified_at_its_specs_level() {
        for verify in [Some(GROUP_VERIFY_LEVEL), None] {
            let spec = PipelineSpec::new(vec![PassGroup::new("break", vec![Box::new(BreakIt)])])
                .verifying(verify);
            let mut ssa = const_i32_return(1);
            let report = FunctionPipeline::new(spec).run(&mut ssa, &rounds(1));
            let kept = ssa
                .block(0)
                .and_then(|block| block.instructions().first())
                .is_some_and(|row| matches!(row.op(), SsaOp::Jump { target: 99 }));
            assert_eq!(report.rollbacks.is_empty(), verify.is_none(), "{verify:?}");
            assert_eq!(kept, verify.is_none(), "{verify:?}");
        }
    }

    #[test]
    fn a_pipeline_iterates_until_nothing_changes() {
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "normalize",
            vec![Box::new(AddNop::new(3))],
        )]);
        let mut pipeline = FunctionPipeline::new(spec);
        let mut ssa = const_i32_return(1);
        let env = rounds(16);

        let report = pipeline.run(&mut ssa, &env);
        assert!(report.changed);
        assert!(report.converged);
        assert!(report.rollbacks.is_empty());
        // Three iterations add a nop, the fourth finds nothing left to do.
        assert_eq!(report.iterations, 4);
    }

    /// **An interrupted run stops at the pass it was asked before, and says
    /// so.** A function that would change for a hundred rounds, under an
    /// interrupt that trips on its `at`th ask: the run asks no more after
    /// that, reports itself interrupted and not settled, and runs fewer
    /// passes the earlier it is stopped. With no interrupt it runs to its
    /// cap.
    #[test]
    fn an_interrupted_run_stops_at_once_and_says_so() {
        let spec = || {
            PipelineSpec::new(vec![PassGroup::new(
                "normalize",
                vec![Box::new(AddNop::new(100))],
            )])
            .with_telemetry()
        };
        let mut passes = Vec::new();
        for at in 1..=12 {
            let probe = TripsAt::new(at);
            let env = rounds(50).with_interrupt(&probe);
            let mut ssa = const_i32_return(1);
            let report = FunctionPipeline::new(spec()).run(&mut ssa, &env);
            assert!(report.interrupted, "tripped on ask {at}");
            assert!(!report.converged, "tripped on ask {at}");
            assert_eq!(
                probe.asks(),
                at,
                "nothing is asked after the ask that tripped"
            );
            passes.push(report.trace.len());
        }
        assert!(
            passes.windows(2).all(|pair| pair[0] <= pair[1]) && passes[0] < passes[11],
            "a later trip lets more passes run: {passes:?}"
        );
        let mut ssa = const_i32_return(1);
        let report = FunctionPipeline::new(spec()).run(&mut ssa, &rounds(50));
        assert!(!report.interrupted, "no interrupt, no stop");
        assert_eq!(report.iterations, 50, "it runs to its cap");
    }

    /// Adds a nop, then asks its environment's interrupt, as a long pass asks
    /// inside its own loops, and gives up with an error once it has tripped.
    struct StopsPartWay;

    impl FunctionPass<MockTarget> for StopsPartWay {
        fn name(&self) -> &'static str {
            "stops-part-way"
        }

        fn modification_scope(&self) -> ModificationScope {
            ModificationScope::InstructionsOnly
        }

        fn run(
            &self,
            ssa: &mut SsaFunction<MockTarget>,
            env: &PassEnv<'_, MockTarget>,
        ) -> Result<bool> {
            if let Some(block) = ssa.block_mut(0) {
                block
                    .instructions_mut()
                    .insert(0, SsaInstruction::synthetic(SsaOp::Nop));
            }
            if env.context().interrupted() {
                return Err(Error::new("stopped part way"));
            }
            Ok(true)
        }
    }

    /// **A pass its interrupt stops part way is no failure.** Under every
    /// group policy, a pass that asks the interrupt itself and gives up once
    /// it has tripped leaves the run reported stopped and not settled, with no
    /// rollback recorded against it: what it left is discarded with the run.
    #[test]
    fn a_pass_its_interrupt_stops_is_no_failure() {
        for policy in [
            GroupPolicy::Unguarded,
            GroupPolicy::PerPass,
            GroupPolicy::Group,
        ] {
            let spec = PipelineSpec::new(vec![
                PassGroup::new("stopping", vec![Box::new(StopsPartWay)]).with_policy(policy),
            ]);
            // The run asks before the group (the first ask) and the pass asks
            // inside it (the second), which trips.
            let probe = TripsAt::new(2);
            let env = rounds(4).with_interrupt(&probe);
            let mut ssa = const_i32_return(1);
            let report = FunctionPipeline::new(spec).run(&mut ssa, &env);
            assert!(
                report.interrupted && !report.converged,
                "{policy:?}: reported stopped"
            );
            assert!(
                report.rollbacks.is_empty(),
                "{policy:?}: no failure recorded, {:?}",
                report.rollbacks
            );
        }
    }

    #[test]
    fn a_run_that_hits_the_cap_says_so() {
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "normalize",
            vec![Box::new(AddNop::new(100))],
        )]);
        let mut pipeline = FunctionPipeline::new(spec);
        let mut ssa = const_i32_return(1);
        let env = rounds(3);

        let report = pipeline.run(&mut ssa, &env);
        assert_eq!(report.iterations, 3);
        assert!(!report.converged, "it was still changing when it stopped");
        assert!(!report.clean());
    }

    /// Returns an error without touching the function.
    struct Fails;

    impl FunctionPass<MockTarget> for Fails {
        fn name(&self) -> &'static str {
            "fails"
        }

        fn modification_scope(&self) -> ModificationScope {
            ModificationScope::UsesOnly
        }

        fn run(
            &self,
            _ssa: &mut SsaFunction<MockTarget>,
            _env: &PassEnv<'_, MockTarget>,
        ) -> Result<bool> {
            Err(Error::new("failed"))
        }
    }

    /// Counts its runs and changes nothing.
    struct Counts(Arc<AtomicUsize>);

    impl FunctionPass<MockTarget> for Counts {
        fn name(&self) -> &'static str {
            "counts"
        }

        fn modification_scope(&self) -> ModificationScope {
            ModificationScope::UsesOnly
        }

        fn run(
            &self,
            _ssa: &mut SsaFunction<MockTarget>,
            _env: &PassEnv<'_, MockTarget>,
        ) -> Result<bool> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(false)
        }
    }

    /// **A failing pass stops its group's run.** `Fails` then `Counts`: the
    /// group's run ends at the failure, since `Counts` would only run on what
    /// `Fails` left, and the re-run a pass at a time runs `Counts` once.
    #[test]
    fn a_failing_pass_stops_its_groups_run() {
        let runs = Arc::new(AtomicUsize::new(0));
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "group",
            vec![Box::new(Fails), Box::new(Counts(Arc::clone(&runs)))],
        )]);
        let report = FunctionPipeline::new(spec).run(&mut const_i32_return(1), &rounds(1));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "{report:?}");
        assert!(
            report
                .rollbacks
                .iter()
                .any(|rollback| rollback.pass == Some("fails")),
            "{report:?}"
        );
    }

    /// **A group's failure costs only the pass that failed.** `AddNop` and
    /// `BreakIt` in one group under the default policy: the group is rolled
    /// back, re-run a pass at a time, and `BreakIt` is named while `AddNop`'s
    /// work is kept; the report is not clean, so a host cannot read the run as
    /// a function with nothing left to do.
    #[test]
    fn a_failing_pass_is_named_and_the_rest_of_its_group_kept() {
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "normalize",
            vec![Box::new(AddNop::new(4)), Box::new(BreakIt)],
        )]);
        let mut pipeline = FunctionPipeline::new(spec);
        let mut ssa = const_i32_return(1);
        let env = rounds(4);

        let report = pipeline.run(&mut ssa, &env);
        assert!(!report.rollbacks.is_empty(), "{report:?}");
        assert!(
            report
                .rollbacks
                .iter()
                .all(|rollback| rollback.group == "normalize" && rollback.pass == Some("break-it")),
            "isolation names the pass that broke it: {report:?}"
        );
        assert!(report.changed, "the good pass's work survived");
        assert!(!report.clean());
        assert!(ssa.validate().is_ok(), "{ssa}");
    }

    #[test]
    fn telemetry_records_one_entry_per_pass_run() {
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "normalize",
            vec![Box::new(AddNop::new(1))],
        )])
        .with_telemetry();
        let mut pipeline = FunctionPipeline::new(spec);
        let mut ssa = const_i32_return(1);
        let env = rounds(8);

        let report = pipeline.run(&mut ssa, &env);
        assert_eq!(report.trace.len(), report.iterations);
        assert!(report.trace.iter().all(|run| run.pass == "add-nop"));
    }

    /// A group kept whole records what each of its passes did: the pass that
    /// rewrote the function, and not the one beside it that did nothing.
    #[test]
    fn telemetry_names_only_the_pass_that_rewrote() {
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "normalize",
            vec![Box::new(Idle), Box::new(AddNop::new(1)), Box::new(Idle)],
        )])
        .with_telemetry();
        let mut pipeline = FunctionPipeline::new(spec);
        let mut ssa = const_i32_return(1);
        let env = rounds(8);

        let report = pipeline.run(&mut ssa, &env);
        let changed: Vec<(&str, usize)> = report
            .trace
            .iter()
            .filter(|run| run.changed)
            .map(|run| (run.pass, run.iteration))
            .collect();
        assert_eq!(changed, [("add-nop", 1)], "{report:?}");
        assert_eq!(report.trace.len(), 5, "{report:?}");
    }

    /// A pass that has seen the function as it stands is not asked again: the
    /// last rewrite came from the first pass, so the second iteration stops
    /// as soon as that pass has seen what it left. Under every policy.
    #[test]
    fn a_run_stops_once_every_pass_has_seen_the_function() {
        for policy in [
            GroupPolicy::Group,
            GroupPolicy::PerPass,
            GroupPolicy::Unguarded,
        ] {
            let spec = PipelineSpec::new(vec![
                PassGroup::new("first", vec![Box::new(AddNop::new(1))]).with_policy(policy),
                PassGroup::new("rest", vec![Box::new(Idle), Box::new(Idle)]).with_policy(policy),
            ])
            .with_telemetry();
            let mut ssa = const_i32_return(1);
            let env = rounds(8);

            let report = FunctionPipeline::new(spec).run(&mut ssa, &env);
            let runs: Vec<(&str, usize)> = report
                .trace
                .iter()
                .map(|run| (run.pass, run.iteration))
                .collect();
            assert_eq!(
                runs,
                [("add-nop", 1), ("idle", 1), ("idle", 1), ("add-nop", 2)],
                "{policy:?}"
            );
            assert!(report.converged && report.changed, "{report:?}");
            assert_eq!(report.iterations, 2, "{report:?}");
        }
    }

    /// The last pass rewriting leaves nothing to skip: every other pass has
    /// to see what it left, and it has to see that nobody changed it.
    #[test]
    fn a_rewrite_by_the_last_pass_is_seen_by_every_pass() {
        let spec = PipelineSpec::new(vec![PassGroup::new(
            "normalize",
            vec![Box::new(Idle), Box::new(AddNop::new(1))],
        )])
        .with_telemetry();
        let mut ssa = const_i32_return(1);
        let env = rounds(8);

        let report = FunctionPipeline::new(spec).run(&mut ssa, &env);
        assert_eq!(report.trace.len(), 4, "{report:?}");
    }

    /// A group the verifier rejects counts as having changed nothing, as the
    /// round it happens in always has: the run ends, rather than repeating a
    /// rejection until the cap.
    #[test]
    fn a_rejected_group_does_not_keep_the_run_going() {
        let spec = PipelineSpec::new(vec![
            PassGroup::new("breaks", vec![Box::new(BreakIt)]),
            PassGroup::new("rest", vec![Box::new(Idle)]),
        ])
        .with_telemetry();
        let mut ssa = const_i32_return(1);
        let env = rounds(8);

        let report = FunctionPipeline::new(spec).run(&mut ssa, &env);
        assert_eq!(report.iterations, 1, "{report:?}");
        assert!(report.converged, "{report:?}");
        assert_eq!(report.rollbacks.len(), 1, "{report:?}");
    }
}

//! Work budgets: how much an analysis may do, and what it reports when that is
//! not enough.
//!
//! A **work budget** bounds how much an analysis may spend on an input that
//! is merely large - the rounds of a fixpoint, the size of a structure it
//! builds, the values one question reads behind the value it asks about -
//! which is a policy a host may want to set, so each lives here, in one
//! [`WorkBudget`]. A walk whose depth the analysed code decides keeps a stack
//! of its own and reads each value once, so how deep it goes is work it does,
//! not a hazard to the thread's stack, and it needs no depth of its own. A
//! threshold that shapes an answer rather than bounding the work - where a
//! fixpoint widens, the cost a structuring weighs a goto at - is a parameter
//! of its algorithm, not a budget.
//!
//! A work budget is also required to be **observable**. An analysis that stops
//! early and returns what it had produced a quiet wrong answer - the failure
//! this crate's alias proofs exist to rule out - unless what it returns is the
//! conservative one *and* it says it stopped. So each budgeted analysis falls
//! back to its least informative answer and records an [`Exhaustion`] a caller
//! can read, and the passes built on them report it through their event sink.

use std::{cell::RefCell, fmt};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::interrupt::{Interrupt, Probe};

/// One budget [`WorkBudget`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Budget {
    /// The `locations x blocks` product plus may-alias instruction definitions
    /// [`MemorySsa`](crate::analysis::memory::MemorySsa) may build. Renaming
    /// records an entry and an exit version per location per block, so the
    /// retained structure is quadratic when the location count scales with the
    /// block count - which it does for data misread as code. Instruction-local
    /// version queries additionally index each location changed by a write.
    MemorySsaCells,
    /// Steps the [points-to solver](crate::analysis::pointsto::solve) may take,
    /// per constraint. Inclusion-based points-to is cubic in the worst case,
    /// and a crafted function with dense aliasing reaches it.
    PointsToStepsPerConstraint,
    /// Bytes of image contents one function's loads may be folded from.
    ImageBytes,
    /// Instructions a [static execution](crate::analysis::execution) may run,
    /// its calls included. A decode loop runs once per byte it decodes, so this
    /// is what bounds how large a buffer is decoded - and a loop the program
    /// never leaves. A block instruction and a library model cost one more step
    /// per byte they span, as the loop they stand for would.
    ExecutionSteps,
    /// How deep a static execution may nest the calls it executes in place,
    /// the root's activation included. A body entered again while it is on the
    /// stack, by itself or through others, runs as an activation of its own,
    /// and recursion the program fixes the depth of still has to stop
    /// somewhere.
    ExecutionDepth,
    /// Paths a static execution may hold at once past branches it cannot
    /// decide: those waiting to run and the one running. Each undecided
    /// branch adds to them until they meet or end; what they run is the step
    /// budget's ([`Self::ExecutionSteps`]).
    ExecutionPaths,
    /// Known prefix bytes retained behind one call argument.
    ExecutionArgumentBytes,
    /// Bytes inspected while a library model searches for a string terminator.
    ExecutionStringBytes,
    /// Bytes interpreted by one native block-memory instruction.
    ExecutionBlockBytes,
    /// Bytes in one typed store, materialized execution value or library-model buffer.
    ExecutionBufferBytes,
    /// Rounds over the function the [range fixpoint](crate::analysis::ranges)
    /// may take: it may process this many times the function's blocks plus
    /// variables, and a small fixed allowance, in edges and value updates.
    /// Widening is what terminates the
    /// fixpoint, so this is the backstop for a constraint count that grows
    /// without the widening catching it, and an unconverged run proves
    /// nothing.
    RangeRounds,
    /// Rounds of [dead-code elimination](crate::passes::deadcode) over a
    /// function, each removing what the round before left unread.
    DeadCodeRounds,
    /// Rounds of [copy propagation](crate::passes::copying), each replacing
    /// the copies the round before exposed.
    CopyRounds,
    /// Rounds of [block merging](crate::passes::blockmerge), each merging the
    /// blocks the round before left in line.
    BlockMergeRounds,
    /// Rounds of [control-flow simplification](crate::passes::controlflow),
    /// each folding the branches the round before decided.
    ControlFlowRounds,
    /// Rounds a host's constant folding may take over a function on top of
    /// [constant propagation](crate::analysis::dataflow::sccp), each folding
    /// what the round before exposed.
    FoldRounds,
    /// Rounds of [loop canonicalization](crate::passes::loopcanon): no measure
    /// provably falls with each round, so this is what ends it.
    CanonicalizationRounds,
    /// Events a [moot test](crate::passes::moot) search may run the arms of
    /// one function's tests through, side by side: a pair of loops is gone
    /// round until it repeats, and a function whose tests all lead into
    /// alike code could be followed far.
    MootSteps,
    /// Addresses a host's relation of where a whole sample's values may point
    /// may record over every value: an address handed to a routine reaches
    /// each value downstream of the routine's parameter, so a routine a
    /// thousand tables are handed to holds each of them at every value it
    /// passes them on to.
    HeldAddresses,
    /// Whole recoveries one [structuring](mod@crate::analysis::structure) of a
    /// function may make: each orientation and setting it tries, each route,
    /// join and split it tries on the way, a recovery of the whole graph.
    /// The search keeps the best recovery made once these run out, which is
    /// as total as any, only further from the best the search would find.
    StructureRecoveries,
    /// Loop convergences one [structuring](mod@crate::analysis::structure)
    /// keeps for its later recoveries: each the post-dominance of one loop's
    /// paths that come round again, which a recovery of another graph reads
    /// as it is wherever the loop and the edges of its blocks are unchanged.
    /// Past these, the one asked for least recently is built again when it
    /// is next asked for.
    StructureContinuations,
    /// Blocks of the graphs whose dominance, post-dominance and loops one
    /// [structuring](mod@crate::analysis::structure) keeps for its later
    /// recoveries: the variants it tries split the same joins of the same
    /// graphs, and a graph's facts read nothing but its edges. Past these,
    /// the graphs asked for least recently have their facts built again when
    /// next asked for.
    StructureFactBlocks,
    /// Links of one [jump-threading](crate::passes::threading) path: the
    /// transfers a predecessor's constants decide, one comparison of a
    /// lowered dispatcher each, followed before the walk stops. A path cut
    /// short reroutes the prefix it proved, and the next round goes on from
    /// there.
    ThreadPathLinks,
    /// Visits a [sparse/dense fixpoint](crate::analysis::dataflow::solve_sparse_dense)
    /// may make per block of its function, and one block's worth more: a
    /// dense lane that is gen/kill rather than monotone need not settle, and
    /// a run that does not settle within these has no answer.
    SparseDenseVisits,
    /// Visits a [dense dataflow fixpoint](crate::analysis::dataflow::DataFlowSolver)
    /// may make per block of its function, and one block's worth more: a
    /// lattice of finite height settles well within them, and one of
    /// unbounded height that does not widen has no answer past them.
    DataflowVisits,
    /// Discovery rounds over one image: each runs every discovery pass (the
    /// data scan, the sweeps, the deferred jumps, the dispatch tables) over
    /// what is decoded and offers the callees and handlers it names. An image
    /// whose code keeps naming fresh callees past them leaves the last ones
    /// undiscovered.
    DiscoveryRounds,
    /// Rounds of settling one image's discovered functions: each runs every
    /// boundary-editing pass (the splits, the retractions, the dispatch
    /// retries) over the functions as the last round left them. An image
    /// still changing past them keeps a less settled listing.
    SettleRounds,
    /// Iterations of resolving one discovery step's deferred jumps: each
    /// decides the jumps waiting and decodes the code the absorbed ones
    /// reach, whose own jumps wait for the next. Past them every jump is
    /// decided as it is decoded.
    DeferredJumpRounds,
    /// Rounds of one settling's dispatch retries: each resolves the deferred
    /// jumps, retries the dispatch tables still open and cuts the tables read
    /// past their end. Past them the tables keep what the last round read.
    DispatchRounds,
    /// Rounds of recovering one image's register flow: each solves every
    /// component again over what the last round learned of the functions that
    /// return nothing. Past them the flow keeps what the last round solved.
    RegisterFlowRounds,
    /// Slots one jump-table read examines, the slots before its first case
    /// included: a table whose index is biased into its base starts that many
    /// slots in. Past them the read stops, and keeps the cases it has.
    TableSlots,
    /// Functions one discovery decodes. Past them the entries still queued
    /// are left undecoded.
    DiscoveredFunctions,
    /// Functions one discovery's prologue sweep admits. Past them the sweep
    /// admits no more starts.
    SweptFunctions,
    /// Stack words one function's parameters hold below the highest it
    /// reads and does not read itself: a parameter each, which a caller's
    /// argument there types. A read far above the others (a hostile offset)
    /// would make every word below it one. Past them the function declares
    /// no more unread words, and keeps those it reads.
    StackArgumentWords,
    /// Candidates one member-path search through a record's nested layouts
    /// examines: the members, elements and arms an access may land in. Past
    /// them the search names no path, and the access keeps its address.
    MemberPathVisits,
    /// Layouts one member-path search descends through, a record embedded in
    /// a record: past them it names no path, as a recursive layout would
    /// lead it on without end.
    MemberPathDepth,
    /// Rounds of an interprocedural proof over one sample's call graph (the
    /// ranges calls return, the address origins parameters are handed): each
    /// carries what it proved one call further. A chain longer than these
    /// leaves its deepest calls unproved.
    BindingRounds,
    /// Rounds of a fixpoint settling the interfaces of one sample's calls
    /// (the parts of a register an argument or a result is, the variadic
    /// lists passed and confined, the results returned whole or joined): each
    /// carries what it settled one call further. Past them, what the rounds
    /// have not reached keeps the interface it has.
    InterfaceRounds,
    /// Rounds of a [scheduler](crate::scheduling::PassScheduler) pipeline over
    /// every method, each running every layer once.
    PipelineRounds,
    /// Pipeline rounds that change nothing a [scheduler](crate::scheduling::PassScheduler)
    /// waits for before it stops: a round that changes nothing is the
    /// fixpoint, and more of them only confirm it.
    StableRounds,
    /// Rounds of one layer of a [scheduler](crate::scheduling::PassScheduler)
    /// pipeline, its passes run until none changes a method.
    PhaseRounds,
    /// Visits of each method of a recursive group the
    /// [interprocedural solve](crate::interproc::solve) may make
    /// before the group's summaries are taken as they stand.
    SummaryRounds,
    /// Rounds of [taint propagation](crate::analysis::taint) over a function,
    /// each carrying taint one step further.
    TaintRounds,
    /// Root trials and selected call contexts one image's [static execution](crate::analysis::execution)
    /// admits.
    StaticContexts,
    /// Execution steps charged across every root context of one image, beside
    /// each context's own [`Self::ExecutionSteps`].
    StaticSteps,
    /// Decoded payload bytes retained across one image's contexts: call and exit
    /// byte ranges and inline string, array and vector scalars, each repeated
    /// observation at its retained size.
    StaticOutputBytes,
    /// Rounds of one image's static execution: a round executes every
    /// selected root, and the next runs again over the code versions the
    /// previous one recovered, until a round recovers no new version. The
    /// first round always runs.
    StaticRounds,
    /// Distinct producer and edge sites a host submits for edge observations; none
    /// by default.
    StaticEdgeSites,
    /// Byte and scalar operands a host submits for edge observations, duplicates
    /// counted before merging; none by default.
    StaticEdgeRequests,
    /// Instructions plus phi nodes the complete body holds while a
    /// [residual](crate::passes::residual) request applies, the original body
    /// included until repair removes it.
    ResidualOperations,
    /// Variable slots the complete body holds while a
    /// [residual](crate::passes::residual) request applies.
    ResidualVariables,
    /// Block slots, unreachable ones awaiting repair included, the complete body
    /// holds while a [residual](crate::passes::residual) request applies.
    ResidualBlocks,
    /// Incoming phi operands across the complete body while a
    /// [residual](crate::passes::residual) request applies.
    ResidualPhiOperands,
    /// Known instruction-source prefix bytes inspected for one recovered code version.
    CodeVersionBytes,
    /// Source bytes retained by recovered code versions and attempted source keys
    /// across one invocation.
    CodeTotalBytes,
    /// Distinct recovered code versions retained across one invocation.
    CodeVersions,
    /// Code resolution requests that capture code, refused and cached ones
    /// included; a repeat the host answers with a version it recovered,
    /// whose every instruction memory still holds, captures nothing and is
    /// none.
    CodeRequests,
    /// Native instructions decoded in one block, an image's or a recovered
    /// version's: a longer block splits and decodes on, and zero establishes
    /// no entry.
    CodeBlockInstructions,
    /// Constants an index may be for the addresses it moves an
    /// [access's reach](crate::analysis::reach) to to be told apart, each one
    /// a displacement of its own: past them the index moves the address
    /// anywhere.
    ReachChoices,
    /// Read-only cells a load's address may be at for the addresses they
    /// hold to be read one by one ([`reach`](crate::analysis::reach)): past
    /// them what the load reads is not followed.
    ReachSealedCells,
    /// Places - a constant address and the displacements from it - one
    /// value's [reach](crate::analysis::reach) may resolve to: each index of
    /// a few constants and each table of addresses multiplies them, and a
    /// value past them may point anywhere.
    ReachOrigins,
    /// Resolutions one question of where an address may point
    /// ([`reach`](crate::analysis::reach)) may make, per value of its
    /// function and one value's worth more: each value is resolved once
    /// where nothing it reads loops back to it, and again for each way into
    /// a loop of values that is no walk, which these end.
    ReachSteps,
    /// Negations, nested selects and levels of operands one
    /// [select's fold](crate::analysis::select::fold) looks through: a lift
    /// writes one negation per complemented guard and one select per guarded
    /// write, a handful to one register in a block of guarded writes.
    SelectDepth,
    /// Questions - the bits of a value, from a first bit, so many wide - one
    /// [fold of partly known bits](crate::analysis::consts::Machine::fold_known_bits)
    /// may answer of the definitions behind the operation it folds: each is
    /// answered once, and past these the rest are unknown.
    KnownBitsQuestions,
    /// Values one [read of known bits or of bit origins](crate::analysis::bits::Reader)
    /// may read through the definitions behind the value it asks about: each
    /// is read once, and past these the rest are unknown.
    BitReads,
    /// Compositions one [read of flags](crate::analysis::flags::route) is
    /// followed through to the flags that set its bits: each leaves one
    /// definition behind, and past these the read is of the flags reached,
    /// the same bits, less far resolved.
    FlagCompositions,
    /// Rounds of the [rewrite of flag reads](crate::passes::flags::fold_result_flag_reads)
    /// to the expressions that state them, each folding the reads the round
    /// before left as selects of reads.
    ResultFlagRounds,
    /// Terms one sum computed in halves is read as, and sums one tree of them
    /// is read through ([`Doubleword`](crate::analysis::doubleword::Doubleword)):
    /// a tree sharing its subterms would otherwise be read as the
    /// exponentially many terms it sums.
    DoublewordTerms,
    /// Sums in halves one [fold of double-width arithmetic](crate::analysis::doubleword::Doubleword)
    /// reads nested in its operands, each once: past them, an operand no sum
    /// read yet makes whole stays two halves.
    DoublewordSums,
    /// Values one [trace of reshapes](crate::analysis::reshape) follows back
    /// to where their bits originate, each once: a shuffle has two inputs, so
    /// a trace fans out, and past these a value is its own bits' origin.
    ReshapeTraces,
    /// Nodes one [symbolic expression](crate::analysis::symbolic::SymbolicExpr)
    /// an evaluator builds may hold: `v = x op x` holds its operand twice, so
    /// a straight run of such instructions doubles the nodes every walk
    /// visits, and past these a value is an opaque variable of its own.
    SymbolicNodes,
    /// Bytes of one object the [points-to](crate::analysis::pointsto) cells
    /// name apart: past these, the object is one cell, every byte of it
    /// holding what the others do, which is sound and coarser.
    ObjectCells,
    /// Ways [unthreading](crate::passes::unthread) tries of binding the
    /// phis of an original only the tests a copy jumped past read: their
    /// product grows with each phi, and past these the phis stay unbound.
    UnthreadChoices,
    /// Blocks the way from an onward test to where a copy's other answer
    /// went may run through, for [unthreading](crate::passes::unthread) to
    /// read it: past these, the copy is left as it is.
    UnthreadWayBlocks,
    /// Values one question of [unthreading](crate::passes::unthread) reads
    /// to tell whether what a way carries is what the test carried, each
    /// operation over operands read in turn and, where they commute, in
    /// either order: past these, the way is taken to carry something else.
    UnthreadCarriedSteps,
    /// Events an [`EventLog`](crate::events::EventLog) keeps: past these it
    /// still counts every event by kind, and the methods they name, but
    /// keeps no more of them.
    RetainedEvents,
    /// Register states a bytecode frontend keeps while it checks that every
    /// read of a register sees a write of its own width, as a verifier does:
    /// a state per register written before each block entry, so the blocks
    /// times the registers. Past these, the method is refused rather than
    /// lowered unchecked.
    RegisterStates,
    /// Distinct `(block, static_state)` residual contexts a
    /// [specializer](crate::analysis::execution::Specializer) may create for
    /// one specialization. Past these, the specialization plan is discarded
    /// rather than emitting an unbounded CFG.
    SpecContexts,
    /// Distinct static states one source block may split into before
    /// [specialization](crate::analysis::execution::Specializer) demotes the
    /// diverging static variable or memory cell to a dynamic phi.
    SpecContextsPerBlock,
    /// Abstract transfer steps one
    /// [specialization](crate::analysis::execution::Specializer) may run
    /// across its worklist and generalization rounds.
    SpecSteps,
    /// Interprocedural callee nesting depth a
    /// [specializer](crate::analysis::execution::Specializer) may inline into
    /// a residual body before emitting a residual call instead.
    SpecCallDepth,
}

impl Budget {
    /// Whether the budget bounds how often passes and pipelines run, which
    /// no analysis's answer reads: the rounds of the fixpoints passes are
    /// scheduled in, and the steps a pass takes rewriting. An analysis kept
    /// for the function answers alike under any of them
    /// ([`WorkBudget::read_by_analyses`]).
    #[must_use]
    pub const fn schedules_passes(self) -> bool {
        matches!(
            self,
            Self::DeadCodeRounds
                | Self::CopyRounds
                | Self::BlockMergeRounds
                | Self::ControlFlowRounds
                | Self::FoldRounds
                | Self::CanonicalizationRounds
                | Self::MootSteps
                | Self::ThreadPathLinks
                | Self::PipelineRounds
                | Self::StableRounds
                | Self::PhaseRounds
                | Self::InterfaceRounds
                | Self::UnthreadChoices
                | Self::UnthreadWayBlocks
                | Self::UnthreadCarriedSteps
                | Self::ResidualOperations
                | Self::ResidualVariables
                | Self::ResidualBlocks
                | Self::ResidualPhiOperands
        )
    }
}

impl fmt::Display for Budget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MemorySsaCells => "memory SSA cells",
            Self::PointsToStepsPerConstraint => "points-to steps per constraint",
            Self::ImageBytes => "image bytes folded",
            Self::ExecutionSteps => "static execution steps",
            Self::ExecutionDepth => "static execution call depth",
            Self::ExecutionPaths => "static execution paths",
            Self::ExecutionArgumentBytes => "known prefix bytes retained behind one call argument",
            Self::ExecutionStringBytes => {
                "bytes inspected while a library model searches for a string terminator"
            }
            Self::ExecutionBlockBytes => "bytes interpreted by one native block-memory instruction",
            Self::ExecutionBufferBytes => {
                "bytes in one typed store, materialized execution value or library-model buffer"
            }
            Self::RangeRounds => "range fixpoint rounds",
            Self::DeadCodeRounds => "dead-code elimination rounds",
            Self::CopyRounds => "copy propagation rounds",
            Self::BlockMergeRounds => "block merging rounds",
            Self::ControlFlowRounds => "control-flow simplification rounds",
            Self::CanonicalizationRounds => "loop canonicalization rounds",
            Self::MootSteps => "moot test search events",
            Self::HeldAddresses => "addresses held across one sample's values",
            Self::StructureRecoveries => "whole recoveries one structuring makes",
            Self::StructureContinuations => "loop convergences one structuring keeps",
            Self::StructureFactBlocks => "blocks of graph facts one structuring keeps",
            Self::ThreadPathLinks => "links of one jump-threading path",
            Self::SparseDenseVisits => "sparse/dense fixpoint visits per block",
            Self::DataflowVisits => "dataflow fixpoint visits per block",
            Self::DiscoveryRounds => "discovery rounds over one image",
            Self::SettleRounds => "settling rounds over one image's functions",
            Self::DeferredJumpRounds => "deferred-jump resolutions in one discovery step",
            Self::DispatchRounds => "dispatch retries in one settling",
            Self::RegisterFlowRounds => "register-flow recovery rounds over one image",
            Self::TableSlots => "slots one jump-table read examines",
            Self::DiscoveredFunctions => "functions one discovery decodes",
            Self::SweptFunctions => "functions one discovery's prologue sweep admits",
            Self::StackArgumentWords => "unread stack words one function's parameters hold",
            Self::MemberPathVisits => "candidates one member-path search examines",
            Self::MemberPathDepth => "layouts one member-path search descends through",
            Self::BindingRounds => "interprocedural proof rounds over one sample",
            Self::InterfaceRounds => "call interface rounds over one sample",
            Self::PipelineRounds => "pipeline rounds",
            Self::StableRounds => "stable pipeline rounds",
            Self::PhaseRounds => "phase rounds",
            Self::SummaryRounds => "interprocedural summary rounds",
            Self::FoldRounds => "constant folding rounds",
            Self::TaintRounds => "taint propagation rounds",
            Self::StaticContexts => "static execution contexts in one image",
            Self::StaticSteps => "static execution steps across one image",
            Self::StaticOutputBytes => "decoded bytes retained across one image",
            Self::StaticRounds => "static execution rounds over one image",
            Self::StaticEdgeSites => "submitted static edge sites",
            Self::StaticEdgeRequests => "submitted static edge requests",
            Self::ResidualOperations => "residual instructions and phi nodes",
            Self::ResidualVariables => "residual variable slots",
            Self::ResidualBlocks => "residual block slots",
            Self::ResidualPhiOperands => "residual phi operands",
            Self::CodeVersionBytes => "recovered source bytes per version",
            Self::CodeTotalBytes => "total recovered source bytes",
            Self::CodeVersions => "recovered code versions",
            Self::CodeRequests => "code resolution requests",
            Self::CodeBlockInstructions => "decoded instructions per recovered block",
            Self::ReachChoices => "constants an index may be for its addresses to be told apart",
            Self::ReachSealedCells => "read-only cells one load's addresses are read from",
            Self::ReachOrigins => "places one address may resolve to",
            Self::ReachSteps => "resolutions per value of one address question",
            Self::SelectDepth => {
                "negations, selects and operand levels one select's fold looks through"
            }
            Self::KnownBitsQuestions => {
                "questions one known-bits fold answers of the definitions behind it"
            }
            Self::BitReads => "values one read of known bits or bit origins reads",
            Self::FlagCompositions => "compositions one flag read is followed through",
            Self::ResultFlagRounds => "rounds of the result-flag read rewrite",
            Self::DoublewordTerms => "terms one sum in halves is read as",
            Self::DoublewordSums => "sums in halves one fold reads nested in its operands",
            Self::ReshapeTraces => "values one trace of reshapes follows",
            Self::SymbolicNodes => "nodes one symbolic expression holds",
            Self::ObjectCells => "bytes of one object the points-to cells name",
            Self::UnthreadChoices => "ways one unthreading match binds the phis no test reads",
            Self::UnthreadWayBlocks => "blocks one unthreading way runs through",
            Self::UnthreadCarriedSteps => "values one unthreading question reads along its way",
            Self::RetainedEvents => "events an event log keeps",
            Self::RegisterStates => "register states a bytecode frontend's width check keeps",
            Self::SpecContexts => "distinct residual contexts one specialization creates",
            Self::SpecContextsPerBlock => "distinct static states per block before generalization",
            Self::SpecSteps => "abstract transfer steps one specialization runs",
            Self::SpecCallDepth => "interprocedural callee specialization depth",
        })
    }
}

/// The work budgets every analysis in this crate, and every pass a host builds
/// on them, is bounded by.
///
/// The defaults are far above any real function and exist to bound
/// pathological input, not to trade precision for speed on ordinary code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct WorkBudget {
    /// See [`Budget::MemorySsaCells`].
    memory_ssa_cells: usize,
    /// See [`Budget::PointsToStepsPerConstraint`].
    points_to_steps_per_constraint: usize,
    /// See [`Budget::ImageBytes`].
    image_bytes: usize,
    /// See [`Budget::ExecutionSteps`].
    execution_steps: usize,
    /// See [`Budget::ExecutionDepth`].
    execution_depth: usize,
    /// See [`Budget::ExecutionPaths`].
    execution_paths: usize,
    /// See [`Budget::ExecutionArgumentBytes`].
    execution_argument_bytes: usize,
    /// See [`Budget::ExecutionStringBytes`].
    execution_string_bytes: usize,
    /// See [`Budget::ExecutionBlockBytes`].
    execution_block_bytes: usize,
    /// See [`Budget::ExecutionBufferBytes`].
    execution_buffer_bytes: usize,
    /// See [`Budget::RangeRounds`].
    range_rounds: usize,
    /// See [`Budget::DeadCodeRounds`].
    dead_code_rounds: usize,
    /// See [`Budget::CopyRounds`].
    copy_rounds: usize,
    /// See [`Budget::BlockMergeRounds`].
    block_merge_rounds: usize,
    /// See [`Budget::ControlFlowRounds`].
    control_flow_rounds: usize,
    /// See [`Budget::CanonicalizationRounds`].
    canonicalization_rounds: usize,
    /// See [`Budget::MootSteps`].
    moot_steps: usize,
    /// See [`Budget::HeldAddresses`].
    held_addresses: usize,
    /// See [`Budget::StructureRecoveries`].
    structure_recoveries: usize,
    /// See [`Budget::StructureContinuations`].
    structure_continuations: usize,
    /// See [`Budget::StructureFactBlocks`].
    structure_fact_blocks: usize,
    /// See [`Budget::ThreadPathLinks`].
    thread_path_links: usize,
    /// See [`Budget::SparseDenseVisits`].
    sparse_dense_visits: usize,
    /// See [`Budget::DataflowVisits`].
    dataflow_visits: usize,
    /// See [`Budget::DiscoveryRounds`].
    discovery_rounds: usize,
    /// See [`Budget::SettleRounds`].
    settle_rounds: usize,
    /// See [`Budget::DeferredJumpRounds`].
    deferred_jump_rounds: usize,
    /// See [`Budget::DispatchRounds`].
    dispatch_rounds: usize,
    /// See [`Budget::RegisterFlowRounds`].
    register_flow_rounds: usize,
    /// See [`Budget::TableSlots`].
    table_slots: usize,
    /// See [`Budget::DiscoveredFunctions`].
    discovered_functions: usize,
    /// See [`Budget::SweptFunctions`].
    swept_functions: usize,
    /// See [`Budget::StackArgumentWords`].
    stack_argument_words: usize,
    /// See [`Budget::MemberPathVisits`].
    member_path_visits: usize,
    /// See [`Budget::MemberPathDepth`].
    member_path_depth: usize,
    /// See [`Budget::BindingRounds`].
    binding_rounds: usize,
    /// See [`Budget::InterfaceRounds`].
    interface_rounds: usize,
    /// See [`Budget::PipelineRounds`].
    pipeline_rounds: usize,
    /// See [`Budget::StableRounds`].
    stable_rounds: usize,
    /// See [`Budget::PhaseRounds`].
    phase_rounds: usize,
    /// See [`Budget::SummaryRounds`].
    summary_rounds: usize,
    /// See [`Budget::TaintRounds`].
    taint_rounds: usize,
    /// See [`Budget::FoldRounds`].
    fold_rounds: usize,
    /// See [`Budget::StaticContexts`].
    static_contexts: usize,
    /// See [`Budget::StaticSteps`].
    static_steps: usize,
    /// See [`Budget::StaticOutputBytes`].
    static_output_bytes: usize,
    /// See [`Budget::StaticRounds`].
    static_rounds: usize,
    /// See [`Budget::StaticEdgeSites`].
    static_edge_sites: usize,
    /// See [`Budget::StaticEdgeRequests`].
    static_edge_requests: usize,
    /// See [`Budget::ResidualOperations`].
    residual_operations: usize,
    /// See [`Budget::ResidualVariables`].
    residual_variables: usize,
    /// See [`Budget::ResidualBlocks`].
    residual_blocks: usize,
    /// See [`Budget::ResidualPhiOperands`].
    residual_phi_operands: usize,
    /// See [`Budget::CodeVersionBytes`].
    code_version_bytes: usize,
    /// See [`Budget::CodeTotalBytes`].
    code_total_bytes: usize,
    /// See [`Budget::CodeVersions`].
    code_versions: usize,
    /// See [`Budget::CodeRequests`].
    code_requests: usize,
    /// See [`Budget::CodeBlockInstructions`].
    code_block_instructions: usize,
    /// See [`Budget::ReachChoices`].
    reach_choices: usize,
    /// See [`Budget::ReachSealedCells`].
    reach_sealed_cells: usize,
    /// See [`Budget::ReachOrigins`].
    reach_origins: usize,
    /// See [`Budget::ReachSteps`].
    reach_steps: usize,
    /// See [`Budget::SelectDepth`].
    select_depth: usize,
    /// See [`Budget::KnownBitsQuestions`].
    known_bits_questions: usize,
    /// See [`Budget::BitReads`].
    bit_reads: usize,
    /// See [`Budget::FlagCompositions`].
    flag_compositions: usize,
    /// See [`Budget::ResultFlagRounds`].
    result_flag_rounds: usize,
    /// See [`Budget::DoublewordTerms`].
    doubleword_terms: usize,
    /// See [`Budget::DoublewordSums`].
    doubleword_sums: usize,
    /// See [`Budget::ReshapeTraces`].
    reshape_traces: usize,
    /// See [`Budget::SymbolicNodes`].
    symbolic_nodes: usize,
    /// See [`Budget::ObjectCells`].
    object_cells: usize,
    /// See [`Budget::UnthreadChoices`].
    unthread_choices: usize,
    /// See [`Budget::UnthreadWayBlocks`].
    unthread_way_blocks: usize,
    /// See [`Budget::UnthreadCarriedSteps`].
    unthread_carried_steps: usize,
    /// See [`Budget::RetainedEvents`].
    retained_events: usize,
    /// See [`Budget::RegisterStates`].
    register_states: usize,
    /// See [`Budget::SpecContexts`].
    spec_contexts: usize,
    /// See [`Budget::SpecContextsPerBlock`].
    spec_contexts_per_block: usize,
    /// See [`Budget::SpecSteps`].
    spec_steps: usize,
    /// See [`Budget::SpecCallDepth`].
    spec_call_depth: usize,
}

impl WorkBudget {
    /// The default budgets.
    ///
    /// Memory SSA: 4M cells, where a 2000-block function touching 200 distinct
    /// cells is 400k, bounding the structure at tens of MB. Points-to: 64 steps
    /// per constraint, which every ordinary function converges well inside.
    /// Image bytes: 64 KiB per function, more than any real function reads out
    /// of its constant data. Static execution: 64M instruction, control and
    /// phi steps, 64 nested
    /// calls and 4096 explored paths per execution - set high, to be measured
    /// down, so that what decides whether a buffer decodes is the analysis and
    /// not the budget. Data limits bound each materialized buffer, block transfer,
    /// string scan and retained argument prefix at the operation that owns it.
    /// Range fixpoint: 32 rounds, which every ordinary
    /// function converges well inside. The rewriting passes' rounds - dead
    /// code 50, copies, block merging and control flow 10 each, loop
    /// canonicalization 16, 16K moot test search events - and the scheduler's - 10 pipeline rounds, one
    /// stable round to stop, 10 rounds a layer - are the ones its presets ran
    /// with; 8 visits a method of a recursive group, 100 taint rounds and 10
    /// constant folding rounds; 4M addresses held across one sample's values.
    /// One image's static execution: 128 contexts,
    /// 16M steps and 1 MiB of retained decoded bytes, and no submitted edge
    /// requests. A residual body: 64K operations and variables, 16K blocks and
    /// 256K phi operands. Recovered code: 64 KiB per version, 1 MiB in all,
    /// 128 versions, 512 requests and 10,000 instructions a block. An
    /// address's reach: 16 constants an index may be, 256 sealed cells, 4096
    /// places, 8 resolutions per value. A select's fold: 8 links. A fold of
    /// partly known bits: 1024 questions; a read of known bits: 1024 values.
    /// A flag read: 64 compositions; the rewrite of flag reads: 64 rounds.
    /// Double-width arithmetic: 256 terms a sum, 64 nested sums a fold. A
    /// trace of reshapes: 48 values. A symbolic expression: 4096 nodes. The bytes of one object the points-to cells name: 4096. Unthreading: 16 ways of binding unread phis, 8 blocks of a way, 64 values one question reads.
    pub const DEFAULT: Self = Self {
        memory_ssa_cells: 4_000_000,
        points_to_steps_per_constraint: 64,
        image_bytes: 64 * 1024,
        execution_steps: 64_000_000,
        execution_depth: 64,
        execution_paths: 4096,
        execution_argument_bytes: 4096,
        execution_string_bytes: 1048576,
        execution_block_bytes: 1048576,
        execution_buffer_bytes: 16777216,
        range_rounds: 32,
        dead_code_rounds: 50,
        copy_rounds: 10,
        block_merge_rounds: 10,
        control_flow_rounds: 10,
        canonicalization_rounds: 16,
        moot_steps: 1 << 14,
        held_addresses: 1 << 22,
        structure_recoveries: 1 << 12,
        structure_continuations: 1 << 8,
        structure_fact_blocks: 1 << 17,
        thread_path_links: 32,
        sparse_dense_visits: 64,
        dataflow_visits: 1 << 12,
        discovery_rounds: 8,
        settle_rounds: 8,
        deferred_jump_rounds: 4096,
        dispatch_rounds: 64,
        register_flow_rounds: 256,
        table_slots: 1 << 16,
        discovered_functions: 100_000,
        swept_functions: 50_000,
        stack_argument_words: 256,
        member_path_visits: 4096,
        member_path_depth: 24,
        binding_rounds: 8,
        interface_rounds: 1 << 8,
        pipeline_rounds: 10,
        stable_rounds: 1,
        phase_rounds: 10,
        summary_rounds: 8,
        taint_rounds: 100,
        fold_rounds: 10,
        static_contexts: 128,
        static_steps: 1 << 24,
        static_output_bytes: 1 << 20,
        static_rounds: 4,
        static_edge_sites: 0,
        static_edge_requests: 0,
        residual_operations: 1 << 16,
        residual_variables: 1 << 16,
        residual_blocks: 1 << 14,
        residual_phi_operands: 1 << 18,
        code_version_bytes: 1 << 16,
        code_total_bytes: 1 << 20,
        code_versions: 128,
        code_requests: 512,
        code_block_instructions: 10_000,
        reach_choices: 16,
        reach_sealed_cells: 256,
        reach_origins: 1 << 12,
        reach_steps: 8,
        select_depth: 8,
        known_bits_questions: 1 << 10,
        bit_reads: 1 << 10,
        flag_compositions: 64,
        result_flag_rounds: 64,
        doubleword_terms: 256,
        doubleword_sums: 64,
        reshape_traces: 48,
        symbolic_nodes: 4096,
        object_cells: 4096,
        unthread_choices: 16,
        unthread_way_blocks: 8,
        unthread_carried_steps: 64,
        retained_events: 1 << 18,
        register_states: 1 << 22,
        spec_contexts: 1024,
        spec_contexts_per_block: 64,
        spec_steps: 65_536,
        spec_call_depth: 8,
    };

    /// The limits an analysis's answer can read: this budget, with every
    /// limit that only schedules passes ([`Budget::schedules_passes`]) at its
    /// default, so two budgets that differ only in how often passes run read
    /// alike.
    #[must_use]
    pub fn read_by_analyses(self) -> Self {
        let mut read = self;
        for (budget, _) in self.limits() {
            if budget.schedules_passes() {
                *read.limit_mut(budget) = Self::DEFAULT.limit(budget);
            }
        }
        read
    }

    /// Iterates every configured limit without serialization or allocation.
    ///
    /// The order follows the budget vocabulary. Exhaustive field projection keeps
    /// canonical execution-policy consumers aware of future budget additions.
    pub fn limits(&self) -> impl ExactSizeIterator<Item = (Budget, usize)> {
        let Self {
            memory_ssa_cells,
            points_to_steps_per_constraint,
            image_bytes,
            execution_steps,
            execution_depth,
            execution_paths,
            execution_argument_bytes,
            execution_string_bytes,
            execution_block_bytes,
            execution_buffer_bytes,
            range_rounds,
            dead_code_rounds,
            copy_rounds,
            block_merge_rounds,
            control_flow_rounds,
            canonicalization_rounds,
            moot_steps,
            held_addresses,
            structure_recoveries,
            structure_continuations,
            structure_fact_blocks,
            thread_path_links,
            sparse_dense_visits,
            dataflow_visits,
            discovery_rounds,
            settle_rounds,
            deferred_jump_rounds,
            dispatch_rounds,
            register_flow_rounds,
            table_slots,
            discovered_functions,
            swept_functions,
            stack_argument_words,
            member_path_visits,
            member_path_depth,
            binding_rounds,
            interface_rounds,
            pipeline_rounds,
            stable_rounds,
            phase_rounds,
            summary_rounds,
            taint_rounds,
            fold_rounds,
            static_contexts,
            static_steps,
            static_output_bytes,
            static_rounds,
            static_edge_sites,
            static_edge_requests,
            residual_operations,
            residual_variables,
            residual_blocks,
            residual_phi_operands,
            code_version_bytes,
            code_total_bytes,
            code_versions,
            code_requests,
            code_block_instructions,
            reach_choices,
            reach_sealed_cells,
            reach_origins,
            reach_steps,
            select_depth,
            known_bits_questions,
            bit_reads,
            flag_compositions,
            result_flag_rounds,
            doubleword_terms,
            doubleword_sums,
            reshape_traces,
            symbolic_nodes,
            object_cells,
            unthread_choices,
            unthread_way_blocks,
            unthread_carried_steps,
            retained_events,
            register_states,
            spec_contexts,
            spec_contexts_per_block,
            spec_steps,
            spec_call_depth,
        } = *self;
        [
            (Budget::MemorySsaCells, memory_ssa_cells),
            (
                Budget::PointsToStepsPerConstraint,
                points_to_steps_per_constraint,
            ),
            (Budget::ImageBytes, image_bytes),
            (Budget::ExecutionSteps, execution_steps),
            (Budget::ExecutionDepth, execution_depth),
            (Budget::ExecutionPaths, execution_paths),
            (Budget::ExecutionArgumentBytes, execution_argument_bytes),
            (Budget::ExecutionStringBytes, execution_string_bytes),
            (Budget::ExecutionBlockBytes, execution_block_bytes),
            (Budget::ExecutionBufferBytes, execution_buffer_bytes),
            (Budget::RangeRounds, range_rounds),
            (Budget::DeadCodeRounds, dead_code_rounds),
            (Budget::CopyRounds, copy_rounds),
            (Budget::BlockMergeRounds, block_merge_rounds),
            (Budget::ControlFlowRounds, control_flow_rounds),
            (Budget::CanonicalizationRounds, canonicalization_rounds),
            (Budget::MootSteps, moot_steps),
            (Budget::HeldAddresses, held_addresses),
            (Budget::StructureRecoveries, structure_recoveries),
            (Budget::StructureContinuations, structure_continuations),
            (Budget::StructureFactBlocks, structure_fact_blocks),
            (Budget::ThreadPathLinks, thread_path_links),
            (Budget::SparseDenseVisits, sparse_dense_visits),
            (Budget::DataflowVisits, dataflow_visits),
            (Budget::DiscoveryRounds, discovery_rounds),
            (Budget::SettleRounds, settle_rounds),
            (Budget::DeferredJumpRounds, deferred_jump_rounds),
            (Budget::DispatchRounds, dispatch_rounds),
            (Budget::RegisterFlowRounds, register_flow_rounds),
            (Budget::TableSlots, table_slots),
            (Budget::DiscoveredFunctions, discovered_functions),
            (Budget::SweptFunctions, swept_functions),
            (Budget::StackArgumentWords, stack_argument_words),
            (Budget::MemberPathVisits, member_path_visits),
            (Budget::MemberPathDepth, member_path_depth),
            (Budget::BindingRounds, binding_rounds),
            (Budget::InterfaceRounds, interface_rounds),
            (Budget::PipelineRounds, pipeline_rounds),
            (Budget::StableRounds, stable_rounds),
            (Budget::PhaseRounds, phase_rounds),
            (Budget::SummaryRounds, summary_rounds),
            (Budget::TaintRounds, taint_rounds),
            (Budget::FoldRounds, fold_rounds),
            (Budget::StaticContexts, static_contexts),
            (Budget::StaticSteps, static_steps),
            (Budget::StaticOutputBytes, static_output_bytes),
            (Budget::StaticRounds, static_rounds),
            (Budget::StaticEdgeSites, static_edge_sites),
            (Budget::StaticEdgeRequests, static_edge_requests),
            (Budget::ResidualOperations, residual_operations),
            (Budget::ResidualVariables, residual_variables),
            (Budget::ResidualBlocks, residual_blocks),
            (Budget::ResidualPhiOperands, residual_phi_operands),
            (Budget::CodeVersionBytes, code_version_bytes),
            (Budget::CodeTotalBytes, code_total_bytes),
            (Budget::CodeVersions, code_versions),
            (Budget::CodeRequests, code_requests),
            (Budget::CodeBlockInstructions, code_block_instructions),
            (Budget::ReachChoices, reach_choices),
            (Budget::ReachSealedCells, reach_sealed_cells),
            (Budget::ReachOrigins, reach_origins),
            (Budget::ReachSteps, reach_steps),
            (Budget::SelectDepth, select_depth),
            (Budget::KnownBitsQuestions, known_bits_questions),
            (Budget::BitReads, bit_reads),
            (Budget::FlagCompositions, flag_compositions),
            (Budget::ResultFlagRounds, result_flag_rounds),
            (Budget::DoublewordTerms, doubleword_terms),
            (Budget::DoublewordSums, doubleword_sums),
            (Budget::ReshapeTraces, reshape_traces),
            (Budget::SymbolicNodes, symbolic_nodes),
            (Budget::ObjectCells, object_cells),
            (Budget::UnthreadChoices, unthread_choices),
            (Budget::UnthreadWayBlocks, unthread_way_blocks),
            (Budget::UnthreadCarriedSteps, unthread_carried_steps),
            (Budget::RetainedEvents, retained_events),
            (Budget::RegisterStates, register_states),
            (Budget::SpecContexts, spec_contexts),
            (Budget::SpecContextsPerBlock, spec_contexts_per_block),
            (Budget::SpecSteps, spec_steps),
            (Budget::SpecCallDepth, spec_call_depth),
        ]
        .into_iter()
    }

    /// Returns the rounds a fixpoint loop may run under `budget`'s limit.
    #[must_use]
    pub const fn rounds(&self, budget: Budget) -> Rounds<'static> {
        Rounds::new(budget, self.limit(budget))
    }

    /// Returns the limit set for `budget`.
    #[must_use]
    pub const fn limit(&self, budget: Budget) -> usize {
        match budget {
            Budget::MemorySsaCells => self.memory_ssa_cells,
            Budget::PointsToStepsPerConstraint => self.points_to_steps_per_constraint,
            Budget::ImageBytes => self.image_bytes,
            Budget::ExecutionSteps => self.execution_steps,
            Budget::ExecutionDepth => self.execution_depth,
            Budget::ExecutionPaths => self.execution_paths,
            Budget::ExecutionArgumentBytes => self.execution_argument_bytes,
            Budget::ExecutionStringBytes => self.execution_string_bytes,
            Budget::ExecutionBlockBytes => self.execution_block_bytes,
            Budget::ExecutionBufferBytes => self.execution_buffer_bytes,
            Budget::RangeRounds => self.range_rounds,
            Budget::DeadCodeRounds => self.dead_code_rounds,
            Budget::CopyRounds => self.copy_rounds,
            Budget::BlockMergeRounds => self.block_merge_rounds,
            Budget::ControlFlowRounds => self.control_flow_rounds,
            Budget::CanonicalizationRounds => self.canonicalization_rounds,
            Budget::MootSteps => self.moot_steps,
            Budget::HeldAddresses => self.held_addresses,
            Budget::StructureRecoveries => self.structure_recoveries,
            Budget::StructureContinuations => self.structure_continuations,
            Budget::StructureFactBlocks => self.structure_fact_blocks,
            Budget::ThreadPathLinks => self.thread_path_links,
            Budget::SparseDenseVisits => self.sparse_dense_visits,
            Budget::DataflowVisits => self.dataflow_visits,
            Budget::DiscoveryRounds => self.discovery_rounds,
            Budget::SettleRounds => self.settle_rounds,
            Budget::DeferredJumpRounds => self.deferred_jump_rounds,
            Budget::DispatchRounds => self.dispatch_rounds,
            Budget::RegisterFlowRounds => self.register_flow_rounds,
            Budget::TableSlots => self.table_slots,
            Budget::DiscoveredFunctions => self.discovered_functions,
            Budget::SweptFunctions => self.swept_functions,
            Budget::StackArgumentWords => self.stack_argument_words,
            Budget::MemberPathVisits => self.member_path_visits,
            Budget::MemberPathDepth => self.member_path_depth,
            Budget::BindingRounds => self.binding_rounds,
            Budget::InterfaceRounds => self.interface_rounds,
            Budget::PipelineRounds => self.pipeline_rounds,
            Budget::StableRounds => self.stable_rounds,
            Budget::PhaseRounds => self.phase_rounds,
            Budget::SummaryRounds => self.summary_rounds,
            Budget::TaintRounds => self.taint_rounds,
            Budget::FoldRounds => self.fold_rounds,
            Budget::StaticContexts => self.static_contexts,
            Budget::StaticSteps => self.static_steps,
            Budget::StaticOutputBytes => self.static_output_bytes,
            Budget::StaticRounds => self.static_rounds,
            Budget::StaticEdgeSites => self.static_edge_sites,
            Budget::StaticEdgeRequests => self.static_edge_requests,
            Budget::ResidualOperations => self.residual_operations,
            Budget::ResidualVariables => self.residual_variables,
            Budget::ResidualBlocks => self.residual_blocks,
            Budget::ResidualPhiOperands => self.residual_phi_operands,
            Budget::CodeVersionBytes => self.code_version_bytes,
            Budget::CodeTotalBytes => self.code_total_bytes,
            Budget::CodeVersions => self.code_versions,
            Budget::CodeRequests => self.code_requests,
            Budget::CodeBlockInstructions => self.code_block_instructions,
            Budget::ReachChoices => self.reach_choices,
            Budget::ReachSealedCells => self.reach_sealed_cells,
            Budget::ReachOrigins => self.reach_origins,
            Budget::ReachSteps => self.reach_steps,
            Budget::SelectDepth => self.select_depth,
            Budget::KnownBitsQuestions => self.known_bits_questions,
            Budget::BitReads => self.bit_reads,
            Budget::FlagCompositions => self.flag_compositions,
            Budget::ResultFlagRounds => self.result_flag_rounds,
            Budget::DoublewordTerms => self.doubleword_terms,
            Budget::DoublewordSums => self.doubleword_sums,
            Budget::ReshapeTraces => self.reshape_traces,
            Budget::SymbolicNodes => self.symbolic_nodes,
            Budget::ObjectCells => self.object_cells,
            Budget::UnthreadChoices => self.unthread_choices,
            Budget::UnthreadWayBlocks => self.unthread_way_blocks,
            Budget::UnthreadCarriedSteps => self.unthread_carried_steps,
            Budget::RetainedEvents => self.retained_events,
            Budget::RegisterStates => self.register_states,
            Budget::SpecContexts => self.spec_contexts,
            Budget::SpecContextsPerBlock => self.spec_contexts_per_block,
            Budget::SpecSteps => self.spec_steps,
            Budget::SpecCallDepth => self.spec_call_depth,
        }
    }

    /// Returns these budgets with `budget` set to `limit`.
    ///
    /// # Arguments
    ///
    /// * `budget` - Which budget to set.
    /// * `limit` - Its new limit.
    #[must_use]
    pub const fn with_limit(mut self, budget: Budget, limit: usize) -> Self {
        *self.limit_mut(budget) = limit;
        self
    }

    /// The limit `budget` sets, to change in place.
    const fn limit_mut(&mut self, budget: Budget) -> &mut usize {
        match budget {
            Budget::MemorySsaCells => &mut self.memory_ssa_cells,
            Budget::PointsToStepsPerConstraint => &mut self.points_to_steps_per_constraint,
            Budget::ImageBytes => &mut self.image_bytes,
            Budget::ExecutionSteps => &mut self.execution_steps,
            Budget::ExecutionDepth => &mut self.execution_depth,
            Budget::ExecutionPaths => &mut self.execution_paths,
            Budget::ExecutionArgumentBytes => &mut self.execution_argument_bytes,
            Budget::ExecutionStringBytes => &mut self.execution_string_bytes,
            Budget::ExecutionBlockBytes => &mut self.execution_block_bytes,
            Budget::ExecutionBufferBytes => &mut self.execution_buffer_bytes,
            Budget::RangeRounds => &mut self.range_rounds,
            Budget::DeadCodeRounds => &mut self.dead_code_rounds,
            Budget::CopyRounds => &mut self.copy_rounds,
            Budget::BlockMergeRounds => &mut self.block_merge_rounds,
            Budget::ControlFlowRounds => &mut self.control_flow_rounds,
            Budget::CanonicalizationRounds => &mut self.canonicalization_rounds,
            Budget::MootSteps => &mut self.moot_steps,
            Budget::HeldAddresses => &mut self.held_addresses,
            Budget::StructureRecoveries => &mut self.structure_recoveries,
            Budget::StructureContinuations => &mut self.structure_continuations,
            Budget::StructureFactBlocks => &mut self.structure_fact_blocks,
            Budget::ThreadPathLinks => &mut self.thread_path_links,
            Budget::SparseDenseVisits => &mut self.sparse_dense_visits,
            Budget::DataflowVisits => &mut self.dataflow_visits,
            Budget::DiscoveryRounds => &mut self.discovery_rounds,
            Budget::SettleRounds => &mut self.settle_rounds,
            Budget::DeferredJumpRounds => &mut self.deferred_jump_rounds,
            Budget::DispatchRounds => &mut self.dispatch_rounds,
            Budget::RegisterFlowRounds => &mut self.register_flow_rounds,
            Budget::TableSlots => &mut self.table_slots,
            Budget::DiscoveredFunctions => &mut self.discovered_functions,
            Budget::SweptFunctions => &mut self.swept_functions,
            Budget::StackArgumentWords => &mut self.stack_argument_words,
            Budget::MemberPathVisits => &mut self.member_path_visits,
            Budget::MemberPathDepth => &mut self.member_path_depth,
            Budget::BindingRounds => &mut self.binding_rounds,
            Budget::InterfaceRounds => &mut self.interface_rounds,
            Budget::PipelineRounds => &mut self.pipeline_rounds,
            Budget::StableRounds => &mut self.stable_rounds,
            Budget::PhaseRounds => &mut self.phase_rounds,
            Budget::SummaryRounds => &mut self.summary_rounds,
            Budget::TaintRounds => &mut self.taint_rounds,
            Budget::FoldRounds => &mut self.fold_rounds,
            Budget::StaticContexts => &mut self.static_contexts,
            Budget::StaticSteps => &mut self.static_steps,
            Budget::StaticOutputBytes => &mut self.static_output_bytes,
            Budget::StaticRounds => &mut self.static_rounds,
            Budget::StaticEdgeSites => &mut self.static_edge_sites,
            Budget::StaticEdgeRequests => &mut self.static_edge_requests,
            Budget::ResidualOperations => &mut self.residual_operations,
            Budget::ResidualVariables => &mut self.residual_variables,
            Budget::ResidualBlocks => &mut self.residual_blocks,
            Budget::ResidualPhiOperands => &mut self.residual_phi_operands,
            Budget::CodeVersionBytes => &mut self.code_version_bytes,
            Budget::CodeTotalBytes => &mut self.code_total_bytes,
            Budget::CodeVersions => &mut self.code_versions,
            Budget::CodeRequests => &mut self.code_requests,
            Budget::CodeBlockInstructions => &mut self.code_block_instructions,
            Budget::ReachChoices => &mut self.reach_choices,
            Budget::ReachSealedCells => &mut self.reach_sealed_cells,
            Budget::ReachOrigins => &mut self.reach_origins,
            Budget::ReachSteps => &mut self.reach_steps,
            Budget::SelectDepth => &mut self.select_depth,
            Budget::KnownBitsQuestions => &mut self.known_bits_questions,
            Budget::BitReads => &mut self.bit_reads,
            Budget::FlagCompositions => &mut self.flag_compositions,
            Budget::ResultFlagRounds => &mut self.result_flag_rounds,
            Budget::DoublewordTerms => &mut self.doubleword_terms,
            Budget::DoublewordSums => &mut self.doubleword_sums,
            Budget::ReshapeTraces => &mut self.reshape_traces,
            Budget::SymbolicNodes => &mut self.symbolic_nodes,
            Budget::ObjectCells => &mut self.object_cells,
            Budget::UnthreadChoices => &mut self.unthread_choices,
            Budget::UnthreadWayBlocks => &mut self.unthread_way_blocks,
            Budget::UnthreadCarriedSteps => &mut self.unthread_carried_steps,
            Budget::RetainedEvents => &mut self.retained_events,
            Budget::RegisterStates => &mut self.register_states,
            Budget::SpecContexts => &mut self.spec_contexts,
            Budget::SpecContextsPerBlock => &mut self.spec_contexts_per_block,
            Budget::SpecSteps => &mut self.spec_steps,
            Budget::SpecCallDepth => &mut self.spec_call_depth,
        }
    }

    /// Checks `demand` against `budget`, returning the exhaustion when it is
    /// over.
    ///
    /// # Arguments
    ///
    /// * `budget` - Which budget the demand is measured against.
    /// * `demand` - What the analysis would need.
    #[must_use]
    pub const fn check(&self, budget: Budget, demand: usize) -> Option<Exhaustion> {
        let limit = self.limit(budget);
        if demand > limit {
            Some(Exhaustion {
                budget,
                limit,
                demand,
            })
        } else {
            None
        }
    }
}

impl Default for WorkBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A budget an analysis ran out of, and what it would have needed.
///
/// Recorded by the analysis that stopped, which then answers conservatively;
/// a consumer reports it so the precision lost is visible rather than silent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Exhaustion {
    /// The budget exceeded.
    pub budget: Budget,
    /// Its limit.
    pub limit: usize,
    /// What the analysis needed, as far as it measured before stopping.
    pub demand: usize,
}

impl Exhaustion {
    /// Returns whether the demand exceeds the limit.
    #[must_use]
    pub const fn is_exhausted(self) -> bool {
        self.demand > self.limit
    }
}

impl fmt::Display for Exhaustion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} budget exhausted: needed at least {}, limit {}",
            self.budget, self.demand, self.limit
        )
    }
}

/// Why a bounded analysis gave no answer: the budget it ran out of, or the
/// host's interrupt, which stopped it.
///
/// The two say different things. An exhaustion is a fact of the function
/// under that budget, which a caller records ([`Exhaustion`]) and may keep,
/// as a cache keeps the answer of an unchanged function; an interruption is
/// the host's, says nothing of the function, and fails the run the analysis
/// was part of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unfinished {
    /// The budget ran out before the analysis was done.
    Exhausted(Exhaustion),
    /// The host's interrupt stopped the analysis.
    Interrupted,
}

impl Unfinished {
    /// The budget run out of, where the analysis was not interrupted.
    #[must_use]
    pub const fn exhaustion(self) -> Option<Exhaustion> {
        match self {
            Self::Exhausted(exhaustion) => Some(exhaustion),
            Self::Interrupted => None,
        }
    }
}

impl From<Exhaustion> for Unfinished {
    fn from(exhaustion: Exhaustion) -> Self {
        Self::Exhausted(exhaustion)
    }
}

impl fmt::Display for Unfinished {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted(exhaustion) => exhaustion.fmt(f),
            Self::Interrupted => f.write_str("interrupted before the analysis was done"),
        }
    }
}

/// What one run of an analysis may spend of each budget, and the demands
/// it turned away.
///
/// An analysis whose walks each take a share of a budget - the constants an
/// index may be, the links of a chain - asks [`Self::admits`] before it takes
/// more. A demand past the limit is turned away: the walk answers as it would
/// knowing nothing, and the greatest demand turned away is kept, once per
/// budget, for [`Self::exhausted`], which the caller reports. A walk that only
/// reads its function records a refusal all the same.
///
/// # Examples
///
/// ```
/// use analyssa::analysis::budget::{Allowance, Budget, WorkBudget};
///
/// let allowance = Allowance::new(WorkBudget::DEFAULT.with_limit(Budget::ReachChoices, 4));
/// assert!(allowance.admits(Budget::ReachChoices, 4));
/// assert!(!allowance.admits(Budget::ReachChoices, 6));
/// assert!(!allowance.admits(Budget::ReachChoices, 5));
/// let exhausted = allowance.exhausted();
/// assert_eq!(exhausted.len(), 1);
/// assert_eq!((exhausted[0].limit, exhausted[0].demand), (4, 6));
/// ```
#[derive(Debug)]
pub struct Allowance {
    /// The limits the demands are measured against.
    budget: WorkBudget,
    /// The greatest demand turned away of each budget, in the order each was
    /// first turned away.
    refused: RefCell<Vec<Exhaustion>>,
}

impl Allowance {
    /// What a run may spend under `budget`, nothing turned away yet.
    #[must_use]
    pub const fn new(budget: WorkBudget) -> Self {
        Self {
            budget,
            refused: RefCell::new(Vec::new()),
        }
    }

    /// The limit set for `kind`.
    #[must_use]
    pub const fn limit(&self, kind: Budget) -> usize {
        self.budget.limit(kind)
    }

    /// Whether `demand` of `kind` fits its limit; one past it is turned away
    /// and recorded ([`Self::exhausted`]).
    ///
    /// # Arguments
    ///
    /// * `kind` - The budget the demand is measured against.
    /// * `demand` - What the walk would need.
    pub fn admits(&self, kind: Budget, demand: usize) -> bool {
        match self.budget.check(kind, demand) {
            None => true,
            Some(exhaustion) => {
                self.refuse(exhaustion);
                false
            }
        }
    }

    /// Records `exhaustion`, measured by the walk itself, keeping the greater
    /// demand where its budget was turned away before.
    pub fn refuse(&self, exhaustion: Exhaustion) {
        let mut refused = self.refused.borrow_mut();
        match refused
            .iter_mut()
            .find(|known| known.budget == exhaustion.budget)
        {
            Some(known) => known.demand = known.demand.max(exhaustion.demand),
            None => refused.push(exhaustion),
        }
    }

    /// The budgets demands were turned away of, each once at the greatest
    /// demand, in the order each was first turned away.
    #[must_use]
    pub fn exhausted(&self) -> Vec<Exhaustion> {
        self.refused.borrow().clone()
    }
}

/// The rounds a rewriting loop takes out of one of its budgets.
///
/// A loop that rewrites until a round changes nothing ends on its own when the
/// rewrite settles, and its budget only stops a loop that does not. Both ends
/// are kept apart here: a loop takes each round with [`Rounds::next_round`],
/// says it settled with [`Rounds::settle`], and a loop that used every round it
/// was allowed without settling is [`Rounds::exhausted`]. What it produced is
/// still sound, only less simplified than its fixpoint, and the exhaustion is
/// what says so.
///
/// Rounds a context hands out ([`AnalysisContext::rounds`](crate::analysis::AnalysisContext::rounds))
/// ask its interrupt before each round, and one that trips stops the loop
/// there: [`Rounds::interrupted`], apart from exhaustion, says what the
/// loop left is to be discarded with the run it was part of.
///
/// # Examples
///
/// ```
/// use analyssa::analysis::budget::{Budget, Rounds};
///
/// let mut rounds = Rounds::new(Budget::CopyRounds, 2);
/// let mut left = 5;
/// while rounds.next_round() {
///     if left == 0 {
///         rounds.settle();
///     } else {
///         left -= 1;
///     }
/// }
/// let exhausted = rounds.exhausted().expect("two rounds do not settle five");
/// assert_eq!((exhausted.limit, exhausted.demand), (2, 3));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rounds<'a> {
    /// The budget the rounds are counted against.
    budget: Budget,
    /// The rounds allowed.
    limit: usize,
    /// The rounds taken so far.
    taken: usize,
    /// Whether a round changed nothing, which ends the loop.
    settled: bool,
    /// What is asked before each round whether the loop must stop.
    probe: Probe<'a>,
    /// Whether the probe stopped the loop.
    interrupted: bool,
}

impl Rounds<'static> {
    /// Starts counting the rounds of a loop `budget` allows `limit` of.
    ///
    /// # Arguments
    ///
    /// * `budget` - The budget the rounds are counted against.
    /// * `limit` - The rounds allowed, normally that budget's limit.
    #[must_use]
    pub const fn new(budget: Budget, limit: usize) -> Self {
        Self {
            budget,
            limit,
            taken: 0,
            settled: false,
            probe: Probe::none(),
            interrupted: false,
        }
    }
}

impl<'a> Rounds<'a> {
    /// These rounds, each asking `probe` first whether the loop must stop.
    #[must_use]
    pub const fn asking<'p>(self, probe: Probe<'p>) -> Rounds<'p> {
        Rounds {
            budget: self.budget,
            limit: self.limit,
            taken: self.taken,
            settled: self.settled,
            probe,
            interrupted: self.interrupted,
        }
    }

    /// Takes the next round, returning whether one may run: `false` once a
    /// round settled, every allowed round ran, or the probe says the loop
    /// must stop ([`Self::interrupted`]).
    pub fn next_round(&mut self) -> bool {
        if self.settled || self.interrupted || self.taken >= self.limit {
            return false;
        }
        if self.probe.interrupted() {
            self.interrupted = true;
            return false;
        }
        self.taken = self.taken.saturating_add(1);
        true
    }

    /// Whether the probe stopped the loop before it settled or ran out: what
    /// the loop left is to be discarded with the run it was part of.
    #[must_use]
    pub const fn interrupted(&self) -> bool {
        self.interrupted
    }

    /// Records that the round just taken changed nothing: the loop reached its
    /// fixpoint and takes no more rounds.
    pub const fn settle(&mut self) {
        self.settled = true;
    }

    /// The exhaustion of the budget when every allowed round ran without one
    /// settling: the fixpoint needed at least one round more.
    #[must_use]
    pub const fn exhausted(&self) -> Option<Exhaustion> {
        if self.settled || self.taken < self.limit {
            return None;
        }
        Some(Exhaustion {
            budget: self.budget,
            limit: self.limit,
            demand: self.limit.saturating_add(1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TripsAt;

    /// **The probe stops a loop between its rounds, and the stop is no
    /// exhaustion.** A probe tripping on its third ask lets two rounds run,
    /// stops the third, and is asked no more; a loop asking none runs every
    /// round it is allowed.
    #[test]
    fn rounds_stop_at_the_ask_the_probe_trips_on() {
        let interrupt = TripsAt::new(3);
        let mut rounds = Rounds::new(Budget::DeadCodeRounds, 10).asking(Probe::of(&interrupt));
        let mut ran = 0usize;
        while rounds.next_round() {
            ran = ran.saturating_add(1);
        }
        assert_eq!(ran, 2);
        assert!(rounds.interrupted());
        assert_eq!(rounds.exhausted(), None, "an interruption is no exhaustion");
        assert!(!rounds.next_round());
        assert_eq!(interrupt.asks(), 3, "asked no more once it tripped");

        let mut unasked = Rounds::new(Budget::DeadCodeRounds, 10);
        let mut ran = 0usize;
        while unasked.next_round() {
            ran = ran.saturating_add(1);
        }
        assert_eq!(ran, 10);
        assert!(!unasked.interrupted());
        assert!(unasked.exhausted().is_some());
    }

    /// A loop that settles inside its rounds is not exhausted, even on its
    /// last allowed round; one whose every round changed something is, by one
    /// round; and a zero limit allows no round at all.
    #[test]
    fn rounds_are_exhausted_only_when_every_allowed_round_changed_something() {
        let run = |limit: usize, changing: usize| {
            let mut rounds = Rounds::new(Budget::DeadCodeRounds, limit);
            let mut ran = 0usize;
            while rounds.next_round() {
                ran = ran.saturating_add(1);
                if ran > changing {
                    rounds.settle();
                }
            }
            (ran, rounds.exhausted())
        };
        assert_eq!(run(4, 1), (2, None), "settles on its second round");
        assert_eq!(run(4, 3), (4, None), "settles on its last round");
        assert_eq!(
            run(4, 4),
            (
                4,
                Some(Exhaustion {
                    budget: Budget::DeadCodeRounds,
                    limit: 4,
                    demand: 5,
                })
            ),
            "every round changed something"
        );
        assert_eq!(run(0, 0).0, 0, "a zero limit runs nothing");
        assert!(run(0, 0).1.is_some(), "and says the loop never settled");
    }

    /// A demand at the limit fits; one past it is reported with both numbers.
    #[test]
    fn a_demand_past_the_limit_is_an_exhaustion() {
        let budget = WorkBudget::DEFAULT.with_limit(Budget::ImageBytes, 16);
        assert_eq!(budget.check(Budget::ImageBytes, 16), None);
        assert_eq!(
            budget.check(Budget::ImageBytes, 17),
            Some(Exhaustion {
                budget: Budget::ImageBytes,
                limit: 16,
                demand: 17,
            })
        );
        assert_eq!(
            budget.limit(Budget::MemorySsaCells),
            WorkBudget::DEFAULT.limit(Budget::MemorySsaCells),
            "setting one budget leaves the others"
        );
    }
}

# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [0.8.0] - Unreleased

Every bounded analysis states its bound and answers the host's interrupt, every
edit is applied whole or undone, and static execution follows much more of what
real binaries do. Limits that were constants, recursion depths or no bound at
all are named `Budget` entries a host sets. The walks they bounded run on stacks
of their own, so a chain or nest of any depth is read rather than cut off, and
an analysis that runs out or is interrupted says so (`Unfinished`) instead of
answering as though it had finished. Edit sessions and pass groups snapshot the
function cheaply (blocks, phis and use lists are shared with the copy until
written), so a refused edit is undone and recorded as declined, never left half
applied or reported as nothing found. The analyses a pipeline reads again and
again are kept with the function's state and computed again only once it
changes. Webs, phi lookups, phi pruning and chain resolution are linear where
they were quadratic or worse on large functions, and a differential tester
judges every normalization pass by what the function does.

Upgrading from 0.7: enable the new `testing` feature in `[dev-dependencies]` to
keep `MockTarget`, `MockType` and the fixtures; hand the `AnalysisContext` to
the solvers that now take it and handle their `Unfinished`; state every widening
an operation makes as an `IntConv` (`Target::operand_width` is gone); run a
pass's edits through `PassEnv::edit`; move a `Target` implementation's types
and hooks into `TargetTypes`, `TargetVectors`, `TargetManaged` and
`TargetSymbols`; and read event history through `EventCounts` rather than
offsets into the log.

### Added

- A test for zero of a double-width value computed in halves, `(lo | hi) == 0`, of either half first, is read (`HalvesRelation::Zero`) and folds to the value's equality with zero where its halves are one value's.
- The shift a double-width shift in halves folds to, `m <u 2w ? x op (m & (2w - 1)) : 0` of a word `m` or its masked bits, is read for the word it counts by and the values computed from it (`Doubleword::shift_by_word`, `doubleword::WordCount`).
- A double-width shift computed in halves by shifts of a half that test their count against the half width, ARM's, is read (`Doubleword::shifted`, `doubleword::Shifted`, `doubleword::ShiftKind`), and a left or logical right one folds to the shift of the value by the count's masked bits where they stay below the double width, zero past it. An arithmetic right one is read, not folded: its low half reads the sign of the whole count less the half width.
- A double-width product computed in halves is the product of the values its halves compose (`Doubleword::product`, `doubleword::Product`): the low halves' full product with the two cross products added to its high word is `a * b`, and with one cross product left out it is the product by a value whose high half is zero.
- A comparison of two double-width values computed in halves is the comparison of the values where each side's halves are one value's (`Doubleword::compared`, `Doubleword::whole_sides`, `ComparedHalves`, `HalvesRelation`): `al == bl && ah == bh` is `a == b`, and the sign and overflow of the high halves' difference with the low halves' borrow, ARM's `cmp` and `sbcs` read by `ge` or `lt`, is the signed order. The reader names each side's halves whatever they hold, so a host can read the comparison as evidence that two halves are one value (`ComparedHalves::pairs`).
- A double-width `and`, `or` or `xor` computed in halves is the operation of the values its halves compose (`Doubleword::bitwise`, `doubleword::Bitwise`): `(ah & bh) << 32 | (al & bl)` is `a & b`, as a 32-bit target computes a `long long`'s.
- Generic, sound, bounded context-sensitive SSA partial evaluator (`analysis::execution::specialize`: `Specializer`, `SpecializationConfig`, `SpecializationMetrics`, `SpecializationOutcome`, `SpecializationRefusal`, `SpecializedFunction`) unifying control-flow flattening removal and cross-architecture bytecode VM devirtualization directly over `SsaFunction<T>`, with transactional residual construction, finite value-set generalization, hybrid private-stack memory forwarding, handler callee inlining, strict `volatile` preservation, and dedicated `Budget::{SpecContexts, SpecContextsPerBlock, SpecSteps, SpecCallDepth}` limits.
- Target-agnostic control-flow unflattening (`passes::unflattening`: `UnflatteningPass`, `CffDetector`, `Dispatcher`, `UnflattenConfig`, `DetectionWeights`, `ResolutionStats`, and the structural detection, state-variable, resolution, and rewiring model) supporting dense, biased, and sparse `SwitchCases`, arbitrary integer widths, overflow comparison chains, peer-callee state folding via `FunctionPass::reads_peer_ssa` (forwarded by `AsSsaPass`), and atomic `PassEnv::edit` rewiring. Registered in `deobfuscation_spec`, `all_passes`, and `PassScheduler::new` behind `PipelineConfig::include_unflattening` (default `false`).
- A value formed before an address of the function's frame left it holds no address of the frame (`PointsTo::frameless`, marked by `SolvedPointsTo::solve` through `PointsTo::place_frameless`): storing a frame address is leaving, so before one leaves no memory holds one and no call keeps one, and what a load, a call or an argument gives a value there names none of the frame's bytes. `EscapedFrom::formed_kept` gives the values defined there, and `EscapedFrom::before` whether an address has left before an instruction. An access through such a value touches the memory the function lets go of but none of the frame's bytes (`LetGo::Outside`), whatever the flow-insensitive sets add from the stores after: an index computed from a call's result, and a value read from a slot a later store fills, keep the frame's slots apart.
- What a block or object operation reaches through each address it names (`BlockReach`, `BlockReach::of`): its size, or its count of elements, from its address up; from its last element down where its direction flag is set (`rep movs` after `std`); either way where nothing settles the flag. Points-to moves a block's address to any of its elements' first bytes (`Shift::Spanning`) and accesses each at its width, so a struct copy into the frame keeps the slots above it apart and each holds what the block writes, and memory SSA places the block's accesses by it. `SsaOp::read_into` gives the results a read moves the bytes it reads into: none of a scan's or a comparison's, whose counts, flags and next addresses are no bytes read.
- `KnownBits::settled`: the number a value always is, its literal whatever its type, or the value its known bits settle: a field written and read back whatever its container held, as x86's direction flag stated clear at entry and read out of the flags' state register. How far an access reaches reads it: a block's size and direction, and a call's count argument (`PointeeExtent::at_call`) in points-to's stated and declared reaches and in the memory locator.
- The frame's known objects tile it (`FrameSpace`, `Constraint::StackArguments`, `Constraint::FrameFloor`, `FunctionFacts::stack_depth`, `None` by default). The stack arguments the callers pass are the function's own while it runs, escaping only where an address of them leaves. Objects that overlap are one, the runs of them ending where every object of no known end lies whole in one that ends are the walls of each area of the frame, and a byte in no object lies in the gap between the walls around it, up to the area's end and down to the frame's floor: the deepest the host says the stack pointer goes, less the red zone. A walk, an index and an undecided move are bounded to the object or gap of each byte they name, area by area, and a byte below the floor is stack the callees write at will.
- Points-to places an access by its bytes (`PointsTo::may_overlap`, `PointsTo::moved_by`, `PointsTo::reach`, `Footprint::is_stack`): two accesses alias where their bytes may meet, not where their pointers' cells do; an aligned pointer (`and sp, -16`, `Shift::Aligned`) is any of the bytes it may round down to; an address an index moves stays in its object; a value points-to places nowhere is a number, which touches only memory the function lets go of; and arithmetic narrower than an address computes none.
- `AliasOracle`: what a forward analysis of memory asks of aliasing, the cells a call may write and whether two accesses overlap. A `CallEscape` answers both at once (`CallEscape::points_to`); the function's cached analyses answer each the first time it is asked, so a function with no call, or no store meeting another access's cell, solves no points-to.
- Memory SSA keeps the relation it placed its footprints by and where an address of the frame leaves by it (`MemorySsa::points_to`, `MemorySsa::footprint`, `MemorySsa::frame_left`, `IndirectLocation::frame_left`): frame liveness, silent stack stores and idle loops read them. `PassEnv::points_to` gives a pass the relation the function shares. `SsaFunction::calls_returning_twice`: a function calling `setjmp` has its frame escaped from its start.
- A function's edges are a value of their own, holding no borrow of the function (`BlockEdges`, `SsaCfg::edges`): its blocks' successors with the flow-only roots, its roots (`BlockEdges::roots`), and the blocks a throw in a block can reach (`BlockEdges::raised_from`). Exception dominance holds them and answers whether a throw in one block reaches another (`EhDominance::raise_reaches`), reading each raising block's reach once.
- Static execution forgets what nothing reads again where paths meet and before a call it waits on: the running activation keeps only the values its instructions or the execution itself still read from there (an edge observation, the registers a machine record hands on or resumes with, where a launch's walks began), so paths that differ only in dead values join, and a caller's paths through a call compare on what is read after it. Of a value the activation was entered with it forgets only what its path learned (the conditions it took, a narrowed span, an equal store): it holds the value as entered, which the host may name again, as a caller's entry stack pointer at a call. `LiveVariables::read_at`, `read_on_exit` and `live_from` add reads the instructions do not show and answer from any position in a block; `SsaFunction::machine_reads` lists the machine record's reads at their positions; `EdgeObservationPlan::reads` those of an edge plan; `SharedVarMap::retain` keeps the entries a predicate admits, copying only the pages it changes.
- Static execution decides an equality, in a branch or a `Ceq`, where one side's known bits admit no number the other side spans (`Span::admits`, `Span::apart`, `Value::known_bits`, `IntegerBits::least_at_least`, `IntegerBits::admits_between`). A failed system call's result spans the numbers its kernel reports a failure as (`KernelError::span`, `ProtectionResult::span`, `ModelCall::return_value_in`): -4095 to -1 for a negated `errno`, 1 to 4095 for a flagged one. A span crosses calls with its value: arguments (`ParameterBindings::spans`), results, the values a return hands back, the machine registers a call leaves and the lift a continuation enters, through each placement and view that keeps its numbers (`Placement::span`, `ReturnBinding::span`, `Span::viewed`, `Span::widened`). UPX's check that a `MAP_FIXED` mapping landed on the page it asked for is decided unequal on the failure's side.
- Paths that hold different protections join (`InForce`). Over each range the joined path holds every set of permissions either path held there: an access allowed under all of them runs, one denied under all of them faults, and one they fare apart under splits the path into one per set, each re-running the access (`MemoryRefusal::UndecidedProtection`, `Decision::Protection`). A loop that changes protection on some rounds converges where its paths used to stay apart until their number stopped the run. `InstructionSources::narrow_permissions`, `undecided_permissions`, `held_permissions` and `joins` expose the join to hosts.
- More roots have known low bits (`RootCongruence`). A heap block starts on its allocator's smallest page, or at the alignment its call asks for, where every joined path agrees. An address an activation computes by clearing the low bits of one it does not know, `x & ~m` or `x - (x & m)`, has them clear, with `x & m` followed through truncations, zero extensions and copies.
- A routine whose result its host can state as a computation over the strings its arguments reach (`LibraryModel::Computes`, `Computation`): a string's polynomial hash in its unit (`Computation::StringHash`, Java's `String.hashCode`, with `Computation::string_hash`) and string equality (`Computation::StringEquals`, Java's `String.equals`). It writes nothing and reads only its arguments, as `LibraryModel::ReadsArguments`, and returns a 32-bit integer; a reader can evaluate it, or read back a compiler's idiom over it, such as a `switch` over a string's hash.
- A call's access to a range of its caller's frame can be restated (`CallEffects::restate_frame`): the range becomes accessed as stated, or untouched, splitting the frame accesses that overlapped it and joining adjacent ones. A promoted stack argument's bytes become the callee's writes, as for one staged as an argument from the start, so the store that staged it is no read of the call; words a caller reads after the call as it left them are untouched.
- Static execution keeps apart what one process launch decides from what holds for every launch. A value carries a mark where it is derived from the launch, and so does a byte of memory, from the launch's own bytes on: an operation's results and stores are marked where a value it uses is, where it reads a marked byte, or where a branch on a marked value decided that its activation runs it, up to the block where that branch's ways meet again (its immediate post-dominator), or up to the return where they never do. The marks cross calls argument by argument (`ParameterBindings::launched`), returns, the values a return hands back by key, the machine registers a call leaves and the lift a continuation enters. The image a run leaves holds no marked byte, and a hand-off's target is withheld where the launch decided it. `StaticFacts::keep_launch_independent` keeps of a run that read its launch the image it leaves and its hand-offs, and drops what it observed value by value.
- **Breaking.** Static execution keeps the numbers a value may be, or the offsets under one root an address may lie at, where paths that held different ones met (`Span`): the hull where they meet once, widened to the function's constants and their neighbours where they would grow again, followed through steps, sums, differences, copies, casts and conversions that keep them, dropped where an operation may wrap at its width, and narrowed by the comparisons a path takes. A value stored whole keeps its span in memory, which a comparison of a value known to equal the store narrows too, and which paths that stored apart keep. A use through a pointer nothing places reads at the offsets its span keeps, within one object, or confirms nothing: a load's every-visit bytes no longer hold for the visits the run could place alone. A store through such a pointer reaches only those offsets and its width past the highest (`Storing`, `Through::storing`, `WriteReach::Between`, `WriteReach::between`), where it reached everything its root, or any root, names. `Address::names_itself`: whether an address is the value an operation that could not compute it defined.
- A transfer to code the run cannot know hands control on, as an exit does (`HandOff`, `HandOffReason`, `StaticFacts::hand_offs`): a computed call or branch to no address the execution could know code at, or to bytes nobody knows (`MemoryRefusal::UnknownCode`). So does a call placing pages the run cannot place (`ModelControl::HandOff`, `HandOffReason::UnplacedMapping`): a `MAP_FIXED` mapping at an address nobody can name or in storage no mapping of the family made, of a length nobody knows over the image's addresses, under a protection nobody knows, or over code the host cannot follow a change of; a release of pages at an address or of a length nobody knows; and a protection change (`LibraryModel::ProtectCode`) over pages at an address nobody can name or one the run only names, of a length nobody knows, or to a protection nobody knows, which may take away or grant the access the code it runs next needs, as a loader maps an interpreter's segments where its file says and protects a segment it mapped. The path ends there, what memory then holds joins the image the run leaves, and the run can complete.
- What a static execution holds at once (`ExecutionUsage::retention`, `Retention`): waiting paths, arrival records, the states, frames, memory pages, page index chunks and cells they hold, each shared part counted once (`Tally`), sampled every `SAMPLE_STEPS` steps.
- A model reads an argument only through tests of its bits where it says so (`CallModel::flag_tests`, `FlagTests`): for each such argument, groups of bits it reads only as whether any is set. A call passing one whose tests the run cannot decide runs the model once for each outcome its known bits leave possible, the argument read as a constant giving the tests those outcomes, every other bit clear; the paths count against `Budget::ExecutionPaths`. An allocator's and a reallocator's flags are read so (`Allocation::flag_tests`, `Reallocation::flag_tests`): whether they zero the block, place it over what is mapped or only where nothing is, or ask for what no model states, with the bits a requirement tests of the same argument. `mmap` with `MAP_FIXED` decided by data the run does not know maps the block both ways; it was a call no model ran.
- A function keeps its phi operand equalities as of its state and of the context they were read under: `guards::KeptPhiEqualities` (`KeptPhiEqualities::of`), so analyses of the function built one after another read them once, without a memory SSA of their own. The context's part an answer can depend on compares as a `ContextKey` (`AnalysisContext::key`): the machine, the image's certified identity, the budget, the disjoint and reserved ranges, and whether calls are modelled; a context of an uncertified image, or of call models read apart from the function, has no key and keeps nothing. `CallModels::of_function_facts` (default `false`) says a host's models are the function's own facts, which its state covers. `testing::stored_then_jumps_fixture`. Over `dash-arm` the host's analyses of one function state read the equalities once: 0.49% fewer instructions.
- A mapping placed at a fixed address replaces the pages there: `AllocationFlags::placing` (`FixedPlacement`: the address operand, the replacing bits such as `MAP_FIXED` and the exclusive bits such as `MAP_FIXED_NOREPLACE`) places the block as fresh pages under the requested protection and returns the address (`ModelCall::replace_pages`, `Memory::replace_pages`): over the image's addresses, or in a live block the same family mapped (a reservation), from its start up to the most it may hold. The pages read zero where the call zeroes them and nothing where they are a file's, and hold nothing written before them: no cell another root names of them, no writer, no launch mark. At an offset nobody knows in such a block, or for a length nobody knows, no byte of the block is known nor what protection holds there (`ModelCall::replace_pages_within`, `InstructionSources::forget_permissions`). An address known to lie off a page, or an exclusive range something is known to be mapped in, fails the call. A release over the image's addresses (`munmap`), or over part of a block the family mapped, unmaps those pages: no bytes to read, no access, the rest of the block live.
- A model states what a call must meet to succeed apart from what it must state to be modeled at all (`Allocation::fails_unless`, `Conditions::miss`): a call known to miss a condition fails as the routine does (`mmap`'s offset off a page, `EINVAL`), and one whose value is unknown takes either of the model's two alternatives.
- Storage without read access: `InstructionPermissions::readable` and `NO_ACCESS`, which `PROT_NONE` and `PAGE_NOACCESS` now decode to. A load the program makes from such storage faults its path (`FindingKind::UnreadableRead`); a model's read is refused (`MemoryRefusal::NotReadable`). An allocation installs every protection other than read-write, not only an executable one.
- `PointsTo::frame_bytes`: the bytes of the frame a value may point at, off
  the entry stack pointer, each of its frame cells' first; `None` where one
  is the frame as one cell or the solve stopped short. A join of two locals'
  addresses, or an address read back from memory, places the bytes it may
  point at without walking the joins that formed it.
- `EscapedFrom::of`: where an address of the frame has left the function by, over its exception-aware control flow, from the instructions that store, pass, return or throw a value that may hold one (`PointsTo::holds_frame_address`). The frame's dead store elimination reads escaped memory as holding no cell of the frame before then: a store overwritten after a call that only updates escaped memory is dead, though the function hands an address of its frame out later.
- **Breaking.** `InstructionRole::StackPointer`: the operation whose result is the stack pointer from there on (a push's, a pop's, a frame's allocation or release, `mov esp, ebp`), and `Machine::red_zone` (`Machine::with_red_zone`): the bytes below the stack pointer the platform keeps. Memory below the stack pointer past the red zone is the platform's to write at any moment, so the frame's dead store elimination releases the function's own cells the stack pointer rises past: the push of MSVC's `push 0x64; pop edi`, read by its pop alone, is removed in a frame whose address escaped to a call. The caller's cells are not released, and a machine stating no red zone releases nothing. The red zone is no rule of execution (`Machine::executes_like`): static execution runs bodies whose machines differ only in it, as a System V function and an `ms_abi` one in one image.
- **Breaking.** `InstructionRole::Argument`: a store that stages a call's stack arguments, whose value the call reading it names among its arguments or staged values. The store lets no address escape of its own: `FrameEscape` judges the value by the call's use of it, as for one passed in a register, so an i386 caller pushing a local's address for a callee that states its accesses and keeps nothing keeps its frame private. An exhaustive match on the role gains an arm.
- `InstructionRole::RegisterConvention`: an operation the machine's register conventions make (a narrower write widened into its register: x86-64's 32-bit writes, AArch64's `W` registers, MIPS64's and RV64's words; a register pair's or a returned record's parts joined into their value, or split from it), which states nothing of its values' signs.
- **Breaking.** `Target::static_access_runs_initializer`, required: whether reaching a static field may run its type's initializer, which a CIL or JVM field's first access may and a script's global (an NSIS `$0`, a PascalScript variable) never does. `SsaOp::static_field` and `SsaOp::runs_initializer` read it per operation: such an access may throw (a CIL `ldsflda` now does, and is kept when unused) and is a `ReadWrite` of unknown memory, since an initializer is code that may write what a call may; any other static access only reads or writes its field, faults on nothing, and throws nothing. `analysis::Initializers` says which accesses of a function may run one, an access that follows another of the same field on every way to it finding it run, and memory SSA classifies those as `MemoryOp::Initializing`: a barrier, after which the field holds what the access read or wrote, so `t1 = B.x; _ = A.y; t2 = B.x` reads `B.x` twice while `t1 = B.x; t2 = B.x` reads it once. The evaluator tracks the initializers a path ran, through checkpoints and rollback. `analysis::everyway::EveryWay` is the must-analysis both `Initializers` and `FaultlessReads` use. `SsaOp::similarity_class` is no longer `const`. `testing::MOCK_FIELDS_INITIALIZED` names the mock's managed fields; every other mock field is a global.
- `heap::HeapBytes`: what a value keeps alive on the heap beyond its own size, each buffer at its capacity and an `Arc`'s shared payload counted by none of its holders, for a host to weigh what it keeps against a budget. Implemented for the std containers, for every analyssa type a host's instruction rows reach (`CallEffects` and its parts where the target's `FieldRef` states its heap, `VectorConst`, `NativeInstructionMetadata`, the scalable vector shapes), and, through `heap_free!`, for plain `Copy` data.
- **Breaking.** `ReturnTransfer::stack`: the stack pointer a return through a word on the stack reads its address at.
- **Breaking.** `Machine::flags` (`FlagConventions`, `Machine::with_flag_conventions`): what the target's flags mean where architectures disagree, read by static execution as `fold_result_flag_reads` reads them. `FlagConventions::stated_word`: the bits of the flags value an operation defines, each flag it states from its operands and result known where what is known of them settles it. `FlagConventions` and `SubtractionCarry` derive `Hash`.
- **Breaking.** `MemoryRefusal::NotExecutable` and `FindingKind::UnexecutableFetch`: a host reports code a transfer reaches in storage the path leaves without execute permission, and static execution faults that path there (raising into a handler where one may receive it) instead of ending the run, as a jump into memory a failed protection change never made executable does.
- An allocator model whose call installs an executable protection (`mmap` with `PROT_EXEC`, `VirtualAlloc` with `PAGE_EXECUTE_READWRITE`) makes its block and installs the protection over the bytes it holds, as a protection change does, where it was unmodeled.
- A root's stack objects (`ExecutionHost::object_extents`) are asked for only where the root function's frame lies: above every live callee's entry on its stack and while the root's activation runs the root's body. A callee reading up through the stack (UPX's second stage copying the process's arguments) was judged against the root's saves and found past an extent.
- `CodeMemory::allocation_size`: the bytes a live allocation is known to hold on every path, the extent a host may fetch the code a program wrote into it from.
- `ExecutionHost::launch` (`Launch`, `LaunchCell`, `Launched`): the process launch a root begins in, the argument count, vectors and strings a host states above the entry stack pointer for one launch of the many a program may be started with. A run that reads any of it holds for that launch alone (`StaticFacts::with_launch_read`, `StaticFacts::launch_read`), and an address into it is never null. Only the run's own reads count: a load, a model's read, a string scan, a copy's source and a fetch of code (`Memory::note_read`); a join of two paths' memories or a publication's walk over the cells reads nothing of it.
- `Target::call_stack_input` and `CallData::handed`, `CallData::handed_inputs`: the implicit input a host gives a call to carry the stack pointer it is made with is a stack position, not a value the callee is handed. The call escape set, points-to (for calls it does not model and calls that state their effects) and binding-time demand read a call's handed values only.
- `SsaEditReport::variables`: where an edit session's repair moved the ids held when it began, as `ConstructionReport::variables` reports for construction; the function's `variable_remap` composes it. `VariableRemap::remap_ids` carries a set or worklist of held ids the way `remap_keys` carries a table. `SsaEditor::set_exceptional_phi_operand` and `SsaEditor::note_substitution` let a session finish a rewrite before its repair renumbers.
- `SsaFunction::note_substitution` first joins a phi survivor's facts from its operands, as every repair leaves them: a phi an edit session just placed absorbed the replaced value's storage as its own before any join and kept it.
- Fixed: callers acting after an edit session on ids taken before it. The release of execution operands walked a removed save's reads under their old ids (and could remove dead code nothing released reached), isolating exceptional operands rewrote phis by position and id after the repair, and phi narrowing and the joining of reshaped phis noted substitutions after it, folding facts into whichever values took the ids.
- Construction retires the read placeholders it answers away (`SsaFunction::is_retired`): compaction removes one nothing reads, where it used to keep it as an entry value the caller supplied, so a function no longer carries orphan entry values per register its blocks read before writing.
- A register held under no stated layout still reads as the integer constant it holds, at the constant's own width and signedness (`register::read`): a callee returning a pointer-width word it read untyped handed its caller an unknown result.
- **Breaking.** `SsaOp::CallClobber::callee_defined`: whether the registers a call leaves hold what its callee left, which the program may read (a call from code that follows no convention), rather than what a convention leaves undefined. `SsaOp::defines_undefined` answers only for the latter, so dead-code elimination no longer gives a callee's kept register another path's value at a join.
#### Budgets, interrupts and unfinished answers

- **Breaking.** New `Budget` entries, each a work budget a host states and an
  exhausted run reports, where most were a constant of their own, a recursion
  depth or no bound at all:
  - Points-to and memory: `Budget::ObjectCells` (4096), the bytes of one object
    the points-to cells name apart, past which the object is one cell
    (`PointsTo::coarsened` and `MemorySsa::coarsened` say which object was, and
    the memory pass reports it); `Budget::ReachChoices` (16),
    `Budget::ReachSealedCells` (256), `Budget::ReachOrigins` (4096) and
    `Budget::ReachSteps` (8 per value of the function, and one value's worth
    more): the constants an index may be, the read-only cells a load's address
    may be at, the places one address may resolve to, and the resolutions one
    question of where an address points may make.
  - Parameters: `Budget::StackArgumentWords` (256), the stack words one
    function's parameters hold below the highest it reads and do not read: a
    read at a hostile offset made every word below it a parameter.
  - Member paths: `Budget::MemberPathVisits` (4096) and
    `Budget::MemberPathDepth` (24), the candidates one search for the member
    an access lands in examines and the nested layouts it descends through,
    which were constants of the host's and ran out silently.
  - Bits and expressions: `Budget::KnownBitsQuestions` (1024) and
    `Budget::BitReads` (1024), the questions one fold of partly known bits
    answers and the values one read of known bits or bit origins reads behind
    the value asked about, each a depth of 16 definitions before, which a pass
    asking of every operation could not see run out; `Budget::FlagCompositions`
    (64) and `Budget::ResultFlagRounds` (64), the compositions one flag read is
    followed through and the rounds of the rewrite of flag reads to the
    expressions that state them; `Budget::DoublewordTerms` (256) and
    `Budget::DoublewordSums` (64), the terms one sum in halves is read as and
    the sums in halves one fold reads nested in its operands;
    `Budget::ReshapeTraces` (48), the values one trace of reshapes follows;
    `Budget::SelectDepth` (8), the negations, nested selects and levels of
    operands a select's fold looks through; `Budget::SymbolicNodes` (4096), the
    nodes one symbolic expression an evaluator builds may hold.
  - Control flow: `Budget::UnthreadChoices` (16), `Budget::UnthreadWayBlocks`
    (8) and `Budget::UnthreadCarriedSteps` (64), the ways unthreading binds the
    phis no test reads, the blocks of a way it reads and the values one question
    of what a way carries reads, the pass reporting what each refused;
    `Budget::ThreadPathLinks` (32), the links one jump-threading path is
    followed through; `Budget::StructureRecoveries` (4096), the whole recoveries
    one structuring search may make, past which it keeps the best recovery it
    made, which is as total as any; `Budget::StructureContinuations` (256), the
    loop convergences one structuring keeps for its later recoveries, past
    which the one asked for least recently is built again when next asked for;
    `Budget::StructureFactBlocks` (131072), the blocks of the graphs whose
    dominance, post-dominance and loops one structuring keeps for its later
    recoveries, past which the graphs asked for least recently have them built
    again.
  - Fixpoints: `Budget::SparseDenseVisits` (64 per block) and
    `Budget::DataflowVisits` (4096 per block), the visits a sparse/dense and a
    dense dataflow fixpoint may make per block of their function, and one
    block's worth more; `Budget::DiscoveryRounds` (8), the discovery rounds over
    one image; `Budget::BindingRounds` (8), the rounds of an interprocedural
    proof over one sample's call graph; `Budget::InterfaceRounds` (256), the
    rounds of the fixpoints settling one sample's call interfaces.
  - Events: `Budget::RetainedEvents`, the events an `EventLog` keeps.
- `Unfinished` (`Exhausted`, `Interrupted`): why a bounded analysis gave no
  answer, the budget it ran out of or the host's interrupt.
  `PointsTo::unfinished`, `PointsTo::interrupted`, `MemorySsa::unfinished`,
  `MemorySsa::interrupted`, `Dependencies::unfinished`,
  `BindingTimes::interrupted`, `IndexBounds::unfinished`,
  `FaultlessReads::unfinished`, `Gathered::unfinished` and
  `TaintStats::interrupted` say it of a points-to solve, a memory SSA build, the
  dependencies over it, the binding times, the value ranges an index is bounded
  by, the liveness webs are gathered by (gathered then as though every value
  were live everywhere) and taint propagation. **Breaking.**
  `DependencyRefusal::Interrupted`: the interrupt stopped the memory analysis a
  dependency request reads.
- `Probe`: an interrupt as an analysis holds it, the host's or none, `Copy` so a
  context, a recovery's options and a fixpoint's rounds hold the one probe
  alike; `Probe::interrupted_at` asks it every `Probe::STEPS` steps of a loop.
  `AnalysisContext::probe` gives the context's interrupt as a probe and
  `AnalysisContext::rounds` a loop's rounds out of its budget that ask it
  between rounds; `Rounds::asking` and `Rounds::interrupted` build rounds that
  ask a probe before each round and say whether it stopped them, which is no
  exhaustion.
- `Allowance`: what one run of an analysis may spend of each budget and the
  demands it turned away, each budget recorded once at the greatest demand, for
  a walk that only reads its function to record a refusal.
- `SymbolicEvaluator::with_budget` and `SymbolicEvaluator::exhausted`: the
  budget the evaluator builds expressions within, and where an expression ran
  out of it and became an opaque variable.
- **Breaking.** `StructureOptions::budget` and `StructureOptions::interrupt` (a
  `Probe`): the work budget bounding structuring's search and the interrupt it
  asks before each whole recovery; `StructureOptions::bare` gives the default
  budget and no interrupt. **Breaking.** `StructureMetrics::recoveries`,
  `StructureMetrics::exhausted` and `StructureMetrics::interrupted`: the whole
  recoveries the search made, the budget it ran out of, and whether the
  interrupt stopped it.
- `Released`: what `SsaFunction::release_execution_operands` removed with the
  operands, and the budgets the analyses the removals were judged by ran out of.
- `LivenessResult::all`: every variable live, the answer of a liveness that
  knows nothing.

#### Function state and kept analyses

- `SsaFunction::state`, `FunctionState` and `Stamp`: every mutable part of a
  function carries the stamp of the write that last changed it, unique among all
  writes, and the state is the stamps of its parts. Equal states are one state
  of the function; a restore from a snapshot brings the snapshot's state back
  with its contents.
- `AnalysisStore` (`ir::store`): every analysis a function keeps between
  questions lives in one store the function and its copies share
  (`SsaFunction::analyses`). An analysis is a marker type implementing
  `Analysis`: what it keeps (one answer, or a table filled question by
  question), what else its answers depend on (its key), and which parts of the
  function it reads (`Analysis::READS`, a `PartSet` of `Part`s); its answers
  are kept under the stamps of those parts (`FunctionState::read`, `ReadState`)
  and its key. A large answer a reader uses for a while is shared, not owned
  (`AnalysisStore::shared`): a reader that asks again over a while holds it
  (`Held`), the store shares it while some holder does
  (`AnalysisStore::share`), and the holder that lets it go last takes the
  store's entry of it with it, so nothing of it stays in the function.
  `AnalysisStore::find` looks an answer up keeping nothing where none is.
  `SsaFunction::release_analyses` lets go of every analysis a function keeps,
  for a host handing the function on. Kept so far:
  - the addresses a function's values were normalized to and the scaled indices
    its terms were read as (`AddressWalk::normalize`,
    `AddressWalk::scaled_index`), so a walk asked of every instruction reads
    each definition once;
  - the bits known of a value from its function's own definitions
    (`KnownBits::of`), each value read once whatever asks;
  - the value underneath a value's bit-keeping conversions, its copies and
    same-width integer conversions, and its copies and every integer conversion
    (`SsaFunction::symbol_of`, `SsaFunction::peeled`,
    `SsaFunction::unconverted`), each chain read once while the function stands;
  - the anchors of a function's frame, by entry stack pointer and pointer width
    (`FrameAnchors::kept`), and its entry points (`FunctionRoots::kept`), found
    once while the function stands, whichever pass, location or call asks;
  - the edges between its blocks, which every `SsaCfg` of a state reads, the
    relation with the transfers a throw makes kept apart only where a throw
    makes one, and its dominator tree over them (`SsaCfg::dominators`), each
    worked out once per state whichever pass asks, while a run over the
    function is open: `AnalysisStore::run` opens one (`Run`), a pipeline run
    of `FunctionPipeline::run` included, and an analysis kept during runs
    only (`Analysis::DURING_RUNS`) is let go when the last one ends, so a
    function waiting for its next run keeps none of it. They, and its entry
    points, read the function's blocks and exception handlers alone
    (`PartSet::CONTROL_FLOW`), so a write to anything else keeps them;
  - its phi operand equalities (`KeptPhiEqualities::of`), its solved points-to
    relations (`SolvedPointsTo::solve`), and its refutations
    (`SsaFunction::refutation`, `SsaFunction::record_refutation`), which its
    copies share.
- A function's points-to relation, definitions and uses, value ranges and
  memory SSA are shared under the state of the function and the key of the
  context they were found under (`PointsToOf`, `DefUseOf`, `RangesOf`,
  `MemorySsaOf`), whichever pass or handle asks. Each `of` takes the reader's
  holder, without which a built answer is shared with no one:
  `PassEnv::memory_ssa`, `PassEnv::def_use`, `PassEnv::def_use_with_ops` and
  `RangeFacts::get` hold the latest for the passes after,
  `FunctionAnalyses::under` opens a handle that does the same, and a handle
  opened with `FunctionAnalyses::new` holds them itself while it stands. A pass environment over a context with no
  key of its own keeps its answers under one no other context has
  (`ContextKey::unique`).
  `Definitions::over` reads the guard facts' definitions from an index another
  reader shares.
- `SsaFunction::update_facts`: updates the host's facts with a closure that says
  whether it changed them, so recording what they already keep is no change of
  the function.

#### Edit sessions, passes and pipelines

- `PassEnv::edit`: the one way a pass runs an edit session. What the pass
  records while the session runs waits until the session is kept, and a refused
  session is undone with its events, its refusal returned for the pass to record
  as declined (`EventKind::EditDeclined`, `PassEnv::declined`), so a refusal
  never reads as a pass that found nothing. `PassEnv::settle` answers a refused
  session with a fallback once the refusal is recorded.
- `GroupOutcome::of`: how a guarded run ended, with its error where it returned
  one; a panic or a verifier rejection is logged as it restores the function.
  `scheduling::GROUP_VERIFY_LEVEL`: the level a pipeline verifies a changed
  group at unless its spec states another (`VerifyLevel::Standard`).
- `PipelineReport::rounds_changed_by_both`: the rounds in which two passes both
  rewrote the function, so a pair of opposite passes going round shows before
  the round cap is spent.
- `EventLog::within`, a log keeping what a budget allows, and
  `EventLog::exhaustion`, the exhaustion once an event was not kept.
  `EventCounts`, every event recorded by kind, with `EventCounts::since`, what
  was recorded after an earlier count; `EventLog::counts`; `EventKind::ALL` and
  `EventKind::index`.
- `VolatileRegionsPass` and `VolatileRegions` (`passes::volatility`): the
  address ranges a host declares volatile (an object its debug information
  declares `volatile`), and a pass marking every access whose constant address
  lands in one volatile, so the memory pass keeps the reloads and stores the
  binary performs. Not in a preset: the regions are the host's.
- `InductionRebasePass` (`passes::rebase`), in the normalization preset's loop
  group: a loop counter every use of which adds one constant, indexes an address
  constant, or is tested for equality with a constant is rebased by that
  constant, so each use reads it as itself (aarch64's `j` from 1 with `buf + j -
  1` is `i` from 0 with `buf + i`). `EventKind::InductionRebased` records each
  rebase.
- `analysis::decide`, public: `taken_target_known`, `decide_operands`,
  `decide_comparison`, `flag_holds`, `ranges_overlap`, `Known` and `IntShape`,
  deciding a terminator or a comparison from what is proved of the values it
  reads. The range fixpoint, jump threading and conditional constant propagation
  all decide through it.
- `Cycles`: the cycle each block lies on (its strongly connected component,
  where that holds a cycle), and `Cycles::leaves_past`, the one notion of an
  edge leaving a loop past a test, which jump threading asks of an edge it would
  make and duplicate merging of an edge it finds.

#### SSA, liveness and the IR

- The SSA construction every construction of the crate runs on, for a pass
  that puts its own variables into SSA form, in `ir::function`: `Graph`
  (dominance over every edge as a forest rooted at each place control enters,
  the entry's tree (`Graph::entry_dominators`), placement, which the host's
  interrupt stops, and liveness), `Visitor` (the caller's side of the one
  walk, which it may stop), `Scope` (what each key holds there, and the names
  bound to it), `Asked`, `Walked` and `Operand`.
- `Adjacency::predecessors_of`: the predecessor relation of any graph, its
  edges read once. The dominator tree, the convergence of structuring's walks,
  the sparse-dense solver's schedule and the rename groups' liveness build
  their predecessors through it, or through `Adjacency::inverse`, and
  frame-cell liveness reads the CFG's own, where each inverted its successors
  by hand.

- `dataflow::propagation`: conditional propagation, the sparse fixpoint that
  finds which edges of a function run together with what its values are on
  them. `Flow` runs it and holds what it found of the flow, and a `Domain`
  states the lattice and its transfer; `Cause` and `Revision` say why a value
  is computed again. Constant propagation and the range analysis are its two
  domains, so they decide the flow alike: a newly reached block's phis before
  its definitions, a conditional terminator by `decide::taken_target_known`
  once the values it reads are computed, a protected block's handlers whatever
  its terminator, and a flag test again whenever the result that set its flags
  moves.

- `SsaOp::format_source_mut`: the operand naming a format an operation does
  not state, to restate it, the mutable twin of `SsaOp::format_source`.

- **Breaking.** `liveness::GroupAccesses`: where one rename group is read
  before it is written, written, and needed at a block's end, by block, and
  `GroupAccesses::live_in`, the blocks it is live into, exact: a block that
  writes a group and then reads it reads its own write. `liveness::Liveness`:
  every group's accesses and the blocks each is live into, and
  `Liveness::through_throws`, which makes a group live into a handler live
  into each block that throws to it, solving again only the groups each round
  grows. Each reads the blocks' predecessors as an `Adjacency`.
  `PhiPlacementConfig::defs` and `PhiPlacementConfig::live_in` hold each
  group's blocks (`BTreeSet<usize>`), where each was a bit per block.
- **Breaking.** `DominanceFrontiers`: each node's dominance frontier, ascending,
  as large as the frontiers are (`of`, `contains`, `node_count`, `from_rows`).
  `compute_dominance_frontiers` returns it, and
  `PhiPlacementConfig::dominance_frontiers` holds one, where each was a bit per
  node for every node.
- **Breaking.** `VerifierError::PhiWidthMismatch`: a phi taking an operand whose
  declared width differs from its result's, which every width-sensitive reader
  would read as one or the other.
- `Target::admits_copy` and `Target::copy_keeps_bits`: which copies a target's
  code states as `SsaOp::Copy`, every one by default, and whether a copy keeps a
  value's bits as they are (one width and one vector shape, or a type not
  inferred yet); the verifier reports a copy its target converts
  (`VerifierError::InvalidConversion`).
- `BinaryOpKind::op` and `UnaryOpKind::op`: the operation of a kind, with a
  flags output where `has_flags_form` says the kind has one, the one table from
  a kind to its operation; `SsaBlockBuilder::binary_op`, `binary_op_with_flags`,
  `unary_op` and `unary_op_with_flags` build through it.
- Operation queries: `SsaOp::sets_read_flags`, whether an operation sets flags
  something reads, the one test the passes that rebuild an operation without its
  flags ask; `SsaOp::integer_operands`, the operands an operation takes only as
  integers (a product's factors, a quotient's dividend and divisor, a shift's
  value and count, a bit operation's source, a switch's selector; an addition, a
  subtraction and a mask, which address arithmetic computes with, take none);
  `SsaOp::visit_types_mut` and `SsaOp::visit_fields_mut`, every type an
  operation states and every field reference it holds, each mutably and
  exhaustive over the variants as `visit_operands_mut` is, so a host restating
  one record as another rewrites every one a function names;
  `NumericOp::comparison`, the relation a comparison tests and whether it
  compares unsigned; `VectorUnaryKind::crosses_lanes`, whether a lane of the
  result reads other lanes of the operand.
- Function queries: `SsaFunction::source_chain`, the values one value is
  computed from through the operands a caller's step names, bounded by the
  function's variable count where copies go round;
  `SsaFunction::conversion_chain`, a value and each value it was converted from,
  nearest first; `SsaFunction::body_definitions`, the values an instruction or a
  phi of the body defines, every other value read being an input;
  `SsaFunction::shares_regions`, whether two blocks lie in exactly the same
  parts of every exception clause; `SsaFunction::leaves_by_computed_transfer`
  and `SsaFunction::terminal_direct_calls`, whether a function leaves by an
  unresolved indirect branch or a tail call through a pointer, and the direct
  calls its paths end at; `SsaFunction::misplaced_definitions` and
  `misplaced_definition` (`MisplacedDefinition`), each value whose recorded
  definition site names another place than where it is defined, which the
  standard verifier checks report (**Breaking.**
  `VerifierError::MisplacedDefinitionSite`).
- `JoinedValues` and `JoinDirection`: the values a function's phis and copies
  join whole, with the joins a caller adds and the phi operands it leaves out; a
  walk follows them into what a value becomes or both ways, entering only the
  values the caller admits.
- `JoinedValues::join_group`: values a caller joins as one group, each
  reaching every other, so a walk that refuses one of them still joins the
  rest; joined in pairs through one member, they split wherever the walk
  refuses that member.
- `SsaFunction::renumber_values`: numbers a function's values in the order a
  key puts their variables in, the same program under other ids, recorded as a
  compaction's renumbering is (`SsaFunction::variable_remap`), so a host can
  ask again after it whether an analysis's answer hangs on how its values
  happen to be numbered.
- `DefUseIndex::last_read_in_block`: the last instruction of a block that reads
  a value, phi operands aside, found by searching the value's uses in their
  order, which `DefUseIndex::uses_of` now states.
- `DominatedRegions`: regions of a dominator tree, each the nodes one node
  dominates, each with a value; a node's value, the first region's given that
  holds it, is found by a search however many regions there are and however deep
  they nest.
- `SsaEditor::replace_uses_past`: replaces a value's uses past each of several
  blocks, each with its own value, the first given deciding a use two hold,
  walking the value's uses once for all of them.
- `VarMap::get_or_insert_with`: a variable's entry, made on the first ask; the
  verifier's and the instruction definition sites' tables are `VarMap`s, the one
  variable-indexed table.
- `SsaBlock::find_phi_defining_mut` and `SsaBlock::phi_position`: the first phi
  node defining a value, to change, and its position.
- `analysis::exceptional_shares`: the values each phi a throw reaches must share
  with its result, as `Gathering::must_share` takes them: no copy runs on an
  exceptional edge, so the handler reads the place the protected code wrote.
- `Runs`: the coordinates of an ordered space some half-open runs cover, held as
  the fewest runs that cover them (overlapping and touching runs merge, so equal
  coverage compares equal), with `insert`, `remove`, `contains`, `overlaps`,
  `intersection`, iteration in order and `onward` from a coordinate. A
  coordinate may lead with its space, a tuple whose runs of different spaces
  never merge. Static execution's written, never-written, changed-image and
  unknown-contents ranges all hold their runs in it.

#### Structuring

- `structure::Nesting`: the loops and `switch`es open at a point of a region
  tree, and whether a transfer the tree names is written bare or as a `goto`,
  and to where (`Nesting::jump`): the one answer `Region::jumps` and a printer
  walking the tree read, so the labels a tree needs and the transfers printed
  cannot disagree.
- `Region::rebuilt`: a region tree rebuilt from the bottom up, each part before
  the region holding it, at any depth.
- `Region::head`, the block control enters a region at, and `Region::leaves`,
  whether control never runs past a region's end, given which blocks end the
  function and whether a `continue` counts as leaving.
- `Structured::sink_into_arms`: the code between a conditional and the block
  one of its arms jumps to goes into the other arm, where that arm leaves on
  every path and some by the goto: `if (c) { a; goto L; } b; L:` is
  `if (c) a; else b; L:`. Code a jump lands in stays where it is.
- `FoldPolicy::renders_copies_in_predecessors`: a host that renders the copy
  feeding each phi operand in its predecessor, ahead of the terminator, says so,
  and a load, or a value the machine supplies, whose one use is that copy folds
  into it as into any row it reaches: `x = *p == 0x25 ? p + 1 : p` rather than a
  load row and its copy. The default keeps every such value's row.
- `FoldPolicy::folds_into_copy`: whether a pure computation whose one use
  is a phi copy rendered in another block folds into it, asked with the value,
  the phi's result and the copy's block.
  A host keeping computations out of the blocks it made for edges' copies says
  no there, and the value keeps its row and can share the phi's variable,
  rather than moving past the branch onto one way out. The default follows
  `FoldPolicy::folds_across_blocks`.

#### Bits, constants and operations

- `convert::peel_equality` and the algebraic rule over it: an equality with a constant reads what the steps the constant takes back started from - `x + c == k` is `x == k - c`, a difference and an exclusive or likewise, through a truncation to the width compared, down to the narrower value an extension widened (`(int32_t)((zext64(b) ^ 1) + 2) == 2` is `b == 1`); the walk goes back past a value only where `sole` says the equality's chain alone reads it, so every step taken back dies (`g = g - 1; if (g != 0)` keeps its test).
- Structure recovery resumes a loop past an enclosing loop only where its header leaves and no way out goes round that loop: whether a loop's header tests or jumps to a block that does, it is recovered one way (`which`'s `tilde_find_suffix` returns from its inner scan with no goto in either shape).
- `SsaBlock::passed_on_every_way`: the host blocks every way out of a block runs through with nothing of them left to execute, a return's included; `SsaBlock::passed_on` is built on it.
- `ConcreteStepper::evaluate_phis` and `SymbolicEvaluator::evaluate_phis` with no predecessor known reads a phi whose every operand is one constant as that constant, whichever edge entered: two cases of a flattened dispatcher setting one state join it as a phi of two copies of one constant, which threading now reads on the back edge carrying it.
- An equality of a choice between two different constants with a constant is the choice's condition or its negation (`(c ? 1 : 0) != 0` is `c`), a branch on it a branch on the condition.
- **Breaking.** `SsaExceptionHandler::guards_itself`: whether the handler may be code the clause itself protects, so that a throw there is the clause's again. ART lets a try item cover its own handler (d8 and javac emit that for every `synchronized` block), and an MSVC x64 continuation lies in the range that still guards the code after it. `SsaExceptionHandler::layout` refuses a Protected and Handler overlap only when it is not set; it read `Target::handler_resumes_protected` for that, which now states only how static execution enters a resumption. A clause literal adds `guards_itself: false`.
- A three-way comparison tested against a constant is the relation of its operands the test gives: the JVM's `lcmp`, `fcmpl` and `fcmpg` and Dalvik's `cmp-long`, `cmpl-float` and `cmpg-double`, lifted as `a < b ? -1 : a > b ? 1 : 0`, read `cmp(a, b) < 0` as `a < b`. For floats the test includes a NaN where the instruction's value for it passes the test, as the unordered-or relation: `fcmpl(a, b) <= 0` is `!(a > b)`. A branch on the test branches on the relation; a value of it is the comparison, or the negation of a condition the choice already has.
- The known bits of an operation reading one value in both operands: `x ^ x` and `x - x` are zero, and `x + x` is `x << 1`, so `2 * x + 1` is known odd.
- `SsaOp::drop_flags`: removes the flags an operation defines beside its
  value, which it computes as well without them.
- `EventKind::OutputRemoved`: an output nothing read was removed from an
  instruction that stays.
- `SsaEffects::is_atomic` and `SsaEffects::is_ordered`: whether an access is
  atomic, and whether it is an event in the order of the function's effects
  (volatile or atomic), which another access may not be moved across.
- `IntegerBits::added` and `IntegerBits::subtracted`: the bits known of a sum
  with a carry in and of a difference, wrapping at the width, a bit known where
  both operands and the carry into it are.
- `FlagCondition::holds_when_set` and `FlagCondition::holds_in_word`: whether a
  condition holds on its bit set, and whether it holds of a flags word in
  `FlagsMask`'s layout whose tested bit is known.
- `VectorBinaryKind::RecipStepFused`, `RsqrtStepFused`, `RecipStepStandard` and
  `RsqrtStepStandard`: Arm's reciprocal and reciprocal square-root steps,
  AArch64's fused `frecps`/`frsqrts` (`FPRecipStepFused`, `FPRSqrtStepFused`:
  the first operand negated, rounded once, an infinity times a zero exactly 2.0
  or 1.5) and AArch32's `vrecps`/`vrsqrts` under the standard FPSCR
  (`FPRecipStep`, `FPRSqrtStep`: the product rounded first, to nearest,
  subnormals zero, the default NaN), each folded as Arm states it
  (`FloatBits::arm_step_fused`, `FloatBits::arm_step_standard`). The 3DNow!
  steps `ReciprocalIter1` and `ReciprocalSqrtIter1` are AMD's fixed-point
  intermediates and fold nothing.
- `FloatDotRule::RoundToOdd`: AArch32's `vdot.bf16` under Arm's standard
  bfloat16 arithmetic (`BFMulH`, `FPAdd_BF16` under the standard FPCR), each
  product and sum rounded to odd and flushed whatever the program's controls
  say, raising nothing; it folds where its results are finite.
  `FloatDotRule::Fpcr` names AArch64's and SVE's `bfdot` only.
- `FloatBits::exponent`: x86's `vgetexp`, `floor(log2(|x|))` exact, with Intel's
  special cases. The lane kernel folds `VectorUnaryKind::GetExponent` with it.
- x87 packed decimal: **Breaking.** `Kernel::DecimalToFloat` and
  `Kernel::FloatToDecimal`, an x87 packed-decimal integer's ten bytes read as
  the extended float they hold (`fbld`), and a float written as one, rounded
  toward zero, or as the packed-decimal indefinite with invalid raised where it
  has none (`fbstp` after its round); `Kernel::fixed_float_format` states the
  float a whole-value kernel computes in, which `Computation::is_valid`
  requires. **Breaking.** `RaisingArithmetic::ToDecimal`: the conversion raises
  invalid for a NaN, an infinity or a magnitude of `10^18` or more, and inexact
  where truncation drops a fraction. `FloatBits::from_packed_decimal`,
  `FloatBits::packed_decimal` and `FloatBits::PACKED_DECIMAL_INDEFINITE`: the
  conversions both ways, exact.

#### Memory, aliasing and calls

- `FunctionFacts::stack_arguments` (`StackArguments`, none by default): the
  stack a host states the function's callers pass its arguments in, which
  the function owns while it runs. While no address of the frame leaves the
  function, memory SSA keeps those cells as private as the frame's: escaped
  memory and an access through a value no frame address derives touch none
  of them, so a call that states it reaches escaped memory leaves a
  parameter's slot holding what the function stored there. The frame's dead
  store elimination counts them the function's, not the caller's: no caller
  reads its callee's parameters back, so a store into one is dead where only
  the function's leaving follows it. A tail call reads them (a `Frame` read
  measured from entry): its callee is passed them where the function was.
  A read of them cannot fault (`Faultless::Frame`). Frame cell promotion
  answers what such a cell was entered with by the parameter: a load of it
  that comes before every read of that value, else one it makes at the top
  of the entry block (`CellPromotion::entries`, `PromotedEntry`,
  `Reaching::Entry`), so MSVC's loop counter kept in a parameter's slot is
  the loop's phi of the parameter and its increment.
  `FrameAnchors::always_within`: whether an access lies within an extent off
  the entry stack pointer wherever its anchor lies.
- Index ranges set accesses apart. `IndirectLocation::span_within` gives the
  bits an access may touch when its index holds a range, and
  `IndirectLocation::disjoint_within` says whether two accesses, each index in
  its own range, share no byte. **Breaking.** `MemorySsa::build_with_cfg` and
  `MemorySsaOf::of` take the function's value ranges as a closure,
  asked only where an access goes through an index: a store reaches only the
  cells its index can carry it to, the index's range at the store under the
  guards it lies under, against what holds of the other cell's index
  everywhere. `MemorySsa::index_bound` gives that range, `MemorySsa::redefines`
  whether an instruction gives a location a new version,
  `MemorySsa::definition_sites` where each of a location's versions starts,
  and
  `FrameAnchors::span` the frame bytes an indexed access may touch.
- The memory pass answers a load of a frame cell across the merges it reads
  through, where every version reaching that load is a store of exactly the
  cell: a counter `-O0` keeps in the frame becomes its loop's phi, and the
  `pop eax` several paths' `push -3` and `push -2` share becomes a phi of what
  they pushed. A cell is judged by what reaches its loads, so a call writing
  the cell where no load reads what it wrote, or an address of the frame that
  left the function and that nothing writes through, no longer keeps it in
  memory; one load something else may reach keeps every load of the cell. A store through a bounded index into the frame
  that nothing reads afterwards is dead.
- `SsaFunction::agreed_type`: the one type two values merged into one
  variable have, where they agree; integers of one width agree whatever sign
  they spell. `SsaFunction::settle_phi_types` reads it.
- `Reaches`: one function's reaches and the origins of its addresses, resolved
  as asked (`Reaches::origins`, `Reaches::for_each`), with the budgets the
  resolutions ran out of (`Reaches::exhausted`). A resolution follows a chain of
  any length on a stack of its own and resolves each value once while the access
  asking is in one block; only a loop of values that is no walk is resolved
  again for each way into it.
- `FaultlessReads` and `Faultless`: which loads of a function no execution can
  fault on, and why: a read of its frame or of the caller's word at its entry,
  of the first word of a symbol the loader binds, of a cell the image maps, or
  of a cell an access before it made on every way to it with no call, unmodelled
  operation or fence between. The memory pass removes such a load nothing reads,
  and the moot-test pass takes it as a value, from this one rule; every other
  load is an effect to both, as to dead-code elimination.
- `CallEffects::reaches`, `PointerReach`, `CallEffects::with_reach`,
  `CallEffects::with_reaches` and `CallEffects::reach_of`: how far a call
  reaches through each pointer argument, as a declaration bounds it, a fact of
  the argument beside memory nobody described as well as beside a list of it.
  The reaches are kept sorted, each once, so equal facts stated in another order
  are equal effects; `CallEffects::moved` carries them with the arguments, and
  `PointeeExtent::moved` gives an extent once the call's arguments move,
  unbounded where the argument counting it is no longer passed.
- **Breaking.** `PointeeExtent::InArgument` is `{ index, element_bytes }`: a
  count of elements, each as wide as it states, so `fgets`' buffer reaches its
  count of `char`s and `poll`'s `fds` its count of records; `at_call` gives the
  count times the width. `PointeeExtent::Object { bytes }`: one object of a
  record a declaration lays out, apart from a count of bytes.
- `CallEffects::changes_observed_memory`: whether a call may change memory a
  read after it observes, every write but of the caller's frame bytes the callee
  owns (`CallLocation::Frame` written), which hold nothing of the caller's once
  it returns. A read of memory moves across such a call unchanged.
- `FrameAnchors::reach`: the bytes an access may touch in the frame, an access
  of no stated width reaching from its offset up.
- `analysis::handed`: what a function does with the pointers it is handed
  (`handed`, `Handed`, `Reach`), from the calls it makes (`CallUses`,
  `StatedCalls`): whether it keeps any of them, past its return or in a result,
  and how it reaches through each and through the pointers read through it (a
  `va_list`'s variadic arguments), from where each points up.
- `LibraryModel::captures`: what a call to a modelled routine may keep of the
  pointers it is handed past the call. A copy, a fill and a string copy keep
  nothing, the destination they return included; a data writer keeps what its
  producer states, and anything where nothing states it.
  `LibraryModel::result_into` and `LibraryModel::elements`: the argument a
  modelled routine's result points into, and how a data writer handed a
  `va_list` it keeps nothing of reaches the arguments the list holds.
- `SsaFunction::stack_pointer_values`: the values formed from the stack
  pointer a function is entered with: it, a phi with one among its operands,
  and an operation computing from its operands alone that reads one (`sp - n`,
  a copy, the pointer stepped along a loop). A value read from memory or
  handed back by a call is none, whatever address it holds.
- **Breaking.** `Shift::Allocating`, a new variant: a move by an amount nothing
  bounds of a value formed from the function's own stack pointer. Points-to
  places the entry stack pointer moved so (`sub sp, sp, x0`) in the function's
  own frame, as stack it allocates as it runs; an address of the caller's
  first byte read from memory or handed back by a call and moved by an
  unknown amount (`Shift::Unknown`) stays in the caller's bytes and no longer
  collapses the frame into one cell.
- **Breaking.** `CallEffects::result_into`, a new public field: the argument a
  call's result points into, at one of the bytes the call reaches through it
  or just past them (`fgets`' buffer, `stpcpy`'s end of the copy). Returning
  an address is not keeping it: points-to gives the result the argument's
  pointees, moved across the bytes the call states it reaches, and an
  analysis of what a function does with its pointers (`StatedCalls`) follows
  the result as the argument. A buffer `fgets` fills stays the function's
  own unless the program lets the result go.
- **Breaking.** `DataWrites::retained` and `DataWrites::result_into`, new public
  fields: the pointers a routine that writes data may keep past the call
  (`strtok`'s string, `setvbuf`'s buffer), where its producer states them, and
  the argument its result points into (`stpncpy`'s destination); `None` where
  nothing states them, which keeps any argument.
- `RoutineFacts`: what the host states of a routine beyond its model, which the
  memory a call to it touches reads: the cell holding the runtime's error state
  (`errno`, Windows' last error), and what a confined routine reaches through
  its arguments. `DataWrites::confined`: a data-writing routine that reaches
  memory only through its arguments and, of its own state, sets only the
  runtime's error (`read`, `getcwd`, `stat`, not `fprintf`); static execution
  leaves the data the program let escape as it was across one, and ends no
  object.
- `IndirectLocation::must_cover`, `IndirectLocation::must_overlap` and the
  `MemoryLocation` forms of both: whether one location's bytes provably hold
  all of another's, or provably share some of them, where both are measured
  from one base by one index and their sizes are known. A store of a wider
  cell, or of a part of one, is then known to write what a read of the cell
  takes, where `must_alias` answers only for an access of the same extent.

#### Static execution

- **Breaking.** `Value::Within`: an address under one root at an offset static
  execution does not know, what two paths' different addresses under one root at
  one width join to, under every root; `Value::region` names the root and width
  of an address or of such a value. A constant displacement of it, and a
  pointer-wide conversion, keep it; anything else keeps only its stack
  provenance. A store through it, by an instruction or a routine handed it,
  makes unknown only what lies under that root and what may name it, admitted as
  one element of a live allocation's bytes where it lies in one;
  `ModelCall::clobber_through` forgets what a routine may write through such an
  argument, or through any other argument naming no exact address.
- `Value::numeric_integer`, `Value::of_numbers_alone`, `Value::integer_like`,
  `PartialInteger::of_numbers` and `PartialInteger::of_numbers_alone`: partial
  facts of a number computed from numbers alone, which used as an address lies
  under the root the program's numbers name, as a constant does; and partial
  facts with another value's provenance.
- `AnalysisContext::with_reserved` and `AnalysisContext::reserved`: the numbers
  no mapping of the program ever holds, as the host states them (Linux keeps the
  last page of the address space for the negated `errno` its calls return). A
  store the program makes that can land only there faults its path, found as
  `FindingKind::UnmappedWrite`, whether placed exactly or through bits that pin
  every address it may land at there; a model's write there refuses as
  `MemoryRefusal::Unmapped`. `Value::numeric_span` and `Value::lies_within` read
  the numbers a value may be.
- System-call failures: `KernelError` (`Negated`, `Flagged`) and
  `KernelError::returned`, how a kernel reports a failed call in its result
  register, a negated `errno` or the `errno` itself with the failure flagged
  apart, and the value a failed call returns. `Placement::Failure`,
  `ModelCall::set_failed` and `ModelCall::failed`: a location a kernel reports a
  call's failure in apart from its result (Linux on MIPS in `$a3`, macOS in the
  carry flag) holds the outcome its model's alternative states, the whole
  location or one bit of it. `Delivery::Kernel`: an allocation entered by its
  trap (`mmap`) returns the object or the error its kernel reports, and states
  whether it failed; `FreeResult::Kernel`: a release entered by its trap
  (`munmap`) returns zero at the pointer width and states that it did not fail.
- Heaps: **Breaking.** `LibraryModel::CreateHeap::base`, the argument holding
  caller memory a heap is built in (`RtlCreateHeap`'s `HeapBase`): handed memory
  there, the routine returns it as the handle and its bookkeeping overwrites
  what the memory held; a null base makes a handle of its own, and a base nobody
  can tell from null leaves the call unmodeled. **Breaking.**
  `LibraryModel::DestroyHeap::result`, what the routine returns when it
  succeeds, a `FreeResult` (`HeapDestroy` a `BOOL`, `RtlDestroyHeap` null); a
  handle that is no block of the heap's family, the caller's memory a heap was
  built in, ends only the heap's blocks. `FreeResult::kind` and
  `FreeResult::deliver`: the kind of value a release returns, and its returning
  it.
- Strings: **Breaking.** `StringUnit` (`Byte`, `Wide16`, `Wide32`), the code
  unit a string is written in; a string ends at its first all-zero unit and its
  length counts units. `LibraryModel::Length`, `CopyString` and `AppendString`
  are `{ unit }` (`wcslen`, `wcscpy`, `wcscat`); `Memory::read_string`,
  `Memory::string_length`, `Access::read_string`, `Access::string_length`,
  `ModelCall::read_string` and `ModelCall::string_length` take the unit and
  count their limit in units. **Breaking.** `Duplication::unit`,
  `Duplication::prefix` (`LengthPrefix`, a block's byte count before the string,
  a `BSTR`'s) and `Duplication::null_source` (`NullSource`: `Reads`, `Null` as
  `SysAllocString`, `Unwritten` as `SysAllocStringLen`); `Duplication::limit` is
  a `Limit`, `AtMost` (`strndup`) or `Exactly` (`SysAllocStringLen`, whose block
  is as long as its count whatever the source holds). **Breaking.**
  `Deallocation::header`: how many bytes before the pointer its block begins
  (`SysFreeString`'s 4), which `ModelCall::deallocate` takes; a null pointer
  still does nothing.
- `ModelCall::write_integer`, the low bytes of an integer in the target's byte
  order, and `ModelCall::write_count`, one at the pointer width;
  `ModelCall::writes_exactly`, whether a model may write a length byte by byte,
  at most the buffer limit (`Budget::ExecutionBufferBytes`).
- **Breaking.** `LoopEffect::values` and `WholeValue`: the values a loop run's
  stores left whole among its writes, each with its bytes and the constant they
  spell in the machine's byte order. `ResidualRun::stores` holds
  `ResidualStore`s, each store with the bytes it writes, and a rewrite writes a
  value back as one store of it (a counter kept in memory as a word is that
  word, not four bytes). `LoopVisit::effect` takes the byte order.
- `ImageData::instruction_bytes`: the bytes the loader maps for execution, as
  the module holds them before a run writes any, apart from the data `bytes`
  serves: the code a run fetches where no lifted body holds it. `None` by
  default; `ReadOnlyOverlay` forwards it, and a snapshot certificate covers it.
- `ImageData::instruction_run` and `InstructionRun`: the code from an address
  on that lies in no region, read at once, and the region of the byte it stops
  at: what fetching it a byte at a time reads and asks about. The default asks
  a byte at a time; `ReadOnlyOverlay` stops it at the first word it serves. A
  run reads the image's code this way where memory holds none of it.
- Code the program transfers to: `TransferOrder`,
  `StaticFacts::code_transfer_order` and
  `StaticFacts::with_code_transfer_order`, how the code transfers a run recorded
  follow one another along its paths, the ones each path took first and, for
  each transfer, the ones taken immediately before it.
  `ExecutionHost::code_spans`, `StaticFacts::code_transfer_writers` and
  `CodeMemory::write_sites`: the instructions whose writes the code a recorded
  transfer entered held as it entered, for code the program wrote, under any
  root.
- `CodeMemory::rebound_cells`: the cells a host binds in the image, a pointer
  wide each, that no longer hold their binding (a write of the run reached a
  byte of them, an unplaced write may have, or they run past the top of the
  space), found by walking the host's cells and the run's written stretches
  together, in as many questions as the fewer of the two. Asking records no use
  and judges no access, unlike `CodeMemory::unchanged_image_binding`, the
  program's own read of a cell; `CodeMemory::image_unwritten` likewise records
  none.
- `WritePath`: the path a write is checked on: whether it may write a span
  (`WritePath::writes_none`, by the permissions its protection changes
  installed, else the image's own), and its instruction-source history, in which
  a guard records what a write may have changed.
- **Breaking.** `ReadOnlyExtents::read_only_overlap`, required: whether any
  extent a read-only overlay adds, a sealed extent or a served word, intersects
  a span. `ReadOnlyOverlay` answers `ImageData::read_only_overlap` from it and
  the image beneath instead of asking each byte's region, so a write that
  forgets a span of any length is judged in time proportional to the extents,
  not the span.
- `Address::linear_coordinate` and `Address::at_linear_coordinate`: an address's
  offset on a line that does not wrap, and the address at such a coordinate.
- `SharedVarMap::shares` and `SharedVarMap::union_with`: whether two maps are
  unwritten copies of one, and their union by the entry `combine` gives each
  id from the entries the two maps hold of it, made page by page: an id both
  hold equal keeps its entry unasked, every page both maps still share is
  shared, and so is a page whose entries `combine` gives as one map holds
  them, the union being that map where every page is.
- `Definitions::values`: how many values the function numbers, the most steps a
  walk through definitions other than phis takes; every such walk of the guard
  facts and of static execution's branch refinement is bounded by it.

#### Testing

- **Breaking.** `MockTarget`'s function facts are `MockSummary`, which states
  `MockSummary::stack_arguments`.
- `testing::sample_ops`, one sample of every operation, and
  `testing::whole_compute`; `testing::assert_runs_as_the_graph`, the check
  that a recovered region tree runs the blocks its graph takes under a spread
  of choices. The operation tests and the structuring tests read them, and so
  do the fuzz targets: their generator builds every operation the IR has,
  where it built five, and new targets run the default pipeline to its
  fixpoint, check each structuring recovery against its graph, run static
  execution under a small budget, and verify functions decoded from arbitrary
  bytes. A scheduled workflow runs every target, each with the corpus it
  accumulates in the cache.

- `testing::Differential`, `testing::Program` and `testing::Rewrite`: a rewrite
  judged by what the function does. `Differential` runs a function and its
  rewrite on a spread of concrete inputs, operation semantics the evaluator's,
  memory, fields and calls its own, and compares what each returned, called and
  left in memory (`Baseline`, `Verdict`, `Mismatch`); `Program::generate` builds
  a well-formed function from a seed (locals, choices, switches, counted loops,
  memory, calls, division that may fault); `Rewrite::all` names every function
  pass a normalization runs, each applied to a copy. The fuzz target
  `differential` searches seeds for a pass that changes what a program does.
- `testing::BytesImage` (feature `testing`): an image of byte spans at
  addresses, each read-only, writable or mapped without bytes, with a byte
  order, a number offset, a snapshot identity, proven addresses and instruction
  bytes, answering a read-only overlap from its spans; the tests' images are
  built with it.
- `testing::TripsAt`: an interrupt that trips on its n-th ask and counts its
  asks.
- **Breaking.** Library models for routines that write nothing and read only
  what their arguments reach (`LibraryModel::ReadsArguments`: the string and
  memory scans, `abs`), or those and the runtime's state
  (`LibraryModel::ReadsState`: the process's identity, its locale, its last
  error, the time), which the cell the host names for that state
  (`RoutineFacts::error`) stands for: every routine that may change it writes
  that cell, so a call reading it stays after one that may change its answer.
  A frame cell keeps its store across either. `LibraryModel::read_only` states
  the arguments a model writes nothing through (`ArgumentSet::ALL` for these).
  New variants of a public enum.
- **Breaking.** A routine that hands back storage of the runtime's own, which a
  later call overwrites (`DataWrites::returns_storage`: `getpwnam`'s record,
  `strerror`'s text), writes the one cell the host names for that storage
  (`RoutineFacts::storage`) where it is confined, and nothing the program owns:
  a read through an earlier result is read again past it, and a frame cell
  keeps its store. New fields of public structs.
- **Breaking.** The bounded string routines run as models of their own: a
  string length bounded by an argument (`LibraryModel::Length::bound`:
  `strnlen`), copies and appends bounded as `strncpy` pads, `strlcpy`
  terminates, `strncat` appends or `strlcat` totals (`StringBound`), each
  returning its destination, where its copy ends or the length it meant
  (`StringResult`: `stpcpy`, `stpncpy`, `strlcpy`, `strlcat`), and `memccpy`
  (`LibraryModel::CopyUntil`). A run writes and returns exactly what the bound
  allows, and a call's footprint reaches the bound's units where it states
  them. The fields default to the unbounded forms. A string scan says whether
  it filled its limit with known units and no terminator (`StringScan::filled`),
  which `Memory::read_units`, `Access::read_units` and
  `ModelCall::read_bounded_string` read a bounded routine's units by;
  `ModelCall::read_through` reads through a stop byte, and
  `Access::string_units` is the most units a string read takes. New fields and
  a new variant of a public enum, and a new field of a public struct.
- **Breaking.** A call's reach through a pointer can be counted by an integer
  another argument points at (`PointeeExtent::ThroughArgument`: `accept`'s
  `addr` covers `*addrlen` bytes). A run reads the count where the call
  begins, before the routine writes anything (`ModelCall::with_reaches`, no
  longer `const`), and bounds what the call may write by it
  (`ModelCall::reach`); a count it does not know, or cannot read, bounds
  nothing and refuses nothing. A new variant of a public enum.
- **Breaking.** The words each call reads as its stack arguments, as the
  stores staging them write them (`InstructionRole::Argument`,
  `Constraint::CallArguments`), bound the frame's gaps beside them in the
  points-to solve as walls do, for a byte outside them: a pointer into a
  local, however far it is moved, reaches no argument a call is staged with:
  a span of a local's bytes moved into them by a constant keeps out of them,
  an overrun of the local (`end - start - 1`) rather than a reach of the
  argument. A byte among them stays bounded by the walls alone, as the stack
  pointer a call is made with addresses the locals above. A new variant of a
  public enum.
- **Breaking.** The words of a function's frame it saves registers in
  (`FunctionFacts::frame_saves`, `FrameSave`, none by default) bound what an
  address the function lets go of reaches in the points-to solve
  (`Constraint::FrameSave`): a call handed an address of a local reaches
  that local's bytes and no saved register above them. They bound no index
  the function applies itself, whose code addresses its saves and its
  locals off one base: `[rbp + rsi]` may touch every local. A new variant of
  a public enum.
- **Breaking.** The records and arrays of a function's frame the host knows
  (`FunctionFacts::frame_objects`, `FrameObject`, none by default) are one
  object each to the points-to solve (`Constraint::FrameObject`): an escape or
  a call reaching a byte of one reaches it from its first byte, so a call
  handed `&s.b` may reach `s.a` and one handed `&a[2]` may reach `a[0]`, and
  to its end and no further: an escaped address into a known object lets that
  object go and none of the frame above it, and a call writing from it with no
  stated end writes to the object's end, where something states its size
  (`FrameObject::ends`: a declared type, a length or size a call or a copy
  states, a proven array length); an object known only by bytes it holds at
  least bounds nothing unless such a stated one covers it. An access past the object is an overrun, not a reach. A call stating
  it reaches further through an address into the object, by its listed
  accesses or by its declaration's bound (`CallEffects::reaches`), says the
  object runs that far, and one stating how far it reaches from an address of
  the frame the function forms at a fixed offset (`fgets` and its size) makes
  those bytes an object of their own. A pointer into such an object moved by
  an amount nothing bounds, or walked over it, stays in it, a loop's cursor
  stepped by a constant too, one the loop keeps in memory among them: it may
  be any byte of the object, not the whole frame, and the solve names no
  byte of it one at a time. A constant displacement made once (`sp + 16`)
  names the byte it moves to, the next object's, and a stack pointer pushed
  and popped around a loop is no walk. A pointer that may be any byte of a
  range (a span cell, `PointsTo::cell_bytes`) keeps the range: a
  displacement of it is the range that far on, an index scaled onto a
  displacement (`sp + 16 + i * 4`, `Shift::Indexed`) is anywhere in the object the
  displacement names, and footprints, escapes, a call's reach, accesses and
  block copies through it cover every byte it may be. A read through it
  reads what any of those bytes holds and a write through it writes each,
  while each byte holds what is stored to it alone besides: the locals a
  buffer's cursor may reach stay variables of their own; where some of
  those bytes escaped, what is written through it is let go, and of the
  bytes it reaches only those that escaped themselves. An address into an
  object the host knows that escapes lets go of the object and no byte past
  it, however far the address may run, and a call reaching through it with
  no stated length reaches the object alone. An access at an index through
  a range running on into the objects beside the first is placed in those
  objects, not anywhere in the frame. A block copy reads the bytes
  from its source's on as such a call does, not every byte of the source's
  object, and one into what may be anywhere lets go of what it reads, bytes
  named after it included. A call the host models states the bytes it
  reaches all the same: `memcpy(buf, init, 208)` makes `buf` an object of
  208 bytes. A byte of merged bytes
  named after the merge stays the byte it is. The bytes of its frame a call names itself, its
  stack arguments, are `Reached::Named`, which makes and widens no object. An
  address into no known object, or into one that may run past its known
  bytes, still lets the frame go from its byte up. New variants of public
  enums.
- What a variadic function reads of the arguments past its named ones, where it reads them as many times as a count it is handed (`analysis::variadic`: `ArgReads::of`, `ArgReads::unnamed`, `ArgSegment`): `sum(3, a, b, c)` reads three. Its one list, read through a list object or stepped as a value (`ArgNext`, `ArgStep`), is read in an order every call keeps, each read once or as many times as a loop its exits count runs (`reach::CountedRuns`: a loop's header, the count, the narrowest width the loop reads it at, the runs beyond it). A branch outside the loops that compares a count with constants is decided for every count the reads are stated for. A count reaches its comparisons through conversions of any width (`SsaFunction::unconverted_width`).

### Changed

- **Breaking.** `Target` is split by concern: its associated types are
  `TargetTypes`, and its vector, managed-runtime and symbol hooks are
  `TargetVectors`, `TargetManaged` and `TargetSymbols`, which default every
  method. `Target` extends all four, so a target implements each (an empty
  `impl` for a concern it lacks) and `Target` for what remains.
- **Breaking.** One value held as a number as wide as a pointer on one path and as the address that number names on the other joins to that address (`Numbers::join`), wherever paths meet: in an activation's values, in the registers a call leaves (`Bank::join` takes the program's `Numbers`), and stored whole in memory (`Memory::join` takes an `Option<Numbers>` where it took the numeric root and the byte order). Such a value used to join to an address at an offset nobody knows, or to nothing, so a loader stepping through segments it maps at the address its file states lost the address it compares the mapping's result against. `Numbers::number_of` and `Numbers::number` give the number naming an address.
- Points-to gives a read through what may be anywhere (`UNKNOWN_LOC`) what
  may be anywhere, which reaches every byte that escaped, and of the rest
  only the locations no byte of an object names, not each escaped cell one
  by one: moved, such a cell named bytes the function keeps to itself, or
  the caller's, that what may be anywhere moved never reaches. A function
  whose parser state lets go of many of its own addresses (dash's
  `readtoken1`) no longer copies every one of them into each value read
  from memory.
- `DefinitionOrder` ranks a value nothing in the program places, given and never read or neither defined nor read, by what it is a version of and which version before its id, so two numberings of one function rank such values alike.
- **Breaking.** `FrameEscape` is gone: `EscapedFrom::of(ssa, relation, graph)` says where an address of the frame leaves from the points-to relation, over every value that may hold one whatever route it took (a number, a load, a call's result), where `FrameEscape` followed the values derived from the entry stack pointer. `FrameEscape::escapes` and `FrameEscape::derived` have no replacement: memory SSA judges a frame cell's privacy from each access's footprint. `CallEscape::may_share_object` is `PointsTo::may_overlap`. `Footprint::Placed` says what of the memory let go of an access may touch (`LetGo`: `Nothing`, `Outside`, `Any`; `LetGo::of`) and how its bytes hold one that escaped (`Exposure`: `Kept`, `Left`, `Always`), where it held two flags; `PointsTo::placed` takes a `LetGo`, and `Footprint::overlaps` whether an address of the frame has left where the first access is made. `MemorySsa::build_with_cfg` and `MemorySsaOf::of` take the points-to relation as a closure giving an `Arc<PointsTo>`. `Shift::Aligned`, `Shift::Spanning`, `Constraint::StackArguments` and `Constraint::FrameFloor` are new variants of public enums.
- **Breaking.** The memory locator, the faultless reads and the fold forest take the target's machine where they took its pointer width, to read a block's and a call's counts through their known bits: `MemoryLocator::new(ssa, machine)`, `FaultlessReads::new(ssa, image, context)`, its width read from the context, and `FoldForest::compute(ssa, defuse, policy, machine, image)`.
- **Breaking.** A batch of checked rewrites reads the function's exception dominance, computed once for the batch: `Rewiring::replace_uses_checked_with` and `replace_uses_checked_indexed` take an `Option<&EhDominance>` and `SsaEditor::replace_uses_past` an `&EhDominance` where they took a `DominatorTree`, and `EhDominance::definition_reaches` takes the definition and the using block alone. A try-heavy function's trivial phis and copies no longer rebuild its roots and edges for every use they rewrite.
- A function's fixed cost in the pipeline is lower. The duplicate merging pass (`DuplicateMergingPass`) reads its memory SSA, guards, dominance and loops once until an edit is applied, not again after each candidate whose edit is undone; phi operand equalities (`KeptPhiEqualities::of`) of a function no phi of which joins a normal edge are empty without reading its memory; the opaque predicate pass (`OpaquePredicatePass`) opens no edit session when it has nothing to change; and `WorkBudget::read_by_analyses` sets its limits in place.
- **Breaking.** `InstructionSources::permissions` and `permissions_over`, and `CodeMemory::instruction_permissions` and `instruction_permissions_over`, return `InForce`, the sets of permissions that may be in force, where they returned the one installed. `MemoryRefusal` and `Decision` have a new variant each.
- **Breaking.** `StackCongruence` is `RootCongruence`: it states the low bits of any root's base, the stack's at entry, a heap block's and an address an activation named, not only the stack's.
- **Breaking.** `MemoryOp::Call` is `MemoryOp::Accesses`, an operation of several placed locations: a described call, or a block or object operation. `MemorySsaStats::call_count` is `accesses_count`.
- Loop rejoining (`LoopRejoiningPass`) rejoins a second loop only where it is
  the compiler's copy of the first: the two do the same calls, memory accesses
  and other effects, one for one and in order. A loop the source wrote after
  another, doing work of its own, stays apart, rather than printing a test the
  binary does not run on every trip of the second loop.
- **Breaking.** The analyses a function keeps moved into its `AnalysisStore`:
  `Kept`, `KeptAnalyses`, `KeptBits`, `KeptFrameAnchors`, `AddressForms`,
  `Roots` and `ChainRoots` are gone, with `SsaFunction::address_forms`,
  `SsaFunction::kept_bits`, `SsaFunction::kept_frame_anchors`,
  `SsaFunction::kept_phi_equalities` and `SsaFunction::solved_points_to`;
  `SsaFunction::refutations` and `SsaFunction::refutations_mut` are
  `SsaFunction::refutation` and `SsaFunction::record_refutation`;
  `SolvedPointsTo::solve` takes the function; `FunctionAnalyses::kept_in` is
  `FunctionAnalyses::under`; `PassEnv::invalidate`, `RangeFacts::invalidate`
  and `RangeFacts::is_computed` are gone, as every answer is kept under the
  state of what it read and a changed or restored function is read again of
  its own state; `PassEnv::new` is no `const fn`; `cache::Analysis` is
  `cache::AnalysisKind`.
- **Breaking.** A context reads what a call does from the analysed
  function's own facts through its target (`AnalysisContext::with_own_models`,
  `AnalysisContext::call_model`, `Target::call_model`), so every pass over
  the function and every reader of it after read the same models of the
  same state; `AnalysisContext::with_models` states a host's catalog read
  apart from the function, under which an analysis keeps nothing.
  `AnalysisContext::models` and `CallModels::of_function_facts` are gone. A
  context's key compares only the budgets an analysis's answer can read
  (`WorkBudget::read_by_analyses`): two that differ in how often passes run
  (`Budget::schedules_passes`) key alike.
- **Breaking.** What the host knows about each value is a part of the
  function's state of its own (`Part::VariableFacts`; a state is
  `Part::COUNT` stamps): a write of a value's facts
  (`SsaFunction::update_variable_facts`) renews that part alone, so an
  analysis of the computation (`PartSet::COMPUTATION`, which every analysis
  the store keeps reads) holds through it. `VariableFacts` is bound by
  `PartialEq`.
- **Breaking.** A write that changes nothing takes no stamp, so every answer
  kept for the function holds through it. `SsaFunction::update_variable`,
  `update_variable_facts` and `update_variables` take a write that says
  whether it changed anything, and `SsaVariable`'s setters say so
  (`set_type`, `set_def_site`, `set_role`, `set_facts`, `set_origin`,
  `set_id`, `set_uses`, the address-taken and use-list writers, now
  returning `bool`); `variable_mut` and `variables_mut` still renew the
  state whatever they write. `shrink_to_fit` keeps the state; joining phi
  facts that are joined (`refresh_phi_facts`, now counting the phis it
  changed), re-deriving address-taken flags, rebuilding the origin registry
  and renumbering a dense table (`MachineStates::renumbered`, now returning
  whether it changed anything) are no writes. `PartSet::without` and
  `FunctionVarAllocator: PartialEq` are new.
- The registers a function names are a set: `MachineStates::set_registers`
  and a decoded `MachineStates` keep them in key order, each once, whatever
  order they are given in (`MachineStates::named`,
  `SsaFunction::named_registers`).
- **Breaking.** `compute_dominance_frontiers` reads the graph's predecessors
  (`G: Predecessors`), and a `DominatorTree` no longer carries a copy of the
  predecessor relation it was computed from; `ReverseGraph` states its
  predecessors. Readers of a function's definitions and uses
  (`Definitions::of`, `condition_only_blocks`, `handed`) read the ones the
  function shares where a reader holds them.
- **Breaking.** A target's metadata and type references, its exception kinds,
  original instructions and local signatures are `Send + Sync`
  (`Target::TypeRef`, `MethodRef`, `FieldRef`, `SigRef`, `SymbolRef`,
  `ExceptionKind`, `Type`, `OriginalInstruction`, `LocalSignature`), so the
  analyses a function keeps cross threads with it.

- **Breaking.** `FrameOrigin::Call` replaces `FrameOrigin::Alignment`: a call's frame bytes not measured from entry are measured from the stack pointer the call is made with, its stack input (`CallData::stack_input`, under the key `Target::call_stack_input` names). The memory locator places them through that value, as an access through it would, and points-to constrains them at their offset from it, so a frame that aligns its stack more than once (`main`'s `and sp, -16` and an over-aligned local's mask of another frame address) still places them, where its one alignment named none; the call's location no longer reads the frame's anchors. A call that passes no stack input places nothing.
- Static execution holds memory in dense pages of 128 bytes, plain bytes inline and other cells beside them, under a page index of 64-page chunks each shared until written, so a path that writes after a fork copies one chunk and one page. A return, an escape and a frame's end visit only the cells that are no plain byte, and erasing a range drops the pages it covers. A path's state is recorded only where paths can meet (a block with other than one edge into it, a loop header, a raise's entry), and a loop's image reads at one site are kept as runs of addresses rather than one record per address.
- A fork over the flags a model tests refines the flags argument on each side, so a later call testing the same bits takes the side the path already decided, and a side the path's conditions rule out is no path (`ExecutionUsage::infeasible_paths`).
- `SsaOp::uses` and `SsaInstruction::uses` return `SsaUses` (`ir::ops`), the uses held inline up to four, and `SsaOp::successors` and `SsaBlock::successors` return `SsaSuccessors`, the targets held inline up to two, each in place of a `Vec`: collecting them allocated once per call (the uses alone 5.9% of a `dash-arm` run's allocations, the successors 2.1%), and now allocates only for a wide call, a vector operation of many operands or a switch. `guards::Definitions::literal` reads a value that is no join without a walk, structuring keeps a block's arms (`structure::facts::Arms`) and a region's tails inline, and the evaluator a scalar operation's inputs. 1.80% fewer instructions on that run. A caller comparing the uses or successors with a `Vec` compares slices (`op.uses()[..]`).
- `dataflow::propagation` computes a moved value's readers again once however often the value moved before they were, and an instruction reading the value twice once: a quarter of the moves the run queued over `dash-arm` came while the value was still queued.
- Static execution decides whether an address is null wherever the program asks: an address of storage never placed at null that the path knows of (a byte of a heap block or the end just past it, before or after the block ends, a stack byte the path holds, a byte of the launch; `Memory::never_null`) compared with zero, ordered unsigned against it, tested against itself (`test p, p`, where an address and'ed or or'ed with itself is itself) or flag-tested, in a value as in a branch. Only a branch on a heap block's start or a launch byte was decided, so a select on whether a pointer to a filled frame slot is null chose neither arm.
- Structuring splits the loops entered at more than one block in batches: loops in different segments of the function (between blocks every way passes and no cycle holds) are split together and judged by one recovery, each by the gotos written in its own segment, where each split was a whole recovery of the function. A chain of such loops is structured in linear time (the `entered_twice` bench: 2,401 blocks at about 14 us a block, where it took 1,929), with every structuring of the corpus unchanged; the walk is not wholly local to a segment, so a batch can keep a split one tried alone would decline, never for more gotos.
- `SsaFunction::release_execution_operands` builds no Memory SSA for a function holding no operand only execution reads: 0.8% of the instructions a single-threaded `dash-arm` run of analysir's timing probe takes.
- Static execution joins two paths that meet in a loop only at one round of it, or, at its header, as the rounds the loop may make after the recorded one. A path that meets the recorded one behind it (an alternative that split from it before the loop, while the recorded path ran on) holds what the loop moves as of an earlier round, and runs on apart until it meets it at its own round, where joining used to make a pointer the loop walks any offset under its root. The recorded path's own next round, joined on the way with a sibling but deciding the round itself, replaces the record; one reached through an undecided branch is joined with it, which widens what the loop moves, as a loop of unknown bound needs to end.
- `Value::join` of null at the pointer's width with an address, or with an unknown offset under the address's root, is that root at an unknown offset (`Value::Within`), which admits null: a pointer one path left null and another set keeps the storage it may name, where it became `Unknown` or `StackDerived`. `Value::is_null_at` says whether a value is that null.
- **Breaking.** `ArgumentProjection` has a `reaches` field: how far the routine its logical arguments are bound for reaches through them, by logical position, which a host states with `ArgumentBindings::reach`. A projected call reaches as these state, in place of the bounds its operation states for the operands it views (`CallInputs::project`).
- **Breaking.** `ArgumentProjection` has a `sources` field: the ordinary operand each logical argument views (`None` for a staged value, a stack word read or an unknown position). `CallInputs::project` moves each operand's object with it, so a host that binds a call's arguments in another order or drops some no longer leaves a model judging an argument against the object of whatever operand used to sit at its position.
- **Breaking.** `MemoryWriteGuard::check_unresolved_write` and `Access::admit_unresolved_write` take a `WriteReach` in place of `Option<Address>`: where a write nobody can place exactly may land, from an address (`From`), somewhere under one root at an offset nobody knows (`Within`: a `Value::Within` pointer, or a number computed from numbers alone), or anywhere. A store through a pointer known only to lie in the stack or an allocation was asked about as one that may land anywhere, so a guard that refuses writes which may reach code refused it; it is now judged in its root.
- **Breaking.** `SsaExceptionHandler::class_token_or_filter` is a `u64`, and `SsaExceptionHandler::filter_offset` answers a `u64`: a native frontend states a caught type or a filter at its module address, and one past 4 GiB no longer has to be dropped into the zero that means every type.
- A return through a word on the stack that reads it above the cell its activation was entered with, at the cell an enclosing activation was entered with and still holding the address that activation returns to, ends that activation and every one between (code that took its own return address off the stack returns for its caller); it was refused (`MemoryRefusal::ReturnControl`).
- A static execution defines the flags of an operation as the operation states them from what the run knows of its operands and result, under the machine's flag conventions, where it defined them as unknown: a branch on the carry of a sum of known values takes one edge. A branch on a flags value known whole, a constant, reads its bits too.
- **Breaking.** `bits::Reader::new` and `bits::KnownBits::of` take the target's
  `Machine`: each operation's known bits are what
  `Machine::evaluate_integer_bits` gives from its operands', the one transfer
  the evaluator and the executor read too, where the reader kept a transfer of
  its own. The reader now follows additions and subtractions with their carries,
  flag reads and merges, comparisons, and a `Select` whose condition is known,
  which reads its chosen arm where both arms were joined.
  `doubleword::comparison` takes the machine for its reader. `bits::KnownBits`
  holds an `IntegerBits`, the one known-bits fact; `KnownBits::value` and
  `KnownBits::possibly_set` are no longer `const`.
- **Breaking.** `consts::KnownBits`, the walker `Machine::fold_known_bits`
  answers with, is `consts::KnownBitsFold`, so the crate names one value
  `KnownBits`.
#### Budgets, interrupts and unbounded walks

- **Breaking.** The solvers take the `AnalysisContext`, whose budget bounds them
  and whose interrupt stops them, and fail with `Unfinished`:
  `DataFlowSolver::solve` returns `Result<AnalysisResults, Unfinished>`, where a
  lattice that neither settles nor widens looped for ever; `solve_sparse_dense`
  returns `Result<SparseDenseRun, Unfinished>`, bounded by
  `Budget::SparseDenseVisits` rather than a literal 64 per block;
  `ranges::analyze` takes the context in place of a budget, and `RangeFacts`
  holds one (`RangeFacts<'a>`, `RangeFacts::new(context)`), keeps no
  interruption, and `RangeFacts::get` and `FunctionAnalyses::ranges` fail with
  `Unfinished`; `pointsto::solve`, `pointsto::analyze_function` (reading the
  call models from the context) and `SolvedPointsTo::solve` (the function, its
  constraints and the context), an interrupted solve not kept; `IndexBounds::new` and `FaultlessReads::new`, in place of a
  budget; `Gathering::run`, for its liveness; `recovery::structure_ssa`, for its
  search.
- **Breaking.** `TaintAnalysis::new` takes the configuration alone and
  `TaintAnalysis::propagate` the `AnalysisContext`, whose budget bounds the
  rounds and whose interrupt stops them.
- **Breaking.** `Rounds` carries the lifetime of its probe (`Rounds<'a>`),
  `WorkBudget::rounds` gives `Rounds<'static>`, and `Rounds::next_round` is no
  longer `const`. `PassEnv::with_interrupt` is no longer `const`; it and
  `PassEnv::with_image` start the range facts over, which run in the context.
- **Breaking.** The bounded readers take the `Allowance` they are counted
  against and report what they were refused, each value read once on a stack of
  its own:
  - `Machine::fold_known_bits`: each question answered once within
    `Budget::KnownBitsQuestions`, where the fold followed 16 definitions deep.
  - `bits::Reader::new`: each question reads every value behind it once within
    `Budget::BitReads`, where it read 16 definitions deep;
    `Reader::demanded_field` reads each term of an `or` once, however many `or`s
    share it, where it read 16 terms and a shared one once per way to it.
    `doubleword::comparison` takes the allowance too, and the demand pass
    reports what its reads were refused.
  - `Doubleword::new`: whether a high half fits an operand's low half is
    answered once per pair, where it recursed 16 sums deep; a sum tree's partial
    sums past the budget are reported rather than left unread.
  - `flags::route`, `flags::fold_result_flag_reads` and
    `flags::fold_result_flag_branches`: a read past its compositions is of the
    flags it reached, the same bits, and says so; a choice of flags is read once
    per flags value however many choices share it, where every way to it was
    read up to 64 deep; a phi of flags is read through phis of one operand each
    however deep, where two levels were.
  - `reshape::known_slice`, `reshape::collapse_reshape` and `ReshapedPhis::of`:
    each value traced once, where the trace recursed and stopped at 48 visits.
  - `select::fold`: the comparison of two computations compares each pair of
    operands once, where it recursed into every pair as often as computations
    shared it.
  - The algebraic pass reports what its folds, traces and rules were refused.
- **Breaking.** `ConcreteStepper::resolve_with_trace` takes no depth: the trace walks definitions
  with its own stack, each once, so a chain of any depth resolves where a depth
  of 10 or 15 cut it short (jump threading's path values, `ValueResolver`'s
  path-aware tier).
- **Breaking.** `SymbolicExpr::combining_exceeds` takes the node limit it checks
  against. `SymbolicExpr::simplify` and `Display` read the tree on a stack of
  their own, however deep, where they gave up past 512; it compares, writes its
  debug form and drops the same way, so an expression a hundred thousand deep no
  longer overflows a thread's stack, and an operand two expressions share is
  compared once. Its debug form is the notation `Display` writes, each constant
  in its debug form.
- **Breaking.** `unread_loads` returns the loads with why an analysis they are
  judged by gave no answer, where one did not;
  `SsaFunction::release_execution_operands` returns a `Released`, and the memory
  pass reports a value-range budget its removal of dead image loads ran out of.
- Walks that stopped at a fixed depth read as deep as the code goes, each value
  once: `AddressWalk::normalize` and `AddressWalk::scaled_index`, which read 16
  levels of indices and 8 of scales and tried both readings of a sum at every
  level, and keep what they read with the function;
  `SsaFunction::symbol_of`, which followed eight bit-keeping conversions;
  `SsaFunction::trace_to_phi`, which stopped twenty definitions deep and did not
  read a value first reached near that depth again by a shorter way;
  unthreading's test of whether a way carries what a test carried, eight
  definitions deep; the `or` tree read for a byte reversal, at most as many
  terms as the result has bytes, where it read eight terms eight deep; and a
  reader taking in the computation a substitution leaves unread, which took the
  facts of 64 definitions.
- A branch condition, a guard's question, a truth test, a narrowed compare, an
  implied equality and a reinterpreted equality are read back through every
  copy, negation and exact undoing that defines them, however long the chain,
  where they stopped at the sixteenth definition. A select its guard decides is
  the arm chosen through a computation from it of any length, read by one reader
  alone; the walk down to it stopped at the sixty-fourth value it met.
- Structuring keeps what it has yet to do on a stack of its own: the walk, and
  every walk over a region tree or a predicate (its copy, comparison and `Debug`
  text among them), so a nest as deep as the graph decides recovers on any
  thread's stack (a 256 KiB thread recovers a nest past the depth bound), where
  the walk took about 4 KiB of the thread's stack per nesting level.
- An index's constants are counted once each against `Budget::ReachChoices`,
  where every way to one constant counted again.

#### Edit sessions, events and pipelines

- **Breaking.** Every edit session is applied whole or not at all: a session
  that fails is undone, whatever its options. Snapshots are cheap because a
  block's instructions and phis and a variable's uses are shared with the copy
  until written, so every session and every pass-group transaction keeps one.
  `PassTransaction` no longer holds a reusable buffer, and `construct_ssa` that
  fails leaves the function as it was given.
- **Breaking.** A pipeline group's failure costs only the failing pass: under
  `GroupPolicy::Group`, the default, a rolled-back group is re-run a pass at a
  time, so the passes that succeed alone are kept and the failing one is named
  in `PipelineReport::rollbacks`; `PipelineSpec::diagnose` records the trace. A
  pass that returns an error stops its group's run and rolls the group back
  whatever the verifier would say of what it left; one whose function still
  verified was kept with its failure recorded nowhere.
- **Breaking.** `PassTransaction::run_group` takes the level to verify a changed
  group at, or `None` for none. A pipeline verifies each group at its spec's
  `verify`, where it verified every group at `Standard` whatever the spec said.
- **Breaking.** `PassEnv::events` and `PassEnv::record` borrow from the
  environment rather than for its whole lifetime: the events a pass records
  while an edit session runs go through the environment's pending layer.
- **Breaking.** `analysis::flags::fold_flag_conditions`,
  `fold_result_flag_branches` and `fold_result_flag_reads` return
  `Result<bool>`: a fold the editor refuses is undone and its refusal returned
  for the caller to record, where it read as nothing folded.
- **Breaking.** An `EventLog` keeps the events its `Budget::RetainedEvents`
  allows, the default budget's from `EventLog::new`, and counts every event,
  kept or not, by kind: `len`, `has`, `count_kind`, `count_by_kind`,
  `transformation_count`, `methods_affected` and `summary` answer for every
  event logged, from the counts; `iter` and the filters list the events kept.
  `EventLog::merge` takes the other log by value, moves its events in and counts
  what it did not keep; `EventLog::take` takes `&mut self` and moves the events
  out, leaving the log empty, where both cloned every event.
- **Breaking.** `EventListener::counts` is what a listener tells of its history,
  and the scheduler's per-pass summary is the difference of two counts, where it
  read the events recorded since an offset.
- **Breaking.** `SsaFunction::facts_mut` is no longer `const`: writing the facts
  takes a stamp. `Target::record_image_read` and `Target::record_mapped_read`
  return whether the facts keep anything they did not.
- **Breaking.** `PassEnv::with_image` is no longer `const`: a new image starts
  the kept analyses over, since the memory SSA reads where a location lies
  through it. `PassEnv::analyses` borrows the environment for as long as the
  analyses it opens, and `Definitions::index` is an `Arc<DefUseIndex>`, shared
  with the other readers of the function.
- The passes of a pipeline run share one points-to relation,
  definitions-and-uses index and memory SSA while the function stands unchanged:
  memory optimization's first round, duplicate merging's first view, opaque
  predicates (which built its index twice), strength reduction, reassociation
  and jump threading read them rather than building their own.
- Global value numbering, copy propagation and loop-invariant code motion open
  no edit session when they find nothing to rewrite, so a function they leave
  alone is no longer snapshotted and verified by each of them on every run.
- `JumpThreadingPass` asks whether a reroute leaves a loop past a test the way
  duplicate merging does (`Cycles::leaves_past`), over the cycle each block lies
  on, where it asked of natural loops: the two no longer disagree where a loop
  ends in two ways, so one does not undo what the other makes.

#### Static execution

- **Breaking.** `ContinuationBinding::bit_offset`: where in the register a
  binding's value fills the view the continuation's entry value is read through
  begins, so a continuation entered in a view past a group's low bits
  (AAPCS-VFP's `s1` of `q0`) reads that lane of the group's value, where it
  entered unknown.
- **Breaking.** `ReleaseFault::Repeated` and `ReleaseFault::OtherFamily` carry
  an `Ending`: how surely the block a release names had ended (`Every`, `Some`,
  `Possibly`), or whether every path agrees on the family that made it. A `free`
  of a block an unanswered call only possibly ended is `Repeated(Possibly)`, not
  a double free, and a release of a block that is not live ends it on every
  path, so the next release of it is `Repeated(Every)`.
- **Breaking.** `BlockProvenance::forget_exits` is
  `BlockProvenance::join_exits`, and `BlockProvenance::pass_held_on` is added: a
  block whose ways out became one jump passes on it what its old ways out ran
  past, and a block whose code all went into another passes there every host
  block it held, rather than forgetting them. Merging a duplicated block and
  unrotating a loop's copied test forgot code the binary ran on that path, whose
  rows the analysis had removed (a reload it proved redundant), and its
  references read as dead code's: on RISC-V dash the reload of `argptr` at
  `0xdbf0`.
- **Breaking.** `MemoryWriteGuard::check_unresolved_write`,
  `check_unresolved_data_write` and `check_numeric_write` take the `WritePath`
  of the path the write is checked on, so a guard can admit a write nobody can
  place where the path may write none of what it watches, and record what the
  write may change there.
- **Breaking.** `InstructionRole::CallerStateSave` is `InstructionRole::Save`: a
  store that keeps a value only to restore it from its fixed place, the caller's
  state or a register's value the convention reloads after calls (o32's `$gp` in
  its cprestore word, PowerPC64's TOC pointer).
- **Breaking.** `MachineOutput::value` takes whether the call failed, and
  `ProtectionResult::ZeroOrNegatedErrno` is
  `ProtectionResult::Kernel(KernelError::Negated)`; a kernel that flags its
  failure apart returns `ProtectionResult::Kernel(KernelError::Flagged)`.
- **Breaking.** `LibraryModel::memory` takes the host's `RoutineFacts`. An
  allocator, a string duplicator and a heap's creation may write the runtime's
  error cell the host names, rather than all escaped memory; a confined data
  writer touches what its arguments reach and that cell. A frame cell whose
  address escaped to another callee keeps its value across `read`. `DataWrites`
  has a `confined` field (serialized; absent reads as `false`).
- **Breaking.** `Scalar::pointer_add` takes the width of the pointer it
  computes.
- A static execution reads code as data as it fetches it: a byte no image region
  serves holds what `ImageData::instruction_bytes` gives for it until a write
  may have reached it, so a packer's input beside its stub, or a table or
  literal among instructions, reads as the file holds it rather than unknown.
  Code is still never served to folds.
- Pointers a loop steps keep their root. Where a loop's rounds, or the arms of a
  branch inside it, leave a pointer at different offsets of one allocation,
  frame or other root, the joined state holds that root at an unknown offset
  (`Value::Within`) rather than an unknown value, so a store through it forgets
  only what that root may name, other allocations' bytes staying known. Two
  numbers as wide as a pointer, which as addresses lie under the root the
  program's numbers name (the image's symbols where it relates its numbers to
  them), join the same way, as do a number and such an address; in memory, two
  such values stored whole at one place join the same way and load back whole as
  that address. A cursor formed from an image address held as an integer, or
  kept in a frame slot, no longer makes every byte but the private stack unknown
  at each store. `memcpy`, `memset` and string copies handed such a destination
  return it.
- Partly known numbers keep what their operands agree on: a sum, a difference
  and a pointer step keep the bits every admitted pair of values agrees on, in a
  static execution and in the bits the evaluator knows, so an error a failed
  system call returns, displaced, still lies in the last page, where a store
  through it faults rather than landing anywhere. A select nothing decides keeps
  the bits its arms share, as a number computed from numbers alone where both
  arms are numbers, and a store through such bits forgets only what the root
  numbers name may hold. Two numbers joined on two paths keep the bits they
  share where they do not join as one address (`0x1000` and `0x2000` of 32 bits
  keep their common zeros), and partial facts keep what they know where a number
  they allow joins them; partial facts a number they do not allow would wear
  down are unknown at once, so a loop counter settles in one join.
- Static execution keeps two paths apart where one holds an address and the
  other, for the same value, partly known bits every number of which the host
  reserves: the error an unchecked `mmap` entered by its trap returns in place
  of its block. A constant there joins as before, as a program holds -1 as a
  sentinel as often as an error. Joined, the block's address was lost for a
  value whose first use faults; apart, the path holding the error faults at its
  first store and the other keeps the block. A store into reserved numbers a
  handler may receive ends the execution as `Completion::Memory` with
  `MemoryRefusal::Unmapped`, as one into read-only image does with
  `ReadOnlyImage`.
- Static execution ends a path that comes back round, at an edge back to an
  earlier block of its function, with a state it held before: from there it
  would do again what it did since, without end, so it ends as a halt does, and
  what it established before holds. A program's closing `for (;;) {}` no longer
  runs out the step budget, and a run whose other paths end completes and
  publishes. A loop whose state keeps changing (a growing count) still runs
  until a budget stops it, and a cycle that takes a fresh identity on every
  round (a computed branch into another body, a tail call) is not met.
- A call deeper than `Budget::ExecutionDepth` enters no body: it goes on as a
  call the run does not follow (machine state cleared, its result unknown, it
  may raise) where the host admits one
  (`ExecutionHost::admit_unevaluated_call`), so a recursion whose base the run
  cannot decide no longer withholds the root. Where the host does not admit it,
  the run still ends `Exhausted` at that depth.
- A model a host offers that cannot state a call (`ModelControl::Unsupported`,
  as `realloc(p, 0)` of a live block) leaves the call one the run does not
  follow, which the host admits or not as any other and which may write anything
  and end any block; it no longer ends every path as `Completion::Stuck`.
- Static execution runs the body of a call stated never to return where the
  callee, or a never-returning or tail callee it ends at, leaves by a computed
  transfer (an unpacking stub jumping into the code it wrote); a callee that
  ends only at calls the execution cannot follow still ends the path at the
  call, as `exit` does. A tail call out of a callee such a call entered leaves
  as the call was stated to: where it goes somewhere the execution cannot follow
  (a linkage stub's jump through a table cell it cannot place), the path ends
  there rather than refusing the call.
- A model write longer than the buffer limit (`copy`, `fill`, `write`, a moving
  `realloc`'s copy) makes the bytes it writes unknown, where they are placed and
  judged, guarded or not, rather than ending the run as
  `Completion::Exhausted(ExecutionBufferBytes)` when the host sets a write
  guard. A `realloc` of a 20 MiB block, and a 20 MiB `memset` into a larger one,
  complete; a copy of every address faults where it writes read-only image.
- A copy from a source that names no address into a known destination (a block
  copy, a repeated move, a model's copy) makes the destination unknown and
  nothing else, where it made every byte but the private stack unknown. A copy
  into memory forgets, for each byte it writes, the object a pointer formerly
  stored there was formed into, as a store does.
- A heap block bounds the bytes at its start as an object (`ByteBound::Object`)
  only where its length is known on every path; a block whose paths disagree on
  its length bounds what it surely holds as a prefix. A bounded string duplicate
  (`strndup`) reads no byte past its bound.
- Cheaper states: a store visits only the roots it may alias (one under the
  symbol, a stack, a heap block or a realigned frame skips every other heap
  block, the symbol and the stacks whole; with 20,000 heap blocks, a store into
  one visits none of the others). A frame join reads only the values its paths
  do not share: a page of values both paths still share, and marks, formed
  pointers and refinements both share whole, join to themselves unread, so a
  revisit that changed nothing makes no page; `SharedVarMap` compares page by
  page, skipping the pages both maps share. A state's record of which write
  produced each byte is kept in pages, grouped in chunks, that its copies share
  until one of them writes, so a copy that then writes holds apart one chunk
  table, one chunk and one page rather than every range the path wrote (on a
  14-function fixture whose root runs 16 million steps, those copies took most
  of the run). A loop visit holds what it wrote as shared coalesced runs, and
  none once a join or an unknown write makes it unclean; the arrival records of
  an activation no waiting path holds, and none can still enter, are let go.
  An activation's machine registers are shared by the states that copy it
  until one sets them apart, and what a call or a return hands on of them is
  worked out once for each point of the code however often paths pass it. A
  join reads the stores only one of its paths keeps, a frame's end visits only
  where a stack address begins, values are paged by 16 ids, and known bytes of
  the image's code are read a run at a time. On a census of packed binaries
  those take a third of the instructions and two thirds of the peak memory off
  a run that reads the same.

#### Memory and aliasing

- The memory pass's kills ask the memory SSA what a store, write or call gave
  a new version, rather than what it may alias, and a block takes up a value a
  load in a dominating block read of the version that enters it, of a cell of
  the function's own frame: a read of any other memory, a global or a field,
  stays where the program reads it again.
- `IdleLoopPass` leaves a loop whose one way out is at its header, and proves
  a loop ends where its orbit, the values its stepped value reaches as its
  width wraps them, holds one the test fails of; ordered tests of integers
  included. A loop that reads memory as it walks must end before it wraps.
- **Breaking.** An atomic access states its direction in its effect kind, as a
  plain one does: an atomic load is a `Read`, an atomic store or
  store-conditional a `Write`, an exchange, read-modify-write or
  compare-exchange a `ReadWrite`; its atomicity and ordering are its
  semantics (`MemoryAccessSemantics::Atomic`, `SsaEffects::ordering`). It
  still may read and change memory whichever way it accesses its own
  location, and memory SSA still versions every location past it.
- **Breaking.** Memory SSA places its phis and renames its versions by the
  construction every SSA construction shares, where it kept a placement and a
  version-stack walk of its own: its walk covers a region only a handler or a
  preservation root leads into, and a handler merges what each block throwing
  to it may hold. `MemorySsa::build_with_cfg` takes no dominator tree, since
  the construction reads dominance itself. `MemoryPhiOperand` gains
  `exceptional`, and `MemoryPhi::add_exceptional_operand` adds such an
  operand; `MemoryPhi::operand_from` returns the first of a block's operands.
  A dependency through a merge a throw enters reports the exception, as one
  through an exception entry did, as well as each version merged.
- `MemorySsa::may_alias`: an access through a value no address of a private
  frame derives (an argument, a value loaded from memory, a call's result, an
  image address, a number) touches none of the frame's cells, as escaped memory
  touches none; and a static field is no cell of the function's own frame,
  whether the frame's address escapes or not, so a spill kept across a call that
  writes only the runtime's error cell holds what was stored there. The memory
  pass's forwarding and dead-store walk asks it what may alias, as the versions
  it seeds from were built: a store or a load through such a value leaves the
  frame's cells known and their pending stores dead.
- An access of no stated width reaches from its offset up, never below it:
  `IndirectLocation::may_alias` holds a cell wholly below it apart, and the
  memory pass's frame liveness reads it as an object, so no register save. A
  cache operation on one line states the line around its address, up to a page
  either side.
- The memory a call to an unconfined data writer touches states what its pointer
  arguments reach beside the escaped memory it may read and write, so a call
  that keeps none of them reaches them only as stated.
- The moot-test pass takes a load as a value, alike across two arms, only where
  no execution of it can fault (`FaultlessReads`, the image's reads excepted,
  whose removal is reported where the memory pass makes it); any other load is
  an effect it pairs in lockstep. A loop draining a device FIFO through a
  pointer it was handed (`(void)*fifo` a trip) is no longer dropped as moot:
  each read may fault, and drains the device. The memory pass removes an unread
  load of a cell an earlier access made, as it removed one of the frame.
- The points-to solver propagates what each location gained since it was last
  taken off the worklist, its copy edges and every constraint through it reading
  only those, where each pop replayed every constraint against the location's
  whole set: a location gaining one pointee a round paid for its whole set each
  round, and a chain of moved pointers merged into one ran past
  `Budget::PointsToStepsPerConstraint` and answered that every location may
  point anywhere. The steps counted are the work done.

#### Structuring

- `structure` weighs every choice between two finished recoveries as it weighs a
  split or a tail, each goto at 16 statements against the statements placed
  again, and tries the routes a caller proved while a recovery still places code
  again, not only while it writes a goto: on RISC-V dash, `showjob` prints in
  126 lines instead of 173; on ARM dash, `makejob` jumps twice to its ending
  instead of printing it five times.
- `structure` grows a condition inside a condition only where the block it must
  select has a predecessor the inner test dominates, and answers whether a block
  reaches a region's end from the blocks that reach that end, walked once: a
  nest of 2000 conditionals recovers in 7.4 times fewer instructions.
- `structure` splits joins without trying a split twice: the walk that also
  carries the code ending the function takes the outcomes of the trials the
  plain walk made after the same kept splits, and each graph's dominance and
  ending code are found once for every join tried there. It builds a loop's
  convergence only when a branch inside the loop needs it, and takes each
  recovery tried with branches whose arms meet only where the function ends
  rejoining where their region does from the one tried without, wherever no
  recovery that one made met such arms. Splitting each join once makes
  decompiling RISC-V dash take 15% fewer instructions and ARM dash 8%; building
  convergence only where needed takes a further 6.4% off RISC-V dash and 5.5%
  off ARM dash.

- `structure` builds each graph's dominance, post-dominance and loops once for
  all its recoveries, and with them the convergence of its returning paths
  (`GraphFacts::returning`): the variants it tries split the same joins of the
  same graphs, and a recovery of a graph with the same entry and edges as one
  before reads the facts built then. Structuring dash-arm's `readtoken1` takes
  a further 18% fewer instructions, and every function of the fixture binaries
  together a further 14%.
- `structure` splits a join into a graph that shares every successor row the
  split leaves with the graph it splits, and keeps its predecessors as rows of
  one buffer, sources ascending also after an edge is moved: a split built for
  one trial allocates for the rows it changes rather than for every block.
  Structuring dash-arm's `readtoken1` takes a further 7.5% fewer instructions,
  and every function of the fixture binaries together a further 6.9%.
- `structure` builds each loop's convergence once for all its recoveries: a
  recovery of a graph a split or another setting leaves the loop's blocks and
  their edges unchanged in reads the one built before. Structuring dash-arm's
  `readtoken1` takes 9.5% fewer instructions, and every function of the
  fixture binaries together 7.1% fewer.
- `structure` tidies the recovery it keeps with `Structured::sink_into_arms`,
  and `Structured::drop_onward_gotos` also leaves out a goto to the block the
  next part of a sequence starts at, not only one before a goto to the same
  block: across 3,332 functions of the fixture binaries the kept recoveries
  write 316 gotos where they wrote 320, and none more.

#### SSA maintenance and performance

- `compute_dominators` and `compute_post_dominators` allocate per graph rather
  than per node: the dominator tree's children and the reversed graph's edges
  are rows of one buffer, the Lengauer-Tarjan buckets are links between the
  nodes, and path compression keeps its path between calls. Structuring
  dash-arm's `readtoken1` takes a further 12% fewer instructions, and every
  function of the fixture binaries together a further 11%.

- `SsaFunction::construct_ssa`, `SsaFunction::construct_at_boundaries` and
  `SsaFunction::reconstruct_values` share one construction, where each kept a
  placement, a dominator-tree walk and exception rules of its own that
  disagreed: dominance over every edge, a throw's to its handler included, as
  a forest rooted at each place control enters the function; phis at the
  iterated dominance frontier and at each handler entry a block throwing to it
  defines the variable in, pruned by one liveness where the construction
  prunes; and one walk, in which a handler's phi takes what each throwing
  block was entered with and every value it defines. A construction from block
  boundaries walks a region only a handler or a preservation root leads into,
  where it walked the entry's tree alone. `construct_at_boundaries` documents
  that def sites and use lists are the caller's to refresh.
- **Breaking.** `Adjacency::from_rows` hands `fill` the row of the node it
  fills (`graph::Row`), to which values are only appended, where it handed the
  buffer every row is written to: a fill that sorted or deduplicated what it
  was given reordered and dropped the values of every node before it.

- `SsaOp::visit_operands_mut` and `SsaOp::try_visit_operands` are two
  expansions of one operand walk, each arm written once, where they were two
  matches over every variant kept equal by hand; `SsaOp::environment` and
  `SsaOp::environment_mut`, and `SsaOp::format_source` and
  `SsaOp::format_source_mut`, each read one list of the operations with that
  operand. The operands visited, their order and their roles are unchanged.

- SSA construction holds each rename group's reads, writes, live-in blocks and
  phi blocks as the blocks they are, solves each group's liveness exactly, and
  on each round of the exception roots solves again only the groups the round
  made read in another block, where every group's sets were a bit per block and
  every round solved every group. `SsaFunction::construct_at_boundaries` carries
  one state down the dominator tree, a block's changes undone when the walk
  leaves what it dominates, and keeps only the values the phis ask of each
  block, where every block kept a copy of every group's value on entry and on
  exit.
- `SsaFunction::reconstruct_values` plans each value from its def site and use
  list, refreshed once per call, and from what reaches its reads up the
  dominator tree: a reconstruction of many values costs each value's reads and
  the region it is live in, where each value scanned the function and walked the
  whole dominator tree. Two updates naming one value are one, their definitions
  together; two that state two values for one block's end are refused.
- `SsaFunction::repair_ssa` repairs a use above its definition in its block as
  the function's own work, choosing a stand-in of the use's group from the
  group's members, indexed once per repair, where it built a whole rebuilder for
  the one method and scanned every variable for each group it asked about.
- `SsaFunction::get_definition` and `get_definition_instruction` answer a
  variable whose recorded definition site is stale from the blocks' own table of
  where each instruction definition stands, built once until the blocks next
  change, where each such question scanned every instruction of the function.
  `SsaBlock::find_phi_defining`, `SsaFunction::find_phi_defining` and
  `SsaFunction::get_definition` of a phi's value find the phi through a block's
  positions of its phi nodes, found the first time a block of more than a few is
  asked and kept until its phi nodes change, where each lookup read the block's
  phi nodes one by one; the passes that read a phi by the value it defines ask
  through them.
- `SsaFunction::eliminate_dead_phis` reads each live phi's operands once, from a
  worklist, where it swept the blocks until nothing changed, one more phi of a
  chain against the block order per sweep.
- **Breaking.** `ControlDependences::controllers` and `ControlDependences::rows`
  hand out each node's controllers ascending (`&[usize]`), as large as the
  dependences are, where each row was a bit per node.
- **Breaking.** `ParallelCopy` requires its destinations to be `Hash`:
  `ParallelCopy::sequence` counts each copy's readers once and writes a copy
  when none is left, a step per copy and per destination read, where finding the
  next ready copy among all the pending ones was cubic in them; a cycle is
  broken at a copy on it, not at one merely hanging off it, so it costs one
  temporary.
- `resolve_chains` walks every chain once, keeping the end it reaches for every
  key on it, where walking each key's chain afresh cost the square of the
  longest; a key on a cycle is left out, and a key whose chain enters one
  resolves to the key it enters at.
- `AnalysisCache::get_or_insert_with` builds a key's entry once: a second thread
  missing the same key waits for the first's build and shares its entry, where
  both built and one build was dropped. A build that panics leaves the key to
  build again.
- An edit session that folds branches reads who enters each block once and
  counts each fold's dropped edges off itself, where each fold whose dropped
  edge entered a block with phis read every block's successors and the
  function's exception roots afresh.
- Passes: `ReassociationPass` records where the constant a chain folds into is
  defined when it finds the chain, where the applier searched the function for
  it per chain. `LicmPass` judges each instruction once and passes a rejection
  on to the instructions reading it, once each, where it judged every candidate
  again until nothing changed, and holds each loop's sets of variables as large
  as the loop, where each was a bit for every variable of the function.
  `JumpThreadingPass` costs each path it tries its own blocks: each phi's
  expansion into the definitions it stands for, and each value's readers, are
  found once for the pass; the region a reroute changes is walked only for a
  value the path computes and something off the path reads, and only as far as
  that read; and the values every reroute carries are merged by counting the
  reroutes that bypass each block, where a dispatcher of many cases rebuilt a
  map of every phi in the function and expanded the state through every case for
  every prefix of every edge it tried. The range analysis joins into a phi held
  to an assumed interval only the operands that moved or arrived, as for every
  other phi.
- Loop nesting takes the loops from the largest down, each body's blocks noted
  as that loop's, where every loop was compared with every other;
  `LoopForest::loop_for_header` and `FunctionRoots::region_of` look their answer
  up, where each scanned the loops or the roots; and the rows of the blocks each
  exception root covers are filled without searching each row for the root.
- `ConcreteStepper::resolve_with_trace` keeps the values it visits, where it held a
  bit for every variable of the function each call.

#### Other

- **Breaking.** The `testing` module, and `MockTarget` and `MockType` at the
  crate root, are built only with the new `testing` feature, which a host's
  `[dev-dependencies]` enable, where they were in every build of the library; a
  fixture that cannot be built fails its test with what went wrong at the
  caller's line, where it aborted the process.
- **Breaking.** `BitSet::union_with` grows the set to a longer operand's length.
- `unsafe_code`, `clippy::unreachable`, `clippy::todo` and
  `clippy::unimplemented` are denied; the scalar builder's flags-producing forms
  are chosen before anything is emitted.
- `reshape::collapse_reshape` reads a reshape and its inverse as the value
  reshaped: a value its trace reads that holds the result's bits at the result's
  type is the result, though those bits are not all of the value they come from
  (the low lane of a wider vector reinterpreted and back is that lane's value).
- `narrowable_phis` narrows a web of phis to each width the extensions it joins
  come from, the narrowest first: a value extended from a wider width joins it
  truncated, as a value of the wide width does, where nothing reads the web past
  the narrow bits. A byte loaded zero-extended and an `int` sign-extended,
  joined where only the byte is stored, are a byte phi, where the web stayed at
  the register's width because its extensions differed.
- The zero or one an algebraic identity folds to (`x ^ x`, `x - x`, `x & 0`, `x
  * 0`, `x % 1`) is of the operand's type, its sign included, and a truth
  value's is `False`, not an integer of its storage width.

### Fixed

- The double-width readers read a half of no stated width at the width of the arithmetic that reads it, as `compose_halves` already did: a 32-bit target's argument on the stack, a word whose type the host leaves for type inference, is a half of a product, of a comparison in halves or of a shift, and the count of a shift. Each refused it before.
- A logical not of a logical not of a boolean or a one-bit value is the value (`SsaOp::self_inverse_operand`, which a negation, a complement, a byte swap and a bit reversal answer too, each undone the same way): ARM's borrow, the carry flag `sbc` inverts back, no longer keeps a 64-bit difference computed in halves from folding to the difference.
- `ParallelCopy::sequence` terminates on overlapping copy cycles that share a destination (such as folded expressions reading two cycle members): once a copy's source is moved into a temporary, the cycle walker excludes it as a live reader so the remaining cycle is broken instead of re-breaking the same copy indefinitely. Duplicate reads of the same destination within one copy are also deduplicated.
- A parameter a call binds from the stack slot its caller staged it in keeps the span its caller knew of the value stored there (`ParameterBindings::bind_stack`), as one handed in a register does: a callee testing a count its caller already bounded decides the test.
- The low bits a mask states of the base of an address the run names for want of computing it (`Root::Opaque`) hold wherever the root is named, kept by the path's memory (`Memory::align`, `Memory::alignment`) instead of the frame that named it: an address a callee rounds down to its page is still known on a page once the callee returns, after the value naming it is defined again, and in memory the address was stored to.
- A side of a fork that proves an address of the numbers' own space at an offset nobody knows (`Value::Within` under `Root::Symbol` or `Root::Number`) equal to a number holds that number, as it does of an address the run names: a `mmap` wrapper whose success and failure returns met hands back an image address at an unknown offset, and the caller's test that it is the address asked for now leaves the address known on the side where it is.
- The path budget (`Budget::ExecutionPaths`) bounds the paths a static execution holds at once, waiting to run or running, instead of every path it began: paths that met or ended hold nothing, and what they run is the step budget's. A run testing many bits in turn, both ways of each test meeting before the next, no longer exhausts the budget with two paths alive.
- A loop walking a pointer, or a counter, to an end it tests for inequality keeps its bound where its rounds meet: the offsets a span widens to include the neighbours of each offset the paths hold, as the integer thresholds did, and a span keeps the stride its numbers lie apart by (`Span` is a strided interval: a pointer stepped by four spans offsets four apart), so a bound widened short of the end is moved in to a whole step before it and the loop's test denying the end cuts a whole step. A use reading such a buffer shows it again once the rounds meet, where it showed nothing past a widening that opened the span.
- Points-to keeps a function's frame apart where it made it one cell, and spends less of its budget doing so. Locations that hold one set share it (union-find), where each was tied to the shared one by a copy edge each way. A walk over adjacent objects, a span running from a byte before a buffer, an index starting a byte before an object (`buf + strlen(buf) - 1`) and a bounded cursor stepping back stay in the objects they meet; a walk over the image, an allocation or the caller's bytes is anywhere in its object from its first step, where it named a new byte each round until its object had too many; a call's reach through a pointer that may point at several objects no longer grows an object of the frame past the entry stack pointer; the caller's bytes and the image keep the cells of the bytes named before once a pointer may be anywhere in them, so the entry stack pointer stays every frame access's anchor; a phi joining anchors at different places is an anchor over their hull; and a pointer moved by an index is decided before it is judged a number. which-x86_64 main's dead frame stores go, and a string cursor no longer collapses nsis's frame.
- An access through a span of the frame lets the frame go only from where it may straddle the entry stack pointer: one made wholly in the caller's bytes touches memory anyone holds and shares no object of the frame. An index over a frame gap moved past the entry let the whole gap go, and a MIPS `-O0` loop counter below an escaped buffer stayed in memory.
- An address in the frame's space of offsets keeps its offset wherever it lies: a byte below the frame's floor is the stack beneath it (`pointsto::Object::Beneath`, escaped from the outset) and a span is a piece in each object it runs through, the caller's bytes and the stack beneath kept as spans of their own, where each was what may be anywhere and a move back into the frame reached none of it. A loop walking `buf - 1` up from a buffer at the floor (ARM `-O2`) reached nothing of the frame, so the string's terminator store was deleted as dead; a span lying in the stack arguments reached none of their bytes; and an access from beneath the floor that runs into the frame lets it go from the floor, as one running into the caller's bytes does.
- A call's stated reach through an address of the frame, a size its declaration, its access list or its library model states, makes those bytes bytes of one object that may run past them (`FrameObject::ends` false), instead of an object that ends there: the size bounds what the call reaches, not the object, which may be a longer buffer or a record holding the bytes as members. An escape of an address the call may keep then lets the frame go from that address up, where it let go of the reached bytes alone, and a load after the call of a byte past them read the store before it.
- The register saves around an x86 string copy stay in the early memory passes' reach: the direction flag stated clear at entry, read back out of the flags' state register, was no constant until the bits were folded, so the copy could write anywhere in the frame and every save and restore stayed a memory access.
- Paths that stored different values held exactly in one slot meet at their hull wherever the slot lies, not only in a slot a value of an activation still equals: each page of memory keeps, with its bytes, which of them hold a value one store wrote whole, until a write over part of it, and a meeting reads each side's bytes as wide as either stored them. The layout costs two bits a byte, copied and shared with the page; a store through a pointer the run only names keeps nothing.
- A code transfer after paths met is recorded as the first of a path that had taken none, and a path covered by the record it meets still records its own last transfers at its next one.
- Paths arriving at a block by different edges meet there: the edge is not part of where a path stands, as the block's phis have read it.
- A write into memory a protection change left without write access faults
  wherever it lands, as a read of memory left unreadable does, not only in
  the image: a heap block, the stack or a numbered mapping was writable
  unless the host's write guard judged it.
- A register save stays a save where its slot later holds data: MSVC pushes
  an argument into the slot a register was saved in once the restores have
  popped it. Frame liveness judged a save by its cell, so one such argument
  made the cell no save, and a call nothing describes, escaped memory or a
  read through an index kept the save live; such a cell is now read by
  those through a bit of its own, which keeps its data stores live and its
  save stores not.
- A read through an index its guards bound reads the bytes the bound places
  it in, and no store outside them stays live for it: memory SSA bounds the
  index of a load, a read and a read and write as it does a store's
  (`MemorySsa::index_bound`), and frame liveness places such a read by its
  span. A read of a local array under `i <u 4` kept every store of the
  frame live.
- Cell promotion (`CellPromotion`) answers the loads of a stack argument the
  function reuses as a local, as MSVC reuses a parameter's slot for a loop
  counter, where only stores of exactly the cell reach them: it promoted the
  cells of the function's own frame only, and a loop counted in an argument
  slot stayed a load at its header.
- A store at a symbol's address the host's image does not place, or in a
  run with no image, is still in the image (`MemoryLocation::footprint`): it
  read as memory the function lets go of, which reaches every frame byte
  whose address escaped, so a value kept in such a slot and read again past
  a store to a global lost the slot's name. A number's address nothing
  relates to the image is still memory let go of.
- A call whose stated effects write nothing (`strlen` of a buffer) is no
  memory write a value gathered into a slot kept in memory could be lost
  across: the gathering counted every call as one, which detached each value
  of a slot live across a read-only call from the slot's name.
- A call whose host model says nothing of its result (a length, a function
  that writes nothing, `__ctype_b_loc`'s pointer to the library's state)
  returns a value that points where an unmodeled call's does, into escaped
  memory: it had no points-to constraint, which read as unconstrained and
  placed every access through it anywhere, the frame's private bytes too.
- An access at an index nothing bounds, or of no stated width, whose first
  byte lies in a frame object the host knows touches that object, as an
  escape of an address into it reaches it, not the whole frame; the memory
  pass reads a call's string read from a known object as that object alone,
  where it read every cell above the object's address.
- Memory SSA places block and object operations (`CopyBlk`, `MoveBlk`,
  `InitBlk`, `ScanBlk`, `LoadBlk`, `CompareBlk`, `LoadObj`, `StoreObj`,
  `CopyObj`, `InitObj`) at the extents their addresses, their constant size or
  count and their direction flag place, as `MemoryOp::Accesses`: up from the
  address, down from the last element after `std`, either way where the flag is
  no constant, and up without end where no constant states the size. Each read
  and wrote unknown memory, so a `rep movsd` into a local read and clobbered
  every cell of the frame, and the register saves around it were never paired
  with their restores. A write replaces its extent only where the extent is
  exact; a volatile one reads and may change each. An atomic access, which
  Memory SSA places nowhere, through an address the function did not form,
  reads what escaped memory holds of the frame, not every cell of it, whenever
  any address of the frame escapes. Memory SSA places escaped memory by its
  footprint whether or not an access of the function names it.
- `SsaOp::memory_effect` states the vector a whole vector load or store moves
  as its value type, as the payload names it: a consumer read no width for
  `VectorLoad` and `VectorStore`, so a store killed every overlapping cell and
  a row printed its access without the bytes it reads. A masked,
  first-faulting, broadcasting or packing access still names none, as it moves
  part of its vector or elements narrower than its lanes.
- Dominance frontiers read the predecessors of the graph they are asked of: a
  tree computed from another graph of the same node count lent its own
  predecessor lists, which gave that graph's frontiers.
- Points-to reaches the bytes an access moves, or bytes merged into one cell,
  from their first byte where an escape or a call reaches any of them, in
  whichever order it learns of the two: a call handed `&cell + 4` of an
  eight-byte cell may have written the cell, where the cell was judged by its
  first byte alone and kept the value stored before the call
  (`CallEscape::clobbers`, `PointsTo::has_escaped`).
- Static execution bounds a value by a comparison of what it passes on in its order: a copy, a conversion keeping its bits, a widening with zeros under an unsigned comparison or with the sign under a signed one. A loop counter tested read as another type of its width (`6 >= (int)i` for a `uint32_t i`, unsigned) kept the span its rounds widened to, one past the buffer it indexes, so its reads confirmed nothing.
- Static execution protects a mapping whose size it does not know over every byte it may hold, its fresh root from the block's start (`mmap(addr, len, PROT_NONE, ...)` with `len` read from a file); it was a call no model ran. A protection change reaching its root's last offset holds there: its end did not fit an offset, so the change was dropped and a span to the root's end read as one no change covered.
- Static execution keeps a pointer a returned frame left that frame's (`Memory::end_frame`): every later activation entered at the same place, as a loop calling a function enters each, returned with the pointer still stored and was recorded as a frame it pointed into, the pointer judged against the latest. The records grew by one a call, and every path copied them where it arrived: a packed image's stub kept 14,000 after 200 seconds.
- A narrowing of an exact widening, `narrow(widen(x))` with `x` of the narrow format, reads no rounding mode and its `float.raise` raises nothing: it rounds nothing, and a signalling NaN raised invalid at the widening and arrives quiet. It stays a conversion, whose value is `x` quieted (`analysis::convert::exact_widening_source`, `collapse_conversion_chain`). An x87 `fld qword; fstp qword` no longer reads the control word's rounding mode.
- A comparison of two floats each exactly widened from one format compares the values widened (`passes::algebraic::operations::widened_comparison`): every relation and the unordered one are alike, and the status differs only for a signalling NaN the widening already raised invalid for, a sticky flag. An x87 `fld qword; fcomp qword` compares the two `double`s.
- A branch on flags a throw brings into a handler is not folded into a comparison: the phis of the operands the fold built named the throw's protected block as a predecessor whose end the values arrive from.
- A branch on flags joined from edges that compare at different widths (`test dl, dl` on one, `cmp dx, cx` on another) folds into a comparison of the operands read at the widest: each narrower operand is extended in its predecessor, with zeros for an unsigned or equality reading, with its sign for a signed one, and a float is widened to the wider format. The phis the fold builds were as wide as the first edge's operand and joined wider ones, which the verifier refused. Operands that no extension reads alike are not folded.
- Range propagation folds a mask that keeps every bit the dominating guards admit: `x & (2^k - 1)` where the guards keep `x` within `[0, 2^k - 1]` at the `and` is `x`. A jump table's index a guard bounded and the dispatch shifted left and back printed as `switch (x & 0x3fffffff)`.
- **Breaking.** `Group::holds` and `Group::apart`. `Group::holds`: the writes that store a member whole into the place its group keeps in memory. After one, the place holds that member, so the write is no reason the member is not the place there (`Gathered::detached`): a value stored into a slot and read again with nothing else written, a stack protector's canary, was detached by its own store and lowered to a temporary beside it. `Group::apart`: the writes that cannot change the place, a store the alias relation keeps apart from it; every other memory write still may. A value stored to its slot and read again past a store to a global was detached by that store.
- Static execution finds a use of a returned frame: an access through a pointer into the frame of an activation that has returned is `FindingKind::Ended(Ending::Every)` (`Ending::Some` where it returned on some joined paths only), for a frame of its own (`Root::StackFrame`) and for one on its caller's stack, where the pointer the activation handed back (`return &local`) or left in storage (`*out = &local`) is judged against the frame while the access still reaches the bytes the machine does. A pointer the caller forms into the same bytes is the caller's and finds nothing. `Memory::end_frame`, `Memory::returned_frame`, `Memory::has_returned` and `State::bind_returned` are added.
- Static execution: a routine the run does not follow ends or writes only heap blocks whose address escaped: one stored where the run does not hold the bytes alone (a global, an escaped block, the escaped stack), handed to such a routine, held by an escaped block, or no longer named by a value the run computed from it (an operation, a join, a partial load). `a = malloc(n); free(ctx->buf); free(a)` and `p = malloc(n); log(q); free(p)` found the second `free` as a repeated release of a block every unanswered call possibly ended; `a` keeps its lifetime and its bytes. `Memory::escape_heap`, `Memory::escape_value` (for `escape_if_stack`, which it replaces), `Memory::escape_address`, `Memory::holds_heap_privately` and `Memory::heap_roots_in` are added, and a heap block whose address has not escaped is private (`Memory::holds_privately`, no longer `const`).
- A model writes no further than its call's declaration bounds it: the operation's stated reaches (`CallEffects::reaches`) travel with the call's inputs (`CallInputs::with_reaches`, `ModelCall::with_reaches`), and `ModelCall::forget_through` forgets as many bytes from a pointer as `ModelCall::reach` reads from them, a bound counted by an argument read as its known count, `read(fd, buf, 1024)` writing 1,024 bytes of `buf` (`ModelCall::forget_span`). It forgot through such a pointer as through one of unknown length, which into the frame forgot all of it and let it escape.
- A model's write of unknown length (`ModelCall::forget_from`) forgets only the storage it starts in: all of the stack from a pointer into a frame, all of a block from a pointer into it. It forgot every root's data, which forgot the code a run had written into an allocation, which then could not be fetched.
- Block merging coalesces a block inside a loop into its sole predecessor; the coalescing editor retargets the absorbing block's own phis, which a loop of the two branches back into (it left them naming the cleared block). A block's test was kept apart from the loop header holding the phis it reads, where threading could not read the state an edge brings.
- Jump threading bypasses a path that computes a value the region past it reads, computing the value again at the reroute's source over the values the rerouted edge carries; it refused such a path, which kept RV64's flattened dispatchers, whose head computes the comparison the next block takes on.

#### Quadratic and worse costs

- Memory SSA finds what a store clobbers among the locations that can alias
  it, indexed by address space, base and offset, where it tested every
  location for each store: a function of many stores to distinct cells, an
  initialiser or misread data, paid the square of their number. A clobber row
  is no longer than the `MemorySsaCells` budget has room for, so a function
  past the budget is refused before its row is built whole; and whether
  footprints may set locations apart is decided with a set of bases, not a
  list searched once per location.

- Structuring's split trials stop at the first block that refuses a split: the
  entry, a protected block, a loop's header, whose loop the region would then
  hold, or a copy past the growth bound; each trial walked the whole region
  its target dominates, often most of the function, before refusing it. A
  graph's dominance, post-dominance and loops are built once for every
  recovery of it (the variants and route trials of one orientation), where
  each recovery built them again. On the structure bench a chain of 1,600
  loops recovers in 0.5 s where it took 12.3 s, and the bench as a whole runs
  61% fewer instructions.

- A function's frame anchors are found once while it stands
  (`FrameAnchors::kept`), where each reader found them anew: the memory pass
  three times, faultless reads and memory SSA. On `rg` (x86, 4,378 functions)
  the whole run makes 14.5% fewer instructions, and its output is unchanged;
  that measure includes the location of every call access through the
  frame's alignment, which walked the whole function's phis and alignments
  once per access, and which now reads the call's stack pointer instead
  (`FrameOrigin::Call`).

- Structuring decides which `switch` arm runs on into which in one walk over
  the blocks: what reaches a block, one arm or several, is joined from what
  reaches its predecessors, and each arm's first block takes the one arm
  reaching every way into it. Every pair of arms was compared, each way in
  asking every arm's reach again, so a dispatch of n arms paid n squared walks
  over n reach sets. The arms another falls into, a case tree's values by
  target and a dispatch's selectors by target are gathered in one pass each.
  On `rg` (x86, 4,378 functions) one walk per arm already made the whole run
  2.7% fewer instructions, its output unchanged.

- `EqualityPropagationPass` rewrites each value once for every branch that
  proves it equal to another, where it rewrote it once per branch and each
  rewrite copied and walked the value's whole use list: one value compared in
  4,000 branches allocated 1.57 GB, and allocates 10.6 MB.
- SSA rebuild joins the rename groups a phi ties together with `Classes`, the
  one union-find, where its own followed links without compression, a run of
  joins making each lookup walk a chain through an ordered map, and stopped
  after as many steps as there were groups, returning whatever group it stood
  on. The call graph's component grouping uses `Classes` too.
- Webs: deciding interference asks each write only the candidates of its own
  component that can be live where it happens, filed once per block from the
  smaller of what is live there and the component's members, and a component's
  writes in a block are swept in order. Building and gathering a loop header of
  4,000 phis took 294e9 instructions and takes 1.0e9, linear in the phis;
  lowering one in analysir took 7.9e9 at 2,000 phis and takes 0.2e9.
- Webs: whether a value outlives a memory write is decided for every value at
  once, from each writing block's live-out values and each value's reads,
  instead of each value asking every write; whether a value is read later in a
  block is a search of its reads, not a walk. 4,000 reloads of one memory slot
  took 32e9 instructions and take 0.33e9.
- Webs: a join probes the web that costs less to probe, its members and their
  neighbours together, instead of the one with fewer members, so a join refused
  costs the lighter web: a value interfering with thousands no longer makes each
  value offered to it walk its thousands.
- Blocks: changing one phi node, through `SsaBlock::phi_mut` or
  `SsaBlock::find_phi_defining_mut`, keeps every node's position by the value it
  defines, which the block found the first time it was asked; only a change to
  the list, or a node defining another value, forgets them. Filling 4,000 phis
  one by one through the lookup allocated 1.1 GB, and building a 4,000-phi loop
  header with `SsaFunctionBuilder` took 70e9 instructions, both quadratic in the
  phis; both are linear.
- `SsaFunction::prune_phi_operands` and `SsaFunction::eliminate_trivial_phis`
  read each block's predecessors as the graph's sorted rows, where a set as wide
  as the function per block cost the square of its block count;
  `eliminate_trivial_phis` resolves its chains of trivial phis through
  `resolve_chains`, where each phi's walk to the end of its chain made a chain
  of thirty thousand cost gigabytes.
- Writes that changed nothing: `SsaFunction::recompute_uses` writes only the use
  lists that differ from what the blocks state,
  `SsaFunction::prune_phi_operands` writes only the phis it prunes, and memory
  optimization records a mapped read only where the facts do not keep it yet.
  Each wrote on every run, which copied what a snapshot shared and renewed the
  function's state, so an analysis kept of it was computed again.

#### Budgets and interrupts

- The host's interrupt reaches every bounded loop, not only the passes between
  them: the range fixpoint, the points-to solve and memory SSA's phi placement
  and renaming ask it every `Probe::STEPS` steps; every round loop (dead code,
  copies, block merging, control flow, loop canonicalization, taint, the
  scheduler's pipeline and phase rounds) asks between rounds; and so do the moot
  search and the faultless reads it builds. An interrupted analysis answers as
  one that ran out of budget does, is kept by none of the stores that outlive a
  context (a function's kept solves, a pass environment's kept analyses and
  range facts) and is reported as no exhaustion, and
  `PassScheduler::run_pipeline` fails with `Interrupted`.
- The moot-test pass reports its spent `Budget::MootSteps`, so the tests it left
  unsearched no longer read as none of them moot, and reads its faultless loads
  within the host's budget, not the default one. A jump-threading path cut at
  its link cap is reported as the exhaustion of `Budget::ThreadPathLinks`.
- The analyses a pipeline keeps across passes (points-to, definitions and uses,
  memory SSA) and its range facts are held with the state of the function they
  describe and computed again for the function in another state: a pass that
  changed the function without the editor, or asked again after its own edit,
  was served the analysis of the function it received.
- The opaque-predicate pass reads a constant behind any number of copies, a
  low-bit fact through any number of copies and conversions, and a predicate
  nested in any number of equalities with `1` or `0`, where eight copies, eight
  conversions and sixteen levels decided nothing past them; the nested predicate
  is read by a loop, not a recursion.
- `ConstEvaluator` computes each value once from its operands' facts, walking
  definitions with an explicit stack: a chain of any length folds, and what it
  finds no longer depends on which value was asked about first.

#### Edit sessions

- Every pass's edit session goes through `PassEnv::edit`: a session the verifier
  or the editor refuses is undone and recorded declined, where block merging,
  control-flow simplification, dead-code elimination, strength reduction,
  reassociation, range propagation and algebraic simplification reported a
  change for an edit that stayed half applied, and constant call targets,
  equality propagation, demanded bits, unread passthroughs, switch bounds, idle
  loops and opaque predicates reported nothing. Block merging retries a refused
  batch one trampoline or pair at a time, so one refusal does not hold the
  others back.
- Duplicate merging, moot tests, arm merging and loop rejoining pass over a
  candidate whose verified edit the verifier refuses, record it declined and go
  on; the refusal was the pass's error, which discarded every edit the run had
  made and its group's. Each candidate is passed over until another edit changes
  the function.
- Copy propagation, value numbering, loop-invariant hoisting, memory rewrites,
  loop canonicalization and jump threading record an edit the verifier refused,
  which they reported as nothing to do.
- An event a pass records inside an edit session that is undone is dropped with
  it. Jump threading and value numbering record their rewrites, and phi
  narrowing and unreshaping their substitutions, only once their edit is kept:
  an undone edit left events naming rewrites that did not happen.
- `SsaEditor::expand_phi_predecessor` judges every phi before rewriting any, so
  a refused redirect leaves the block's phis as they were; it rewrote the phis
  before the one that refused. `SsaEditor::simplify_phi_to_copy` records the
  uses it rewrote when it refuses because a use still reads the phi.
- `SsaEditor::coalesce_unconditional_successor` refuses, as an error, a merge
  its soundness does not hold for: a block into itself, a successor entered
  another way or starting a handler or filter, a phi taking other than the one
  value the jump brings.
- The scheduler logs a pass's required capability that no registered pass
  provides, the pass keeping its fallback layer.

#### Verifier and the IR

- `FoldForest` judges a load, or a value the machine supplies, again where a
  veto gave the user it was refused for its row back: a load refused for the
  way to a far user, past a store it may not cross, kept its row when the
  depth bound or the host's position veto then left its user where it was
  computed, and the load could have folded into it there. The constrained
  folds and the vetoes run until neither changes, a value vetoed keeping its
  row.
- Dead-code elimination removes the flags an instruction defines when
  nothing reads them, where it kept every flags output of an instruction whose
  value was read: a lift states the flags of nearly every arithmetic
  instruction, so an add whose sum was stored kept a second definition, and
  every consumer judging an operation by its one definition (expression
  folding among them) passed it over.
- Memory SSA gave a memory phi at a handler the version each block throwing to
  it exited with, and let it override the handler's fresh unknown version: a
  handler two protected blocks throw to, one of which stores, read the store
  as having run although the throw may have come before it, and a later pass
  could forward a value the throw pre-empted. The phi merges, from each
  throwing block, the version it was entered with and each it defines.
- `SsaFunction::construct_ssa` matched each placed phi to its rename group by
  its position among the block's phis, which a phi in no group, kept ahead of
  the placed ones, shifted: the kept phi was renamed as a version of the
  placed phi's group and its operands overwritten with that group's values. A
  placed phi is known by its block and group.
- `SsaFunction::reconstruct_values` refused a reconstruction whose handler phi
  is thrown to from a block that redefines the variable; the phi takes the
  value the block was entered with and each value it holds after, as the other
  constructions state it.
- `SsaFunction::construct_at_boundaries` placed no merge at a handler a single
  protected block dominates, the only way in, so a read in the handler was
  answered by the block's last write although the throw may have come before
  it; the handler merges what the block was entered with and each value it
  writes.
- `SsaOp::stack_effect` counts the operand walk, where it kept a table of its
  own beside it that had drifted from it: a faulting vector load that reports
  the elements it read pushes both of its results, a call pops the values
  staged for it on the stack, and a raise pops every lane mask it reads with
  the operands of the operation it is of. An operation pops every value it
  reads and pushes every value it defines, a flags bundle only where it is the
  operation's one result; a copy and a phi touch no stack.

- The verifier reports a reachable use, or a reachable predecessor's phi
  operand, whose value is defined only in a block no path reaches
  (`DominanceViolation`), and an empty block control enters, the entry or a
  block a terminator names (`MissingTerminator`); it skipped both. An empty
  block nothing enters, a pass's placeholder, is still accepted.
- The verifier reports a value an instruction defines read in a block a throw
  from the defining block reaches first, where an instruction at or before the
  definition may throw (a handler reading what its protected block computes
  after a call): the throw left the block without it. The exception-aware
  dominance alone accepted it.
- `SsaOp::may_throw` holds for every operation that reads through a reference
  that may be null (a field's address, an array's length, a virtual method's
  pointer) and for boxing, as it did for a field or element access, so no pass
  moves one out of the clause that catches it; a stack allocation does not
  throw.
- Both operation classifications take `SsaOp::is_terminator` as deciding
  `Control`, so neither can place a terminator elsewhere (`BranchFlags` was not
  `Control`); and `VectorStructLoadReplicate`, a load, is a `MemoryRead` in the
  similarity classification as every other vector load is, where it was a
  `Vector`. The operation tests check, for every variant, that the memory
  similarity classes follow `SsaOp::effects`' kinds.
- `DominatorTree::immediate_dominator` is `None` for a node the entry does not
  reach, as for the entry; no dominance frontier names such a node or is held by
  one.
- `BitSet::insert`, `remove` and `contains` answer for any index, one past the
  length or far past it naming no bit, and the set operations combine sets of
  any lengths by their members; none panics.

#### Constants, folding and operations

- `bits::Reader::copied_value` keeps the extension the operation states where
  it reads past what lies between: a sign extension of a value whose sign bit
  is known clear stays one, where it became a zero extension. A conversion of
  a value's reinterpretation already is a conversion of the value and is not
  rewritten: RV64's `srliw` result, `sext.64(conv.i32.un(w >> 16))`, rewritten
  to read `w >> 16`, parted from the reinterpretation's other reader, and
  narrowing then computed each word twice.

- `ConstValue::relation` orders two floats of one format as IEEE 754 does: a NaN
  is unordered, so `<=` and `>=` are false ordered and true unordered (they were
  the negations of `>` and `<`). Every comparison entry point agrees with it:
  `Machine::compare_values` and `ConcreteStepper::evaluate_comparison` read it
  rather than patching it, `NumericOp`'s comparisons are its, and static
  execution's atomic conditions take `<=` as `<` or `==`.
- `ConstValue::ceq_at` decides two integers of different widths as the order
  comparisons read them, each at its own width: equal where they are one number
  both signed and unsigned, unequal where they differ both ways, unknown where
  the readings disagree (`I8(-1)` and `I32(-1)`). A pair is never both equal and
  ordered.
- Every two-operand integer kernel reads operands of two widths at the wider,
  the narrower extended by its own signedness and carried as the wider is, as
  the wrapping operations already did: the checked forms, signed and unsigned
  division and remainder (and the failures `division_outcome` classifies), and
  `wide_mul`. `I32(7) / I64(2)` is `I64(3)` where it was refused. The machine's
  division under a typed destination reads a carrier of another width alike,
  never at the destination's width, and folds only where the result fits it.
- A `PtrAdd` whose result is a pointer narrower than the machine's (x86's
  address-size override, a script's 32-bit pointer) folds and executes at its
  own width and wraps there: `[eax - 8]` with `eax = 4` in 64-bit code is
  `0xffff_fffc`. Constant folding gave the machine-wide sum, which the narrow
  destination does not hold, and static execution moved the number or the
  address at the machine's width. An address identity under a narrower result is
  unknown.
- A fold whose result is a one-lane vector of a scalar integer destination's
  width is the scalar of the destination's declared type: one scalar has one
  representation, which value numbering keys on. A packed vector of several
  lanes keeps its lanes for the lane consumers that read them. A bit count
  (`popcnt`, parity, either scan) folds to a constant of its destination's
  declared integer type, whichever count it is.
- A predicated vector operation whose known mask leaves every lane inactive
  folds to zero or to its passthrough without evaluating the operation:
  `vsqrtss{k1}{z}` with `k1 = 0` folds whatever the rounding mode, and a masked
  divide whose divisor lanes are all inactive zeros folds. One whose kernel
  declines the whole vector (a division by zero in an inactive lane, a rounding
  one lane leaves open) computes each active lane alone, so a lane the mask
  leaves inactive never keeps the others from folding; one whose lanes read
  other lanes folds only where every lane is inactive. A scalar form's mask
  governs its lowest lane alone, the rest coming from its first operand.
- The lane high multiplies (`MulHigh`, `MulHighRound`, the doubling ones) are
  exact at 64-bit lanes whatever the signs, and decline wider lanes rather than
  panicking at 128 bits.
- `VectorBinaryKind::reads_rounding` holds for the negated product and the
  absolute difference: the program's rounding mode reaches `MulNegate` and
  `AbsDiff` lanes, and float lanes fold both (`vnmul`, `fnmul`, `fabd`,
  `vabd.f32`), the product or difference rounded, then its sign flipped or
  cleared. They folded nothing.
- A float-converting whole-value kernel may raise
  (`SsaOp::may_raise_float_exceptions`), and a `float.raise` over it folds:
  `FloatToIntModular` raises as the truncating signed conversion to its width
  does (AArch64 `fjcvtzs`, RISC-V `fcvtmod.w.d`), and `FloatToDecimal` as
  `RaisingArithmetic::ToDecimal` states. They raised nothing a host did not
  state through a stand-in conversion.
- `ValueRange` has one spelling of unconstrained, `Top`, which an interval
  unbounded both ways now is wherever one is formed; and one join, the hull of
  every piece of its operands, so a join's answer no longer depends on how its
  operands were represented or grouped.
- Memory optimization reads a load wider than a machine word from the stores
  that tile it, as their concatenation low part first (an x87 extended float
  built by a significand store and an exponent store); one tiled only by what
  narrower loads of the same memory read stays a load. It reads a part of a
  stored value no integer holds as its slice of the value's bits (an extended
  float read back as its significand and its exponent). Both gave up, as every
  composition wider than 64 bits did. Constant folding concatenates and slices
  into a scalar as wide as the result, as it did into a vector.

#### Control flow and passes

- Structuring closed a `do`/`while` without its latch where the body reached
  the latch only from inside a region of its own, by the latch's statements
  copied and then `continue` or by a goto out of a loop inside it: the latch was
  placed again outside the loop, reached by a goto back into it, and its test
  printed twice. The loop places its latch last, and an arrival in tail
  position runs on into it instead of its copy and `continue`.
- Dead-code elimination gave a phi operand a call left undefined the
  lowest-numbered sibling available on its edge, so the value a clobbered
  register took into a join hung on how values happened to be numbered: a
  function constructed with another value standing for a location's entry
  merged the location's entry value where it had merged the value its path
  last held. It takes the sibling the path held last: the definitions
  available at the edge lie on one path of the dominator tree, and the
  deepest, the later within a block, is taken.
- `decide::taken_target_known` decides a `Branch` from what is proved of its
  condition, as it documents: a range that excludes zero, or residues that do,
  take the true arm, where only a single known value decided it. A flag test
  reads the whole range of the result that set its flags, where only a single
  known value decided it. Constant propagation decides a flag test again when
  that result moves, where it decided it once, on whatever the result was
  worth when its block was first reached.

- The range analysis reaches a protected block's handlers whatever the block's
  terminator: a `try` block ending in a branch, a jump or a return reached its
  handler only where another block's terminator named it, and the handler's
  code read as unreachable. It decides a constant branch in the entry block,
  where it took every arm of the entry block's terminator; and a branch on a
  value that cannot be zero, negative ones too, takes its true arm.

- Control-flow simplification no longer folds a switch whose other cases loop
  back to its block into a jump to its one other target: the loop it deleted ran
  until its selector left the cases (a counting loop returned its first count, a
  wait loop stopped waiting).
- A branch on a flags word the code composes of flag bits (`SsaOp::MergeFlags`,
  `SsaOp::InsertFlag`) is decided by the bit its condition tests: a static
  execution decides it where the word's bit is known, as a flag read of it does,
  and the decider the range pass, jump threading and constant propagation share
  no longer reads the word as the result of arithmetic (a word with only its
  zero bit set read as a nonzero result, and `jz` was not taken).
  `SsaFunction::flag_source` returns `None` for such a word.
- `ConstantPropagation` starts every input (an argument, a register live on
  entry, a local the entry holds) as an unknown value, so a branch on one runs
  both arms instead of stalling with neither. It decides `BranchCmp`,
  `BranchFlags` and `Switch`, not only `Branch`, through `analysis::decide`,
  waiting only while an operand the terminator reads is uncomputed; a value a
  loop carries unchanged keeps its constant, where every back edge's operand was
  taken as varying.
- `ReachingDefinitions` starts with every input defined at the entry (an
  argument, a register live on entry, a local the entry holds), and no longer
  with a version-0 local an instruction defines.
- A `Switch` on a negative selector takes its default in every decider: read
  unsigned, it lies past every case.
- Jump threading's rule against entering a loop past its head judges the
  reroutes each predecessor's rewrite applies (the protected-region and phi
  checks included), not the proposals: a loop no longer gains a second entry
  when a region refuses some of its reroutes.
- Duplicate merging leaves a copy whose rows may throw unmerged where it and its
  original lie under different exception clauses.
- `canonicalize` drops a phi operand from a removed block no kept block flowed
  into, rather than attributing its value to another edge.
- Global value numbering keys a value by its declared type too, so a value leads
  only values of its type and a later one alike is merged with the earlier.
- The `clz` zero-test identity requires the tested value to be as wide as its
  count; reassociation leaves floating-point chains alone, judged by type and
  constant.
- Points-to takes a `Select` as either of its arms, as a phi is either of its
  operands, instead of escaping both and pointing anywhere.
- Structuring reads a block as a two-way test only where it ends in two edges to
  two blocks: a dispatch reaching two blocks by more edges recovers as a
  `switch` whose arms name their selectors, where it read as an `if` or a loop's
  `while` test whose condition no printer can state. A `switch` over a value
  read unsigned lists its cases in that order: `0xffff_ffff_ffff_ffff`, held as
  `-1`, comes after `1` and `2`, not before them.

#### Static execution

- A static execution enters a callee with the view of a register it reads: a
  callee that reads `ebx` of the `rbx` its caller holds is entered with its low
  32 bits, where it was entered with the 64-bit value as its 32-bit entry and
  computed nothing from it.

### Removed

- **Breaking.** `FunctionRoots::raise_reaches`, superseded by `EhDominance::raise_reaches`, which keeps what each block raises to.
- **Breaking.** `FrameAnchors::in_entry_word`, superseded by
  `FrameAnchors::always_within` over the entry word's extent.
- **Breaking.** `SsaEffectKind::Atomic`: an atomic access's kind is its
  direction, and its atomicity its semantics (`SsaEffects::is_atomic`); a
  monitor's enter and exit read and write the lock state (`ReadWrite`), with
  acquire and release ordering.
- **Breaking.** `analysis::place_pruned_phis` and `phis::PhiPlacementConfig`:
  where phis go is decided by SSA construction, which every construction
  shares, the merges at handler entries included.
- **Breaking.** `SsaEditor::replace_uses_within`, superseded by
  `SsaEditor::replace_uses_past`, which takes the regions as dominated blocks
  with a value each, so a value equal to others past many branches is rewritten
  once.
- **Breaking.** `EventListener::recorded_count`,
  `EventListener::count_by_kind_since` and `EventLog::count_by_kind_since`: an
  offset into the events names nothing once the log stops keeping them;
  `EventListener::counts` and `EventCounts::since` give the same delta from the
  counts.
- **Breaking.** `liveness::compute_live_in_blocks`: `GroupAccesses::live_in`
  answers a group at a time, exactly, where it treated every block reading a
  group as live into, whatever came first.
- **Breaking.** `operands::peel`: `SsaFunction::peeled` reads the same chains,
  each once.
- **Breaking.** `SymbolicExpr::combining_reaches_limits`, which held a fixed
  node count and depth: `SymbolicExpr::combining_exceeds` checks a parent's
  operands against the node limit it is given.
- **Breaking.** `address_origins` and `for_each_reach`: `Reaches::origins` and
  `Reaches::for_each` resolve on one function's resolutions, keeping what each
  value resolved to, and report what they ran out of.
- **Breaking.** `SparseDenseRun::reached_fixpoint`: a run that does not reach
  its fixpoint is an `Unfinished` error.
- **Breaking.** `BitSet::contains_checked`, `BitSet::insert_checked` and
  `BitSet::union_growing`: `contains`, `insert` and `union_with` answer for any
  index and length.
- **Breaking.** `SsaRollbackPolicy`, `SsaEditOptions::rollback` and
  `SsaEditOptions::with_rollback`: every session restores on failure.
- **Breaking.** `SsaFunction::take_edit_failure`: no session leaves a failed
  edit applied.
- **Breaking.** `GroupPolicy::GroupThenIsolate`, which isolated a rolled-back
  group for diagnosis only: `GroupPolicy::Group` isolates on every rollback.
- **Breaking.** `analysis::patterns` (`PatternDetector`, `DispatcherPattern`,
  `SourceBlock`, `OpaquePredicatePattern`, `PredicateResolution`): no pass or
  host read them.
- **Breaking.** `ValueRange::union`: `ValueRange::join` is the one join of two
  ranges.
- **Breaking.** `ConstEvaluator::with_max_depth`: the evaluator walks
  definitions iteratively and computes each once, with no depth to bound.
- **Breaking.** `Target::operand_width`: every operation computes an operand at
  its type's own width (`Target::bit_width`), which the verifier now holds every
  scalar operation's operands to. A host whose operations widen what they read
  states each widening as an `IntConv` of the narrow value.
- **Breaking.** `SsaOp::Phi`: a phi is only its block's `PhiNode`
  (`SsaBlock::phi_nodes`).
- **Breaking.** `SsaEvaluator` (`analysis::evaluator`), with `EvaluatorMark`
  and its checkpoints and rollback: `ConcreteStepper` (`analysis::stepper`)
  steps concrete values along one path, with `ExecutionTrace`, no longer
  generic, and `ControlFlow`; `SymbolicEvaluator` builds the expression trees
  the constraint solvers read.

## [0.7.1] - 2026-11-24

Fixes to analyses that read an operand at a width or signedness other than its
own. A host whose operations mix widths (a bytecode evaluation stack holding
narrow values as 32-bit integers) had comparisons decided, remainders reduced
and offsets folded wrongly.

### Fixed

- **Comparisons are decided in the comparison's window.** Predicate analysis
  decided constant comparisons, range orderings and sign facts from each
  operand's own value, so the unsigned 32-bit maximum tested for equality with
  a signed -1 was decided unequal. Every such decision now goes through
  `decide_operands`, which views both operands as the comparison reads them.
- **Strength reduction reads a signed remainder's dividend signed.** A
  dividend whose range is non-negative only as an unsigned value no longer
  turns a signed remainder by a power of two into a mask.
- **Address arithmetic wraps an integer at its own width.** Displacements and
  constant bases of integer values wrapped at the pointer width, so a 64-bit
  sum on a 32-bit target, or a 32-bit sum on a 64-bit one, folded to the wrong
  offset and could be dropped as a round trip.
- **Reassociation keeps a folded constant's type.** The sum of two shift counts
  of different widths, an `int32` 44 and an `int64` 7, was written as an
  `int64` into the `int32` variable that held the first.
- **Nothing is narrowed into a truth value.** A Boolean holds 0 or 1 however
  many bits store it. `ConstValue::from_bits_of_type` of a Boolean type now
  gives `True` or `False`, or `None` for other bits, instead of an integer of
  the Boolean's width; and phi narrowing no longer truncates a wide value into
  a Boolean's type. A comparison with a widened Boolean, or a join of one with
  a byte, had been narrowed to a Boolean holding 255.

### Changed

- **`Target::operand_width` states the contract the analyses keep.** Every
  analysis reads an operand at its type's own width; a host whose operations
  widen narrow operands states each widening as an `IntConv`, and a wider
  answer from the hook only makes the verifier accept mixed widths.

## [0.7.0] - 2026-11-23

A static execution engine, an operation set that states every ISA's semantics
exactly (no opaque native operations), and a points-to and memory model over
the bytes of objects. The analyses take their host facts (machine, image, call
models, budgets, interrupt) from one `AnalysisContext`, exceptions are edges of
the one control-flow graph, and a host's facts travel inside the IR. Most
modules below the IR are new. The breaking changes are to the IR, the analyses
0.6.0 shipped, pass scheduling, and an API cleanup that gives every function
its owner: a pass is its struct, an analysis that threads state is a view, and
no forwarding or alias functions remain.

### Added

#### Static execution (`analysis::execution`)

- Runs a function over partially known inputs, through the calls its host
  models, and states what holds (`StaticExecution`, `StaticFacts`,
  `ExecutionHost`, `CallModel`, `ModelCall`, `LibraryModel`).
- Findings, never refusals (`Finding`, `FindingKind`): accesses past an
  object's extent, use of storage whose lifetime ended, bad releases
  (`FreeOutcome`, `ReleaseFault`) and reads of bits no write reached (`Marks`),
  each with its evidence (`FoundObject`, `Witness`, `Decision`, `Decisions`).
- An object model: pointer provenance, extents and their source
  (`ExtentSource`, `ObjectExtents`, `StorageObject`), heap lifetimes
  (`Lifetime`), allocation sites (`Memory::locate`), allocator families and
  heaps (`AllocatorFamily`, `Allocator`). Stack writes are proved only inside a
  frame the host attests (`ExecutionHost::stack_extent`,
  `realigned_stack_extent`, `RealignedExtent`).
- Library models, serializable under `serde`: allocation, reallocation,
  duplication, deallocation, page protection, heap creation and destruction,
  identity routines, and routines that write data but no code
  (`LibraryModel::WritesData`, `DataWrites`, `ArgumentSet`, `printf_writes`),
  with the conditions a call must meet and the failure values it may deliver
  (`Conditions`, `Delivery`, `Pages`, `AllocatedProtection`).
- C++ exceptions run as an Itanium personality routine runs them (`Throw`,
  `Rethrow`, `Resume`, `BeginCatch`, `EndCatch`, `Exceptions`, `Thrown`,
  `SsaExceptionHandler::selector`); a call stated never to return runs the
  host's model of how it leaves.
- Code a run writes: a later entry into changed bytes switches into the code
  lifted from them (`InstructionSources::record_change`, `EnteredCode`,
  `Resumption`, `CodeRefusal`). Returns by their contract (`ReturnContract`,
  `EnteredReturn`, `UnknownReturn`) and through the return word
  (`ReturnTransfer`), with the registers a host names at each resume, handover
  or entry (`MachineStates`, `MachinePoint`, `StatedRegister`, `Widening`).
- Exception handlers, conditional traps, block and string operations, vector
  masked, gathered, faulting and segment accesses, lane-controlled computations
  (`ir::ops::controlled`: `LaneExecution`, `LaneOperand`) and atomics over
  private storage.
- Path refinement by each fork's condition (`Equality`, `IntegerBits::bounded`,
  `ExecutionUsage::infeasible_paths`); per-byte budgets
  (`Budget::ExecutionSteps`, `ExecutionBlockBytes`, `ExecutionDepth`);
  `ArgumentBytes::bound` and `complete`; `SsaFunction::release_execution_operands`.
- Protection a program changes itself, per page and per path
  (`InstructionSources::permissions_over` and `protection_changed`,
  `CodeMemory::instruction_permissions_over`, `protection_changed` and
  `image_unwritten`): a write is admitted where a change made the bytes
  writable, and image bytes a change covered are served or proven from the
  image only while no write reached them. A kernel's protection call returns
  zero or a negated `errno` at the pointer width
  (`ProtectionResult::ZeroOrNegatedErrno`, `returned`, `kind`;
  `ModelValue::Offset`).
- A store into storage the image or the write guard says may not be written
  faults its path, as the machine faults it (`FindingKind::ReadOnlyWrite`): the
  path ends at the store, the finding records the bytes it reached, it counts
  among the run's traps, and a handler that may catch it receives the raise. A
  write that may not happen (a lane an unknown mask may leave alone, a direction
  a block may not take) and a model's write refuse the root.

#### Operations, constants and evaluation

- The operations every ISA needs, stated typed: contractions
  (`SsaOp::Contract`), computations over a `Kernel` (`SsaOp::Compute`), float
  raises, rounding environments as operands, typed atomics (`AtomicCmpXchg`,
  `AtomicPairCmpXchg`, `AtomicLockRmw`, `AtomicCondRmw`, `AtomicPairRmw`,
  `AtomicCheckedRmw`), directed block operations (`CompareBlk`, `ScanBlk`,
  `LoadBlk`, `MoveBlk`), variadic arguments (`ArgNext`, `ArgStep`), CIL's typed
  references and `MemoryOp::Write`. `SsaOp::stated_type` and
  `SsaOp::folds_results` ask an operation what it states.
- Every float format as a constant (`FloatFormat`, `FloatBits`,
  `ConstValue::Float`), folded exactly through `rustc_apfloat` under the
  target's `FloatRules`, subnormal flushing included; vector constants of any
  width up to 16384 bits (`VectorConst`) with every lane operation folded.
- Constant folding of AES, SHA-1, SHA-2, SHA-512, SM3, SM4, GHASH, GF(2^8),
  CRC-32, carry-less products, bit deposit and extract and decimal adjusts,
  each tested against its standard's known answers.
- `analysis::Machine` (pointer width, byte order, float rules, division
  outcomes `ir::division`, misaligned access) with `Machine::evaluate` and
  `evaluate_results` as the one constant evaluator; `ir::evaluation`
  (`Evaluation`, `ArithmeticTrap`), so a fold keeps a trap that still executes;
  operand layouts for a host that evaluates operations itself (`OperandLayout`,
  `Destination`).
- `ir::integer`: 1- to 128-bit integer types with exact checked conversions
  (`IntegerType`), their known bits (`IntegerBits`) and `BitWidth`, which owns
  a width's low-bit masks. `ConstValue::same_integer` and `relation`;
  `ValueRange::window` and `read_bounded`.
- `ConstValue::native` (a signed integer at a pointer width) and
  `ConstValue::symbol_relation`, which decides a comparison of two symbols as
  the addresses `Target::symbol_address` gives them; `SsaFunction::symbol_of`,
  the symbol a value holds through the conversions that keep its bits.
- `ir::content`: an operation's and a constant's semantic content as a
  versioned canonical byte stream (`write_content`, `ContentSink`);
  `target::layout` (`TypeLayout`, `StorageLayout`, `BooleanStorage`).

#### Memory, points-to and the image

- Points-to over the bytes of objects (`pointsto::Object`: frame, caller,
  image, allocation), with escape, call models and call effects, kept with the
  function (`SsaFunction::solved_points_to`). Call effects on every call
  (`CallEffects`, `CallMemory`, `CallAccess`, `CallLocation`, `Capture`).
- Memory SSA footprints (`pointsto::Footprint`) and regions (`MemoryRegion`,
  `MemoryRegion::is_apart_from`, `MemoryDefSite::Image`);
  `MemorySsaStats::call_count`; `PointeeExtent::at_call`;
  `FunctionAnalyses::call_escape`.
- `analysis::image` (`ImageData`, `Mutability`, `ReadOnlyExtents`,
  `ReadOnlyOverlay`): loads of read-only image data fold to their bytes, and a
  read of storage the loader maps cannot fault. `analysis::frame`
  (`FrameAnchors`, `CellKey`, `FrameEscape`) and `analysis::reach`
  (`for_each_reach`, `Reach`, `LoadedValues`, `address_origins`).
- `FunctionAnalyses::memory_ssa` (`Analysis::MemorySsa`): a function's memory
  SSA, built once over the points-to relation the analyses keep.
  `MemorySsa::build_with_cfg` takes that relation as a closure, asked only
  where a footprint can set two locations apart, and
  `passes::memory::unread_loads` and `dead_frame_stores` read the function's
  `MemorySsa`.

#### Analyses

- `analysis::context` (`AnalysisContext`: machine, image, call models, budget,
  interrupt), `analysis::budget` (`Budget`, `WorkBudget`, `Exhaustion`,
  `EventKind::BudgetExhausted`) and `interrupt` (`Interrupt`,
  `NeverInterrupted`, `Latch`, `PipelineReport::interrupted`).
- `analysis::guards` (`GuardFacts`, `GuardReader`, `Question`, `Definitions`,
  `GuardFacts::phi_on_way`), `bindingtime`, `demand` (the inputs and effects an
  observation depends on, by role), `bits` (known bits, `Reader`,
  `DemandedBits`), `congruence`, `doubleword`, `distribute`, `mba`, `rotate`,
  `byteswap`, `select`, `reshape`, `flags`, `records` (`RecordLayouts`),
  `folding` (`FoldForest`), `webs` and `copies::ParallelCopy`.
- `analysis::symbolic::SymbolicInstance`, so symbolic expressions never equate
  two runs that could differ; `analysis::dataflow::solve_sparse_dense`;
  `Classes`, a disjoint-set forest over small integers.
- `Congruence::step` (how far apart the values of a set lie, so a host can tell
  accesses at `i`, `i + 1`, ..., `i + 7` interleave), `Doubleword::regroup`
  (`Regrouping`, `Composed`), whose algebraic fold reads a double-width sum of a
  value's two halves as the value, and
  `DominatorTree::nearest_common_dominator`.

#### Passes, pipelines and the IR

- New passes: `moot`, `unthread` (`DuplicateMergingPass`), `arms`
  (`ArmMergingPass`), `rejoin` (`LoopRejoiningPass`), `demand`
  (`DemandedBitsPass`), `passthrough` (`UnreadPassthroughPass`), `residual`,
  `calltarget` (`ConstantCallTargetPass`), `switchbounds`
  (`SwitchBoundsPass`), `equalities` (`EqualityPropagationPass`) and `idle`
  (`IdleLoopPass`).
- Pass pipelines: `FunctionPass`, `ModulePass`, `PassEnv` (`record`,
  `exhausted`, `ranges`), `FunctionPipeline`, `PipelineSpec`, `PipelineReport`,
  `scheduling::presets`, `PassScheduler::run_once` and `FailurePolicy`;
  `EventBuilder::new`; one round for a host driving its own fixpoint
  (`DeadCodeEliminationPass::run_iteration`,
  `ControlFlowSimplificationPass::run_iteration`,
  `CopyPropagationPass::{propagate, run_iteration}`, `WorkBudget::rounds`);
  `passes::deadcode::live_values`; `SsaFunction::refutations`.
- SSA construction for front ends (`SsaFunction::construct_ssa`,
  `finish_construction`, `SsaConstructOptions`, `ConstructionReport`,
  `BoundaryRecorder`); host facts carried in the IR (`Target::VariableFacts`,
  `InstructionFacts`, `FunctionFacts`); instruction identity (`InstrId`); block
  provenance per edge (`BlockProvenance`).
- Calls that return several values: `CallData::results` (`CallResult`,
  `CallData::with_result`) and `SsaOp::Return::results`
  (`SsaOp::returns_results`), each under the key naming where the callee leaves
  it, as a callee leaving an integer in `eax` and a character in `edx` returns
  both. Static execution binds each to what the callee's return handed back
  under its key (`State::hand_back`, `State::take_handed`); points-to reads a
  modelled call's as pointing anywhere. A call or return with results encodes
  under a tag of its own, so one returning a single value keeps its digest.
- The exception value model: phi operands per edge kind (`PhiEdge`),
  runtime-supplied values (`SsaOp::RuntimeValue`), `finally` flow
  (`FinallyFlow`) and exceptional webs.
- Editing: `SsaEditor::replace_uses_within`, `constant_at_exit` and `unrotate`;
  `CheckedReplaceResult::took`.
- Structure recovery: `switch` from comparison trees, fall-through cases, guard
  clauses, join and loop splitting, edge blocks, polar conditions and repeated
  tests (`StructureOptions`, `Structured::repeats`,
  `Structured::drop_onward_gotos`), and the region tree's own
  operations (`Region::sequence`, `gotos`, `statements_in_conditions`,
  `Predicate::statements`, `CaseTest::decides`).
- `VarMap`, `VarSet` and `RenameGroups` for far variable ids;
  `graph::Adjacency`; `BlockLiveness`; `SsaFunction::shrink_to_fit`;
  `AnalysisCache::bounded`; the traversal iterators are exported
  (`DfsIterator`, `BfsIterator`, `DominatorIterator`).

### Changed

#### IR (breaking)

- `SsaOp::Call(Box<CallData>)` replaces `Call`, `CallVirt` and
  `CallIndirect`, with a `Callee` (`Direct`, `Virtual`, `Constrained`,
  `Indirect`), stated effects, tail calls and staged stack values.
- Every memory operation carries `AccessQualifiers` (address space,
  permission, locality, volatility, alignment); the CIL prefix operations are
  gone.
- `ConstValue::Float(FloatBits)` replaces `F32` and `F64`;
  `ConstValue::Vector` holds a `VectorConst`. Vector operations state their
  lanes, and float operations their format and rounding; an inexact result
  folds only under a rounding something states.
- `SsaOp::Return` carries `state` (a boxed slice), `transfer` and `results`
  (`returns` and `returns_with` are no longer `const`); `LocalAlloc` carries `zeroed`,
  `FpClassify` a `FloatClassLayout`, and `CopyBlk` and `InitBlk` a direction.
- An address's base is an `AddressBase`; `AbsoluteUse` is `AddressUse<u64>`.
- One control-flow graph (`SsaCfg`) carries normal and exceptional edges;
  `EhCfg` is gone.
- `SsaFunction::rebuild_ssa` is gone: front ends construct with
  `construct_ssa`, and passes that edit edges repair with `reconstruct_values`
  and declare it (`SsaEditor::declare_repaired`); `modification_scope` has no
  default.
- The verifier rejects more malformed IR at `VerifyLevel::Quick`;
  `SsaFunction::validate_indices` runs the bounds scan alone.
- `SsaFunction::purity` reports `MethodPurity::MayThrow`; `LoadArg` is a
  memory read. `Rewiring::inherit_rename_group` takes whether the substitution
  took. `SsaEditor::route_through` takes `via`.
- `analysis::loop_analyzer` is `analysis::loopanalyzer`; every item is `pub`
  in a private module and re-exported where needed; public hash containers are
  `FxHashMap` and `FxHashSet`.

#### Context, analyses and scheduling (breaking)

- `AnalysisContext::new` takes a `Machine`; a pass host states one context
  (`SsaPassHost::context`), `PassEnv::new` takes it, and `FunctionAnalyses`
  keeps it.
- `MemorySsa::build` and the memory pass take the context;
  `pointsto::solve` and `analyze_function` take a `WorkBudget` and the call
  models, and `analyze_function` returns an `Arc<PointsTo>` (an exhausted solve
  answers "anywhere"); `evaluate_const_op` is `Machine::evaluate`; `structure`
  takes its `StructureOptions` outright, and `StructureOptions` has a
  `statements` field, the statements each block prints (`StructureOptions::bare`
  leaves it empty); `structure_ssa` counts each block's rows.
- Every fixpoint bound is a `WorkBudget` kind; the per-pass iteration fields
  of `PipelineConfig`, `TaintConfig::max_iterations` and the
  `DEFAULT_MAX_ITERATIONS` constants are gone, and the bounded passes are unit
  structs.
- `MemoryLocation` gains `Escaped`, `CallLocation` gains `Frame`, and
  `MemoryOp::Call` models a stated call. `CallEscape` shares an
  `Arc<PointsTo>` and has no lifetime.
- Value ranges are cached per function state (`RangeFacts`, `PassEnv::ranges`);
  `ranges::analyze` returns `Result<ValueRanges, Exhaustion>`; `range_at` is a
  method of `GuardedRanges`.
- `interproc::solve` returns a `SolveOutcome` and supports bidirectional
  transfers (`SummaryFlow`).
- `PassScheduler` requires `SsaFunction<T>: Send`, commits parallel results in
  method order, and passes declare their guarantees through `Declared` and
  `Target::capability`.

#### Functions and their owners (breaking)

A function that works on one thing is that thing's method, state threaded
through several helpers is a view, and a pass is its struct:

| Before | Now |
|---|---|
| `passes::<pass>::run(...)` | `<Pass>.run(&mut ssa, &PassEnv::new(&method, &events, context))` |
| `address::normalize_address`, `compare_addresses`, `alias_keys_for_function`, ... | `AddressWalk::new(ir, ptr_size)`: `normalize`, `compare`, `alias_keys`, ... |
| `address::const_i64`, `const_u64`, `const_value_i64` | `SsaFunction::const_i64`, `const_u64`, `ConstValue::resolved_i64` |
| `bits::known_bits`, `known_constant`, `redundant_mask`, ... | `bits::Reader::new(ssa, constants)` methods |
| `doubleword::{fold, store_pair, wide_load, one_value}` | `Doubleword::new(ssa, constants, machine)` methods |
| `MemorySsa::classify_memory_operation` | `MemoryLocator::new(ssa, ptr_size).classify` |
| `GuardFacts::equalities`, `Question::is_boolean`, `GuardFacts::of_reading` | `GuardReader::equalities`, `Definitions::is_boolean`, `GuardFacts::of(.., memory)` |
| `RecordLayout::field_of(&layouts, ..)` | `RecordLayouts::new(&layouts).field_of(..)` |
| `execution::Value::constant_bytes` | `ConstValue::payload_bytes` |
| `Machine::evaluates_results(op)` | `op.folds_results()` |
| `ResidualSize::measure(function, budget)` | `ResidualSize::measure(function, budget, cancelled)` |
| `algebraic::narrow_phis(ssa, method, events, ptr_size, ..)` | `algebraic::narrow_phis(ssa, env, reads_narrow)` |

#### Behaviour

- Range propagation models conversions, bitwise operations and wrapping,
  refines through every branch kind, bounds a value through the copies,
  conversions and offsets a guard compares, and decides by congruence modulo
  64. Every conditional-branch kind is decided by the range, predicate,
  threading and control-flow passes.
- Two symbols compare as the addresses `Target::symbol_address` gives them, in
  constant folding, the range analysis and `passes::decide`: one address loaded
  twice is equal to itself, the difference of two is the distance between them,
  and a branch or flag test over the two is decided. A signed ordering of two
  addresses, and a symbol the target gives no address, stay undecided.
- The memory pass forwards across stated calls, composes values stored in
  parts, and removes frame-exit, unread and stack-probe stores; the predicate
  pass decides guards, selects and null checks of placed symbols;
  `algebraic` joins a phi whose operands all name one place.
- `unthread` merges blocks a compiler copied or threaded back, un-rotates
  rotated loops, and routes a loop's break through the test after it; structure
  recovery places shared code, tails, loop exits and nested conditions without
  gotos and follows a loop to where its ways out meet. On dash, each step
  removed gotos and added none to any function.
- `unthread` merges the alike tests a compiler copied into a loop's two ways
  in, so the loop is entered at one test, and a copy that jumps past a test
  reading a phi none of the copied rows reads. `structure` leaves out each
  `goto` that only runs on to a `goto` to the same block, and weighs code it
  places more than once against the gotos it saves, at 16 statements a goto: on
  RISC-V dash, `readtoken1` prints `parsesub`'s stack push once instead of
  twenty times, in 1,181 lines instead of 1,986, for 22 more gotos.
- A pipeline run stops once every pass has seen the function as it stands, and
  asks its interrupt before and after every pass.
- Performance: `moot` makes about half the states and holds far less (the
  largest Windows system-library searches from 4.5-6.5 GB to 1.4-3.3 GB);
  `demand` shares one dependency table per body (414 s to 195 s of CPU on a
  system library); Memory SSA interns its locations; the verifier reads a
  function in one walk; the range pass joins phi operands once (a 900 s
  timeout now 54 s); `structure` decides the code ending the function once per
  recovery (a 2000-deep nest recovers in a third of the time); internal tables
  use `rustc-hash`.

### Removed

- The free pass functions (`passes::<pass>::run`, `controlflow::run_iteration`,
  `copying::run_iteration`, `deadcode::{run_iteration, run_global}`,
  `calltarget::direct_constant_calls`, `switchbounds::prune_switch_cases`): see
  the table above.
- Forwarders and second names: `symbolic::expr::evaluate_unary_typed` and
  `evaluate_binary_typed` (use `NumericOp::evaluate_unary` and
  `evaluate_binary`), `consts::scalar::convert_integer` (`IntegerType::convert`),
  `SsaEvaluator::set_symbolic_expr` (`set`), `PassTransaction::run_one`
  (`run_group`) and `PhiAnalyzer::find_phi_defining`
  (`SsaFunction::find_phi_defining`).
- The opaque and redundant operations: `SsaOp::NativeOpaque`, `FlagAdjust`,
  `ComputeFlags`, the per-family vector, mask, predicate and tile operations
  `Contract` and `Compute` replace, `BlockString`, and the untyped atomics
  (`CmpXchg`, `AtomicRmw`, `WideCompareExchange`).
- `SsaFunction::{mark_preserved_dispatch_var, is_preserved_dispatch_var,
  has_preserved_dispatch_vars}`, which no pass honoured;
  `pointsto::SYNTHETIC_LOC_BASE` and `copying::protect_sole_local_defs` (now
  private); `analysis::symbolic::ops` (use `NumericOp`), `GraphError` (use
  `Error`), `memory::MAX_MEMORY_SSA_CELLS`,
  `FunctionRoots::exception_entry_values`, `TaintAnalysis::forward_only` and
  `bidirectional`.

### Fixed

- Range analysis: a select's arms are read where each is chosen (`min(n, 8191)`
  is `[0, 8191]`); an unsigned order bounds below as well as above; `<=` and
  `>=` were read as the wrong arm, after which threading deleted live blocks; a
  63-bit window was read through `i64::MIN`; a zero-bit width no longer
  overflows a mask shift (`BitWidth`).
- The opaque-predicate pass reads an operand's constant through copies in
  every probe, never through a width conversion; it no longer reads an order
  through a wrapping subtraction or decides `x < x` for a NaN.
- Reconstruction gave a throw the value its block ends with, reset loop
  variables to their pre-loop value, and kept a location's first write of two;
  edges were rerouted into exception regions, and handlers reached from a
  second clause, finally flow and handler-entry phis were mishandled.
- A load of a slot whose address escaped was resolved to the slot's value;
  `CallEscape` let addresses stored to memory escape no call; the evaluator
  kept fields across calls; Memory SSA and points-to read a constant-counted
  reach (`memcpy(dst, src, 208)`) as unbounded; machine queries counted as
  memory reads.
- Constant folding of `div.un`/`rem.un`, shifts by wide counts, rotates,
  booleans and binary32/binary64 NaNs; `simplify_op` folded away division traps.
  `SsaEvaluator`, SCCP, backward dataflow and loop analysis mishandled NaN,
  handler reachability, unsigned comparisons and fused branches.
- Address normalization overflowed the stack on long constant chains and lost
  scaled-index bases; malformed IR is reported instead of panicking or
  allocating gigabytes.
- `SsaEditor::merge_duplicate` dropped the facts of the copy's rows;
  `set_op_preserving_type` and `remap_variables_preserving_type` replaced an
  instruction's recorded type with the host's answer for the new operation.
- Phi narrowing and the predicate pass's restating of a join read a definition
  site without confirming the variable is defined there; both now use the
  guarded lookups (`find_phi_defining`, `recorded_definition`).
- `StructureMetrics::gotos` and `Structured::labels` missed a `break` or
  `continue` C can only write as a goto; both are now `Region::jumps`.

## [0.6.0] - 2026-09-04

Structured control-flow recovery arrives: any control-flow graph becomes a tree
of statements, total by construction, with the exception model rebuilt
underneath it - a clause is now three typed block ranges instead of five loose
indices, and one exception-aware flow view replaces five hand-written copies of
the same loop. An address becomes a value the IR can carry, so a function,
global or import stays distinguishable from the integer it lowers to. And the
native taxonomy gains an identity per instruction where it had one per class,
with an operation table that keeps those identities injective.

The defects fixed alongside share a shape with the 0.5.0 set, one step further
out: a fact about the function *asserted from metadata* rather than established
against the IR as it stands. A leader assumed to be available everywhere it was
found. A phi identified by an origin that does not identify it. A block index
taken from a def site, a phi operand, or an exception table and used to index a
set sized for the current CFG.

### Added

- **`analysis::structure`** - structured control-flow recovery: loops classified
  by where they test, multi-way branches, protected regions with their handlers,
  and conditions spanning several blocks (`Predicate`), which is what turns two
  nested branches back into `a && b`. Total by construction, with `Region::Goto`
  as the fallback for edges no structured form expresses, so quality is a count
  (`StructureMetrics::resized_inputs` and `depth_limited`) rather than a
  precondition.

- **`analysis::structure::BlockSet` and `StructureOptions::max_depth`** - the two
  types that make the recovery total. `BlockSet` carries the index domain it was
  built for, so `contains` is total over every `NodeId`; `max_depth` (with
  `DEFAULT_MAX_DEPTH`) bounds the recovery's stack *and* every later traversal of
  the result, the derived `Drop` and `Clone` included, and caps how many blocks
  one condition may fold. Reaching either costs quality, never correctness.

- **`ProtectedHandlerKind` and `HandlerFilter`** - the input side of a handler,
  split from `HandlerKind`, which now describes only a recovered one. A filter
  expression rides `ProtectedHandlerKind::Filter`, so a filter without an
  expression and an expression on a `finally` are unrepresentable.

- **`analysis::recovery`** - the bridge from an `SsaFunction` to that recovery.
  `structure_ssa` reads the exception table into `ProtectedRegions`, derives
  condition-only blocks from instructions, and returns `Recovered`: the tree
  *and* the clauses it could not convert (`RejectedClause`, `ClauseRejection`).
  Clauses sharing a try range become one region with several handlers, so
  `try/catch(A)/catch(B)` does not lose a catch.

- **`compute_post_dominators`, `control_dependences` and `ReverseGraph`** in
  `graph::algorithms`, with `PostDominatorTree` and `ControlDependences` - the
  results are indexed by the original nodes, over a reversed graph rooted at a
  virtual exit so a function with several returns, or none, still has one.
  `immediate_post_dominator` is the single bounds guard, and `strict_controllers`
  is the answer a doc sentence could not give: under Ferrante-Ottenstein-Warren a
  loop header lies in its own post-dominance frontier, so walking `controllers`
  as a parent chain does not terminate. `DominatorTree::is_reachable` exposes
  reachability the tree already knew, instead of a second BFS.

- **`analysis::exceptions`** - one exception-aware flow view, replacing five
  hand-written copies of one loop over the exception table: `FunctionRoots`
  (where control can enter), `EhCfg` (the graph in which those are reachable) and
  `EhDominance`. The last keeps apart three questions that were one answer used
  for all of them - `definition_reaches`, which knows a throw can interrupt a
  guard part-way, `dominates_block`, and the verifier's floor
  `definition_is_well_formed`.

- **`ExceptionBlocks` and `SsaFunction::exception_blocks`** - the block roles an
  exception table assigns (`is_runtime_entry`, `is_region_start`,
  `is_region_end`), indexed once instead of re-derived from five loose
  `Option<usize>` fields at eleven reader sites. It borrows the function, because
  an owned snapshot threaded through a mutating fixpoint goes stale unnoticed.

- **`ir::exception::BlockRange`, and one exception clause as three of them.** A
  clause part is a non-empty half-open block range, and the pairing is the type:
  a start without its end is not a value `BlockRange` can hold.
  `SsaExceptionHandler` carries `protected_range`, `handler_range` and
  `filter_range`, each an `Option`, which is the whole of a clause's legitimate
  partiality. `parts` and `entry_blocks` are the total views the barriers use;
  `layout` is the checked one, yielding a `ClauseLayout` and `LaidOutHandler` or
  an `ExceptionTableError`. `ClausePart` names which part a range belongs to,
  and `BlockRange::to_bitset` is the crate's only interval-to-set expansion.

- **`ir::exception::HandlerKind` and `Target::handler_kind`** - one handler
  taxonomy and one classifier, re-exported from `analysis::structure` so the enum
  the recovery reports and the enum the IR classifies are the same enum.

- **`ExceptionTableError` and `SsaVerifier::check_exception_table`, at
  `VerifyLevel::Quick`** - reports `VerifierError::MalformedExceptionClause` for
  a clause whose parts run past the last block, claim each other's blocks, or
  disagree about being a filter. `EmptyBlockRange` is the deserialization-side
  refusal of a pair covering no block, the one path no constructor guards.

- **`ConstValue::Symbol(T::SymbolRef)`, with `Target::SymbolRef` and
  `Target::symbol_address`** - a located or named entity used as a value. It
  folds exactly as the other reference constants do, which is to say not at all:
  address arithmetic stays the address model's job. `SymbolRef` is distinct from
  `MethodRef`, which names a *callable*, and `symbol_address` defaults to `None`,
  so hosts whose symbols are metadata tokens need write nothing.

- **`passes::algebraic` collapses redundant integer conversion chains.** A lift
  emits one conversion per width change, so a value narrowed, widened and
  narrowed again arrives as `(uint16_t)(uint64_t)(uint32_t)x` - 40.8% of `x86_64`
  conversions took another conversion as their operand. An intermediate is
  unobservable when the result is no wider than it *and* no wider than the
  source; where the result is wider, the two are interchangeable exactly when
  they agree on sign or zero. A conversion that checks overflow is never removed.
  Over the committed fixtures, `x86_64` integer conversions fell 26.7% and
  `arm_64` 15.8%; three-deep casts in rendered source fell 64%.

- **`analysis::convert::collapse_conversion_chain`** - that rule as a documented,
  testable analysis instead of a fast path buried in a pass, with an oracle
  matrix over all 2048 three-link shapes the mock target can express.
  `testing::MockConvLink` and `MockConversionChain` build a chain of any depth
  over any mock integer width, laid out so a test can damage one def site
  deliberately.

- **`SsaFunction::recorded_definition` and `RecordedDefinition`** - the crate's
  one guarded, scan-free def-site dereference. A def site is variable *metadata*:
  an edit that does not restate it leaves it naming whatever instruction now sits
  at that index, so dereferencing it unchecked answers with a foreign operation
  rather than failing. `get_definition`, `get_definition_instruction` and
  `try_constant_value` are built on it.

- **`analysis::cache::FunctionAnalyses`, `scheduling::AnalysisCache` and
  `CacheStats`** - the derived analyses of one function, each computed at most
  once and only if asked for, and a per-method cache of those that outlives the
  visit which built it. The handle borrows the function and hands that borrow
  back through `ir()`, so pairing two functions' results by mistake fails to
  compile; the map lock is released before a caller touches an entry, so an
  analysis never runs under it.

- **Smaller additions.** `SsaOp::first_use` (the first operand without the `Vec`
  that `uses()` allocates); `PointsTo::empty`, a `const` empty relation a
  consumer can borrow; `SsaEditor::replace_phi_predecessor_group_for_result`, the
  origin-keyed rewrite keyed by the phi's result instead;
  `SsaFunction::demote_runtime_entry_phis`, which removes phis from blocks no
  terminator transfers to; `SsaCfg::predecessor_blocks` and
  `to_predecessor_sets`; `SsaBlock::control_terminator`, the crate's single
  definition of "the terminator"; and `MemorySsa::classify_memory_operation`,
  now public, since "does this touch memory, and where" is a question a consumer
  can have without wanting the versioning built on top of it.

- **A payload on every many-to-one system kind** - `CacheMaintenanceOp` (13
  instructions), `TlbMaintenanceOp` (13), `BarrierOp` (3), `HypervisorOp` (32),
  `HardwareEngineOp` (12), `InterruptReturnOp` (13), `BreakpointOp` (17),
  `TrapOp` (16) and `SysRegOp` (72), carried by the matching `SystemOpKind`
  variants, by the new `SystemOpKind::ControlRegister`, and by `SsaOp::Break`.
  Five of these classes had been rendering a *representative* member's mnemonic
  for the whole class, so `clflush` read as `invd` and `xend` as `serialize` -
  worse than a generic label, because it looks correct. `SsaOp::Break` and
  `SystemOpKind::Trap` now distinguish `ud2` from a breakpoint trap and
  `int 0x80` from `int 0x2d`, and `SsaBlockBuilder::break_` takes the
  `BreakpointOp` as a required argument.

- **`MachineStateOp` and `SystemOpKind::MachineState`**, replacing
  `SystemOpKind::Privileged` - one variant per operation across 138 instructions,
  from descriptor tables and port I/O through the CET shadow stack and key locker
  to the ARM, AArch64 and MIPS machine-state operations. `mnemonic`, `kind_str`,
  `effects` and `writes_destination_operand` are all per-operation, and there is
  no catch-all arm to fall into.

- **Eleven `FlagAdjustKind` variants for the x86 flag writers** - the clear/set
  pairs for carry, direction, alignment check and interrupt, plus
  `LoadStatusFromReg` (`sahf`), `StoreStatusToReg` (`lahf`) and
  `SetRegFromCarry` (`salc`) - with `FlagAdjustResult` and
  `FlagAdjustKind::{result, output_arity, effects, effects_for_outputs,
  kind_str, mnemonic}`. `flags_written` names the bits each writes and
  `defines_register` marks the two whose result is a register, so a caller can
  tell whether a pending comparison survives without knowing the architecture.
  `SsaBlockBuilder::flag_adjust` and `flag_adjust_state` are the first way to
  construct one inside this crate, which is why every defect in it was latent.

- **`FlagsMask::DIRECTION`, `INTERRUPT` and `ALIGN_CHECK`, with `NAMED`, `ALL`,
  `is_valid`, `undefined_bits`, `from_bits_checked`, `intersects` and the
  matching `NativeFlagBit` variants.** The control flags sit deliberately outside
  `FlagsMask::x86_status`: no comparison produces them and no condition code
  reads them. `NAMED` is the one table in bit order, `ALL` a `const` fold of it,
  `is_valid` its complement, and `Display` a loop over it, so a bit added to the
  table becomes valid, printable and checkable in one edit.

- **`SsaVerifier::check_flag_masks`, at `VerifyLevel::Standard`** - reports
  `InvalidNativeOperation` for an `SsaOp::ReadFlags` naming a bit no flag
  defines, and for an `SsaOp::FlagAdjust` whose output count differs from
  `FlagAdjustKind::output_arity`. `SsaBlockBuilder::read_flags` refuses the same
  mask at construction; the verifier's copy is for persisted blobs.

- **Identity for the remaining native kinds** - eight `SysRegOp` variants with
  `effects` (model-specific, extended-control, control and debug registers, read
  and written); `SystemOpKind::Hint(HintOp)`, the carrier that makes `endbr64`
  distinguishable from padding, whose effects keep a lifted `nop` non-removable
  without making it a memory barrier; `SystemTransactionKind::ResumeLoadTracking`
  and `SuspendLoadTracking` with `{mnemonic, kind_str, effects}`;
  `PacKind::kind_str` and `mnemonic`, keeping the sign/authenticate pair apart;
  and eight `FpuControlKind` variants for the SSE control word and the `xsave`
  family.

- **`ir::ops::table`, `OpKindTable` and `OpKindIter`** - the contract every
  operation-kind enum shares: a pinned `COUNT`, an index-to-variant `from_index`,
  an injective `kind_str`, an optional `mnemonic`, and an `all` iterator. Sixteen
  enums implement it, and one registry drives the count, spelling and cross-table
  injectivity checks for all of them at once. `SystemOpKind::identities` and
  `ComputeKind::identities` extend that to the two payload-carrying taxonomies,
  built family by family from an exhaustive `family()` match because Rust cannot
  count the variants of an enum with payloads.

### Changed

- **Breaking.** **`Target` gains a required `SymbolRef` associated type and
  `ConstValue` gains a `Symbol` variant**, so implementors and exhaustive matches
  both need updating; a host with no notion of a symbol can point `SymbolRef` at
  any `Clone + Eq + Hash + Debug` type. `const_value_i64` reads a symbol's
  address, so it does not vanish from address normalisation, `AliasKey` and the
  range analyses, and Display and `serde` bounds across the IR data model follow
  the new variant.

- **Breaking.** **`SsaOp::defs` returns an owning `SsaDefs`, which loses its
  lifetime parameter**; `SsaDefs::new` goes with the change. The iterator is the
  `Def`- and `FlagsDef`-role operands of `SsaOp::visit_operands`, so it cannot
  disagree with `SsaOp::dest`, `SsaOp::flags_dest` or `SsaOp::replace_def`, and
  it holds two definitions without allocating.

- **The operand policy of the forty-five boxed-payload operations is written
  once** - `outputs` are definitions, `inputs` are uses, definitions come first,
  and the stack effect is `(inputs.len(), outputs.len())`, in one blanket
  implementation no payload type can override. A payload struct that grows a
  field no longer compiles until someone decides whether it is an operand.

- **Breaking.** **`Display` for seventeen operations separates operands with `, `
  instead of a space** - the vector operations with boxed payloads plus
  `FpTranscendental` and `FpuControl`. Two spellings of one list were maintained
  across forty-five render arms; the rendering is now one helper.
  `VectorSegmentLoad` renders its destinations the way every other operation
  does rather than `Debug`-formatting a `Vec`.

- **Breaking.** **`analysis::structure`'s caller-supplied block sets are
  `BlockSet` rather than `BitSet`, and `StructureOptions` gained a required
  `max_depth`** - every struct literal must be rewritten. `StructureOptions` also
  gains `Debug`, `Clone`, `PartialEq` and `Eq`.

- **Two shapes recover one level flatter.** `Structured::labels` is now exactly
  the set of `Region::Goto` targets, since a block placed at top level because no
  region owned it is reached by falling into it rather than by jumping to it. And
  a conditional whose first arm cannot fall through returns the other arm as the
  resume point instead of nesting it as an `else`, so `if (c) return; ..` stays
  one level deep however often it repeats - which keeps the early-return spine,
  ordinary in decompiled input, off the depth bound.

- **The conversion-chain collapse moved out of `passes::algebraic` into
  `analysis::convert`**, whose contract permits the def-use walk that
  `analysis::algebraic`'s O(1)-per-operation contract does not. The pass now
  decides only how to spell the answer, its module header states the bound as
  O(n + C·d), and it no longer allocates per instruction: the operand-type
  binding it used to build and discard is gone, the remaining lookup going
  through `SsaOp::first_use`.

- **Breaking.** **`MockType` gains `MockType::I8` and `MockType::I16`**, which
  make the conversion rule's (width, signedness) space a space rather than a
  pair, and give `analysis::algebraic`'s 8- and 16-bit constant widths their
  first test coverage. Exhaustive matches on this fixture enum need two arms.

- **Breaking.** **`VerifierError::PhiInEntryBlock` becomes
  `PhiWithoutPredecessors`.** A phi operand names the terminator edge it arrived
  along, so the rule is about having no incoming edges rather than about being
  block 0 - a handler entry the runtime dispatches to has none either, and a
  zero-operand phi there, previously reported nowhere, is now an error. The
  rebuild runs `demote_runtime_entry_phis` before each trivial-phi elimination,
  so the crate cannot emit IR its own verifier rejects.

  `SsaRebuilder` also roots dominance at the exception-aware view, replacing the
  per-handler dominator computation merged in afterwards: N root-local trees give
  contradictory `dominates` answers for a block reachable from two of them, and
  each cost a whole-CFG pass. Entering a handler now kills the groups the
  protected region may have reassigned, since the runtime dispatches from
  part-way through the region and those groups have no single reaching value.

- **Breaking.** **`SsaFunction::block_predecessors`, `block_successors`,
  `compute_predecessors` and `block_has_successor` are removed**;
  `analysis::SsaCfg` is the only place the crate derives a CFG relation. Two
  relations answered "which blocks flow into this one" under near-identical names
  on two types, and disagreed in three ways: the removed ones spliced in an
  exception edge, deduplicated inconsistently, and dropped self-loops.
  `SsaCfg::block_predecessors` is the exact inverse of `block_successors`,
  multiplicity included. `LoopInfo::preheader` therefore counts distinct
  predecessor blocks rather than edges, so a header entered twice from one block
  by `Branch c, header, header` still has a preheader, and `passes::blockmerge`
  refuses to inline an entry trampoline across an exception-region boundary
  explicitly, where that refusal was an accident of the spliced edge.

- **Breaking.** **`SsaBlock::terminator` and `terminator_op` are renamed to
  `last_instruction` and `last_op`.** Both were the block's last instruction
  unconditionally, while all 35 call sites were asking a control-flow question,
  which `SsaCfg::from_ssa` answered a third way. `control_terminator` is now that
  question, and every successor, target and editor path routes through it. Two
  behaviours follow, both on IR the verifier already reports as
  `TerminatorNotLast`: a block whose last instruction is not a terminator
  contributes no CFG edges, and `set_target` **appends** a `Jump` rather than
  writing over the last instruction, which previously deleted a computation the
  block still needed.

- **Breaking.** **`analysis::SsaCfg` no longer draws an edge from a protected
  region to its handler**, so a block's successor count is its terminator's
  arity. The synthetic edge was the wrong *edge* - control reaches a handler from
  wherever it threw, not from the region's first block - it fired for 1 of 29
  clauses on the corpus's one exception-carrying fixture, and it broke arity for
  every other consumer. A consumer needing handler reachability reads
  `SsaFunction::exception_handlers`.

- **Breaking.** **An exception clause is three `Option<BlockRange>` parts, not
  five loose block indices.** Every struct literal and field read of
  `SsaExceptionHandler` changes, and its `Debug`, `Clone` and serde forms change
  shape, so a host persisting the serde form must migrate. `filter_offset` is
  gated on `SsaExceptionHandler::kind`, so `class_token_or_filter` is read as an
  IL offset only where it is one, and `remap_block_indices` maps each part by its
  members - exact for the order-preserving remap compaction performs, and a
  superset otherwise, which is the conservative direction.

- **Breaking.** **`Target::handler_kind` replaces `Target::is_filter_handler`.**
  Every host `impl Target` fails to compile until it supplies the new one; in
  this crate only `MockTarget`, which reads its `u32` flags as 0 = catch,
  1 = filter, 2 = finally, 3 = fault. `filter_offset` therefore answers `Some`
  for flags 1, where it previously answered `None` for everything.

- **Everything that reads a clause now reads it through the same accessors.**
  `passes::blockmerge` fences every part of every clause via
  `SsaExceptionHandler::parts`, so a merge at a filter's exclusive end no longer
  happens, and `ExceptionBlocks` and `FunctionRoots` go through `BlockRange` too.
  `SsaVerifier::verify` can consequently report errors for functions it
  previously accepted, at every level including `VerifyLevel::Quick`; passes are
  unaffected, and `rebuild_ssa` filters the new error out, since reconstruction
  never rewrites a clause's ranges.

- **The edit-scope boundary now leaves both the def sites and the use index
  exact, for every scope.** `repair_ssa` and `rebuild_ssa` rewrite instructions
  and variables without restoring the index, so an edit above `UsesOnly` finished
  with an index that no longer described the function - and that index is the
  candidate list `replace_uses_checked_indexed` iterates, so the next pass's
  rewrites were being chosen from it.

- **Breaking.** **Post-dominance seeds one virtual-exit edge per exit-less
  region, not per stranded node**, and `compute_post_dominators` /
  `control_dependences` return the two new result types. The old seeding
  established a *forward* property - "this node reaches no sink" - with a walk
  that only moved backwards. On `0 -> 1 -> 2 -> 1` the virtual exit gained edges
  to both 0 and 1, so node 1 stopped post-dominating node 0 although it is node
  0's only successor, and node 1 was reported control dependent on a block with
  one unconditional successor.

  Seeding is now one edge per terminal strongly connected component, which
  unifies the two cases: a terminal singleton with no successors is exactly a
  real sink. Graphs where every node reaches a sink are bit-identical, seed order
  included, and the O(V²) rescan becomes O(V + E). `control_dependences` returns
  `node_count` rows rather than `node_count + 1`; the extra row was provably
  always empty.

- **Breaking.** **`MemorySsa::build` drops its `cfg` parameter, and Memory SSA is
  rooted at handler and filter entries.** Handler blocks were unreachable in the
  terminator-only CFG, so phi placement and renaming skipped them: a store inside
  a handler reached the rejoin block with no merge point, and `passes::memory`
  forwarded the try-path store into a load there - the wrong value on every path
  that actually threw. A depth-1 handler still got its phi by accident, because
  `compute_dominance_frontiers` inserts before it notices the unreachable-node
  sentinel, which is why the suite was green.

  `MemoryDefSite::ExceptionEntry` is the other half of the rule: the runtime
  dispatches into a handler from part-way through the protected region, so a
  store that region makes is not known to have run. Its locations get a version
  standing for "unknown", which `passes::memory` declines by construction. A
  store that completed *before* the region is unaffected.

- **Breaking.** **`SsaOp::FlagAdjust` effects and identity are derived from
  `FlagAdjustKind`.** The operation sat in a shared "pure value-producing
  compute" arm that never inspected the kind - right while the enum held only
  NZCV producers, but `cld`, `std`, `clac` and `stac` write control flags no SSA
  operand models, so `removable_when_unused()` said yes and dead-code elimination
  silently removed the SMAP window around a user-pointer access. Purity now
  follows `FlagAdjustKind::result`, and `opcode_name` and `Display` read the kind
  instead of emitting a constant `"flags.adjust"`; the spellings come from the
  private table `coarse_token` already used, so coarse tokens are byte-identical.

- **`FlagAdjustKind::flags_written` reports OVERFLOW for `setf8`/`setf16`.**
  AArch64 `setf8`/`setf16` write N, Z **and** V and leave C alone; V is the point
  of the instruction. Reporting only N and Z told a caller a stale V was still
  live, which folds a `b.vs` against a flag `setf8` had overwritten.

- **Breaking.** **The system and compute taxonomies have one representation per
  instruction, so several `kind_str` fingerprints move** - `rdmsr` is
  `"system.sysreg.msr.read"`, `rdtscp` is `"system.timestamp.aux"`, every
  `PacKind` reads `"compute.pac.*"`, and `HintOp` is spelled `"system.hint.*"`.
  These keys are checked injective over the union of every table plus both
  composites' `identities()`. `SsaFeatureToken` and `similarity_class`
  fingerprints move with them, so a host caching them should invalidate;
  `coarse_token` is unaffected.

- **Breaking.** **Two effect and mnemonic corrections in the native tables.**
  RISC-V `csrrw`, `csrrs` and `csrrc` are `ReadWrite`, each reading a CSR and
  writing it back in one instruction, while ARM `ldc` is `Read`; and
  `MachineStateOp::mnemonic` for `InterruptDisable` and `InterruptEnable` is
  `"di"` and `"ei"`, the MIPS spellings those variants name.

- **`FlagsMask::Display` renders undefined bits as `?0x…`.** `from_bits` stays
  unmasked so a persisted mask round-trips exactly; what makes that safe is that
  a bit outside `FlagsMask::NAMED` is now visible everywhere, rather than
  printing `none` or a truncated but plausible-looking list.

- **`SsaOp::coarse_token` no longer normalizes its `kind_str` inputs.** Five arms
  lowercased and trimmed a crate literal into a fresh `String`, which cannot
  change the answer: every registered table's keys are pinned equal to their own
  normalized form. The host-supplied mnemonic arm still normalizes, because that
  string comes from a decoder.

### Removed

- **`SsaOp::set_dest`.** Nothing called it - not this crate, its tests, its
  benches or its fuzz targets - and SSA renaming rewrites definitions through
  `SsaOp::replace_def`, which handles secondary outputs too. It also disagreed
  with the operand walk about `Call`, `CallVirt` and `CallIndirect`, where it
  *created* a destination the walk reports nothing for.

- **`ProtectedHandler::filter_entry` and `ProtectedHandler::filter_blocks`.** Two
  fields independent of each other and of the handler's kind, so a filter handler
  with no expression recovered silently as one without a filter and a `finally`
  could carry one. `ProtectedHandlerKind::Filter` carries a `HandlerFilter`
  instead.

- **`SsaOp::NativeIntrinsic`, `NativeIntrinsicData`, `NativeIntrinsicId` and
  `SsaOpClass::NativeIntrinsic`.** Nothing constructed the operation, in this
  crate or any front-end; `SystemOp` and `ComputeOp` are its documented
  structured replacement and had already taken every case it covered.

- **`SysRegNamespace`, `SystemOpKind::ReadSysReg` and
  `SystemOpKind::WriteSysReg`.** A namespace names the register *file* an operand
  reaches while the variant beside it names the instruction, so `rdmsr` was
  representable twice and both spellings answered `"system.sysreg.read"`.
  `SystemOpKind::ControlRegister` is the single home, and the architecture a
  variant came from rides `NativeKindedData::metadata`.

- **`BarrierOp::TransactionEnd`, `TransactionTest`, `TransactionAbort`,
  `ResumeLoadTracking` and `SuspendLoadTracking`.** `xend`, `xtest`, `xabort` and
  the load-tracking pair were representable as barriers *and* as
  `SystemTransactionKind`, and the two homes disagreed about whether a commit
  fences, so whether a store could move across `xend` depended on which spelling
  a front-end picked. `BarrierOp` now names `serialize`, `mcommit` and `pcommit`.

- **`NativeClobber`, `NativeStateAccess`, `NativeStateAccessKind`,
  `NativeStateLocation`, `NativeRegister`, and the `clobbers` field on every
  operation payload that carried one.** A clobber is a claim that an operation
  changed state it cannot name, and nothing acted on one: memory SSA, the passes,
  type propagation and the block helpers all read `SsaEffects`, leaving a
  parallel, unconsulted restatement where a wrong claim could sit unchallenged.
  Registers written are `outputs`, flags defined are the flags value, the
  register file a system operation touches is named by its `SystemOpKind`, and
  genuinely unknown semantics declare `SsaEffectKind::Opaque`.
  `SsaBlockBuilder::native_opaque` loses its `clobbers` parameter.

- **`NativeExceptionKind`, `native_is_filter_handler` and
  `Target::is_filter_handler`.** A second copy of the handler taxonomy, variant
  for variant, plus a boolean where the question has four answers - so a catch, a
  finally and a fault could not be told apart and structured recovery could not
  name what a handler does. `HandlerKind` is the one home and
  `Target::handler_kind` the one classifier, required and total.

- **The five loose block-index fields of an exception clause**
  (`try_start_block`, `try_end_block`, `handler_start_block`,
  `handler_end_block`, `filter_start_block`). Five options that only meant
  anything in pairs, with nothing typing the pairing: a start could exist without
  its end, an exclusive end could swallow a neighbouring part, and the filter had
  no end at all.

### Fixed

- **The conversion-chain collapse dereferenced def sites without the guard.** It
  carried its own copy of `get_definition`'s fast path, minus the check that the
  instruction found actually defines the variable asked for, so a def site stale
  by one index handed the walk an unrelated conversion whose widths then decided
  whether to rewrite - silent wrong code, where a refusal would have cost only
  the optimization. Every link now resolves through `recorded_definition`.

  Five other sites had made the same unguarded copy. `try_constant_value` yields
  `None` rather than an unrelated `Const`'s value, so an induction stride becomes
  unknown instead of wrong, and `SsaEvaluator`'s three scan-free lookups answer
  `false`/`None` instead of deriving from a foreign instruction. LICM's back-edge
  taint set and `analysis::loops`' induction update take the *recovering* lookup
  instead, since losing a link there only costs an optimization.

- **A cyclic def-use chain made the collapse walk spin forever.** Malformed IR
  can present exact def sites that lead in a circle, and the walk had no bound
  and no visited set. It now refuses once it has taken more steps than
  `SsaFunction::var_id_bound` - exact by pigeonhole, with no allocation and no
  arbitrary constant.

- **GVN forwarded a redundant computation to a leader that did not reach it.**
  Blocks are visited in index order, which says nothing about dominance: two
  sibling branches both computing `x + 1` made the lower-numbered one the leader
  and rewrote the other's uses to a definition that does not dominate them. A
  leader is now only a leader where it is available, and availability is
  dominance. On the MIPS fixture this was `DominanceViolation { def_block: 1,
  use_block: 7 }` - the last remaining reason a debug and a release build lifted
  the same bytes differently.

- **Loop canonicalization rewrote every header phi to one value.**
  `insert_preheader` and `unify_latches` keyed their phi maps on
  `VariableOrigin`, but `VariableOrigin::Phi` is a unit variant, so every phi
  merging earlier phis - the ordinary shape in lifted native code - shares it.
  One inserted phi stood for all of them, a dominance violation for all but one.
  Both now key on the header phi's result.

- **`LoopInfo::contains` panicked on a block index the loop's set cannot
  represent.** Callers reach it with indices from def sites, phi operands and CFG
  metadata, all of which describe the function as it was. A `BitSet` bounds
  assert is a panic: over 21,600 binaries it fired 8 times from LICM alone, each
  unwinding into `guard_pass`, which rolled the pass back and left the function
  unoptimised with nothing upstream the wiser. Such an index now answers "not in
  this loop". Dead-code elimination had the same defect from the other metadata
  source - `handler_start_block` and `filter_start_block` can name a block the
  current function does not have - and now reads them with the checked accessors
  the verifier already used.

- **A load could resolve to a different value on consecutive runs.** More than
  one stored location can must-alias a query and they can hold different values;
  returning whichever the map yielded first made the answer a function of the
  hasher's per-instance seed, so the same bytes lifted to different SSA. The most
  recently stored version now wins, with the lower variable id breaking a tie.

- **`analysis::structure` read caller-supplied block sets with the panicking
  `BitSet::contains`.** `structure_with` is documented "Always succeeds", yet a
  set narrower than the graph aborted on the first two-armed branch and a
  protected region sized to itself aborted in `pick_follow`. Sets are now
  renormalised once at the boundary and counted in
  `StructureMetrics::resized_inputs`; an `entry` outside the graph recovers as
  `Region::Empty`, and an out-of-range successor id contributes no edge.

- **Structuring recursed once per chained conditional, on an unbounded stack.**
  The depth was Θ(conditionals), not Θ(source nesting), and the tree was as deep
  as the walk, so the caller's derived `Drop`, `Clone` and `PartialEq` recursed
  just as far. `StructureOptions::max_depth` now bounds both.

- **Protected regions were lost or printed unprotected.** Two regions sharing a
  try start kept only one, because the entry-to-region map held a single index
  per block - so the ordinary `try { try {} catch {} } finally {}` encoding
  dropped a clause; the map now holds every region starting at a block, outermost
  last. And a region whose entry is unreachable - nothing says a `try` is
  reached, since the runtime takes the edge into the handler - left its handler
  blocks to the orphan pass, which emitted them outside any `Region::Try`; such
  regions are now drained and opened at top level.

- **Three defects in how a conditional's blocks are placed.** A join folded into
  the predicate stayed the conditional's resume point, becoming a `Region::Goto`
  to a block with no statement position - on exactly the shape merging exists to
  remove. A handler's joins were bounded by a loop the handler is not inside,
  since the runtime enters a handler where the enclosing loop's back edge does
  not, so a handler-internal diamond degraded to an over-wide arm plus a goto;
  entering a handler or filter now raises a loop-frame barrier, while `break` and
  `continue` still name the enclosing loop. And a construction site that dropped
  a conditional dropped the blocks its condition spans, which nothing else
  places; both such sites now emit them through one shared helper.

- **An exception clause could be mapped half-way, by specification.**
  `remap_block_indices` was documented to advance a removed exclusive end to the
  next surviving block anywhere in the function, and to clear a start without
  touching its end - so a region that began somewhere and ended nowhere, and a
  handler whose end had crossed into the filter block, were states the IR could
  hold and no check could refuse. The range type deletes both.

- **Nothing converted an exception table into `ProtectedRegion`s.** The recovery
  advertised protected regions with their handlers while a host holding an
  `SsaFunction` had no in-crate path to one: the IR carried block ranges where
  the recovery wanted sets, the filter had no stored extent, and `Target` could
  not tell a finally from a catch. `analysis::recovery::structure_ssa` is that
  path, and it reports the clauses it could not convert instead of dropping them.

- **`structure` and `structure_protected` declared every block condition-only
  without saying so.** Both are generic over the graph traits `SsaCfg`
  implements, so the obvious call on the crate's own CFG type asserted that every
  SSA block - stores, calls, everything - computes nothing but its own branch
  condition. The claim is now in both `///` blocks, and `condition_only_blocks`
  answers it from block contents. A tree recovered through `structure_ssa`
  therefore has fewer merged conditions and more gotos, which is the sound
  direction.

### Security

- **`arrayref` 0.3.10 and later are banned in `deny.toml`.** The release was
  published as part of an ongoing attack on crates.io. This crate's tree does not
  contain it; the ban is prophylactic, so a future dependency cannot pull it in
  silently. The range is open-ended because the publishing account itself is
  compromised, which makes every later version equally untrusted until ownership
  is confirmed recovered.

## [0.5.0] - 2026-08-04

Correctness of the SSA rebuild and the phi transforms. On a 125 MB x86-64
reference binary (50,000 functions), pass rollbacks went from 6,094 to **0** and
verifier-reported undefined uses from ~28,960 to **0**; no function is now
floored by normalization. Output is 6% leaner (10,089,320 to 9,490,820 lowered
rows) while landing 4% more rewrites (94,257 to 98,467), because rejected work is
no longer discarded wholesale.

Every defect below shares a shape: a value substitution or a definition record
that was *stated* rather than *established* - a chain composed without resolving
to a surviving target, a label asserting a definition that did not exist, or a
repair applied on one path and not its sibling.

### Changed

- **A pass group no longer trusts a pass's own "changed" return.**
  `SsaFunction` now tracks whether a checked edit mutated it, and
  `PassTransaction::run_group` treats a mutated function as changed regardless of
  what the pass reported. The precondition that made this necessary - a pass
  editing under `SsaRollbackPolicy::Never` must report the change when the edit
  fails, or the group skips both verification and rollback - was unstated,
  unenforced, and had been got wrong by eight passes. It is now structural
  rather than a convention: a pass that mutates and then claims otherwise is
  still verified and still rolled back.

### Added

- **`SsaFunction::take_edit_dirty`** - reports whether a checked edit mutated the
  function, clearing the flag. For consumers driving their own pass groups, who
  need the same guarantee `PassTransaction` now provides.

- **`SsaFunction::refresh_def_sites` is public.** It recomputes every variable's
  definition site from the IR as it actually stands. Front ends that build SSA
  incrementally cannot always know an instruction's final index while lowering,
  and a stale index that runs past the end of its block fails index-bounds
  verification. This is the routine `repair_ssa` already used internally.

### Fixed

- **Trivial-phi substitution chains in rebuild mode resolved to a deleted
  value.** The back-to-front composition introduced in 0.4.1 resolves each source
  only through entries already inserted, so for `[(p2, x), (p1, p2)]` it records
  `p1 -> p2` while `p2` is retired in the same round. Uses of `p1` were rewritten
  to a phi deleted moments later. Each chain is now walked to a target that is
  not itself being replaced, with a cycle guard - the repair path had always done
  this. The 0.4.1 change remains correct as a performance fix; only its
  composition order was wrong.

- **Self-referential phis were removed without rewriting their uses.** A phi
  recorded as `(result, result)` has no other value to substitute and is
  deliberately absent from the substitution map, but rebuild mode retired it
  anyway, stranding every use on a variable nothing defined. It is now retired
  only once nothing reads it, which is the condition the repair path already
  applied.

- **`pre_clean_unreachable` inlined trivial phis without resolving chains.** Its
  replacement map was applied entry by entry, so a phi inlined to a value that
  was itself another phi being inlined in the same pass left the intermediate in
  place - a use naming a phi the same loop had already removed. Because the map
  is a `BTreeMap`, whether the chain resolved depended on key order, which made
  the failure rare and order-dependent rather than reliably reproducible.

- **`repair_ssa` did not repair same-block future uses.** An instruction-scope
  edit can leave a use naming a definition later in its own block. The rebuild
  path repairs exactly this; the repair path did not, so the transactional guard
  rejected the result as `IntraBlockCycle` and discarded the pass's work.

- **Entry replacements were labelled as phi-defined.** The stand-in
  `repair_same_block_future_uses` fabricates for a use with no prior definition
  is undefined by construction - it represents the value incoming to the
  function. Copying the source variable's origin labelled it `Phi`, asserting
  that a phi defined it. It now carries `EntryLiveIn`, whose contract is exactly
  that the caller supplies it.

- **`clear_all_phis` discarded phis the rebuild could not reconstruct.** A phi
  whose result belongs to no rename group, or to a group with no recorded
  definition, cannot be re-placed by `place_phis`; clearing it destroyed its
  definition outright. Such phis are now retained.

- **Phi results and phi-operand uses were invisible to the rebuild's def/use
  collection.** `collect_defs` did not record a phi result as a definition of its
  group, so a group whose only definition reaching a region was a phi contributed
  no block there and no phi was re-placed where one was still needed.
  `collect_uses_and_liveness` did not attribute a phi operand to the predecessor
  it flows from, understating liveness on that edge.

- **`expand_phi_predecessor` could leave two operands on one edge.** A
  predecessor reaching a block both directly and through the block being bypassed
  had an operand added for an edge it already named. Duplicate operands have no
  defined meaning and consumers disagree - `PhiNode::operand_from` returns the
  first, SCCP meets them all and yields Bottom. The replaced edge is now dropped
  and operands are added only for predecessors the phi does not already name.

- **Seven passes reported "unchanged" after applying edits.** `SsaEditOptions::new()`
  defaults to `SsaRollbackPolicy::Never`, so a failed edit or boundary repair
  leaves the edits applied. Returning `false`/`0` then tells the pass-group
  transaction nothing changed, and its `Unchanged` arm returns *without verifying
  and without rolling back* - so damaged IR was kept, and kept unchecked. On a
  125 MB reference binary seven edit sessions failed this way and produced zero
  rollbacks, meaning seven functions carried mutated, unverified IR.
  `algebraic`, `ranges`, `reassociate`, `strength` and `threading` now report the
  change so the transaction verifies and rolls back, as do `controlflow` and
  `blockmerge` (below).

  The mixed policy across passes is deliberate and unchanged: passes that verify
  inside their own edit session (`copying`, `predicates`, `licm`) need
  `OnFailure` for that verification to mean anything, while passes that delegate
  to the transaction use `Never` to avoid a second snapshot - the transaction
  already clones once per pass, where `OnFailure` clones per edit session. What
  was missing was the unstated precondition that a `Never` pass must report the
  change on failure.

- **`gvn` reported "unchanged" only correctly in debug builds.** Its rollback
  policy is `OnFailure` under `debug_assertions` and `Never` otherwise, so
  `return 0` on failure was true under test and false in release - the one
  configuration where the damaged IR would ship. The return now depends on which
  policy actually ran.

- **`controlflow` and `blockmerge` reported "unchanged" after applying edits.**
  Under `SsaRollbackPolicy::Never` a failed boundary repair leaves the edits in
  place. Reporting zero told the caller nothing had changed, and a pass-group
  transaction treats "unchanged" as "nothing to verify" - so damaged IR was kept,
  and kept unchecked. Both now report the applied edits, which lets the
  transaction verify the function and roll it back.

### Ownership

- Recorded ATRAPS LLC as copyright holder and added a `NOTICE` file. The Apache-2.0
  appendix was never filled in - it still carried the literal
  `[yyyy] [name of copyright owner]` placeholder, so nothing in this repo stated
  who owned it.
- Added a `repository` field. The manifest declared `documentation` but no
  repository, so crates.io showed no source link for any published version.
- Dropped the deprecated `authors` field.
- Publishing now uses crates.io trusted publishing instead of a stored registry token.

## [0.4.1] - 2026-07-26

Speculative evaluation for `SsaEvaluator`. Consumers that explore alternative
executions - a symbolic executor taking both arms of a branch, a control-flow
deobfuscator tracing every path through a dispatcher - previously had to clone
the evaluator per fork, paying for everything learned so far on every fork. A
checkpoint costs nothing to take and one journal entry per mutation to undo, so
the cost tracks the speculation rather than the accumulated state.

### Added

- **`SsaEvaluator::checkpoint` and `SsaEvaluator::rollback`**, with the
  `EvaluatorMark` token they exchange (re-exported from `analysis`) - mark a
  state, evaluate speculatively, and restore exactly what was marked. Marks
  nest, and rolling back to an outer mark subsumes any inner ones, so an
  abandoned branch is discarded in one step rather than unwound level by level.
  Rolling back a stale mark leaves the state unchanged rather than corrupting
  it. Journaling is latched on by the first checkpoint, so evaluators that never
  speculate are unaffected; when `track_memory` or `track_path` is on, the mark
  additionally snapshots those two structures outright instead of journaling
  them.

### Performance

- **Trivial-phi elimination in rebuild mode is no longer quadratic.** The
  rebuild path substituted each trivial phi one at a time, scanning the whole
  function per substitution, and a rebuild produces trivial phis in proportion
  to the function - so every fixpoint round scaled with the square of the
  function. The substitutions are now composed into a single map (back-to-front,
  which reproduces the order-sensitive sequential result exactly) and applied in
  one pass. The repair path had already been corrected for this in 0.4.0; this
  brings the rebuild path in line.

## [0.4.0] - 2026-07-25

Memory optimization arrives: a Memory SSA-backed pass doing store-to-load
forwarding, redundant load elimination, and dead store elimination, together
with the alias machinery it needs - points-to and address analyses, address
spaces on indirect accesses, and a rewritten `MemoryLocation::Indirect` that
keys on the decoded address rather than the SSA value holding it. Alongside it:
an interprocedural summary framework, a transactional pass-group primitive
(`scheduling::PassTransaction`), and a widening hook that gives the generic
dataflow solver a termination argument for infinite-height domains.

Normalization is substantially faster on large functions. Profiling a real
17,284-function binary found nearly all of its lift time in one 27,384-block
function, spent on work that scaled with the function rather than with the
change being made. Fixing that takes the binary's lift from **1014.5 s to
34.6 s**. Separately, trivial-phi elimination went from cubic to quadratic -
**26 s to 48 ms** on a 1,600-phi chain.

### Added

- **Memory optimization pass** (`passes::memory`, `MemoryOptimizationPass`) -
  store-to-load forwarding, redundant load elimination, and block-local dead
  store elimination, every rewrite gated on an alias proof rather than a
  syntactic shape. Calls, fences, atomics, volatile prefixes, and opaque native
  operations are barriers.
- **Points-to and address analyses** (`analysis::pointsto`, `analysis::address`)
  - an inclusion-based (Andersen) constraint solver with a field-sensitive
  intraprocedural extractor, and a normalized `base + index*stride + offset`
  address model with a cell-identity `AliasKey` projection.
- **`Target::field_member_index`** - optional host accessor giving field-sensitive
  points-to a stable per-field cell identity.
- **Address spaces on indirect accesses.** `SsaOp::{LoadIndirect, StoreIndirect}`
  carry `address_space: Option<u16>`, and alias analysis treats distinct spaces
  as disjoint - covering x86 `FS:`/`GS:`.
- **Interprocedural summary framework** (`interproc`) - `CallGraph` over an
  opaque method key plus `solve`, driving a caller-supplied `SummaryTransfer`
  over the call graph's SCCs, callees before callers, with a bounded fixpoint on
  recursive components.
- **Transactional pass execution** (`scheduling::PassTransaction`) - runs a pass
  group against one reusable snapshot, verifies once, and rolls back on verifier
  rejection or panic, re-running the group pass-by-pass to isolate the culprit.
  Offered to hosts driving their own pass loop; `PassScheduler` snapshots per
  pass under `verify_hard` and does not use it.
- **`EventKind::LoadForwarded` and `EventKind::DeadStoreRemoved`**, with matching
  event-builder support.
- **`DataFlowAnalysis::widen`** - a widening hook the solver applies between
  iterations, giving infinite-height domains a termination argument.
- **`ValueRange` implements `MeetSemiLattice` and `JoinSemiLattice`**, so range
  domains compose with the generic solver.
- **`VariableOrigin::EntryLiveIn`** - a value the caller supplies whose position
  in the signature is not known. The other four variants describe a CIL method,
  which has a declared signature and local table; a machine-code front end has
  neither, so a register read before the body ever writes it is neither an
  argument at a known index nor a declared local. Front ends previously had to
  stamp such a value `Argument(0)`, which asserted a signature position the
  lifter has not recovered - and, at `rebuild`'s origin-keyed grouping, collapsed
  every live-in of a function into argument group 0. `is_entry_defined` accepts
  the new variant, so a read of one needs no definition in the body; `Phi` stays
  rejected, so a variable whose definition was destroyed still cannot masquerade
  as an entry value. ABI recovery may later reclassify one as a real
  `Argument(n)`.
- **`VariableOrigin::is_entry_live_in` and `is_caller_supplied`** - the latter
  covers `Argument` and `EntryLiveIn` together, which is the predicate consumers
  actually want when asking "does the body have to define this?".
- **The entry-defined origin set is now a tested public contract**
  (`tests/verifier.rs`), not a verifier implementation detail. Tightening it
  previously broke a downstream lifter with no failure in this suite.
- **Fuzz targets** (`fuzz/`) over `SsaFunction::validate` and the pass pipeline,
  fed deliberately malformed IR. Wired into CI as a smoke gate.

### Changed (breaking)

- **`VariableOrigin` gained a fifth variant** (`EntryLiveIn`, see **Added**). The
  enum is not `#[non_exhaustive]`, so any exhaustive `match` on it downstream
  needs a new arm; a `_` arm compiles unchanged, but check whether it should
  instead join the `Argument` arm - the question to ask is whether the site cares
  about *caller-supplied* (use `is_caller_supplied`) or about a *signature
  index*. All in-crate matches were audited: `rebuild`'s group derivation and
  version-stack seeding treat `EntryLiveIn` as naming no argument/local slot, and
  `deadcode`'s `LoadArg`/`LoadLocal` liveness bridge excludes it, since a
  machine-code front end emits neither op. Serde encoding is additive but not
  backward compatible in the reading direction: a 0.3.0 deserializer rejects a
  payload containing the new variant.
- **Removed the block-duplication methods on `SsaFunction<T>`** -
  `allocate_fresh_variables_for_block`, `clone_block_with_remap`,
  `duplicate_block`, `remap_block_targets`. Shipped in 0.2.0 with no caller in
  this crate or any consumer, and never executed by a test. Adding tests showed
  why that mattered: they draw ids from the variable allocator without appending
  the matching rows, breaking the `variables[i].id().index() == i` invariant that
  `SsaFunction::variable` indexes on. Reimplement against the invariant when a
  pass needs it; the code remains in history at `2aaa81b`.
- **The address model is now target-pointer-width aware.** `normalize_address`,
  `alias_keys_for_function`, `MemorySsa::build`, and `passes::memory::run` take a
  `PointerSize`, and `IndirectLocation` carries one. Address arithmetic wraps at
  the pointer width, and without it a sign-extended `-8` and a zero-extended
  `0xFFFF_FFF8` - the two lowerings a 32-bit frontend emits for one displacement
  - decoded 4 GiB apart, so `may_alias` proved two accesses to *one cell*
  disjoint. Pass `SsaPassHost::ptr_size()`; `PointerSize::Bit64` reproduces the
  previous behaviour exactly.
- **`SsaPassHost::events()` now returns `&dyn EventListener<T>`** instead of
  `&EventLog<T>`, so a host can supply `NullListener` rather than retaining every
  event for the process lifetime. `EventListener` gained `recorded_count()` and
  `count_by_kind_since()`, both defaulting to "no history". `&self.events` still
  coerces.
- **`ConstValue::to_bytes` takes a `PointerSize`** and emits pointer-width bytes
  for `NativeInt`/`NativeUInt` rather than always eight.
- **Removed `SsaEditScope::StructuredCfg`.** It ran `rebuild_ssa` exactly as
  `CfgModifying` does while documenting a cheaper boundary it never had. Use
  `CfgModifying`.
- **`SsaOp::LoadIndirect` and `SsaOp::StoreIndirect` gained an `address_space`
  field.** Exhaustive constructions must supply it; `None` preserves previous
  behaviour. Patterns using `..` are unaffected.
- **`MemoryLocation::Indirect` now carries an `IndirectLocation`** (decoded
  base/index/stride/offset plus access width and address space) instead of a bare
  `SsaVarId`. See **Fixed**.
- **`World::methods_reverse_topological` now returns `Vec<Vec<T::MethodRef>>`** -
  the call graph's SCCs in reverse topological order rather than a flat list. The
  grouping is load-bearing: a non-recursive component converges in one visit
  while a recursive one needs a bounded fixpoint, and a flat list cannot express
  that. The default now derives the order from `callees` instead of falling back
  to `all_methods` with no ordering guarantee.
- **The crate is now edition 2024** (from 2021). `rust-version` is unchanged at
  1.88.
- **`ir::ops` is now a directory module**, split into `def`, `kinds`, `vector`,
  `native`, `effects`, `visit`, `control`, `classify`, and `display`. Additive
  only: every type and method is re-exported from `ir::ops`, verified by diffing
  the public surface (108 types, 80 methods) before and after.

### Fixed

**Miscompiles.** Passes could produce wrong optimized IR, silently, in release
builds, on shapes that are ordinary for lifted native code:

- **Secondary (`flags`) definitions were dropped.** `BinaryOpInfo` presents a
  two-definition op through a single-`dest` view and `value_key()` omits `flags`,
  so GVN deleted an instruction whose flags a later `BranchFlags` still read.
  Strength reduction and reassociation built replacements with `flags: None`.
  All three now check *liveness* of the flags definition - a dead one still
  optimizes, a live one declines the rewrite.
- **Memory SSA versioned only the location a definition named**, so a barrier or
  an overlapping store left a may-aliasing cell's version untouched and the
  memory pass forwarded a value that had already been destroyed. Versioning now
  covers the may-alias closure, in both phi placement and renaming.
- **Range propagation proved `x & negative_mask` was the constant 0**, folding
  live branches away; `And` now delegates to `ValueRange::and_constant`.
- **A phi folded to a constant when its first operand was phi-defined**, deleting
  the opposite arm. Self-referential loop phis now fold correctly too.
- **Reassociation overwrote a shared `Const` in place**, corrupting every other
  reader; the use-count guard checked the intermediate result, not the constant.
- **Chained shifts combined past the operand width**, where masking semantics
  make two shifts unequal to one.
- **SCCP treated every second incoming edge of a merge as a back edge**,
  collapsing all merge precision, and never pruned a constant branch in the entry
  block. Back edges are now detected structurally.
- **Alias analysis treated distinct SSA ids as distinct objects.** Two ids
  routinely name one object, so `NoAlias` was unsound; `must_alias` is unchanged,
  so forwarding precision is preserved.
- **Self-cancelling identities fired on floats** (`x - x` is NaN, `x == x` is
  false for NaN) and emitted `I32` constants regardless of operand width.
- **Constraint reasoning read "cannot compare" as "proved"** (`is_none_or` where
  `is_some_and` was meant), and recorded signed constraints on the false edge of
  unsigned comparisons.
- **LICM hoisted uses above their definitions** - the trampoline filter ran after
  the operand-availability fixpoint; both now run to a joint fixpoint.
- **Block merging destroyed exception-region boundaries** that its own coalescing
  path protects, and treated `Leave` as a plain forwarding jump.
- **`Rcl`/`Rcr` folded as plain rotates.** They rotate *through the carry flag*,
  which is not an SSA operand; they no longer fold.
- **Shifts folded with the distance masked by the value's own type**, which
  matches no ISA. Out-of-range distances no longer fold.

**Robustness on malformed input.** The crate's inputs are attacker-controlled
binaries, and these shapes abort the process rather than being reported:

- **The verifier and several passes panicked on IR naming a non-existent block.**
  Raw `BitSet::contains`/`insert` assert, and block and variable indices taken
  straight from the IR reached them in `check_dominance`, `place_pruned_phis`,
  `SsaRebuilder::pre_clean_unreachable`, `DefUseIndex::build`, loop analysis, and
  LICM. All now use the bounds-tolerant accessors. The last four were found by
  the new fuzz targets, not by inspection.
- **`VarSet` now grows rather than dropping an out-of-range variable id**, which
  previously made the variable read back as absent - "dead", for a liveness set.
- **Symbolic expressions are bounded by node count, not only depth.** `x op x`
  doubles the node count while adding one to the depth, so the depth cap could
  not fire before memory was exhausted.
- **Memory SSA is bounded by a `locations × blocks` budget**, degrading to
  "optimize nothing" instead of exhausting memory; the points-to budget now
  counts work rather than worklist pops.
- **A panicking pass no longer destroys a method.** The scheduler *takes* the SSA
  before running a pass, so an unwind skipped every reinsertion.

**Verifier gaps.** Each of these let a class of corruption ship undetected:

- **A read of a variable nothing defines** is now reported as `UndefinedUse`.
  Two things hid it: `refresh_def_sites`, `strip_nops`, and block compaction all
  rewrote a destroyed definition to `DefSite::entry()`, making it look like an
  argument; and the orphan check exempted exactly that shape. This is what let
  three passes drop a `flags` definition undetected. One variable legitimately
  has no definition and is exempt: the exception object a catch or filter
  handler receives from the runtime, identified by the `Pop` at the handler's
  entry. `SsaRebuilder` already carved out that shape, and without the matching
  carve-out here the verifier rejected the IR the rebuilder is built to produce
  - failing every method with a handler as soon as a CFG-modifying pass
  triggered a rebuild.
- **A non-dense variables table** is now reported as `VariableTableNotDense`.
  `SsaFunction::variable(id)` is a raw index, so a dropped row silently redirects
  every higher id to a different variable's def site, type, and uses.
- **Duplicate phi operands on one edge** are now reported. The check compared
  operand predecessors as a *set*, so duplicates collapsed to one bit.
- **Boundary verification defaults to `VerifyLevel::Full`**, which includes the
  dominance check a mis-scoped edit breaks. Opt down with
  `SsaEditOptions::with_verify_level`.

**Determinism.** The downstream similarity pipeline is content-addressed and
requires byte-identical output: Memory SSA location iteration and
`IndexedGraph::find_any_cycle` both walked hash containers.

**Pre-existing soundness defects**, surfaced while building the memory and
numeric analyses:

- **Value-range propagation could prove a loop guard that is not true.** The
  analysis is optimistic, so its conclusions are sound only *at* the fixpoint,
  but it terminated on an iteration cap - and a truncated run leaves ranges too
  narrow, which proves comparisons that are not provable. On `i = 0; while i < 10
  { i += 1 }` the guard folded to constant `true` below a budget of 32, and the
  next pipeline iteration deleted the loop exit. Convergence is now load-bearing
  (`RangeResult` answers `None` to every query unless the fixpoint was reached)
  and widening provides the termination argument in place of the cap.
- **Range arithmetic ignored the destination width**, so a wrapping 32-bit `add`
  read as positive in `i64` and folded `sum < 0` to `false` - the opposite of the
  truth. Results escaping the declared width now yield no information. `Neg`,
  `Shl`, `Or`, and `Xor` transfer functions were added at the same time.
- **Memory SSA renaming leaked versions across sibling dominator subtrees.** The
  walk pushed versions but never popped on subtree exit, so a block's entry
  version depended on traversal order. Renaming is now an explicit-stack DFS that
  restores scope.
- **`MemoryLocation::Indirect` keyed on the address SSA value, not the address.**
  Accesses at different offsets off one base were unrelated rather than provably
  disjoint, and - the unsound direction - two `Indirect` locations with different
  address values were reported `NoAlias`, though two SSA pointers can hold one
  address. Identity was also unstable under GVN and LICM.
- **Array-element locations never used a constant index.**
  `ArrayIndex::Constant` was unreachable, so every array element may-aliased
  every other.

### Performance

**Large-function normalization.** A profile of a real 17,284-function PE (ANGLE
`libGLESv2.dll`) found 96 % of its lift time in a single 27,384-block function,
spent on work that scaled with the function rather than with the change being
made. Six fixes, in descending order of impact:

- LICM opened an edit scope - a whole-function snapshot, repair, and verification
  - *per loop*, and that function has 3,633 loops. It now processes the whole
  loop forest in one scope.
- `replace_uses_checked_with` scanned every instruction to find one variable's
  uses, once per redundant pair in GVN. The editor now maintains the use index
  across the session.
- `var_id_capacity` walks the function for the largest variable id, and eleven
  pass sites called it purely to size a bitset. The new O(1) `var_id_bound`
  replaces it for sizing.
- `SsaVarId::PLACEHOLDER` encodes `u32::MAX - 1`, and `var_id_capacity` folded it
  in like a real id - so a function holding an unrenamed phi reported ~4.29
  billion and callers allocated 512 MB bitsets. Now excluded.
- The verifier keyed four `HashMap`s on `SsaVarId` (SipHash on a dense integer)
  and allocated one per block.
- `get_definition` fell through to a whole-function scan for any phi-defined
  variable, which can only return `None`.

Net effect: whole-binary lift **1014.5 s → 34.6 s (29×)**, worst function
**978.1 s → 7.5 s (129×)**. Functions over 100 ms fell from 26 to 11. The one
behavioural change is LICM's failure granularity: a verifier rejection now
discards that invocation's hoists rather than one loop's.

**Algorithmic fixes.**

- **Trivial-phi elimination was cubic.** `replace_uses_checked_with` rewrites
  instruction uses only, so a phi feeding another phi survived its round and the
  fixpoint ran once per phi. Phi operands are now collapsed in the same round:
  **200 phis 42 ms → 0.66 ms, 800 phis 3.0 s → 10 ms, 1600 phis 26 s → 48 ms**.
- `SsaCfg::from_ssa` deduped synthetic handler edges with a scan of the whole
  edge list per handler - O(H·E) on an attacker-controlled handler table, on a
  structure most passes rebuild.
- The scheduler built the call graph twice per pass batch, inside its own
  fixpoint.
- Dominance frontiers allocated a dense n×n bitmatrix per call; rows are now
  allocated on first write (`BitSet::lazy`).
- `trace_to_phi` recursed into both operands of every binary op with no
  memoization - 2²⁰ traversals under its depth cap.
- `IndexedGraph::find_any_cycle` restarted a DFS from every node, O(V·(V+E)); it
  is now one Tarjan pass.
- Per-iteration rebuilds removed from block merging, control-flow simplification,
  loop canonicalization, copy propagation, and DCE; `compute_nesting` no longer
  recomputes a `BitSet` popcount per sort comparison; the dataflow solver folds
  the meet in place via `MeetSemiLattice::meet_into`.

**Allocation.** `DefUseIndex` and `SsaCfg::from_ssa` now use flattened
offsets-plus-values arrays instead of `Vec<Vec<_>>`; `SsaBlock`, `SsaVariable`,
and `PhiNode` implement `clone_from` so snapshot capacity reuse reaches inside
per-block and per-variable buffers; the verifier and rebuild repair loops reuse
scratch buffers instead of allocating per instruction; the points-to solver no
longer clones on every worklist pop. Measured on a native-lift consumer across
six per-architecture real-binary fixtures: **−37…−43 % allocations**,
**−13…−23 % allocated bytes**, **−13…−32 % wall-clock** on lift-and-verify
(p = 0.00).

Two supporting API additions, usable by hosts: **`ir::VarSet` and
`ir::VarMap<T>`**, dense containers keyed by `SsaVarId` that hold the rule that a
placeholder is not a variable so it cannot be forgotten at a call site; and
**`SsaFunction::var_id_bound`**, the O(1) sizing bound above.

`benches/ssa_repair.rs` measures these costs directly, including a size sweep
putting `rebuild_ssa` at 20-30× a whole-function snapshot - stable across two
decades of function size - and `PassTransaction` group execution at 1.6-1.8×
faster than per-pass snapshotting, rising to 20-28× on the terminating fixpoint
iteration.

## [0.3.0] - 2026-07-16

Native operation coverage for modern lifters - x87/FPU, SVE/SME, AMX tiles,
vector crypto, system/compute intrinsics, PAC - plus a domain-typed conversion
family replacing the single `Conv` op. Several effect-classification and
value-numbering correctness fixes ship alongside; see **Fixed**.

### Changed (breaking)

- **`SsaOp::Conv` is removed**, replaced by a domain-typed conversion family so
  each conversion carries only the fields that are meaningful for it:

  | Old | New | Notes |
  |-----|-----|-------|
  | `Conv` (int → int) | `IntConv` | Identical field set - mechanical rename. |
  | `Conv` (int → ptr) | `IntToPtr` | No `overflow_check`/`unsigned`. |
  | `Conv` (ptr → int) | `PtrToInt` | No `overflow_check`/`unsigned`. |
  | `Conv` (int → float) | `IntToFloat` | Keeps `overflow_check`/`unsigned`. |
  | `Conv` (float → int) | `FloatToInt` | Keeps `overflow_check`/`unsigned`. |
  | `Conv` (float → float) | `FloatConv` | Width change only; drops both flags. |

  `PtrAdd` is a new address-computation op, not a `Conv` replacement.
- **`SsaOp` gained 55 variants** (146 → 200), and `VectorUnaryKind` (+20),
  `VectorBinaryKind` (+23), `VectorCompareKind` (+8), `VectorTernaryKind` (+3),
  `AtomicRmwOp` (+3), and `SsaOpClass` (+`NativeIntrinsic`) also grew. No enum in
  this crate is `#[non_exhaustive]`, so downstream exhaustive matches must handle
  the new variants. This is deliberate: a lifter that silently ignores an
  unhandled op is a bug, so op additions are intended to break the build.
- **`ConstValue` equality is now structural, and the type is `Eq + Hash`.**
  Float arms compare and hash **bitwise**, which makes `Eq` reflexive and lets
  constants be hash-map keys. Two visible consequences: `F64(NAN) == F64(NAN)` is
  now `true`, and `F64(0.0) == F64(-0.0)` is now `false` (they are
  distinguishable at runtime via `1.0 / x`). IEEE-754 *semantic* comparison is
  unchanged and still lives in `ceq` and the `c*_un` family.
- **`SsaOp` and its operand payloads are now `Eq + Hash`.** No `Target` change is
  required - the trait already demanded `Eq + Hash` on its associated types.

### Fixed

- **`VectorStructLoadReplicate` (AArch64 `ld2r`/`ld3r`/`ld4r`) was classified
  `Pure`** despite reading memory through its address base. GVN could CSE two of
  them across an intervening store, and DCE could delete them outright. It now
  classifies as `Read` + `TrapClass::MemoryFault` and reports `may_throw()`, like
  every other vector load.
- **GVN could merge distinct `ComputeFlags` computations.** `ComputeFlags` models
  the flags of `bsf`/`bsr`/`popcnt`/`bt` alike but carries no opcode
  discriminator, so its result is not a function of its SSA operands; two
  different native flag computations over the same operands produced one key and
  the wrong flags value. It is no longer value-numbered.
- **GVN could merge `CallClobber` markers**, aliasing the fresh undefined values
  of two different calls' caller-saved registers (all of its operands are
  definitions, which the key normalizes to a sentinel). It is no longer
  value-numbered. `Phi` is likewise excluded - it is block-relative, and the key
  does not encode the defining block.
- **`SsaEditor::nop_instruction` left the removed value's `result_type` stamped
  on the `Nop`.** `set_op_preserving_type` now clears the type when the new op
  has no destination.
- **`SystemOpKind::Barrier` (`dsb`/`dmb`/`isb`/`mfence`) was classified `Write`.**
  It is an ordering construct, not a clobber: it now classifies as `Fence`, so
  Memory SSA emits a `MemoryOp::Barrier` and the verifier's fence invariant
  applies.
- **`setffr`/`wrffr` were deletable by DCE.** They write the SVE first-fault
  register, which is not an SSA operand, and their `outputs` may be empty - pure
  plus zero definitions meant DCE removed them, dropping the FFR initialization a
  following first-faulting load depends on. They now report `Opaque` effects.
- **Pointer conversions sign-extended when folded.** `IntToPtr`/`PtrToInt`
  hardcoded a signed source, so a 32-bit `0x8000_0000` would widen to
  `0xFFFF_FFFF_8000_0000` on a 64-bit target. Pointers are unsigned and now
  zero-extend. (Latent: no in-tree `Target` implements `convert_const`.)

- **LICM did not converge on functions with deep loop-invariant dependency
  chains.** The hoist phase moved only one dependency "wave" per invocation -
  leaving dependent invariants for a later call - so deeply-chained invariants in
  large loops needed O(chain-depth) expensive invocations and routinely exhausted
  the driving fixpoint's iteration cap with work still pending. It now hoists a
  loop's entire invariant chain in one pass, inserting in topological order so a
  hoisted definition always precedes its hoisted uses.
- **Loop canonicalization oscillated against CFG simplification.** `controlflow`
  (jump threading) and `blockmerge` (trampoline elimination) now preserve
  canonical loop preheaders and unified latches instead of removing them as empty
  forwarding blocks - which `loopcanon` immediately re-inserted, so the
  normalization fixpoint never settled. Loop-simplify form is now stable (the
  same trade-off LLVM's `simplifycfg` makes).

### Performance

- **GVN's generic value key is now structured rather than a formatted string.**
  It stores the operand-normalized `SsaOp` and probes via derived `Eq`/`Hash`,
  removing a per-candidate deep clone, a `Debug` render, and a `String`
  allocation, and turning every map probe from a string compare into a
  structural one.
- LICM `can_hoist` is O(1) per candidate instead of O(loop). The
  "result feeds a phi on a loop back-edge" test is precomputed once per loop as a
  single backward taint propagation seeded from the back-edge phi operands,
  replacing a fresh forward def-use traversal per candidate
  (O(candidates × loop) → O(loop)).
- LICM invariant detection and hoist-availability no longer scan every variable
  in the function once per loop; the loop-body-defined variable set is built once
  per loop in O(loop-body) (O(loops × variables) → O(loops × loop-body)).
- Loop canonicalization re-analyzes the loop forest once per pass instead of once
  per transformation: each pass now canonicalizes every loop the forest reports
  (still one transformation per loop per pass, preserving phi-management
  simplicity), turning O(transformations × loop-analysis) into
  O(passes × loop-analysis).
- GVN builds the CFG and dominator tree once per run rather than rebuilding it
  (and rescanning every block) for each redundant value pair.

Together these make the normalization pipeline converge in a couple of iterations
on control-flow-flattened inputs (many small nested loops with long invariant
chains), where it previously ran to the iteration cap without converging and
spent super-linear time per call. Output is unchanged.

### Added

- Native intrinsic modeling: `NativeIntrinsic`, `SystemOp`, `ComputeOp`,
  `VectorCrypto`, `TileOp`, `BcdAdjust`, x87/FPU (`FpTranscendental`,
  `FpuControl`), and pointer authentication (`PacKind`).
- SVE/SME and AMX operations: predicate/first-fault ops, SVE compute, SME
  outer-product and ZA-tile ops, matrix multiply-accumulate, tile operations.
- **`serde` feature** (off by default): serializes the IR data model - the
  operation-kind taxonomy, the native descriptors, and the SSA graph itself
  (`SsaFunction` and everything reachable from it: blocks, instructions, ops,
  phis, variables, constants, exception handlers).

  Generic IR types carry `#[serde(bound(...))]`, so `SsaFunction<T>` is
  serializable exactly when the host's `Target` associated types are. Hosts that
  don't serialize the IR are unaffected: the impl does not apply to them, and no
  serde bound is forced onto `Target`.

  Two encoding decisions are part of the wire contract:
  - `SsaVarId` serializes as its **logical index**, not its internal
    complement encoding (an `Option`-niche layout optimization that must not leak
    into a persisted format).
  - Maps keyed by `VariableOrigin` encode as `(key, value)` sequences. A derived
    map would compile but fail at runtime with "key must be a string" in every
    format that requires string keys, JSON included.

  Not covered: borrowed views (`SsaDefs<'a>`, `MemoryEffect<'a, T>`), transient
  pass machinery (builders, editors, edit reports), and `SsaFeatureToken` - its
  `&'static str` opcode can serialize but cannot deserialize, so a derive there
  would be a one-way trap.
- `num_enum::{IntoPrimitive, TryFromPrimitive}` on seven kind enums. **Note:**
  this pins those enums' numeric discriminants as public API - inserting a
  variant mid-enum silently remaps any value a host persisted by discriminant.
  The `serde` derives encode by variant *name* and are not affected.
- New public helpers: `SsaVarId::as_u32`, `SsaInstruction::set_op_preserving_type`,
  `SsaOp::{visit_operands, visit_operands_mut, replace_uses_with,
  arith_signedness, compare_kind, memory_effect}`, and a `fp_classify` builder.
- `ConstValue` scalar folds recurse lane-wise into `Vector` operands (previously
  returned `None`).
- `SsaEditor::replace_uses_checked_with` - replace instruction uses against a
  caller-supplied dominator tree, letting a pass that rewrites many variables
  (e.g. GVN) build the tree once and reuse it across the whole batch instead of
  per replacement.
- `BitSet::{contains_checked, insert_checked}` - bounds-tolerant accessors that
  treat an out-of-range index as unset rather than panicking, for callers whose
  index comes from data that may legitimately name a position outside the set
  (e.g. a terminator referencing a block that was never recovered).
- The lattice traits are re-exported from `analysis::dataflow`
  (`MeetSemiLattice`, `JoinSemiLattice`, `Lattice`), matching every other trait
  the module documents. They were previously reachable only through
  `analysis::dataflow::lattice::`, so the path the docs told you to use did not
  compile.

## [0.2.0] - 2026-06-03

Major release: a target-agnostic **native SSA substrate** for modern lifters,
new construction/editing infrastructure, and a broad performance/memory pass.
A few IR enum shapes changed (see **Changed**).

### Added

- Native SSA substrate: target-independent pointer sizes & endianness;
  first-class SIMD/vector operations with target-independent lane/vector-type
  semantics; native atomics (exchange, lock-RMW, compare-exchange); native
  opaque operations with machine-state clobbers; multi-output SSA definitions;
  boolean ops and native condition helpers; native flag semantics; and implicit
  wide (low/high, quotient/remainder) arithmetic.
- Memory effect summaries, exception/interrupt support, and native operation
  classes plus target-generic feature tokens.
- Fluent SSA builder (`ir::function::builder`) and a checked, verifier-preserving
  SSA editor (`ir::function::editor`); all built-in passes migrated onto the
  checked mutation APIs.
- Recommended normalization-pipeline API, pass bisection/debug hooks, and
  structured verifier diagnostics.
- Expanded `Target` trait (vector descriptors, pointer sizes, endianness),
  `MockTarget`, and a much larger test suite (builder, scheduling, verifier,
  pipeline, and canonicalization coverage).
- Allocation-free helpers: `SsaOp::{uses_var, for_each_successor, has_successor}`,
  `SsaInstruction::{uses_var, for_each_variable}`, `SsaBlock::for_each_successor`,
  `SymbolicExpr::for_each_variable`, `SsaFunction::compute_predecessors`,
  `BitSet::is_full`, `EventLog::into_events`, `EventListener::is_enabled`.

### Changed (breaking)

- `SsaOp::NativeOpaque` is now a tuple variant wrapping a boxed payload
  (`NativeOpaque(Box<NativeOpaqueData>)`) instead of an inline struct variant.
- `ConstValue` heap-bearing arms are now boxed: `Vector(Box<[ConstValue<T>]>)`,
  `DecryptedString(Box<str>)`, `DecryptedArray(Box<DecryptedArrayData<T>>)`.
- `SsaOp` and `ConstValue` gained many new variants for the native substrate;
  exhaustive downstream matches must handle them.

### Performance & memory

- Shrunk core IR types ~3-4×: `SsaOp` 168→40 B, `SsaInstruction` 176→48 B,
  `Option<SsaVarId>` 16→4 B (niche-encoded `SsaVarId`), `ConstValue` 40→24 B,
  `PhiOperand` 16→8 B; guarded by a `size_of` regression test.
- Removed hot-loop allocations (`uses()`/`successors()` purge, word-skipping
  `BitSet` iterator, DFS/postorder scratch reuse, cached solver exit set).
- `DefUseIndex` uses dense `Vec`-indexed storage instead of `BTreeMap`.
- De-quadratized DCE, GVN removal, jump-threading safety check, LICM invariant
  detection, predicate branch evaluation, trivial-phi predecessor build, and
  block-merge redirection; dataflow solver uses an RPO-priority worklist.
- `DirectedGraph` stores neighbor ids inline, `IndexedGraph` dedups edges in
  O(1), and cycle detection is iterative (stack-safe on deep graphs).
- Scheduler dirty-set membership is O(1); logging allocates nothing under
  `NullListener`.

## [0.1.0] - 2026-05-09

Initial standalone release.

### Added

- Target-agnostic SSA IR for blocks, instructions, phi nodes, variables, values,
  exception handlers, and functions.
- SSA analyses for CFGs, constants, liveness, memory, phi placement, symbolic
  expressions, dataflow, def-use, loop structure, and verification.
- Optimization and deobfuscation passes including algebraic simplification,
  block merging, control-flow cleanup, copy propagation, dead-code elimination,
  GVN, LICM, loop canonicalization, reassociation, scheduling, strength
  reduction, and jump threading.
- Generic graph and bitset utilities used by the IR and analyses.
- Host adapter traits and a pass scheduler for integrating analyssa into target
  lifters without tying the crate to one instruction set or metadata model.

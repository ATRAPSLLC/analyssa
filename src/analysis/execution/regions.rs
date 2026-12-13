//! What the ways of a launch's decision this launch did not take may change,
//! accounted where the decision's region ends.
//!
//! A branch a value depending on the process launch decides sends this
//! launch one way and another launch perhaps another ([`Governed`]). The run
//! follows this launch's way alone, marking what it defines and writes there
//! as varying. Another launch's way through the same region may define the
//! region's values otherwise, and may write where this launch's did not: a
//! loop whose exit the launch decides runs as many rounds as each launch's
//! vectors hold entries. Where the region ends, each value the region
//! defines therefore varies, and so does each byte another launch's way may
//! write ([`Region`]).
//!
//! One region is known better: a walk over one of the launch's vectors to
//! its terminator ([`Walk`]). The vectors hold no null entry before their
//! terminator, so a pointer stepping a word at a time from a vector's first
//! entry, past each entry it found non-null, stops at the vector's
//! terminator in every launch: where it stops moves with the vector's
//! length and lies at the same place of the launch's layout
//! ([`LaunchLayout`]). The walk's rounds are the vector's entry count, so
//! every value the loop steps by a fixed amount a round ends moving with it,
//! and what the loop writes through such a value lies between where it
//! started and where it ended, in every launch.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use crate::{
    analysis::{
        execution::{
            dependence::{COUNTED, Dependence, LaunchShift},
            frame::{Frame, Governed},
            shape::Shape,
            value::{Address, Root},
        },
        guards::{Definitions, Question},
    },
    ir::{SsaOp, function::SsaFunction, variable::SsaVarId},
    pointer::PointerSize,
    target::Target,
};

/// Where a run's launch lays its vectors out: each vector's first entry and
/// terminator, relative to the entry stack pointer under its root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchLayout {
    /// The root the launch lies under.
    root: Root,
    /// The entry stack pointer's offset under it.
    entry: i64,
    /// The width of a vector's entry.
    width: i64,
    /// Each vector's first entry and terminator, by offset from the entry
    /// stack pointer, in the order they lie.
    vectors: Vec<(i64, i64)>,
}

impl LaunchLayout {
    /// The layout of a launch entered with its stack pointer at `entry`,
    /// whose vectors lie at `vectors` from it, of `width`-wide entries.
    #[must_use]
    pub fn new(entry: Address, vectors: &[Range<i64>], width: PointerSize) -> Self {
        Self {
            root: entry.root(),
            entry: entry.offset(),
            width: i64::try_from(width.bytes()).unwrap_or(8),
            vectors: vectors
                .iter()
                .take(COUNTED)
                .map(|vector| (vector.start, vector.end))
                .collect(),
        }
    }

    /// How a cell `offset` bytes from the entry stack pointer moves with the
    /// launch: a word per entry of each vector whose terminator lies at or
    /// before it.
    #[must_use]
    pub fn position(&self, offset: i64) -> Dependence {
        let mut shift = LaunchShift::ZERO;
        for (vector, (_, terminator)) in self.vectors.iter().enumerate() {
            if *terminator <= offset {
                match LaunchShift::per_entry(vector, self.width)
                    .and_then(|step| shift.checked_add(step))
                {
                    Some(moved) => shift = moved,
                    None => return Dependence::Varies,
                }
            }
        }
        Dependence::moving(shift)
    }

    /// How many entries each vector holds in this launch.
    #[must_use]
    pub fn counts(&self) -> [i64; COUNTED] {
        let mut counts = [0; COUNTED];
        for (count, (start, terminator)) in counts.iter_mut().zip(&self.vectors) {
            *count = terminator
                .saturating_sub(*start)
                .checked_div(self.width)
                .unwrap_or(0);
        }
        counts
    }

    /// The offset from the entry stack pointer `address` lies at, where it
    /// lies under the launch's root.
    fn offset_of(&self, address: Address) -> Option<i64> {
        (address.root() == self.root).then(|| address.offset().wrapping_sub(self.entry))
    }

    /// The vector whose terminator `address` is.
    fn terminated_at(&self, address: Address) -> Option<usize> {
        let offset = self.offset_of(address)?;
        self.vectors
            .iter()
            .position(|(_, terminator)| *terminator == offset)
    }

    /// The first entry of vector `vector`, under the launch's root, with how
    /// its position moves: a word per entry of each vector before it, its
    /// own terminator not among them where it holds none.
    fn start(&self, vector: usize) -> Option<(i64, Dependence)> {
        let (start, _) = self.vectors.get(vector)?;
        let mut shift = LaunchShift::ZERO;
        for before in 0..vector {
            shift = shift.checked_add(LaunchShift::per_entry(before, self.width)?)?;
        }
        Some((self.entry.checked_add(*start)?, Dependence::moving(shift)))
    }

    /// How the terminator of vector `vector` moves.
    fn terminator(&self, vector: usize) -> Option<Dependence> {
        let (_, terminator) = self.vectors.get(vector)?;
        Some(self.position(*terminator))
    }
}

/// What one region of a launch's decision defines and writes: the blocks a
/// way from the decision reaches before the region's end.
#[derive(Debug, Default)]
pub struct Region {
    /// The region's blocks.
    blocks: BTreeSet<usize>,
    /// The values its blocks define, phis first in each block, blocks in
    /// order.
    defined: Vec<SsaVarId>,
    /// The stores its blocks make: the value naming the address, and how
    /// many bytes, zero where the store does not state it.
    stores: Vec<(SsaVarId, usize)>,
    /// Whether one of its blocks writes where no address it names says: a
    /// call, an operation writing memory it does not address.
    anywhere: bool,
}

impl Region {
    /// The region of `governed` in `ssa`: the blocks reachable from its
    /// decision before its end, or every block where it names no decision.
    pub fn of<T: Target>(ssa: &SsaFunction<T>, shape: &Shape, governed: Governed) -> Self {
        let blocks: BTreeSet<usize> = match governed.decision {
            None => (0..ssa.block_count()).collect(),
            Some(decision) => {
                let mut reached = BTreeSet::new();
                let mut pending = Vec::new();
                let mut enter = |block: usize, pending: &mut Vec<usize>| {
                    if Some(block) != governed.end && reached.insert(block) {
                        pending.push(block);
                    }
                };
                let successors = |block: usize| -> Vec<usize> {
                    let mut next: Vec<usize> = ssa
                        .block(block)
                        .map(|held| held.successors().into_iter().collect())
                        .unwrap_or_default();
                    if let Some(dispatch) = shape.dispatch(block) {
                        next.extend(dispatch.entries().iter().map(|(entry, _)| *entry));
                    }
                    next
                };
                for block in successors(decision) {
                    enter(block, &mut pending);
                }
                while let Some(block) = pending.pop() {
                    for next in successors(block) {
                        enter(next, &mut pending);
                    }
                }
                reached
            }
        };
        let mut ordered: Vec<usize> = blocks.iter().copied().collect();
        ordered.sort_unstable_by_key(|block| shape.rank(*block));
        let mut region = Self {
            blocks,
            ..Self::default()
        };
        for block in ordered {
            let Some(held) = ssa.block(block) else {
                continue;
            };
            region
                .defined
                .extend(held.phi_nodes().iter().map(|phi| phi.result()));
            for instruction in held.instructions() {
                let op = instruction.op();
                region.defined.extend(op.defs());
                let mut addressed = false;
                op.for_each_addressed_access(|access| {
                    if access.writes {
                        addressed = true;
                        let bytes = access
                            .width_bits
                            .and_then(|bits| usize::try_from(bits.div_ceil(8)).ok())
                            .unwrap_or(0);
                        region.stores.push((access.addr, bytes));
                    }
                });
                if op.as_call().is_some() || (!addressed && op.effects().writes_memory()) {
                    region.anywhere = true;
                }
            }
        }
        region
    }

    /// Whether `block` lies in the region.
    #[must_use]
    pub fn contains(&self, block: usize) -> bool {
        self.blocks.contains(&block)
    }

    /// The values the region's blocks define.
    #[must_use]
    pub fn defined(&self) -> &[SsaVarId] {
        &self.defined
    }

    /// The stores the region's blocks make, by the value naming the address
    /// and how many bytes, zero where unstated.
    #[must_use]
    pub fn stores(&self) -> &[(SsaVarId, usize)] {
        &self.stores
    }

    /// Whether a block of the region writes where no address it names says.
    #[must_use]
    pub const fn anywhere(&self) -> bool {
        self.anywhere
    }
}

/// A value of a loop that moves by a fixed step each round: a phi of the
/// loop's header, `offset` bytes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Induction {
    /// The header's phi.
    pub phi: SsaVarId,
    /// The loop's header.
    pub header: usize,
    /// The phi's one operand from outside the loop.
    pub entry: SsaVarId,
    /// What each round adds to it.
    pub step: i64,
    /// How far the value lies from the phi.
    pub offset: i64,
}

impl Induction {
    /// The induction `value` is in `ssa`: a header phi whose one operand
    /// from outside its loop enters it and each operand from inside adds one
    /// step to it, or a value a fixed offset from one. `None` for any other
    /// value.
    pub fn of<T: Target>(
        ssa: &SsaFunction<T>,
        definitions: &Definitions<T>,
        shape: &Shape,
        value: SsaVarId,
        ptr_size: PointerSize,
    ) -> Option<Self> {
        let (base, offset) = Self::offset_from(definitions, value, ptr_size, None)?;
        if definitions.get_definition(base).is_some() {
            return None;
        }
        let header = ssa.variable(base)?.def_site().block();
        if !shape.is_header(header) {
            return None;
        }
        let phi = ssa
            .block(header)?
            .phi_nodes()
            .iter()
            .find(|phi| phi.result() == base)?;
        let mut entry = None;
        let mut step = None;
        for operand in phi.operands() {
            if shape.in_loop(header, operand.predecessor()) {
                let (from, added) =
                    Self::offset_from(definitions, operand.value(), ptr_size, Some(base))?;
                if from != base || added == 0 || step.is_some_and(|step| step != added) {
                    return None;
                }
                step = Some(added);
            } else if entry.replace(operand.value()).is_some() {
                return None;
            }
        }
        Some(Self {
            phi: base,
            header,
            entry: entry?,
            step: step?,
            offset,
        })
    }

    /// The value `value` lies a fixed offset from, through copies, sums and
    /// differences with literals: the first value on the way defined
    /// otherwise, or `stop` where it is met, with the offset.
    pub fn offset_from<T: Target>(
        definitions: &Definitions<T>,
        value: SsaVarId,
        ptr_size: PointerSize,
        stop: Option<SsaVarId>,
    ) -> Option<(SsaVarId, i64)> {
        let literal = |value: SsaVarId| -> Option<i64> {
            let (bits, width) = definitions.literal(value, ptr_size)?;
            let shift = 64_u32.checked_sub(width)?;
            Some((bits.cast_signed() << shift) >> shift)
        };
        let mut current = value;
        let mut offset = 0_i64;
        for _ in 0..64 {
            if Some(current) == stop {
                return Some((current, offset));
            }
            match definitions.get_definition(current) {
                Some(SsaOp::Copy { src, .. }) => current = *src,
                Some(SsaOp::Add { left, right, .. }) => {
                    if let Some(added) = literal(*right) {
                        offset = offset.checked_add(added)?;
                        current = *left;
                    } else {
                        offset = offset.checked_add(literal(*left)?)?;
                        current = *right;
                    }
                }
                Some(SsaOp::Sub { left, right, .. }) => {
                    offset = offset.checked_sub(literal(*right)?)?;
                    current = *left;
                }
                Some(SsaOp::PtrAdd {
                    base,
                    index: None,
                    offset: added,
                    ..
                }) => {
                    offset = offset.checked_add(*added)?;
                    current = *base;
                }
                _ => return Some((current, offset)),
            }
        }
        None
    }
}

/// A walk over one of the launch's vectors to its terminator, ending at the
/// edge a region of the launch's decision ends by ([`Self::of`]).
#[derive(Debug, Default)]
pub struct Walk {
    /// How each value of the walk's loop the edge leaves with depends on the
    /// launch, where the walk states it.
    resolved: BTreeMap<SsaVarId, Dependence>,
}

impl Walk {
    /// The walk ending at the edge from `from` to `end` of `ssa`, run in
    /// `frame`, where one does: the edge proves a word loaded from a pointer
    /// null, the pointer is the phi of a loop that steps it a word a round
    /// from a vector's first entry, every round going on only past an entry
    /// it found non-null, and it holds that vector's terminator here. The
    /// loop's values that step by a fixed amount a round then move with the
    /// vector's length, and so does each value a fixed offset from one that
    /// the round runs on every way to the edge.
    #[allow(clippy::too_many_arguments)]
    pub fn of<T: Target>(
        ssa: &SsaFunction<T>,
        definitions: &Definitions<T>,
        shape: &Shape,
        region: &Region,
        frame: &Frame<T>,
        layout: &LaunchLayout,
        (from, end): (usize, usize),
        ptr_size: PointerSize,
    ) -> Option<Self> {
        let width = i64::try_from(ptr_size.bytes()).ok()?;
        let terminator = ssa.block(from)?.control_terminator()?;
        let (question, holds) = Question::of_terminator(terminator, definitions)?;
        let (true_target, false_target) = match terminator {
            SsaOp::Branch {
                true_target,
                false_target,
                ..
            }
            | SsaOp::BranchCmp {
                true_target,
                false_target,
                ..
            }
            | SsaOp::BranchFlags {
                true_target,
                false_target,
                ..
            } => (*true_target, *false_target),
            _ => return None,
        };
        if true_target == false_target {
            return None;
        }
        let (answered, onward) = if end == true_target {
            (holds, false_target)
        } else if end == false_target {
            (!holds, true_target)
        } else {
            return None;
        };
        let equality = question.equality(answered, ssa, definitions, ptr_size)?;
        if equality.bits() != 0 {
            return None;
        }
        // The word proved null is a whole entry loaded from the pointer.
        let mut loaded = None;
        let mut accesses = 0_usize;
        definitions
            .get_definition(equality.value())?
            .for_each_addressed_access(|access| {
                accesses = accesses.saturating_add(1);
                if access.reads
                    && !access.writes
                    && access.width_bits.map(i64::from) == width.checked_mul(8)
                {
                    loaded = Some(access.addr);
                }
            });
        let pointer = loaded.filter(|_| accesses == 1)?;
        let walk = Induction::of(ssa, definitions, shape, pointer, ptr_size)?;
        if walk.offset != 0 || walk.step != width || !shape.in_loop(walk.header, from) {
            return None;
        }
        // Every round goes on only past an entry it found non-null: each way
        // back to the header leaves by this branch's other edge, or passes a
        // block that edge alone enters.
        let latches = shape.latches(walk.header);
        if latches.is_empty()
            || !latches.iter().all(|latch| {
                (*latch == from && onward == walk.header)
                    || (onward != walk.header
                        && !shape.meets(onward)
                        && shape.dominates(onward, *latch))
            })
        {
            return None;
        }
        // It stands at a vector's terminator, having started at its first
        // entry: what it knows of both says so, and nothing it forgot does.
        let at = frame.known(ssa, pointer)?.address()?;
        let vector = layout.terminated_at(at)?;
        let (start, start_moves) = layout.start(vector)?;
        let entered = frame.known(ssa, walk.entry)?.address()?;
        if region.contains(ssa.variable(walk.entry)?.def_site().block())
            || entered.root() != at.root()
            || entered.offset() != start
            || frame.dependence(walk.entry) != start_moves
        {
            return None;
        }
        // The rounds the walk made are the vector's entries.
        let rounds = layout
            .terminator(vector)?
            .minus(start_moves)
            .shift()?
            .checked_div_exact(width)?;
        let rounds = Dependence::moving(rounds);
        let mut resolved = BTreeMap::new();
        for phi in ssa.block(walk.header)?.phi_nodes() {
            let value = phi.result();
            let Some(stepped) = Induction::of(ssa, definitions, shape, value, ptr_size) else {
                continue;
            };
            if stepped.offset != 0
                || region.contains(ssa.variable(stepped.entry)?.def_site().block())
            {
                continue;
            }
            let moved = frame
                .dependence(stepped.entry)
                .plus(rounds.scaled(i128::from(stepped.step)));
            if moved != Dependence::Varies {
                resolved.insert(value, moved);
            }
        }
        // A value a fixed offset from a stepped one, defined on every way
        // to the edge in the round that leaves by it, moves alike.
        for value in region.defined() {
            if resolved.contains_key(value) {
                continue;
            }
            let Some(block) = ssa
                .variable(*value)
                .map(|variable| variable.def_site().block())
            else {
                continue;
            };
            if !shape.in_loop(walk.header, block) || !shape.dominates(block, from) {
                continue;
            }
            if let Some((base, _)) = Induction::offset_from(definitions, *value, ptr_size, None)
                && let Some(moved) = resolved.get(&base)
            {
                resolved.insert(*value, *moved);
            }
        }
        Some(Self { resolved })
    }

    /// How `value` depends on the launch where the walk ends, where the walk
    /// states it.
    #[must_use]
    pub fn resolved(&self, value: SsaVarId) -> Option<Dependence> {
        self.resolved.get(&value).copied()
    }
}

/// Where a write lies in every launch: an address under a root, by its
/// offset in this launch and how it moves.
pub type Bound = (i64, LaunchShift);

/// Where the stores at `address`, `bytes` wide, of a region another launch
/// may run more or fewer rounds of, may write: from where their loop
/// started it on, in the direction it steps, up to where the walk ended it
/// where a walk did ([`Walk`]), without end otherwise. `None` where the
/// address is no stepped value of a loop whose start the frame holds.
pub fn reach<T: Target>(
    ssa: &SsaFunction<T>,
    definitions: &Definitions<T>,
    shape: &Shape,
    frame: &Frame<T>,
    walk: Option<&Walk>,
    (address, bytes): (SsaVarId, usize),
    ptr_size: PointerSize,
) -> Option<(Root, Option<Bound>, Option<Bound>)> {
    let stepped = Induction::of(ssa, definitions, shape, address, ptr_size)?;
    let started = frame.known(ssa, stepped.entry)?.address()?;
    let start_moves = frame.dependence(stepped.entry).shift()?;
    let first = started.offset().checked_add(stepped.offset)?;
    let width = i64::try_from(bytes.max(1)).ok()?;
    let ended = walk
        .and_then(|walk| walk.resolved(stepped.phi))
        .and_then(Dependence::shift)
        .zip(
            frame
                .known(ssa, stepped.phi)
                .and_then(|held| held.address()),
        )
        .and_then(|(moves, last)| Some((last.offset().checked_add(stepped.offset)?, moves)));
    let (low, high) = if stepped.step > 0 {
        (
            Some((first, start_moves)),
            ended.and_then(|(last, moves)| Some((last.checked_add(width)?, moves))),
        )
    } else {
        (ended, Some((first.checked_add(width)?, start_moves)))
    };
    Some((started.root(), low, high))
}

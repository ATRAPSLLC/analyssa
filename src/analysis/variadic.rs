//! What a variadic function reads of the arguments past its named ones.
//!
//! A function taking arguments past its named parameters reads them through
//! the list `va_start` gives it ([`SsaOp::ArgList`]), one at a time
//! ([`SsaOp::ArgNext`] through a list object, [`SsaOp::ArgStep`] of a list
//! held as a value). How many it reads, and of which types, is what each of
//! its calls passes, and a call is read right only knowing it. A function
//! reading a format learns it from the format; one reading a count of them,
//! `sum(3, a, b, c)`, from the count, which a loop of its own runs that many
//! times ([`CountedRuns`]).
//!
//! [`ArgReads::of`] states the reads of a function that reads its one list
//! in order and hands it to nothing, each a number of times a call fixes:
//! once, or as many as a count it is handed and a constant more.
//! [`ArgReads::unnamed`] reads them for one call's counts.

use std::collections::BTreeMap;

use crate::{
    analysis::{
        address::AddressWalk,
        cfg::SsaCfg,
        congruence::Congruence,
        decide::{Known, decide_operands, taken_target_known},
        defuse::DefUseIndex,
        loops::{Cycles, LoopForest, detect_loops},
        range::ValueRange,
        reach::CountedRuns,
    },
    graph::{
        Adjacency, NodeId, RootedGraph, Successors,
        algorithms::{DominatorTree, compute_dominators},
    },
    ir::{CmpKind, SsaFunction, SsaOp, SsaVarId},
    pointer::PointerSize,
    target::Target,
};

/// What a variadic function reads of its unnamed arguments, in the order it
/// reads them: runs of reads, each run as many times as a call fixes.
#[derive(Debug, Clone)]
pub struct ArgReads<T: Target> {
    /// The runs of reads, in order.
    segments: Vec<ArgSegment<T>>,
    /// Each count a run is counted by, with the least and the most value of
    /// it the reads are stated for: the least that runs every loop it
    /// counts at least once, the most the narrowest width a loop reads it at
    /// holds as a signed number ([`CountedRuns::bits`]), and no negative one
    /// where that width is narrower than its own.
    counts: BTreeMap<SsaVarId, (i64, i64)>,
}

/// Reads of one list that run as many times as each other, in order.
#[derive(Debug, Clone)]
pub struct ArgSegment<T: Target> {
    /// The types read each time the segment runs, in order.
    pub types: Vec<T::Type>,
    /// How many times it runs in a call: once where `None`.
    pub runs: Option<CountedRuns>,
}

/// One read of the list.
#[derive(Debug, Clone, Copy)]
struct Read {
    /// The block holding it.
    block: usize,
    /// Its row in the block.
    row: usize,
    /// The list it reads: the list object's address, or the list value.
    list: SsaVarId,
    /// The list past it, where the list is a value.
    next: Option<SsaVarId>,
    /// How many times it runs in one entry of its loop; once where `None`.
    runs: Option<CountedRuns>,
}

/// The one store of the list into the object it is read through.
#[derive(Debug, Clone, Copy)]
struct Store {
    /// The block holding it.
    block: usize,
    /// Its row in the block.
    row: usize,
    /// The object's address.
    object: SsaVarId,
}

impl<T: Target> ArgReads<T> {
    /// What `ir` reads of its unnamed arguments, where it reads them in an
    /// order every call keeps and as many times as each call fixes.
    ///
    /// The function starts one list ([`SsaOp::ArgList`]) and reads it
    /// through one list object it stores it in once, or as a value it steps
    /// along, and does nothing else with it but compare it. Each read runs
    /// once in a call, in a block on no cycle, or as many times as a loop
    /// that holds no other and lies in none counts it ([`CountedRuns`]),
    /// `steps` saying how far a list held as a value moves past an argument
    /// of a type, which is its ABI's.
    ///
    /// A run is stated for every count making each loop it counts run at
    /// least once. Under that, a branch outside every loop that compares a
    /// count, or what it is computed from, with constants is decided for
    /// every such count ([`taken_target_known`]): the test keeping the loop
    /// out where the count is none. With those branches decided, every read
    /// lies on every way to a return, the reads before a loop dominating it
    /// and the ones after it dominated by it, so every call that returns
    /// reads them all in this order; and a list held as a value goes from
    /// each read to the next, round each loop from its last read to its
    /// first. `None` where any of it fails: a read on one way and not
    /// another, a loop its exits do not count, a list handed to a call.
    #[must_use]
    pub fn of(
        ir: &SsaFunction<T>,
        ptr_size: PointerSize,
        steps: &dyn Fn(&T::Type) -> Option<i64>,
    ) -> Option<Self> {
        let mut starts = ir
            .iter_instructions()
            .filter_map(|(_, _, row)| match row.op() {
                SsaOp::ArgList { dest } => Some(*dest),
                _ => None,
            });
        let start = starts.next()?;
        if starts.next().is_some() {
            return None;
        }
        let (object, mut reads) = Self::reads(ir, ptr_size, start)?;
        // A list read that is none of these is one the function did not
        // start here.
        let read_anywhere = ir
            .iter_instructions()
            .filter(|(_, _, row)| matches!(row.op(), SsaOp::ArgNext { .. } | SsaOp::ArgStep { .. }))
            .count();
        if reads.is_empty() || read_anywhere != reads.len() {
            return None;
        }
        let cfg = SsaCfg::from_ssa(ir);
        let dominators = cfg.dominators();
        let loops = detect_loops(&cfg, &dominators);
        let cycles = Cycles::of(&cfg);
        let counted = CountedRuns::of(ir, ptr_size, steps);
        for read in &mut reads {
            match counted.get(&read.block) {
                Some(runs) => {
                    // Entered once in a call: a loop on no wider cycle.
                    let header = runs.header;
                    let info = loops.loop_for_header(NodeId::new(header))?;
                    let component = cycles.cycle(header);
                    if cycles
                        .iter()
                        .any(|(block, of)| of == component && !info.contains(NodeId::new(block)))
                    {
                        return None;
                    }
                    read.runs = Some(*runs);
                }
                None if cycles.cycle(read.block).is_none() => {}
                None => return None,
            }
        }
        // The least of each count that runs every loop it counts.
        let mut counts: BTreeMap<SsaVarId, (i64, i64)> = BTreeMap::new();
        for runs in reads.iter().filter_map(|read| read.runs) {
            let own = ir
                .bit_width(runs.count)
                .filter(|bits| (1..=64).contains(bits))?;
            let bits = own.min(runs.bits);
            let least = 1i64.checked_sub(runs.extra)?;
            // A count cut or extended on its way keeps its value only where
            // it is no negative number.
            let least = if bits < own { least.max(0) } else { least };
            let most = i64::MAX.checked_shr(64u32.checked_sub(bits)?)?;
            let bound = counts.entry(runs.count).or_insert((least, most));
            bound.0 = bound.0.max(least);
            bound.1 = bound.1.min(most);
            if bound.0 > bound.1 {
                return None;
            }
        }
        // The function's flow where every count is one of those.
        let decided = Self::decided(ir, &cfg, &cycles, &counts);
        let entry = cfg.entry();
        let flow = compute_dominators(&decided, entry);
        let returns: Vec<NodeId> = (0..ir.block_count())
            .map(NodeId::new)
            .filter(|block| {
                flow.is_reachable(*block)
                    && matches!(
                        ir.block(block.index())
                            .and_then(|data| data.control_terminator()),
                        Some(SsaOp::Return { .. })
                    )
            })
            .collect();
        if returns.is_empty() {
            return None;
        }
        // A read no call that runs it reaches runs none.
        reads.retain(|read| flow.is_reachable(NodeId::new(read.block)));
        let anchor = |read: &Read| read.runs.map_or(read.block, |runs| runs.header);
        if reads.iter().any(|read| {
            returns
                .iter()
                .any(|at| !flow.dominates(NodeId::new(anchor(read)), *at))
        }) {
            return None;
        }
        // In the order a call reads them: each run's anchor dominating the
        // next, and within a loop each read's block dominating the next.
        reads.sort_by_key(|read| {
            (
                flow.depth(NodeId::new(anchor(read))),
                flow.depth(NodeId::new(read.block)),
                read.row,
            )
        });
        for pair in reads.windows(2) {
            let [one, other] = pair else {
                continue;
            };
            let (from, to) = if anchor(one) == anchor(other) {
                (one.block, other.block)
            } else {
                (anchor(one), anchor(other))
            };
            if from != to && !flow.dominates(NodeId::new(from), NodeId::new(to)) {
                return None;
            }
        }
        match object {
            Some(store) => {
                // The list is in its object before the first read.
                let first = reads.first()?;
                let before = if store.block == first.block {
                    store.row < first.row
                } else {
                    dominators.dominates(NodeId::new(store.block), NodeId::new(first.block))
                };
                if !before {
                    return None;
                }
            }
            None => Self::chained(ir, &dominators, &loops, start, &reads)?,
        }
        let mut segments: Vec<ArgSegment<T>> = Vec::new();
        for read in &reads {
            let ty = Self::read_type(ir, read)?;
            match segments.last_mut() {
                Some(segment) if segment.runs == read.runs => segment.types.push(ty),
                _ => segments.push(ArgSegment {
                    types: vec![ty],
                    runs: read.runs,
                }),
            }
        }
        Some(Self { segments, counts })
    }

    /// The runs of reads, in the order a call reads them.
    #[must_use]
    pub fn segments(&self) -> &[ArgSegment<T>] {
        &self.segments
    }

    /// The types a call reads, in order, where `count` says what it passes
    /// for each count the reads are counted by; `None` where it passes one
    /// the reads are not stated for ([`Self::of`]), or they would read more
    /// than `limit` arguments, more than the call passes.
    #[must_use]
    pub fn unnamed(
        &self,
        count: impl Fn(SsaVarId) -> Option<i64>,
        limit: usize,
    ) -> Option<Vec<T::Type>> {
        let mut types = Vec::new();
        for segment in &self.segments {
            let runs = match segment.runs {
                None => 1,
                Some(runs) => {
                    let passed = count(runs.count)?;
                    let (least, most) = self.counts.get(&runs.count)?;
                    if passed < *least || passed > *most {
                        return None;
                    }
                    usize::try_from(passed.checked_add(runs.extra)?).ok()?
                }
            };
            if runs
                .checked_mul(segment.types.len())?
                .checked_add(types.len())?
                > limit
            {
                return None;
            }
            for _ in 0..runs {
                types.extend(segment.types.iter().cloned());
            }
        }
        Some(types)
    }

    /// The reads of the list `start`: through the object it is stored in
    /// once, with that store, or of the list held as a value; `None` where
    /// the list goes anywhere else, or both ways.
    fn reads(
        ir: &SsaFunction<T>,
        ptr_size: PointerSize,
        start: SsaVarId,
    ) -> Option<(Option<Store>, Vec<Read>)> {
        let uses = DefUseIndex::build(ir);
        let mut reads = Vec::new();
        let mut store: Option<Store> = None;
        // The list's values (`true`), and the numbers computed from them
        // only to be compared (`false`): a walk's end is the list moved by
        // the count's steps.
        let mut kinds: BTreeMap<SsaVarId, bool> = BTreeMap::from([(start, true)]);
        let mut pending = vec![start];
        while let Some(value) = pending.pop() {
            let list = *kinds.get(&value)?;
            for site in uses.uses_of(value).unwrap_or_default() {
                let follows = if site.is_phi_operand() {
                    let phi = ir.block(site.block())?.phi_nodes().get(site.index())?;
                    Some((phi.result(), list))
                } else {
                    let op = ir
                        .block(site.block())?
                        .instructions()
                        .get(site.index())?
                        .op();
                    match op {
                        SsaOp::ArgStep {
                            next, list: read, ..
                        } if list && *read == value => {
                            reads.push(Read {
                                block: site.block(),
                                row: site.index(),
                                list: value,
                                next: Some(*next),
                                runs: None,
                            });
                            Some((*next, true))
                        }
                        SsaOp::StoreIndirect {
                            addr,
                            value: stored,
                            ..
                        } if list && *stored == value && *addr != value && store.is_none() => {
                            store = Some(Store {
                                block: site.block(),
                                row: site.index(),
                                object: *addr,
                            });
                            None
                        }
                        SsaOp::BranchCmp { .. }
                        | SsaOp::Clt { .. }
                        | SsaOp::Cgt { .. }
                        | SsaOp::Ceq { .. } => None,
                        // A move between a pointer and an integer is the
                        // list under another type.
                        SsaOp::Copy { dest, .. }
                        | SsaOp::PtrToInt { dest, .. }
                        | SsaOp::IntToPtr { dest, .. } => Some((*dest, list)),
                        SsaOp::Add { dest, .. }
                        | SsaOp::Sub { dest, .. }
                        | SsaOp::PtrAdd { dest, .. }
                        | SsaOp::IntConv { dest, .. } => Some((*dest, false)),
                        _ => return None,
                    }
                };
                if let Some((follows, kind)) = follows {
                    match kinds.insert(follows, kind) {
                        None => pending.push(follows),
                        // One value both a list and a number is neither.
                        Some(known) if known != kind => return None,
                        Some(_) => {}
                    }
                }
            }
        }
        let Some(store) = store else {
            return Some((None, reads));
        };
        if !reads.is_empty() {
            return None;
        }
        // Through the object: every access reaching its bytes is a read of
        // the list or the one store of it, and its address goes nowhere
        // else. Rows that only move an address along are no use of it: what
        // they make is read where it is used.
        let walk = AddressWalk::new(ir, ptr_size);
        let object = walk.normalize(store.object);
        // A pointer's width is the machine's where its type leaves it open.
        let type_bits =
            |ty: &T::Type| T::bit_width(ty).or_else(|| T::is_pointer(ty).then(|| ptr_size.bits()));
        let mut object_bits = None;
        ir.block(store.block)?
            .instructions()
            .get(store.row)?
            .op()
            .for_each_addressed_access_by(type_bits, |access| object_bits = access.width_bits);
        // Whether `address`, `bits` wide, may reach the object's bytes: an
        // address from its base at an index, or of a width unknown, may.
        let reaches = |address: SsaVarId, bits: Option<u32>| {
            let at = walk.normalize(address);
            if at.base != object.base {
                return false;
            }
            let (None, None, Some(bits), Some(object_bits)) =
                (at.index, object.index, bits, object_bits)
            else {
                return true;
            };
            let end = |start: i64, bits: u32| start.checked_add(i64::from(bits));
            match (
                end(at.offset_bits, bits),
                end(object.offset_bits, object_bits),
            ) {
                (Some(at_end), Some(object_end)) => {
                    at.offset_bits < object_end && object.offset_bits < at_end
                }
                _ => true,
            }
        };
        // An address the walk cannot follow through a join may be the
        // object's.
        for block in ir.blocks() {
            for phi in block.phi_nodes() {
                if phi
                    .operands()
                    .iter()
                    .any(|operand| walk.normalize(operand.value()).base == object.base)
                {
                    return None;
                }
            }
        }
        for (block, row, instruction) in ir.iter_instructions() {
            let op = instruction.op();
            if op.steps_an_address() || (block, row) == (store.block, store.row) {
                continue;
            }
            if let SsaOp::ArgNext { list, .. } = op
                && reaches(*list, object_bits)
            {
                if walk.normalize(*list) != object {
                    return None;
                }
                reads.push(Read {
                    block,
                    row,
                    list: *list,
                    next: None,
                    runs: None,
                });
                continue;
            }
            let mut addresses: Vec<SsaVarId> = Vec::new();
            let mut other = false;
            op.for_each_addressed_access_by(type_bits, |access| {
                addresses.push(access.addr);
                other |= reaches(access.addr, access.width_bits);
            });
            // Any other address from the object's base handed on, kept or
            // compared may be the object's, but where it stands at a
            // constant distance off the object's bytes.
            op.for_each_use(|used| {
                other |= !addresses.contains(&used) && reaches(used, Some(1));
            });
            if other {
                return None;
            }
        }
        Some((Some(store), reads))
    }

    /// The flow of `ir` where every count is one `counts` states: each
    /// branch on no cycle that what is known of the counts decides takes
    /// only its edge.
    fn decided(
        ir: &SsaFunction<T>,
        cfg: &SsaCfg<'_, T>,
        cycles: &Cycles,
        counts: &BTreeMap<SsaVarId, (i64, i64)>,
    ) -> Adjacency {
        let mut known = |value: SsaVarId| Self::known(ir, counts, value);
        Adjacency::from_rows(ir.block_count(), |from, row| {
            let taken = if cycles.cycle(from).is_none() {
                ir.block(from)
                    .and_then(|block| block.control_terminator())
                    .and_then(|op| taken_target_known(op, ir, &mut known))
            } else {
                None
            };
            match taken {
                Some(target) => row.push(target),
                None => row.extend(cfg.successors(NodeId::new(from)).map(NodeId::index)),
            }
        })
    }

    /// What is known of `value` where every count is one `counts` states:
    /// a constant; a count, or what it is copied or widened to; a
    /// comparison of them that holds or fails for every such count.
    fn known(
        ir: &SsaFunction<T>,
        counts: &BTreeMap<SsaVarId, (i64, i64)>,
        value: SsaVarId,
    ) -> Option<(ValueRange, Congruence)> {
        if let Some(number) = ir.const_i64(value) {
            return Some((ValueRange::constant(number), Congruence::exact(number)));
        }
        let number = |value: SsaVarId| -> Option<(ValueRange, Congruence)> {
            if let Some(number) = ir.const_i64(value) {
                return Some((ValueRange::constant(number), Congruence::exact(number)));
            }
            // A count read through copies and conversions that keep every
            // value it may be: none of them negative, and none past the
            // signed maximum of the narrowest width on the way.
            let at = ir.unconverted(value);
            let (least, most) = counts.get(&at)?;
            let bits = ir.unconverted_width(value)?;
            let held = i64::MAX.checked_shr(64u32.checked_sub(bits.min(64))?)?;
            (at == value || (*least >= 0 && *most <= held))
                .then(|| (ValueRange::bounded(*least, *most), Congruence::TOP))
        };
        let (cmp, unsigned, left, right) = match ir.get_definition(value) {
            Some(SsaOp::Clt {
                left,
                right,
                unsigned,
                ..
            }) => (CmpKind::Lt, *unsigned, *left, *right),
            Some(SsaOp::Cgt {
                left,
                right,
                unsigned,
                ..
            }) => (CmpKind::Gt, *unsigned, *left, *right),
            Some(SsaOp::Ceq { left, right, .. }) => (CmpKind::Eq, false, *left, *right),
            _ => return number(value),
        };
        let (left_range, left_congruence) = number(left)?;
        let (right_range, right_congruence) = number(right)?;
        let holds = decide_operands(
            ir,
            cmp,
            unsigned,
            (
                left,
                Known {
                    range: &left_range,
                    congruence: left_congruence,
                },
            ),
            (
                right,
                Known {
                    range: &right_range,
                    congruence: right_congruence,
                },
            ),
        )?;
        let truth = i64::from(holds);
        Some((ValueRange::constant(truth), Congruence::exact(truth)))
    }

    /// Whether the list held as a value goes from each of `reads`, in order,
    /// to the next: the first reads `start`; a read after another in the
    /// same trip reads the list the other moved; the first of a loop reads
    /// its header's phi of the list before the loop and the list its last
    /// read moved; and the read after a loop reads the list as the loop
    /// leaves it, moved by its last read where every exit is tested after
    /// that, its phi where every exit is tested before its first.
    fn chained(
        ir: &SsaFunction<T>,
        dominators: &DominatorTree,
        loops: &LoopForest,
        start: SsaVarId,
        reads: &[Read],
    ) -> Option<()> {
        let held = |value: SsaVarId| Self::held(ir, value);
        let mut current = start;
        let mut index = 0;
        while let Some(read) = reads.get(index) {
            let Some(runs) = read.runs else {
                if held(read.list) != held(current) {
                    return None;
                }
                current = read.next?;
                index = index.checked_add(1)?;
                continue;
            };
            // The reads of one trip of this loop.
            let trip: Vec<&Read> = reads
                .get(index..)?
                .iter()
                .take_while(|other| other.runs == Some(runs))
                .collect();
            let (first, last) = (trip.first()?, trip.last()?);
            let header = NodeId::new(runs.header);
            let info = loops.loop_for_header(header)?;
            let (_, phi) = ir.find_phi_defining(held(first.list))?;
            let latched = |value: SsaVarId| held(value) == held(last.next.unwrap_or(value));
            let from_outside = phi.operands().iter().all(|operand| {
                if info.contains(NodeId::new(operand.predecessor())) {
                    last.next.is_some() && latched(operand.value())
                } else {
                    held(operand.value()) == held(current)
                }
            });
            if !from_outside || ir.find_phi_defining(held(first.list))?.0 != runs.header {
                return None;
            }
            for pair in trip.windows(2) {
                let [one, other] = pair else {
                    continue;
                };
                if held(other.list) != held(one.next?) {
                    return None;
                }
            }
            let exiting: Vec<NodeId> = info.exiting_blocks().collect();
            current = if exiting
                .iter()
                .all(|exit| dominators.dominates(NodeId::new(last.block), *exit))
            {
                last.next?
            } else if exiting.iter().all(|exit| {
                *exit != NodeId::new(first.block)
                    && dominators.dominates(*exit, NodeId::new(first.block))
            }) {
                phi.result()
            } else {
                return None;
            };
            index = index.checked_add(trip.len())?;
        }
        Some(())
    }

    /// The value underneath `value`'s copies, its moves between a pointer
    /// and an integer, and the phis joining it with nothing else.
    fn held(ir: &SsaFunction<T>, value: SsaVarId) -> SsaVarId {
        let mut at = value;
        for _ in 0..ir.variable_count() {
            at = match ir.get_definition(at) {
                Some(
                    SsaOp::Copy { src, .. }
                    | SsaOp::PtrToInt { operand: src, .. }
                    | SsaOp::IntToPtr { operand: src, .. },
                ) => *src,
                _ => match ir.find_phi_defining(at) {
                    Some((_, phi)) => {
                        let mut operands = phi.operands().iter().map(|operand| operand.value());
                        let Some(one) = operands.next() else {
                            return at;
                        };
                        if operands.all(|other| other == one) {
                            one
                        } else {
                            return at;
                        }
                    }
                    None => return at,
                },
            };
        }
        at
    }

    /// The type `read` reads.
    fn read_type(ir: &SsaFunction<T>, read: &Read) -> Option<T::Type> {
        match ir.block(read.block)?.instructions().get(read.row)?.op() {
            SsaOp::ArgNext { ty, .. } | SsaOp::ArgStep { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;

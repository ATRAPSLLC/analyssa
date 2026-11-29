//! What a path remembers about how it got where it is.
//!
//! The [`State`](crate::analysis::execution::state::State) is what a path knows; its trace is how it
//! came to know it. Two things are kept:
//!
//! - **The lineage**: which undecided branches the path took. Two arrivals at
//!   one place with one lineage are one path coming round again - the next
//!   iteration of a loop the program decides - while two lineages are
//!   alternatives, which the explorer joins. The lineage is a hash chain; two
//!   alternatives whose lineages collide are explored apart without joining,
//!   which costs work and never soundness.
//! - **The loops the path is in**, each visit with the bytes written during it
//!   and whether it stayed *clean*: entered once, left once, with no undecided
//!   branch, no join and no call inside. A clean visit is one whole run of the
//!   loop the program alone decided.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    hash::{DefaultHasher, Hash, Hasher},
    mem,
    ops::Range,
    rc::Rc,
    sync::Arc,
};

use crate::{
    Runs,
    analysis::execution::{
        LoopEffect, WholeValue,
        facts::CodeTransfer,
        findings::{Decision, Decisions},
        memory::Memory,
        uses::{UseTrace, Uses},
        value::{Address, Root, Value},
    },
    ir::{
        float::{FloatBits, FloatFormat},
        value::ConstValue,
        variable::SsaVarId,
    },
    pointer::PointerSize,
    target::{Endianness, Target},
};

/// Which undecided branches a path took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Lineage(u64);

impl Lineage {
    /// The lineage of the path that entered the function.
    pub const ENTRY: Self = Self(0);

    /// The lineage of a path taking `successor` at an undecided branch ending
    /// `block`.
    #[must_use]
    pub fn fork(self, block: usize, successor: usize) -> Self {
        Self::chain(&(self.0, 0u8, block, successor))
    }

    /// Extends the lineage with one modelled call alternative.
    pub fn call(self, site: (usize, usize), alternative: usize) -> Self {
        Self::chain(&(self.0, 2u8, site, alternative))
    }

    /// The lineage of the state joined at `block`, arrived at from
    /// `previous`, for the `generation`th time.
    #[must_use]
    pub fn merged(block: usize, previous: Option<usize>, generation: u32) -> Self {
        Self::chain(&(1u8, block, previous, generation))
    }

    /// Hashes `link` into a lineage.
    fn chain(link: &impl Hash) -> Self {
        let mut hasher = DefaultHasher::new();
        link.hash(&mut hasher);
        Self(hasher.finish())
    }
}

/// One value a store wrote whole: how many bytes it took, and the
/// floating-point format they hold, `None` for an integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoredValue {
    /// The bytes the value takes.
    pub bytes: u32,
    /// Its floating-point format; `None` for an integer.
    pub float: Option<FloatFormat>,
}

impl StoredValue {
    /// The constant `bytes` spell in `order` as this value, and the width
    /// it is stored at; `None` where no constant of the kind is as wide (an
    /// integer wider than eight bytes).
    fn constant<T: Target>(self, bytes: &[u8], order: Endianness) -> Option<ConstValue<T>> {
        let width = usize::try_from(self.bytes).ok()?;
        if bytes.len() != width || width > 16 {
            return None;
        }
        let bits = bytes
            .iter()
            .enumerate()
            .try_fold(0u128, |held, (index, byte)| {
                let place = match order {
                    Endianness::Little => Some(index),
                    Endianness::Big => width.checked_sub(index)?.checked_sub(1),
                }?;
                let shift = u32::try_from(place.checked_mul(8)?).ok()?;
                Some(held | u128::from(*byte).checked_shl(shift)?)
            })?;
        match self.float {
            Some(format) => FloatBits::new(format, bits).map(ConstValue::Float),
            None => match width {
                2 => u16::try_from(bits).ok().map(ConstValue::U16),
                4 => u32::try_from(bits).ok().map(ConstValue::U32),
                8 => u64::try_from(bits).ok().map(ConstValue::U64),
                _ => None,
            },
        }
    }
}

/// A coordinate a visit wrote: its root, the width of its addresses, and its
/// linear coordinate there.
type Coordinate = (Root, PointerSize, i128);

/// The bytes a loop visit wrote, as runs: under each root and width, the
/// first and one past the last linear coordinate of each run, the runs
/// disjoint and not adjacent; and the values stores left whole among them,
/// by the kind of each, as runs of consecutive whole values. Copies share
/// them until one of them writes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Written {
    /// Every byte written.
    bytes: Arc<Runs<Coordinate>>,
    /// The values still whole: a run of one kind is a whole number of values
    /// of it from its start, and no later write reached into one.
    values: Arc<BTreeMap<StoredValue, Runs<Coordinate>>>,
}

impl Written {
    /// Adds the `len` bytes from `address`, as one value of `stored` where a
    /// store wrote one whole: `false` where they wrap the address space,
    /// which the runs do not hold. The values the bytes reach into are no
    /// longer whole.
    fn insert(&mut self, address: Address, len: usize, stored: Option<StoredValue>) -> bool {
        let Some(last) = len
            .checked_sub(1)
            .and_then(|extra| i64::try_from(extra).ok())
            .and_then(|extra| address.moved(extra, address.pointer_size()))
        else {
            return len == 0;
        };
        let (start, end) = (
            address.linear_coordinate(),
            last.linear_coordinate().saturating_add(1),
        );
        if end <= start {
            return false;
        }
        let (root, width) = (address.root(), address.pointer_size());
        let (from, to) = ((root, width, start), (root, width, end));
        Arc::make_mut(&mut self.bytes).insert(from..to);
        let whole = stored.filter(|value| {
            value.bytes > 1 && usize::try_from(value.bytes).is_ok_and(|bytes| bytes == len)
        });
        if whole.is_none() && !self.values.values().any(|runs| runs.overlaps(from..to)) {
            return true;
        }
        let values = Arc::make_mut(&mut self.values);
        for (kind, runs) in values.iter_mut() {
            Self::uncover(runs, i128::from(kind.bytes), from..to);
        }
        values.retain(|_, runs| !runs.is_empty());
        if let Some(value) = whole {
            values.entry(value).or_default().insert(from..to);
        }
        true
    }

    /// Takes `span` out of `runs`, runs of whole values `step` bytes each,
    /// and with it each value it reaches into: what is left of a run is the
    /// whole values on either side.
    fn uncover(runs: &mut Runs<Coordinate>, step: i128, span: Range<Coordinate>) {
        let reached: Vec<_> = runs
            .onward(span.start)
            .take_while(|run| run.start < span.end)
            .collect();
        // A whole number of values from `first` at most `reach` bytes long,
        // rounded down or, `up`, up.
        let values = |reach: i128, up: bool| {
            let whole = reach.max(0).checked_div(step)?;
            let whole = if up && whole.checked_mul(step)? < reach {
                whole.checked_add(1)?
            } else {
                whole
            };
            whole.checked_mul(step)
        };
        for run in reached {
            runs.remove(run.clone());
            let (root, width, first) = run.start;
            if let Some(before) = values(span.start.2.saturating_sub(first), false)
                && before > 0
            {
                runs.insert(run.start..(root, width, first.saturating_add(before)));
            }
            if let Some(after) = values(span.end.2.saturating_sub(first), true) {
                let resume = first.saturating_add(after);
                if resume < run.end.2 {
                    runs.insert((root, width, resume)..run.end);
                }
            }
        }
    }

    /// The values left whole, each where it begins, in address order.
    fn whole_values(&self) -> Vec<(Address, StoredValue)> {
        let mut whole = Vec::new();
        for (kind, runs) in self.values.iter() {
            let step = i128::from(kind.bytes);
            for run in runs.iter() {
                let (root, width, first) = run.start;
                let origin = Address::new(root, 0, width);
                let mut at = first;
                while at < run.end.2 {
                    if let Some(address) = origin.at_linear_coordinate(at) {
                        whole.push((address, *kind));
                    }
                    at = at.saturating_add(step);
                }
            }
        }
        whole.sort_by_key(|(address, _)| {
            (
                address.root(),
                address.pointer_size(),
                address.linear_coordinate(),
            )
        });
        whole
    }

    /// Every byte written, in address order.
    fn addresses(&self) -> impl Iterator<Item = Address> + '_ {
        self.bytes.iter().flat_map(|run| {
            let (root, width, start) = run.start;
            let first = Address::new(root, 0, width);
            (start..run.end.2).filter_map(move |coordinate| first.at_linear_coordinate(coordinate))
        })
    }

    /// Whether `address` was written.
    #[cfg(test)]
    #[must_use]
    pub fn contains(&self, address: Address) -> bool {
        self.bytes.contains((
            address.root(),
            address.pointer_size(),
            address.linear_coordinate(),
        ))
    }

    /// How many runs the bytes make.
    #[cfg(test)]
    #[must_use]
    pub fn runs(&self) -> usize {
        self.bytes.len()
    }

    /// Whether no byte was written.
    #[cfg(test)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Whether two holdings share one set of runs.
    #[cfg(test)]
    #[must_use]
    pub fn shares(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.bytes, &other.bytes)
    }
}

/// One visit of a path to one loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopVisit {
    /// The loop's header block.
    pub header: usize,
    /// The activation the loop runs in.
    pub activation: u32,
    /// Every byte written since the visit began, while it is clean: an
    /// unclean visit has no effect to state, and holds none.
    written: Written,
    /// Whether the visit is still one run the program alone decided.
    pub clean: bool,
}

impl LoopVisit {
    /// The bytes the visit wrote, while it is clean.
    #[cfg(test)]
    #[must_use]
    pub const fn written(&self) -> &Written {
        &self.written
    }

    /// How many bytes the visit wrote, while it is clean.
    #[cfg(test)]
    #[must_use]
    pub fn written_bytes(&self) -> usize {
        self.written.addresses().count()
    }

    /// The effect of this visit, which left by `exit` with `memory`
    /// and the loop's values at `exit_values`; `None` when the visit was not
    /// one run the program alone decided, or left a written byte unknown.
    /// Under the machine's byte `order` it states each value a store left
    /// whole as the constant its bytes spell; with none, only the bytes.
    pub fn effect<T: Target>(
        &self,
        exit: (usize, usize),
        memory: &Memory,
        exit_values: Vec<(SsaVarId, Value<T>)>,
        order: Option<Endianness>,
    ) -> Option<LoopEffect<T>> {
        if !self.clean {
            return None;
        }
        let mut writes: Vec<(Address, Vec<u8>)> = Vec::new();
        for address in self.written.addresses() {
            let byte = memory.known_byte(address)?;

            let follows = writes
                .last()
                .is_some_and(|(start, run)| address.follows(*start, run.len()));
            match writes.last_mut() {
                Some((_, run)) if follows => run.push(byte),
                _ => {
                    writes.push((address, vec![byte]));
                }
            }
        }
        let values = order.map_or_else(Vec::new, |order| {
            self.written
                .whole_values()
                .into_iter()
                .filter_map(|(address, kind)| {
                    let bytes = (0..kind.bytes)
                        .map(|index| {
                            let address =
                                address.moved(i64::from(index), address.pointer_size())?;
                            memory.known_byte(address)
                        })
                        .collect::<Option<Vec<u8>>>()?;
                    Some(WholeValue {
                        address,
                        bytes: kind.bytes,
                        value: kind.constant(&bytes, order)?,
                    })
                })
                .collect()
        });
        Some(LoopEffect {
            header: self.header,
            exit,
            writes,
            values,
            exit_values,
        })
    }
}

/// How one path got where it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    /// The undecided branches taken.
    lineage: Lineage,
    /// The loops the path is in, outermost first.
    loops: Vec<LoopVisit>,
    /// Invocation-local access coverage, separate from machine state and loop proofs.
    pub uses: Option<UseTrace>,
    /// The decisions taken, as a finding's witness reads them.
    decisions: Decisions,
    /// The recorded code transfers the path took last.
    transfers: LastTransfers,
}

/// The recorded code transfers a path took last: one, or after a join each
/// joined path's. They describe how the path got somewhere, not where it is:
/// two paths compare equal whatever transfers they carry.
#[derive(Debug, Clone, Default)]
struct LastTransfers(BTreeSet<CodeTransfer>);

impl PartialEq for LastTransfers {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for LastTransfers {}

impl Trace {
    /// Takes the recorded code transfer `transfer`, returning the ones the
    /// path took immediately before it: none where it is the path's first.
    pub fn take_transfer(&mut self, transfer: CodeTransfer) -> BTreeSet<CodeTransfer> {
        mem::replace(&mut self.transfers.0, BTreeSet::from([transfer]))
    }

    /// The trace of the path entering the function.
    pub const fn new() -> Self {
        Self {
            lineage: Lineage::ENTRY,
            loops: Vec::new(),
            uses: None,
            decisions: Decisions::new(),
            transfers: LastTransfers(BTreeSet::new()),
        }
    }

    /// Associates access coverage without changing the path's machine state.
    pub fn with_uses(mut self, uses: Rc<RefCell<Uses>>) -> Self {
        self.uses = Some(UseTrace::new(uses));
        self
    }

    /// The lineage.
    pub const fn lineage(&self) -> Lineage {
        self.lineage
    }

    /// The decisions taken.
    pub const fn decisions(&self) -> &Decisions {
        &self.decisions
    }

    /// Takes `successor` at the undecided branch ending `block` of `body`:
    /// forks the lineage, records the decision and marks every open loop
    /// visit unclean.
    pub fn fork(&mut self, body: usize, block: usize, successor: usize) {
        self.taint();
        self.lineage = self.lineage.fork(block, successor);
        self.decisions = self.decisions.then(Decision::Branch {
            body,
            block,
            successor,
        });
    }

    /// Takes `alternative` of the modelled call at `site` of `body`, and
    /// marks every open loop visit unclean.
    pub fn fork_call(&mut self, body: usize, site: (usize, usize), alternative: usize) {
        self.taint();
        self.lineage = self.lineage.call(site, alternative);
        self.decisions = self.decisions.then(Decision::Alternative {
            body,
            site,
            alternative,
        });
    }

    /// Enters `handler` for a raise at `site` of `body`: forks the lineage,
    /// records the decision and marks every open loop visit unclean, since a
    /// raise leaves the loops it is in by no edge of theirs.
    pub fn raise(&mut self, body: usize, site: (usize, usize), handler: usize) {
        self.taint();
        self.lineage = self.lineage.fork(site.0, handler);
        self.decisions = self.decisions.then(Decision::Raise {
            body,
            site,
            handler,
        });
    }

    /// Marks every open loop visit unclean, and lets go of what each wrote:
    /// an unclean visit has no effect to state.
    pub fn taint(&mut self) {
        for visit in &mut self.loops {
            visit.clean = false;
            visit.written = Written::default();
        }
    }

    /// Begins a visit to `header` in `activation`.
    pub fn enter_loop(&mut self, header: usize, activation: u32) {
        self.loops.push(LoopVisit {
            header,
            activation,
            written: Written::default(),
            clean: true,
        });
    }

    /// Ends the innermost visit if it leaves, without allocating a drain buffer.
    ///
    /// A visit stays open while one nested inside it does.
    pub fn pop_loop(&mut self, leaves: impl FnOnce(&LoopVisit) -> bool) -> Option<LoopVisit> {
        let visit = self.loops.last()?;

        if leaves(visit) {
            self.loops.pop()
        } else {
            None
        }
    }

    /// Collects closed visits for isolated semantic fixtures.
    #[cfg(test)]
    pub fn leave_loops(&mut self, leaves: impl Fn(&LoopVisit) -> bool) -> Vec<LoopVisit> {
        let mut visits = Vec::new();
        while let Some(visit) = self.pop_loop(&leaves) {
            visits.push(visit);
        }
        visits
    }

    /// Returns the clean loop visits that may retain a read witness.
    pub fn clean_headers(&self) -> impl Iterator<Item = usize> + '_ {
        self.loops
            .iter()
            .filter(|visit| visit.clean)
            .map(|visit| visit.header)
    }

    /// The loops the path is in, outermost first.
    #[cfg(test)]
    pub fn loops(&self) -> &[LoopVisit] {
        &self.loops
    }

    /// Records that `len` bytes were written at `address`, in every clean
    /// open visit: as one value of `stored` where a store wrote one whole,
    /// and otherwise as bytes, which a fill, a copy or a model writes.
    pub fn record_write(&mut self, address: Address, len: usize, stored: Option<StoredValue>) {
        if let Some(uses) = &mut self.uses {
            uses.write(address, len);
        }
        if len == 0 {
            return;
        }
        for visit in self.loops.iter_mut().filter(|visit| visit.clean) {
            if !visit.written.insert(address, len, stored) {
                visit.clean = false;
                visit.written = Written::default();
            }
        }
    }

    /// The trace of the state joined at `block` from `previous`: a new
    /// lineage, and the loops both paths are in, none of them clean and so
    /// none holding what it wrote.
    ///
    /// # Arguments
    ///
    /// * `other` - The trace of the other path.
    /// * `block` - Where the paths meet.
    /// * `previous` - The block both arrived from.
    /// * `generation` - How many joins have been made there before.
    pub fn join(
        &self,
        other: &Self,
        block: usize,
        previous: Option<usize>,
        generation: u32,
    ) -> Self {
        let mut loops = Vec::new();
        for (mine, theirs) in self.loops.iter().zip(&other.loops) {
            if mine.header != theirs.header || mine.activation != theirs.activation {
                break;
            }

            loops.push(LoopVisit {
                header: mine.header,
                activation: mine.activation,
                written: Written::default(),
                clean: false,
            });
        }
        Self {
            lineage: Lineage::merged(block, previous, generation),
            decisions: self.decisions.joined(),
            transfers: LastTransfers(
                self.transfers
                    .0
                    .union(&other.transfers.0)
                    .copied()
                    .collect(),
            ),
            loops,
            uses: match (&self.uses, &other.uses) {
                (Some(left), Some(right)) => left.join(right),
                (Some(uses), None) | (None, Some(uses)) => {
                    uses.unresolved();
                    None
                }
                (None, None) => None,
            },
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    /// **A visit holds what it wrote as runs, shared with its copies, and
    /// only while it is clean.** A loop writing 4096 bytes one at a time, in
    /// order, holds one run; bytes written apart are two, and the run between
    /// joins them; a copy of the trace shares the runs until one of them
    /// writes; a fork lets them go, and a write that wraps the address space
    /// spoils the visit and lets them go too.
    #[test]
    fn a_visit_holds_what_it_wrote_as_shared_runs_while_clean() {
        let at = |offset| Address::new(Root::Stack, offset, PointerSize::Bit64);
        let mut trace = Trace::new();
        trace.enter_loop(1, 0);
        for offset in -4096..0 {
            trace.record_write(at(offset), 1, None);
        }
        let visit = &trace.loops()[0];
        assert!(visit.clean);
        assert_eq!(visit.written().runs(), 1);
        assert_eq!(visit.written_bytes(), 4096);
        assert!(visit.written().contains(at(-4096)));
        assert!(!visit.written().contains(at(0)));

        let mut apart = Trace::new();
        apart.enter_loop(1, 0);
        apart.record_write(at(-16), 4, None);
        apart.record_write(at(-8), 4, None);
        assert_eq!(apart.loops()[0].written().runs(), 2);
        apart.record_write(at(-12), 4, None);
        assert_eq!(apart.loops()[0].written().runs(), 1);
        assert_eq!(apart.loops()[0].written_bytes(), 12);

        let mut copy = trace.clone();
        assert!(copy.loops()[0].written().shares(trace.loops()[0].written()));
        copy.record_write(at(-8192), 1, None);
        assert!(!copy.loops()[0].written().shares(trace.loops()[0].written()));
        assert_eq!(trace.loops()[0].written_bytes(), 4096);

        copy.fork(1, 2, 3);
        assert!(!copy.loops()[0].clean);
        assert!(copy.loops()[0].written().is_empty());

        let narrow = |offset| Address::new(Root::Heap(0), offset, PointerSize::Bit32);
        let mut wrapping = Trace::new();
        wrapping.enter_loop(1, 0);
        wrapping.record_write(narrow(0xffff_fffe), 4, None);
        assert!(!wrapping.loops()[0].clean);
        assert!(wrapping.loops()[0].written().is_empty());
    }

    /// **A visit keeps the values its stores left whole, as runs.** Word
    /// stores side by side are one run of words however many there are; a
    /// byte written into one leaves it bytes, the words on either side
    /// whole; a store of a narrower value over a word is that value and the
    /// word's other bytes; and taint lets them go with the bytes.
    #[test]
    fn a_visit_keeps_the_values_its_stores_left_whole_as_runs() {
        let at = |offset| Address::new(Root::Stack, offset, PointerSize::Bit64);
        let word = StoredValue {
            bytes: 4,
            float: None,
        };
        let half = StoredValue {
            bytes: 2,
            float: None,
        };
        let mut trace = Trace::new();
        trace.enter_loop(1, 0);
        for offset in (-4096..0).step_by(4) {
            trace.record_write(at(offset), 4, Some(word));
        }
        let visit = &trace.loops()[0];
        assert_eq!(visit.written().values.len(), 1);
        assert_eq!(visit.written().values.get(&word).map(Runs::len), Some(1));
        assert_eq!(visit.written().whole_values().len(), 1024);

        let mut apart = Trace::new();
        apart.enter_loop(1, 0);
        for offset in [-16, -12, -8] {
            apart.record_write(at(offset), 4, Some(word));
        }
        apart.record_write(at(-11), 1, None);
        let whole: Vec<_> = apart.loops()[0]
            .written()
            .whole_values()
            .into_iter()
            .map(|(address, kind)| (address.offset(), kind))
            .collect();
        assert_eq!(whole, [(-16, word), (-8, word)]);
        apart.record_write(at(-8), 2, Some(half));
        let whole: Vec<_> = apart.loops()[0]
            .written()
            .whole_values()
            .into_iter()
            .map(|(address, kind)| (address.offset(), kind))
            .collect();
        assert_eq!(whole, [(-16, word), (-8, half)]);
        assert_eq!(apart.loops()[0].written_bytes(), 12);

        apart.taint();
        assert!(apart.loops()[0].written().whole_values().is_empty());
    }

    /// Lineages part at every different choice and are equal for equal ones.
    #[test]
    fn lineages_part_at_each_choice() {
        let taken = Lineage::ENTRY.fork(3, 4);
        assert_eq!(taken, Lineage::ENTRY.fork(3, 4));
        assert_ne!(taken, Lineage::ENTRY.fork(3, 5));
        assert_ne!(taken.fork(3, 4), taken);
        assert_ne!(
            Lineage::merged(3, Some(2), 0),
            Lineage::merged(3, Some(2), 1)
        );
    }

    /// A fork inside a loop spoils the visit; writes land in every open visit.
    #[test]
    fn a_fork_spoils_the_visits_it_is_in() {
        let mut trace = Trace::new();
        trace.enter_loop(1, 0);
        trace.enter_loop(2, 0);
        let at = Address::new(Root::Stack, -4, PointerSize::Bit64);
        trace.record_write(at, 2, None);
        assert!(
            trace
                .loops()
                .iter()
                .all(|visit| visit.clean && visit.written_bytes() == 2)
        );
        trace.fork(0, 2, 3);
        assert!(trace.loops().iter().all(|visit| !visit.clean));
    }

    /// Leaving takes the innermost visits first and stops at one still open.
    #[test]
    fn leaving_is_innermost_first() {
        let mut trace = Trace::new();
        trace.enter_loop(1, 0);
        trace.enter_loop(2, 0);
        let left = trace.leave_loops(|visit| visit.header == 2);
        assert_eq!(left.len(), 1);
        assert_eq!(trace.loops().len(), 1);
        assert!(trace.leave_loops(|visit| visit.header == 9).is_empty());
    }

    /// A joined trace is a new lineage, keeps the loops both are in, is
    /// clean nowhere, and keeps its own decisions as a joined witness.
    #[test]
    fn a_join_is_new_and_unclean() {
        let mut left = Trace::new();
        left.enter_loop(1, 0);
        left.fork(0, 3, 4);
        let mut right = left.clone();
        right.enter_loop(2, 0);
        let joined = left.join(&right, 5, Some(4), 0);
        assert_ne!(joined.lineage(), left.lineage());
        assert_eq!(joined.loops().len(), 1);
        assert!(!joined.loops().iter().any(|visit| visit.clean));
        let witness = joined.decisions().witness();
        assert!(witness.joined);
        assert_eq!(witness.decisions, left.decisions().witness().decisions);
        assert!(!left.decisions().witness().joined);
    }

    /// Builds a trace containing the requested number of nested loop visits.
    fn nested(count: usize) -> Trace {
        let mut trace = Trace::new();
        for header in 0..count {
            trace.enter_loop(header, 0);
        }
        trace
    }

    /// Joins preserve common visits and sorted unique writes without changing either source.
    #[test]
    fn trace_join_and_copy_preserve_sources_and_exact_visit_contents() {
        let mut left = nested(3);
        let mut right = nested(3);
        right.loops.last_mut().unwrap().header = 9;
        for offset in [-4, -2] {
            left.record_write(
                Address::new(Root::Stack, offset, PointerSize::Bit64),
                1,
                None,
            );
        }
        for offset in [-3, -2] {
            right.record_write(
                Address::new(Root::Stack, offset, PointerSize::Bit64),
                1,
                None,
            );
        }
        let before = left.clone();
        let other_before = right.clone();

        assert_eq!(left, before);
        assert_eq!(right, other_before);
        let joined = left.join(&right, 4, Some(3), 1);
        assert_eq!(joined.loops.len(), 2);
        for visit in joined.loops {
            assert!(!visit.clean);
            assert!(visit.written.is_empty());
        }
        assert_eq!(left, before);
    }
}

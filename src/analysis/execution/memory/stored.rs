//! What memory keeps of the values the program stored whole.
//!
//! A value keeps what is known of it when the program stores it and loads
//! it back: a spill, a structure field, an argument passed on the stack, a
//! counter an unoptimised loop keeps in its frame. What memory keeps of
//! each store, by where it starts and how wide it is, is the object a
//! stored pointer was formed into and the span of the stored value
//! ([`Span`]); a load of exactly that span hands both back. Any later write
//! that reaches a byte of the span forgets them, so a load hands them back
//! only where the stored value is what the span still holds.
//!
//! A store also keeps which values of which activation equal what it
//! stored: the value stored, and each value a load of it defined since. A
//! path that narrows one of them by a comparison narrows the stored span
//! too, so the next load of it holds only what the comparison left.

use std::{
    collections::BTreeMap,
    hash::{Hash, Hasher},
    sync::Arc,
};

use crate::{
    analysis::execution::{
        renaming::{Rename, Renaming},
        span::Span,
        value::{Address, Root},
    },
    ir::variable::SsaVarId,
    pointer::PointerSize,
};

/// Which way an access moves bytes: out of memory, or into it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transfer {
    /// The access reads the bytes it spans.
    Read,
    /// The access writes them.
    Write,
}

/// The objects the pointers of the running access were formed into: the
/// one its reads go through and the one its writes go through, `None` where
/// no pointer formed into an object serves that way. Every access is judged
/// against the object it goes through as well as where it lands.
///
/// It describes the access running now, not what memory holds, so two
/// memories compare equal and hash alike whatever it is.
#[derive(Debug, Clone, Copy, Default)]
pub struct Through {
    /// The start of the object the bytes the access reads are reached
    /// through.
    pub reads: Option<Address>,
    /// The start of the object the bytes it writes are reached through.
    pub writes: Option<Address>,
    /// Where a store writes through its pointer, where the paths that met
    /// keep the offsets the pointer may lie at ([`Storing`]).
    pub storing: Option<Storing>,
}

/// Where a store's pointer may lie: the offsets under one root the paths
/// that met keep for it ([`Span`]), and the address it holds where that is
/// one the execution only names. A store through it writes its width from
/// the pointer up, so it reaches those offsets and its width past the
/// highest, and a write at another offset of the address's root lies as
/// far from them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Storing {
    /// The offsets the pointer may lie at, under the root they are kept
    /// under.
    pub span: Span,
    /// The address the pointer holds, where it is one the execution only
    /// names ([`Address::is_named`]).
    pub named: Option<Address>,
}

impl Storing {
    /// The bytes a write of `len` bytes at `address` through this pointer
    /// may reach, from the lowest up to the offset past the highest where
    /// that is known, under the root the offsets are kept under: the
    /// pointer's own offsets, moved by how far `address` lies from what it
    /// holds where `address` is one the pointer names, and the pointer's
    /// where nothing places it, at the pointer width `width`. `None` where
    /// the offsets have no lowest, or `address` is under another root.
    #[must_use]
    pub fn reach(
        self,
        address: Option<Address>,
        len: Option<usize>,
        width: PointerSize,
    ) -> Option<(Address, Option<i64>)> {
        let root = self.span.root()?;
        let delta = match (address, self.named) {
            (None, _) => 0,
            (Some(address), Some(named)) if address.root() == named.root() => {
                address.offset().checked_sub(named.offset())?
            }
            (Some(_), _) => return None,
        };
        let low = self.span.range().min?.checked_add(delta)?;
        let end = self
            .span
            .range()
            .max
            .zip(len.and_then(|len| i64::try_from(len).ok()))
            .and_then(|(high, len)| high.checked_add(delta)?.checked_add(len));
        Some((Address::new(root, low, width), end))
    }
}

impl Through {
    /// The start of the object an access moving bytes as `transfer` says
    /// goes through.
    #[must_use]
    pub const fn object(self, transfer: Transfer) -> Option<Address> {
        match transfer {
            Transfer::Read => self.reads,
            Transfer::Write => self.writes,
        }
    }
}

impl PartialEq for Through {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for Through {}

impl Hash for Through {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

/// A value of one activation: one a store's holders name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Holder {
    /// The activation's number.
    pub activation: u32,
    /// The value.
    pub value: SsaVarId,
}

impl Rename for Holder {
    fn rename(&mut self, renaming: &mut Renaming) {
        renaming.activation(&mut self.activation);
    }
}

/// What memory keeps of one store: where it wrote and how wide, the object
/// of the pointer it stored, and the span of the value with the values known
/// to equal it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Kept {
    /// Where the store wrote.
    at: Address,
    /// How many bytes the store wrote.
    width: usize,
    /// The object the stored pointer was formed into, where it was.
    object: Option<Address>,
    /// The span of the stored value, where one is known.
    span: Option<Span>,
    /// The values equal to the stored one, ascending: kept only with a span,
    /// which narrowing one of them narrows.
    holders: Vec<Holder>,
}

/// What memory keeps of each store ([`Kept`]), by the `(root, offset)` it
/// starts at: shared with the memories this one was copied from until a
/// store or a write changes it.
#[derive(Debug, Clone, Default)]
pub struct Stored {
    /// Kept store metadata keyed by `(root, start_offset)`.
    kept: Arc<BTreeMap<(Root, i64), Kept>>,
    /// Upper bound on the byte width of any store currently held in `kept`.
    max_width: usize,
}

impl PartialEq for Stored {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.kept, &other.kept) || self.kept == other.kept
    }
}

impl Eq for Stored {}

impl Hash for Stored {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kept.hash(state);
    }
}

impl Rename for Through {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            reads,
            writes,
            storing,
        } = self;
        reads.rename(renaming);
        writes.rename(renaming);
        storing.rename(renaming);
    }
}

impl Rename for Storing {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self { span, named } = self;
        span.rename(renaming);
        named.rename(renaming);
    }
}

impl Rename for Kept {
    fn rename(&mut self, renaming: &mut Renaming) {
        let Self {
            at,
            width: _,
            object,
            span,
            holders,
        } = self;
        at.rename(renaming);
        object.rename(renaming);
        span.rename(renaming);
        holders.rename(renaming);
        holders.sort_unstable();
    }
}

impl Rename for Stored {
    fn rename(&mut self, renaming: &mut Renaming) {
        self.kept.rename(renaming);
    }
}

impl Stored {
    /// What is kept of the store of exactly `width` bytes at `at`, made
    /// fresh where nothing is; every store's span was written first
    /// ([`Self::write`]), so what is kept is of this store.
    fn keep(&mut self, at: Address, width: usize) -> &mut Kept {
        self.max_width = self.max_width.max(width);
        let kept = Arc::make_mut(&mut self.kept)
            .entry((at.root(), at.offset()))
            .or_insert_with(|| Kept {
                at,
                width,
                object: None,
                span: None,
                holders: Vec::new(),
            });
        if kept.width != width {
            *kept = Kept {
                at,
                width,
                object: None,
                span: None,
                holders: Vec::new(),
            };
        }
        kept
    }

    /// What is kept of the store of exactly `width` bytes at `at`, where the
    /// span still holds it.
    fn kept(&self, at: Address, width: usize) -> Option<&Kept> {
        self.kept
            .get(&(at.root(), at.offset()))
            .filter(|kept| kept.width == width)
    }

    /// Keeps `object` as the object of the pointer stored in `width` bytes at
    /// `at`.
    pub fn store_object(&mut self, at: Address, width: usize, object: Address) {
        self.keep(at, width).object = Some(object);
    }

    /// The object of the pointer stored in exactly `width` bytes at `at`,
    /// where the span still holds it.
    pub fn object(&self, at: Address, width: usize) -> Option<Address> {
        self.kept(at, width)?.object
    }

    /// Keeps `span` as the span of the value stored in `width` bytes at
    /// `at`, with `holder` known to equal it.
    pub fn store_span(&mut self, at: Address, width: usize, span: Span, holder: Holder) {
        let kept = self.keep(at, width);
        kept.span = Some(span);
        kept.holders = vec![holder];
    }

    /// The span of the value stored in exactly `width` bytes at `at`, where
    /// the span still holds it, now held by `holder` as well: the value a
    /// load of it defined.
    pub fn load_span(&mut self, at: Address, width: usize, holder: Holder) -> Option<Span> {
        let span = self.kept(at, width)?.span?;
        let kept = self.keep(at, width);
        if let Err(place) = kept.holders.binary_search(&holder) {
            kept.holders.insert(place, holder);
        }
        Some(span)
    }

    /// The span of the value stored in exactly `width` bytes at `at`, where
    /// the span still holds it, read for a value that never narrows it: a
    /// parameter a call binds from the slot its caller staged it in.
    pub fn span(&self, at: Address, width: usize) -> Option<Span> {
        self.kept(at, width)?.span
    }

    /// Narrows the span of the value stored in exactly `width` bytes at `at`
    /// to `span`, where `holder` is still known to equal it.
    pub fn narrow(&mut self, at: Address, width: usize, holder: Holder, span: Span) {
        if self.kept(at, width).is_some_and(|kept| {
            kept.span != Some(span) && kept.holders.binary_search(&holder).is_ok()
        }) {
            self.keep(at, width).span = Some(span);
        }
    }

    /// Forgets every store a write of `[start, end)` in `root` reaches.
    pub fn write(&mut self, root: Root, start: i64, end: i64) {
        if self.kept.is_empty() || start >= end {
            return;
        }
        let widest = i64::try_from(self.max_width).unwrap_or(i64::MAX);
        let first = (root, start.saturating_sub(widest));
        let reached: Vec<(Root, i64)> = self
            .kept
            .range(first..(root, end))
            .filter(|((_, offset), kept)| {
                i64::try_from(kept.width)
                    .ok()
                    .and_then(|width| offset.checked_add(width))
                    .is_none_or(|stored_end| stored_end > start)
            })
            .map(|(key, _)| *key)
            .collect();
        if reached.is_empty() {
            return;
        }
        let held = Arc::make_mut(&mut self.kept);
        for key in reached {
            held.remove(&key);
        }
    }

    /// Forgets every store in `root`.
    pub fn write_root(&mut self, root: Root) {
        if self
            .kept
            .range((root, i64::MIN)..=(root, i64::MAX))
            .next()
            .is_some()
        {
            Arc::make_mut(&mut self.kept).retain(|(stored, _), _| *stored != root);
        }
    }

    /// The roots holding a store kept.
    pub fn roots(&self) -> Vec<Root> {
        let mut roots: Vec<Root> = self.kept.keys().map(|(root, _)| *root).collect();
        roots.dedup();
        roots
    }

    /// What both of two memories keep: of each store both kept as wide, the
    /// object they agree on; and of a stored value either kept a span of,
    /// or one `met` names, the span `spans` makes of what each side holds
    /// there: its own span or, where it kept none, the one `mine` or
    /// `theirs` reads of what this memory or the other holds in those bytes.
    /// Each place `((root, offset), width)` `met` names, ascending, holds a
    /// value either memory holds as one store wrote it whole, in bytes the
    /// two hold differently. The values both know equal to it hold it.
    #[must_use]
    pub fn join(
        &self,
        other: &Self,
        spans: impl Fn(&Span, &Span) -> Option<Span>,
        (mine, theirs): (
            impl Fn(Address, usize) -> Option<Span>,
            impl Fn(Address, usize) -> Option<Span>,
        ),
        met: &[((Root, i64), usize)],
    ) -> Self {
        if Arc::ptr_eq(&self.kept, &other.kept) && met.is_empty() {
            return self.clone();
        }
        let span_of = |kept: Option<&Kept>,
                       at: Address,
                       width: usize,
                       read: &dyn Fn(Address, usize) -> Option<Span>| {
            match kept {
                Some(kept) => kept.span.or_else(|| read(at, width)),
                None => read(at, width),
            }
        };
        let meets = |key: (Root, i64), width: usize| met.binary_search(&(key, width)).is_ok();
        let kept = self.kept.iter().chain(
            other
                .kept
                .iter()
                .filter(|(key, _)| !self.kept.contains_key(key)),
        );
        // A place met names that neither kept is read as wide as both
        // stored there, at bytes one after another.
        let unkept = met
            .iter()
            .filter(|(key, _)| !self.kept.contains_key(key) && !other.kept.contains_key(key))
            .map(|&(key, width)| (key, Address::new(key.0, key.1, PointerSize::Bit64), width));
        let places = kept
            .map(|(key, kept)| (*key, kept.at, kept.width))
            .chain(unkept);
        let mut joined = BTreeMap::new();
        let mut max_width = 0usize;
        for (key, at, width) in places {
            let (left, right) = (self.kept.get(&key), other.kept.get(&key));
            if left
                .zip(right)
                .is_some_and(|(left, right)| left.width != right.width)
            {
                continue;
            }
            let met = meets(key, width);
            if let (Some(left), Some(right)) = (left, right)
                && left == right
                && !met
            {
                max_width = max_width.max(left.width);
                joined.insert(key, left.clone());
                continue;
            }
            let object = left
                .and_then(|left| left.object)
                .filter(|object| right.and_then(|right| right.object) == Some(*object));
            let explicit = left
                .and_then(|left| left.span)
                .or(right.and_then(|right| right.span));
            let span = (explicit.is_some() || met)
                .then(|| span_of(left, at, width, &mine).zip(span_of(right, at, width, &theirs)))
                .flatten()
                .and_then(|(mine, theirs)| match (mine == theirs, explicit) {
                    (true, Some(_)) => Some(mine),
                    (true, None) => None,
                    (false, _) => spans(&mine, &theirs),
                });
            let holders = match (span, left, right) {
                (Some(_), Some(left), Some(right)) => left
                    .holders
                    .iter()
                    .filter(|holder| right.holders.binary_search(holder).is_ok())
                    .copied()
                    .collect(),
                _ => Vec::new(),
            };
            if span.is_some() || object.is_some() {
                max_width = max_width.max(width);
                joined.insert(
                    key,
                    Kept {
                        at,
                        width,
                        object,
                        span,
                        holders,
                    },
                );
            }
        }
        Self {
            kept: Arc::new(joined),
            max_width,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::range::IntervalRange;

    fn numbers(low: i64, high: i64) -> Span {
        Span::numbers(IntervalRange::new(Some(low), Some(high)))
    }

    fn holder(value: usize) -> Holder {
        Holder {
            activation: 0,
            value: SsaVarId::from_index(value),
        }
    }

    fn at(offset: i64) -> Address {
        Address::new(Root::Stack, offset, PointerSize::Bit64)
    }

    /// A stored pointer's object comes back from a load of its span, and is
    /// forgotten by any write reaching a byte of it.
    #[test]
    fn a_stored_object_lasts_until_its_span_is_written() {
        let object = Address::new(Root::Symbol, 0x3000, PointerSize::Bit64);
        let mut stored = Stored::default();
        stored.store_object(at(-16), 8, object);
        assert_eq!(stored.object(at(-16), 8), Some(object));
        assert_eq!(stored.object(at(-16), 4), None);
        assert_eq!(stored.object(at(-12), 8), None);
        stored.write(Root::Stack, -32, -16);
        assert_eq!(stored.object(at(-16), 8), Some(object));
        stored.write(Root::Stack, -9, -8);
        assert_eq!(stored.object(at(-16), 8), None);
        stored.store_object(at(-16), 8, object);
        stored.write_root(Root::Stack);
        assert!(stored.roots().is_empty());
    }

    /// **A stored span narrows through the values known to equal it.** The
    /// value stored and each value a load of it defined hold it; narrowing
    /// one of them narrows what the next load reads, and narrowing any other
    /// value does not. A write reaching the store forgets it all; where paths
    /// meet, the spans hull and only the holders both kept stay. The oracle
    /// is the order of the stores and loads a path makes.
    #[test]
    fn a_stored_span_narrows_through_the_values_known_to_equal_it() {
        let slot = at(-24);
        let mut stored = Stored::default();
        stored.store_span(slot, 8, numbers(0, 9), holder(1));
        assert_eq!(stored.load_span(slot, 4, holder(2)), None);
        assert_eq!(stored.load_span(slot, 8, holder(2)), Some(numbers(0, 9)));
        stored.narrow(slot, 8, holder(3), numbers(0, 1));
        assert_eq!(stored.load_span(slot, 8, holder(4)), Some(numbers(0, 9)));
        stored.narrow(slot, 8, holder(2), numbers(0, 6));
        assert_eq!(stored.load_span(slot, 8, holder(5)), Some(numbers(0, 6)));

        let mut other = Stored::default();
        other.store_span(slot, 8, numbers(7, 7), holder(2));
        let joined = stored.join(&other, Span::join, (|_, _| None, |_, _| None), &[]);
        let mut reread = joined.clone();
        assert_eq!(reread.load_span(slot, 8, holder(6)), Some(numbers(0, 7)));
        let mut narrowed = joined.clone();
        narrowed.narrow(slot, 8, holder(2), numbers(0, 0));
        narrowed.narrow(slot, 8, holder(1), numbers(1, 1));
        assert_eq!(narrowed.load_span(slot, 8, holder(6)), Some(numbers(0, 0)));

        stored.write(Root::Stack, -20, -19);
        assert_eq!(stored.load_span(slot, 8, holder(7)), None);
    }

    /// **Paths that stored different values held exactly meet at what each
    /// holds there.** Neither memory keeps a store of a value held exactly:
    /// the place a meeting names ([`Stored::join`]'s `met`) spans what each
    /// holds in its bytes, and keeps that span as a store's, whose root a
    /// write it cannot place may change. A place no meeting names keeps
    /// nothing, and a place whose bytes one side cannot read keeps nothing.
    /// The oracle is interval arithmetic.
    #[test]
    fn exact_stores_meet_at_what_each_holds() {
        let slot = at(-24);
        let (left, right) = (Stored::default(), Stored::default());
        let place = [((Root::Stack, -24), 8)];
        let held = |value: i64| move |_: Address, _: usize| Some(numbers(value, value));
        let met = left.join(&right, Span::join, (held(1), held(2)), &place);
        assert_eq!(
            met.clone().load_span(slot, 8, holder(3)),
            Some(numbers(1, 2))
        );
        assert_eq!(met.roots(), [Root::Stack]);
        let unmet = left.join(&right, Span::join, (held(1), held(2)), &[]);
        assert!(unmet.kept(slot, 8).is_none());
        let unread = |_: Address, _: usize| None;
        let unplaced = left.join(&right, Span::join, (held(1), unread), &place);
        assert!(unplaced.kept(slot, 8).is_none());
    }

    /// **A store reaches where its pointer may lie, its width past the
    /// highest.** A pointer the paths that met keep at stack offsets -16
    /// through -10 stores 4 bytes among `-16..-6`; a store 2 bytes past what
    /// the pointer names, at an address of the same named root, lands 2
    /// bytes further; one under another root lies nowhere the pointer says;
    /// a pointer nothing places stores from its own offsets, and a store of
    /// no known width reaches every offset from the lowest up. The oracle
    /// is interval arithmetic.
    #[test]
    fn a_store_reaches_where_its_pointer_may_lie_its_width_past_the_highest() {
        let width = PointerSize::Bit64;
        let named = Address::new(
            Root::StackDerived {
                activation: 0,
                value: SsaVarId::from_index(3),
                run: 1,
            },
            0,
            width,
        );
        let storing = Storing {
            span: Span::offsets(Root::Stack, IntervalRange::new(Some(-16), Some(-10))),
            named: Some(named),
        };
        let stack = |offset| Address::new(Root::Stack, offset, width);
        assert_eq!(
            storing.reach(Some(named), Some(4), width),
            Some((stack(-16), Some(-6)))
        );
        let further = Address::new(named.root(), 2, width);
        assert_eq!(
            storing.reach(Some(further), Some(4), width),
            Some((stack(-14), Some(-4)))
        );
        let elsewhere = Address::new(
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(4),
                run: 0,
            },
            0,
            width,
        );
        assert_eq!(storing.reach(Some(elsewhere), Some(4), width), None);
        assert_eq!(
            storing.reach(None, Some(1), width),
            Some((stack(-16), Some(-9)))
        );
        assert_eq!(storing.reach(None, None, width), Some((stack(-16), None)));
    }

    /// Stores wider than 16 bytes (e.g. 32B/64B vectors or block writes) are
    /// invalidated by overlapping writes past byte 16.
    #[test]
    fn wide_stores_above_sixteen_bytes_are_invalidated_by_tail_writes() {
        let width = PointerSize::Bit64;
        let base = Address::new(Root::Stack, -128, width);
        let obj = Address::new(Root::Heap(1), 0, width);
        for store_width in [32usize, 64] {
            let mut stored = Stored::default();
            stored.store_object(base, store_width, obj);
            assert_eq!(stored.object(base, store_width), Some(obj));

            // Write 24 bytes past the start (beyond the old hardcoded 16-byte window).
            let tail = base.offset().saturating_add(24);
            stored.write(Root::Stack, tail, tail.saturating_add(4));
            assert_eq!(
                stored.object(base, store_width),
                None,
                "{store_width}-byte store must be invalidated by write at +24"
            );
        }
    }
}

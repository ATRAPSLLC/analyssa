//! Folding double-width arithmetic computed in halves back to the operation.
//!
//! A target whose registers are half as wide as a value computes the value's
//! sum or difference a half at a time: the low halves first, then the high
//! halves with the carry or borrow out of the low one. x86 spells the carry
//! with `adc` and `sbb`, MIPS and RISC-V with `sltu`; once the flags are
//! resolved, every one of them is the same shape:
//!
//! ```text
//! lo = al + bl            lo = al - bl
//! c  = lo <u al           b  = al <u bl
//! hi = ah + bh + c        hi = ah - bh - b
//! ```
//!
//! # What a fold requires
//!
//! The fold is driven by a reader of both halves, not by the arithmetic: a
//! value composed of them, `(hi << w) | lo` with `lo` zero-extended, or two
//! stores writing them to the two adjacent words of one cell ([`Doubleword::store_pair`]),
//! the halves of a `long long` a 32-bit target keeps in memory. Either is the
//! sum of the values the operand halves compose and is rewritten to it. A pair
//! no reader takes as one value is left as it is, because restating its halves
//! as parts of a wider sum would add work no reader collects. The operands'
//! compositions are built from their halves, and fold away in turn wherever the
//! halves are themselves the parts of one wider value
//! ([`Reader::copied_value`](crate::analysis::bits::Reader::copied_value)).
//!
//! The halves are matched on values: each carry must compare its step's low
//! sum against one of that sum's own addends, unsigned, and each borrow the
//! minuend's low half against the subtrahend's. Every half has one width `w`,
//! the composition twice that, and the shift is by `w`. The identity holds
//! modulo `2^2w` whatever the halves hold, so no flag or range is consulted.
//!
//! # Chains
//!
//! `a + b + c` computed in halves carries once per step, and its high half
//! adds every operand's high half and every carry. Once reassociation has
//! flattened it, the steps' high halves are no values of their own, only terms
//! of one sum. The high half is therefore read as the terms it adds and
//! subtracts, and the steps are peeled off the low half from the outside in:
//! each step's carry or borrow is one of the terms, and the step's own operand
//! takes the term that is its high half (its sign fill, the high half of a
//! pair it is the low half of, the other half of one wider value, the adjacent
//! word of a load). What is left is the high half of the value the chain began
//! from.
//!
//! Which term is whose does not change the value: `lo` and the carries fix the
//! low half and what crosses into the high one, and the high half reads only
//! the terms' sum, so `(hi << w) | lo` is the sum of the operands' compositions
//! for any split of the other terms among them. The split decides only which
//! compositions fold further.
//!
//! # Bitwise operations
//!
//! An `and`, an `or` or an `xor` in halves needs no carry: each bit of the
//! result reads the same bit of each operand alone, so `(ah & bh) << w | (al &
//! bl)` is `a & b` for any pairing of the halves ([`Doubleword::bitwise`]).
//!
//! # Products
//!
//! A product in halves is the low halves' full product with the two cross
//! products added to its high word; the product of the high halves lies
//! above the double width ([`Doubleword::product`]).
//!
//! # Comparisons
//!
//! A comparison in halves has no composition to drive it, so it is read whole
//! only where each side's halves are already one value's: an equality of
//! both halves, and the signed order ARM's `cmp` and `sbcs` leave in the
//! sign and overflow flags ([`Doubleword::compared`],
//! [`Doubleword::whole_sides`]), beside the borrow form [`comparison`] reads.
//! The reader names the halves each side is made of, so a host can take the
//! comparison as evidence that two halves are one value.
//!
//! # Shifts
//!
//! A shift by a count a target computes in halves out of shifts of a half
//! that read the bottom bits of their count register, ARM's, and that test
//! whether the count reaches the half width: each half is the `or` of its
//! own half shifted by the count and the other half shifted by the count
//! less the half width or taken from it ([`Doubleword::shifted`]). Every
//! one of those shifts reads only the count's masked bits, so a left or
//! logical right shift is the double-width shift by them where they stay
//! below the double width, and zero where they do not. An arithmetic right
//! shift decides with the sign of the whole count less the half width,
//! which past the mask's reach the masked count does not repeat: no one
//! double-width shift is its value, and it is read only as evidence that
//! the halves are one value's.

use std::{
    cell::{OnceCell, RefCell},
    collections::BTreeMap,
    num::NonZeroU16,
};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    analysis::{
        address::{AddressBase, AddressWalk},
        bits::Reader,
        budget::{Allowance, Budget},
        consts::Machine,
        exceptions::FunctionRoots,
        operands::const_amount,
    },
    ir::{
        SsaFunction, VarSet,
        integer::BitWidth,
        ops::{AccessQualifiers, BinaryOpKind, SsaOp},
        value::ConstValue,
        variable::SsaVarId,
    },
    pointer::PointerSize,
    target::{Endianness, Target},
};

/// A term of a sum: a value, added or subtracted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Term {
    /// The value.
    pub value: SsaVarId,
    /// Whether it is subtracted.
    pub negative: bool,
}

/// An operand of a double-width sum given by its halves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Operand {
    /// The low half.
    pub low: SsaVarId,
    /// The terms the high half sums, each added or subtracted; none where the
    /// high half is zero.
    pub high: Vec<Term>,
    /// Whether the operand is subtracted from the ones before it.
    pub negative: bool,
}

/// A composition of two halves that is the double-width sum of operands given
/// by their halves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoublewordFold {
    /// The operands, in the order they are summed: the value the chain began
    /// from first, which is always added.
    pub operands: Vec<Operand>,
    /// The shift amount the composition places the high half with, which the
    /// operands' compositions reuse.
    pub amount: SsaVarId,
    /// The low and the high half the composition reads.
    pub halves: [SsaVarId; 2],
    /// The target's byte order, where it is stated: which half of a value
    /// kept in memory is at the lower address ([`Self::in_memory_order`]).
    pub byte_order: Option<Endianness>,
    /// The halves of each partial sum the chain computes, in the order the
    /// operands are summed: the low and the high half of the sum of the
    /// first two operands, then of that and the third, and so on, the last
    /// the whole sum's. The high half is `None` where no single value of the
    /// chain is it.
    pub partial_halves: Vec<(SsaVarId, Option<SsaVarId>)>,
}

/// The operands of a double-width sum in halves and the halves of each sum
/// along the way ([`Doubleword::chain_with`]).
struct Chain {
    /// The operands, the value the chain began from first.
    operands: Vec<Operand>,
    /// The halves of each partial sum, as [`DoublewordFold::partial_halves`].
    partial_halves: Vec<(SsaVarId, Option<SsaVarId>)>,
}

impl DoublewordFold {
    /// Of a value given by its `low` and `high` half, the one kept at the
    /// lower address where the value is kept in memory, and the other: the
    /// low half first on a little-endian target, the high half on a
    /// big-endian one. `None` when the byte order is not stated.
    #[must_use]
    pub fn in_memory_order(&self, low: SsaVarId, high: SsaVarId) -> Option<[SsaVarId; 2]> {
        self.byte_order.map(|order| match order {
            Endianness::Little => [low, high],
            Endianness::Big => [high, low],
        })
    }
}

/// A double-width sum that adds the two halves of wider values apart
/// ([`Doubleword::regroup`]): each value's low half zero-extended is a term of
/// the sum, and its high half a term of a high half the sum shifts into place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Regrouping {
    /// The values whose halves the sum adds apart, each added or subtracted
    /// as both its halves were.
    pub whole: Vec<Term>,
    /// The high halves the sum shifts into place, each with what the paired
    /// halves leave of it and the low half it is composed with, if any.
    pub composed: Vec<Composed>,
    /// The sum's other terms, as they are.
    pub kept: Vec<Term>,
    /// The shift amount the compositions place their high halves with.
    pub amount: SsaVarId,
}

/// A high half a double-width sum shifts into place, composed with a low half
/// or alone ([`Regrouping::composed`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Composed {
    /// The low half the composition zero-extends, where it has one.
    pub low: Option<SsaVarId>,
    /// The terms the high half sums, each added or subtracted.
    pub high: Vec<Term>,
    /// Whether the composition is subtracted from the sum.
    pub negative: bool,
}

/// A bitwise operation applied a half at a time to two double-width values
/// ([`Doubleword::bitwise`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bitwise {
    /// The operation: an `and`, an `or` or an `xor`.
    pub kind: BinaryOpKind,
    /// Each operand's low and high half, in the order the operation reads
    /// the operands.
    pub operands: [[SsaVarId; 2]; 2],
    /// The shift amount the composition places the high half with.
    pub amount: SsaVarId,
}

/// Two stores of the halves of one double-width value to the two adjacent
/// words of one cell ([`Doubleword::store_pair`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorePair {
    /// The position, in the block, of the earlier store; the later one is
    /// the store the pair was found at.
    pub first: usize,
    /// The address of the cell: the lower of the two.
    pub address: SsaVarId,
    /// The space both stores write, and the permission they write it with.
    pub space: AccessQualifiers,
    /// The value the low half is stored from.
    pub low: SsaVarId,
    /// The value the high half is stored from.
    pub high: SsaVarId,
    /// The width of each half, in bits.
    pub half: u32,
}

/// The load of both words a composition of two word loads is ([`Doubleword::wide_load`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WideLoad<T: Target> {
    /// The load, defining the composition's destination.
    pub load: SsaOp<T>,
    /// The positions, in the composition's block, of the two word loads it
    /// replaces, which nothing else reads.
    pub loads: [usize; 2],
    /// The results of the word loads: the one at the address the load reads
    /// from, the start of the value it loads whole, and the other.
    pub words: [SsaVarId; 2],
}

/// The two halves a composition places side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Halves {
    /// The low half, as the value the composition zero-extends: `half` bits
    /// wide, or narrower where its own zero-extension is folded into the
    /// composition's.
    pub low: SsaVarId,
    /// The high half, as the value the composition extends and shifts: `half`
    /// bits wide, or narrower where its extension is folded in.
    pub high: SsaVarId,
    /// The width of a half, half the composition's.
    pub half: u32,
    /// The shift amount that places the high half.
    pub amount: SsaVarId,
    /// The values between the halves and the composition: the zero-extended
    /// low half, the extended high half and that shifted into place.
    pub between: [SsaVarId; 3],
}

/// The double-width arithmetic of one function: sums, products, shifts,
/// loads and stores a target too narrow for a value builds in two halves, and
/// the one double-width operation each is, under one machine and with
/// `constants` known ([`Self::fold`]).
///
/// A sum is read as at most [`Budget::DoublewordTerms`] terms, and a fold
/// reads at most [`Budget::DoublewordSums`] sums in halves nested in its
/// operands; past either it folds nothing there, and the [`Allowance`] it was
/// handed records it.
#[derive(Clone, Copy)]
pub struct Doubleword<'a, T: Target> {
    /// The function.
    ssa: &'a SsaFunction<T>,
    /// Known constant values.
    constants: &'a BTreeMap<SsaVarId, ConstValue<T>>,
    /// The machine the halves are computed on.
    machine: Machine,
    /// The terms and sums each question may read, and what was refused.
    allowance: &'a Allowance,
    /// The cells the function accesses, read once for every question of the
    /// scan asking.
    accesses: &'a WholeAccesses,
}

impl<'a, T: Target> Doubleword<'a, T> {
    /// Reads the double-width arithmetic of `ssa` on `machine`, with
    /// `constants` known, within `allowance`, the cells `ssa` accesses read
    /// into `accesses` once for every reader that shares it.
    #[must_use]
    pub const fn new(
        ssa: &'a SsaFunction<T>,
        constants: &'a BTreeMap<SsaVarId, ConstValue<T>>,
        machine: Machine,
        allowance: &'a Allowance,
        accesses: &'a WholeAccesses,
    ) -> Self {
        Self {
            ssa,
            constants,
            machine,
            allowance,
            accesses,
        }
    }

    /// The double-width sum the composition `op` collects from its halves, when it
    /// is one.
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate composition: an `or`, `add` or `xor` of a
    ///   zero-extended low half and a high half shifted by the half width.
    ///
    /// # Returns
    ///
    /// The operands' halves, or `None` when `op` composes no such sum.
    #[must_use]
    pub fn fold(&self, op: &SsaOp<T>) -> Option<DoublewordFold> {
        let halves =
            halves(self.ssa, op, self.constants).filter(|halves| halves.whole(self.ssa))?;
        let Halves {
            low, high, amount, ..
        } = halves;
        let Chain {
            operands,
            partial_halves,
        } = Fitting::new(self).chain(low, high)?;
        Some(DoublewordFold {
            operands,
            amount,
            halves: [low, high],
            byte_order: self.machine.byte_order,
            partial_halves,
        })
    }

    /// The double-width sum `op` is, regrouped so that each value whose two
    /// halves it adds apart is a term of its own.
    ///
    /// A sum in halves folded while its operands' halves were not yet known to
    /// be one value's ([`Self::fold`]) adds each operand's low half
    /// zero-extended as a term and collects its high half among the terms of
    /// the high half the sum shifts into place: `((ah + bh) << w | x) + al +
    /// bl`. Once `al` and `ah` are known to be `a`'s halves (a callee's two
    /// results found to be one integer), `al + (ah << w)` is `a`, modulo
    /// `2^2w`: the high half's terms shift into place one by one, as a carry
    /// out of the high half leaves the double width, and the composition's
    /// `or` is an addition of disjoint bits. Each low half pairs with a high
    /// half of the same value and the same sign, and the two are the value.
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate sum: a double-width `add` or `sub`.
    ///
    /// # Returns
    ///
    /// The sum regrouped, or `None` when it adds no value's halves apart.
    #[must_use]
    pub fn regroup(&self, op: &SsaOp<T>) -> Option<Regrouping> {
        let (SsaOp::Add { dest, .. } | SsaOp::Sub { dest, .. }) = op else {
            return None;
        };
        let ssa = self.ssa;
        let wide = ssa.bit_width(*dest)?;
        let half = wide
            .checked_div(2)
            .filter(|half| *half > 0 && half.checked_mul(2) == Some(wide))?;
        let mut composed: Vec<Composed> = Vec::new();
        let mut amount = None;
        let mut rest: Vec<Term> = Vec::new();
        for term in terms(ssa, *dest, wide, self.allowance)? {
            let definition = ssa.get_definition(term.value);
            // A high half re-placed by another extension than the one it had
            // would change the bits above it, so only a high half a half wide,
            // whose extension the shift discards, is read through.
            let placed = definition
                .and_then(|op| halves(ssa, op, self.constants))
                .filter(|halves| halves.half == half && ssa.bit_width(halves.high) == Some(half))
                .map(|halves| (Some(halves.low), halves.high, halves.amount))
                .or_else(|| match definition? {
                    SsaOp::Shl { value, amount, .. }
                        if const_amount(ssa, self.constants, *amount) == Some(half) =>
                    {
                        let high = extended(ssa, *value, false)?;
                        (ssa.bit_width(high) == Some(half)).then_some((None, high, *amount))
                    }
                    _ => None,
                });
            match placed {
                Some((low, high, shift)) => {
                    amount.get_or_insert(shift);
                    composed.push(Composed {
                        low,
                        high: terms(ssa, high, half, self.allowance)?,
                        negative: term.negative,
                    });
                }
                None => rest.push(term),
            }
        }
        let amount = amount?;
        let mut whole = Vec::new();
        let mut kept = Vec::new();
        for term in rest {
            let paired = extended(ssa, term.value, true)
                .filter(|low| ssa.bit_width(*low) == Some(half))
                .and_then(|low| {
                    let SsaOp::IntConv { operand, .. } = ssa.get_definition(low)? else {
                        return None;
                    };
                    composed.iter_mut().find_map(|composition| {
                        let at = composition.high.iter().position(|high| {
                            (high.negative != composition.negative) == term.negative
                                && split(ssa, self.constants, low, high.value, half)
                        })?;
                        composition.high.remove(at);
                        Some(ssa.peeled(*operand))
                    })
                });
            match paired {
                Some(value) => whole.push(Term {
                    value,
                    negative: term.negative,
                }),
                None => kept.push(term),
            }
        }
        if whole.is_empty() {
            return None;
        }
        composed.retain(|composition| composition.low.is_some() || !composition.high.is_empty());
        Some(Regrouping {
            whole,
            composed,
            kept,
            amount,
        })
    }

    /// The store pair the store at position `at` of `block` closes: it and the
    /// latest store before it in the block write the two adjacent words of one
    /// cell, in the halves `byte_order` places a double-width value's low and high
    /// halves in, and what they write is one double-width value a composition of
    /// the two reduces - a sum computed in halves, a value with its sign above it,
    /// or the two halves of one wider value - or two constants where the function
    /// accesses the cell whole elsewhere.
    ///
    /// The two are then one store of that value: a 32-bit target keeps a
    /// `long long` in memory as two words, and every update of it is a sum in
    /// halves stored back as two words, which no composition ever reads.
    ///
    /// Only where every access between the two is a load or store through the
    /// same base that misses the earlier store's word, and, in a block a handler
    /// protects, nothing between them may throw: then one store at the later's
    /// place writes what the two did, and no access, and no handler a fault
    /// reaches, can tell the difference. A fault outside a protected region ends
    /// the function where nothing of it reads memory again, the latitude the
    /// memory pass's dead store elimination takes too.
    ///
    /// # Arguments
    ///
    /// * `block` - The block holding the store.
    /// * `at` - The store's position in the block.
    ///
    /// # Returns
    ///
    /// The pair, or `None` when the store closes none or the byte order is not
    /// stated.
    #[must_use]
    pub fn store_pair(&self, block: usize, at: usize) -> Option<StorePair> {
        let Machine {
            ptr_size,
            byte_order,
            ..
        } = self.machine;
        let byte_order = byte_order?;
        let instructions = self.ssa.block(block)?.instructions();
        let store = |position: usize| match instructions.get(position)?.op() {
            SsaOp::StoreIndirect {
                addr,
                value,
                value_type,
                access: space,
            } => Some((*addr, *value, T::bit_width(value_type)?, *space)),
            _ => None,
        };
        let (second_addr, second_value, half, space) = store(at)?;
        if half == 0 || T::integer_type(half.checked_mul(2)?, false).is_none() {
            return None;
        }
        let (second_base, second_offset) = address(self.ssa, second_addr, ptr_size)?;
        let step = i64::from(half / 8);
        // The latest store to a word beside the later one's, with no access that
        // may overlap that word, and nothing that may throw, in between.
        let mut between: Vec<(i64, i64)> = Vec::new();
        let mut first = None;
        let mut protected = None;
        for position in (0..at).rev() {
            let op = instructions.get(position)?.op();
            if op.may_throw()
                && *protected.get_or_insert_with(|| {
                    !FunctionRoots::kept(self.ssa)
                        .exceptional_successors(block)
                        .is_empty()
                })
            {
                return None;
            }
            let effects = op.effects();
            if !(effects.reads_memory() || effects.writes_memory()) {
                continue;
            }
            let (addr, bits, access_space, stored) = match op {
                SsaOp::StoreIndirect {
                    addr,
                    value_type,
                    access: space,
                    ..
                } => (*addr, T::bit_width(value_type)?, *space, true),
                SsaOp::LoadIndirect {
                    addr,
                    value_type,
                    access: space,
                    ..
                } => (*addr, T::bit_width(value_type)?, *space, false),
                _ => return None,
            };
            let (base, offset) = address(self.ssa, addr, ptr_size)?;
            if base != second_base || access_space != space {
                return None;
            }
            let partner = offset.checked_add(step) == Some(second_offset)
                || second_offset.checked_add(step) == Some(offset);
            if stored && bits == half && partner {
                first = Some(position);
                break;
            }
            between.push((offset, offset.checked_add(i64::from(bits / 8))?));
        }
        let first = first?;
        let (first_addr, first_value, _, _) = store(first)?;
        let (_, first_offset) = address(self.ssa, first_addr, ptr_size)?;
        // The earlier store's word moves down to the later one's place, so no
        // access in between may touch it.
        let first_end = first_offset.checked_add(step)?;
        if between
            .iter()
            .any(|(start, end)| *start < first_end && first_offset < *end)
        {
            return None;
        }
        if [first_value, second_value]
            .iter()
            .any(|value| self.ssa.bit_width(*value) != Some(half))
        {
            return None;
        }
        let (lower, upper, lower_addr) = if first_offset < second_offset {
            (first_value, second_value, first_addr)
        } else {
            (second_value, first_value, second_addr)
        };
        let (low, high) = match byte_order {
            Endianness::Little => (lower, upper),
            Endianness::Big => (upper, lower),
        };
        // Two self.constants are one value's halves where the function reads or writes
        // the cell whole as well: that access says what the cell holds.
        let constant = |value: SsaVarId| self.constants.contains_key(&self.ssa.peeled(value));
        let whole = (constant(low) && constant(high))
            && accessed_whole(
                self.ssa,
                self.accesses,
                ptr_size,
                lower_addr,
                space,
                half.checked_mul(2)?,
            );
        (whole || self.reduces([low, high], half)).then_some(StorePair {
            first,
            address: lower_addr,
            space,
            low,
            high,
            half,
        })
    }

    /// The double-width load a composition of two word loads is: `(hi << w) |
    /// zext(lo)` where `lo` and `hi` load the two adjacent words of one address,
    /// `lo` the one `byte_order` puts the low half in, and nothing between the
    /// first load and the composition can write memory, is the load of both words
    /// at the lower address - a 32-bit target reading a `uint64_t` field.
    ///
    /// Only where nothing but the composition reads either word, and the two word
    /// loads go with it ([`WideLoad::loads`]): the memory pass forwards a later
    /// load of bytes already loaded from the earlier loads, so a word load left
    /// beside the wide one, read apart or merely kept because a load may fault,
    /// would compose the wide load back out of them, and the two would undo each
    /// other at every round. The wide load reads every byte either did, so it
    /// faults wherever one of them would; in a block a handler protects, nothing
    /// between the first load and the composition may throw, so no other fault
    /// can come first.
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate composition, as [`Doubleword::fold`] takes it.
    /// * `uses` - Use counts for the whole function, as
    ///   [`SsaFunction::count_uses`] reports them.
    ///
    /// # Returns
    ///
    /// The load and the word loads it takes, or `None` when `op` is no such
    /// composition or the byte order is not stated.
    #[must_use]
    pub fn wide_load(
        &self,
        op: &SsaOp<T>,
        uses: &BTreeMap<SsaVarId, usize>,
    ) -> Option<WideLoad<T>> {
        let Machine {
            ptr_size,
            byte_order,
            ..
        } = self.machine;
        let byte_order = byte_order?;
        let halves =
            halves(self.ssa, op, self.constants).filter(|halves| halves.whole(self.ssa))?;
        let Halves {
            low,
            high,
            half,
            between,
            ..
        } = halves;
        let dest = op.dest()?;
        let once = |var: SsaVarId| uses.get(&var).copied().unwrap_or(0) == 1;
        if !between.into_iter().chain([low, high]).all(once) {
            return None;
        }
        let WordLoads {
            first,
            space,
            words,
            bits,
        } = word_loads(self.ssa, ptr_size, byte_order, low, high)?;
        if bits != half {
            return None;
        }
        let block = self.ssa.variable(dest)?.def_site().block();
        let end = position_in(self.ssa, block, dest)?;
        let loads = unwritten(self.ssa, [low, high], block, end)?;
        Some(WideLoad {
            load: SsaOp::LoadIndirect {
                dest,
                addr: first,
                value_type: self.ssa.variable(dest)?.var_type().clone(),
                access: space,
            },
            loads,
            words,
        })
    }

    /// Whether `halves`, the low and the high half of a value, each `half` bits
    /// wide, are the halves of one double-width value that a composition of them
    /// read at `at`, a block and a position in it, reduces to: a sum computed in
    /// halves, `low` with its sign above it, the two halves of one wider value,
    /// or the loads of one address's two adjacent words, each read nowhere else,
    /// of a cell the function accesses whole elsewhere, with nothing that may
    /// write memory from the first load to `at` - then a load of both words there
    /// is the value ([`Doubleword::wide_load`]). Two words side by side are no value of their
    /// own where nothing accesses them whole: `main` passes `argc` and `argv` on
    /// as two adjacent words.
    ///
    /// What a reader asks that is about to take the two as one value: a 32-bit
    /// target passes a `double` or a `long long` in two argument registers or two
    /// stack words, and only the halves say the two are one argument.
    ///
    /// # Arguments
    ///
    /// * `uses` - Use counts for the whole function, as
    ///   [`SsaFunction::count_uses`] reports them.
    /// * `halves` - The value's low half, then its high half.
    /// * `half` - The width of each half, in bits: what the places a reader
    ///   takes them from say, where a half's own type does not say it yet (an
    ///   incoming argument a 32-bit target passes on as it arrived).
    /// * `at` - The block the composition would be read in, and its position
    ///   there.
    #[must_use]
    pub fn one_value(
        &self,
        uses: &BTreeMap<SsaVarId, usize>,
        halves: [SsaVarId; 2],
        half: u32,
        at: (usize, usize),
    ) -> bool {
        let [low, high] = halves;
        let (block, at) = at;
        if half == 0
            || halves
                .iter()
                .any(|value| self.ssa.bit_width(*value).is_some_and(|bits| bits != half))
        {
            return false;
        }
        if self.reduces(halves, half) {
            return true;
        }
        // Two words loaded side by side are two values unless the function
        // accesses their cell whole as well, as two words stored side by side are
        // ([`Doubleword::store_pair`]): `argc` and `argv` lie side by side too.
        let once = |var: SsaVarId| uses.get(&var).copied().unwrap_or(0) == 1;
        once(low)
            && once(high)
            && self.machine.byte_order.is_some_and(|byte_order| {
                word_loads(self.ssa, self.machine.ptr_size, byte_order, low, high).is_some_and(
                    |loads| {
                        loads.bits == half
                            && half.checked_mul(2).is_some_and(|bits| {
                                accessed_whole(
                                    self.ssa,
                                    self.accesses,
                                    self.machine.ptr_size,
                                    loads.first,
                                    loads.space,
                                    bits,
                                )
                            })
                    },
                ) && unwritten(self.ssa, [low, high], block, at).is_some()
            })
    }

    /// Whether `low` and `high` are the halves of one double-width value a
    /// composition of them reduces to: a sum computed in halves, `low` with its
    /// sign above it, or the two halves of one wider value.
    ///
    /// Two constants alone are no such evidence: an `int` array or a structure
    /// stored a word at a time is two values, and a double-width read of the cell
    /// composes the two and folds the composition however they were stored. Only
    /// a whole access of the cell elsewhere says the two are one value
    /// ([`Doubleword::store_pair`]).
    fn reduces(&self, [low, high]: [SsaVarId; 2], half: u32) -> bool {
        sign_fill(self.ssa, self.constants, low, high, half)
            || split(self.ssa, self.constants, low, high, half)
            || Fitting::new(self).chain(low, high).is_some()
    }

    /// The operands of the double-width sum whose low half is `low` and high half
    /// `high`, the value the chain began from first: `None` where no step of a sum
    /// or difference computed in halves ends at `low`.
    ///
    /// The steps are peeled off `low` from the outside in, each by the carry or
    /// borrow it leaves among `high`'s terms; each step's operand then takes the
    /// term that is its own high half, and the value the chain began from keeps
    /// the rest (see the module documentation for why any split is exact).
    ///
    /// Whether a high half fits an operand's low half is `fits`'s to say
    /// ([`Fitting`]).
    fn chain_with(
        &self,
        low: SsaVarId,
        high: SsaVarId,
        fits: &dyn Fn(SsaVarId, SsaVarId) -> bool,
    ) -> Option<Chain> {
        let half = self.ssa.bit_width(low)?;
        let mut rest = terms(self.ssa, high, half, self.allowance)?;
        let mut low = self.ssa.peeled(low);
        let mut steps: Vec<Operand> = Vec::new();
        // Each step's own low half, the low half of the sum it ends, and the
        // carry or borrow it leaves in the high half's terms.
        let mut ends: Vec<(SsaVarId, Term)> = Vec::new();
        loop {
            if self.ssa.bit_width(low) != Some(half) {
                break;
            }
            let (start, operand, negative) = match self.ssa.get_definition(low) {
                Some(SsaOp::Add { left, right, .. }) => {
                    let addends = [self.ssa.peeled(*left), self.ssa.peeled(*right)];
                    let Some(at) = rest.iter().position(|term| {
                        !term.negative && is_carry(self.ssa, term.value, low, addends)
                    }) else {
                        break;
                    };
                    ends.push((low, rest.remove(at)));
                    // The addend the chain goes on through is the one whose own
                    // step left its carry among the terms.
                    if carried(self.ssa, addends[1], &rest) && !carried(self.ssa, addends[0], &rest)
                    {
                        (addends[1], addends[0], false)
                    } else {
                        (addends[0], addends[1], false)
                    }
                }
                Some(SsaOp::Sub { left, right, .. }) => {
                    let (minuend, subtrahend) = (self.ssa.peeled(*left), self.ssa.peeled(*right));
                    let Some(at) = rest.iter().position(|term| {
                        term.negative && is_borrow(self.ssa, term.value, minuend, subtrahend)
                    }) else {
                        break;
                    };
                    ends.push((low, rest.remove(at)));
                    (minuend, subtrahend, true)
                }
                _ => break,
            };
            steps.push(Operand {
                low: operand,
                high: Vec::new(),
                negative,
            });
            low = start;
        }
        if steps.is_empty() {
            return None;
        }
        // A subtracted operand's high half is subtracted too, so it is a term of
        // the operand's own sign, and the operand holds it added.
        for step in &mut steps {
            if let Some(at) = rest
                .iter()
                .position(|term| term.negative == step.negative && fits(step.low, term.value))
            {
                let term = rest.remove(at);
                step.high.push(Term {
                    value: term.value,
                    negative: false,
                });
            }
        }
        // One step of two whole operands, `ah + bh + c` or `ah - bh - b`: where no
        // term told whose it is, the start keeps the added term that fits it, or
        // else the first the sum names, and the operand takes the other.
        if let [step] = steps.as_mut_slice()
            && step.high.is_empty()
            && let [first, second] = rest.as_slice()
        {
            let keep = usize::from(
                !first.negative
                    && !fits(low, first.value)
                    && !second.negative
                    && fits(low, second.value),
            );
            let other = 1usize.saturating_sub(keep);
            if let (Some(kept), Some(taken)) = (rest.get(keep).copied(), rest.get(other).copied())
                && !kept.negative
                && taken.negative == step.negative
            {
                rest.remove(other);
                step.high.push(Term {
                    value: taken.value,
                    negative: false,
                });
            }
        }
        // Each partial sum's high half is the value of the high half's tree that
        // sums what the chain began from and each step so far: its carry and,
        // where it has one, its operand's high half.
        let nodes = sum_nodes(self.ssa, high, half, self.allowance);
        let mut summed: Vec<Term> = rest.clone();
        let mut partial_halves = Vec::with_capacity(steps.len());
        for (step, (end, carry)) in steps.iter().zip(&ends).rev() {
            summed.push(*carry);
            summed.extend(step.high.iter().map(|term| Term {
                value: term.value,
                negative: step.negative,
            }));
            let high = nodes
                .iter()
                .find(|(_, terms)| same_terms(terms, &summed))
                .map(|(node, _)| *node);
            partial_halves.push((*end, high));
        }
        // The last sum is the whole one, whose high half is the one given.
        if let Some(last) = partial_halves.last_mut() {
            last.1 = Some(high);
        }
        let mut operands = Vec::with_capacity(steps.len().saturating_add(1));
        operands.push(Operand {
            low,
            high: rest,
            negative: false,
        });
        operands.extend(steps.into_iter().rev());
        Some(Chain {
            operands,
            partial_halves,
        })
    }

    /// The double-width product the composition `op` collects from its
    /// halves, when it is one. A target computes `a * b` modulo `2^2w` from
    /// the full product of the low halves and the two cross products:
    ///
    /// ```text
    /// lo, c = al * bl         (the low halves' product, both words)
    /// hi    = c + al * bh + bl * ah
    /// ```
    ///
    /// since `ah * bh` lies wholly above the double width. A cross product
    /// is left out where its high half is zero: `a * (uint64_t)b32` adds only
    /// `bl * ah`.
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate composition, as [`Self::fold`] takes it.
    ///
    /// # Returns
    ///
    /// The operands' halves, or `None` when `op` composes no such product.
    #[must_use]
    pub fn product(&self, op: &SsaOp<T>) -> Option<Product> {
        let ssa = self.ssa;
        let composed = halves(ssa, op, self.constants)?;
        composed.whole(ssa).then_some(())?;
        let SsaOp::WideMul {
            low,
            high: carried,
            left: first_low,
            right: second_low,
            unsigned: true,
        } = ssa.get_definition(composed.low)?
        else {
            return None;
        };
        (*low == composed.low).then_some(())?;
        // `bl * ah` names the first operand's high half, `al * bh` the
        // second's.
        let mut first_high: Option<SsaVarId> = None;
        let mut second_high: Option<SsaVarId> = None;
        let mut carry = false;
        for term in terms(ssa, composed.high, composed.half, self.allowance)? {
            if term.negative {
                return None;
            }
            if term.value == *carried && !carry {
                carry = true;
                continue;
            }
            let SsaOp::Mul { left, right, .. } = ssa.get_definition(term.value)? else {
                return None;
            };
            let (left, right) = (ssa.peeled(*left), ssa.peeled(*right));
            let other_of = |low: SsaVarId| {
                if left == low {
                    Some(right)
                } else if right == low {
                    Some(left)
                } else {
                    None
                }
            };
            match (other_of(*first_low), other_of(*second_low)) {
                (Some(high), _) if second_high.is_none() => second_high = Some(high),
                (_, Some(high)) if first_high.is_none() => first_high = Some(high),
                _ => return None,
            }
        }
        carry.then_some(())?;
        // A high half of no stated width is read at the width of the product
        // that reads it.
        [first_high, second_high]
            .iter()
            .flatten()
            .all(|high| {
                ssa.bit_width(*high)
                    .is_none_or(|bits| bits == composed.half)
            })
            .then_some(())?;
        Some(Product {
            operands: [(*first_low, first_high), (*second_low, second_high)],
            amount: composed.amount,
        })
    }

    /// The comparison of two double-width values `op` computes in halves,
    /// whatever the halves are: an equality, `al == bl && ah == bh`, and the
    /// signed order ARM's `cmp` and `sbcs` leave in the flags, `N == V` of
    /// the high halves' difference with the low halves' borrow,
    ///
    /// ```text
    /// b = al <u bl
    /// d = ah - bh - b
    /// a >=s b   is   (d <s 0) == (((ah ^ d) & (ah ^ bh)) <s 0)
    /// ```
    ///
    /// where the first test is the sign of the difference and the second its
    /// overflow; and a test for zero, `(lo | hi) == 0`, of either half
    /// first. Each identity holds of whatever values the halves hold; a
    /// fold reads the sides whole only where their halves are a value's
    /// ([`Self::whole_sides`]).
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate: the `and` of the two equalities, the
    ///   equality of the sign and the overflow, or the equality of the `or`
    ///   of the halves with zero.
    ///
    /// # Returns
    ///
    /// The halves of each side and the values the comparison is computed
    /// through, or `None` when `op` is no such comparison.
    #[must_use]
    pub fn compared(&self, op: &SsaOp<T>) -> Option<ComparedHalves> {
        let ssa = self.ssa;
        let definition = |var: SsaVarId| ssa.get_definition(var);
        match op {
            SsaOp::And {
                dest, left, right, ..
            }
            | SsaOp::BoolAnd {
                dest, left, right, ..
            } => {
                let equality = |var: SsaVarId| match definition(var)? {
                    SsaOp::Ceq { left, right, .. } => Some([*left, *right]),
                    _ => None,
                };
                let [first_low, second_low] = equality(*left)?;
                let [first_high, second_high] = equality(*right)?;
                // The width the halves state, each of them that states one;
                // a half of none is read at the comparison's.
                let halves = [first_low, second_low, first_high, second_high];
                let half = halves.iter().find_map(|value| ssa.bit_width(*value))?;
                halves
                    .iter()
                    .all(|value| ssa.bit_width(*value).is_none_or(|bits| bits == half))
                    .then_some(())?;
                Some(ComparedHalves {
                    relation: HalvesRelation::Equal,
                    sides: [[first_low, first_high], [second_low, second_high]],
                    through: vec![*left, *right, *dest],
                })
            }
            SsaOp::Ceq {
                dest, left, right, ..
            } => {
                let zero = |var: SsaVarId| {
                    self.constants.get(&var).and_then(ConstValue::as_u64_bits) == Some(0)
                };
                // `(lo | hi) == 0`: the halves of one value, in either order.
                if let Some((either, _)) = [(*left, *right), (*right, *left)]
                    .into_iter()
                    .find(|(_, other)| zero(ssa.peeled(*other)))
                    && let Some(SsaOp::Or {
                        left: one,
                        right: two,
                        ..
                    }) = definition(ssa.peeled(either))
                {
                    let half = ssa.bit_width(ssa.peeled(either))?;
                    [*one, *two]
                        .iter()
                        .all(|value| ssa.bit_width(*value).is_none_or(|bits| bits == half))
                        .then_some(())?;
                    return Some(ComparedHalves {
                        relation: HalvesRelation::Zero,
                        sides: [[*one, *two], [*two, *one]],
                        through: vec![ssa.peeled(either), *dest],
                    });
                }
                // `x <s 0`: the value whose sign is tested.
                let negative = |var: SsaVarId| match definition(var)? {
                    SsaOp::Clt {
                        left,
                        right,
                        unsigned: false,
                        signaling: false,
                        ..
                    } if zero(*right) => Some(*left),
                    _ => None,
                };
                let (sign, overflow) = [(*left, *right), (*right, *left)].into_iter().find_map(
                    |(sign, overflow)| {
                        Some(((sign, negative(sign)?), (overflow, negative(overflow)?)))
                    },
                )?;
                let ((sign_test, difference), (overflow_test, overflowed)) = (sign, overflow);
                // `d = ah - bh - b`, the borrow zero-extended.
                let SsaOp::Sub {
                    left: partial,
                    right: carried,
                    ..
                } = definition(difference)?
                else {
                    return None;
                };
                let SsaOp::Sub {
                    left: first_high,
                    right: second_high,
                    ..
                } = definition(*partial)?
                else {
                    return None;
                };
                let SsaOp::IntConv {
                    operand: borrow,
                    unsigned: true,
                    ..
                } = definition(*carried)?
                else {
                    return None;
                };
                let (first_low, second_low) = match definition(ssa.peeled(*borrow))? {
                    SsaOp::Clt {
                        left,
                        right,
                        unsigned: true,
                        signaling: false,
                        ..
                    } => (*left, *right),
                    SsaOp::Cgt {
                        left,
                        right,
                        unsigned: true,
                        signaling: false,
                        ..
                    } => (*right, *left),
                    _ => return None,
                };
                // `(ah ^ d) & (ah ^ bh)`, each operand in either order.
                let SsaOp::And {
                    left: one,
                    right: other,
                    ..
                } = definition(overflowed)?
                else {
                    return None;
                };
                let xor = |var: SsaVarId| match definition(var)? {
                    SsaOp::Xor { left, right, .. } => Some([*left, *right]),
                    _ => None,
                };
                let reads = |operands: [SsaVarId; 2], with: SsaVarId| {
                    operands.contains(first_high) && operands.contains(&with)
                };
                let (with_difference, with_second) = (xor(*one)?, xor(*other)?);
                ((reads(with_difference, difference) && reads(with_second, *second_high))
                    || (reads(with_second, difference) && reads(with_difference, *second_high)))
                .then_some(())?;
                // The width the high halves' difference is computed at; a
                // half of no stated width is read at it.
                let half = ssa.bit_width(difference)?;
                [*first_high, *second_high, first_low, second_low]
                    .iter()
                    .all(|value| ssa.bit_width(*value).is_none_or(|bits| bits == half))
                    .then_some(())?;
                Some(ComparedHalves {
                    relation: HalvesRelation::SignedAtLeast,
                    sides: [[first_low, *first_high], [second_low, *second_high]],
                    through: vec![
                        *borrow,
                        *carried,
                        *partial,
                        difference,
                        *one,
                        *other,
                        overflowed,
                        overflow_test,
                        sign_test,
                        *dest,
                    ],
                })
            }
            _ => None,
        }
    }

    /// The values the two sides of `compared` are, where each side's halves
    /// are the two halves of one value twice their width: for an equality,
    /// in either pairing of its low halves with its high halves.
    ///
    /// # Returns
    ///
    /// The first side's value and the second's, or `None` when a side's
    /// halves are no one value's.
    #[must_use]
    pub fn whole_sides(&self, compared: &ComparedHalves) -> Option<[SsaVarId; 2]> {
        let reader = Reader::new(self.ssa, self.constants, self.allowance, self.machine);
        let whole = |[low, high]: [SsaVarId; 2]| {
            let half = self.ssa.bit_width(low)?;
            let (value, at_high) = reader.copied_field(high)?;
            let (low_value, at_low) = reader.copied_field(low)?;
            (value == low_value
                && at_high == half
                && at_low == 0
                && self.ssa.bit_width(value) == Some(half.checked_mul(2)?))
            .then_some(value)
        };
        let [[first_low, first_high], [second_low, second_high]] = compared.sides;
        let sides =
            |first: [SsaVarId; 2], second: [SsaVarId; 2]| Some([whole(first)?, whole(second)?]);
        match compared.relation {
            HalvesRelation::SignedAtLeast => {
                sides([first_low, first_high], [second_low, second_high])
            }
            // Either half of the `or` may be the low one.
            HalvesRelation::Zero => sides([first_low, first_high], [first_low, first_high])
                .or_else(|| sides([second_low, second_high], [second_low, second_high])),
            // Either equality may hold the low halves, and either of its
            // halves may go with either of the other's: each assignment
            // compares the same halves.
            HalvesRelation::Equal => sides([first_low, first_high], [second_low, second_high])
                .or_else(|| sides([first_low, second_high], [second_low, first_high]))
                .or_else(|| sides([first_high, first_low], [second_high, second_low]))
                .or_else(|| sides([second_high, first_low], [first_high, second_low])),
        }
    }

    /// The double-width bitwise operation the composition `op` collects from
    /// its halves, when it is one: `(ah & bh) << w | (al & bl)` is `a & b`,
    /// and so for an `or` and an `xor`, since each bit of the result reads
    /// the same bit of each operand alone.
    ///
    /// Any pairing of a low half with a high half gives the same bits, so
    /// the halves are paired in the order the operations read them, or
    /// crossed where only the crossed pairs are each one value's halves (a
    /// value and its sign fill, the two parts of one wider value, the two
    /// words of one load), which is the pairing whose compositions fold away.
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate composition, as [`Self::fold`] takes it.
    ///
    /// # Returns
    ///
    /// The operation and its operands' halves, or `None` when `op` composes
    /// no such operation.
    #[must_use]
    pub fn bitwise(&self, op: &SsaOp<T>) -> Option<Bitwise> {
        let composed = halves(self.ssa, op, self.constants)?;
        composed.whole(self.ssa).then_some(())?;
        let low = self.ssa.get_definition(composed.low)?.as_binary_op()?;
        let high = self.ssa.get_definition(composed.high)?.as_binary_op()?;
        (low.kind == high.kind
            && matches!(
                low.kind,
                BinaryOpKind::And | BinaryOpKind::Or | BinaryOpKind::Xor
            ))
        .then_some(())?;
        let lows = [low.left, low.right];
        let paired = |highs: [SsaVarId; 2]| {
            lows.iter()
                .zip(highs)
                .all(|(low, high)| self.fits_whole(*low, high))
        };
        let straight = [high.left, high.right];
        let crossed = [high.right, high.left];
        let highs = if !paired(straight) && paired(crossed) {
            crossed
        } else {
            straight
        };
        Some(Bitwise {
            kind: low.kind,
            operands: [[lows[0], highs[0]], [lows[1], highs[1]]],
            amount: composed.amount,
        })
    }

    /// The shift `op` selects of a double-width value by a word, as a shift
    /// in halves folds to ([`Self::shifted`]): `m <u 2w ? x op (m & (2w - 1))
    /// : 0`, a left or logical right shift of `x`, `2w` bits wide, where `m`
    /// is the word `c` or its bits below a mask reaching the double width.
    /// Where `c` is the low half of a double-width value, that value is the
    /// count: its high half moves no bit `m` reaches.
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate: the selection.
    ///
    /// # Returns
    ///
    /// The word counting the shift and the values the shift computes from it
    /// alone, or `None` when `op` selects no such shift.
    #[must_use]
    pub fn shift_by_word(&self, op: &SsaOp<T>) -> Option<WordCount> {
        let ssa = self.ssa;
        let constant = |var: SsaVarId| const_amount(ssa, self.constants, var);
        let SsaOp::Select {
            condition,
            true_val,
            false_val,
            ..
        } = op
        else {
            return None;
        };
        self.constants
            .get(&ssa.peeled(*false_val))?
            .is_zero()
            .then_some(())?;
        let shifted = ssa.peeled(*true_val);
        let (value, amount) = match ssa.get_definition(shifted)? {
            SsaOp::Shl { value, amount, .. }
            | SsaOp::Shr {
                value,
                amount,
                unsigned: true,
                ..
            } => (*value, ssa.peeled(*amount)),
            _ => return None,
        };
        let double = ssa.bit_width(value)?;
        let half = double.checked_div(2)?;
        let guard = ssa.peeled(*condition);
        let SsaOp::Clt {
            left: tested,
            right: bound,
            unsigned: true,
            ..
        } = ssa.get_definition(guard)?
        else {
            return None;
        };
        (constant(*bound) == Some(double)).then_some(())?;
        let tested = ssa.peeled(*tested);
        // The amount: the tested bits below the double width.
        let SsaOp::And { left, right, .. } = ssa.get_definition(amount)? else {
            return None;
        };
        [(*left, *right), (*right, *left)]
            .iter()
            .any(|(operand, mask)| {
                ssa.peeled(*operand) == tested && constant(*mask) == double.checked_sub(1)
            })
            .then_some(())?;
        let mut counted = vec![guard, amount];
        // The word, or its bits below a mask reaching the double width.
        let reach = u64::from(double).checked_sub(1)?;
        let count = match ssa.get_definition(tested) {
            Some(SsaOp::And { left, right, .. }) => {
                let word =
                    [(*left, *right), (*right, *left)]
                        .into_iter()
                        .find_map(|(word, mask)| {
                            let value = self.constants.get(&ssa.peeled(mask))?.as_u64()?;
                            (value >= reach && value.checked_add(1)?.is_power_of_two())
                                .then_some(word)
                        });
                match word {
                    Some(word) => {
                        counted.push(tested);
                        ssa.peeled(word)
                    }
                    None => tested,
                }
            }
            _ => tested,
        };
        // A word of no stated width is read at the half width.
        ssa.bit_width(count)
            .is_none_or(|bits| bits == half)
            .then_some(())?;
        Some(WordCount { count, counted })
    }

    /// The double-width shift `op` composes from shifts of its halves, where
    /// it is one: a left shift whose low half is the low half shifted and
    /// whose high half is the `or` of the high half shifted by the count, the
    /// low half by the count less the half width and the low half shifted
    /// right by the half width less the count; a logical right shift, its
    /// mirror; or an arithmetic right shift, whose high half is the high half
    /// shifted and whose low half adds the high half shifted by the count
    /// less the half width only where that is not negative. Each shift of a
    /// half tests its count against the half width and reads it through one
    /// mask, the same for all: `c < w ? half op (c & (w - 1)) : fill`, `c`
    /// the count register or its masked bits, the fill zero or the half's
    /// sign.
    ///
    /// # Arguments
    ///
    /// * `op` - The candidate composition, as [`Self::fold`] takes it.
    ///
    /// # Returns
    ///
    /// The shift, the values it computes from the halves and those it
    /// computes from the count, or `None` when `op` composes no such shift.
    #[must_use]
    pub fn shifted(&self, op: &SsaOp<T>) -> Option<Shifted> {
        let ssa = self.ssa;
        let composed = halves(ssa, op, self.constants)?;
        composed.whole(ssa).then_some(())?;
        let half = composed.half;
        let mut through: Vec<SsaVarId> = composed.between.to_vec();
        through.push(op.dest()?);
        let mut counted = Vec::new();
        let mut low_leaves = Vec::new();
        self.or_leaves(composed.low, half, &mut low_leaves, &mut through)?;
        let mut high_leaves = Vec::new();
        self.or_leaves(composed.high, half, &mut high_leaves, &mut through)?;
        let read =
            |leaves: &[SsaVarId], through: &mut Vec<SsaVarId>, counted: &mut Vec<SsaVarId>| {
                leaves
                    .iter()
                    .map(|leaf| self.guarded_shift(*leaf, half, through, counted))
                    .collect::<Option<Vec<GuardedShift>>>()
            };
        // An arithmetic right shift's low half: the count less the half
        // width, whose sign decides it.
        let mut decided = None;
        let (kind, own, others) = match (low_leaves.as_slice(), high_leaves.as_slice()) {
            ([single], [_, _, _]) => {
                let own = read(&[*single], &mut through, &mut counted)?;
                let others = read(&high_leaves, &mut through, &mut counted)?;
                (ShiftKind::Left, own, others)
            }
            ([_, _, _], [single]) => {
                let own = read(&[*single], &mut through, &mut counted)?;
                let others = read(&low_leaves, &mut through, &mut counted)?;
                (ShiftKind::LogicalRight, own, others)
            }
            ([chosen], [single]) => {
                let own = read(&[*single], &mut through, &mut counted)?;
                let (leaves, added, less) =
                    self.sign_decided(*chosen, half, &mut through, &mut counted)?;
                let others = read(&leaves, &mut through, &mut counted)?;
                // The one shift the sign test adds is the high half's by the
                // count less the half width.
                let added = leaves.iter().position(|leaf| *leaf == added)?;
                decided = Some((others.get(added)?.kind, less));
                (ShiftKind::ArithmeticRight, own, others)
            }
            _ => return None,
        };
        let [own] = own.as_slice() else {
            return None;
        };
        (own.kind == kind).then_some(())?;
        let count = own.count;
        let moved = ssa.peeled(own.value);
        // The other half's terms: its own shift by the count, and the half
        // the single shift moves carried across, shifted by the count less
        // the half width one way and by the half width less the count the
        // other. Each is marked whether it shifts the half the single shift
        // moves.
        let mut wanted: Vec<(ShiftKind, CountForm, bool)> = match kind {
            ShiftKind::Left => vec![
                (ShiftKind::Left, CountForm::Same, false),
                (ShiftKind::Left, CountForm::Less, true),
                (ShiftKind::LogicalRight, CountForm::From, true),
            ],
            ShiftKind::LogicalRight => vec![
                (ShiftKind::LogicalRight, CountForm::Same, false),
                (ShiftKind::LogicalRight, CountForm::Less, true),
                (ShiftKind::Left, CountForm::From, true),
            ],
            ShiftKind::ArithmeticRight => vec![
                (ShiftKind::LogicalRight, CountForm::Same, false),
                (ShiftKind::ArithmeticRight, CountForm::Less, true),
                (ShiftKind::Left, CountForm::From, true),
            ],
        };
        let mask_value = own.mask.map(|(_, value)| value);
        let mut other: Option<SsaVarId> = None;
        for term in &others {
            (term.mask.map(|(_, value)| value) == mask_value).then_some(())?;
            let form = self.count_form(term.count, count, half, &mut counted)?;
            let moves = ssa.peeled(term.value) == moved;
            let found = wanted
                .iter()
                .position(|(want_kind, want_form, want_moves)| {
                    *want_kind == term.kind && *want_form == form && *want_moves == moves
                })?;
            wanted.swap_remove(found);
            if !moves {
                other = Some(term.value);
            }
        }
        wanted.is_empty().then_some(())?;
        if let Some((added, less)) = decided {
            (added == ShiftKind::ArithmeticRight
                && self.count_form(less, count, half, &mut counted)? == CountForm::Less)
                .then_some(())?;
        }
        let other = other?;
        // A left shift moves the low half up into the high; a right shift
        // the high half down into the low.
        let value = match kind {
            ShiftKind::Left => [own.value, other],
            ShiftKind::LogicalRight | ShiftKind::ArithmeticRight => [other, own.value],
        };
        value
            .iter()
            .all(|value| ssa.bit_width(*value).is_none_or(|bits| bits == half))
            .then_some(())?;
        Some(Shifted {
            kind,
            value,
            count,
            mask: own.mask.map(|(mask, _)| mask),
            guard: own.guard,
            amount: composed.amount,
            through,
            counted,
        })
    }

    /// `var` read at the half width: through a conversion to the half width
    /// of a value whose own width is the half's or not stated, as a selection
    /// of shifted halves is, each conversion recorded in `through`.
    fn narrowed(&self, var: SsaVarId, half: u32, through: &mut Vec<SsaVarId>) -> SsaVarId {
        let mut var = self.ssa.peeled(var);
        while let Some(SsaOp::IntConv { operand, .. }) = self.ssa.get_definition(var)
            && self.ssa.bit_width(var) == Some(half)
            && self
                .ssa
                .bit_width(*operand)
                .is_none_or(|width| width == half)
        {
            through.push(var);
            var = self.ssa.peeled(*operand);
        }
        var
    }

    /// The operands of the `or`s `var` is, at the half width: at most three,
    /// as a double-width shift's half is, each `or` recorded in `through`.
    fn or_leaves(
        &self,
        var: SsaVarId,
        half: u32,
        leaves: &mut Vec<SsaVarId>,
        through: &mut Vec<SsaVarId>,
    ) -> Option<()> {
        let mut pending = vec![var];
        while let Some(next) = pending.pop() {
            let next = self.narrowed(next, half, through);
            match self.ssa.get_definition(next) {
                Some(SsaOp::Or { left, right, .. })
                    if self.ssa.bit_width(next).is_none_or(|width| width == half) =>
                {
                    through.push(next);
                    pending.push(*right);
                    pending.push(*left);
                }
                _ => leaves.push(next),
            }
            (leaves.len().saturating_add(pending.len()) <= 3).then_some(())?;
        }
        Some(())
    }

    /// The shift of a half `leaf` selects, as a target that tests its count
    /// against the half width computes it ([`GuardedShift`]), the values it
    /// computes from the half recorded in `through` and those from the count
    /// in `counted`.
    fn guarded_shift(
        &self,
        leaf: SsaVarId,
        half: u32,
        through: &mut Vec<SsaVarId>,
        counted: &mut Vec<SsaVarId>,
    ) -> Option<GuardedShift> {
        let ssa = self.ssa;
        let constant = |var: SsaVarId| const_amount(ssa, self.constants, var);
        let SsaOp::Select {
            dest,
            condition,
            true_val,
            false_val,
        } = ssa.get_definition(leaf)?
        else {
            return None;
        };
        through.push(*dest);
        let guard = ssa.peeled(*condition);
        let SsaOp::Clt {
            left: tested,
            right: bound,
            unsigned: true,
            ..
        } = ssa.get_definition(guard)?
        else {
            return None;
        };
        (constant(*bound) == Some(half)).then_some(())?;
        counted.push(guard);
        let tested = ssa.peeled(*tested);
        // The count's bits every shift reads: a mask of low bits reaching
        // at least the double width.
        let reach = u64::from(half).checked_mul(2)?.checked_sub(1)?;
        let (count, mask) = match ssa.get_definition(tested) {
            Some(SsaOp::And { left, right, .. }) => {
                let (register, mask) = [(*left, *right), (*right, *left)].into_iter().find_map(
                    |(register, mask)| {
                        let value = self.constants.get(&ssa.peeled(mask))?.as_u64()?;
                        (value >= reach && value.checked_add(1)?.is_power_of_two())
                            .then_some((register, (mask, value)))
                    },
                )?;
                counted.push(tested);
                (ssa.peeled(register), Some(mask))
            }
            _ => (tested, None),
        };
        let shifted = ssa.peeled(*true_val);
        let (kind, value, amount) = match ssa.get_definition(shifted)? {
            SsaOp::Shl { value, amount, .. } => (ShiftKind::Left, *value, *amount),
            SsaOp::Shr {
                value,
                amount,
                unsigned: true,
                ..
            } => (ShiftKind::LogicalRight, *value, *amount),
            SsaOp::Shr {
                value,
                amount,
                unsigned: false,
                ..
            } => (ShiftKind::ArithmeticRight, *value, *amount),
            _ => return None,
        };
        // A half of no stated width is read at the width of the shift.
        ssa.bit_width(value)
            .is_none_or(|bits| bits == half)
            .then_some(())?;
        through.push(shifted);
        // The amount is the tested count, or its bits below the half width.
        let amount = ssa.peeled(amount);
        if amount != tested {
            let SsaOp::And { left, right, .. } = ssa.get_definition(amount)? else {
                return None;
            };
            let low = half.checked_sub(1)?;
            [(*left, *right), (*right, *left)]
                .iter()
                .any(|(operand, mask)| {
                    ssa.peeled(*operand) == tested && constant(*mask) == Some(low)
                })
                .then_some(())?;
            counted.push(amount);
        }
        // What a count at or past the half width leaves: nothing, or the
        // half's sign.
        let fill = ssa.peeled(*false_val);
        match kind {
            ShiftKind::Left | ShiftKind::LogicalRight => {
                self.constants.get(&fill)?.is_zero().then_some(())?;
            }
            ShiftKind::ArithmeticRight => {
                let SsaOp::Shr {
                    value: filled,
                    amount: by,
                    unsigned: false,
                    ..
                } = ssa.get_definition(fill)?
                else {
                    return None;
                };
                (ssa.peeled(*filled) == ssa.peeled(value) && constant(*by) == half.checked_sub(1))
                    .then_some(())?;
                through.push(fill);
            }
        }
        Some(GuardedShift {
            value,
            kind,
            count,
            mask,
            guard,
        })
    }

    /// The low half of an arithmetic right shift in halves: the shifts it
    /// `or`s where the count less the half width is not negative, a subset
    /// of them where it is. The selection and the sign test are recorded in
    /// `through` and `counted`.
    ///
    /// # Returns
    ///
    /// The shifts where the difference is not negative, the one of them it
    /// adds to the others, and the difference.
    fn sign_decided(
        &self,
        chosen: SsaVarId,
        half: u32,
        through: &mut Vec<SsaVarId>,
        counted: &mut Vec<SsaVarId>,
    ) -> Option<(Vec<SsaVarId>, SsaVarId, SsaVarId)> {
        let ssa = self.ssa;
        let SsaOp::Select {
            dest,
            condition,
            true_val,
            false_val,
        } = ssa.get_definition(chosen)?
        else {
            return None;
        };
        through.push(*dest);
        let mut condition = ssa.peeled(*condition);
        // `!(d < 0)` selects the shifts for a difference not negative first.
        let (not_negative, negative) = match ssa.get_definition(condition)? {
            SsaOp::BoolNot { value, .. } => {
                counted.push(condition);
                condition = ssa.peeled(*value);
                (*true_val, *false_val)
            }
            _ => (*false_val, *true_val),
        };
        let SsaOp::Clt {
            left: difference,
            right: zero,
            unsigned: false,
            ..
        } = ssa.get_definition(condition)?
        else {
            return None;
        };
        self.constants
            .get(&ssa.peeled(*zero))?
            .is_zero()
            .then_some(())?;
        counted.push(condition);
        let mut all = Vec::new();
        self.or_leaves(not_negative, half, &mut all, through)?;
        let mut some = Vec::new();
        self.or_leaves(negative, half, &mut some, through)?;
        (all.len() == 3 && some.len() == 2 && some.iter().all(|leaf| all.contains(leaf)))
            .then_some(())?;
        let added = *all.iter().find(|leaf| !some.contains(leaf))?;
        Some((all, added, ssa.peeled(*difference)))
    }

    /// How `read` is the double-width shift's `count`: the count itself, the
    /// count less the half width or the half width less the count, the
    /// difference recorded in `counted`.
    fn count_form(
        &self,
        read: SsaVarId,
        count: SsaVarId,
        half: u32,
        counted: &mut Vec<SsaVarId>,
    ) -> Option<CountForm> {
        let ssa = self.ssa;
        let read = ssa.peeled(read);
        let count = ssa.peeled(count);
        if read == count {
            return Some(CountForm::Same);
        }
        let SsaOp::Sub { left, right, .. } = ssa.get_definition(read)? else {
            return None;
        };
        let constant = |var: SsaVarId| const_amount(ssa, self.constants, var);
        let form = if ssa.peeled(*left) == count && constant(*right) == Some(half) {
            CountForm::Less
        } else if constant(*left) == Some(half) && ssa.peeled(*right) == count {
            CountForm::From
        } else {
            return None;
        };
        counted.push(read);
        Some(form)
    }

    /// Whether `high` is a high half the composition with `low` reduces
    /// without reading a sum: `low`'s sign fill, the other half of one wider
    /// value, or the adjacent word of a load `low` is. The high half of a sum
    /// in halves `low` is the low half of fits too ([`Fitting::fits`]).
    fn fits_whole(&self, low: SsaVarId, high: SsaVarId) -> bool {
        self.ssa.bit_width(low).is_some_and(|half| {
            sign_fill(self.ssa, self.constants, low, high, half)
                || split(self.ssa, self.constants, low, high, half)
        }) || self.machine.byte_order.is_some_and(|order| {
            word_loads(
                self.ssa,
                self.machine.ptr_size,
                order,
                self.ssa.peeled(low),
                self.ssa.peeled(high),
            )
            .is_some()
        })
    }
}

/// One question of [`Doubleword`]'s of the sums in halves a sum's operands
/// are, with the pairs of halves found to fit or not.
///
/// A step's operand fits a high half where the high half is the high half of
/// a sum in halves the operand is the low half of, so a sum nested in a sum
/// as deep as the code built it is read nested. Each pair is answered once, on
/// a stack of the question's own: a reading that asks of a pair not answered
/// yet is read again once it is. One question reads at most
/// [`Budget::DoublewordSums`] sums; past them, no pair fits that a sum would
/// make fit.
struct Fitting<'w, 'a, T: Target> {
    /// The arithmetic read.
    words: &'w Doubleword<'a, T>,
    /// Whether each pair of halves fits, answered so far.
    fitted: FxHashMap<(SsaVarId, SsaVarId), bool>,
    /// The sums read so far.
    sums: usize,
    /// Whether every sum the question may read was read.
    spent: bool,
}

impl<'w, 'a, T: Target> Fitting<'w, 'a, T> {
    /// A question of `words`, nothing answered yet.
    fn new(words: &'w Doubleword<'a, T>) -> Self {
        Self {
            words,
            fitted: FxHashMap::default(),
            sums: 0,
            spent: false,
        }
    }

    /// The chain of the double-width sum whose halves are `low` and `high`
    /// ([`Doubleword::chain_with`]), each pair it asks of answered first.
    fn chain(&mut self, low: SsaVarId, high: SsaVarId) -> Option<Chain> {
        loop {
            let missing = RefCell::new(Vec::new());
            let found = self
                .words
                .chain_with(low, high, &|low, high| self.known(low, high, &missing));
            let missing = missing.into_inner();
            if missing.is_empty() {
                return found;
            }
            if self.spent {
                return None;
            }
            for (low, high) in missing {
                self.fits(low, high);
            }
        }
    }

    /// Whether `high` fits `low` as far as is answered: whole, or answered
    /// before; `false`, the pair added to `missing`, where it is not answered
    /// yet.
    fn known(
        &self,
        low: SsaVarId,
        high: SsaVarId,
        missing: &RefCell<Vec<(SsaVarId, SsaVarId)>>,
    ) -> bool {
        if self.words.fits_whole(low, high) {
            return true;
        }
        match self.fitted.get(&(low, high)) {
            Some(fits) => *fits,
            None => {
                missing.borrow_mut().push((low, high));
                false
            }
        }
    }

    /// Whether `high` is a high half the composition with `low` reduces:
    /// whole ([`Doubleword::fits_whole`]), or the high half of a sum in
    /// halves `low` is the low half of, each pair that reading asks of
    /// answered first. A pair asked of again while it is answered, which no
    /// well-formed function asks, does not fit.
    fn fits(&mut self, low: SsaVarId, high: SsaVarId) -> bool {
        let mut open = vec![(low, high)];
        let mut waiting: FxHashSet<(SsaVarId, SsaVarId)> = FxHashSet::default();
        while let Some(&next) = open.last() {
            if self.fitted.contains_key(&next) {
                open.pop();
                continue;
            }
            if self.words.fits_whole(next.0, next.1) {
                self.fitted.insert(next, true);
                open.pop();
                continue;
            }
            if !self.take() {
                self.fitted.insert(next, false);
                break;
            }
            let missing = RefCell::new(Vec::new());
            let chained = self
                .words
                .chain_with(next.0, next.1, &|low, high| self.known(low, high, &missing))
                .is_some();
            let missing = missing.into_inner();
            if missing.is_empty() || missing.iter().any(|pair| waiting.contains(pair)) {
                self.fitted.insert(next, missing.is_empty() && chained);
                waiting.remove(&next);
                open.pop();
            } else {
                waiting.insert(next);
                open.extend(missing);
            }
        }
        self.fitted.get(&(low, high)).copied().unwrap_or(false)
    }

    /// Takes one more sum of the question's [`Budget::DoublewordSums`],
    /// returning whether one is left.
    fn take(&mut self) -> bool {
        if self.spent {
            return false;
        }
        self.sums = self.sums.saturating_add(1);
        if !self
            .words
            .allowance
            .admits(Budget::DoublewordSums, self.sums)
        {
            self.spent = true;
        }
        !self.spent
    }
}

/// The halves `op` composes: `(hi << w) | lo`, as an `or`, `add` or `xor`,
/// with `lo` zero-extended, `hi` extended either way (the shift moves its
/// extension out), each at most `w` wide and the composition twice that.
///
/// The shape every double-width value a target computes in halves takes once
/// a reader wants it whole ([`Doubleword::fold`], [`extension`] and [`Doubleword::wide_load`], which
/// read halves `w` wide, [`Halves::whole`]): a composition no fold rewrites
/// is two values side by side, not one. A half narrower than `w` is one whose
/// own extension to `w` the composition's extension subsumes: a 32-bit value
/// a 64-bit register holds, composed into 128 bits.
///
/// # Arguments
///
/// * `ssa` - The function, for resolving each operand's definition.
/// * `op` - The candidate composition.
/// * `constants` - Known constant values, for the shift amount.
///
/// # Returns
///
/// The halves, or `None` when `op` is no such composition.
#[must_use]
pub fn halves<T: Target>(
    ssa: &SsaFunction<T>,
    op: &SsaOp<T>,
    constants: &BTreeMap<SsaVarId, ConstValue<T>>,
) -> Option<Halves> {
    let (SsaOp::Or {
        dest, left, right, ..
    }
    | SsaOp::Add {
        dest, left, right, ..
    }
    | SsaOp::Xor {
        dest, left, right, ..
    }) = op
    else {
        return None;
    };
    let wide = ssa.bit_width(*dest)?;
    let half = wide.checked_div(2).filter(|half| *half > 0)?;
    let halves =
        [(*left, *right), (*right, *left)]
            .into_iter()
            .find_map(|(widened, shifted)| {
                let SsaOp::Shl { value, amount, .. } = ssa.get_definition(shifted)? else {
                    return None;
                };
                (const_amount(ssa, constants, *amount) == Some(half)).then_some(())?;
                Some(Halves {
                    low: extended(ssa, widened, true)?,
                    high: extended(ssa, *value, false)?,
                    half,
                    amount: *amount,
                    between: [widened, *value, shifted],
                })
            })?;
    let fits = |value: SsaVarId| ssa.bit_width(value).is_some_and(|bits| bits <= half);
    (fits(halves.low) && fits(halves.high)).then_some(halves)
}

impl Halves {
    /// Whether both halves are a half wide, so the composition is made of
    /// them with no extension between: the halves a double-width sum or a
    /// wide load reads.
    #[must_use]
    pub fn whole<T: Target>(&self, ssa: &SsaFunction<T>) -> bool {
        ssa.bit_width(self.low) == Some(self.half) && ssa.bit_width(self.high) == Some(self.half)
    }
}

/// The extension a composition of a value and its sign is: `(hi << w) |
/// zext(lo)` where `hi` is `lo` shifted arithmetically right by `w - 1` - the
/// high word a 32-bit target passes for an `int` promoted to `long long` - is
/// `lo` sign-extended to the composition's width.
///
/// # Arguments
///
/// * `ssa` - The function, for resolving each operand's definition.
/// * `op` - The candidate composition, as [`Doubleword::fold`] takes it.
/// * `constants` - Known constant values, for the shift amounts.
///
/// # Returns
///
/// The sign extension, defining `op`'s destination, or `None` when `op` is no
/// such composition.
#[must_use]
pub fn extension<T: Target>(
    ssa: &SsaFunction<T>,
    op: &SsaOp<T>,
    constants: &BTreeMap<SsaVarId, ConstValue<T>>,
) -> Option<SsaOp<T>> {
    let Halves {
        low, high, half, ..
    } = halves(ssa, op, constants)?;
    let dest = op.dest()?;
    if ssa.bit_width(low)? != half {
        return None;
    }
    let SsaOp::Shr {
        value: signed,
        amount,
        unsigned: false,
        ..
    } = ssa.get_definition(ssa.peeled(high))?
    else {
        return None;
    };
    let sign = ssa.peeled(*signed) == ssa.peeled(low)
        && const_amount(ssa, constants, *amount) == half.checked_sub(1);
    sign.then_some(())?;
    Some(SsaOp::IntConv {
        dest,
        operand: low,
        target: ssa.variable(dest)?.var_type().clone(),
        overflow_check: false,
        unsigned: false,
    })
}

/// Two loads of one address's adjacent words ([`word_loads`]).
struct WordLoads {
    /// The address of the lower word, where a load of both begins.
    first: SsaVarId,
    /// The space both loads read, and the permission they read it with.
    space: AccessQualifiers,
    /// The loads' results, the lower word's first.
    words: [SsaVarId; 2],
    /// The width each loads, in bits.
    bits: u32,
}

/// The loads `low` and `high` are, where both load one width from one base,
/// in one space, at adjacent words: `low` the one `byte_order` puts a value's
/// low half in.
fn word_loads<T: Target>(
    ssa: &SsaFunction<T>,
    ptr_size: PointerSize,
    byte_order: Endianness,
    low: SsaVarId,
    high: SsaVarId,
) -> Option<WordLoads> {
    let load = |value: SsaVarId| match ssa.get_definition(value)? {
        SsaOp::LoadIndirect {
            addr,
            value_type,
            access: space,
            ..
        } => Some((*addr, T::bit_width(value_type)?, *space)),
        _ => None,
    };
    let ((low_addr, half, low_space), (high_addr, high_bits, high_space)) =
        (load(low)?, load(high)?);
    if low_space != high_space || half != high_bits || half == 0 {
        return None;
    }
    let (low_base, low_offset) = address(ssa, low_addr, ptr_size)?;
    let (high_base, high_offset) = address(ssa, high_addr, ptr_size)?;
    if low_base != high_base {
        return None;
    }
    let step = i64::from(half / 8);
    let (first, words) = match byte_order {
        Endianness::Little if low_offset.checked_add(step) == Some(high_offset) => {
            (low_addr, [low, high])
        }
        Endianness::Big if high_offset.checked_add(step) == Some(low_offset) => {
            (high_addr, [high, low])
        }
        _ => return None,
    };
    Some(WordLoads {
        first,
        space: low_space,
        words,
        bits: half,
    })
}

/// The position of the instruction defining `var` in `block`, found in the
/// block rather than read off the definition site, which an edit that
/// inserted instructions earlier in the block has not moved.
fn position_in<T: Target>(ssa: &SsaFunction<T>, block: usize, var: SsaVarId) -> Option<usize> {
    ssa.block(block)?
        .instructions()
        .iter()
        .position(|instruction| instruction.op().dest() == Some(var))
}

/// The base and constant byte offset `addr` is measured as, by the address
/// model ([`AddressWalk::normalize`](crate::analysis::address::AddressWalk::normalize)): `None` for an indexed address, or one not
/// a whole number of bytes from its base.
fn address<T: Target>(
    ssa: &SsaFunction<T>,
    addr: SsaVarId,
    ptr_size: PointerSize,
) -> Option<(AddressBase, i64)> {
    let expr = AddressWalk::new(ssa, ptr_size).normalize(addr);
    if expr.index.is_some() || expr.offset_bits % 8 != 0 {
        return None;
    }
    Some((expr.base, expr.offset_bits / 8))
}

/// The positions of `loads` in `block_idx`, when both lie in it before
/// position `end` and no instruction from the first load to `end` may write
/// memory - then a load at `end` reads what they did - nor, in a block a
/// handler protects, throw ([`position_in`]).
fn unwritten<T: Target>(
    ssa: &SsaFunction<T>,
    loads: [SsaVarId; 2],
    block_idx: usize,
    end: usize,
) -> Option<[usize; 2]> {
    let instructions = ssa.block(block_idx)?.instructions();
    let (first, second) = (
        position_in(ssa, block_idx, loads[0])?,
        position_in(ssa, block_idx, loads[1])?,
    );
    if first.max(second) >= end {
        return None;
    }
    let start = first.min(second);
    let between = instructions.get(start..end)?;
    if between
        .iter()
        .any(|instruction| instruction.op().effects().writes_memory())
    {
        return None;
    }
    // The word loads themselves may throw: the wide one does where they did.
    let throws = between.iter().enumerate().any(|(offset, instruction)| {
        let at = start.saturating_add(offset);
        at != first && at != second && instruction.op().may_throw()
    });
    if throws
        && !FunctionRoots::kept(ssa)
            .exceptional_successors(block_idx)
            .is_empty()
    {
        return None;
    }
    Some([first, second])
}

/// The value `var` widens, by a zero-extension where `zero` is asked and by
/// either extension otherwise (a high half's sign bits are shifted out).
fn extended<T: Target>(ssa: &SsaFunction<T>, var: SsaVarId, zero: bool) -> Option<SsaVarId> {
    let SsaOp::IntConv {
        operand, unsigned, ..
    } = ssa.get_definition(var)?
    else {
        return None;
    };
    (*unsigned || !zero).then_some(*operand)
}

/// Whether some load or store of `ssa` accesses the `bits` at `addr`, in
/// `space`'s address space, whole: the same bytes, however aligned or hinted
/// the access is, as the memory pass names a cell. A Thumb `vstr d0` that
/// states its word alignment stores the cell two plain `ldr`s read.
fn accessed_whole<T: Target>(
    ssa: &SsaFunction<T>,
    accesses: &WholeAccesses,
    ptr_size: PointerSize,
    addr: SsaVarId,
    space: AccessQualifiers,
    bits: u32,
) -> bool {
    address(ssa, addr, ptr_size)
        .is_some_and(|cell| accesses.holds(ssa, ptr_size, cell, space.address_space, bits))
}

/// Every cell a function's loads and stores access, each with its address
/// space and the bits the access moves: whether one is accessed whole is
/// asked of each pair of halves the function stores or loads
/// ([`Doubleword::store_pair`]), so the cells are read once, on the first
/// question, and answer every question of one scan of the function as it
/// stands. The scan that holds it drops it with the rest of what it read.
#[derive(Debug, Default)]
pub struct WholeAccesses {
    /// The accesses, once read.
    accessed: OnceCell<FxHashSet<WholeAccess>>,
}

/// One load or store as [`WholeAccesses`] holds it: the cell, its address
/// space and the bits moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WholeAccess {
    /// The cell's base and byte offset.
    cell: (AddressBase, i64),
    /// The address space it is in.
    space: Option<NonZeroU16>,
    /// The bits the access moves.
    bits: u32,
}

impl WholeAccesses {
    /// No cells read yet: the first question reads them.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            accessed: OnceCell::new(),
        }
    }

    /// Whether some load or store of `ssa`, its addresses read at
    /// `ptr_size`, moves the `bits` of `cell` in `space`.
    ///
    /// Every question of one [`WholeAccesses`] names the same function, as it
    /// stands, and the same pointer width: the cells are read of the first.
    #[must_use]
    pub fn holds<T: Target>(
        &self,
        ssa: &SsaFunction<T>,
        ptr_size: PointerSize,
        cell: (AddressBase, i64),
        space: Option<NonZeroU16>,
        bits: u32,
    ) -> bool {
        self.accessed
            .get_or_init(|| {
                ssa.iter_instructions()
                    .filter_map(|(_, _, instruction)| {
                        let (addr, value_type, space) = match instruction.op() {
                            SsaOp::LoadIndirect {
                                addr,
                                value_type,
                                access: space,
                                ..
                            }
                            | SsaOp::StoreIndirect {
                                addr,
                                value_type,
                                access: space,
                                ..
                            } => (*addr, value_type, *space),
                            _ => return None,
                        };
                        Some(WholeAccess {
                            cell: address(ssa, addr, ptr_size)?,
                            space: space.address_space,
                            bits: T::bit_width(value_type)?,
                        })
                    })
                    .collect()
            })
            .contains(&WholeAccess { cell, space, bits })
    }
}

/// Every value of `var`'s sum tree at width `half` that sums others - `var`
/// itself among them - with the terms it sums, as [`terms`] flattens them.
fn sum_nodes<T: Target>(
    ssa: &SsaFunction<T>,
    var: SsaVarId,
    half: u32,
    allowance: &Allowance,
) -> Vec<(SsaVarId, Vec<Term>)> {
    let mut nodes = Vec::new();
    // A value the tree reaches again is read once: a tree sharing a sum
    // would read it on every path down to it, and code no edge reaches can
    // define a sum through itself (`a = b + c; b = a + d`), which no count of
    // the nodes found would end.
    let mut visited = VarSet::new(ssa.var_id_bound());
    let mut pending = vec![ssa.peeled(var)];
    while let Some(value) = pending.pop() {
        if !visited.insert(value) || ssa.bit_width(value) != Some(half) {
            continue;
        }
        // Past the budget the tree's further sums are not read: no partial
        // sum is found among them, which the budget says.
        if !allowance.admits(Budget::DoublewordTerms, nodes.len().saturating_add(1)) {
            break;
        }
        let Some(SsaOp::Add { left, right, .. } | SsaOp::Sub { left, right, .. }) =
            ssa.get_definition(value)
        else {
            continue;
        };
        if let Some(terms) = terms(ssa, value, half, allowance) {
            nodes.push((value, terms));
        }
        pending.push(ssa.peeled(*left));
        pending.push(ssa.peeled(*right));
    }
    nodes
}

/// Whether two lists of terms sum the same values with the same signs, in
/// whatever order.
fn same_terms(left: &[Term], right: &[Term]) -> bool {
    let key = |term: &Term| (term.value.index(), term.negative);
    let mut left: Vec<_> = left.iter().map(key).collect();
    let mut right: Vec<_> = right.iter().map(key).collect();
    left.sort_unstable();
    right.sort_unstable();
    left == right
}

/// Whether `value` is the low half of a step of a sum or difference whose
/// carry or borrow is among `terms`.
fn carried<T: Target>(ssa: &SsaFunction<T>, value: SsaVarId, terms: &[Term]) -> bool {
    match ssa.get_definition(value) {
        Some(SsaOp::Add { left, right, .. }) => {
            let addends = [ssa.peeled(*left), ssa.peeled(*right)];
            terms
                .iter()
                .any(|term| !term.negative && is_carry(ssa, term.value, value, addends))
        }
        Some(SsaOp::Sub { left, right, .. }) => {
            let (minuend, subtrahend) = (ssa.peeled(*left), ssa.peeled(*right));
            terms
                .iter()
                .any(|term| term.negative && is_borrow(ssa, term.value, minuend, subtrahend))
        }
        _ => false,
    }
}

/// The terms `var` adds and subtracts, through every addition and subtraction
/// at width `half`: `None` beyond [`Budget::DoublewordTerms`], which
/// `allowance` records. A chain of `n` steps adds about two terms per step, a
/// carry and the operand's high half, and a `-O0` accumulator summing thirty
/// calls' results is sixty of them; the budget is what stops a tree sharing
/// its subterms (`x + x` added to itself) from being read as the
/// exponentially many terms it sums.
fn terms<T: Target>(
    ssa: &SsaFunction<T>,
    var: SsaVarId,
    half: u32,
    allowance: &Allowance,
) -> Option<Vec<Term>> {
    let mut pending = vec![Term {
        value: ssa.peeled(var),
        negative: false,
    }];
    let mut terms = Vec::new();
    while let Some(term) = pending.pop() {
        let at_width = ssa.bit_width(term.value) == Some(half);
        match ssa.get_definition(term.value) {
            Some(SsaOp::Add { left, right, .. }) if at_width => {
                pending.push(Term {
                    value: ssa.peeled(*right),
                    negative: term.negative,
                });
                pending.push(Term {
                    value: ssa.peeled(*left),
                    negative: term.negative,
                });
            }
            Some(SsaOp::Sub { left, right, .. }) if at_width => {
                pending.push(Term {
                    value: ssa.peeled(*right),
                    negative: !term.negative,
                });
                pending.push(Term {
                    value: ssa.peeled(*left),
                    negative: term.negative,
                });
            }
            _ => terms.push(term),
        }
        if !allowance.admits(
            Budget::DoublewordTerms,
            terms.len().saturating_add(pending.len()),
        ) {
            return None;
        }
    }
    Some(terms)
}

/// Whether `high` is `low` shifted arithmetically right by one less than its
/// width: the high half of `low` sign-extended.
fn sign_fill<T: Target>(
    ssa: &SsaFunction<T>,
    constants: &BTreeMap<SsaVarId, ConstValue<T>>,
    low: SsaVarId,
    high: SsaVarId,
    half: u32,
) -> bool {
    matches!(
        ssa.get_definition(ssa.peeled(high)),
        Some(SsaOp::Shr { value, amount, unsigned: false, .. })
            if ssa.peeled(*value) == ssa.peeled(low)
                && half.checked_sub(1) == const_amount(ssa, constants, *amount)
    )
}

/// Whether `low` and `high` are the two halves of one value twice their
/// width: its truncation, and its truncation shifted down by the half width.
fn split<T: Target>(
    ssa: &SsaFunction<T>,
    constants: &BTreeMap<SsaVarId, ConstValue<T>>,
    low: SsaVarId,
    high: SsaVarId,
    half: u32,
) -> bool {
    let narrowed = |var: SsaVarId| match ssa.get_definition(var)? {
        SsaOp::IntConv { operand, .. } => Some(*operand),
        _ => None,
    };
    let (Some(whole), Some(shifted)) = (narrowed(low), narrowed(high)) else {
        return false;
    };
    let Some(SsaOp::Shr { value, amount, .. }) = ssa.get_definition(shifted) else {
        return false;
    };
    ssa.peeled(*value) == ssa.peeled(whole)
        && ssa.bit_width(whole) == half.checked_mul(2)
        && const_amount(ssa, constants, *amount) == Some(half)
}

/// The comparison whose zero or one `term` adds: the term itself, or the
/// boolean its zero-extension to the halves' width widens.
fn flag<T: Target>(ssa: &SsaFunction<T>, term: SsaVarId) -> SsaVarId {
    match ssa.get_definition(term) {
        Some(SsaOp::IntConv {
            operand,
            unsigned: true,
            ..
        }) => ssa.peeled(*operand),
        _ => term,
    }
}

/// Whether `term` is the carry out of `sum = addends[0] + addends[1]`: `sum <u
/// addend`, or `addend >u sum`, for either addend.
fn is_carry<T: Target>(
    ssa: &SsaFunction<T>,
    term: SsaVarId,
    sum: SsaVarId,
    addends: [SsaVarId; 2],
) -> bool {
    match ssa.get_definition(flag(ssa, term)) {
        Some(SsaOp::Clt {
            left,
            right,
            unsigned: true,
            ..
        }) => ssa.peeled(*left) == sum && addends.contains(&ssa.peeled(*right)),
        Some(SsaOp::Cgt {
            left,
            right,
            unsigned: true,
            ..
        }) => ssa.peeled(*right) == sum && addends.contains(&ssa.peeled(*left)),
        _ => false,
    }
}

/// Whether `term` is the borrow out of `minuend - subtrahend`: `minuend <u
/// subtrahend`, or `subtrahend >u minuend`.
fn is_borrow<T: Target>(
    ssa: &SsaFunction<T>,
    term: SsaVarId,
    minuend: SsaVarId,
    subtrahend: SsaVarId,
) -> bool {
    match ssa.get_definition(flag(ssa, term)) {
        Some(SsaOp::Clt {
            left,
            right,
            unsigned: true,
            ..
        }) => ssa.peeled(*left) == minuend && ssa.peeled(*right) == subtrahend,
        Some(SsaOp::Cgt {
            left,
            right,
            unsigned: true,
            ..
        }) => ssa.peeled(*left) == subtrahend && ssa.peeled(*right) == minuend,
        _ => false,
    }
}

/// A comparison of two double-width values a target computes in halves,
/// read whole ([`comparison`]).
#[derive(Debug, Clone)]
pub struct WideComparison<T: Target> {
    /// The comparison of the whole values, defining what the comparison of
    /// the high halves defined.
    pub op: SsaOp<T>,
    /// Where one side is two constants: the operand of [`Self::op`] the
    /// constant stands in for, the constant at the double width, and that
    /// width's type. A caller defines the constant and reads it there.
    pub constant: Option<(SsaVarId, ConstValue<T>, T::Type)>,
}

/// A product of two double-width values a target computes in halves
/// ([`Doubleword::product`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Product {
    /// Each operand's low half and its high half, `None` where the operand's
    /// high half is zero.
    pub operands: [(SsaVarId, Option<SsaVarId>); 2],
    /// The shift amount the composition places the high half with.
    pub amount: SsaVarId,
}

/// The relation a comparison in halves tests of its two sides
/// ([`ComparedHalves`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HalvesRelation {
    /// The sides are equal.
    Equal,
    /// The first side is at or above the second, compared signed.
    SignedAtLeast,
    /// The one value is zero: both sides name its halves, in the two orders
    /// an `or` of them may read them in.
    Zero,
}

/// The direction a double-width shift ([`Doubleword::shifted`]) moves its
/// value, and what it shifts in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftKind {
    /// `value << count`.
    Left,
    /// `value >> count`, shifting in zeros.
    LogicalRight,
    /// `value >> count`, shifting in the sign.
    ArithmeticRight,
}

/// A shift of a double-width value by a count, computed in halves
/// ([`Doubleword::shifted`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shifted {
    /// The direction.
    pub kind: ShiftKind,
    /// The shifted value's low half and high half.
    pub value: [SsaVarId; 2],
    /// The count each shift of a half reads, as it is, less the half width
    /// or taken from it.
    pub count: SsaVarId,
    /// The constant each shift of a half masks its count with, where it
    /// does: the count's bits the shifts read.
    pub mask: Option<SsaVarId>,
    /// A test of a count against the half width, for the type a truth has.
    pub guard: SsaVarId,
    /// The shift amount the composition places the high half with.
    pub amount: SsaVarId,
    /// The values the shift computes from the value's halves, the
    /// composition among them.
    pub through: Vec<SsaVarId>,
    /// The values the shift computes from the count alone.
    pub counted: Vec<SsaVarId>,
}

/// The word a shift of a double-width value counts by
/// ([`Doubleword::shift_by_word`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordCount {
    /// The word: where it is a double-width value's low half, that value.
    pub count: SsaVarId,
    /// The values the shift computes from the word alone.
    pub counted: Vec<SsaVarId>,
}

/// How a shift of a half reads the double-width shift's count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CountForm {
    /// The count itself.
    Same,
    /// The count less the half width.
    Less,
    /// The half width less the count.
    From,
}

/// One shift of a half by a count register, as a target that tests the
/// count against the half width writes it: `c < w ? value op (c & (w - 1))
/// : fill`, `c` the register or its masked bits, the fill zero or the
/// value's sign.
struct GuardedShift {
    /// The half shifted.
    value: SsaVarId,
    /// The direction.
    kind: ShiftKind,
    /// The count register.
    count: SsaVarId,
    /// The mask's value, where the count is masked.
    mask: Option<(SsaVarId, u64)>,
    /// The test of the count against the half width.
    guard: SsaVarId,
}

/// A comparison of two double-width values a target computes in halves
/// ([`Doubleword::compared`]): which halves it reads as each side's, and the
/// values it computes through, each reading the halves only for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparedHalves {
    /// What the comparison tests of the first side against the second.
    pub relation: HalvesRelation,
    /// Each side's low and high half, the first side first. An equality
    /// reads the halves of one pair against each other and the other pair
    /// against each other, which holds the same for either pairing of a low
    /// half with a high half ([`Self::pairs`]).
    pub sides: [[SsaVarId; 2]; 2],
    /// The values the comparison is computed through, its own result last:
    /// every reader of a half the comparison has.
    pub through: Vec<SsaVarId>,
}

impl ComparedHalves {
    /// Whether the comparison reads `low` and `high` as the low and the high
    /// half of one of its sides: for an equality, any half of the one pair
    /// with any half of the other.
    #[must_use]
    pub fn pairs(&self, low: SsaVarId, high: SsaVarId) -> bool {
        let [[first_low, first_high], [second_low, second_high]] = self.sides;
        match self.relation {
            HalvesRelation::SignedAtLeast | HalvesRelation::Zero => {
                [(first_low, first_high), (second_low, second_high)].contains(&(low, high))
            }
            HalvesRelation::Equal => {
                let lows = [first_low, second_low];
                let highs = [first_high, second_high];
                (lows.contains(&low) && highs.contains(&high))
                    || (highs.contains(&low) && lows.contains(&high))
            }
        }
    }
}

/// One side of a comparison in halves: a value twice a half wide, or a
/// constant of that width.
enum Whole {
    /// A value whose halves the comparison reads.
    Value(SsaVarId),
    /// The constant its halves make.
    Constant(u128),
}

/// The comparison of two double-width values `op` computes in halves, where
/// each side's halves are those of one value twice their width, or constants.
///
/// A target whose registers are half as wide as a value compares it a half at
/// a time: the borrow out of the low halves, then the high halves with the
/// borrow taken from the second's (ARM's `subs` and `sbcs`, x86's `cmp` and
/// `sbb`, RISC-V's `sltu`). Once the flags are resolved every one of them is
///
/// ```text
/// b = al <u bl
/// a < b   is   ah < bh + b
/// ```
///
/// with the high halves compared unsigned for an unsigned comparison and
/// signed for a signed one: the borrow is one exactly where the low halves
/// order `a` below `b`, so the high halves decide with it added. The identity
/// needs `bh + b` not to wrap, which holds where `bh` is zero (no addition) or
/// a constant below the largest the comparison reads. `dash`'s `number` tests
/// `n > INT_MAX` of its 64-bit `n` as `(uint32_t)(n >> 32) >= (uint32_t)n <u
/// 0x80000000` on ARM, which is `n >=u 0x80000000`.
///
/// Like the sums ([`Doubleword::fold`]), a comparison is read whole only where its halves
/// are whole already: two halves no value composes stay two halves.
///
/// # Arguments
///
/// * `ssa` - The function, for the definitions and types.
/// * `op` - The candidate: the comparison of the high halves.
/// * `constants` - Known constant values.
/// * `allowance` - The values reading where a half's bits come from may read
///   ([`Reader`]), and where that ran out.
///
/// # Returns
///
/// The whole comparison, or `None` when `op` is no comparison in halves of
/// whole values, or both sides are constants.
#[must_use]
pub fn comparison<T: Target>(
    ssa: &SsaFunction<T>,
    op: &SsaOp<T>,
    constants: &BTreeMap<SsaVarId, ConstValue<T>>,
    allowance: &Allowance,
    machine: Machine,
) -> Option<WideComparison<T>> {
    let (dest, high, carried, unsigned) = match op {
        SsaOp::Clt {
            dest,
            left,
            right,
            unsigned,
            signaling: false,
        } => (*dest, *left, *right, *unsigned),
        SsaOp::Cgt {
            dest,
            left,
            right,
            unsigned,
            signaling: false,
        } => (*dest, *right, *left, *unsigned),
        _ => return None,
    };
    let half = ssa.bit_width(high)?;
    if half == 0 || half > 64 || ssa.bit_width(carried)? != half {
        return None;
    }
    let constant = |var: SsaVarId| constants.get(&var).and_then(ConstValue::as_u64_bits);
    // The borrow as a value a half wide, and the second's high half it is
    // added to: none, or a constant the borrow cannot carry past.
    let all = BitWidth::new(half).mask();
    let largest = if unsigned { all } else { all >> 1 };
    let (borrow, second_high) = match ssa.get_definition(carried)? {
        SsaOp::IntConv {
            operand,
            unsigned: true,
            overflow_check: false,
            ..
        } => (*operand, 0),
        SsaOp::Add { left, right, .. } => {
            let extended = |var: SsaVarId| match ssa.get_definition(var)? {
                SsaOp::IntConv {
                    operand,
                    unsigned: true,
                    overflow_check: false,
                    ..
                } => Some(*operand),
                _ => None,
            };
            let (borrow, high) = [(*left, *right), (*right, *left)]
                .into_iter()
                .find_map(|(borrow, high)| Some((extended(borrow)?, constant(high)?)))?;
            (high < largest).then_some(())?;
            (borrow, high)
        }
        _ => return None,
    };
    // The borrow out of the low halves, through copies.
    let mut borrow = borrow;
    let (first_low, second_low) = loop {
        match ssa.get_definition(borrow)? {
            SsaOp::Copy { src, .. } => borrow = *src,
            SsaOp::Clt {
                left,
                right,
                unsigned: true,
                signaling: false,
                ..
            } => break (*left, *right),
            SsaOp::Cgt {
                left,
                right,
                unsigned: true,
                signaling: false,
                ..
            } => break (*right, *left),
            _ => return None,
        }
    };
    if ssa.bit_width(first_low)? != half || ssa.bit_width(second_low)? != half {
        return None;
    }
    // Each side whole: its halves a value's, or constants.
    let whole = |high: Option<SsaVarId>, high_bits: Option<u64>, low: SsaVarId| {
        let high_bits = high_bits.or_else(|| high.and_then(constant));
        match (high_bits, constant(low)) {
            (Some(high), Some(low)) => Some(Whole::Constant(
                (u128::from(high) << half) | u128::from(low),
            )),
            (None, None) => {
                let reader = Reader::new(ssa, constants, allowance, machine);
                let (value, at_high) = reader.copied_field(high?)?;
                let (low_value, at_low) = reader.copied_field(low)?;
                (value == low_value
                    && at_high == half
                    && at_low == 0
                    && ssa.bit_width(value) == Some(half.checked_mul(2)?))
                .then_some(Whole::Value(value))
            }
            _ => None,
        }
    };
    let first = whole(Some(high), None, first_low)?;
    let second = whole(None, Some(second_high), second_low)?;
    let wide_type = |value: SsaVarId| ssa.variable(value).map(|var| var.var_type().clone());
    let wide_constant = |value: u128, ty: &T::Type| {
        let bytes = usize::try_from(half.checked_mul(2)? / 8).ok()?;
        ConstValue::from_typed_bytes(value.to_le_bytes().get(..bytes)?, ty, Endianness::Little)
    };
    // A constant stands in the place of the operand the high comparison read
    // on its side, which the comparison no longer reads.
    let (left, right, constant) = match (first, second) {
        (Whole::Value(first), Whole::Value(second)) => (first, second, None),
        (Whole::Value(first), Whole::Constant(value)) => {
            let ty = wide_type(first)?;
            (
                first,
                carried,
                Some((carried, wide_constant(value, &ty)?, ty)),
            )
        }
        (Whole::Constant(value), Whole::Value(second)) => {
            let ty = wide_type(second)?;
            (high, second, Some((high, wide_constant(value, &ty)?, ty)))
        }
        (Whole::Constant(_), Whole::Constant(_)) => return None,
    };
    Some(WideComparison {
        op: SsaOp::Clt {
            dest,
            left,
            right,
            unsigned,
            signaling: false,
        },
        constant,
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU8;

    use super::*;
    use crate::{
        analysis::budget::WorkBudget,
        ir::{
            SsaBlock, SsaBlockBuilder, SsaDefSpec, SsaFunctionBuilder, SsaInstruction,
            variable::{DefSite, VariableOrigin},
        },
        testing::{MACHINE, MockTarget, MockType},
    };

    /// **The cells a function accesses are read on the first question, each
    /// at the widths it is accessed.** A word stored through a pointer and a
    /// doubleword loaded through it: the cell is accessed at 32 and 64 bits
    /// and at no other width. Every later question is answered from that
    /// reading: one naming a function with no accesses at all still finds
    /// the cells of the first, which a reading per question would not.
    #[test]
    fn the_cells_a_function_accesses_are_read_on_the_first_question() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
        let mut pointer = None;
        builder
            .in_block(0, |block| {
                let at = block.load_arg(SsaDefSpec::tmp(MockType::Ptr), 0)?;
                let word = block.load_arg(SsaDefSpec::tmp(MockType::U32), 1)?;
                block.store_indirect(at, word, MockType::U32)?;
                let both =
                    block.load_indirect(SsaDefSpec::tmp(MockType::U64), at, MockType::U64)?;
                pointer = Some(at);
                block.ret(Some(both))?;
                Ok(())
            })
            .expect("build block");
        let ssa = builder.finish().expect("finish");
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |block| {
                block.ret(None)?;
                Ok(())
            })
            .expect("build block");
        let empty = builder.finish().expect("finish");
        let ptr_size = MACHINE.ptr_size;
        let cell = address(&ssa, pointer.expect("the pointer"), ptr_size).expect("a cell");
        let accesses = WholeAccesses::new();
        assert!(
            accesses.holds(&ssa, ptr_size, cell, None, 32),
            "the stored word"
        );
        assert!(
            accesses.holds(&ssa, ptr_size, cell, None, 64),
            "the loaded doubleword"
        );
        assert!(
            !accesses.holds(&ssa, ptr_size, cell, None, 16),
            "no halfword"
        );
        assert!(
            accesses.holds(&empty, ptr_size, cell, None, 32),
            "read once, on the first question"
        );
        assert!(
            !WholeAccesses::new().holds(&empty, ptr_size, cell, None, 32),
            "the control: read of the empty function, nothing is accessed"
        );
    }

    /// **A sum in halves is read through only while the budget lasts.** `low =
    /// al + bl` and `high = ah + bh + (low <u al)`: with the sums its pairs of
    /// halves are read as to spend, `high` fits `low` as the high half of
    /// their sum; with none it fits as nothing, and the budget says so.
    #[test]
    fn a_sum_in_halves_is_read_through_only_while_the_budget_lasts() {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(4, 0);
        let mut halves = None;
        builder
            .in_block(0, |block| {
                let u32d = || SsaDefSpec::tmp(MockType::U32);
                let al = block.load_arg(u32d(), 0)?;
                let ah = block.load_arg(u32d(), 1)?;
                let bl = block.load_arg(u32d(), 2)?;
                let bh = block.load_arg(u32d(), 3)?;
                let low = block.add(u32d(), al, bl)?;
                let carry = block.clt(SsaDefSpec::tmp(MockType::I1), low, al, true)?;
                let carry = block.conv(u32d(), carry, MockType::U32, false, true)?;
                let partial = block.add(u32d(), ah, bh)?;
                let high = block.add(u32d(), partial, carry)?;
                halves = Some((low, high));
                block.ret(Some(high))?;
                Ok(())
            })
            .expect("build block");
        let ssa = builder.finish().expect("finish");
        let (low, high) = halves.expect("halves");
        let constants = BTreeMap::new();
        let fits = |sums: usize| {
            let allowance =
                Allowance::new(WorkBudget::DEFAULT.with_limit(Budget::DoublewordSums, sums));
            let fits = Fitting::new(&Doubleword::new(
                &ssa,
                &constants,
                MACHINE,
                &allowance,
                &WholeAccesses::default(),
            ))
            .fits(low, high);
            (fits, allowance.exhausted())
        };
        assert_eq!(fits(8), (true, vec![]));
        let (fits, exhausted) = fits(0);
        assert!(!fits);
        assert!(
            matches!(exhausted.as_slice(), [refused] if refused.budget == Budget::DoublewordSums),
            "{exhausted:?}"
        );
    }

    /// **Two words are one value's halves where a composition of them
    /// reduces.** A 32-bit target passes a `double` it keeps in memory as its
    /// two words, loaded from `p` and `p + 4`: one value on a little-endian
    /// target where the function stores the cell whole as well, not on a
    /// big-endian one, not with a store between the first load and the
    /// reader, not where a word is read apart as well, and not where nothing
    /// accesses the cell whole (`main`'s `argc` and `argv`). The
    /// two halves of one wider value, `(u32)x` and `(u32)(x >> 32)`, and a
    /// value with its sign above it, `lo` and `lo >> 31`, are one value; two
    /// unrelated words are not.
    #[test]
    fn two_words_are_one_value_where_a_composition_of_them_reduces() {
        // `(stored, shared, whole)`: a store before the reader, the low word
        // read apart, the cell stored whole after the reader; answers for
        // little- and big-endian targets.
        let loaded = |stored: bool, shared: bool, whole: bool| -> [bool; 2] {
            let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
            let mut halves = None;
            builder
                .in_block(0, |block| {
                    let pointer = block.load_arg(SsaDefSpec::tmp(MockType::Ptr), 0)?;
                    let word = |block: &mut SsaBlockBuilder<'_, MockTarget>, offset| {
                        let addr = block.emit_def(SsaDefSpec::tmp(MockType::Ptr), |dest| {
                            SsaOp::PtrAdd {
                                dest,
                                base: pointer,
                                index: None,
                                stride: 0,
                                offset,
                                result_type: MockType::Ptr,
                            }
                        })?;
                        block.emit_def(SsaDefSpec::tmp(MockType::U32), |dest| SsaOp::LoadIndirect {
                            dest,
                            addr,
                            value_type: MockType::U32,
                            access: AccessQualifiers::FLAT,
                        })
                    };
                    let lo = word(block, 0)?;
                    let hi = word(block, 4)?;
                    if shared {
                        block.add(SsaDefSpec::tmp(MockType::U32), lo, lo)?;
                    }
                    if stored {
                        block.emit_no_defs(SsaOp::StoreIndirect {
                            addr: pointer,
                            value: lo,
                            value_type: MockType::U32,
                            access: AccessQualifiers::FLAT,
                        })?;
                    }
                    // The reader taking the two as one value, as a call takes
                    // its arguments.
                    let reader = block.add(SsaDefSpec::tmp(MockType::U32), lo, hi)?;
                    if whole {
                        // Stated word-aligned, as a Thumb `vstr` is: the
                        // same cell the plain word loads read.
                        let value = block.const_i64(SsaDefSpec::tmp(MockType::U64), 0)?;
                        block.emit_no_defs(SsaOp::StoreIndirect {
                            addr: pointer,
                            value,
                            value_type: MockType::U64,
                            access: AccessQualifiers::FLAT
                                .with_alignment(NonZeroU8::new(4).expect("four")),
                        })?;
                    }
                    halves = Some(([lo, hi], reader));
                    block.ret(None)
                })
                .expect("build block");
            let ssa = builder.finish().expect("finish");
            let (halves, reader) = halves.expect("halves");
            let at = ssa
                .block(0)
                .and_then(|block| {
                    block
                        .instructions()
                        .iter()
                        .position(|instruction| instruction.op().dest() == Some(reader))
                })
                .map(|position| (0, position))
                .expect("the reader");
            let uses = ssa.count_uses();
            [Endianness::Little, Endianness::Big].map(|order| {
                let machine = Machine {
                    byte_order: Some(order),
                    ..MACHINE
                };
                Doubleword::new(
                    &ssa,
                    &BTreeMap::new(),
                    machine,
                    &Allowance::new(WorkBudget::DEFAULT),
                    &WholeAccesses::default(),
                )
                .one_value(&uses, halves, 32, at)
            })
        };
        assert_eq!(
            loaded(false, false, true),
            [true, false],
            "adjacent words of a cell accessed whole"
        );
        assert_eq!(
            loaded(false, false, false),
            [false, false],
            "adjacent words of nothing accessed whole"
        );
        assert_eq!(loaded(true, false, true), [false, false], "a store between");
        assert_eq!(
            loaded(false, true, true),
            [false, false],
            "a word read apart"
        );

        // The halves of one 64-bit argument, of the low word with its sign,
        // and two unrelated arguments.
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
        let mut cases = None;
        builder
            .in_block(0, |block| {
                let u32d = || SsaDefSpec::tmp(MockType::U32);
                let x = block.load_arg(SsaDefSpec::tmp(MockType::U64), 0)?;
                let other = block.load_arg(u32d(), 1)?;
                let thirty_two =
                    block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(32))?;
                let low = block.conv(u32d(), x, MockType::U32, false, true)?;
                let shifted = block.shr(SsaDefSpec::tmp(MockType::U64), x, thirty_two, true)?;
                let high = block.conv(u32d(), shifted, MockType::U32, false, true)?;
                let thirty_one =
                    block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(31))?;
                let sign = block.shr(u32d(), other, thirty_one, false)?;
                cases = Some(([low, high], [other, sign], [low, other]));
                block.ret(None)
            })
            .expect("build block");
        let ssa = builder.finish().expect("finish");
        let (split, signed, apart) = cases.expect("cases");
        let constants = ssa.find_constants();
        let uses = ssa.count_uses();
        let machine = Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        };
        let one = |halves| {
            Doubleword::new(
                &ssa,
                &constants,
                machine,
                &Allowance::new(WorkBudget::DEFAULT),
                &WholeAccesses::default(),
            )
            .one_value(&uses, halves, 32, (0, 0))
        };
        assert!(one(split), "the halves of one wider value");
        assert!(one(signed), "a value with its sign above it");
        assert!(!one(apart), "two unrelated words");
    }

    /// **A sum defined through itself is read once.** Code no edge reaches
    /// can sum a value into its own definition without a phi: `a = b + c; b =
    /// a + d`. Neither is a tree of terms (each flattens without end), so no
    /// node is ever found, and no count of the nodes found ends the walk. Read
    /// once per value, it ends with none.
    #[test]
    fn a_sum_defined_through_itself_is_read_once() {
        let mut ssa = SsaFunction::<MockTarget>::with_capacity(2, 0, 1, 4);
        let defined = |ssa: &mut SsaFunction<MockTarget>, at: usize| {
            ssa.create_variable(
                VariableOrigin::Local(u16::try_from(at).unwrap_or(0)),
                0,
                DefSite::instruction(0, at),
                MockType::U32,
            )
        };
        let c = defined(&mut ssa, 0);
        let d = defined(&mut ssa, 1);
        let a = defined(&mut ssa, 2);
        let b = defined(&mut ssa, 3);
        let mut block = SsaBlock::with_capacity(0, 0, 4);
        for (dest, arg_index) in [(c, 0), (d, 1)] {
            block.add_instruction(SsaInstruction::new((), SsaOp::LoadArg { dest, arg_index }));
        }
        for (dest, left, right) in [(a, b, c), (b, a, d)] {
            block.add_instruction(SsaInstruction::new(
                (),
                SsaOp::Add {
                    dest,
                    left,
                    right,
                    flags: None,
                },
            ));
        }
        ssa.add_block(block);
        ssa.recompute_uses();

        assert!(sum_nodes(&ssa, a, 32, &Allowance::new(WorkBudget::DEFAULT)).is_empty());
    }
}

//! Applying the simplifications a round found: each candidate rewrites its
//! instruction, those that insert instructions from the bottom of each block
//! up.

use std::{cmp::Reverse, collections::BTreeSet};

use crate::{
    Result,
    analysis::{
        cfg::SsaCfg,
        convert::NarrowValue,
        distribute::Factoring,
        doubleword,
        doubleword::{
            Bitwise, DoublewordFold, HalvesRelation, Product, Regrouping, ShiftKind, Shifted,
            StorePair, Term, WideLoad,
        },
        exceptions::EhDominance,
    },
    events::EventKind,
    facts::Substitution,
    ir::{
        function::{Restating, SsaEditOptions, SsaEditor, SsaFunction},
        integer::BitWidth,
        ops::SsaOp,
        value::ConstValue,
        variable::SsaVarId,
    },
    passes::algebraic::{ShiftedPart, Simplification, SimplificationCandidate},
    scheduling::PassEnv,
    target::Target,
};

/// Rewrite every candidate in a single edit scope and report each change.
///
/// Opens one [`SsaEditOptions`] edit and, for each candidate, materialises its
/// [`Simplification`] into a concrete op - `Const`, `Copy`, or the pre-built
/// rewritten op - and replaces the instruction in place. One
/// [`EventKind::ConstantFolded`] event carrying the candidate's identity
/// description is pushed per rewrite.
///
/// An edit the verifier refuses is undone and recorded declined, and the
/// function reports no change.
///
/// # Arguments
///
/// * `ssa` - The SSA function to rewrite in place.
/// * `candidates` - Simplifications gathered by [`find_candidates`](crate::passes::algebraic::find_candidates).
/// * `env` - The pass environment: where events are recorded, naming the method.
///
/// # Returns
///
/// `true` if any operation was rewritten (or the edit failed, per above), else `false`.
pub fn apply_simplifications<T>(
    ssa: &mut SsaFunction<T>,
    candidates: Vec<SimplificationCandidate<T>>,
    env: &PassEnv<'_, T>,
) -> bool
where
    T: Target,
{
    let mut changed = false;
    // Every other rewrite keeps the value its destination holds, so rewrites
    // of one round compose in any order. A fold that redefines what it reads
    // ([`SimplificationCandidate::also`]) does not: it gives those values new
    // ones, and its own result reads them through the readers it matched -
    // `trunc32(a ^ b) + (trunc32(a & b) << 1)` makes `a ^ b` the sum and the
    // result its truncation. A rewrite of one of those readers in the same
    // round - the truncation narrowed to `trunc32(a) ^ trunc32(b)` - would
    // leave the result reading the old value. So the values it redefines and
    // their readers are its for the round, and a rewrite of any of them waits
    // for the next.
    let redefined: BTreeSet<SsaVarId> = candidates
        .iter()
        .flat_map(|candidate| candidate.also.iter().map(|(var, _)| *var))
        .collect();
    let candidates: Vec<SimplificationCandidate<T>> = if redefined.is_empty() {
        candidates
    } else {
        let mut claimed = redefined.clone();
        for block in ssa.blocks() {
            for instruction in block.instructions() {
                let op = instruction.op();
                if op.uses().iter().any(|used| redefined.contains(used)) {
                    claimed.extend(op.dest());
                }
            }
        }
        candidates
            .into_iter()
            .filter(|candidate| !candidate.also.is_empty() || !claimed.contains(&candidate.dest))
            .collect()
    };
    // A fold of several results, a narrowing that defines narrow constants
    // and a shifted part's steps insert instructions, which moves every later
    // one in their block; the other candidates name their instruction by
    // position, so these go last, from the bottom of each block up.
    let (mut inserting, candidates): (Vec<_>, Vec<_>) =
        candidates.into_iter().partition(|candidate| {
            matches!(
                candidate.simplification,
                Simplification::Results(_)
                    | Simplification::Narrowed(..)
                    | Simplification::Doubleword { .. }
                    | Simplification::Bitwise(_)
                    | Simplification::Compared { .. }
                    | Simplification::Product(_)
                    | Simplification::Shifted(_)
                    | Simplification::Regrouped(_)
                    | Simplification::StorePair(_)
                    | Simplification::Factored(_)
                    | Simplification::ShiftedPart(_)
            )
        });
    inserting.sort_by_key(|candidate| Reverse((candidate.block_idx, candidate.instr_idx)));
    // Which readers of a half a sum built in its place reaches. The edits
    // below insert and rewrite values but no terminator, so the tree stays
    // the function's.
    let dominance = inserting
        .iter()
        .any(|candidate| {
            matches!(
                candidate.simplification,
                Simplification::Doubleword {
                    read_apart: true,
                    ..
                }
            )
        })
        .then(|| EhDominance::of(&SsaCfg::from_ssa(ssa)));
    let result = env.edit(ssa, SsaEditOptions::new(), |editor| {
        for candidate in candidates.into_iter().chain(inserting) {
            let description = candidate.description;
            if let Some(location) = candidate.apply(editor, dominance.as_ref())? {
                changed = true;
                env.record(EventKind::ConstantFolded)
                    .location(location)
                    .message(description.to_string());
            }
        }
        Ok(())
    });

    if let Err(error) = result {
        env.declined("algebraic simplifications", &error);
        return false;
    }

    changed
}

/// Has every reader of `fold`'s halves that the sum `wide` dominates read that
/// half of the sum instead: the low half its truncation, the high half its
/// truncation shifted down by the half width, defined by `rows`, just after
/// the sum.
///
/// The halves are one double-width value's, so either is that value's part
/// wherever the value is known; read apart, their own arithmetic, the carries
/// included, would stay for a reader the sum already answers.
fn reread_halves<T: Target>(
    editor: &mut SsaEditor<'_, T>,
    mut rows: Restating<T>,
    wide: SsaVarId,
    fold: &DoublewordFold,
    dominance: Option<&EhDominance>,
) -> Result<()> {
    let [low, high] = fold.halves;
    let type_of = |editor: &SsaEditor<'_, T>, var: SsaVarId| {
        editor
            .function()
            .variable(var)
            .map(|variable| variable.var_type().clone())
    };
    let (Some(low_type), Some(high_type), Some(wide_type)) = (
        type_of(editor, low),
        type_of(editor, high),
        type_of(editor, wide),
    ) else {
        return Ok(());
    };
    let narrow = |operand: SsaVarId, target: T::Type| {
        move |dest: SsaVarId| SsaOp::IntConv {
            dest,
            operand,
            target: target.clone(),
            overflow_check: false,
            unsigned: true,
        }
    };
    let lower = rows.define(editor, &low_type, narrow(wide, low_type.clone()))?;
    let amount = fold.amount;
    let shifted = rows.define(editor, &wide_type, |dest| SsaOp::Shr {
        dest,
        value: wide,
        amount,
        unsigned: true,
        flags: None,
    })?;
    let upper = rows.define(editor, &high_type, narrow(shifted, high_type.clone()))?;
    editor.replace_uses_checked_with(low, lower, dominance, Substitution::Algebraic);
    editor.replace_uses_checked_with(high, upper, dominance, Substitution::Algebraic);
    Ok(())
}

/// Composes a value of type `wide` from a `low` and a `high` half by `rows`,
/// which move past what it defines: the low half
/// zero-extended, or-ed with the high half's terms summed at the half width,
/// zero-extended and shifted up by `amount`; the low half alone where the high
/// one is zero, the high half alone where there is no low one, and `None`
/// where neither is.
fn compose_halves<T: Target>(
    editor: &mut SsaEditor<'_, T>,
    rows: &mut Restating<T>,
    wide: &T::Type,
    low: Option<SsaVarId>,
    high: &[Term],
    amount: SsaVarId,
) -> Result<Option<SsaVarId>> {
    let extend = |operand: SsaVarId| {
        move |dest: SsaVarId| SsaOp::IntConv {
            dest,
            operand,
            target: wide.clone(),
            overflow_check: false,
            unsigned: true,
        }
    };
    // A half is an integer half the composition's width, whatever types the
    // values it is computed from were given.
    let half = T::bit_width(wide)
        .and_then(|bits| bits.checked_div(2))
        .and_then(|bits| T::integer_type(bits, false));
    let lower = match low {
        None => None,
        Some(low) => {
            // A low half of no stated width is read at the half width, as the
            // half-wide arithmetic that made it a half reads it: its zero
            // extension then states which bits of the composition it holds.
            let low = match &half {
                Some(half) if editor.function().bit_width(low).is_none() => {
                    rows.define(editor, half, |dest| SsaOp::IntConv {
                        dest,
                        operand: low,
                        target: half.clone(),
                        overflow_check: false,
                        unsigned: true,
                    })?
                }
                _ => low,
            };
            Some(rows.define(editor, wide, extend(low))?)
        }
    };
    let Some(half) = half else {
        return Ok(lower);
    };
    // The high half's terms, summed at the half width: a high half that is a
    // single added term is that term.
    let mut summed: Option<SsaVarId> = None;
    for term in high {
        summed = Some(match summed {
            None if !term.negative => term.value,
            None => rows.define(editor, &half, |dest| SsaOp::Neg {
                dest,
                operand: term.value,
                flags: None,
            })?,
            Some(sum) if term.negative => rows.define(editor, &half, |dest| SsaOp::Sub {
                dest,
                left: sum,
                right: term.value,
                flags: None,
            })?,
            Some(sum) => rows.define(editor, &half, |dest| SsaOp::Add {
                dest,
                left: sum,
                right: term.value,
                flags: None,
            })?,
        });
    }
    let Some(summed) = summed else {
        return Ok(lower);
    };
    let upper = rows.define(editor, wide, extend(summed))?;
    let shifted = rows.define(editor, wide, |dest| SsaOp::Shl {
        dest,
        value: upper,
        amount,
        flags: None,
    })?;
    let Some(lower) = lower else {
        return Ok(Some(shifted));
    };
    rows.define(editor, wide, |dest| SsaOp::Or {
        dest,
        left: shifted,
        right: lower,
        flags: None,
    })
    .map(Some)
}

impl<T: Target> SimplificationCandidate<T> {
    /// Applies the candidate through `editor`: the position of the
    /// instruction it leaves rewritten, which its event names, or `None`
    /// where the function no longer has what the candidate found.
    /// `dominance` is the function's dominance ([`EhDominance`]), where a double-width sum
    /// read apart needs it.
    pub fn apply(
        self,
        editor: &mut SsaEditor<'_, T>,
        dominance: Option<&EhDominance>,
    ) -> Result<Option<usize>> {
        let Self {
            block_idx,
            instr_idx,
            dest,
            simplification,
            also,
            ..
        } = self;
        let mut rewrite = Rewrite {
            editor,
            block: block_idx,
            instr: instr_idx,
        };
        match simplification {
            Simplification::Results(results) => rewrite.results(results),
            Simplification::Factored(factoring) => rewrite.factored(dest, factoring),
            Simplification::WideLoad(wide) => rewrite.wide_load(dest, *wide),
            Simplification::Doubleword { fold, read_apart } => {
                rewrite.doubleword(dest, dominance, fold, read_apart)
            }
            Simplification::Bitwise(bitwise) => rewrite.bitwise(dest, bitwise),
            Simplification::Product(product) => rewrite.product(dest, product),
            Simplification::Shifted(shifted) => rewrite.shifted(dest, shifted),
            Simplification::Compared { relation, values } => {
                rewrite.compared(dest, relation, values)
            }
            Simplification::Regrouped(regrouping) => rewrite.regrouped(dest, *regrouping),
            Simplification::StorePair(pair) => rewrite.store_pair(pair),
            Simplification::ShiftedPart(part) => rewrite.shifted_part(dest, part),
            Simplification::Narrowed(op, inserted, narrow_type) => {
                rewrite.narrowed(*op, inserted, narrow_type)
            }
            other => rewrite.replaced(dest, other, also),
        }
    }
}

/// One candidate's rewrite: the editor it goes through and the instruction it
/// rewrites, the position every applier starts from.
struct Rewrite<'e, 's, T: Target> {
    /// The checked editor the rewrite goes through.
    editor: &'e mut SsaEditor<'s, T>,
    /// The block of the instruction rewritten.
    block: usize,
    /// The instruction's position in its block.
    instr: usize,
}

impl<T: Target> Rewrite<'_, '_, T> {
    /// Rows doing part of the rewritten instruction's work, the first placed
    /// at position `at` of its block.
    fn rows(&self, at: usize) -> Restating<T> {
        Restating::of(self.editor.function(), (self.block, self.instr), at)
    }

    /// Places the constants of every result an operation defines: the first in its place, the rest after it.
    /// ([`Simplification::Results`])
    fn results(&mut self, results: Vec<SsaOp<T>>) -> Result<Option<usize>> {
        let mut results = results.into_iter();
        self.editor.replace_instruction_op(
            self.block,
            self.instr,
            results.next().unwrap_or(SsaOp::Nop),
        )?;
        let mut rows = self.rows(self.instr.saturating_add(1));
        for result in results {
            rows.insert(self.editor, result)?;
        }
        Ok(Some(self.instr))
    }

    /// Takes a shared operand out of a join: the masks joined first, then the operand under them.
    /// ([`Simplification::Factored`])
    fn factored(&mut self, dest: SsaVarId, factoring: Factoring) -> Result<Option<usize>> {
        let Some(ty) = self
            .editor
            .function()
            .variable(dest)
            .map(|variable| variable.var_type().clone())
        else {
            return Ok(None);
        };
        let mut rows = self.rows(self.instr);
        let joined = rows.define(self.editor, &ty, |joined| {
            factoring.outer.op(joined, factoring.left, factoring.right)
        })?;
        let at = rows.at();
        self.editor.replace_instruction_op(
            self.block,
            at,
            factoring.inner.op(dest, factoring.shared, joined),
        )?;
        Ok(Some(at))
    }

    /// Loads two adjacent words as one, where no word load also writes a slot the function reads as storage.
    /// ([`Simplification::WideLoad`])
    fn wide_load(&mut self, dest: SsaVarId, wide: WideLoad<T>) -> Result<Option<usize>> {
        let WideLoad {
            load,
            loads,
            words: [start, rest],
        } = wide;
        // A word load into a version of a slot the function reads as
        // storage also writes that slot; the fold would drop the write.
        let slots = self.editor.function().storage_slots();
        let writes_slot = loads.iter().any(|&position| {
            self.editor
                .function()
                .block(self.block)
                .and_then(|block| block.instruction(position))
                .is_some_and(|instr| slots.written_by(self.editor.function(), instr.op()))
        });
        if writes_slot {
            return Ok(None);
        }
        self.editor
            .replace_instruction_op(self.block, self.instr, load)?;
        // The one load reads the value where its first word load
        // read, which is where the value is kept.
        self.editor.note_whole(dest, start, Some(rest));
        for position in loads {
            self.editor.nop_instruction(self.block, position)?;
        }
        Ok(Some(self.instr))
    }

    /// Computes a double-width sum built in halves at its width, and has the readers of its halves read the sum where it reaches them.
    /// ([`Simplification::Doubleword`])
    fn doubleword(
        &mut self,
        dest: SsaVarId,
        dominance: Option<&EhDominance>,
        fold: DoublewordFold,
        read_apart: bool,
    ) -> Result<Option<usize>> {
        let Some(wide) = self
            .editor
            .function()
            .variable(dest)
            .map(|variable| variable.var_type().clone())
        else {
            return Ok(None);
        };
        let mut rows = self.rows(self.instr);
        let mut sum: Option<SsaVarId> = None;
        let last = fold.operands.len().saturating_sub(1);
        for (position, operand) in fold.operands.iter().enumerate() {
            let Some(composed) = compose_halves(
                self.editor,
                &mut rows,
                &wide,
                Some(operand.low),
                &operand.high,
                fold.amount,
            )?
            else {
                return Ok(None);
            };
            // An operand read from where it was kept - a `long long`
            // reloaded from its two words - is kept there whole.
            if let [
                doubleword::Term {
                    value: high,
                    negative: false,
                },
            ] = operand.high.as_slice()
                && let Some([start, rest]) = fold.in_memory_order(operand.low, *high)
            {
                self.editor.note_whole(composed, start, Some(rest));
            }
            let Some(left) = sum else {
                sum = Some(composed);
                continue;
            };
            let op = |dest: SsaVarId| {
                if operand.negative {
                    SsaOp::Sub {
                        dest,
                        left,
                        right: composed,
                        flags: None,
                    }
                } else {
                    SsaOp::Add {
                        dest,
                        left,
                        right: composed,
                        flags: None,
                    }
                }
            };
            let summed = if position == last {
                self.editor
                    .replace_instruction_op(self.block, rows.at(), op(dest))?;
                dest
            } else {
                let partial = rows.define(self.editor, &wide, op)?;
                sum = Some(partial);
                partial
            };
            // Each sum along the way is kept where its halves were: a
            // `long long` accumulated in registers and spilled to its
            // slot across a call.
            if let Some((low, Some(high))) =
                fold.partial_halves.get(position.saturating_sub(1)).copied()
                && let Some([start, rest]) = fold.in_memory_order(low, high)
            {
                self.editor.note_whole(summed, start, Some(rest));
            }
        }
        let at = rows.at();
        if read_apart {
            reread_halves(
                self.editor,
                rows.moved_to(at.saturating_add(1)),
                dest,
                &fold,
                dominance,
            )?;
        }
        Ok(Some(at))
    }

    /// Applies a double-width bitwise operation built in halves to the values
    /// its halves compose. ([`Simplification::Bitwise`])
    fn bitwise(&mut self, dest: SsaVarId, bitwise: Bitwise) -> Result<Option<usize>> {
        let Some(wide) = self
            .editor
            .function()
            .variable(dest)
            .map(|variable| variable.var_type().clone())
        else {
            return Ok(None);
        };
        let mut rows = self.rows(self.instr);
        let mut composed = [dest; 2];
        for (slot, [low, high]) in composed.iter_mut().zip(bitwise.operands) {
            let high = [Term {
                value: high,
                negative: false,
            }];
            let Some(value) = compose_halves(
                self.editor,
                &mut rows,
                &wide,
                Some(low),
                &high,
                bitwise.amount,
            )?
            else {
                return Ok(None);
            };
            *slot = value;
        }
        let [left, right] = composed;
        let at = rows.at();
        self.editor.replace_instruction_op(
            self.block,
            at,
            bitwise.kind.op(dest, left, right, false, None),
        )?;
        Ok(Some(at))
    }

    /// Multiplies the values a product built in halves reads the halves of.
    /// ([`Simplification::Product`])
    fn product(&mut self, dest: SsaVarId, product: Product) -> Result<Option<usize>> {
        let Some(wide) = self
            .editor
            .function()
            .variable(dest)
            .map(|variable| variable.var_type().clone())
        else {
            return Ok(None);
        };
        let mut rows = self.rows(self.instr);
        let mut composed = [dest; 2];
        for (slot, (low, high)) in composed.iter_mut().zip(product.operands) {
            let high: Vec<Term> = high
                .into_iter()
                .map(|value| Term {
                    value,
                    negative: false,
                })
                .collect();
            let Some(value) = compose_halves(
                self.editor,
                &mut rows,
                &wide,
                Some(low),
                &high,
                product.amount,
            )?
            else {
                return Ok(None);
            };
            *slot = value;
        }
        let [left, right] = composed;
        let at = rows.at();
        self.editor.replace_instruction_op(
            self.block,
            at,
            SsaOp::Mul {
                dest,
                left,
                right,
                flags: None,
            },
        )?;
        Ok(Some(at))
    }

    /// Shifts the value a shift in halves moves by the count's bits its
    /// shifts read, where they stay below the double width, and selects zero
    /// past it. ([`Simplification::Shifted`])
    fn shifted(&mut self, dest: SsaVarId, shifted: Shifted) -> Result<Option<usize>> {
        let function = self.editor.function();
        let type_of = |var: SsaVarId| {
            function
                .variable(var)
                .map(|variable| variable.var_type().clone())
        };
        let (Some(wide), Some(truth)) = (type_of(dest), type_of(shifted.guard)) else {
            return Ok(None);
        };
        let constant = |ty: &T::Type, value: u32| {
            T::bit_width(ty).and_then(|bits| ConstValue::integer(bits, false, i64::from(value)))
        };
        let Some(width) = T::bit_width(&wide) else {
            return Ok(None);
        };
        // A count of no stated width is read at the half width, as the
        // shifts of the halves read it.
        let Some(counter) = type_of(shifted.count)
            .filter(|ty| T::bit_width(ty).is_some())
            .or_else(|| T::integer_type(width.checked_div(2)?, false))
        else {
            return Ok(None);
        };
        let (Some(reach), Some(low_bits), Some(zero)) = (
            constant(&counter, width),
            constant(&counter, width.saturating_sub(1)),
            constant(&wide, 0),
        ) else {
            return Ok(None);
        };
        let unsigned = match shifted.kind {
            ShiftKind::Left => None,
            ShiftKind::LogicalRight => Some(true),
            ShiftKind::ArithmeticRight => return Ok(None),
        };
        let [low, high] = shifted.value;
        let mut rows = self.rows(self.instr);
        let Some(value) = compose_halves(
            self.editor,
            &mut rows,
            &wide,
            Some(low),
            &[Term {
                value: high,
                negative: false,
            }],
            shifted.amount,
        )?
        else {
            return Ok(None);
        };
        let count = match shifted.mask {
            Some(mask) => rows.define(self.editor, &counter, |dest| SsaOp::And {
                dest,
                left: shifted.count,
                right: mask,
                flags: None,
            })?,
            None => shifted.count,
        };
        let reach = rows.define(self.editor, &counter, |dest| SsaOp::Const {
            dest,
            value: reach,
        })?;
        let inside = rows.define(self.editor, &truth, |dest| SsaOp::Clt {
            dest,
            left: count,
            right: reach,
            unsigned: true,
            signaling: false,
        })?;
        let low_bits = rows.define(self.editor, &counter, |dest| SsaOp::Const {
            dest,
            value: low_bits,
        })?;
        let amount = rows.define(self.editor, &counter, |dest| SsaOp::And {
            dest,
            left: count,
            right: low_bits,
            flags: None,
        })?;
        let moved = rows.define(self.editor, &wide, |dest| match unsigned {
            None => SsaOp::Shl {
                dest,
                value,
                amount,
                flags: None,
            },
            Some(unsigned) => SsaOp::Shr {
                dest,
                value,
                amount,
                unsigned,
                flags: None,
            },
        })?;
        let zero = rows.define(self.editor, &wide, |dest| SsaOp::Const {
            dest,
            value: zero,
        })?;
        let at = rows.at();
        self.editor.replace_instruction_op(
            self.block,
            at,
            SsaOp::Select {
                dest,
                condition: inside,
                true_val: moved,
                false_val: zero,
            },
        )?;
        Ok(Some(at))
    }

    /// Compares the values the sides of a comparison in halves are: their
    /// equality, the negation of the first's signed `<` the second, or the
    /// equality of the one value with zero.
    /// ([`Simplification::Compared`])
    fn compared(
        &mut self,
        dest: SsaVarId,
        relation: HalvesRelation,
        [first, second]: [SsaVarId; 2],
    ) -> Result<Option<usize>> {
        let op = match relation {
            HalvesRelation::Equal => SsaOp::Ceq {
                dest,
                left: first,
                right: second,
                signaling: false,
            },
            HalvesRelation::Zero => {
                let Some(wide) = self
                    .editor
                    .function()
                    .variable(first)
                    .map(|variable| variable.var_type().clone())
                else {
                    return Ok(None);
                };
                let Some(nothing) =
                    T::bit_width(&wide).and_then(|bits| ConstValue::integer(bits, false, 0))
                else {
                    return Ok(None);
                };
                let mut rows = self.rows(self.instr);
                let zero = rows.define(self.editor, &wide, |dest| SsaOp::Const {
                    dest,
                    value: nothing,
                })?;
                let at = rows.at();
                self.editor.replace_instruction_op(
                    self.block,
                    at,
                    SsaOp::Ceq {
                        dest,
                        left: first,
                        right: zero,
                        signaling: false,
                    },
                )?;
                return Ok(Some(at));
            }
            HalvesRelation::SignedAtLeast => {
                let Some(truth) = self
                    .editor
                    .function()
                    .variable(dest)
                    .map(|variable| variable.var_type().clone())
                else {
                    return Ok(None);
                };
                let mut rows = self.rows(self.instr);
                let below = rows.define(self.editor, &truth, |below| SsaOp::Clt {
                    dest: below,
                    left: first,
                    right: second,
                    unsigned: false,
                    signaling: false,
                })?;
                let at = rows.at();
                self.editor.replace_instruction_op(
                    self.block,
                    at,
                    SsaOp::BoolNot { dest, value: below },
                )?;
                return Ok(Some(at));
            }
        };
        self.editor
            .replace_instruction_op(self.block, self.instr, op)?;
        Ok(Some(self.instr))
    }

    /// Sums the values whose halves a double-width sum added apart, with what is left of its high halves and its other terms.
    /// ([`Simplification::Regrouped`])
    fn regrouped(&mut self, dest: SsaVarId, regrouping: Regrouping) -> Result<Option<usize>> {
        let Some(wide) = self
            .editor
            .function()
            .variable(dest)
            .map(|variable| variable.var_type().clone())
        else {
            return Ok(None);
        };
        let Regrouping {
            whole,
            composed,
            kept,
            amount,
        } = regrouping;
        // The sum starts from a term it adds; one of only subtracted terms is
        // left as it is.
        if composed.iter().all(|composition| composition.negative)
            && whole.iter().chain(&kept).all(|term| term.negative)
        {
            return Ok(None);
        }
        let mut rows = self.rows(self.instr);
        let mut terms: Vec<Term> = Vec::with_capacity(
            composed
                .len()
                .saturating_add(whole.len())
                .saturating_add(kept.len()),
        );
        for composition in &composed {
            if let Some(value) = compose_halves(
                self.editor,
                &mut rows,
                &wide,
                composition.low,
                &composition.high,
                amount,
            )? {
                terms.push(Term {
                    value,
                    negative: composition.negative,
                });
            }
        }
        terms.extend(whole);
        terms.extend(kept);
        let Some(start) = terms.iter().position(|term| !term.negative) else {
            return Ok(None);
        };
        let first = terms.remove(start);
        let at = rows.at();
        if terms.is_empty() {
            self.editor.replace_instruction_op(
                self.block,
                at,
                SsaOp::Copy {
                    dest,
                    src: first.value,
                },
            )?;
            return Ok(Some(at));
        }
        let last = terms.len().saturating_sub(1);
        let mut sum = first.value;
        for (position, term) in terms.into_iter().enumerate() {
            let op = |dest: SsaVarId| {
                if term.negative {
                    SsaOp::Sub {
                        dest,
                        left: sum,
                        right: term.value,
                        flags: None,
                    }
                } else {
                    SsaOp::Add {
                        dest,
                        left: sum,
                        right: term.value,
                        flags: None,
                    }
                }
            };
            if position == last {
                self.editor
                    .replace_instruction_op(self.block, rows.at(), op(dest))?;
            } else {
                sum = rows.define(self.editor, &wide, op)?;
            }
        }
        Ok(Some(rows.at()))
    }

    /// Stores a double-width value whose halves were stored to one cell's two words as one store.
    /// ([`Simplification::StorePair`])
    fn store_pair(&mut self, pair: StorePair) -> Result<Option<usize>> {
        let Some(wide) = pair
            .half
            .checked_mul(2)
            .and_then(|bits| T::integer_type(bits, false))
        else {
            return Ok(None);
        };
        let Some(amount_type) = T::integer_type(8, false) else {
            return Ok(None);
        };
        let Some(amount_value) = u8::try_from(pair.half)
            .ok()
            .and_then(|half| ConstValue::integer(8, false, i64::from(half)))
        else {
            return Ok(None);
        };
        let mut rows = self.rows(self.instr);
        let amount = rows.define(self.editor, &amount_type, |amount| SsaOp::Const {
            dest: amount,
            value: amount_value,
        })?;
        let Some(composed) = compose_halves(
            self.editor,
            &mut rows,
            &wide,
            Some(pair.low),
            &[Term {
                value: pair.high,
                negative: false,
            }],
            amount,
        )?
        else {
            return Ok(None);
        };
        let at = rows.at();
        self.editor.replace_instruction_op(
            self.block,
            at,
            SsaOp::StoreIndirect {
                addr: pair.address,
                value: composed,
                value_type: wide,
                access: pair.space,
            },
        )?;
        self.editor.nop_instruction(self.block, pair.first)?;
        Ok(Some(at))
    }

    /// Writes the part of a value a pair of shifts keeps as its extension and move.
    /// ([`Simplification::ShiftedPart`])
    fn shifted_part(&mut self, dest: SsaVarId, part: Box<ShiftedPart<T>>) -> Result<Option<usize>> {
        let part = part.as_ref();
        let mut rows = self.rows(self.instr);
        let amount = |shift: u32| ConstValue::integer(part.amount_bits, false, i64::from(shift));
        let (Some(down), Some(up)) = (amount(part.low), amount(part.up)) else {
            return Ok(None);
        };
        // The part's bits brought down to the bottom.
        let mut kept = part.source;
        if part.low > 0 {
            let shift = rows.define(self.editor, &part.amount, |dest| SsaOp::Const {
                dest,
                value: down.clone(),
            })?;
            kept = rows.define(self.editor, &part.wide, |dest| SsaOp::Shr {
                dest,
                value: kept,
                amount: shift,
                unsigned: true,
                flags: None,
            })?;
        }
        // Extended to the shifts' width: the truncation to the
        // part's type, extended, or a mask that keeps it.
        let wide = part.wide.clone();
        let signed = part.signed;
        let extend: Box<dyn Fn(SsaVarId) -> SsaOp<T>> = match &part.narrow {
            Some(narrow) => {
                let narrowed = rows.define(self.editor, narrow, |dest| SsaOp::IntConv {
                    dest,
                    operand: kept,
                    target: narrow.clone(),
                    overflow_check: false,
                    unsigned: !signed,
                })?;
                Box::new(move |dest| SsaOp::IntConv {
                    dest,
                    operand: narrowed,
                    target: wide.clone(),
                    overflow_check: false,
                    unsigned: !signed,
                })
            }
            None => {
                let Some(mask) = (part.bits != 0)
                    .then(|| BitWidth::new(part.bits).mask())
                    .and_then(|mask| i64::try_from(mask).ok())
                    .and_then(|mask| ConstValue::integer(part.width, false, mask))
                else {
                    return Ok(None);
                };
                let mask = rows.define(self.editor, &part.wide, |dest| SsaOp::Const {
                    dest,
                    value: mask.clone(),
                })?;
                Box::new(move |dest| SsaOp::And {
                    dest,
                    left: kept,
                    right: mask,
                    flags: None,
                })
            }
        };
        let op = if part.up > 0 {
            let whole = rows.define(self.editor, &part.wide, &*extend)?;
            let shift = rows.define(self.editor, &part.amount, |dest| SsaOp::Const {
                dest,
                value: up.clone(),
            })?;
            SsaOp::Shl {
                dest,
                value: whole,
                amount: shift,
                flags: None,
            }
        } else {
            extend(dest)
        };
        let at = rows.at();
        self.editor.replace_instruction_op(self.block, at, op)?;
        Ok(Some(at))
    }

    /// Computes an operation at the narrow width, defining first the narrow values it reads.
    /// ([`Simplification::Narrowed`])
    fn narrowed(
        &mut self,
        op: SsaOp<T>,
        inserted: Vec<(SsaVarId, NarrowValue<T>)>,
        narrow_type: T::Type,
    ) -> Result<Option<usize>> {
        let mut op = op;
        let mut rows = self.rows(self.instr);
        // Each wide value an entry defined at the narrow width, for a
        // later entry that reads it (a scaled index).
        let mut defined: Vec<(SsaVarId, SsaVarId)> = Vec::new();
        for (wide, value) in inserted {
            let narrow = rows.fresh(self.editor, &narrow_type);
            let definition = match value {
                NarrowValue::Scaled { index, stride } => {
                    let index = defined
                        .iter()
                        .find(|(wide, _)| *wide == index)
                        .map_or(index, |(_, narrow)| *narrow);
                    let factor = rows.define(self.editor, &narrow_type, |factor| SsaOp::Const {
                        dest: factor,
                        value: stride,
                    })?;
                    SsaOp::Mul {
                        dest: narrow,
                        left: index,
                        right: factor,
                        flags: None,
                    }
                }
                NarrowValue::Constant(value) => SsaOp::Const {
                    dest: narrow,
                    value,
                },
                NarrowValue::Extension { source, unsigned } => SsaOp::IntConv {
                    dest: narrow,
                    operand: source,
                    target: narrow_type.clone(),
                    overflow_check: false,
                    unsigned,
                },
                NarrowValue::Truncation { source } => SsaOp::IntConv {
                    dest: narrow,
                    operand: source,
                    target: narrow_type.clone(),
                    overflow_check: false,
                    unsigned: false,
                },
            };
            rows.insert(self.editor, definition)?;
            op.replace_uses(wide, narrow);
            defined.push((wide, narrow));
        }
        let at = rows.at();
        self.editor.replace_instruction_op(self.block, at, op)?;
        Ok(Some(at))
    }

    /// Replaces the instruction by the one operation `simplification` states
    /// (a constant, a copy, a rewrite, a retyped rewrite), first restating the
    /// values the candidate also redefines (`also`).
    fn replaced(
        &mut self,
        dest: SsaVarId,
        simplification: Simplification<T>,
        also: Vec<(SsaVarId, SsaOp<T>)>,
    ) -> Result<Option<usize>> {
        let (new_op, dest_type) = match simplification {
            Simplification::Constant(value) => (SsaOp::Const { dest, value }, None),
            Simplification::Copy(src) => (SsaOp::Copy { dest, src }, None),
            Simplification::Rewrite(op) => (*op, None),
            Simplification::Retyped(op, dest_type) => (*op, Some(dest_type)),
            Simplification::Results(_)
            | Simplification::Narrowed(..)
            | Simplification::Doubleword { .. }
            | Simplification::Bitwise(_)
            | Simplification::Compared { .. }
            | Simplification::Product(_)
            | Simplification::Shifted(_)
            | Simplification::Regrouped(_)
            | Simplification::StorePair(_)
            | Simplification::WideLoad(_)
            | Simplification::Factored(_)
            | Simplification::ShiftedPart(_) => return Ok(None),
        };
        // Before the replacement, because it reads what these produce.
        // Each names a variable rather than a position: a recogniser works
        // over values, and the definition's coordinates are the function's
        // to know. A variable with no instruction definition is a phi,
        // which no recogniser asks to rewrite.
        for (var, op) in also {
            let Some((block, instruction)) = self
                .editor
                .function()
                .recorded_definition(var)
                .map(|definition| (definition.block_index(), definition.instruction_index()))
            else {
                continue;
            };
            self.editor.replace_instruction_op(block, instruction, op)?;
        }
        match dest_type {
            Some(dest_type) => self
                .editor
                .replace_instruction_op_as(self.block, self.instr, new_op, dest_type)?,
            None => self
                .editor
                .replace_instruction_op(self.block, self.instr, new_op)?,
        }
        Ok(Some(self.instr))
    }
}

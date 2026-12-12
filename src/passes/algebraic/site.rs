//! One instruction the rules are asked about, and what is known around it.

use std::collections::BTreeMap;

use crate::{
    analysis::{
        budget::{Allowance, WorkBudget},
        consts::Machine,
        doubleword::{Doubleword, WholeAccesses},
    },
    ir::{function::SsaFunction, ops::SsaOp, value::ConstValue, variable::SsaVarId},
    passes::algebraic::{
        Simplification, SimplificationCandidate, addresses, constants, conversions, identities,
        idioms, operations,
    },
    target::Target,
};

/// A rule: the simplification it finds of the instruction at a site, if any.
type Rule<T> = for<'s> fn(&Site<'s, T>) -> Option<SimplificationCandidate<T>>;

/// What every site of one scan shares: how many uses each value has, what
/// the rules know of the target, the work each rule may do, and the cells
/// the function accesses, read once when a rule first asks.
pub struct Scan<'a> {
    /// How many uses each value has.
    pub uses: &'a BTreeMap<SsaVarId, usize>,
    /// What the rules know of the target.
    pub machine: Machine,
    /// The work each rule may do, and what it was refused.
    pub allowance: Allowance,
    /// The cells the function's loads and stores access: a scan reads the
    /// function as it stands, editing it only once the scan is done.
    pub accesses: WholeAccesses,
}

impl<'a> Scan<'a> {
    /// A scan reading `uses`, of `machine`, its rules' work bounded by
    /// `budget`.
    #[must_use]
    pub const fn new(
        uses: &'a BTreeMap<SsaVarId, usize>,
        machine: Machine,
        budget: WorkBudget,
    ) -> Self {
        Self {
            uses,
            machine,
            allowance: Allowance::new(budget),
            accesses: WholeAccesses::new(),
        }
    }
}

/// One instruction the rules are asked about, and what is known around it.
pub struct Site<'a, T: Target> {
    /// The function the instruction is in.
    pub ssa: &'a SsaFunction<T>,
    /// The instruction's operation.
    pub op: &'a SsaOp<T>,
    /// Its block.
    pub block_idx: usize,
    /// Its index in the block.
    pub instr_idx: usize,
    /// The values known to be constants.
    pub constants: &'a BTreeMap<SsaVarId, ConstValue<T>>,
    /// How many uses each value has.
    pub uses: &'a BTreeMap<SsaVarId, usize>,
    /// What the rules know of the target.
    pub machine: Machine,
    /// The work each rule may do, and what it was refused.
    pub allowance: &'a Allowance,
    /// The cells the function's loads and stores access, read once for the
    /// scan.
    pub accesses: &'a WholeAccesses,
    /// The value the operation defines, where it defines one.
    pub dest: Option<SsaVarId>,
}

impl<T: Target> Clone for Site<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Target> Copy for Site<'_, T> {}

impl<'a, T: Target> Site<'a, T> {
    /// The rules for any operation, tried in order before an operation of
    /// more than one live value is turned away.
    const OPERATIONS: [Rule<T>; 12] = [
        operations::results,
        operations::idle_lanes,
        operations::clear_direction,
        operations::known_mode,
        operations::known_shuffle,
        operations::store_pair,
        operations::narrowed_comparison,
        operations::peeled_equality,
        operations::chosen_equality,
        operations::three_way_comparison,
        operations::never_empty,
        operations::widened_comparison,
    ];

    /// The rules for an operation of one live value, tried in order.
    const VALUES: [Rule<T>; 42] = [
        addresses::difference,
        addresses::round_trip,
        addresses::comparison,
        constants::const_fold,
        constants::partly_known,
        conversions::flag_read,
        conversions::convert_chain,
        conversions::reshape_chain,
        conversions::discarded_disjunct,
        identities::zero_test,
        identities::complement_xor,
        identities::negation_sub,
        identities::negation_fold,
        identities::undone,
        identities::authenticated_signature,
        conversions::narrow_truncated,
        addresses::constant_index,
        addresses::scaled_index,
        addresses::zero_offset,
        constants::every_bit_known,
        identities::kept_mask,
        identities::field_read_back,
        identities::bits_moved_back,
        idioms::byte_reversal,
        idioms::rotation,
        idioms::doubleword_sum,
        idioms::doubleword_regroup,
        idioms::doubleword_bitwise,
        idioms::doubleword_compared,
        idioms::doubleword_product,
        idioms::doubleword_shifted,
        idioms::doubleword_comparison,
        idioms::wide_load,
        idioms::complement_join,
        idioms::absorption,
        idioms::shifted_part,
        idioms::tripled_half,
        idioms::factored,
        idioms::sign_extension,
        identities::select_choice,
        idioms::mixed_boolean,
        constants::algebraic,
    ];

    /// The instruction `op` at `instr_idx` of block `block_idx` of `ssa`, with
    /// the constants the rules read and what the scan shares.
    pub fn new(
        ssa: &'a SsaFunction<T>,
        op: &'a SsaOp<T>,
        block_idx: usize,
        instr_idx: usize,
        constants: &'a BTreeMap<SsaVarId, ConstValue<T>>,
        scan: &'a Scan<'a>,
    ) -> Self {
        Self {
            ssa,
            op,
            block_idx,
            instr_idx,
            constants,
            uses: scan.uses,
            machine: scan.machine,
            allowance: &scan.allowance,
            accesses: &scan.accesses,
            dest: op.dest(),
        }
    }

    /// The double-width arithmetic of the site's function, read within the
    /// scan's allowance and over the cells the scan has read.
    #[must_use]
    pub const fn doubleword(&self) -> Doubleword<'a, T> {
        Doubleword::new(
            self.ssa,
            self.constants,
            self.machine,
            self.allowance,
            self.accesses,
        )
    }

    /// The first simplification a rule finds of the instruction, in the
    /// catalogue's order.
    pub fn simplification(&self) -> Option<SimplificationCandidate<T>> {
        if let Some(found) = Self::OPERATIONS.iter().find_map(|rule| rule(self)) {
            return Some(found);
        }
        // A flags output that nothing reads is not a second definition in any way
        // that matters. `Constant` and `Copy` replace the instruction with one that
        // has no flags output, which strands a reader only if a reader exists; the
        // rotate and byte-swap rewrites have no flags output either; and the MBA
        // rewrites set flags differently from the tangle they replace (`a + ~b + 1`
        // and `a - b` disagree on the carry). So every rule needs the flags dead,
        // and an op whose flags are read is left alone. x86 sets flags on the
        // arithmetic that spells these identities (`xor v6, v8 flags=v10`), so
        // checking rather than refusing every flags output is what lets the
        // catalogue apply there at all.
        //
        // Exactly two definitions, one of them an unread flags output, is the only
        // shape that qualifies: an op with two *value* definitions (wide
        // arithmetic) would still lose a live one.
        let only_live_def_is_the_value = self.op.defs().count() == 2 && self.flags_dead();
        if self.op.defs().count() != 1 && !only_live_def_is_the_value {
            return None;
        }
        self.dest?;
        Self::VALUES.iter().find_map(|rule| rule(self))
    }

    /// The candidate that rewrites the instruction as `simplification`, the
    /// value `dest` standing for what it rewrites.
    pub fn candidate(
        &self,
        dest: SsaVarId,
        simplification: Simplification<T>,
        description: &'static str,
    ) -> SimplificationCandidate<T> {
        SimplificationCandidate {
            block_idx: self.block_idx,
            instr_idx: self.instr_idx,
            dest,
            simplification,
            also: Vec::new(),
            description,
        }
    }

    /// Whether nothing reads the flags the operation defines, where it
    /// defines any.
    pub fn flags_dead(&self) -> bool {
        !self
            .op
            .sets_read_flags(|flags| self.uses.get(&flags).copied().unwrap_or(0) != 0)
    }

    /// What `var` negates, where a negation defines it.
    pub fn negated(&self, var: &SsaVarId) -> Option<SsaVarId> {
        match self.ssa.get_definition(*var) {
            Some(SsaOp::Neg { operand, .. }) => Some(*operand),
            _ => None,
        }
    }
}

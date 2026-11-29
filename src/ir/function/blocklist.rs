//! The blocks of a function, and the one question about them worth remembering.
//!
//! [`SsaFunction::get_definition`] answers from the definition site a variable
//! records, and falls back to scanning every instruction when the record is
//! stale. A variable no instruction defines - an incoming argument, a value the
//! function is entered with - has nothing to find, so each question about one
//! scanned the whole function to return nothing, and an analysis that decodes
//! an address back to such a root asks once per memory access.
//!
//! [`BlockList`] answers where an instruction defines a variable from a table
//! built by one pass over the instructions ([`InstructionDefSites`]) and kept
//! until the blocks are next borrowed mutably. Every write to a block goes
//! through that borrow, so the table cannot be stale when it is read.
//!
//! [`SsaFunction::get_definition`]: crate::ir::function::SsaFunction::get_definition

use std::{
    fmt,
    ops::{Deref, DerefMut},
    sync::OnceLock,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{
    ir::{block::SsaBlock, ops::OperandRole, variable::SsaVarId},
    target::Target,
    vartables::VarTable,
};

/// The blocks of an [`SsaFunction`](crate::ir::function::SsaFunction), indexed by block id.
///
/// Reads like a `Vec<SsaBlock<T>>`. Any mutable borrow of it goes through
/// [`DerefMut`] and forgets what [`Self::defined_at`] has learned, so the
/// answer always describes the blocks as they stand.
pub struct BlockList<T: Target> {
    /// The blocks.
    blocks: Vec<SsaBlock<T>>,
    /// Where each variable an instruction defines is first defined, once a
    /// question has needed it.
    instruction_defined: OnceLock<InstructionDefSites>,
}

impl<T: Target> BlockList<T> {
    /// Creates a list with no blocks.
    pub const fn new() -> Self {
        Self::from_blocks(Vec::new())
    }

    /// Creates an empty list with room for `capacity` blocks.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::from_blocks(Vec::with_capacity(capacity))
    }

    /// Wraps `blocks`, with nothing yet learned about them.
    const fn from_blocks(blocks: Vec<SsaBlock<T>>) -> Self {
        Self {
            blocks,
            instruction_defined: OnceLock::new(),
        }
    }

    /// Releases the spare capacity of the list and of every block in it.
    ///
    /// The blocks are unchanged, so what [`Self::defined_at`] has learned
    /// still holds and is kept.
    pub fn shrink_to_fit(&mut self) {
        self.blocks.shrink_to_fit();
        for block in self.blocks.iter_mut() {
            block.shrink_to_fit();
        }
    }

    /// Returns where an instruction first defines `var`, as `(block,
    /// instruction)`: what a variable's recorded definition site says when it
    /// is current, and the truth when it is not.
    ///
    /// The first question after the blocks last changed costs one pass over
    /// every instruction ([`InstructionDefSites::of`]); the rest cost a load.
    ///
    /// # Arguments
    ///
    /// * `var` - The variable asked about.
    /// * `bound` - The function's
    ///   [`var_id_bound`](crate::ir::function::SsaFunction::var_id_bound),
    ///   the ids the table holds densely.
    #[must_use]
    pub fn defined_at(&self, var: SsaVarId, bound: usize) -> Option<(usize, usize)> {
        self.instruction_defined
            .get_or_init(|| InstructionDefSites::of(&self.blocks, bound))
            .get(var)
    }
}

impl<T: Target> Default for BlockList<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Target> Deref for BlockList<T> {
    type Target = Vec<SsaBlock<T>>;

    fn deref(&self) -> &Self::Target {
        &self.blocks
    }
}

impl<T: Target> DerefMut for BlockList<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.instruction_defined = OnceLock::new();
        &mut self.blocks
    }
}

impl<T: Target> Clone for BlockList<T> {
    fn clone(&self) -> Self {
        Self::from_blocks(self.blocks.clone())
    }

    /// Reuses the existing allocations, as [`Vec::clone_from`] does.
    fn clone_from(&mut self, source: &Self) {
        self.blocks.clone_from(&source.blocks);
        self.instruction_defined = OnceLock::new();
    }
}

impl<T: Target> fmt::Debug for BlockList<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.blocks.fmt(f)
    }
}

#[cfg(feature = "serde")]
impl<T: Target> Serialize for BlockList<T>
where
    Vec<SsaBlock<T>>: Serialize,
{
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.blocks.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: Target> Deserialize<'de> for BlockList<T>
where
    Vec<SsaBlock<T>>: Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::deserialize(deserializer).map(Self::from_blocks)
    }
}

/// Where each instruction-defined variable's first definition stands, built in
/// a single linear pass.
///
/// One scan here gives constant-time lookups where a scan of the function per
/// query would be `O(blocks × instructions)`. The table is indexed by
/// variable id, so a lookup is a load rather than a tree descent. Its dense
/// part follows the count it is made for; an id the instructions name past it
/// costs one map entry, so a definition of a huge id does not size the table.
///
/// Block and instruction indices are positional (matching enumeration over
/// the blocks), and the first definition wins for any variable defined more
/// than once. [`SsaVarId::PLACEHOLDER`] is not a variable and has no entry.
pub struct InstructionDefSites {
    /// The `(block, instruction)` of each variable's first definition.
    sites: VarTable<Option<(usize, usize)>>,
}

impl InstructionDefSites {
    /// Scans `blocks` for their instruction definitions, the ids below
    /// `bound` held densely: the function's
    /// [`var_id_bound`](crate::ir::function::SsaFunction::var_id_bound).
    #[must_use]
    pub fn of<T: Target>(blocks: &[SsaBlock<T>], bound: usize) -> Self {
        let mut sites = VarTable::new(bound);
        for (block_idx, block) in blocks.iter().enumerate() {
            for (instr_idx, instr) in block.instructions().iter().enumerate() {
                instr.op().visit_operands(|role, var| {
                    if matches!(role, OperandRole::Use) {
                        return;
                    }
                    if let Some(slot @ None) = sites.entry(var) {
                        *slot = Some((block_idx, instr_idx));
                    }
                });
            }
        }
        Self { sites }
    }

    /// Returns where `var` is first defined by an instruction, if anywhere.
    #[must_use]
    pub fn get(&self, var: SsaVarId) -> Option<(usize, usize)> {
        self.sites.get(var).copied().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{instruction::SsaInstruction, ops::SsaOp, value::ConstValue},
        testing::MockTarget,
    };

    /// The variable bound the tests ask with.
    const BOUND: usize = 8;

    /// A block holding one `Const` that defines `dest`.
    fn defining(dest: SsaVarId) -> SsaBlock<MockTarget> {
        let mut block = SsaBlock::new(0);
        block.add_instruction(SsaInstruction::new(
            (),
            SsaOp::Const {
                dest,
                value: ConstValue::I32(1),
            },
        ));
        block
    }

    #[test]
    fn only_a_variable_an_instruction_defines_is_defined() {
        let defined = SsaVarId::from_index(3);
        let mut blocks = BlockList::<MockTarget>::new();
        blocks.push(defining(defined));

        assert_eq!(blocks.defined_at(defined, BOUND), Some((0, 0)));
        assert!(blocks.defined_at(SsaVarId::from_index(2), BOUND).is_none());
        assert!(
            blocks
                .defined_at(SsaVarId::from_index(1_000), BOUND)
                .is_none(),
            "an id past every definition is not defined"
        );
    }

    #[test]
    fn a_mutable_borrow_forgets_what_was_learned() {
        let first = SsaVarId::from_index(1);
        let second = SsaVarId::from_index(2);
        let mut blocks = BlockList::<MockTarget>::new();
        blocks.push(defining(first));
        assert!(blocks.defined_at(second, BOUND).is_none());

        blocks.push(defining(second));
        assert!(blocks.defined_at(second, BOUND).is_some(), "pushed block");

        blocks.clear();
        assert!(blocks.defined_at(first, BOUND).is_none(), "cleared");

        blocks.push(defining(first));
        for block in blocks.iter_mut() {
            block.instructions_mut().clear();
        }
        assert!(
            blocks.defined_at(first, BOUND).is_none(),
            "emptied through iter_mut"
        );
    }

    #[test]
    fn a_clone_answers_for_its_own_blocks() {
        let defined = SsaVarId::from_index(1);
        let mut blocks = BlockList::<MockTarget>::new();
        blocks.push(defining(defined));
        assert!(blocks.defined_at(defined, BOUND).is_some());

        let mut copy = blocks.clone();
        copy.clear();
        assert!(copy.defined_at(defined, BOUND).is_none());
        assert!(blocks.defined_at(defined, BOUND).is_some());

        copy.clone_from(&blocks);
        assert!(copy.defined_at(defined, BOUND).is_some());
    }

    #[test]
    fn a_far_id_is_defined_and_the_placeholder_is_not() {
        let far = SsaVarId::from_index(3_000_000_000);
        let mut blocks = BlockList::<MockTarget>::new();
        blocks.push(defining(far));
        blocks.push(defining(SsaVarId::PLACEHOLDER));

        assert!(
            blocks.defined_at(far, BOUND).is_some(),
            "a far id is defined"
        );
        assert!(
            blocks.defined_at(SsaVarId::PLACEHOLDER, BOUND).is_none(),
            "the placeholder is not a variable"
        );
        assert!(
            blocks
                .defined_at(SsaVarId::from_index(3_000_000_001), BOUND)
                .is_none()
        );
    }
}

//! Rows added to do part of one instruction's work.

use crate::{
    error::Result,
    ir::{
        function::{SsaFunction, editor::SsaEditor},
        instruction::SsaInstruction,
        ops::SsaOp,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    target::Target,
};

/// Rows a rewrite adds to do part of one instruction's work, placed one after
/// another from a position in its block.
///
/// Each row carries the instruction's original: a host places a row at the
/// instruction its original names, and one with none at whatever row precedes
/// it, so a row added ahead of the instruction it works for would otherwise
/// stand at the instruction before, and its memory accesses with it.
#[derive(Debug, Clone)]
pub struct Restating<T: Target> {
    /// The block the rows go into.
    block: usize,
    /// Where the next row goes.
    at: usize,
    /// The original of the instruction whose work the rows do.
    original: T::OriginalInstruction,
}

impl<T: Target> Restating<T> {
    /// Rows doing part of the work of the instruction at position `instr` of
    /// `block` in `function`, the first placed at position `at` of the block.
    ///
    /// Taken before any row goes in: a row placed ahead of the instruction
    /// moves it down.
    #[must_use]
    pub fn of(function: &SsaFunction<T>, (block, instr): (usize, usize), at: usize) -> Self {
        Self {
            block,
            at,
            original: function.original_of(block, instr),
        }
    }

    /// The same instruction's rows, placed from position `at` instead: past
    /// the instruction itself, once the rows ahead of it are in.
    #[must_use]
    pub fn moved_to(&self, at: usize) -> Self {
        Self {
            block: self.block,
            at,
            original: self.original.clone(),
        }
    }

    /// Where the next row goes: past every row placed so far, and where the
    /// instruction now stands when they were placed ahead of it.
    #[must_use]
    pub const fn at(&self) -> usize {
        self.at
    }

    /// Places `op`, whose definitions it names itself, and moves past it.
    ///
    /// # Returns
    ///
    /// The position it was placed at.
    ///
    /// # Errors
    ///
    /// Returns an error if the block does not exist.
    pub fn insert(&mut self, editor: &mut SsaEditor<'_, T>, op: SsaOp<T>) -> Result<usize> {
        let placed = editor.insert_instruction(
            self.block,
            self.at,
            SsaInstruction::new(self.original.clone(), op),
        )?;
        self.at = placed.saturating_add(1);
        Ok(placed)
    }

    /// A fresh value of type `ty`, defined where the next row goes.
    pub fn fresh(&self, editor: &mut SsaEditor<'_, T>, ty: &T::Type) -> SsaVarId {
        editor.create_fresh_variable(
            VariableOrigin::Phi,
            0,
            DefSite::instruction(self.block, self.at),
            ty.clone(),
        )
    }

    /// Places the operation `op` makes of a fresh value of type `ty`, and
    /// moves past it.
    ///
    /// # Returns
    ///
    /// The value it defines.
    ///
    /// # Errors
    ///
    /// Returns an error if the block does not exist.
    pub fn define(
        &mut self,
        editor: &mut SsaEditor<'_, T>,
        ty: &T::Type,
        op: impl FnOnce(SsaVarId) -> SsaOp<T>,
    ) -> Result<SsaVarId> {
        let dest = self.fresh(editor, ty);
        self.insert(editor, op(dest))?;
        Ok(dest)
    }
}

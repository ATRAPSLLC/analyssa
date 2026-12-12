//! Accesses to storage the host declares volatile are volatile accesses.
//!
//! A program reads a volatile object again each time it names it, and writes
//! it each time it assigns it: a device register, a variable a signal handler
//! or another thread changes, a sink a benchmark stores to so the compiler
//! keeps the work. The binary keeps every such access, and nothing in an
//! instruction says why; the host knows from what it read beside the code
//! (debug information declaring the object `volatile`). An access the IR does
//! not mark volatile is memory like any other, and the memory pass forwards a
//! stored value into the reload after it, so the output loses a read the
//! program makes.
//!
//! The pass marks every access whose address it resolves into one of the
//! host's [`VolatileRegions`] volatile ([`AccessQualifiers::volatile`]), and
//! every pass that reads the qualifier then keeps it: the memory pass treats
//! it as a barrier, value numbering and dead-code elimination leave it, as
//! they leave any access with an effect.
//!
//! [`AccessQualifiers::volatile`]: crate::ir::ops::AccessQualifiers::volatile
//!
//! # Soundness
//!
//! Marking an access volatile only removes rewrites: it states that the
//! access happens, as the binary performs it, and changes no value. An
//! address the pass cannot resolve to a constant is left as it is.

use std::{ops::Range, sync::Arc};

use crate::{
    Result,
    analysis::address::{AddressBase, AddressWalk},
    ir::{SsaEditOptions, SsaFunction, SsaOp, SsaVarId},
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::Target,
};

/// The address ranges a host declares volatile, in its symbol space
/// ([`TargetSymbols::symbol_address`](crate::target::TargetSymbols::symbol_address)), merged and in address order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VolatileRegions {
    /// The ranges, disjoint, not adjacent, and in address order.
    ranges: Vec<Range<u64>>,
}

impl VolatileRegions {
    /// The regions `ranges` cover, empty ranges dropped and the rest merged.
    #[must_use]
    pub fn new(ranges: impl IntoIterator<Item = Range<u64>>) -> Self {
        let mut sorted: Vec<Range<u64>> = ranges
            .into_iter()
            .filter(|range| range.start < range.end)
            .collect();
        sorted.sort_by_key(|range| range.start);
        let mut merged: Vec<Range<u64>> = Vec::with_capacity(sorted.len());
        for range in sorted {
            match merged.last_mut() {
                Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
                _ => merged.push(range),
            }
        }
        Self { ranges: merged }
    }

    /// Whether no address is volatile.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Whether any byte of `range` lies in a volatile region.
    #[must_use]
    pub fn touches(&self, range: Range<u64>) -> bool {
        let after = self
            .ranges
            .partition_point(|region| region.end <= range.start);
        self.ranges
            .get(after)
            .is_some_and(|region| region.start < range.end && range.start < range.end)
    }
}

/// Pass that marks every access into a [`VolatileRegions`] volatile.
///
/// # Modification scope
///
/// [`ModificationScope::InstructionsOnly`] - restates the qualifiers of
/// memory operations and never changes the CFG or a value.
#[derive(Debug, Clone, Default)]
pub struct VolatileRegionsPass {
    /// The regions whose accesses are volatile.
    regions: Arc<VolatileRegions>,
}

impl VolatileRegionsPass {
    /// Creates a pass marking the accesses into `regions` volatile.
    #[must_use]
    pub fn new(regions: Arc<VolatileRegions>) -> Self {
        Self { regions }
    }

    /// The bytes `addr` names when it is a constant address, `width_bits`
    /// wide, in the host's symbol space: a symbol's address, or a bare
    /// integer moved there by the image's offset
    /// ([`ImageData::number_offset`]). One byte at the address an indexed
    /// address starts from, whose element is not known: an access into an
    /// object through its first byte's address is an access to the object.
    ///
    /// [`ImageData::number_offset`]: crate::analysis::image::ImageData::number_offset
    fn bytes<T: Target>(
        walk: &AddressWalk<'_, T>,
        addr: SsaVarId,
        width_bits: Option<u32>,
        number_offset: Option<i64>,
    ) -> Option<Range<u64>> {
        let expr = walk.normalize(addr);
        if expr.offset_bits % 8 != 0 {
            return None;
        }
        let offset = expr.offset_bits / 8;
        let address = match expr.base {
            AddressBase::Symbol => offset,
            AddressBase::Number => offset.checked_add(number_offset?)?,
            AddressBase::Value(_) | AddressBase::Local(_) | AddressBase::Argument(_) => {
                return None;
            }
        };
        let start = u64::try_from(address).ok()?;
        let length = match expr.index {
            Some(_) => 1,
            None => u64::from(width_bits.map_or(8, |bits| bits.max(1))).div_ceil(8),
        };
        Some(start..start.checked_add(length)?)
    }
}

impl<T> FunctionPass<T> for VolatileRegionsPass
where
    T: Target,
    T::MethodRef: Send + Sync,
{
    /// Returns this pass's unique short name for logging.
    fn name(&self) -> &'static str {
        "volatile-regions"
    }

    /// Returns this pass's human-readable description.
    fn description(&self) -> &'static str {
        "Mark every access into storage the host declares volatile volatile"
    }

    /// Returns the IR scope this pass may modify.
    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::InstructionsOnly
    }

    /// Reports whether this pass leaves the SSA form intact for the next pass.
    fn repairs_ssa(&self) -> bool {
        true
    }

    /// Marks volatile every operation an access of which lands in a volatile
    /// region and is not marked yet; all of the operation's accesses, so a
    /// copy out of a volatile object is kept whole.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function to rewrite in place.
    /// * `env` - The pass environment: the context whose machine sizes the
    ///   addresses and whose image moves an integer address into the host's
    ///   symbol space.
    ///
    /// # Returns
    ///
    /// `true` when an access was marked.
    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        if self.regions.is_empty() {
            return Ok(false);
        }
        let context = env.context();
        let number_offset = context.image().and_then(|image| image.number_offset());
        let walk = AddressWalk::new(ssa, context.machine().ptr_size);
        let mut marked: Vec<(usize, usize, SsaOp<T>)> = Vec::new();
        for (block_idx, instr_idx, instr) in ssa.iter_instructions() {
            let op = instr.op();
            let mut touched = false;
            op.for_each_addressed_access(|access| {
                touched |= !access.qualifiers.volatile
                    && Self::bytes(&walk, access.addr, access.width_bits, number_offset)
                        .is_some_and(|bytes| self.regions.touches(bytes));
            });
            if touched {
                let mut volatile = op.clone();
                volatile.visit_qualifiers_mut(|qualifiers| qualifiers.volatile = true);
                marked.push((block_idx, instr_idx, volatile));
            }
        }
        if marked.is_empty() {
            return Ok(false);
        }
        let outcome = env.edit(ssa, SsaEditOptions::new(), |editor| {
            for (block_idx, instr_idx, op) in marked {
                editor.replace_instruction_op(block_idx, instr_idx, op)?;
            }
            Ok(true)
        });
        Ok(env.settle(outcome, "accesses into volatile regions", false))
    }
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::*;
    use crate::{
        analysis::context::AnalysisContext,
        events::NullListener,
        ir::{ConstValue, SsaFunctionBuilder},
        testing::{MACHINE, MockTarget, MockType, mock_i32, mock_ptr, run_mock_pass_boundary},
    };

    /// Runs `pass` over `ssa` at the pass boundary, whether it changed it.
    fn marks(pass: &VolatileRegionsPass, ssa: &mut SsaFunction<MockTarget>) -> bool {
        run_mock_pass_boundary(ssa, "volatile regions", |ssa| {
            pass.run(
                ssa,
                &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
            ) == Ok(true)
        })
    }

    /// A function storing `7` at the symbol `address` and reading it back.
    fn store_and_reload(address: u32) -> SsaFunction<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        builder
            .in_block(0, |block| {
                let pointer = block.const_value(mock_ptr(), ConstValue::Symbol(address))?;
                let seven = block.const_value(mock_i32(), ConstValue::I32(7))?;
                block.store_indirect(pointer, seven, MockType::I32)?;
                let read = block.load_indirect(mock_i32(), pointer, MockType::I32)?;
                block.ret(Some(read))
            })
            .expect("store and reload");
        builder.finish().expect("function")
    }

    /// The accesses `ssa` marks volatile, in order.
    fn volatile_accesses(ssa: &SsaFunction<MockTarget>) -> Vec<bool> {
        let mut flags = Vec::new();
        for (_, _, instr) in ssa.iter_instructions() {
            instr
                .op()
                .for_each_addressed_access(|access| flags.push(access.qualifiers.volatile));
        }
        flags
    }

    /// **An access into a volatile region is volatile.** A store to the
    /// four bytes at `0x2000` and the reload after it, both inside the region
    /// `0x2000..0x2004`, are marked; the same accesses at `0x3000`, outside
    /// it, are not, and a region one byte short of the access still holds
    /// its first byte.
    #[test]
    fn accesses_into_a_volatile_region_are_volatile() {
        let pass =
            VolatileRegionsPass::new(Arc::new(VolatileRegions::new(iter::once(0x2000..0x2004))));
        let mut inside = store_and_reload(0x2000);
        assert!(marks(&pass, &mut inside));
        assert_eq!(volatile_accesses(&inside), vec![true, true]);
        let mut outside = store_and_reload(0x3000);
        assert!(!marks(&pass, &mut outside));
        assert_eq!(volatile_accesses(&outside), vec![false, false]);
        let edge =
            VolatileRegionsPass::new(Arc::new(VolatileRegions::new(iter::once(0x1ffd..0x2001))));
        let mut overlapping = store_and_reload(0x2000);
        assert!(marks(&edge, &mut overlapping));
        assert_eq!(volatile_accesses(&overlapping), vec![true, true]);
    }

    /// **Regions merge and answer by any byte.** Overlapping and adjacent
    /// ranges are one region, an empty one is none, and a range touches a
    /// region it shares a byte with and no other.
    #[test]
    fn regions_merge_and_answer_by_any_byte() {
        let regions = VolatileRegions::new([0x10..0x14, 0x30..0x30, 0x14..0x18, 0x12..0x16]);
        assert_eq!(regions.ranges, vec![0x10..0x18]);
        assert!(regions.touches(0x17..0x19));
        assert!(regions.touches(0x0c..0x11));
        assert!(!regions.touches(0x18..0x1c));
        assert!(!regions.touches(0x0c..0x10));
        assert!(!regions.touches(0x30..0x34));
        assert!(VolatileRegions::new(iter::once(0x30..0x30)).is_empty());
    }
}

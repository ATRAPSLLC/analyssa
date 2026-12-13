//! Transactional residual SSA builder for specialization.
//!
//! Constructs a fresh [`SsaFunction`] from specialized contexts without
//! mutating the source body in place. Every allocation checks the configured
//! residual budgets, preserves original instruction metadata and variable
//! roles, and verifies the completed graph with [`SsaVerifier`].

use std::collections::{BTreeMap, btree_map::Entry};

use crate::{
    analysis::{
        budget::{Budget, Exhaustion, WorkBudget},
        context::AnalysisContext,
        execution::{
            Address, Root, Value,
            specialize::domain::{CellKey, FlushPayload, FlushStore, SpecValue},
        },
        verifier::{SsaVerifier, VerifyLevel},
    },
    ir::{
        block::SsaBlock,
        function::SsaFunction,
        instruction::SsaInstruction,
        ops::{OperandRole, SsaOp},
        phi::{PhiNode, PhiOperand},
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    passes::residual::{ResidualRefusal, ResidualSize},
    pointer::PointerSize,
    target::Target,
};

/// Why emitting into the residual SSA function aborted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitError {
    /// A configured residual budget was exceeded.
    Exhausted(Exhaustion),
    /// A static address or value had no sound residual materialization.
    Unmaterializable,
    /// An internal variable or block lookup failed.
    MalformedSource,
}

impl From<Exhaustion> for EmitError {
    fn from(exhaustion: Exhaustion) -> Self {
        Self::Exhausted(exhaustion)
    }
}

/// Pre-allocated phi slots of one residual block.
#[derive(Debug, Clone)]
pub struct BlockPhis {
    /// Residual block id.
    pub block: usize,
    /// Residual phi result variables for live-in dynamic SSA variables, in
    /// canonical `SpecKey::dynamic_vars` order.
    pub var_phis: Vec<(SsaVarId, SsaVarId)>,
    /// Residual phi result variables for live forwarded dynamic memory cells,
    /// in canonical `SpecKey::dynamic_cells` order.
    pub cell_phis: Vec<(CellKey, SsaVarId)>,
}

/// Builds a fresh specialized [`SsaFunction`] incrementally under strict
/// residual size budgets.
pub struct ResidualBuilder<'a, T: Target> {
    /// The fresh residual function being constructed.
    function: SsaFunction<T>,
    /// Analysis context for address projection and machine pointer width.
    context: &'a AnalysisContext<'a>,
    /// Target pointer size for integer/address materialization.
    ptr_size: PointerSize,
    /// Residual size budgets enforced on every allocation.
    budget: WorkBudget,
    /// Entry stack pointer in the residual function, when the source had one.
    entry_sp: Option<(SsaVarId, T::Type)>,
    /// Mapping from kept root entry inputs `(source_var, residual_var)`.
    kept_inputs: Vec<(SsaVarId, SsaVarId)>,
    /// Recorded `ConstValue::Symbol` values by their static address so moved
    /// symbol addresses can be rematerialized via `Const` + `PtrAdd`.
    symbol_consts: BTreeMap<Address, (ConstValue<T>, T::Type)>,
    /// Running counts checked against `Budget::Residual*`.
    operations: usize,
    /// Running phi-operand count checked against `Budget::ResidualPhiOperands`.
    phi_operands: usize,
    /// Monotonic version counter per synthetic origin so every emitted variable
    /// has a unique `(origin, version)` pair.
    next_version: u32,
}

impl<'a, T: Target> ResidualBuilder<'a, T> {
    /// Starts a fresh residual builder mirroring `source`'s signature metadata.
    #[must_use]
    pub fn new(source: &SsaFunction<T>, context: &'a AnalysisContext<'a>) -> Self {
        let mut function = SsaFunction::new(source.num_args(), source.num_locals());
        function.set_kind(source.kind());
        if let Some(locals) = source.original_local_types() {
            function.set_original_local_types(locals.to_vec());
        }
        for (&origin, ty) in source.origin_types() {
            function.register_origin_type(origin, ty.clone());
        }
        Self {
            function,
            context,
            ptr_size: context.machine().ptr_size,
            budget: *context.budget(),
            entry_sp: None,
            kept_inputs: Vec::new(),
            symbol_consts: BTreeMap::new(),
            operations: 0,
            phi_operands: 0,
            next_version: 1,
        }
    }

    /// Returns the `(source_input, residual_input)` mapping for kept entry variables.
    #[must_use]
    pub fn kept_inputs(&self) -> &[(SsaVarId, SsaVarId)] {
        &self.kept_inputs
    }

    /// Returns the residual entry stack pointer variable, if any.
    #[must_use]
    pub fn entry_sp(&self) -> Option<SsaVarId> {
        self.entry_sp.as_ref().map(|(var, _)| *var)
    }

    /// Records a symbol constant at `address` so derived addresses under that
    /// symbol can be materialized into residual code if needed.
    pub fn record_symbol(&mut self, address: Address, constant: ConstValue<T>, ty: T::Type) {
        self.symbol_consts.entry(address).or_insert((constant, ty));
    }

    /// Allocates a kept entry variable in the residual function mirroring
    /// `source_var` from `source`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] when the residual variable budget trips,
    /// or [`EmitError::MalformedSource`] if `source_var` is missing in `source`.
    pub fn add_entry_input(
        &mut self,
        source: &SsaFunction<T>,
        source_var: SsaVarId,
        is_stack_pointer: bool,
    ) -> Result<SsaVarId, EmitError> {
        let variable = source
            .variable(source_var)
            .ok_or(EmitError::MalformedSource)?;
        let res_var = self.alloc_variable(
            variable.origin(),
            variable.version(),
            DefSite::entry(),
            variable.var_type().clone(),
        )?;
        if let Some(created) = self.function.variable_mut(res_var)
            && let Some(role) = variable.role()
        {
            created.set_role(role);
        }
        if is_stack_pointer {
            self.entry_sp = Some((res_var, variable.var_type().clone()));
        }
        self.kept_inputs.push((source_var, res_var));
        Ok(res_var)
    }

    /// Returns the residual variable type recorded for `var`, if it exists.
    #[must_use]
    pub fn var_type(&self, var: SsaVarId) -> Option<&T::Type> {
        self.function.variable(var).map(|v| v.var_type())
    }

    /// Allocates an empty basic block and returns its id.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] if `Budget::ResidualBlocks` is exceeded.
    pub fn alloc_block(&mut self) -> Result<usize, EmitError> {
        let id = self.function.block_count();
        let next = id.saturating_add(1);
        if let Some(exhausted) = self.budget.check(Budget::ResidualBlocks, next) {
            return Err(exhausted.into());
        }
        self.function.add_block(SsaBlock::new(id));
        Ok(id)
    }

    /// Pre-allocates a residual block with placeholder phi nodes for each
    /// dynamic variable and forwarded dynamic memory cell.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] if any residual budget is exceeded.
    pub fn alloc_context_block(
        &mut self,
        dynamic_vars: &[(SsaVarId, VariableOrigin, T::Type)],
        dynamic_cells: &[(CellKey, T::Type)],
    ) -> Result<BlockPhis, EmitError> {
        let block = self.alloc_block()?;
        let mut var_phis = Vec::with_capacity(dynamic_vars.len());
        let mut cell_phis = Vec::with_capacity(dynamic_cells.len());

        for (orig_var, origin, ty) in dynamic_vars {
            let version = self.take_version();
            let res_var = self.alloc_variable(*origin, version, DefSite::phi(block), ty.clone())?;
            self.add_phi_node(block, PhiNode::new(res_var, *origin))?;
            var_phis.push((*orig_var, res_var));
        }

        for (cell_key, ty) in dynamic_cells {
            let version = self.take_version();
            let res_var = self.alloc_variable(
                VariableOrigin::Phi,
                version,
                DefSite::phi(block),
                ty.clone(),
            )?;
            self.add_phi_node(block, PhiNode::new(res_var, VariableOrigin::Phi))?;
            cell_phis.push((*cell_key, res_var));
        }

        Ok(BlockPhis {
            block,
            var_phis,
            cell_phis,
        })
    }

    /// Appends incoming phi operands from `from_block` to `target_phis`.
    ///
    /// Duplicate edges from the same `from_block` carrying identical values are
    /// deduplicated so `SsaVerifier` sees one operand per predecessor.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] if `Budget::ResidualPhiOperands` trips.
    pub fn wire_phi_edge(
        &mut self,
        from_block: usize,
        target_phis: &BlockPhis,
        incoming_vars: &[SsaVarId],
        incoming_cells: &[SsaVarId],
    ) -> Result<(), EmitError> {
        let block = self
            .function
            .block_mut(target_phis.block)
            .ok_or(EmitError::MalformedSource)?;
        let expected = target_phis
            .var_phis
            .len()
            .saturating_add(target_phis.cell_phis.len());
        if block.phi_count() != expected
            || incoming_vars.len() != target_phis.var_phis.len()
            || incoming_cells.len() != target_phis.cell_phis.len()
        {
            return Err(EmitError::MalformedSource);
        }

        let mut added = 0usize;
        for (idx, &val) in incoming_vars
            .iter()
            .chain(incoming_cells.iter())
            .enumerate()
        {
            let phi = block.phi_mut(idx).ok_or(EmitError::MalformedSource)?;
            let already = phi
                .operands()
                .iter()
                .any(|op| op.predecessor() == from_block);
            if !already {
                phi.add_operand(PhiOperand::new(val, from_block));
                added = added.saturating_add(1);
            }
        }

        self.phi_operands = self.phi_operands.saturating_add(added);
        if let Some(exhausted) = self
            .budget
            .check(Budget::ResidualPhiOperands, self.phi_operands)
        {
            return Err(exhausted.into());
        }
        Ok(())
    }

    /// Emits a `SsaOp::Const` defining a fresh residual variable of type `ty`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] if residual budgets trip.
    pub fn emit_const(
        &mut self,
        block: usize,
        value: ConstValue<T>,
        ty: T::Type,
        original: T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        let instr_idx = self
            .function
            .block(block)
            .ok_or(EmitError::MalformedSource)?
            .instruction_count();
        let version = self.take_version();
        let dest = self.alloc_variable(
            VariableOrigin::Phi,
            version,
            DefSite::instruction(block, instr_idx),
            ty,
        )?;
        let instr = SsaInstruction::new(original, SsaOp::Const { dest, value });
        self.push_instruction(block, instr)?;
        Ok(dest)
    }

    /// Emits an integer conversion `SsaOp::IntConv` from `operand` to `target`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] if residual budgets trip.
    pub fn emit_int_conv(
        &mut self,
        block: usize,
        operand: SsaVarId,
        target: T::Type,
        unsigned: bool,
        original: T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        let instr_idx = self
            .function
            .block(block)
            .ok_or(EmitError::MalformedSource)?
            .instruction_count();
        let version = self.take_version();
        let dest = self.alloc_variable(
            VariableOrigin::Phi,
            version,
            DefSite::instruction(block, instr_idx),
            target.clone(),
        )?;
        let instr = SsaInstruction::new(
            original,
            SsaOp::IntConv {
                dest,
                operand,
                target,
                overflow_check: false,
                unsigned,
            },
        );
        self.push_instruction(block, instr)?;
        Ok(dest)
    }

    /// Materializes a [`SpecValue`] into a live residual `SsaVarId` in `block`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Unmaterializable`] if a static address has no sound
    /// materialization in the residual function, or [`EmitError::Exhausted`] if
    /// budgets trip.
    pub fn materialize_spec(
        &mut self,
        block: usize,
        spec: &SpecValue<T>,
        ty: &T::Type,
        original: &T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        match spec {
            SpecValue::Dynamic { var, .. } => Ok(*var),
            SpecValue::Static {
                residual: Some(var),
                ..
            } => Ok(*var),
            SpecValue::Static {
                value,
                residual: None,
            } => self.materialize_value(block, value, ty, original),
        }
    }

    /// Materializes a static [`Value`] into a live residual `SsaVarId` in `block`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Unmaterializable`] if the value cannot be expressed
    /// as a residual SSA value, or [`EmitError::Exhausted`] if budgets trip.
    pub fn materialize_value(
        &mut self,
        block: usize,
        value: &Value<T>,
        ty: &T::Type,
        original: &T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        match value {
            Value::Const(constant) => {
                self.emit_const(block, constant.clone(), ty.clone(), original.clone())
            }
            Value::Addr(address) => self.materialize_address(block, *address, ty, original),
            Value::Within { .. } | Value::Integer(_) | Value::StackDerived | Value::Unknown => {
                Err(EmitError::Unmaterializable)
            }
        }
    }

    /// Materializes a static [`Address`] into a live residual `SsaVarId` in `block`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Unmaterializable`] when no base value exists to
    /// form the address.
    pub fn materialize_address(
        &mut self,
        block: usize,
        address: Address,
        ty: &T::Type,
        original: &T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        match address.root() {
            Root::Stack => {
                let (sp, sp_ty) = self
                    .entry_sp
                    .as_ref()
                    .cloned()
                    .ok_or(EmitError::Unmaterializable)?;
                let ptr_ty = if T::is_pointer(ty) { ty.clone() } else { sp_ty };
                let ptr = if address.offset() == 0 {
                    sp
                } else {
                    self.emit_ptr_add(block, sp, address.offset(), ptr_ty, original.clone())?
                };
                self.coerce_pointer_result(block, ptr, ty, original)
            }
            Root::Number => {
                let bits = address.offset().cast_unsigned();
                let constant = match self.ptr_size {
                    PointerSize::Bit32 => ConstValue::U32(bits as u32),
                    _ => ConstValue::U64(bits),
                };
                self.emit_const(block, constant, ty.clone(), original.clone())
            }
            Root::Symbol => {
                if let Some((sym_const, sym_ty)) = self.symbol_consts.get(&address).cloned() {
                    let sym_var = self.emit_const(block, sym_const, sym_ty, original.clone())?;
                    return self.coerce_pointer_result(block, sym_var, ty, original);
                }
                // Check if any recorded symbol shares Root::Symbol so we can
                // form `PtrAdd(base_sym, delta)`.
                let base_match = self.symbol_consts.iter().find_map(|(&base_addr, (c, t))| {
                    if base_addr.root() == Root::Symbol
                        && base_addr.pointer_size() == address.pointer_size()
                    {
                        let delta = address
                            .linear_coordinate()
                            .checked_sub(base_addr.linear_coordinate())
                            .and_then(|d| i64::try_from(d).ok())?;
                        Some((c.clone(), t.clone(), delta))
                    } else {
                        None
                    }
                });
                if let Some((sym_const, sym_ty, delta)) = base_match {
                    let base_var =
                        self.emit_const(block, sym_const, sym_ty.clone(), original.clone())?;
                    let ptr = if delta == 0 {
                        base_var
                    } else {
                        let ptr_ty = if T::is_pointer(ty) {
                            ty.clone()
                        } else {
                            sym_ty
                        };
                        self.emit_ptr_add(block, base_var, delta, ptr_ty, original.clone())?
                    };
                    return self.coerce_pointer_result(block, ptr, ty, original);
                }
                // When the image relates numeric addresses to symbol space via
                // `number_offset`, invert `Numbers::address` to emit the exact
                // pointer-width numeric constant naming this image address.
                if let Some(shift) = self.context.image().and_then(|img| img.number_offset()) {
                    let coord = u128::from(address.offset().cast_unsigned());
                    let number = self
                        .ptr_size
                        .mask_unsigned_128(coord.wrapping_sub(i128::from(shift).cast_unsigned()));
                    if let Ok(physical) = u64::try_from(number)
                        && !self
                            .context
                            .disjoint_numeric()
                            .iter()
                            .any(|range| range.contains(&physical))
                    {
                        let constant = match self.ptr_size {
                            PointerSize::Bit32 => ConstValue::U32(physical as u32),
                            _ => ConstValue::U64(physical),
                        };
                        return self.emit_const(block, constant, ty.clone(), original.clone());
                    }
                }
                Err(EmitError::Unmaterializable)
            }
            Root::StackAligned {
                frame: None,
                at,
                bits,
            } => self.materialize_stack_aligned(block, at, bits, address.offset(), ty, original),
            Root::StackFrame(_)
            | Root::Heap(_)
            | Root::StackDerived { .. }
            | Root::StackAligned { frame: Some(_), .. }
            | Root::Opaque { .. } => Err(EmitError::Unmaterializable),
        }
    }

    /// Coerces a pointer-typed residual variable `ptr` to `ty` via `PtrToInt`
    /// when `ty` is an integer type, or returns `ptr` unchanged otherwise.
    fn coerce_pointer_result(
        &mut self,
        block: usize,
        ptr: SsaVarId,
        ty: &T::Type,
        original: &T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        let already_int = self
            .function
            .variable(ptr)
            .is_some_and(|v| T::is_integer(v.var_type()));
        if T::is_integer(ty) && !already_int {
            self.emit_single_def(block, ty.clone(), original.clone(), |dest| {
                SsaOp::PtrToInt {
                    dest,
                    operand: ptr,
                    target: ty.clone(),
                }
            })
        } else {
            Ok(ptr)
        }
    }

    /// Materializes a realigned entry-stack address `(sp + at) & !((1 << bits) - 1) + offset`.
    fn materialize_stack_aligned(
        &mut self,
        block: usize,
        at: i64,
        bits: u8,
        offset: i64,
        ty: &T::Type,
        original: &T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        if bits == 0 || u32::from(bits) >= self.ptr_size.bits() {
            return Err(EmitError::Unmaterializable);
        }
        let (sp, sp_ty) = self
            .entry_sp
            .as_ref()
            .cloned()
            .ok_or(EmitError::Unmaterializable)?;
        let int_ty =
            T::integer_type(self.ptr_size.bits(), false).ok_or(EmitError::Unmaterializable)?;
        let low_mask = 1u64
            .checked_shl(u32::from(bits))
            .and_then(|v| v.checked_sub(1))
            .ok_or(EmitError::Unmaterializable)?;
        let mask_bits = !low_mask;
        let mask_const = match self.ptr_size {
            PointerSize::Bit32 => {
                let lo = u32::try_from(mask_bits & u64::from(u32::MAX))
                    .map_err(|_| EmitError::Unmaterializable)?;
                ConstValue::U32(lo)
            }
            PointerSize::Bit64 => ConstValue::U64(mask_bits),
            _ => return Err(EmitError::Unmaterializable),
        };

        let ptr_ty = if T::is_pointer(ty) {
            ty.clone()
        } else {
            sp_ty.clone()
        };
        let base = if at == 0 {
            sp
        } else {
            self.emit_ptr_add(block, sp, at, sp_ty, original.clone())?
        };
        let as_int = self.emit_single_def(block, int_ty.clone(), original.clone(), |dest| {
            SsaOp::PtrToInt {
                dest,
                operand: base,
                target: int_ty.clone(),
            }
        })?;
        let mask_var = self.emit_const(block, mask_const, int_ty.clone(), original.clone())?;
        let aligned_int =
            self.emit_single_def(block, int_ty, original.clone(), |dest| SsaOp::And {
                dest,
                left: as_int,
                right: mask_var,
                flags: None,
            })?;
        let aligned_ptr =
            self.emit_single_def(block, ptr_ty.clone(), original.clone(), |dest| {
                SsaOp::IntToPtr {
                    dest,
                    operand: aligned_int,
                    target: ptr_ty.clone(),
                }
            })?;
        let final_ptr = if offset == 0 {
            aligned_ptr
        } else {
            self.emit_ptr_add(block, aligned_ptr, offset, ptr_ty, original.clone())?
        };
        self.coerce_pointer_result(block, final_ptr, ty, original)
    }

    /// Allocates one destination SSA variable and pushes a single-def instruction.
    fn emit_single_def(
        &mut self,
        block: usize,
        result_type: T::Type,
        original: T::OriginalInstruction,
        make_op: impl FnOnce(SsaVarId) -> SsaOp<T>,
    ) -> Result<SsaVarId, EmitError> {
        let instr_idx = self
            .function
            .block(block)
            .ok_or(EmitError::MalformedSource)?
            .instruction_count();
        let version = self.take_version();
        let dest = self.alloc_variable(
            VariableOrigin::Phi,
            version,
            DefSite::instruction(block, instr_idx),
            result_type,
        )?;
        self.push_instruction(block, SsaInstruction::new(original, make_op(dest)))?;
        Ok(dest)
    }

    /// Emits a `PtrAdd { base, offset }` instruction in `block`.
    fn emit_ptr_add(
        &mut self,
        block: usize,
        base: SsaVarId,
        offset: i64,
        result_type: T::Type,
        original: T::OriginalInstruction,
    ) -> Result<SsaVarId, EmitError> {
        let instr_idx = self
            .function
            .block(block)
            .ok_or(EmitError::MalformedSource)?
            .instruction_count();
        let version = self.take_version();
        let dest = self.alloc_variable(
            VariableOrigin::Phi,
            version,
            DefSite::instruction(block, instr_idx),
            result_type.clone(),
        )?;
        let op = SsaOp::PtrAdd {
            dest,
            base,
            index: None,
            stride: 0,
            offset,
            result_type,
        };
        self.push_instruction(block, SsaInstruction::new(original, op))?;
        Ok(dest)
    }

    /// Materializes a batch of buffered [`FlushStore`] operations into `block`
    /// in canonical order.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError`] if an address or payload cannot be materialized or
    /// if a residual budget trips.
    pub fn emit_flushes(
        &mut self,
        block: usize,
        flushes: Vec<FlushStore<T>>,
    ) -> Result<(), EmitError> {
        let ptr_ty = self.entry_sp.as_ref().map(|(_, ty)| ty.clone());
        for flush in flushes {
            let addr_var = match flush.addr_residual {
                Some(var) => var,
                None => {
                    let ty = ptr_ty.as_ref().unwrap_or(&flush.ty);
                    self.materialize_address(block, flush.key.address, ty, &flush.original)?
                }
            };
            let val_var = match flush.payload {
                FlushPayload::Residual(var) => var,
                FlushPayload::Static(value) => {
                    self.materialize_value(block, &value, &flush.ty, &flush.original)?
                }
            };
            let op = SsaOp::StoreIndirect {
                addr: addr_var,
                value: val_var,
                value_type: flush.ty,
                access: flush.access,
            };
            self.push_instruction(block, SsaInstruction::new(flush.original, op))?;
        }
        Ok(())
    }

    /// Clones `source_instr` from `source_fn`, remapping every used operand via
    /// `resolve_use` and allocating fresh residual SSA variables for every
    /// defined operand, returning `(orig_def, res_def)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError`] if any operand cannot be materialized or if
    /// residual budgets trip.
    pub fn emit_remapped(
        &mut self,
        block: usize,
        source_fn: &SsaFunction<T>,
        source_instr: &SsaInstruction<T>,
        mut resolve_use: impl FnMut(&mut Self, SsaVarId) -> Result<SsaVarId, EmitError>,
    ) -> Result<Vec<(SsaVarId, SsaVarId)>, EmitError> {
        let mut cloned = source_instr.duplicated();
        // First collect and resolve all uses before allocating defs so any
        // materialized constants/addresses precede the instruction in `block`.
        let mut use_map: BTreeMap<SsaVarId, SsaVarId> = BTreeMap::new();
        for used in cloned.op().uses() {
            if let Entry::Vacant(entry) = use_map.entry(used) {
                let resolved = resolve_use(self, used)?;
                entry.insert(resolved);
            }
        }

        let instr_idx = self
            .function
            .block(block)
            .ok_or(EmitError::MalformedSource)?
            .instruction_count();
        let mut defs: Vec<(SsaVarId, SsaVarId)> = Vec::new();
        let mut def_map: BTreeMap<SsaVarId, SsaVarId> = BTreeMap::new();
        for defined in cloned.op().defs() {
            if let Entry::Vacant(entry) = def_map.entry(defined) {
                let orig_var = source_fn
                    .variable(defined)
                    .ok_or(EmitError::MalformedSource)?;
                let version = self.take_version();
                let res_var = self.alloc_variable(
                    orig_var.origin(),
                    version,
                    DefSite::instruction(block, instr_idx),
                    orig_var.var_type().clone(),
                )?;
                if let Some(created) = self.function.variable_mut(res_var)
                    && let Some(role) = orig_var.role()
                {
                    created.set_role(role);
                }
                entry.insert(res_var);
                defs.push((defined, res_var));
            }
        }

        cloned.op_mut().visit_operands_mut(|role, slot| match role {
            OperandRole::Use => {
                if let Some(&mapped) = use_map.get(slot) {
                    *slot = mapped;
                }
            }
            OperandRole::Def | OperandRole::FlagsDef => {
                if let Some(&mapped) = def_map.get(slot) {
                    *slot = mapped;
                }
            }
        });

        self.push_instruction(block, cloned)?;
        Ok(defs)
    }

    /// Emits an unconditional jump from `block` to `target`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] if residual budgets trip.
    pub fn emit_jump(
        &mut self,
        block: usize,
        target: usize,
        original: T::OriginalInstruction,
    ) -> Result<(), EmitError> {
        self.push_instruction(block, SsaInstruction::new(original, SsaOp::Jump { target }))
    }

    /// Appends a raw instruction (such as a remapped terminator) to `block`.
    ///
    /// # Errors
    ///
    /// Returns [`EmitError::Exhausted`] if residual budgets trip.
    pub fn push_instruction(
        &mut self,
        block: usize,
        instr: SsaInstruction<T>,
    ) -> Result<(), EmitError> {
        self.operations = self.operations.saturating_add(1);
        if let Some(exhausted) = self
            .budget
            .check(Budget::ResidualOperations, self.operations)
        {
            return Err(exhausted.into());
        }
        let target = self
            .function
            .block_mut(block)
            .ok_or(EmitError::MalformedSource)?;
        target.add_instruction(instr);
        Ok(())
    }

    /// Finalizes, checks residual bounds, assigns instruction ids, and runs
    /// [`SsaVerifier`] at [`VerifyLevel::Full`].
    ///
    /// # Errors
    ///
    /// Returns [`EmitError`] if final residual bounds fail, or `Ok(Err(_))`
    /// if SSA verification rejects the constructed function.
    pub fn finish(mut self) -> Result<Result<SsaFunction<T>, ()>, EmitError> {
        self.function.assign_instr_ids();
        self.function.recompute_uses();
        if let Err(refusal) = ResidualSize::measure(&self.function, &self.budget, None) {
            return match refusal {
                ResidualRefusal::Exhausted(ex) => Err(EmitError::Exhausted(ex)),
                ResidualRefusal::Cancelled | ResidualRefusal::SizeOverflow => {
                    Err(EmitError::Unmaterializable)
                }
            };
        }
        let errors = SsaVerifier::new(&self.function).verify(VerifyLevel::Full);
        if !errors.is_empty() {
            return Ok(Err(()));
        }
        Ok(Ok(self.function))
    }

    /// Adds a phi node to `block` while tracking `Budget::ResidualOperations`.
    fn add_phi_node(&mut self, block: usize, phi: PhiNode) -> Result<(), EmitError> {
        self.operations = self.operations.saturating_add(1);
        if let Some(exhausted) = self
            .budget
            .check(Budget::ResidualOperations, self.operations)
        {
            return Err(exhausted.into());
        }
        let target = self
            .function
            .block_mut(block)
            .ok_or(EmitError::MalformedSource)?;
        target.add_phi(phi);
        Ok(())
    }

    /// Allocates a variable in `self.function` while checking
    /// `Budget::ResidualVariables`.
    fn alloc_variable(
        &mut self,
        origin: VariableOrigin,
        version: u32,
        def_site: DefSite,
        ty: T::Type,
    ) -> Result<SsaVarId, EmitError> {
        let next = self.function.variable_count().saturating_add(1);
        if let Some(exhausted) = self.budget.check(Budget::ResidualVariables, next) {
            return Err(exhausted.into());
        }
        Ok(self.function.create_variable(origin, version, def_site, ty))
    }

    /// Mints the next unique synthetic version number.
    fn take_version(&mut self) -> u32 {
        let v = self.next_version;
        self.next_version = self.next_version.saturating_add(1);
        v
    }
}

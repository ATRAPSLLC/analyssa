//! Calls through a constant function pointer are direct calls.
//!
//! An indirect call whose pointer folded to a known address - a function
//! pointer loaded from a read-only table, or `__libc_csu_init` calling through
//! a pointer its bounds pinned to one entry - calls exactly one function. Left
//! indirect, nothing that follows a call edge follows it: the callee's
//! signature binds no argument, the call graph has no edge, and the printer
//! writes `(*0x10ce0)(...)` for a call whose callee has a name.
//!
//! The rewrite asks the target which callable an address is
//! ([`TargetSymbols::method_at`](crate::target::TargetSymbols::method_at)), so it names the callee the way the host's own lift
//! does; a target that names none leaves the call as it is. A pointer that is a
//! symbol is resolved through [`TargetSymbols::symbol_address`](crate::target::TargetSymbols::symbol_address) first.
//!
//! A managed function pointer names its method rather than an address: CIL's
//! `ldftn Twice; calli int32(int32)` calls `Twice`, as `call Twice` does
//! ([`SsaOp::LoadFunctionPtr`]); `constrained. ldftn` names the constraint
//! type's implementation of a static virtual method, as `constrained. call`
//! does; and `ldvirtftn` names the implementation its object selects
//! ([`SsaOp::LoadVirtFunctionPtr`]), which a call handing that same object
//! first makes as `callvirt` does.
//!
//! # Soundness
//!
//! The pointer is a constant, so the call reaches that address on every path,
//! and a call through a pointer to an address is a call to the code there. A
//! managed pointer is the method it names, resolved as the call it rewrites to
//! resolves it; a virtual one only for the receiver it was resolved on, and a
//! call through it handing another object first stays indirect. The arguments,
//! destination and stated effects are kept as they are.

use rustc_hash::FxHashMap;

use crate::{
    Result,
    ir::{Callee, ConstValue, SsaEditOptions, SsaFunction, SsaOp, SsaVarId},
    scheduling::{FunctionPass, ModificationScope, PassEnv},
    target::Target,
};

/// Pass that turns calls through a constant function pointer into direct
/// calls.
///
/// Names the callee through [`TargetSymbols::method_at`](crate::target::TargetSymbols::method_at).
///
/// # Modification scope
///
/// [`ModificationScope::InstructionsOnly`] - replaces call operations and
/// never changes the CFG.
#[derive(Debug, Default, Clone, Copy)]
pub struct ConstantCallTargetPass;

impl ConstantCallTargetPass {
    /// Creates a new constant-call-target pass.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl<T> FunctionPass<T> for ConstantCallTargetPass
where
    T: Target,
    T::MethodRef: Send + Sync,
{
    /// Returns this pass's unique short name for logging.
    fn name(&self) -> &'static str {
        "constant-call-target"
    }

    /// Returns this pass's human-readable description.
    fn description(&self) -> &'static str {
        "Turn calls through a constant function pointer into direct calls"
    }

    /// Returns the IR scope this pass may modify.
    fn modification_scope(&self) -> ModificationScope {
        ModificationScope::InstructionsOnly
    }

    /// Reports whether this pass leaves the SSA form intact for the next pass.
    fn repairs_ssa(&self) -> bool {
        true
    }

    /// Rewrites every indirect call through a constant pointer into a direct call
    /// to the callable at that address.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The function to rewrite in place.
    /// * `env` - The pass environment: where events are recorded, naming the
    ///   method, and the context, budget and range facts the pass reads.
    ///
    /// # Returns
    ///
    /// `true` when at least one call was rewritten.
    fn run(&self, ssa: &mut SsaFunction<T>, env: &PassEnv<'_, T>) -> Result<bool> {
        let constants = ssa.find_constants();
        // What each managed function pointer names: the call through it, and
        // the receiver a virtual one was resolved on.
        let mut managed: FxHashMap<SsaVarId, (Callee<T>, Option<SsaVarId>)> = FxHashMap::default();
        for (_, _, instr) in ssa.iter_instructions() {
            match instr.op() {
                SsaOp::LoadFunctionPtr {
                    dest,
                    method,
                    constraint,
                } => {
                    let callee = match constraint {
                        None => Callee::Direct(method.clone()),
                        Some(constraint_type) => Callee::Constrained {
                            method: method.clone(),
                            constraint_type: constraint_type.clone(),
                            instance: false,
                        },
                    };
                    managed.insert(*dest, (callee, None));
                }
                SsaOp::LoadVirtFunctionPtr {
                    dest,
                    object,
                    method,
                } => {
                    managed.insert(*dest, (Callee::Virtual(method.clone()), Some(*object)));
                }
                _ => {}
            }
        }
        let mut rewrites: Vec<(usize, usize, SsaOp<T>)> = Vec::new();
        for (block_idx, instr_idx, instr) in ssa.iter_instructions() {
            let Some(call) = instr.op().as_call() else {
                continue;
            };
            let Some(fptr) = call.callee.fptr() else {
                continue;
            };
            let callee = match managed.get(&fptr) {
                Some((callee, None)) => Some(callee.clone()),
                Some((callee, Some(receiver))) => {
                    (call.args.first() == Some(receiver)).then(|| callee.clone())
                }
                None => {
                    let address = match constants.get(&fptr) {
                        Some(ConstValue::Symbol(symbol)) => {
                            T::symbol_address(symbol).map(i64::cast_unsigned)
                        }
                        Some(value) => value.as_u64(),
                        None => None,
                    };
                    address.and_then(T::method_at).map(Callee::Direct)
                }
            };
            let Some(callee) = callee else {
                continue;
            };
            // The call is made as it was, its arguments, result, effects and
            // tail call kept; only what it reaches is named.
            let mut direct = call.clone();
            direct.callee = callee;
            rewrites.push((block_idx, instr_idx, direct.into()));
        }
        if rewrites.is_empty() {
            return Ok(false);
        }
        let outcome = env.edit(ssa, SsaEditOptions::new(), |editor| {
            for (block_idx, instr_idx, op) in rewrites {
                editor.replace_instruction_op(block_idx, instr_idx, op)?;
            }
            Ok(true)
        });
        Ok(env.settle(outcome, "direct calls to constant targets", false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analysis::context::AnalysisContext,
        events::NullListener,
        ir::{CallData, SsaDefSpec, SsaFunctionBuilder, SsaVarId},
        testing::{MACHINE, MockTarget, MockType, mock_i32, mock_ptr, run_mock_pass_boundary},
    };

    /// A function calling through `pointer` and returning the result.
    fn calling(constant: bool) -> SsaFunction<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(1, 0);
        builder
            .in_block(0, |block| {
                let pointer: SsaVarId = if constant {
                    block.const_i64(SsaDefSpec::tmp(MockType::Ptr), 0x1000)?
                } else {
                    block.load_arg(mock_ptr(), 0)?
                };
                let result = block.emit_def(mock_i32(), |dest| {
                    SsaOp::from(CallData::new(
                        Some(dest),
                        Callee::Indirect {
                            fptr: pointer,
                            signature: 0,
                        },
                        Vec::new(),
                    ))
                })?;
                block.ret(Some(result))?;
                Ok(())
            })
            .expect("build block");
        builder.finish().expect("finish")
    }

    /// The calls `ssa` makes: `Some(method)` for a direct one, `None` for one
    /// through a pointer.
    fn calls(ssa: &SsaFunction<MockTarget>) -> Vec<Option<u32>> {
        ssa.iter_instructions()
            .filter_map(|(_, _, instr)| match instr.op() {
                SsaOp::Call(call) => Some(call.callee.direct().copied()),
                _ => None,
            })
            .collect()
    }

    /// A call through a pointer that holds a known address calls the callable
    /// there. The control is the same call through a pointer the caller
    /// supplies, which stays indirect.
    #[test]
    fn a_call_through_a_constant_pointer_is_a_direct_call() {
        let mut constant = calling(true);
        assert!(run_mock_pass_boundary(&mut constant, "constant", |ssa| {
            ConstantCallTargetPass.run(
                ssa,
                &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
            ) == Ok(true)
        }));
        assert_eq!(calls(&constant), vec![Some(0x1000)]);

        let mut supplied = calling(false);
        assert!(!run_mock_pass_boundary(&mut supplied, "supplied", |ssa| {
            ConstantCallTargetPass.run(
                ssa,
                &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
            ) == Ok(true)
        }));
        assert_eq!(calls(&supplied), vec![None]);
    }

    /// A function calling through the pointer `pointing` loads, handing the
    /// call its first argument, or its second where `other_receiver`.
    fn calling_managed(
        pointing: impl Fn(SsaVarId, SsaVarId) -> SsaOp<MockTarget>,
        other_receiver: bool,
    ) -> SsaFunction<MockTarget> {
        let mut builder = SsaFunctionBuilder::<MockTarget>::new(2, 0);
        builder
            .in_block(0, |block| {
                let object = block.load_arg(mock_ptr(), 0)?;
                let other = block.load_arg(mock_ptr(), 1)?;
                let pointer = block.emit_def(mock_ptr(), |dest| pointing(dest, object))?;
                let receiver = if other_receiver { other } else { object };
                let result = block.emit_def(mock_i32(), |dest| {
                    SsaOp::from(CallData::new(
                        Some(dest),
                        Callee::Indirect {
                            fptr: pointer,
                            signature: 0,
                        },
                        vec![receiver],
                    ))
                })?;
                block.ret(Some(result))?;
                Ok(())
            })
            .expect("build block");
        builder.finish().expect("finish")
    }

    /// **A call through a managed function pointer calls the method it
    /// names.** `ldftn Twice; calli` is `call Twice`; `constrained. ldftn`
    /// is the constraint type's implementation of a static virtual method,
    /// as `constrained. call` names it; `ldvirtftn` on an object, called
    /// with that object first, is `callvirt`. The control: a pointer
    /// `ldvirtftn` resolved on one object, called with another first,
    /// stays indirect, the implementation it holds being the first's.
    #[test]
    fn a_call_through_a_managed_function_pointer_calls_the_method_it_names() {
        let rewritten = |pointing: &dyn Fn(SsaVarId, SsaVarId) -> SsaOp<MockTarget>,
                         other_receiver: bool| {
            let mut ssa = calling_managed(pointing, other_receiver);
            let changed = run_mock_pass_boundary(&mut ssa, "managed", |ssa| {
                ConstantCallTargetPass.run(
                    ssa,
                    &PassEnv::new(&0u32, &NullListener, AnalysisContext::new(MACHINE)),
                ) == Ok(true)
            });
            let callee = ssa
                .iter_instructions()
                .find_map(|(_, _, instr)| match instr.op() {
                    SsaOp::Call(call) => Some(call.callee.clone()),
                    _ => None,
                })
                .expect("the call");
            (changed, callee)
        };
        let direct = |dest, _| SsaOp::LoadFunctionPtr {
            dest,
            method: 7,
            constraint: None,
        };
        assert_eq!(rewritten(&direct, false), (true, Callee::Direct(7)));
        let constrained = |dest, _| SsaOp::LoadFunctionPtr {
            dest,
            method: 7,
            constraint: Some(3),
        };
        assert_eq!(
            rewritten(&constrained, false),
            (
                true,
                Callee::Constrained {
                    method: 7,
                    constraint_type: 3,
                    instance: false,
                }
            )
        );
        let virtual_pointer = |dest, object| SsaOp::LoadVirtFunctionPtr {
            dest,
            object,
            method: 7,
        };
        assert_eq!(
            rewritten(&virtual_pointer, false),
            (true, Callee::Virtual(7))
        );
        let (changed, callee) = rewritten(&virtual_pointer, true);
        assert!(!changed, "another receiver");
        assert!(matches!(callee, Callee::Indirect { .. }));
    }
}

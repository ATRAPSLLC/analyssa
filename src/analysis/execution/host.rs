//! What a host tells static execution about the functions a program calls.
//!
//! One function cannot say what another does, so a call is where execution
//! asks the host. There are three answers, tried in order:
//!
//! 1. **A body.** The host hands over the callee's SSA and says which argument
//!    each of its parameters receives, and the call is executed in place, on
//!    the caller's actual arguments and in the caller's memory. The callee's
//!    stack pointer is the caller's at the call moved by what the call itself
//!    pushes, so arguments the caller left on the stack are where the callee
//!    reads them.
//! 2. **A model.** A function the host knows by what it does rather than by a
//!    body - an import, a runtime helper - as a [`CallModel`].
//!    [`LibraryModel`] covers the C library's memory, string and allocation
//!    functions, and a host maps its imports onto it or writes its own.
//! 3. **An address.** For a call through a pointer the execution knows, the
//!    host names the function at that address, and the call is answered as a
//!    direct one.
//!
//! A virtual call names a method its receiver may override, so the named
//! method is not necessarily the one that runs. Execution answers it only
//! when the host resolves the receiver to an implementation
//! ([`CallResolver::dispatch`]), and then as a direct call to that.
//! Constrained calls use [`CallResolver::dispatch_constrained`] to select an
//! implementation or adapter by the constraint type while retaining the
//! original argument shape, including an instance receiver's address.
//!
//! A [`crate::ir::CallData::tail`] transfer releases its caller's private stack
//! before any body or model runs. The callee inherits the enclosing return
//! continuation and occupies the same call depth. ABI binding still reads the
//! caller's actual operand values; a pointer into retired caller storage does
//! not keep its contents alive. Root SSA observations remain attached to the
//! original entry activation rather than to whichever callee occupies depth one.
//!
//! A call with no body or model answer honors a complete purity promise on
//! the call instruction. It preserves memory and allocation lifetimes, while
//! an unknown return can retain stack-pointer provenance. Other unanswered
//! calls may write any memory the execution cannot keep private.

use std::{fmt, ops::Range, sync::Arc};

pub use crate::model::{
    BitOp32Kind, Computation, KernelError, LibraryModel, MathUnaryKind, ModelValue,
    ProtectionResult, SliceKind, StringBound, StringResult, TextEncoding, TrimKind, ValuePredicate,
};
use crate::{
    analysis::{
        Machine,
        budget::Exhaustion,
        consts::{Destination, OperandLayout},
        execution::{
            ArgumentBindings, BranchContinuation, BranchSite, CallValues, CodeMemory, EnteredCode,
            EntrySite, InstructionSources, MachineEffects, MemoryWriteGuard, ModelCall,
            RealignedExtent, ReturnBinding, ReturnContract, RootCongruence,
            access::Access,
            arguments::PhysicalArgument,
            dependence::{Carried, Dependence},
            facts::StorageObject,
            inputs::InputIndex,
            memory::{Memory, MemoryRefusal, Writing},
            register,
            scalar::Scalar,
            span::Span,
            uses::UseTrace,
            value::{Address, Value},
        },
    },
    ir::{
        CallAccess, CallEffects, CallInputKey,
        function::SsaFunction,
        instruction::SsaInstruction,
        integer::IntegerType,
        ops::SsaOp,
        variable::{SsaVarId, VariableOrigin},
    },
    pointer::PointerSize,
    target::{Target, TypeLayout},
};

/// One call, as the host is asked about it: the calling function and where
/// in it the call stands.
pub struct CallSite<'a, T: Target> {
    /// The calling function.
    pub caller: &'a SsaFunction<T>,
    /// The method the calling function is, when known: the method a call
    /// entered it as, or the one the execution was started with
    /// ([`StaticExecution::with_method`](crate::analysis::execution::StaticExecution::with_method)).
    pub caller_method: Option<&'a T::MethodRef>,
    /// The block holding the call.
    pub block: usize,
    /// The call's index in the block.
    pub instruction: usize,
}

// By hand: a derive would ask `T` to be `Copy`, and only the reference is
// copied.
impl<T: Target> Clone for CallSite<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Target> Copy for CallSite<'_, T> {}

/// Where a callee's stack pointer starts, relative to its caller's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallStack {
    /// The caller's value holding its stack pointer at the call, or `None`
    /// for the pointer the caller's activation was entered with: a function
    /// that never names its stack pointer has no value of it, and the depth
    /// its host measured places the stack all the same.
    pub stack_pointer: Option<SsaVarId>,
    /// What the call adds to it before the callee runs: minus the size of a
    /// return address a call instruction pushes, zero where the return
    /// address goes to a register.
    pub adjustment: i64,
}

/// A measured call frame available while constructing native input bindings.
struct StackBindings<'a> {
    /// Caller memory, including stores retained by the lifted body.
    memory: &'a mut Memory,
    /// The callee's actual entry stack pointer in that memory.
    entry: Address,
    /// Target layout and byte order.
    access: Access<'a>,
}

/// Which caller input supplied one bound callee parameter in [`ParameterBindings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterSource {
    /// Bound from ordinary call argument `index`.
    Argument(usize),
    /// Bound from implicit call input `index`.
    Implicit(usize),
    /// Bound from shared stack memory or another non-direct source.
    Other,
}

/// What the explorer binds one call's parameters from: its arguments, the
/// implicit inputs it captured with their keyed lookup, and the caller's
/// memory with the callee's entry stack pointer.
pub struct CallBinding<'a, T: Target> {
    /// Actual values at this call, borrowed until callee entry.
    pub arguments: &'a [Value<T>],
    /// The separately captured implicit values and their keyed lookup, when
    /// the call has any.
    pub implicit: Option<(&'a [Value<T>], &'a InputIndex)>,
    /// Caller memory and the measured callee entry stack pointer,
    /// and the target layout.
    pub stack: Option<(&'a mut Memory, Option<Address>, Access<'a>)>,
}

/// How the executor lends [`ParameterBindings`] to a host.
///
/// The host-facing binds are inherent; building the bindings from the
/// explorer's call state and attaching its use obligations and physical
/// carriers stay with the executor.
pub trait ExecutorParameters<'a, T: Target> {
    /// Binds a call from what the explorer lends it. Only a measured shared
    /// stack is attached, never an invented callee frame.
    fn of_call(binding: CallBinding<'a, T>) -> Self;

    /// Tracks physical entry accesses in every active call obligation.
    #[must_use]
    fn with_uses(self, uses: Option<&'a UseTrace>) -> Self;

    /// Attaches the carriers belonging to the actual logical argument view.
    #[must_use]
    fn with_physical(self, physical: Option<&'a [PhysicalArgument<T>]>) -> Self;

    /// States what else is known of the ordinary arguments and the implicit
    /// inputs ([`Carried`]), by position: a parameter bound from one depends
    /// on the launch alike ([`ParameterBindings::dependence`]) and spans
    /// what it spans read at the parameter's width
    /// ([`ParameterBindings::spans`]).
    #[must_use]
    fn with_carried(self, ordinary: &'a [Carried], implicit: &'a [Carried]) -> Self;

    /// The values bound alongside their originating caller input source, in
    /// the host's binding order.
    fn finish_with_sources(self) -> Vec<(SsaVarId, Value<T>, ParameterSource)>;
}

impl<'a, T: Target> ExecutorParameters<'a, T> for ParameterBindings<'a, T> {
    fn of_call(binding: CallBinding<'a, T>) -> Self {
        let (implicit, input_index) = binding
            .implicit
            .map_or((&[][..], None), |(values, index)| (values, Some(index)));
        Self {
            arguments: binding.arguments,
            physical: None,
            uses: None,
            implicit,
            input_index,
            values: Vec::new(),
            sources: Vec::new(),
            argument_carried: &[],
            implicit_carried: &[],
            dependence: Vec::new(),
            spans: Vec::new(),
            exhaustion: None,
            stack: binding.stack.and_then(|(memory, entry, access)| {
                entry.map(|entry| StackBindings {
                    memory,
                    entry,
                    access,
                })
            }),
        }
    }

    fn with_uses(mut self, uses: Option<&'a UseTrace>) -> Self {
        self.uses = uses;
        self
    }

    fn with_physical(mut self, physical: Option<&'a [PhysicalArgument<T>]>) -> Self {
        self.physical = physical;
        self
    }

    fn with_carried(mut self, ordinary: &'a [Carried], implicit: &'a [Carried]) -> Self {
        self.argument_carried = ordinary;
        self.implicit_carried = implicit;
        self
    }

    fn finish_with_sources(self) -> Vec<(SsaVarId, Value<T>, ParameterSource)> {
        self.values
            .into_iter()
            .zip(self.sources)
            .map(|((var, val), src)| (var, val, src))
            .collect()
    }
}

/// The construction of one callee's actual input values.
///
/// An [`CallResolver::parameters`] implementation visits the callee's inputs
/// and calls [`Self::bind`] for each justified argument pairing or
/// [`Self::bind_implicit`] for a host-defined hidden input. Missing arguments
/// leave the input unknown.
///
/// The executor owns construction and publication. A memory refusal or
/// configured staging exhaustion stops the invocation and discards every
/// binding; ignoring a returned `false` cannot publish a partial frame.
///
/// # Examples
///
/// A call whose sole operand carries the callee's second declared parameter
/// binds that input explicitly.
///
/// ```rust
/// use analyssa::{
///     analysis::{context::AnalysisContext, execution::{
///         CallResolver, CallSite, CodeRelifter, ParameterBindings, ProcessEnvironment,
///         StaticExecution,
///     }},
///     ir::{Callee, ConstValue, function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
///         variable::{DefSite, VariableOrigin}},
///     testing::{MACHINE, MockTarget, MockType},
/// };
///
/// struct Host { callee: SsaFunction<MockTarget> }
/// impl ProcessEnvironment<MockTarget> for Host {}
/// impl CodeRelifter<MockTarget> for Host {}
/// impl CallResolver<MockTarget> for Host {
///     fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
///         (*method == 5).then_some(&self.callee)
///     }
///     fn parameters(&self, _: CallSite<'_, MockTarget>, _: &u32,
///         body: &SsaFunction<MockTarget>, bindings: &mut ParameterBindings<'_, MockTarget>) {
///         for variable in body.variables() {
///             if variable.version() == 0 && variable.origin() == VariableOrigin::Argument(1) {
///                 bindings.bind(variable.id(), 0);
///             }
///         }
///     }
/// }
/// let mut callee = SsaFunctionBuilder::<MockTarget>::new(2, 0);
/// let input = callee.function_mut().create_variable(
///     VariableOrigin::Argument(1), 0, DefSite::entry(), MockType::I64);
/// callee.in_block(0, |block| block.ret(Some(input)))?;
/// let host = Host { callee: callee.finish()? };
/// let mut caller = SsaFunctionBuilder::<MockTarget>::new(0, 0);
/// caller.in_block(0, |block| {
///     let value = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(42))?;
///     let answer = block.call(SsaDefSpec::tmp(MockType::I64), Callee::Direct(5), vec![value])?;
///     block.ret(Some(answer))
/// })?;
/// let caller = caller.finish()?;
/// let context = AnalysisContext::new(MACHINE);
/// let facts = StaticExecution::new(&caller, &context).with_host(&host).run();
/// assert!(facts.is_complete());
/// assert_eq!(facts.returned().and_then(|value| value.constant()), Some(&ConstValue::I64(42)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ParameterBindings<'a, T: Target> {
    /// Actual enclosing and newly entered call obligations, shared across paths.
    uses: Option<&'a UseTrace>,
    /// Physical carriers supplied by one explicit logical argument projection.
    physical: Option<&'a [PhysicalArgument<T>]>,
    /// Actual values at this call, borrowed until callee entry.
    arguments: &'a [Value<T>],
    /// Captured hidden values, disjoint from the ordinary argument prefix.
    implicit: &'a [Value<T>],
    /// Host-defined semantic slots in the implicit slice.
    input_index: Option<&'a InputIndex>,
    /// Input copies in the host's binding order.
    values: Vec<(SsaVarId, Value<T>)>,
    /// Caller input source corresponding to each entry in `values`.
    sources: Vec<ParameterSource>,
    /// What else is known of each ordinary argument.
    argument_carried: &'a [Carried],
    /// What else is known of each implicit input.
    implicit_carried: &'a [Carried],
    /// The inputs bound from a value depending on the launch, with how.
    dependence: Vec<(SsaVarId, Dependence)>,
    /// The inputs bound from a value with a span, with the span.
    spans: Vec<(SsaVarId, Span)>,
    /// Configured staging exhaustion retained until the executor rejects the invocation.
    exhaustion: Option<Exhaustion>,
    /// Measured shared stack, absent when the host supplied no valid mapping.
    stack: Option<StackBindings<'a>>,
}

impl<'a, T: Target> ParameterBindings<'a, T> {
    /// Binds a native entry read from its actual physical carrier before logical narrowing.
    ///
    /// The host proves that this position and parameter share a physical register.
    /// The logical model view may be narrower; it cannot erase established upper
    /// carrier bits or invent them. Missing or unsupported carriers remain unknown.
    pub fn bind_physical_register_view(
        &mut self,
        parameter: SsaVarId,
        argument: usize,
        target: &T::Type,
        machine: Machine,
    ) {
        if let Some(physical) = self.physical.and_then(|values| values.get(argument)) {
            let view = register::read(&physical.value, physical.layout, target, machine);
            let carried = self.argument_carried(argument).viewed(
                Self::layout_bits(physical.layout),
                Self::bits(target, machine),
            );
            self.push(
                parameter,
                view,
                carried,
                ParameterSource::Argument(argument),
            );
        }
    }

    /// Returns whether this call has a measured caller-to-callee stack mapping.
    ///
    /// A detached callee stack supplies no knowledge of caller memory. Hosts
    /// may still bind independently justified ordinary or implicit values.
    #[must_use]
    pub const fn has_stack(&self) -> bool {
        self.stack.is_some()
    }

    /// Stages an actual argument's bytes at an ABI-proven callee-stack offset.
    ///
    /// `offset` is relative to the callee's entry stack pointer. `layout` states
    /// the actual stored representation, including width; it is not a nominal
    /// parameter declaration. This reconstructs scalar-promoted argument
    /// stores while retaining other bytes already present in caller memory.
    /// Stage every argument before calling [`Self::bind_stack`].
    ///
    /// The host must justify the location and the value's validity at this
    /// call. An absent argument or shared mapping stages nothing. Returns
    /// `false` on a memory refusal or configured storage exhaustion. Ignoring
    /// failure cannot publish the invocation's facts or resume stack access.
    #[must_use]
    pub fn stage_stack(&mut self, argument: usize, offset: i64, layout: TypeLayout) -> bool {
        if self.exhaustion.is_some() {
            return false;
        }
        let (Some(stack), Some(value)) = (self.stack.as_mut(), self.arguments.get(argument)) else {
            if let Some(uses) = &self.uses {
                uses.unresolved();
            }
            return true;
        };
        let Some(address) = stack.entry.moved(offset, stack.access.ptr_size()) else {
            stack.memory.refuse(MemoryRefusal::AddressRange);
            return false;
        };
        // The staged bytes hold what the argument holds of the launch.
        let held = self
            .argument_carried
            .get(argument)
            .map_or_else(Dependence::default, |carried| carried.dependence);
        stack.memory.begin_operation(Writing::storing(held));
        let stored =
            stack
                .access
                .store_layout(stack.memory, &Value::Addr(address), value, layout, None);
        stack.memory.begin_operation(Writing::default());
        if let Err(exhaustion) = stored {
            self.exhaustion = Some(exhaustion);
            return false;
        }
        if let Some(uses) = &self.uses {
            if let Some(storage) = layout.storage_layout(stack.access.ptr_size()) {
                uses.access(address, storage.bytes());
            } else {
                uses.unresolved();
            }
        }
        stack.memory.refusal().is_none()
    }

    /// Binds the value read from an ABI-proven callee-stack location.
    ///
    /// Reads `ty`'s exact storage layout from the callee's entry pointer plus
    /// `offset`, using the target's byte order. Wider, narrower and overlapping
    /// argument stores therefore supply bytes rather than becoming wrongly
    /// typed whole parameter values. Missing mapping, layout or contents keep
    /// the input unknown. Ordinary and implicit binding order is preserved.
    ///
    /// The host must justify this input's entry location and actual read type.
    /// Returns `false` on a memory refusal or retained staging exhaustion.
    /// The executor rejects the invocation even if the host ignores failure.
    #[must_use]
    pub fn bind_stack(&mut self, parameter: SsaVarId, offset: i64, ty: &T::Type) -> bool {
        if self.exhaustion.is_some() {
            return false;
        }
        let mut held = Dependence::Fixed;
        let mut span = None;
        let value = match self.stack.as_mut() {
            Some(stack) => {
                let Some(address) = stack.entry.moved(offset, stack.access.ptr_size()) else {
                    stack.memory.refuse(MemoryRefusal::AddressRange);
                    return false;
                };
                match stack.access.load_with_footprint(
                    stack.memory,
                    &Value::Addr(address),
                    ty,
                    None,
                ) {
                    Ok(read) => {
                        held = read
                            .footprint
                            .map_or(Dependence::Fixed, |(address, bytes)| {
                                stack.memory.launch_read(address, bytes, Dependence::Fixed)
                            });
                        // A value staged whole keeps the span its caller
                        // knew of it, as one handed in a register does.
                        span = read
                            .footprint
                            .and_then(|(address, bytes)| stack.memory.stored_span(address, bytes));
                        if let Some(uses) = &self.uses {
                            if let Some((address, bytes)) = read.footprint {
                                uses.access(address, bytes);
                            } else {
                                uses.unresolved();
                            }
                        }
                        read.value
                    }
                    Err(reason) => {
                        stack.memory.refuse(reason);
                        return false;
                    }
                }
            }
            None => {
                if let Some(uses) = &self.uses {
                    uses.unresolved();
                }
                Value::Unknown
            }
        };
        self.push(
            parameter,
            value,
            Carried {
                dependence: held,
                span,
            },
            ParameterSource::Other,
        );
        true
    }

    /// Copies actual argument `argument` into callee SSA input `parameter`.
    ///
    /// The host supplies a valid input id in the body it returned and a pairing
    /// justified by the call's ABI or declared signature. Repeated bindings are
    /// applied in emission order, with the last one taking precedence.
    /// An absent argument adds no binding, preserving the callee's unknown
    /// input.
    pub fn bind(&mut self, parameter: SsaVarId, argument: usize) {
        if let Some(value) = self.arguments.get(argument) {
            self.push(
                parameter,
                value.clone(),
                self.argument_carried(argument),
                ParameterSource::Argument(argument),
            );
        }
    }

    /// Binds the low integer bits of a host-justified physical register argument.
    ///
    /// The host must establish that `parameter` reads the same physical register
    /// as `argument`, with `source` describing the caller's representation and
    /// `target` the callee's. Equal or narrower scalar integer reads use the
    /// shared typed conversion kernel. Wider reads, absent layouts and noninteger
    /// representations add no binding; this method never invents upper bits.
    /// Partial integer facts and possible private-stack provenance follow the
    /// same conversion rules as an executed integer conversion. An absent
    /// argument adds no binding. Repeated bindings use emission order.
    pub fn bind_integer_register(
        &mut self,
        parameter: SsaVarId,
        argument: usize,
        source: OperandLayout,
        target: &T::Type,
        machine: Machine,
    ) {
        let Some(destination) =
            T::type_layout(target, machine.ptr_size).map(Destination::from_type_layout)
        else {
            return;
        };
        let Some((source_type, target_type)) =
            source.scalar_integer().zip(destination.scalar_integer())
        else {
            return;
        };
        if target_type.bits() > source_type.bits() {
            return;
        }
        let Some(value) = self.arguments.get(argument) else {
            return;
        };
        let conversion = SsaOp::IntConv {
            dest: parameter,
            operand: parameter,
            target: target.clone(),
            unsigned: true,
            overflow_check: false,
        };
        let converted = Scalar::new(machine).evaluate_with_operand_layouts(
            &conversion,
            destination,
            |_| value.clone(),
            |_| source,
        );
        let carried = self
            .argument_carried(argument)
            .viewed(Some(source_type.bits()), Some(target_type.bits()));
        self.push(
            parameter,
            converted,
            carried,
            ParameterSource::Argument(argument),
        );
    }

    /// Binds a host-justified physical register through its actual typed view.
    ///
    /// The host must prove that `argument` and `parameter` name the same physical
    /// register. `source` describes the caller's carrier and `target` describes
    /// the callee's read. Equal or narrower integers retain their low bits;
    /// vector reshapes and low floating lanes use the shared typed evaluator.
    /// This operation never widens a carrier or numerically promotes a float.
    ///
    /// Missing layouts and unsupported views bind an unknown value while
    /// retaining possible private-stack provenance. An absent argument adds no
    /// binding. Repeated bindings use emission order.
    pub fn bind_register_view(
        &mut self,
        parameter: SsaVarId,
        argument: usize,
        source: Option<TypeLayout>,
        target: &T::Type,
        machine: Machine,
    ) {
        if let Some(value) = self.arguments.get(argument) {
            let view = register::read(value, source, target, machine);
            let carried = self
                .argument_carried(argument)
                .viewed(Self::layout_bits(source), Self::bits(target, machine));
            self.push(
                parameter,
                view,
                carried,
                ParameterSource::Argument(argument),
            );
        }
    }

    /// Copies semantic input `key` into a justified callee SSA input.
    ///
    /// Keys use the host's contract, independently of ordinary argument indices.
    /// The last occurrence of a repeated key supplies the value. A missing key
    /// leaves the input unknown. The host must establish that this
    /// key denotes the input under the callee's ABI or runtime contract.
    ///
    pub fn bind_implicit(&mut self, parameter: SsaVarId, key: CallInputKey) {
        if let Some((index, value)) = self.implicit_input(key) {
            self.push(
                parameter,
                value.clone(),
                self.implicit_carried(index),
                ParameterSource::Implicit(index),
            );
        }
    }

    /// Binds a keyed physical register through its actual typed view.
    ///
    /// The host must prove that `key` carries the register read by `parameter`.
    /// The key resolves in the implicit input domain, independently of ordinary
    /// argument positions, with the last occurrence taking precedence. `source`
    /// and `target` describe the caller's carrier and the callee's read.
    /// Conversion and unsupported-view provenance follow [`Self::bind_register_view`].
    /// An absent key adds no binding.
    pub fn bind_implicit_register_view(
        &mut self,
        parameter: SsaVarId,
        key: CallInputKey,
        source: Option<TypeLayout>,
        target: &T::Type,
        machine: Machine,
    ) {
        if let Some((index, value)) = self.implicit_input(key) {
            let view = register::read(value, source, target, machine);
            let carried = self
                .implicit_carried(index)
                .viewed(Self::layout_bits(source), Self::bits(target, machine));
            self.push(parameter, view, carried, ParameterSource::Implicit(index));
        }
    }

    /// Returns configured staging exhaustion before any frame is published.
    pub const fn exhaustion(&self) -> Option<Exhaustion> {
        self.exhaustion
    }

    /// The inputs bound from a value depending on the process launch, with
    /// how they depend on it: an argument or implicit input the call holds
    /// so, or stack bytes holding what depends on it.
    #[must_use]
    pub fn dependence(&self) -> &[(SsaVarId, Dependence)] {
        &self.dependence
    }

    /// The inputs bound from a value with a span ([`Span`]), with the span
    /// read at the input's width.
    #[must_use]
    pub fn spans(&self) -> &[(SsaVarId, Span)] {
        &self.spans
    }

    /// The values bound, in the host's binding order.
    pub fn finish(self) -> Vec<(SsaVarId, Value<T>)> {
        self.values
    }

    /// Binds `parameter` to `value`, with what else is known of it.
    fn push(
        &mut self,
        parameter: SsaVarId,
        value: Value<T>,
        carried: Carried,
        source: ParameterSource,
    ) {
        if carried.dependence != Dependence::Fixed {
            self.dependence.push((parameter, carried.dependence));
        }
        if let Some(span) = carried.span {
            self.spans.push((parameter, span));
        }
        self.values.push((parameter, value));
        self.sources.push(source);
    }

    /// What else is known of ordinary argument `argument`.
    fn argument_carried(&self, argument: usize) -> Carried {
        self.argument_carried
            .get(argument)
            .copied()
            .unwrap_or_default()
    }

    /// What else is known of the implicit input at `index`.
    fn implicit_carried(&self, index: usize) -> Carried {
        self.implicit_carried
            .get(index)
            .copied()
            .unwrap_or_default()
    }

    /// The width a value of type `target` is read at as a number
    /// ([`Self::layout_bits`]).
    fn bits(target: &T::Type, machine: Machine) -> Option<u32> {
        Self::layout_bits(T::type_layout(target, machine.ptr_size))
    }

    /// The width a value of `layout` is read at as a number: a pointer's
    /// that of the integer it converts to.
    fn layout_bits(layout: Option<TypeLayout>) -> Option<u32> {
        layout
            .and_then(TypeLayout::integer_conversion_type)
            .map(IntegerType::bits)
    }

    /// The implicit input `key` names, with its position.
    fn implicit_input(&self, key: CallInputKey) -> Option<(usize, &'a Value<T>)> {
        let index = self.input_index?.get(key)?;
        Some((index, self.implicit.get(index)?))
    }
}

/// One cell of a process launch ([`Launch`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchCell {
    /// Bytes the launch states, lowest address first.
    Bytes(Vec<u8>),
    /// An address the launch states, a pointer-width word: an argument
    /// string's, an object of the image's.
    Address(Address),
    /// This many bytes the launch holds without stating them: a random seed,
    /// a user id.
    Unknown(usize),
}

/// How what one cell of a launch holds varies between the launches the
/// program may be started with ([`Launch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CellVariation {
    /// Every launch holds the same there, where its vectors put the cell: a
    /// key of the auxiliary vector, a terminator, what the kernel states of
    /// the image.
    Same,
    /// The number of entries the vector at this index of
    /// [`Launch::vectors`] holds: the argument count.
    Count(usize),
    /// Another launch may hold anything else: an argument, a variable of
    /// the environment, a string's address, a random seed, a user id.
    Varies,
}

/// The process launch a root the kernel starts finds above its entry stack
/// pointer, as its host states one launch of the many the program may be
/// started with: the argument count, the argument and environment vectors,
/// the auxiliary vector and the strings they point at, each cell at its
/// offset from the entry stack pointer ([`ProcessEnvironment::launch`]).
///
/// The vectors lie one after another, each a run of pointer-width entries
/// ended by a null one. Another launch's vector may hold more or fewer
/// entries, so a cell past a vector's terminator lies a word further on per
/// entry more: what a cell holds is the same in every launch where it says
/// so ([`CellVariation`]) at the place the vectors before it put it, not at
/// its offset from the entry stack pointer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Launch {
    /// The cells, by their offset from the entry stack pointer, with how
    /// what each holds varies.
    pub cells: Vec<(i64, LaunchCell, CellVariation)>,
    /// The null-terminated vectors, in the order they lie, each by the
    /// offsets of its first entry and of its terminator from the entry stack
    /// pointer.
    pub vectors: Vec<Range<i64>>,
}

/// The objects of storage outside the heap one root's run addresses, as its
/// host states them ([`ProcessEnvironment::object_extents`]).
///
/// The table is the host's own, handed to the run's memory for the run's
/// lifetime, so it holds what it answers rather than borrowing it.
pub trait ObjectExtents: fmt::Debug + Send + Sync {
    /// The object `address` lies in, where the host states one, with where
    /// its extent comes from.
    fn object(&self, address: Address) -> Option<StorageObject>;
}

/// What a host knows about the functions a program calls.
///
/// Every method has a default that knows nothing, so a host implements only
/// what it can answer; `()` knows nothing at all.
/// Call resolution, library models, and ABI argument/return binding hooks for
/// [`StaticExecution`](crate::analysis::execution::StaticExecution).
///
/// Every method defaults to knowing nothing, so a host implements only what it
/// can answer.
pub trait CallResolver<T: Target> {
    /// The registers the selected model leaves its result in, once at its
    /// call: what the call's keyed outputs read. The default states none,
    /// and every keyed output of the call is unknown; the call's own result
    /// keeps its separately checked return binding.
    fn model_machine_effects(
        &self,
        _site: CallSite<'_, T>,
        _method: &T::MethodRef,
        _model: &dyn CallModel<T>,
    ) -> MachineEffects {
        MachineEffects::default()
    }

    /// Returns whether call effects that execution leaves unevaluated are admissible.
    ///
    /// Execution asks before an unanswered call's conservative fallback, and
    /// before a call stated never to return skips its body where a handler
    /// may catch its raise or where its callee's code is no body that admits
    /// ([`CodeRelifter::admit_code_source`]): termination alone is no proof of what
    /// a handler sees, and a statement read in other code proves nothing of
    /// this code. The default permits ordinary conservative value execution.
    /// An audit requiring evaluated effects returns `false`; execution then
    /// ends with [`crate::analysis::execution::Completion::UnevaluatedEffects`]
    /// and withholds every observation.
    fn admit_unevaluated_call(&self, _site: CallSite<'_, T>) -> bool {
        true
    }

    /// The body of `method`, to execute a call to it in place.
    ///
    /// # Arguments
    ///
    /// * `method` - The method a call names.
    fn body(&self, _method: &T::MethodRef) -> Option<&SsaFunction<T>> {
        None
    }

    /// The key of the register the call at `site` receives its result in:
    /// the one its caller reads the result from, which code that follows no
    /// convention chooses for itself, else the one its convention returns a
    /// result in. The value a callee leaves there is the call's result,
    /// whatever the callee's own return states. The default states none.
    fn call_result_register(&self, _site: CallSite<'_, T>) -> Option<CallInputKey> {
        None
    }

    /// Binds one logical ABI argument view before observation or transfer.
    ///
    /// The values of ordinary and staged SSA inputs are already captured. Hosts
    /// may select their checked representations or declare actual reaching stack
    /// words through `bindings`. Callee parameters, the selected model and pre-call
    /// observations consume the same list. This callback runs before tail-frame
    /// retirement. The default preserves independently supplied semantic operands.
    /// `model` is the actual selected implementation; no second lookup is needed.
    /// Runs only when a body or model was selected. Unanswered calls retain the
    /// source operand domain used by their stated effect contracts.
    fn arguments(
        &self,
        _site: CallSite<'_, T>,
        _method: Option<&T::MethodRef>,
        _body: Option<&SsaFunction<T>>,
        _model: Option<&dyn CallModel<T>>,
        _bindings: &mut ArgumentBindings<'_, T>,
    ) {
    }

    /// Binds actual call arguments to the callee's SSA inputs.
    ///
    /// The default binds version-zero [`VariableOrigin::Argument`] inputs to
    /// their declared argument indices. A host whose call lists contain only
    /// selected arguments matches their recorded register or stack locations
    /// instead of assuming positional identity.
    ///
    /// Emit each pairing through [`ParameterBindings::bind`] or
    /// [`ParameterBindings::bind_implicit`]. The default does not bind implicit
    /// inputs; their keys and callee mapping belong to the host's contract.
    /// Returning without a pairing leaves that input unknown, which is the
    /// conservative answer when the ABI or call provenance is unavailable.
    /// Such inputs can still alias private storage whose pointer the call
    /// supplied in either domain; declining a pairing does not prove disjointness.
    ///
    /// # Arguments
    ///
    /// * `site` - The original caller and source-bearing call position.
    /// * `method` - The resolved method being entered.
    /// * `body` - The exact body returned by [`Self::body`].
    /// * `bindings` - The actual argument values, and where to bind them.
    fn parameters(
        &self,
        _site: CallSite<'_, T>,
        _method: &T::MethodRef,
        body: &SsaFunction<T>,
        bindings: &mut ParameterBindings<'_, T>,
    ) {
        for variable in body.variables() {
            if variable.version() == 0
                && let VariableOrigin::Argument(index) = variable.origin()
            {
                bindings.bind(variable.id(), usize::from(index));
            }
        }
    }

    /// Returns the unchanged-result contract for the selected body.
    ///
    /// The default follows semantic IR's call/result contract. Native hosts
    /// must attest physical identity and covered bits before admitting a view.
    /// For a tail call this maps to the retired function's own return, including
    /// any result conversion the transfer skips. This answer must be stable for
    /// the same source call and selected implementation. Observation admission
    /// never changes this execution contract.
    fn body_return_binding(
        &self,
        _site: CallSite<'_, T>,
        _method: &T::MethodRef,
        _body: &SsaFunction<T>,
    ) -> ReturnBinding {
        ReturnBinding::Identity
    }

    /// Returns the unchanged-result contract for the selected model.
    ///
    /// `model` is the actual implementation selected after body lookup, without
    /// another host lookup. Native hosts attest its physical return contract;
    /// an unsupported mapping withholds its result while preserving its effects.
    /// The default follows the generic host's semantic call/result contract.
    fn model_return_binding(
        &self,
        _site: CallSite<'_, T>,
        _method: &T::MethodRef,
        _model: &dyn CallModel<T>,
    ) -> ReturnBinding {
        ReturnBinding::Identity
    }

    /// What calling `method` does, for a function the host knows by its
    /// semantics rather than its body.
    ///
    /// # Arguments
    ///
    /// * `method` - The method a call names.
    fn model(&self, _method: &T::MethodRef) -> Option<&dyn CallModel<T>> {
        None
    }

    /// Resolves a direct call's source-qualified method in its actual reaching state.
    ///
    /// The default preserves the declared method. A recovering host can select a
    /// current code version before body lookup, ABI argument projection or tail
    /// retirement. The selected identity is used consistently by body/machine
    /// lookup, bindings, observations and return continuation handling. An
    /// unresolved required target returns `None`; this grants no source admission.
    fn method_for_call(
        &self,
        _site: CallSite<'_, T>,
        method: &T::MethodRef,
        _memory: CodeMemory<'_>,
    ) -> Option<T::MethodRef> {
        Some(method.clone())
    }

    /// Resolves a declared call using its already captured source and machine inputs.
    ///
    /// The default preserves [`Self::method_for_call`]. A native host can select
    /// a pointer captured before a later cell write without reloading the cell,
    /// projecting arguments, retiring stack storage, or executing a prefix again.
    fn method_for_call_with_inputs(
        &self,
        site: CallSite<'_, T>,
        method: &T::MethodRef,
        _inputs: CallValues<'_, T>,
        memory: CodeMemory<'_>,
    ) -> Option<T::MethodRef> {
        self.method_for_call(site, method, memory)
    }

    /// The method at `address` in the host's symbol space, for a call through
    /// a pointer the execution knows.
    ///
    /// # Arguments
    ///
    /// * `address` - Where the call goes.
    fn method_at(&self, _address: u64) -> Option<T::MethodRef> {
        None
    }

    /// Whether a pointer holding `address` names code: the entry of a method
    /// the host knows at that address ([`Self::method_at`]), in whichever
    /// instruction set the pointer selects. The bytes behind it are the
    /// program's code, which no byte observation reports as data: a function
    /// pointer handed to a call, held across an edge, used or returned.
    ///
    /// Answered from what the host already knows, so it recovers no code:
    /// [`Self::method_at_address`] may.
    fn names_code(&self, address: Address) -> bool {
        address
            .image_address()
            .and_then(|at| self.method_at(at))
            .is_some()
    }

    /// Resolves a known indirect target with its actual address-space identity.
    ///
    /// The default delegates image addresses to [`Self::method_at`]. A recovering
    /// host may also resolve live stack or allocated code using `memory`, keeping
    /// object lifetime, representation, entry offset and mode in its method key.
    /// Unavailable or unsupported code returns `None`.
    fn method_at_address(&self, address: Address, _memory: CodeMemory<'_>) -> Option<T::MethodRef> {
        self.method_at(address.image_address()?)
    }

    /// Resolves an indirect call using its actual source site and reaching memory.
    ///
    /// The default preserves [`Self::method_at_address`]. A native recovering
    /// host can retain the caller's physical return requirement while selecting
    /// the code version, before arguments or return bindings are constructed.
    fn method_at_call(
        &self,
        _site: CallSite<'_, T>,
        address: Address,
        memory: CodeMemory<'_>,
    ) -> Option<T::MethodRef> {
        self.method_at_address(address, memory)
    }

    /// Resolves a symbolic function reference held as a first-class value
    /// (`ConstValue::Symbol`) during an indirect call.
    ///
    /// Scripting and managed languages commonly bind built-in or user functions
    /// into variables or globals as symbolic references before calling them
    /// indirectly. The default resolves no symbolic targets.
    fn method_for_symbol(&self, _symbol: &T::SymbolRef) -> Option<T::MethodRef> {
        None
    }

    /// The implementation a virtual call to `method` runs on `receiver`, or
    /// `None` when the host cannot say, which leaves the call opaque.
    ///
    /// The named method is the answer only when nothing can override it: a
    /// final method, a sealed class, a receiver whose exact type the host
    /// knows. Entering the named body otherwise executes code the program may
    /// never run there.
    ///
    /// # Arguments
    ///
    /// * `method` - The method the call names.
    /// * `receiver` - The value of the call's receiver, its first argument.
    fn dispatch(&self, _method: &T::MethodRef, _receiver: &Value<T>) -> Option<T::MethodRef> {
        None
    }

    /// Resolves the implementation selected by a call's exact type constraint.
    ///
    /// An instance call supplies its receiver's address as `Some`; a static
    /// constrained call supplies `None`. The returned method or adapter must
    /// consume the original ordinary and implicit inputs with their stated
    /// semantics. If the language requires boxing or another adaptation, the
    /// selected body or model must perform it; an object method expecting a
    /// boxed receiver cannot consume the unmodified value address.
    ///
    /// Returns `None` when the implementation cannot be established, leaving
    /// the call opaque. The default supplies no resolution. This lookup is
    /// separate from [`Self::dispatch`], whose receiver is an object.
    ///
    /// # Arguments
    ///
    /// * `method` - The declared method, not an assumed implementation.
    /// * `constraint_type` - The type selecting the implementation.
    /// * `receiver` - The original instance receiver address, or `None` for a static call.
    fn dispatch_constrained(
        &self,
        _method: &T::MethodRef,
        _constraint_type: &T::TypeRef,
        _receiver: Option<&Value<T>>,
    ) -> Option<T::MethodRef> {
        None
    }

    /// Returns the known call effects of `method` when no body or model answers it.
    ///
    /// Consulted when a call instruction carried no stated effects at lift time
    /// (for example, a devirtualized indirect call to an external runtime helper),
    /// so bounded effects preserve unrelated managed state instead of clobbering
    /// everything conservatively. The default returns `None`.
    fn call_effects(&self, _method: &T::MethodRef) -> Option<CallEffects<T>> {
        None
    }
}

/// Process, stack, memory-layout, and machine-contract hooks for
/// [`StaticExecution`](crate::analysis::execution::StaticExecution).
///
/// Every method defaults to knowing nothing, so a host implements only what it
/// can answer.
pub trait ProcessEnvironment<T: Target> {
    /// How `body` returns, where it is native code that returns through an
    /// address its caller leaves it: on the stack, or in a link register.
    ///
    /// The executor gives the address to the body when it enters it and
    /// checks each return goes back through it: a body that overwrote the
    /// stack cell, or returns through another value than the link register
    /// held on entry, cannot resume its caller ([`MemoryRefusal::ReturnControl`]).
    /// `None` for a body that returns semantically, with nothing to check.
    ///
    /// # Errors
    /// Returns a refusal when the body is native but its return cannot be stated.
    fn body_return(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Result<Option<ReturnContract>, MemoryRefusal> {
        Ok(None)
    }

    /// Returns the actual post-call code address established by this instruction.
    ///
    /// Semantic invocations return `None` and receive a formal calling input;
    /// a physical caller must establish its actual instruction continuation.
    /// No numeric address is invented for a formal input.
    ///
    /// # Errors
    /// Returns a refusal when retained call instructions cannot establish the target.
    fn call_return_address(
        &self,
        _site: CallSite<'_, T>,
    ) -> Result<Option<Value<T>>, MemoryRefusal> {
        Ok(None)
    }

    /// Returns the values `body` is entered with as the root activation.
    ///
    /// Each names one of the body's entry definitions and the value a
    /// contract that holds at every entry gives it: the address a calling
    /// convention enters a function with in a register, or a register the
    /// loader sets once for the whole program. Nothing a particular caller
    /// passes is among them. A callee receives these from its caller's state
    /// instead. The executor refuses a value that names no entry definition,
    /// or one named twice. The default attests none.
    fn root_entry_values(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Vec<(SsaVarId, Value<T>)> {
        Vec::new()
    }

    /// Returns static field values established at every entry to `body` when
    /// executed as a root (for example, write-once module globals initialized
    /// unconditionally at program startup).
    ///
    /// A callee entered from a caller reads the caller's live static fields
    /// instead. The default attests none.
    fn root_static_fields(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Vec<(T::FieldRef, Value<T>)> {
        Vec::new()
    }

    /// Returns the body's declared machine interpretation, when the host supplies one.
    ///
    /// The executor requires the effective pointer width, byte order, floating-
    /// point rules and integer division rules to match its analysis context
    /// before interpreting roots or callees. An absent byte order uses the
    /// same image fallback as the context. The default admits semantic IR
    /// supplied under that context's machine contract.
    fn body_machine(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Option<Machine> {
        None
    }

    /// Declares known physical low bits of this body's entry stack pointer
    /// when it is entered as the root.
    ///
    /// The default supplies no contract. Root execution treats a supplied fact
    /// as explicit entry evidence, translating it to the existing stack root.
    /// A call never reads it: the callee runs on the stack pointer its caller
    /// passes, with the low bits the path established for that root, which a
    /// declaration neither strengthens nor contradicts. A compiler that sees
    /// every caller of a local function may enter it below its convention's
    /// alignment. This grants no memory extent, lifetime, readability or
    /// writability.
    fn entry_stack_congruence(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Option<RootCongruence> {
        None
    }

    /// Maps a call's entry stack relative to its caller's activation entry.
    ///
    /// The default supplies no mapping. Execution uses this measured relation
    /// only when [`Self::call_stack`] supplies no SSA pointer mapping. This
    /// preserves entry coordinates when an optimizer removes an unused stack
    /// variable; it does not invent an SSA input, physical base or ABI residue.
    /// The offset includes any return-address push or tail-transfer adjustment
    /// exactly once. It is relative to the current activation, including its
    /// inherited entry offset, rather than the root activation's origin.
    /// An unresolved explicitly supplied SSA mapping does not fall back here.
    fn call_stack_from_entry(&self, _site: CallSite<'_, T>) -> Option<i64> {
        None
    }

    /// Returns numeric ranges proven disjoint from the image, stack and allocations.
    ///
    /// The ranges are scoped to this execution root. They establish address
    /// identity only. Memory contents and store permissions use their own
    /// reaching contracts.
    fn disjoint_numeric_ranges(&self) -> Vec<Range<u64>> {
        Vec::new()
    }

    /// Returns the exact physical bits of an address in a live allocation.
    ///
    /// The executor checks that the address is inside the reaching allocation
    /// before calling this method. The host establishes the physical mapping
    /// for this execution root and allocation identity. The default supplies
    /// no concrete representation for relative allocation addresses.
    fn heap_address_bits(&self, _address: Address) -> Option<u64> {
        None
    }

    /// Returns the objects of storage a run of `root` addresses outside the
    /// heap, each with where its extent comes from: image objects (a sized
    /// symbol, a recovered data object) for symbol addresses, and objects of
    /// `root`'s own frame (its recovered slots) for stack addresses,
    /// measured from its entry stack. A heap allocation's extent is the
    /// executor's own. No object is stated by default.
    ///
    /// The run asks for a stack address's object only where the root
    /// function's frame lies: above the entry of every callee live on its
    /// stack, whose storage the root's layout does not describe, and while
    /// the root's activation runs the root's body, not another it went on in
    /// by a tail call or a continuation.
    ///
    /// An access past an object's extent, judged against the object the
    /// pointer was formed into or else the one the access lands in, is a
    /// finding of its extent's source ([`FindingKind::PastExtent`]), and the
    /// run goes on. An exact extent ([`ExtentSource::exact`]) also bounds what
    /// an observation reports behind a pointer ([`ByteBound::Object`]).
    ///
    /// [`ByteBound::Object`]: crate::analysis::execution::ByteBound::Object
    /// [`ExtentSource::exact`]: crate::analysis::execution::ExtentSource::exact
    /// [`FindingKind::PastExtent`]: crate::analysis::execution::FindingKind::PastExtent
    fn object_extents(
        &self,
        _root: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Option<Arc<dyn ObjectExtents>> {
        None
    }

    /// Returns the process launch `root` begins in, where the kernel starts
    /// the process there and the host states one launch: the cells above its
    /// entry stack pointer ([`Launch`]). What the run computes from them, and
    /// what the ways the launch decides change, depends on the launch; its
    /// facts keep what holds for every launch
    /// ([`StaticFacts::with_launch_read`]). None by default.
    ///
    /// [`StaticFacts::with_launch_read`]: crate::analysis::execution::StaticFacts::with_launch_read
    fn launch(&self, _root: &SsaFunction<T>, _method: Option<&T::MethodRef>) -> Option<Launch> {
        None
    }

    /// Returns storage proven writable throughout one activation, relative to its entry stack.
    ///
    /// The half-open range names accessible bytes in this function's frame, not
    /// merely offsets used by its instructions. The promise includes backing
    /// and ordinary write permission until the activation returns or tail-calls.
    /// It must remain valid across its calls. Unknown frame size, guard pages,
    /// conditional allocation or remapping require `None` or a smaller proven
    /// range. No stack range is assumed by default.
    fn stack_extent(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Option<Range<i64>> {
        None
    }

    /// Returns storage proven writable throughout one activation below the
    /// base a mask realigned its stack pointer to ([`RealignedExtent`]).
    ///
    /// The promise is [`Self::stack_extent`]'s, for the one realignment the
    /// extent names. No range is assumed by default.
    fn realigned_stack_extent(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
    ) -> Option<RealignedExtent> {
        None
    }

    /// Where the callee of the call at `site` finds its stack pointer, or
    /// `None` when the host cannot say.
    ///
    /// When this returns `None`, execution also asks [`Self::call_stack_from_entry`]
    /// for a measured entry-relative relation. Without either mapping, the
    /// callee runs on a separate stack and incoming stack contents are unknown.
    /// An explicitly supplied but unresolved SSA pointer remains unresolved.
    ///
    /// # Arguments
    ///
    /// * `site` - The call.
    fn call_stack(&self, _site: CallSite<'_, T>) -> Option<CallStack> {
        None
    }

    /// Resolves a string-pool identifier (`ConstValue::String(id)`) to its
    /// underlying UTF-8 text when the host carries a string pool.
    ///
    /// Used by pure [`Computation`] models and string comparisons so interned
    /// strings evaluate uniformly alongside freshly synthesized
    /// `ConstValue::DecryptedString` values.
    fn resolve_string(&self, _id: u32) -> Option<&str> {
        None
    }

    /// Returns whether scalar arithmetic and comparison operations coerce
    /// numeric strings (such as `"191"` or `"0x1f"`) into numbers.
    ///
    /// Disabled by default (standard typed native and bytecode semantics).
    /// Dynamically typed scripting languages whose `+`/`-`/`*`/`/` operators
    /// accept decimal or hexadecimal strings opt in here.
    fn coerces_numeric_strings(&self) -> bool {
        false
    }
}

/// Code stability, source lifecycle, self-modifying code, and continuation
/// relifting hooks for [`StaticExecution`](crate::analysis::execution::StaticExecution).
///
/// Every method defaults to stable, immutable semantic IR.
pub trait CodeRelifter<T: Target> {
    /// Returns whether this body's instruction semantics remain valid for the whole run.
    ///
    /// The default admits semantic IR independent of mutable instruction storage.
    /// A host executing decoded code must prove its original instruction bytes
    /// remain valid across all calls and possible writes, including future
    /// instructions of an active activation. A frozen body map is not that proof.
    /// The executor checks roots and entered callees before interpreting them.
    fn code_is_stable(&self, _body: &SsaFunction<T>, _method: Option<&T::MethodRef>) -> bool {
        true
    }

    /// Admits a body's source against the current path's known write history.
    ///
    /// The default uses [`Self::code_is_stable`]. Conditional hosts additionally
    /// check known writes, compatible overlapping snapshots and original effect
    /// coverage before recording source entry. History remains path-local.
    fn admit_code_source(
        &self,
        body: &SsaFunction<T>,
        method: Option<&T::MethodRef>,
        _sources: &mut InstructionSources,
    ) -> bool {
        self.code_is_stable(body, method)
    }

    /// Retires the running body's active source dependency before return or tail transfer.
    ///
    /// The default leaves whole-run source predicates unchanged. Hosts using
    /// active source versions retire exactly one activation here; a suspended
    /// ordinary caller remains active. Tail models retire their caller before
    /// model effects, and normal body returns retire before resuming the caller.
    /// Returns `false` when the source lifecycle cannot be preserved, withholding
    /// the execution's facts.
    fn retire_code_source(
        &self,
        _body: &SsaFunction<T>,
        _method: Option<&T::MethodRef>,
        _sources: &mut InstructionSources,
    ) -> bool {
        true
    }

    /// Returns the immutable write policy used throughout this root execution.
    ///
    /// The default adds no constraint. Guards may track writes to instruction
    /// sources independently of image data permissions. The executor forwards
    /// the same guard to body stores, models, transfers and ABI staging.
    fn write_guard(&self) -> Option<&dyn MemoryWriteGuard> {
        None
    }

    /// Returns an owned semantic body selected from the current reaching memory.
    ///
    /// This lookup runs before argument projection, observation, or tail retirement.
    /// A returned body has priority over [`CallResolver::body`] and remains immutable while
    /// entered; later calls may select another allocation for another code version.
    /// The host retains exact source, machine, and method identities and ordinary
    /// source admission still applies. `Ok(None)` falls back to [`CallResolver::body`].
    ///
    /// # Errors
    ///
    /// Returns a refusal from a required code read. Execution withholds the trial
    /// rather than entering a stale fallback body after that refusal.
    fn body_snapshot(
        &self,
        _method: &T::MethodRef,
        _memory: CodeMemory<'_>,
    ) -> Result<Option<Arc<SsaFunction<T>>>, MemoryRefusal> {
        Ok(None)
    }

    /// Resolves an actual unresolved indirect branch into another immutable source body.
    ///
    /// The executor lends the reaching target and memory, then owns validation,
    /// value transfer and source retirement. This is a source discovery boundary,
    /// not a call or a mutable operation callback. Returning `None` leaves the
    /// branch unresolved. Bindings must retain every needed machine component;
    /// missing state remains unknown rather than being reconstructed by a rerun.
    ///
    /// # Errors
    /// Returns a required fetch or source refusal, which withholds the trial.
    fn branch_continuation(
        &self,
        _site: BranchSite<'_, T>,
        _target: &Value<T>,
        _memory: CodeMemory<'_>,
    ) -> Result<Option<BranchContinuation<T>>, MemoryRefusal> {
        Ok(None)
    }

    /// Whether `next` belongs to the source instruction `written` was lowered
    /// from: an activation whose code `written` changed finishes that source
    /// instruction before it goes on in a lift of the code as it is now. The
    /// default, a host whose instructions are their own source, answers no.
    fn same_source(&self, _written: &SsaInstruction<T>, _next: &SsaInstruction<T>) -> bool {
        false
    }

    /// Whether a write numbered after `since` changed code the activation
    /// running `site`'s body runs after `site` before its block transfers
    /// ([`InstructionSources::changed_within`]): the rest of the instruction
    /// the block is in, and the code the block holds after it. The executor
    /// asks after an instruction whose write changed entered code, and when
    /// a call returns to a caller after one, at the call. Code the activation
    /// reaches only by a transfer is the business of
    /// [`Self::entered_code_change`], asked as control gets there; bytes that
    /// already ran and that nothing enters again need no new lift. The
    /// default, a host with no code that can change, answers no.
    fn code_changed(
        &self,
        _site: BranchSite<'_, T>,
        _sources: &InstructionSources,
        _since: u64,
    ) -> bool {
        false
    }

    /// How the activation running `site`'s body goes on after `site`, the
    /// instruction whose write changed its code or the call during which a
    /// callee did, where [`Self::code_changed`] said it changed: in a lift of
    /// what the code holds now, entered with the machine state the body
    /// states at `site`. Returning `None` leaves it nowhere to go on, and the
    /// trial ends as running code that changed under it.
    ///
    /// # Errors
    /// Returns a required fetch or source refusal, which withholds the trial.
    fn resume_continuation(
        &self,
        _site: BranchSite<'_, T>,
        _memory: CodeMemory<'_>,
    ) -> Result<Option<BranchContinuation<T>>, MemoryRefusal> {
        Ok(None)
    }

    /// Whether control entering `site.to` runs code a write numbered after
    /// `since` changed, and if so the host block
    /// ([`BlockProvenance`](crate::ir::block::BlockProvenance)) the activation
    /// goes on from in a lift of what the code holds now: the first control
    /// runs through on the way. The executor asks at every transfer within
    /// an activation that a write since its lift may have changed. The
    /// default, a host with no code that can change, answers unchanged.
    fn entered_code_change(
        &self,
        _site: EntrySite<'_, T>,
        _sources: &InstructionSources,
        _since: u64,
    ) -> EnteredCode {
        EnteredCode::Unchanged
    }

    /// How the activation running `site`'s body goes on where
    /// [`Self::entered_code_change`] named `host`: in a lift of what the code
    /// holds now, from where a run of `host` begins, entered with the machine
    /// state the body states there
    /// ([`SsaFunction::host_entry_state`](crate::ir::function::SsaFunction::host_entry_state)).
    /// Returning `None` leaves it nowhere to go on, and the trial ends as
    /// running code that changed under it.
    ///
    /// # Errors
    /// Returns a required fetch or source refusal, which withholds the trial.
    fn entry_continuation(
        &self,
        _site: EntrySite<'_, T>,
        _host: u64,
        _memory: CodeMemory<'_>,
    ) -> Result<Option<BranchContinuation<T>>, MemoryRefusal> {
        Ok(None)
    }

    /// Confirms that an executed local instruction fence synchronizes preceding stores.
    ///
    /// The executor asks only about a typed instruction-synchronization
    /// barrier. The host proves its actual machine semantics and local
    /// instruction-fetch domain. Barriers that order subsequent fetches
    /// without making modified bytes visible do not establish this guarantee.
    fn synchronizes_instruction_fetch(
        &self,
        _body: &SsaFunction<T>,
        _instruction: &SsaInstruction<T>,
    ) -> bool {
        false
    }

    /// Selects an admitted body transfer for the owner's bounded control observations.
    ///
    /// Called after the target actually enters, and only when the owner
    /// requests transfer observations. `computed` says whether the target
    /// came from a value the execution computed - an indirect call, a
    /// computed branch - rather than one the instruction names. The default
    /// selects none.
    fn observes_code_transfer(
        &self,
        _from: Option<&T::MethodRef>,
        _to: &T::MethodRef,
        _computed: bool,
    ) -> bool {
        false
    }

    /// Where the bytes of the body `method` names lie in the execution's
    /// memory, for code the program wrote: each span's first byte and
    /// length. A recorded transfer into it states the instructions whose
    /// writes those bytes hold as it enters
    /// ([`StaticFacts::code_transfer_writers`](crate::analysis::execution::StaticFacts::code_transfer_writers)).
    /// None by default: a body the image holds was written by no
    /// instruction of the run.
    fn code_spans(&self, method: &T::MethodRef) -> Vec<(Address, usize)> {
        let _ = method;
        Vec::new()
    }
}

/// Complete host interface for [`StaticExecution`](crate::analysis::execution::StaticExecution),
/// composed from [`CallResolver`], [`ProcessEnvironment`], and [`CodeRelifter`].
///
/// Any type implementing all three facet traits automatically implements
/// `ExecutionHost<T>` via the blanket implementation.
pub trait ExecutionHost<T: Target>:
    CallResolver<T> + ProcessEnvironment<T> + CodeRelifter<T>
{
}

impl<T, H> ExecutionHost<T> for H
where
    T: Target,
    H: CallResolver<T> + ProcessEnvironment<T> + CodeRelifter<T> + ?Sized,
{
}

impl<T: Target> CallResolver<T> for () {}
impl<T: Target> ProcessEnvironment<T> for () {}
impl<T: Target> CodeRelifter<T> for () {}

/// An argument a model reads only as whether each of some groups of its
/// bits holds a set bit ([`CallModel::flag_tests`]): an allocator's flags,
/// which it reads only for whether they zero the block, place it, or ask for
/// what no model states. The groups are disjoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlagTests {
    /// The argument.
    pub argument: usize,
    /// The groups of its bits, each read as whether any of them is set.
    pub groups: Vec<u64>,
}

/// The semantics of a function a host knows by what it does.
///
/// A model runs no program code. [`ModelCall`] reads and writes memory,
/// allocates and frees, and states the call's result and control, but enters
/// no body. A function that calls back into the program (a comparator, an
/// enumeration callback, a handler it registers) therefore has no model: the
/// host leaves it to its body, which the execution runs as a call like any
/// other, or to an unknown call, whose effects cover whatever the callback
/// does.
///
/// A model's work is charged to the run: each byte its memory operations
/// span costs one step of
/// [`Budget::ExecutionSteps`](crate::analysis::budget::Budget::ExecutionSteps).
pub trait CallModel<T: Target> {
    /// Performs the call.
    ///
    /// A model that cannot say what the call does on these arguments - a copy
    /// of an unknown length - says so through [`ModelCall::clobber`], which is
    /// what a call with no model does.
    ///
    /// # Arguments
    ///
    /// * `call` - Ordinary arguments, keyed implicit inputs and the shared
    ///   memory the model acts on. An omitted or explicitly unknown normal
    ///   result can alias a private pointer from either input domain.
    fn call(&self, call: &mut ModelCall<'_, T>);

    /// Returns whether every possible byte access is reported through [`ModelCall`].
    ///
    /// This promise covers every alternative, including reads whose values are
    /// unused and failure paths. It permits actual access footprints
    /// to bound pre-call observations. The default is conservative: a model may
    /// establish useful values or unchanged memory while omitting reads.
    /// Unknown accesses must use [`ModelCall::clobber`] or another unresolved
    /// operation; an unreported access cannot establish a complete use extent.
    fn tracks_all_memory_accesses(&self) -> bool {
        false
    }

    /// Bounds the bytes used through one ordinary argument before this model runs.
    ///
    /// A returned length covers every use through that argument, including all
    /// alternatives. Zero establishes no pointee use. `None`
    /// supplies no bound; unknown or malformed inputs must not imply zero.
    /// The bound describes this selected model's uses, not an object's size,
    /// and establishes no purity, memory-effect or termination promise.
    ///
    /// This query must be pure. It receives the captured pre-call arguments and
    /// may not read or change memory. Execution asks only the selected model:
    /// an available body takes precedence. Existing object and reporting bounds
    /// still restrict the prefix, and embedded zero bytes remain ordinary data.
    ///
    /// # Arguments
    ///
    /// * `argument` - Ordinary argument whose pointee use is being bounded.
    /// * `arguments` - Actual ordinary argument values captured before effects.
    /// * `ptr_size` - Target pointer width used to interpret native counts.
    fn observation_bound(
        &self,
        _argument: usize,
        _arguments: &[Value<T>],
        _ptr_size: PointerSize,
    ) -> Option<usize> {
        None
    }

    /// Returns the number of alternatives required to cover the call's outcomes.
    ///
    /// The explorer evaluates each alternative from the same incoming state.
    /// This includes allocation failure rather than assuming every allocation
    /// returns a non-null object. Zero alternatives decline the model.
    fn alternatives(&self) -> usize {
        1
    }

    /// Executes one alternative, numbered from zero to [`Self::alternatives`].
    ///
    /// The default model has one outcome, implemented by [`Self::call`].
    fn call_alternative(&self, _alternative: usize, call: &mut ModelCall<'_, T>) {
        self.call(call);
    }

    /// The arguments the model reads only through tests of their bits
    /// ([`FlagTests`]). A call passing such an argument with the outcome of
    /// a test unknown runs the model once for each outcome its known bits
    /// leave possible, the argument read as a constant that gives the tests
    /// those outcomes, every bit no test reads clear: the routine does one of
    /// those for whatever the program passed. None by default.
    fn flag_tests(&self) -> Vec<FlagTests> {
        Vec::new()
    }

    /// Whether the call's whole effect is what it does to memory.
    ///
    /// A loop whose calls are all such can be replaced by the memory it leaves
    /// behind. One that allocates, frees, or does anything outside memory
    /// cannot, and the default says so. This contract covers every alternative
    /// and is inspected before the model is invoked.
    fn only_memory(&self) -> bool {
        false
    }
}

/// The control outcome of one modelled call alternative.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ModelControl {
    /// The call returns normally.
    #[default]
    Return,
    /// Control never returns, for example because the process exits or loops.
    NoReturn,
    /// The call raises an unhandled exception or trap.
    Trap,
    /// The model cannot state what the call does: the run treats it as a
    /// call it does not follow, which the host admits or not as any other,
    /// and which may write anything and end any block.
    Unsupported,
    /// The call places pages the run cannot place: at an address, of a
    /// length or under a protection it cannot know, or over code it cannot
    /// follow a change of. Nothing is changed; the path hands control on
    /// there, as a transfer to code the run cannot know does
    /// ([`HandOffReason::UnplacedMapping`](crate::analysis::execution::HandOffReason::UnplacedMapping)).
    HandOff,
    /// A configured operation extent was exceeded before its memory effects were applied.
    Exhausted(Exhaustion),
}

/// What the host states of a routine beyond its model, which the memory a
/// call to it touches reads ([`LibraryModel::memory`]).
#[derive(Debug, Clone, Copy)]
pub struct RoutineFacts<'a, T: Target> {
    /// The cell holding the runtime's state - its error (`errno`, Windows'
    /// last error), and what it keeps of the process: credentials, locale,
    /// limits - where the host names one. A routine that may set any of it
    /// writes that cell, and escaped memory where the host names none; one
    /// that reports any of it reads that cell ([`LibraryModel::ReadsState`]).
    /// The program reaches the state only through what the runtime hands it
    /// (`__errno_location`), never through an object of its own.
    pub error: Option<&'a T::FieldRef>,
    /// The cell standing for the storage of its own the runtime hands out
    /// pointers into and overwrites on a later call (`getpwnam`'s record,
    /// shared with `getpwuid`), where the host names one: one cell for all
    /// of it, which a routine returning such storage
    /// ([`DataWrites::returns_storage`](crate::model::DataWrites::returns_storage)) writes, and escaped memory where the
    /// host names none. Like the error state, it is no object of the
    /// program's own: the program reaches it only through a pointer the
    /// runtime handed it.
    pub storage: Option<&'a T::FieldRef>,
    /// What a [confined](crate::model::DataWrites::confined) routine reaches through its
    /// arguments, by the host's declaration of each: every argument it
    /// reaches memory through, with how far and how. An argument none of
    /// them names is reached through by none.
    pub reached: &'a [CallAccess<T>],
}

impl<T: Target> Default for RoutineFacts<'_, T> {
    fn default() -> Self {
        Self {
            error: None,
            storage: None,
            reached: &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, error::Error, process, sync::Mutex};

    use super::*;
    use crate::{
        analysis::{
            budget::{Budget, WorkBudget},
            context::AnalysisContext,
            execution::{
                AllocatedProtection, Allocation, AllocationFlags, AllocatorFamily, ArgumentSet,
                CallResolver, CodeRelifter, Completion, Condition, Conditions, DataWrites,
                Deallocation, Delivery, Duplication, Ending, ExtentSource, FindingKind, Findings,
                FixedPlacement, FreeResult, InForce, InstructionPermissions, LengthPrefix, Limit,
                NullSource, ObjectKind, Operand, Pages, ProcessEnvironment, ProtectionEncoding,
                Reallocation, ReleaseFault, StaticExecution, StringUnit, Test, WritePath,
                WriteReach,
                access::Access,
                frame::Frame,
                memory::{FreeOutcome, Lifetime, Loaded, WriteSite},
                state::State,
                trace::Trace,
                value::{Address, Root},
            },
            handed::Reach,
            image::Mutability,
        },
        ir::{
            AccessMode, CallLocation, CallMemory, Callee, Capture, PointeeExtent, PointerReach,
            SsaDefSpec, SsaFunctionBuilder,
            float::{FloatBits, FloatFormat},
            integer::IntegerBits,
            lanes::VectorConst,
            value::ConstValue,
            variable::{DefSite, VariableRole},
        },
        target::Endianness,
        testing::{BytesImage, MACHINE, MockTarget, MockType},
    };

    /// Native integer register reads preserve low bits and the callee's signed type.
    #[test]
    fn parameter_binding_integer_register_reads_exact_low_bits() {
        let arguments = [Value::<MockTarget>::Const(ConstValue::U64(
            0x1234_5678_ffff_ffff,
        ))];
        let source = OperandLayout::from_type_layout(TypeLayout::of::<MockTarget>(
            &MockType::U64,
            MACHINE.ptr_size,
        ));
        for (target, expected) in [
            (MockType::U8, ConstValue::U8(255)),
            (MockType::I8, ConstValue::I8(-1)),
            (MockType::U32, ConstValue::U32(u32::MAX)),
            (MockType::I32, ConstValue::I32(-1)),
            (MockType::U64, ConstValue::U64(0x1234_5678_ffff_ffff)),
        ] {
            let mut bindings = ParameterBindings::of_call(CallBinding {
                arguments: &arguments,
                implicit: None,
                stack: None,
            });
            let parameter = SsaVarId::from_index(0);
            bindings.bind_integer_register(parameter, 0, source, &target, MACHINE);
            assert_eq!(
                bindings.finish(),
                vec![(parameter, Value::Const(expected))],
                "{target:?}"
            );
        }
    }

    /// Wider, absent and noninteger inputs establish no invented register bits.
    #[test]
    fn parameter_binding_integer_register_requires_complete_layouts() {
        let arguments = [Value::<MockTarget>::Const(ConstValue::U8(7))];
        for (source, target, argument) in [
            (MockType::U8, MockType::U64, 0),
            (MockType::U8, MockType::F64, 0),
            (MockType::F64, MockType::U8, 0),
            (MockType::Unknown, MockType::U8, 0),
            (MockType::U8, MockType::U8, 1),
        ] {
            let mut bindings = ParameterBindings::of_call(CallBinding {
                arguments: &arguments,
                implicit: None,
                stack: None,
            });
            let source = OperandLayout::from_type_layout(TypeLayout::of::<MockTarget>(
                &source,
                MACHINE.ptr_size,
            ));
            bindings.bind_integer_register(
                SsaVarId::from_index(0),
                argument,
                source,
                &target,
                MACHINE,
            );
            assert!(bindings.finish().is_empty());
        }
    }

    /// Narrow register reads retain unknown bits and possible private-stack aliases.
    #[test]
    fn parameter_binding_integer_register_keeps_partial_stack_provenance() {
        let partial = IntegerBits::new(64, 0xff00, 2).unwrap();
        let arguments = [
            Value::<MockTarget>::partial_integer(partial, true),
            Value::Addr(Address::new(Root::Stack, -16, MACHINE.ptr_size)),
        ];
        let source = OperandLayout::from_type_layout(TypeLayout::of::<MockTarget>(
            &MockType::U64,
            MACHINE.ptr_size,
        ));
        let mut bindings = ParameterBindings::of_call(CallBinding {
            arguments: &arguments,
            implicit: None,
            stack: None,
        });
        bindings.bind_integer_register(SsaVarId::from_index(0), 0, source, &MockType::U8, MACHINE);
        bindings.bind_integer_register(SsaVarId::from_index(1), 1, source, &MockType::U32, MACHINE);
        let values = bindings.finish();
        assert_eq!(values.len(), 2);
        let partial = &values.first().unwrap().1;
        assert_eq!(partial.integer_bits(), IntegerBits::new(8, 0, 2));
        assert!(partial.may_reference_stack());
        let address = &values.get(1).unwrap().1;
        assert!(address.may_reference_stack());
        assert!(address.constant().is_none());
    }

    /// Supported register views preserve values in the destination representation.
    #[test]
    fn parameter_binding_register_view_preserves_supported_representations() {
        let vector = VectorConst::from_lanes(32, [1, 2, 3, 4]).unwrap();
        for (source, target, value, expected) in [
            (
                MockType::U64,
                MockType::I8,
                Value::<MockTarget>::Const(ConstValue::U64(255)),
                Value::Const(ConstValue::I8(-1)),
            ),
            (
                MockType::F64,
                MockType::F64,
                Value::Const(ConstValue::Float(
                    FloatBits::new(FloatFormat::Double, 0x3ff0_0000_0000_0000).unwrap(),
                )),
                Value::Const(ConstValue::Float(
                    FloatBits::new(FloatFormat::Double, 0x3ff0_0000_0000_0000).unwrap(),
                )),
            ),
            (
                MockType::V4I32,
                MockType::V2F64,
                Value::Const(ConstValue::Vector(vector.clone())),
                Value::Const(ConstValue::Vector(vector.resized(64, 2).unwrap())),
            ),
            (
                MockType::Ptr,
                MockType::U64,
                Value::Addr(Address::new(Root::Stack, -16, MACHINE.ptr_size)),
                Value::Addr(Address::new(Root::Stack, -16, MACHINE.ptr_size)),
            ),
            (
                MockType::U64,
                MockType::Ptr,
                Value::Addr(Address::new(Root::Stack, -16, MACHINE.ptr_size)),
                Value::Addr(Address::new(Root::Stack, -16, MACHINE.ptr_size)),
            ),
        ] {
            let arguments = [value];
            let mut bindings = ParameterBindings::of_call(CallBinding {
                arguments: &arguments,
                implicit: None,
                stack: None,
            });
            let parameter = SsaVarId::from_index(0);
            bindings.bind_register_view(
                parameter,
                0,
                MockTarget::type_layout(&source, MACHINE.ptr_size),
                &target,
                MACHINE,
            );
            assert_eq!(
                bindings.finish(),
                vec![(parameter, expected)],
                "{source:?} -> {target:?}"
            );
        }
    }

    /// Unsupported views discard exact bits without discarding a possible
    /// stack escape. A register no layout describes still holds what an
    /// integer constant states of itself: `7` as a `u64`, read as a `u64`,
    /// is 7 ([`register::read`](crate::analysis::execution::register::read)).
    #[test]
    fn parameter_binding_register_view_refuses_unsupported_bits() {
        for (source, target) in [
            (None, MockType::U64),
            (Some(MockType::Unknown), MockType::U64),
            (Some(MockType::U8), MockType::U64),
            (Some(MockType::F64), MockType::F80),
            (Some(MockType::F64), MockType::BF16),
            (Some(MockType::F64), MockType::V2F64),
            (Some(MockType::V4I32), MockType::Unknown),
        ] {
            for value in [
                Value::<MockTarget>::Unknown,
                Value::Const(ConstValue::U64(7)),
                Value::StackDerived,
                Value::Addr(Address::new(Root::Stack, -16, MACHINE.ptr_size)),
            ] {
                let own_width = matches!(source, None | Some(MockType::Unknown))
                    && value == Value::Const(ConstValue::U64(7));
                let expected = if own_width {
                    value.clone()
                } else {
                    value.join(&Value::Unknown)
                };
                let arguments = [value];
                let mut bindings = ParameterBindings::of_call(CallBinding {
                    arguments: &arguments,
                    implicit: None,
                    stack: None,
                });
                let parameter = SsaVarId::from_index(0);
                bindings.bind_register_view(
                    parameter,
                    0,
                    source.and_then(|ty| MockTarget::type_layout(&ty, MACHINE.ptr_size)),
                    &target,
                    MACHINE,
                );
                assert_eq!(
                    bindings.finish(),
                    vec![(parameter, expected)],
                    "{source:?} -> {target:?}"
                );
            }
        }
        let arguments = [];
        let mut bindings = ParameterBindings::<MockTarget>::of_call(CallBinding {
            arguments: &arguments,
            implicit: None,
            stack: None,
        });
        bindings.bind_register_view(SsaVarId::from_index(0), 0, None, &MockType::U64, MACHINE);
        assert!(bindings.finish().is_empty());
    }

    /// Typed keyed inputs stay disjoint from ordinary positions and retain last-key precedence.
    #[test]
    fn parameter_binding_implicit_register_view_uses_semantic_keys() {
        let key = CallInputKey::new(0);
        let missing = CallInputKey::new(1);
        let ordinary = [Value::<MockTarget>::Const(ConstValue::U64(99))];
        let implicit = [
            Value::<MockTarget>::Const(ConstValue::U64(0x1234_5678_0000_0007)),
            Value::Const(ConstValue::U64(0x1234_5678_0000_0008)),
        ];
        for indexed in [false, true] {
            let index = if indexed {
                InputIndex::Indexed(BTreeMap::from([(key, 1)]))
            } else {
                InputIndex::Inline([(key, 0), (key, 1)].into_iter().collect())
            };
            let mut bindings = ParameterBindings::of_call(CallBinding {
                arguments: &ordinary,
                implicit: Some((&implicit, &index)),
                stack: None,
            });
            let parameter = SsaVarId::from_index(0);
            let source = MockTarget::type_layout(&MockType::U64, MACHINE.ptr_size);
            bindings.bind_implicit_register_view(parameter, key, source, &MockType::U32, MACHINE);
            bindings.bind_implicit_register_view(
                SsaVarId::from_index(1),
                missing,
                source,
                &MockType::U32,
                MACHINE,
            );
            assert_eq!(
                bindings.finish(),
                vec![(parameter, Value::Const(ConstValue::U32(8)))]
            );
        }
    }

    /// Unsupported keyed views retain stack provenance without copying incompatible exact values.
    #[test]
    fn parameter_binding_implicit_register_view_preserves_stack_provenance() {
        let key = CallInputKey::new(0);
        let index = InputIndex::Inline([(key, 0)].into_iter().collect());
        for source in [
            None,
            MockTarget::type_layout(&MockType::Ptr, MACHINE.ptr_size),
        ] {
            let implicit = [Value::<MockTarget>::Addr(Address::new(
                Root::Stack,
                -16,
                MACHINE.ptr_size,
            ))];
            let mut bindings = ParameterBindings::of_call(CallBinding {
                arguments: &[],
                implicit: Some((&implicit, &index)),
                stack: None,
            });
            let parameter = SsaVarId::from_index(0);
            bindings.bind_implicit_register_view(parameter, key, source, &MockType::F64, MACHINE);
            assert_eq!(bindings.finish(), vec![(parameter, Value::StackDerived)]);
        }
    }

    /// Mixed-width stores are read as bytes in each target byte order.
    #[test]
    fn parameter_binding_stack_layouts_preserve_overlapping_bytes() {
        for (order, expected) in [
            (Endianness::Little, 0x4433_aa11),
            (Endianness::Big, 0x44aa_2211),
        ] {
            let mut machine = MACHINE;
            machine.byte_order = Some(order);
            let context = AnalysisContext::new(machine);
            let arguments = [
                Value::<MockTarget>::Const(ConstValue::U32(0x4433_2211)),
                Value::Const(ConstValue::U8(0xaa)),
            ];
            let mut memory = Memory::default();
            let entry = Address::new(Root::Stack, -32, PointerSize::Bit64);
            let mut bindings = ParameterBindings::of_call(CallBinding {
                arguments: &arguments,
                implicit: None,
                stack: Some((&mut memory, Some(entry), Access::new(&context))),
            });
            assert!(bindings.has_stack());
            assert!(bindings.stage_stack(
                0,
                0,
                TypeLayout::of::<MockTarget>(&MockType::I32, PointerSize::Bit64)
            ));
            assert!(bindings.stage_stack(
                1,
                1,
                TypeLayout::of::<MockTarget>(&MockType::I8, PointerSize::Bit64)
            ));
            assert!(bindings.bind_stack(SsaVarId::from_index(0), 0, &MockType::U32));
            assert!(bindings.bind_stack(SsaVarId::from_index(1), 1, &MockType::U8));
            assert_eq!(
                bindings.finish(),
                vec![
                    (
                        SsaVarId::from_index(0),
                        Value::Const(ConstValue::U32(expected))
                    ),
                    (SsaVarId::from_index(1), Value::Const(ConstValue::U8(0xaa))),
                ]
            );
        }
    }

    /// A detached frame cannot read caller memory or invent a stack input.
    #[test]
    fn parameter_binding_stack_requires_a_measured_mapping() {
        let arguments = [Value::<MockTarget>::Const(ConstValue::I64(42))];
        let mut bindings = ParameterBindings::of_call(CallBinding {
            arguments: &arguments,
            implicit: None,
            stack: None,
        });
        assert!(!bindings.has_stack());
        assert!(bindings.stage_stack(
            0,
            0,
            TypeLayout::of::<MockTarget>(&MockType::I64, PointerSize::Bit64)
        ));
        assert!(bindings.bind_stack(SsaVarId::from_index(0), 0, &MockType::I64));
        assert_eq!(
            bindings.finish(),
            vec![(SsaVarId::from_index(0), Value::Unknown)]
        );
    }

    /// A host cannot publish an unrelated constant after ignoring a stack-span refusal.
    #[test]
    fn parameter_binding_stack_memory_refusal_withholds_the_invocation()
    -> Result<(), Box<dyn Error>> {
        /// Deliberately ignores a memory refusal during ABI placement.
        struct IgnoresRefusal(SsaFunction<MockTarget>);
        impl CallResolver<MockTarget> for IgnoresRefusal {
            fn body(&self, _: &u32) -> Option<&SsaFunction<MockTarget>> {
                Some(&self.0)
            }

            fn parameters(
                &self,
                _: CallSite<'_, MockTarget>,
                _: &u32,
                _: &SsaFunction<MockTarget>,
                bindings: &mut ParameterBindings<'_, MockTarget>,
            ) {
                let _ = bindings.stage_stack(
                    0,
                    i64::MAX,
                    TypeLayout::of::<MockTarget>(&MockType::I64, PointerSize::Bit64),
                );
            }
        }

        impl ProcessEnvironment<MockTarget> for IgnoresRefusal {
            fn call_stack(&self, site: CallSite<'_, MockTarget>) -> Option<CallStack> {
                Some(CallStack {
                    stack_pointer: Some(site.caller.entry_stack_pointer()?),
                    adjustment: 0,
                })
            }
        }

        impl CodeRelifter<MockTarget> for IgnoresRefusal {}
        let mut callee = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        callee.in_block(0, |block| {
            let answer = block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(7))?;
            block.ret(Some(answer))
        })?;
        let host = IgnoresRefusal(callee.finish()?);
        let mut caller = SsaFunctionBuilder::<MockTarget>::new(0, 0);
        let stack = caller.function_mut().create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::Ptr,
        );
        caller
            .function_mut()
            .variable_mut(stack)
            .ok_or("missing stack")?
            .set_role(VariableRole::EntryStackPointer);
        caller.in_block(0, |block| {
            let argument =
                block.const_value(SsaDefSpec::tmp(MockType::I64), ConstValue::I64(42))?;
            let answer = block.call(
                SsaDefSpec::tmp(MockType::I64),
                Callee::Direct(1),
                vec![argument],
            )?;
            block.ret(Some(answer))
        })?;
        let caller = caller.finish()?;
        let mut machine = MACHINE;
        machine.ptr_size = PointerSize::Bit128;
        let context = AnalysisContext::new(machine);
        let facts = StaticExecution::new(&caller, &context)
            .with_host(&host)
            .run();
        assert!(
            matches!(
                facts.completion(),
                Completion::Memory {
                    reason: MemoryRefusal::AddressRange,
                    ..
                }
            ),
            "{:?}",
            facts.completion()
        );
        assert!(facts.returned().is_none());
        assert!(facts.constants().is_empty());
        Ok(())
    }

    /// Builds unused local entries independently of actual parameter bindings.
    fn binding_body(locals: usize) -> SsaFunction<MockTarget> {
        let mut body = SsaFunction::new(0, 0);
        for _ in 0..locals {
            body.create_variable(VariableOrigin::Local(0), 0, DefSite::entry(), MockType::I64);
        }
        body
    }

    /// The default maps only initial declared arguments and preserves exact values.
    #[test]
    fn parameter_binding_maps_declared_inputs_and_skips_missing_arguments() {
        let mut body = binding_body(1);
        let second = body.create_variable(
            VariableOrigin::Argument(1),
            0,
            DefSite::entry(),
            MockType::I64,
        );
        body.create_variable(
            VariableOrigin::Argument(0),
            1,
            DefSite::entry(),
            MockType::I64,
        );
        let first = body.create_variable(
            VariableOrigin::Argument(0),
            0,
            DefSite::entry(),
            MockType::I64,
        );
        body.create_variable(
            VariableOrigin::EntryLiveIn,
            0,
            DefSite::entry(),
            MockType::I64,
        );
        let args = [Value::Const(ConstValue::I64(3)), stack(-32)];
        for (arguments, expected) in [
            (
                &args[..],
                vec![
                    (second, stack(-32)),
                    (first, Value::Const(ConstValue::I64(3))),
                ],
            ),
            (&args[..1], vec![(first, Value::Const(ConstValue::I64(3)))]),
        ] {
            let mut bindings = ParameterBindings::of_call(CallBinding {
                arguments,
                implicit: None,
                stack: None,
            });
            ().parameters(
                CallSite {
                    caller: &body,
                    caller_method: None,
                    block: 0,
                    instruction: 0,
                },
                &1,
                &body,
                &mut bindings,
            );
            assert_eq!(bindings.finish(), expected);
        }
    }

    /// A missing semantic key never borrows an ordinary value; a present one
    /// binds its implicit value.
    #[test]
    fn implicit_parameter_binding_binds_only_present_keys() {
        let ordinary = [Value::<MockTarget>::Const(ConstValue::I64(1))];
        let hidden = [Value::<MockTarget>::Const(ConstValue::I64(41))];
        let key = CallInputKey::new(0);
        let index = InputIndex::Inline([(key, 0)].into_iter().collect());
        let mut bindings = ParameterBindings::of_call(CallBinding {
            arguments: &ordinary,
            implicit: Some((&hidden, &index)),
            stack: None,
        });
        bindings.bind_implicit(SsaVarId::from_index(0), CallInputKey::new(17));
        bindings.bind_implicit(SsaVarId::from_index(1), key);
        assert_eq!(
            bindings.finish(),
            vec![(SsaVarId::from_index(1), Value::Const(ConstValue::I64(41)))]
        );
    }

    fn stack(offset: i64) -> Value<MockTarget> {
        Value::Addr(Address::new(Root::Stack, offset, PointerSize::Bit64))
    }

    #[derive(Debug)]
    struct ProtectionGuard;

    impl MemoryWriteGuard for ProtectionGuard {
        fn check_write(
            &self,
            _: &mut InstructionSources,
            _: Address,
            _: usize,
        ) -> Result<(), MemoryRefusal> {
            Ok(())
        }

        fn change_instruction_permissions(
            &self,
            sources: &mut InstructionSources,
            address: Address,
            len: usize,
            stack_owner: Option<u32>,
            permissions: InstructionPermissions,
        ) -> Result<Option<InstructionPermissions>, MemoryRefusal> {
            if address.image_address() != Some(0x2000) || len != 8 || stack_owner.is_some() {
                return Err(MemoryRefusal::InstructionSource);
            }
            let held = sources
                .held_permissions(address, u64::try_from(len).unwrap_or(u64::MAX))?
                .unwrap_or(InstructionPermissions::readable(false, true));
            sources.set_permissions(address, u64::try_from(len).unwrap_or(u64::MAX), permissions);
            Ok(Some(held))
        }
    }

    /// `mprotect(address, size, protection)` in POSIX's encoding.
    const MPROTECT: LibraryModel = LibraryModel::ProtectCode {
        address: Operand::Argument(0),
        size: Operand::Argument(1),
        protection: 2,
        encoding: ProtectionEncoding::Posix,
        result: ProtectionResult::ZeroOrMinusOne,
        previous: None,
        requires: Conditions::NONE,
        pages: None,
    };

    /// `VirtualProtect(address, size, protection, previous)` in Windows'
    /// encoding.
    const VIRTUAL_PROTECT: LibraryModel = LibraryModel::ProtectCode {
        address: Operand::Argument(0),
        size: Operand::Argument(1),
        protection: 2,
        encoding: ProtectionEncoding::Windows,
        result: ProtectionResult::OneOrZero,
        previous: Some(3),
        requires: Conditions::NONE,
        pages: None,
    };

    /// **Each encoding decodes every access that keeps the bytes readable,
    /// and no access at all; what it encodes decodes back.** `PROT_NONE` and
    /// `PAGE_NOACCESS` are no access. POSIX bits granting a write or a fetch
    /// without `PROT_READ`, or with a bit above `PROT_EXEC`, and Windows'
    /// execute-only and modified values decode to none.
    #[test]
    fn protection_encodings_decode_readable_accesses() {
        let permissions =
            |writable, executable| InstructionPermissions::readable(writable, executable);
        for (encoding, value, expected) in [
            (
                ProtectionEncoding::Posix,
                1,
                Some(permissions(false, false)),
            ),
            (ProtectionEncoding::Posix, 3, Some(permissions(true, false))),
            (ProtectionEncoding::Posix, 5, Some(permissions(false, true))),
            (ProtectionEncoding::Posix, 7, Some(permissions(true, true))),
            (
                ProtectionEncoding::Posix,
                0,
                Some(InstructionPermissions::NO_ACCESS),
            ),
            (ProtectionEncoding::Posix, 2, None),
            (ProtectionEncoding::Posix, 6, None),
            (ProtectionEncoding::Posix, 0x0100_0007, None),
            (
                ProtectionEncoding::Windows,
                0x02,
                Some(permissions(false, false)),
            ),
            (
                ProtectionEncoding::Windows,
                0x04,
                Some(permissions(true, false)),
            ),
            (
                ProtectionEncoding::Windows,
                0x08,
                Some(permissions(true, false)),
            ),
            (
                ProtectionEncoding::Windows,
                0x20,
                Some(permissions(false, true)),
            ),
            (
                ProtectionEncoding::Windows,
                0x40,
                Some(permissions(true, true)),
            ),
            (
                ProtectionEncoding::Windows,
                0x80,
                Some(permissions(true, true)),
            ),
            (
                ProtectionEncoding::Windows,
                0x01,
                Some(InstructionPermissions::NO_ACCESS),
            ),
            (ProtectionEncoding::Windows, 0x10, None),
            (ProtectionEncoding::Windows, 0x140, None),
        ] {
            assert_eq!(encoding.decode(value), expected, "{encoding:?} {value:#x}");
        }
        for encoding in [ProtectionEncoding::Posix, ProtectionEncoding::Windows] {
            for held in [
                InstructionPermissions::NO_ACCESS,
                permissions(false, false),
                permissions(true, false),
                permissions(false, true),
                permissions(true, true),
            ] {
                assert_eq!(encoding.decode(encoding.encode(held)), Some(held));
            }
        }
    }

    /// Runs one alternative of `model` on `arguments` under
    /// [`ProtectionGuard`] on a machine of byte order `order`, returning
    /// what it returned and its control.
    fn protect(
        model: LibraryModel,
        alternative: usize,
        arguments: Vec<Value<MockTarget>>,
        state: &mut State<MockTarget>,
        order: Option<Endianness>,
    ) -> (Option<Value<MockTarget>>, ModelControl, Option<bool>) {
        let context = AnalysisContext::new(Machine {
            byte_order: order,
            ..MACHINE
        });
        let mut trace = Trace::new();
        let mut call = ModelCall::new(
            arguments,
            state,
            &mut trace,
            Access::new(&context).with_write_guard(Some(&ProtectionGuard)),
        );
        model.call_alternative(alternative, &mut call);
        let failed = call.failed();
        (call.take_returned(), call.control(), failed)
    }

    /// **A protection call installs the access its argument states over the
    /// exact mapping, on success only.** `mprotect`'s `PROT_READ |
    /// PROT_EXEC` returns zero and installs it; its failure returns minus one
    /// and installs nothing; an extent the host does not attest is refused;
    /// a protection nobody knows hands control on, and one spelling no
    /// readable access leaves the call unmodeled, either with nothing
    /// installed.
    #[test]
    fn protection_call_updates_only_the_successful_exact_mapping() {
        let base = Address::new(Root::Symbol, 0x2000, PointerSize::Bit64);
        let installed = InstructionPermissions::readable(false, true);
        let int = |value| Value::Const(ConstValue::I64(value));
        for (alternative, length, protection, expected, effective, control) in [
            (0, 8, int(5), Some(0), Some(installed), ModelControl::Return),
            (1, 8, int(5), Some(-1), None, ModelControl::Return),
            (0, 7, int(5), None, None, ModelControl::Return),
            (0, 8, Value::Unknown, None, None, ModelControl::HandOff),
            (0, 8, int(4), None, None, ModelControl::Unsupported),
        ] {
            let mut state = state();
            state.memory_mut().store_bytes(base, b"content!");
            let (returned, ended, failed) = protect(
                MPROTECT,
                alternative,
                vec![Value::Addr(base), int(length), protection],
                &mut state,
                None,
            );
            assert_eq!(
                returned,
                expected.map(|value| Value::Const(ConstValue::I32(value)))
            );
            // Each alternative states whether it is the failure; one that
            // does not return publishes nothing it states.
            assert_eq!(failed, Some(alternative == 1), "{alternative} {length}");
            assert_eq!(ended, control);
            assert_eq!(
                state.memory().instruction_sources().permissions(base),
                InForce::from(effective)
            );
            assert_eq!(state.memory().known_run(base, 8, None), b"content!");
            assert_eq!(
                state.memory().refusal(),
                (length != 8).then_some(MemoryRefusal::InstructionSource)
            );
        }
    }

    /// **A protection change over pages the run cannot place hands control
    /// on, changing nothing.** As a mapping it cannot place does: the change
    /// may take away or grant the access the code it executes next needs.
    /// `mprotect` at an address nobody knows, at an input's, which may be
    /// any storage, at one known only to lie on a page (a segment's, as a
    /// loader protects it where the mapping that placed it met its failure
    /// on another path), at an offset nobody knows in a block, for a length
    /// nobody knows, or to a protection nobody knows, does so on its
    /// successful alternative. The controls: a protection
    /// spelling no access is unmodeled; a known extent and protection
    /// install it.
    #[test]
    fn a_protection_change_the_run_cannot_place_hands_control_on() {
        let base = Address::new(Root::Symbol, 0x2000, PointerSize::Bit64);
        let int = |value| Value::Const(ConstValue::I64(value));
        let paged = Value::partial_integer(IntegerBits::new(64, 0xfff, 0).unwrap(), false);
        let within = Value::Within {
            root: Root::Heap(0),
            width: PointerSize::Bit64,
        };
        let input = Value::Addr(Address::new(
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(0),
                run: 0,
            },
            0,
            PointerSize::Bit64,
        ));
        for (case, address, length, protection, control) in [
            ("input", input, int(8), int(5), ModelControl::HandOff),
            (
                "unknown address",
                Value::Unknown,
                int(8),
                int(5),
                ModelControl::HandOff,
            ),
            (
                "paged address",
                paged,
                int(8),
                int(5),
                ModelControl::HandOff,
            ),
            (
                "offset in a block",
                within,
                int(8),
                int(5),
                ModelControl::HandOff,
            ),
            (
                "unknown length",
                Value::Addr(base),
                Value::Unknown,
                int(5),
                ModelControl::HandOff,
            ),
            (
                "unknown protection",
                Value::Addr(base),
                int(8),
                Value::Unknown,
                ModelControl::HandOff,
            ),
            (
                "no access",
                Value::Addr(base),
                int(8),
                int(4),
                ModelControl::Unsupported,
            ),
            (
                "placed",
                Value::Addr(base),
                int(8),
                int(5),
                ModelControl::Return,
            ),
        ] {
            let mut state = state();
            state.memory_mut().store_bytes(base, b"content!");
            let (returned, ended, failed) = protect(
                MPROTECT,
                0,
                vec![address, length, protection],
                &mut state,
                None,
            );
            assert_eq!(ended, control, "{case}");
            assert_eq!(failed, Some(false), "{case}");
            let placed = control == ModelControl::Return;
            assert_eq!(
                returned,
                placed.then_some(Value::Const(ConstValue::I32(0))),
                "{case}"
            );
            assert_eq!(
                state.memory().instruction_sources().permissions(base),
                InForce::from(placed.then_some(InstructionPermissions::readable(false, true))),
                "{case}"
            );
            assert_eq!(
                state.memory().known_run(base, 8, None),
                b"content!",
                "{case}"
            );
            assert_eq!(state.memory().refusal(), None, "{case}");
        }
    }

    /// **A kernel's protection call returns at the pointer width, a failure
    /// as some negated `errno`.** Linux's `mprotect` system call returns zero
    /// at the pointer width on success; on failure it returns a negated
    /// `errno`, which no one number is: what is known is its bits from 12 up,
    /// all set, so it is negative and nonzero. The control: the library's
    /// `mprotect` returns a 32-bit zero or minus one.
    #[test]
    fn a_kernel_protection_call_returns_a_negated_errno_at_the_pointer_width() {
        let kernel = ProtectionResult::Kernel(KernelError::Negated);
        assert_eq!(kernel.kind(), ModelValue::Offset);
        assert_eq!(
            kernel.returned::<MockTarget>(true, PointerSize::Bit64),
            Value::Const(ConstValue::I64(0))
        );
        let failed = kernel.returned::<MockTarget>(false, PointerSize::Bit64);
        let bits = failed.integer_bits().expect("known bits");
        assert_eq!(bits.width(), 64);
        assert_eq!(bits.ones(), u128::from(u64::MAX) & !0xfff);
        assert_eq!(bits.sign(), Some(true));
        assert!(failed.constant().is_none());
        // A kernel that flags its failure apart returns the `errno` itself:
        // its bits from 12 up all clear.
        let flagged = ProtectionResult::Kernel(KernelError::Flagged);
        assert_eq!(flagged.kind(), ModelValue::Offset);
        assert_eq!(
            flagged.returned::<MockTarget>(true, PointerSize::Bit64),
            Value::Const(ConstValue::I64(0))
        );
        let failed = flagged.returned::<MockTarget>(false, PointerSize::Bit64);
        let bits = failed.integer_bits().expect("known bits");
        assert_eq!(bits.zeros(), u128::from(u64::MAX) & !0xfff);
        assert_eq!(bits.sign(), Some(false));
        assert!(failed.constant().is_none());
        let library = ProtectionResult::ZeroOrMinusOne;
        assert_eq!(library.kind(), ModelValue::Int32);
        assert_eq!(
            library.returned::<MockTarget>(false, PointerSize::Bit64),
            Value::Const(ConstValue::I32(-1))
        );
    }

    /// A four-byte symbol at the start of the protected mapping.
    #[derive(Debug)]
    struct ShortSymbol;

    impl ObjectExtents for ShortSymbol {
        fn object(&self, address: Address) -> Option<StorageObject> {
            let object = StorageObject {
                start: 0x2000,
                bytes: 4,
                kind: ObjectKind::Global,
                source: ExtentSource::Symbol,
            };
            object.reach(address).is_some().then_some(object)
        }
    }

    /// **A protection change is no access to the bytes it covers.** A page's
    /// protection reaches past the objects it holds: `mprotect` of the
    /// eight-byte mapping whose first four bytes are a sized symbol installs
    /// the access and finds nothing past the symbol's extent.
    #[test]
    fn a_protection_change_reaches_past_its_objects() {
        let base = Address::new(Root::Symbol, 0x2000, PointerSize::Bit64);
        let mut state = state();
        let findings = Findings::default();
        state.memory_mut().set_object_extents(Arc::new(ShortSymbol));
        state.memory_mut().set_findings(findings.clone());
        state.memory_mut().set_writer(
            0,
            WriteSite {
                body: 0,
                block: 0,
                instruction: 0,
            },
        );
        let int = |value| Value::Const(ConstValue::I64(value));
        let (returned, ended, _) = protect(
            MPROTECT,
            0,
            vec![Value::Addr(base), int(8), int(5)],
            &mut state,
            None,
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        assert_eq!(ended, ModelControl::Return);
        assert_eq!(findings.all(), []);
    }

    /// **`VirtualProtect` reports the access it replaces and returns a
    /// `BOOL`.** Flipping code writable writes the `PAGE_EXECUTE_READ` it
    /// held to the out cell, in the target's byte order, and returns one;
    /// flipping it back reports the `PAGE_READWRITE` installed in between.
    /// With no byte order stated the cell is written unknown. Its failure
    /// returns zero and writes nothing, and an out cell that names no
    /// address leaves the call unmodeled.
    #[test]
    fn a_protection_call_reports_the_access_it_replaces() {
        let base = Address::new(Root::Symbol, 0x2000, PointerSize::Bit64);
        let int = |value| Value::Const(ConstValue::I64(value));
        let arguments = |protection| vec![Value::Addr(base), int(8), int(protection), stack(-8)];
        let spelled = |order, value: u32| match order {
            Some(Endianness::Big) => value.to_be_bytes().to_vec(),
            Some(Endianness::Little) => value.to_le_bytes().to_vec(),
            None => Vec::new(),
        };
        for order in [Some(Endianness::Little), Some(Endianness::Big), None] {
            let mut flipped = state();
            for (protection, reported) in [(0x04, 0x20), (0x20, 0x04)] {
                let (returned, _, _) = protect(
                    VIRTUAL_PROTECT,
                    0,
                    arguments(protection),
                    &mut flipped,
                    order,
                );
                assert_eq!(returned, Some(Value::Const(ConstValue::I32(1))));
                assert_eq!(
                    flipped.memory().known_run(at(-8), 4, None),
                    spelled(order, reported)
                );
            }
        }

        let mut failed = state();
        let (returned, _, _) = protect(
            VIRTUAL_PROTECT,
            1,
            arguments(0x04),
            &mut failed,
            Some(Endianness::Little),
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        assert!(failed.memory().known_run(at(-8), 4, None).is_empty());

        let mut unnamed = state();
        let (returned, control, _) = protect(
            VIRTUAL_PROTECT,
            0,
            vec![Value::Addr(base), int(8), int(0x04), Value::Unknown],
            &mut unnamed,
            Some(Endianness::Little),
        );
        assert_eq!((returned, control), (None, ModelControl::Unsupported));
        assert_eq!(
            unnamed.memory().instruction_sources().permissions(base),
            InForce::OWN
        );
    }

    /// A guard admitting any protection change, which records the extent it
    /// was asked to change.
    #[derive(Debug, Default)]
    struct RecordingGuard(Mutex<Option<(u64, usize)>>);

    impl RecordingGuard {
        /// The extent the guard was asked to change, if any.
        fn asked(&self) -> Option<(u64, usize)> {
            self.0.lock().ok().and_then(|asked| *asked)
        }
    }

    impl MemoryWriteGuard for RecordingGuard {
        fn check_write(
            &self,
            _: &mut InstructionSources,
            _: Address,
            _: usize,
        ) -> Result<(), MemoryRefusal> {
            Ok(())
        }

        fn change_instruction_permissions(
            &self,
            sources: &mut InstructionSources,
            address: Address,
            len: usize,
            _: Option<u32>,
            permissions: InstructionPermissions,
        ) -> Result<Option<InstructionPermissions>, MemoryRefusal> {
            if let Ok(mut asked) = self.0.lock() {
                *asked = Some((address.offset().cast_unsigned(), len));
            }
            sources.set_permissions(address, u64::try_from(len).unwrap_or(u64::MAX), permissions);
            Ok(Some(InstructionPermissions::readable(false, true)))
        }
    }

    /// An image whose integers are its symbols' addresses (a stated load
    /// base), serving no bytes: what makes an address's bits known, which a
    /// page rounding reads.
    fn loaded_image() -> BytesImage {
        BytesImage::new().with_number_offset(0)
    }

    /// `NtProtectVirtualMemory(process, &base, &size, protection, previous)`
    /// for the current process, over whole 4096-byte pages.
    fn nt_protect() -> LibraryModel {
        LibraryModel::ProtectCode {
            address: Operand::Through { through: 1 },
            size: Operand::Through { through: 2 },
            protection: 3,
            encoding: ProtectionEncoding::Windows,
            result: ProtectionResult::NtStatus {
                failure: 0xC000_0045_u32 as i32,
            },
            previous: Some(4),
            requires: Conditions::of([Condition {
                operand: Operand::Argument(0),
                test: Test::Equals(-1),
            }])
            .unwrap_or_else(|| process::abort()),
            pages: Some(Pages {
                size: 4096,
                exact: true,
            }),
        }
    }

    /// **A protection call through cells changes whole pages and writes the
    /// extent it changed back.** `NtProtectVirtualMemory(-1, &base, &size,
    /// PAGE_READWRITE, &previous)` with a base 0x10 into a page of an image
    /// whose load base is stated and a size of 0x20 changes the whole page:
    /// the guard is asked for 0x2000 and 4096
    /// bytes, `base` and `size` are written back as that page, `previous`
    /// holds the access it replaced, and the call returns `STATUS_SUCCESS`.
    /// Failing, it returns its status and changes nothing. The control:
    /// another process leaves the call unmodeled.
    #[test]
    fn a_protection_call_through_cells_changes_whole_pages() {
        let prepared = || {
            let mut state = state();
            state.memory_mut().store_address(
                at(-8),
                Address::new(Root::Symbol, 0x2010, PointerSize::Bit64),
                8,
            );
            state
                .memory_mut()
                .store_bytes(at(-16), &0x20_u64.to_le_bytes());
            state
        };
        let arguments = |process: i64| {
            vec![
                Value::Const(ConstValue::I64(process)),
                stack(-8),
                stack(-16),
                Value::Const(ConstValue::I64(0x04)),
                stack(-24),
            ]
        };
        let run = |alternative, process, state: &mut State<MockTarget>, guard: &RecordingGuard| {
            let image = loaded_image();
            let context = AnalysisContext::new(Machine {
                byte_order: Some(Endianness::Little),
                ..MACHINE
            })
            .with_image(&image);
            let mut trace = Trace::new();
            let mut call = ModelCall::new(
                arguments(process),
                state,
                &mut trace,
                Access::new(&context).with_write_guard(Some(guard)),
            );
            nt_protect().call_alternative(alternative, &mut call);
            (call.take_returned(), call.control())
        };

        let guard = RecordingGuard::default();
        let mut changed = prepared();
        let (returned, _) = run(0, -1, &mut changed, &guard);
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        assert_eq!(guard.asked(), Some((0x2000, 4096)));
        let Loaded::Address(base) = changed.memory().load(at(-8), 8, None) else {
            process::abort()
        };
        assert_eq!(base.image_address(), Some(0x2000));
        assert_eq!(
            changed.memory().known_run(at(-16), 8, None),
            4096_u64.to_le_bytes()
        );
        assert_eq!(
            changed.memory().known_run(at(-24), 4, None),
            0x20_u32.to_le_bytes()
        );

        let guard = RecordingGuard::default();
        let mut failed = prepared();
        let (returned, _) = run(1, -1, &mut failed, &guard);
        assert_eq!(
            returned,
            Some(Value::Const(ConstValue::I32(0xC000_0045_u32 as i32)))
        );
        assert_eq!(guard.asked(), None);
        assert_eq!(
            failed.memory().known_run(at(-16), 8, None),
            0x20_u64.to_le_bytes()
        );

        let guard = RecordingGuard::default();
        let (_, control) = run(0, 4, &mut prepared(), &guard);
        assert_eq!(control, ModelControl::Unsupported);
        assert_eq!(guard.asked(), None);
    }

    /// The read-only region's bytes: `"%s\n"` at `0x1000`, `"%d%n"` at
    /// `0x1010`.
    const DATA_READ_ONLY: [u8; 0x20] =
        *b"%s\n\0\0\0\0\0\0\0\0\0\0\0\0\0%d%n\0\0\0\0\0\0\0\0\0\0\0\0";

    /// An image of a read-only region at `0x1000` holding format strings and
    /// a writable one at `0x3000`, for the routines that write data.
    fn data_image() -> BytesImage {
        BytesImage::new()
            .with_span(0x1000, DATA_READ_ONLY, Mutability::ReadOnly)
            .with_unread_span(0x3000, 0x100, Mutability::Writable)
    }

    /// A source audit: every unresolved write is refused, but one at a
    /// known stack pointer where `stack` says the stack holds no code, and
    /// every one where `unplaced` says nothing is code; data a routine that
    /// writes no code writes only where `data` says; and each placed write
    /// is recorded.
    #[derive(Debug, Default)]
    struct AuditGuard {
        data: bool,
        stack: bool,
        unplaced: bool,
        written: Mutex<Vec<(u64, usize)>>,
    }

    impl AuditGuard {
        fn written(&self) -> Vec<(u64, usize)> {
            self.written
                .lock()
                .map(|written| written.clone())
                .unwrap_or_default()
        }
    }

    impl MemoryWriteGuard for AuditGuard {
        fn check_unresolved_write(
            &self,
            _: &mut WritePath<'_>,
            reach: WriteReach,
            _: Option<usize>,
        ) -> Result<(), MemoryRefusal> {
            if self.unplaced
                || (self.stack && reach.root().is_some_and(|root| root.is_stack_storage()))
            {
                Ok(())
            } else {
                Err(MemoryRefusal::UnresolvedWrite)
            }
        }

        fn check_unresolved_data_write(
            &self,
            path: &mut WritePath<'_>,
        ) -> Result<(), MemoryRefusal> {
            if self.data {
                Ok(())
            } else {
                self.check_unresolved_write(path, WriteReach::Anywhere, None)
            }
        }

        fn check_write(
            &self,
            _: &mut InstructionSources,
            address: Address,
            len: usize,
        ) -> Result<(), MemoryRefusal> {
            if let (Ok(mut written), Some(at)) = (self.written.lock(), address.image_address()) {
                written.push((at, len));
            }
            Ok(())
        }
    }

    fn symbol(address: i64) -> Value<MockTarget> {
        Value::Addr(Address::new(Root::Symbol, address, PointerSize::Bit64))
    }

    /// Runs a routine that writes data, `writes`, on `arguments` under
    /// `guard` ([`run_model`]).
    fn write_data(
        writes: DataWrites,
        arguments: Vec<Value<MockTarget>>,
        guard: &AuditGuard,
    ) -> State<MockTarget> {
        run_model(&LibraryModel::WritesData(writes), arguments, &[], guard)
    }

    /// Runs `model` on `arguments`, which it reaches through as `reaches`
    /// bound, over the data image under `guard`, with the stack's `-16`
    /// holding `"abc"` and the fetch vouched for beforehand.
    fn run_model(
        model: &LibraryModel,
        arguments: Vec<Value<MockTarget>>,
        reaches: &[PointerReach],
        guard: &AuditGuard,
    ) -> State<MockTarget> {
        let image = data_image();
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let mut state = state();
        state.memory_mut().store_bytes(at(-16), b"abc");
        state
            .memory_mut()
            .instruction_sources_mut()
            .synchronize_fetch();
        let mut trace = Trace::new();
        let mut call = ModelCall::new(
            arguments,
            &mut state,
            &mut trace,
            Access::new(&context).with_write_guard(Some(guard)),
        )
        .with_reaches(reaches);
        model.call(&mut call);
        state
    }

    /// **A write of unknown length runs only through the storage it starts
    /// in.** A confined routine handed a pointer into the frame, bounded by
    /// nothing, forgets the frame, and the stack escapes; a block of the
    /// heap whose address escaped, which may hold code a run wrote, keeps
    /// its bytes, and so does the writable image's `0x3040`. Handed a pointer into the block
    /// instead, it forgets the block and keeps the frame; handed null, it
    /// writes nothing. The control: a pointer nobody knows may reach
    /// anything the program let escape, the block and the image, and
    /// forgets them; the private frame keeps its bytes.
    #[test]
    fn a_write_of_unknown_length_runs_only_through_the_storage_it_starts_in() {
        let image = data_image();
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let guard = AuditGuard {
            data: true,
            stack: true,
            unplaced: true,
            ..AuditGuard::default()
        };
        let block = Address::new(Root::Heap(0), 0, PointerSize::Bit64);
        let cell = Address::new(Root::Symbol, 0x3040, PointerSize::Bit64);
        for (argument, kept) in [
            (Value::Const(ConstValue::U64(0)), [true, true, true]),
            (stack(-16), [false, true, true]),
            (Value::Addr(block), [true, false, true]),
            (Value::Unknown, [true, false, false]),
        ] {
            let mut state = state();
            state
                .memory_mut()
                .allocate(block.root(), Some(2), None, None);
            state.memory_mut().escape_heap(block.root());
            state.memory_mut().store_bytes(at(-16), b"abc");
            state.memory_mut().store_bytes(block, b"\x90\xc3");
            state.memory_mut().store_bytes(cell, b"x");
            let mut trace = Trace::new();
            let mut call = ModelCall::new(
                vec![argument.clone()],
                &mut state,
                &mut trace,
                Access::new(&context).with_write_guard(Some(&guard)),
            );
            LibraryModel::WritesData(DataWrites {
                confined: true,
                ..DataWrites::default()
            })
            .call(&mut call);
            let memory = state.memory();
            assert_eq!(memory.refusal(), None, "{argument:?}");
            let held = [
                memory.known_run(at(-16), 3, None) == b"abc",
                memory.known_run(block, 2, None) == b"\x90\xc3",
                matches!(
                    memory.load(cell, 1, Some(&image)),
                    Loaded::Bytes(bytes) if bytes.as_slice() == b"x"
                ),
            ];
            assert_eq!(held, kept, "{argument:?}");
        }
    }

    /// **A routine writes no further than its declaration bounds it.**
    /// `read(fd, buf, count)` writes `count` bytes of `buf` at most: with
    /// `count` a known 2, the stack's `-16` and `-15` read unknown after it
    /// and `-14` keeps its `c`, and the frame stays private, the write being
    /// placed. A bound of one byte stated outright keeps `-15` as well, and
    /// so does the tighter of the two stated together. The controls: a count
    /// nobody knows, and no bound stated, leave the write unbounded, and the
    /// frame escapes and is forgotten.
    #[test]
    fn a_routine_writes_no_further_than_its_declaration_bounds_it() {
        let guard = AuditGuard {
            data: true,
            stack: true,
            ..AuditGuard::default()
        };
        let read = LibraryModel::WritesData(DataWrites {
            read_only: ArgumentSet::EMPTY.with(0).with(2),
            confined: true,
            ..DataWrites::default()
        });
        let counted = PointerReach {
            arg: 1,
            extent: PointeeExtent::InArgument {
                index: 2,
                element_bytes: 1,
            },
        };
        let one = PointerReach {
            arg: 1,
            extent: PointeeExtent::Bytes(1),
        };
        let two = Value::Const(ConstValue::I64(2));
        for (reaches, count, kept) in [
            (vec![counted], two.clone(), [false, false, true]),
            (vec![one], Value::Unknown, [false, true, true]),
            (vec![counted, one], two.clone(), [false, true, true]),
            (vec![counted], Value::Unknown, [false, false, false]),
            (Vec::new(), two.clone(), [false, false, false]),
        ] {
            let state = run_model(
                &read,
                vec![Value::Unknown, stack(-16), count.clone()],
                &reaches,
                &guard,
            );
            let memory = state.memory();
            assert_eq!(memory.refusal(), None, "{reaches:?} {count:?}");
            let held: Vec<bool> = (-16..-13)
                .map(|offset| memory.known_run(at(offset), 1, None).len() == 1)
                .collect();
            assert_eq!(held, kept, "{reaches:?} {count:?}");
            assert_eq!(memory.stack_escaped(), !kept[2], "{reaches:?} {count:?}");
        }
    }

    /// **A routine that writes no code leaves the code vouched for.** It
    /// writes the rest of the object its pointer reaches, through the audit
    /// as any write, and what escaped; the private stack it was handed no
    /// pointer into keeps its bytes, and so does what it only reads. A
    /// routine that may write anything leaves no fetch vouched for.
    #[test]
    fn a_routine_writing_data_writes_what_its_pointers_reach_and_no_code() {
        let guard = AuditGuard {
            data: true,
            ..AuditGuard::default()
        };
        let written = write_data(
            DataWrites {
                read_only: ArgumentSet::EMPTY.with(1),
                ..DataWrites::default()
            },
            vec![symbol(0x3010), symbol(0x1000)],
            &guard,
        );
        assert_eq!(written.memory().refusal(), None);
        assert_eq!(guard.written(), vec![(0x3010, 0xf0)]);
        assert_eq!(written.memory().known_run(at(-16), 3, None), b"abc");
        assert!(written.memory().instruction_sources().fetch_synchronized());

        let mut clobbered = state();
        clobbered
            .memory_mut()
            .instruction_sources_mut()
            .synchronize_fetch();
        clobbered.memory_mut().clobber();
        assert!(
            !clobbered
                .memory()
                .instruction_sources()
                .fetch_synchronized()
        );
    }

    /// **A routine that writes data forgets the writable image but keeps
    /// what binds code.** Writable image bytes, written before or never,
    /// read unknown after it (a copy-relocated `optind` after `getopt`), and
    /// read-only ones keep the image's bytes. A pointer cell of the writable
    /// image keeps its initial binding (an import's slot): the routine writes
    /// no code, and no slot binding code. The control: a call that may write
    /// anything drops the binding.
    #[test]
    fn a_routine_writing_data_forgets_writable_image_and_keeps_bindings() {
        let image = data_image();
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let guard = AuditGuard {
            data: true,
            ..AuditGuard::default()
        };
        let address = |at: i64| Address::new(Root::Symbol, at, PointerSize::Bit64);
        let mut state = state();
        state.memory_mut().store_bytes(address(0x3040), b"x");
        let mut trace = Trace::new();
        let mut call = ModelCall::new(
            Vec::new(),
            &mut state,
            &mut trace,
            Access::new(&context).with_write_guard(Some(&guard)),
        );
        LibraryModel::WritesData(DataWrites::default()).call(&mut call);
        let memory = state.memory();
        assert_eq!(memory.refusal(), None);
        for at in [0x3040, 0x3020] {
            assert!(
                matches!(memory.load(address(at), 1, Some(&image)), Loaded::Unknown),
                "{at:#x}"
            );
        }
        assert!(matches!(
            memory.load(address(0x1000), 2, Some(&image)),
            Loaded::Bytes(bytes) if bytes.as_slice() == b"%s"
        ));
        assert!(memory.initial_image_binding(address(0x3080), 8));

        state.memory_mut().clobber();
        assert!(!state.memory().initial_image_binding(address(0x3080), 8));
    }

    /// **A confined routine writes no data but what its arguments reach.**
    /// `read` sets `errno` and fills its buffer: with no argument, the
    /// writable image's byte at `0x3040`, data the program let escape, keeps
    /// what it held. The control: the same routine unconfined forgets it.
    #[test]
    fn a_confined_routine_keeps_the_data_the_program_let_escape() {
        let image = data_image();
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let guard = AuditGuard {
            data: true,
            ..AuditGuard::default()
        };
        let address = |at: i64| Address::new(Root::Symbol, at, PointerSize::Bit64);
        for confined in [true, false] {
            let mut state = state();
            state.memory_mut().store_bytes(address(0x3040), b"x");
            let mut trace = Trace::new();
            let mut call = ModelCall::new(
                Vec::new(),
                &mut state,
                &mut trace,
                Access::new(&context).with_write_guard(Some(&guard)),
            );
            LibraryModel::WritesData(DataWrites {
                confined,
                ..DataWrites::default()
            })
            .call(&mut call);
            let kept = matches!(
                state.memory().load(address(0x3040), 1, Some(&image)),
                Loaded::Bytes(bytes) if bytes.as_slice() == b"x"
            );
            assert_eq!(kept, confined, "confined: {confined}");
        }
    }

    /// **A pointer into the frame makes the frame escape.** Nothing bounds
    /// what of the frame such a pointer reaches, so the routine may have
    /// written all of it; one it only reads leaves the frame private. The
    /// write is one of unknown length the policy judges: a guard for which
    /// the stack may hold code refuses it.
    #[test]
    fn a_pointer_into_the_frame_a_routine_writes_through_forgets_the_frame() {
        let refusing = AuditGuard {
            data: true,
            ..AuditGuard::default()
        };
        let state = write_data(DataWrites::default(), vec![stack(-16)], &refusing);
        assert_eq!(
            state.memory().refusal(),
            Some(MemoryRefusal::UnresolvedWrite)
        );
        for (read_only, kept) in [
            (ArgumentSet::EMPTY, false),
            (ArgumentSet::EMPTY.with(0), true),
        ] {
            let guard = AuditGuard {
                data: true,
                stack: true,
                ..AuditGuard::default()
            };
            let state = write_data(
                DataWrites {
                    read_only,
                    ..DataWrites::default()
                },
                vec![stack(-16)],
                &guard,
            );
            assert_eq!(state.memory().refusal(), None);
            assert_eq!(
                state.memory().known_run(at(-16), 3, None) == b"abc",
                kept,
                "{read_only:?}"
            );
        }
    }

    /// **A write under one root at an offset nobody knows is judged in that
    /// root.** A pointer the run knows only to lie in the stack
    /// ([`Value::Within`]) reaches the stack and nothing else, so the policy
    /// is told the root: a guard that admits unplaced writes into the stack
    /// admits it, and the stack's bytes are forgotten; a guard for which the
    /// stack may hold code refuses it.
    #[test]
    fn a_write_within_one_root_is_judged_in_that_root() {
        let within = Value::Within {
            root: Root::Stack,
            width: PointerSize::Bit64,
        };
        for (stack, refused) in [(true, false), (false, true)] {
            let guard = AuditGuard {
                data: true,
                stack,
                ..AuditGuard::default()
            };
            let state = write_data(DataWrites::default(), vec![within.clone()], &guard);
            assert_eq!(
                state.memory().refusal(),
                refused.then_some(MemoryRefusal::UnresolvedWrite),
                "stack: {stack}"
            );
            if !refused {
                assert_ne!(state.memory().known_run(at(-16), 3, None), b"abc");
            }
        }
    }

    /// **An unknown pointer is an unresolved write unless its type holds no
    /// code.** `read(fd, buf, n)` into code is how a program loads code, so
    /// a byte buffer nobody can place may be code; a `FILE *` cannot be.
    /// A known integer is no pointer: null reaches nothing. So is a pointer
    /// to an object nobody can place (a `FILE *` loaded from `stdout`), and a
    /// typed one into the frame escapes the frame without asking the policy.
    #[test]
    fn an_unknown_pointer_is_unresolved_unless_its_type_holds_no_code() {
        let opaque = Value::Addr(Address::new(
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(3),
                run: 0,
            },
            0,
            PointerSize::Bit64,
        ));
        for (argument, typed, refused) in [
            (Value::Unknown, ArgumentSet::EMPTY, true),
            (Value::Unknown, ArgumentSet::EMPTY.with(0), false),
            (Value::Const(ConstValue::I64(0)), ArgumentSet::EMPTY, false),
            (opaque.clone(), ArgumentSet::EMPTY, true),
            (opaque.clone(), ArgumentSet::EMPTY.with(0), false),
            (stack(-16), ArgumentSet::EMPTY, true),
            (stack(-16), ArgumentSet::EMPTY.with(0), false),
        ] {
            let guard = AuditGuard {
                data: true,
                ..AuditGuard::default()
            };
            let state = write_data(
                DataWrites {
                    typed,
                    ..DataWrites::default()
                },
                vec![argument.clone()],
                &guard,
            );
            assert_eq!(
                state.memory().refusal(),
                refused.then_some(MemoryRefusal::UnresolvedWrite),
                "{argument:?} {typed:?}"
            );
        }
    }

    /// **An admitted write nobody can place may write code; one into the
    /// stack may not.** Where the policy admits it, a write through a
    /// pointer nobody knows, or into an object nobody can place, leaves no
    /// fetch vouched for; one into the frame, which a policy admits only
    /// where the stack holds no code, forgets the frame's data and keeps the
    /// fetch. The private frame the others were handed no pointer into keeps
    /// its bytes.
    #[test]
    fn an_admitted_unplaced_write_forgets_code_only_where_code_may_be() {
        let opaque = Value::Addr(Address::new(
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(3),
                run: 0,
            },
            0,
            PointerSize::Bit64,
        ));
        for (argument, synchronized, frame_kept) in [
            (Value::Unknown, false, true),
            (opaque, false, true),
            (stack(-16), true, false),
        ] {
            let guard = AuditGuard {
                data: true,
                unplaced: true,
                ..AuditGuard::default()
            };
            let state = write_data(DataWrites::default(), vec![argument.clone()], &guard);
            assert_eq!(state.memory().refusal(), None, "{argument:?}");
            assert_eq!(
                state.memory().instruction_sources().fetch_synchronized(),
                synchronized,
                "{argument:?}"
            );
            assert_eq!(
                state.memory().known_run(at(-16), 3, None) == b"abc",
                frame_kept,
                "{argument:?}"
            );
        }
    }

    /// **A string copy nobody can read forgets its destination, not all
    /// memory.** `strcpy(buffer, s)` with `s` unknown writes from `buffer`
    /// to the end of the object it lies in, through the audit as any write;
    /// the frame it was handed no pointer into keeps its bytes, and the
    /// fetch stays vouched for. Appending does the same past what the
    /// buffer holds.
    #[test]
    fn an_unknown_string_forgets_the_rest_of_its_destination() {
        for (model, written) in [
            // The copy checks the first byte it must write first.
            (
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![(0x3010, 1), (0x3010, 0xf0)],
            ),
            (
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![(0x3010, 0xf0)],
            ),
        ] {
            let guard = AuditGuard::default();
            let state = run_model(&model, vec![symbol(0x3010), Value::Unknown], &[], &guard);
            assert_eq!(state.memory().refusal(), None, "{model:?}");
            assert_eq!(guard.written(), written, "{model:?}");
            assert_eq!(
                state.memory().known_run(at(-16), 3, None),
                b"abc",
                "{model:?}"
            );
            assert!(
                state.memory().instruction_sources().fetch_synchronized(),
                "{model:?}"
            );
        }
    }

    /// **A routine that keeps a function it is handed runs as its model.**
    /// `signal(sig, handler)` stores `handler` and calls nothing, so the
    /// model accounts for that argument and writes nothing through it. The
    /// control: one that keeps nothing accounts for no function and writes
    /// through the same pointer.
    #[test]
    fn a_routine_keeping_a_function_accounts_for_it_and_writes_nothing_through_it() {
        for (kept, written) in [
            (ArgumentSet::EMPTY.with(0), Vec::new()),
            (ArgumentSet::EMPTY, vec![(0x3010, 0xf0)]),
        ] {
            let model = LibraryModel::WritesData(DataWrites {
                kept,
                ..DataWrites::default()
            });
            assert_eq!(model.accounts_for_callback(0), !kept.is_empty());
            assert!(!model.accounts_for_callback(1));
            let guard = AuditGuard {
                data: true,
                ..AuditGuard::default()
            };
            let state = run_model(&model, vec![symbol(0x3010)], &[], &guard);
            assert_eq!(state.memory().refusal(), None, "{kept:?}");
            assert_eq!(guard.written(), written, "{kept:?}");
        }
    }

    /// **A guard that says nothing of data refuses it.** The default answer
    /// for a routine's escaped data is the guard's answer for any unresolved
    /// write.
    #[test]
    fn a_guard_that_says_nothing_of_data_refuses_what_escaped() {
        let guard = AuditGuard::default();
        let state = write_data(DataWrites::default(), Vec::new(), &guard);
        assert_eq!(
            state.memory().refusal(),
            Some(MemoryRefusal::UnresolvedWrite)
        );
    }

    /// **A format decides the arguments after it.** `fprintf(f, "%s\n", s)`
    /// writes nothing through `s`; `"%d%n"` writes through its pointer, and
    /// so may a format nobody can read.
    #[test]
    fn variadic_pointers_are_written_only_where_the_format_names_n() {
        for (format, kept) in [
            (symbol(0x1000), true),
            (symbol(0x1010), false),
            (Value::Unknown, false),
        ] {
            let guard = AuditGuard {
                data: true,
                stack: true,
                ..AuditGuard::default()
            };
            let state = write_data(
                DataWrites {
                    read_only: ArgumentSet::EMPTY.with(0),
                    format: Some(0),
                    ..DataWrites::default()
                },
                vec![format.clone(), stack(-16)],
                &guard,
            );
            assert_eq!(state.memory().refusal(), None, "{format:?}");
            assert_eq!(
                state.memory().known_run(at(-16), 3, None) == b"abc",
                kept,
                "{format:?}"
            );
        }
    }

    /// **A `%n` through a `va_list` may write anything.** `vfprintf`'s
    /// arguments are held where no argument names them, so a format that
    /// names `%n`, or one nobody can read, is a write nobody can place,
    /// which the audit refuses; one that names none writes only data.
    #[test]
    fn a_format_writing_through_a_list_is_unresolved() {
        for (format, refused) in [
            (symbol(0x1000), false),
            (symbol(0x1010), true),
            (Value::Unknown, true),
        ] {
            let guard = AuditGuard {
                data: true,
                ..AuditGuard::default()
            };
            let state = write_data(
                DataWrites {
                    read_only: ArgumentSet::EMPTY.with(0),
                    format: Some(0),
                    list: Some(1),
                    ..DataWrites::default()
                },
                vec![format.clone(), stack(-16)],
                &guard,
            );
            assert_eq!(
                state.memory().refusal(),
                refused.then_some(MemoryRefusal::UnresolvedWrite),
                "{format:?}"
            );
        }
    }

    /// Runs `model` on `arguments` over `state`, returning what it returned.
    fn call(
        model: LibraryModel,
        arguments: Vec<Value<MockTarget>>,
        state: &mut State<MockTarget>,
        trace: &mut Trace,
    ) -> Option<Value<MockTarget>> {
        let context = AnalysisContext::new(MACHINE);
        let mut call = ModelCall::new(arguments, state, trace, Access::new(&context));
        model.call(&mut call);
        call.take_returned()
    }

    fn state() -> State<MockTarget> {
        State::new(
            Frame::enter_at(
                &SsaFunction::new(0, 0),
                0,
                0,
                Address::new(Root::Stack, 0, PointerSize::Bit64),
                vec![],
                PointerSize::Bit64,
            )
            .with_stack_extent(Some(-64..0)),
        )
    }

    fn at(offset: i64) -> Address {
        Address::new(Root::Stack, offset, PointerSize::Bit64)
    }

    /// `memcpy` copies known bytes, records its writes, and keeps a loop
    /// replaceable; `strlen` measures a known string.
    #[test]
    fn copy_and_length_act_on_known_bytes() {
        let mut state = state();
        let mut trace = Trace::new();
        state.memory_mut().store_bytes(at(-16), b"abc\0");
        trace.enter_loop(0, 0);
        let returned = call(
            LibraryModel::Copy,
            vec![stack(-8), stack(-16), Value::Const(ConstValue::I64(4))],
            &mut state,
            &mut trace,
        );
        assert_eq!(returned, Some(stack(-8)));
        assert_eq!(state.memory().known_run(at(-8), 4, None), b"abc\0".to_vec());
        assert_eq!(
            trace.loops().first().map(|visit| visit.written_bytes()),
            Some(4)
        );
        assert!(<LibraryModel as CallModel<MockTarget>>::only_memory(
            &LibraryModel::Copy
        ));
        let length = call(
            LibraryModel::Length {
                unit: StringUnit::Byte,
                bound: None,
            },
            vec![stack(-8)],
            &mut state,
            &mut trace,
        );
        assert_eq!(length, Some(Value::Const(ConstValue::I64(3))));
    }

    /// **A model's returned argument is what it returns.** A copy, a fill, a
    /// string copy and a string append each hand back the argument
    /// `returned_argument` names, run on known bytes; a length is a value of
    /// its own and names none.
    #[test]
    fn a_models_returned_argument_is_what_it_returns() {
        let four = Value::Const(ConstValue::I64(4));
        for (model, arguments) in [
            (
                LibraryModel::Copy,
                vec![stack(-32), stack(-16), four.clone()],
            ),
            (
                LibraryModel::Fill,
                vec![stack(-32), Value::Const(ConstValue::I32(0x78)), four],
            ),
            (
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-32), stack(-16)],
            ),
            (
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-32), stack(-16)],
            ),
            (
                LibraryModel::Length {
                    unit: StringUnit::Byte,
                    bound: None,
                },
                vec![stack(-16)],
            ),
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-32), b"xy\0");
            state.memory_mut().store_bytes(at(-16), b"abc\0");
            let expected = model
                .returned_argument()
                .and_then(|index| arguments.get(index).cloned());
            let returned = call(model, arguments.clone(), &mut state, &mut trace);
            match expected {
                Some(argument) => assert_eq!(returned, Some(argument), "{model:?}"),
                None => assert_ne!(returned, arguments.first().cloned(), "{model:?}"),
            }
        }
    }

    /// Unknown or absent string addresses cannot justify removing their reads.
    #[test]
    fn length_model_requires_a_resolved_input_address() {
        for (arguments, expected) in [
            (vec![], None),
            (vec![Value::Unknown], None),
            (vec![Value::StackDerived], Some(Value::StackDerived)),
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-32), b"safe\0");
            trace.enter_loop(0, 0);
            assert_eq!(
                call(
                    LibraryModel::Length {
                        unit: StringUnit::Byte,
                        bound: None
                    },
                    arguments,
                    &mut state,
                    &mut trace
                ),
                expected
            );
            assert!(trace.loops().iter().all(|visit| !visit.clean));
            assert_eq!(state.memory().refusal(), None);
            assert_eq!(state.memory().known_run(at(-32), 5, None), b"safe\0");
        }
        let mut state = state();
        let mut trace = Trace::new();
        state.memory_mut().store_bytes(at(-32), b"safe\0");
        trace.enter_loop(0, 0);
        assert_eq!(
            call(
                LibraryModel::Length {
                    unit: StringUnit::Byte,
                    bound: None
                },
                vec![stack(-32)],
                &mut state,
                &mut trace
            ),
            Some(Value::Const(ConstValue::I64(4)))
        );
        assert!(trace.loops().iter().all(|visit| visit.clean));
    }

    /// A model costs a step per byte each of its memory operations spans: a
    /// copy or fill its length, a string scan the bytes it inspected and the
    /// terminator, a string copy its scan and its write.
    #[test]
    fn library_models_charge_a_step_per_byte_they_span() {
        let context = AnalysisContext::new(MACHINE);
        let five = Value::Const(ConstValue::I64(5));
        for (name, model, arguments, work) in [
            (
                "copy",
                LibraryModel::Copy,
                vec![stack(-32), stack(-16), five.clone()],
                5,
            ),
            (
                "fill",
                LibraryModel::Fill,
                vec![stack(-32), Value::Const(ConstValue::I32(0x78)), five],
                5,
            ),
            (
                "length",
                LibraryModel::Length {
                    unit: StringUnit::Byte,
                    bound: None,
                },
                vec![stack(-16)],
                7,
            ),
            (
                "copy string",
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-32), stack(-16)],
                14,
            ),
            (
                "append string",
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-32), stack(-16)],
                17,
            ),
            ("no writes", LibraryModel::NoWrites, vec![stack(-16)], 0),
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-32), b"xy\0");
            state.memory_mut().store_bytes(at(-16), b"abcdef\0");
            let mut call = ModelCall::new(arguments, &mut state, &mut trace, Access::new(&context));
            model.call(&mut call);
            assert_eq!(call.work(), work, "{name}");
        }
    }

    /// Both overlap directions and identity read the source before writing.
    #[test]
    fn copy_preserves_overlapping_source_bytes() {
        for (dest, source, expected) in [
            (-15, -16, b"aabcde".as_slice()),
            (-16, -15, b"bcdeff".as_slice()),
            (-16, -16, b"abcdef".as_slice()),
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-16), b"abcdef");
            let returned = call(
                LibraryModel::Copy,
                vec![stack(dest), stack(source), Value::Const(ConstValue::I64(5))],
                &mut state,
                &mut trace,
            );
            assert_eq!(returned, Some(stack(dest)));
            assert_eq!(state.memory().known_run(at(-16), 6, None), expected);
        }
    }

    /// **The bounded string family writes and returns what its bound says.**
    /// With `"hello"` at `-16` and a destination at `-40` filled with `X`:
    /// `strnlen` stops at its bound or the string's end; `strncpy` writes
    /// exactly its bound's bytes, padding with NULs and leaving no terminator
    /// where the string fills them, and `stpncpy` returns where its copy
    /// ends; `strlcpy` always terminates within its bound and returns the
    /// source's length; `strncat` appends at most its bound and then a NUL;
    /// `strlcat` fills at most its bound and returns the length it meant,
    /// appending nothing where the destination already fills the bound; and
    /// `memccpy` copies through its stop byte and returns the byte past it,
    /// or null where its bound comes first. The control: a count nobody
    /// knows forgets the destination.
    #[test]
    fn bounded_string_models_write_and_return_what_their_bounds_say() {
        let byte = StringUnit::Byte;
        let number = |value: i64| Value::Const(ConstValue::I64(value));
        let length = |value: i64| Some(Value::Const(ConstValue::native(PointerSize::Bit64, value)));
        let run = |model: LibraryModel, destination: &[u8], arguments: Vec<Value<MockTarget>>| {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-16), b"hello\0");
            state.memory_mut().store_bytes(at(-40), &[b'X'; 16]);
            state.memory_mut().store_bytes(at(-40), destination);
            let mut handed = vec![stack(-40), stack(-16)];
            handed.extend(arguments);
            let returned = call(model, handed, &mut state, &mut trace);
            (returned, state.memory().known_run(at(-40), 16, None))
        };
        let copy = |bound, result| LibraryModel::CopyString {
            unit: byte,
            bound: Some(bound),
            result,
        };
        let append = |bound, result| LibraryModel::AppendString {
            unit: byte,
            bound: Some(bound),
            result,
        };
        // strnlen(src, n)
        for (bound, expected) in [(3, 3), (10, 5)] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-16), b"hello\0");
            let returned = call(
                LibraryModel::Length {
                    unit: byte,
                    bound: Some(1),
                },
                vec![stack(-16), number(bound)],
                &mut state,
                &mut trace,
            );
            assert_eq!(returned, length(expected), "strnlen(src, {bound})");
        }
        let pads = copy(StringBound::Pads(2), StringResult::Destination);
        assert_eq!(
            run(pads, b"", vec![number(8)]),
            (Some(stack(-40)), b"hello\0\0\0XXXXXXXX".to_vec()),
            "strncpy pads to its bound"
        );
        assert_eq!(
            run(pads, b"", vec![number(3)]).1,
            b"helXXXXXXXXXXXXX".to_vec(),
            "strncpy leaves no terminator where the string fills its bound"
        );
        let end = copy(StringBound::Pads(2), StringResult::End);
        assert_eq!(
            run(end, b"", vec![number(8)]).0,
            Some(stack(-35)),
            "stpncpy: the first NUL"
        );
        assert_eq!(
            run(end, b"", vec![number(3)]).0,
            Some(stack(-37)),
            "stpncpy: its bound"
        );
        let terminates = copy(StringBound::Terminates(2), StringResult::Length);
        assert_eq!(
            run(terminates, b"", vec![number(4)]),
            (length(5), b"hel\0XXXXXXXXXXXX".to_vec()),
            "strlcpy truncates, terminates and returns the source's length"
        );
        assert_eq!(
            run(terminates, b"", vec![number(0)]),
            (length(5), vec![b'X'; 16]),
            "strlcpy with no room writes nothing"
        );
        let appends = append(StringBound::Appends(2), StringResult::Destination);
        assert_eq!(
            run(appends, b"ab\0", vec![number(3)]),
            (Some(stack(-40)), b"abhel\0XXXXXXXXXX".to_vec()),
            "strncat appends at most its bound, then a NUL"
        );
        let totals = append(StringBound::Totals(2), StringResult::Length);
        assert_eq!(
            run(totals, b"ab\0", vec![number(5)]),
            (length(7), b"abhe\0XXXXXXXXXXX".to_vec()),
            "strlcat fills its bound and returns the length it meant"
        );
        assert_eq!(
            run(totals, b"abcdef", vec![number(4)]),
            (length(9), b"abcdefXXXXXXXXXX".to_vec()),
            "strlcat appends nothing where the destination fills its bound"
        );
        let until = LibraryModel::CopyUntil { stop: 2, bound: 3 };
        assert_eq!(
            run(until, b"", vec![number(i64::from(b'l')), number(10)]),
            (Some(stack(-37)), b"helXXXXXXXXXXXXX".to_vec()),
            "memccpy copies through its stop byte and returns the byte past it"
        );
        assert_eq!(
            run(until, b"", vec![number(i64::from(b'z')), number(4)]),
            (length(0), b"hellXXXXXXXXXXXX".to_vec()),
            "memccpy returns null where its bound comes first"
        );
        // Control: a count nobody knows forgets the destination.
        assert_eq!(
            run(pads, b"", vec![Value::Unknown]).1,
            Vec::<u8>::new(),
            "an unknown count forgets the destination"
        );
    }

    /// Unknown bytes overwrite the destination without hiding later known bytes.
    #[test]
    fn overlapping_copy_preserves_known_suffix_after_unknown_byte() {
        let mut state = state();
        let mut trace = Trace::new();
        state.memory_mut().store_bytes(at(-16), b"abcdef");
        state.memory_mut().store_unknown(at(-14), 1);
        call(
            LibraryModel::Copy,
            vec![stack(-15), stack(-16), Value::Const(ConstValue::I64(5))],
            &mut state,
            &mut trace,
        );
        assert_eq!(state.memory().known_run(at(-16), 6, None), b"aab");
        assert_eq!(state.memory().known_run(at(-13), 1, None), b"");
        assert_eq!(state.memory().known_run(at(-12), 2, None), b"de");
    }

    /// A copy of an unknown length forgets what it may have reached.
    #[test]
    fn an_unknown_length_clobbers() {
        let mut state = state();
        state.memory_mut().store_bytes(at(-8), b"secret");
        let mut trace = Trace::new();
        trace.enter_loop(0, 0);
        call(
            LibraryModel::Copy,
            vec![stack(-8), stack(-16), Value::Unknown],
            &mut state,
            &mut trace,
        );
        assert!(trace.loops().iter().all(|visit| !visit.clean));
        assert!(state.memory().known_run(at(-8), 6, None).is_empty());
    }

    /// The family the allocation tests' objects belong to.
    const LIBC: AllocatorFamily = AllocatorFamily(1);

    /// `malloc(n)`, or with `zeroed` `calloc` of a size alone.
    const fn malloc(zeroed: bool) -> LibraryModel {
        LibraryModel::Allocate(Allocation {
            family: LIBC,
            size: Operand::Argument(0),
            count: None,
            alignment: None,
            zeroed,
            flags: None,
            delivery: Delivery::Returned,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        })
    }

    /// `free(pointer)` of `family`.
    const fn free(family: AllocatorFamily) -> LibraryModel {
        LibraryModel::Free(Deallocation {
            family,
            pointer: Operand::Argument(0),
            header: 0,
            size: None,
            result: FreeResult::Nothing,
            requires: Conditions::NONE,
            whole: None,
            released: None,
            heap: None,
        })
    }

    /// **A bounded string model states what its bound reaches.** `strnlen`
    /// reads at most its bound's units; `strncpy` writes exactly them and
    /// reads at most them; `strlcpy` writes at most them and reads its whole
    /// source; `strncat` reads at most its bound of its source and appends
    /// where nobody knows; `strlcat` keeps within its bound in the
    /// destination; `memccpy` reaches at most its count of bytes either way.
    /// A wide unit counts its own bytes. The control: the unbounded forms
    /// reach to the strings' ends.
    #[test]
    fn a_bounded_string_model_states_what_its_bound_reaches() {
        let only = |model: LibraryModel| match model
            .memory::<MockTarget>(PointerSize::Bit64, &RoutineFacts::default())
        {
            CallMemory::Only(accesses) => accesses
                .into_iter()
                .map(|access| (access.location, access.access))
                .collect::<Vec<_>>(),
            CallMemory::Unknown => panic!("{model:?} states no memory"),
        };
        let at = |arg: u32, extent: PointeeExtent| CallLocation::Pointee { arg, extent };
        let counted = |index: u32, element_bytes: u32| PointeeExtent::InArgument {
            index,
            element_bytes,
        };
        let unbounded = PointeeExtent::Unbounded;
        let copy = |unit, bound| LibraryModel::CopyString {
            unit,
            bound,
            result: StringResult::Destination,
        };
        let append = |bound| LibraryModel::AppendString {
            unit: StringUnit::Byte,
            bound,
            result: StringResult::Destination,
        };
        assert_eq!(
            only(LibraryModel::Length {
                unit: StringUnit::Byte,
                bound: Some(1)
            }),
            vec![(at(0, counted(1, 1)), AccessMode::Read)]
        );
        assert_eq!(
            only(copy(StringUnit::Byte, Some(StringBound::Pads(2)))),
            vec![
                (at(0, counted(2, 1)), AccessMode::Write),
                (at(1, counted(2, 1)), AccessMode::Read),
            ]
        );
        assert_eq!(
            only(copy(StringUnit::Wide32, Some(StringBound::Pads(2)))),
            vec![
                (at(0, counted(2, 4)), AccessMode::Write),
                (at(1, counted(2, 4)), AccessMode::Read),
            ],
            "a wide unit counts four bytes"
        );
        assert_eq!(
            only(copy(StringUnit::Byte, Some(StringBound::Terminates(2)))),
            vec![
                (at(0, counted(2, 1)), AccessMode::MayWrite),
                (at(1, unbounded), AccessMode::Read),
            ]
        );
        assert_eq!(
            only(append(Some(StringBound::Appends(2)))),
            vec![
                (at(0, unbounded), AccessMode::Read),
                (at(0, unbounded), AccessMode::MayWrite),
                (at(1, counted(2, 1)), AccessMode::Read),
            ]
        );
        assert_eq!(
            only(append(Some(StringBound::Totals(2)))),
            vec![
                (at(0, counted(2, 1)), AccessMode::Read),
                (at(0, counted(2, 1)), AccessMode::MayWrite),
                (at(1, unbounded), AccessMode::Read),
            ]
        );
        assert_eq!(
            only(LibraryModel::CopyUntil { stop: 2, bound: 3 }),
            vec![
                (at(0, counted(3, 1)), AccessMode::MayWrite),
                (at(1, counted(3, 1)), AccessMode::Read),
            ]
        );
        // Control: unbounded, the strings run to their ends.
        assert_eq!(
            only(copy(StringUnit::Byte, None)),
            vec![
                (at(0, unbounded), AccessMode::MayWrite),
                (at(1, unbounded), AccessMode::Read),
            ]
        );
    }

    /// **A model states the memory a call touches, and nothing else.** A block
    /// copy replaces its destination's counted bytes and reads its source's;
    /// a fill replaces its destination's; a string written may leave bytes
    /// past it, so it may write, unbounded; ending an object changes its
    /// bytes to nothing stated; an allocator may set the routine's own state
    /// (`errno`, escaped) and, delivering through an out argument, its cell; a
    /// routine writing nothing reads what escaped; one that never returns
    /// states nothing a caller sees. The control is the model of `free`: its
    /// object's bytes and no other, so a load of another cell after it reads
    /// what the cell held before (dash's `argstr` reloads `in.fd` past
    /// `free(in.buf)`).
    #[test]
    fn a_model_states_the_memory_a_call_touches() {
        let only = |model: LibraryModel| match model
            .memory::<MockTarget>(PointerSize::Bit64, &RoutineFacts::default())
        {
            CallMemory::Only(accesses) => accesses
                .into_iter()
                .map(|access| (access.location, access.access))
                .collect::<Vec<_>>(),
            CallMemory::Unknown => panic!("{model:?} states no memory"),
        };
        let at = |arg: u32, extent: PointeeExtent| CallLocation::Pointee { arg, extent };
        let unbounded = |arg: u32| at(arg, PointeeExtent::Unbounded);
        assert_eq!(
            only(LibraryModel::Copy),
            vec![
                (
                    at(
                        0,
                        PointeeExtent::InArgument {
                            index: 2,
                            element_bytes: 1
                        }
                    ),
                    AccessMode::Write
                ),
                (
                    at(
                        1,
                        PointeeExtent::InArgument {
                            index: 2,
                            element_bytes: 1
                        }
                    ),
                    AccessMode::Read
                ),
            ]
        );
        assert_eq!(
            only(LibraryModel::Fill),
            vec![(
                at(
                    0,
                    PointeeExtent::InArgument {
                        index: 2,
                        element_bytes: 1
                    }
                ),
                AccessMode::Write
            )]
        );
        assert_eq!(
            only(LibraryModel::Length {
                unit: StringUnit::Byte,
                bound: None
            }),
            vec![(unbounded(0), AccessMode::Read)]
        );
        assert_eq!(
            only(LibraryModel::CopyString {
                unit: StringUnit::Byte,
                bound: None,
                result: StringResult::Destination
            }),
            vec![
                (unbounded(0), AccessMode::MayWrite),
                (unbounded(1), AccessMode::Read)
            ]
        );
        assert_eq!(
            only(free(LIBC)),
            vec![(unbounded(0), AccessMode::MayWrite)],
            "free touches its object alone"
        );
        assert_eq!(
            only(malloc(false)),
            vec![(CallLocation::Escaped, AccessMode::MayWrite)],
            "an allocator may set errno"
        );
        let memalign = LibraryModel::Allocate(Allocation {
            family: LIBC,
            size: Operand::Argument(2),
            count: None,
            alignment: Some(1),
            zeroed: false,
            flags: None,
            delivery: Delivery::Out {
                out: 0,
                failure: 12,
            },
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        });
        assert_eq!(
            only(memalign),
            vec![
                (CallLocation::Escaped, AccessMode::MayWrite),
                (at(0, PointeeExtent::Bytes(8)), AccessMode::MayWrite),
            ]
        );
        assert_eq!(
            only(LibraryModel::NoWrites),
            vec![(CallLocation::Escaped, AccessMode::Read)]
        );
        assert_eq!(
            LibraryModel::NoReturn
                .memory::<MockTarget>(PointerSize::Bit64, &RoutineFacts::default()),
            CallMemory::Unknown
        );
    }

    /// **The runtime's error state is the cell the host names, and a confined
    /// routine touches only what its arguments reach.** With the host naming
    /// `errno`'s cell, an allocator and `strdup` may write that cell rather
    /// than everything the program let escape; `read(fd, buf, n)`, stated
    /// confined and declared to write `buf`'s `n` elements, may write those
    /// and the cell, so a frame cell whose address escaped to another callee
    /// keeps its value across it (dash's `argstr` reloads `local_bc` past
    /// every `read`). Unconfined, a data writer may still read and write all
    /// escaped memory, as `fprintf` writes its stream's buffer, beside what
    /// its arguments reach; and with no cell named, the error state is
    /// escaped memory again.
    #[test]
    fn a_routine_sets_the_error_cell_the_host_names_and_a_confined_one_nothing_else() {
        let errno: u32 = 7;
        let buffer = CallAccess::<MockTarget> {
            location: CallLocation::Pointee {
                arg: 1,
                extent: PointeeExtent::InArgument {
                    index: 2,
                    element_bytes: 1,
                },
            },
            access: AccessMode::MayWrite,
        };
        let reached = [buffer.clone()];
        let named = RoutineFacts {
            error: Some(&errno),
            storage: None,
            reached: &reached,
        };
        let unnamed = RoutineFacts {
            error: None,
            storage: None,
            reached: &reached,
        };
        let only =
            |model: LibraryModel, routine: &RoutineFacts<'_, MockTarget>| match model
                .memory::<MockTarget>(PointerSize::Bit64, routine)
            {
                CallMemory::Only(accesses) => accesses,
                CallMemory::Unknown => panic!("{model:?} states no memory"),
            };
        let cell = CallAccess::<MockTarget> {
            location: CallLocation::Field(errno),
            access: AccessMode::MayWrite,
        };
        let escaped = |access: AccessMode| CallAccess::<MockTarget> {
            location: CallLocation::Escaped,
            access,
        };
        assert_eq!(only(malloc(false), &named), vec![cell.clone()]);
        let strdup = LibraryModel::Duplicate(Duplication {
            source: 0,
            limit: None,
            unit: StringUnit::Byte,
            prefix: None,
            null_source: NullSource::Reads,
            family: LIBC,
        });
        assert_eq!(
            only(strdup, &named),
            vec![
                CallAccess {
                    location: CallLocation::Pointee {
                        arg: 0,
                        extent: PointeeExtent::Unbounded,
                    },
                    access: AccessMode::Read,
                },
                cell.clone(),
            ]
        );
        let read = LibraryModel::WritesData(DataWrites {
            read_only: ArgumentSet::EMPTY.with(0).with(2),
            confined: true,
            ..DataWrites::default()
        });
        assert_eq!(only(read, &named), vec![buffer.clone(), cell]);
        assert_eq!(
            only(read, &unnamed),
            vec![buffer.clone(), escaped(AccessMode::MayWrite)]
        );
        // Control: unconfined, the same writer reaches all escaped memory.
        let unconfined = LibraryModel::WritesData(DataWrites {
            confined: false,
            ..match read {
                LibraryModel::WritesData(writes) => writes,
                _ => DataWrites::default(),
            }
        });
        assert_eq!(
            only(unconfined, &named),
            vec![
                buffer,
                escaped(AccessMode::Read),
                escaped(AccessMode::MayWrite)
            ]
        );
    }

    /// **A routine reporting the runtime's state reads its cell.** `getuid()`
    /// reaches nothing through an argument and reads the runtime's state, the
    /// cell `setuid`, confined, may write as it may write `errno`: a call to
    /// it is not pure, so it is neither merged with a `getuid()` across a
    /// `setuid(0)` nor moved over one, while a frame cell, no cell of the
    /// runtime's, keeps its store across it (dash's `main` stores `local_44`
    /// past `getgid()`). `toupper`-like routines that also read their
    /// arguments read both; with no cell named, the state is what escaped.
    /// The control: reading its arguments alone, it touches nothing.
    #[test]
    fn a_routine_reporting_the_runtimes_state_reads_its_cell() {
        let state: u32 = 7;
        let named = RoutineFacts::<MockTarget> {
            error: Some(&state),
            ..RoutineFacts::default()
        };
        let only =
            |model: LibraryModel, routine: &RoutineFacts<'_, MockTarget>| match model
                .memory::<MockTarget>(PointerSize::Bit64, routine)
            {
                CallMemory::Only(accesses) => accesses,
                CallMemory::Unknown => panic!("{model:?} states no memory"),
            };
        let read = |location| CallAccess::<MockTarget> {
            location,
            access: AccessMode::Read,
        };
        assert_eq!(
            only(LibraryModel::ReadsState, &named),
            vec![read(CallLocation::Field(state))]
        );
        let setuid = LibraryModel::WritesData(DataWrites {
            read_only: ArgumentSet::ALL,
            confined: true,
            ..DataWrites::default()
        });
        assert!(
            only(setuid, &named).contains(&CallAccess {
                location: CallLocation::Field(state),
                access: AccessMode::MayWrite,
            }),
            "a confined setter writes the state it is ordered by"
        );
        let string = read(CallLocation::Pointee {
            arg: 0,
            extent: PointeeExtent::Unbounded,
        });
        let reached = [string.clone()];
        assert_eq!(
            only(
                LibraryModel::ReadsState,
                &RoutineFacts {
                    reached: &reached,
                    ..named
                }
            ),
            vec![string, read(CallLocation::Field(state))]
        );
        assert_eq!(
            only(LibraryModel::ReadsState, &RoutineFacts::default()),
            vec![read(CallLocation::Escaped)]
        );
        assert_eq!(LibraryModel::ReadsState.read_only(), ArgumentSet::ALL);
        // Control: a routine reading its arguments alone reads no state.
        assert_eq!(only(LibraryModel::ReadsArguments, &named), Vec::new());
    }

    /// **A routine returning the runtime's storage writes the cell the host
    /// names for it.** `getpwnam(name)`, confined and stated to return
    /// storage of its own, reads `name`, may set `errno`, and may write the
    /// one cell standing for what the runtime hands out, which a read
    /// through an earlier result (`p->pw_uid` after a second `getpwnam`)
    /// aliases and a frame cell does not (which-x86's `tilde_expand_word`
    /// keeps `local_10` across it). With no cell named, it may write escaped
    /// memory, as an unconfined writer does. The control: the same routine
    /// returning no storage of its own writes neither.
    #[test]
    fn a_routine_returning_its_storage_writes_the_cell_the_host_names() {
        let errno: u32 = 7;
        let record: u32 = 8;
        let name = CallAccess::<MockTarget> {
            location: CallLocation::Pointee {
                arg: 0,
                extent: PointeeExtent::Unbounded,
            },
            access: AccessMode::Read,
        };
        let reached = [name.clone()];
        let named = RoutineFacts {
            error: Some(&errno),
            storage: Some(&record),
            reached: &reached,
        };
        let unnamed = RoutineFacts {
            storage: None,
            ..named
        };
        let written = |location| CallAccess::<MockTarget> {
            location,
            access: AccessMode::MayWrite,
        };
        let getpwnam = |returns_storage| {
            LibraryModel::WritesData(DataWrites {
                read_only: ArgumentSet::EMPTY.with(0),
                confined: true,
                returns_storage,
                ..DataWrites::default()
            })
        };
        let only =
            |model: LibraryModel, routine: &RoutineFacts<'_, MockTarget>| match model
                .memory::<MockTarget>(PointerSize::Bit64, routine)
            {
                CallMemory::Only(accesses) => accesses,
                CallMemory::Unknown => panic!("{model:?} states no memory"),
            };
        assert_eq!(
            only(getpwnam(true), &named),
            vec![
                name.clone(),
                written(CallLocation::Field(errno)),
                written(CallLocation::Field(record)),
            ]
        );
        assert_eq!(
            only(getpwnam(true), &unnamed),
            vec![
                name.clone(),
                written(CallLocation::Field(errno)),
                written(CallLocation::Escaped),
            ]
        );
        // Control: no storage of its own, no write of it.
        assert_eq!(
            only(getpwnam(false), &named),
            vec![name, written(CallLocation::Field(errno))]
        );
    }

    /// **A run holds nothing under what a storage-returning routine hands
    /// back.** The result of `getpwnam` names no object the run knows: it is
    /// unknown, or at most derived from the stack it was handed, which a
    /// store through it forgets as a whole. So no byte a program stores
    /// through it is one the run keeps, and a later call that overwrites the
    /// record leaves no stale byte behind. The string it read is read, not
    /// written.
    #[test]
    fn a_run_keeps_nothing_under_a_returned_storage() {
        let mut state = state();
        let mut trace = Trace::new();
        state.memory_mut().store_bytes(at(-16), b"root\0");
        let returned = call(
            LibraryModel::WritesData(DataWrites {
                read_only: ArgumentSet::EMPTY.with(0),
                confined: true,
                retained: Some(ArgumentSet::EMPTY),
                returns_storage: true,
                ..DataWrites::default()
            }),
            vec![stack(-16)],
            &mut state,
            &mut trace,
        );
        assert!(
            matches!(returned, None | Some(Value::StackDerived)),
            "the record is nowhere the run can name: {returned:?}"
        );
        assert!(
            matches!(
                state.memory().load(at(-16), 5, None),
                Loaded::Bytes(bytes) if bytes.as_slice() == b"root\0"
            ),
            "the name is only read"
        );
    }

    /// **A computation hashes a string as its unit spells it.** Java's
    /// `String.hashCode` (UTF-16 units, `31`) gives the hashes javac's string
    /// switch tests; a code point past the basic plane is two UTF-16 units
    /// but one code point, so the units read decide the hash; and the
    /// equality computes no hash.
    #[test]
    fn a_computation_hashes_a_string_in_its_unit() {
        let java = Computation::StringHash {
            unit: StringUnit::Wide16,
            multiplier: 31,
        };
        assert_eq!(java.string_hash("alpha"), Some(92_909_918));
        assert_eq!(java.string_hash("beta"), Some(3_020_272));
        assert_eq!(java.string_hash("gamma"), Some(98_120_615));
        assert_eq!(java.string_hash(""), Some(0));
        // Wraps at 32 bits, as Java's `int` does.
        assert_eq!(java.string_hash("polygenelubricants"), Some(0x8000_0000));
        let points = Computation::StringHash {
            unit: StringUnit::Wide32,
            multiplier: 31,
        };
        let bytes = Computation::StringHash {
            unit: StringUnit::Byte,
            multiplier: 31,
        };
        assert_eq!(java.string_hash("\u{1F600}"), Some(0xD83D * 31 + 0xDE00));
        assert_eq!(points.string_hash("\u{1F600}"), Some(0x1F600));
        assert_eq!(
            bytes.string_hash("\u{e9}"),
            Some(0xC3 * 31 + 0xA9),
            "UTF-8 bytes"
        );
        assert_eq!(
            Computation::StringEquals {
                unit: StringUnit::Wide16
            }
            .string_hash("alpha"),
            None
        );
    }

    /// **A computation is a pure read of its arguments with a 32-bit
    /// result.** It writes through none of them, as a routine that reads
    /// only its arguments, and its result is an `int`.
    #[test]
    fn a_computation_reads_its_arguments_and_returns_an_int() {
        for computation in [
            Computation::StringHash {
                unit: StringUnit::Wide16,
                multiplier: 31,
            },
            Computation::StringEquals {
                unit: StringUnit::Wide16,
            },
        ] {
            let model = LibraryModel::Computes(computation);
            assert_eq!(model.read_only(), ArgumentSet::ALL);
            assert_eq!(model.returned_argument(), None);
            assert_eq!(model.returns(), Some(ModelValue::Int32));
        }
    }

    /// **A routine that reads only its arguments touches nothing else.**
    /// `strcmp(a, b)`, declared to read both strings, reads those bytes and
    /// no other: not the runtime's state, nor anything the program let
    /// escape, so a frame cell whose address escaped elsewhere keeps its
    /// store across the call; `abs` reaches nothing. A pointee the host declares
    /// written is only read, and once: the routine writes nothing. The
    /// control: the same routine as
    /// [`LibraryModel::NoWrites`] reads every escaped cell.
    #[test]
    fn a_routine_reading_only_its_arguments_reads_nothing_else() {
        let errno: u32 = 7;
        let string = |arg: u32, access: AccessMode| CallAccess::<MockTarget> {
            location: CallLocation::Pointee {
                arg,
                extent: PointeeExtent::Unbounded,
            },
            access,
        };
        let reached = [
            string(0, AccessMode::Read),
            string(1, AccessMode::MayWrite),
            string(0, AccessMode::MayWrite),
        ];
        let routine = RoutineFacts {
            error: Some(&errno),
            storage: None,
            reached: &reached,
        };
        let only =
            |model: LibraryModel, routine: &RoutineFacts<'_, MockTarget>| match model
                .memory::<MockTarget>(PointerSize::Bit64, routine)
            {
                CallMemory::Only(accesses) => accesses,
                CallMemory::Unknown => panic!("{model:?} states no memory"),
            };
        assert_eq!(
            only(LibraryModel::ReadsArguments, &routine),
            vec![string(0, AccessMode::Read), string(1, AccessMode::Read)]
        );
        assert_eq!(
            only(LibraryModel::ReadsArguments, &RoutineFacts::default()),
            Vec::new(),
            "abs reaches nothing"
        );
        assert_eq!(LibraryModel::ReadsArguments.read_only(), ArgumentSet::ALL);
        // Control: a routine that writes nothing but may read what escaped.
        assert_eq!(
            only(LibraryModel::NoWrites, &routine),
            vec![CallAccess {
                location: CallLocation::Escaped,
                access: AccessMode::Read,
            }]
        );
    }

    /// **`strndup` reads at most its bound.** Of an 8-byte block holding
    /// no terminator, `strndup(block, 8)` reads the 8 bytes and copies them
    /// with a terminator, finding nothing: no byte past the block is read.
    #[test]
    fn a_bounded_duplicate_reads_no_byte_past_its_bound() {
        let mut state = state();
        let findings = Findings::default();
        state.memory_mut().set_findings(findings.clone());
        state.memory_mut().set_writer(
            0,
            WriteSite {
                body: 0,
                block: 0,
                instruction: 0,
            },
        );
        let block = Address::new(Root::Heap(0), 0, PointerSize::Bit64);
        state
            .memory_mut()
            .allocate(block.root(), Some(8), Some(b'A'), Some(LIBC));
        let strndup = LibraryModel::Duplicate(Duplication {
            source: 0,
            limit: Some(Limit::AtMost(1)),
            unit: StringUnit::Byte,
            prefix: None,
            null_source: NullSource::Reads,
            family: LIBC,
        });
        let (copy, _) = alternative(strndup, 0, vec![Value::Addr(block), number(8)], &mut state);
        let copy = object(copy);
        assert!(findings.all().is_empty(), "{:?}", findings.all());
        assert_eq!(
            state.memory().object(copy.root()).map(|(size, _)| size),
            Some(9)
        );
        assert_eq!(
            state.memory().known_run(copy, 9, None),
            b"AAAAAAAA\0".to_vec()
        );
    }

    /// **A routine keeps what its model says, and returns what its result
    /// points into without keeping it.** `memcpy`, `memset` and `strcpy`
    /// return their destination and keep nothing; `strlen`, `strdup` and
    /// `free` keep nothing. A data writer keeps what its producer states it
    /// retains and the functions it keeps (`strtok`'s string, `signal`'s
    /// handler), and anything where nothing states what it retains; what its
    /// result points into it returns (`stpncpy`'s destination). A lookup
    /// states nothing of its result (`strchr` returns into its string) and
    /// may keep anything.
    #[test]
    fn a_routine_keeps_what_its_model_says_and_returns_what_its_result_points_into() {
        assert_eq!(LibraryModel::Copy.captures(3), Capture::Nothing);
        assert_eq!(LibraryModel::Fill.captures(3), Capture::Nothing);
        assert_eq!(
            LibraryModel::CopyString {
                unit: StringUnit::Byte,
                bound: None,
                result: StringResult::Destination
            }
            .captures(2),
            Capture::Nothing
        );
        assert_eq!(
            LibraryModel::Length {
                unit: StringUnit::Byte,
                bound: None
            }
            .captures(1),
            Capture::Nothing
        );
        assert_eq!(malloc(false).captures(1), Capture::Nothing);
        let writes = |retained, result_into, kept| {
            LibraryModel::WritesData(DataWrites {
                retained,
                result_into,
                kept,
                ..DataWrites::default()
            })
        };
        let none = Some(ArgumentSet::EMPTY);
        assert_eq!(
            writes(none, None, ArgumentSet::EMPTY).captures(6),
            Capture::Nothing,
            "a formatter that keeps nothing"
        );
        assert_eq!(
            writes(none, Some(0), ArgumentSet::EMPTY).captures(3),
            Capture::Nothing,
            "stpncpy"
        );
        assert_eq!(
            writes(Some(ArgumentSet::EMPTY.with(0)), None, ArgumentSet::EMPTY).captures(2),
            Capture::AnyBut(vec![1]),
            "strtok"
        );
        assert_eq!(
            writes(none, None, ArgumentSet::EMPTY.with(1)).captures(2),
            Capture::AnyBut(vec![0]),
            "signal"
        );
        assert_eq!(
            writes(None, None, ArgumentSet::EMPTY).captures(2),
            Capture::Any,
            "nothing states what it retains"
        );
        assert_eq!(LibraryModel::NoWrites.captures(2), Capture::Any, "strchr");
        assert_eq!(LibraryModel::Copy.result_into(), Some(0));
        assert_eq!(
            writes(none, Some(0), ArgumentSet::EMPTY).result_into(),
            Some(0)
        );
        assert_eq!(
            LibraryModel::Length {
                unit: StringUnit::Byte,
                bound: None
            }
            .result_into(),
            None
        );
    }

    /// **A formatter handed a `va_list` it keeps nothing of reaches the
    /// arguments the list holds from where each points up.** `vsnprintf`'s
    /// list reads a string through one argument and writes an integer
    /// through another; its other arguments, a list nothing states it keeps
    /// nothing of, and a copy's source, whose pointers it copies on, state
    /// nothing of what is read through them.
    #[test]
    fn a_formatter_reaches_the_arguments_its_list_holds() {
        let formatter = |retained| {
            LibraryModel::WritesData(DataWrites {
                format: Some(2),
                list: Some(3),
                retained,
                ..DataWrites::default()
            })
        };
        let lends = formatter(Some(ArgumentSet::EMPTY));
        assert_eq!(lends.elements(3), Reach::Upward(Some(AccessMode::Update)));
        assert_eq!(lends.elements(0), Reach::Unbounded);
        assert_eq!(formatter(None).elements(3), Reach::Unbounded);
        assert_eq!(LibraryModel::Copy.elements(1), Reach::Unbounded);
    }

    /// Runs one alternative of `model`, returning what it returned and its
    /// control.
    fn alternative(
        model: LibraryModel,
        alternative: usize,
        arguments: Vec<Value<MockTarget>>,
        state: &mut State<MockTarget>,
    ) -> (Option<Value<MockTarget>>, ModelControl) {
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let mut trace = Trace::new();
        let mut call = ModelCall::new(arguments, state, &mut trace, Access::new(&context));
        model.call_alternative(alternative, &mut call);
        (call.take_returned(), call.control())
    }

    /// The heap object `returned` names.
    fn object(returned: Option<Value<MockTarget>>) -> Address {
        returned
            .and_then(|value| value.address())
            .filter(|address| matches!(address.root(), Root::Heap(_)))
            .unwrap_or_else(|| process::abort())
    }

    /// A known unsigned integer argument.
    fn number(value: u64) -> Value<MockTarget> {
        Value::Const(ConstValue::U64(value))
    }

    /// A zeroing allocation is a fresh block of zeros.
    #[test]
    fn a_zeroed_allocation_is_zero() {
        let mut state = state();
        let mut trace = Trace::new();
        let block = object(call(malloc(true), vec![number(3)], &mut state, &mut trace));
        assert_eq!(state.memory().known_run(block, 8, None), vec![0, 0, 0]);
        assert_eq!(state.memory().object(block.root()), Some((3, Some(LIBC))));
    }

    /// Zeroing size is metadata, while overflow must select null rather than a small block.
    #[test]
    fn allocation_models_keep_large_extents_lazy_and_reject_overflow() {
        let mut state = state();
        let mut trace = Trace::new();
        let block = object(call(
            malloc(true),
            vec![number(1 << 40)],
            &mut state,
            &mut trace,
        ));
        assert_eq!(state.memory().known_run(block, 4, None), [0; 4]);
        let tail = block
            .moved((1 << 40) - 1, PointerSize::Bit64)
            .unwrap_or_else(|| process::abort());
        assert_eq!(state.memory().known_run(tail, 2, None), [0]);
        let calloc = LibraryModel::Allocate(Allocation {
            family: LIBC,
            size: Operand::Argument(1),
            count: Some(0),
            alignment: None,
            zeroed: true,
            flags: None,
            delivery: Delivery::Returned,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        });
        let null = call(
            calloc,
            vec![number(u64::MAX), number(2)],
            &mut state,
            &mut trace,
        );
        assert_eq!(null, Some(Value::Const(ConstValue::I64(0))));
    }

    /// **A flags argument zeroes, or leaves the call unmodeled.**
    /// `HeapAlloc(heap, flags, n)` zeroes for `HEAP_ZERO_MEMORY` and leaves its
    /// bytes unknown without it; `HEAP_GENERATE_EXCEPTIONS`, which raises
    /// rather than returning null, and flags no constant states, leave the
    /// call unmodeled on both alternatives.
    #[test]
    fn allocation_flags_zero_or_leave_the_call_unmodeled() {
        let heap_alloc = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(2),
            count: None,
            alignment: None,
            zeroed: false,
            flags: Some(AllocationFlags {
                argument: 1,
                zeroing: 0x8,
                unmodeled: 0x4,
                placing: None,
            }),
            delivery: Delivery::Returned,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        });
        let heap = Value::Addr(Address::new(Root::Symbol, 0x40, PointerSize::Bit64));
        for (flags, zeroed) in [(number(0x8), true), (number(0x9), true), (number(0), false)] {
            let mut state = state();
            let (returned, _) = alternative(
                heap_alloc,
                0,
                vec![heap.clone(), flags, number(4)],
                &mut state,
            );
            let block = object(returned);
            assert_eq!(
                state.memory().known_run(block, 4, None),
                if zeroed { vec![0; 4] } else { Vec::new() }
            );
        }
        for flags in [number(0xc), Value::Unknown] {
            for which in 0..2 {
                let mut state = state();
                let (returned, control) = alternative(
                    heap_alloc,
                    which,
                    vec![heap.clone(), flags.clone(), number(4)],
                    &mut state,
                );
                assert_eq!((returned, control), (None, ModelControl::Unsupported));
            }
        }
    }

    /// `MEM_COMMIT | MEM_RESERVE`.
    const COMMIT: u64 = 0x3000;

    /// `PAGE_READWRITE`.
    const READ_WRITE: u64 = 0x04;

    /// A page allocator of family 7, `VirtualAlloc(address, size, type,
    /// protection)`: the address null, the type committing, pages of 4096
    /// bytes, exactly where `exact`.
    fn page_allocator(exact: bool) -> LibraryModel {
        LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(7),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: None,
            delivery: Delivery::Returned,
            requires: Conditions::of([
                Condition {
                    operand: Operand::Argument(0),
                    test: Test::Equals(0),
                },
                Condition {
                    operand: Operand::Argument(2),
                    test: Test::AllSet(0x1000),
                },
            ])
            .unwrap_or_else(|| process::abort()),
            fails_unless: Conditions::NONE,
            pages: Some(Pages { size: 4096, exact }),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(3),
                encoding: ProtectionEncoding::Windows,
            }),
            heap: None,
        })
    }

    /// `NtAllocateVirtualMemory(process, &base, zero_bits, &size, type,
    /// protection)` of family 8: the current process, a null base, a
    /// committing type; the block delivered to `base`, its size read and
    /// written back through `size`.
    fn native_allocator() -> LibraryModel {
        LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(8),
            size: Operand::Through { through: 3 },
            count: None,
            alignment: None,
            zeroed: true,
            flags: None,
            delivery: Delivery::Out {
                out: 1,
                failure: 0xC000_0017_u32 as i32,
            },
            requires: Conditions::of([
                Condition {
                    operand: Operand::Argument(0),
                    test: Test::Equals(-1),
                },
                Condition {
                    operand: Operand::Through { through: 1 },
                    test: Test::Equals(0),
                },
                Condition {
                    operand: Operand::Argument(4),
                    test: Test::AllSet(0x1000),
                },
            ])
            .unwrap_or_else(|| process::abort()),
            fails_unless: Conditions::NONE,
            pages: Some(Pages {
                size: 4096,
                exact: true,
            }),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(5),
                encoding: ProtectionEncoding::Windows,
            }),
            heap: None,
        })
    }

    /// `NtFreeVirtualMemory(process, &base, &size, type)` of family 8: the
    /// current process, a size of zero, `MEM_RELEASE`; the released size
    /// written back through `size`.
    fn native_release() -> LibraryModel {
        LibraryModel::Free(Deallocation {
            family: AllocatorFamily(8),
            pointer: Operand::Through { through: 1 },
            header: 0,
            size: None,
            result: FreeResult::Zero,
            requires: Conditions::of([
                Condition {
                    operand: Operand::Argument(0),
                    test: Test::Equals(-1),
                },
                Condition {
                    operand: Operand::Through { through: 2 },
                    test: Test::Equals(0),
                },
                Condition {
                    operand: Operand::Argument(3),
                    test: Test::AllSet(0x8000),
                },
            ])
            .unwrap_or_else(|| process::abort()),
            whole: None,
            released: Some(Operand::Through { through: 2 }),
            heap: None,
        })
    }

    /// The process `-1` names: the current one.
    fn current_process() -> Value<MockTarget> {
        Value::Const(ConstValue::I64(-1))
    }

    /// **A page allocator grants whole pages, under the requirements its
    /// routine states.** `VirtualAlloc(NULL, 100, MEM_COMMIT | MEM_RESERVE,
    /// PAGE_READWRITE)` makes a zeroed block of a page: its last byte is
    /// inside it and the next one past it. Where the platform's page size is
    /// not fixed, the page is only the least the block holds, and no access is
    /// past it. A mapping that fails returns its routine's failure value,
    /// `mmap`'s minus one. The controls: an address to place the block at, a
    /// type that only reserves and an unknown protection each leave the call
    /// unmodeled.
    #[test]
    fn a_page_allocator_grants_whole_pages_under_its_requirements() {
        let arguments = |address: Value<MockTarget>, kind: u64, protection: Value<MockTarget>| {
            vec![address, number(100), number(kind), protection]
        };
        let mut granted = state();
        let (returned, control) = alternative(
            page_allocator(true),
            0,
            arguments(number(0), COMMIT, number(READ_WRITE)),
            &mut granted,
        );
        assert_ne!(control, ModelControl::Unsupported);
        let block = object(returned);
        assert_eq!(
            granted.memory().object(block.root()),
            Some((4096, Some(AllocatorFamily(7))))
        );
        assert_eq!(granted.memory().known_run(block, 8, None), vec![0; 8]);
        let byte = |offset| {
            block
                .moved(offset, PointerSize::Bit64)
                .unwrap_or_else(|| process::abort())
        };
        assert_eq!(granted.memory().access_finding(byte(4095), 1), None);
        assert_eq!(
            granted.memory().access_finding(byte(4096), 1),
            Some(FindingKind::PastExtent(ExtentSource::Allocator))
        );

        let mut unfixed = state();
        let (returned, _) = alternative(
            page_allocator(false),
            0,
            arguments(number(0), COMMIT, number(READ_WRITE)),
            &mut unfixed,
        );
        let block = object(returned);
        let past = block
            .moved(4096, PointerSize::Bit64)
            .unwrap_or_else(|| process::abort());
        assert_eq!(unfixed.memory().access_finding(past, 1), None);

        // `mmap` fails with `MAP_FAILED`, minus one, rather than null.
        let mapping = match page_allocator(true) {
            LibraryModel::Allocate(allocation) => LibraryModel::Allocate(Allocation {
                delivery: Delivery::ReturnedOr { failure: -1 },
                ..allocation
            }),
            _ => process::abort(),
        };
        let (returned, _) = alternative(
            mapping,
            1,
            arguments(number(0), COMMIT, number(READ_WRITE)),
            &mut state(),
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I64(-1))));

        for refused in [
            arguments(stack(-8), COMMIT, number(READ_WRITE)),
            arguments(number(0), 0x2000, number(READ_WRITE)),
            arguments(number(0), COMMIT, Value::Unknown),
        ] {
            let (_, control) = alternative(page_allocator(true), 0, refused, &mut state());
            assert_eq!(control, ModelControl::Unsupported);
        }
    }

    /// Admits a protection change over any heap block, as a host whose
    /// program makes its own memory executable does.
    #[derive(Debug)]
    struct HeapProtectionGuard;

    impl MemoryWriteGuard for HeapProtectionGuard {
        fn check_write(
            &self,
            _: &mut InstructionSources,
            _: Address,
            _: usize,
        ) -> Result<(), MemoryRefusal> {
            Ok(())
        }

        fn change_instruction_permissions(
            &self,
            sources: &mut InstructionSources,
            address: Address,
            len: usize,
            _: Option<u32>,
            permissions: InstructionPermissions,
        ) -> Result<Option<InstructionPermissions>, MemoryRefusal> {
            if !matches!(address.root(), Root::Heap(_)) {
                return Err(MemoryRefusal::InstructionSource);
            }
            let held = sources.held_permissions(address, u64::try_from(len).unwrap_or(u64::MAX))?;
            sources.set_permissions(address, u64::try_from(len).unwrap_or(u64::MAX), permissions);
            Ok(held)
        }
    }

    /// **A block allocated executable runs what is written into it.**
    /// `VirtualAlloc(NULL, 100, MEM_COMMIT | MEM_RESERVE,
    /// PAGE_EXECUTE_READWRITE)` makes its page and installs the protection
    /// over it, as a protection change does, where the host admits the
    /// change; so does one read-only, or with no access at all. The
    /// controls: a host that admits no change refuses the call's memory, and
    /// a readable and writable block installs nothing.
    #[test]
    fn a_block_allocated_executable_installs_its_protection() {
        let installed = InstructionPermissions::readable(true, true);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let run = |protection, guarded: bool| {
            let mut state = state();
            let mut trace = Trace::new();
            let access = Access::new(&context)
                .with_write_guard(guarded.then_some(&HeapProtectionGuard as &dyn MemoryWriteGuard));
            let mut call = ModelCall::new(
                vec![number(0), number(100), number(COMMIT), number(protection)],
                &mut state,
                &mut trace,
                access,
            );
            page_allocator(true).call_alternative(0, &mut call);
            let returned = call.take_returned();
            (returned, state)
        };
        let (returned, state) = run(0x40, true);
        let block = object(returned);
        assert_eq!(
            state.memory().instruction_sources().permissions(block),
            InForce::from(installed)
        );
        assert_eq!(
            state
                .memory()
                .instruction_sources()
                .permissions_over(block, 4096),
            vec![(block, 4096, InForce::from(installed))]
        );
        assert_eq!(state.memory().refusal(), None);

        let (_, state) = run(0x40, false);
        assert_eq!(
            state.memory().refusal(),
            Some(MemoryRefusal::InstructionSource)
        );

        let (returned, state) = run(READ_WRITE, true);
        assert_eq!(
            state
                .memory()
                .instruction_sources()
                .permissions(object(returned)),
            InForce::OWN
        );
        for (protection, held) in [
            (0x01, InstructionPermissions::NO_ACCESS),
            (0x02, InstructionPermissions::readable(false, false)),
        ] {
            let (returned, state) = run(protection, true);
            assert_eq!(
                state
                    .memory()
                    .instruction_sources()
                    .permissions(object(returned)),
                InForce::from(Some(held)),
                "{protection:#x}"
            );
        }
    }

    /// Admits a protection change over any storage.
    #[derive(Debug)]
    struct AnyProtectionGuard;

    impl MemoryWriteGuard for AnyProtectionGuard {
        fn check_write(
            &self,
            _: &mut InstructionSources,
            _: Address,
            _: usize,
        ) -> Result<(), MemoryRefusal> {
            Ok(())
        }

        fn change_instruction_permissions(
            &self,
            sources: &mut InstructionSources,
            address: Address,
            len: usize,
            _: Option<u32>,
            permissions: InstructionPermissions,
        ) -> Result<Option<InstructionPermissions>, MemoryRefusal> {
            let held = sources.held_permissions(address, u64::try_from(len).unwrap_or(u64::MAX))?;
            sources.set_permissions(address, u64::try_from(len).unwrap_or(u64::MAX), permissions);
            Ok(held)
        }
    }

    /// **An allocator reads its flags only through tests of their bits.**
    /// It tests whether any zeroing bit is set, any bit no model states, any
    /// replacing placement bit: one group each, a bit two of them name read
    /// in the first, a group left with no bit of its own dropped (an
    /// exclusive bit no model states). A requirement that none of some bits
    /// is set tests them as one group, one that all are tests each, and one
    /// on another argument tests nothing of the flags. A reallocator's flags
    /// read the same groups. The controls: a requirement that the flags
    /// equal a value, and a size read from the flags argument, read it
    /// whole; with no flags, nothing is read through tests.
    #[test]
    fn an_allocator_reads_its_flags_only_through_tests_of_their_bits() {
        let flags = AllocationFlags {
            argument: 3,
            zeroing: 0x8,
            unmodeled: 0xf08,
            placing: Some(FixedPlacement {
                address: Operand::Argument(0),
                replacing: 0x10,
                exclusive: 0x100,
            }),
        };
        let condition = |argument: usize, test: Test| Condition {
            operand: Operand::Argument(argument),
            test,
        };
        let allocation =
            |requires: Conditions, size: usize, flags: Option<AllocationFlags>| Allocation {
                family: AllocatorFamily(2),
                size: Operand::Argument(size),
                count: None,
                alignment: None,
                zeroed: false,
                flags,
                delivery: Delivery::Returned,
                requires,
                fails_unless: Conditions::NONE,
                pages: None,
                protection: None,
                heap: None,
            };
        let requires = Conditions::of([
            condition(3, Test::NoneSet(0x1000_0000)),
            condition(3, Test::AllSet(0x3)),
            condition(2, Test::Equals(0)),
        ])
        .unwrap_or_else(|| process::abort());
        assert_eq!(
            allocation(requires, 1, Some(flags)).flag_tests(),
            Some(FlagTests {
                argument: 3,
                groups: vec![0x8, 0xf00, 0x10, 0x1000_0000, 0x1, 0x2],
            })
        );
        let reallocation = |size: usize| Reallocation {
            family: AllocatorFamily(2),
            pointer: 0,
            size,
            count: None,
            flags: Some(flags),
            null_allocates: true,
            heap: None,
        };
        assert_eq!(
            reallocation(1).flag_tests(),
            Some(FlagTests {
                argument: 3,
                groups: vec![0x8, 0xf00, 0x10],
            })
        );

        let equals =
            Conditions::of([condition(3, Test::Equals(0x22))]).unwrap_or_else(|| process::abort());
        assert_eq!(allocation(equals, 1, Some(flags)).flag_tests(), None);
        assert_eq!(
            allocation(Conditions::NONE, 3, Some(flags)).flag_tests(),
            None
        );
        assert_eq!(reallocation(3).flag_tests(), None);
        assert_eq!(allocation(Conditions::NONE, 1, None).flag_tests(), None);
    }

    /// **A mapping placed at a fixed address replaces the pages there.**
    /// `mmap(0x1000, 16, protection, MAP_PRIVATE | MAP_ANONYMOUS | flags, -1,
    /// 0)` over sixteen bytes of read-only image: with `MAP_FIXED` the page
    /// reads zero, takes the protection the call asks for (written though
    /// the image's code was read-only, or no access at all), and the call
    /// returns its address; `munmap` of it then leaves nothing to read and no
    /// access. The controls: `MAP_FIXED_NOREPLACE` over the image's code, and
    /// a fixed address on no page, fail and leave the image as it was;
    /// without either flag the address is a hint, and the block is the
    /// allocator's own.
    #[test]
    fn a_mapping_placed_at_a_fixed_address_replaces_the_pages_there() {
        const FIXED: u64 = 0x10;
        const NOREPLACE: u64 = 0x10_0000;
        const PRIVATE_ANONYMOUS: u64 = 0x2 | 0x20;
        let code: Vec<u8> = (0x40..0x50).collect();
        let image = BytesImage::new()
            .with_span(0x1000, code.clone(), Mutability::ReadOnly)
            .with_number_offset(0);
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        })
        .with_image(&image);
        let pages = Pages {
            size: 0x1000,
            exact: true,
        };
        let mapping = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: true,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: 0,
                unmodeled: !(PRIVATE_ANONYMOUS | FIXED | NOREPLACE),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: NOREPLACE,
                }),
            }),
            delivery: Delivery::Kernel(KernelError::Negated),
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: Some(pages),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        });
        let unmapping = LibraryModel::Free(Deallocation {
            family: AllocatorFamily(2),
            pointer: Operand::Argument(0),
            header: 0,
            size: None,
            result: FreeResult::Zero,
            requires: Conditions::NONE,
            whole: Some((Operand::Argument(1), Some(pages))),
            released: None,
            heap: None,
        });
        let page = Address::new(Root::Symbol, 0x1000, PointerSize::Bit64);
        let run = |model: &LibraryModel, arguments: Vec<u64>, state: &mut State<MockTarget>| {
            let mut trace = Trace::new();
            let access = Access::new(&context).with_write_guard(Some(&AnyProtectionGuard));
            let mut call = ModelCall::new(
                arguments.into_iter().map(number).collect(),
                state,
                &mut trace,
                access,
            );
            model.call_alternative(0, &mut call);
            (call.failed(), call.take_returned())
        };
        let read = |path: &State<MockTarget>| path.memory().known_run(page, 16, Some(&image));
        let map = |address: u64, protection: u64, flags: u64, state: &mut State<MockTarget>| {
            run(
                &mapping,
                vec![
                    address,
                    16,
                    protection,
                    PRIVATE_ANONYMOUS | flags,
                    u64::MAX,
                    0,
                ],
                state,
            )
        };

        let mut memory = state();
        let (failed, returned) = map(0x1000, 3, FIXED, &mut memory);
        assert_eq!(failed, Some(false));
        assert_eq!(returned.and_then(|value| value.address()), Some(page));
        assert_eq!(read(&memory), [0; 16]);
        assert_eq!(
            memory.memory().instruction_sources().permissions(page),
            InForce::from(Some(InstructionPermissions::readable(true, false)))
        );
        assert_eq!(memory.memory().write_refusal(page, 16, Some(&image)), None);

        let (_, returned) = run(&unmapping, vec![0x1000, 16], &mut memory);
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        assert_eq!(read(&memory), Vec::<u8>::new());
        assert!(memory.memory().unreadable(page, 1));

        let mut memory = state();
        map(0x1000, 0, FIXED, &mut memory);
        assert_eq!(
            memory.memory().instruction_sources().permissions(page),
            InForce::from(Some(InstructionPermissions::NO_ACCESS))
        );

        for (address, flags) in [(0x1000, NOREPLACE), (0x1001, FIXED)] {
            let mut memory = state();
            let (failed, _) = map(address, 3, flags, &mut memory);
            assert_eq!(failed, Some(true), "{address:#x} {flags:#x}");
            assert_eq!(read(&memory), code, "{address:#x} {flags:#x}");
        }

        let mut memory = state();
        let (_, returned) = map(0x1000, 3, 0, &mut memory);
        object(returned);
        assert_eq!(read(&memory), code);
    }

    /// **A mapping placed in a block the program mapped replaces the pages
    /// there.** UPX's stub reserves an interpreter's span, `mmap(0, 0x4000,
    /// PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)`, then maps the
    /// interpreter's segments into it with `MAP_FIXED`, from its file where
    /// `MAP_ANONYMOUS` is clear. At a known offset an anonymous page reads
    /// zero and a file's page nothing, each takes the protection asked for,
    /// and the pages beside them keep their bytes and their protection; at an
    /// offset nobody knows, no byte of the block is known nor what protection
    /// holds there, and the call returns the address it was handed, as it
    /// does of a length nobody knows, read from the same file. Pages the run
    /// cannot place hand control on and change nothing: at an address nobody
    /// can name, as an interpreter's own read from its file, in a block
    /// another family made, over the image for a length nobody knows, or
    /// under a protection nobody knows; and so does releasing pages at an
    /// address nobody can name or for a length nobody knows. Unmapping
    /// part of the block leaves that part no access, and the rest live.
    /// The controls: an offset off a page, or `MAP_FIXED_NOREPLACE` over the
    /// reserved bytes, fails; a file offset off a page fails where known, and
    /// succeeds where unknown, as one of the call's two alternatives.
    #[test]
    fn a_mapping_placed_in_a_block_the_program_mapped_replaces_its_pages() {
        const FIXED: u64 = 0x10;
        const NOREPLACE: u64 = 0x10_0000;
        const PRIVATE: u64 = 0x2;
        const ANONYMOUS: u64 = 0x20;
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let pages = Pages {
            size: 0x1000,
            exact: true,
        };
        let offset = Condition {
            operand: Operand::Argument(5),
            test: Test::NoneSet(0xfff),
        };
        let mapping = LibraryModel::Allocate(Allocation {
            family: AllocatorFamily(2),
            size: Operand::Argument(1),
            count: None,
            alignment: None,
            zeroed: false,
            flags: Some(AllocationFlags {
                argument: 3,
                zeroing: ANONYMOUS,
                unmodeled: !(PRIVATE | ANONYMOUS | FIXED | NOREPLACE),
                placing: Some(FixedPlacement {
                    address: Operand::Argument(0),
                    replacing: FIXED,
                    exclusive: NOREPLACE,
                }),
            }),
            delivery: Delivery::Kernel(KernelError::Negated),
            requires: Conditions::NONE,
            fails_unless: Conditions::of([offset]).unwrap_or_else(|| process::abort()),
            pages: Some(pages),
            protection: Some(AllocatedProtection {
                operand: Operand::Argument(2),
                encoding: ProtectionEncoding::Posix,
            }),
            heap: None,
        });
        let unmapping = LibraryModel::Free(Deallocation {
            family: AllocatorFamily(2),
            pointer: Operand::Argument(0),
            header: 0,
            size: None,
            result: FreeResult::Zero,
            requires: Conditions::NONE,
            whole: Some((Operand::Argument(1), Some(pages))),
            released: None,
            heap: None,
        });
        let run = |model: &LibraryModel,
                   arguments: Vec<Value<MockTarget>>,
                   state: &mut State<MockTarget>| {
            let mut trace = Trace::new();
            let access = Access::new(&context).with_write_guard(Some(&AnyProtectionGuard));
            let mut call = ModelCall::new(arguments, state, &mut trace, access);
            model.call_alternative(0, &mut call);
            (call.failed(), call.take_returned(), call.control())
        };
        let map = |address: Value<MockTarget>,
                   protection: u64,
                   flags: u64,
                   offset: Value<MockTarget>,
                   state: &mut State<MockTarget>| {
            run(
                &mapping,
                vec![
                    address,
                    number(0x1000),
                    number(protection),
                    number(PRIVATE | flags),
                    number(3),
                    offset,
                ],
                state,
            )
        };
        let reserve = |state: &mut State<MockTarget>| {
            let (_, returned, _) = run(
                &mapping,
                vec![
                    number(0),
                    number(0x4000),
                    number(0),
                    number(PRIVATE | ANONYMOUS),
                    number(u64::MAX),
                    number(0),
                ],
                state,
            );
            let block = object(returned);
            let beside = block
                .moved(0x3000, PointerSize::Bit64)
                .unwrap_or_else(|| process::abort());
            state.memory_mut().store_bytes(beside, &[0x55]);
            (block, beside)
        };
        let page = |block: Address, offset: i64| {
            Value::Addr(
                block
                    .moved(offset, PointerSize::Bit64)
                    .unwrap_or_else(|| process::abort()),
            )
        };
        let read = |state: &State<MockTarget>, address: Address| {
            state.memory().known_run(address, 4, None)
        };
        let permissions = |state: &State<MockTarget>, address: Address| {
            state.memory().instruction_sources().permissions(address)
        };

        for (flags, held) in [(ANONYMOUS, vec![0; 4]), (0, Vec::new())] {
            let mut path = state();
            let (block, beside) = reserve(&mut path);
            let at = page(block, 0x1000);
            let (failed, returned, _) = map(at.clone(), 3, FIXED | flags, number(0), &mut path);
            assert_eq!((failed, returned.clone()), (Some(false), Some(at.clone())));
            let at = at.address().unwrap_or_else(|| process::abort());
            assert_eq!(read(&path, at), held, "{flags:#x}");
            assert_eq!(
                permissions(&path, at),
                InForce::from(Some(InstructionPermissions::readable(true, false)))
            );
            assert_eq!(read(&path, beside), [0x55, 0, 0, 0]);
            assert_eq!(
                permissions(&path, block),
                InForce::from(Some(InstructionPermissions::NO_ACCESS))
            );
        }

        let mut path = state();
        let (block, beside) = reserve(&mut path);
        let within = Value::Within {
            root: block.root(),
            width: PointerSize::Bit64,
        };
        let (failed, returned, _) = map(within.clone(), 5, FIXED, number(0x2000), &mut path);
        assert_eq!((failed, returned), (Some(false), Some(within)));
        assert_eq!(read(&path, beside), Vec::<u8>::new());
        assert_eq!(permissions(&path, block), InForce::OWN);
        assert!(
            path.memory()
                .instruction_sources()
                .protection_changed(beside, 1)
        );

        let mut path = state();
        let (block, beside) = reserve(&mut path);
        let at = page(block, 0x1000);
        let (failed, returned, _) = run(
            &mapping,
            vec![
                at.clone(),
                Value::Unknown,
                number(3),
                number(PRIVATE | FIXED),
                number(3),
                number(0),
            ],
            &mut path,
        );
        assert_eq!((failed, returned), (Some(false), Some(at)));
        assert_eq!(permissions(&path, block), InForce::OWN);
        assert_eq!(read(&path, beside), Vec::<u8>::new());

        // Pages the run cannot place hand control on and change nothing:
        // at an address nobody can name, in a block another family made,
        // over the image for a length nobody knows, under a protection
        // nobody knows; and released at an address nobody can name, or for
        // a length nobody knows.
        let image = Value::Addr(Address::new(Root::Symbol, 0x1000, PointerSize::Bit64));
        let mut trace = Trace::new();
        for (case, unplaced) in [
            "nameless",
            "elsewhere",
            "image",
            "protection",
            "unmap nameless",
            "unmap length",
        ]
        .into_iter()
        .enumerate()
        {
            let mut path = state();
            let (block, beside) = reserve(&mut path);
            let map = |address: Value<MockTarget>,
                       len: Value<MockTarget>,
                       protection: Value<MockTarget>,
                       path: &mut State<MockTarget>| {
                run(
                    &mapping,
                    vec![
                        address,
                        len,
                        protection,
                        number(PRIVATE | FIXED),
                        number(3),
                        number(0),
                    ],
                    path,
                )
            };
            let (failed, returned, control) = match case {
                0 => map(Value::Unknown, number(0x1000), number(5), &mut path),
                1 => {
                    let other = object(call(
                        malloc(false),
                        vec![number(0x4000)],
                        &mut path,
                        &mut trace,
                    ));
                    map(page(other, 0x1000), number(0x1000), number(5), &mut path)
                }
                2 => map(image.clone(), Value::Unknown, number(5), &mut path),
                3 => map(
                    page(block, 0x1000),
                    number(0x1000),
                    Value::Unknown,
                    &mut path,
                ),
                4 => run(&unmapping, vec![Value::Unknown, number(0x1000)], &mut path),
                _ => run(
                    &unmapping,
                    vec![page(block, 0x1000), Value::Unknown],
                    &mut path,
                ),
            };
            assert_eq!(
                (failed, returned, control),
                (None, None, ModelControl::HandOff),
                "{unplaced}"
            );
            assert_eq!(read(&path, beside), [0x55, 0, 0, 0], "{unplaced}");
            assert_eq!(
                permissions(&path, block),
                InForce::from(Some(InstructionPermissions::NO_ACCESS)),
                "{unplaced}"
            );
        }

        let mut path = state();
        let (block, _) = reserve(&mut path);
        let (_, returned, _) = run(
            &unmapping,
            vec![page(block, 0x2000), number(0x1000)],
            &mut path,
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        let unmapped = block
            .moved(0x2000, PointerSize::Bit64)
            .unwrap_or_else(|| process::abort());
        assert!(path.memory().unreadable(unmapped, 1));
        assert!(path.memory().made_by(block.root()).is_some());

        let unknown = Value::Unknown;
        for (address, flags, offset, fails) in [
            (0x1001, FIXED | ANONYMOUS, number(0), true),
            (0x1000, NOREPLACE | ANONYMOUS, number(0), true),
            (0x1000, FIXED, number(0x10), true),
            (0x1000, FIXED, unknown, false),
        ] {
            let mut path = state();
            let (block, beside) = reserve(&mut path);
            let (failed, _, _) = map(page(block, address), 3, flags, offset.clone(), &mut path);
            assert_eq!(failed, Some(fails), "{address:#x} {flags:#x} {offset:?}");
            if fails {
                assert_eq!(read(&path, beside), [0x55, 0, 0, 0]);
            }
        }
    }

    /// **A mapping entered by its trap fails as its kernel reports a
    /// failure.** `mmap` entered by a system call returns the block, or the
    /// error its kernel reports: a negated `errno` (bits from 12 up all set)
    /// on Linux, the `errno` itself (those bits all clear) on a kernel that
    /// flags the failure apart. Either way the call states whether it failed,
    /// for the kernel that reports it apart. The control: the library's
    /// `mmap` returns `MAP_FAILED` and states nothing of a flag.
    #[test]
    fn a_mapping_entered_by_its_trap_fails_as_its_kernel_reports() {
        let context = AnalysisContext::new(Machine {
            byte_order: Some(Endianness::Little),
            ..MACHINE
        });
        let arguments = vec![number(0), number(100), number(COMMIT), number(READ_WRITE)];
        for delivery in [
            Delivery::Kernel(KernelError::Negated),
            Delivery::Kernel(KernelError::Flagged),
            Delivery::ReturnedOr { failure: -1 },
        ] {
            let LibraryModel::Allocate(allocation) = page_allocator(true) else {
                process::abort()
            };
            let mapping = LibraryModel::Allocate(Allocation {
                delivery,
                ..allocation
            });
            let kernel = matches!(delivery, Delivery::Kernel(_));
            for alternative in [0, 1] {
                let mut state = state();
                let mut trace = Trace::new();
                let mut call = ModelCall::new(
                    arguments.clone(),
                    &mut state,
                    &mut trace,
                    Access::new(&context),
                );
                mapping.call_alternative(alternative, &mut call);
                let failed = call.failed();
                let returned = call.take_returned();
                assert_eq!(failed, kernel.then_some(alternative == 1), "{delivery:?}");
                if alternative == 0 {
                    object(returned);
                    continue;
                }
                let returned = returned.unwrap_or(Value::Unknown);
                match delivery {
                    Delivery::Kernel(error) => {
                        let bits = returned.integer_bits().unwrap_or_else(|| process::abort());
                        let above = u128::from(u64::MAX) & !0xfff;
                        let (zeros, ones) = if error == KernelError::Negated {
                            (0, above)
                        } else {
                            (above, 0)
                        };
                        assert_eq!((bits.zeros() & above, bits.ones()), (zeros, ones));
                        assert!(returned.constant().is_none());
                    }
                    _ => assert_eq!(returned, Value::Const(ConstValue::I64(-1))),
                }
            }
        }
    }

    /// **A size read through a cell is written back as the size granted.**
    /// `NtAllocateVirtualMemory(-1, &base, 0, &size, MEM_COMMIT, PAGE_READWRITE)`
    /// with `size` 100 delivers a page to `base`, writes 4096 to `size` and
    /// returns `STATUS_SUCCESS`; failing, it returns `STATUS_NO_MEMORY` and
    /// writes neither. The controls: another process, and a base already
    /// naming where to place the block, leave the call unmodeled.
    #[test]
    fn a_size_read_through_a_cell_is_written_back() {
        let prepared = |base: u64| {
            let mut state = state();
            state.memory_mut().store_bytes(at(-8), &base.to_le_bytes());
            state
                .memory_mut()
                .store_bytes(at(-16), &100_u64.to_le_bytes());
            state
        };
        let arguments = |process: Value<MockTarget>| {
            vec![
                process,
                stack(-8),
                number(0),
                stack(-16),
                number(COMMIT),
                number(READ_WRITE),
            ]
        };
        let mut granted = prepared(0);
        let (returned, _) = alternative(
            native_allocator(),
            0,
            arguments(current_process()),
            &mut granted,
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        let Loaded::Address(block) = granted.memory().load(at(-8), 8, None) else {
            process::abort()
        };
        assert_eq!(
            granted.memory().object(block.root()),
            Some((4096, Some(AllocatorFamily(8))))
        );
        assert_eq!(
            granted.memory().known_run(at(-16), 8, None),
            4096_u64.to_le_bytes()
        );

        let mut failed = prepared(0);
        let (returned, _) = alternative(
            native_allocator(),
            1,
            arguments(current_process()),
            &mut failed,
        );
        assert_eq!(
            returned,
            Some(Value::Const(ConstValue::I32(0xC000_0017_u32 as i32)))
        );
        assert_eq!(
            failed.memory().known_run(at(-16), 8, None),
            100_u64.to_le_bytes()
        );

        for (mut state, process) in [
            (prepared(0), number(4)),
            (prepared(0x1000), current_process()),
        ] {
            let (_, control) = alternative(native_allocator(), 0, arguments(process), &mut state);
            assert_eq!(control, ModelControl::Unsupported);
        }
    }

    /// **A release through a cell ends the block and reports its size.**
    /// `NtFreeVirtualMemory(-1, &base, &size, MEM_RELEASE)` with `size` zero
    /// ends the page `NtAllocateVirtualMemory` made, writes its size back and
    /// returns `STATUS_SUCCESS`. The controls: `MEM_DECOMMIT`, which keeps
    /// the reservation, and a size other than zero leave it unmodeled, the
    /// block live.
    #[test]
    fn a_release_through_a_cell_ends_the_block_and_reports_its_size() {
        let allocated = |size: u64| {
            let mut state = state();
            state.memory_mut().store_bytes(at(-8), &0_u64.to_le_bytes());
            state
                .memory_mut()
                .store_bytes(at(-16), &100_u64.to_le_bytes());
            let _ = alternative(
                native_allocator(),
                0,
                vec![
                    current_process(),
                    stack(-8),
                    number(0),
                    stack(-16),
                    number(COMMIT),
                    number(READ_WRITE),
                ],
                &mut state,
            );
            state.memory_mut().store_bytes(at(-24), &size.to_le_bytes());
            state
        };
        let block = |state: &State<MockTarget>| match state.memory().load(at(-8), 8, None) {
            Loaded::Address(block) => block,
            _ => process::abort(),
        };
        let release = |kind: u64| vec![current_process(), stack(-8), stack(-24), number(kind)];
        let mut released = allocated(0);
        let made = block(&released);
        let (returned, _) = alternative(native_release(), 0, release(0x8000), &mut released);
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        assert_eq!(released.memory().object(made.root()), None);
        assert_eq!(
            released.memory().known_run(at(-24), 8, None),
            4096_u64.to_le_bytes()
        );

        for (mut state, kind) in [(allocated(0), 0x4000), (allocated(4096), 0x8000)] {
            let made = block(&state);
            let (_, control) = alternative(native_release(), 0, release(kind), &mut state);
            assert_eq!(control, ModelControl::Unsupported);
            assert!(state.memory().object(made.root()).is_some());
        }
    }

    /// **A release of an extent releases the whole block only where it
    /// covers it.** `munmap(p, n)` of a block of 5000 bytes, granted as two
    /// pages, releases it for any `n` that rounds up to both pages; for one
    /// page it unmaps that page, which no access may touch, and the block
    /// lives on in the second.
    #[test]
    fn a_release_of_an_extent_must_release_the_whole_block() {
        let pages = Some(Pages {
            size: 4096,
            exact: true,
        });
        let munmap = LibraryModel::Free(Deallocation {
            family: AllocatorFamily(7),
            pointer: Operand::Argument(0),
            header: 0,
            size: None,
            result: FreeResult::Zero,
            requires: Conditions::NONE,
            whole: Some((Operand::Argument(1), pages)),
            released: None,
            heap: None,
        });
        for (len, whole) in [(5000, true), (8192, true), (4096, false)] {
            let mut state = state();
            let (returned, _) = alternative(
                page_allocator(true),
                0,
                vec![number(0), number(5000), number(COMMIT), number(READ_WRITE)],
                &mut state,
            );
            let block = object(returned);
            // Unmapping one page changes its protection, which a host that
            // follows protection changes admits.
            let context = AnalysisContext::new(MACHINE);
            let mut trace = Trace::new();
            let access = Access::new(&context).with_write_guard(Some(&AnyProtectionGuard));
            let mut call = ModelCall::new(
                vec![Value::Addr(block), number(len)],
                &mut state,
                &mut trace,
                access,
            );
            munmap.call_alternative(0, &mut call);
            let (returned, control) = (call.take_returned(), call.control());
            assert_eq!(
                state.memory().object(block.root()).is_none(),
                whole,
                "{len}"
            );
            assert_eq!(control, ModelControl::Return, "{len}");
            assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))), "{len}");
            if !whole {
                let second = block
                    .moved(4096, PointerSize::Bit64)
                    .unwrap_or_else(|| process::abort());
                assert!(state.memory().unreadable(block, 1));
                assert!(!state.memory().unreadable(second, 1));
            }
        }
    }

    /// **A routine returning its argument writes nothing.** `LocalLock(h)`
    /// of a fixed block returns `h` and changes no byte; it reads a pointer
    /// and returns one, which it is.
    #[test]
    fn a_routine_returning_its_argument_writes_nothing() {
        let lock = LibraryModel::Identity { argument: 0 };
        let mut state = state();
        state.memory_mut().store_bytes(at(-8), b"held");
        let mut trace = Trace::new();
        let returned = call(lock, vec![stack(-8)], &mut state, &mut trace);
        assert_eq!(returned, Some(stack(-8)));
        assert_eq!(state.memory().known_run(at(-8), 4, None), b"held");
        assert_eq!(lock.arguments(), Some(vec![ModelValue::Pointer]));
        assert_eq!(lock.returns(), Some(ModelValue::Pointer));
        assert_eq!(lock.returned_argument(), Some(0));
    }

    /// The family of heap handles in [`a_block_belongs_to_the_heap_its_handle_names`].
    const HANDLES: AllocatorFamily = AllocatorFamily(20);

    /// The family of heap blocks there.
    const HEAP: AllocatorFamily = AllocatorFamily(6);

    /// `HeapAlloc(heap, flags, size)` in the heap its handle names.
    fn heap_alloc() -> LibraryModel {
        LibraryModel::Allocate(Allocation {
            family: HEAP,
            size: Operand::Argument(2),
            count: None,
            alignment: None,
            zeroed: false,
            flags: None,
            delivery: Delivery::Returned,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: Some(Operand::Argument(0)),
        })
    }

    /// `HeapFree(heap, flags, block)` in the heap its handle names.
    fn heap_free() -> LibraryModel {
        LibraryModel::Free(Deallocation {
            family: HEAP,
            pointer: Operand::Argument(2),
            header: 0,
            size: None,
            result: FreeResult::One,
            requires: Conditions::NONE,
            whole: None,
            released: None,
            heap: Some(Operand::Argument(0)),
        })
    }

    /// **A block belongs to the heap its handle names.** Two heaps
    /// `HeapCreate` made: a block of the first released on the second stays
    /// live, a finding of another allocator's release, and released on its
    /// own it ends; `HeapDestroy` of the first ends every block made in it and
    /// leaves the second's. The control: a block made with a handle the run
    /// cannot name, the process heap's, is released on any heap, there being
    /// nothing to judge.
    #[test]
    fn a_block_belongs_to_the_heap_its_handle_names() {
        let mut state = state();
        let findings = Findings::default();
        state.memory_mut().set_findings(findings.clone());
        state.memory_mut().set_writer(
            0,
            WriteSite {
                body: 0,
                block: 0,
                instruction: 0,
            },
        );
        let create = LibraryModel::CreateHeap {
            family: HANDLES,
            base: None,
        };
        let (first, _) = alternative(create, 0, Vec::new(), &mut state);
        let (second, _) = alternative(create, 0, Vec::new(), &mut state);
        let (first, second) = (object(first), object(second));
        let allocate = |state: &mut State<MockTarget>, heap: Value<MockTarget>| {
            object(alternative(heap_alloc(), 0, vec![heap, number(0), number(8)], state).0)
        };
        let release = |state: &mut State<MockTarget>, heap: Value<MockTarget>, block: Address| {
            alternative(
                heap_free(),
                0,
                vec![heap, number(0), Value::Addr(block)],
                state,
            )
            .0
        };
        let block = allocate(&mut state, Value::Addr(first));
        release(&mut state, Value::Addr(second), block);
        assert!(
            state.memory().object(block.root()).is_some(),
            "another heap's release"
        );
        assert_eq!(findings.all().len(), 1);
        assert_eq!(
            release(&mut state, Value::Addr(first), block),
            Some(Value::Const(ConstValue::I32(1)))
        );
        assert!(state.memory().object(block.root()).is_none());

        let made_first = allocate(&mut state, Value::Addr(first));
        let made_second = allocate(&mut state, Value::Addr(second));
        let destroy = LibraryModel::DestroyHeap {
            handle: Operand::Argument(0),
            family: HANDLES,
            result: FreeResult::One,
        };
        let (returned, _) = alternative(destroy, 0, vec![Value::Addr(first)], &mut state);
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(1))));
        assert!(state.memory().object(made_first.root()).is_none());
        assert!(
            state.memory().object(first.root()).is_none(),
            "the handle ends too"
        );
        assert!(state.memory().object(made_second.root()).is_some());

        let unnamed = allocate(&mut state, Value::Unknown);
        release(&mut state, Value::Addr(second), unnamed);
        assert!(
            state.memory().object(unnamed.root()).is_none(),
            "the control: a block of a heap the run cannot name"
        );
        assert_eq!(findings.all().len(), 1);
    }

    /// **A heap built in the caller's memory is that memory.**
    /// `RtlCreateHeap(flags, base, ...)` handed a block builds the heap in it:
    /// it returns the block as the handle, and its bookkeeping overwrites what
    /// the block held. A block allocated with that handle is the heap's, and
    /// `RtlDestroyHeap` ends it and returns null, while the caller's block it
    /// was built in stays live, no release of the handle's family and no
    /// finding. The controls: a null base makes a handle of its own, and a
    /// base nobody can tell from null leaves the call unmodeled.
    #[test]
    fn a_heap_built_in_the_callers_memory_is_that_memory() {
        let mut state = state();
        let findings = Findings::default();
        state.memory_mut().set_findings(findings.clone());
        state.memory_mut().set_writer(
            0,
            WriteSite {
                body: 0,
                block: 0,
                instruction: 0,
            },
        );
        let create = LibraryModel::CreateHeap {
            family: HANDLES,
            base: Some(1),
        };
        let arguments = |base: Value<MockTarget>| {
            vec![number(0), base, number(0), number(0), number(0), number(0)]
        };
        let buffer = object(
            alternative(
                heap_alloc(),
                0,
                vec![Value::Unknown, number(0), number(64)],
                &mut state,
            )
            .0,
        );
        alternative(
            LibraryModel::Fill,
            0,
            vec![Value::Addr(buffer), number(0x41), number(8)],
            &mut state,
        );
        let (handle, control) = alternative(create, 0, arguments(Value::Addr(buffer)), &mut state);
        assert_eq!(control, ModelControl::Return);
        assert_eq!(handle, Some(Value::Addr(buffer)), "the base is the handle");
        assert!(
            !matches!(state.memory().load(buffer, 1, None), Loaded::Bytes(_)),
            "the heap's bookkeeping overwrites the base"
        );
        let block = object(
            alternative(
                heap_alloc(),
                0,
                vec![Value::Addr(buffer), number(0), number(8)],
                &mut state,
            )
            .0,
        );
        let destroy = LibraryModel::DestroyHeap {
            handle: Operand::Argument(0),
            family: HANDLES,
            result: FreeResult::Null,
        };
        let (returned, _) = alternative(destroy, 0, vec![Value::Addr(buffer)], &mut state);
        assert_eq!(
            returned,
            Some(Value::Const(ConstValue::native(PointerSize::Bit64, 0)))
        );
        assert!(
            state.memory().object(block.root()).is_none(),
            "the heap's block ends"
        );
        assert!(
            state.memory().object(buffer.root()).is_some(),
            "the caller's memory stays"
        );
        assert!(findings.all().is_empty(), "{:?}", findings.all());

        let (own, _) = alternative(create, 0, arguments(number(0)), &mut state);
        let own = object(own);
        assert_ne!(own.root(), buffer.root(), "a null base makes a handle");
        assert_eq!(
            state.memory().object(own.root()).map(|(_, family)| family),
            Some(Some(HANDLES))
        );
        let (_, control) = alternative(create, 0, arguments(Value::Unknown), &mut state);
        assert_eq!(
            control,
            ModelControl::Unsupported,
            "a base that may be null"
        );
    }

    /// **An allocator hands its object over as its routine does.**
    /// `posix_memalign(&p, 16, n)` writes the object to `p` and returns
    /// zero, and on failure returns `ENOMEM` and writes nothing; an alignment
    /// that is no power of two leaves it unmodeled. `operator new` raises
    /// rather than returning null.
    #[test]
    fn allocators_deliver_and_fail_as_their_routines_do() {
        let posix_memalign = LibraryModel::Allocate(Allocation {
            family: LIBC,
            size: Operand::Argument(2),
            count: None,
            alignment: Some(1),
            zeroed: false,
            flags: None,
            delivery: Delivery::Out {
                out: 0,
                failure: 12,
            },
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        });
        let mut delivered = state();
        let (returned, _) = alternative(
            posix_memalign,
            0,
            vec![stack(-8), number(16), number(32)],
            &mut delivered,
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(0))));
        let Loaded::Address(stored) = delivered.memory().load(at(-8), 8, None) else {
            process::abort()
        };
        assert_eq!(
            delivered.memory().object(stored.root()),
            Some((32, Some(LIBC)))
        );

        let mut failed = state();
        let (returned, _) = alternative(
            posix_memalign,
            1,
            vec![stack(-8), number(16), number(32)],
            &mut failed,
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I32(12))));
        assert!(failed.memory().known_run(at(-8), 8, None).is_empty());

        let mut misaligned = state();
        let (_, control) = alternative(
            posix_memalign,
            0,
            vec![stack(-8), number(24), number(32)],
            &mut misaligned,
        );
        assert_eq!(control, ModelControl::Unsupported);

        let new = LibraryModel::Allocate(Allocation {
            delivery: Delivery::ReturnedOrRaises,
            ..match malloc(false) {
                LibraryModel::Allocate(allocation) => allocation,
                _ => process::abort(),
            }
        });
        let (_, control) = alternative(new, 1, vec![number(8)], &mut state());
        assert_eq!(control, ModelControl::Trap);
    }

    /// **A reallocation moves the object's bytes and ends it; its failure
    /// leaves it.** `realloc(p, 6)` of a 4-byte object holds its 4 bytes and
    /// 2 unknown ones, and `p` is no object afterwards; its failure returns
    /// null with `p` intact. `realloc(NULL, n)` allocates; a size of zero
    /// leaves the call unmodeled. An old pointer the execution cannot name is
    /// deallocated as `free` deallocates it: one that may be any object ends
    /// none for certain, and the new object's bytes are written but unknown,
    /// since any may come from it; another family's object is a finding and
    /// ends nothing.
    #[test]
    fn a_reallocation_moves_the_bytes_and_ends_the_old_object() {
        let realloc = |family| {
            LibraryModel::Reallocate(Reallocation {
                family,
                pointer: 0,
                size: 1,
                count: None,
                flags: None,
                null_allocates: true,
                heap: None,
            })
        };
        let mut state = state();
        let mut trace = Trace::new();
        let old = object(call(malloc(false), vec![number(4)], &mut state, &mut trace));
        state.memory_mut().store_bytes(old, b"abcd");

        let mut moved = state.clone();
        let (returned, _) = alternative(
            realloc(LIBC),
            0,
            vec![Value::Addr(old), number(6)],
            &mut moved,
        );
        let new = object(returned);
        assert_ne!(new.root(), old.root());
        assert_eq!(moved.memory().known_run(new, 6, None), b"abcd");
        assert_eq!(moved.memory().object(new.root()), Some((6, Some(LIBC))));
        assert_eq!(moved.memory().object(old.root()), None);
        // The two bytes it grew by were never written.
        let Some(grown) = new.moved(4, PointerSize::Bit64) else {
            process::abort()
        };
        assert!(moved.memory().unwritten_bits(grown, 2).is_some());

        let mut failed = state.clone();
        let (returned, _) = alternative(
            realloc(LIBC),
            1,
            vec![Value::Addr(old), number(6)],
            &mut failed,
        );
        assert_eq!(returned, Some(Value::Const(ConstValue::I64(0))));
        assert_eq!(failed.memory().known_run(old, 4, None), b"abcd");

        let mut fresh = state.clone();
        let (returned, _) = alternative(realloc(LIBC), 0, vec![number(0), number(3)], &mut fresh);
        assert_eq!(
            fresh.memory().object(object(returned).root()),
            Some((3, Some(LIBC)))
        );

        let mut refused = state.clone();
        let (_, control) = alternative(
            realloc(LIBC),
            0,
            vec![Value::Addr(old), number(0)],
            &mut refused,
        );
        assert_eq!(control, ModelControl::Unsupported);
        assert_eq!(refused.memory().known_run(old, 4, None), b"abcd");

        let mut foreign = state.clone();
        let (returned, control) = alternative(
            realloc(AllocatorFamily(9)),
            0,
            vec![Value::Addr(old), number(6)],
            &mut foreign,
        );
        assert_eq!(control, ModelControl::Return);
        assert_eq!(foreign.memory().known_run(old, 4, None), b"abcd");
        assert_eq!(
            foreign.memory().object(object(returned).root()),
            Some((6, Some(AllocatorFamily(9))))
        );

        let opaque = Value::Addr(Address::new(
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(3),
                run: 0,
            },
            0,
            PointerSize::Bit64,
        ));
        let mut unnamed = state.clone();
        let (returned, control) =
            alternative(realloc(LIBC), 0, vec![opaque, number(6)], &mut unnamed);
        assert_eq!(control, ModelControl::Return);
        let new = object(returned);
        assert_eq!(unnamed.memory().object(new.root()), Some((6, Some(LIBC))));
        assert_eq!(unnamed.memory().unwritten_bits(new, 6), None);
        assert!(unnamed.memory().known_run(new, 6, None).is_empty());
    }

    /// **A duplicate holds the string and one terminator.** `strdup` copies
    /// the whole string; `strndup(s, 2)` copies two bytes of a longer one and
    /// all of a shorter one; its failure returns null.
    #[test]
    fn a_duplicate_holds_the_string_and_its_terminator() {
        let duplicate = |limit: Option<usize>| {
            LibraryModel::Duplicate(Duplication {
                family: LIBC,
                source: 0,
                limit: limit.map(Limit::AtMost),
                unit: StringUnit::Byte,
                prefix: None,
                null_source: NullSource::Reads,
            })
        };
        for (model, source, limit, expected) in [
            (
                duplicate(None),
                b"abc\0".as_slice(),
                None,
                b"abc\0".as_slice(),
            ),
            (duplicate(Some(1)), b"abc\0", Some(2), b"ab\0"),
            (duplicate(Some(1)), b"a\0zz", Some(3), b"a\0"),
        ] {
            let mut state = state();
            state.memory_mut().store_bytes(at(-16), source);
            let mut arguments = vec![stack(-16)];
            arguments.extend(limit.map(number));
            let (returned, _) = alternative(model, 0, arguments.clone(), &mut state);
            let copy = object(returned);
            assert_eq!(state.memory().known_run(copy, 8, None), expected);
            let (returned, _) = alternative(model, 1, arguments, &mut state);
            assert_eq!(returned, Some(Value::Const(ConstValue::I64(0))));
        }
    }

    /// **A wide string ends at its first unit that is all zero, and its
    /// length counts units.** `wcslen` over a 16-bit `L"a\u{100}"`, whose
    /// second unit has a zero low byte, and over the same string in 32-bit
    /// units, is two; `strlen` over the 16-bit bytes stops at the first zero
    /// byte. `wcscpy` copies every unit and a whole zero unit, and `wcscat`
    /// appends after the destination's own units.
    #[test]
    fn a_wide_string_ends_at_a_whole_zero_unit() {
        let narrow16 = [0x61, 0, 0, 1, 0, 0];
        let wide32 = [0x61, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        for (unit, source, units) in [
            (StringUnit::Wide16, narrow16.as_slice(), 2),
            (StringUnit::Wide32, wide32.as_slice(), 2),
            (StringUnit::Byte, narrow16.as_slice(), 1),
        ] {
            let mut state = state();
            state.memory_mut().store_bytes(at(-16), source);
            let (returned, _) = alternative(
                LibraryModel::Length { unit, bound: None },
                0,
                vec![stack(-16)],
                &mut state,
            );
            assert_eq!(
                returned,
                Some(Value::Const(ConstValue::I64(units))),
                "{unit:?}"
            );
        }
        let mut state = state();
        state.memory_mut().store_bytes(at(-16), &narrow16);
        alternative(
            LibraryModel::CopyString {
                unit: StringUnit::Wide16,
                bound: None,
                result: StringResult::Destination,
            },
            0,
            vec![stack(-64), stack(-16)],
            &mut state,
        );
        assert_eq!(state.memory().known_run(at(-64), 8, None), narrow16);
        state.memory_mut().store_bytes(at(-48), &[0x78, 0, 0, 0]);
        alternative(
            LibraryModel::AppendString {
                unit: StringUnit::Wide16,
                bound: None,
                result: StringResult::Destination,
            },
            0,
            vec![stack(-48), stack(-16)],
            &mut state,
        );
        assert_eq!(
            state.memory().known_run(at(-48), 8, None),
            [0x78, 0, 0x61, 0, 0, 1, 0, 0]
        );
    }

    /// **A `BSTR` block holds its byte count before the string the pointer
    /// names.** `SysAllocString(L"ab")` makes a block of ten bytes: the
    /// count four, the units, a zero unit, and returns the block plus four;
    /// of a null source it returns null. `SysAllocStringLen(s, 3)` copies
    /// three units, a zero among them, and of a null source holds three
    /// units nobody wrote; of a source nobody can read, three units nobody
    /// knows, still in a block of known size.
    #[test]
    fn a_counted_string_block_holds_its_length_before_the_string() {
        let bstr = AllocatorFamily(9);
        let allocate = |limit, null_source| {
            LibraryModel::Duplicate(Duplication {
                family: bstr,
                source: 0,
                limit,
                unit: StringUnit::Wide16,
                prefix: Some(LengthPrefix { bytes: 4 }),
                null_source,
            })
        };
        let string = allocate(None, NullSource::Null);
        let counted = allocate(Some(Limit::Exactly(1)), NullSource::Unwritten);
        let block_of = |pointer: Address| Address::new(pointer.root(), 0, PointerSize::Bit64);
        let byte = |pointer: Address, offset| {
            pointer
                .moved(offset, PointerSize::Bit64)
                .unwrap_or_else(|| process::abort())
        };

        let mut state = state();
        state
            .memory_mut()
            .store_bytes(at(-16), &[0x61, 0, 0x62, 0, 0, 0]);
        let pointer = object(alternative(string, 0, vec![stack(-16)], &mut state).0);
        let block = block_of(pointer);
        assert_eq!(pointer.offset(), 4);
        assert_eq!(state.memory().object(block.root()), Some((10, Some(bstr))));
        assert_eq!(
            state.memory().known_run(block, 10, None),
            [4, 0, 0, 0, 0x61, 0, 0x62, 0, 0, 0]
        );
        let null = Value::Const(ConstValue::native(PointerSize::Bit64, 0));
        assert_eq!(
            alternative(string, 0, vec![null.clone()], &mut state).0,
            Some(null.clone())
        );

        state
            .memory_mut()
            .store_bytes(at(-32), &[0x61, 0, 0, 0, 0x62, 0, 0x63, 0]);
        let pointer = object(alternative(counted, 0, vec![stack(-32), number(3)], &mut state).0);
        let block = block_of(pointer);
        assert_eq!(state.memory().object(block.root()), Some((12, Some(bstr))));
        assert_eq!(
            state.memory().known_run(block, 12, None),
            [6, 0, 0, 0, 0x61, 0, 0, 0, 0x62, 0, 0, 0]
        );

        let pointer = object(alternative(counted, 0, vec![null, number(3)], &mut state).0);
        let block = block_of(pointer);
        assert_eq!(state.memory().object(block.root()), Some((12, Some(bstr))));
        assert_eq!(state.memory().known_run(block, 4, None), [6, 0, 0, 0]);
        assert!(state.memory().unwritten_bits(pointer, 6).is_some());
        assert_eq!(state.memory().known_run(byte(pointer, 6), 2, None), [0, 0]);

        let pointer =
            object(alternative(counted, 0, vec![Value::Unknown, number(3)], &mut state).0);
        let block = block_of(pointer);
        assert_eq!(state.memory().object(block.root()), Some((12, Some(bstr))));
        assert_eq!(state.memory().unwritten_bits(pointer, 6), None);
        assert!(state.memory().known_run(pointer, 6, None).is_empty());
        assert_eq!(state.memory().known_run(byte(pointer, 6), 2, None), [0, 0]);
    }

    /// **A release by a header frees the block the pointer points into.**
    /// `SysFreeString(bstr)` ends the block that begins four bytes before the
    /// `BSTR` and finds nothing; of null it does nothing. The control:
    /// `free(bstr)`, with no header, releases an interior pointer, a finding
    /// that ends nothing.
    #[test]
    fn a_release_by_a_header_frees_the_block_the_pointer_points_into() {
        let bstr = AllocatorFamily(9);
        let allocate = LibraryModel::Duplicate(Duplication {
            family: bstr,
            source: 0,
            limit: None,
            unit: StringUnit::Wide16,
            prefix: Some(LengthPrefix { bytes: 4 }),
            null_source: NullSource::Null,
        });
        let release = |header| {
            LibraryModel::Free(Deallocation {
                family: bstr,
                pointer: Operand::Argument(0),
                header,
                size: None,
                result: FreeResult::Nothing,
                requires: Conditions::NONE,
                whole: None,
                released: None,
                heap: None,
            })
        };
        for (header, ends) in [(4, true), (0, false)] {
            let mut state = state();
            let findings = Findings::default();
            state.memory_mut().set_findings(findings.clone());
            state.memory_mut().set_writer(
                0,
                WriteSite {
                    body: 0,
                    block: 0,
                    instruction: 0,
                },
            );
            state.memory_mut().store_bytes(at(-16), &[0x61, 0, 0, 0]);
            let pointer = object(alternative(allocate, 0, vec![stack(-16)], &mut state).0);
            let null = Value::Const(ConstValue::native(PointerSize::Bit64, 0));
            let (_, control) = alternative(release(header), 0, vec![null], &mut state);
            assert_eq!(control, ModelControl::Return);
            let (_, control) =
                alternative(release(header), 0, vec![Value::Addr(pointer)], &mut state);
            assert_eq!(control, ModelControl::Return);
            assert_eq!(
                state.memory().object(pointer.root()).is_none(),
                ends,
                "{header}"
            );
            let kinds: Vec<_> = findings.all().into_iter().map(|found| found.kind).collect();
            if ends {
                assert!(kinds.is_empty(), "{kinds:?}");
            } else {
                assert_eq!(kinds, [FindingKind::Release(ReleaseFault::Interior)]);
            }
        }
    }

    /// **A release of a pointer the run cannot follow ends only blocks whose
    /// address escaped.** `a = malloc(4); free(ctx->buf); free(a)` is correct
    /// code: `ctx->buf` cannot be `a`, whose address never left the
    /// execution, so `a` stays live with its zeros, and the second `free`
    /// releases it rather than being a repeated release. Stored in a global
    /// or handed to a routine that may end what it is handed, `a`'s address
    /// is one the unknown pointer may be: `a` may have ended, and its bytes
    /// are no longer known.
    #[test]
    fn an_unknown_release_ends_only_blocks_whose_address_escaped() {
        let opaque = Value::Addr(Address::new(
            Root::Opaque {
                activation: 0,
                value: SsaVarId::from_index(3),
                run: 0,
            },
            0,
            PointerSize::Bit64,
        ));
        let context = AnalysisContext::new(MACHINE);
        // How `a` fares after `free(ctx->buf)`, its address handed on first by
        // `escape`.
        let after_unknown_release = |escape: &dyn Fn(Address, &mut State<MockTarget>)| {
            let mut state = state();
            let mut trace = Trace::new();
            let block = object(call(malloc(true), vec![number(4)], &mut state, &mut trace));
            escape(block, &mut state);
            call(free(LIBC), vec![opaque.clone()], &mut state, &mut trace);
            let kept = state.memory().known_run(block, 4, None) == [0; 4];
            let finding = state.memory().access_finding(block, 1);
            let outcome = state.memory_mut().free(block, Some(LIBC), Some((5, 1)));
            (kept, finding, outcome)
        };
        let (kept, finding, outcome) = after_unknown_release(&|_, _| {});
        assert!(kept, "a private block keeps its bytes");
        assert_eq!(finding, None, "and is live");
        assert_eq!(outcome, FreeOutcome::Released);
        let global = |block: Address, state: &mut State<MockTarget>| {
            Access::new(&context).write_address(
                state.memory_mut(),
                Address::new(Root::Symbol, 0x3000, PointerSize::Bit64),
                block,
            );
        };
        let handed = |block: Address, state: &mut State<MockTarget>| {
            let mut trace = Trace::new();
            let mut call = ModelCall::new(
                vec![Value::Addr(block)],
                state,
                &mut trace,
                Access::new(&context),
            );
            LibraryModel::WritesData(DataWrites {
                read_only: ArgumentSet::EMPTY.with(0),
                ..DataWrites::default()
            })
            .call(&mut call);
        };
        for (escape, how) in [
            (
                &global as &dyn Fn(Address, &mut State<MockTarget>),
                "stored in a global",
            ),
            (&handed, "handed to a routine"),
        ] {
            let (kept, finding, outcome) = after_unknown_release(escape);
            assert!(!kept, "{how}: its bytes are no longer known");
            assert_eq!(finding, Some(FindingKind::Ended(Ending::Possibly)), "{how}");
            assert!(
                matches!(
                    outcome,
                    FreeOutcome::Ended {
                        lifetime: Lifetime::PossiblyEnded { .. }
                    }
                ),
                "{how}: {outcome:?}"
            );
        }
    }

    /// Freeing null preserves other objects; freeing a live object ends its
    /// lifetime; a freed object, and another family's, are no object the
    /// deallocator ends: a finding, and the call returns.
    #[test]
    fn free_distinguishes_null_live_and_invalid_pointers() {
        let mut state = state();
        let mut trace = Trace::new();
        let block = object(call(malloc(true), vec![number(4)], &mut state, &mut trace));
        call(
            free(LIBC),
            vec![Value::Const(ConstValue::I64(0))],
            &mut state,
            &mut trace,
        );
        assert_eq!(state.memory().known_run(block, 4, None), [0; 4]);
        let (_, control) = alternative(
            free(AllocatorFamily(2)),
            0,
            vec![Value::Addr(block)],
            &mut state,
        );
        assert_eq!(control, ModelControl::Return);
        assert_eq!(state.memory().known_run(block, 4, None), [0; 4]);
        call(free(LIBC), vec![Value::Addr(block)], &mut state, &mut trace);
        assert!(state.memory().known_run(block, 4, None).is_empty());
        let (_, control) = alternative(free(LIBC), 0, vec![Value::Addr(block)], &mut state);
        assert_eq!(control, ModelControl::Return);
    }

    /// **A deallocator returns as its routine does.** `HeapFree` returns a
    /// `BOOL` one, `LocalFree` a null pointer, and `munmap` entered by its
    /// trap a zero at the pointer width, where the library's returns a
    /// 32-bit one.
    #[test]
    fn deallocators_return_as_their_routines_do() {
        for (result, expected) in [
            (FreeResult::One, Some(Value::Const(ConstValue::I32(1)))),
            (FreeResult::Null, Some(Value::Const(ConstValue::I64(0)))),
            (FreeResult::Zero, Some(Value::Const(ConstValue::I32(0)))),
            (FreeResult::Kernel, Some(Value::Const(ConstValue::I64(0)))),
            (FreeResult::Nothing, None),
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            let block = object(call(malloc(false), vec![number(4)], &mut state, &mut trace));
            let model = LibraryModel::Free(Deallocation {
                family: LIBC,
                pointer: Operand::Argument(0),
                header: 0,
                size: None,
                result,
                requires: Conditions::NONE,
                whole: None,
                released: None,
                heap: None,
            });
            let (returned, _) = alternative(model, 0, vec![Value::Addr(block)], &mut state);
            assert_eq!(returned, expected);
        }
    }

    /// **A model states its arguments' kinds where it names every position.**
    /// `memset` is a pointer, an `int` and a size; `calloc` two sizes;
    /// `posix_memalign` a pointer and two sizes; `HeapAlloc` skips its heap,
    /// so only a signature states it.
    #[test]
    fn a_model_states_the_arguments_it_names() {
        let calloc = LibraryModel::Allocate(Allocation {
            family: LIBC,
            size: Operand::Argument(1),
            count: Some(0),
            alignment: None,
            zeroed: true,
            flags: None,
            delivery: Delivery::Returned,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        });
        let posix_memalign = LibraryModel::Allocate(Allocation {
            family: LIBC,
            size: Operand::Argument(2),
            count: None,
            alignment: Some(1),
            zeroed: false,
            flags: None,
            delivery: Delivery::Out {
                out: 0,
                failure: 12,
            },
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        });
        let heap_alloc = LibraryModel::Allocate(Allocation {
            family: LIBC,
            size: Operand::Argument(2),
            count: None,
            alignment: None,
            zeroed: false,
            flags: Some(AllocationFlags {
                argument: 1,
                zeroing: 0x8,
                unmodeled: 0,
                placing: None,
            }),
            delivery: Delivery::Returned,
            requires: Conditions::NONE,
            fails_unless: Conditions::NONE,
            pages: None,
            protection: None,
            heap: None,
        });
        let (pointer, size, int) = (ModelValue::Pointer, ModelValue::Size, ModelValue::Int32);
        assert_eq!(
            LibraryModel::Fill.arguments(),
            Some(vec![pointer, int, size])
        );
        assert_eq!(calloc.arguments(), Some(vec![size, size]));
        assert_eq!(posix_memalign.arguments(), Some(vec![pointer, size, size]));
        assert_eq!(posix_memalign.returns(), Some(int));
        assert_eq!(heap_alloc.arguments(), None);
        assert_eq!(LibraryModel::NoWrites.arguments(), None);
        assert_eq!(free(LIBC).returns(), Some(ModelValue::Nothing));
    }

    /// String copies retain exactly one terminator and leave adjacent bytes untouched.
    #[test]
    fn string_models_write_exact_terminated_bytes() {
        for (model, source, before, expected, written) in [
            (
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                b"abc\0extra".as_slice(),
                b"XXXXXX".as_slice(),
                b"abc\0XX".as_slice(),
                4,
            ),
            (
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                b"\xff\x80\0tail".as_slice(),
                b"abcdef".as_slice(),
                b"\xff\x80\0def".as_slice(),
                3,
            ),
            (
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                b"\0hidden".as_slice(),
                b"ABCD".as_slice(),
                b"\0BCD".as_slice(),
                1,
            ),
            (
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                b"xy\0tail".as_slice(),
                b"ab\0???".as_slice(),
                b"abxy\0?".as_slice(),
                3,
            ),
            (
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                b"\0hidden".as_slice(),
                b"ab\0???".as_slice(),
                b"ab\0???".as_slice(),
                1,
            ),
            (
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                b"xy\0tail".as_slice(),
                b"\0?????".as_slice(),
                b"xy\0???".as_slice(),
                3,
            ),
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-128), source);
            state.memory_mut().store_bytes(at(-64), before);
            trace.enter_loop(0, 0);
            let returned = call(model, vec![stack(-64), stack(-128)], &mut state, &mut trace);
            assert_eq!(returned, Some(stack(-64)), "{model:?}");
            assert_eq!(
                state.memory().known_run(at(-64), before.len(), None),
                expected,
                "{model:?}"
            );
            assert_eq!(
                state.memory().known_run(at(-128), source.len(), None),
                source,
                "{model:?}"
            );
            assert_eq!(trace.loops()[0].written_bytes(), written, "{model:?}");
            assert!(trace.loops()[0].clean, "{model:?}");
            assert!(<LibraryModel as CallModel<MockTarget>>::only_memory(&model));
        }
    }

    /// A normal return is the destination even when the bytes cannot be established.
    #[test]
    fn memory_models_preserve_destination_with_unknown_inputs() {
        let size = Value::Const(ConstValue::I64(6));
        let byte = Value::Const(ConstValue::I64(0x41));
        let cases = [
            (
                "copy source",
                LibraryModel::Copy,
                vec![stack(-64), Value::Unknown, size.clone()],
                false,
            ),
            (
                "copy length",
                LibraryModel::Copy,
                vec![stack(-64), stack(-128), Value::Unknown],
                false,
            ),
            (
                "fill length",
                LibraryModel::Fill,
                vec![stack(-64), byte, Value::Unknown],
                false,
            ),
            (
                "string source pointer",
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-64), Value::Unknown],
                false,
            ),
            (
                "append source pointer",
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-64), Value::Unknown],
                false,
            ),
            (
                "append prefix",
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-64), stack(-128)],
                true,
            ),
            (
                "string source bytes",
                LibraryModel::CopyString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-64), stack(-128)],
                false,
            ),
            (
                "append source bytes",
                LibraryModel::AppendString {
                    unit: StringUnit::Byte,
                    bound: None,
                    result: StringResult::Destination,
                },
                vec![stack(-64), stack(-128)],
                false,
            ),
        ];
        let mut observed = Vec::new();
        for (name, model, arguments, unknown_prefix) in cases {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-64), b"guard\0");
            if unknown_prefix {
                state.memory_mut().store_unknown(at(-64), 1);
                state.memory_mut().store_bytes(at(-128), b"text\0");
            }
            trace.enter_loop(0, 0);
            let returned = call(model, arguments, &mut state, &mut trace);
            assert!(
                state.memory().known_run(at(-64), 6, None).is_empty(),
                "{name}"
            );
            assert!(!trace.loops()[0].clean, "{name}");
            observed.push((name, returned));
        }
        assert_eq!(
            observed,
            [
                ("copy source", Some(stack(-64))),
                ("copy length", Some(stack(-64))),
                ("fill length", Some(stack(-64))),
                ("string source pointer", Some(stack(-64))),
                ("append source pointer", Some(stack(-64))),
                ("append prefix", Some(stack(-64))),
                ("string source bytes", Some(stack(-64))),
                ("append source bytes", Some(stack(-64))),
            ]
        );
    }

    /// Unknown destinations never acquire the source's exact address as a result.
    #[test]
    fn memory_models_with_unknown_destination_keep_only_possible_aliases() {
        for model in [
            LibraryModel::Copy,
            LibraryModel::Fill,
            LibraryModel::CopyString {
                unit: StringUnit::Byte,
                bound: None,
                result: StringResult::Destination,
            },
            LibraryModel::AppendString {
                unit: StringUnit::Byte,
                bound: None,
                result: StringResult::Destination,
            },
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-128), b"abc\0");
            let returned = call(
                model,
                vec![
                    Value::Unknown,
                    stack(-128),
                    Value::Const(ConstValue::I64(4)),
                ],
                &mut state,
                &mut trace,
            );
            assert_eq!(returned, Some(Value::StackDerived), "{model:?}");
            assert!(
                state.memory().known_run(at(-128), 4, None).is_empty(),
                "{model:?}"
            );
        }
    }

    /// Reads only the bounded, NUL-terminated payload and leaves source memory intact.
    #[test]
    fn string_reads_preserve_source_and_requested_extent() {
        let context = AnalysisContext::new(MACHINE);
        let mut state = state();
        let mut trace = Trace::new();
        state.memory_mut().store_bytes(at(-64), b"abcd\0tail");
        let mut call = ModelCall::new(vec![], &mut state, &mut trace, Access::new(&context));
        assert_eq!(call.read_string(at(-64), StringUnit::Byte, 4), None);
        assert_eq!(
            call.read_string(at(-64), StringUnit::Byte, 5),
            Some(b"abcd".to_vec())
        );
        assert_eq!(state.memory().known_run(at(-64), 9, None), b"abcd\0tail");
    }

    /// Length needs no retained bytes, even when entry capacity is zero.
    #[test]
    fn string_length_uses_no_retained_storage() {
        let context = AnalysisContext::new(MACHINE);

        let mut state = state();
        let mut trace = Trace::new();
        state.memory_mut().store_bytes(at(-64), b"abcd\0tail");
        let mut call = ModelCall::new(
            vec![stack(-64)],
            &mut state,
            &mut trace,
            Access::new(&context),
        );
        LibraryModel::Length {
            unit: StringUnit::Byte,
            bound: None,
        }
        .call(&mut call);
        assert_eq!(call.take_returned(), Some(Value::Const(ConstValue::I64(4))));
    }

    /// Length counts the terminator's inspection and stops before adjacent bytes.
    #[test]
    fn string_length_boundaries_do_not_retain_or_scan_adjacent_bytes() {
        let context = AnalysisContext::new(MACHINE);
        for (bytes, limit, expected, inspected) in [
            (b"abc\0tail".as_slice(), 4, Some(3), 4),
            (b"abc\0tail".as_slice(), 3, None, 3),
            (b"\0tail".as_slice(), 1, Some(0), 1),
            (b"\0tail".as_slice(), 0, None, 0),
            (b"ab".as_slice(), 64, None, 3),
            (b"ab\0\xff".as_slice(), 64, Some(2), 3),
        ] {
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-64), bytes);
            trace.enter_loop(0, 0);
            let mut call = ModelCall::new(vec![], &mut state, &mut trace, Access::new(&context));
            assert_eq!(
                call.string_length(at(-64), StringUnit::Byte, limit),
                expected
            );
            assert_eq!(call.work(), inspected);
            assert_eq!(trace.loops()[0].clean, expected.is_some());
        }
    }

    /// Length scanning finds no length where it cannot know one: in a block
    /// the path never made, or past the end of one, the bytes are unknown,
    /// and a span that wraps the address space is refused.
    #[test]
    fn string_length_withholds_invalid_object_and_address_reads() {
        let context = AnalysisContext::new(MACHINE);
        for (made, wraps) in [(false, false), (true, false), (false, true)] {
            let mut state = state();
            let mut trace = Trace::new();
            let address = if wraps {
                let address = Address::new(Root::Symbol, -1, PointerSize::Bit128);
                state.memory_mut().store_bytes(address, b"a");
                state
                    .memory_mut()
                    .store_bytes(Address::of_root(Root::Symbol), b"\0");
                address
            } else {
                let address = Address::new(Root::Heap(42), 0, PointerSize::Bit64);
                if made {
                    state
                        .memory_mut()
                        .allocate(address.root(), Some(3), None, None);
                    state.memory_mut().store_bytes(address, b"abc");
                }
                address
            };
            let mut call = ModelCall::new(vec![], &mut state, &mut trace, Access::new(&context));
            assert_eq!(
                call.string_length(address, StringUnit::Byte, 4),
                None,
                "{made} {wraps}"
            );
            assert_eq!(
                state.memory().refusal(),
                wraps.then_some(MemoryRefusal::AddressRange),
                "{made} {wraps}"
            );
        }
    }

    /// A target-width advance wraps before reading the following NUL.
    #[test]
    fn string_length_preserves_target_address_wrap() {
        for width in [
            PointerSize::Bit8,
            PointerSize::Bit16,
            PointerSize::Bit32,
            PointerSize::Bit64,
        ] {
            let mut machine = MACHINE;
            machine.ptr_size = width;
            let context = AnalysisContext::new(machine);
            let mut state = state();
            let mut trace = Trace::new();
            let address = Address::new(Root::Symbol, -1, width);
            state.memory_mut().store_bytes(address, b"a");
            state
                .memory_mut()
                .store_bytes(Address::new(Root::Symbol, 0, width), b"\0");
            let mut call = ModelCall::new(vec![], &mut state, &mut trace, Access::new(&context));
            assert_eq!(
                call.string_length(address, StringUnit::Byte, 2),
                Some(1),
                "{width:?}"
            );
            assert_eq!(state.memory().refusal(), None);
        }
    }
    /// String payloads obey buffer configuration while length queries retain no payload.
    #[test]
    fn string_payloads_respect_configured_buffer_extent() {
        for maximum in [0, 3, 4, 5] {
            let context = AnalysisContext::new(MACHINE)
                .with_budget(WorkBudget::DEFAULT.with_limit(Budget::ExecutionBufferBytes, maximum));
            let mut state = state();
            let mut trace = Trace::new();
            state.memory_mut().store_bytes(at(-64), b"abcd\0tail");
            let mut call = ModelCall::new(vec![], &mut state, &mut trace, Access::new(&context));
            assert_eq!(
                call.read_string(at(-64), StringUnit::Byte, 32),
                (maximum >= 4).then(|| b"abcd".to_vec())
            );
            assert_eq!(call.string_length(at(-64), StringUnit::Byte, 32), Some(4));
            assert_eq!(state.memory().known_run(at(-64), 9, None), b"abcd\0tail");
        }
    }
}

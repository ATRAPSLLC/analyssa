//! A function's constants, found by evaluating its instructions in order
//! ([`ConstEvaluator`]).

use rustc_hash::FxHashMap;

use crate::{
    BitSet,
    analysis::consts::{
        Machine, TypeQueries,
        layout::{Destination, OperandLayout},
    },
    ir::{
        function::SsaFunction, integer::IntegerBits, ops::SsaOp, value::ConstValue,
        variable::SsaVarId,
    },
    target::Target,
};

/// Cached concrete and partial integer facts for one SSA definition.
#[derive(Debug, Clone)]
pub struct ConstantFacts<T: Target> {
    /// An exact value, including noninteger constants.
    constant: Option<ConstValue<T>>,
    /// Scalar integer bits retained even when the complete value is unknown.
    bits: Option<IntegerBits>,
}

/// No facts: neither a value nor any of its bits known.
impl<T: Target> Default for ConstantFacts<T> {
    fn default() -> Self {
        Self {
            constant: None,
            bits: None,
        }
    }
}

/// Evaluates SSA operations to constant values.
///
/// This provides a unified implementation of constant folding that can be
/// used by multiple passes (unflattening, decryption, SCCP, etc.).
///
/// # Features
///
/// - Computes each value once, from its operands' facts, walking definitions
///   with an explicit stack: a chain of any length folds, and the answer for
///   a value does not depend on which value was asked about first
/// - Supports injecting known values from external analysis
pub struct ConstEvaluator<'a, T: Target> {
    /// Reference to the SSA function being analyzed.
    ssa: &'a SsaFunction<T>,

    /// Externally supplied bindings, retained when another binding changes.
    known: FxHashMap<SsaVarId, ConstantFacts<T>>,

    /// Derived values and partial integer facts for the current supplied bindings.
    cache: FxHashMap<SsaVarId, ConstantFacts<T>>,

    /// Variables whose operands are being computed: a definition reached
    /// again through its own operands (only malformed IR has such a cycle
    /// outside a phi) reads as unknown there.
    visiting: BitSet,

    /// The machine the function computes on.
    machine: Machine,
}

impl<'a, T: Target> ConstEvaluator<'a, T> {
    /// Creates an evaluator of `ssa` computing as `machine` does.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The SSA function to evaluate.
    /// * `machine` - The machine the function computes on.
    #[must_use]
    pub fn new(ssa: &'a SsaFunction<T>, machine: Machine) -> Self {
        Self {
            ssa,
            known: FxHashMap::default(),
            cache: FxHashMap::default(),
            visiting: BitSet::new(ssa.variable_count().max(1)),
            machine,
        }
    }

    /// Injects a known value from external analysis.
    ///
    /// This allows passes to provide values discovered through other means
    /// (e.g., from `ctx.known_values` in decryption). Injected values take
    /// precedence over computed values. Updating a binding discards derived
    /// constants, unknowns and partial facts so no result from another input
    /// context is reused. Other supplied bindings remain available.
    ///
    /// Seeding several inputs before evaluation does not rescan earlier bindings;
    /// derived entries are cleared only while that cache is nonempty.
    ///
    /// # Arguments
    ///
    /// * `var` - The variable to set.
    /// * `value` - The known constant value.
    pub fn set_known(&mut self, var: SsaVarId, value: ConstValue<T>) {
        let bits = self
            .machine
            .constant_integer_bits(&value, OperandLayout::of(self.ssa, var));
        if !self.cache.is_empty() {
            self.cache.clear();
        }
        self.known.insert(
            var,
            ConstantFacts {
                constant: Some(value),
                bits,
            },
        );
    }

    /// Evaluates a variable to a constant if possible.
    ///
    /// Definition traversal is cached, so repeated lookups are O(1) until an
    /// injected binding changes. Returning an owned constant may copy its payload.
    ///
    /// # Arguments
    ///
    /// * `var` - The SSA variable to evaluate.
    ///
    /// # Returns
    ///
    /// The constant value if the variable can be evaluated, `None` otherwise.
    pub fn evaluate_var(&mut self, var: SsaVarId) -> Option<ConstValue<T>> {
        if let Some(known) = self.known.get(&var) {
            return known.constant.clone();
        }
        self.populate(var);
        self.cache.get(&var)?.constant.clone()
    }

    /// Whether `var`'s facts are settled: supplied or computed.
    fn settled(&self, var: SsaVarId) -> bool {
        self.known.contains_key(&var) || self.cache.contains_key(&var)
    }

    /// Whether `var` is a definition whose operands are being computed.
    fn is_visiting(&self, var: SsaVarId) -> bool {
        var.index() < self.visiting.len() && self.visiting.contains(var.index())
    }

    /// Computes `root` and every value it reads that is not yet settled, each
    /// once, operands before the values that read them.
    fn populate(&mut self, root: SsaVarId) {
        let mut stack = vec![(root, false)];
        while let Some((var, expanded)) = stack.pop() {
            if self.settled(var) {
                continue;
            }
            let Some(op) = self.ssa.get_definition(var) else {
                self.cache.insert(var, ConstantFacts::default());
                continue;
            };
            if expanded {
                if var.index() < self.visiting.len() {
                    self.visiting.remove(var.index());
                }
                let facts = self.evaluate_facts(op);
                self.cache.insert(var, facts);
                continue;
            }
            if self.is_visiting(var) {
                continue;
            }
            if var.index() < self.visiting.len() {
                self.visiting.insert(var.index());
            }
            stack.push((var, true));
            for operand in op.uses() {
                if !self.settled(operand) && !self.is_visiting(operand) {
                    stack.push((operand, false));
                }
            }
        }
    }

    /// The constant `var` holds, read from the settled facts.
    fn settled_constant(&self, var: SsaVarId) -> Option<ConstValue<T>> {
        self.known
            .get(&var)
            .or_else(|| self.cache.get(&var))?
            .constant
            .clone()
    }

    /// The partial integer facts `var` holds, read from the settled facts.
    fn settled_bits(&self, var: SsaVarId) -> Option<IntegerBits> {
        self.known.get(&var).or_else(|| self.cache.get(&var))?.bits
    }

    /// Evaluates an SSA operation to a constant if possible, its operands
    /// computed first.
    ///
    /// # Arguments
    ///
    /// * `op` - The SSA operation to evaluate.
    ///
    /// # Returns
    ///
    /// The constant value if the operation can be evaluated, `None` otherwise.
    pub fn evaluate_op(&mut self, op: &SsaOp<T>) -> Option<ConstValue<T>> {
        for operand in op.uses() {
            self.populate(operand);
        }
        self.evaluate_facts(op).constant
    }

    /// Evaluates concrete semantics and forward bit facts of `op` from its
    /// operands' settled facts.
    fn evaluate_facts(&self, op: &SsaOp<T>) -> ConstantFacts<T> {
        // A copy's value is its source; each typed reader applies its own
        // register interpretation through the machine.
        let machine = self.machine;
        let ssa = self.ssa;
        let dest = Destination::of_operation(ssa, op);
        let mut constant = if let SsaOp::Copy { src, .. } = op {
            self.settled_constant(*src)
        } else {
            machine.evaluate_with_operand_layouts(
                op,
                dest,
                |var| self.settled_constant(var),
                |var| OperandLayout::of(ssa, var),
            )
        };
        let types = TypeQueries::ordinary(machine.ptr_size);
        let bits = constant
            .as_ref()
            .and_then(|value| machine.constant_integer_bits(value, OperandLayout::Register(dest)))
            .or_else(|| {
                machine.evaluate_integer_bits(
                    op,
                    dest,
                    |var, _| self.settled_bits(var),
                    |var| OperandLayout::of(ssa, var),
                    &types,
                )
            });
        if constant.is_none() {
            constant = bits.and_then(|bits| machine.known_result(op, bits, dest));
        }
        ConstantFacts { constant, bits }
    }

    /// Returns all computed constants.
    ///
    /// This consumes the evaluator and returns a map of all variables
    /// that were successfully evaluated to constants, including supplied bindings.
    /// Invalidated results from earlier input contexts are absent.
    #[must_use]
    pub fn into_results(self) -> FxHashMap<SsaVarId, ConstValue<T>> {
        self.cache
            .into_iter()
            .chain(self.known)
            .filter_map(|(var, facts)| facts.constant.map(|val| (var, val)))
            .collect()
    }

    /// Returns a reference to the SSA function being evaluated.
    #[must_use]
    pub fn ssa(&self) -> &SsaFunction<T> {
        self.ssa
    }

    /// Clears derived facts and all externally supplied bindings.
    ///
    /// The next lookup reads the SSA definition again unless another binding
    /// is supplied. This resets input assumptions as well as their consequences.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.known.clear();
    }
}

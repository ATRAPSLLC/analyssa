//! State variable identification for control-flow flattening (CFF) analysis.
//!
//! The state variable is the integer variable that controls which case block
//! executes in a flattened control flow. Identifying it through SSA dataflow
//! keeps analysis independent of target opcodes:
//!
//! 1. **Used in dispatcher comparison**: The variable (or a derived value)
//!    controls the dispatcher's branch or switch.
//! 2. **Defined in multiple places**: Each original basic block assigns a
//!    new state value.
//! 3. **Integer type**: State values are integers (typically 32-bit or 64-bit).
//! 4. **Control-flow only usage**: The variable directs control flow rather
//!    than program computation.

use std::collections::BTreeSet;

use rustc_hash::FxHashSet;

use crate::{
    ir::{function::SsaFunction, variable::SsaVarId},
    target::Target,
};

/// Reference to a state variable.
///
/// State variables can reside in different storage kinds depending on the
/// obfuscator:
///
/// - **Local**: Most common, stored in a local variable.
/// - **SsaVar**: Direct SSA variable reference.
/// - **Field**: Stored in an instance or static field.
/// - **ArrayElement**: Stored in a lookup table (`state = stateTable[index]`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StateVarRef<T: Target> {
    /// Local variable index.
    Local(u16),

    /// Direct SSA variable ID pointing to a versioned variable in SSA form.
    SsaVar(SsaVarId),

    /// Instance or static field reference.
    Field(T::FieldRef),

    /// Array element lookup (`state = stateTable[computedIndex]`).
    ArrayElement {
        /// The SSA variable holding the array reference.
        array: SsaVarId,
        /// Pattern describing how the index is computed.
        index_pattern: IndexPattern,
    },
}

/// Pattern describing how an array index is computed for table-based state
/// lookup.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IndexPattern {
    /// Direct SSA variable used as index.
    Variable(SsaVarId),

    /// Constant index.
    Constant(i32),

    /// Index computed from another variable with an operation.
    Computed {
        /// Base variable for computation.
        base: SsaVarId,
        /// Operation description.
        operation: String,
    },
}

impl<T: Target> StateVarRef<T> {
    /// Creates a reference to a local variable.
    #[must_use]
    pub fn local(index: u16) -> Self {
        Self::Local(index)
    }

    /// Creates a reference to an SSA variable.
    #[must_use]
    pub fn ssa_var(var: SsaVarId) -> Self {
        Self::SsaVar(var)
    }

    /// Creates a reference to a field.
    #[must_use]
    pub fn field(field: T::FieldRef) -> Self {
        Self::Field(field)
    }

    /// Creates a reference to an array element.
    #[must_use]
    pub fn array_element(array: SsaVarId, index_pattern: IndexPattern) -> Self {
        Self::ArrayElement {
            array,
            index_pattern,
        }
    }

    /// Returns the local index if this is a local variable reference.
    #[must_use]
    pub fn as_local(&self) -> Option<u16> {
        match self {
            Self::Local(idx) => Some(*idx),
            _ => None,
        }
    }

    /// Returns the SSA variable ID if this is an SSA variable reference.
    #[must_use]
    pub fn as_ssa_var(&self) -> Option<SsaVarId> {
        match self {
            Self::SsaVar(var) => Some(*var),
            _ => None,
        }
    }

    /// Returns the array element info if this is an array element reference.
    #[must_use]
    pub fn as_array_element(&self) -> Option<(SsaVarId, &IndexPattern)> {
        match self {
            Self::ArrayElement {
                array,
                index_pattern,
            } => Some((*array, index_pattern)),
            _ => None,
        }
    }

    /// Returns `true` if this is a local variable reference.
    #[must_use]
    pub fn is_local(&self) -> bool {
        matches!(self, Self::Local(_))
    }

    /// Returns `true` if this is an SSA variable reference.
    #[must_use]
    pub fn is_ssa_var(&self) -> bool {
        matches!(self, Self::SsaVar(_))
    }

    /// Returns `true` if this is a field reference.
    #[must_use]
    pub fn is_field(&self) -> bool {
        matches!(self, Self::Field(_))
    }

    /// Returns `true` if this is an array element reference.
    #[must_use]
    pub fn is_array_element(&self) -> bool {
        matches!(self, Self::ArrayElement { .. })
    }
}

/// Location in the SSA function where a variable is defined or used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Location {
    /// Block index.
    pub block: usize,
    /// Instruction index within the block.
    pub instruction: usize,
}

impl Location {
    /// Creates a new location.
    #[must_use]
    pub const fn new(block: usize, instruction: usize) -> Self {
        Self { block, instruction }
    }
}

/// Identified state variable with analysis metadata.
///
/// Captures where the state variable is defined and used to score and verify
/// CFF dispatcher candidates.
#[derive(Debug, Clone)]
pub struct StateVariable<T: Target> {
    /// The variable reference (local, SSA var, field, or array element).
    pub var: StateVarRef<T>,

    /// The SSA variable at the dispatcher that receives the state value,
    /// typically a phi node merging state values from predecessors.
    pub dispatcher_var: Option<SsaVarId>,

    /// Locations where the state variable is defined.
    pub def_sites: Vec<Location>,

    /// Locations where the state variable is used.
    pub use_sites: Vec<Location>,

    /// Confidence that this is a CFF state variable (0.0 - 1.0).
    pub confidence: f64,
}

impl<T: Target> StateVariable<T> {
    /// Creates a new state variable with the given reference.
    #[must_use]
    pub fn new(var: StateVarRef<T>) -> Self {
        Self {
            var,
            dispatcher_var: None,
            def_sites: Vec::new(),
            use_sites: Vec::new(),
            confidence: 0.0,
        }
    }

    /// Creates a state variable from a local index.
    #[must_use]
    pub fn from_local(local_index: u16) -> Self {
        Self::new(StateVarRef::Local(local_index))
    }

    /// Creates a state variable from an SSA variable.
    #[must_use]
    pub fn from_ssa_var(var: SsaVarId) -> Self {
        Self::new(StateVarRef::SsaVar(var))
    }

    /// Sets the dispatcher variable (the phi node at the dispatcher).
    #[must_use]
    pub fn with_dispatcher_var(mut self, var: SsaVarId) -> Self {
        self.dispatcher_var = Some(var);
        self
    }

    /// Adds a definition site if not already present.
    pub fn add_def_site(&mut self, location: Location) {
        if !self.def_sites.contains(&location) {
            self.def_sites.push(location);
        }
    }

    /// Adds a use site if not already present.
    pub fn add_use_site(&mut self, location: Location) {
        if !self.use_sites.contains(&location) {
            self.use_sites.push(location);
        }
    }

    /// Returns the number of definition sites.
    #[must_use]
    pub fn def_count(&self) -> usize {
        self.def_sites.len()
    }

    /// Returns the number of use sites.
    #[must_use]
    pub fn use_count(&self) -> usize {
        self.use_sites.len()
    }

    /// Checks whether this variable is defined in `block`.
    #[must_use]
    pub fn is_defined_in(&self, block: usize) -> bool {
        self.def_sites.iter().any(|loc| loc.block == block)
    }

    /// Checks whether this variable is used in `block`.
    #[must_use]
    pub fn is_used_in(&self, block: usize) -> bool {
        self.use_sites.iter().any(|loc| loc.block == block)
    }

    /// Returns all blocks where this variable is defined.
    #[must_use]
    pub fn def_blocks(&self) -> FxHashSet<usize> {
        self.def_sites.iter().map(|loc| loc.block).collect()
    }

    /// Returns all blocks where this variable is used.
    #[must_use]
    pub fn use_blocks(&self) -> FxHashSet<usize> {
        self.use_sites.iter().map(|loc| loc.block).collect()
    }
}

/// Analyzes an SSA function to identify the state variable for a dispatcher.
///
/// Traces `switch_var` backward through SSA definitions to find the phi node
/// receiving state values from case blocks, records its definition and use
/// sites, and computes its confidence score.
///
/// # Arguments
///
/// * `ssa` - The SSA function to analyze.
/// * `dispatcher_block` - Index of the dispatcher block.
/// * `switch_var` - The SSA variable switched on by the dispatcher.
///
/// # Returns
///
/// `Some(StateVariable)` when a phi-backed state variable is found, or `None`
/// otherwise.
pub fn identify_state_variable<T: Target>(
    ssa: &SsaFunction<T>,
    dispatcher_block: usize,
    switch_var: SsaVarId,
) -> Option<StateVariable<T>> {
    let block = ssa.block(dispatcher_block)?;

    // The switch may operate on a transformed value (such as
    // `rem.un(xor(state_phi, key), N)`), so trace backward to the phi carrying
    // the raw state.
    let phi_var = ssa.trace_to_phi(switch_var)?;

    let mut state_var = StateVariable::from_ssa_var(phi_var).with_dispatcher_var(phi_var);

    // Collect definition sites from the state phi's predecessors, deduplicating
    // in O(N log N) rather than linear scans over large dispatchers.
    let mut seen_defs: BTreeSet<Location> = BTreeSet::new();
    for phi in block.phi_nodes() {
        if phi.result() == phi_var {
            for operand in phi.operands() {
                let loc = Location::new(operand.predecessor(), 0);
                if seen_defs.insert(loc) {
                    state_var.def_sites.push(loc);
                }
            }
            break;
        }
    }

    state_var.add_use_site(Location::new(
        dispatcher_block,
        block.instruction_count().saturating_sub(1),
    ));

    state_var.confidence = compute_state_var_confidence(ssa, &state_var);
    Some(state_var)
}

/// Computes confidence score for a candidate state variable.
fn compute_state_var_confidence<T: Target>(
    ssa: &SsaFunction<T>,
    state_var: &StateVariable<T>,
) -> f64 {
    let mut score: f64 = 0.0;

    let def_count = state_var.def_count();
    if def_count >= 3 {
        score += 0.3;
    }
    if def_count >= 5 {
        score += 0.2;
    }

    if state_var.dispatcher_var.is_some() {
        score += 0.3;
    }

    if let Some(var_id) = state_var.var.as_ssa_var()
        && let Some(var) = ssa.variable(var_id)
    {
        let ty = var.var_type();
        if T::is_integer(ty) && !T::is_boolean(ty) {
            score += 0.2;
        }
    }

    score.min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::MockTarget;

    #[test]
    fn test_state_var_ref_local() {
        let var_ref: StateVarRef<MockTarget> = StateVarRef::local(5);
        assert_eq!(var_ref.as_local(), Some(5));
        assert!(var_ref.as_ssa_var().is_none());
        assert!(var_ref.is_local());
        assert!(!var_ref.is_array_element());
    }

    #[test]
    fn test_state_var_ref_ssa() {
        let var_id = SsaVarId::from_index(0);
        let var_ref: StateVarRef<MockTarget> = StateVarRef::ssa_var(var_id);
        assert_eq!(var_ref.as_ssa_var(), Some(var_id));
        assert!(var_ref.as_local().is_none());
        assert!(var_ref.is_ssa_var());
    }

    #[test]
    fn test_state_var_ref_field() {
        let var_ref: StateVarRef<MockTarget> = StateVarRef::field(42);
        assert!(var_ref.is_field());
        assert!(!var_ref.is_local());
    }

    #[test]
    fn test_state_var_ref_array_element() {
        let array_var = SsaVarId::from_index(0);
        let index_var = SsaVarId::from_index(1);
        let var_ref: StateVarRef<MockTarget> =
            StateVarRef::array_element(array_var, IndexPattern::Variable(index_var));

        assert!(var_ref.is_array_element());
        assert!(!var_ref.is_local());

        let (arr, pattern) = var_ref.as_array_element().unwrap();
        assert_eq!(arr, array_var);
        assert!(matches!(pattern, IndexPattern::Variable(v) if *v == index_var));
    }

    #[test]
    fn test_index_pattern_variants() {
        let var = SsaVarId::from_index(0);

        let pattern1 = IndexPattern::Variable(var);
        assert!(matches!(pattern1, IndexPattern::Variable(_)));

        let pattern2 = IndexPattern::Constant(42);
        assert!(matches!(pattern2, IndexPattern::Constant(42)));

        let pattern3 = IndexPattern::Computed {
            base: var,
            operation: "xor 0x1234".to_string(),
        };
        assert!(matches!(pattern3, IndexPattern::Computed { .. }));
    }

    #[test]
    fn test_state_variable_def_use() {
        let mut state_var: StateVariable<MockTarget> = StateVariable::from_local(0);

        state_var.add_def_site(Location::new(1, 5));
        state_var.add_def_site(Location::new(2, 3));
        state_var.add_use_site(Location::new(0, 10));

        assert_eq!(state_var.def_count(), 2);
        assert_eq!(state_var.use_count(), 1);
        assert!(state_var.is_defined_in(1));
        assert!(state_var.is_defined_in(2));
        assert!(!state_var.is_defined_in(0));
        assert!(state_var.is_used_in(0));
    }

    #[test]
    fn test_state_variable_blocks() {
        let mut state_var: StateVariable<MockTarget> = StateVariable::from_local(0);

        state_var.add_def_site(Location::new(1, 0));
        state_var.add_def_site(Location::new(2, 0));
        state_var.add_def_site(Location::new(1, 5));

        let def_blocks = state_var.def_blocks();
        assert_eq!(def_blocks.len(), 2);
        assert!(def_blocks.contains(&1));
        assert!(def_blocks.contains(&2));
    }

    #[test]
    fn test_location() {
        let loc = Location::new(5, 10);
        assert_eq!(loc.block, 5);
        assert_eq!(loc.instruction, 10);
    }
}

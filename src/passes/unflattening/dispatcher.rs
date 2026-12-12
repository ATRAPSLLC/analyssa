//! Dispatcher analysis for control-flow flattening (CFF) patterns.
//!
//! The dispatcher is the central control point in flattened code that routes
//! execution to different case blocks based on the state variable value.
//!
//! # Dispatcher Types
//!
//! - **Switch-based**: Uses an [`SsaOp::Switch`] with optional state transform
//!   over dense, biased-dense, or sparse case tables ([`SwitchCases`]).
//! - **If-else chain**: Uses cascading `if (state == X)` comparisons.
//! - **Computed jump**: Uses indirect branching through a jump table.

use std::collections::BTreeSet;

use crate::{
    ir::{
        function::SsaFunction,
        instruction::InstrId,
        ops::{SsaOp, SwitchCases},
        variable::SsaVarId,
        varstore::VarSet,
    },
    target::Target,
};

/// Maximum copy-chain hops followed while inspecting a switch transform.
const MAX_TRANSFORM_DEPTH: usize = 16;

/// A detected CFF dispatcher with all its metadata.
///
/// Primary output of dispatcher detection, carrying everything needed to locate
/// the dispatcher after intervening passes and resolve its edges.
#[derive(Debug, Clone)]
pub struct Dispatcher {
    /// Block index containing the dispatcher switch or branch.
    pub block: usize,
    /// The SSA variable used in the switch instruction.
    pub switch_var: SsaVarId,
    /// Case block targets keyed by transformed state value.
    pub cases: SwitchCases,
    /// Default or exit block.
    pub default: usize,
    /// State variable phi at the dispatcher, if identified.
    pub state_phi: Option<SsaVarId>,
    /// Transform applied to state before dispatch.
    pub transform: StateTransform,
    /// Detection confidence score (0.0 - 1.0).
    pub confidence: f64,
    /// Initial state value from the entry block, if detected.
    ///
    /// Optimization passes may fold or remove the entry assignment that set
    /// this value, so it is captured during detection while the SSA is intact.
    pub initial_state: Option<i64>,
    /// Identity of the switch instruction this dispatcher was detected on.
    ///
    /// Detection can run in an earlier phase than reconstruction, and
    /// intervening passes (pruning, block merging, reconstruction) renumber
    /// blocks. [`Self::block`] is a position that expires, while an
    /// [`InstrId`] names the same instruction wherever it lands. `None` falls
    /// back to the recorded block index.
    pub switch_instr: Option<InstrId>,
}

impl Dispatcher {
    /// Creates a new dispatcher with the given parameters.
    #[must_use]
    pub fn new(block: usize, switch_var: SsaVarId, cases: SwitchCases, default: usize) -> Self {
        Self {
            block,
            switch_var,
            cases,
            default,
            state_phi: None,
            transform: StateTransform::Identity,
            confidence: 0.0,
            initial_state: None,
            switch_instr: None,
        }
    }

    /// Records which instruction the dispatcher switch is.
    ///
    /// # Arguments
    ///
    /// * `id` - Identity of the switch instruction.
    #[must_use]
    pub fn with_switch_instr(mut self, id: InstrId) -> Self {
        self.switch_instr = Some(id);
        self
    }

    /// Sets the state phi variable.
    ///
    /// # Arguments
    ///
    /// * `phi` - The phi node carrying the raw state value before encoding.
    #[must_use]
    pub fn with_state_phi(mut self, phi: SsaVarId) -> Self {
        self.state_phi = Some(phi);
        self
    }

    /// Sets the initial state value.
    #[must_use]
    pub fn with_initial_state(mut self, state: i64) -> Self {
        self.initial_state = Some(state);
        self
    }

    /// Sets the state transform.
    #[must_use]
    pub fn with_transform(mut self, transform: StateTransform) -> Self {
        self.transform = transform;
        self
    }

    /// Sets the confidence score (0.0 - 1.0).
    #[must_use]
    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Returns the number of case entries in the switch table.
    #[must_use]
    pub fn case_count(&self) -> usize {
        self.cases.len()
    }

    /// Returns all unique target blocks (cases plus default), preserving first
    /// occurrence order.
    #[must_use]
    pub fn all_targets(&self) -> Vec<usize> {
        dedup_targets(self.cases.targets().chain(std::iter::once(self.default)))
    }

    /// Returns the target block for a given 32-bit state value.
    #[must_use]
    pub fn target_for_state(&self, state: i32) -> usize {
        let transformed = self.transform.apply(state);
        self.cases
            .select(u128::from(transformed.cast_unsigned()), 32)
            .unwrap_or(self.default)
    }

    /// Re-reads the dispatcher out of the current SSA.
    ///
    /// Detection can run in an earlier phase than reconstruction, and
    /// intervening pruning, block merging, and SSA reconstruction renumber
    /// blocks and mint fresh `SsaVarId`s. Only the switch's [`InstrId`]
    /// survives those passes, so every block index, case target, and variable
    /// ID is read fresh off the switch instruction it identifies.
    ///
    /// # Arguments
    ///
    /// * `ssa` - The current state of the function.
    ///
    /// # Returns
    ///
    /// `None` when the switch is no longer present, such as when an earlier
    /// pass has already folded the dispatch away.
    #[must_use]
    pub fn refresh<T: Target>(&self, ssa: &SsaFunction<T>) -> Option<Self> {
        let (block_idx, instr_idx) = self.locate(ssa)?;
        let SsaOp::Switch {
            value,
            cases,
            default,
        } = ssa.block(block_idx)?.instructions().get(instr_idx)?.op()
        else {
            return None;
        };

        let mut refreshed = Self::new(block_idx, *value, cases.clone(), *default);
        if let Some(id) = self.switch_instr {
            refreshed = refreshed.with_switch_instr(id);
        }
        if let Some(phi) = ssa.trace_to_phi(*value) {
            refreshed = refreshed.with_state_phi(phi);
        }
        refreshed = refreshed
            .with_transform(self.transform.clone())
            .with_confidence(self.confidence);
        if let Some(state) = self.initial_state {
            refreshed = refreshed.with_initial_state(state);
        }

        Some(refreshed)
    }

    /// Locates the dispatcher switch in `ssa`.
    ///
    /// Uses [`Self::switch_instr`] when recorded, falling back to the switch
    /// terminator in [`Self::block`].
    fn locate<T: Target>(&self, ssa: &SsaFunction<T>) -> Option<(usize, usize)> {
        if let Some(id) = self.switch_instr {
            return ssa.locate_instruction(id);
        }
        let block = ssa.block(self.block)?;
        let instr_idx = block
            .instructions()
            .iter()
            .rposition(|instr| matches!(instr.op(), SsaOp::Switch { .. }))?;
        Some((self.block, instr_idx))
    }

    /// Converts to [`DispatcherInfo`].
    #[must_use]
    pub fn to_info(&self) -> DispatcherInfo {
        DispatcherInfo::Switch {
            block: self.block,
            switch_var: self.switch_var,
            cases: self.cases.clone(),
            default: self.default,
            transform: self.transform.clone(),
        }
    }
}

/// Transformation applied to state before dispatch.
///
/// Common transforms include:
///
/// - `(state ^ key) % N` (XOR then unsigned modulo)
/// - `state % N` (unsigned modulo)
/// - `state & mask` (bitwise AND)
/// - `state >> shift` (logical right shift)
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum StateTransform {
    /// No transformation - state used directly.
    #[default]
    Identity,

    /// Unsigned modulo operation: `(state as u32) % divisor`.
    Modulo(u32),

    /// XOR followed by unsigned modulo: `((state ^ xor_key) as u32) % divisor`.
    XorModulo {
        /// The XOR key applied before modulo.
        xor_key: i32,
        /// The modulo divisor.
        divisor: u32,
    },

    /// Bitwise AND: `state & mask`.
    And(u32),

    /// Logical right shift: `(state as u32) >> amount`.
    Shr(u32),
}

impl StateTransform {
    /// Applies this transform to a 32-bit state value.
    #[must_use]
    pub fn apply(&self, state: i32) -> i32 {
        match self {
            Self::Identity => state,
            Self::Modulo(n) => {
                let u_state = state.cast_unsigned();
                u_state.checked_rem(*n).unwrap_or(0).cast_signed()
            }
            Self::XorModulo { xor_key, divisor } => {
                let xored = state ^ xor_key;
                let u_xored = xored.cast_unsigned();
                u_xored.checked_rem(*divisor).unwrap_or(0).cast_signed()
            }
            Self::And(mask) => state & (*mask).cast_signed(),
            Self::Shr(amount) => {
                let u_state = state.cast_unsigned();
                u_state.checked_shr(*amount).unwrap_or(0).cast_signed()
            }
        }
    }

    /// Returns the divisor for modulo transforms (including [`Self::XorModulo`]).
    #[must_use]
    pub fn modulo_divisor(&self) -> Option<u32> {
        match self {
            Self::Modulo(n) => Some(*n),
            Self::XorModulo { divisor, .. } => Some(*divisor),
            _ => None,
        }
    }

    /// Returns the XOR key if this is [`Self::XorModulo`].
    #[must_use]
    pub fn xor_key(&self) -> Option<i32> {
        match self {
            Self::XorModulo { xor_key, .. } => Some(*xor_key),
            _ => None,
        }
    }

    /// Returns `true` if this is [`Self::Identity`].
    #[must_use]
    pub fn is_identity(&self) -> bool {
        matches!(self, Self::Identity)
    }

    /// Returns `true` if this is [`Self::XorModulo`].
    #[must_use]
    pub fn is_xor_modulo(&self) -> bool {
        matches!(self, Self::XorModulo { .. })
    }
}

/// Information about a detected dispatcher.
#[derive(Debug, Clone)]
pub enum DispatcherInfo {
    /// Switch-based dispatcher using [`SsaOp::Switch`].
    Switch {
        /// Block containing the switch instruction.
        block: usize,
        /// Variable used in the switch (after any transform).
        switch_var: SsaVarId,
        /// Case table mapping selector keys to target blocks.
        cases: SwitchCases,
        /// Default target when no case key matches.
        default: usize,
        /// Transform applied to state before switch.
        transform: StateTransform,
    },

    /// If-else chain dispatcher comparing state against constants in sequence.
    IfElseChain {
        /// Head block (first comparison).
        head_block: usize,
        /// State variable being compared.
        state_var: SsaVarId,
        /// Comparisons in order: `(compare_value, target_block)`.
        comparisons: Vec<(i32, usize)>,
        /// Default target when no comparison matches.
        default: Option<usize>,
    },

    /// Computed jump dispatcher (indirect branching through a jump table).
    ComputedJump {
        /// Block containing the indirect jump.
        block: usize,
        /// Variable holding the computed jump target.
        target_var: SsaVarId,
        /// Known jump table entries mapping index to target block.
        jump_table: Vec<usize>,
        /// Base address used in jump computation, if known.
        base_address: Option<u64>,
    },
}

impl DispatcherInfo {
    /// Returns the dispatcher block index.
    #[must_use]
    pub fn block(&self) -> usize {
        match self {
            Self::Switch { block, .. } | Self::ComputedJump { block, .. } => *block,
            Self::IfElseChain { head_block, .. } => *head_block,
        }
    }

    /// Returns the number of cases (excluding default).
    #[must_use]
    pub fn case_count(&self) -> usize {
        match self {
            Self::Switch { cases, .. } => cases.len(),
            Self::IfElseChain { comparisons, .. } => comparisons.len(),
            Self::ComputedJump { jump_table, .. } => jump_table.len(),
        }
    }

    /// Returns the target block for a given 32-bit case value.
    #[must_use]
    pub fn target_for_case(&self, case_value: i32) -> Option<usize> {
        match self {
            Self::Switch {
                cases,
                default,
                transform,
                ..
            } => {
                let transformed = transform.apply(case_value);
                Some(
                    cases
                        .select(u128::from(transformed.cast_unsigned()), 32)
                        .unwrap_or(*default),
                )
            }
            Self::IfElseChain {
                comparisons,
                default,
                ..
            } => {
                for (cmp_val, target) in comparisons {
                    if *cmp_val == case_value {
                        return Some(*target);
                    }
                }
                *default
            }
            Self::ComputedJump { jump_table, .. } => {
                let index = usize::try_from(case_value).ok()?;
                jump_table.get(index).copied()
            }
        }
    }

    /// Returns all unique possible target blocks, preserving first occurrence
    /// order.
    #[must_use]
    pub fn all_targets(&self) -> Vec<usize> {
        match self {
            Self::Switch { cases, default, .. } => {
                dedup_targets(cases.targets().chain(std::iter::once(*default)))
            }
            Self::IfElseChain {
                comparisons,
                default,
                ..
            } => dedup_targets(
                comparisons
                    .iter()
                    .map(|(_, target)| *target)
                    .chain(*default),
            ),
            Self::ComputedJump { jump_table, .. } => dedup_targets(jump_table.iter().copied()),
        }
    }

    /// Returns the state transform applied before dispatch.
    #[must_use]
    pub fn transform(&self) -> StateTransform {
        match self {
            Self::Switch { transform, .. } => transform.clone(),
            Self::IfElseChain { .. } | Self::ComputedJump { .. } => StateTransform::Identity,
        }
    }

    /// Returns the variable used for dispatch decisions.
    #[must_use]
    pub fn dispatch_var(&self) -> SsaVarId {
        match self {
            Self::Switch { switch_var, .. } => *switch_var,
            Self::IfElseChain { state_var, .. } => *state_var,
            Self::ComputedJump { target_var, .. } => *target_var,
        }
    }

    /// Returns `true` if this is a computed jump dispatcher.
    #[must_use]
    pub fn is_computed_jump(&self) -> bool {
        matches!(self, Self::ComputedJump { .. })
    }

    /// Returns the base address for computed jump dispatchers.
    #[must_use]
    pub fn base_address(&self) -> Option<u64> {
        match self {
            Self::ComputedJump { base_address, .. } => *base_address,
            _ => None,
        }
    }
}

/// Deduplicates target block indices while preserving their first-seen order.
fn dedup_targets(targets: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut result = Vec::new();
    for target in targets {
        if seen.insert(target) {
            result.push(target);
        }
    }
    result
}

/// Analyzes `block_idx` to determine whether it is a switch-based dispatcher.
///
/// Matches any block ending in [`SsaOp::Switch`] (dense, biased-dense, or
/// sparse/keyed) and inspects the switch operand's definition for a state
/// transform.
///
/// # Arguments
///
/// * `ssa` - The SSA function containing the block.
/// * `block_idx` - Index of the block to analyze.
///
/// # Returns
///
/// `Some(DispatcherInfo::Switch { .. })` when `block_idx` terminates in a
/// switch, or `None` otherwise.
pub fn analyze_switch_dispatcher<T: Target>(
    ssa: &SsaFunction<T>,
    block_idx: usize,
) -> Option<DispatcherInfo> {
    let block = ssa.block(block_idx)?;
    let SsaOp::Switch {
        value,
        cases,
        default,
    } = block.control_terminator()?
    else {
        return None;
    };

    let switch_var = *value;
    let transform = analyze_switch_transform(ssa, switch_var);

    Some(DispatcherInfo::Switch {
        block: block_idx,
        switch_var,
        cases: cases.clone(),
        default: *default,
        transform,
    })
}

/// Follows a bounded chain of [`SsaOp::Copy`] instructions to the underlying
/// variable, guarding against cycles in malformed IR.
fn peel_copies<T: Target>(ssa: &SsaFunction<T>, mut var: SsaVarId) -> SsaVarId {
    let mut visited = VarSet::new(ssa.var_id_bound());
    for _ in 0..MAX_TRANSFORM_DEPTH {
        if !visited.insert(var) {
            break;
        }
        match ssa.get_definition(var) {
            Some(SsaOp::Copy { src, .. }) => var = *src,
            _ => break,
        }
    }
    var
}

/// Returns the constant `i32` defining `var` (peeling copies), if any.
fn const_i32<T: Target>(ssa: &SsaFunction<T>, var: SsaVarId) -> Option<i32> {
    let root = peel_copies(ssa, var);
    match ssa.get_definition(root) {
        Some(SsaOp::Const { value, .. }) => value.as_i32(),
        _ => None,
    }
}

/// Analyzes the definition of a switch variable to classify its state
/// transform.
fn analyze_switch_transform<T: Target>(
    ssa: &SsaFunction<T>,
    switch_var: SsaVarId,
) -> StateTransform {
    let root = peel_copies(ssa, switch_var);
    let Some(def) = ssa.get_definition(root) else {
        return StateTransform::Identity;
    };

    match def {
        SsaOp::Rem {
            left,
            right,
            unsigned: true,
            ..
        } => {
            let Some(divisor) = const_i32(ssa, *right) else {
                return StateTransform::Identity;
            };
            if divisor <= 0 {
                return StateTransform::Identity;
            }
            let divisor = divisor.cast_unsigned();
            if let Some(xor_key) = find_xor_key(ssa, *left) {
                return StateTransform::XorModulo { xor_key, divisor };
            }
            StateTransform::Modulo(divisor)
        }

        SsaOp::And { left, right, .. } => {
            if let Some(mask) = const_i32(ssa, *right).or_else(|| const_i32(ssa, *left)) {
                return StateTransform::And(mask.cast_unsigned());
            }
            StateTransform::Identity
        }

        SsaOp::Shr { amount, .. } => {
            if let Some(shift) = const_i32(ssa, *amount)
                && shift >= 0
            {
                return StateTransform::Shr(shift.cast_unsigned());
            }
            StateTransform::Identity
        }

        _ => StateTransform::Identity,
    }
}

/// Finds the XOR key constant if `var` (peeling copies) is defined by an XOR
/// with a constant operand.
fn find_xor_key<T: Target>(ssa: &SsaFunction<T>, var: SsaVarId) -> Option<i32> {
    let root = peel_copies(ssa, var);
    let SsaOp::Xor { left, right, .. } = ssa.get_definition(root)? else {
        return None;
    };
    const_i32(ssa, *right).or_else(|| const_i32(ssa, *left))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_state_transform_identity() {
        let transform = StateTransform::Identity;
        assert_eq!(transform.apply(42), 42);
        assert_eq!(transform.apply(-5), -5);
        assert!(transform.is_identity());
    }

    #[test]
    fn test_state_transform_modulo() {
        let transform = StateTransform::Modulo(7);
        assert_eq!(transform.apply(10), 3);
        assert_eq!(transform.apply(7), 0);
        assert_eq!(transform.apply(0), 0);
        assert_eq!(transform.modulo_divisor(), Some(7));
        assert!(!transform.is_identity());
    }

    #[test]
    fn test_state_transform_and() {
        let transform = StateTransform::And(0xFF);
        assert_eq!(transform.apply(0x1234_5678_u32.cast_signed()), 0x78);
        assert_eq!(transform.apply(255), 255);
    }

    #[test]
    fn test_state_transform_shr() {
        let transform = StateTransform::Shr(8);
        assert_eq!(transform.apply(0x1234), 0x12);
        assert_eq!(StateTransform::Shr(64).apply(0x1234), 0);
    }

    #[test]
    fn test_state_transform_xor_modulo() {
        let transform = StateTransform::XorModulo {
            xor_key: -576_502_913_i32,
            divisor: 7,
        };

        assert!(!transform.is_identity());
        assert!(transform.is_xor_modulo());
        assert_eq!(transform.modulo_divisor(), Some(7));
        assert_eq!(transform.xor_key(), Some(-576_502_913_i32));

        let state = -781_784_372_i32;
        let xored = state ^ -576_502_913_i32;
        let expected = (xored.cast_unsigned() % 7).cast_signed();
        assert_eq!(transform.apply(state), expected);
    }

    #[test]
    fn test_dispatcher_info_switch() {
        let dispatcher = DispatcherInfo::Switch {
            block: 0,
            switch_var: SsaVarId::from_index(0),
            cases: SwitchCases::dense(vec![1, 2, 3, 4, 5]),
            default: 6,
            transform: StateTransform::Modulo(5),
        };

        assert_eq!(dispatcher.block(), 0);
        assert_eq!(dispatcher.case_count(), 5);
        assert_eq!(dispatcher.target_for_case(0), Some(1));
        assert_eq!(dispatcher.target_for_case(1), Some(2));
        assert_eq!(dispatcher.target_for_case(5), Some(1));
        assert_eq!(dispatcher.target_for_case(7), Some(3));
    }

    #[test]
    fn test_dispatcher_info_sparse_switch() {
        let cases = SwitchCases::keyed(vec![(10, 1), (42, 2), (-5, 3)]).unwrap();
        let dispatcher = DispatcherInfo::Switch {
            block: 0,
            switch_var: SsaVarId::from_index(0),
            cases,
            default: 4,
            transform: StateTransform::Identity,
        };

        assert_eq!(dispatcher.case_count(), 3);
        assert_eq!(dispatcher.target_for_case(10), Some(1));
        assert_eq!(dispatcher.target_for_case(42), Some(2));
        assert_eq!(dispatcher.target_for_case(-5), Some(3));
        assert_eq!(dispatcher.target_for_case(99), Some(4));
    }

    #[test]
    fn test_dispatcher_info_switch_with_xor_modulo() {
        let dispatcher = DispatcherInfo::Switch {
            block: 1,
            switch_var: SsaVarId::from_index(0),
            cases: SwitchCases::dense(vec![2, 3, 4, 5, 6, 7, 8]),
            default: 9,
            transform: StateTransform::XorModulo {
                xor_key: -576_502_913_i32,
                divisor: 7,
            },
        };

        assert_eq!(dispatcher.case_count(), 7);
        let state = -781_784_372_i32;
        let xored = state ^ -576_502_913_i32;
        let expected_case_idx = (xored.cast_unsigned() % 7) as usize;
        assert_eq!(
            dispatcher.target_for_case(state),
            Some(dispatcher.all_targets()[expected_case_idx])
        );
    }

    #[test]
    fn test_dispatcher_info_if_else() {
        let dispatcher = DispatcherInfo::IfElseChain {
            head_block: 0,
            state_var: SsaVarId::from_index(0),
            comparisons: vec![(10, 1), (20, 2), (30, 3)],
            default: Some(4),
        };

        assert_eq!(dispatcher.block(), 0);
        assert_eq!(dispatcher.case_count(), 3);
        assert_eq!(dispatcher.target_for_case(10), Some(1));
        assert_eq!(dispatcher.target_for_case(20), Some(2));
        assert_eq!(dispatcher.target_for_case(99), Some(4));
    }

    #[test]
    fn test_dispatcher_all_targets_deduplicates() {
        let dispatcher = DispatcherInfo::Switch {
            block: 0,
            switch_var: SsaVarId::from_index(0),
            cases: SwitchCases::dense(vec![1, 2, 2, 3]),
            default: 4,
            transform: StateTransform::Identity,
        };

        assert_eq!(dispatcher.all_targets(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_dispatcher_info_computed_jump() {
        let dispatcher = DispatcherInfo::ComputedJump {
            block: 5,
            target_var: SsaVarId::from_index(0),
            jump_table: vec![10, 20, 30, 40],
            base_address: Some(0x1000),
        };

        assert_eq!(dispatcher.block(), 5);
        assert_eq!(dispatcher.case_count(), 4);
        assert!(dispatcher.is_computed_jump());
        assert_eq!(dispatcher.base_address(), Some(0x1000));
        assert_eq!(dispatcher.target_for_case(0), Some(10));
        assert_eq!(dispatcher.target_for_case(1), Some(20));
        assert_eq!(dispatcher.target_for_case(3), Some(40));
        assert_eq!(dispatcher.target_for_case(4), None);
        assert_eq!(dispatcher.target_for_case(-1), None);
        assert_eq!(dispatcher.all_targets(), vec![10, 20, 30, 40]);
    }
}

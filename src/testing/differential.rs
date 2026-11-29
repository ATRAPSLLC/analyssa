//! Differential runs: one function executed on concrete inputs before and
//! after a rewrite, and what the two runs did compared.
//!
//! A pass that rewrites a function must leave what the function does as it
//! was: the values it returns, the calls it makes with their arguments, and
//! the memory it leaves. A test that checks only the shape of the result
//! (an operation appeared, a block went away) passes a rewrite that is valid
//! SSA and computes something else. [`Differential`] runs both versions on a
//! spread of inputs and compares what they did.
//!
//! The operation semantics are [`SsaEvaluator`]'s, the one scalar kernel every
//! fold goes through. Memory and calls are this module's: a byte-addressed
//! memory whose unwritten bytes read a fixed pattern of their address, fields
//! and static fields read a fixed pattern of their name, and a call returns a
//! fixed pattern of its callee and arguments. Every run of the same function
//! on the same inputs therefore does the same thing, and two functions that
//! read the same inputs see the same world.
//!
//! A run the evaluator cannot decide (an operation it does not model, an input
//! that is not concrete) is **undecided**, and an undecided pair is not
//! compared. [`Verdict::decided`] counts the pairs that were, so a test can
//! assert it compared something.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use crate::{
    PointerSize,
    analysis::{
        Machine,
        consts::Destination,
        evaluator::{ControlFlow, EvaluatorConfig, SsaEvaluator},
    },
    ir::{
        evaluation::Evaluation,
        function::SsaFunction,
        ops::{CallData, SsaOp},
        value::ConstValue,
        variable::SsaVarId,
    },
    target::Target,
};

/// The integer values every input takes in turn: the edges of each width and
/// a few ordinary values, so a rewrite that is right only for small or only
/// for positive values is seen.
const SPREAD: [i64; 12] = [
    0,
    1,
    -1,
    2,
    3,
    7,
    0x80,
    0x7fff_ffff,
    -0x8000_0000,
    0x1_0000,
    i64::MAX,
    i64::MIN,
];

/// The blocks one run may enter before it is taken to diverge.
const STEPS: usize = 4096;

/// What one value is, as two runs compare it: an integer's bits at its width,
/// or any other constant as it prints.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Datum {
    /// An integer (or a boolean) as its bits and width.
    Bits {
        /// The value's bits, zero above its width.
        bits: u128,
        /// Its width in bits.
        width: u32,
    },
    /// A constant with no integer reading (a float, a vector, a symbol).
    Other(String),
}

impl Datum {
    /// The datum of a constant.
    fn of<T: Target>(value: &ConstValue<T>, ptr_size: PointerSize) -> Self {
        match value.conversion_integer_pattern(ptr_size) {
            Some((bits, width)) => Self::Bits { bits, width },
            None => Self::Other(format!("{value:?}")),
        }
    }

    /// The datum's bits, where it has an integer reading.
    fn bits(&self) -> Option<u128> {
        match self {
            Self::Bits { bits, .. } => Some(*bits),
            Self::Other(_) => None,
        }
    }
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The function returned these values: the returned value, then each value
    /// handed back beside it, then the processor state it returns.
    Returned(Vec<Option<Datum>>),
    /// An operation raised this fault.
    Trapped(String),
    /// The run entered more blocks than one run may (4096).
    Diverged,
    /// The run reached something it cannot decide: this names it.
    Undecided(String),
}

impl Outcome {
    /// Whether the run says what the function does.
    #[must_use]
    pub fn is_decided(&self) -> bool {
        !matches!(self, Self::Undecided(_))
    }
}

/// A call one run made: whom it called, with what, and the memory written up
/// to it (which the callee may read).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSeen {
    /// The callee, as it prints.
    pub callee: String,
    /// The arguments' values.
    pub args: Vec<Datum>,
    /// The memory the run had written when it called.
    pub memory: Memory,
}

/// The memory a run wrote: bytes at addresses, and fields.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Memory {
    /// Bytes written, by address.
    bytes: BTreeMap<u64, u8>,
    /// Fields written: the object (none for a static field), the field as it
    /// prints, and the value.
    fields: BTreeMap<(Option<Datum>, String), Datum>,
}

impl Memory {
    /// The byte at `address`: what was written there, or the pattern of the
    /// address.
    fn byte(&self, address: u64) -> u8 {
        self.bytes
            .get(&address)
            .copied()
            .unwrap_or_else(|| mix(address).to_le_bytes()[0])
    }

    /// Reads `width` bits at `address`, little end first.
    fn read(&self, address: u64, width: u32) -> u128 {
        let count = width.div_ceil(8);
        (0..count).rev().fold(0u128, |value, offset| {
            (value << 8) | u128::from(self.byte(address.wrapping_add(u64::from(offset))))
        })
    }

    /// Writes the low `width` bits of `bits` at `address`, little end first.
    fn write(&mut self, address: u64, width: u32, bits: u128) {
        let bytes = bits.to_le_bytes();
        for (offset, byte) in bytes.iter().take(width.div_ceil(8) as usize).enumerate() {
            self.bytes
                .insert(address.wrapping_add(offset as u64), *byte);
        }
    }

    /// The value of a field: what was written to it, or the pattern of its
    /// name and object.
    fn field(&self, key: &(Option<Datum>, String)) -> u128 {
        match self.fields.get(key) {
            Some(datum) => datum
                .bits()
                .unwrap_or_else(|| u128::from(mix_text(&format!("{datum:?}")))),
            None => u128::from(mix_text(&format!("{key:?}"))),
        }
    }
}

/// What one run of a function did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation {
    /// How it ended.
    pub outcome: Outcome,
    /// The calls it made, in order.
    pub calls: Vec<CallSeen>,
    /// The memory it left.
    pub memory: Memory,
}

/// The inputs of one run: a value per input of the function, chosen from
/// the spread of edge and ordinary values by the input's name and the row, so
/// two versions of a function
/// read the same values for the same inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inputs {
    /// Which row of the spread this run takes.
    row: usize,
}

impl Inputs {
    /// The rows [`Differential::compare`] runs: each input takes every value of
    /// the spread once, and the inputs of one row mostly differ.
    pub const ROWS: usize = SPREAD.len() * 2;

    /// The `row`th inputs.
    #[must_use]
    pub const fn row(row: usize) -> Self {
        Self { row }
    }

    /// The value the input named `name` takes.
    fn value(self, name: &str) -> i64 {
        let key = mix_text(name);
        let index = if self.row < SPREAD.len() {
            (self.row as u64).wrapping_add(key)
        } else {
            mix(key.wrapping_mul(self.row as u64))
        };
        let len = SPREAD.len() as u64;
        SPREAD
            .get(index.checked_rem(len).unwrap_or_default() as usize)
            .copied()
            .unwrap_or_default()
    }
}

/// One run of a function in progress.
struct Run<'a, T: Target> {
    /// The function.
    ssa: &'a SsaFunction<T>,
    /// The machine the values are computed on.
    machine: Machine,
    /// The evaluator holding the values.
    evaluator: SsaEvaluator<'a, T>,
    /// The memory written so far.
    memory: Memory,
    /// The calls made so far.
    calls: Vec<CallSeen>,
}

impl<'a, T: Target> Run<'a, T> {
    /// A run of `ssa` on `inputs`: every value the function reads and nothing
    /// in it defines is an input.
    fn new(ssa: &'a SsaFunction<T>, machine: Machine, inputs: Inputs) -> Self {
        let mut evaluator = SsaEvaluator::new(ssa, machine).with_config(
            EvaluatorConfig::new()
                .with_path_tracking()
                .with_strict_phi(),
        );
        let mut defined = BTreeSet::new();
        let mut read = BTreeSet::new();
        for block in ssa.blocks() {
            for phi in block.phi_nodes() {
                defined.insert(phi.result());
                read.extend(phi.operands().iter().map(|operand| operand.value()));
            }
            for instruction in block.instructions() {
                defined.extend(instruction.op().defs());
                read.extend(instruction.uses());
            }
        }
        for value in read.difference(&defined) {
            let Some(variable) = ssa.variable(*value) else {
                continue;
            };
            let name = format!("{:?}#{}", variable.origin(), variable.version());
            if let Some(literal) = machine.normalize_literal(
                ConstValue::I64(inputs.value(&name)),
                Destination::of(ssa, *value),
            ) {
                evaluator.set_concrete(*value, literal);
            }
        }
        Self {
            ssa,
            machine,
            evaluator,
            memory: Memory::default(),
            calls: Vec::new(),
        }
    }

    /// The datum `value` holds, where it is concrete.
    fn datum(&self, value: SsaVarId) -> Option<Datum> {
        self.evaluator
            .get_concrete(value)
            .map(|constant| Datum::of(constant, self.machine.ptr_size))
    }

    /// The address `value` holds, where it is a concrete integer.
    fn address(&self, value: SsaVarId) -> Option<u64> {
        self.datum(value)?.bits().map(|bits| bits as u64)
    }

    /// Defines `dest` as the integer `bits`, read at its declared width.
    fn define(&mut self, dest: SsaVarId, bits: u128) -> Option<()> {
        let literal = ConstValue::U64(bits as u64);
        let value = self
            .machine
            .normalize_literal(literal, Destination::of(self.ssa, dest))?;
        self.evaluator.set_concrete(dest, value);
        Some(())
    }

    /// The width in bits of values of `ty`, where it has one.
    fn width(ty: &T::Type) -> Option<u32> {
        T::bit_width(ty).filter(|bits| (1..=128).contains(bits))
    }

    /// Runs one operation this module models itself (memory and calls):
    /// `None` when it is not one, `Some(Err)` when it is one the run cannot
    /// decide.
    fn modelled(&mut self, op: &SsaOp<T>) -> Option<Result<(), String>> {
        let undecided = |what: &str| Some(Err(format!("{what}: {op:?}")));
        match op {
            SsaOp::LoadIndirect {
                dest,
                addr,
                value_type,
                ..
            } => {
                let (Some(address), Some(width)) = (self.address(*addr), Self::width(value_type))
                else {
                    return undecided("load");
                };
                let bits = self.memory.read(address, width);
                Some(
                    self.define(*dest, bits)
                        .ok_or_else(|| format!("load: {op:?}")),
                )
            }
            SsaOp::StoreIndirect {
                addr,
                value,
                value_type,
                ..
            } => {
                let (Some(address), Some(width), Some(bits)) = (
                    self.address(*addr),
                    Self::width(value_type),
                    self.datum(*value).and_then(|datum| datum.bits()),
                ) else {
                    return undecided("store");
                };
                self.memory.write(address, width, bits);
                Some(Ok(()))
            }
            SsaOp::LoadField {
                dest,
                object,
                field,
                ..
            } => {
                let Some(object) = self.datum(*object) else {
                    return undecided("field load");
                };
                let bits = self.memory.field(&(Some(object), format!("{field:?}")));
                Some(
                    self.define(*dest, bits)
                        .ok_or_else(|| format!("field load: {op:?}")),
                )
            }
            SsaOp::LoadStaticField { dest, field, .. } => {
                let bits = self.memory.field(&(None, format!("{field:?}")));
                Some(
                    self.define(*dest, bits)
                        .ok_or_else(|| format!("field load: {op:?}")),
                )
            }
            SsaOp::StoreField {
                object,
                field,
                value,
                ..
            } => {
                let (Some(object), Some(value)) = (self.datum(*object), self.datum(*value)) else {
                    return undecided("field store");
                };
                self.memory
                    .fields
                    .insert((Some(object), format!("{field:?}")), value);
                Some(Ok(()))
            }
            SsaOp::StoreStaticField { field, value, .. } => {
                let Some(value) = self.datum(*value) else {
                    return undecided("field store");
                };
                self.memory
                    .fields
                    .insert((None, format!("{field:?}")), value);
                Some(Ok(()))
            }
            SsaOp::Call(call) => Some(self.call(call).ok_or_else(|| format!("call: {op:?}"))),
            _ => None,
        }
    }

    /// Makes the call `call`: records it, and defines what it returns as the
    /// pattern of its callee and arguments.
    fn call(&mut self, call: &CallData<T>) -> Option<()> {
        if !call.results.is_empty() || call.tail {
            return None;
        }
        let args = call
            .args
            .iter()
            .map(|arg| self.datum(*arg))
            .collect::<Option<Vec<_>>>()?;
        let callee = format!("{:?}", call.callee);
        let returned = mix_text(&format!("{callee}{args:?}"));
        self.calls.push(CallSeen {
            callee,
            args,
            memory: self.memory.clone(),
        });
        if let Some(dest) = call.dest {
            self.define(dest, u128::from(returned))?;
        }
        Some(())
    }

    /// Runs one non-terminating operation.
    fn step(&mut self, op: &SsaOp<T>) -> Result<(), Outcome> {
        if let Some(result) = self.modelled(op) {
            return result.map_err(Outcome::Undecided);
        }
        let outcome = self.evaluator.evaluate_op_outcome(op);
        if let Evaluation::Trap(trap) = outcome {
            return Err(Outcome::Trapped(format!("{trap:?}")));
        }
        if matches!(
            self.evaluator.execution_outcome(),
            Evaluation::Unsupported | Evaluation::Trap(_)
        ) {
            return Err(Outcome::Undecided(format!("unsupported: {op:?}")));
        }
        let defs: Vec<SsaVarId> = op.defs().collect();
        if defs.iter().any(|def| !self.evaluator.is_concrete(*def)) {
            return Err(Outcome::Undecided(format!("not concrete: {op:?}")));
        }
        if defs.is_empty() && !op.is_pure() && !op.is_terminator() {
            return Err(Outcome::Undecided(format!("effect not modelled: {op:?}")));
        }
        Ok(())
    }

    /// Runs the function from its entry.
    fn run(mut self) -> Observation {
        let outcome = self.blocks();
        Observation {
            outcome,
            calls: self.calls,
            memory: self.memory,
        }
    }

    /// Runs block after block until the function returns or the run ends.
    fn blocks(&mut self) -> Outcome {
        let mut block = 0;
        let mut previous = None;
        for _ in 0..STEPS {
            self.evaluator.set_predecessor(previous);
            self.evaluator.evaluate_phis(block);
            let Some(body) = self.ssa.block(block) else {
                return Outcome::Undecided(format!("no block {block}"));
            };
            for phi in body.phi_nodes() {
                if !self.evaluator.is_concrete(phi.result()) {
                    return Outcome::Undecided(format!("phi in block {block}"));
                }
            }
            for instruction in body.instructions() {
                let op = instruction.op();
                if let SsaOp::Return {
                    value,
                    state,
                    results,
                    transfer,
                } = op
                {
                    let handover = transfer.iter().flat_map(|transfer| {
                        transfer
                            .target
                            .iter()
                            .chain(transfer.handover.iter().map(|input| &input.value))
                    });
                    let returned = value
                        .iter()
                        .chain(results.iter().map(|result| &result.value))
                        .chain(state.iter())
                        .chain(handover)
                        .map(|value| self.datum(*value))
                        .collect();
                    return Outcome::Returned(returned);
                }
                if op.is_terminator() {
                    break;
                }
                if let Err(outcome) = self.step(op) {
                    return outcome;
                }
            }
            match self.evaluator.next_block(block) {
                ControlFlow::Continue(next) => {
                    previous = Some(block);
                    block = next;
                }
                ControlFlow::Terminal => {
                    return Outcome::Undecided(format!(
                        "block {block} ends the function abnormally"
                    ));
                }
                ControlFlow::Unknown => {
                    return Outcome::Undecided(format!("block {block}'s exit"));
                }
            }
        }
        Outcome::Diverged
    }
}

/// One input row on which two versions of a function did different things.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    /// The inputs.
    pub inputs: Inputs,
    /// What the version before did.
    pub before: Observation,
    /// What the version after did.
    pub after: Observation,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "inputs row {}", self.inputs.row)?;
        writeln!(f, "before: {:?}", self.before.outcome)?;
        writeln!(f, "after:  {:?}", self.after.outcome)?;
        if self.before.calls != self.after.calls {
            writeln!(f, "calls before: {:?}", self.before.calls)?;
            writeln!(f, "calls after:  {:?}", self.after.calls)?;
        }
        if self.before.memory != self.after.memory {
            writeln!(f, "memory before: {:?}", self.before.memory)?;
            writeln!(f, "memory after:  {:?}", self.after.memory)?;
        }
        Ok(())
    }
}

/// What comparing two versions of a function found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Verdict {
    /// The rows both versions decided, and so were compared.
    pub decided: usize,
    /// The rows on which they did different things.
    pub mismatches: Vec<Mismatch>,
}

impl Verdict {
    /// Whether no compared row differed.
    #[must_use]
    pub fn agrees(&self) -> bool {
        self.mismatches.is_empty()
    }
}

/// Runs two versions of a function on the same inputs and compares what they
/// did.
#[derive(Debug, Clone, Copy)]
pub struct Differential {
    /// The machine both run on.
    machine: Machine,
}

impl Differential {
    /// A comparison on `machine`.
    #[must_use]
    pub const fn new(machine: Machine) -> Self {
        Self { machine }
    }

    /// What `ssa` does on `inputs`.
    #[must_use]
    pub fn observe<T: Target>(&self, ssa: &SsaFunction<T>, inputs: Inputs) -> Observation {
        Run::new(ssa, self.machine, inputs).run()
    }

    /// What `before` does on every row of [`Inputs::ROWS`], to compare
    /// rewrites of it against ([`Baseline::against`]).
    #[must_use]
    pub fn baseline<T: Target>(&self, before: &SsaFunction<T>) -> Baseline {
        Baseline {
            oracle: *self,
            rows: (0..Inputs::ROWS)
                .map(|row| self.observe(before, Inputs::row(row)))
                .collect(),
        }
    }

    /// Runs `before` and `after` on every row of [`Inputs::ROWS`] and compares
    /// them where both are decided ([`Baseline::against`]).
    #[must_use]
    pub fn compare<T: Target>(&self, before: &SsaFunction<T>, after: &SsaFunction<T>) -> Verdict {
        self.baseline(before).against(after)
    }
}

/// What one function does on every row: the side a rewrite is compared
/// against.
#[derive(Debug, Clone)]
pub struct Baseline {
    /// The comparison it was observed with.
    oracle: Differential,
    /// What the function did, by row.
    rows: Vec<Observation>,
}

impl Baseline {
    /// The rows the function itself decided.
    #[must_use]
    pub fn decided(&self) -> usize {
        self.rows
            .iter()
            .filter(|observation| observation.outcome.is_decided())
            .count()
    }

    /// Runs `after` on every row and compares it with the baseline where both
    /// are decided. A version that ends where the other runs on (one
    /// diverges, one returns) differs.
    #[must_use]
    pub fn against<T: Target>(&self, after: &SsaFunction<T>) -> Verdict {
        let mut verdict = Verdict::default();
        for (row, first) in self.rows.iter().enumerate() {
            if !first.outcome.is_decided() {
                continue;
            }
            let inputs = Inputs::row(row);
            let second = self.oracle.observe(after, inputs);
            if !second.outcome.is_decided() {
                continue;
            }
            verdict.decided = verdict.decided.saturating_add(1);
            if *first != second {
                verdict.mismatches.push(Mismatch {
                    inputs,
                    before: first.clone(),
                    after: second,
                });
            }
        }
        verdict
    }
}

/// A fixed mix of a 64-bit word (splitmix64's finalizer): the pattern unwritten
/// memory and unanswered calls read.
const fn mix(word: u64) -> u64 {
    let mut z = word.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A fixed mix of a text (FNV-1a, then [`mix`]).
fn mix_text(text: &str) -> u64 {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    mix(hash)
}

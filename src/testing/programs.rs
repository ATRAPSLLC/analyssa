//! Generated programs: small, well-formed functions built from a seed, for
//! judging rewrites by what the function does ([`super::Differential`]).
//!
//! A program is structured, so it always ends: straight-line arithmetic over a
//! few locals, two-way choices, switches, loops that count to a small bound in
//! a counter nothing else writes, stores and loads in a fixed window of memory,
//! and calls. It is written as a front end writes a function, with every
//! definition of a local a new value of that local's rename group, and
//! [`SsaFunction::construct_ssa`] places the phis. Division and remainder are
//! generated with divisors that may be zero, so a rewrite that moves a fault
//! onto a path that had none is seen.

use crate::{
    error::Result,
    ir::{
        CallData, Callee,
        block::SsaBlock,
        function::{SsaConstructOptions, SsaFunction},
        instruction::SsaInstruction,
        ops::{AccessQualifiers, SsaOp, SwitchCases},
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    testing::{MockTarget, MockType},
};

/// The locals a program computes in.
const LOCALS: u16 = 4;

/// The first local index of the loop counters, one per nesting depth.
const COUNTERS: u16 = 16;

/// How deep statements nest.
const DEPTH: u32 = 2;

/// The first address of the memory window loads and stores reach.
const WINDOW: i32 = 0x1000;

/// One program under construction.
pub struct Program {
    /// The generator's state (xorshift64).
    state: u64,
    /// The function.
    ssa: SsaFunction<MockTarget>,
    /// The blocks, in order.
    blocks: Vec<SsaBlock<MockTarget>>,
    /// The block statements are appended to.
    current: usize,
}

impl Program {
    /// The program of `seed`, in SSA form.
    ///
    /// # Errors
    ///
    /// Returns an error when SSA construction refuses the program, which is a
    /// defect of the generator or of the construction.
    pub fn generate(seed: u64) -> Result<SsaFunction<MockTarget>> {
        let mut program = Self {
            state: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
            ssa: SsaFunction::new(2, usize::from(LOCALS)),
            blocks: vec![SsaBlock::new(0)],
            current: 0,
        };
        program.prologue();
        let statements = program.below(5).saturating_add(2);
        for _ in 0..statements {
            program.statement(0);
        }
        let result = program.read(0);
        let other = program.read(1);
        let returned = program.binary(result, other);
        program.op(SsaOp::returns(Some(returned)));
        program.finish()
    }

    /// The next generated number.
    fn next(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// A generated number below `bound` (which is at least 1).
    fn below(&mut self, bound: u64) -> u64 {
        self.next().checked_rem(bound).unwrap_or_default()
    }

    /// A value of local `index` defined at the current position, a version of
    /// the local's rename group.
    fn local(&mut self, index: u16) -> SsaVarId {
        let at = self.position();
        let origin = VariableOrigin::Local(index);
        let value = self.ssa.create_variable(origin, 0, at, MockType::I32);
        if let Some(group) = origin.canonical_rename_group(self.ssa.num_args()) {
            self.ssa.set_rename_group(value, group);
        }
        value
    }

    /// A temporary of type `ty` defined at the current position.
    fn temporary(&mut self, ty: MockType) -> SsaVarId {
        let at = self.position();
        self.ssa.create_variable(VariableOrigin::Phi, 0, at, ty)
    }

    /// Where the next instruction goes.
    fn position(&self) -> DefSite {
        let index = self
            .blocks
            .get(self.current)
            .map_or(0, |block| block.instructions().len());
        DefSite::instruction(self.current, index)
    }

    /// Appends `op` to the current block.
    fn op(&mut self, op: SsaOp<MockTarget>) {
        if let Some(block) = self.blocks.get_mut(self.current) {
            block.add_instruction(SsaInstruction::synthetic(op));
        }
    }

    /// Starts a new block (not yet current) and returns its index.
    fn block(&mut self) -> usize {
        let index = self.blocks.len();
        self.blocks.push(SsaBlock::new(index));
        index
    }

    /// A read of local `index`, spelled as a front end spells it: a fresh
    /// load of the slot, which construction resolves to the definition that
    /// reaches it.
    fn read(&mut self, index: u16) -> SsaVarId {
        let dest = self.local(index);
        self.op(SsaOp::LoadLocal {
            dest,
            local_index: index,
        });
        dest
    }

    /// Writes `value` to local `index`.
    fn write(&mut self, index: u16, value: SsaVarId) {
        let dest = self.local(index);
        self.op(SsaOp::Copy { dest, src: value });
    }

    /// A 32-bit constant.
    fn constant(&mut self, value: i32) -> SsaVarId {
        let dest = self.temporary(MockType::I32);
        self.op(SsaOp::Const {
            dest,
            value: ConstValue::I32(value),
        });
        dest
    }

    /// An operand: a local, or now and then a small or edge constant.
    fn operand(&mut self) -> SsaVarId {
        match self.below(8) {
            0 => {
                let values = [0, 1, -1, 2, 31, 0x7fff_ffff, i32::MIN];
                let value = values
                    .get(self.below(7) as usize)
                    .copied()
                    .unwrap_or_default();
                self.constant(value)
            }
            _ => {
                let index = self.below(u64::from(LOCALS)) as u16;
                self.read(index)
            }
        }
    }

    /// The entry: every local starts as an argument or a constant.
    fn prologue(&mut self) {
        let args: Vec<SsaVarId> = (0..2)
            .map(|index| {
                self.ssa.create_variable(
                    VariableOrigin::Argument(index),
                    0,
                    DefSite::entry(),
                    MockType::I32,
                )
            })
            .collect();
        for index in 0..LOCALS {
            let dest = self.local(index);
            let source = match args.get(usize::from(index)) {
                Some(arg) => *arg,
                None => {
                    let value = i32::from(index).saturating_mul(3).saturating_add(1);
                    self.constant(value)
                }
            };
            self.op(SsaOp::Copy { dest, src: source });
        }
    }

    /// One statement at nesting `depth`.
    fn statement(&mut self, depth: u32) {
        let choice = if depth < DEPTH {
            self.below(10)
        } else {
            self.below(6)
        };
        match choice {
            0..=2 => self.assign(),
            3 => self.store(),
            4 => self.load(),
            5 => self.call(),
            6 | 7 => self.choice(depth),
            8 => self.counted(depth),
            _ => self.switch(depth),
        }
    }

    /// A binary or unary operation over two operands.
    fn binary(&mut self, left: SsaVarId, right: SsaVarId) -> SsaVarId {
        let dest = self.temporary(MockType::I32);
        let op = match self.below(15) {
            0 => SsaOp::Add {
                dest,
                left,
                right,
                flags: None,
            },
            1 => SsaOp::Sub {
                dest,
                left,
                right,
                flags: None,
            },
            2 => SsaOp::Mul {
                dest,
                left,
                right,
                flags: None,
            },
            3 => SsaOp::And {
                dest,
                left,
                right,
                flags: None,
            },
            4 => SsaOp::Or {
                dest,
                left,
                right,
                flags: None,
            },
            5 => SsaOp::Xor {
                dest,
                left,
                right,
                flags: None,
            },
            6 | 7 => {
                let amount = self.masked(right, 31);
                let unsigned = self.below(2) == 0;
                if self.below(3) == 0 {
                    SsaOp::Shl {
                        dest,
                        value: left,
                        amount,
                        flags: None,
                    }
                } else {
                    SsaOp::Shr {
                        dest,
                        value: left,
                        amount,
                        unsigned,
                        flags: None,
                    }
                }
            }
            8 => SsaOp::Div {
                dest,
                left,
                right,
                unsigned: self.below(2) == 0,
                flags: None,
            },
            9 => SsaOp::Rem {
                dest,
                left,
                right,
                unsigned: self.below(2) == 0,
                flags: None,
            },
            10 => SsaOp::Neg {
                dest,
                operand: left,
                flags: None,
            },
            11 => SsaOp::Not {
                dest,
                operand: left,
                flags: None,
            },
            12 => {
                let narrow = if self.below(2) == 0 {
                    MockType::I8
                } else {
                    MockType::U16
                };
                let middle = self.temporary(narrow);
                self.op(SsaOp::IntConv {
                    dest: middle,
                    operand: left,
                    target: narrow,
                    overflow_check: false,
                    unsigned: false,
                });
                SsaOp::IntConv {
                    dest,
                    operand: middle,
                    target: MockType::I32,
                    overflow_check: false,
                    unsigned: self.below(2) == 0,
                }
            }
            13 => {
                let condition = self.comparison(left, right);
                SsaOp::Select {
                    dest,
                    condition,
                    true_val: left,
                    false_val: right,
                }
            }
            _ => SsaOp::Copy { dest, src: left },
        };
        self.op(op);
        dest
    }

    /// `value & mask`.
    fn masked(&mut self, value: SsaVarId, mask: i32) -> SsaVarId {
        let mask = self.constant(mask);
        let dest = self.temporary(MockType::I32);
        self.op(SsaOp::And {
            dest,
            left: value,
            right: mask,
            flags: None,
        });
        dest
    }

    /// A comparison of two operands, signed or not.
    fn comparison(&mut self, left: SsaVarId, right: SsaVarId) -> SsaVarId {
        let dest = self.temporary(MockType::Bool);
        let unsigned = self.below(2) == 0;
        let op = match self.below(3) {
            0 => SsaOp::Clt {
                dest,
                left,
                right,
                unsigned,
                signaling: false,
            },
            1 => SsaOp::Cgt {
                dest,
                left,
                right,
                unsigned,
                signaling: false,
            },
            _ => SsaOp::Ceq {
                dest,
                left,
                right,
                signaling: false,
            },
        };
        self.op(op);
        dest
    }

    /// `local = operand op operand`.
    fn assign(&mut self) {
        let left = self.operand();
        let right = self.operand();
        let value = self.binary(left, right);
        let index = self.below(u64::from(LOCALS)) as u16;
        self.write(index, value);
    }

    /// The address `WINDOW + (operand & 0x3c)`.
    fn address(&mut self) -> SsaVarId {
        let operand = self.operand();
        let offset = self.masked(operand, 0x3c);
        let base = self.constant(WINDOW);
        let dest = self.temporary(MockType::I32);
        self.op(SsaOp::Add {
            dest,
            left: base,
            right: offset,
            flags: None,
        });
        dest
    }

    /// `*address = operand`.
    fn store(&mut self) {
        let addr = self.address();
        let value = self.operand();
        self.op(SsaOp::StoreIndirect {
            addr,
            value,
            value_type: MockType::I32,
            access: AccessQualifiers::default(),
        });
    }

    /// `local = *address`.
    fn load(&mut self) {
        let addr = self.address();
        let dest = self.temporary(MockType::I32);
        self.op(SsaOp::LoadIndirect {
            dest,
            addr,
            value_type: MockType::I32,
            access: AccessQualifiers::default(),
        });
        let index = self.below(u64::from(LOCALS)) as u16;
        self.write(index, dest);
    }

    /// `local = f(operands)`.
    fn call(&mut self) {
        let callee = self.below(3) as u32;
        let count = self.below(3);
        let args = (0..count).map(|_| self.operand()).collect();
        let dest = self.temporary(MockType::I32);
        self.op(SsaOp::from(CallData::new(
            Some(dest),
            Callee::Direct(callee),
            args,
        )));
        let index = self.below(u64::from(LOCALS)) as u16;
        self.write(index, dest);
    }

    /// `if (a cmp b) { ... } else { ... }`.
    fn choice(&mut self, depth: u32) {
        let left = self.operand();
        let right = self.operand();
        let condition = self.comparison(left, right);
        let then = self.block();
        let otherwise = self.block();
        let join = self.block();
        self.op(SsaOp::Branch {
            condition,
            true_target: then,
            false_target: otherwise,
        });
        for arm in [then, otherwise] {
            self.current = arm;
            let count = self.below(3);
            for _ in 0..count {
                self.statement(depth.saturating_add(1));
            }
            self.op(SsaOp::Jump { target: join });
        }
        self.current = join;
    }

    /// `switch (operand & 3) { ... }`, each case its own arm or the default's.
    fn switch(&mut self, depth: u32) {
        let operand = self.operand();
        let value = self.masked(operand, 3);
        let arms: Vec<usize> = (0..3).map(|_| self.block()).collect();
        let join = self.block();
        let targets = (0..4)
            .map(|_| arms.get(self.below(3) as usize).copied().unwrap_or(join))
            .collect();
        let default = arms.first().copied().unwrap_or(join);
        self.op(SsaOp::Switch {
            value,
            cases: SwitchCases::dense(targets),
            default,
        });
        for arm in arms {
            self.current = arm;
            if self.below(2) == 0 {
                self.statement(depth.saturating_add(1));
            }
            self.op(SsaOp::Jump { target: join });
        }
        self.current = join;
    }

    /// `for (counter = 0; counter < bound; counter++) { ... }`, the counter a
    /// local only the loop writes.
    fn counted(&mut self, depth: u32) {
        let index = COUNTERS.saturating_add(u16::try_from(depth).unwrap_or(u16::MAX));
        let zero = self.constant(0);
        let start = self.local(index);
        self.op(SsaOp::Copy {
            dest: start,
            src: zero,
        });
        let bound = i32::try_from(self.below(4))
            .unwrap_or_default()
            .saturating_add(1);
        let header = self.block();
        let body = self.block();
        let exit = self.block();
        self.op(SsaOp::Jump { target: header });
        self.current = header;
        let counter = self.read(index);
        let limit = self.constant(bound);
        let more = self.temporary(MockType::Bool);
        self.op(SsaOp::Clt {
            dest: more,
            left: counter,
            right: limit,
            unsigned: false,
            signaling: false,
        });
        self.op(SsaOp::Branch {
            condition: more,
            true_target: body,
            false_target: exit,
        });
        self.current = body;
        let count = self.below(2).saturating_add(1);
        for _ in 0..count {
            self.statement(depth.saturating_add(1));
        }
        let one = self.constant(1);
        let current = self.read(index);
        let next = self.temporary(MockType::I32);
        self.op(SsaOp::Add {
            dest: next,
            left: current,
            right: one,
            flags: None,
        });
        let written = self.local(index);
        self.op(SsaOp::Copy {
            dest: written,
            src: next,
        });
        self.op(SsaOp::Jump { target: header });
        self.current = exit;
    }

    /// The function, its phis placed.
    fn finish(mut self) -> Result<SsaFunction<MockTarget>> {
        for block in self.blocks {
            self.ssa.add_block(block);
        }
        self.ssa.construct_ssa(&SsaConstructOptions::default())?;
        Ok(self.ssa)
    }
}

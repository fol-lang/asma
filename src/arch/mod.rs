pub mod aarch64;
pub mod riscv64;
pub mod x86_64;

use crate::diag::AsmaError;
use crate::ir::{AssembledFunction, Function, Instruction, Reg};
use crate::target::Arch;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InstEffects {
    pub reads: Vec<Reg>,
    pub writes: Vec<Reg>,
    pub clobbers_flags: bool,
    pub reads_flags: bool,
    pub is_call: bool,
    pub is_ret: bool,
    pub is_branch: bool,
    pub is_unconditional_jump: bool,
    pub branch_target: Option<String>,
    pub stack_delta: Option<i64>,
}

pub fn parse_register(arch: Arch, name: &str) -> Option<Reg> {
    match arch {
        Arch::X86_64 => x86_64::regs::parse_reg(name),
        Arch::Aarch64 => aarch64::regs::parse_reg(name),
        Arch::Riscv64 => riscv64::regs::parse_reg(name),
    }
}

pub fn assemble_function(func: &Function) -> Result<AssembledFunction, AsmaError> {
    match func.arch {
        Arch::X86_64 => x86_64::assemble_function(func),
        Arch::Aarch64 => aarch64::assemble_function(func),
        Arch::Riscv64 => riscv64::assemble_function(func),
    }
}

pub fn disassemble_bytes(arch: Arch, bytes: &[u8]) -> Result<Vec<Instruction>, AsmaError> {
    match arch {
        Arch::X86_64 => x86_64::disassemble_bytes(bytes),
        Arch::Aarch64 => aarch64::disassemble_bytes(bytes),
        Arch::Riscv64 => riscv64::disassemble_bytes(bytes),
    }
}

pub fn inst_effects(inst: &Instruction) -> InstEffects {
    match inst.arch {
        Arch::X86_64 => x86_64::inst_effects(inst),
        Arch::Aarch64 => aarch64::inst_effects(inst),
        Arch::Riscv64 => riscv64::inst_effects(inst),
    }
}

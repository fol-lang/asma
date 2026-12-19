pub mod decode;
pub mod encode;
pub mod regs;

use crate::arch::InstEffects;
use crate::diag::AsmaError;
use crate::ir::{
    AssembledFunction, CfiOp, DataItem, Function, FunctionItem, Instruction, Operand, RegClass,
};
use crate::target::Arch;
use std::collections::HashMap;

pub use decode::disassemble_bytes;

/// Assembles a RISC-V 64 function into little-endian 32-bit machine words.
pub fn assemble_function(func: &Function) -> Result<AssembledFunction, AsmaError> {
    let mut labels = HashMap::new();
    let mut pc = 0usize;
    for item in &func.items {
        match item {
            FunctionItem::Label { name, .. } => {
                labels.insert(name.clone(), pc);
            }
            FunctionItem::Align { bytes, .. } => {
                let a = (*bytes).max(4) as usize;
                pc += (a - (pc % a)) % a;
            }
            FunctionItem::Data(d) => pc += data_len(d, pc),
            FunctionItem::Inst(inst) => pc += encode::encoded_byte_len(inst),
        }
    }

    let mut bytes = Vec::with_capacity(pc);
    let mut relocations = Vec::new();
    let mut cfi_ops = Vec::new();
    let mut cfa_offset = 0u64;
    for item in &func.items {
        match item {
            FunctionItem::Label { .. } => {}
            FunctionItem::Align { bytes: align, .. } => {
                let a = (*align).max(4) as usize;
                while bytes.len() % a != 0 {
                    bytes.extend_from_slice(&0x0000_0013u32.to_le_bytes());
                }
            }
            FunctionItem::Data(d) => append_data(d, &mut bytes),
            FunctionItem::Inst(inst) => {
                let cur_pc = bytes.len();
                let enc = encode::encode_inst(inst, cur_pc, &labels)?;
                for w in enc.words {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                if let Some(mut rel) = enc.reloc {
                    rel.offset += cur_pc as u64;
                    relocations.push(rel);
                }
                record_riscv64_cfi(inst, bytes.len() as u32, &mut cfa_offset, &mut cfi_ops);
            }
        }
    }

    Ok(AssembledFunction {
        name: func.name.clone(),
        export: func.export,
        arch: Arch::Riscv64,
        bytes,
        relocations,
        cfi_ops,
    })
}

/// Computes explicit and implicit register effects for a RISC-V 64 instruction.
pub fn inst_effects(inst: &Instruction) -> InstEffects {
    let mut fx = InstEffects::default();
    let m = inst.mnemonic.as_str();
    let ops = &inst.operands;

    if m == "ret" {
        fx.is_ret = true;
        fx.reads.push(regs::gpr(1));
        return fx;
    }
    if m == "call" {
        fx.is_call = true;
        fx.writes.push(regs::gpr(1));
        for id in [5u8, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31] {
            fx.writes.push(regs::gpr(id));
        }
        return fx;
    }
    if matches!(m, "j" | "jr" | "tail") {
        fx.is_branch = true;
        fx.is_unconditional_jump = true;
        if let Some(Operand::Label(l)) = ops.first() {
            fx.branch_target = Some(l.clone());
        }
        if let Some(Operand::Reg(r)) = ops.first() {
            fx.reads.push(r.clone());
        }
        return fx;
    }
    if matches!(
        m,
        "beq"
            | "bne"
            | "blt"
            | "bge"
            | "bltu"
            | "bgeu"
            | "ble"
            | "bgt"
            | "bleu"
            | "bgtu"
            | "beqz"
            | "bnez"
            | "blez"
            | "bgez"
            | "bltz"
            | "bgtz"
    ) {
        fx.is_branch = true;
        for op in ops {
            match op {
                Operand::Reg(r) => fx.reads.push(r.clone()),
                Operand::Label(l) => fx.branch_target = Some(l.clone()),
                _ => {}
            }
        }
        return fx;
    }
    if m == "jal" {
        if let [Operand::Reg(rd), Operand::Label(l)] = ops.as_slice() {
            if rd.is_zero {
                fx.is_branch = true;
                fx.is_unconditional_jump = true;
                fx.branch_target = Some(l.clone());
            } else {
                fx.is_call = true;
                fx.writes.push(rd.clone());
            }
        }
        return fx;
    }
    if matches!(
        m,
        "sb" | "sh" | "sw" | "sd" | "fsw" | "fsd" | "vse8.v" | "vse16.v" | "vse32.v" | "vse64.v"
    ) {
        for op in ops {
            match op {
                Operand::Reg(r) => fx.reads.push(r.clone()),
                Operand::Mem(mem) => {
                    if let Some(b) = &mem.base {
                        fx.reads.push(b.clone());
                    }
                }
                _ => {}
            }
        }
        return fx;
    }
    if m == "addi" {
        if let [Operand::Reg(rd), Operand::Reg(rs1), Operand::Imm(imm)] = ops.as_slice() {
            if rd.is_sp && rs1.is_sp {
                fx.stack_delta = Some(*imm);
            }
        }
    }

    if let Some(Operand::Reg(dst)) = ops.first() {
        if !dst.is_zero {
            fx.writes.push(dst.clone());
        }
    }
    for op in ops.iter().skip(1) {
        match op {
            Operand::Reg(r) => fx.reads.push(r.clone()),
            Operand::Mem(mem) => {
                if let Some(b) = &mem.base {
                    fx.reads.push(b.clone());
                }
            }
            _ => {}
        }
    }
    fx
}

fn is_rv_saved_or_ra(id: u8) -> bool {
    id == 1 || matches!(id, 8 | 9 | 18..=27)
}

fn record_riscv64_cfi(inst: &Instruction, end_pc: u32, cfa_offset: &mut u64, out: &mut Vec<CfiOp>) {
    let m = inst.mnemonic.as_str();
    match (m, inst.operands.as_slice()) {
        ("addi", [Operand::Reg(rd), Operand::Reg(rs1), Operand::Imm(imm)])
            if rd.is_sp && rs1.is_sp =>
        {
            if *imm < 0 {
                *cfa_offset += (-*imm) as u64;
            } else if *imm > 0 {
                *cfa_offset = cfa_offset.saturating_sub(*imm as u64);
            } else {
                return;
            }
            out.push(CfiOp::DefCfaOffset {
                offset: end_pc,
                cfa_offset: *cfa_offset,
            });
        }
        ("sd", [Operand::Reg(r), Operand::Mem(mem)])
            if r.class == RegClass::Gpr
                && is_rv_saved_or_ra(r.id)
                && mem.base.as_ref().is_some_and(|b| b.is_sp) =>
        {
            out.push(CfiOp::RegOffset {
                offset: end_pc,
                reg: r.id,
                cfa_rel: -(*cfa_offset as i64) + mem.disp,
            });
        }
        ("ld", [Operand::Reg(r), Operand::Mem(mem)])
            if r.class == RegClass::Gpr
                && is_rv_saved_or_ra(r.id)
                && mem.base.as_ref().is_some_and(|b| b.is_sp) =>
        {
            out.push(CfiOp::Restore {
                offset: end_pc,
                reg: r.id,
            });
        }
        _ => {}
    }
}

fn data_len(item: &DataItem, pc: usize) -> usize {
    match item {
        DataItem::Label { .. } => 0,
        DataItem::Align(a) => {
            let a = (*a).max(1) as usize;
            (a - (pc % a)) % a
        }
        DataItem::Bytes(b) => b.len(),
        DataItem::U8(_) => 1,
        DataItem::U16(_) => 2,
        DataItem::U32(_) => 4,
        DataItem::U64(_) => 8,
        DataItem::Zero(n) => *n,
        DataItem::Ascii(s) => s.len(),
    }
}

fn append_data(item: &DataItem, out: &mut Vec<u8>) {
    match item {
        DataItem::Label { .. } => {}
        DataItem::Align(a) => {
            let a = (*a).max(1) as usize;
            let pad = (a - (out.len() % a)) % a;
            out.resize(out.len() + pad, 0);
        }
        DataItem::Bytes(b) => out.extend_from_slice(b),
        DataItem::U8(v) => out.push(*v),
        DataItem::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        DataItem::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        DataItem::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        DataItem::Zero(n) => out.resize(out.len() + *n, 0),
        DataItem::Ascii(s) => out.extend_from_slice(s.as_bytes()),
    }
}

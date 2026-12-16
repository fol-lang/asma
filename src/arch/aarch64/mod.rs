pub mod bitmask;
pub mod decode;
pub mod encode;
pub mod regs;

use crate::arch::InstEffects;
use crate::diag::AsmaError;
use crate::ir::{
    AssembledFunction, CfiOp, DataItem, Function, FunctionItem, Instruction, MemIndexMode, Operand,
    RegClass,
};
use crate::target::Arch;
use std::collections::HashMap;

pub use decode::disassemble_bytes;

/// Assembles a fixed-width 32-bit AArch64 function.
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
            FunctionItem::Inst(_) => pc += 4,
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
                    bytes.extend_from_slice(&0xd503_201fu32.to_le_bytes());
                }
            }
            FunctionItem::Data(d) => append_data(d, &mut bytes),
            FunctionItem::Inst(inst) => {
                let cur_pc = bytes.len();
                let enc = encode::encode_inst(inst, cur_pc, &labels)?;
                bytes.extend_from_slice(&enc.word.to_le_bytes());
                if let Some(mut rel) = enc.reloc {
                    rel.offset += cur_pc as u64;
                    relocations.push(rel);
                }
                record_aarch64_cfi(inst, bytes.len() as u32, &mut cfa_offset, &mut cfi_ops);
            }
        }
    }

    Ok(AssembledFunction {
        name: func.name.clone(),
        export: func.export,
        arch: Arch::Aarch64,
        bytes,
        relocations,
        cfi_ops,
    })
}

/// Computes explicit and implicit register effects for an AArch64 instruction.
pub fn inst_effects(inst: &Instruction) -> InstEffects {
    let mut fx = InstEffects::default();
    let m = inst.mnemonic.as_str();
    let ops = &inst.operands;

    if m == "ret" {
        fx.is_ret = true;
        fx.reads.push(regs::xreg(30));
        return fx;
    }
    if matches!(m, "bl" | "blr") {
        fx.is_call = true;
        fx.clobbers_flags = true;
        fx.writes.push(regs::xreg(30));
        for id in 0..=18u8 {
            fx.writes.push(regs::xreg(id));
        }
        if let Some(Operand::Reg(r)) = ops.first() {
            fx.reads.push(r.clone());
        }
        return fx;
    }
    if m == "b" || m == "br" {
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
    if m.starts_with("b.") || matches!(m, "cbz" | "cbnz" | "tbz" | "tbnz") {
        fx.is_branch = true;
        if m.starts_with("b.") {
            fx.reads_flags = true;
        }
        for op in ops {
            match op {
                Operand::Reg(r) => fx.reads.push(r.clone()),
                Operand::Label(l) => fx.branch_target = Some(l.clone()),
                _ => {}
            }
        }
        return fx;
    }

    // Track sp adjustments via sub/add sp, sp, #imm or stp/ldp pre/post-index
    if matches!(m, "sub" | "add") {
        if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(imm)] = ops.as_slice() {
            if rd.is_sp && rn.is_sp {
                fx.stack_delta = Some(if m == "sub" { -*imm } else { *imm });
            }
        }
    }

    // Store instructions read all register operands (no write except pre/post-index base)
    if matches!(m, "str" | "strb" | "strh" | "stp") {
        for op in ops {
            match op {
                Operand::Reg(r) => fx.reads.push(r.clone()),
                Operand::Mem(mem) => {
                    if let Some(b) = &mem.base {
                        fx.reads.push(b.clone());
                        if mem.index_mode != MemIndexMode::Offset {
                            fx.writes.push(b.clone());
                            if b.is_sp {
                                fx.stack_delta = Some(mem.disp);
                            }
                        }
                    }
                    if let Some(idx) = &mem.index {
                        fx.reads.push(idx.clone());
                    }
                }
                _ => {}
            }
        }
        return fx;
    }

    // Load pair writes first two registers
    if m == "ldp" {
        if let [Operand::Reg(r1), Operand::Reg(r2), Operand::Mem(mem)] = ops.as_slice() {
            fx.writes.push(r1.clone());
            fx.writes.push(r2.clone());
            if let Some(b) = &mem.base {
                fx.reads.push(b.clone());
                if mem.index_mode != MemIndexMode::Offset {
                    fx.writes.push(b.clone());
                    if b.is_sp {
                        fx.stack_delta = Some(mem.disp);
                    }
                }
            }
        }
        return fx;
    }

    if matches!(m, "cmp" | "cmn" | "tst" | "fcmp") {
        fx.clobbers_flags = true;
        for op in ops {
            if let Operand::Reg(r) = op {
                fx.reads.push(r.clone());
            }
        }
        return fx;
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
                    if mem.index_mode != MemIndexMode::Offset {
                        fx.writes.push(b.clone());
                        if b.is_sp {
                            fx.stack_delta = Some(mem.disp);
                        }
                    }
                }
                if let Some(idx) = &mem.index {
                    fx.reads.push(idx.clone());
                }
            }
            _ => {}
        }
    }
    if m.ends_with('s') && matches!(m, "adds" | "subs" | "ands" | "negs") {
        fx.clobbers_flags = true;
    }
    if matches!(m, "csel" | "csinc" | "csinv" | "csneg" | "cset" | "cneg" | "fcsel") {
        fx.reads_flags = true;
    }
    fx
}

fn is_aarch64_saved_or_lr(r: &crate::ir::Reg) -> bool {
    r.class == RegClass::Gpr && r.width == 64 && (19..=30).contains(&r.id)
}

fn record_aarch64_cfi(
    inst: &Instruction,
    end_pc: u32,
    cfa_offset: &mut u64,
    out: &mut Vec<CfiOp>,
) {
    let m = inst.mnemonic.as_str();
    match (m, inst.operands.as_slice()) {
        ("sub", [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(imm)])
            if rd.is_sp && rn.is_sp && *imm > 0 =>
        {
            *cfa_offset += *imm as u64;
            out.push(CfiOp::DefCfaOffset {
                offset: end_pc,
                cfa_offset: *cfa_offset,
            });
        }
        ("add", [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(imm)])
            if rd.is_sp && rn.is_sp && *imm > 0 =>
        {
            *cfa_offset = cfa_offset.saturating_sub(*imm as u64);
            out.push(CfiOp::DefCfaOffset {
                offset: end_pc,
                cfa_offset: *cfa_offset,
            });
        }
        ("stp", [Operand::Reg(r1), Operand::Reg(r2), Operand::Mem(mem)])
            if mem.base.as_ref().is_some_and(|b| b.is_sp) =>
        {
            let base_slot = if mem.index_mode == MemIndexMode::PreIndex && mem.disp < 0 {
                *cfa_offset += (-mem.disp) as u64;
                out.push(CfiOp::DefCfaOffset {
                    offset: end_pc,
                    cfa_offset: *cfa_offset,
                });
                -(*cfa_offset as i64)
            } else if mem.index_mode == MemIndexMode::Offset {
                -(*cfa_offset as i64) + mem.disp
            } else {
                return;
            };
            if is_aarch64_saved_or_lr(r1) {
                out.push(CfiOp::RegOffset {
                    offset: end_pc,
                    reg: r1.id,
                    cfa_rel: base_slot,
                });
            }
            if is_aarch64_saved_or_lr(r2) {
                out.push(CfiOp::RegOffset {
                    offset: end_pc,
                    reg: r2.id,
                    cfa_rel: base_slot + 8,
                });
            }
        }
        ("ldp", [Operand::Reg(r1), Operand::Reg(r2), Operand::Mem(mem)])
            if mem.base.as_ref().is_some_and(|b| b.is_sp) =>
        {
            if mem.index_mode == MemIndexMode::PostIndex && mem.disp > 0 {
                *cfa_offset = cfa_offset.saturating_sub(mem.disp as u64);
                out.push(CfiOp::DefCfaOffset {
                    offset: end_pc,
                    cfa_offset: *cfa_offset,
                });
            }
            if is_aarch64_saved_or_lr(r1) {
                out.push(CfiOp::Restore {
                    offset: end_pc,
                    reg: r1.id,
                });
            }
            if is_aarch64_saved_or_lr(r2) {
                out.push(CfiOp::Restore {
                    offset: end_pc,
                    reg: r2.id,
                });
            }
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

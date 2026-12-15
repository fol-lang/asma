pub mod decode;
pub mod encode;
pub mod regs;
pub mod vex;

use crate::arch::InstEffects;
use crate::diag::{AsmaDiag, AsmaError};
use crate::ir::{AssembledFunction, DataItem, Function, FunctionItem, Instruction, Operand};
use crate::target::Arch;
use std::collections::{HashMap, HashSet};

pub use decode::disassemble_bytes;

/// Assembles an x86_64 function with iterative rel8 -> rel32 branch relaxation.
pub fn assemble_function(func: &Function) -> Result<AssembledFunction, AsmaError> {
    let mut defined_labels = HashSet::new();
    for item in &func.items {
        if let FunctionItem::Label { name, .. } = item {
            defined_labels.insert(name.clone());
        }
    }

    let mut near_branches: HashSet<usize> = HashSet::new();
    let mut label_offsets: HashMap<String, usize> = defined_labels
        .iter()
        .map(|l| (l.clone(), 0usize))
        .collect();

    loop {
        let mut encoded = Vec::with_capacity(func.items.len());
        let mut pc = 0usize;
        let mut new_offsets = HashMap::new();

        for (idx, item) in func.items.iter().enumerate() {
            match item {
                FunctionItem::Label { name, .. } => {
                    new_offsets.insert(name.clone(), pc);
                    encoded.push(None);
                }
                FunctionItem::Align { bytes, .. } => {
                    let a = (*bytes).max(1) as usize;
                    let pad = (a - (pc % a)) % a;
                    pc += pad;
                    encoded.push(None);
                }
                FunctionItem::Data(d) => {
                    pc += data_len(d, pc);
                    encoded.push(None);
                }
                FunctionItem::Inst(inst) => {
                    let enc = encode::encode_inst(inst, near_branches.contains(&idx), &label_offsets)?;
                    pc += enc.bytes.len();
                    encoded.push(Some(enc));
                }
            }
        }
        label_offsets = new_offsets;

        // Check if any short branch overflows i8
        let mut promoted = false;
        let mut cur_pc = 0usize;
        for (idx, item) in func.items.iter().enumerate() {
            match item {
                FunctionItem::Label { .. } => {}
                FunctionItem::Align { bytes, .. } => {
                    let a = (*bytes).max(1) as usize;
                    cur_pc += (a - (cur_pc % a)) % a;
                }
                FunctionItem::Data(d) => {
                    cur_pc += data_len(d, cur_pc);
                }
                FunctionItem::Inst(_) => {
                    let enc = encoded[idx].as_ref().unwrap();
                    let next_pc = cur_pc + enc.bytes.len();
                    if let Some(fix) = &enc.branch_fixup {
                        if let Some(&target_pc) = label_offsets.get(&fix.target) {
                            let disp = target_pc as i64 - next_pc as i64;
                            if fix.is_short && !(-128..=127).contains(&disp) {
                                near_branches.insert(idx);
                                promoted = true;
                            }
                        }
                    }
                    cur_pc = next_pc;
                }
            }
        }
        if promoted {
            continue;
        }

        // Emit final bytes + patch branch fixups + relocate external symbols
        let mut bytes = Vec::with_capacity(pc);
        let mut relocations = Vec::new();
        for (idx, item) in func.items.iter().enumerate() {
            match item {
                FunctionItem::Label { .. } => {}
                FunctionItem::Align { bytes: align, .. } => {
                    let a = (*align).max(1) as usize;
                    let pad = (a - (bytes.len() % a)) % a;
                    bytes.resize(bytes.len() + pad, 0x90);
                }
                FunctionItem::Data(d) => append_data(d, &mut bytes),
                FunctionItem::Inst(inst) => {
                    let inst_start = bytes.len();
                    let mut enc = encoded[idx].take().unwrap();
                    let next_pc = inst_start + enc.bytes.len();
                    if let Some(fix) = enc.branch_fixup {
                        let &target_pc = label_offsets.get(&fix.target).ok_or_else(|| {
                            AsmaError::single(AsmaDiag::error(
                                "M1015",
                                format!("undefined local label '{}'", fix.target),
                                inst.span,
                            ))
                        })?;
                        let disp = target_pc as i64 - next_pc as i64;
                        if fix.is_short {
                            enc.bytes[fix.offset_in_inst] = disp as i8 as u8;
                        } else {
                            let b = (disp as i32).to_le_bytes();
                            enc.bytes[fix.offset_in_inst..fix.offset_in_inst + 4]
                                .copy_from_slice(&b);
                        }
                    }
                    if let Some(mut rel) = enc.reloc {
                        rel.offset += inst_start as u64;
                        relocations.push(rel);
                    }
                    bytes.extend_from_slice(&enc.bytes);
                }
            }
        }

        return Ok(AssembledFunction {
            name: func.name.clone(),
            export: func.export,
            arch: Arch::X86_64,
            bytes,
            relocations,
        });
    }
}

/// Computes explicit and implicit register effects for static ABI and CFG analysis.
pub fn inst_effects(inst: &Instruction) -> InstEffects {
    let mut fx = InstEffects::default();
    let m = inst.mnemonic.as_str();
    let ops = &inst.operands;

    let collect_mem_reads = |op: &Operand, reads: &mut Vec<crate::ir::Reg>| {
        if let Operand::Mem(mem) = op {
            if let Some(b) = &mem.base {
                reads.push(b.clone());
            }
            if let Some(idx) = &mem.index {
                reads.push(idx.clone());
            }
        }
    };

    if m == "ret" {
        fx.is_ret = true;
        fx.reads.push(regs::gpr64(4));
        fx.writes.push(regs::gpr64(4));
        return fx;
    }
    if m == "call" {
        fx.is_call = true;
        fx.clobbers_flags = true;
        fx.reads.push(regs::gpr64(4));
        fx.writes.push(regs::gpr64(4));
        // SysV/Win64 caller-saved scratch writes (rax, rcx, rdx, r8..r11)
        for id in [0u8, 1, 2, 8, 9, 10, 11] {
            fx.writes.push(regs::gpr64(id));
        }
        if let Some(op) = ops.first() {
            if let Operand::Reg(r) = op {
                fx.reads.push(r.clone());
            }
            collect_mem_reads(op, &mut fx.reads);
        }
        return fx;
    }
    if m == "jmp" {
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
    if encode::jcc_code(m).is_some() {
        fx.is_branch = true;
        fx.reads_flags = true;
        if let Some(Operand::Label(l)) = ops.first() {
            fx.branch_target = Some(l.clone());
        }
        return fx;
    }
    if m == "push" {
        fx.stack_delta = Some(-8);
        fx.reads.push(regs::gpr64(4));
        fx.writes.push(regs::gpr64(4));
        if let Some(op) = ops.first() {
            if let Operand::Reg(r) = op {
                fx.reads.push(r.clone());
            }
            collect_mem_reads(op, &mut fx.reads);
        }
        return fx;
    }
    if m == "pop" {
        fx.stack_delta = Some(8);
        fx.reads.push(regs::gpr64(4));
        fx.writes.push(regs::gpr64(4));
        if let Some(op) = ops.first() {
            if let Operand::Reg(r) = op {
                fx.writes.push(r.clone());
            }
            collect_mem_reads(op, &mut fx.reads);
        }
        return fx;
    }
    if m == "leave" {
        fx.reads.push(regs::gpr64(5));
        fx.writes.push(regs::gpr64(4));
        fx.writes.push(regs::gpr64(5));
        return fx;
    }
    if matches!(m, "mul" | "div" | "idiv") || (m == "imul" && ops.len() == 1) {
        fx.clobbers_flags = true;
        fx.reads.push(regs::gpr64(0));
        fx.writes.push(regs::gpr64(0));
        fx.writes.push(regs::gpr64(2));
        if matches!(m, "div" | "idiv") {
            fx.reads.push(regs::gpr64(2));
        }
        if let Some(op) = ops.first() {
            if let Operand::Reg(r) = op {
                fx.reads.push(r.clone());
            }
            collect_mem_reads(op, &mut fx.reads);
        }
        return fx;
    }
    if matches!(m, "rdtsc" | "cqo" | "cdq") {
        fx.writes.push(regs::gpr64(0));
        fx.writes.push(regs::gpr64(2));
        return fx;
    }
    if m == "cpuid" {
        fx.reads.push(regs::gpr64(0));
        fx.reads.push(regs::gpr64(1));
        for id in [0u8, 1, 2, 3] {
            fx.writes.push(regs::gpr64(id));
        }
        return fx;
    }
    if m == "xgetbv" {
        fx.reads.push(regs::gpr64(1));
        fx.writes.push(regs::gpr64(0));
        fx.writes.push(regs::gpr64(2));
        return fx;
    }
    if m == "syscall" {
        fx.writes.push(regs::gpr64(0));
        fx.writes.push(regs::gpr64(1));
        fx.writes.push(regs::gpr64(11));
        fx.clobbers_flags = true;
        return fx;
    }

    // Track explicit `sub rsp, imm` / `add rsp, imm` stack deltas
    if matches!(m, "sub" | "add") {
        if let [Operand::Reg(r), Operand::Imm(imm)] = ops.as_slice() {
            if r.is_sp {
                fx.stack_delta = Some(if m == "sub" { -*imm } else { *imm });
            }
        }
    }

    if matches!(m, "vzeroupper" | "vzeroall") {
        return fx;
    }
    if m == "mulx" {
        fx.reads.push(regs::gpr64(2));
        if let Some(Operand::Reg(hi)) = ops.first() {
            fx.writes.push(hi.clone());
        }
        if let Some(Operand::Reg(lo)) = ops.get(1) {
            fx.writes.push(lo.clone());
        }
        if let Some(src) = ops.get(2) {
            if let Operand::Reg(r) = src {
                fx.reads.push(r.clone());
            }
            collect_mem_reads(src, &mut fx.reads);
        }
        return fx;
    }

    // Standard 2-operand and 3-operand instructions
    let is_fma = m.starts_with("vfmadd") || m.starts_with("vfmsub") || m.starts_with("vfnmadd");
    let is_non_dest_read_vex = (m.starts_with('v') && !is_fma)
        || matches!(m, "shlx" | "shrx" | "sarx" | "pdep" | "pext" | "rorx");
    let reads_dst = !is_non_dest_read_vex
        && !matches!(
            m,
            "mov" | "movzx" | "movsx" | "movsxd" | "lea" | "movss" | "movsd" | "movaps" | "movups"
                | "movapd" | "movupd" | "movdqa" | "movdqu" | "movq" | "movd" | "pmovmskb"
                | "pshufd" | "pshufhw" | "pshuflw" | "popcnt" | "lzcnt" | "tzcnt" | "bsf" | "bsr"
                | "cvtss2sd" | "cvtsd2ss" | "cvtsi2sd" | "cvtsi2ss" | "cvttsd2si" | "cvttss2si"
        )
        && !m.starts_with("set");
    let writes_dst = !matches!(m, "cmp" | "test" | "ucomiss" | "ucomisd" | "comiss" | "comisd");

    if let Some(dst) = ops.first() {
        match dst {
            Operand::Reg(r) => {
                if writes_dst {
                    fx.writes.push(r.clone());
                }
                if reads_dst {
                    fx.reads.push(r.clone());
                }
            }
            _ => collect_mem_reads(dst, &mut fx.reads),
        }
    }
    for src in ops.iter().skip(1) {
        if let Operand::Reg(r) = src {
            fx.reads.push(r.clone());
            if m == "xchg" || m == "xadd" {
                fx.writes.push(r.clone());
            }
        }
        collect_mem_reads(src, &mut fx.reads);
    }
    if m == "cmpxchg" {
        fx.reads.push(regs::gpr64(0));
        fx.writes.push(regs::gpr64(0));
    }
    if matches!(
        m,
        "add" | "adc" | "sub" | "sbb" | "and" | "or" | "xor" | "cmp" | "test" | "neg" | "inc"
            | "dec" | "shl" | "shr" | "sar" | "rol" | "ror" | "imul" | "popcnt" | "lzcnt" | "tzcnt"
            | "bsf" | "bsr" | "cmpxchg" | "xadd" | "bt" | "bts" | "btr" | "btc"
            | "comiss" | "comisd" | "ucomiss" | "ucomisd" | "bzhi" | "blsi" | "blsmsk" | "blsr"
            | "andn"
    ) {
        fx.clobbers_flags = true;
    }
    if m.starts_with("cmov") || m.starts_with("set") || matches!(m, "adc" | "sbb") {
        fx.reads_flags = true;
    }
    fx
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

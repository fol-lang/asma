use crate::ir::{CfiOp, FunctionUnwind};
use crate::target::Arch;

const DW_EH_PE_PCREL_SDATA4: u8 = 0x1b;
const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
const DW_CFA_ADVANCE_LOC4: u8 = 0x04;
const DW_CFA_REMEMBER_STATE: u8 = 0x0a;
const DW_CFA_RESTORE_STATE: u8 = 0x0b;
const DW_CFA_DEF_CFA: u8 = 0x0c;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EhFrameReloc {
    pub eh_offset: u64,
    pub text_offset: i64,
}

/// Builds a DWARF `.eh_frame` section (one CIE + one FDE per function) and its PC-relative relocations.
pub fn build_eh_frame(arch: Arch, unwinds: &[FunctionUnwind]) -> (Vec<u8>, Vec<EhFrameReloc>) {
    let mut bytes = Vec::new();
    let mut relocs = Vec::new();
    if unwinds.is_empty() {
        return (bytes, relocs);
    }

    let code_align = match arch {
        Arch::Aarch64 => 4u32,
        Arch::X86_64 | Arch::Riscv64 => 1u32,
    };
    let ra_reg = match arch {
        Arch::X86_64 => 16u64,
        Arch::Aarch64 => 30u64,
        Arch::Riscv64 => 1u64,
    };

    // Emit CIE at offset 0.
    let cie_start = bytes.len();
    bytes.extend_from_slice(&0u32.to_le_bytes()); // length placeholder
    bytes.extend_from_slice(&0u32.to_le_bytes()); // CIE id = 0 in .eh_frame
    bytes.push(1); // version = 1
    bytes.extend_from_slice(b"zR\0"); // augmentation string
    push_uleb128(&mut bytes, code_align as u64);
    push_sleb128(&mut bytes, -8); // data alignment factor = -8
    push_uleb128(&mut bytes, ra_reg);
    push_uleb128(&mut bytes, 1); // augmentation data length
    bytes.push(DW_EH_PE_PCREL_SDATA4);

    match arch {
        Arch::X86_64 => {
            // CFA = rsp (DWARF reg 7) + 8; rip (reg 16) saved at CFA - 8.
            bytes.push(DW_CFA_DEF_CFA);
            push_uleb128(&mut bytes, 7);
            push_uleb128(&mut bytes, 8);
            bytes.push(0x80 | 16);
            push_uleb128(&mut bytes, 1);
        }
        Arch::Aarch64 => {
            // CFA = sp (DWARF reg 31) + 0.
            bytes.push(DW_CFA_DEF_CFA);
            push_uleb128(&mut bytes, 31);
            push_uleb128(&mut bytes, 0);
        }
        Arch::Riscv64 => {
            // CFA = sp (DWARF reg 2) + 0.
            bytes.push(DW_CFA_DEF_CFA);
            push_uleb128(&mut bytes, 2);
            push_uleb128(&mut bytes, 0);
        }
    }
    finish_record(&mut bytes, cie_start);

    // Emit one FDE per function.
    for uw in unwinds {
        if uw.func_size == 0 {
            continue;
        }
        let fde_start = bytes.len();
        bytes.extend_from_slice(&0u32.to_le_bytes()); // length placeholder
        let cie_ptr = (fde_start + 4) as u32;
        bytes.extend_from_slice(&cie_ptr.to_le_bytes());
        let pc_begin_offset = bytes.len() as u64;
        bytes.extend_from_slice(&0i32.to_le_bytes()); // relocated via PC32/PREL32
        relocs.push(EhFrameReloc {
            eh_offset: pc_begin_offset,
            text_offset: uw.func_offset as i64,
        });
        bytes.extend_from_slice(&(uw.func_size as u32).to_le_bytes());
        push_uleb128(&mut bytes, 0); // augmentation data length = 0

        let mut cur_pc = 0u32;
        for op in &uw.ops {
            let op_pc = op_offset(op);
            if op_pc > cur_pc && op_pc <= uw.func_size as u32 {
                let delta = op_pc - cur_pc;
                if delta % code_align == 0 {
                    emit_advance_loc(&mut bytes, delta / code_align);
                    cur_pc = op_pc;
                }
            }
            match *op {
                CfiOp::DefCfaOffset { cfa_offset, .. } => {
                    bytes.push(DW_CFA_DEF_CFA_OFFSET);
                    push_uleb128(&mut bytes, cfa_offset);
                }
                CfiOp::DefCfa {
                    reg, cfa_offset, ..
                } => {
                    bytes.push(DW_CFA_DEF_CFA);
                    push_uleb128(&mut bytes, reg as u64);
                    push_uleb128(&mut bytes, cfa_offset);
                }
                CfiOp::RegOffset { reg, cfa_rel, .. } => {
                    if reg < 64 && cfa_rel < 0 && (-cfa_rel) % 8 == 0 {
                        bytes.push(0x80 | reg);
                        push_uleb128(&mut bytes, (-cfa_rel / 8) as u64);
                    }
                }
                CfiOp::Restore { reg, .. } => {
                    if reg < 64 {
                        bytes.push(0xc0 | reg);
                    }
                }
                CfiOp::RememberState { .. } => bytes.push(DW_CFA_REMEMBER_STATE),
                CfiOp::RestoreState { .. } => bytes.push(DW_CFA_RESTORE_STATE),
            }
        }
        finish_record(&mut bytes, fde_start);
    }

    (bytes, relocs)
}

fn op_offset(op: &CfiOp) -> u32 {
    match *op {
        CfiOp::DefCfaOffset { offset, .. }
        | CfiOp::DefCfa { offset, .. }
        | CfiOp::RegOffset { offset, .. }
        | CfiOp::Restore { offset, .. }
        | CfiOp::RememberState { offset }
        | CfiOp::RestoreState { offset } => offset,
    }
}

fn emit_advance_loc(out: &mut Vec<u8>, units: u32) {
    if units == 0 {
        return;
    }
    if units <= 63 {
        out.push(0x40 | (units as u8));
    } else if units <= u8::MAX as u32 {
        out.push(DW_CFA_ADVANCE_LOC1);
        out.push(units as u8);
    } else if units <= u16::MAX as u32 {
        out.push(DW_CFA_ADVANCE_LOC2);
        out.extend_from_slice(&(units as u16).to_le_bytes());
    } else {
        out.push(DW_CFA_ADVANCE_LOC4);
        out.extend_from_slice(&units.to_le_bytes());
    }
}

fn finish_record(out: &mut Vec<u8>, start: usize) {
    while (out.len() - start) % 8 != 0 {
        out.push(DW_CFA_NOP);
    }
    let body_len = (out.len() - start - 4) as u32;
    out[start..start + 4].copy_from_slice(&body_len.to_le_bytes());
}

fn push_uleb128(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn push_sleb128(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if !done {
            byte |= 0x80;
        }
        out.push(byte);
        if done {
            break;
        }
    }
}

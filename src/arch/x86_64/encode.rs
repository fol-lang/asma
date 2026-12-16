use crate::arch::x86_64::regs::{hw_reg_code, needs_rex_for_low_byte};
use crate::diag::{AsmaDiag, AsmaError, Span};
use crate::ir::{Instruction, MemAddr, Operand, Reg, RegClass, RelocKind, Relocation};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct EncodedInst {
    pub bytes: Vec<u8>,
    pub reloc: Option<Relocation>,
    pub branch_fixup: Option<BranchFixup>,
}

#[derive(Debug, Clone)]
pub struct BranchFixup {
    pub target: String,
    pub offset_in_inst: usize,
    pub is_short: bool,
    pub kind: BranchKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchKind {
    Jmp,
    Jcc(u8),
    Call,
}

pub fn jcc_code(mnemonic: &str) -> Option<u8> {
    match mnemonic {
        "jo" => Some(0x0),
        "jno" => Some(0x1),
        "jb" | "jnae" | "jc" => Some(0x2),
        "jae" | "jnb" | "jnc" => Some(0x3),
        "je" | "jz" => Some(0x4),
        "jne" | "jnz" => Some(0x5),
        "jbe" | "jna" => Some(0x6),
        "ja" | "jnbe" => Some(0x7),
        "js" => Some(0x8),
        "jns" => Some(0x9),
        "jp" | "jpe" => Some(0xa),
        "jnp" | "jpo" => Some(0xb),
        "jl" | "jnge" => Some(0xc),
        "jge" | "jnl" => Some(0xd),
        "jle" | "jng" => Some(0xe),
        "jg" | "jnle" => Some(0xf),
        _ => None,
    }
}

pub fn cond_suffix_code(suffix: &str) -> Option<u8> {
    match suffix {
        "o" => Some(0x0),
        "no" => Some(0x1),
        "b" | "nae" | "c" => Some(0x2),
        "ae" | "nb" | "nc" => Some(0x3),
        "e" | "z" => Some(0x4),
        "ne" | "nz" => Some(0x5),
        "be" | "na" => Some(0x6),
        "a" | "nbe" => Some(0x7),
        "s" => Some(0x8),
        "ns" => Some(0x9),
        "p" | "pe" => Some(0xa),
        "np" | "po" => Some(0xb),
        "l" | "nge" => Some(0xc),
        "ge" | "nl" => Some(0xd),
        "le" | "ng" => Some(0xe),
        "g" | "nle" => Some(0xf),
        _ => None,
    }
}

pub fn cond_canonical_name(cc: u8) -> &'static str {
    match cc & 0xf {
        0x0 => "o",
        0x1 => "no",
        0x2 => "b",
        0x3 => "ae",
        0x4 => "e",
        0x5 => "ne",
        0x6 => "be",
        0x7 => "a",
        0x8 => "s",
        0x9 => "ns",
        0xa => "p",
        0xb => "np",
        0xc => "l",
        0xd => "ge",
        0xe => "le",
        0xf => "g",
        _ => unreachable!(),
    }
}

fn alu_ext(mnemonic: &str) -> Option<(u8, u8)> {
    match mnemonic {
        "add" => Some((0, 0x00)),
        "or" => Some((1, 0x08)),
        "adc" => Some((2, 0x10)),
        "sbb" => Some((3, 0x18)),
        "and" => Some((4, 0x20)),
        "sub" => Some((5, 0x28)),
        "xor" => Some((6, 0x30)),
        "cmp" => Some((7, 0x38)),
        _ => None,
    }
}

fn shift_ext(mnemonic: &str) -> Option<u8> {
    match mnemonic {
        "rol" => Some(0),
        "ror" => Some(1),
        "rcl" => Some(2),
        "rcr" => Some(3),
        "shl" | "sal" => Some(4),
        "shr" => Some(5),
        "sar" => Some(7),
        _ => None,
    }
}

fn err(code: &str, msg: impl Into<String>, span: Option<Span>) -> AsmaError {
    AsmaError::single(AsmaDiag::error(code, msg, span))
}

/// Encodes one x86_64 instruction. `force_near` selects 32-bit branch offsets.
pub fn encode_inst(
    inst: &Instruction,
    force_near: bool,
    labels: &HashMap<String, usize>,
) -> Result<EncodedInst, AsmaError> {
    let m = inst.mnemonic.as_str();
    let ops = &inst.operands;
    let span = inst.span;
    let mut out = Vec::with_capacity(15);
    let mut reloc: Option<Relocation> = None;

    if inst.lock {
        out.push(0xf0);
    }

    // Zero-operand instructions
    match m {
        "nop" if ops.is_empty() => {
            out.push(0x90);
            return Ok(done(out, None, None));
        }
        "pause" if ops.is_empty() => {
            out.extend_from_slice(&[0xf3, 0x90]);
            return Ok(done(out, None, None));
        }
        "ret" if ops.is_empty() => {
            out.push(0xc3);
            return Ok(done(out, None, None));
        }
        "ret" if ops.len() == 1 => {
            if let Operand::Imm(v) = ops[0] {
                out.push(0xc2);
                out.extend_from_slice(&(v as u16).to_le_bytes());
                return Ok(done(out, None, None));
            }
        }
        "syscall" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0x05]);
            return Ok(done(out, None, None));
        }
        "rdtsc" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0x31]);
            return Ok(done(out, None, None));
        }
        "cpuid" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0xa2]);
            return Ok(done(out, None, None));
        }
        "xgetbv" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0x01, 0xd0]);
            return Ok(done(out, None, None));
        }
        "ud2" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0x0b]);
            return Ok(done(out, None, None));
        }
        "int3" if ops.is_empty() => {
            out.push(0xcc);
            return Ok(done(out, None, None));
        }
        "hlt" if ops.is_empty() => {
            out.push(0xf4);
            return Ok(done(out, None, None));
        }
        "cbw" if ops.is_empty() => {
            out.extend_from_slice(&[0x66, 0x98]);
            return Ok(done(out, None, None));
        }
        "cwde" if ops.is_empty() => {
            out.push(0x98);
            return Ok(done(out, None, None));
        }
        "cdqe" if ops.is_empty() => {
            out.extend_from_slice(&[0x48, 0x98]);
            return Ok(done(out, None, None));
        }
        "cwd" if ops.is_empty() => {
            out.extend_from_slice(&[0x66, 0x99]);
            return Ok(done(out, None, None));
        }
        "cdq" if ops.is_empty() => {
            out.push(0x99);
            return Ok(done(out, None, None));
        }
        "cqo" if ops.is_empty() => {
            out.extend_from_slice(&[0x48, 0x99]);
            return Ok(done(out, None, None));
        }
        "lfence" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0xae, 0xe8]);
            return Ok(done(out, None, None));
        }
        "mfence" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0xae, 0xf0]);
            return Ok(done(out, None, None));
        }
        "sfence" if ops.is_empty() => {
            out.extend_from_slice(&[0x0f, 0xae, 0xf8]);
            return Ok(done(out, None, None));
        }
        "leave" if ops.is_empty() => {
            out.push(0xc9);
            return Ok(done(out, None, None));
        }
        _ => {}
    }

    // Branches and calls
    if m == "jmp" {
        if ops.len() != 1 {
            return Err(err("M1011", "jmp expects 1 operand", span));
        }
        return match &ops[0] {
            Operand::Label(lbl) => {
                if !labels.contains_key(lbl) && force_near {
                    out.push(0xe9);
                    let off = out.len();
                    out.extend_from_slice(&0i32.to_le_bytes());
                    return Ok(done(
                        out,
                        Some(Relocation {
                            offset: off as u64,
                            symbol: lbl.clone(),
                            kind: RelocKind::X86Plt32,
                            addend: -4,
                        }),
                        None,
                    ));
                }
                if force_near {
                    out.push(0xe9);
                    let off = out.len();
                    out.extend_from_slice(&0i32.to_le_bytes());
                    Ok(done(
                        out,
                        None,
                        Some(BranchFixup {
                            target: lbl.clone(),
                            offset_in_inst: off,
                            is_short: false,
                            kind: BranchKind::Jmp,
                        }),
                    ))
                } else {
                    out.push(0xeb);
                    let off = out.len();
                    out.push(0);
                    Ok(done(
                        out,
                        None,
                        Some(BranchFixup {
                            target: lbl.clone(),
                            offset_in_inst: off,
                            is_short: true,
                            kind: BranchKind::Jmp,
                        }),
                    ))
                }
            }
            Operand::Symbol(sym) => {
                out.push(0xe9);
                let off = out.len();
                out.extend_from_slice(&0i32.to_le_bytes());
                Ok(done(
                    out,
                    Some(Relocation {
                        offset: off as u64,
                        symbol: sym.name.clone(),
                        kind: RelocKind::X86Plt32,
                        addend: sym.addend - 4,
                    }),
                    None,
                ))
            }
            Operand::Reg(r) if r.width == 64 => {
                emit_rex_rm(&mut out, false, None, Some(r), None, span)?;
                out.push(0xff);
                out.push(modrm(3, 4, r.id));
                Ok(done(out, None, None))
            }
            Operand::Mem(mem) => {
                emit_rex_mem(&mut out, false, None, mem, span)?;
                out.push(0xff);
                emit_mem_operands(&mut out, 4, mem, 0, &mut reloc, span)?;
                Ok(done(out, reloc, None))
            }
            _ => Err(err("M1011", "invalid jmp operand", span)),
        };
    }

    if let Some(cc) = jcc_code(m) {
        if ops.len() != 1 {
            return Err(err("M1011", format!("{m} expects 1 operand"), span));
        }
        let Operand::Label(lbl) = &ops[0] else {
            return Err(err("M1011", format!("{m} requires a label operand"), span));
        };
        if force_near {
            out.push(0x0f);
            out.push(0x80 | cc);
            let off = out.len();
            out.extend_from_slice(&0i32.to_le_bytes());
            return Ok(done(
                out,
                None,
                Some(BranchFixup {
                    target: lbl.clone(),
                    offset_in_inst: off,
                    is_short: false,
                    kind: BranchKind::Jcc(cc),
                }),
            ));
        } else {
            out.push(0x70 | cc);
            let off = out.len();
            out.push(0);
            return Ok(done(
                out,
                None,
                Some(BranchFixup {
                    target: lbl.clone(),
                    offset_in_inst: off,
                    is_short: true,
                    kind: BranchKind::Jcc(cc),
                }),
            ));
        }
    }

    if m == "call" {
        if ops.len() != 1 {
            return Err(err("M1011", "call expects 1 operand", span));
        }
        return match &ops[0] {
            Operand::Symbol(sym) => {
                out.push(0xe8);
                let off = out.len();
                out.extend_from_slice(&0i32.to_le_bytes());
                Ok(done(
                    out,
                    Some(Relocation {
                        offset: off as u64,
                        symbol: sym.name.clone(),
                        kind: RelocKind::X86Plt32,
                        addend: sym.addend - 4,
                    }),
                    None,
                ))
            }
            Operand::Label(lbl) => {
                out.push(0xe8);
                let off = out.len();
                out.extend_from_slice(&0i32.to_le_bytes());
                if labels.contains_key(lbl) {
                    Ok(done(
                        out,
                        None,
                        Some(BranchFixup {
                            target: lbl.clone(),
                            offset_in_inst: off,
                            is_short: false,
                            kind: BranchKind::Call,
                        }),
                    ))
                } else {
                    Ok(done(
                        out,
                        Some(Relocation {
                            offset: off as u64,
                            symbol: lbl.clone(),
                            kind: RelocKind::X86Plt32,
                            addend: -4,
                        }),
                        None,
                    ))
                }
            }
            Operand::Reg(r) if r.width == 64 => {
                emit_rex_rm(&mut out, false, None, Some(r), None, span)?;
                out.push(0xff);
                out.push(modrm(3, 2, r.id));
                Ok(done(out, None, None))
            }
            Operand::Mem(mem) => {
                emit_rex_mem(&mut out, false, None, mem, span)?;
                out.push(0xff);
                emit_mem_operands(&mut out, 2, mem, 0, &mut reloc, span)?;
                Ok(done(out, reloc, None))
            }
            _ => Err(err("M1011", "invalid call operand", span)),
        };
    }

    // Stack push / pop
    if matches!(m, "push" | "pop") {
        if ops.len() != 1 {
            return Err(err("M1011", format!("{m} expects 1 operand"), span));
        }
        return match (&ops[0], m) {
            (Operand::Reg(r), "push") if r.width == 64 => {
                if r.id >= 8 {
                    out.push(0x41);
                }
                out.push(0x50 | (r.id & 7));
                Ok(done(out, None, None))
            }
            (Operand::Reg(r), "pop") if r.width == 64 => {
                if r.id >= 8 {
                    out.push(0x41);
                }
                out.push(0x58 | (r.id & 7));
                Ok(done(out, None, None))
            }
            (Operand::Imm(v), "push") => {
                if (-128..=127).contains(v) {
                    out.push(0x6a);
                    out.push(*v as i8 as u8);
                } else if (i32::MIN as i64..=i32::MAX as i64).contains(v) {
                    out.push(0x68);
                    out.extend_from_slice(&(*v as i32).to_le_bytes());
                } else {
                    return Err(err("M1012", "push immediate out of 32-bit range", span));
                }
                Ok(done(out, None, None))
            }
            (Operand::Mem(mem), "push") => {
                emit_rex_mem(&mut out, false, None, mem, span)?;
                out.push(0xff);
                emit_mem_operands(&mut out, 6, mem, 0, &mut reloc, span)?;
                Ok(done(out, reloc, None))
            }
            (Operand::Mem(mem), "pop") => {
                emit_rex_mem(&mut out, false, None, mem, span)?;
                out.push(0x8f);
                emit_mem_operands(&mut out, 0, mem, 0, &mut reloc, span)?;
                Ok(done(out, reloc, None))
            }
            _ => Err(err("M1011", format!("invalid {m} operand"), span)),
        };
    }

    // Single-operand unary GPR ops
    if matches!(m, "neg" | "not" | "inc" | "dec" | "mul" | "div" | "idiv") || (m == "imul" && ops.len() == 1) {
        if ops.len() != 1 {
            return Err(err("M1011", format!("{m} expects 1 operand"), span));
        }
        let (op_base, ext) = match m {
            "not" => (0xf6u8, 2u8),
            "neg" => (0xf6, 3),
            "mul" => (0xf6, 4),
            "imul" => (0xf6, 5),
            "div" => (0xf6, 6),
            "idiv" => (0xf6, 7),
            "inc" => (0xfe, 0),
            "dec" => (0xfe, 1),
            _ => unreachable!(),
        };
        match &ops[0] {
            Operand::Reg(r) if r.class == RegClass::Gpr => {
                if r.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, r.width == 64, None, Some(r), None, span)?;
                out.push(if r.width == 8 { op_base } else { op_base | 1 });
                out.push(modrm(3, ext, hw_reg_code(r)));
                return Ok(done(out, None, None));
            }
            Operand::Mem(mem) => {
                let width = mem.size_hint.ok_or_else(|| {
                    err("M1013", format!("{m} on memory requires explicit size (byte/word/dword/qword ptr)"), span)
                })?;
                if width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, width == 64, None, mem, span)?;
                out.push(if width == 8 { op_base } else { op_base | 1 });
                emit_mem_operands(&mut out, ext, mem, 0, &mut reloc, span)?;
                return Ok(done(out, reloc, None));
            }
            _ => return Err(err("M1011", format!("invalid {m} operand"), span)),
        }
    }

    // bswap
    if m == "bswap" {
        if let [Operand::Reg(r)] = ops.as_slice() {
            if !matches!(r.width, 32 | 64) {
                return Err(err("M1014", "bswap requires 32-bit or 64-bit register", span));
            }
            emit_rex_rm(&mut out, r.width == 64, None, Some(r), None, span)?;
            out.push(0x0f);
            out.push(0xc8 | (r.id & 7));
            return Ok(done(out, None, None));
        }
        return Err(err("M1011", "bswap expects 1 register operand", span));
    }

    // setcc
    if let Some(suffix) = m.strip_prefix("set") {
        if let Some(cc) = cond_suffix_code(suffix) {
            if ops.len() != 1 {
                return Err(err("M1011", format!("{m} expects 1 operand"), span));
            }
            match &ops[0] {
                Operand::Reg(r) if r.class == RegClass::Gpr && r.width == 8 => {
                    emit_rex_rm(&mut out, false, None, Some(r), None, span)?;
                    out.extend_from_slice(&[0x0f, 0x90 | cc, modrm(3, 0, hw_reg_code(r))]);
                    return Ok(done(out, None, None));
                }
                Operand::Mem(mem) => {
                    emit_rex_mem(&mut out, false, None, mem, span)?;
                    out.extend_from_slice(&[0x0f, 0x90 | cc]);
                    emit_mem_operands(&mut out, 0, mem, 0, &mut reloc, span)?;
                    return Ok(done(out, reloc, None));
                }
                _ => return Err(err("M1014", format!("{m} requires an 8-bit register or memory operand"), span)),
            }
        }
    }

    // cmovcc
    if let Some(suffix) = m.strip_prefix("cmov") {
        if let Some(cc) = cond_suffix_code(suffix) {
            return encode_reg_rm_two_byte(ops, 0x40 | cc, span, &mut out);
        }
    }

    // bsf, bsr, popcnt, lzcnt, tzcnt
    match m {
        "bsf" => return encode_reg_rm_two_byte(ops, 0xbc, span, &mut out),
        "bsr" => return encode_reg_rm_two_byte(ops, 0xbd, span, &mut out),
        "popcnt" => {
            out.push(0xf3);
            return encode_reg_rm_two_byte(ops, 0xb8, span, &mut out);
        }
        "lzcnt" => {
            out.push(0xf3);
            return encode_reg_rm_two_byte(ops, 0xbd, span, &mut out);
        }
        "tzcnt" => {
            out.push(0xf3);
            return encode_reg_rm_two_byte(ops, 0xbc, span, &mut out);
        }
        _ => {}
    }

    // bt, bts, btr, btc
    if let Some((op_r, ext_imm)) = match m {
        "bt" => Some((0xa3u8, 4u8)),
        "bts" => Some((0xab, 5)),
        "btr" => Some((0xb3, 6)),
        "btc" => Some((0xbb, 7)),
        _ => None,
    } {
        if ops.len() != 2 {
            return Err(err("M1011", format!("{m} expects 2 operands"), span));
        }
        match (&ops[0], &ops[1]) {
            (Operand::Reg(dst), Operand::Reg(src)) if dst.width == src.width && dst.width >= 16 => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, Some(src), Some(dst), None, span)?;
                out.extend_from_slice(&[0x0f, op_r, modrm(3, src.id, dst.id)]);
                return Ok(done(out, None, None));
            }
            (Operand::Reg(dst), Operand::Imm(imm)) if dst.width >= 16 => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, None, Some(dst), None, span)?;
                out.extend_from_slice(&[0x0f, 0xba, modrm(3, ext_imm, dst.id), *imm as u8]);
                return Ok(done(out, None, None));
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    // lea
    if m == "lea" {
        if let [Operand::Reg(dst), Operand::Mem(mem)] = ops.as_slice() {
            if !matches!(dst.width, 32 | 64) {
                return Err(err("M1014", "lea destination must be a 32-bit or 64-bit register", span));
            }
            emit_rex_mem(&mut out, dst.width == 64, Some(dst), mem, span)?;
            out.push(0x8d);
            emit_mem_operands(&mut out, dst.id, mem, 0, &mut reloc, span)?;
            return Ok(done(out, reloc, None));
        }
        return Err(err("M1011", "lea expects (reg, mem)", span));
    }

    // mov
    if m == "mov" {
        if ops.len() != 2 {
            return Err(err("M1011", "mov expects 2 operands", span));
        }
        return encode_mov(&ops[0], &ops[1], span, &mut out);
    }

    // movzx / movsx / movsxd
    if matches!(m, "movzx" | "movsx" | "movsxd") {
        if ops.len() != 2 {
            return Err(err("M1011", format!("{m} expects 2 operands"), span));
        }
        let Operand::Reg(dst) = &ops[0] else {
            return Err(err("M1011", format!("{m} destination must be a register"), span));
        };
        if m == "movsxd" {
            match &ops[1] {
                Operand::Reg(src) if dst.width == 64 && src.width == 32 => {
                    emit_rex_rm(&mut out, true, Some(dst), Some(src), None, span)?;
                    out.extend_from_slice(&[0x63, modrm(3, dst.id, src.id)]);
                    return Ok(done(out, None, None));
                }
                Operand::Mem(mem) if dst.width == 64 => {
                    emit_rex_mem(&mut out, true, Some(dst), mem, span)?;
                    out.push(0x63);
                    emit_mem_operands(&mut out, dst.id, mem, 0, &mut reloc, span)?;
                    return Ok(done(out, reloc, None));
                }
                _ => return Err(err("M1014", "movsxd requires (r64, r/m32)", span)),
            }
        }
        let is_sx = m == "movsx";
        let (src_width, is_mem) = match &ops[1] {
            Operand::Reg(r) => (r.width, false),
            Operand::Mem(mem) => (
                mem.size_hint.ok_or_else(|| {
                    err("M1013", format!("{m} from memory requires byte/word ptr"), span)
                })?,
                true,
            ),
            _ => return Err(err("M1011", format!("invalid source for {m}"), span)),
        };
        let op2 = match (is_sx, src_width) {
            (false, 8) => 0xb6u8,
            (false, 16) => 0xb7,
            (true, 8) => 0xbe,
            (true, 16) => 0xbf,
            _ => return Err(err("M1014", format!("{m} source width must be 8 or 16"), span)),
        };
        if dst.width == 16 {
            out.push(0x66);
        }
        if is_mem {
            let Operand::Mem(mem) = &ops[1] else { unreachable!() };
            emit_rex_mem(&mut out, dst.width == 64, Some(dst), mem, span)?;
            out.extend_from_slice(&[0x0f, op2]);
            emit_mem_operands(&mut out, dst.id, mem, 0, &mut reloc, span)?;
            return Ok(done(out, reloc, None));
        } else {
            let Operand::Reg(src) = &ops[1] else { unreachable!() };
            emit_rex_rm(&mut out, dst.width == 64, Some(dst), Some(src), None, span)?;
            out.extend_from_slice(&[0x0f, op2, modrm(3, dst.id, hw_reg_code(src))]);
            return Ok(done(out, None, None));
        }
    }

    // xchg / xadd / cmpxchg
    if m == "xchg" {
        if ops.len() != 2 {
            return Err(err("M1011", "xchg expects 2 operands", span));
        }
        match (&ops[0], &ops[1]) {
            (Operand::Reg(a), Operand::Reg(b)) if a.width == b.width => {
                if a.width >= 16 && (a.id == 0 || b.id == 0) {
                    let other = if a.id == 0 { b } else { a };
                    if a.width == 16 {
                        out.push(0x66);
                    }
                    emit_rex_rm(&mut out, a.width == 64, None, Some(other), None, span)?;
                    out.push(0x90 | (other.id & 7));
                    return Ok(done(out, None, None));
                }
                if a.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, a.width == 64, Some(a), Some(b), None, span)?;
                out.push(if a.width == 8 { 0x86 } else { 0x87 });
                out.push(modrm(3, hw_reg_code(a), hw_reg_code(b)));
                return Ok(done(out, None, None));
            }
            (Operand::Mem(mem), Operand::Reg(r)) | (Operand::Reg(r), Operand::Mem(mem)) => {
                if r.width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, r.width == 64, Some(r), mem, span)?;
                out.push(if r.width == 8 { 0x86 } else { 0x87 });
                emit_mem_operands(&mut out, hw_reg_code(r), mem, 0, &mut reloc, span)?;
                return Ok(done(out, reloc, None));
            }
            _ => return Err(err("M1011", "invalid xchg operands", span)),
        }
    }

    if matches!(m, "xadd" | "cmpxchg") {
        let op2 = if m == "xadd" { 0xc0u8 } else { 0xb0u8 };
        if ops.len() != 2 {
            return Err(err("M1011", format!("{m} expects 2 operands"), span));
        }
        match (&ops[0], &ops[1]) {
            (Operand::Reg(dst), Operand::Reg(src)) if dst.width == src.width => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, Some(src), Some(dst), None, span)?;
                out.extend_from_slice(&[
                    0x0f,
                    if dst.width == 8 { op2 } else { op2 | 1 },
                    modrm(3, hw_reg_code(src), hw_reg_code(dst)),
                ]);
                return Ok(done(out, None, None));
            }
            (Operand::Mem(mem), Operand::Reg(src)) => {
                if src.width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, src.width == 64, Some(src), mem, span)?;
                out.extend_from_slice(&[0x0f, if src.width == 8 { op2 } else { op2 | 1 }]);
                emit_mem_operands(&mut out, hw_reg_code(src), mem, 0, &mut reloc, span)?;
                return Ok(done(out, reloc, None));
            }
            _ => return Err(err("M1011", format!("invalid {m} operands"), span)),
        }
    }

    // imul (2-operand and 3-operand)
    if m == "imul" {
        match ops.as_slice() {
            [Operand::Reg(dst), Operand::Reg(src)] if dst.width == src.width && dst.width >= 16 => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, 0xaf, modrm(3, dst.id, src.id)]);
                return Ok(done(out, None, None));
            }
            [Operand::Reg(dst), Operand::Mem(mem)] if dst.width >= 16 => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, dst.width == 64, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, 0xaf]);
                emit_mem_operands(&mut out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(done(out, reloc, None));
            }
            [Operand::Reg(dst), Operand::Imm(imm)] if dst.width >= 16 => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, Some(dst), Some(dst), None, span)?;
                if (-128..=127).contains(imm) {
                    out.extend_from_slice(&[0x6b, modrm(3, dst.id, dst.id), *imm as i8 as u8]);
                } else if dst.width == 16 {
                    out.extend_from_slice(&[0x69, modrm(3, dst.id, dst.id)]);
                    out.extend_from_slice(&(*imm as i16).to_le_bytes());
                } else {
                    out.extend_from_slice(&[0x69, modrm(3, dst.id, dst.id)]);
                    out.extend_from_slice(&(*imm as i32).to_le_bytes());
                }
                return Ok(done(out, None, None));
            }
            [Operand::Reg(dst), Operand::Reg(src), Operand::Imm(imm)]
                if dst.width == src.width && dst.width >= 16 =>
            {
                if dst.width == 64 && !(i32::MIN as i64..=i32::MAX as i64).contains(imm) {
                    return Err(err("M1012", "imul immediate exceeds signed 32-bit range", span));
                }
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, Some(dst), Some(src), None, span)?;
                if (-128..=127).contains(imm) {
                    out.extend_from_slice(&[0x6b, modrm(3, dst.id, src.id), *imm as i8 as u8]);
                } else if dst.width == 16 {
                    out.extend_from_slice(&[0x69, modrm(3, dst.id, src.id)]);
                    out.extend_from_slice(&(*imm as i16).to_le_bytes());
                } else {
                    out.extend_from_slice(&[0x69, modrm(3, dst.id, src.id)]);
                    out.extend_from_slice(&(*imm as i32).to_le_bytes());
                }
                return Ok(done(out, None, None));
            }
            [Operand::Reg(dst), Operand::Mem(mem), Operand::Imm(imm)] if dst.width >= 16 => {
                if dst.width == 64 && !(i32::MIN as i64..=i32::MAX as i64).contains(imm) {
                    return Err(err("M1012", "imul immediate exceeds signed 32-bit range", span));
                }
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, dst.width == 64, Some(dst), mem, span)?;
                if (-128..=127).contains(imm) {
                    out.push(0x6b);
                    emit_mem_operands(&mut out, dst.id, mem, 1, &mut reloc, span)?;
                    out.push(*imm as i8 as u8);
                } else if dst.width == 16 {
                    out.push(0x69);
                    emit_mem_operands(&mut out, dst.id, mem, 2, &mut reloc, span)?;
                    out.extend_from_slice(&(*imm as i16).to_le_bytes());
                } else {
                    out.push(0x69);
                    emit_mem_operands(&mut out, dst.id, mem, 4, &mut reloc, span)?;
                    out.extend_from_slice(&(*imm as i32).to_le_bytes());
                }
                return Ok(done(out, reloc, None));
            }
            _ => return Err(err("M1011", "invalid imul operands", span)),
        }
    }

    // ALU group: add, or, adc, sbb, and, sub, xor, cmp
    if let Some((ext, base_op)) = alu_ext(m) {
        if ops.len() != 2 {
            return Err(err("M1011", format!("{m} expects 2 operands"), span));
        }
        return encode_alu(&ops[0], &ops[1], ext, base_op, span, &mut out);
    }

    // test
    if m == "test" {
        if ops.len() != 2 {
            return Err(err("M1011", "test expects 2 operands", span));
        }
        return match (&ops[0], &ops[1]) {
            (Operand::Reg(dst), Operand::Reg(src)) if dst.width == src.width => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, Some(src), Some(dst), None, span)?;
                out.push(if dst.width == 8 { 0x84 } else { 0x85 });
                out.push(modrm(3, hw_reg_code(src), hw_reg_code(dst)));
                Ok(done(out, None, None))
            }
            (Operand::Reg(dst), Operand::Imm(imm)) => {
                if dst.width == 64 && !(i32::MIN as i64..=i32::MAX as i64).contains(imm) {
                    return Err(err("M1012", "test immediate exceeds signed 32-bit range", span));
                }
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, None, Some(dst), None, span)?;
                if dst.width == 8 {
                    out.extend_from_slice(&[0xf6, modrm(3, 0, hw_reg_code(dst)), *imm as u8]);
                } else if dst.width == 16 {
                    out.extend_from_slice(&[0xf7, modrm(3, 0, dst.id)]);
                    out.extend_from_slice(&(*imm as u16).to_le_bytes());
                } else {
                    out.extend_from_slice(&[0xf7, modrm(3, 0, dst.id)]);
                    out.extend_from_slice(&(*imm as i32).to_le_bytes());
                }
                Ok(done(out, None, None))
            }
            (Operand::Mem(mem), Operand::Imm(imm)) => {
                let width = mem.size_hint.ok_or_else(|| {
                    err("M1013", "test on memory with immediate requires byte/word/dword/qword ptr", span)
                })?;
                if width == 64 && !(i32::MIN as i64..=i32::MAX as i64).contains(imm) {
                    return Err(err("M1012", "test immediate exceeds signed 32-bit range", span));
                }
                let imm_len = match width {
                    8 => 1,
                    16 => 2,
                    32 | 64 => 4,
                    _ => return Err(err("M1014", "unsupported memory width in test", span)),
                };
                if width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, width == 64, None, mem, span)?;
                out.push(if width == 8 { 0xf6 } else { 0xf7 });
                emit_mem_operands(&mut out, 0, mem, imm_len, &mut reloc, span)?;
                match width {
                    8 => out.push(*imm as u8),
                    16 => out.extend_from_slice(&(*imm as u16).to_le_bytes()),
                    _ => out.extend_from_slice(&(*imm as i32).to_le_bytes()),
                }
                Ok(done(out, reloc, None))
            }
            (Operand::Mem(mem), Operand::Reg(src)) => {
                if src.width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, src.width == 64, Some(src), mem, span)?;
                out.push(if src.width == 8 { 0x84 } else { 0x85 });
                emit_mem_operands(&mut out, hw_reg_code(src), mem, 0, &mut reloc, span)?;
                Ok(done(out, reloc, None))
            }
            _ => Err(err("M1011", "invalid test operands", span)),
        };
    }

    // Shifts & rotates
    if let Some(ext) = shift_ext(m) {
        if ops.len() != 2 {
            return Err(err("M1011", format!("{m} expects 2 operands"), span));
        }
        return match (&ops[0], &ops[1]) {
            (Operand::Reg(dst), Operand::Imm(1)) => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, None, Some(dst), None, span)?;
                out.push(if dst.width == 8 { 0xd0 } else { 0xd1 });
                out.push(modrm(3, ext, hw_reg_code(dst)));
                Ok(done(out, None, None))
            }
            (Operand::Reg(dst), Operand::Imm(imm)) => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, None, Some(dst), None, span)?;
                out.push(if dst.width == 8 { 0xc0 } else { 0xc1 });
                out.push(modrm(3, ext, hw_reg_code(dst)));
                out.push(*imm as u8);
                Ok(done(out, None, None))
            }
            (Operand::Reg(dst), Operand::Reg(cnt)) if cnt.name == "cl" => {
                if dst.width == 16 {
                    out.push(0x66);
                }
                emit_rex_rm(&mut out, dst.width == 64, None, Some(dst), None, span)?;
                out.push(if dst.width == 8 { 0xd2 } else { 0xd3 });
                out.push(modrm(3, ext, hw_reg_code(dst)));
                Ok(done(out, None, None))
            }
            (Operand::Mem(mem), Operand::Imm(1)) => {
                let width = mem.size_hint.ok_or_else(|| {
                    err("M1013", format!("{m} on memory requires byte/word/dword/qword ptr"), span)
                })?;
                if width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, width == 64, None, mem, span)?;
                out.push(if width == 8 { 0xd0 } else { 0xd1 });
                emit_mem_operands(&mut out, ext, mem, 0, &mut reloc, span)?;
                Ok(done(out, reloc, None))
            }
            (Operand::Mem(mem), Operand::Imm(imm)) => {
                let width = mem.size_hint.ok_or_else(|| {
                    err("M1013", format!("{m} on memory requires byte/word/dword/qword ptr"), span)
                })?;
                if width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, width == 64, None, mem, span)?;
                out.push(if width == 8 { 0xc0 } else { 0xc1 });
                emit_mem_operands(&mut out, ext, mem, 1, &mut reloc, span)?;
                out.push(*imm as u8);
                Ok(done(out, reloc, None))
            }
            (Operand::Mem(mem), Operand::Reg(cnt)) if cnt.name == "cl" => {
                let width = mem.size_hint.ok_or_else(|| {
                    err("M1013", format!("{m} on memory requires byte/word/dword/qword ptr"), span)
                })?;
                if width == 16 {
                    out.push(0x66);
                }
                emit_rex_mem(&mut out, width == 64, None, mem, span)?;
                out.push(if width == 8 { 0xd2 } else { 0xd3 });
                emit_mem_operands(&mut out, ext, mem, 0, &mut reloc, span)?;
                Ok(done(out, reloc, None))
            }
            _ => Err(err("M1011", format!("invalid shift operands for {m}"), span)),
        };
    }

    // Scalar & packed SSE2 / SSE4.2 / crypto basics
    if let Some(res) = super::vex::try_encode_vex(m, ops, span, &mut out)? {
        return Ok(res);
    }
    if let Some(res) = try_encode_sse(m, ops, span, &mut out)? {
        return Ok(res);
    }

    Err(err(
        "M1009",
        format!("unsupported x86_64 instruction '{m}'"),
        span,
    ))
}

fn encode_mov(
    dst: &Operand,
    src: &Operand,
    span: Option<Span>,
    out: &mut Vec<u8>,
) -> Result<EncodedInst, AsmaError> {
    let mut reloc = None;
    match (dst, src) {
        (Operand::Reg(d), Operand::Reg(s)) if d.class == RegClass::Gpr && s.class == RegClass::Gpr => {
            if d.width != s.width {
                return Err(err(
                    "M1014",
                    format!("width mismatch in mov: {} ({}-bit) vs {} ({}-bit)", d.name, d.width, s.name, s.width),
                    span,
                ));
            }
            if d.width == 16 {
                out.push(0x66);
            }
            emit_rex_rm(out, d.width == 64, Some(s), Some(d), None, span)?;
            out.push(if d.width == 8 { 0x88 } else { 0x89 });
            out.push(modrm(3, hw_reg_code(s), hw_reg_code(d)));
            Ok(done(std::mem::take(out), None, None))
        }
        (Operand::Reg(d), Operand::Imm(v)) if d.class == RegClass::Gpr => {
            match d.width {
                8 => {
                    emit_rex_rm(out, false, None, Some(d), None, span)?;
                    out.push(0xb0 | (hw_reg_code(d) & 7));
                    out.push(*v as u8);
                }
                16 => {
                    out.push(0x66);
                    emit_rex_rm(out, false, None, Some(d), None, span)?;
                    out.push(0xb8 | (d.id & 7));
                    out.extend_from_slice(&(*v as u16).to_le_bytes());
                }
                32 => {
                    emit_rex_rm(out, false, None, Some(d), None, span)?;
                    out.push(0xb8 | (d.id & 7));
                    out.extend_from_slice(&(*v as u32).to_le_bytes());
                }
                64 => {
                    if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 {
                        emit_rex_rm(out, true, None, Some(d), None, span)?;
                        out.push(0xc7);
                        out.push(modrm(3, 0, d.id));
                        out.extend_from_slice(&(*v as i32).to_le_bytes());
                    } else {
                        emit_rex_rm(out, true, None, Some(d), None, span)?;
                        out.push(0xb8 | (d.id & 7));
                        out.extend_from_slice(&(*v as u64).to_le_bytes());
                    }
                }
                _ => return Err(err("M1014", "unsupported register width in mov", span)),
            }
            Ok(done(std::mem::take(out), None, None))
        }
        (Operand::Reg(d), Operand::Mem(mem)) if d.class == RegClass::Gpr => {
            if let Some(hint) = mem.size_hint {
                if hint != d.width {
                    return Err(err("M1014", "memory size hint mismatches destination register width", span));
                }
            }
            if d.width == 16 {
                out.push(0x66);
            }
            emit_rex_mem(out, d.width == 64, Some(d), mem, span)?;
            out.push(if d.width == 8 { 0x8a } else { 0x8b });
            emit_mem_operands(out, hw_reg_code(d), mem, 0, &mut reloc, span)?;
            Ok(done(std::mem::take(out), reloc, None))
        }
        (Operand::Mem(mem), Operand::Reg(s)) if s.class == RegClass::Gpr => {
            if let Some(hint) = mem.size_hint {
                if hint != s.width {
                    return Err(err("M1014", "memory size hint mismatches source register width", span));
                }
            }
            if s.width == 16 {
                out.push(0x66);
            }
            emit_rex_mem(out, s.width == 64, Some(s), mem, span)?;
            out.push(if s.width == 8 { 0x88 } else { 0x89 });
            emit_mem_operands(out, hw_reg_code(s), mem, 0, &mut reloc, span)?;
            Ok(done(std::mem::take(out), reloc, None))
        }
        (Operand::Mem(mem), Operand::Imm(v)) => {
            let width = mem.size_hint.ok_or_else(|| {
                err("M1013", "mov to memory with immediate requires byte/word/dword/qword ptr", span)
            })?;
            if width == 64 && !(i32::MIN as i64..=i32::MAX as i64).contains(v) {
                return Err(err("M1012", "mov qword ptr immediate exceeds signed 32-bit range", span));
            }
            let imm_len = match width {
                8 => 1,
                16 => 2,
                32 | 64 => 4,
                _ => return Err(err("M1014", "unsupported memory width", span)),
            };
            if width == 16 {
                out.push(0x66);
            }
            emit_rex_mem(out, width == 64, None, mem, span)?;
            out.push(if width == 8 { 0xc6 } else { 0xc7 });
            emit_mem_operands(out, 0, mem, imm_len, &mut reloc, span)?;
            match width {
                8 => out.push(*v as u8),
                16 => out.extend_from_slice(&(*v as u16).to_le_bytes()),
                _ => out.extend_from_slice(&(*v as i32).to_le_bytes()),
            }
            Ok(done(std::mem::take(out), reloc, None))
        }
        _ => Err(err("M1011", "invalid operands for mov", span)),
    }
}

fn encode_alu(
    dst: &Operand,
    src: &Operand,
    ext: u8,
    base_op: u8,
    span: Option<Span>,
    out: &mut Vec<u8>,
) -> Result<EncodedInst, AsmaError> {
    let mut reloc = None;
    match (dst, src) {
        (Operand::Reg(d), Operand::Reg(s)) if d.class == RegClass::Gpr && s.class == RegClass::Gpr => {
            if d.width != s.width {
                return Err(err(
                    "M1014",
                    format!("width mismatch: {} ({}-bit) vs {} ({}-bit)", d.name, d.width, s.name, s.width),
                    span,
                ));
            }
            if d.width == 16 {
                out.push(0x66);
            }
            emit_rex_rm(out, d.width == 64, Some(s), Some(d), None, span)?;
            out.push(if d.width == 8 { base_op } else { base_op | 1 });
            out.push(modrm(3, hw_reg_code(s), hw_reg_code(d)));
            Ok(done(std::mem::take(out), None, None))
        }
        (Operand::Reg(d), Operand::Mem(mem)) if d.class == RegClass::Gpr => {
            if d.width == 16 {
                out.push(0x66);
            }
            emit_rex_mem(out, d.width == 64, Some(d), mem, span)?;
            out.push(if d.width == 8 { base_op | 2 } else { base_op | 3 });
            emit_mem_operands(out, hw_reg_code(d), mem, 0, &mut reloc, span)?;
            Ok(done(std::mem::take(out), reloc, None))
        }
        (Operand::Mem(mem), Operand::Reg(s)) if s.class == RegClass::Gpr => {
            if s.width == 16 {
                out.push(0x66);
            }
            emit_rex_mem(out, s.width == 64, Some(s), mem, span)?;
            out.push(if s.width == 8 { base_op } else { base_op | 1 });
            emit_mem_operands(out, hw_reg_code(s), mem, 0, &mut reloc, span)?;
            Ok(done(std::mem::take(out), reloc, None))
        }
        (Operand::Reg(d), Operand::Imm(v)) if d.class == RegClass::Gpr => {
            if d.width == 16 {
                out.push(0x66);
            }
            emit_rex_rm(out, d.width == 64, None, Some(d), None, span)?;
            if d.width == 8 {
                if d.id == 0 && !d.high_byte {
                    out.push(base_op | 4);
                } else {
                    out.push(0x80);
                    out.push(modrm(3, ext, hw_reg_code(d)));
                }
                out.push(*v as u8);
            } else if (-128..=127).contains(v) {
                out.push(0x83);
                out.push(modrm(3, ext, d.id));
                out.push(*v as i8 as u8);
            } else if d.width == 16 {
                if d.id == 0 {
                    out.push(base_op | 5);
                } else {
                    out.push(0x81);
                    out.push(modrm(3, ext, d.id));
                }
                out.extend_from_slice(&(*v as i16).to_le_bytes());
            } else if (i32::MIN as i64..=i32::MAX as i64).contains(v) {
                if d.id == 0 {
                    out.push(base_op | 5);
                } else {
                    out.push(0x81);
                    out.push(modrm(3, ext, d.id));
                }
                out.extend_from_slice(&(*v as i32).to_le_bytes());
            } else {
                return Err(err("M1012", "immediate exceeds signed 32-bit range", span));
            }
            Ok(done(std::mem::take(out), None, None))
        }
        (Operand::Mem(mem), Operand::Imm(v)) => {
            let width = mem.size_hint.ok_or_else(|| {
                err("M1013", "ALU immediate on memory requires byte/word/dword/qword ptr", span)
            })?;
            if width == 64 && !(i32::MIN as i64..=i32::MAX as i64).contains(v) {
                return Err(err("M1012", "ALU qword ptr immediate exceeds signed 32-bit range", span));
            }
            let short_imm = width > 8 && (-128..=127).contains(v);
            let imm_len = if width == 8 || short_imm {
                1
            } else if width == 16 {
                2
            } else {
                4
            };
            if width == 16 {
                out.push(0x66);
            }
            emit_rex_mem(out, width == 64, None, mem, span)?;
            out.push(if width == 8 {
                0x80
            } else if short_imm {
                0x83
            } else {
                0x81
            });
            emit_mem_operands(out, ext, mem, imm_len, &mut reloc, span)?;
            match imm_len {
                1 => out.push(*v as u8),
                2 => out.extend_from_slice(&(*v as i16).to_le_bytes()),
                _ => out.extend_from_slice(&(*v as i32).to_le_bytes()),
            }
            Ok(done(std::mem::take(out), reloc, None))
        }
        _ => Err(err("M1011", "invalid ALU operands", span)),
    }
}

fn encode_reg_rm_two_byte(
    ops: &[Operand],
    op2: u8,
    span: Option<Span>,
    out: &mut Vec<u8>,
) -> Result<EncodedInst, AsmaError> {
    let mut reloc = None;
    match ops {
        [Operand::Reg(dst), Operand::Reg(src)] if dst.width == src.width && dst.width >= 16 => {
            if dst.width == 16 {
                out.push(0x66);
            }
            emit_rex_rm(out, dst.width == 64, Some(dst), Some(src), None, span)?;
            out.extend_from_slice(&[0x0f, op2, modrm(3, dst.id, src.id)]);
            Ok(done(std::mem::take(out), None, None))
        }
        [Operand::Reg(dst), Operand::Mem(mem)] if dst.width >= 16 => {
            if dst.width == 16 {
                out.push(0x66);
            }
            emit_rex_mem(out, dst.width == 64, Some(dst), mem, span)?;
            out.extend_from_slice(&[0x0f, op2]);
            emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
            Ok(done(std::mem::take(out), reloc, None))
        }
        _ => Err(err("M1011", "instruction expects (r16/32/64, r/m16/32/64)", span)),
    }
}

fn try_encode_sse(
    m: &str,
    ops: &[Operand],
    span: Option<Span>,
    out: &mut Vec<u8>,
) -> Result<Option<EncodedInst>, AsmaError> {
    let mut reloc = None;
    let sse_bin: Option<(Option<u8>, u8)> = match m {
        "addss" => Some((Some(0xf3), 0x58)),
        "addsd" => Some((Some(0xf2), 0x58)),
        "subss" => Some((Some(0xf3), 0x5c)),
        "subsd" => Some((Some(0xf2), 0x5c)),
        "mulss" => Some((Some(0xf3), 0x59)),
        "mulsd" => Some((Some(0xf2), 0x59)),
        "divss" => Some((Some(0xf3), 0x5e)),
        "divsd" => Some((Some(0xf2), 0x5e)),
        "sqrtss" => Some((Some(0xf3), 0x51)),
        "sqrtsd" => Some((Some(0xf2), 0x51)),
        "minss" => Some((Some(0xf3), 0x5d)),
        "minsd" => Some((Some(0xf2), 0x5d)),
        "maxss" => Some((Some(0xf3), 0x5f)),
        "maxsd" => Some((Some(0xf2), 0x5f)),
        "ucomiss" => Some((None, 0x2e)),
        "ucomisd" => Some((Some(0x66), 0x2e)),
        "comiss" => Some((None, 0x2f)),
        "comisd" => Some((Some(0x66), 0x2f)),
        "xorps" => Some((None, 0x57)),
        "xorpd" => Some((Some(0x66), 0x57)),
        "andps" => Some((None, 0x54)),
        "andpd" => Some((Some(0x66), 0x54)),
        "andnps" => Some((None, 0x55)),
        "andnpd" => Some((Some(0x66), 0x55)),
        "orps" => Some((None, 0x56)),
        "orpd" => Some((Some(0x66), 0x56)),
        "addps" => Some((None, 0x58)),
        "addpd" => Some((Some(0x66), 0x58)),
        "subps" => Some((None, 0x5c)),
        "subpd" => Some((Some(0x66), 0x5c)),
        "mulps" => Some((None, 0x59)),
        "mulpd" => Some((Some(0x66), 0x59)),
        "pxor" => Some((Some(0x66), 0xef)),
        "pand" => Some((Some(0x66), 0xdb)),
        "pandn" => Some((Some(0x66), 0xdf)),
        "por" => Some((Some(0x66), 0xeb)),
        "paddb" => Some((Some(0x66), 0xfc)),
        "paddw" => Some((Some(0x66), 0xfd)),
        "paddd" => Some((Some(0x66), 0xfe)),
        "paddq" => Some((Some(0x66), 0xd4)),
        "psubb" => Some((Some(0x66), 0xf8)),
        "psubw" => Some((Some(0x66), 0xf9)),
        "psubd" => Some((Some(0x66), 0xfa)),
        "psubq" => Some((Some(0x66), 0xfb)),
        "pcmpeqb" => Some((Some(0x66), 0x74)),
        "pcmpeqw" => Some((Some(0x66), 0x75)),
        "pcmpeqd" => Some((Some(0x66), 0x76)),
        "pcmpgtb" => Some((Some(0x66), 0x64)),
        "punpcklbw" => Some((Some(0x66), 0x60)),
        "punpcklwd" => Some((Some(0x66), 0x61)),
        "punpckhbw" => Some((Some(0x66), 0x68)),
        "punpckhwd" => Some((Some(0x66), 0x69)),
        "packuswb" => Some((Some(0x66), 0x67)),
        "pmullw" => Some((Some(0x66), 0xd5)),
        "pmaddwd" => Some((Some(0x66), 0xf5)),
        "pminub" => Some((Some(0x66), 0xda)),
        "pmaxub" => Some((Some(0x66), 0xde)),
        "movhlps" => Some((None, 0x12)),
        "unpcklps" => Some((None, 0x14)),
        "unpcklpd" => Some((Some(0x66), 0x14)),
        "unpckhps" => Some((None, 0x15)),
        "unpckhpd" => Some((Some(0x66), 0x15)),
        "haddpd" => Some((Some(0x66), 0x7c)),
        _ => None,
    };

    if let Some((prefix, op2)) = sse_bin {
        match ops {
            [Operand::Reg(dst), Operand::Reg(src)]
                if dst.class == RegClass::Vec && src.class == RegClass::Vec =>
            {
                if let Some(p) = prefix {
                    out.push(p);
                }
                emit_rex_rm(out, false, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, op2, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Mem(mem)] if dst.class == RegClass::Vec => {
                if let Some(p) = prefix {
                    out.push(p);
                }
                emit_rex_mem(out, false, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, op2]);
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => return Err(err("M1011", format!("invalid SSE operands for {m}"), span)),
        }
    }

    // SSE imm8 ops: cmpsd/cmpss/cmppd/cmpps, pshufd/pshufhw/pshuflw, shufps/shufpd
    let sse_imm8: Option<(Option<u8>, u8)> = match m {
        "cmpps" => Some((None, 0xc2)),
        "cmppd" => Some((Some(0x66), 0xc2)),
        "cmpss" => Some((Some(0xf3), 0xc2)),
        "cmpsd" => Some((Some(0xf2), 0xc2)),
        "pshufd" => Some((Some(0x66), 0x70)),
        "pshufhw" => Some((Some(0xf3), 0x70)),
        "pshuflw" => Some((Some(0xf2), 0x70)),
        "shufps" => Some((None, 0xc6)),
        "shufpd" => Some((Some(0x66), 0xc6)),
        _ => None,
    };
    if let Some((prefix, op2)) = sse_imm8 {
        match ops {
            [Operand::Reg(dst), Operand::Reg(src), Operand::Imm(imm)]
                if dst.class == RegClass::Vec && src.class == RegClass::Vec =>
            {
                if let Some(p) = prefix {
                    out.push(p);
                }
                emit_rex_rm(out, false, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, op2, modrm(3, dst.id, src.id), *imm as u8]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Mem(mem), Operand::Imm(imm)]
                if dst.class == RegClass::Vec =>
            {
                if let Some(p) = prefix {
                    out.push(p);
                }
                emit_rex_mem(out, false, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, op2]);
                emit_mem_operands(out, dst.id, mem, 1, &mut reloc, span)?;
                out.push(*imm as u8);
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => return Err(err("M1011", format!("invalid SSE imm8 operands for {m}"), span)),
        }
    }

    // movss / movsd / movaps / movups / movdqa / movdqu
    let sse_mov: Option<(Option<u8>, u8, u8)> = match m {
        "movss" => Some((Some(0xf3), 0x10, 0x11)),
        "movsd" => Some((Some(0xf2), 0x10, 0x11)),
        "movaps" => Some((None, 0x28, 0x29)),
        "movups" => Some((None, 0x10, 0x11)),
        "movapd" => Some((Some(0x66), 0x28, 0x29)),
        "movupd" => Some((Some(0x66), 0x10, 0x11)),
        "movdqa" => Some((Some(0x66), 0x6f, 0x7f)),
        "movdqu" => Some((Some(0xf3), 0x6f, 0x7f)),
        _ => None,
    };
    if let Some((prefix, load_op, store_op)) = sse_mov {
        match ops {
            [Operand::Reg(dst), Operand::Reg(src)]
                if dst.class == RegClass::Vec && src.class == RegClass::Vec =>
            {
                if let Some(p) = prefix {
                    out.push(p);
                }
                emit_rex_rm(out, false, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, load_op, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Mem(mem)] if dst.class == RegClass::Vec => {
                if let Some(p) = prefix {
                    out.push(p);
                }
                emit_rex_mem(out, false, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, load_op]);
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            [Operand::Mem(mem), Operand::Reg(src)] if src.class == RegClass::Vec => {
                if let Some(p) = prefix {
                    out.push(p);
                }
                emit_rex_mem(out, false, Some(src), mem, span)?;
                out.extend_from_slice(&[0x0f, store_op]);
                emit_mem_operands(out, src.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    // pmovmskb r32/r64, xmm
    if m == "pmovmskb" {
        if let [Operand::Reg(dst), Operand::Reg(src)] = ops {
            if dst.class == RegClass::Gpr && matches!(dst.width, 32 | 64) && src.class == RegClass::Vec && src.width == 128 {
                out.push(0x66);
                emit_rex_rm(out, dst.width == 64, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, 0xd7, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
        }
        return Err(err("M1011", "pmovmskb expects (r32/r64, xmm)", span));
    }

    // SSE2 packed integer shift by imm8: psrlw/psraw/psllw/psrld/psrad/pslld/psrlq/psllq
    if let Some((op2, ext)) = match m {
        "psrlw" => Some((0x71u8, 2u8)),
        "psraw" => Some((0x71, 4)),
        "psllw" => Some((0x71, 6)),
        "psrld" => Some((0x72, 2)),
        "psrad" => Some((0x72, 4)),
        "pslld" => Some((0x72, 6)),
        "psrlq" => Some((0x73, 2)),
        "psllq" => Some((0x73, 6)),
        _ => None,
    } {
        if let [Operand::Reg(dst), Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Vec && dst.width == 128 {
                out.push(0x66);
                emit_rex_rm(out, false, None, Some(dst), None, span)?;
                out.extend_from_slice(&[0x0f, op2, modrm(3, ext, dst.id), *imm as u8]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
        }
        return Err(err("M1011", format!("{m} expects (xmm, imm8)"), span));
    }

    // movq / movd between GPR/mem and XMM
    if matches!(m, "movq" | "movd") {
        let rex_w = m == "movq";
        match ops {
            [Operand::Reg(dst), Operand::Reg(src)]
                if dst.class == RegClass::Vec && src.class == RegClass::Gpr =>
            {
                out.push(0x66);
                emit_rex_rm(out, rex_w, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, 0x6e, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Reg(src)]
                if dst.class == RegClass::Gpr && src.class == RegClass::Vec =>
            {
                out.push(0x66);
                emit_rex_rm(out, rex_w, Some(src), Some(dst), None, span)?;
                out.extend_from_slice(&[0x0f, 0x7e, modrm(3, src.id, dst.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Mem(mem)] if dst.class == RegClass::Vec => {
                if rex_w {
                    out.push(0xf3);
                    emit_rex_mem(out, false, Some(dst), mem, span)?;
                    out.extend_from_slice(&[0x0f, 0x7e]);
                } else {
                    out.push(0x66);
                    emit_rex_mem(out, false, Some(dst), mem, span)?;
                    out.extend_from_slice(&[0x0f, 0x6e]);
                }
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            [Operand::Mem(mem), Operand::Reg(src)] if src.class == RegClass::Vec => {
                out.push(0x66);
                emit_rex_mem(out, false, Some(src), mem, span)?;
                out.extend_from_slice(&[0x0f, if rex_w { 0xd6 } else { 0x7e }]);
                emit_mem_operands(out, src.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => {}
        }
    }

    // SSE2 scalar FP <-> FP and INT <-> FP conversions
    if let Some((prefix, op2, kind)) = match m {
        "cvtss2sd" => Some((0xf3u8, 0x5au8, 0u8)),
        "cvtsd2ss" => Some((0xf2, 0x5a, 0)),
        "cvtsi2sd" => Some((0xf2, 0x2a, 1)),
        "cvtsi2ss" => Some((0xf3, 0x2a, 1)),
        "cvttsd2si" => Some((0xf2, 0x2c, 2)),
        "cvttss2si" => Some((0xf3, 0x2c, 2)),
        _ => None,
    } {
        match (kind, ops) {
            (0, [Operand::Reg(dst), Operand::Reg(src)])
                if dst.class == RegClass::Vec && src.class == RegClass::Vec =>
            {
                out.push(prefix);
                emit_rex_rm(out, false, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, op2, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            (0, [Operand::Reg(dst), Operand::Mem(mem)]) if dst.class == RegClass::Vec => {
                out.push(prefix);
                emit_rex_mem(out, false, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, op2]);
                let mut reloc = None;
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            (1, [Operand::Reg(dst), Operand::Reg(src)])
                if dst.class == RegClass::Vec
                    && src.class == RegClass::Gpr
                    && matches!(src.width, 32 | 64) =>
            {
                out.push(prefix);
                emit_rex_rm(out, src.width == 64, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, op2, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            (1, [Operand::Reg(dst), Operand::Mem(mem)]) if dst.class == RegClass::Vec => {
                let w64 = mem.size_hint.unwrap_or(64) == 64;
                out.push(prefix);
                emit_rex_mem(out, w64, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, op2]);
                let mut reloc = None;
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            (2, [Operand::Reg(dst), Operand::Reg(src)])
                if dst.class == RegClass::Gpr
                    && matches!(dst.width, 32 | 64)
                    && src.class == RegClass::Vec =>
            {
                out.push(prefix);
                emit_rex_rm(out, dst.width == 64, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, op2, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            (2, [Operand::Reg(dst), Operand::Mem(mem)])
                if dst.class == RegClass::Gpr && matches!(dst.width, 32 | 64) =>
            {
                out.push(prefix);
                emit_rex_mem(out, dst.width == 64, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, op2]);
                let mut reloc = None;
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => {}
        }
    }

    // crc32 (SSE4.2): r32/r/m{8,16,32} and r64/r/m{8,64}
    if m == "crc32" {
        match ops {
            [Operand::Reg(dst), Operand::Reg(src)] => {
                if !matches!(dst.width, 32 | 64) {
                    return Err(err("M1014", "crc32 destination must be 32-bit or 64-bit", span));
                }
                if (dst.width == 64 && !matches!(src.width, 8 | 64))
                    || (dst.width == 32 && !matches!(src.width, 8 | 16 | 32))
                {
                    return Err(err(
                        "M1014",
                        format!("invalid crc32 operand widths ({}, {})", dst.width, src.width),
                        span,
                    ));
                }
                if src.width == 16 {
                    out.push(0x66);
                }
                out.push(0xf2);
                emit_rex_rm(out, dst.width == 64, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[
                    0x0f,
                    0x38,
                    if src.width == 8 { 0xf0 } else { 0xf1 },
                    modrm(3, dst.id, hw_reg_code(src)),
                ]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Mem(mem)] => {
                if !matches!(dst.width, 32 | 64) {
                    return Err(err("M1014", "crc32 destination must be 32-bit or 64-bit", span));
                }
                let src_w = mem.size_hint.ok_or_else(|| {
                    err(
                        "M1014",
                        "crc32 memory operand requires explicit size (byte/word/dword/qword ptr)",
                        span,
                    )
                })?;
                if (dst.width == 64 && !matches!(src_w, 8 | 64))
                    || (dst.width == 32 && !matches!(src_w, 8 | 16 | 32))
                {
                    return Err(err(
                        "M1014",
                        format!("invalid crc32 operand widths ({}, {})", dst.width, src_w),
                        span,
                    ));
                }
                if src_w == 16 {
                    out.push(0x66);
                }
                out.push(0xf2);
                emit_rex_mem(out, dst.width == 64, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, 0x38, if src_w == 8 { 0xf0 } else { 0xf1 }]);
                let mut reloc = None;
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => {}
        }
    }

    // pshufb / pmaddubsw (SSSE3) & aesenc / aesenclast / aesdec / aesdeclast (AES-NI)
    if let Some(op3) = match m {
        "pshufb" => Some(0x00u8),
        "pmaddubsw" => Some(0x04),
        "aesenc" => Some(0xdc),
        "aesenclast" => Some(0xdd),
        "aesdec" => Some(0xde),
        "aesdeclast" => Some(0xdf),
        _ => None,
    } {
        match ops {
            [Operand::Reg(dst), Operand::Reg(src)]
                if dst.class == RegClass::Vec && src.class == RegClass::Vec =>
            {
                out.push(0x66);
                emit_rex_rm(out, false, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, 0x38, op3, modrm(3, dst.id, src.id)]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Mem(mem)] if dst.class == RegClass::Vec => {
                out.push(0x66);
                emit_rex_mem(out, false, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, 0x38, op3]);
                let mut reloc = None;
                emit_mem_operands(out, dst.id, mem, 0, &mut reloc, span)?;
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => {}
        }
    }

    // pclmulqdq (CLMUL): 66 0F 3A 44 /r ib
    if m == "pclmulqdq" {
        match ops {
            [Operand::Reg(dst), Operand::Reg(src), Operand::Imm(imm)]
                if dst.class == RegClass::Vec && src.class == RegClass::Vec =>
            {
                out.push(0x66);
                emit_rex_rm(out, false, Some(dst), Some(src), None, span)?;
                out.extend_from_slice(&[0x0f, 0x3a, 0x44, modrm(3, dst.id, src.id), *imm as u8]);
                return Ok(Some(done(std::mem::take(out), None, None)));
            }
            [Operand::Reg(dst), Operand::Mem(mem), Operand::Imm(imm)]
                if dst.class == RegClass::Vec =>
            {
                out.push(0x66);
                emit_rex_mem(out, false, Some(dst), mem, span)?;
                out.extend_from_slice(&[0x0f, 0x3a, 0x44]);
                let mut reloc = None;
                emit_mem_operands(out, dst.id, mem, 1, &mut reloc, span)?;
                out.push(*imm as u8);
                return Ok(Some(done(std::mem::take(out), reloc, None)));
            }
            _ => return Err(err("M1011", "pclmulqdq expects (xmm, xmm/mem, imm8)", span)),
        }
    }

    Ok(None)
}

pub(super) fn modrm(md: u8, reg: u8, rm: u8) -> u8 {
    ((md & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
}

fn sib(scale: u8, index: u8, base: u8) -> u8 {
    let ss = match scale {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => 0,
    };
    (ss << 6) | ((index & 7) << 3) | (base & 7)
}

fn emit_rex_rm(
    out: &mut Vec<u8>,
    w: bool,
    reg: Option<&Reg>,
    rm: Option<&Reg>,
    index: Option<&Reg>,
    span: Option<Span>,
) -> Result<(), AsmaError> {
    let mut rex = 0x40u8;
    let mut needed = false;
    if w {
        rex |= 0x08;
        needed = true;
    }
    if let Some(r) = reg {
        if r.id >= 8 {
            rex |= 0x04;
            needed = true;
        }
        if needs_rex_for_low_byte(r) {
            needed = true;
        }
    }
    if let Some(x) = index {
        if x.id >= 8 {
            rex |= 0x02;
            needed = true;
        }
    }
    if let Some(b) = rm {
        if b.id >= 8 {
            rex |= 0x01;
            needed = true;
        }
        if needs_rex_for_low_byte(b) {
            needed = true;
        }
    }
    if needed {
        if reg.is_some_and(|r| r.high_byte) || rm.is_some_and(|r| r.high_byte) {
            return Err(err(
                "M1010",
                "high-byte register (ah/ch/dh/bh) cannot be combined with a REX prefix",
                span,
            ));
        }
        out.push(rex);
    }
    Ok(())
}

fn emit_rex_mem(
    out: &mut Vec<u8>,
    w: bool,
    reg: Option<&Reg>,
    mem: &MemAddr,
    span: Option<Span>,
) -> Result<(), AsmaError> {
    emit_rex_rm(out, w, reg, mem.base.as_ref(), mem.index.as_ref(), span)
}

pub(super) fn emit_mem_operands(
    out: &mut Vec<u8>,
    reg_field: u8,
    mem: &MemAddr,
    trailing_imm_bytes: i64,
    reloc: &mut Option<Relocation>,
    span: Option<Span>,
) -> Result<(), AsmaError> {
    if mem.rip_relative {
        out.push(modrm(0, reg_field, 5));
        let disp_off = out.len();
        if let Some(sym) = &mem.symbol {
            out.extend_from_slice(&0i32.to_le_bytes());
            *reloc = Some(Relocation {
                offset: disp_off as u64,
                symbol: sym.name.clone(),
                kind: RelocKind::X86Pc32,
                addend: sym.addend + mem.disp - 4 - trailing_imm_bytes,
            });
        } else {
            out.extend_from_slice(&(mem.disp as i32).to_le_bytes());
        }
        return Ok(());
    }

    if let Some(idx) = &mem.index {
        if idx.id == 4 {
            return Err(err("M1006", "rsp cannot be used as an x86_64 SIB index register", span));
        }
    }

    match (&mem.base, &mem.index) {
        (Some(base), None) => {
            let low3 = base.id & 7;
            let (md, disp_len) = if mem.disp == 0 && low3 != 5 {
                (0u8, 0usize)
            } else if (-128..=127).contains(&mem.disp) {
                (1u8, 1usize)
            } else {
                (2u8, 4usize)
            };
            out.push(modrm(md, reg_field, low3));
            if low3 == 4 {
                out.push(sib(1, 4, 4));
            }
            if disp_len == 1 {
                out.push(mem.disp as i8 as u8);
            } else if disp_len == 4 {
                out.extend_from_slice(&(mem.disp as i32).to_le_bytes());
            }
            Ok(())
        }
        (Some(base), Some(index)) => {
            let low3 = base.id & 7;
            let (md, disp_len) = if mem.disp == 0 && low3 != 5 {
                (0u8, 0usize)
            } else if (-128..=127).contains(&mem.disp) {
                (1u8, 1usize)
            } else {
                (2u8, 4usize)
            };
            out.push(modrm(md, reg_field, 4));
            out.push(sib(mem.scale, index.id, base.id));
            if disp_len == 1 {
                out.push(mem.disp as i8 as u8);
            } else if disp_len == 4 {
                out.extend_from_slice(&(mem.disp as i32).to_le_bytes());
            }
            Ok(())
        }
        (None, Some(index)) => {
            out.push(modrm(0, reg_field, 4));
            out.push(sib(mem.scale, index.id, 5));
            out.extend_from_slice(&(mem.disp as i32).to_le_bytes());
            Ok(())
        }
        (None, None) => {
            out.push(modrm(0, reg_field, 4));
            out.push(sib(1, 4, 5));
            out.extend_from_slice(&(mem.disp as i32).to_le_bytes());
            Ok(())
        }
    }
}

pub(super) fn done(bytes: Vec<u8>, reloc: Option<Relocation>, branch_fixup: Option<BranchFixup>) -> EncodedInst {
    EncodedInst {
        bytes,
        reloc,
        branch_fixup,
    }
}

use crate::diag::{AsmaDiag, AsmaError, Span};
use crate::ir::{Instruction, Operand, Reg, RelocKind, RelocModifier, Relocation};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct EncodedRvInst {
    pub words: Vec<u32>,
    pub reloc: Option<Relocation>,
}

fn err(code: &str, msg: impl Into<String>, span: Option<Span>) -> AsmaError {
    AsmaError::single(AsmaDiag::error(code, msg, span))
}

fn rn(r: &Reg) -> u32 {
    (r.id & 31) as u32
}

fn enc_r(opcode: u32, rd: u32, funct3: u32, rs1: u32, rs2: u32, funct7: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn enc_i(opcode: u32, rd: u32, funct3: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn enc_s(opcode: u32, funct3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
    let u = imm as u32;
    let hi = (u >> 5) & 0x7f;
    let lo = u & 0x1f;
    (hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (lo << 7) | opcode
}

fn enc_b(opcode: u32, funct3: u32, rs1: u32, rs2: u32, imm: i32) -> u32 {
    let u = imm as u32;
    let b12 = (u >> 12) & 1;
    let b10_5 = (u >> 5) & 0x3f;
    let b4_1 = (u >> 1) & 0xf;
    let b11 = (u >> 11) & 1;
    (b12 << 31)
        | (b10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | opcode
}

fn enc_u(opcode: u32, rd: u32, imm20: u32) -> u32 {
    ((imm20 & 0xfffff) << 12) | (rd << 7) | opcode
}

fn enc_j(opcode: u32, rd: u32, imm: i32) -> u32 {
    let u = imm as u32;
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3ff;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xff;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | opcode
}

fn encode_li_words(r: u32, v: i64) -> Vec<u32> {
    if (-2048..=2047).contains(&v) {
        return vec![enc_i(0x13, r, 0, 0, v as i32)];
    }
    if (i32::MIN as i64..=i32::MAX as i64).contains(&v) {
        let lo = (v as i32) << 20 >> 20;
        let hi = ((v as i32).wrapping_sub(lo)) >> 12;
        return vec![enc_u(0x37, r, hi as u32), enc_i(0x1b, r, 0, r, lo)];
    }
    let c0 = ((v << 52) >> 52) as i32;
    let rem0 = v.wrapping_sub(c0 as i64) >> 12;
    let c1 = ((rem0 << 52) >> 52) as i32;
    let rem1 = rem0.wrapping_sub(c1 as i64) >> 12;
    let c2 = ((rem1 << 52) >> 52) as i32;
    let rem2 = (rem1.wrapping_sub(c2 as i64) >> 12) as i32;
    let mut words = Vec::with_capacity(8);
    if (-2048..=2047).contains(&rem2) {
        words.push(enc_i(0x13, r, 0, 0, rem2));
    } else {
        let lo = rem2 << 20 >> 20;
        let hi = rem2.wrapping_sub(lo) >> 12;
        words.push(enc_u(0x37, r, hi as u32));
        if lo != 0 {
            words.push(enc_i(0x1b, r, 0, r, lo));
        }
    }
    words.push(enc_i(0x13, r, 1, r, 12));
    if c2 != 0 {
        words.push(enc_i(0x13, r, 0, r, c2));
    }
    words.push(enc_i(0x13, r, 1, r, 12));
    if c1 != 0 {
        words.push(enc_i(0x13, r, 0, r, c1));
    }
    words.push(enc_i(0x13, r, 1, r, 12));
    if c0 != 0 {
        words.push(enc_i(0x13, r, 0, r, c0));
    }
    words
}

pub fn encoded_byte_len(inst: &Instruction) -> usize {
    match inst.mnemonic.as_str() {
        "call" | "tail" => 8,
        "li" => {
            if let [_, Operand::Imm(v)] = inst.operands.as_slice() {
                encode_li_words(0, *v).len() * 4
            } else {
                4
            }
        }
        _ => 4,
    }
}

/// Encodes one RISC-V 64 instruction (or multi-word pseudo-instruction).
pub fn encode_inst(
    inst: &Instruction,
    pc: usize,
    labels: &HashMap<String, usize>,
) -> Result<EncodedRvInst, AsmaError> {
    let m = inst.mnemonic.as_str();
    let ops = &inst.operands;
    let span = inst.span;

    // Zero-operand & pseudo instructions
    match m {
        "nop" if ops.is_empty() => return Ok(one(enc_i(0x13, 0, 0, 0, 0))),
        "ret" if ops.is_empty() => return Ok(one(enc_i(0x67, 0, 0, 1, 0))),
        "ecall" if ops.is_empty() => return Ok(one(0x0000_0073)),
        "ebreak" if ops.is_empty() => return Ok(one(0x0010_0073)),
        "fence" => return Ok(one(0x0ff0_000f)),
        "mv" => {
            if let [Operand::Reg(rd), Operand::Reg(rs)] = ops.as_slice() {
                return Ok(one(enc_i(0x13, rn(rd), 0, rn(rs), 0)));
            }
        }
        "not" => {
            if let [Operand::Reg(rd), Operand::Reg(rs)] = ops.as_slice() {
                return Ok(one(enc_i(0x13, rn(rd), 4, rn(rs), -1)));
            }
        }
        "neg" => {
            if let [Operand::Reg(rd), Operand::Reg(rs)] = ops.as_slice() {
                return Ok(one(enc_r(0x33, rn(rd), 0, 0, rn(rs), 0x20)));
            }
        }
        "negw" => {
            if let [Operand::Reg(rd), Operand::Reg(rs)] = ops.as_slice() {
                return Ok(one(enc_r(0x3b, rn(rd), 0, 0, rn(rs), 0x20)));
            }
        }
        "seqz" => {
            if let [Operand::Reg(rd), Operand::Reg(rs)] = ops.as_slice() {
                return Ok(one(enc_i(0x13, rn(rd), 3, rn(rs), 1)));
            }
        }
        "snez" => {
            if let [Operand::Reg(rd), Operand::Reg(rs)] = ops.as_slice() {
                return Ok(one(enc_r(0x33, rn(rd), 3, 0, rn(rs), 0)));
            }
        }
        "li" => {
            if let [Operand::Reg(rd), Operand::Imm(v)] = ops.as_slice() {
                return Ok(EncodedRvInst {
                    words: encode_li_words(rn(rd), *v),
                    reloc: None,
                });
            }
        }
        "j" => {
            if let [Operand::Label(lbl)] = ops.as_slice() {
                let &target = labels.get(lbl).ok_or_else(|| {
                    err("M1015", format!("undefined local label '{lbl}'"), span)
                })?;
                let delta = (target as i64 - pc as i64) as i32;
                return Ok(one(enc_j(0x6f, 0, delta)));
            }
        }
        "jr" => {
            if let [Operand::Reg(rs)] = ops.as_slice() {
                return Ok(one(enc_i(0x67, 0, 0, rn(rs), 0)));
            }
        }
        "call" | "tail" => {
            let sym_name = match ops.as_slice() {
                [Operand::Symbol(sym)] => sym.name.clone(),
                [Operand::Label(lbl)] => lbl.clone(),
                _ => return Err(err("M1011", format!("{m} expects a @symbol or label"), span)),
            };
            let link_rd = if m == "call" { 1u32 } else { 0u32 };
            let tmp_reg = if m == "call" { 1u32 } else { 6u32 };
            return Ok(EncodedRvInst {
                words: vec![
                    enc_u(0x17, tmp_reg, 0),
                    enc_i(0x67, link_rd, 0, tmp_reg, 0),
                ],
                reloc: Some(Relocation {
                    offset: 0,
                    symbol: sym_name,
                    kind: RelocKind::RiscvCallPlt,
                    addend: 0,
                }),
            });
        }
        _ => {}
    }

    // U-type: lui, auipc
    if matches!(m, "lui" | "auipc") {
        let opc = if m == "lui" { 0x37u32 } else { 0x17u32 };
        match ops.as_slice() {
            [Operand::Reg(rd), Operand::Imm(imm)] => {
                return Ok(one(enc_u(opc, rn(rd), *imm as u32)));
            }
            [Operand::Reg(rd), Operand::Symbol(sym)] if m == "auipc" => {
                return Ok(EncodedRvInst {
                    words: vec![enc_u(0x17, rn(rd), 0)],
                    reloc: Some(Relocation {
                        offset: 0,
                        symbol: sym.name.clone(),
                        kind: RelocKind::RiscvPcrelHi20,
                        addend: sym.addend,
                    }),
                });
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    // JAL / JALR
    if m == "jal" {
        return match ops.as_slice() {
            [Operand::Reg(rd), Operand::Label(lbl)] => {
                let &target = labels.get(lbl).ok_or_else(|| {
                    err("M1015", format!("undefined local label '{lbl}'"), span)
                })?;
                let delta = (target as i64 - pc as i64) as i32;
                Ok(one(enc_j(0x6f, rn(rd), delta)))
            }
            [Operand::Label(lbl)] => {
                let &target = labels.get(lbl).ok_or_else(|| {
                    err("M1015", format!("undefined local label '{lbl}'"), span)
                })?;
                let delta = (target as i64 - pc as i64) as i32;
                Ok(one(enc_j(0x6f, 1, delta)))
            }
            _ => Err(err("M1011", "invalid jal operands", span)),
        };
    }
    if m == "jalr" {
        return match ops.as_slice() {
            [Operand::Reg(rd), Operand::Reg(rs1), Operand::Imm(imm)] => {
                Ok(one(enc_i(0x67, rn(rd), 0, rn(rs1), *imm as i32)))
            }
            [Operand::Reg(rd), Operand::Mem(mem)] => {
                let rs1 = mem.base.as_ref().ok_or_else(|| err("M1011", "jalr needs base reg", span))?;
                Ok(one(enc_i(0x67, rn(rd), 0, rn(rs1), mem.disp as i32)))
            }
            [Operand::Reg(rs1)] => Ok(one(enc_i(0x67, 1, 0, rn(rs1), 0))),
            _ => Err(err("M1011", "invalid jalr operands", span)),
        };
    }

    // B-type branches and standard branch pseudos
    if let Some((f3, swap)) = match m {
        "beq" => Some((0u32, false)),
        "bne" => Some((1, false)),
        "blt" => Some((4, false)),
        "bge" => Some((5, false)),
        "bltu" => Some((6, false)),
        "bgeu" => Some((7, false)),
        "bgt" => Some((4, true)),
        "ble" => Some((5, true)),
        "bgtu" => Some((6, true)),
        "bleu" => Some((7, true)),
        _ => None,
    } {
        if let [Operand::Reg(rs1), Operand::Reg(rs2), Operand::Label(lbl)] = ops.as_slice() {
            let &target = labels.get(lbl).ok_or_else(|| {
                err("M1015", format!("undefined local label '{lbl}'"), span)
            })?;
            let delta = (target as i64 - pc as i64) as i32;
            if !(-4096..=4094).contains(&delta) || (delta & 1) != 0 {
                return Err(err("M1012", "RISC-V branch displacement out of 13-bit range", span));
            }
            let (a, b) = if swap { (rn(rs2), rn(rs1)) } else { (rn(rs1), rn(rs2)) };
            return Ok(one(enc_b(0x63, f3, a, b, delta)));
        }
        return Err(err("M1011", format!("{m} expects (rs1, rs2, label)"), span));
    }
    if let Some((f3, zero_first)) = match m {
        "beqz" => Some((0u32, false)),
        "bnez" => Some((1, false)),
        "bltz" => Some((4, false)),
        "bgez" => Some((5, false)),
        "bgtz" => Some((4, true)),
        "blez" => Some((5, true)),
        _ => None,
    } {
        if let [Operand::Reg(rs), Operand::Label(lbl)] = ops.as_slice() {
            let &target = labels.get(lbl).ok_or_else(|| {
                err("M1015", format!("undefined local label '{lbl}'"), span)
            })?;
            let delta = (target as i64 - pc as i64) as i32;
            if !(-4096..=4094).contains(&delta) || (delta & 1) != 0 {
                return Err(err("M1012", "RISC-V branch displacement out of 13-bit range", span));
            }
            let (a, b) = if zero_first { (0, rn(rs)) } else { (rn(rs), 0) };
            return Ok(one(enc_b(0x63, f3, a, b, delta)));
        }
        return Err(err("M1011", format!("{m} expects (rs, label)"), span));
    }

    // Loads (I-type)
    if let Some((opc, f3)) = match m {
        "lb" => Some((0x03u32, 0u32)),
        "lh" => Some((0x03, 1)),
        "lw" => Some((0x03, 2)),
        "ld" => Some((0x03, 3)),
        "lbu" => Some((0x03, 4)),
        "lhu" => Some((0x03, 5)),
        "lwu" => Some((0x03, 6)),
        "flw" => Some((0x07, 2)),
        "fld" => Some((0x07, 3)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Mem(mem)] = ops.as_slice() {
            let base = mem.base.as_ref().ok_or_else(|| err("M1011", "load requires base reg", span))?;
            if !(-2048..=2047).contains(&mem.disp) {
                return Err(err("M1012", "load offset out of signed 12-bit range", span));
            }
            return Ok(one(enc_i(opc, rn(rd), f3, rn(base), mem.disp as i32)));
        }
        return Err(err("M1011", format!("{m} expects (rd, offset(base))"), span));
    }

    // Stores (S-type)
    if let Some((opc, f3)) = match m {
        "sb" => Some((0x23u32, 0u32)),
        "sh" => Some((0x23, 1)),
        "sw" => Some((0x23, 2)),
        "sd" => Some((0x23, 3)),
        "fsw" => Some((0x27, 2)),
        "fsd" => Some((0x27, 3)),
        _ => None,
    } {
        if let [Operand::Reg(rs2), Operand::Mem(mem)] = ops.as_slice() {
            let base = mem.base.as_ref().ok_or_else(|| err("M1011", "store requires base reg", span))?;
            if !(-2048..=2047).contains(&mem.disp) {
                return Err(err("M1012", "store offset out of signed 12-bit range", span));
            }
            return Ok(one(enc_s(opc, f3, rn(base), rn(rs2), mem.disp as i32)));
        }
        return Err(err("M1011", format!("{m} expects (rs2, offset(base))"), span));
    }

    // Immediate ALU (I-type & shifts)
    if let Some((opc, f3)) = match m {
        "addi" => Some((0x13u32, 0u32)),
        "slti" => Some((0x13, 2)),
        "sltiu" => Some((0x13, 3)),
        "xori" => Some((0x13, 4)),
        "ori" => Some((0x13, 6)),
        "andi" => Some((0x13, 7)),
        "addiw" => Some((0x1b, 0)),
        _ => None,
    } {
        match ops.as_slice() {
            [Operand::Reg(rd), Operand::Reg(rs1), Operand::Imm(imm)] => {
                if !(-2048..=2047).contains(imm) {
                    return Err(err("M1012", format!("{m} immediate {imm} out of 12-bit signed range"), span));
                }
                return Ok(one(enc_i(opc, rn(rd), f3, rn(rs1), *imm as i32)));
            }
            [Operand::Reg(rd), Operand::Reg(rs1), Operand::Symbol(sym)]
                if m == "addi" && sym.modifier == RelocModifier::PcrelLo =>
            {
                return Ok(EncodedRvInst {
                    words: vec![enc_i(0x13, rn(rd), 0, rn(rs1), 0)],
                    reloc: Some(Relocation {
                        offset: 0,
                        symbol: sym.name.clone(),
                        kind: RelocKind::RiscvPcrelLo12I,
                        addend: sym.addend,
                    }),
                });
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    if let Some((opc, f3, hi)) = match m {
        "slli" => Some((0x13u32, 1u32, 0x00u32)),
        "srli" => Some((0x13, 5, 0x00)),
        "srai" => Some((0x13, 5, 0x10)),
        "slliw" => Some((0x1b, 1, 0x00)),
        "srliw" => Some((0x1b, 5, 0x00)),
        "sraiw" => Some((0x1b, 5, 0x20)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(rs1), Operand::Imm(shamt)] = ops.as_slice() {
            let is_w = opc == 0x1b;
            let imm = if is_w {
                ((hi << 5) | ((*shamt as u32) & 0x1f)) as i32
            } else {
                ((hi << 6) | ((*shamt as u32) & 0x3f)) as i32
            };
            return Ok(one(enc_i(opc, rn(rd), f3, rn(rs1), imm)));
        }
        return Err(err("M1011", format!("{m} expects (rd, rs1, shamt)"), span));
    }

    // R-type RV64I / RV64M / Zbb
    if let Some((opc, f3, f7)) = match m {
        "add" => Some((0x33u32, 0u32, 0x00u32)),
        "sub" => Some((0x33, 0, 0x20)),
        "sll" => Some((0x33, 1, 0x00)),
        "slt" => Some((0x33, 2, 0x00)),
        "sltu" => Some((0x33, 3, 0x00)),
        "xor" => Some((0x33, 4, 0x00)),
        "srl" => Some((0x33, 5, 0x00)),
        "sra" => Some((0x33, 5, 0x20)),
        "or" => Some((0x33, 6, 0x00)),
        "and" => Some((0x33, 7, 0x00)),
        "addw" => Some((0x3b, 0, 0x00)),
        "subw" => Some((0x3b, 0, 0x20)),
        "sllw" => Some((0x3b, 1, 0x00)),
        "srlw" => Some((0x3b, 5, 0x00)),
        "sraw" => Some((0x3b, 5, 0x20)),
        "mul" => Some((0x33, 0, 0x01)),
        "mulh" => Some((0x33, 1, 0x01)),
        "mulhsu" => Some((0x33, 2, 0x01)),
        "mulhu" => Some((0x33, 3, 0x01)),
        "div" => Some((0x33, 4, 0x01)),
        "divu" => Some((0x33, 5, 0x01)),
        "rem" => Some((0x33, 6, 0x01)),
        "remu" => Some((0x33, 7, 0x01)),
        "mulw" => Some((0x3b, 0, 0x01)),
        "divw" => Some((0x3b, 4, 0x01)),
        "divuw" => Some((0x3b, 5, 0x01)),
        "remw" => Some((0x3b, 6, 0x01)),
        "remuw" => Some((0x3b, 7, 0x01)),
        "rol" => Some((0x33, 1, 0x30)),
        "ror" => Some((0x33, 5, 0x30)),
        "clmul" => Some((0x33, 1, 0x05)),
        "clmulr" => Some((0x33, 2, 0x05)),
        "clmulh" => Some((0x33, 3, 0x05)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(rs1), Operand::Reg(rs2)] = ops.as_slice() {
            return Ok(one(enc_r(opc, rn(rd), f3, rn(rs1), rn(rs2), f7)));
        }
        return Err(err("M1011", format!("{m} expects (rd, rs1, rs2)"), span));
    }

    // Zbb unary bit ops: clz, ctz, cpop, rev8, orc.b
    if let Some((f3, imm)) = match m {
        "clz" => Some((1u32, 0x600i32)),
        "ctz" => Some((1, 0x601)),
        "cpop" => Some((1, 0x602)),
        "rev8" => Some((5, 0x6b8)),
        "orc.b" => Some((5, 0x287)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(rs1)] = ops.as_slice() {
            return Ok(one(enc_i(0x13, rn(rd), f3, rn(rs1), imm)));
        }
        return Err(err("M1011", format!("{m} expects (rd, rs1)"), span));
    }

    // RV64A atomics (lr, sc, amo*)
    if let Some(w) = try_encode_atomic(m, ops, span)? {
        return Ok(one(w));
    }

    // RV64F / RV64D scalar FP
    if let Some(w) = try_encode_fp(m, ops, span)? {
        return Ok(one(w));
    }

    Err(err("M1009", format!("unsupported RISC-V 64 instruction '{m}'"), span))
}

fn try_encode_atomic(m: &str, ops: &[Operand], span: Option<Span>) -> Result<Option<u32>, AsmaError> {
    let (base_mnem, aq, rl) = if let Some(s) = m.strip_suffix(".aqrl") {
        (s, 1u32, 1u32)
    } else if let Some(s) = m.strip_suffix(".aq") {
        (s, 1, 0)
    } else if let Some(s) = m.strip_suffix(".rl") {
        (s, 0, 1)
    } else {
        (m, 0, 0)
    };
    let (op_name, f3) = if let Some(s) = base_mnem.strip_suffix(".d") {
        (s, 3u32)
    } else if let Some(s) = base_mnem.strip_suffix(".w") {
        (s, 2u32)
    } else {
        return Ok(None);
    };
    let f5 = match op_name {
        "lr" => 0x02u32,
        "sc" => 0x03,
        "amoswap" => 0x01,
        "amoadd" => 0x00,
        "amoxor" => 0x04,
        "amoand" => 0x0c,
        "amoor" => 0x08,
        "amomin" => 0x10,
        "amomax" => 0x14,
        "amominu" => 0x18,
        "amomaxu" => 0x1c,
        _ => return Ok(None),
    };
    let f7 = (f5 << 2) | (aq << 1) | rl;
    if op_name == "lr" {
        if let [Operand::Reg(rd), Operand::Mem(mem)] = ops {
            let rs1 = mem.base.as_ref().ok_or_else(|| err("M1011", "lr needs (rs1)", span))?;
            return Ok(Some(enc_r(0x2f, rn(rd), f3, rn(rs1), 0, f7)));
        }
        return Err(err("M1011", "lr expects (rd, 0(rs1))", span));
    }
    if let [Operand::Reg(rd), Operand::Reg(rs2), Operand::Mem(mem)] = ops {
        let rs1 = mem.base.as_ref().ok_or_else(|| err("M1011", "atomic needs (rs1)", span))?;
        return Ok(Some(enc_r(0x2f, rn(rd), f3, rn(rs1), rn(rs2), f7)));
    }
    Err(err("M1011", format!("{m} expects (rd, rs2, 0(rs1))"), span))
}

fn enc_r4(opc: u32, rd: u32, f3: u32, rs1: u32, rs2: u32, rs3: u32, fmt: u32) -> u32 {
    (rs3 << 27) | (fmt << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc
}

fn try_encode_fp(m: &str, ops: &[Operand], span: Option<Span>) -> Result<Option<u32>, AsmaError> {
    // Scalar FP FMA (R4-type)
    if let Some((opc, fmt)) = match m {
        "fmadd.s" => Some((0x43u32, 0u32)),
        "fmsub.s" => Some((0x47, 0)),
        "fnmsub.s" => Some((0x4b, 0)),
        "fnmadd.s" => Some((0x4f, 0)),
        "fmadd.d" => Some((0x43, 1)),
        "fmsub.d" => Some((0x47, 1)),
        "fnmsub.d" => Some((0x4b, 1)),
        "fnmadd.d" => Some((0x4f, 1)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(rs1), Operand::Reg(rs2), Operand::Reg(rs3)] = ops {
            return Ok(Some(enc_r4(opc, rn(rd), 7, rn(rs1), rn(rs2), rn(rs3), fmt)));
        }
        return Err(err("M1011", format!("{m} expects 4 FP register operands"), span));
    }

    // RVV 1.0 core: vsetvli, vle64.v, vse64.v, vfadd.vv, vfmul.vv, vfmacc.vv, vfredusum.vs, vfmv.v.f, vfmv.f.s
    if m == "vsetvli" {
        if ops.len() >= 3 {
            if let (Operand::Reg(rd), Operand::Reg(rs1)) = (&ops[0], &ops[1]) {
                let mut vtype = 0u32;
                for op in &ops[2..] {
                    match op {
                        Operand::Imm(v) => vtype |= (*v as u32) & 0x7ff,
                        Operand::Label(lbl) => match lbl.to_ascii_lowercase().as_str() {
                            "e8" => vtype |= 0 << 3,
                            "e16" => vtype |= 1 << 3,
                            "e32" => vtype |= 2 << 3,
                            "e64" => vtype |= 3 << 3,
                            "m1" => vtype |= 0,
                            "m2" => vtype |= 1,
                            "m4" => vtype |= 2,
                            "m8" => vtype |= 3,
                            "mf8" => vtype |= 5,
                            "mf4" => vtype |= 6,
                            "mf2" => vtype |= 7,
                            "ta" => vtype |= 1 << 6,
                            "ma" => vtype |= 1 << 7,
                            "tu" | "mu" => {}
                            other => return Err(err("M1011", format!("unknown vsetvli flag '{other}'"), span)),
                        },
                        _ => return Err(err("M1011", "invalid vsetvli vtype operand", span)),
                    }
                }
                return Ok(Some((vtype << 20) | (rn(rs1) << 15) | (7 << 12) | (rn(rd) << 7) | 0x57));
            }
        }
        return Err(err("M1011", "vsetvli expects (rd, rs1, e64, m1, ...)", span));
    }
    if let Some((opc, f3)) = match m {
        "vle8.v" => Some((0x07u32, 0u32)),
        "vle16.v" => Some((0x07, 5)),
        "vle32.v" => Some((0x07, 6)),
        "vle64.v" => Some((0x07, 7)),
        "vse8.v" => Some((0x27, 0)),
        "vse16.v" => Some((0x27, 5)),
        "vse32.v" => Some((0x27, 6)),
        "vse64.v" => Some((0x27, 7)),
        _ => None,
    } {
        if let [Operand::Reg(vd), Operand::Mem(mem)] = ops {
            let base = mem.base.as_ref().ok_or_else(|| err("M1011", format!("{m} needs (rs1)"), span))?;
            return Ok(Some(0x0200_0000 | (rn(base) << 15) | (f3 << 12) | (rn(vd) << 7) | opc));
        }
        return Err(err("M1011", format!("{m} expects (vreg, (base))"), span));
    }
    if m == "vmv.v.x" {
        if let [Operand::Reg(vd), Operand::Reg(rs1)] = ops {
            return Ok(Some((0x17 << 26) | (1 << 25) | (rn(rs1) << 15) | (4 << 12) | (rn(vd) << 7) | 0x57));
        }
        return Err(err("M1011", "vmv.v.x expects (vd, rs1)", span));
    }
    if m == "vmv.v.i" {
        if let [Operand::Reg(vd), Operand::Imm(imm)] = ops {
            return Ok(Some((0x17 << 26) | (1 << 25) | (((*imm as u32) & 0x1f) << 15) | (3 << 12) | (rn(vd) << 7) | 0x57));
        }
        return Err(err("M1011", "vmv.v.i expects (vd, imm5)", span));
    }
    if let Some((f6, vs1)) = match m {
        "vzext.vf2" => Some((0x12u32, 6u32)),
        "vcpop.m" => Some((0x10, 16)),
        "vfirst.m" => Some((0x10, 17)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(vs2)] = ops {
            return Ok(Some((f6 << 26) | (1 << 25) | (rn(vs2) << 20) | (vs1 << 15) | (2 << 12) | (rn(rd) << 7) | 0x57));
        }
        return Err(err("M1011", format!("{m} expects (dst, vs2)"), span));
    }
    if let Some((f6, f3)) = match m {
        "vadd.vv" => Some((0x00u32, 0u32)),
        "vsub.vv" => Some((0x02, 0)),
        "vminu.vv" => Some((0x04, 0)),
        "vmaxu.vv" => Some((0x06, 0)),
        "vand.vv" => Some((0x09, 0)),
        "vor.vv" => Some((0x0a, 0)),
        "vxor.vv" => Some((0x0b, 0)),
        "vrgather.vv" => Some((0x0c, 0)),
        "vmseq.vv" => Some((0x18, 0)),
        "vmsne.vv" => Some((0x19, 0)),
        "vsaddu.vv" => Some((0x20, 0)),
        "vmandn.mm" => Some((0x18, 2)),
        "vmand.mm" => Some((0x19, 2)),
        "vmor.mm" => Some((0x1a, 2)),
        "vmxor.mm" => Some((0x1b, 2)),
        "vmnand.mm" => Some((0x1d, 2)),
        "vmul.vv" => Some((0x25, 2)),
        "vwmulu.vv" => Some((0x38, 2)),
        "vadd.vx" => Some((0x00, 4)),
        "vsub.vx" => Some((0x02, 4)),
        "vrsub.vx" => Some((0x03, 4)),
        "vand.vx" => Some((0x09, 4)),
        "vor.vx" => Some((0x0a, 4)),
        "vxor.vx" => Some((0x0b, 4)),
        "vmseq.vx" => Some((0x18, 4)),
        "vmsne.vx" => Some((0x19, 4)),
        "vmsltu.vx" => Some((0x1a, 4)),
        "vmslt.vx" => Some((0x1b, 4)),
        "vmsleu.vx" => Some((0x1c, 4)),
        "vmsle.vx" => Some((0x1d, 4)),
        "vmsgtu.vx" => Some((0x1e, 4)),
        "vmsgt.vx" => Some((0x1f, 4)),
        _ => None,
    } {
        if let [Operand::Reg(vd), Operand::Reg(vs2), Operand::Reg(src1)] = ops {
            return Ok(Some(
                (f6 << 26) | (1 << 25) | (rn(vs2) << 20) | (rn(src1) << 15) | (f3 << 12) | (rn(vd) << 7) | 0x57,
            ));
        }
        return Err(err("M1011", format!("{m} expects 3 register operands"), span));
    }
    if let Some(f6) = match m {
        "vadd.vi" => Some(0x00u32),
        "vmseq.vi" => Some(0x18),
        "vmsgt.vi" => Some(0x1f),
        "vsll.vi" => Some(0x25),
        "vsrl.vi" => Some(0x28),
        "vnclipu.wi" => Some(0x2e),
        _ => None,
    } {
        if let [Operand::Reg(vd), Operand::Reg(vs2), Operand::Imm(imm)] = ops {
            return Ok(Some(
                (f6 << 26) | (1 << 25) | (rn(vs2) << 20) | (((*imm as u32) & 0x1f) << 15) | (3 << 12) | (rn(vd) << 7) | 0x57,
            ));
        }
        return Err(err("M1011", format!("{m} expects (vd, vs2, imm5)"), span));
    }
    if let Some((f6, f3, swap_src)) = match m {
        "vfadd.vv" => Some((0x00u32, 1u32, false)),
        "vfredusum.vs" => Some((0x01, 1, false)),
        "vfmul.vv" => Some((0x24, 1, false)),
        "vfmacc.vv" => Some((0x2c, 1, true)),
        "vwmaccu.vv" => Some((0x3c, 2, true)),
        "vwmacc.vv" => Some((0x3d, 2, true)),
        _ => None,
    } {
        if let [Operand::Reg(vd), Operand::Reg(a), Operand::Reg(b)] = ops {
            let (vs2, vs1) = if swap_src { (rn(b), rn(a)) } else { (rn(a), rn(b)) };
            return Ok(Some((f6 << 26) | (1 << 25) | (vs2 << 20) | (vs1 << 15) | (f3 << 12) | (rn(vd) << 7) | 0x57));
        }
        return Err(err("M1011", format!("{m} expects 3 vector registers"), span));
    }
    if m == "vfmv.v.f" {
        if let [Operand::Reg(vd), Operand::Reg(fs1)] = ops {
            return Ok(Some((0x17 << 26) | (1 << 25) | (rn(fs1) << 15) | (5 << 12) | (rn(vd) << 7) | 0x57));
        }
        return Err(err("M1011", "vfmv.v.f expects (vd, fs1)", span));
    }
    if m == "vfmv.f.s" {
        if let [Operand::Reg(fd), Operand::Reg(vs2)] = ops {
            return Ok(Some((0x10 << 26) | (1 << 25) | (rn(vs2) << 20) | (1 << 12) | (rn(fd) << 7) | 0x57));
        }
        return Err(err("M1011", "vfmv.f.s expects (fd, vs2)", span));
    }

    if let Some((f7, f3)) = match m {
        "fadd.s" => Some((0x00u32, 7u32)),
        "fsub.s" => Some((0x04, 7)),
        "fmul.s" => Some((0x08, 7)),
        "fdiv.s" => Some((0x0c, 7)),
        "fadd.d" => Some((0x01, 7)),
        "fsub.d" => Some((0x05, 7)),
        "fmul.d" => Some((0x09, 7)),
        "fdiv.d" => Some((0x0d, 7)),
        "fsgnj.s" => Some((0x10, 0)),
        "fsgnjn.s" => Some((0x10, 1)),
        "fsgnjx.s" => Some((0x10, 2)),
        "fsgnj.d" => Some((0x11, 0)),
        "fsgnjn.d" => Some((0x11, 1)),
        "fsgnjx.d" => Some((0x11, 2)),
        "fmin.s" => Some((0x14, 0)),
        "fmax.s" => Some((0x14, 1)),
        "fmin.d" => Some((0x15, 0)),
        "fmax.d" => Some((0x15, 1)),
        "feq.d" => Some((0x51, 2)),
        "flt.d" => Some((0x51, 1)),
        "fle.d" => Some((0x51, 0)),
        "feq.s" => Some((0x50, 2)),
        "flt.s" => Some((0x50, 1)),
        "fle.s" => Some((0x50, 0)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(rs1), Operand::Reg(rs2)] = ops {
            return Ok(Some(enc_r(0x53, rn(rd), f3, rn(rs1), rn(rs2), f7)));
        }
        return Err(err("M1011", format!("{m} expects 3 register operands"), span));
    }
    if let Some((f7, f3)) = match m {
        "fmv.s" => Some((0x10u32, 0u32)),
        "fneg.s" => Some((0x10, 1)),
        "fabs.s" => Some((0x10, 2)),
        "fmv.d" => Some((0x11, 0)),
        "fneg.d" => Some((0x11, 1)),
        "fabs.d" => Some((0x11, 2)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(rs1)] = ops {
            return Ok(Some(enc_r(0x53, rn(rd), f3, rn(rs1), rn(rs1), f7)));
        }
        return Err(err("M1011", format!("{m} expects 2 register operands"), span));
    }
    if let Some((f7, rs2, f3)) = match m {
        "fsqrt.s" => Some((0x2cu32, 0u32, 7u32)),
        "fsqrt.d" => Some((0x2d, 0, 7)),
        "fcvt.s.d" => Some((0x20, 1, 7)),
        "fcvt.d.s" => Some((0x21, 0, 7)),
        "fmv.x.w" => Some((0x70, 0, 0)),
        "fmv.w.x" => Some((0x78, 0, 0)),
        "fmv.x.d" => Some((0x71, 0, 0)),
        "fmv.d.x" => Some((0x79, 0, 0)),
        "fcvt.w.s" => Some((0x60, 0, 7)),
        "fcvt.wu.s" => Some((0x60, 1, 7)),
        "fcvt.l.s" => Some((0x60, 2, 7)),
        "fcvt.lu.s" => Some((0x60, 3, 7)),
        "fcvt.w.d" => Some((0x61, 0, 7)),
        "fcvt.wu.d" => Some((0x61, 1, 7)),
        "fcvt.l.d" => Some((0x61, 2, 7)),
        "fcvt.lu.d" => Some((0x61, 3, 7)),
        "fcvt.s.w" => Some((0x68, 0, 7)),
        "fcvt.s.wu" => Some((0x68, 1, 7)),
        "fcvt.s.l" => Some((0x68, 2, 7)),
        "fcvt.s.lu" => Some((0x68, 3, 7)),
        "fcvt.d.w" => Some((0x69, 0, 7)),
        "fcvt.d.wu" => Some((0x69, 1, 7)),
        "fcvt.d.l" => Some((0x69, 2, 7)),
        "fcvt.d.lu" => Some((0x69, 3, 7)),
        _ => None,
    } {
        if let [Operand::Reg(rd), Operand::Reg(rs1)] = ops {
            return Ok(Some(enc_r(0x53, rn(rd), f3, rn(rs1), rs2, f7)));
        }
        return Err(err("M1011", format!("{m} expects 2 register operands"), span));
    }
    Ok(None)
}

fn one(w: u32) -> EncodedRvInst {
    EncodedRvInst {
        words: vec![w],
        reloc: None,
    }
}

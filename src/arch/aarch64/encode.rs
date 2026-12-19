use crate::arch::aarch64::bitmask::encode_bitmask_imm;
use crate::diag::{AsmaDiag, AsmaError, Span};
use crate::ir::{
    CondCode, Instruction, MemIndexMode, Operand, Reg, RegClass, RelocKind, RelocModifier,
    Relocation, ShiftKind,
};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct EncodedArmInst {
    pub word: u32,
    pub reloc: Option<Relocation>,
}

fn err(code: &str, msg: impl Into<String>, span: Option<Span>) -> AsmaError {
    AsmaError::single(AsmaDiag::error(code, msg, span))
}

fn sf(r: &Reg) -> u32 {
    if r.width == 64 {
        1 << 31
    } else {
        0
    }
}

fn rnum(r: &Reg) -> u32 {
    (r.id & 31) as u32
}

/// Encodes one AArch64 32-bit instruction word with PC-relative label/reloc support.
pub fn encode_inst(
    inst: &Instruction,
    pc: usize,
    labels: &HashMap<String, usize>,
) -> Result<EncodedArmInst, AsmaError> {
    let m = inst.mnemonic.as_str();
    let ops = &inst.operands;
    let span = inst.span;

    // Zero-operand & simple control
    match m {
        "nop" if ops.is_empty() => return Ok(word(0xd503_201f)),
        "ret" => {
            let rn = match ops.as_slice() {
                [] => 30u32,
                [Operand::Reg(r)] => rnum(r),
                _ => return Err(err("M1011", "ret expects 0 or 1 register operand", span)),
            };
            return Ok(word(0xd65f_0000 | (rn << 5)));
        }
        "svc" | "brk" => {
            if let [Operand::Imm(imm)] = ops.as_slice() {
                let base = if m == "svc" {
                    0xd400_0001u32
                } else {
                    0xd420_0000u32
                };
                return Ok(word(base | (((*imm as u32) & 0xffff) << 5)));
            }
            return Err(err("M1011", format!("{m} expects #imm16"), span));
        }
        "dmb" | "dsb" | "isb" => {
            let crm = match ops.first() {
                None => 0xfu32,
                Some(Operand::Barrier(b)) => barrier_crm(b)
                    .ok_or_else(|| err("M1011", format!("unknown barrier domain '{b}'"), span))?,
                _ => {
                    return Err(err(
                        "M1011",
                        format!("invalid barrier operand for {m}"),
                        span,
                    ))
                }
            };
            let op2 = match m {
                "dsb" => 4u32,
                "dmb" => 5u32,
                _ => 6u32,
            };
            return Ok(word(0xd503_309f | (crm << 8) | (op2 << 5)));
        }
        _ => {}
    }

    // Branches: b, bl, br, blr, b.<cond>, cbz, cbnz, tbz, tbnz
    if matches!(m, "b" | "bl") {
        let op_bit = if m == "bl" { 1u32 << 31 } else { 0 };
        match ops.as_slice() {
            [Operand::Label(lbl)] => {
                if let Some(&target) = labels.get(lbl) {
                    let delta = target as i64 - pc as i64;
                    if (delta & 3) != 0 {
                        return Err(err("M1012", "branch target must be 4-byte aligned", span));
                    }
                    let imm26 = (delta >> 2) as i32;
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(err("M1012", "branch target exceeds 26-bit range", span));
                    }
                    return Ok(word(op_bit | 0x1400_0000 | ((imm26 as u32) & 0x03ff_ffff)));
                }
                return Ok(EncodedArmInst {
                    word: op_bit | 0x1400_0000,
                    reloc: Some(Relocation {
                        offset: 0,
                        symbol: lbl.clone(),
                        kind: if m == "bl" {
                            RelocKind::Aarch64Call26
                        } else {
                            RelocKind::Aarch64Jump26
                        },
                        addend: 0,
                    }),
                });
            }
            [Operand::Symbol(sym)] => {
                return Ok(EncodedArmInst {
                    word: op_bit | 0x1400_0000,
                    reloc: Some(Relocation {
                        offset: 0,
                        symbol: sym.name.clone(),
                        kind: if m == "bl" {
                            RelocKind::Aarch64Call26
                        } else {
                            RelocKind::Aarch64Jump26
                        },
                        addend: sym.addend,
                    }),
                });
            }
            _ => {
                return Err(err(
                    "M1011",
                    format!("{m} expects a label or @symbol"),
                    span,
                ))
            }
        }
    }

    if matches!(m, "br" | "blr") {
        if let [Operand::Reg(r)] = ops.as_slice() {
            let base = if m == "blr" {
                0xd63f_0000u32
            } else {
                0xd61f_0000u32
            };
            return Ok(word(base | (rnum(r) << 5)));
        }
        return Err(err("M1011", format!("{m} expects 1 register"), span));
    }

    if let Some(cond_str) = m.strip_prefix("b.") {
        if let Some(cc) = CondCode::parse(cond_str) {
            if let [Operand::Label(lbl)] = ops.as_slice() {
                let &target = labels
                    .get(lbl)
                    .ok_or_else(|| err("M1015", format!("undefined local label '{lbl}'"), span))?;
                let delta = target as i64 - pc as i64;
                if (delta & 3) != 0 {
                    return Err(err(
                        "M1012",
                        "conditional branch target must be 4-byte aligned",
                        span,
                    ));
                }
                let imm19 = (delta >> 2) as i32;
                if !(-(1 << 18)..(1 << 18)).contains(&imm19) {
                    return Err(err(
                        "M1012",
                        "conditional branch target out of 19-bit range",
                        span,
                    ));
                }
                return Ok(word(
                    0x5400_0000 | (((imm19 as u32) & 0x7_ffff) << 5) | cc.aarch64_bits(),
                ));
            }
            return Err(err("M1011", format!("{m} expects a label"), span));
        }
    }

    if matches!(m, "cbz" | "cbnz") {
        if let [Operand::Reg(rt), Operand::Label(lbl)] = ops.as_slice() {
            let &target = labels
                .get(lbl)
                .ok_or_else(|| err("M1015", format!("undefined local label '{lbl}'"), span))?;
            let delta = target as i64 - pc as i64;
            if (delta & 3) != 0 {
                return Err(err("M1012", "cbz/cbnz target must be 4-byte aligned", span));
            }
            let imm19 = (delta >> 2) as i32;
            if !(-(1 << 18)..(1 << 18)).contains(&imm19) {
                return Err(err("M1012", "cbz/cbnz target out of 19-bit range", span));
            }
            let op_bit = if m == "cbnz" { 1u32 << 24 } else { 0 };
            return Ok(word(
                sf(rt) | 0x3400_0000 | op_bit | (((imm19 as u32) & 0x7_ffff) << 5) | rnum(rt),
            ));
        }
        return Err(err("M1011", format!("{m} expects (reg, label)"), span));
    }

    if matches!(m, "tbz" | "tbnz") {
        if let [Operand::Reg(rt), Operand::Imm(bit), Operand::Label(lbl)] = ops.as_slice() {
            if !(0..=63).contains(bit) {
                return Err(err(
                    "M1012",
                    format!("tbz/tbnz bit index {bit} out of 0..=63 range"),
                    span,
                ));
            }
            let &target = labels
                .get(lbl)
                .ok_or_else(|| err("M1015", format!("undefined local label '{lbl}'"), span))?;
            let delta = target as i64 - pc as i64;
            if (delta & 3) != 0 {
                return Err(err("M1012", "tbz/tbnz target must be 4-byte aligned", span));
            }
            let imm14 = (delta >> 2) as i32;
            if !(-(1 << 13)..(1 << 13)).contains(&imm14) {
                return Err(err("M1012", "tbz/tbnz target out of 14-bit range", span));
            }
            let b5 = ((*bit as u32) >> 5) & 1;
            let b40 = (*bit as u32) & 0x1f;
            let op_bit = if m == "tbnz" { 1u32 << 24 } else { 0 };
            return Ok(word(
                (b5 << 31)
                    | 0x3600_0000
                    | op_bit
                    | (b40 << 19)
                    | (((imm14 as u32) & 0x3fff) << 5)
                    | rnum(rt),
            ));
        }
        return Err(err(
            "M1011",
            format!("{m} expects (reg, #bit, label)"),
            span,
        ));
    }

    // adr / adrp
    if matches!(m, "adr" | "adrp") {
        let op_bit = if m == "adrp" { 1u32 << 31 } else { 0 };
        match ops.as_slice() {
            [Operand::Reg(rd), Operand::Symbol(sym)] if m == "adrp" => {
                return Ok(EncodedArmInst {
                    word: op_bit | 0x1000_0000 | rnum(rd),
                    reloc: Some(Relocation {
                        offset: 0,
                        symbol: sym.name.clone(),
                        kind: RelocKind::Aarch64AdrpHi21,
                        addend: sym.addend,
                    }),
                });
            }
            [Operand::Reg(rd), Operand::Label(lbl)] if m == "adr" => {
                let &target = labels
                    .get(lbl)
                    .ok_or_else(|| err("M1015", format!("undefined local label '{lbl}'"), span))?;
                let delta = target as i64 - pc as i64;
                if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                    return Err(err("M1012", "adr target out of 21-bit signed range", span));
                }
                let immlo = (delta as u32) & 3;
                let immhi = ((delta as u32) >> 2) & 0x7_ffff;
                return Ok(word(0x1000_0000 | (immlo << 29) | (immhi << 5) | rnum(rd)));
            }
            _ => return Err(err("M1011", format!("invalid {m} operands"), span)),
        }
    }

    // mov / movz / movn / movk
    if m == "mov" {
        return match ops.as_slice() {
            [Operand::Reg(rd), Operand::Reg(rm)] if rd.width == rm.width => {
                if rd.is_sp || rm.is_sp {
                    Ok(word(sf(rd) | 0x1100_0000 | (rnum(rm) << 5) | rnum(rd)))
                } else {
                    Ok(word(sf(rd) | 0x2a00_03e0 | (rnum(rm) << 16) | rnum(rd)))
                }
            }
            [Operand::Reg(rd), Operand::Imm(imm)] => {
                let uval = if rd.width == 32 {
                    (*imm as u32) as u64
                } else {
                    *imm as u64
                };
                let max_hw = if rd.width == 32 { 2u32 } else { 4u32 };
                // Prefer single movz when value fits in one shifted 16-bit halfword
                for hw in 0..max_hw {
                    let shift = hw * 16;
                    if (uval & !(0xffffu64 << shift)) == 0 {
                        let imm16 = ((uval >> shift) & 0xffff) as u32;
                        return Ok(word(
                            sf(rd) | 0x5280_0000 | (hw << 21) | (imm16 << 5) | rnum(rd),
                        ));
                    }
                }
                // Try single movn when inverted value fits in one shifted 16-bit halfword
                let inv_val = if rd.width == 32 {
                    (!uval) & 0xffff_ffff
                } else {
                    !uval
                };
                for hw in 0..max_hw {
                    let shift = hw * 16;
                    if (inv_val & !(0xffffu64 << shift)) == 0 {
                        let imm16 = ((inv_val >> shift) & 0xffff) as u32;
                        return Ok(word(
                            sf(rd) | 0x1280_0000 | (hw << 21) | (imm16 << 5) | rnum(rd),
                        ));
                    }
                }
                if let Some((n, immr, imms)) = encode_bitmask_imm(*imm as u64, rd.width == 64) {
                    Ok(word(
                        sf(rd) | 0x3200_03e0 | (n << 22) | (immr << 16) | (imms << 10) | rnum(rd),
                    ))
                } else {
                    Err(err(
                        "M1012",
                        format!("mov immediate {imm} cannot be encoded in one AArch64 instruction; use movz/movk"),
                        span,
                    ))
                }
            }
            _ => Err(err("M1011", "invalid mov operands", span)),
        };
    }

    if matches!(m, "movz" | "movn" | "movk") {
        let opc = match m {
            "movn" => 0u32,
            "movz" => 2u32,
            _ => 3u32,
        };
        let (rd, imm, shift) = match ops.as_slice() {
            [Operand::Reg(rd), Operand::Imm(imm)] => (rd, *imm, 0u8),
            [Operand::Reg(rd), Operand::Imm(imm), Operand::Shift {
                kind: ShiftKind::Lsl,
                amount,
            }] => (rd, *imm, *amount),
            _ => return Err(err("M1011", format!("invalid {m} operands"), span)),
        };
        if shift % 16 != 0 || (rd.width == 32 && shift >= 32) || shift >= 64 {
            return Err(err(
                "M1012",
                "movz/movn/movk shift must be 0, 16, 32, or 48",
                span,
            ));
        }
        let hw = (shift / 16) as u32;
        return Ok(word(
            sf(rd)
                | (opc << 29)
                | 0x1280_0000
                | (hw << 21)
                | (((imm as u32) & 0xffff) << 5)
                | rnum(rd),
        ));
    }

    // NEON integer vector add / sub
    if matches!(m, "add" | "sub") {
        if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops.as_slice() {
            if rd.class == RegClass::Vec && rn.class == RegClass::Vec && rm.class == RegClass::Vec {
                let (q, sz) = match rd.arrangement.as_deref() {
                    Some("8b") => (0u32, 0u32),
                    Some("16b") => (1, 0),
                    Some("4h") => (0, 1),
                    Some("8h") => (1, 1),
                    Some("2s") => (0, 2),
                    Some("4s") => (1, 2),
                    Some("2d") => (1, 3),
                    _ => {
                        return Err(err(
                            "M1014",
                            "unsupported NEON arrangement for add/sub",
                            span,
                        ))
                    }
                };
                let u_bit = u32::from(m == "sub");
                return Ok(word(
                    (q << 30)
                        | (u_bit << 29)
                        | 0x0e20_8400
                        | (sz << 22)
                        | (rnum(rm) << 16)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
        }
    }

    // add / adds / sub / subs / cmp / cmn / neg / negs
    if matches!(
        m,
        "add" | "adds" | "sub" | "subs" | "cmp" | "cmn" | "neg" | "negs"
    ) {
        let (op_sub, s_bit, rd, rn, rhs, extra) = match m {
            "cmp" => match ops.as_slice() {
                [Operand::Reg(rn), rhs] => (1u32, 1u32, zero_like(rn), rn.clone(), rhs, None),
                [Operand::Reg(rn), rhs, ex] => (1, 1, zero_like(rn), rn.clone(), rhs, Some(ex)),
                _ => return Err(err("M1011", "cmp expects 2 operands", span)),
            },
            "cmn" => match ops.as_slice() {
                [Operand::Reg(rn), rhs] => (0u32, 1u32, zero_like(rn), rn.clone(), rhs, None),
                [Operand::Reg(rn), rhs, ex] => (0, 1, zero_like(rn), rn.clone(), rhs, Some(ex)),
                _ => return Err(err("M1011", "cmn expects 2 operands", span)),
            },
            "neg" | "negs" => match ops.as_slice() {
                [Operand::Reg(rd), rhs] => (
                    1u32,
                    u32::from(m == "negs"),
                    rd.clone(),
                    zero_like(rd),
                    rhs,
                    None,
                ),
                _ => return Err(err("M1011", format!("{m} expects 2 operands"), span)),
            },
            _ => {
                let op_sub = u32::from(m.starts_with("sub"));
                let s_bit = u32::from(m.ends_with('s'));
                match ops.as_slice() {
                    [Operand::Reg(rd), Operand::Reg(rn), rhs] => {
                        (op_sub, s_bit, rd.clone(), rn.clone(), rhs, None)
                    }
                    [Operand::Reg(rd), Operand::Reg(rn), rhs, ex] => {
                        (op_sub, s_bit, rd.clone(), rn.clone(), rhs, Some(ex))
                    }
                    _ => return Err(err("M1011", format!("{m} expects 3 operands"), span)),
                }
            }
        };

        match rhs {
            Operand::Imm(imm) => {
                let sh = match extra {
                    None => 0u32,
                    Some(Operand::Shift {
                        kind: ShiftKind::Lsl,
                        amount: 12,
                    }) => 1u32,
                    Some(Operand::Shift {
                        kind: ShiftKind::Lsl,
                        amount: 0,
                    }) => 0u32,
                    _ => {
                        return Err(err(
                            "M1012",
                            "add/sub immediate shift must be lsl #0 or lsl #12",
                            span,
                        ))
                    }
                };
                if *imm < 0 || *imm > 0xfff {
                    return Err(err(
                        "M1012",
                        format!("immediate {imm} out of 12-bit unsigned range"),
                        span,
                    ));
                }
                return Ok(word(
                    sf(&rd)
                        | (op_sub << 30)
                        | (s_bit << 29)
                        | 0x1100_0000
                        | (sh << 22)
                        | (((*imm as u32) & 0xfff) << 10)
                        | (rnum(&rn) << 5)
                        | rnum(&rd),
                ));
            }
            Operand::Symbol(sym)
                if sym.modifier == RelocModifier::Lo12 && op_sub == 0 && s_bit == 0 =>
            {
                return Ok(EncodedArmInst {
                    word: sf(&rd) | 0x1100_0000 | (rnum(&rn) << 5) | rnum(&rd),
                    reloc: Some(Relocation {
                        offset: 0,
                        symbol: sym.name.clone(),
                        kind: RelocKind::Aarch64AddLo12,
                        addend: sym.addend,
                    }),
                });
            }
            Operand::Reg(rm) => {
                let (shift_bits, imm6) = match extra {
                    None => (0u32, 0u32),
                    Some(Operand::Shift { kind, amount }) => {
                        let sb = match kind {
                            ShiftKind::Lsl => 0,
                            ShiftKind::Lsr => 1,
                            ShiftKind::Asr => 2,
                            _ => {
                                return Err(err(
                                    "M1012",
                                    "invalid shift for shifted register add/sub",
                                    span,
                                ))
                            }
                        };
                        (sb, (*amount as u32) & 0x3f)
                    }
                    _ => return Err(err("M1011", "invalid shift operand", span)),
                };
                return Ok(word(
                    sf(&rd)
                        | (op_sub << 30)
                        | (s_bit << 29)
                        | 0x0b00_0000
                        | (shift_bits << 22)
                        | (rnum(rm) << 16)
                        | (imm6 << 10)
                        | (rnum(&rn) << 5)
                        | rnum(&rd),
                ));
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    // NEON 128/64-bit vector bitwise ops (and, bic, orr, eor)
    if matches!(m, "and" | "bic" | "orr" | "eor") {
        if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops.as_slice() {
            if rd.class == RegClass::Vec && rn.class == RegClass::Vec && rm.class == RegClass::Vec {
                let q = u32::from(rd.arrangement.as_deref() != Some("8b"));
                let base = match m {
                    "and" => 0x0e20_1c00u32,
                    "bic" => 0x0e60_1c00,
                    "orr" => 0x0ea0_1c00,
                    _ => 0x2e20_1c00,
                };
                return Ok(word(
                    (q << 30) | base | (rnum(rm) << 16) | (rnum(rn) << 5) | rnum(rd),
                ));
            }
        }
    }

    // NEON vector integer mul
    if m == "mul" {
        if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops.as_slice() {
            if rd.class == RegClass::Vec && rn.class == RegClass::Vec && rm.class == RegClass::Vec {
                let (q, sz) = neon_q_sz(rd.arrangement.as_deref(), span)?;
                return Ok(word(
                    (q << 30)
                        | 0x0e20_9c00
                        | (sz << 22)
                        | (rnum(rm) << 16)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
        }
    }

    // Logical: and, ands, orr, eor, bic, orn, eon, tst, mvn (with optional shifted register)
    if matches!(
        m,
        "and" | "ands" | "orr" | "eor" | "bic" | "orn" | "eon" | "tst" | "mvn"
    ) {
        let (opc, n_inv, rd, rn, rhs, extra) = match m {
            "tst" => match ops.as_slice() {
                [Operand::Reg(rn), rhs] => (3u32, 0u32, zero_like(rn), rn.clone(), rhs, None),
                [Operand::Reg(rn), rhs, ex] => {
                    (3u32, 0u32, zero_like(rn), rn.clone(), rhs, Some(ex))
                }
                _ => return Err(err("M1011", "tst expects 2 operands", span)),
            },
            "mvn" => match ops.as_slice() {
                [Operand::Reg(rd), rhs] => (1u32, 1u32, rd.clone(), zero_like(rd), rhs, None),
                [Operand::Reg(rd), rhs, ex] => {
                    (1u32, 1u32, rd.clone(), zero_like(rd), rhs, Some(ex))
                }
                _ => return Err(err("M1011", "mvn expects 2 operands", span)),
            },
            _ => {
                let (opc, n_inv) = match m {
                    "and" => (0u32, 0u32),
                    "bic" => (0, 1),
                    "orr" => (1, 0),
                    "orn" => (1, 1),
                    "eor" => (2, 0),
                    "eon" => (2, 1),
                    "ands" => (3, 0),
                    _ => unreachable!(),
                };
                match ops.as_slice() {
                    [Operand::Reg(rd), Operand::Reg(rn), rhs] => {
                        (opc, n_inv, rd.clone(), rn.clone(), rhs, None)
                    }
                    [Operand::Reg(rd), Operand::Reg(rn), rhs, ex] => {
                        (opc, n_inv, rd.clone(), rn.clone(), rhs, Some(ex))
                    }
                    _ => return Err(err("M1011", format!("{m} expects 3 operands"), span)),
                }
            }
        };
        match rhs {
            Operand::Reg(rm) => {
                let (shift_bits, imm6) = match extra {
                    None => (0u32, 0u32),
                    Some(Operand::Shift { kind, amount }) => {
                        let sb = match kind {
                            ShiftKind::Lsl => 0u32,
                            ShiftKind::Lsr => 1,
                            ShiftKind::Asr => 2,
                            ShiftKind::Ror => 3,
                            _ => {
                                return Err(err(
                                    "M1012",
                                    "invalid shift for logical register op",
                                    span,
                                ))
                            }
                        };
                        (sb, (*amount as u32) & 0x3f)
                    }
                    _ => return Err(err("M1011", "invalid shift operand", span)),
                };
                return Ok(word(
                    sf(&rd)
                        | (opc << 29)
                        | 0x0a00_0000
                        | (shift_bits << 22)
                        | (n_inv << 21)
                        | (rnum(rm) << 16)
                        | (imm6 << 10)
                        | (rnum(&rn) << 5)
                        | rnum(&rd),
                ));
            }
            Operand::Imm(imm) if n_inv == 0 => {
                let (n, immr, imms) =
                    encode_bitmask_imm(*imm as u64, rd.width == 64).ok_or_else(|| {
                        err(
                            "M1012",
                            format!("immediate 0x{:x} is not a valid AArch64 bitmask", *imm),
                            span,
                        )
                    })?;
                return Ok(word(
                    sf(&rd)
                        | (opc << 29)
                        | 0x1200_0000
                        | (n << 22)
                        | (immr << 16)
                        | (imms << 10)
                        | (rnum(&rn) << 5)
                        | rnum(&rd),
                ));
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    // Bitfield extract: ubfx, sbfx
    if matches!(m, "ubfx" | "sbfx") {
        if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(lsb), Operand::Imm(width)] =
            ops.as_slice()
        {
            let is64 = rd.width == 64;
            let max_w = if is64 { 64i64 } else { 32i64 };
            if *lsb < 0 || *width <= 0 || *lsb + *width > max_w {
                return Err(err(
                    "M1012",
                    format!("{m} bitfield range ({lsb}, {width}) out of bounds"),
                    span,
                ));
            }
            let n = u32::from(is64);
            let base = if m == "ubfx" {
                0x5300_0000u32
            } else {
                0x1300_0000u32
            };
            let immr = *lsb as u32;
            let imms = (*lsb + *width - 1) as u32;
            return Ok(word(
                sf(rd)
                    | base
                    | (n << 22)
                    | (immr << 16)
                    | (imms << 10)
                    | (rnum(rn) << 5)
                    | rnum(rd),
            ));
        }
        return Err(err(
            "M1011",
            format!("{m} expects (rd, rn, #lsb, #width)"),
            span,
        ));
    }

    // Shifts: lsl, lsr, asr, ror (both reg and immediate)
    if matches!(m, "lsl" | "lsr" | "asr" | "ror") {
        match ops.as_slice() {
            [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] => {
                let op2 = match m {
                    "lsl" => 0x0u32,
                    "lsr" => 0x1,
                    "asr" => 0x2,
                    _ => 0x3,
                };
                return Ok(word(
                    sf(rd)
                        | 0x1ac0_2000
                        | (rnum(rm) << 16)
                        | (op2 << 10)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
            [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(sh)] => {
                let is64 = rd.width == 64;
                let w = if is64 { 64u32 } else { 32u32 };
                let s = (*sh as u32) & (w - 1);
                let n = u32::from(is64);
                return match m {
                    "lsl" => {
                        let immr = (w - s) % w;
                        let imms = w - 1 - s;
                        Ok(word(
                            sf(rd)
                                | 0x5300_0000
                                | (n << 22)
                                | (immr << 16)
                                | (imms << 10)
                                | (rnum(rn) << 5)
                                | rnum(rd),
                        ))
                    }
                    "lsr" => Ok(word(
                        sf(rd)
                            | 0x5300_0000
                            | (n << 22)
                            | (s << 16)
                            | ((w - 1) << 10)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    )),
                    "asr" => Ok(word(
                        sf(rd)
                            | 0x1300_0000
                            | (n << 22)
                            | (s << 16)
                            | ((w - 1) << 10)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    )),
                    _ => Ok(word(
                        sf(rd)
                            | 0x1380_0000
                            | (n << 22)
                            | (rnum(rn) << 16)
                            | (s << 10)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    )),
                };
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    // Multiply / Divide / Bit-manipulation
    match m {
        "mul" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops.as_slice() {
                return Ok(word(
                    sf(rd) | 0x1b00_7c00 | (rnum(rm) << 16) | (rnum(rn) << 5) | rnum(rd),
                ));
            }
        }
        "madd" | "msub" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm), Operand::Reg(ra)] =
                ops.as_slice()
            {
                let o0 = u32::from(m == "msub");
                return Ok(word(
                    sf(rd)
                        | 0x1b00_0000
                        | (rnum(rm) << 16)
                        | (o0 << 15)
                        | (rnum(ra) << 10)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
        }
        "umulh" | "smulh" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops.as_slice() {
                let base = if m == "umulh" {
                    0x9bc0_7c00u32
                } else {
                    0x9b40_7c00u32
                };
                return Ok(word(base | (rnum(rm) << 16) | (rnum(rn) << 5) | rnum(rd)));
            }
        }
        "crc32b" | "crc32h" | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw"
        | "crc32cx" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops.as_slice() {
                let (sf_b, c_bit, sz) = match m {
                    "crc32b" => (0u32, 0u32, 0u32),
                    "crc32h" => (0, 0, 1),
                    "crc32w" => (0, 0, 2),
                    "crc32x" => (1, 0, 3),
                    "crc32cb" => (0, 1, 0),
                    "crc32ch" => (0, 1, 1),
                    "crc32cw" => (0, 1, 2),
                    _ => (1, 1, 3),
                };
                return Ok(word(
                    (sf_b << 31)
                        | 0x1ac0_4000
                        | (rnum(rm) << 16)
                        | (c_bit << 12)
                        | (sz << 10)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
            return Err(err("M1011", format!("{m} expects (wd, wn, wm/xm)"), span));
        }
        "udiv" | "sdiv" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops.as_slice() {
                let o1 = u32::from(m == "sdiv");
                return Ok(word(
                    sf(rd)
                        | 0x1ac0_0800
                        | (rnum(rm) << 16)
                        | (o1 << 10)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
        }
        "rbit" | "rev16" | "rev32" | "rev" | "clz" | "cls" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops.as_slice() {
                let opc = match m {
                    "rbit" => 0x0u32,
                    "rev16" => 0x1,
                    "rev32" => 0x2,
                    "rev" => {
                        if rd.width == 64 {
                            0x3
                        } else {
                            0x2
                        }
                    }
                    "clz" => 0x4,
                    _ => 0x5,
                };
                return Ok(word(
                    sf(rd) | 0x5ac0_0000 | (opc << 10) | (rnum(rn) << 5) | rnum(rd),
                ));
            }
        }
        _ => {}
    }

    // Conditional select: csel, csinc, csinv, csneg, cset, cneg
    match m {
        "csel" | "csinc" | "csinv" | "csneg" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm), Operand::Cond(cc)] =
                ops.as_slice()
            {
                let (op, o2) = match m {
                    "csel" => (0u32, 0u32),
                    "csinc" => (0, 1),
                    "csinv" => (1, 0),
                    _ => (1, 1),
                };
                return Ok(word(
                    sf(rd)
                        | (op << 30)
                        | 0x1a80_0000
                        | (rnum(rm) << 16)
                        | (cc.aarch64_bits() << 12)
                        | (o2 << 10)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
        }
        "cset" => {
            if let [Operand::Reg(rd), Operand::Cond(cc)] = ops.as_slice() {
                let inv = cc.aarch64_bits() ^ 1;
                return Ok(word(sf(rd) | 0x1a9f_07e0 | (inv << 12) | rnum(rd)));
            }
        }
        "cneg" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Cond(cc)] = ops.as_slice() {
                let inv = cc.aarch64_bits() ^ 1;
                return Ok(word(
                    sf(rd)
                        | 0x5a80_0400
                        | (rnum(rn) << 16)
                        | (inv << 12)
                        | (rnum(rn) << 5)
                        | rnum(rd),
                ));
            }
        }
        _ => {}
    }

    // Load / Store single: ldr, str, ldrb, strb, ldrh, strh, ldrsw
    if matches!(
        m,
        "ldr" | "str" | "ldrb" | "strb" | "ldrh" | "strh" | "ldrsw"
    ) {
        if let [Operand::Reg(rt), Operand::Mem(mem)] = ops.as_slice() {
            let Some(base) = &mem.base else {
                return Err(err(
                    "M1011",
                    "AArch64 memory operand requires a base register",
                    span,
                ));
            };
            let (size, opc, scale) = match m {
                "strb" => (0u32, 0u32, 1i64),
                "ldrb" => (0, 1, 1),
                "strh" => (1, 0, 2),
                "ldrh" => (1, 1, 2),
                "ldrsw" => (2, 2, 4),
                "str" => {
                    if matches!(rt.class, RegClass::Fp | RegClass::Vec) {
                        return encode_fp_ldst(rt, base, mem.disp, mem.index_mode, false, span);
                    }
                    if rt.width == 64 {
                        (3, 0, 8)
                    } else {
                        (2, 0, 4)
                    }
                }
                "ldr" => {
                    if matches!(rt.class, RegClass::Fp | RegClass::Vec) {
                        return encode_fp_ldst(rt, base, mem.disp, mem.index_mode, true, span);
                    }
                    if rt.width == 64 {
                        (3, 1, 8)
                    } else {
                        (2, 1, 4)
                    }
                }
                _ => unreachable!(),
            };
            match mem.index_mode {
                MemIndexMode::Offset if mem.index.is_none() => {
                    if mem.disp >= 0 && mem.disp % scale == 0 && (mem.disp / scale) <= 0xfff {
                        let imm12 = (mem.disp / scale) as u32;
                        return Ok(word(
                            (size << 30)
                                | 0x3900_0000
                                | (opc << 22)
                                | (imm12 << 10)
                                | (rnum(base) << 5)
                                | rnum(rt),
                        ));
                    }
                    // Unscaled signed offset (-256..=255) -> LDUR/STUR encoding
                    if (-256..=255).contains(&mem.disp) {
                        let imm9 = (mem.disp as i32 as u32) & 0x1ff;
                        return Ok(word(
                            (size << 30)
                                | 0x3800_0000
                                | (opc << 22)
                                | (imm9 << 12)
                                | (rnum(base) << 5)
                                | rnum(rt),
                        ));
                    }
                    return Err(err(
                        "M1012",
                        format!("AArch64 load/store offset {} out of range", mem.disp),
                        span,
                    ));
                }
                MemIndexMode::PreIndex | MemIndexMode::PostIndex => {
                    if !(-256..=255).contains(&mem.disp) {
                        return Err(err(
                            "M1012",
                            "pre/post-index offset must be in -256..=255",
                            span,
                        ));
                    }
                    let imm9 = (mem.disp as i32 as u32) & 0x1ff;
                    let mode_bits = if mem.index_mode == MemIndexMode::PreIndex {
                        3u32
                    } else {
                        1u32
                    };
                    return Ok(word(
                        (size << 30)
                            | 0x3800_0000
                            | (opc << 22)
                            | (imm9 << 12)
                            | (mode_bits << 10)
                            | (rnum(base) << 5)
                            | rnum(rt),
                    ));
                }
                MemIndexMode::Offset => {
                    let idx = mem.index.as_ref().unwrap();
                    let (option, s_bit) = match mem.shift {
                        None => (3u32, 0u32),
                        Some((ShiftKind::Lsl, amt)) => (3, u32::from(amt > 0)),
                        Some((ShiftKind::Uxtw, amt)) => (2, u32::from(amt > 0)),
                        Some((ShiftKind::Sxtw, amt)) => (6, u32::from(amt > 0)),
                        Some((ShiftKind::Sxtx, amt)) => (7, u32::from(amt > 0)),
                        _ => return Err(err("M1012", "unsupported register-offset extend", span)),
                    };
                    return Ok(word(
                        (size << 30)
                            | 0x3820_0800
                            | (opc << 22)
                            | (rnum(idx) << 16)
                            | (option << 13)
                            | (s_bit << 12)
                            | (rnum(base) << 5)
                            | rnum(rt),
                    ));
                }
            }
        }
    }

    // Load / Store pair: ldp, stp (GPR and FP/SIMD)
    if matches!(m, "ldp" | "stp") {
        if let [Operand::Reg(rt1), Operand::Reg(rt2), Operand::Mem(mem)] = ops.as_slice() {
            let Some(base) = &mem.base else {
                return Err(err("M1011", "ldp/stp requires a base register", span));
            };
            let is_fp = matches!(rt1.class, RegClass::Fp | RegClass::Vec);
            let (opc, scale, v_bit) = if is_fp {
                match rt1.width {
                    32 => (0u32, 4i64, 1u32 << 26),
                    64 => (1u32, 8i64, 1u32 << 26),
                    128 => (2u32, 16i64, 1u32 << 26),
                    _ => {
                        return Err(err(
                            "M1014",
                            "unsupported FP register width for ldp/stp",
                            span,
                        ))
                    }
                }
            } else if rt1.width == 64 {
                (2u32, 8i64, 0u32)
            } else {
                (0u32, 4i64, 0u32)
            };
            if mem.disp % scale != 0 {
                return Err(err(
                    "M1012",
                    "ldp/stp offset must be aligned to register size",
                    span,
                ));
            }
            let imm7 = (mem.disp / scale) as i32;
            if !(-64..=63).contains(&imm7) {
                return Err(err(
                    "M1012",
                    "ldp/stp offset out of signed 7-bit scaled range",
                    span,
                ));
            }
            let l_bit = u32::from(m == "ldp");
            let mode = match mem.index_mode {
                MemIndexMode::PostIndex => 1u32,
                MemIndexMode::Offset => 2u32,
                MemIndexMode::PreIndex => 3u32,
            };
            return Ok(word(
                (opc << 30)
                    | 0x2800_0000
                    | v_bit
                    | (mode << 23)
                    | (l_bit << 22)
                    | (((imm7 as u32) & 0x7f) << 15)
                    | (rnum(rt2) << 10)
                    | (rnum(base) << 5)
                    | rnum(rt1),
            ));
        }
    }

    // Atomics: ldaxr / stlxr / ldxr / stxr
    match m {
        "ldxr" | "ldaxr" => {
            if let [Operand::Reg(rt), Operand::Mem(mem)] = ops.as_slice() {
                if let Some(base) = &mem.base {
                    let size = if rt.width == 64 { 3u32 } else { 2u32 };
                    let o0 = u32::from(m == "ldaxr");
                    return Ok(word(
                        (size << 30) | 0x085f_7c00 | (o0 << 15) | (rnum(base) << 5) | rnum(rt),
                    ));
                }
            }
        }
        "stxr" | "stlxr" => {
            if let [Operand::Reg(rs), Operand::Reg(rt), Operand::Mem(mem)] = ops.as_slice() {
                if let Some(base) = &mem.base {
                    let size = if rt.width == 64 { 3u32 } else { 2u32 };
                    let o0 = u32::from(m == "stlxr");
                    return Ok(word(
                        (size << 30)
                            | 0x0800_7c00
                            | (rnum(rs) << 16)
                            | (o0 << 15)
                            | (rnum(base) << 5)
                            | rnum(rt),
                    ));
                }
            }
        }
        _ => {}
    }

    // Scalar FP: fadd, fsub, fmul, fdiv, fsqrt, fcmp, fmov
    if let Some(w) = try_encode_fp(m, ops, span)? {
        return Ok(word(w));
    }

    Err(err(
        "M1009",
        format!("unsupported AArch64 instruction '{m}'"),
        span,
    ))
}

fn encode_fp_ldst(
    rt: &Reg,
    base: &Reg,
    disp: i64,
    index_mode: MemIndexMode,
    is_load: bool,
    span: Option<Span>,
) -> Result<EncodedArmInst, AsmaError> {
    let (size, scale, opc) = if rt.width == 128 {
        (0u32, 16i64, if is_load { 3u32 } else { 2u32 })
    } else if rt.width == 64 {
        (3u32, 8i64, u32::from(is_load))
    } else {
        (2u32, 4i64, u32::from(is_load))
    };
    match index_mode {
        MemIndexMode::Offset => {
            if disp >= 0 && disp % scale == 0 && (disp / scale) <= 0xfff {
                let imm12 = (disp / scale) as u32;
                return Ok(word(
                    (size << 30)
                        | 0x3d00_0000
                        | (opc << 22)
                        | (imm12 << 10)
                        | (rnum(base) << 5)
                        | rnum(rt),
                ));
            }
            if (-256..=255).contains(&disp) {
                let imm9 = (disp as i32 as u32) & 0x1ff;
                return Ok(word(
                    (size << 30)
                        | 0x3c00_0000
                        | (opc << 22)
                        | (imm9 << 12)
                        | (rnum(base) << 5)
                        | rnum(rt),
                ));
            }
            Err(err("M1012", "FP/SIMD load/store offset out of range", span))
        }
        MemIndexMode::PreIndex | MemIndexMode::PostIndex => {
            if !(-256..=255).contains(&disp) {
                return Err(err(
                    "M1012",
                    "FP/SIMD pre/post-index offset must be in -256..=255",
                    span,
                ));
            }
            let imm9 = (disp as i32 as u32) & 0x1ff;
            let mode_bits = if index_mode == MemIndexMode::PreIndex {
                3u32
            } else {
                1u32
            };
            Ok(word(
                (size << 30)
                    | 0x3c00_0000
                    | (opc << 22)
                    | (imm9 << 12)
                    | (mode_bits << 10)
                    | (rnum(base) << 5)
                    | rnum(rt),
            ))
        }
    }
}

fn try_encode_fp(m: &str, ops: &[Operand], span: Option<Span>) -> Result<Option<u32>, AsmaError> {
    match m {
        "movi" => {
            if let [Operand::Reg(rd), Operand::Imm(imm)] = ops {
                if *imm == 0 && rd.class == RegClass::Fp && rd.width == 64 {
                    return Ok(Some(0x2f00_e400 | rnum(rd)));
                }
                if *imm == 0 && rd.class == RegClass::Vec && rd.arrangement.as_deref() == Some("2d")
                {
                    return Ok(Some(0x6f00_e400 | rnum(rd)));
                }
                if rd.class == RegClass::Vec
                    && matches!(rd.arrangement.as_deref(), Some("8b" | "16b"))
                {
                    let q = u32::from(rd.arrangement.as_deref() == Some("16b"));
                    let u = (*imm as u32) & 0xff;
                    let abc = (u >> 5) & 7;
                    let defgh = u & 0x1f;
                    return Ok(Some(
                        (q << 30) | 0x0f00_e400 | (abc << 16) | (defgh << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                "movi expects (d_reg, #0), (v_reg.2d, #0), or (v_reg.{8b,16b}, #imm8)",
                span,
            ));
        }
        "dup" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Vec && rn.class == RegClass::Gpr {
                    let (q, sz) = neon_q_sz(rd.arrangement.as_deref(), span)?;
                    let imm5 = 1u32 << sz;
                    return Ok(Some(
                        (q << 30) | 0x0e00_0c00 | (imm5 << 16) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err("M1011", "dup expects (v_reg.arr, gpr)", span));
        }
        "cmeq" | "cmgt" | "cmhi" | "cmhs" | "umin" | "umax" | "uqadd" | "zip1" | "zip2"
        | "uzp1" | "uzp2" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops {
                if rd.class == RegClass::Vec
                    && rn.class == RegClass::Vec
                    && rm.class == RegClass::Vec
                {
                    let (q, sz) = neon_q_sz(rd.arrangement.as_deref(), span)?;
                    let base = match m {
                        "cmeq" => 0x2e20_8c00u32,
                        "cmgt" => 0x0e20_3400,
                        "cmhi" => 0x2e20_3400,
                        "cmhs" => 0x2e20_3c00,
                        "umin" => 0x2e20_6c00,
                        "umax" => 0x2e20_6400,
                        "uqadd" => 0x2e20_0c00,
                        "zip1" => 0x0e00_3800,
                        "zip2" => 0x0e00_7800,
                        "uzp1" => 0x0e00_1800,
                        _ => 0x0e00_5800,
                    };
                    return Ok(Some(
                        (q << 30)
                            | base
                            | (sz << 22)
                            | (rnum(rm) << 16)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("{m} expects 3 NEON vector registers"),
                span,
            ));
        }
        "tbl" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops {
                if rd.class == RegClass::Vec
                    && rn.class == RegClass::Vec
                    && rm.class == RegClass::Vec
                {
                    let q = u32::from(rd.arrangement.as_deref() == Some("16b"));
                    return Ok(Some(
                        (q << 30) | 0x0e00_0000 | (rnum(rm) << 16) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                "tbl expects (vd.{8b,16b}, vn.16b, vm.{8b,16b})",
                span,
            ));
        }
        "umull" | "umull2" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops {
                if rd.class == RegClass::Vec
                    && rn.class == RegClass::Vec
                    && rm.class == RegClass::Vec
                {
                    let q = u32::from(m == "umull2");
                    let sz = match rd.arrangement.as_deref() {
                        Some("8h") => 0u32,
                        Some("4s") => 1,
                        Some("2d") => 2,
                        _ => {
                            return Err(err(
                                "M1011",
                                format!("{m} expects (vd.{{8h,4s,2d}}, vn, vm)"),
                                span,
                            ));
                        }
                    };
                    return Ok(Some(
                        (q << 30)
                            | (sz << 22)
                            | 0x2e20_c000
                            | (rnum(rm) << 16)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("{m} expects (vd.{{8h,4s,2d}}, vn, vm)"),
                span,
            ));
        }
        "uxtl" | "uxtl2" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Vec && rn.class == RegClass::Vec {
                    let q = u32::from(m == "uxtl2");
                    let immh = match rd.arrangement.as_deref() {
                        Some("8h") => 0b0001u32,
                        Some("4s") => 0b0010,
                        Some("2d") => 0b0100,
                        _ => {
                            return Err(err(
                                "M1011",
                                format!("{m} expects (vd.{{8h,4s,2d}}, vn)"),
                                span,
                            ));
                        }
                    };
                    return Ok(Some(
                        (q << 30) | 0x2f00_a400 | (immh << 19) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("{m} expects (vd.{{8h,4s,2d}}, vn)"),
                span,
            ));
        }
        "uqxtn" | "uqxtn2" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Vec && rn.class == RegClass::Vec {
                    let q = u32::from(m == "uqxtn2");
                    let sz = match rn.arrangement.as_deref() {
                        Some("8h") => 0u32,
                        Some("4s") => 1,
                        Some("2d") => 2,
                        _ => {
                            return Err(err(
                                "M1011",
                                format!("{m} expects (vd, vn.{{8h,4s,2d}})"),
                                span,
                            ));
                        }
                    };
                    return Ok(Some(
                        (q << 30) | (sz << 22) | 0x2e21_4800 | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("{m} expects (vd, vn.{{8h,4s,2d}})"),
                span,
            ));
        }
        "ushr" | "shl" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(shift)] = ops {
                if rd.class == RegClass::Vec && rn.class == RegClass::Vec {
                    let (q, sz) = neon_q_sz(rd.arrangement.as_deref(), span)?;
                    let esize = 8i64 << sz;
                    let (base, imm) = if m == "ushr" {
                        if *shift < 1 || *shift > esize {
                            return Err(err("M1012", "ushr shift out of range", span));
                        }
                        (0x2f00_0400u32, (2 * esize - *shift) as u32)
                    } else {
                        if *shift < 0 || *shift >= esize {
                            return Err(err("M1012", "shl shift out of range", span));
                        }
                        (0x0f00_5400u32, (esize + *shift) as u32)
                    };
                    return Ok(Some(
                        (q << 30) | base | ((imm & 0x7f) << 16) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("{m} expects (vd.arr, vn.arr, #shift)"),
                span,
            ));
        }
        "shrn" | "shrn2" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(shift)] = ops {
                if rd.class == RegClass::Vec && rn.class == RegClass::Vec {
                    if !(*shift >= 1 && *shift <= 8) {
                        return Err(err("M1012", "shrn shift must be in 1..=8", span));
                    }
                    let q = u32::from(m == "shrn2");
                    let imm = (16 - *shift) as u32;
                    return Ok(Some(
                        (q << 30) | 0x0f00_8400 | ((imm & 0x7f) << 16) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("{m} expects (vd, vn.8h, #shift)"),
                span,
            ));
        }
        "aese" | "aesd" | "aesmc" | "aesimc" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Vec && rn.class == RegClass::Vec {
                    let base = match m {
                        "aese" => 0x4e28_4800u32,
                        "aesd" => 0x4e28_5800,
                        "aesmc" => 0x4e28_6800,
                        _ => 0x4e28_7800,
                    };
                    return Ok(Some(base | (rnum(rn) << 5) | rnum(rd)));
                }
            }
            return Err(err("M1011", format!("{m} expects (vd.16b, vn.16b)"), span));
        }
        "sdot" | "udot" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops {
                if rd.class == RegClass::Vec
                    && rn.class == RegClass::Vec
                    && rm.class == RegClass::Vec
                {
                    let q = u32::from(rd.arrangement.as_deref() == Some("4s"));
                    let u_bit = u32::from(m == "udot");
                    return Ok(Some(
                        (q << 30)
                            | (u_bit << 29)
                            | 0x0e80_9400
                            | (rnum(rm) << 16)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("{m} expects (vd.4s/2s, vn.16b/8b, vm.16b/8b)"),
                span,
            ));
        }
        "umaxv" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Vec {
                    let q = u32::from(rn.arrangement.as_deref() == Some("16b"));
                    return Ok(Some((q << 30) | 0x2e30_a800 | (rnum(rn) << 5) | rnum(rd)));
                }
            }
            return Err(err("M1011", "umaxv expects (b_reg, v_reg.{8b,16b})", span));
        }
        "addp" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp
                    && rd.width == 64
                    && rn.class == RegClass::Vec
                    && rn.arrangement.as_deref() == Some("2d")
                {
                    return Ok(Some(0x5ef1_b800 | (rnum(rn) << 5) | rnum(rd)));
                }
            }
            return Err(err("M1011", "addp expects (d_reg, v_reg.2d)", span));
        }
        "fmadd" | "fmsub" | "fnmadd" | "fnmsub" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm), Operand::Reg(ra)] = ops {
                if rd.class == RegClass::Fp
                    && rn.class == RegClass::Fp
                    && rm.class == RegClass::Fp
                    && ra.class == RegClass::Fp
                {
                    let ftype = u32::from(rd.width == 64);
                    let (o1, o0) = match m {
                        "fmadd" => (0u32, 0u32),
                        "fmsub" => (0, 1),
                        "fnmadd" => (1, 0),
                        _ => (1, 1),
                    };
                    return Ok(Some(
                        0x1f00_0000
                            | (ftype << 22)
                            | (o1 << 21)
                            | (rnum(rm) << 16)
                            | (o0 << 15)
                            | (rnum(ra) << 10)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    ));
                }
            }
            return Err(err("M1011", format!("{m} expects (fd, fn, fm, fa)"), span));
        }
        "fadd" | "fsub" | "fmul" | "fdiv" | "fmla" | "fmls" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)] = ops {
                if rd.class == RegClass::Vec
                    && rn.class == RegClass::Vec
                    && rm.class == RegClass::Vec
                {
                    let (q, sz) = match rd.arrangement.as_deref() {
                        Some("2s") => (0u32, 0u32),
                        Some("4s") => (1, 0),
                        Some("2d") => (1, 1),
                        _ => {
                            return Err(err(
                                "M1011",
                                format!("{m} expects (vd.{{2s,4s,2d}}, vn, vm)"),
                                span,
                            ));
                        }
                    };
                    let base = match m {
                        "fadd" => 0x0e20_d400u32,
                        "fsub" => 0x0ea0_d400,
                        "fmul" => 0x2e20_dc00,
                        "fdiv" => 0x2e20_fc00,
                        "fmla" => 0x0e20_cc00,
                        "fmls" => 0x0ea0_cc00,
                        _ => unreachable!(),
                    };
                    return Ok(Some(
                        (q << 30)
                            | base
                            | (sz << 22)
                            | (rnum(rm) << 16)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    ));
                }
                if rd.class == RegClass::Fp
                    && rn.class == RegClass::Fp
                    && rm.class == RegClass::Fp
                    && matches!(m, "fadd" | "fsub" | "fmul" | "fdiv")
                {
                    let ftype = u32::from(rd.width == 64);
                    let opc = match m {
                        "fmul" => 0u32,
                        "fdiv" => 1,
                        "fadd" => 2,
                        _ => 3,
                    };
                    return Ok(Some(
                        0x1e20_0800
                            | (ftype << 22)
                            | (rnum(rm) << 16)
                            | (opc << 12)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    ));
                }
            }
            return Err(err(
                "M1011",
                format!("invalid FP/NEON operands for {m}"),
                span,
            ));
        }
        "faddp" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Vec && rd.width == 64 {
                    return Ok(Some(0x7e70_d800 | (rnum(rn) << 5) | rnum(rd)));
                }
            }
            return Err(err("M1011", "faddp expects (d_reg, v_reg.2d)", span));
        }
        "fsqrt" | "fneg" | "fabs" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Fp {
                    let ftype = u32::from(rd.width == 64);
                    let base = match m {
                        "fabs" => 0x1e20_c000u32,
                        "fneg" => 0x1e21_4000u32,
                        _ => 0x1e21_c000u32,
                    };
                    return Ok(Some(base | (ftype << 22) | (rnum(rn) << 5) | rnum(rd)));
                }
            }
        }
        "fcvt" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Fp && rd.width != rn.width {
                    let base = if rd.width == 64 && rn.width == 32 {
                        0x1e22_c000u32
                    } else if rd.width == 32 && rn.width == 64 {
                        0x1e62_4000u32
                    } else {
                        return Err(err("M1014", "fcvt supports s <-> d conversions", span));
                    };
                    return Ok(Some(base | (rnum(rn) << 5) | rnum(rd)));
                }
            }
            return Err(err(
                "M1011",
                "fcvt expects (d_reg, s_reg) or (s_reg, d_reg)",
                span,
            ));
        }
        "fcmp" => match ops {
            [Operand::Reg(rn), Operand::Reg(rm)]
                if rn.class == RegClass::Fp && rm.class == RegClass::Fp =>
            {
                let ftype = u32::from(rn.width == 64);
                return Ok(Some(
                    0x1e20_2000 | (ftype << 22) | (rnum(rm) << 16) | (rnum(rn) << 5),
                ));
            }
            [Operand::Reg(rn), Operand::Imm(0)] if rn.class == RegClass::Fp => {
                let ftype = u32::from(rn.width == 64);
                return Ok(Some(0x1e20_2008 | (ftype << 22) | (rnum(rn) << 5)));
            }
            _ => {}
        },
        "fcsel" => {
            if let [Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm), Operand::Cond(cc)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Fp && rm.class == RegClass::Fp
                {
                    let ftype = u32::from(rd.width == 64);
                    return Ok(Some(
                        0x1e20_0c00
                            | (ftype << 22)
                            | (rnum(rm) << 16)
                            | (cc.aarch64_bits() << 12)
                            | (rnum(rn) << 5)
                            | rnum(rd),
                    ));
                }
            }
            return Err(err("M1011", "fcsel expects (fd, fn, fm, cond)", span));
        }
        "cnt" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Vec && rn.class == RegClass::Vec {
                    let q = u32::from(rd.arrangement.as_deref() == Some("16b"));
                    return Ok(Some((q << 30) | 0x0e20_5800 | (rnum(rn) << 5) | rnum(rd)));
                }
            }
        }
        "addv" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Vec {
                    let (q, sz) = match rn.arrangement.as_deref() {
                        Some("8b") => (0u32, 0u32),
                        Some("16b") => (1, 0),
                        Some("4h") => (0, 1),
                        Some("8h") => (1, 1),
                        Some("4s") => (1, 2),
                        _ => {
                            return Err(err(
                                "M1011",
                                "addv expects (fd, vn.{8b,16b,4h,8h,4s})",
                                span,
                            ));
                        }
                    };
                    return Ok(Some(
                        (q << 30) | (sz << 22) | 0x0e31_b800 | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
        }
        "fcvtzs" | "fcvtzu" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Gpr && rn.class == RegClass::Fp {
                    let ftype = u32::from(rn.width == 64);
                    let base = if m == "fcvtzs" {
                        0x1e38_0000u32
                    } else {
                        0x1e39_0000u32
                    };
                    return Ok(Some(
                        sf(rd) | base | (ftype << 22) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err("M1011", format!("{m} expects (gpr, fp_reg)"), span));
        }
        "scvtf" | "ucvtf" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Gpr {
                    let ftype = u32::from(rd.width == 64);
                    let base = if m == "scvtf" {
                        0x1e22_0000u32
                    } else {
                        0x1e23_0000u32
                    };
                    return Ok(Some(
                        sf(rn) | base | (ftype << 22) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
            return Err(err("M1011", format!("{m} expects (fp_reg, gpr)"), span));
        }
        "fmov" => {
            if let [Operand::Reg(rd), Operand::Reg(rn)] = ops {
                if rd.class == RegClass::Fp && rn.class == RegClass::Fp {
                    let ftype = u32::from(rd.width == 64);
                    return Ok(Some(
                        0x1e20_4000 | (ftype << 22) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
                if rd.class == RegClass::Fp && rn.class == RegClass::Gpr {
                    let (sf_b, ftype) = if rd.width == 64 { (1u32, 1u32) } else { (0, 0) };
                    return Ok(Some(
                        (sf_b << 31) | 0x1e27_0000 | (ftype << 22) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
                if rd.class == RegClass::Gpr && rn.class == RegClass::Fp {
                    let (sf_b, ftype) = if rn.width == 64 { (1u32, 1u32) } else { (0, 0) };
                    return Ok(Some(
                        (sf_b << 31) | 0x1e26_0000 | (ftype << 22) | (rnum(rn) << 5) | rnum(rd),
                    ));
                }
            }
        }
        _ => {}
    }
    Ok(None)
}

fn neon_q_sz(arr: Option<&str>, span: Option<Span>) -> Result<(u32, u32), AsmaError> {
    match arr {
        Some("8b") => Ok((0, 0)),
        Some("16b") => Ok((1, 0)),
        Some("4h") => Ok((0, 1)),
        Some("8h") => Ok((1, 1)),
        Some("2s") => Ok((0, 2)),
        Some("4s") => Ok((1, 2)),
        Some("2d") => Ok((1, 3)),
        _ => Err(err("M1014", "unsupported NEON vector arrangement", span)),
    }
}

fn barrier_crm(name: &str) -> Option<u32> {
    match name {
        "oshld" => Some(0x1),
        "oshst" => Some(0x2),
        "osh" => Some(0x3),
        "nshld" => Some(0x5),
        "nshst" => Some(0x6),
        "nsh" => Some(0x7),
        "ishld" => Some(0x9),
        "ishst" => Some(0xa),
        "ish" => Some(0xb),
        "ld" => Some(0xd),
        "st" => Some(0xe),
        "sy" => Some(0xf),
        _ => None,
    }
}

fn zero_like(r: &Reg) -> Reg {
    if r.width == 64 {
        crate::arch::aarch64::regs::xreg(31)
    } else {
        crate::arch::aarch64::regs::wreg(31)
    }
}

fn word(w: u32) -> EncodedArmInst {
    EncodedArmInst {
        word: w,
        reloc: None,
    }
}

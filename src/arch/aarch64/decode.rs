use crate::arch::aarch64::bitmask::decode_bitmask_imm;
use crate::arch::aarch64::regs::{dreg, sreg, wreg, wreg_sp, xreg, xreg_sp};
use crate::diag::{AsmaDiag, AsmaError};
use crate::ir::{CondCode, Instruction, MemAddr, MemIndexMode, Operand, Reg, ShiftKind};
use crate::target::Arch;

/// Decodes a stream of 32-bit little-endian AArch64 instructions.
pub fn disassemble_bytes(bytes: &[u8]) -> Result<Vec<Instruction>, AsmaError> {
    if bytes.len() % 4 != 0 {
        return Err(AsmaError::single(AsmaDiag::error(
            "M1020",
            format!(
                "AArch64 byte stream length {} is not a multiple of 4",
                bytes.len()
            ),
            None,
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let pc = idx * 4;
        let mut inst = decode_word(w, pc)?;
        inst.raw_bytes = chunk.to_vec();
        out.push(inst);
    }
    Ok(out)
}

fn gpr(id: u32, is64: bool) -> Reg {
    if is64 {
        xreg(id as u8)
    } else {
        wreg(id as u8)
    }
}

fn gpr_sp(id: u32, is64: bool) -> Reg {
    if is64 {
        xreg_sp(id as u8)
    } else {
        wreg_sp(id as u8)
    }
}

fn sext(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as i64) << shift) >> shift
}

fn decode_word(w: u32, pc: usize) -> Result<Instruction, AsmaError> {
    if w == 0xd503_201f {
        return Ok(Instruction::new(Arch::Aarch64, "nop", vec![]));
    }
    // RET
    if (w & 0xffff_fc1f) == 0xd65f_0000 {
        let rn = (w >> 5) & 31;
        let ops = if rn == 30 {
            vec![]
        } else {
            vec![Operand::Reg(xreg(rn as u8))]
        };
        return Ok(Instruction::new(Arch::Aarch64, "ret", ops));
    }
    // BR / BLR
    if (w & 0xffdf_fc1f) == 0xd61f_0000 {
        let rn = (w >> 5) & 31;
        let mnem = if (w >> 21) & 1 != 0 { "blr" } else { "br" };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(xreg(rn as u8))],
        ));
    }
    // SVC / BRK
    if (w & 0xffe0_001f) == 0xd400_0001 {
        let imm = ((w >> 5) & 0xffff) as i64;
        return Ok(Instruction::new(
            Arch::Aarch64,
            "svc",
            vec![Operand::Imm(imm)],
        ));
    }
    if (w & 0xffe0_001f) == 0xd420_0000 {
        let imm = ((w >> 5) & 0xffff) as i64;
        return Ok(Instruction::new(
            Arch::Aarch64,
            "brk",
            vec![Operand::Imm(imm)],
        ));
    }
    // Barriers (DSB / DMB / ISB)
    if (w & 0xffff_f09f) == 0xd503_309f {
        let crm = (w >> 8) & 0xf;
        let op2 = (w >> 5) & 0x7;
        let mnem = match op2 {
            4 => "dsb",
            5 => "dmb",
            _ => "isb",
        };
        let b = barrier_name(crm);
        let ops = if mnem == "isb" && crm == 0xf {
            vec![]
        } else {
            vec![Operand::Barrier(b.to_string())]
        };
        return Ok(Instruction::new(Arch::Aarch64, mnem, ops));
    }
    // Unconditional branch B / BL
    if (w & 0x7c00_0000) == 0x1400_0000 {
        let mnem = if (w >> 31) != 0 { "bl" } else { "b" };
        let disp = sext(w & 0x03ff_ffff, 26) << 2;
        let target = (pc as i64 + disp) as u64;
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Label(format!(".L_{target:x}"))],
        ));
    }
    // Conditional branch B.cond
    if (w & 0xff00_0010) == 0x5400_0000 {
        let cc = CondCode::from_aarch64_bits(w & 0xf).unwrap_or(CondCode::Al);
        let disp = sext((w >> 5) & 0x7_ffff, 19) << 2;
        let target = (pc as i64 + disp) as u64;
        return Ok(Instruction::new(
            Arch::Aarch64,
            format!("b.{}", cc.as_str()),
            vec![Operand::Label(format!(".L_{target:x}"))],
        ));
    }
    // CBZ / CBNZ
    if (w & 0x7e00_0000) == 0x3400_0000 {
        let is64 = (w >> 31) != 0;
        let mnem = if (w >> 24) & 1 != 0 { "cbnz" } else { "cbz" };
        let rt = gpr(w & 31, is64);
        let disp = sext((w >> 5) & 0x7_ffff, 19) << 2;
        let target = (pc as i64 + disp) as u64;
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rt), Operand::Label(format!(".L_{target:x}"))],
        ));
    }
    // TBZ / TBNZ
    if (w & 0x7e00_0000) == 0x3600_0000 {
        let b5 = (w >> 31) & 1;
        let b40 = (w >> 19) & 31;
        let bit = ((b5 << 5) | b40) as i64;
        let mnem = if (w >> 24) & 1 != 0 { "tbnz" } else { "tbz" };
        let rt = gpr(w & 31, b5 != 0);
        let disp = sext((w >> 5) & 0x3fff, 14) << 2;
        let target = (pc as i64 + disp) as u64;
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![
                Operand::Reg(rt),
                Operand::Imm(bit),
                Operand::Label(format!(".L_{target:x}")),
            ],
        ));
    }
    // ADR / ADRP
    if (w & 0x1f00_0000) == 0x1000_0000 {
        let is_adrp = (w >> 31) != 0;
        let rd = xreg((w & 31) as u8);
        let immlo = (w >> 29) & 3;
        let immhi = (w >> 5) & 0x7_ffff;
        let imm = sext((immhi << 2) | immlo, 21);
        let target = if is_adrp {
            ((pc as i64 & !0xfff) + (imm << 12)) as u64
        } else {
            (pc as i64 + imm) as u64
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            if is_adrp { "adrp" } else { "adr" },
            vec![Operand::Reg(rd), Operand::Label(format!(".L_{target:x}"))],
        ));
    }
    // MOVZ / MOVN / MOVK
    if (w & 0x1f80_0000) == 0x1280_0000 {
        let is64 = (w >> 31) != 0;
        let opc = (w >> 29) & 3;
        let hw = ((w >> 21) & 3) * 16;
        let imm16 = ((w >> 5) & 0xffff) as i64;
        let rd = gpr(w & 31, is64);
        let mnem = match opc {
            0 => "movn",
            2 => "movz",
            _ => "movk",
        };
        let mut ops = vec![Operand::Reg(rd), Operand::Imm(imm16)];
        if hw > 0 {
            ops.push(Operand::Shift {
                kind: ShiftKind::Lsl,
                amount: hw as u8,
            });
        }
        return Ok(Instruction::new(Arch::Aarch64, mnem, ops));
    }
    // ADD / ADDS / SUB / SUBS immediate
    if (w & 0x1f80_0000) == 0x1100_0000 {
        let is64 = (w >> 31) != 0;
        let is_sub = (w >> 30) & 1 != 0;
        let s = (w >> 29) & 1 != 0;
        let sh = (w >> 22) & 1;
        let imm12 = ((w >> 10) & 0xfff) as i64;
        let rn = gpr_sp((w >> 5) & 31, is64);
        let rd_id = w & 31;
        let rd = if s {
            gpr(rd_id, is64)
        } else {
            gpr_sp(rd_id, is64)
        };
        let mnem = match (is_sub, s) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        let mut ops = vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(imm12)];
        if sh != 0 {
            ops.push(Operand::Shift {
                kind: ShiftKind::Lsl,
                amount: 12,
            });
        }
        return Ok(Instruction::new(Arch::Aarch64, mnem, ops));
    }
    // Logical immediate
    if (w & 0x1f80_0000) == 0x1200_0000 {
        let is64 = (w >> 31) != 0;
        let opc = (w >> 29) & 3;
        let n = (w >> 22) & 1;
        let immr = (w >> 16) & 0x3f;
        let imms = (w >> 10) & 0x3f;
        let rn = gpr((w >> 5) & 31, is64);
        let rd = if opc == 3 {
            gpr(w & 31, is64)
        } else {
            gpr_sp(w & 31, is64)
        };
        let val = decode_bitmask_imm(n, immr, imms, is64).unwrap_or(0) as i64;
        let mnem = match opc {
            0 => "and",
            1 => "orr",
            2 => "eor",
            _ => "ands",
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(val)],
        ));
    }
    // Bitfield shifts: UBFM (lsl/lsr) & SBFM (asr) & EXTR (ror)
    if (w & 0x3f80_0000) == 0x1300_0000 {
        let is64 = (w >> 31) != 0;
        let opc = (w >> 29) & 3;
        let immr = (w >> 16) & 0x3f;
        let imms = (w >> 10) & 0x3f;
        let rn = gpr((w >> 5) & 31, is64);
        let rd = gpr(w & 31, is64);
        let width = if is64 { 64 } else { 32 };
        if opc == 2 && imms + 1 == immr {
            let sh = (width - immr) as i64;
            return Ok(Instruction::new(
                Arch::Aarch64,
                "lsl",
                vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(sh)],
            ));
        }
        if opc == 2 && imms == width - 1 {
            return Ok(Instruction::new(
                Arch::Aarch64,
                "lsr",
                vec![
                    Operand::Reg(rd),
                    Operand::Reg(rn),
                    Operand::Imm(immr as i64),
                ],
            ));
        }
        if opc == 0 && imms == width - 1 {
            return Ok(Instruction::new(
                Arch::Aarch64,
                "asr",
                vec![
                    Operand::Reg(rd),
                    Operand::Reg(rn),
                    Operand::Imm(immr as i64),
                ],
            ));
        }
        if matches!(opc, 0 | 2) && imms >= immr {
            let mnem = if opc == 2 { "ubfx" } else { "sbfx" };
            let bf_width = (imms - immr + 1) as i64;
            return Ok(Instruction::new(
                Arch::Aarch64,
                mnem,
                vec![
                    Operand::Reg(rd),
                    Operand::Reg(rn),
                    Operand::Imm(immr as i64),
                    Operand::Imm(bf_width),
                ],
            ));
        }
    }
    if (w & 0x7fa0_0000) == 0x1380_0000 {
        let is64 = (w >> 31) != 0;
        let imms = ((w >> 10) & 0x3f) as i64;
        let rn = gpr((w >> 5) & 31, is64);
        let rd = gpr(w & 31, is64);
        return Ok(Instruction::new(
            Arch::Aarch64,
            "ror",
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(imms)],
        ));
    }
    // Shifted-register ADD / SUB
    if (w & 0x1f20_0000) == 0x0b00_0000 {
        let is64 = (w >> 31) != 0;
        let is_sub = (w >> 30) & 1 != 0;
        let s = (w >> 29) & 1 != 0;
        let shift_bits = (w >> 22) & 3;
        let rm = gpr((w >> 16) & 31, is64);
        let imm6 = ((w >> 10) & 0x3f) as u8;
        let rn = gpr((w >> 5) & 31, is64);
        let rd = gpr(w & 31, is64);
        let mnem = match (is_sub, s) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        let mut ops = vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)];
        if imm6 > 0 {
            let kind = match shift_bits {
                1 => ShiftKind::Lsr,
                2 => ShiftKind::Asr,
                _ => ShiftKind::Lsl,
            };
            ops.push(Operand::Shift { kind, amount: imm6 });
        }
        return Ok(Instruction::new(Arch::Aarch64, mnem, ops));
    }
    // Shifted-register Logical
    if (w & 0x1f00_0000) == 0x0a00_0000 {
        let is64 = (w >> 31) != 0;
        let opc = (w >> 29) & 3;
        let shift_bits = (w >> 22) & 3;
        let n_inv = (w >> 21) & 1;
        let rm = gpr((w >> 16) & 31, is64);
        let imm6 = ((w >> 10) & 0x3f) as u8;
        let rn_id = (w >> 5) & 31;
        let rd = gpr(w & 31, is64);
        if opc == 1 && n_inv == 0 && rn_id == 31 && imm6 == 0 {
            return Ok(Instruction::new(
                Arch::Aarch64,
                "mov",
                vec![Operand::Reg(rd), Operand::Reg(rm)],
            ));
        }
        let mnem = match (opc, n_inv) {
            (0, 0) => "and",
            (0, 1) => "bic",
            (1, 0) => "orr",
            (1, 1) => "orn",
            (2, 0) => "eor",
            (2, 1) => "eon",
            (3, 0) => "ands",
            _ => "bics",
        };
        let mut ops = vec![
            Operand::Reg(rd),
            Operand::Reg(gpr(rn_id, is64)),
            Operand::Reg(rm),
        ];
        if imm6 > 0 {
            let kind = match shift_bits {
                1 => ShiftKind::Lsr,
                2 => ShiftKind::Asr,
                3 => ShiftKind::Ror,
                _ => ShiftKind::Lsl,
            };
            ops.push(Operand::Shift { kind, amount: imm6 });
        }
        return Ok(Instruction::new(Arch::Aarch64, mnem, ops));
    }
    // Conditional select
    if (w & 0x1fe0_0800) == 0x1a80_0000 {
        let is64 = (w >> 31) != 0;
        let op = (w >> 30) & 1;
        let o2 = (w >> 10) & 1;
        let rm = gpr((w >> 16) & 31, is64);
        let cc = CondCode::from_aarch64_bits((w >> 12) & 0xf).unwrap_or(CondCode::Al);
        let rn = gpr((w >> 5) & 31, is64);
        let rd = gpr(w & 31, is64);
        let mnem = match (op, o2) {
            (0, 0) => "csel",
            (0, 1) => "csinc",
            (1, 0) => "csinv",
            _ => "csneg",
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![
                Operand::Reg(rd),
                Operand::Reg(rn),
                Operand::Reg(rm),
                Operand::Cond(cc),
            ],
        ));
    }
    // Data-processing 2-source (udiv, sdiv, lslv, lsrv, asrv, rorv, crc32*)
    if (w & 0x5fe0_0000) == 0x1ac0_0000 {
        let is64 = (w >> 31) != 0;
        let op2 = (w >> 10) & 0x3f;
        let is_crc = (0x10..=0x17).contains(&op2);
        let rm = gpr((w >> 16) & 31, is64);
        let rn = gpr((w >> 5) & 31, if is_crc { false } else { is64 });
        let rd = gpr(w & 31, if is_crc { false } else { is64 });
        let mnem = match op2 {
            0x2 => "udiv",
            0x3 => "sdiv",
            0x8 => "lsl",
            0x9 => "lsr",
            0xa => "asr",
            0xb => "ror",
            0x10 => "crc32b",
            0x11 => "crc32h",
            0x12 => "crc32w",
            0x13 => "crc32x",
            0x14 => "crc32cb",
            0x15 => "crc32ch",
            0x16 => "crc32cw",
            0x17 => "crc32cx",
            _ => {
                return Err(AsmaError::single(AsmaDiag::error(
                    "M1021",
                    format!("unknown AArch64 2-src op2 0x{op2:x} at 0x{pc:x}"),
                    None,
                )));
            }
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
        ));
    }
    // Data-processing 1-source (rbit, rev16, rev32, rev, clz, cls)
    if (w & 0x5fff_e000) == 0x5ac0_0000 {
        let is64 = (w >> 31) != 0;
        let opc = (w >> 10) & 0x3f;
        let rn = gpr((w >> 5) & 31, is64);
        let rd = gpr(w & 31, is64);
        let mnem = match (opc, is64) {
            (0, _) => "rbit",
            (1, _) => "rev16",
            (2, false) => "rev",
            (2, true) => "rev32",
            (3, true) => "rev",
            (4, _) => "clz",
            (5, _) => "cls",
            _ => "nop",
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    // MADD / MSUB / MUL / UMULH / SMULH
    if (w & 0x7f00_0000) == 0x1b00_0000 {
        let is64 = (w >> 31) != 0;
        let op31 = (w >> 21) & 7;
        let rm = gpr((w >> 16) & 31, is64);
        let o0 = (w >> 15) & 1;
        let ra_id = (w >> 10) & 31;
        let rn = gpr((w >> 5) & 31, is64);
        let rd = gpr(w & 31, is64);
        if op31 == 0 && o0 == 0 && ra_id == 31 {
            return Ok(Instruction::new(
                Arch::Aarch64,
                "mul",
                vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
            ));
        }
        if op31 == 0 {
            let mnem = if o0 != 0 { "msub" } else { "madd" };
            return Ok(Instruction::new(
                Arch::Aarch64,
                mnem,
                vec![
                    Operand::Reg(rd),
                    Operand::Reg(rn),
                    Operand::Reg(rm),
                    Operand::Reg(gpr(ra_id, is64)),
                ],
            ));
        }
        if op31 == 6 {
            return Ok(Instruction::new(
                Arch::Aarch64,
                "umulh",
                vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
            ));
        }
        if op31 == 2 {
            return Ok(Instruction::new(
                Arch::Aarch64,
                "smulh",
                vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
            ));
        }
    }
    // LDP / STP (GPR and FP/SIMD)
    if (w & 0x3a00_0000) == 0x2800_0000 {
        let opc = (w >> 30) & 3;
        let is_fp = (w >> 26) & 1 != 0;
        let mode = (w >> 23) & 3;
        let is_load = (w >> 22) & 1 != 0;
        let imm7 = sext((w >> 15) & 0x7f, 7);
        let rn = xreg_sp(((w >> 5) & 31) as u8);
        let (rt1, rt2, scale) = if is_fp {
            let id1 = (w & 31) as u8;
            let id2 = ((w >> 10) & 31) as u8;
            match opc {
                0 => (sreg(id1), sreg(id2), 4i64),
                1 => (dreg(id1), dreg(id2), 8i64),
                _ => (
                    crate::arch::aarch64::regs::qreg(id1),
                    crate::arch::aarch64::regs::qreg(id2),
                    16i64,
                ),
            }
        } else {
            let is64 = opc >= 2;
            (
                gpr(w & 31, is64),
                gpr((w >> 10) & 31, is64),
                if is64 { 8 } else { 4 },
            )
        };
        let index_mode = match mode {
            1 => MemIndexMode::PostIndex,
            3 => MemIndexMode::PreIndex,
            _ => MemIndexMode::Offset,
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            if is_load { "ldp" } else { "stp" },
            vec![
                Operand::Reg(rt1),
                Operand::Reg(rt2),
                Operand::Mem(MemAddr {
                    base: Some(rn),
                    disp: imm7 * scale,
                    index_mode,
                    ..MemAddr::default()
                }),
            ],
        ));
    }
    // Load/store unsigned immediate (GPR and FP)
    if (w & 0x3b00_0000) == 0x3900_0000 {
        let size = (w >> 30) & 3;
        let v = (w >> 26) & 1;
        let opc = (w >> 22) & 3;
        let imm12 = ((w >> 10) & 0xfff) as i64;
        let rn = xreg_sp(((w >> 5) & 31) as u8);
        let rt_id = (w & 31) as u8;
        let scale = 1i64 << size;
        if v == 1 {
            let (rt, vscale, mnem) = if size == 0 && (opc == 2 || opc == 3) {
                (
                    crate::arch::aarch64::regs::qreg(rt_id),
                    16i64,
                    if opc == 3 { "ldr" } else { "str" },
                )
            } else {
                (
                    if size == 3 { dreg(rt_id) } else { sreg(rt_id) },
                    scale,
                    if opc == 1 { "ldr" } else { "str" },
                )
            };
            return Ok(Instruction::new(
                Arch::Aarch64,
                mnem,
                vec![
                    Operand::Reg(rt),
                    Operand::Mem(MemAddr {
                        base: Some(rn),
                        disp: imm12 * vscale,
                        ..MemAddr::default()
                    }),
                ],
            ));
        }
        let (mnem, is64) = match (size, opc) {
            (0, 0) => ("strb", false),
            (0, 1) => ("ldrb", false),
            (1, 0) => ("strh", false),
            (1, 1) => ("ldrh", false),
            (2, 0) => ("str", false),
            (2, 1) => ("ldr", false),
            (2, 2) => ("ldrsw", true),
            (3, 0) => ("str", true),
            _ => ("ldr", true),
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![
                Operand::Reg(gpr(rt_id as u32, is64)),
                Operand::Mem(MemAddr {
                    base: Some(rn),
                    disp: imm12 * scale,
                    ..MemAddr::default()
                }),
            ],
        ));
    }
    // Load/store pre/post/unscaled immediate (GPR and FP/SIMD)
    if (w & 0x3b20_0000) == 0x3800_0000 {
        let size = (w >> 30) & 3;
        let is_fp = (w >> 26) & 1 != 0;
        let opc = (w >> 22) & 3;
        let imm9 = sext((w >> 12) & 0x1ff, 9);
        let mode = (w >> 10) & 3;
        let rn = xreg_sp(((w >> 5) & 31) as u8);
        let rt_id = w & 31;
        let index_mode = match mode {
            1 => MemIndexMode::PostIndex,
            3 => MemIndexMode::PreIndex,
            _ => MemIndexMode::Offset,
        };
        if is_fp {
            let (mnem, rt) = if size == 0 && opc >= 2 {
                (
                    if opc == 3 { "ldr" } else { "str" },
                    crate::arch::aarch64::regs::qreg(rt_id as u8),
                )
            } else {
                let mnem = if opc == 1 { "ldr" } else { "str" };
                let rt = if size == 3 {
                    dreg(rt_id as u8)
                } else {
                    sreg(rt_id as u8)
                };
                (mnem, rt)
            };
            return Ok(Instruction::new(
                Arch::Aarch64,
                mnem,
                vec![
                    Operand::Reg(rt),
                    Operand::Mem(MemAddr {
                        base: Some(rn),
                        disp: imm9,
                        index_mode,
                        ..MemAddr::default()
                    }),
                ],
            ));
        }
        let (mnem, is64) = match (size, opc) {
            (0, 0) => ("strb", false),
            (0, 1) => ("ldrb", false),
            (1, 0) => ("strh", false),
            (1, 1) => ("ldrh", false),
            (2, 0) => ("str", false),
            (2, 1) => ("ldr", false),
            (2, 2) => ("ldrsw", true),
            (3, 0) => ("str", true),
            _ => ("ldr", true),
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![
                Operand::Reg(gpr(rt_id, is64)),
                Operand::Mem(MemAddr {
                    base: Some(rn),
                    disp: imm9,
                    index_mode,
                    ..MemAddr::default()
                }),
            ],
        ));
    }
    // Load/store exclusive (ldxr, ldaxr, stxr, stlxr)
    if (w & 0x3f20_0000) == 0x0800_0000 {
        let size = (w >> 30) & 3;
        let is64 = size == 3;
        let is_load = (w >> 22) & 1 != 0;
        let o0 = (w >> 15) & 1 != 0;
        let rs = wreg(((w >> 16) & 31) as u8);
        let rn = xreg_sp(((w >> 5) & 31) as u8);
        let rt = gpr(w & 31, is64);
        let mem = Operand::Mem(MemAddr {
            base: Some(rn),
            ..MemAddr::default()
        });
        if is_load {
            return Ok(Instruction::new(
                Arch::Aarch64,
                if o0 { "ldaxr" } else { "ldxr" },
                vec![Operand::Reg(rt), mem],
            ));
        } else {
            return Ok(Instruction::new(
                Arch::Aarch64,
                if o0 { "stlxr" } else { "stxr" },
                vec![Operand::Reg(rs), Operand::Reg(rt), mem],
            ));
        }
    }
    // ARMv8 AES (aese, aesd, aesmc, aesimc) & ARMv8.2 DotProd (sdot, udot)
    if let Some(mnem) = match w & 0xffff_fc00 {
        0x4e28_4800 => Some("aese"),
        0x4e28_5800 => Some("aesd"),
        0x4e28_6800 => Some("aesmc"),
        0x4e28_7800 => Some("aesimc"),
        _ => None,
    } {
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some("16b"));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some("16b"));
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0x9fe0_fc00) == 0x0e80_9400 {
        let q = (w >> 30) & 1 != 0;
        let is_u = (w >> 29) & 1 != 0;
        let dst_arr = if q { "4s" } else { "2s" };
        let src_arr = if q { "16b" } else { "8b" };
        let rm = crate::arch::aarch64::regs::vreg(((w >> 16) & 31) as u8, Some(src_arr));
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(src_arr));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(dst_arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            if is_u { "udot" } else { "sdot" },
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
        ));
    }
    // NEON CNT / ADDV (8b / 16b)
    if (w & 0xbfff_fc00) == 0x0e20_5800 {
        let arr = if (w >> 30) & 1 != 0 { "16b" } else { "8b" };
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            "cnt",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0xbf3f_fc00) == 0x0e31_b800 {
        let q = (w >> 30) & 1;
        let sz = (w >> 22) & 3;
        if let Some((arr, rd)) = match (q, sz) {
            (0, 0) => Some(("8b", crate::arch::aarch64::regs::breg((w & 31) as u8))),
            (1, 0) => Some(("16b", crate::arch::aarch64::regs::breg((w & 31) as u8))),
            (0, 1) => Some(("4h", crate::arch::aarch64::regs::hreg((w & 31) as u8))),
            (1, 1) => Some(("8h", crate::arch::aarch64::regs::hreg((w & 31) as u8))),
            (1, 2) => Some(("4s", crate::arch::aarch64::regs::sreg((w & 31) as u8))),
            _ => None,
        } {
            let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
            return Ok(Instruction::new(
                Arch::Aarch64,
                "addv",
                vec![Operand::Reg(rd), Operand::Reg(rn)],
            ));
        }
    }
    // NEON 128-bit vector FP (fadd, fsub, fmul, fdiv, fmla, fmls, faddp, eor)
    if (w & 0xffff_fc00) == 0x7e70_d800 {
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some("2d"));
        let rd = dreg((w & 31) as u8);
        return Ok(Instruction::new(
            Arch::Aarch64,
            "faddp",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0xbfff_fc00) == 0x2e30_a800 {
        let arr = if (w >> 30) & 1 != 0 { "16b" } else { "8b" };
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
        let rd = crate::arch::aarch64::regs::breg((w & 31) as u8);
        return Ok(Instruction::new(
            Arch::Aarch64,
            "umaxv",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    // NEON 128/64-bit vector bitwise ops (and, bic, orr, eor)
    if let Some(mnem) = match w & 0xbfe0_fc00 {
        0x0e20_1c00 => Some("and"),
        0x0e60_1c00 => Some("bic"),
        0x0ea0_1c00 => Some("orr"),
        0x2e20_1c00 => Some("eor"),
        _ => None,
    } {
        let arr = if (w >> 30) & 1 != 0 { "16b" } else { "8b" };
        let rm = crate::arch::aarch64::regs::vreg(((w >> 16) & 31) as u8, Some(arr));
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
        ));
    }
    // NEON dup vd.arr, rn
    if (w & 0xbfe0_fc00) == 0x0e00_0c00 {
        let q = (w >> 30) & 1;
        let imm5 = (w >> 16) & 0x1f;
        let (arr, is64) = match (q, imm5) {
            (0, 1) => ("8b", false),
            (1, 1) => ("16b", false),
            (0, 2) => ("4h", false),
            (1, 2) => ("8h", false),
            (0, 4) => ("2s", false),
            (1, 4) => ("4s", false),
            (1, 8) => ("2d", true),
            _ => ("16b", false),
        };
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        let rn = gpr((w >> 5) & 31, is64);
        return Ok(Instruction::new(
            Arch::Aarch64,
            "dup",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    // NEON tbl (1-reg table)
    if (w & 0xbfe0_fc00) == 0x0e00_0000 {
        let arr = if (w >> 30) & 1 != 0 { "16b" } else { "8b" };
        let rm = crate::arch::aarch64::regs::vreg(((w >> 16) & 31) as u8, Some(arr));
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some("16b"));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            "tbl",
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
        ));
    }
    // NEON byte/word comparisons, min/max, mul, uqadd, zip1/2, uzp1/2
    if let Some(mnem) = match w & 0xbf20_fc00 {
        0x2e20_8c00 => Some("cmeq"),
        0x0e20_3400 => Some("cmgt"),
        0x2e20_3400 => Some("cmhi"),
        0x2e20_3c00 => Some("cmhs"),
        0x2e20_6c00 => Some("umin"),
        0x2e20_6400 => Some("umax"),
        0x0e20_9c00 => Some("mul"),
        0x2e20_0c00 => Some("uqadd"),
        0x0e00_3800 => Some("zip1"),
        0x0e00_7800 => Some("zip2"),
        0x0e00_1800 => Some("uzp1"),
        0x0e00_5800 => Some("uzp2"),
        _ => None,
    } {
        let q = (w >> 30) & 1;
        let sz = (w >> 22) & 3;
        let arr = match (q, sz) {
            (0, 0) => "8b",
            (1, 0) => "16b",
            (0, 1) => "4h",
            (1, 1) => "8h",
            (0, 2) => "2s",
            (1, 2) => "4s",
            _ => "2d",
        };
        let rm = crate::arch::aarch64::regs::vreg(((w >> 16) & 31) as u8, Some(arr));
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
        ));
    }
    // NEON umull / umull2 (8b/16b -> 8h, 4h/8h -> 4s, 2s/4s -> 2d)
    if (w & 0xbf20_fc00) == 0x2e20_c000 {
        let is2 = (w >> 30) & 1 != 0;
        let sz = (w >> 22) & 3;
        if let Some((dst_arr, src_arr)) = match sz {
            0 => Some(("8h", if is2 { "16b" } else { "8b" })),
            1 => Some(("4s", if is2 { "8h" } else { "4h" })),
            2 => Some(("2d", if is2 { "4s" } else { "2s" })),
            _ => None,
        } {
            let rm = crate::arch::aarch64::regs::vreg(((w >> 16) & 31) as u8, Some(src_arr));
            let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(src_arr));
            let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(dst_arr));
            return Ok(Instruction::new(
                Arch::Aarch64,
                if is2 { "umull2" } else { "umull" },
                vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
            ));
        }
    }
    // NEON uxtl / uxtl2 & uqxtn / uqxtn2
    if (w & 0xbf87_fc00) == 0x2f00_a400 {
        let is2 = (w >> 30) & 1 != 0;
        let immh = (w >> 19) & 0xf;
        if let Some((dst_arr, src_arr)) = match immh {
            0b0001 => Some(("8h", if is2 { "16b" } else { "8b" })),
            0b0010 => Some(("4s", if is2 { "8h" } else { "4h" })),
            0b0100 => Some(("2d", if is2 { "4s" } else { "2s" })),
            _ => None,
        } {
            let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(src_arr));
            let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(dst_arr));
            return Ok(Instruction::new(
                Arch::Aarch64,
                if is2 { "uxtl2" } else { "uxtl" },
                vec![Operand::Reg(rd), Operand::Reg(rn)],
            ));
        }
    }
    if (w & 0xbf3f_fc00) == 0x2e21_4800 {
        let is2 = (w >> 30) & 1 != 0;
        let sz = (w >> 22) & 3;
        if let Some((dst_arr, src_arr)) = match sz {
            0 => Some((if is2 { "16b" } else { "8b" }, "8h")),
            1 => Some((if is2 { "8h" } else { "4h" }, "4s")),
            2 => Some((if is2 { "4s" } else { "2s" }, "2d")),
            _ => None,
        } {
            let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(src_arr));
            let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(dst_arr));
            return Ok(Instruction::new(
                Arch::Aarch64,
                if is2 { "uqxtn2" } else { "uqxtn" },
                vec![Operand::Reg(rd), Operand::Reg(rn)],
            ));
        }
    }
    // NEON ushr / shl / shrn / shrn2
    if (w & 0xbf80_fc00) == 0x2f00_0400 || (w & 0xbf80_fc00) == 0x0f00_5400 {
        let is_ushr = (w & 0xbf80_fc00) == 0x2f00_0400;
        let q = (w >> 30) & 1;
        let imm = ((w >> 16) & 0x7f) as i64;
        let (esize, arr) = if imm >= 64 {
            (64i64, "2d")
        } else if imm >= 32 {
            (32, if q != 0 { "4s" } else { "2s" })
        } else if imm >= 16 {
            (16, if q != 0 { "8h" } else { "4h" })
        } else {
            (8, if q != 0 { "16b" } else { "8b" })
        };
        let shift = if is_ushr {
            2 * esize - imm
        } else {
            imm - esize
        };
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            if is_ushr { "ushr" } else { "shl" },
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(shift)],
        ));
    }
    if (w & 0xbff8_fc00) == 0x0f08_8400 {
        let is2 = (w >> 30) & 1 != 0;
        let imm = ((w >> 16) & 0x7f) as i64;
        let shift = 16 - imm;
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some("8h"));
        let rd =
            crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(if is2 { "16b" } else { "8b" }));
        return Ok(Instruction::new(
            Arch::Aarch64,
            if is2 { "shrn2" } else { "shrn" },
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Imm(shift)],
        ));
    }
    // NEON movi vd.{8b,16b}, #imm8
    if (w & 0xbff8_fc00) == 0x0f00_e400 {
        let arr = if (w >> 30) & 1 != 0 { "16b" } else { "8b" };
        let abc = (w >> 16) & 7;
        let defgh = (w >> 5) & 0x1f;
        let imm8 = ((abc << 5) | defgh) as i64;
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            "movi",
            vec![Operand::Reg(rd), Operand::Imm(imm8)],
        ));
    }
    if let Some(mnem) = match w & 0xbfa0_fc00 {
        0x0e20_d400 => Some("fadd"),
        0x0ea0_d400 => Some("fsub"),
        0x2e20_dc00 => Some("fmul"),
        0x2e20_fc00 => Some("fdiv"),
        0x0e20_cc00 => Some("fmla"),
        0x0ea0_cc00 => Some("fmls"),
        _ => None,
    } {
        let q = (w >> 30) & 1;
        let sz = (w >> 22) & 1;
        if let Some(arr) = match (q, sz) {
            (0, 0) => Some("2s"),
            (1, 0) => Some("4s"),
            (1, 1) => Some("2d"),
            _ => None,
        } {
            let rm = crate::arch::aarch64::regs::vreg(((w >> 16) & 31) as u8, Some(arr));
            let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
            let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
            return Ok(Instruction::new(
                Arch::Aarch64,
                mnem,
                vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
            ));
        }
    }

    // NEON integer vector add / sub & pairwise addp d, vn.2d
    if (w & 0x9f20_fc00) == 0x0e20_8400 {
        let q = (w >> 30) & 1;
        let is_sub = (w >> 29) & 1 != 0;
        let sz = (w >> 22) & 3;
        let arr = match (q, sz) {
            (0, 0) => "8b",
            (1, 0) => "16b",
            (0, 1) => "4h",
            (1, 1) => "8h",
            (0, 2) => "2s",
            (1, 2) => "4s",
            _ => "2d",
        };
        let rm = crate::arch::aarch64::regs::vreg(((w >> 16) & 31) as u8, Some(arr));
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some(arr));
        let rd = crate::arch::aarch64::regs::vreg((w & 31) as u8, Some(arr));
        return Ok(Instruction::new(
            Arch::Aarch64,
            if is_sub { "sub" } else { "add" },
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
        ));
    }
    if (w & 0xffff_fc00) == 0x5ef1_b800 {
        let rn = crate::arch::aarch64::regs::vreg(((w >> 5) & 31) as u8, Some("2d"));
        let rd = dreg((w & 31) as u8);
        return Ok(Instruction::new(
            Arch::Aarch64,
            "addp",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }

    // NEON scalar movi d_reg, #0 & vector movi v_reg.2d, #0
    if (w & 0xbfff_ffe0) == 0x2f00_e400 {
        let is_vec = (w >> 30) & 1 != 0;
        let rd = if is_vec {
            crate::arch::aarch64::regs::vreg((w & 31) as u8, Some("2d"))
        } else {
            dreg((w & 31) as u8)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            "movi",
            vec![Operand::Reg(rd), Operand::Imm(0)],
        ));
    }
    // Scalar FP FMA (fmadd, fmsub, fnmadd, fnmsub)
    if (w & 0xff00_0000) == 0x1f00_0000 {
        let is64 = ((w >> 22) & 3) == 1;
        let o1 = (w >> 21) & 1;
        let o0 = (w >> 15) & 1;
        let mk = |id: u32| {
            if is64 {
                dreg((id & 31) as u8)
            } else {
                sreg((id & 31) as u8)
            }
        };
        let mnem = match (o1, o0) {
            (0, 0) => "fmadd",
            (0, 1) => "fmsub",
            (1, 0) => "fnmadd",
            _ => "fnmsub",
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![
                Operand::Reg(mk(w)),
                Operand::Reg(mk(w >> 5)),
                Operand::Reg(mk(w >> 16)),
                Operand::Reg(mk(w >> 10)),
            ],
        ));
    }

    // Scalar FP data processing & fmov
    if (w & 0x7f20_0c00) == 0x1e20_0800 {
        let ftype = (w >> 22) & 3;
        let is64 = ftype == 1;
        let rm = if is64 {
            dreg(((w >> 16) & 31) as u8)
        } else {
            sreg(((w >> 16) & 31) as u8)
        };
        let opc = (w >> 12) & 0xf;
        let rn = if is64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rd = if is64 {
            dreg((w & 31) as u8)
        } else {
            sreg((w & 31) as u8)
        };
        let mnem = match opc {
            0 => "fmul",
            1 => "fdiv",
            2 => "fadd",
            3 => "fsub",
            _ => "fadd",
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn), Operand::Reg(rm)],
        ));
    }
    // Scalar FP compare (fcmp) & conditional select (fcsel)
    if (w & 0xff20_fc17) == 0x1e20_2000 {
        let is64 = ((w >> 22) & 3) == 1;
        let with_zero = (w >> 3) & 1 != 0;
        let rn = if is64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rhs = if with_zero {
            Operand::Imm(0)
        } else {
            let rm = if is64 {
                dreg(((w >> 16) & 31) as u8)
            } else {
                sreg(((w >> 16) & 31) as u8)
            };
            Operand::Reg(rm)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fcmp",
            vec![Operand::Reg(rn), rhs],
        ));
    }
    if (w & 0xff20_0c00) == 0x1e20_0c00 {
        let is64 = ((w >> 22) & 3) == 1;
        let mk = |id: u32| {
            if is64 {
                dreg((id & 31) as u8)
            } else {
                sreg((id & 31) as u8)
            }
        };
        let cc = CondCode::from_aarch64_bits((w >> 12) & 0xf).unwrap_or(CondCode::Al);
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fcsel",
            vec![
                Operand::Reg(mk(w)),
                Operand::Reg(mk(w >> 5)),
                Operand::Reg(mk(w >> 16)),
                Operand::Cond(cc),
            ],
        ));
    }
    // Scalar FP precision conversion (fcvt s <-> d)
    if (w & 0xffff_fc00) == 0x1e22_c000 {
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fcvt",
            vec![
                Operand::Reg(dreg((w & 31) as u8)),
                Operand::Reg(sreg(((w >> 5) & 31) as u8)),
            ],
        ));
    }
    if (w & 0xffff_fc00) == 0x1e62_4000 {
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fcvt",
            vec![
                Operand::Reg(sreg((w & 31) as u8)),
                Operand::Reg(dreg(((w >> 5) & 31) as u8)),
            ],
        ));
    }
    // Scalar FP fabs / fneg / fsqrt / fmov
    if (w & 0xff3f_fc00) == 0x1e20_c000 {
        let is64 = ((w >> 22) & 3) == 1;
        let rn = if is64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rd = if is64 {
            dreg((w & 31) as u8)
        } else {
            sreg((w & 31) as u8)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fabs",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0xff3f_fc00) == 0x1e21_4000 {
        let is64 = ((w >> 22) & 3) == 1;
        let rn = if is64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rd = if is64 {
            dreg((w & 31) as u8)
        } else {
            sreg((w & 31) as u8)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fneg",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0xff3f_fc00) == 0x1e21_c000 {
        let is64 = ((w >> 22) & 3) == 1;
        let rn = if is64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rd = if is64 {
            dreg((w & 31) as u8)
        } else {
            sreg((w & 31) as u8)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fsqrt",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0xff3f_fc00) == 0x1e20_4000 {
        let is64 = ((w >> 22) & 3) == 1;
        let rn = if is64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rd = if is64 {
            dreg((w & 31) as u8)
        } else {
            sreg((w & 31) as u8)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fmov",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0x7f3f_fc00) == 0x1e27_0000 {
        let is64 = (w >> 31) != 0;
        let rn = gpr((w >> 5) & 31, is64);
        let rd = if is64 {
            dreg((w & 31) as u8)
        } else {
            sreg((w & 31) as u8)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fmov",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0x7f3f_fc00) == 0x1e26_0000 {
        let is64 = (w >> 31) != 0;
        let rn = if is64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rd = gpr(w & 31, is64);
        return Ok(Instruction::new(
            Arch::Aarch64,
            "fmov",
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }

    if (w & 0x7f3e_fc00) == 0x1e38_0000 {
        let gpr64 = (w >> 31) != 0;
        let fp64 = ((w >> 22) & 3) == 1;
        let mnem = if ((w >> 16) & 1) == 0 {
            "fcvtzs"
        } else {
            "fcvtzu"
        };
        let rn = if fp64 {
            dreg(((w >> 5) & 31) as u8)
        } else {
            sreg(((w >> 5) & 31) as u8)
        };
        let rd = gpr(w & 31, gpr64);
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }
    if (w & 0x7f3e_fc00) == 0x1e22_0000 {
        let gpr64 = (w >> 31) != 0;
        let fp64 = ((w >> 22) & 3) == 1;
        let mnem = if ((w >> 16) & 1) == 0 {
            "scvtf"
        } else {
            "ucvtf"
        };
        let rn = gpr((w >> 5) & 31, gpr64);
        let rd = if fp64 {
            dreg((w & 31) as u8)
        } else {
            sreg((w & 31) as u8)
        };
        return Ok(Instruction::new(
            Arch::Aarch64,
            mnem,
            vec![Operand::Reg(rd), Operand::Reg(rn)],
        ));
    }

    Err(AsmaError::single(AsmaDiag::error(
        "M1021",
        format!("unknown AArch64 instruction word 0x{w:08x} at offset 0x{pc:x}"),
        None,
    )))
}

fn barrier_name(crm: u32) -> &'static str {
    match crm & 0xf {
        0x1 => "oshld",
        0x2 => "oshst",
        0x3 => "osh",
        0x5 => "nshld",
        0x6 => "nshst",
        0x7 => "nsh",
        0x9 => "ishld",
        0xa => "ishst",
        0xb => "ish",
        0xd => "ld",
        0xe => "st",
        _ => "sy",
    }
}

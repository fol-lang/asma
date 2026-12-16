use crate::arch::riscv64::regs::{fpr, gpr};
use crate::diag::{AsmaDiag, AsmaError};
use crate::ir::{Instruction, MemAddr, Operand};
use crate::target::Arch;

/// Decodes RISC-V 64 machine code (supports both 32-bit standard and 16-bit RVC instructions).
pub fn disassemble_bytes(bytes: &[u8]) -> Result<Vec<Instruction>, AsmaError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if pos + 2 > bytes.len() {
            return Err(AsmaError::single(AsmaDiag::error(
                "M1020",
                format!("truncated RISC-V instruction at offset 0x{pos:x}"),
                None,
            )));
        }
        let low16 = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        if (low16 & 0x3) != 0x3 {
            let mut inst = decode_rvc(low16, pos)?;
            inst.raw_bytes = bytes[pos..pos + 2].to_vec();
            out.push(inst);
            pos += 2;
        } else {
            if pos + 4 > bytes.len() {
                return Err(AsmaError::single(AsmaDiag::error(
                    "M1020",
                    format!("truncated 32-bit RISC-V instruction at offset 0x{pos:x}"),
                    None,
                )));
            }
            let w = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
            let mut inst = decode_word(w, pos)?;
            inst.raw_bytes = bytes[pos..pos + 4].to_vec();
            out.push(inst);
            pos += 4;
        }
    }
    Ok(out)
}

fn sext(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as i64) << shift) >> shift
}

fn decode_word(w: u32, pc: usize) -> Result<Instruction, AsmaError> {
    let opc = w & 0x7f;
    let rd = ((w >> 7) & 31) as u8;
    let f3 = (w >> 12) & 7;
    let rs1 = ((w >> 15) & 31) as u8;
    let rs2 = ((w >> 20) & 31) as u8;
    let f7 = (w >> 25) & 0x7f;

    match opc {
        0x37 => {
            let imm20 = ((w >> 12) & 0xfffff) as i64;
            Ok(Instruction::new(
                Arch::Riscv64,
                "lui",
                vec![Operand::Reg(gpr(rd)), Operand::Imm(imm20)],
            ))
        }
        0x17 => {
            let imm20 = ((w >> 12) & 0xfffff) as i64;
            Ok(Instruction::new(
                Arch::Riscv64,
                "auipc",
                vec![Operand::Reg(gpr(rd)), Operand::Imm(imm20)],
            ))
        }
        0x6f => {
            let b20 = (w >> 31) & 1;
            let b10_1 = (w >> 21) & 0x3ff;
            let b11 = (w >> 20) & 1;
            let b19_12 = (w >> 12) & 0xff;
            let imm = sext((b20 << 20) | (b19_12 << 12) | (b11 << 11) | (b10_1 << 1), 21);
            let target = (pc as i64 + imm) as u64;
            if rd == 0 {
                Ok(Instruction::new(
                    Arch::Riscv64,
                    "j",
                    vec![Operand::Label(format!(".L_{target:x}"))],
                ))
            } else {
                Ok(Instruction::new(
                    Arch::Riscv64,
                    "jal",
                    vec![Operand::Reg(gpr(rd)), Operand::Label(format!(".L_{target:x}"))],
                ))
            }
        }
        0x67 => {
            let imm = sext(w >> 20, 12);
            if rd == 0 && rs1 == 1 && imm == 0 {
                Ok(Instruction::new(Arch::Riscv64, "ret", vec![]))
            } else if rd == 0 && imm == 0 {
                Ok(Instruction::new(Arch::Riscv64, "jr", vec![Operand::Reg(gpr(rs1))]))
            } else {
                Ok(Instruction::new(
                    Arch::Riscv64,
                    "jalr",
                    vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs1)), Operand::Imm(imm)],
                ))
            }
        }
        0x63 => {
            let b12 = (w >> 31) & 1;
            let b10_5 = (w >> 25) & 0x3f;
            let b4_1 = (w >> 8) & 0xf;
            let b11 = (w >> 7) & 1;
            let imm = sext((b12 << 12) | (b11 << 11) | (b10_5 << 5) | (b4_1 << 1), 13);
            let target = (pc as i64 + imm) as u64;
            let mnem = match f3 {
                0 => "beq",
                1 => "bne",
                4 => "blt",
                5 => "bge",
                6 => "bltu",
                7 => "bgeu",
                _ => "beq",
            };
            Ok(Instruction::new(
                Arch::Riscv64,
                mnem,
                vec![
                    Operand::Reg(gpr(rs1)),
                    Operand::Reg(gpr(rs2)),
                    Operand::Label(format!(".L_{target:x}")),
                ],
            ))
        }
        0x03 | 0x07 => {
            if opc == 0x07 && matches!(f3, 0 | 5 | 6 | 7) {
                let mnem = match f3 {
                    0 => "vle8.v",
                    5 => "vle16.v",
                    6 => "vle32.v",
                    _ => "vle64.v",
                };
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    mnem,
                    vec![
                        Operand::Reg(crate::arch::riscv64::regs::vreg(rd)),
                        Operand::Mem(MemAddr {
                            base: Some(gpr(rs1)),
                            disp: 0,
                            ..MemAddr::default()
                        }),
                    ],
                ));
            }
            let imm = sext(w >> 20, 12);
            let (mnem, dst) = if opc == 0x07 {
                (if f3 == 2 { "flw" } else { "fld" }, fpr(rd))
            } else {
                let m = match f3 {
                    0 => "lb",
                    1 => "lh",
                    2 => "lw",
                    3 => "ld",
                    4 => "lbu",
                    5 => "lhu",
                    6 => "lwu",
                    _ => "ld",
                };
                (m, gpr(rd))
            };
            Ok(Instruction::new(
                Arch::Riscv64,
                mnem,
                vec![
                    Operand::Reg(dst),
                    Operand::Mem(MemAddr {
                        base: Some(gpr(rs1)),
                        disp: imm,
                        ..MemAddr::default()
                    }),
                ],
            ))
        }
        0x23 | 0x27 => {
            if opc == 0x27 && matches!(f3, 0 | 5 | 6 | 7) {
                let mnem = match f3 {
                    0 => "vse8.v",
                    5 => "vse16.v",
                    6 => "vse32.v",
                    _ => "vse64.v",
                };
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    mnem,
                    vec![
                        Operand::Reg(crate::arch::riscv64::regs::vreg(rd)),
                        Operand::Mem(MemAddr {
                            base: Some(gpr(rs1)),
                            disp: 0,
                            ..MemAddr::default()
                        }),
                    ],
                ));
            }
            let imm = sext(((w >> 25) << 5) | ((w >> 7) & 0x1f), 12);
            let (mnem, src) = if opc == 0x27 {
                (if f3 == 2 { "fsw" } else { "fsd" }, fpr(rs2))
            } else {
                let m = match f3 {
                    0 => "sb",
                    1 => "sh",
                    2 => "sw",
                    3 => "sd",
                    _ => "sd",
                };
                (m, gpr(rs2))
            };
            Ok(Instruction::new(
                Arch::Riscv64,
                mnem,
                vec![
                    Operand::Reg(src),
                    Operand::Mem(MemAddr {
                        base: Some(gpr(rs1)),
                        disp: imm,
                        ..MemAddr::default()
                    }),
                ],
            ))
        }
        0x13 => {
            let imm12 = (w >> 20) & 0xfff;
            let simm = sext(imm12, 12);
            if w == 0x0000_0013 {
                return Ok(Instruction::new(Arch::Riscv64, "nop", vec![]));
            }
            if f3 == 1 && matches!(imm12, 0x600 | 0x601 | 0x602) {
                let mnem = match imm12 {
                    0x600 => "clz",
                    0x601 => "ctz",
                    _ => "cpop",
                };
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    mnem,
                    vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs1))],
                ));
            }
            if f3 == 5 && imm12 == 0x6b8 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "rev8",
                    vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs1))],
                ));
            }
            if f3 == 5 && imm12 == 0x287 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "orc.b",
                    vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs1))],
                ));
            }
            match f3 {
                1 => Ok(Instruction::new(
                    Arch::Riscv64,
                    "slli",
                    vec![
                        Operand::Reg(gpr(rd)),
                        Operand::Reg(gpr(rs1)),
                        Operand::Imm((imm12 & 0x3f) as i64),
                    ],
                )),
                5 => {
                    let mnem = if (imm12 >> 6) == 0x10 { "srai" } else { "srli" };
                    Ok(Instruction::new(
                        Arch::Riscv64,
                        mnem,
                        vec![
                            Operand::Reg(gpr(rd)),
                            Operand::Reg(gpr(rs1)),
                            Operand::Imm((imm12 & 0x3f) as i64),
                        ],
                    ))
                }
                _ => {
                    let mnem = match f3 {
                        0 => "addi",
                        2 => "slti",
                        3 => "sltiu",
                        4 => "xori",
                        6 => "ori",
                        _ => "andi",
                    };
                    Ok(Instruction::new(
                        Arch::Riscv64,
                        mnem,
                        vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs1)), Operand::Imm(simm)],
                    ))
                }
            }
        }
        0x1b => {
            let imm12 = (w >> 20) & 0xfff;
            let simm = sext(imm12, 12);
            let (mnem, val) = match f3 {
                0 => ("addiw", simm),
                1 => ("slliw", (imm12 & 0x1f) as i64),
                5 => (
                    if (imm12 >> 5) == 0x20 { "sraiw" } else { "srliw" },
                    (imm12 & 0x1f) as i64,
                ),
                _ => ("addiw", simm),
            };
            Ok(Instruction::new(
                Arch::Riscv64,
                mnem,
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs1)), Operand::Imm(val)],
            ))
        }
        0x33 | 0x3b => {
            let is_w = opc == 0x3b;
            let mnem = match (is_w, f7, f3) {
                (false, 0x00, 0) => "add",
                (false, 0x20, 0) => "sub",
                (false, 0x00, 1) => "sll",
                (false, 0x00, 2) => "slt",
                (false, 0x00, 3) => "sltu",
                (false, 0x00, 4) => "xor",
                (false, 0x00, 5) => "srl",
                (false, 0x20, 5) => "sra",
                (false, 0x00, 6) => "or",
                (false, 0x00, 7) => "and",
                (false, 0x01, 0) => "mul",
                (false, 0x01, 1) => "mulh",
                (false, 0x01, 2) => "mulhsu",
                (false, 0x01, 3) => "mulhu",
                (false, 0x01, 4) => "div",
                (false, 0x01, 5) => "divu",
                (false, 0x01, 6) => "rem",
                (false, 0x01, 7) => "remu",
                (false, 0x30, 1) => "rol",
                (false, 0x30, 5) => "ror",
                (false, 0x05, 1) => "clmul",
                (false, 0x05, 2) => "clmulr",
                (false, 0x05, 3) => "clmulh",
                (true, 0x00, 0) => "addw",
                (true, 0x20, 0) => "subw",
                (true, 0x00, 1) => "sllw",
                (true, 0x00, 5) => "srlw",
                (true, 0x20, 5) => "sraw",
                (true, 0x01, 0) => "mulw",
                (true, 0x01, 4) => "divw",
                (true, 0x01, 5) => "divuw",
                (true, 0x01, 6) => "remw",
                (true, 0x01, 7) => "remuw",
                _ => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1021",
                        format!("unknown RV64 R-type 0x{w:08x} at 0x{pc:x}"),
                        None,
                    )));
                }
            };
            Ok(Instruction::new(
                Arch::Riscv64,
                mnem,
                vec![
                    Operand::Reg(gpr(rd)),
                    Operand::Reg(gpr(rs1)),
                    Operand::Reg(gpr(rs2)),
                ],
            ))
        }
        0x2f => {
            let f5 = f7 >> 2;
            let aq = (f7 >> 1) & 1;
            let rl = f7 & 1;
            let base = match f5 {
                0x02 => "lr",
                0x03 => "sc",
                0x01 => "amoswap",
                0x00 => "amoadd",
                0x04 => "amoxor",
                0x0c => "amoand",
                0x08 => "amoor",
                0x10 => "amomin",
                0x14 => "amomax",
                0x18 => "amominu",
                0x1c => "amomaxu",
                _ => "amoadd",
            };
            let width = if f3 == 3 { "d" } else { "w" };
            let ord = match (aq, rl) {
                (1, 1) => ".aqrl",
                (1, 0) => ".aq",
                (0, 1) => ".rl",
                _ => "",
            };
            let mnem = format!("{base}.{width}{ord}");
            let mem = Operand::Mem(MemAddr {
                base: Some(gpr(rs1)),
                disp: 0,
                ..MemAddr::default()
            });
            let ops = if base == "lr" {
                vec![Operand::Reg(gpr(rd)), mem]
            } else {
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs2)), mem]
            };
            Ok(Instruction::new(Arch::Riscv64, mnem, ops))
        }
        0x53 => {
            let mnem = match (f7, f3, rs2) {
                (0x00, _, _) => "fadd.s",
                (0x04, _, _) => "fsub.s",
                (0x08, _, _) => "fmul.s",
                (0x0c, _, _) => "fdiv.s",
                (0x01, _, _) => "fadd.d",
                (0x05, _, _) => "fsub.d",
                (0x09, _, _) => "fmul.d",
                (0x0d, _, _) => "fdiv.d",
                (0x10, 0, _) if rs1 == rs2 => "fmv.s",
                (0x10, 1, _) if rs1 == rs2 => "fneg.s",
                (0x10, 2, _) if rs1 == rs2 => "fabs.s",
                (0x10, 0, _) => "fsgnj.s",
                (0x10, 1, _) => "fsgnjn.s",
                (0x10, 2, _) => "fsgnjx.s",
                (0x11, 0, _) if rs1 == rs2 => "fmv.d",
                (0x11, 1, _) if rs1 == rs2 => "fneg.d",
                (0x11, 2, _) if rs1 == rs2 => "fabs.d",
                (0x11, 0, _) => "fsgnj.d",
                (0x11, 1, _) => "fsgnjn.d",
                (0x11, 2, _) => "fsgnjx.d",
                (0x14, 0, _) => "fmin.s",
                (0x14, 1, _) => "fmax.s",
                (0x15, 0, _) => "fmin.d",
                (0x15, 1, _) => "fmax.d",
                (0x20, _, 1) => "fcvt.s.d",
                (0x21, _, 0) => "fcvt.d.s",
                (0x2c, _, _) => "fsqrt.s",
                (0x2d, _, _) => "fsqrt.d",
                (0x50, 2, _) => "feq.s",
                (0x50, 1, _) => "flt.s",
                (0x50, 0, _) => "fle.s",
                (0x51, 2, _) => "feq.d",
                (0x51, 1, _) => "flt.d",
                (0x51, 0, _) => "fle.d",
                (0x60, _, 0) => "fcvt.w.s",
                (0x60, _, 1) => "fcvt.wu.s",
                (0x60, _, 2) => "fcvt.l.s",
                (0x60, _, 3) => "fcvt.lu.s",
                (0x61, _, 0) => "fcvt.w.d",
                (0x61, _, 1) => "fcvt.wu.d",
                (0x61, _, 2) => "fcvt.l.d",
                (0x61, _, 3) => "fcvt.lu.d",
                (0x68, _, 0) => "fcvt.s.w",
                (0x68, _, 1) => "fcvt.s.wu",
                (0x68, _, 2) => "fcvt.s.l",
                (0x68, _, 3) => "fcvt.s.lu",
                (0x69, _, 0) => "fcvt.d.w",
                (0x69, _, 1) => "fcvt.d.wu",
                (0x69, _, 2) => "fcvt.d.l",
                (0x69, _, 3) => "fcvt.d.lu",
                (0x70, 0, _) => "fmv.x.w",
                (0x78, 0, _) => "fmv.w.x",
                (0x71, 0, _) => "fmv.x.d",
                (0x79, 0, _) => "fmv.d.x",
                _ => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1021",
                        format!("unknown RV64 FP instruction 0x{w:08x} at 0x{pc:x}"),
                        None,
                    )));
                }
            };
            let ops = match mnem {
                "fsqrt.s" | "fsqrt.d" | "fcvt.s.d" | "fcvt.d.s" | "fmv.s" | "fneg.s" | "fabs.s"
                | "fmv.d" | "fneg.d" | "fabs.d" => {
                    vec![Operand::Reg(fpr(rd)), Operand::Reg(fpr(rs1))]
                }
                "fmv.x.w" | "fmv.x.d" | "fcvt.w.s" | "fcvt.wu.s" | "fcvt.l.s" | "fcvt.lu.s"
                | "fcvt.w.d" | "fcvt.wu.d" | "fcvt.l.d" | "fcvt.lu.d" => {
                    vec![Operand::Reg(gpr(rd)), Operand::Reg(fpr(rs1))]
                }
                "fmv.w.x" | "fmv.d.x" | "fcvt.s.w" | "fcvt.s.wu" | "fcvt.s.l" | "fcvt.s.lu"
                | "fcvt.d.w" | "fcvt.d.wu" | "fcvt.d.l" | "fcvt.d.lu" => {
                    vec![Operand::Reg(fpr(rd)), Operand::Reg(gpr(rs1))]
                }
                "feq.s" | "flt.s" | "fle.s" | "feq.d" | "flt.d" | "fle.d" => vec![
                    Operand::Reg(gpr(rd)),
                    Operand::Reg(fpr(rs1)),
                    Operand::Reg(fpr(rs2)),
                ],
                _ => vec![
                    Operand::Reg(fpr(rd)),
                    Operand::Reg(fpr(rs1)),
                    Operand::Reg(fpr(rs2)),
                ],
            };
            Ok(Instruction::new(Arch::Riscv64, mnem, ops))
        }
        0x0f => Ok(Instruction::new(Arch::Riscv64, "fence", vec![])),
        0x73 => {
            if w == 0x0000_0073 {
                Ok(Instruction::new(Arch::Riscv64, "ecall", vec![]))
            } else {
                Ok(Instruction::new(Arch::Riscv64, "ebreak", vec![]))
            }
        }
        0x43 | 0x47 | 0x4b | 0x4f => {
            let fmt = (w >> 25) & 3;
            let rs3 = ((w >> 27) & 31) as u8;
            let mnem = match (opc, fmt) {
                (0x43, 0) => "fmadd.s",
                (0x47, 0) => "fmsub.s",
                (0x4b, 0) => "fnmsub.s",
                (0x4f, 0) => "fnmadd.s",
                (0x43, 1) => "fmadd.d",
                (0x47, 1) => "fmsub.d",
                (0x4b, 1) => "fnmsub.d",
                _ => "fnmadd.d",
            };
            Ok(Instruction::new(
                Arch::Riscv64,
                mnem,
                vec![
                    Operand::Reg(fpr(rd)),
                    Operand::Reg(fpr(rs1)),
                    Operand::Reg(fpr(rs2)),
                    Operand::Reg(fpr(rs3)),
                ],
            ))
        }
        0x57 => {
            let vr = crate::arch::riscv64::regs::vreg;
            if f3 == 7 && (w >> 31) == 0 {
                let vtype = (w >> 20) & 0x7ff;
                let sew = match (vtype >> 3) & 7 {
                    0 => "e8",
                    1 => "e16",
                    2 => "e32",
                    _ => "e64",
                };
                let lmul = match vtype & 7 {
                    1 => "m2",
                    2 => "m4",
                    3 => "m8",
                    5 => "mf8",
                    6 => "mf4",
                    7 => "mf2",
                    _ => "m1",
                };
                let mut ops = vec![
                    Operand::Reg(gpr(rd)),
                    Operand::Reg(gpr(rs1)),
                    Operand::Label(sew.to_string()),
                    Operand::Label(lmul.to_string()),
                ];
                if (vtype & (1 << 6)) != 0 {
                    ops.push(Operand::Label("ta".to_string()));
                }
                if (vtype & (1 << 7)) != 0 {
                    ops.push(Operand::Label("ma".to_string()));
                }
                return Ok(Instruction::new(Arch::Riscv64, "vsetvli", ops));
            }
            let f6 = (w >> 26) & 0x3f;
            if f3 == 5 && f6 == 0x17 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "vfmv.v.f",
                    vec![Operand::Reg(vr(rd)), Operand::Reg(fpr(rs1))],
                ));
            }
            if f3 == 1 && f6 == 0x10 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "vfmv.f.s",
                    vec![Operand::Reg(fpr(rd)), Operand::Reg(vr(rs2))],
                ));
            }
            if f3 == 1 {
                return match f6 {
                    0x00 => Ok(Instruction::new(Arch::Riscv64, "vfadd.vv", vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2)), Operand::Reg(vr(rs1))])),
                    0x01 => Ok(Instruction::new(Arch::Riscv64, "vfredusum.vs", vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2)), Operand::Reg(vr(rs1))])),
                    0x24 => Ok(Instruction::new(Arch::Riscv64, "vfmul.vv", vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2)), Operand::Reg(vr(rs1))])),
                    0x2c => Ok(Instruction::new(Arch::Riscv64, "vfmacc.vv", vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs1)), Operand::Reg(vr(rs2))])),
                    _ => Err(AsmaError::single(AsmaDiag::error("M1021", format!("unknown RVV instruction 0x{w:08x} at 0x{pc:x}"), None))),
                };
            }
            if f3 == 4 && f6 == 0x17 && rs2 == 0 {
                return Ok(Instruction::new(Arch::Riscv64, "vmv.v.x", vec![Operand::Reg(vr(rd)), Operand::Reg(gpr(rs1))]));
            }
            if f3 == 3 && f6 == 0x17 && rs2 == 0 {
                return Ok(Instruction::new(Arch::Riscv64, "vmv.v.i", vec![Operand::Reg(vr(rd)), Operand::Imm(sext(rs1 as u32, 5))]));
            }
            if f3 == 2 && f6 == 0x12 && rs1 == 6 {
                return Ok(Instruction::new(Arch::Riscv64, "vzext.vf2", vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2))]));
            }
            if f3 == 2 && f6 == 0x10 && matches!(rs1, 16 | 17) {
                let mnem = if rs1 == 16 { "vcpop.m" } else { "vfirst.m" };
                return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(gpr(rd)), Operand::Reg(vr(rs2))]));
            }
            if f3 == 0 {
                if let Some(mnem) = match f6 {
                    0x00 => Some("vadd.vv"),
                    0x02 => Some("vsub.vv"),
                    0x04 => Some("vminu.vv"),
                    0x06 => Some("vmaxu.vv"),
                    0x09 => Some("vand.vv"),
                    0x0a => Some("vor.vv"),
                    0x0b => Some("vxor.vv"),
                    0x0c => Some("vrgather.vv"),
                    0x18 => Some("vmseq.vv"),
                    0x19 => Some("vmsne.vv"),
                    0x20 => Some("vsaddu.vv"),
                    _ => None,
                } {
                    return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2)), Operand::Reg(vr(rs1))]));
                }
            }
            if f3 == 2 {
                if matches!(f6, 0x3c | 0x3d) {
                    let mnem = if f6 == 0x3c { "vwmaccu.vv" } else { "vwmacc.vv" };
                    return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs1)), Operand::Reg(vr(rs2))]));
                }
                if let Some(mnem) = match f6 {
                    0x18 => Some("vmandn.mm"),
                    0x19 => Some("vmand.mm"),
                    0x1a => Some("vmor.mm"),
                    0x1b => Some("vmxor.mm"),
                    0x1d => Some("vmnand.mm"),
                    0x25 => Some("vmul.vv"),
                    0x38 => Some("vwmulu.vv"),
                    _ => None,
                } {
                    return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2)), Operand::Reg(vr(rs1))]));
                }
            }
            if f3 == 4 {
                if let Some(mnem) = match f6 {
                    0x00 => Some("vadd.vx"),
                    0x02 => Some("vsub.vx"),
                    0x03 => Some("vrsub.vx"),
                    0x09 => Some("vand.vx"),
                    0x0a => Some("vor.vx"),
                    0x0b => Some("vxor.vx"),
                    0x18 => Some("vmseq.vx"),
                    0x19 => Some("vmsne.vx"),
                    0x1a => Some("vmsltu.vx"),
                    0x1b => Some("vmslt.vx"),
                    0x1c => Some("vmsleu.vx"),
                    0x1d => Some("vmsle.vx"),
                    0x1e => Some("vmsgtu.vx"),
                    0x1f => Some("vmsgt.vx"),
                    _ => None,
                } {
                    return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2)), Operand::Reg(gpr(rs1))]));
                }
            }
            if f3 == 3 {
                if let Some((mnem, signed)) = match f6 {
                    0x00 => Some(("vadd.vi", true)),
                    0x18 => Some(("vmseq.vi", true)),
                    0x1f => Some(("vmsgt.vi", true)),
                    0x25 => Some(("vsll.vi", false)),
                    0x28 => Some(("vsrl.vi", false)),
                    0x2e => Some(("vnclipu.wi", false)),
                    _ => None,
                } {
                    let imm = if signed { sext(rs1 as u32, 5) } else { rs1 as i64 };
                    return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(vr(rd)), Operand::Reg(vr(rs2)), Operand::Imm(imm)]));
                }
            }
            Err(AsmaError::single(AsmaDiag::error("M1021", format!("unknown RVV instruction 0x{w:08x} at 0x{pc:x}"), None)))
        }
        _ => Err(AsmaError::single(AsmaDiag::error(
            "M1021",
            format!("unknown RISC-V 64 instruction 0x{w:08x} at offset 0x{pc:x}"),
            None,
        ))),
    }
}

/// Decodes 16-bit RV64C compressed instructions into canonical RV64 instructions.
fn decode_rvc(hw: u16, pc: usize) -> Result<Instruction, AsmaError> {
    let op = hw & 0x3;
    let f3 = (hw >> 13) & 0x7;
    let cr = |bits3: u16| -> u8 { ((bits3 & 7) + 8) as u8 };
    let mem = |base: u8, disp: i64| -> Operand {
        Operand::Mem(MemAddr {
            base: Some(gpr(base)),
            disp,
            ..MemAddr::default()
        })
    };

    if hw == 0x0001 {
        return Ok(Instruction::new(Arch::Riscv64, "nop", vec![]));
    }
    if hw == 0x8082 {
        return Ok(Instruction::new(Arch::Riscv64, "ret", vec![]));
    }
    if hw == 0x9002 {
        return Ok(Instruction::new(Arch::Riscv64, "ebreak", vec![]));
    }

    match (op, f3) {
        // Quadrant 00: c.addi4spn, c.fld, c.lw, c.ld, c.fsd, c.sw, c.sd
        (0, 0) if hw != 0 => {
            let rd = cr(hw >> 2);
            let nzuimm = (((hw >> 11) & 3) << 4)
                | (((hw >> 7) & 15) << 6)
                | (((hw >> 6) & 1) << 2)
                | (((hw >> 5) & 1) << 3);
            return Ok(Instruction::new(
                Arch::Riscv64,
                "addi",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(2)), Operand::Imm(nzuimm as i64)],
            ));
        }
        (0, 1) | (0, 3) | (0, 5) | (0, 7) => {
            let r2 = cr(hw >> 2);
            let r1 = cr(hw >> 7);
            let disp = ((((hw >> 10) & 7) << 3) | (((hw >> 5) & 3) << 6)) as i64;
            let (mnem, reg) = match f3 {
                1 => ("fld", fpr(r2)),
                3 => ("ld", gpr(r2)),
                5 => ("fsd", fpr(r2)),
                _ => ("sd", gpr(r2)),
            };
            return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(reg), mem(r1, disp)]));
        }
        (0, 2) | (0, 6) => {
            let r2 = cr(hw >> 2);
            let r1 = cr(hw >> 7);
            let disp = ((((hw >> 10) & 7) << 3) | (((hw >> 6) & 1) << 2) | (((hw >> 5) & 1) << 6)) as i64;
            let mnem = if f3 == 2 { "lw" } else { "sw" };
            return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(gpr(r2)), mem(r1, disp)]));
        }

        // Quadrant 01: c.addi, c.addiw, c.li, c.addi16sp/c.lui, c.srli/srai/andi/sub/xor/or/and/subw/addw, c.j, c.beqz, c.bnez
        (1, 0) => {
            let rd = ((hw >> 7) & 31) as u8;
            let imm = sext((((hw >> 12) & 1) << 5) as u32 | ((hw >> 2) & 0x1f) as u32, 6);
            if rd == 0 {
                return Ok(Instruction::new(Arch::Riscv64, "nop", vec![]));
            }
            return Ok(Instruction::new(
                Arch::Riscv64,
                "addi",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Imm(imm)],
            ));
        }
        (1, 1) => {
            let rd = ((hw >> 7) & 31) as u8;
            let imm = sext((((hw >> 12) & 1) << 5) as u32 | ((hw >> 2) & 0x1f) as u32, 6);
            return Ok(Instruction::new(
                Arch::Riscv64,
                "addiw",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Imm(imm)],
            ));
        }
        (1, 2) => {
            let rd = ((hw >> 7) & 31) as u8;
            let imm = sext((((hw >> 12) & 1) << 5) as u32 | ((hw >> 2) & 0x1f) as u32, 6);
            return Ok(Instruction::new(
                Arch::Riscv64,
                "addi",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(0)), Operand::Imm(imm)],
            ));
        }
        (1, 3) => {
            let rd = ((hw >> 7) & 31) as u8;
            if rd == 2 {
                let raw = (((hw >> 12) & 1) << 9)
                    | (((hw >> 6) & 1) << 4)
                    | (((hw >> 5) & 1) << 6)
                    | (((hw >> 3) & 3) << 7)
                    | (((hw >> 2) & 1) << 5);
                let nzimm = sext(raw as u32, 10);
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "addi",
                    vec![Operand::Reg(gpr(2)), Operand::Reg(gpr(2)), Operand::Imm(nzimm)],
                ));
            }
            let imm20 = (sext((((hw >> 12) & 1) << 5) as u32 | ((hw >> 2) & 0x1f) as u32, 6)) & 0xfffff;
            return Ok(Instruction::new(
                Arch::Riscv64,
                "lui",
                vec![Operand::Reg(gpr(rd)), Operand::Imm(imm20)],
            ));
        }
        (1, 4) => {
            let sub2 = (hw >> 10) & 3;
            let rd = cr(hw >> 7);
            match sub2 {
                0 | 1 => {
                    let shamt = ((((hw >> 12) & 1) << 5) | ((hw >> 2) & 0x1f)) as i64;
                    let mnem = if sub2 == 0 { "srli" } else { "srai" };
                    return Ok(Instruction::new(
                        Arch::Riscv64,
                        mnem,
                        vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Imm(shamt)],
                    ));
                }
                2 => {
                    let imm = sext((((hw >> 12) & 1) << 5) as u32 | ((hw >> 2) & 0x1f) as u32, 6);
                    return Ok(Instruction::new(
                        Arch::Riscv64,
                        "andi",
                        vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Imm(imm)],
                    ));
                }
                _ => {
                    let rs2 = cr(hw >> 2);
                    let b12 = (hw >> 12) & 1;
                    let f2 = (hw >> 5) & 3;
                    let mnem = match (b12, f2) {
                        (0, 0) => "sub",
                        (0, 1) => "xor",
                        (0, 2) => "or",
                        (0, 3) => "and",
                        (1, 0) => "subw",
                        (1, 1) => "addw",
                        _ => {
                            return Err(AsmaError::single(AsmaDiag::error(
                                "M1021",
                                format!("unsupported 16-bit RVC ALU instruction 0x{hw:04x} at offset 0x{pc:x}"),
                                None,
                            )));
                        }
                    };
                    return Ok(Instruction::new(
                        Arch::Riscv64,
                        mnem,
                        vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs2))],
                    ));
                }
            }
        }
        (1, 5) => {
            let raw = (((hw >> 12) & 1) << 11)
                | (((hw >> 11) & 1) << 4)
                | (((hw >> 9) & 3) << 8)
                | (((hw >> 8) & 1) << 10)
                | (((hw >> 7) & 1) << 6)
                | (((hw >> 6) & 1) << 7)
                | (((hw >> 3) & 7) << 1)
                | (((hw >> 2) & 1) << 5);
            let disp = sext(raw as u32, 12);
            let target = (pc as i64 + disp) as u64;
            return Ok(Instruction::new(
                Arch::Riscv64,
                "j",
                vec![Operand::Label(format!(".L_{target:x}"))],
            ));
        }
        (1, 6) | (1, 7) => {
            let rs1 = cr(hw >> 7);
            let raw = (((hw >> 12) & 1) << 8)
                | (((hw >> 10) & 3) << 3)
                | (((hw >> 5) & 3) << 6)
                | (((hw >> 3) & 3) << 1)
                | (((hw >> 2) & 1) << 5);
            let disp = sext(raw as u32, 9);
            let target = (pc as i64 + disp) as u64;
            let mnem = if f3 == 6 { "beq" } else { "bne" };
            return Ok(Instruction::new(
                Arch::Riscv64,
                mnem,
                vec![
                    Operand::Reg(gpr(rs1)),
                    Operand::Reg(gpr(0)),
                    Operand::Label(format!(".L_{target:x}")),
                ],
            ));
        }

        // Quadrant 10: c.slli, c.fldsp, c.lwsp, c.ldsp, c.jr/mv/jalr/add, c.fsdsp, c.swsp, c.sdsp
        (2, 0) => {
            let rd = ((hw >> 7) & 31) as u8;
            let shamt = ((((hw >> 12) & 1) << 5) | ((hw >> 2) & 0x1f)) as i64;
            return Ok(Instruction::new(
                Arch::Riscv64,
                "slli",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Imm(shamt)],
            ));
        }
        (2, 1) | (2, 3) => {
            let rd = ((hw >> 7) & 31) as u8;
            let disp = ((((hw >> 12) & 1) << 5) | (((hw >> 5) & 3) << 3) | (((hw >> 2) & 7) << 6)) as i64;
            let (mnem, reg) = if f3 == 1 { ("fld", fpr(rd)) } else { ("ld", gpr(rd)) };
            return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(reg), mem(2, disp)]));
        }
        (2, 2) => {
            let rd = ((hw >> 7) & 31) as u8;
            let disp = ((((hw >> 12) & 1) << 5) | (((hw >> 4) & 7) << 2) | (((hw >> 2) & 3) << 6)) as i64;
            return Ok(Instruction::new(Arch::Riscv64, "lw", vec![Operand::Reg(gpr(rd)), mem(2, disp)]));
        }
        (2, 4) => {
            let bit12 = (hw >> 12) & 1;
            let rd = ((hw >> 7) & 31) as u8;
            let rs2 = ((hw >> 2) & 31) as u8;
            if bit12 == 0 && rs2 == 0 {
                return Ok(Instruction::new(Arch::Riscv64, "jr", vec![Operand::Reg(gpr(rd))]));
            }
            if bit12 == 0 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "addi",
                    vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs2)), Operand::Imm(0)],
                ));
            }
            if rs2 == 0 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "jalr",
                    vec![Operand::Reg(gpr(1)), Operand::Reg(gpr(rd)), Operand::Imm(0)],
                ));
            }
            return Ok(Instruction::new(
                Arch::Riscv64,
                "add",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs2))],
            ));
        }
        (2, 5) | (2, 7) => {
            let rs2 = ((hw >> 2) & 31) as u8;
            let disp = ((((hw >> 10) & 7) << 3) | (((hw >> 7) & 7) << 6)) as i64;
            let (mnem, reg) = if f3 == 5 { ("fsd", fpr(rs2)) } else { ("sd", gpr(rs2)) };
            return Ok(Instruction::new(Arch::Riscv64, mnem, vec![Operand::Reg(reg), mem(2, disp)]));
        }
        (2, 6) => {
            let rs2 = ((hw >> 2) & 31) as u8;
            let disp = ((((hw >> 9) & 15) << 2) | (((hw >> 7) & 3) << 6)) as i64;
            return Ok(Instruction::new(Arch::Riscv64, "sw", vec![Operand::Reg(gpr(rs2)), mem(2, disp)]));
        }
        _ => {}
    }
    Err(AsmaError::single(AsmaDiag::error(
        "M1021",
        format!("unsupported 16-bit RVC instruction 0x{hw:04x} at offset 0x{pc:x}"),
        None,
    )))
}

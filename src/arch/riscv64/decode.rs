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
            if opc == 0x07 && f3 == 7 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "vle64.v",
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
            if opc == 0x27 && f3 == 7 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "vse64.v",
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
            let mnem = match (f7, f3) {
                (0x00, _) => "fadd.s",
                (0x04, _) => "fsub.s",
                (0x08, _) => "fmul.s",
                (0x0c, _) => "fdiv.s",
                (0x01, _) => "fadd.d",
                (0x05, _) => "fsub.d",
                (0x09, _) => "fmul.d",
                (0x0d, _) => "fdiv.d",
                (0x2c, _) => "fsqrt.s",
                (0x2d, _) => "fsqrt.d",
                (0x50, 2) => "feq.s",
                (0x50, 1) => "flt.s",
                (0x50, 0) => "fle.s",
                (0x51, 2) => "feq.d",
                (0x51, 1) => "flt.d",
                (0x51, 0) => "fle.d",
                (0x71, 0) => "fmv.x.d",
                (0x79, 0) => "fmv.d.x",
                (0x69, _) => "fcvt.d.l",
                (0x61, _) => "fcvt.l.d",
                _ => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1021",
                        format!("unknown RV64 FP instruction 0x{w:08x} at 0x{pc:x}"),
                        None,
                    )));
                }
            };
            let ops = match mnem {
                "fsqrt.s" | "fsqrt.d" => vec![Operand::Reg(fpr(rd)), Operand::Reg(fpr(rs1))],
                "fmv.x.d" | "fcvt.l.d" => vec![Operand::Reg(gpr(rd)), Operand::Reg(fpr(rs1))],
                "fmv.d.x" | "fcvt.d.l" => vec![Operand::Reg(fpr(rd)), Operand::Reg(gpr(rs1))],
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
        0x43 | 0x47 | 0x4f => {
            let fmt = (w >> 25) & 3;
            let rs3 = ((w >> 27) & 31) as u8;
            let mnem = match (opc, fmt) {
                (0x43, 0) => "fmadd.s",
                (0x47, 0) => "fmsub.s",
                (0x4f, 0) => "fnmadd.s",
                (0x43, 1) => "fmadd.d",
                (0x47, 1) => "fmsub.d",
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
            Err(AsmaError::single(AsmaDiag::error("M1021", format!("unknown RVV instruction 0x{w:08x} at 0x{pc:x}"), None)))
        }
        _ => Err(AsmaError::single(AsmaDiag::error(
            "M1021",
            format!("unknown RISC-V 64 instruction 0x{w:08x} at offset 0x{pc:x}"),
            None,
        ))),
    }
}

/// Decodes common 16-bit RVC compressed instructions into their canonical RV64 equivalents.
fn decode_rvc(hw: u16, pc: usize) -> Result<Instruction, AsmaError> {
    let op = hw & 0x3;
    let f3 = (hw >> 13) & 0x7;
    if hw == 0x0001 {
        return Ok(Instruction::new(Arch::Riscv64, "nop", vec![]));
    }
    if hw == 0x8082 {
        return Ok(Instruction::new(Arch::Riscv64, "ret", vec![]));
    }
    match (op, f3) {
        // C.MV / C.ADD / C.JR / C.JALR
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
            if rd != 0 && rs2 != 0 {
                return Ok(Instruction::new(
                    Arch::Riscv64,
                    "add",
                    vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Reg(gpr(rs2))],
                ));
            }
        }
        // C.ADDI
        (1, 0) => {
            let rd = ((hw >> 7) & 31) as u8;
            let imm = sext((((hw >> 12) & 1) << 5) as u32 | ((hw >> 2) & 0x1f) as u32, 6);
            return Ok(Instruction::new(
                Arch::Riscv64,
                "addi",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(rd)), Operand::Imm(imm)],
            ));
        }
        // C.LI
        (1, 2) => {
            let rd = ((hw >> 7) & 31) as u8;
            let imm = sext((((hw >> 12) & 1) << 5) as u32 | ((hw >> 2) & 0x1f) as u32, 6);
            return Ok(Instruction::new(
                Arch::Riscv64,
                "addi",
                vec![Operand::Reg(gpr(rd)), Operand::Reg(gpr(0)), Operand::Imm(imm)],
            ));
        }
        _ => {}
    }
    Err(AsmaError::single(AsmaDiag::error(
        "M1021",
        format!("unsupported 16-bit RVC instruction 0x{hw:04x} at offset 0x{pc:x}"),
        None,
    )))
}

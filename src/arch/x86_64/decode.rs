use crate::arch::x86_64::encode::cond_canonical_name;
use crate::arch::x86_64::regs::{gpr16, gpr32, gpr64, gpr8, xmm, ymm};
use crate::diag::{AsmaDiag, AsmaError};
use crate::ir::{Instruction, MemAddr, Operand, Reg};
use crate::target::Arch;

/// Decodes a stream of x86_64 machine code bytes into typed instructions.
pub fn disassemble_bytes(bytes: &[u8]) -> Result<Vec<Instruction>, AsmaError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (mut inst, len) = decode_one(&bytes[pos..], pos)?;
        inst.raw_bytes = bytes[pos..pos + len].to_vec();
        out.push(inst);
        pos += len;
    }
    Ok(out)
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Prefixes {
    pub(super) lock: bool,
    pub(super) op_size_66: bool,
    pub(super) rep_f3: bool,
    pub(super) repne_f2: bool,
    pub(super) rex: Option<u8>,
}

impl Prefixes {
    fn rex_w(&self) -> bool {
        self.rex.is_some_and(|r| r & 0x08 != 0)
    }
    fn rex_r(&self) -> u8 {
        if self.rex.is_some_and(|r| r & 0x04 != 0) {
            8
        } else {
            0
        }
    }
    fn rex_x(&self) -> u8 {
        if self.rex.is_some_and(|r| r & 0x02 != 0) {
            8
        } else {
            0
        }
    }
    fn rex_b(&self) -> u8 {
        if self.rex.is_some_and(|r| r & 0x01 != 0) {
            8
        } else {
            0
        }
    }
    fn gpr_width(&self, byte_op: bool) -> u16 {
        if byte_op {
            8
        } else if self.rex_w() {
            64
        } else if self.op_size_66 {
            16
        } else {
            32
        }
    }
}

fn make_gpr(id: u8, width: u16, has_rex: bool) -> Reg {
    match width {
        8 => gpr8(id, has_rex),
        16 => gpr16(id),
        32 => gpr32(id),
        _ => gpr64(id),
    }
}

fn decode_one(buf: &[u8], base_off: usize) -> Result<(Instruction, usize), AsmaError> {
    let mut i = 0usize;
    let mut p = Prefixes::default();

    while i < buf.len() {
        match buf[i] {
            0xf0 => {
                p.lock = true;
                i += 1;
            }
            0x66 => {
                p.op_size_66 = true;
                i += 1;
            }
            0xf3 => {
                p.rep_f3 = true;
                i += 1;
            }
            0xf2 => {
                p.repne_f2 = true;
                i += 1;
            }
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67 => {
                i += 1;
            }
            0x3a => {
            let op3 = read_u8(buf, &mut i, base_off)?;
            if op3 == 0x44 && p.op_size_66 {
                let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
                let imm = read_u8(buf, &mut i, base_off)? as i64;
                return Ok((
                    Instruction::new(
                        Arch::X86_64,
                        "pclmulqdq",
                        vec![Operand::Reg(xmm(reg_id)), rm_op, Operand::Imm(imm)],
                    ),
                    i,
                ));
            }
            return Err(AsmaError::single(AsmaDiag::error(
                "M1021",
                format!("unknown 0x0f 0x3a 0x{op3:02x} at offset 0x{base_off:x}"),
                None,
            )));
        }
        0x40..=0x4f => {
                p.rex = Some(buf[i]);
                i += 1;
            }
            _ => break,
        }
    }

    if i >= buf.len() {
        return Err(AsmaError::single(AsmaDiag::error(
            "M1020",
            format!("truncated x86_64 instruction at offset 0x{base_off:x}"),
            None,
        )));
    }

    let op = buf[i];
    i += 1;

    // 2-byte (`0xC5`) and 3-byte (`0xC4`) VEX prefix escape (AVX/AVX2/FMA3/BMI2/VAES)
    if matches!(op, 0xc4 | 0xc5) && p.rex.is_none() && !p.op_size_66 && !p.rep_f3 && !p.repne_f2 {
        return super::vex::decode_vex(buf, i, op, base_off);
    }

    // 2-byte and 3-byte opcode escape (0x0f ...)
    if op == 0x0f {
        return decode_0f(buf, i, p, base_off);
    }

    // Single-byte zero-operand instructions
    match op {
        0x90 => {
            if p.rex_b() != 0 {
                let width = p.gpr_width(false);
                let acc = make_gpr(0, width, p.rex.is_some());
                let other = make_gpr(p.rex_b(), width, p.rex.is_some());
                return Ok((
                    Instruction::new(Arch::X86_64, "xchg", vec![Operand::Reg(acc), Operand::Reg(other)]),
                    i,
                ));
            }
            let mnem = if p.rep_f3 { "pause" } else { "nop" };
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![]), i));
        }
        0x91..=0x97 => {
            let width = p.gpr_width(false);
            let acc = make_gpr(0, width, p.rex.is_some());
            let other = make_gpr((op & 7) | p.rex_b(), width, p.rex.is_some());
            return Ok((
                Instruction::new(Arch::X86_64, "xchg", vec![Operand::Reg(acc), Operand::Reg(other)]),
                i,
            ));
        }
        0xc3 => return Ok((Instruction::new(Arch::X86_64, "ret", vec![]), i)),
        0xc2 => {
            let imm = read_u16(buf, &mut i, base_off)?;
            return Ok((
                Instruction::new(Arch::X86_64, "ret", vec![Operand::Imm(imm as i64)]),
                i,
            ));
        }
        0xc9 => return Ok((Instruction::new(Arch::X86_64, "leave", vec![]), i)),
        0xcc => return Ok((Instruction::new(Arch::X86_64, "int3", vec![]), i)),
        0xf4 => return Ok((Instruction::new(Arch::X86_64, "hlt", vec![]), i)),
        0x98 => {
            let mnem = if p.rex_w() {
                "cdqe"
            } else if p.op_size_66 {
                "cbw"
            } else {
                "cwde"
            };
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![]), i));
        }
        0x99 => {
            let mnem = if p.rex_w() {
                "cqo"
            } else if p.op_size_66 {
                "cwd"
            } else {
                "cdq"
            };
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![]), i));
        }
        0x50..=0x57 => {
            let r = gpr64((op & 7) | p.rex_b());
            return Ok((Instruction::new(Arch::X86_64, "push", vec![Operand::Reg(r)]), i));
        }
        0x58..=0x5f => {
            let r = gpr64((op & 7) | p.rex_b());
            return Ok((Instruction::new(Arch::X86_64, "pop", vec![Operand::Reg(r)]), i));
        }
        0x6a => {
            let imm = read_i8(buf, &mut i, base_off)? as i64;
            return Ok((Instruction::new(Arch::X86_64, "push", vec![Operand::Imm(imm)]), i));
        }
        0x68 => {
            let imm = read_i32(buf, &mut i, base_off)? as i64;
            return Ok((Instruction::new(Arch::X86_64, "push", vec![Operand::Imm(imm)]), i));
        }
        0xeb => {
            let rel = read_i8(buf, &mut i, base_off)? as i64;
            let target = (base_off as i64 + i as i64 + rel) as u64;
            return Ok((
                Instruction::new(Arch::X86_64, "jmp", vec![Operand::Label(format!(".L_{target:x}"))]),
                i,
            ));
        }
        0xe9 => {
            let rel = read_i32(buf, &mut i, base_off)? as i64;
            let target = (base_off as i64 + i as i64 + rel) as u64;
            return Ok((
                Instruction::new(Arch::X86_64, "jmp", vec![Operand::Label(format!(".L_{target:x}"))]),
                i,
            ));
        }
        0xe8 => {
            let rel = read_i32(buf, &mut i, base_off)? as i64;
            let target = (base_off as i64 + i as i64 + rel) as u64;
            return Ok((
                Instruction::new(Arch::X86_64, "call", vec![Operand::Label(format!(".L_{target:x}"))]),
                i,
            ));
        }
        0x70..=0x7f => {
            let cc = op & 0xf;
            let rel = read_i8(buf, &mut i, base_off)? as i64;
            let target = (base_off as i64 + i as i64 + rel) as u64;
            return Ok((
                Instruction::new(
                    Arch::X86_64,
                    format!("j{}", cond_canonical_name(cc)),
                    vec![Operand::Label(format!(".L_{target:x}"))],
                ),
                i,
            ));
        }
        0xb0..=0xb7 => {
            let r = gpr8((op & 7) | p.rex_b(), p.rex.is_some());
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            return Ok((
                Instruction::new(Arch::X86_64, "mov", vec![Operand::Reg(r), Operand::Imm(imm)]),
                i,
            ));
        }
        0xb8..=0xbf => {
            let width = p.gpr_width(false);
            let r = make_gpr((op & 7) | p.rex_b(), width, p.rex.is_some());
            let imm = match width {
                16 => read_u16(buf, &mut i, base_off)? as i64,
                32 => read_u32(buf, &mut i, base_off)? as i64,
                _ => read_u64(buf, &mut i, base_off)? as i64,
            };
            return Ok((
                Instruction::new(Arch::X86_64, "mov", vec![Operand::Reg(r), Operand::Imm(imm)]),
                i,
            ));
        }
        _ => {}
    }

    // ALU reg/mem & acc/imm forms (0x00..=0x3d)
    if op <= 0x3d && (op & 7) <= 5 {
        let alu_idx = (op >> 3) & 7;
        let mnem = alu_name(alu_idx);
        let sub = op & 7;
        if sub == 4 || sub == 5 {
            let width = p.gpr_width(sub == 4);
            let acc = make_gpr(0, width, p.rex.is_some());
            let imm = match width {
                8 => read_i8(buf, &mut i, base_off)? as i64,
                16 => read_i16(buf, &mut i, base_off)? as i64,
                _ => read_i32(buf, &mut i, base_off)? as i64,
            };
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(acc), Operand::Imm(imm)])
                    .with_lock(p.lock),
                i,
            ));
        }
        let byte_op = (sub & 1) == 0;
        let width = p.gpr_width(byte_op);
        let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
        let reg_op = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
        let ops = if (sub & 2) == 0 {
            vec![rm_op, reg_op]
        } else {
            vec![reg_op, rm_op]
        };
        return Ok((
            Instruction::new(Arch::X86_64, mnem, ops).with_lock(p.lock),
            i,
        ));
    }

    // ALU immediate group 0x80 / 0x81 / 0x83
    if matches!(op, 0x80 | 0x81 | 0x83) {
        let byte_op = op == 0x80;
        let width = p.gpr_width(byte_op);
        let (ext, mut rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
        attach_size_hint(&mut rm_op, width);
        let imm = if op == 0x80 || op == 0x83 {
            read_i8(buf, &mut i, base_off)? as i64
        } else if width == 16 {
            read_i16(buf, &mut i, base_off)? as i64
        } else {
            read_i32(buf, &mut i, base_off)? as i64
        };
        return Ok((
            Instruction::new(Arch::X86_64, alu_name(ext & 7), vec![rm_op, Operand::Imm(imm)])
                .with_lock(p.lock),
            i,
        ));
    }

    // test / xchg / mov / lea / movsxd / imul-imm
    match op {
        0x63 => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 32, false, base_off)?;
            let dst = Operand::Reg(gpr64(reg_id));
            return Ok((Instruction::new(Arch::X86_64, "movsxd", vec![dst, rm_op]), i));
        }
        0x69 | 0x6b => {
            let width = p.gpr_width(false);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let imm = if op == 0x6b {
                read_i8(buf, &mut i, base_off)? as i64
            } else if width == 16 {
                read_i16(buf, &mut i, base_off)? as i64
            } else {
                read_i32(buf, &mut i, base_off)? as i64
            };
            let dst = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((
                Instruction::new(Arch::X86_64, "imul", vec![dst, rm_op, Operand::Imm(imm)]),
                i,
            ));
        }
        0x84 | 0x85 => {
            let width = p.gpr_width(op == 0x84);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let reg_op = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, "test", vec![rm_op, reg_op]), i));
        }
        0x86 | 0x87 => {
            let width = p.gpr_width(op == 0x86);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let reg_op = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((
                Instruction::new(Arch::X86_64, "xchg", vec![reg_op, rm_op]).with_lock(p.lock),
                i,
            ));
        }
        0x88..=0x8b => {
            let byte_op = (op & 1) == 0;
            let width = p.gpr_width(byte_op);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let reg_op = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            let ops = if (op & 2) == 0 {
                vec![rm_op, reg_op]
            } else {
                vec![reg_op, rm_op]
            };
            return Ok((Instruction::new(Arch::X86_64, "mov", ops), i));
        }
        0x8d => {
            let width = p.gpr_width(false);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let reg_op = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, "lea", vec![reg_op, rm_op]), i));
        }
        0x8f => {
            let (_, rm_op) = decode_modrm(buf, &mut i, p, 64, false, base_off)?;
            return Ok((Instruction::new(Arch::X86_64, "pop", vec![rm_op]), i));
        }
        0xa8 | 0xa9 => {
            let width = p.gpr_width(op == 0xa8);
            let acc = make_gpr(0, width, p.rex.is_some());
            let imm = match width {
                8 => read_u8(buf, &mut i, base_off)? as i64,
                16 => read_u16(buf, &mut i, base_off)? as i64,
                _ => read_i32(buf, &mut i, base_off)? as i64,
            };
            return Ok((
                Instruction::new(Arch::X86_64, "test", vec![Operand::Reg(acc), Operand::Imm(imm)]),
                i,
            ));
        }
        0xc6 | 0xc7 => {
            let width = p.gpr_width(op == 0xc6);
            let (_, mut rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            attach_size_hint(&mut rm_op, width);
            let imm = match width {
                8 => read_u8(buf, &mut i, base_off)? as i64,
                16 => read_u16(buf, &mut i, base_off)? as i64,
                _ => read_i32(buf, &mut i, base_off)? as i64,
            };
            return Ok((
                Instruction::new(Arch::X86_64, "mov", vec![rm_op, Operand::Imm(imm)]),
                i,
            ));
        }
        0xc0 | 0xc1 | 0xd0 | 0xd1 | 0xd2 | 0xd3 => {
            let byte_op = (op & 1) == 0;
            let width = p.gpr_width(byte_op);
            let (ext, mut rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            attach_size_hint(&mut rm_op, width);
            let mnem = match ext & 7 {
                0 => "rol",
                1 => "ror",
                2 => "rcl",
                3 => "rcr",
                4 => "shl",
                5 => "shr",
                7 => "sar",
                _ => "shl",
            };
            let count = match op {
                0xc0 | 0xc1 => Operand::Imm(read_u8(buf, &mut i, base_off)? as i64),
                0xd0 | 0xd1 => Operand::Imm(1),
                _ => Operand::Reg(gpr8(1, false)),
            };
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![rm_op, count]), i));
        }
        0xf6 | 0xf7 => {
            let width = p.gpr_width(op == 0xf6);
            let (ext, mut rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            attach_size_hint(&mut rm_op, width);
            match ext & 7 {
                0 | 1 => {
                    let imm = match width {
                        8 => read_u8(buf, &mut i, base_off)? as i64,
                        16 => read_u16(buf, &mut i, base_off)? as i64,
                        _ => read_i32(buf, &mut i, base_off)? as i64,
                    };
                    return Ok((
                        Instruction::new(Arch::X86_64, "test", vec![rm_op, Operand::Imm(imm)]),
                        i,
                    ));
                }
                2 => return Ok((Instruction::new(Arch::X86_64, "not", vec![rm_op]).with_lock(p.lock), i)),
                3 => return Ok((Instruction::new(Arch::X86_64, "neg", vec![rm_op]).with_lock(p.lock), i)),
                4 => return Ok((Instruction::new(Arch::X86_64, "mul", vec![rm_op]), i)),
                5 => return Ok((Instruction::new(Arch::X86_64, "imul", vec![rm_op]), i)),
                6 => return Ok((Instruction::new(Arch::X86_64, "div", vec![rm_op]), i)),
                7 => return Ok((Instruction::new(Arch::X86_64, "idiv", vec![rm_op]), i)),
                _ => unreachable!(),
            }
        }
        0xfe | 0xff => {
            let byte_op = op == 0xfe;
            let width = if byte_op { 8 } else { p.gpr_width(false) };
            let peek_ext = (buf.get(i).copied().unwrap_or(0) >> 3) & 7;
            let eff_width = if !byte_op && matches!(peek_ext, 2 | 4 | 6) {
                64
            } else {
                width
            };
            let (ext, mut rm_op) = decode_modrm(buf, &mut i, p, eff_width, false, base_off)?;
            let mnem = match ext & 7 {
                0 => {
                    attach_size_hint(&mut rm_op, eff_width);
                    "inc"
                }
                1 => {
                    attach_size_hint(&mut rm_op, eff_width);
                    "dec"
                }
                2 => "call",
                4 => "jmp",
                6 => "push",
                _ => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1021",
                        format!("unsupported 0xff/{ext} opcode at offset 0x{base_off:x}"),
                        None,
                    )));
                }
            };
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![rm_op]).with_lock(p.lock),
                i,
            ));
        }
        _ => Err(AsmaError::single(AsmaDiag::error(
            "M1021",
            format!("unknown x86_64 opcode 0x{op:02x} at offset 0x{base_off:x}"),
            None,
        ))),
    }
}

fn decode_0f(
    buf: &[u8],
    mut i: usize,
    p: Prefixes,
    base_off: usize,
) -> Result<(Instruction, usize), AsmaError> {
    let op2 = read_u8(buf, &mut i, base_off)?;
    match op2 {
        0x01 => {
            let b = read_u8(buf, &mut i, base_off)?;
            if b == 0xd0 {
                return Ok((Instruction::new(Arch::X86_64, "xgetbv", vec![]), i));
            }
            return Err(AsmaError::single(AsmaDiag::error(
                "M1021",
                format!("unknown 0x0f 0x01 0x{b:02x} at offset 0x{base_off:x}"),
                None,
            )));
        }
        0x05 => return Ok((Instruction::new(Arch::X86_64, "syscall", vec![]), i)),
        0x0b => return Ok((Instruction::new(Arch::X86_64, "ud2", vec![]), i)),
        0x31 => return Ok((Instruction::new(Arch::X86_64, "rdtsc", vec![]), i)),
        0xa2 => return Ok((Instruction::new(Arch::X86_64, "cpuid", vec![]), i)),
        0xae => {
            let b = read_u8(buf, &mut i, base_off)?;
            let mnem = match b {
                0xe8 => "lfence",
                0xf0 => "mfence",
                0xf8 => "sfence",
                _ => "nop",
            };
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![]), i));
        }
        0x1f => {
            // Multi-byte NOP
            let _ = decode_modrm(buf, &mut i, p, 32, false, base_off)?;
            return Ok((Instruction::new(Arch::X86_64, "nop", vec![]), i));
        }
        0x38 => {
            let op3 = read_u8(buf, &mut i, base_off)?;
            match op3 {
                0xf0 | 0xf1 if p.repne_f2 => {
                    let dst_w = if p.rex_w() { 64 } else { 32 };
                    let src_w = if op3 == 0xf0 {
                        8
                    } else if p.op_size_66 {
                        16
                    } else if p.rex_w() {
                        64
                    } else {
                        32
                    };
                    let (reg_id, mut rm_op) = decode_modrm(buf, &mut i, p, src_w, false, base_off)?;
                    attach_size_hint(&mut rm_op, src_w);
                    let dst = Operand::Reg(make_gpr(reg_id, dst_w, p.rex.is_some()));
                    return Ok((Instruction::new(Arch::X86_64, "crc32", vec![dst, rm_op]), i));
                }
                0x00 | 0x04 if p.op_size_66 => {
                    let mnem = if op3 == 0x00 { "pshufb" } else { "pmaddubsw" };
                    let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
                    return Ok((
                        Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(xmm(reg_id)), rm_op]),
                        i,
                    ));
                }
                0xdc..=0xdf if p.op_size_66 => {
                    let mnem = match op3 {
                        0xdc => "aesenc",
                        0xdd => "aesenclast",
                        0xde => "aesdec",
                        _ => "aesdeclast",
                    };
                    let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
                    return Ok((
                        Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(xmm(reg_id)), rm_op]),
                        i,
                    ));
                }
                _ => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1021",
                        format!("unknown 0x0f 0x38 0x{op3:02x} at offset 0x{base_off:x}"),
                        None,
                    )));
                }
            }
        }
        0x3a => {
            let op3 = read_u8(buf, &mut i, base_off)?;
            if op3 == 0x44 && p.op_size_66 {
                let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
                let imm = read_u8(buf, &mut i, base_off)? as i64;
                return Ok((
                    Instruction::new(
                        Arch::X86_64,
                        "pclmulqdq",
                        vec![Operand::Reg(xmm(reg_id)), rm_op, Operand::Imm(imm)],
                    ),
                    i,
                ));
            }
            return Err(AsmaError::single(AsmaDiag::error(
                "M1021",
                format!("unknown 0x0f 0x3a 0x{op3:02x} at offset 0x{base_off:x}"),
                None,
            )));
        }
        0x40..=0x4f => {
            let cc = op2 & 0xf;
            let width = p.gpr_width(false);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let dst = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((
                Instruction::new(
                    Arch::X86_64,
                    format!("cmov{}", cond_canonical_name(cc)),
                    vec![dst, rm_op],
                ),
                i,
            ));
        }
        0x80..=0x8f => {
            let cc = op2 & 0xf;
            let rel = read_i32(buf, &mut i, base_off)? as i64;
            let target = (base_off as i64 + i as i64 + rel) as u64;
            return Ok((
                Instruction::new(
                    Arch::X86_64,
                    format!("j{}", cond_canonical_name(cc)),
                    vec![Operand::Label(format!(".L_{target:x}"))],
                ),
                i,
            ));
        }
        0x90..=0x9f => {
            let cc = op2 & 0xf;
            let (_, rm_op) = decode_modrm(buf, &mut i, p, 8, false, base_off)?;
            return Ok((
                Instruction::new(
                    Arch::X86_64,
                    format!("set{}", cond_canonical_name(cc)),
                    vec![rm_op],
                ),
                i,
            ));
        }
        0xa3 | 0xab | 0xb3 | 0xbb => {
            let mnem = match op2 {
                0xa3 => "bt",
                0xab => "bts",
                0xb3 => "btr",
                _ => "btc",
            };
            let width = p.gpr_width(false);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let src = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![rm_op, src]), i));
        }
        0xba => {
            let width = p.gpr_width(false);
            let (ext, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            let mnem = match ext & 7 {
                4 => "bt",
                5 => "bts",
                6 => "btr",
                _ => "btc",
            };
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![rm_op, Operand::Imm(imm)]),
                i,
            ));
        }
        0xaf => {
            let width = p.gpr_width(false);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let dst = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, "imul", vec![dst, rm_op]), i));
        }
        0xb0 | 0xb1 | 0xc0 | 0xc1 => {
            let mnem = if op2 >= 0xc0 { "xadd" } else { "cmpxchg" };
            let width = p.gpr_width((op2 & 1) == 0);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let src = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![rm_op, src]).with_lock(p.lock),
                i,
            ));
        }
        0xb6 | 0xb7 | 0xbe | 0xbf => {
            let mnem = if op2 >= 0xbe { "movsx" } else { "movzx" };
            let src_w = if (op2 & 1) == 0 { 8 } else { 16 };
            let dst_w = p.gpr_width(false);
            let (reg_id, mut rm_op) = decode_modrm(buf, &mut i, p, src_w, false, base_off)?;
            attach_size_hint(&mut rm_op, src_w);
            let dst = Operand::Reg(make_gpr(reg_id, dst_w, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![dst, rm_op]), i));
        }
        0xb8 if p.rep_f3 => {
            let width = p.gpr_width(false);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let dst = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, "popcnt", vec![dst, rm_op]), i));
        }
        0xbc | 0xbd => {
            let mnem = match (p.rep_f3, op2) {
                (true, 0xbc) => "tzcnt",
                (true, 0xbd) => "lzcnt",
                (false, 0xbc) => "bsf",
                _ => "bsr",
            };
            let width = p.gpr_width(false);
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, width, false, base_off)?;
            let dst = Operand::Reg(make_gpr(reg_id, width, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![dst, rm_op]), i));
        }
        0xc8..=0xcf => {
            let width = if p.rex_w() { 64 } else { 32 };
            let r = make_gpr((op2 & 7) | p.rex_b(), width, p.rex.is_some());
            return Ok((Instruction::new(Arch::X86_64, "bswap", vec![Operand::Reg(r)]), i));
        }
        0x6e if p.op_size_66 => {
            let w = if p.rex_w() { 64 } else { 32 };
            let mnem = if p.rex_w() { "movq" } else { "movd" };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, w, false, base_off)?;
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(xmm(reg_id)), rm_op]),
                i,
            ));
        }
        0x7e if p.op_size_66 => {
            let w = if p.rex_w() { 64 } else { 32 };
            let mnem = if p.rex_w() { "movq" } else { "movd" };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, w, false, base_off)?;
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![rm_op, Operand::Reg(xmm(reg_id))]),
                i,
            ));
        }
        0x7e if p.rep_f3 => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            return Ok((
                Instruction::new(Arch::X86_64, "movq", vec![Operand::Reg(xmm(reg_id)), rm_op]),
                i,
            ));
        }
        0xd6 if p.op_size_66 => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            return Ok((
                Instruction::new(Arch::X86_64, "movq", vec![rm_op, Operand::Reg(xmm(reg_id))]),
                i,
            ));
        }
        0xd7 if p.op_size_66 => {
            let w = if p.rex_w() { 64 } else { 32 };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let dst = Operand::Reg(make_gpr(reg_id, w, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, "pmovmskb", vec![dst, rm_op]), i));
        }
        0x71 | 0x72 | 0x73 if p.op_size_66 => {
            let (ext, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            let mnem = match (op2, ext & 7) {
                (0x71, 2) => "psrlw",
                (0x71, 4) => "psraw",
                (0x71, 6) => "psllw",
                (0x72, 2) => "psrld",
                (0x72, 4) => "psrad",
                (0x72, 6) => "pslld",
                (0x73, 2) => "psrlq",
                (0x73, 6) => "psllq",
                _ => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1021",
                        format!("unsupported SSE shift 0x0f 0x{op2:02x}/{} at 0x{base_off:x}", ext & 7),
                        None,
                    )));
                }
            };
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![rm_op, Operand::Imm(imm)]),
                i,
            ));
        }
        0x2a if p.rep_f3 || p.repne_f2 => {
            let mnem = if p.repne_f2 { "cvtsi2sd" } else { "cvtsi2ss" };
            let w = if p.rex_w() { 64 } else { 32 };
            let (reg_id, mut rm_op) = decode_modrm(buf, &mut i, p, w, false, base_off)?;
            attach_size_hint(&mut rm_op, w);
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(xmm(reg_id)), rm_op]),
                i,
            ));
        }
        0x2c if p.rep_f3 || p.repne_f2 => {
            let mnem = if p.repne_f2 { "cvttsd2si" } else { "cvttss2si" };
            let dst_w = if p.rex_w() { 64 } else { 32 };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let dst = Operand::Reg(make_gpr(reg_id, dst_w, p.rex.is_some()));
            return Ok((Instruction::new(Arch::X86_64, mnem, vec![dst, rm_op]), i));
        }
        0x5a if p.rep_f3 || p.repne_f2 => {
            let mnem = if p.rep_f3 { "cvtss2sd" } else { "cvtsd2ss" };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            return Ok((
                Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(xmm(reg_id)), rm_op]),
                i,
            ));
        }
        0x70 if p.op_size_66 || p.rep_f3 || p.repne_f2 => {
            let mnem = if p.op_size_66 {
                "pshufd"
            } else if p.rep_f3 {
                "pshufhw"
            } else {
                "pshuflw"
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            return Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(xmm(reg_id)), rm_op, Operand::Imm(imm)],
                ),
                i,
            ));
        }
        0xc2 => {
            let mnem = if p.repne_f2 {
                "cmpsd"
            } else if p.rep_f3 {
                "cmpss"
            } else if p.op_size_66 {
                "cmppd"
            } else {
                "cmpps"
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            return Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(xmm(reg_id)), rm_op, Operand::Imm(imm)],
                ),
                i,
            ));
        }
        0xc6 => {
            let mnem = if p.op_size_66 { "shufpd" } else { "shufps" };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            return Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(xmm(reg_id)), rm_op, Operand::Imm(imm)],
                ),
                i,
            ));
        }
        0x10 | 0x11 | 0x12 | 0x14 | 0x15 | 0x28 | 0x29 | 0x2e | 0x2f | 0x51 | 0x54 | 0x55 | 0x56 | 0x57
        | 0x58 | 0x59 | 0x5c | 0x5d | 0x5e | 0x5f | 0x60 | 0x61 | 0x64 | 0x67 | 0x68 | 0x69 | 0x6f
        | 0x74 | 0x75 | 0x76 | 0x7c | 0x7f | 0xd4 | 0xd5 | 0xda | 0xdb | 0xde | 0xdf | 0xeb | 0xef
        | 0xf5 | 0xf8 | 0xf9 | 0xfa | 0xfb | 0xfc | 0xfd | 0xfe => {
            let (mnem, store) = match (op2, p.rep_f3, p.repne_f2, p.op_size_66) {
                (0x10, true, _, _) => ("movss", false),
                (0x11, true, _, _) => ("movss", true),
                (0x10, _, true, _) => ("movsd", false),
                (0x11, _, true, _) => ("movsd", true),
                (0x10, false, false, true) => ("movupd", false),
                (0x11, false, false, true) => ("movupd", true),
                (0x10, false, false, false) => ("movups", false),
                (0x11, false, false, false) => ("movups", true),
                (0x28, _, _, true) => ("movapd", false),
                (0x29, _, _, true) => ("movapd", true),
                (0x28, _, _, false) => ("movaps", false),
                (0x29, _, _, false) => ("movaps", true),
                (0x6f, true, _, _) => ("movdqu", false),
                (0x7f, true, _, _) => ("movdqu", true),
                (0x6f, _, _, true) => ("movdqa", false),
                (0x7f, _, _, true) => ("movdqa", true),
                (0x12, false, false, false) => ("movhlps", false),
                (0x14, false, false, false) => ("unpcklps", false),
                (0x14, false, false, true) => ("unpcklpd", false),
                (0x15, false, false, false) => ("unpckhps", false),
                (0x15, false, false, true) => ("unpckhpd", false),
                (0x7c, false, false, true) => ("haddpd", false),
                (0x2e, _, _, true) => ("ucomisd", false),
                (0x2e, _, _, false) => ("ucomiss", false),
                (0x2f, _, _, true) => ("comisd", false),
                (0x2f, _, _, false) => ("comiss", false),
                (0x51, true, _, _) => ("sqrtss", false),
                (0x51, _, true, _) => ("sqrtsd", false),
                (0x54, _, _, true) => ("andpd", false),
                (0x54, _, _, false) => ("andps", false),
                (0x55, _, _, true) => ("andnpd", false),
                (0x55, _, _, false) => ("andnps", false),
                (0x56, _, _, true) => ("orpd", false),
                (0x56, _, _, false) => ("orps", false),
                (0x57, _, _, true) => ("xorpd", false),
                (0x57, _, _, false) => ("xorps", false),
                (0x58, true, _, _) => ("addss", false),
                (0x58, _, true, _) => ("addsd", false),
                (0x58, _, _, true) => ("addpd", false),
                (0x58, _, _, false) => ("addps", false),
                (0x59, true, _, _) => ("mulss", false),
                (0x59, _, true, _) => ("mulsd", false),
                (0x59, _, _, true) => ("mulpd", false),
                (0x59, _, _, false) => ("mulps", false),
                (0x5c, true, _, _) => ("subss", false),
                (0x5c, _, true, _) => ("subsd", false),
                (0x5c, _, _, true) => ("subpd", false),
                (0x5c, _, _, false) => ("subps", false),
                (0x5d, true, _, _) => ("minss", false),
                (0x5d, _, true, _) => ("minsd", false),
                (0x5e, true, _, _) => ("divss", false),
                (0x5e, _, true, _) => ("divsd", false),
                (0x5f, true, _, _) => ("maxss", false),
                (0x5f, _, true, _) => ("maxsd", false),
                (0xd4, _, _, true) => ("paddq", false),
                (0xd5, _, _, true) => ("pmullw", false),
                (0xda, _, _, true) => ("pminub", false),
                (0xdb, _, _, true) => ("pand", false),
                (0xde, _, _, true) => ("pmaxub", false),
                (0xdf, _, _, true) => ("pandn", false),
                (0xeb, _, _, true) => ("por", false),
                (0xef, _, _, true) => ("pxor", false),
                (0xf5, _, _, true) => ("pmaddwd", false),
                (0x60, _, _, true) => ("punpcklbw", false),
                (0x61, _, _, true) => ("punpcklwd", false),
                (0x64, _, _, true) => ("pcmpgtb", false),
                (0x67, _, _, true) => ("packuswb", false),
                (0x68, _, _, true) => ("punpckhbw", false),
                (0x69, _, _, true) => ("punpckhwd", false),
                (0x74, _, _, true) => ("pcmpeqb", false),
                (0x75, _, _, true) => ("pcmpeqw", false),
                (0x76, _, _, true) => ("pcmpeqd", false),
                (0xf8, _, _, true) => ("psubb", false),
                (0xf9, _, _, true) => ("psubw", false),
                (0xfa, _, _, true) => ("psubd", false),
                (0xfb, _, _, true) => ("psubq", false),
                (0xfc, _, _, true) => ("paddb", false),
                (0xfd, _, _, true) => ("paddw", false),
                (0xfe, _, _, true) => ("paddd", false),
                _ => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1021",
                        format!("unsupported SSE opcode 0x0f 0x{op2:02x} at offset 0x{base_off:x}"),
                        None,
                    )));
                }
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let r = Operand::Reg(xmm(reg_id));
            let ops = if store { vec![rm_op, r] } else { vec![r, rm_op] };
            return Ok((Instruction::new(Arch::X86_64, mnem, ops), i));
        }
        _ => Err(AsmaError::single(AsmaDiag::error(
            "M1021",
            format!("unknown 0x0f 0x{op2:02x} opcode at offset 0x{base_off:x}"),
            None,
        ))),
    }
}

pub(super) fn decode_modrm(
    buf: &[u8],
    i: &mut usize,
    p: Prefixes,
    width: u16,
    rm_is_xmm: bool,
    base_off: usize,
) -> Result<(u8, Operand), AsmaError> {
    let m = read_u8(buf, i, base_off)?;
    let md = (m >> 6) & 3;
    let reg = ((m >> 3) & 7) | p.rex_r();
    let rm_low = m & 7;
    let rm_full = rm_low | p.rex_b();

    if md == 3 {
        let r = if rm_is_xmm {
            if width == 256 { ymm(rm_full) } else { xmm(rm_full) }
        } else {
            make_gpr(rm_full, width, p.rex.is_some())
        };
        return Ok((reg, Operand::Reg(r)));
    }

    if md == 0 && rm_low == 5 {
        let disp = read_i32(buf, i, base_off)? as i64;
        return Ok((
            reg,
            Operand::Mem(MemAddr {
                rip_relative: true,
                disp,
                ..MemAddr::default()
            }),
        ));
    }

    let mut mem = MemAddr::default();
    if rm_low == 4 {
        let sib = read_u8(buf, i, base_off)?;
        let scale = 1u8 << ((sib >> 6) & 3);
        let idx_low = (sib >> 3) & 7;
        let base_low = sib & 7;
        let idx_full = idx_low | p.rex_x();
        let base_full = base_low | p.rex_b();

        if idx_full != 4 {
            mem.index = Some(gpr64(idx_full));
            mem.scale = scale;
        }
        if md == 0 && base_low == 5 {
            mem.disp = read_i32(buf, i, base_off)? as i64;
            return Ok((reg, Operand::Mem(mem)));
        }
        mem.base = Some(gpr64(base_full));
    } else {
        mem.base = Some(gpr64(rm_full));
    }

    if md == 1 {
        mem.disp = read_i8(buf, i, base_off)? as i64;
    } else if md == 2 {
        mem.disp = read_i32(buf, i, base_off)? as i64;
    }
    Ok((reg, Operand::Mem(mem)))
}

fn attach_size_hint(op: &mut Operand, width: u16) {
    if let Operand::Mem(mem) = op {
        mem.size_hint = Some(width);
    }
}

fn alu_name(idx: u8) -> &'static str {
    match idx & 7 {
        0 => "add",
        1 => "or",
        2 => "adc",
        3 => "sbb",
        4 => "and",
        5 => "sub",
        6 => "xor",
        _ => "cmp",
    }
}

pub(super) fn read_u8(buf: &[u8], i: &mut usize, base_off: usize) -> Result<u8, AsmaError> {
    let b = *buf.get(*i).ok_or_else(|| {
        AsmaError::single(AsmaDiag::error(
            "M1020",
            format!("unexpected EOF decoding x86_64 at offset 0x{base_off:x}"),
            None,
        ))
    })?;
    *i += 1;
    Ok(b)
}

fn read_i8(buf: &[u8], i: &mut usize, base_off: usize) -> Result<i8, AsmaError> {
    Ok(read_u8(buf, i, base_off)? as i8)
}

fn read_u16(buf: &[u8], i: &mut usize, base_off: usize) -> Result<u16, AsmaError> {
    if *i + 2 > buf.len() {
        return Err(AsmaError::single(AsmaDiag::error(
            "M1020",
            format!("unexpected EOF decoding u16 at offset 0x{base_off:x}"),
            None,
        )));
    }
    let val = u16::from_le_bytes([buf[*i], buf[*i + 1]]);
    *i += 2;
    Ok(val)
}

fn read_i16(buf: &[u8], i: &mut usize, base_off: usize) -> Result<i16, AsmaError> {
    Ok(read_u16(buf, i, base_off)? as i16)
}

fn read_u32(buf: &[u8], i: &mut usize, base_off: usize) -> Result<u32, AsmaError> {
    if *i + 4 > buf.len() {
        return Err(AsmaError::single(AsmaDiag::error(
            "M1020",
            format!("unexpected EOF decoding u32 at offset 0x{base_off:x}"),
            None,
        )));
    }
    let val = u32::from_le_bytes([buf[*i], buf[*i + 1], buf[*i + 2], buf[*i + 3]]);
    *i += 4;
    Ok(val)
}

fn read_i32(buf: &[u8], i: &mut usize, base_off: usize) -> Result<i32, AsmaError> {
    Ok(read_u32(buf, i, base_off)? as i32)
}

fn read_u64(buf: &[u8], i: &mut usize, base_off: usize) -> Result<u64, AsmaError> {
    if *i + 8 > buf.len() {
        return Err(AsmaError::single(AsmaDiag::error(
            "M1020",
            format!("unexpected EOF decoding u64 at offset 0x{base_off:x}"),
            None,
        )));
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&buf[*i..*i + 8]);
    *i += 8;
    Ok(u64::from_le_bytes(arr))
}

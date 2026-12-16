use crate::arch::x86_64::decode::{decode_modrm, read_u8, Prefixes};
use crate::arch::x86_64::encode::{done, emit_mem_operands, modrm, EncodedInst};
use crate::arch::x86_64::regs::{gpr32, gpr64, xmm, ymm};
use crate::diag::{AsmaDiag, AsmaError, Span};
use crate::ir::{Instruction, MemAddr, Operand, Reg, RegClass};
use crate::target::Arch;

fn err(code: &str, msg: impl Into<String>, span: Option<Span>) -> AsmaError {
    AsmaError::single(AsmaDiag::error(code, msg, span))
}

fn emit_vex(
    out: &mut Vec<u8>,
    map: u8,
    pp: u8,
    l: bool,
    w: bool,
    reg: u8,
    index: u8,
    rm: u8,
    vvvv: u8,
) {
    let r_inv = if reg >= 8 { 0u8 } else { 1 };
    let x_inv = if index >= 8 { 0u8 } else { 1 };
    let b_inv = if rm >= 8 { 0u8 } else { 1 };
    let v_inv = (!vvvv) & 0x0f;
    let l_bit = if l { 1u8 } else { 0 };
    let w_bit = if w { 1u8 } else { 0 };
    if map == 1 && x_inv == 1 && b_inv == 1 && w_bit == 0 {
        out.push(0xc5);
        out.push((r_inv << 7) | (v_inv << 3) | (l_bit << 2) | (pp & 3));
    } else {
        out.push(0xc4);
        out.push((r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (map & 0x1f));
        out.push((w_bit << 7) | (v_inv << 3) | (l_bit << 2) | (pp & 3));
    }
}

fn mem_ids(mem: &MemAddr) -> (u8, u8) {
    let idx = mem.index.as_ref().map_or(0, |r| r.id);
    let base = mem.base.as_ref().map_or(0, |r| r.id);
    (idx, base)
}

fn emit_vex_rm(
    out: &mut Vec<u8>,
    map: u8,
    pp: u8,
    l: bool,
    w: bool,
    opcode: u8,
    reg_id: u8,
    vvvv: u8,
    rm_op: &Operand,
    trailing_imm: Option<u8>,
    span: Option<Span>,
) -> Result<EncodedInst, AsmaError> {
    let mut reloc = None;
    let trail_len = i64::from(trailing_imm.is_some());
    match rm_op {
        Operand::Reg(rm) => {
            emit_vex(out, map, pp, l, w, reg_id, 0, rm.id, vvvv);
            out.push(opcode);
            out.push(modrm(3, reg_id, rm.id));
        }
        Operand::Mem(mem) => {
            let (idx, base) = mem_ids(mem);
            emit_vex(out, map, pp, l, w, reg_id, idx, base, vvvv);
            out.push(opcode);
            emit_mem_operands(out, reg_id, mem, trail_len, &mut reloc, span)?;
        }
        _ => return Err(err("M1011", "invalid VEX r/m operand", span)),
    }
    if let Some(imm) = trailing_imm {
        out.push(imm);
    }
    Ok(done(std::mem::take(out), reloc, None))
}

/// Encodes x86_64 VEX instructions (AVX, AVX2, FMA3, BMI2, VAES).
pub(super) fn try_encode_vex(
    m: &str,
    ops: &[Operand],
    span: Option<Span>,
    out: &mut Vec<u8>,
) -> Result<Option<EncodedInst>, AsmaError> {
    if m == "vzeroupper" && ops.is_empty() {
        out.extend_from_slice(&[0xc5, 0xf8, 0x77]);
        return Ok(Some(done(std::mem::take(out), None, None)));
    }
    if m == "vzeroall" && ops.is_empty() {
        out.extend_from_slice(&[0xc5, 0xfc, 0x77]);
        return Ok(Some(done(std::mem::take(out), None, None)));
    }

    // 2-operand vector load/store moves (xmm/ymm <-> xmm/ymm/mem)
    if let Some((pp, load_op, store_op)) = match m {
        "vmovups" => Some((0u8, 0x10u8, 0x11u8)),
        "vmovupd" => Some((1, 0x10, 0x11)),
        "vmovaps" => Some((0, 0x28, 0x29)),
        "vmovapd" => Some((1, 0x28, 0x29)),
        "vmovdqu" => Some((2, 0x6f, 0x7f)),
        "vmovdqa" => Some((1, 0x6f, 0x7f)),
        _ => None,
    } {
        if ops.len() != 2 {
            return Err(err("M1011", format!("{m} expects 2 operands"), span));
        }
        match (&ops[0], &ops[1]) {
            (Operand::Reg(dst), Operand::Reg(src))
                if dst.class == RegClass::Vec && src.class == RegClass::Vec =>
            {
                let l = dst.width == 256;
                if dst.id < 8 && src.id >= 8 {
                    return Ok(Some(emit_vex_rm(
                        out, 1, pp, l, false, store_op, src.id, 0, &ops[0], None, span,
                    )?));
                }
                return Ok(Some(emit_vex_rm(
                    out, 1, pp, l, false, load_op, dst.id, 0, &ops[1], None, span,
                )?));
            }
            (Operand::Reg(dst), rhs) if dst.class == RegClass::Vec => {
                let l = dst.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 1, pp, l, false, load_op, dst.id, 0, rhs, None, span,
                )?));
            }
            (lhs @ Operand::Mem(_), Operand::Reg(src)) if src.class == RegClass::Vec => {
                let l = src.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 1, pp, l, false, store_op, src.id, 0, lhs, None, span,
                )?));
            }
            _ => return Err(err("M1011", format!("invalid operands for {m}"), span)),
        }
    }

    // vbroadcastsd / vpbroadcastb / vpbroadcastw / vpbroadcastd / vpbroadcastq
    if let Some((op, allow_128)) = match m {
        "vbroadcastsd" => Some((0x19u8, false)),
        "vpbroadcastb" => Some((0x78, true)),
        "vpbroadcastw" => Some((0x79, true)),
        "vpbroadcastd" => Some((0x58, true)),
        "vpbroadcastq" => Some((0x59, true)),
        _ => None,
    } {
        if let [Operand::Reg(dst), src] = ops {
            if dst.class == RegClass::Vec && (dst.width == 256 || (allow_128 && dst.width == 128)) {
                let l = dst.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 2, 1, l, false, op, dst.id, 0, src, None, span,
                )?));
            }
        }
        return Err(err("M1011", format!("{m} expects (vec, xmm/mem)"), span));
    }

    // vpmovmskb r32/r64, xmm/ymm
    if m == "vpmovmskb" {
        if let [Operand::Reg(dst), Operand::Reg(src)] = ops {
            if dst.class == RegClass::Gpr && matches!(dst.width, 32 | 64) && src.class == RegClass::Vec {
                let l = src.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 1, 1, l, false, 0xd7, dst.id, 0, &ops[1], None, span,
                )?));
            }
        }
        return Err(err("M1011", "vpmovmskb expects (r32/r64, xmm/ymm)", span));
    }

    // AVX2 packed shift by imm8 (VEX.NDD.128/256.66.0F.WIG 71/72/73 /ext ib)
    if let Some((op, ext)) = match m {
        "vpsrlw" => Some((0x71u8, 2u8)),
        "vpsraw" => Some((0x71, 4)),
        "vpsllw" => Some((0x71, 6)),
        "vpsrld" => Some((0x72, 2)),
        "vpsrad" => Some((0x72, 4)),
        "vpslld" => Some((0x72, 6)),
        "vpsrlq" => Some((0x73, 2)),
        "vpsllq" => Some((0x73, 6)),
        _ => None,
    } {
        if let [Operand::Reg(dst), Operand::Reg(src), Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Vec && src.class == RegClass::Vec && dst.width == src.width {
                let l = dst.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 1, 1, l, false, op, ext, dst.id, &ops[1], Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", format!("{m} expects (vec, vec, imm8)"), span));
    }

    // vpshufd / vpermq (2-op + imm8)
    if m == "vpshufd" {
        if let [Operand::Reg(dst), src, Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Vec {
                let l = dst.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 1, 1, l, false, 0x70, dst.id, 0, src, Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", "vpshufd expects (vec, vec/mem, imm8)", span));
    }
    if m == "vpermq" {
        if let [Operand::Reg(dst), src, Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Vec && dst.width == 256 {
                return Ok(Some(emit_vex_rm(
                    out, 3, 1, true, true, 0x00, dst.id, 0, src, Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", "vpermq expects (ymm, ymm/mem, imm8)", span));
    }
    // vperm2i128 / vpclmulqdq (3-op + imm8, map 3, pp 1)
    if m == "vperm2i128" {
        if let [Operand::Reg(dst), Operand::Reg(src1), src2, Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Vec && dst.width == 256 && src1.width == 256 {
                return Ok(Some(emit_vex_rm(
                    out, 3, 1, true, false, 0x46, dst.id, src1.id, src2, Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", "vperm2i128 expects (ymm, ymm, ymm/mem, imm8)", span));
    }
    if m == "vpclmulqdq" {
        if let [Operand::Reg(dst), Operand::Reg(src1), src2, Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Vec && src1.class == RegClass::Vec && dst.width == src1.width {
                let l = dst.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 3, 1, l, false, 0x44, dst.id, src1.id, src2, Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", "vpclmulqdq expects (vec, vec, vec/mem, imm8)", span));
    }

    // vextractf128 xmm/m128, ymm, imm8
    if m == "vextractf128" {
        if let [dst, Operand::Reg(src), Operand::Imm(imm)] = ops {
            if src.class == RegClass::Vec && src.width == 256 {
                return Ok(Some(emit_vex_rm(
                    out, 3, 1, true, false, 0x19, src.id, 0, dst, Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", "vextractf128 expects (xmm/mem, ymm, imm8)", span));
    }

    // vinsertf128 ymm, ymm, xmm/m128, imm8
    if m == "vinsertf128" {
        if let [Operand::Reg(dst), Operand::Reg(src1), src2, Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Vec && dst.width == 256 && src1.width == 256 {
                return Ok(Some(emit_vex_rm(
                    out, 3, 1, true, false, 0x18, dst.id, src1.id, src2, Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", "vinsertf128 expects (ymm, ymm, xmm/mem, imm8)", span));
    }

    // 3-operand AVX/AVX2 map-1 SIMD (vaddpd, vmulpd, vxorpd, vpxor, vhaddpd, etc.)
    if let Some((pp, op)) = match m {
        "vaddps" => Some((0u8, 0x58u8)),
        "vaddpd" => Some((1, 0x58)),
        "vaddss" => Some((2, 0x58)),
        "vaddsd" => Some((3, 0x58)),
        "vsubps" => Some((0, 0x5c)),
        "vsubpd" => Some((1, 0x5c)),
        "vsubss" => Some((2, 0x5c)),
        "vsubsd" => Some((3, 0x5c)),
        "vmulps" => Some((0, 0x59)),
        "vmulpd" => Some((1, 0x59)),
        "vmulss" => Some((2, 0x59)),
        "vmulsd" => Some((3, 0x59)),
        "vdivps" => Some((0, 0x5e)),
        "vdivpd" => Some((1, 0x5e)),
        "vdivss" => Some((2, 0x5e)),
        "vdivsd" => Some((3, 0x5e)),
        "vxorps" => Some((0, 0x57)),
        "vxorpd" => Some((1, 0x57)),
        "vandps" => Some((0, 0x54)),
        "vandpd" => Some((1, 0x54)),
        "vorps" => Some((0, 0x56)),
        "vorpd" => Some((1, 0x56)),
        "vunpcklps" => Some((0, 0x14)),
        "vunpcklpd" => Some((1, 0x14)),
        "vunpckhps" => Some((0, 0x15)),
        "vunpckhpd" => Some((1, 0x15)),
        "vhaddpd" => Some((1, 0x7c)),
        "vpxor" => Some((1, 0xef)),
        "vpand" => Some((1, 0xdb)),
        "vpandn" => Some((1, 0xdf)),
        "vpor" => Some((1, 0xeb)),
        "vpaddb" => Some((1, 0xfc)),
        "vpaddw" => Some((1, 0xfd)),
        "vpaddd" => Some((1, 0xfe)),
        "vpaddq" => Some((1, 0xd4)),
        "vpsubb" => Some((1, 0xf8)),
        "vpsubw" => Some((1, 0xf9)),
        "vpsubd" => Some((1, 0xfa)),
        "vpsubq" => Some((1, 0xfb)),
        "vpcmpeqb" => Some((1, 0x74)),
        "vpcmpeqw" => Some((1, 0x75)),
        "vpcmpeqd" => Some((1, 0x76)),
        "vpcmpgtb" => Some((1, 0x64)),
        "vpunpcklbw" => Some((1, 0x60)),
        "vpunpcklwd" => Some((1, 0x61)),
        "vpunpckhbw" => Some((1, 0x68)),
        "vpunpckhwd" => Some((1, 0x69)),
        "vpackuswb" => Some((1, 0x67)),
        "vpmullw" => Some((1, 0xd5)),
        "vpmaddwd" => Some((1, 0xf5)),
        "vpminub" => Some((1, 0xda)),
        "vpmaxub" => Some((1, 0xde)),
        _ => None,
    } {
        if let [Operand::Reg(dst), Operand::Reg(src1), src2] = ops {
            if dst.class == RegClass::Vec && src1.class == RegClass::Vec && dst.width == src1.width {
                let l = dst.width == 256;
                let commutative = matches!(
                    op,
                    0x54 | 0x56 | 0x57 | 0x58 | 0x59 | 0x74 | 0x75 | 0x76 | 0xd4 | 0xd5 | 0xda
                        | 0xdb | 0xde | 0xeb | 0xef | 0xf5 | 0xfc | 0xfd | 0xfe
                );
                if commutative {
                    if let Operand::Reg(r2) = src2 {
                        if src1.id < 8 && r2.id >= 8 {
                            return Ok(Some(emit_vex_rm(
                                out, 1, pp, l, false, op, dst.id, r2.id, &ops[1], None, span,
                            )?));
                        }
                    }
                }
                return Ok(Some(emit_vex_rm(
                    out, 1, pp, l, false, op, dst.id, src1.id, src2, None, span,
                )?));
            }
        }
        return Err(err("M1011", format!("{m} expects (vec, vec, vec/mem)"), span));
    }

    // 3-operand FMA3 (0x66 0F38)
    if let Some((w, op)) = match m {
        "vfmadd132ps" => Some((false, 0x98u8)),
        "vfmadd132pd" => Some((true, 0x98)),
        "vfmadd213ps" => Some((false, 0xa8)),
        "vfmadd213pd" => Some((true, 0xa8)),
        "vfmadd231ps" => Some((false, 0xb8)),
        "vfmadd231pd" => Some((true, 0xb8)),
        "vfmadd231ss" => Some((false, 0xb9)),
        "vfmadd231sd" => Some((true, 0xb9)),
        "vfmsub231ps" => Some((false, 0xba)),
        "vfmsub231pd" => Some((true, 0xba)),
        "vfnmadd231ps" => Some((false, 0xbc)),
        "vfnmadd231pd" => Some((true, 0xbc)),
        _ => None,
    } {
        if let [Operand::Reg(dst), Operand::Reg(src1), src2] = ops {
            if dst.class == RegClass::Vec && src1.class == RegClass::Vec && dst.width == src1.width {
                let l = dst.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 2, 1, l, w, op, dst.id, src1.id, src2, None, span,
                )?));
            }
        }
        return Err(err("M1011", format!("{m} expects (vec, vec, vec/mem)"), span));
    }

    // 3-operand AVX2 map-2 (vpshufb, vpmaddubsw, VAES) (VEX.128/256.66.0F38.WIG)
    if let Some(op) = match m {
        "vpshufb" => Some(0x00u8),
        "vpmaddubsw" => Some(0x04),
        "vaesenc" => Some(0xdc),
        "vaesenclast" => Some(0xdd),
        "vaesdec" => Some(0xde),
        "vaesdeclast" => Some(0xdf),
        _ => None,
    } {
        if let [Operand::Reg(dst), Operand::Reg(src1), src2] = ops {
            if dst.class == RegClass::Vec && src1.class == RegClass::Vec && dst.width == src1.width {
                let l = dst.width == 256;
                return Ok(Some(emit_vex_rm(
                    out, 2, 1, l, false, op, dst.id, src1.id, src2, None, span,
                )?));
            }
        }
        return Err(err("M1011", format!("{m} expects (vec, vec, vec/mem)"), span));
    }

    // BMI2 shifts: shlx/sarx/shrx dst, src/mem, cnt
    if let Some(pp) = match m {
        "shlx" => Some(1u8),
        "sarx" => Some(2),
        "shrx" => Some(3),
        _ => None,
    } {
        if let [Operand::Reg(dst), src, Operand::Reg(cnt)] = ops {
            if dst.class == RegClass::Gpr && cnt.class == RegClass::Gpr && matches!(dst.width, 32 | 64) {
                let w = dst.width == 64;
                return Ok(Some(emit_vex_rm(
                    out, 2, pp, false, w, 0xf7, dst.id, cnt.id, src, None, span,
                )?));
            }
        }
        return Err(err("M1011", format!("{m} expects (gpr, gpr/mem, gpr)"), span));
    }

    // BMI2 pdep/pext: dst, src1, src2/mem
    if let Some(pp) = match m {
        "pext" => Some(2u8),
        "pdep" => Some(3),
        _ => None,
    } {
        if let [Operand::Reg(dst), Operand::Reg(src1), src2] = ops {
            if dst.class == RegClass::Gpr && src1.class == RegClass::Gpr && matches!(dst.width, 32 | 64) {
                let w = dst.width == 64;
                return Ok(Some(emit_vex_rm(
                    out, 2, pp, false, w, 0xf5, dst.id, src1.id, src2, None, span,
                )?));
            }
        }
        return Err(err("M1011", format!("{m} expects (gpr, gpr, gpr/mem)"), span));
    }

    // BMI2 mulx dst_hi, dst_lo, src/mem
    if m == "mulx" {
        if let [Operand::Reg(hi), Operand::Reg(lo), src] = ops {
            if hi.class == RegClass::Gpr && lo.class == RegClass::Gpr && matches!(hi.width, 32 | 64) {
                let w = hi.width == 64;
                return Ok(Some(emit_vex_rm(
                    out, 2, 3, false, w, 0xf6, hi.id, lo.id, src, None, span,
                )?));
            }
        }
        return Err(err("M1011", "mulx expects (gpr, gpr, gpr/mem)", span));
    }

    // BMI2 rorx dst, src/mem, imm8
    if m == "rorx" {
        if let [Operand::Reg(dst), src, Operand::Imm(imm)] = ops {
            if dst.class == RegClass::Gpr && matches!(dst.width, 32 | 64) {
                let w = dst.width == 64;
                return Ok(Some(emit_vex_rm(
                    out, 3, 3, false, w, 0xf0, dst.id, 0, src, Some(*imm as u8), span,
                )?));
            }
        }
        return Err(err("M1011", "rorx expects (gpr, gpr/mem, imm8)", span));
    }

    Ok(None)
}

fn vec_reg(id: u8, l: bool) -> Reg {
    if l { ymm(id) } else { xmm(id) }
}

fn gpr_w(id: u8, w: bool) -> Reg {
    if w { gpr64(id) } else { gpr32(id) }
}

/// Decodes a 2-byte (`0xC5`) or 3-byte (`0xC4`) VEX-prefixed x86_64 instruction.
pub(super) fn decode_vex(
    buf: &[u8],
    mut i: usize,
    lead: u8,
    base_off: usize,
) -> Result<(Instruction, usize), AsmaError> {
    let (r_bit, x_bit, b_bit, map, w, vvvv, l, pp) = if lead == 0xc5 {
        let b1 = read_u8(buf, &mut i, base_off)?;
        (
            (b1 >> 7) == 0,
            false,
            false,
            1u8,
            false,
            (!(b1 >> 3)) & 0x0f,
            ((b1 >> 2) & 1) != 0,
            b1 & 3,
        )
    } else {
        let b1 = read_u8(buf, &mut i, base_off)?;
        let b2 = read_u8(buf, &mut i, base_off)?;
        (
            (b1 >> 7) == 0,
            ((b1 >> 6) & 1) == 0,
            ((b1 >> 5) & 1) == 0,
            b1 & 0x1f,
            (b2 >> 7) != 0,
            (!(b2 >> 3)) & 0x0f,
            ((b2 >> 2) & 1) != 0,
            b2 & 3,
        )
    };

    let op = read_u8(buf, &mut i, base_off)?;
    let rex_bits = 0x40
        | if w { 0x08 } else { 0 }
        | if r_bit { 0x04 } else { 0 }
        | if x_bit { 0x02 } else { 0 }
        | if b_bit { 0x01 } else { 0 };
    let p = Prefixes {
        rex: Some(rex_bits),
        ..Prefixes::default()
    };

    if map == 1 && pp == 0 && op == 0x77 {
        let mnem = if l { "vzeroall" } else { "vzeroupper" };
        return Ok((Instruction::new(Arch::X86_64, mnem, vec![]), i));
    }

    let vwidth = if l { 256u16 } else { 128u16 };
    let gwidth = if w { 64u16 } else { 32u16 };

    match (map, pp, op) {
        // 2-op vector moves
        (1, 0, 0x10) | (1, 1, 0x10) | (1, 0, 0x28) | (1, 1, 0x28) | (1, 2, 0x6f) | (1, 1, 0x6f) => {
            let mnem = match (pp, op) {
                (0, 0x10) => "vmovups",
                (1, 0x10) => "vmovupd",
                (0, 0x28) => "vmovaps",
                (1, 0x28) => "vmovapd",
                (2, 0x6f) => "vmovdqu",
                _ => "vmovdqa",
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            Ok((Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(vec_reg(reg_id, l)), rm_op]), i))
        }
        (1, 0, 0x11) | (1, 1, 0x11) | (1, 0, 0x29) | (1, 1, 0x29) | (1, 2, 0x7f) | (1, 1, 0x7f) => {
            let mnem = match (pp, op) {
                (0, 0x11) => "vmovups",
                (1, 0x11) => "vmovupd",
                (0, 0x29) => "vmovaps",
                (1, 0x29) => "vmovapd",
                (2, 0x7f) => "vmovdqu",
                _ => "vmovdqa",
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            Ok((Instruction::new(Arch::X86_64, mnem, vec![rm_op, Operand::Reg(vec_reg(reg_id, l))]), i))
        }
        // vbroadcastsd / vpbroadcast{b,w,d,q}
        (2, 1, 0x19 | 0x58 | 0x59 | 0x78 | 0x79) => {
            let mnem = match op {
                0x19 => "vbroadcastsd",
                0x58 => "vpbroadcastd",
                0x59 => "vpbroadcastq",
                0x78 => "vpbroadcastb",
                _ => "vpbroadcastw",
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            Ok((Instruction::new(Arch::X86_64, mnem, vec![Operand::Reg(vec_reg(reg_id, l)), rm_op]), i))
        }
        // vpmovmskb
        (1, 1, 0xd7) => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    "vpmovmskb",
                    vec![Operand::Reg(gpr_w(reg_id, w)), rm_op],
                ),
                i,
            ))
        }
        // AVX2 packed shifts by imm8
        (1, 1, 0x71 | 0x72 | 0x73) => {
            let (ext, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            let mnem = match (op, ext & 7) {
                (0x71, 2) => "vpsrlw",
                (0x71, 4) => "vpsraw",
                (0x71, 6) => "vpsllw",
                (0x72, 2) => "vpsrld",
                (0x72, 4) => "vpsrad",
                (0x72, 6) => "vpslld",
                (0x73, 2) => "vpsrlq",
                (0x73, 6) => "vpsllq",
                _ => {
                    return Err(err(
                        "M1021",
                        format!("unsupported VEX shift 0x{op:02x}/{} at 0x{base_off:x}", ext & 7),
                        None,
                    ));
                }
            };
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(vec_reg(vvvv, l)), rm_op, Operand::Imm(imm)],
                ),
                i,
            ))
        }
        // vpshufd
        (1, 1, 0x70) => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    "vpshufd",
                    vec![Operand::Reg(vec_reg(reg_id, l)), rm_op, Operand::Imm(imm)],
                ),
                i,
            ))
        }
        // vpermq / vperm2i128 / vpclmulqdq (map 3, pp 1)
        (3, 1, 0x00) if l && w => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 256, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    "vpermq",
                    vec![Operand::Reg(ymm(reg_id)), rm_op, Operand::Imm(imm)],
                ),
                i,
            ))
        }
        (3, 1, 0x44 | 0x46) => {
            let mnem = if op == 0x44 { "vpclmulqdq" } else { "vperm2i128" };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)? as i64;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![
                        Operand::Reg(vec_reg(reg_id, l)),
                        Operand::Reg(vec_reg(vvvv, l)),
                        rm_op,
                        Operand::Imm(imm),
                    ],
                ),
                i,
            ))
        }
        // vextractf128 / vinsertf128
        (3, 1, 0x19) => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    "vextractf128",
                    vec![rm_op, Operand::Reg(ymm(reg_id)), Operand::Imm(imm as i64)],
                ),
                i,
            ))
        }
        (3, 1, 0x18) => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, 128, true, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    "vinsertf128",
                    vec![
                        Operand::Reg(ymm(reg_id)),
                        Operand::Reg(ymm(vvvv)),
                        rm_op,
                        Operand::Imm(imm as i64),
                    ],
                ),
                i,
            ))
        }
        // 3-op map-1 AVX/AVX2
        (1, _, 0x14 | 0x15 | 0x54 | 0x56 | 0x57 | 0x58 | 0x59 | 0x5c | 0x5e | 0x60 | 0x61 | 0x64
            | 0x67 | 0x68 | 0x69 | 0x74 | 0x75 | 0x76 | 0x7c | 0xd4 | 0xd5 | 0xda | 0xdb | 0xde
            | 0xdf | 0xeb | 0xef | 0xf5 | 0xf8 | 0xf9 | 0xfa | 0xfb | 0xfc | 0xfd | 0xfe) => {
            let mnem = match (pp, op) {
                (0, 0x14) => "vunpcklps",
                (1, 0x14) => "vunpcklpd",
                (0, 0x15) => "vunpckhps",
                (1, 0x15) => "vunpckhpd",
                (0, 0x54) => "vandps",
                (1, 0x54) => "vandpd",
                (0, 0x56) => "vorps",
                (1, 0x56) => "vorpd",
                (0, 0x57) => "vxorps",
                (1, 0x57) => "vxorpd",
                (0, 0x58) => "vaddps",
                (1, 0x58) => "vaddpd",
                (2, 0x58) => "vaddss",
                (3, 0x58) => "vaddsd",
                (0, 0x59) => "vmulps",
                (1, 0x59) => "vmulpd",
                (2, 0x59) => "vmulss",
                (3, 0x59) => "vmulsd",
                (0, 0x5c) => "vsubps",
                (1, 0x5c) => "vsubpd",
                (2, 0x5c) => "vsubss",
                (3, 0x5c) => "vsubsd",
                (0, 0x5e) => "vdivps",
                (1, 0x5e) => "vdivpd",
                (2, 0x5e) => "vdivss",
                (3, 0x5e) => "vdivsd",
                (1, 0x7c) => "vhaddpd",
                (1, 0x60) => "vpunpcklbw",
                (1, 0x61) => "vpunpcklwd",
                (1, 0x64) => "vpcmpgtb",
                (1, 0x67) => "vpackuswb",
                (1, 0x68) => "vpunpckhbw",
                (1, 0x69) => "vpunpckhwd",
                (1, 0x74) => "vpcmpeqb",
                (1, 0x75) => "vpcmpeqw",
                (1, 0x76) => "vpcmpeqd",
                (1, 0xd4) => "vpaddq",
                (1, 0xd5) => "vpmullw",
                (1, 0xda) => "vpminub",
                (1, 0xdb) => "vpand",
                (1, 0xde) => "vpmaxub",
                (1, 0xdf) => "vpandn",
                (1, 0xeb) => "vpor",
                (1, 0xef) => "vpxor",
                (1, 0xf5) => "vpmaddwd",
                (1, 0xf8) => "vpsubb",
                (1, 0xf9) => "vpsubw",
                (1, 0xfa) => "vpsubd",
                (1, 0xfb) => "vpsubq",
                (1, 0xfc) => "vpaddb",
                (1, 0xfd) => "vpaddw",
                (1, 0xfe) => "vpaddd",
                _ => {
                    return Err(err(
                        "M1021",
                        format!("unsupported VEX map-1 opcode 0x{op:02x} (pp={pp}) at 0x{base_off:x}"),
                        None,
                    ));
                }
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(vec_reg(reg_id, l)), Operand::Reg(vec_reg(vvvv, l)), rm_op],
                ),
                i,
            ))
        }
        // FMA3, vpshufb, vpmaddubsw, & VAES (map 2, pp 1)
        (2, 1, 0x00 | 0x04 | 0x98 | 0xa8 | 0xb8 | 0xb9 | 0xba | 0xbc | 0xdc | 0xdd | 0xde | 0xdf) => {
            let mnem = match (op, w) {
                (0x00, _) => "vpshufb",
                (0x04, _) => "vpmaddubsw",
                (0x98, false) => "vfmadd132ps",
                (0x98, true) => "vfmadd132pd",
                (0xa8, false) => "vfmadd213ps",
                (0xa8, true) => "vfmadd213pd",
                (0xb8, false) => "vfmadd231ps",
                (0xb8, true) => "vfmadd231pd",
                (0xb9, false) => "vfmadd231ss",
                (0xb9, true) => "vfmadd231sd",
                (0xba, false) => "vfmsub231ps",
                (0xba, true) => "vfmsub231pd",
                (0xbc, false) => "vfnmadd231ps",
                (0xbc, true) => "vfnmadd231pd",
                (0xdc, _) => "vaesenc",
                (0xdd, _) => "vaesenclast",
                (0xde, _) => "vaesdec",
                (0xdf, _) => "vaesdeclast",
                _ => unreachable!(),
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, vwidth, true, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(vec_reg(reg_id, l)), Operand::Reg(vec_reg(vvvv, l)), rm_op],
                ),
                i,
            ))
        }
        // BMI2 shifts (map 2, op 0xf7)
        (2, 1 | 2 | 3, 0xf7) => {
            let mnem = match pp {
                1 => "shlx",
                2 => "sarx",
                _ => "shrx",
            };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, gwidth, false, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(gpr_w(reg_id, w)), rm_op, Operand::Reg(gpr_w(vvvv, w))],
                ),
                i,
            ))
        }
        // BMI2 pext / pdep (map 2, op 0xf5)
        (2, 2 | 3, 0xf5) => {
            let mnem = if pp == 2 { "pext" } else { "pdep" };
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, gwidth, false, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    mnem,
                    vec![Operand::Reg(gpr_w(reg_id, w)), Operand::Reg(gpr_w(vvvv, w)), rm_op],
                ),
                i,
            ))
        }
        // BMI2 mulx (map 2, pp 3, op 0xf6)
        (2, 3, 0xf6) => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, gwidth, false, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    "mulx",
                    vec![Operand::Reg(gpr_w(reg_id, w)), Operand::Reg(gpr_w(vvvv, w)), rm_op],
                ),
                i,
            ))
        }
        // BMI2 rorx (map 3, pp 3, op 0xf0)
        (3, 3, 0xf0) => {
            let (reg_id, rm_op) = decode_modrm(buf, &mut i, p, gwidth, false, base_off)?;
            let imm = read_u8(buf, &mut i, base_off)?;
            Ok((
                Instruction::new(
                    Arch::X86_64,
                    "rorx",
                    vec![Operand::Reg(gpr_w(reg_id, w)), rm_op, Operand::Imm(imm as i64)],
                ),
                i,
            ))
        }
        _ => Err(err(
            "M1021",
            format!("unsupported VEX instruction (map={map}, pp={pp}, op=0x{op:02x}) at 0x{base_off:x}"),
            None,
        )),
    }
}

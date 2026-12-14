use crate::ir::{Reg, RegClass};
use crate::target::Arch;

pub const GPR64: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

pub const GPR32: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d",
    "r13d", "r14d", "r15d",
];

pub const GPR16: [&str; 16] = [
    "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w",
    "r14w", "r15w",
];

pub const GPR8: [&str; 16] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b",
    "r13b", "r14b", "r15b",
];

pub const GPR8_HIGH: [&str; 4] = ["ah", "ch", "dh", "bh"];

pub fn gpr64(id: u8) -> Reg {
    let idx = (id & 15) as usize;
    let mut r = Reg::gpr(Arch::X86_64, idx as u8, 64, GPR64[idx]);
    r.is_sp = idx == 4;
    r
}

pub fn gpr32(id: u8) -> Reg {
    let idx = (id & 15) as usize;
    let mut r = Reg::gpr(Arch::X86_64, idx as u8, 32, GPR32[idx]);
    r.is_sp = idx == 4;
    r
}

pub fn gpr16(id: u8) -> Reg {
    let idx = (id & 15) as usize;
    let mut r = Reg::gpr(Arch::X86_64, idx as u8, 16, GPR16[idx]);
    r.is_sp = idx == 4;
    r
}

pub fn gpr8(id: u8, rex: bool) -> Reg {
    let idx = (id & 15) as usize;
    if !rex && (4..=7).contains(&idx) {
        let mut r = Reg::gpr(Arch::X86_64, (idx - 4) as u8, 8, GPR8_HIGH[idx - 4]);
        r.high_byte = true;
        return r;
    }
    let mut r = Reg::gpr(Arch::X86_64, idx as u8, 8, GPR8[idx]);
    r.is_sp = idx == 4;
    r
}

pub fn xmm(id: u8) -> Reg {
    let idx = id & 15;
    Reg::vec(Arch::X86_64, idx, 128, None, format!("xmm{idx}"))
}

pub fn ymm(id: u8) -> Reg {
    let idx = id & 15;
    Reg::vec(Arch::X86_64, idx, 256, None, format!("ymm{idx}"))
}

pub fn rip() -> Reg {
    Reg::special(Arch::X86_64, 0, 64, "rip")
}

pub fn parse_reg(raw: &str) -> Option<Reg> {
    let s = raw.trim().to_ascii_lowercase();
    if s == "rip" {
        return Some(rip());
    }
    if let Some(i) = GPR64.iter().position(|&n| n == s) {
        return Some(gpr64(i as u8));
    }
    if let Some(i) = GPR32.iter().position(|&n| n == s) {
        return Some(gpr32(i as u8));
    }
    if let Some(i) = GPR16.iter().position(|&n| n == s) {
        return Some(gpr16(i as u8));
    }
    if let Some(i) = GPR8.iter().position(|&n| n == s) {
        return Some(gpr8(i as u8, true));
    }
    if let Some(i) = GPR8_HIGH.iter().position(|&n| n == s) {
        let mut r = Reg::gpr(Arch::X86_64, i as u8, 8, GPR8_HIGH[i]);
        r.high_byte = true;
        return Some(r);
    }
    if let Some(rest) = s.strip_prefix("xmm") {
        if let Ok(id) = rest.parse::<u8>() {
            if id < 16 {
                return Some(xmm(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix("ymm") {
        if let Ok(id) = rest.parse::<u8>() {
            if id < 16 {
                return Some(ymm(id));
            }
        }
    }
    None
}

pub fn needs_rex_for_low_byte(r: &Reg) -> bool {
    r.class == RegClass::Gpr && r.width == 8 && !r.high_byte && (4..=7).contains(&r.id)
}

pub fn hw_reg_code(r: &Reg) -> u8 {
    if r.high_byte {
        r.id + 4
    } else {
        r.id
    }
}

use crate::ir::Reg;
use crate::target::Arch;

pub const GPR_ABI: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

pub const FPR_ABI: [&str; 32] = [
    "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fa0", "fa1", "fa2",
    "fa3", "fa4", "fa5", "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9",
    "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
];

pub fn gpr(id: u8) -> Reg {
    let idx = (id & 31) as usize;
    let mut r = Reg::gpr(Arch::Riscv64, idx as u8, 64, GPR_ABI[idx]);
    r.is_zero = idx == 0;
    r.is_sp = idx == 2;
    r
}

pub fn fpr(id: u8) -> Reg {
    let idx = (id & 31) as usize;
    Reg::fp(Arch::Riscv64, idx as u8, 64, FPR_ABI[idx])
}

pub fn vreg(id: u8) -> Reg {
    let idx = id & 31;
    Reg::vec(Arch::Riscv64, idx, 128, None, format!("v{idx}"))
}

pub fn parse_reg(raw: &str) -> Option<Reg> {
    let s = raw.trim().to_ascii_lowercase();
    if s == "fp" {
        return Some(gpr(8));
    }
    if let Some(i) = GPR_ABI.iter().position(|&n| n == s) {
        return Some(gpr(i as u8));
    }
    if let Some(i) = FPR_ABI.iter().position(|&n| n == s) {
        return Some(fpr(i as u8));
    }
    if let Some(rest) = s.strip_prefix('x') {
        if let Ok(id) = rest.parse::<u8>() {
            if id < 32 {
                return Some(gpr(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('f') {
        if let Ok(id) = rest.parse::<u8>() {
            if id < 32 {
                return Some(fpr(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('v') {
        if let Ok(id) = rest.parse::<u8>() {
            if id < 32 {
                return Some(vreg(id));
            }
        }
    }
    None
}

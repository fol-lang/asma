use crate::ir::Reg;
use crate::target::Arch;

pub fn xreg(id: u8) -> Reg {
    let idx = id & 31;
    if idx == 31 {
        let mut r = Reg::gpr(Arch::Aarch64, 31, 64, "xzr");
        r.is_zero = true;
        return r;
    }
    Reg::gpr(Arch::Aarch64, idx, 64, format!("x{idx}"))
}

pub fn xreg_sp(id: u8) -> Reg {
    let idx = id & 31;
    if idx == 31 {
        let mut r = Reg::gpr(Arch::Aarch64, 31, 64, "sp");
        r.is_sp = true;
        return r;
    }
    Reg::gpr(Arch::Aarch64, idx, 64, format!("x{idx}"))
}

pub fn wreg(id: u8) -> Reg {
    let idx = id & 31;
    if idx == 31 {
        let mut r = Reg::gpr(Arch::Aarch64, 31, 32, "wzr");
        r.is_zero = true;
        return r;
    }
    Reg::gpr(Arch::Aarch64, idx, 32, format!("w{idx}"))
}

pub fn wreg_sp(id: u8) -> Reg {
    let idx = id & 31;
    if idx == 31 {
        let mut r = Reg::gpr(Arch::Aarch64, 31, 32, "wsp");
        r.is_sp = true;
        return r;
    }
    Reg::gpr(Arch::Aarch64, idx, 32, format!("w{idx}"))
}

pub fn dreg(id: u8) -> Reg {
    let idx = id & 31;
    Reg::fp(Arch::Aarch64, idx, 64, format!("d{idx}"))
}

pub fn breg(id: u8) -> Reg {
    let idx = id & 31;
    Reg::fp(Arch::Aarch64, idx, 8, format!("b{idx}"))
}

pub fn hreg(id: u8) -> Reg {
    let idx = id & 31;
    Reg::fp(Arch::Aarch64, idx, 16, format!("h{idx}"))
}

pub fn sreg(id: u8) -> Reg {
    let idx = id & 31;
    Reg::fp(Arch::Aarch64, idx, 32, format!("s{idx}"))
}

pub fn qreg(id: u8) -> Reg {
    let idx = id & 31;
    Reg::vec(Arch::Aarch64, idx, 128, None, format!("q{idx}"))
}

pub fn vreg(id: u8, arr: Option<&str>) -> Reg {
    let idx = id & 31;
    let name = match arr {
        Some(a) => format!("v{idx}.{a}"),
        None => format!("v{idx}"),
    };
    Reg::vec(Arch::Aarch64, idx, 128, arr.map(ToString::to_string), name)
}

pub fn parse_reg(raw: &str) -> Option<Reg> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "sp" => return Some(xreg_sp(31)),
        "wsp" => return Some(wreg_sp(31)),
        "xzr" => return Some(xreg(31)),
        "wzr" => return Some(wreg(31)),
        "fp" => return Some(xreg(29)),
        "lr" => return Some(xreg(30)),
        _ => {}
    }
    if let Some(rest) = s.strip_prefix('x') {
        if let Ok(id) = rest.parse::<u8>() {
            if id <= 30 {
                return Some(xreg(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('w') {
        if let Ok(id) = rest.parse::<u8>() {
            if id <= 30 {
                return Some(wreg(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('d') {
        if let Ok(id) = rest.parse::<u8>() {
            if id <= 31 {
                return Some(dreg(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('b') {
        if let Ok(id) = rest.parse::<u8>() {
            if id <= 31 {
                return Some(breg(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('h') {
        if let Ok(id) = rest.parse::<u8>() {
            if id <= 31 {
                return Some(hreg(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('s') {
        if let Ok(id) = rest.parse::<u8>() {
            if id <= 31 {
                return Some(sreg(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('q') {
        if let Ok(id) = rest.parse::<u8>() {
            if id <= 31 {
                return Some(qreg(id));
            }
        }
    }
    if let Some(rest) = s.strip_prefix('v') {
        if let Some((num, arr)) = rest.split_once('.') {
            if let Ok(id) = num.parse::<u8>() {
                if id <= 31 {
                    return Some(vreg(id, Some(arr)));
                }
            }
        } else if let Ok(id) = rest.parse::<u8>() {
            if id <= 31 {
                return Some(vreg(id, None));
            }
        }
    }
    None
}

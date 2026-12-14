use crate::ir::{
    DataItem, Function, FunctionItem, Instruction, MemAddr, MemIndexMode, Module, Operand,
    RelocModifier, SectionKind,
};
use crate::target::Arch;
use std::fmt::Write;

/// Formats a module into canonical `.asm` source text.
pub fn format_module(module: &Module) -> String {
    let mut out = String::new();
    let _ = writeln!(out, ".arch {}", module.arch);
    let _ = writeln!(out, ".abi {}", module.calling_conv);
    for sec in &module.sections {
        let _ = writeln!(out);
        let _ = writeln!(out, ".section {}, align={}", sec.name, sec.align);
        for d in &sec.data {
            format_data_item(&mut out, d);
        }
        for func in &sec.functions {
            let _ = writeln!(out);
            format_function(&mut out, func, false);
        }
    }
    out
}

/// Formats a single function into `.asm` syntax, optionally annotating raw hex bytes.
pub fn format_function(out: &mut String, func: &Function, annotated: bool) {
    if func.export {
        out.push_str(".export ");
    }
    out.push_str("fn ");
    if func.sig.calling_conv != func.arch.default_calling_conv() {
        let _ = write!(out, "[abi = {}] ", func.sig.calling_conv);
    }
    let _ = write!(out, "{}(", func.name);
    for (i, p) in func.sig.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{}: {}", p.name, p.ty);
    }
    out.push(')');
    if !func.sig.ret.is_void() {
        let _ = write!(out, " -> {}", func.sig.ret);
    }
    out.push_str(" {\n");
    let mut offset = 0usize;
    for item in &func.items {
        match item {
            FunctionItem::Label { name, .. } => {
                let _ = writeln!(out, "{name}:");
            }
            FunctionItem::Align { bytes, .. } => {
                let _ = writeln!(out, "    .align {bytes}");
            }
            FunctionItem::Data(d) => {
                out.push_str("    ");
                format_data_item(out, d);
            }
            FunctionItem::Inst(inst) => {
                let text = format_instruction(inst);
                if annotated && !inst.raw_bytes.is_empty() {
                    let hex: Vec<String> = inst.raw_bytes.iter().map(|b| format!("{b:02x}")).collect();
                    let _ = writeln!(out, "    {text:<34} // +{offset:04x}: {}", hex.join(" "));
                    offset += inst.raw_bytes.len();
                } else {
                    let _ = writeln!(out, "    {text}");
                }
            }
        }
    }
    out.push_str("}\n");
}

pub fn format_instruction(inst: &Instruction) -> String {
    let mut out = String::new();
    if inst.lock {
        out.push_str("lock ");
    }
    out.push_str(&inst.mnemonic);
    if !inst.operands.is_empty() {
        out.push(' ');
        for (i, op) in inst.operands.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&format_operand(inst.arch, op));
        }
    }
    out
}

pub fn format_operand(arch: Arch, op: &Operand) -> String {
    match op {
        Operand::Reg(r) => r.name.clone(),
        Operand::Imm(v) => {
            if arch == Arch::Aarch64 {
                if *v < 0 {
                    format!("#{v}")
                } else if *v > 0xffff {
                    format!("#0x{v:x}")
                } else {
                    format!("#{v}")
                }
            } else if *v > 0xffff || *v < -0xffff {
                if *v < 0 {
                    format!("-0x{:x}", v.unsigned_abs())
                } else {
                    format!("0x{v:x}")
                }
            } else {
                v.to_string()
            }
        }
        Operand::Mem(m) => format_mem(arch, m),
        Operand::Label(l) => l.clone(),
        Operand::Symbol(s) => match s.modifier {
            RelocModifier::None => format!("@{}", s.name),
            RelocModifier::Lo12 => format!("lo12(@{})", s.name),
            RelocModifier::Hi20 => format!("hi20(@{})", s.name),
            RelocModifier::PcrelHi => format!("pcrel_hi(@{})", s.name),
            RelocModifier::PcrelLo => format!("pcrel_lo(@{})", s.name),
        },
        Operand::ParamAlias(p) => format!("${p}"),
        Operand::RetAlias => "$ret".to_string(),
        Operand::Cond(c) => c.as_str().to_string(),
        Operand::Shift { kind, amount } => format!("{} #{amount}", kind.as_str()),
        Operand::Barrier(b) => b.clone(),
        Operand::SysReg(s) => s.clone(),
    }
}

fn format_mem(arch: Arch, m: &MemAddr) -> String {
    match arch {
        Arch::Riscv64 => {
            let base = m.base.as_ref().map(|r| r.name.as_str()).unwrap_or("zero");
            format!("{}({base})", m.disp)
        }
        Arch::Aarch64 => {
            let base = m.base.as_ref().map(|r| r.name.as_str()).unwrap_or("sp");
            match m.index_mode {
                MemIndexMode::PostIndex => format!("[{base}], #{}", m.disp),
                MemIndexMode::PreIndex => format!("[{base}, #{}]!", m.disp),
                MemIndexMode::Offset => {
                    if let Some(idx) = &m.index {
                        if let Some((sk, amt)) = m.shift {
                            if amt > 0 {
                                format!("[{base}, {}, {} #{amt}]", idx.name, sk.as_str())
                            } else {
                                format!("[{base}, {}, {}]", idx.name, sk.as_str())
                            }
                        } else {
                            format!("[{base}, {}]", idx.name)
                        }
                    } else if m.disp != 0 {
                        format!("[{base}, #{}]", m.disp)
                    } else {
                        format!("[{base}]")
                    }
                }
            }
        }
        Arch::X86_64 => {
            let mut prefix = String::new();
            if let Some(bits) = m.size_hint {
                let name = match bits {
                    8 => "byte ptr ",
                    16 => "word ptr ",
                    32 => "dword ptr ",
                    64 => "qword ptr ",
                    128 => "xmmword ptr ",
                    256 => "ymmword ptr ",
                    _ => "",
                };
                prefix.push_str(name);
            }
            let mut inner = String::new();
            let mut has_part = false;
            if m.rip_relative {
                inner.push_str("rip");
                has_part = true;
            }
            if let Some(base) = &m.base {
                if has_part {
                    inner.push_str(" + ");
                }
                inner.push_str(&base.name);
                has_part = true;
            }
            if let Some(idx) = &m.index {
                if has_part {
                    inner.push_str(" + ");
                }
                if m.scale > 1 {
                    let _ = write!(inner, "{}*{}", idx.name, m.scale);
                } else {
                    inner.push_str(&idx.name);
                }
                has_part = true;
            }
            if let Some(sym) = &m.symbol {
                if has_part {
                    inner.push_str(" + ");
                }
                let _ = write!(inner, "@{}", sym.name);
                has_part = true;
            }
            if m.disp != 0 || !has_part {
                if has_part {
                    if m.disp > 0 {
                        let _ = write!(inner, " + {}", m.disp);
                    } else {
                        let _ = write!(inner, " - {}", m.disp.unsigned_abs());
                    }
                } else {
                    let _ = write!(inner, "{}", m.disp);
                }
            }
            format!("{prefix}[{inner}]")
        }
    }
}

fn format_data_item(out: &mut String, item: &DataItem) {
    match item {
        DataItem::Label { name, export } => {
            if *export {
                let _ = writeln!(out, ".export .sym {name}:");
            } else {
                let _ = writeln!(out, ".sym {name}:");
            }
        }
        DataItem::Align(a) => {
            let _ = writeln!(out, ".align {a}");
        }
        DataItem::Bytes(bs) => {
            for b in bs {
                let _ = writeln!(out, ".u8 0x{b:02x}");
            }
        }
        DataItem::U8(v) => {
            let _ = writeln!(out, ".u8 0x{v:02x}");
        }
        DataItem::U16(v) => {
            let _ = writeln!(out, ".u16 0x{v:04x}");
        }
        DataItem::U32(v) => {
            let _ = writeln!(out, ".u32 0x{v:08x}");
        }
        DataItem::U64(v) => {
            let _ = writeln!(out, ".u64 0x{v:016x}");
        }
        DataItem::Zero(n) => {
            let _ = writeln!(out, ".zero {n}");
        }
        DataItem::Ascii(s) => {
            let _ = writeln!(out, ".ascii {:?}", s);
        }
    }
}

pub fn format_section_kind(kind: SectionKind) -> &'static str {
    match kind {
        SectionKind::Text => ".text",
        SectionKind::Rodata => ".rodata",
        SectionKind::Data => ".data",
        SectionKind::Bss => ".bss",
    }
}

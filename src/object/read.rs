use crate::arch::disassemble_bytes;
use crate::diag::AsmaError;
use crate::ir::{
    AbiSignature, AbiType, Function, FunctionItem, Module, Operand, Section, SymbolRef,
};
use crate::target::{Arch, CallingConv, ObjectFormat};
use super::parse::{
    Architecture, BinaryFormat, File, RelocationFlags, RelocationTarget, SectionKind, SymbolKind,
    R_RISCV_RELAX,
};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectRelocation {
    pub offset: u64,
    pub symbol: String,
    pub addend: i64,
    pub same_section_target: Option<u64>,
}
crate::json_struct! {
    ObjectRelocation {
        offset: "offset",
        symbol: "symbol",
        addend: "addend",
        same_section_target: "same_section_target" [default],
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectSymbol {
    pub name: String,
    pub section: String,
    pub address: u64,
    pub size: u64,
    pub is_function: bool,
    pub is_global: bool,
}
crate::json_struct! {
    ObjectSymbol {
        name: "name",
        section: "section",
        address: "address",
        size: "size",
        is_function: "is_function",
        is_global: "is_global",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSection {
    pub name: String,
    pub is_text: bool,
    pub address: u64,
    pub data: Vec<u8>,
    pub relocations: Vec<ObjectRelocation>,
}
crate::json_struct! {
    RawSection {
        name: "name",
        is_text: "is_text",
        address: "address",
        data: "data",
        relocations: "relocations",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedObject {
    pub arch: Arch,
    pub format: ObjectFormat,
    pub sections: Vec<RawSection>,
    pub symbols: Vec<ObjectSymbol>,
}
crate::json_struct! {
    DecodedObject {
        arch: "arch",
        format: "format",
        sections: "sections",
        symbols: "symbols",
    }
}

/// Parses an ELF, Mach-O, or COFF binary into sections, symbols, and relocations.
pub fn read_object(bytes: &[u8]) -> Result<DecodedObject, AsmaError> {
    let file = File::parse(bytes)
        .map_err(|e| AsmaError::Object(format!("failed to parse object file: {e}")))?;

    let arch = match file.architecture() {
        Architecture::X86_64 => Arch::X86_64,
        Architecture::Aarch64 => Arch::Aarch64,
        Architecture::Riscv64 => Arch::Riscv64,
        other => {
            return Err(AsmaError::Object(format!(
                "unsupported architecture '{other:?}'"
            )))
        }
    };
    let format = match file.format() {
        BinaryFormat::Elf => ObjectFormat::Elf,
        BinaryFormat::MachO => ObjectFormat::MachO,
        BinaryFormat::Coff | BinaryFormat::Pe => ObjectFormat::Coff,
        other => {
            return Err(AsmaError::Object(format!(
                "unsupported object format '{other:?}'"
            )))
        }
    };

    let mut sections = Vec::new();
    for sec in file.sections() {
        let kind = sec.kind();
        let sec_name = sec.name().unwrap_or("");
        if !matches!(
            kind,
            SectionKind::Text
                | SectionKind::Data
                | SectionKind::ReadOnlyData
                | SectionKind::ReadOnlyString
                | SectionKind::UninitializedData
        ) && sec_name != ".eh_frame"
        {
            continue;
        }
        let name = sec_name.to_string();
        let data = sec.data().unwrap_or(&[]).to_vec();
        let mut relocations = Vec::new();
        for (offset, rel) in sec.relocations() {
            if matches!(
                rel.flags(),
                RelocationFlags::Elf { r_type } if arch == Arch::Riscv64 && r_type == R_RISCV_RELAX
            ) {
                continue;
            }
            let (sym_name, same_section_target) = match rel.target() {
                RelocationTarget::Symbol(idx) => {
                    if let Some(s) = file.symbol_by_index(idx) {
                        let name = s.name().unwrap_or("").to_string();
                        let same_sec = (s.section_index() == Some(sec.index()))
                            .then(|| (s.address() as i64 + rel.addend() - sec.address() as i64))
                            .and_then(|v| u64::try_from(v).ok());
                        (name, same_sec)
                    } else {
                        (String::new(), None)
                    }
                }
                RelocationTarget::Section(idx) => {
                    let name = file.section_name(idx).unwrap_or("").to_string();
                    let same_sec = (idx == sec.index())
                        .then(|| rel.addend())
                        .and_then(|v| u64::try_from(v).ok());
                    (name, same_sec)
                }
                _ => (String::new(), None),
            };
            relocations.push(ObjectRelocation {
                offset,
                symbol: sym_name,
                addend: rel.addend(),
                same_section_target,
            });
        }
        sections.push(RawSection {
            name,
            is_text: kind == SectionKind::Text,
            address: sec.address(),
            data,
            relocations,
        });
    }

    let mut symbols = Vec::new();
    for sym in file.symbols() {
        let Some(name) = sym.name() else { continue };
        if name.is_empty() {
            continue;
        }
        let Some(sec_idx) = sym.section_index() else {
            continue;
        };
        let sec_name = file.section_name(sec_idx).unwrap_or("").to_string();
        symbols.push(ObjectSymbol {
            name: name.to_string(),
            section: sec_name,
            address: sym.address(),
            size: sym.size(),
            is_function: sym.kind() == SymbolKind::Text,
            is_global: sym.is_global(),
        });
    }

    Ok(DecodedObject {
        arch,
        format,
        sections,
        symbols,
    })
}

/// Disassembles an ELF/Mach-O/COFF binary into a typed `asma::ir::Module` with reconstructed labels.
pub fn disassemble_object(bytes: &[u8], symbol_filter: Option<&str>) -> Result<Module, AsmaError> {
    let decoded = read_object(bytes)?;
    let cc = decoded.arch.default_calling_conv();
    let mut text_sec = Section::text(decoded.arch);

    let mut text_map: BTreeMap<String, &RawSection> = BTreeMap::new();
    for sec in &decoded.sections {
        if sec.is_text {
            text_map.insert(sec.name.clone(), sec);
        }
    }

    let mut fn_syms: Vec<&ObjectSymbol> = decoded
        .symbols
        .iter()
        .filter(|s| {
            text_map.contains_key(&s.section)
                && (s.is_function || s.is_global)
                && symbol_filter.is_none_or(|f| s.name == f || s.name.trim_start_matches('_') == f)
        })
        .collect();
    fn_syms.sort_by_key(|s| (s.section.clone(), s.address));

    if fn_syms.is_empty() && symbol_filter.is_none() {
        // Fallback: disassemble each raw text section as a single naked block
        for sec in decoded.sections.iter().filter(|s| s.is_text && !s.data.is_empty()) {
            let func = decode_slice_as_function(
                &sec.name.trim_start_matches('.').replace('.', "_"),
                decoded.arch,
                CallingConv::Naked,
                false,
                &sec.data,
                &sec.relocations,
                0,
            )?;
            text_sec.functions.push(func);
        }
    } else {
        for (idx, sym) in fn_syms.iter().enumerate() {
            let Some(sec) = text_map.get(&sym.section) else {
                continue;
            };
            let rel_start = sym.address.saturating_sub(sec.address) as usize;
            if rel_start >= sec.data.len() {
                continue;
            }
            let rel_end = if sym.size > 0 {
                (rel_start + sym.size as usize).min(sec.data.len())
            } else {
                fn_syms
                    .get(idx + 1)
                    .filter(|next| next.section == sym.section && next.address > sym.address)
                    .map(|next| (next.address - sec.address) as usize)
                    .unwrap_or(sec.data.len())
                    .min(sec.data.len())
            };
            if rel_end <= rel_start {
                continue;
            }
            let slice = &sec.data[rel_start..rel_end];
            let func = decode_slice_as_function(
                &sym.name,
                decoded.arch,
                cc,
                sym.is_global,
                slice,
                &sec.relocations,
                rel_start as u64,
            )?;
            text_sec.functions.push(func);
        }
    }

    let mut module = Module::new(decoded.arch, cc);
    module.sections.push(text_sec);
    Ok(module)
}

fn decode_slice_as_function(
    name: &str,
    arch: Arch,
    cc: CallingConv,
    export: bool,
    slice: &[u8],
    relocs: &[ObjectRelocation],
    base_offset: u64,
) -> Result<Function, AsmaError> {
    let mut insts = disassemble_bytes(arch, slice)?;

    // Attach external symbol names from relocations where applicable
    let mut inst_offsets = Vec::with_capacity(insts.len());
    let mut cur = 0usize;
    for inst in &mut insts {
        let len = inst.raw_bytes.len();
        inst_offsets.push(cur);
        for rel in relocs {
            let r_start = base_offset + cur as u64;
            let r_end = r_start + len as u64;
            if rel.offset >= r_start && rel.offset < r_end && !rel.symbol.is_empty() {
                let in_fn_target = rel.same_section_target.and_then(|t| {
                    if t >= base_offset && t < base_offset + slice.len() as u64 {
                        Some((t - base_offset) as usize)
                    } else {
                        None
                    }
                });
                for op in &mut inst.operands {
                    match op {
                        Operand::Label(_) => {
                            if let Some(local_off) = in_fn_target {
                                *op = Operand::Label(format!(".L_{local_off:x}"));
                            } else {
                                *op = Operand::Symbol(SymbolRef::plain(rel.symbol.clone()));
                            }
                        }
                        Operand::Mem(mem) if mem.rip_relative => {
                            mem.symbol = Some(SymbolRef::plain(rel.symbol.clone()));
                            mem.disp = 0;
                        }
                        _ => {}
                    }
                }
            }
        }
        cur += len;
    }

    // Collect local branch target offsets so reconstructed `.L_<off>:` labels appear in place
    let mut target_labels: HashSet<String> = HashSet::new();
    for inst in &insts {
        for op in &inst.operands {
            if let Operand::Label(lbl) = op {
                if lbl.starts_with(".L_") {
                    target_labels.insert(lbl.clone());
                }
            }
        }
    }

    let mut items = Vec::with_capacity(insts.len() + target_labels.len());
    for (inst, off) in insts.into_iter().zip(inst_offsets.into_iter()) {
        let lbl = format!(".L_{off:x}");
        if target_labels.contains(&lbl) {
            items.push(FunctionItem::Label {
                name: lbl,
                span: None,
            });
        }
        items.push(FunctionItem::Inst(inst));
    }

    let mut func = Function::new(name, arch, AbiSignature::new(Vec::new(), AbiType::Void, cc));
    func.export = export;
    func.items = items;
    Ok(func)
}

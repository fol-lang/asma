use crate::diag::AsmaError;
use crate::ir::{AssembledModule, FunctionUnwind, RelocKind, SectionKind};
use crate::object::eh_frame;
use crate::target::{Arch, ObjectFormat, TargetSpec};
use object::write::{Object, Relocation as ObjReloc, StandardSection, Symbol, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationFlags, SectionFlags, SymbolFlags, SymbolKind,
    SymbolScope,
};
use std::collections::HashMap;

/// Emits an assembled module into a standard ELF, Mach-O, or COFF object file.
pub fn emit_object(module: &AssembledModule, target: TargetSpec) -> Result<Vec<u8>, AsmaError> {
    if module.arch != target.arch {
        return Err(AsmaError::Object(format!(
            "module arch '{}' does not match target arch '{}'",
            module.arch, target.arch
        )));
    }
    let format = match target.format {
        ObjectFormat::Elf => BinaryFormat::Elf,
        ObjectFormat::MachO => BinaryFormat::MachO,
        ObjectFormat::Coff => BinaryFormat::Coff,
    };
    let arch = match target.arch {
        Arch::X86_64 => Architecture::X86_64,
        Arch::Aarch64 => Architecture::Aarch64,
        Arch::Riscv64 => Architecture::Riscv64,
    };
    let mut obj = Object::new(format, arch, Endianness::Little);

    if format == BinaryFormat::Elf {
        // Mark stack non-executable so Linux linkers do not warn on GNU_STACK.
        let _ = obj.add_section(
            Vec::new(),
            b".note.GNU-stack".to_vec(),
            object::SectionKind::Linker,
        );
    }

    let mut section_ids = Vec::with_capacity(module.sections.len());
    let mut symbol_ids = HashMap::new();

    for sec in &module.sections {
        let std_sec = match sec.kind {
            SectionKind::Text => StandardSection::Text,
            SectionKind::Rodata => StandardSection::ReadOnlyData,
            SectionKind::Data => StandardSection::Data,
            SectionKind::Bss => StandardSection::UninitializedData,
        };
        let sec_id = obj.section_id(std_sec);
        if sec.kind == SectionKind::Bss {
            obj.append_section_bss(sec_id, sec.bytes.len() as u64, sec.align.max(1));
        } else {
            obj.append_section_data(sec_id, &sec.bytes, sec.align.max(1));
        }
        section_ids.push(sec_id);

        for sym in &sec.symbols {
            let sym_name = format_symbol_name(&sym.name, target);
            let id = obj.add_symbol(Symbol {
                name: sym_name.into_bytes(),
                value: sym.offset,
                size: sym.size,
                kind: if sym.is_function {
                    SymbolKind::Text
                } else {
                    SymbolKind::Data
                },
                scope: if sym.export {
                    SymbolScope::Linkage
                } else {
                    SymbolScope::Compilation
                },
                weak: false,
                section: SymbolSection::Section(sec_id),
                flags: SymbolFlags::None,
            });
            symbol_ids.insert(sym.name.clone(), id);
        }
    }

    for (sec, sec_id) in module.sections.iter().zip(section_ids.iter().copied()) {
        for rel in &sec.relocations {
            let sym_id = if let Some(&existing) = symbol_ids.get(&rel.symbol) {
                existing
            } else {
                let sym_name = format_symbol_name(&rel.symbol, target);
                let id = obj.add_symbol(Symbol {
                    name: sym_name.into_bytes(),
                    value: 0,
                    size: 0,
                    kind: SymbolKind::Unknown,
                    scope: SymbolScope::Unknown,
                    weak: false,
                    section: SymbolSection::Undefined,
                    flags: SymbolFlags::None,
                });
                symbol_ids.insert(rel.symbol.clone(), id);
                id
            };
            let flags = reloc_flags(rel.kind, target.format)?;
            obj.add_relocation(
                sec_id,
                ObjReloc {
                    offset: rel.offset,
                    symbol: sym_id,
                    addend: rel.addend,
                    flags,
                },
            )
            .map_err(|e| AsmaError::Object(format!("failed to add relocation: {e}")))?;
        }
    }

    if format == BinaryFormat::Elf {
        if let Some((text_sec, text_sec_id)) = module
            .sections
            .iter()
            .zip(section_ids.iter().copied())
            .find(|(s, _)| s.kind == SectionKind::Text)
        {
            let unwinds: Vec<FunctionUnwind> = if !text_sec.unwinds.is_empty() {
                text_sec.unwinds.clone()
            } else {
                text_sec
                    .symbols
                    .iter()
                    .filter(|s| s.is_function && s.size > 0)
                    .map(|s| FunctionUnwind {
                        func_offset: s.offset,
                        func_size: s.size,
                        ops: Vec::new(),
                    })
                    .collect()
            };
            if !unwinds.is_empty() {
                let (eh_bytes, eh_relocs) = eh_frame::build_eh_frame(target.arch, &unwinds);
                let eh_kind = match target.arch {
                    Arch::X86_64 => object::SectionKind::Elf(object::elf::SHT_X86_64_UNWIND),
                    Arch::Aarch64 | Arch::Riscv64 => object::SectionKind::ReadOnlyData,
                };
                let eh_sec_id = obj.add_section(Vec::new(), b".eh_frame".to_vec(), eh_kind);
                if target.arch == Arch::X86_64 {
                    obj.section_mut(eh_sec_id).flags = SectionFlags::Elf {
                        sh_flags: object::elf::SHF_ALLOC as u64,
                    };
                }
                obj.append_section_data(eh_sec_id, &eh_bytes, 8);
                let text_sym = obj.section_symbol(text_sec_id);
                let r_type = match target.arch {
                    Arch::X86_64 => object::elf::R_X86_64_PC32,
                    Arch::Aarch64 => object::elf::R_AARCH64_PREL32,
                    Arch::Riscv64 => object::elf::R_RISCV_32_PCREL,
                };
                for rel in eh_relocs {
                    obj.add_relocation(
                        eh_sec_id,
                        ObjReloc {
                            offset: rel.eh_offset,
                            symbol: text_sym,
                            addend: rel.text_offset,
                            flags: RelocationFlags::Elf { r_type },
                        },
                    )
                    .map_err(|e| {
                        AsmaError::Object(format!("failed to add .eh_frame relocation: {e}"))
                    })?;
                }
            }
        }
    }

    obj.write()
        .map_err(|e| AsmaError::Object(format!("failed to serialize object file: {e}")))
}

fn format_symbol_name(name: &str, _target: TargetSpec) -> String {
    name.to_string()
}

fn reloc_flags(kind: RelocKind, format: ObjectFormat) -> Result<RelocationFlags, AsmaError> {
    use object::elf;
    use object::macho;
    use object::pe;

    match (format, kind) {
        (ObjectFormat::Elf, RelocKind::X86Pc32) => Ok(RelocationFlags::Elf {
            r_type: elf::R_X86_64_PC32,
        }),
        (ObjectFormat::Elf, RelocKind::X86Plt32) => Ok(RelocationFlags::Elf {
            r_type: elf::R_X86_64_PLT32,
        }),
        (ObjectFormat::Elf, RelocKind::Abs64) => Ok(RelocationFlags::Elf {
            r_type: elf::R_X86_64_64,
        }),
        (ObjectFormat::Elf, RelocKind::Aarch64Call26) => Ok(RelocationFlags::Elf {
            r_type: elf::R_AARCH64_CALL26,
        }),
        (ObjectFormat::Elf, RelocKind::Aarch64Jump26) => Ok(RelocationFlags::Elf {
            r_type: elf::R_AARCH64_JUMP26,
        }),
        (ObjectFormat::Elf, RelocKind::Aarch64AdrpHi21) => Ok(RelocationFlags::Elf {
            r_type: elf::R_AARCH64_ADR_PREL_PG_HI21,
        }),
        (ObjectFormat::Elf, RelocKind::Aarch64AddLo12) => Ok(RelocationFlags::Elf {
            r_type: elf::R_AARCH64_ADD_ABS_LO12_NC,
        }),
        (ObjectFormat::Elf, RelocKind::RiscvCallPlt) => Ok(RelocationFlags::Elf {
            r_type: elf::R_RISCV_CALL_PLT,
        }),
        (ObjectFormat::Elf, RelocKind::RiscvPcrelHi20) => Ok(RelocationFlags::Elf {
            r_type: elf::R_RISCV_PCREL_HI20,
        }),
        (ObjectFormat::Elf, RelocKind::RiscvPcrelLo12I) => Ok(RelocationFlags::Elf {
            r_type: elf::R_RISCV_PCREL_LO12_I,
        }),
        (ObjectFormat::Elf, RelocKind::RiscvBranch) => Ok(RelocationFlags::Elf {
            r_type: elf::R_RISCV_BRANCH,
        }),
        (ObjectFormat::Elf, RelocKind::RiscvJal) => Ok(RelocationFlags::Elf {
            r_type: elf::R_RISCV_JAL,
        }),
        (ObjectFormat::MachO, RelocKind::X86Pc32) => Ok(RelocationFlags::MachO {
            r_type: macho::X86_64_RELOC_SIGNED,
            r_pcrel: true,
            r_length: 2,
        }),
        (ObjectFormat::MachO, RelocKind::X86Plt32) => Ok(RelocationFlags::MachO {
            r_type: macho::X86_64_RELOC_BRANCH,
            r_pcrel: true,
            r_length: 2,
        }),
        (ObjectFormat::MachO, RelocKind::Abs64) => Ok(RelocationFlags::MachO {
            r_type: macho::X86_64_RELOC_UNSIGNED,
            r_pcrel: false,
            r_length: 3,
        }),
        (ObjectFormat::MachO, RelocKind::Aarch64Call26 | RelocKind::Aarch64Jump26) => {
            Ok(RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_BRANCH26,
                r_pcrel: true,
                r_length: 2,
            })
        }
        (ObjectFormat::MachO, RelocKind::Aarch64AdrpHi21) => Ok(RelocationFlags::MachO {
            r_type: macho::ARM64_RELOC_PAGE21,
            r_pcrel: true,
            r_length: 2,
        }),
        (ObjectFormat::MachO, RelocKind::Aarch64AddLo12) => Ok(RelocationFlags::MachO {
            r_type: macho::ARM64_RELOC_PAGEOFF12,
            r_pcrel: false,
            r_length: 2,
        }),
        (ObjectFormat::Coff, RelocKind::X86Pc32 | RelocKind::X86Plt32) => {
            Ok(RelocationFlags::Coff {
                typ: pe::IMAGE_REL_AMD64_REL32,
            })
        }
        (ObjectFormat::Coff, RelocKind::Abs64) => Ok(RelocationFlags::Coff {
            typ: pe::IMAGE_REL_AMD64_ADDR64,
        }),
        _ => Err(AsmaError::Object(format!(
            "unsupported relocation {kind:?} for object format '{}'",
            format.as_str()
        ))),
    }
}

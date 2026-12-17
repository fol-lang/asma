use super::strtab::StringTable;
use super::{align, put_u16, put_u32, write_align, Object, RelocationFlags, SectionKind, SymbolKind, SymbolScope, SymbolSection};
use crate::target::Arch;

pub(super) const IMAGE_REL_AMD64_ADDR64: u16 = 0x0001;
pub(super) const IMAGE_REL_AMD64_ADDR32: u16 = 0x0002;
pub(super) const IMAGE_REL_AMD64_ADDR32NB: u16 = 0x0003;
pub(super) const IMAGE_REL_AMD64_REL32: u16 = 0x0004;
pub(super) const IMAGE_REL_AMD64_REL32_1: u16 = 0x0005;
pub(super) const IMAGE_REL_AMD64_REL32_2: u16 = 0x0006;
pub(super) const IMAGE_REL_AMD64_REL32_3: u16 = 0x0007;
pub(super) const IMAGE_REL_AMD64_REL32_4: u16 = 0x0008;
pub(super) const IMAGE_REL_AMD64_REL32_5: u16 = 0x0009;
const IMAGE_REL_AMD64_SECTION: u16 = 0x000a;
const IMAGE_REL_AMD64_SECREL: u16 = 0x000b;
const IMAGE_REL_AMD64_TOKEN: u16 = 0x000d;
const IMAGE_REL_ARM64_ADDR32: u16 = 0x0001;
const IMAGE_REL_ARM64_ADDR32NB: u16 = 0x0002;
const IMAGE_REL_ARM64_SECREL: u16 = 0x0008;
const IMAGE_REL_ARM64_TOKEN: u16 = 0x000c;
const IMAGE_REL_ARM64_SECTION: u16 = 0x000d;
const IMAGE_REL_ARM64_ADDR64: u16 = 0x000e;
pub(super) const IMAGE_REL_ARM64_REL32: u16 = 0x0011;

const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_FILE_MACHINE_ARM64: u16 = 0xaa64;

const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
const IMAGE_SCN_LNK_INFO: u32 = 0x0000_0200;
const IMAGE_SCN_LNK_REMOVE: u32 = 0x0000_0800;
const IMAGE_SCN_LNK_NRELOC_OVFL: u32 = 0x0100_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const IMAGE_SYM_CLASS_EXTERNAL: u8 = 2;
const IMAGE_SYM_CLASS_STATIC: u8 = 3;
const IMAGE_SYM_DTYPE_FUNCTION_SHIFTED: u16 = 2 << 4;

const FILE_HEADER_SIZE: usize = 20;
const SECTION_HEADER_SIZE: usize = 40;
const RELOCATION_SIZE: usize = 10;
const SYMBOL_SIZE: usize = 18;

/// Byte width of the implicit addend stored in section data for a relocation type.
pub(super) fn relocation_size(arch: Arch, typ: u16) -> Option<u8> {
    match arch {
        Arch::X86_64 => match typ {
            IMAGE_REL_AMD64_SECTION => Some(16),
            IMAGE_REL_AMD64_ADDR32
            | IMAGE_REL_AMD64_ADDR32NB
            | IMAGE_REL_AMD64_REL32
            | IMAGE_REL_AMD64_REL32_1
            | IMAGE_REL_AMD64_REL32_2
            | IMAGE_REL_AMD64_REL32_3
            | IMAGE_REL_AMD64_REL32_4
            | IMAGE_REL_AMD64_REL32_5
            | IMAGE_REL_AMD64_SECREL
            | IMAGE_REL_AMD64_TOKEN => Some(32),
            IMAGE_REL_AMD64_ADDR64 => Some(64),
            _ => None,
        },
        Arch::Aarch64 => match typ {
            IMAGE_REL_ARM64_SECTION => Some(16),
            IMAGE_REL_ARM64_ADDR32
            | IMAGE_REL_ARM64_ADDR32NB
            | IMAGE_REL_ARM64_SECREL
            | IMAGE_REL_ARM64_TOKEN
            | IMAGE_REL_ARM64_REL32 => Some(32),
            IMAGE_REL_ARM64_ADDR64 => Some(64),
            _ => None,
        },
        Arch::Riscv64 => None,
    }
}

fn section_characteristics(kind: SectionKind) -> Option<u32> {
    match kind {
        SectionKind::Text => Some(IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ),
        SectionKind::Data => {
            Some(IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE)
        }
        SectionKind::UninitializedData => {
            Some(IMAGE_SCN_CNT_UNINITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE)
        }
        SectionKind::ReadOnlyData => Some(IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ),
        SectionKind::Linker => Some(IMAGE_SCN_LNK_INFO | IMAGE_SCN_LNK_REMOVE),
        SectionKind::Elf(_) => None,
    }
}

fn align_characteristics(align: u64) -> Option<u32> {
    match align {
        1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 => {
            Some((align.trailing_zeros() + 1) << 20)
        }
        _ => None,
    }
}

/// Short names are stored inline, longer ones in the string table.
#[derive(Clone, Copy)]
enum Name {
    Short([u8; 8]),
    Long(usize),
}

fn add_name<'a>(strtab: &mut StringTable<'a>, name: &'a [u8]) -> Name {
    if name.len() > 8 {
        Name::Long(strtab.add(name))
    } else {
        let mut short_name = [0; 8];
        short_name[..name.len()].copy_from_slice(name);
        Name::Short(short_name)
    }
}

/// Serializes the object as a COFF relocatable file.
pub(super) fn write(obj: &Object) -> Result<Vec<u8>, String> {
    let mut strtab = StringTable::default();
    let section_names: Vec<Name> = obj
        .sections
        .iter()
        .map(|section| add_name(&mut strtab, section.name))
        .collect();

    let mut symtab_num: u32 = 0;
    let mut symbol_names = Vec::with_capacity(obj.symbols.len());
    let mut symbol_indices = Vec::with_capacity(obj.symbols.len());
    for symbol in &obj.symbols {
        symbol_indices.push(symtab_num);
        symtab_num += 1;
        symbol_names.push(add_name(&mut strtab, &symbol.name));
    }

    let mut len = FILE_HEADER_SIZE;
    len += obj.sections.len() * SECTION_HEADER_SIZE;
    let mut data_offsets = Vec::with_capacity(obj.sections.len());
    let mut reloc_offsets = Vec::with_capacity(obj.sections.len());
    for section in &obj.sections {
        let mut data_offset = 0;
        if !section.data.is_empty() {
            len = align(len, 4);
            data_offset = len;
            len += section.data.len();
        }
        let mut reloc_offset = 0;
        let mut count = section.relocations.len();
        if count != 0 {
            if count > 0xffff {
                count += 1;
            }
            reloc_offset = len;
            len += count * RELOCATION_SIZE;
        }
        data_offsets.push(data_offset as u32);
        reloc_offsets.push(reloc_offset as u32);
    }
    let symtab_offset = len;
    len += symtab_num as usize * SYMBOL_SIZE;
    let mut strtab_data = Vec::new();
    strtab.write(4, &mut strtab_data);
    let strtab_len = strtab_data.len() + 4;
    len += strtab_len;

    let machine = match obj.arch {
        Arch::X86_64 => IMAGE_FILE_MACHINE_AMD64,
        Arch::Aarch64 => IMAGE_FILE_MACHINE_ARM64,
        Arch::Riscv64 => {
            return Err(format!(
                "unimplemented architecture {:?} with sub-architecture None",
                obj.arch
            ));
        }
    };

    let mut buffer = Vec::with_capacity(len);
    put_u16(&mut buffer, machine);
    put_u16(&mut buffer, obj.sections.len() as u16);
    put_u32(&mut buffer, 0);
    put_u32(&mut buffer, symtab_offset as u32);
    put_u32(&mut buffer, symtab_num);
    put_u16(&mut buffer, 0);
    put_u16(&mut buffer, 0);

    for (index, section) in obj.sections.iter().enumerate() {
        let Some(mut characteristics) = section_characteristics(section.kind) else {
            return Err(format!(
                "unimplemented section `{}` kind {:?}",
                section.name_str(),
                section.kind
            ));
        };
        if section.relocations.len() > 0xffff {
            characteristics |= IMAGE_SCN_LNK_NRELOC_OVFL;
        }
        let Some(align_flags) = align_characteristics(section.align) else {
            return Err(format!(
                "unimplemented section `{}` align {}",
                section.name_str(),
                section.align
            ));
        };
        characteristics |= align_flags;
        match section_names[index] {
            Name::Short(name) => buffer.extend_from_slice(&name),
            Name::Long(_) => return Err(format!("section name `{}` is too long", section.name_str())),
        }
        put_u32(&mut buffer, 0);
        put_u32(&mut buffer, 0);
        put_u32(&mut buffer, section.size as u32);
        put_u32(&mut buffer, data_offsets[index]);
        put_u32(&mut buffer, reloc_offsets[index]);
        put_u32(&mut buffer, 0);
        put_u16(&mut buffer, section.relocations.len().min(0xffff) as u16);
        put_u16(&mut buffer, 0);
        put_u32(&mut buffer, characteristics);
    }

    for section in &obj.sections {
        if !section.data.is_empty() {
            write_align(&mut buffer, 4);
            buffer.extend_from_slice(&section.data);
        }
        if !section.relocations.is_empty() {
            let count = section.relocations.len();
            if count > 0xffff {
                put_u32(&mut buffer, count as u32 + 1);
                put_u32(&mut buffer, 0);
                put_u16(&mut buffer, 0);
            }
            for reloc in &section.relocations {
                let RelocationFlags::Coff { typ } = reloc.flags else {
                    return Err("invalid relocation flags".into());
                };
                put_u32(&mut buffer, reloc.offset as u32);
                put_u32(&mut buffer, symbol_indices[reloc.symbol.0]);
                put_u16(&mut buffer, typ);
            }
        }
    }

    for (index, symbol) in obj.symbols.iter().enumerate() {
        let section_number = match symbol.section {
            SymbolSection::Undefined => 0,
            SymbolSection::Section(id) => id as u16 + 1,
        };
        let typ = if symbol.kind == SymbolKind::Text {
            IMAGE_SYM_DTYPE_FUNCTION_SHIFTED
        } else {
            0
        };
        let storage_class = match (symbol.kind, symbol.section) {
            (SymbolKind::Text | SymbolKind::Data, SymbolSection::Undefined) => IMAGE_SYM_CLASS_EXTERNAL,
            (SymbolKind::Text | SymbolKind::Data, SymbolSection::Section(_)) => match symbol.scope {
                SymbolScope::Unknown => {
                    return Err(format!(
                        "unimplemented symbol `{}` scope {:?}",
                        symbol.name_str(),
                        symbol.scope
                    ));
                }
                SymbolScope::Compilation => IMAGE_SYM_CLASS_STATIC,
                SymbolScope::Linkage => IMAGE_SYM_CLASS_EXTERNAL,
            },
            (SymbolKind::Unknown, SymbolSection::Undefined) => IMAGE_SYM_CLASS_EXTERNAL,
            (SymbolKind::Unknown | SymbolKind::Section, _) => {
                return Err(format!(
                    "unimplemented symbol `{}` kind {:?}",
                    symbol.name_str(),
                    symbol.kind
                ));
            }
        };
        match symbol_names[index] {
            Name::Short(name) => buffer.extend_from_slice(&name),
            Name::Long(id) => {
                put_u32(&mut buffer, 0);
                put_u32(&mut buffer, strtab.get_offset(id) as u32);
            }
        }
        put_u32(&mut buffer, symbol.value as u32);
        put_u16(&mut buffer, section_number);
        put_u16(&mut buffer, typ);
        buffer.push(storage_class);
        buffer.push(0);
    }

    put_u32(&mut buffer, strtab_len as u32);
    buffer.extend_from_slice(&strtab_data);
    debug_assert_eq!(len, buffer.len());
    Ok(buffer)
}

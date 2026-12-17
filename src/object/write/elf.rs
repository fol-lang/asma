use super::strtab::StringTable;
use super::{align, put_u16, put_u32, put_u64, write_align, Object, RelocationFlags, SectionKind, Symbol, SymbolKind, SymbolScope, SymbolSection};
use crate::target::Arch;

const EHDR_SIZE: usize = 64;
const SHDR_SIZE: usize = 64;
const SYM_SIZE: usize = 24;
const RELA_SIZE: usize = 24;
const ELF_ALIGN: usize = 8;

const ET_REL: u16 = 1;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const EM_RISCV: u16 = 243;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;

const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const SHF_INFO_LINK: u64 = 0x40;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;
const STV_DEFAULT: u8 = 0;
const STV_HIDDEN: u8 = 2;

/// Running file offset and section index allocator.
struct Layout {
    len: usize,
    section_num: u32,
}

impl Layout {
    fn reserve(&mut self, len: usize, align_start: usize) -> usize {
        if align_start > 1 {
            self.len = align(self.len, align_start);
        }
        let offset = self.len;
        self.len += len;
        offset
    }

    fn reserve_section_index(&mut self) -> u32 {
        if self.section_num == 0 {
            self.section_num = 1;
        }
        let index = self.section_num;
        self.section_num += 1;
        index
    }
}

struct SectionOffsets {
    index: u32,
    offset: usize,
    str_id: usize,
    reloc_offset: usize,
    reloc_str_id: Option<usize>,
}

struct SectionHeader {
    name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
}

fn put_section_header(buffer: &mut Vec<u8>, header: &SectionHeader) {
    put_u32(buffer, header.name);
    put_u32(buffer, header.sh_type);
    put_u64(buffer, header.sh_flags);
    put_u64(buffer, 0);
    put_u64(buffer, header.sh_offset);
    put_u64(buffer, header.sh_size);
    put_u32(buffer, header.sh_link);
    put_u32(buffer, header.sh_info);
    put_u64(buffer, header.sh_addralign);
    put_u64(buffer, header.sh_entsize);
}

fn symbol_flags(symbol: &Symbol) -> Option<(u8, u8)> {
    let st_type = match symbol.kind {
        SymbolKind::Text if symbol.is_undefined() => STT_NOTYPE,
        SymbolKind::Text => STT_FUNC,
        SymbolKind::Data if symbol.is_undefined() => STT_NOTYPE,
        SymbolKind::Data => STT_OBJECT,
        SymbolKind::Section => STT_SECTION,
        SymbolKind::Unknown if symbol.is_undefined() => STT_NOTYPE,
        SymbolKind::Unknown => return None,
    };
    let st_bind = if symbol.is_undefined() || !symbol.is_local() {
        STB_GLOBAL
    } else {
        STB_LOCAL
    };
    let st_other = if symbol.scope == SymbolScope::Linkage {
        STV_HIDDEN
    } else {
        STV_DEFAULT
    };
    Some(((st_bind << 4) + st_type, st_other))
}

fn section_flags(kind: SectionKind) -> u64 {
    match kind {
        SectionKind::Text => SHF_ALLOC | SHF_EXECINSTR,
        SectionKind::Data | SectionKind::UninitializedData => SHF_ALLOC | SHF_WRITE,
        SectionKind::ReadOnlyData => SHF_ALLOC,
        SectionKind::Linker | SectionKind::Elf(_) => 0,
    }
}

/// Serializes the object as a little-endian ELF64 relocatable file with RELA relocations.
pub(super) fn write(obj: &Object) -> Result<Vec<u8>, String> {
    let reloc_names: Vec<Vec<u8>> = obj
        .sections
        .iter()
        .map(|section| {
            let mut name = Vec::new();
            if !section.relocations.is_empty() {
                name.extend_from_slice(b".rela");
                name.extend_from_slice(section.name);
            }
            name
        })
        .collect();

    let mut layout = Layout { len: 0, section_num: 0 };
    let mut shstrtab = StringTable::default();
    layout.reserve(EHDR_SIZE, 1);

    let mut section_offsets = Vec::with_capacity(obj.sections.len());
    for (section, reloc_name) in obj.sections.iter().zip(reloc_names.iter()) {
        let index = layout.reserve_section_index();
        let offset = layout.reserve(section.data.len(), section.align as usize);
        let str_id = shstrtab.add(section.name);
        let mut reloc_str_id = None;
        if !section.relocations.is_empty() {
            layout.reserve_section_index();
            reloc_str_id = Some(shstrtab.add(reloc_name));
        }
        section_offsets.push(SectionOffsets {
            index,
            offset,
            str_id,
            reloc_offset: 0,
            reloc_str_id,
        });
    }

    // Local symbols precede global ones; index 0 is the null symbol.
    let mut symbol_indices = vec![0u32; obj.symbols.len()];
    let mut symtab_num: u32 = 1;
    for (index, symbol) in obj.symbols.iter().enumerate() {
        if symbol.is_local() {
            symbol_indices[index] = symtab_num;
            symtab_num += 1;
        }
    }
    let symtab_num_local = symtab_num;
    for (index, symbol) in obj.symbols.iter().enumerate() {
        if !symbol.is_local() {
            symbol_indices[index] = symtab_num;
            symtab_num += 1;
        }
    }
    let mut strtab = StringTable::default();
    let mut symbol_str_ids = vec![None; obj.symbols.len()];
    for (index, symbol) in obj.symbols.iter().enumerate() {
        if symbol.kind != SymbolKind::Section && !symbol.name.is_empty() {
            symbol_str_ids[index] = Some(strtab.add(&symbol.name));
        }
    }

    let symtab_str_id = shstrtab.add(b".symtab");
    let symtab_index = layout.reserve_section_index();
    let symtab_offset = layout.reserve(symtab_num as usize * SYM_SIZE, ELF_ALIGN);

    let strtab_str_id = shstrtab.add(b".strtab");
    let strtab_index = layout.reserve_section_index();
    let mut strtab_data = vec![0];
    strtab.write(1, &mut strtab_data);
    let strtab_offset = layout.reserve(strtab_data.len(), 1);

    for (index, section) in obj.sections.iter().enumerate() {
        let count = section.relocations.len();
        if count != 0 {
            section_offsets[index].reloc_offset = layout.reserve(count * RELA_SIZE, ELF_ALIGN);
        }
    }

    let shstrtab_str_id = shstrtab.add(b".shstrtab");
    let shstrtab_index = layout.reserve_section_index();
    let mut shstrtab_data = vec![0];
    shstrtab.write(1, &mut shstrtab_data);
    let shstrtab_offset = layout.reserve(shstrtab_data.len(), 1);
    let section_num = layout.section_num;
    let section_offset = layout.reserve(section_num as usize * SHDR_SIZE, ELF_ALIGN);

    let e_machine = match obj.arch {
        Arch::X86_64 => EM_X86_64,
        Arch::Aarch64 => EM_AARCH64,
        Arch::Riscv64 => EM_RISCV,
    };

    let mut buffer = Vec::with_capacity(layout.len);
    buffer.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    put_u16(&mut buffer, ET_REL);
    put_u16(&mut buffer, e_machine);
    put_u32(&mut buffer, 1);
    put_u64(&mut buffer, 0);
    put_u64(&mut buffer, 0);
    put_u64(&mut buffer, section_offset as u64);
    put_u32(&mut buffer, 0);
    put_u16(&mut buffer, EHDR_SIZE as u16);
    put_u16(&mut buffer, 0);
    put_u16(&mut buffer, 0);
    put_u16(&mut buffer, SHDR_SIZE as u16);
    put_u16(&mut buffer, section_num as u16);
    put_u16(&mut buffer, shstrtab_index as u16);

    for (section, offsets) in obj.sections.iter().zip(section_offsets.iter()) {
        if section.align as usize > 1 {
            write_align(&mut buffer, section.align as usize);
        }
        debug_assert_eq!(offsets.offset, buffer.len());
        buffer.extend_from_slice(&section.data);
    }

    write_align(&mut buffer, ELF_ALIGN);
    debug_assert_eq!(symtab_offset, buffer.len());
    buffer.resize(buffer.len() + SYM_SIZE, 0);
    let write_symbol = |buffer: &mut Vec<u8>, index: usize, symbol: &Symbol| -> Result<(), String> {
        let Some((st_info, st_other)) = symbol_flags(symbol) else {
            return Err(format!(
                "unimplemented symbol `{}` kind {:?}",
                symbol.name_str(),
                symbol.kind
            ));
        };
        let st_shndx = match symbol.section {
            SymbolSection::Undefined => 0,
            SymbolSection::Section(id) => section_offsets[id].index as u16,
        };
        let st_name = symbol_str_ids[index].map_or(0, |id| strtab.get_offset(id) as u32);
        put_u32(buffer, st_name);
        buffer.push(st_info);
        buffer.push(st_other);
        put_u16(buffer, st_shndx);
        put_u64(buffer, symbol.value);
        put_u64(buffer, symbol.size);
        Ok(())
    };
    for (index, symbol) in obj.symbols.iter().enumerate() {
        if symbol.is_local() {
            write_symbol(&mut buffer, index, symbol)?;
        }
    }
    for (index, symbol) in obj.symbols.iter().enumerate() {
        if !symbol.is_local() {
            write_symbol(&mut buffer, index, symbol)?;
        }
    }

    debug_assert_eq!(strtab_offset, buffer.len());
    buffer.extend_from_slice(&strtab_data);

    for (index, section) in obj.sections.iter().enumerate() {
        if !section.relocations.is_empty() {
            write_align(&mut buffer, ELF_ALIGN);
            debug_assert_eq!(section_offsets[index].reloc_offset, buffer.len());
            for reloc in &section.relocations {
                let RelocationFlags::Elf { r_type } = reloc.flags else {
                    return Err("invalid relocation flags".into());
                };
                let r_sym = symbol_indices[reloc.symbol.0];
                put_u64(&mut buffer, reloc.offset);
                put_u64(&mut buffer, (u64::from(r_sym) << 32) | u64::from(r_type));
                buffer.extend_from_slice(&reloc.addend.to_le_bytes());
            }
        }
    }

    debug_assert_eq!(shstrtab_offset, buffer.len());
    buffer.extend_from_slice(&shstrtab_data);

    write_align(&mut buffer, ELF_ALIGN);
    debug_assert_eq!(section_offset, buffer.len());
    buffer.resize(buffer.len() + SHDR_SIZE, 0);
    for (index, section) in obj.sections.iter().enumerate() {
        let sh_type = match section.kind {
            SectionKind::UninitializedData => SHT_NOBITS,
            SectionKind::Elf(sh_type) => sh_type,
            _ => SHT_PROGBITS,
        };
        put_section_header(
            &mut buffer,
            &SectionHeader {
                name: shstrtab.get_offset(section_offsets[index].str_id) as u32,
                sh_type,
                sh_flags: section.elf_sh_flags.unwrap_or_else(|| section_flags(section.kind)),
                sh_offset: section_offsets[index].offset as u64,
                sh_size: section.size,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: section.align,
                sh_entsize: 0,
            },
        );
        if let Some(reloc_str_id) = section_offsets[index].reloc_str_id {
            let count = section.relocations.len();
            put_section_header(
                &mut buffer,
                &SectionHeader {
                    name: shstrtab.get_offset(reloc_str_id) as u32,
                    sh_type: SHT_RELA,
                    sh_flags: SHF_INFO_LINK,
                    sh_offset: section_offsets[index].reloc_offset as u64,
                    sh_size: (count * RELA_SIZE) as u64,
                    sh_link: symtab_index,
                    sh_info: section_offsets[index].index,
                    sh_addralign: ELF_ALIGN as u64,
                    sh_entsize: RELA_SIZE as u64,
                },
            );
        }
    }
    put_section_header(
        &mut buffer,
        &SectionHeader {
            name: shstrtab.get_offset(symtab_str_id) as u32,
            sh_type: SHT_SYMTAB,
            sh_flags: 0,
            sh_offset: symtab_offset as u64,
            sh_size: symtab_num as u64 * SYM_SIZE as u64,
            sh_link: strtab_index,
            sh_info: symtab_num_local,
            sh_addralign: ELF_ALIGN as u64,
            sh_entsize: SYM_SIZE as u64,
        },
    );
    for (str_id, offset, size) in [
        (strtab_str_id, strtab_offset, strtab_data.len()),
        (shstrtab_str_id, shstrtab_offset, shstrtab_data.len()),
    ] {
        put_section_header(
            &mut buffer,
            &SectionHeader {
                name: shstrtab.get_offset(str_id) as u32,
                sh_type: SHT_STRTAB,
                sh_flags: 0,
                sh_offset: offset as u64,
                sh_size: size as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
            },
        );
    }

    debug_assert_eq!(layout.len, buffer.len());
    Ok(buffer)
}

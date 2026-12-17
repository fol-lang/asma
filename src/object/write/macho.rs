use super::strtab::StringTable;
use super::{align, align_u64, put_u16, put_u32, put_u64, write_align, Object, RelocationFlags, SectionKind, SymbolKind, SymbolScope, SymbolSection};
use crate::target::Arch;

pub(super) const X86_64_RELOC_SIGNED_1: u8 = 6;
pub(super) const X86_64_RELOC_SIGNED_2: u8 = 7;
pub(super) const X86_64_RELOC_SIGNED_4: u8 = 8;
pub(super) const ARM64_RELOC_BRANCH26: u8 = 2;
pub(super) const ARM64_RELOC_PAGE21: u8 = 3;
pub(super) const ARM64_RELOC_PAGEOFF12: u8 = 4;
const ARM64_RELOC_ADDEND: u8 = 10;

const MH_CIGAM_64: [u8; 4] = [0xcf, 0xfa, 0xed, 0xfe];
const MH_OBJECT: u32 = 1;
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_SUBTYPE_X86_64_ALL: u32 = 3;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x2;
const LC_DYSYMTAB: u32 = 0xb;
const VM_PROT_ALL: u32 = 0x07;

const S_ZEROFILL: u32 = 0x1;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;

const N_EXT: u8 = 0x01;
const N_SECT: u8 = 0x0e;
const N_PEXT: u8 = 0x10;

const MACH_HEADER_SIZE: usize = 32;
const SEGMENT_COMMAND_SIZE: usize = 72;
const SECTION_HEADER_SIZE: usize = 80;
const SYMTAB_COMMAND_SIZE: usize = 24;
const DYSYMTAB_COMMAND_SIZE: usize = 80;
const RELOCATION_SIZE: usize = 8;
const NLIST_SIZE: usize = 16;
const POINTER_ALIGN: usize = 8;

#[derive(Default, Clone, Copy)]
struct SectionOffsets {
    index: usize,
    offset: usize,
    address: u64,
    reloc_offset: usize,
    reloc_count: usize,
}

fn section_flags(kind: SectionKind) -> Option<u32> {
    match kind {
        SectionKind::Text => Some(S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS),
        SectionKind::Data | SectionKind::ReadOnlyData | SectionKind::Linker => Some(0),
        SectionKind::UninitializedData => Some(S_ZEROFILL),
        SectionKind::Elf(_) => None,
    }
}

fn put_relocation(buffer: &mut Vec<u8>, r_address: u32, r_symbolnum: u32, r_pcrel: bool, r_length: u8, r_extern: bool, r_type: u8) {
    put_u32(buffer, r_address);
    put_u32(
        buffer,
        r_symbolnum & 0x00ff_ffff
            | u32::from(r_pcrel) << 24
            | u32::from(r_length & 0x3) << 25
            | u32::from(r_extern) << 27
            | u32::from(r_type) << 28,
    );
}

fn name16(name: &[u8]) -> Option<[u8; 16]> {
    let mut out = [0; 16];
    out.get_mut(..name.len())?.copy_from_slice(name);
    Some(out)
}

/// Serializes the object as a little-endian 64-bit Mach-O MH_OBJECT file.
pub(super) fn write(obj: &Object) -> Result<Vec<u8>, String> {
    let mut offset = MACH_HEADER_SIZE;
    let command_offset = offset;
    let ncmds = 3u32;
    let segment_command_len = SEGMENT_COMMAND_SIZE + obj.sections.len() * SECTION_HEADER_SIZE;
    offset += segment_command_len;
    offset += SYMTAB_COMMAND_SIZE;
    offset += DYSYMTAB_COMMAND_SIZE;
    let sizeofcmds = offset - command_offset;

    // Non-zerofill sections are laid out first, followed by zerofill sections.
    let segment_file_offset = offset;
    let mut section_offsets = vec![SectionOffsets::default(); obj.sections.len()];
    let mut address = 0;
    for (index, section) in obj.sections.iter().enumerate() {
        section_offsets[index].index = 1 + index;
        if !section.kind.is_bss() {
            address = align_u64(address, section.align);
            section_offsets[index].address = address;
            section_offsets[index].offset = segment_file_offset + address as usize;
            address += section.size;
        }
    }
    let segment_file_size = address as usize;
    offset += address as usize;
    for (index, section) in obj.sections.iter().enumerate() {
        if section.kind.is_bss() {
            address = align_u64(address, section.align);
            section_offsets[index].address = address;
            address += section.size;
        }
    }

    let mut strtab = StringTable::default();
    let mut symbol_str_ids = vec![None; obj.symbols.len()];
    let mut symbol_indices = vec![0usize; obj.symbols.len()];
    let mut local_symbols = vec![];
    let mut external_symbols = vec![];
    let mut undefined_symbols = vec![];
    for (index, symbol) in obj.symbols.iter().enumerate() {
        if symbol.kind == SymbolKind::Section {
            continue;
        }
        if !symbol.name.is_empty() {
            symbol_str_ids[index] = Some(strtab.add(&symbol.name));
        }
        if symbol.is_undefined() {
            undefined_symbols.push(index);
        } else if symbol.is_local() {
            local_symbols.push(index);
        } else {
            external_symbols.push(index);
        }
    }
    external_symbols.sort_by_key(|index| &*obj.symbols[*index].name);
    undefined_symbols.sort_by_key(|index| &*obj.symbols[*index].name);

    let mut nsyms = 0;
    for index in local_symbols
        .iter()
        .copied()
        .chain(external_symbols.iter().copied())
        .chain(undefined_symbols.iter().copied())
    {
        symbol_indices[index] = nsyms;
        nsyms += 1;
    }

    for (index, section) in obj.sections.iter().enumerate() {
        let count: usize = section
            .relocations
            .iter()
            .map(|reloc| 1 + usize::from(reloc.addend != 0))
            .sum();
        if count != 0 {
            offset = align(offset, POINTER_ALIGN);
            section_offsets[index].reloc_offset = offset;
            section_offsets[index].reloc_count = count;
            offset += count * RELOCATION_SIZE;
        }
    }

    offset = align(offset, POINTER_ALIGN);
    let symtab_offset = offset;
    offset += nsyms * NLIST_SIZE;

    let strtab_offset = offset;
    let mut strtab_data = vec![0];
    strtab.write(1, &mut strtab_data);
    write_align(&mut strtab_data, POINTER_ALIGN);
    offset += strtab_data.len();

    let mut buffer = Vec::with_capacity(offset);

    let (cputype, cpusubtype) = match obj.arch {
        Arch::X86_64 => (CPU_TYPE_X86_64, CPU_SUBTYPE_X86_64_ALL),
        Arch::Aarch64 => (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64_ALL),
        Arch::Riscv64 => {
            return Err(format!(
                "unimplemented architecture {:?} with sub-architecture None",
                obj.arch
            ));
        }
    };
    buffer.extend_from_slice(&MH_CIGAM_64);
    put_u32(&mut buffer, cputype);
    put_u32(&mut buffer, cpusubtype);
    put_u32(&mut buffer, MH_OBJECT);
    put_u32(&mut buffer, ncmds);
    put_u32(&mut buffer, sizeofcmds as u32);
    put_u32(&mut buffer, 0);
    put_u32(&mut buffer, 0);

    put_u32(&mut buffer, LC_SEGMENT_64);
    put_u32(&mut buffer, segment_command_len as u32);
    buffer.extend_from_slice(&[0; 16]);
    put_u64(&mut buffer, 0);
    put_u64(&mut buffer, address);
    put_u64(&mut buffer, segment_file_offset as u64);
    put_u64(&mut buffer, segment_file_size as u64);
    put_u32(&mut buffer, VM_PROT_ALL);
    put_u32(&mut buffer, VM_PROT_ALL);
    put_u32(&mut buffer, obj.sections.len() as u32);
    put_u32(&mut buffer, 0);

    for (index, section) in obj.sections.iter().enumerate() {
        let sectname = name16(section.name)
            .ok_or_else(|| format!("section name `{}` is too long", section.name_str()))?;
        let segname = name16(section.segment).ok_or_else(|| {
            format!(
                "segment name `{}` is too long",
                std::str::from_utf8(section.segment).unwrap_or("")
            )
        })?;
        let Some(flags) = section_flags(section.kind) else {
            return Err(format!(
                "unimplemented section `{}` kind {:?}",
                section.name_str(),
                section.kind
            ));
        };
        buffer.extend_from_slice(&sectname);
        buffer.extend_from_slice(&segname);
        put_u64(&mut buffer, section_offsets[index].address);
        put_u64(&mut buffer, section.size);
        put_u32(&mut buffer, section_offsets[index].offset as u32);
        put_u32(&mut buffer, section.align.trailing_zeros());
        put_u32(&mut buffer, section_offsets[index].reloc_offset as u32);
        put_u32(&mut buffer, section_offsets[index].reloc_count as u32);
        put_u32(&mut buffer, flags);
        put_u32(&mut buffer, 0);
        put_u32(&mut buffer, 0);
        put_u32(&mut buffer, 0);
    }

    put_u32(&mut buffer, LC_SYMTAB);
    put_u32(&mut buffer, SYMTAB_COMMAND_SIZE as u32);
    put_u32(&mut buffer, symtab_offset as u32);
    put_u32(&mut buffer, nsyms as u32);
    put_u32(&mut buffer, strtab_offset as u32);
    put_u32(&mut buffer, strtab_data.len() as u32);

    let nlocal = local_symbols.len() as u32;
    let nextdef = external_symbols.len() as u32;
    put_u32(&mut buffer, LC_DYSYMTAB);
    put_u32(&mut buffer, DYSYMTAB_COMMAND_SIZE as u32);
    put_u32(&mut buffer, 0);
    put_u32(&mut buffer, nlocal);
    put_u32(&mut buffer, nlocal);
    put_u32(&mut buffer, nextdef);
    put_u32(&mut buffer, nlocal + nextdef);
    put_u32(&mut buffer, undefined_symbols.len() as u32);
    buffer.extend_from_slice(&[0; 48]);

    for (index, section) in obj.sections.iter().enumerate() {
        if !section.kind.is_bss() {
            buffer.resize(section_offsets[index].offset, 0);
            buffer.extend_from_slice(&section.data);
        }
    }
    debug_assert_eq!(segment_file_offset + segment_file_size, buffer.len());

    for (index, section) in obj.sections.iter().enumerate() {
        if section.relocations.is_empty() {
            continue;
        }
        write_align(&mut buffer, POINTER_ALIGN);
        debug_assert_eq!(section_offsets[index].reloc_offset, buffer.len());
        let write_reloc = |buffer: &mut Vec<u8>, reloc: &super::Relocation| -> Result<(), String> {
            let RelocationFlags::MachO { r_type, r_pcrel, r_length } = reloc.flags else {
                return Err("invalid relocation flags".into());
            };
            if reloc.addend != 0 {
                if obj.arch != Arch::Aarch64 {
                    return Err(format!("unimplemented relocation {reloc:?}"));
                }
                put_relocation(buffer, reloc.offset as u32, reloc.addend as u32, false, r_length, false, ARM64_RELOC_ADDEND);
            }
            let symbol = &obj.symbols[reloc.symbol.0];
            let (r_symbolnum, r_extern) = if symbol.kind == SymbolKind::Section {
                (section_offsets[symbol.section_id().unwrap_or(0)].index as u32, false)
            } else {
                (symbol_indices[reloc.symbol.0] as u32, true)
            };
            put_relocation(buffer, reloc.offset as u32, r_symbolnum, r_pcrel, r_length, r_extern, r_type);
            Ok(())
        };
        // Relocations are emitted in descending offset order when they were added ascending.
        let relocs = &section.relocations;
        let descending = match (relocs.first(), relocs.last()) {
            (Some(first), Some(last)) => first.offset < last.offset,
            _ => false,
        };
        if descending {
            for reloc in relocs.iter().rev() {
                write_reloc(&mut buffer, reloc)?;
            }
        } else {
            for reloc in relocs {
                write_reloc(&mut buffer, reloc)?;
            }
        }
    }

    write_align(&mut buffer, POINTER_ALIGN);
    debug_assert_eq!(symtab_offset, buffer.len());
    for index in local_symbols
        .iter()
        .copied()
        .chain(external_symbols.iter().copied())
        .chain(undefined_symbols.iter().copied())
    {
        let symbol = &obj.symbols[index];
        let (mut n_type, n_sect) = match symbol.section {
            SymbolSection::Undefined => (N_EXT, 0),
            SymbolSection::Section(id) => (N_SECT, id + 1),
        };
        if symbol.scope == SymbolScope::Linkage {
            n_type |= N_EXT | N_PEXT;
        }
        let n_value = match symbol.section_id() {
            Some(section) => section_offsets[section].address + symbol.value,
            None => symbol.value,
        };
        let n_strx = symbol_str_ids[index].map_or(0, |id| strtab.get_offset(id));
        put_u32(&mut buffer, n_strx as u32);
        buffer.push(n_type);
        buffer.push(n_sect as u8);
        put_u16(&mut buffer, 0);
        put_u64(&mut buffer, n_value);
    }

    debug_assert_eq!(strtab_offset, buffer.len());
    buffer.extend_from_slice(&strtab_data);
    debug_assert_eq!(offset, buffer.len());
    Ok(buffer)
}

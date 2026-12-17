//! Mach-O object files in either byte order.

use super::bytes::{array, byte, bytes_at, record, slice_at, until_nul, utf8, Endian, StrTab};
use super::{
    Architecture, Error, Relocation, RelocationFlags, RelocationTarget, Relocations, Section,
    SectionIndex, SectionKind, Symbol, SymbolIndex, SymbolKind,
};

const CPU_TYPE_X86: u32 = 7;
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const CPU_TYPE_ARM64_32: u32 = 0x0200_000c;

pub(crate) struct MachOFile<'a> {
    data: &'a [u8],
    e: Endian,
    is64: bool,
    cputype: u32,
    sections: Vec<&'a [u8]>,
    symbols: &'a [u8],
    strings: StrTab<'a>,
}

impl<'a> MachOFile<'a> {
    pub(super) fn parse(data: &'a [u8], is64: bool) -> Result<Self, Error> {
        let size = if is64 { 32 } else { 28 };
        let raw =
            bytes_at(data, 0, size).ok_or(Error("Invalid Mach-O header size or alignment"))?;
        let magic = u32::from_be_bytes(array(raw, 0));
        let (big, little) = if is64 {
            (0xfeed_facf, 0xcffa_edfe)
        } else {
            (0xfeed_face, 0xcefa_edfe)
        };
        let e = match magic {
            m if m == big => Endian::Big,
            m if m == little => Endian::Little,
            _ => return Err(Error("Unsupported Mach-O header")),
        };
        let mut file = MachOFile {
            data,
            e,
            is64,
            cputype: e.u32(raw, 4),
            sections: Vec::new(),
            symbols: &[],
            strings: StrTab::default(),
        };
        if let Some(commands) = bytes_at(data, size, u64::from(e.u32(raw, 20))) {
            file.load_commands(commands, e.u32(raw, 16))?;
        }
        Ok(file)
    }

    /// Collects section headers from segment commands and the symbol table location.
    fn load_commands(&mut self, mut commands: &'a [u8], ncmds: u32) -> Result<(), Error> {
        let e = self.e;
        let (segment_cmd, segment_size, nsects_at, section_size) = if self.is64 {
            (0x19, 72, 64, 80)
        } else {
            (0x1, 56, 48, 68)
        };
        for _ in 0..ncmds {
            let Some(header) = commands.get(..8) else {
                break;
            };
            let cmd = e.u32(header, 0);
            let cmdsize = e.u32(header, 4) as usize;
            if cmdsize < 8 {
                break;
            }
            let Some((command, rest)) = commands.split_at_checked(cmdsize) else {
                break;
            };
            commands = rest;
            if cmd == segment_cmd {
                let (segment, tail) = command
                    .split_at_checked(segment_size)
                    .ok_or(Error("Invalid Mach-O command size"))?;
                let nsects = e.u32(segment, nsects_at) as usize;
                let table = slice_at(tail, 0, nsects, section_size)
                    .ok_or(Error("Invalid Mach-O number of sections"))?;
                self.sections.extend(table.chunks_exact(section_size));
            } else if cmd == 0x2 {
                let symtab = command
                    .get(..24)
                    .ok_or(Error("Invalid Mach-O command size"))?;
                let nlist_size = if self.is64 { 16 } else { 12 };
                let symoff = u64::from(e.u32(symtab, 8));
                let nsyms = e.u32(symtab, 12) as usize;
                self.symbols = slice_at(self.data, symoff, nsyms, nlist_size)
                    .ok_or(Error("Invalid Mach-O symbol table offset or size"))?;
                let start = u64::from(e.u32(symtab, 16));
                let end = start + u64::from(e.u32(symtab, 20));
                self.strings = StrTab::new(self.data, start, end);
            }
        }
        Ok(())
    }

    pub(super) fn architecture(&self) -> Architecture {
        match self.cputype {
            12 => Architecture::Arm,
            CPU_TYPE_ARM64 => Architecture::Aarch64,
            CPU_TYPE_ARM64_32 => Architecture::Aarch64_Ilp32,
            CPU_TYPE_X86 => Architecture::I386,
            CPU_TYPE_X86_64 => Architecture::X86_64,
            8 => Architecture::Mips,
            18 => Architecture::PowerPc,
            0x0100_0012 => Architecture::PowerPc64,
            _ => Architecture::Unknown,
        }
    }

    pub(super) fn section_count(&self) -> usize {
        self.sections.len()
    }

    fn header(&self, index: usize) -> Option<&'a [u8]> {
        self.sections.get(index.checked_sub(1)?).copied()
    }

    pub(super) fn section(&self, index: usize) -> Option<Section<'_, 'a>> {
        let raw = self.header(index)?;
        let e = self.e;
        let (addr, size, rest) = if self.is64 {
            (e.u64(raw, 32), e.u64(raw, 40), 48)
        } else {
            (u64::from(e.u32(raw, 32)), u64::from(e.u32(raw, 36)), 40)
        };
        let offset = u64::from(e.u32(raw, rest));
        let reloff = u64::from(e.u32(raw, rest + 8));
        let nreloc = e.u32(raw, rest + 12) as usize;
        let flags = e.u32(raw, rest + 16);
        let data = if matches!(flags & 0xff, 0x1 | 0xc | 0x12) {
            Some(&[][..])
        } else {
            bytes_at(self.data, offset, size)
        };
        let table = slice_at(self.data, reloff, nreloc, 8).unwrap_or(&[]);
        Some(Section {
            index: SectionIndex(index),
            kind: section_kind(raw),
            name: utf8(until_nul(raw.get(..16).unwrap_or(&[]))),
            address: addr,
            data,
            relocations: Relocations::MachO(Relocs {
                table,
                next: 0,
                e,
                cputype: self.cputype,
            }),
        })
    }

    pub(super) fn section_name(&self, index: usize) -> Option<&'a str> {
        utf8(until_nul(self.header(index)?.get(..16).unwrap_or(&[])))
    }

    pub(super) fn symbol(&self, index: usize) -> Option<Symbol<'a>> {
        let raw = record(self.symbols, index, if self.is64 { 16 } else { 12 })?;
        let n_type = byte(raw, 4);
        if n_type & 0xe0 != 0 {
            return None;
        }
        let n_sect = byte(raw, 5);
        let section = (n_type & 0x0e == 0x0e && n_sect != 0).then_some(usize::from(n_sect));
        let in_text = section.and_then(|i| self.header(i)).is_some_and(is_text);
        let address = if self.is64 {
            self.e.u64(raw, 8)
        } else {
            u64::from(self.e.u32(raw, 8))
        };
        Some(Symbol {
            name: self.strings.get(self.e.u32(raw, 0)).and_then(utf8),
            section: section.map(SectionIndex),
            address,
            size: 0,
            kind: if in_text {
                SymbolKind::Text
            } else {
                SymbolKind::Other
            },
            global: n_type & 0x0e == 0 || n_type & 0x01 != 0,
        })
    }

    pub(super) fn next_symbol(&self, next: &mut usize) -> Option<Symbol<'a>> {
        loop {
            record(self.symbols, *next, if self.is64 { 16 } else { 12 })?;
            let index = *next;
            *next += 1;
            if let Some(symbol) = self.symbol(index) {
                return Some(symbol);
            }
        }
    }
}

fn is_text(raw: &[u8]) -> bool {
    raw.get(..7) == Some(b"__text\0") && raw.get(16..23) == Some(b"__TEXT\0")
}

fn section_kind(raw: &[u8]) -> SectionKind {
    let sectname = until_nul(raw.get(..16).unwrap_or(&[]));
    let segname = until_nul(raw.get(16..32).unwrap_or(&[]));
    match (segname, sectname) {
        (b"__TEXT", b"__text") => SectionKind::Text,
        (b"__TEXT", b"__cstring") => SectionKind::ReadOnlyString,
        (
            b"__TEXT",
            b"__const" | b"__literal4" | b"__literal8" | b"__literal16" | b"__eh_frame"
            | b"__gcc_except_tab",
        ) => SectionKind::ReadOnlyData,
        (b"__DATA", b"__data") => SectionKind::Data,
        (b"__DATA", b"__const") => SectionKind::ReadOnlyData,
        (b"__DATA", b"__bss") => SectionKind::UninitializedData,
        _ => SectionKind::Other,
    }
}

/// Iterates one section's relocation entries, folding ARM64 addend pairs.
#[derive(Clone)]
pub(crate) struct Relocs<'a> {
    table: &'a [u8],
    next: usize,
    e: Endian,
    cputype: u32,
}

impl Iterator for Relocs<'_> {
    type Item = (u64, Relocation);

    fn next(&mut self) -> Option<Self::Item> {
        let e = self.e;
        let mut paired_addend = 0i64;
        loop {
            let raw = record(self.table, self.next, 8)?;
            self.next += 1;
            let word0 = e.u32(raw, 0);
            let word1 = e.u32(raw, 4);
            if self.cputype != CPU_TYPE_X86_64 && word0 & 0x8000_0000 != 0 {
                continue;
            }
            let (symbolnum, pcrel, length, external, r_type) = match e {
                Endian::Little => (
                    word1 & 0x00ff_ffff,
                    (word1 >> 24) & 1 != 0,
                    (word1 >> 25) & 3,
                    (word1 >> 27) & 1 != 0,
                    word1 >> 28,
                ),
                Endian::Big => (
                    word1 >> 8,
                    (word1 >> 7) & 1 != 0,
                    (word1 >> 5) & 3,
                    (word1 >> 4) & 1 != 0,
                    word1 & 0xf,
                ),
            };
            if matches!(self.cputype, CPU_TYPE_ARM64 | CPU_TYPE_ARM64_32) && r_type == 10 {
                paired_addend = i64::from(symbolnum).wrapping_shl(40).wrapping_shr(40);
                continue;
            }
            let target = if external {
                RelocationTarget::Symbol(SymbolIndex(symbolnum as usize))
            } else {
                RelocationTarget::Section(SectionIndex(symbolnum as usize))
            };
            let mut addend = paired_addend;
            if pcrel && matches!(self.cputype, CPU_TYPE_X86 | CPU_TYPE_X86_64) {
                addend -= 1 << length;
                if self.cputype == CPU_TYPE_X86_64 {
                    addend -= match r_type {
                        6 => 1,
                        7 => 2,
                        8 => 4,
                        _ => 0,
                    };
                }
            }
            let reloc = Relocation {
                target,
                addend,
                flags: RelocationFlags::Other,
            };
            return Some((u64::from(word0), reloc));
        }
    }
}

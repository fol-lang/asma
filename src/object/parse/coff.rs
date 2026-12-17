//! COFF, COFF bigobj, and PE32/PE32+ files.

use super::bytes::{byte, bytes_at, record, slice_at, until_nul, utf8, Endian, StrTab};
use super::{
    Architecture, Error, Relocation, RelocationFlags, RelocationTarget, Relocations, Section,
    SectionIndex, SectionKind, Symbol, SymbolIndex, SymbolKind,
};

const LE: Endian = Endian::Little;

pub(super) const PE32_MAGIC: u16 = 0x10b;
pub(super) const PE64_MAGIC: u16 = 0x20b;

const BIGOBJ_CLASS_ID: [u8; 16] = [
    0xc7, 0xa1, 0xba, 0xd1, 0xee, 0xba, 0xa9, 0x4b, 0xaf, 0x20, 0xfa, 0xf6, 0x6a, 0xa4, 0xdc, 0xb8,
];

const MACHINE_ARMNT: u16 = 0x01c4;
const MACHINE_ARM64: u16 = 0xaa64;
const MACHINE_ARM64EC: u16 = 0xa641;
const MACHINE_I386: u16 = 0x014c;
const MACHINE_AMD64: u16 = 0x8664;

const CLASS_EXTERNAL: u8 = 0x02;
const CLASS_STATIC: u8 = 0x03;
const CLASS_LABEL: u8 = 0x06;
const CLASS_FILE: u8 = 0x67;
const CLASS_WEAK_EXTERNAL: u8 = 0x69;

/// Reads the optional header magic of an MS-DOS stub executable.
pub(super) fn optional_header_magic(data: &[u8]) -> Option<u16> {
    let dos = bytes_at(data, 0, 64)?;
    if LE.u16(dos, 0) != 0x5a4d {
        return None;
    }
    let nt = bytes_at(data, u64::from(LE.u32(dos, 60)), 120)?;
    if LE.u32(nt, 0) != 0x4550 {
        return None;
    }
    Some(LE.u16(nt, 24))
}

/// Reports whether an anonymous object header carries the bigobj class id.
pub(super) fn is_bigobj(data: &[u8]) -> bool {
    bytes_at(data, 0, 32).is_some_and(|header| header.get(12..28) == Some(&BIGOBJ_CLASS_ID[..]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Coff,
    Big,
    Pe,
}

pub(crate) struct CoffFile<'a> {
    data: &'a [u8],
    kind: Kind,
    machine: u16,
    sections: &'a [u8],
    symbols: &'a [u8],
    strings: StrTab<'a>,
    image_base: u64,
}

impl<'a> CoffFile<'a> {
    pub(super) fn parse_coff(data: &'a [u8]) -> Result<Self, Error> {
        let header =
            bytes_at(data, 0, 20).ok_or(Error("Invalid COFF file header size or alignment"))?;
        let offset = 20 + u64::from(LE.u16(header, 16));
        let sections = section_table(data, offset, usize::from(LE.u16(header, 2)))?;
        let (symbols, strings) = symbol_table(data, LE.u32(header, 8), LE.u32(header, 12), 18)?;
        Ok(CoffFile {
            data,
            kind: Kind::Coff,
            machine: LE.u16(header, 0),
            sections,
            symbols,
            strings,
            image_base: 0,
        })
    }

    pub(super) fn parse_bigobj(data: &'a [u8]) -> Result<Self, Error> {
        let header = bytes_at(data, 0, 56)
            .ok_or(Error("Invalid COFF bigobj file header size or alignment"))?;
        if LE.u16(header, 0) != 0
            || LE.u16(header, 2) != 0xffff
            || LE.u16(header, 4) < 2
            || header.get(12..28) != Some(&BIGOBJ_CLASS_ID[..])
        {
            return Err(Error("Invalid COFF bigobj header values"));
        }
        let sections = section_table(data, 56, LE.u32(header, 44) as usize)?;
        let (symbols, strings) = symbol_table(data, LE.u32(header, 48), LE.u32(header, 52), 20)?;
        Ok(CoffFile {
            data,
            kind: Kind::Big,
            machine: LE.u16(header, 6),
            sections,
            symbols,
            strings,
            image_base: 0,
        })
    }

    pub(super) fn parse_pe(data: &'a [u8], is64: bool) -> Result<Self, Error> {
        let dos = bytes_at(data, 0, 64).ok_or(Error("Invalid DOS header size or alignment"))?;
        if LE.u16(dos, 0) != 0x5a4d {
            return Err(Error("Invalid DOS magic"));
        }
        let (nt_size, magic, rva_at, opt_header) = if is64 {
            (136, PE64_MAGIC, 132, 112)
        } else {
            (120, PE32_MAGIC, 116, 96)
        };
        let mut offset = u64::from(LE.u32(dos, 60));
        let nt = bytes_at(data, offset, nt_size).ok_or(Error("Invalid PE headers offset or size"))?;
        offset += nt_size;
        if LE.u32(nt, 0) != 0x4550 {
            return Err(Error("Invalid PE magic"));
        }
        if LE.u16(nt, 24) != magic {
            return Err(Error("Invalid PE optional header magic"));
        }
        let optional_size = u64::from(LE.u16(nt, 20))
            .checked_sub(opt_header)
            .ok_or(Error("PE optional header size is too small"))?;
        let optional = bytes_at(data, offset, optional_size)
            .ok_or(Error("Invalid PE optional header size"))?;
        offset = offset.wrapping_add(optional_size);
        slice_at(optional, 0, LE.u32(nt, rva_at) as usize, 8)
            .ok_or(Error("Invalid PE number of RVA and sizes"))?;
        let sections = section_table(data, offset, usize::from(LE.u16(nt, 6)))?;
        let (symbols, strings) = symbol_table(data, LE.u32(nt, 12), LE.u32(nt, 16), 18)
            .unwrap_or((&[], StrTab::default()));
        let image_base = if is64 {
            LE.u64(nt, 48)
        } else {
            u64::from(LE.u32(nt, 52))
        };
        Ok(CoffFile {
            data,
            kind: Kind::Pe,
            machine: LE.u16(nt, 4),
            sections,
            symbols,
            strings,
            image_base,
        })
    }

    pub(super) fn is_pe(&self) -> bool {
        self.kind == Kind::Pe
    }

    pub(super) fn architecture(&self) -> Architecture {
        match self.machine {
            MACHINE_ARMNT => Architecture::Arm,
            MACHINE_ARM64 | MACHINE_ARM64EC => Architecture::Aarch64,
            MACHINE_I386 => Architecture::I386,
            MACHINE_AMD64 => Architecture::X86_64,
            0x01f0..=0x01f2 if !self.is_pe() => Architecture::PowerPc,
            _ => Architecture::Unknown,
        }
    }

    pub(super) fn section_count(&self) -> usize {
        self.sections.len() / 40
    }

    fn header(&self, index: usize) -> Option<&'a [u8]> {
        record(self.sections, index.checked_sub(1)?, 40)
    }

    pub(super) fn section(&self, index: usize) -> Option<Section<'_, 'a>> {
        let raw = self.header(index)?;
        let characteristics = LE.u32(raw, 36);
        let virtual_address = u64::from(LE.u32(raw, 12));
        let pointer = u64::from(LE.u32(raw, 20));
        let raw_size = LE.u32(raw, 16);
        let (address, data, table) = if self.is_pe() {
            let size = LE.u32(raw, 8).min(raw_size);
            let address = virtual_address.wrapping_add(self.image_base);
            (address, bytes_at(self.data, pointer, u64::from(size)), &[][..])
        } else if characteristics & 0x80 != 0 {
            (virtual_address, Some(&[][..]), self.relocation_table(raw))
        } else {
            let data = bytes_at(self.data, pointer, u64::from(raw_size));
            (virtual_address, data, self.relocation_table(raw))
        };
        Some(Section {
            index: SectionIndex(index),
            kind: section_kind(characteristics),
            name: self.section_name(raw).and_then(utf8),
            address,
            data,
            relocations: Relocations::Coff(Relocs {
                table,
                next: 0,
                machine: self.machine,
            }),
        })
    }

    pub(super) fn section_name_by_index(&self, index: usize) -> Option<&'a str> {
        self.section_name(self.header(index)?).and_then(utf8)
    }

    /// Resolves an inline, `/decimal`, or `//base64` section name.
    fn section_name(&self, raw: &'a [u8]) -> Option<&'a [u8]> {
        let name = raw.get(..8)?;
        if byte(name, 0) != b'/' {
            return Some(until_nul(name));
        }
        let offset = if byte(name, 1) == b'/' {
            let mut offset = 0u64;
            for &b in name.get(2..)? {
                let digit = match b {
                    b'A'..=b'Z' => b - b'A',
                    b'a'..=b'z' => b - b'a' + 26,
                    b'0'..=b'9' => b - b'0' + 52,
                    b'+' => 62,
                    b'/' => 63,
                    _ => return None,
                };
                offset = offset * 64 + u64::from(digit);
            }
            u32::try_from(offset).ok()?
        } else {
            let mut offset = 0u32;
            for &b in name.get(1..)? {
                match b {
                    b'0'..=b'9' => offset = offset * 10 + u32::from(b - b'0'),
                    0 => break,
                    _ => return None,
                }
            }
            offset
        };
        self.strings.get(offset)
    }

    /// Locates the relocation records, following the extended count when present.
    fn relocation_table(&self, raw: &[u8]) -> &'a [u8] {
        let mut pointer = u64::from(LE.u32(raw, 24));
        let mut number = usize::from(LE.u16(raw, 32));
        if number == 0xffff && LE.u32(raw, 36) & 0x0100_0000 != 0 {
            let Some(first) = bytes_at(self.data, pointer, 10) else {
                return &[];
            };
            number = LE.u32(first, 0) as usize;
            if number == 0 {
                return &[];
            }
            pointer += 10;
            number -= 1;
        }
        slice_at(self.data, pointer, number, 10).unwrap_or(&[])
    }

    fn sym_size(&self) -> usize {
        if self.kind == Kind::Big {
            20
        } else {
            18
        }
    }

    pub(super) fn symbol(&self, index: usize) -> Option<Symbol<'a>> {
        self.decode(index).map(|(symbol, _)| symbol)
    }

    pub(super) fn next_symbol(&self, next: &mut usize) -> Option<Symbol<'a>> {
        let (symbol, naux) = self.decode(*next)?;
        *next += 1 + usize::from(naux);
        Some(symbol)
    }

    /// Decodes one symbol record and returns it with its auxiliary record count.
    fn decode(&self, index: usize) -> Option<(Symbol<'a>, u8)> {
        let size = self.sym_size();
        let raw = record(self.symbols, index, size)?;
        let value = LE.u32(raw, 8);
        let (section_number, typ, class, naux) = if self.kind == Kind::Big {
            (LE.i32(raw, 12), LE.u16(raw, 16), byte(raw, 18), byte(raw, 19))
        } else {
            let number = LE.u16(raw, 12);
            let number = if number >= 0xfeff {
                i32::from(number as i16)
            } else {
                i32::from(number)
            };
            (number, LE.u16(raw, 14), byte(raw, 16), byte(raw, 17))
        };
        let name = if naux > 0 && class == CLASS_FILE {
            let start = index.checked_add(1)?;
            let end = start.checked_add(usize::from(naux))?;
            let range = start.checked_mul(size)?..end.checked_mul(size)?;
            self.symbols.get(range).map(until_nul)
        } else if byte(raw, 0) == 0 {
            self.strings.get(LE.u32(raw, 4))
        } else {
            Some(until_nul(raw.get(..8).unwrap_or(&[])))
        };
        let derived = (typ & 0x30) >> 4;
        let has_aux_section = naux > 0 && class == CLASS_STATIC && typ == 0;
        let has_aux_function =
            naux > 0 && derived == 2 && matches!(class, CLASS_EXTERNAL | CLASS_STATIC);
        let section = usize::try_from(section_number).ok().filter(|&n| n > 0);
        let address = match class {
            CLASS_STATIC | CLASS_WEAK_EXTERNAL | CLASS_LABEL | CLASS_EXTERNAL => section
                .and_then(|n| self.header(n))
                .map(|header| {
                    let va = u64::from(LE.u32(header, 12));
                    self.image_base.wrapping_add(va).wrapping_add(u64::from(value))
                })
                .unwrap_or(0),
            _ => 0,
        };
        let aux = |offset: usize| {
            let aux = record(self.symbols, index.checked_add(1)?, size)?;
            Some(u64::from(LE.u32(aux, offset)))
        };
        let size = match class {
            CLASS_STATIC if has_aux_section => aux(0).unwrap_or(0),
            CLASS_EXTERNAL if section_number == 0 => u64::from(value),
            CLASS_EXTERNAL if has_aux_function => aux(4).unwrap_or(0),
            _ => 0,
        };
        let text = derived == 2
            && match class {
                CLASS_STATIC => !has_aux_section,
                CLASS_EXTERNAL | CLASS_WEAK_EXTERNAL => true,
                _ => false,
            };
        let symbol = Symbol {
            name: name.and_then(utf8),
            section: section.map(SectionIndex),
            address,
            size,
            kind: if text {
                SymbolKind::Text
            } else {
                SymbolKind::Other
            },
            global: matches!(class, CLASS_EXTERNAL | CLASS_WEAK_EXTERNAL),
        };
        Some((symbol, naux))
    }
}

fn section_table(data: &[u8], offset: u64, count: usize) -> Result<&[u8], Error> {
    slice_at(data, offset, count, 40).ok_or(Error("Invalid COFF/PE section headers"))
}

/// Reads the symbol records and the length-prefixed string table that follows them.
fn symbol_table(
    data: &[u8],
    pointer: u32,
    count: u32,
    size: usize,
) -> Result<(&[u8], StrTab<'_>), Error> {
    if pointer == 0 {
        return Ok((&[], StrTab::default()));
    }
    let pointer = u64::from(pointer);
    let symbols = slice_at(data, pointer, count as usize, size)
        .ok_or(Error("Invalid COFF symbol table offset or size"))?;
    let offset = pointer.wrapping_add(symbols.len() as u64);
    let length = bytes_at(data, offset, 4)
        .map(|raw| LE.u32(raw, 0))
        .ok_or(Error("Missing COFF string table"))?;
    let end = offset
        .checked_add(u64::from(length))
        .ok_or(Error("Invalid COFF string table length"))?;
    Ok((symbols, StrTab::new(data, offset, end)))
}

fn section_kind(characteristics: u32) -> SectionKind {
    if characteristics & (0x20 | 0x2000_0000) != 0 {
        SectionKind::Text
    } else if characteristics & 0x40 != 0 {
        if characteristics & 0x0200_0000 != 0 {
            SectionKind::Other
        } else if characteristics & 0x8000_0000 != 0 {
            SectionKind::Data
        } else {
            SectionKind::ReadOnlyData
        }
    } else if characteristics & 0x80 != 0 {
        SectionKind::UninitializedData
    } else {
        SectionKind::Other
    }
}

/// Iterates the fixed-size relocation records of one COFF section.
#[derive(Clone)]
pub(crate) struct Relocs<'a> {
    table: &'a [u8],
    next: usize,
    machine: u16,
}

impl Iterator for Relocs<'_> {
    type Item = (u64, Relocation);

    fn next(&mut self) -> Option<Self::Item> {
        let raw = record(self.table, self.next, 10)?;
        self.next += 1;
        let typ = LE.u16(raw, 8);
        let addend = match (self.machine, typ) {
            (MACHINE_ARMNT, 0x0a) => -4,
            (MACHINE_ARM64 | MACHINE_ARM64EC, 0x11) => -4,
            (MACHINE_I386, 0x14) => -4,
            (MACHINE_AMD64, 4..=9) => -i64::from(typ),
            _ => 0,
        };
        let reloc = Relocation {
            target: RelocationTarget::Symbol(SymbolIndex(LE.u32(raw, 4) as usize)),
            addend,
            flags: RelocationFlags::Other,
        };
        Some((u64::from(LE.u32(raw, 0)), reloc))
    }
}

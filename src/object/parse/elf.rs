//! ELF32 and ELF64 object files in either byte order.

use super::bytes::{byte, bytes_at, record, slice_at, utf8, Cursor, Endian, StrTab};
use super::{
    Architecture, Error, Relocation, RelocationFlags, RelocationTarget, Relocations, Section,
    SectionIndex, SectionKind, Symbol, SymbolIndex, SymbolKind,
};

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHT_DYNSYM: u32 = 11;
const SHT_SYMTAB_SHNDX: u32 = 18;
const SHT_CREL: u32 = 0x4000_0014;

const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 1 << 1;
const SHF_EXECINSTR: u64 = 1 << 2;
const SHF_STRINGS: u64 = 1 << 5;
const SHF_TLS: u64 = 1 << 10;

const EM_MIPS: u16 = 8;

/// One section header with every field widened to its 64-bit form.
#[derive(Debug, Clone, Copy)]
struct Shdr {
    name: u32,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
}

impl Shdr {
    fn decode(raw: &[u8], e: Endian, is64: bool) -> Self {
        if is64 {
            Shdr {
                name: e.u32(raw, 0),
                kind: e.u32(raw, 4),
                flags: e.u64(raw, 8),
                addr: e.u64(raw, 16),
                offset: e.u64(raw, 24),
                size: e.u64(raw, 32),
                link: e.u32(raw, 40),
                info: e.u32(raw, 44),
            }
        } else {
            Shdr {
                name: e.u32(raw, 0),
                kind: e.u32(raw, 4),
                flags: u64::from(e.u32(raw, 8)),
                addr: u64::from(e.u32(raw, 12)),
                offset: u64::from(e.u32(raw, 16)),
                size: u64::from(e.u32(raw, 20)),
                link: e.u32(raw, 24),
                info: e.u32(raw, 28),
            }
        }
    }

    fn data<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        if self.kind == SHT_NOBITS {
            Some(&[])
        } else {
            bytes_at(data, self.offset, self.size)
        }
    }
}

/// The ELF file header fields that locate the remaining tables.
struct Header<'a> {
    raw: &'a [u8],
    e: Endian,
    is64: bool,
}

impl Header<'_> {
    fn field(&self, off32: usize, off64: usize) -> u64 {
        if self.is64 {
            self.e.u64(self.raw, off64)
        } else {
            u64::from(self.e.u32(self.raw, off32))
        }
    }

    fn half(&self, off32: usize, off64: usize) -> u16 {
        self.e.u16(self.raw, if self.is64 { off64 } else { off32 })
    }

    fn shdr_size(&self) -> usize {
        if self.is64 {
            64
        } else {
            40
        }
    }

    fn section_0(&self, data: &[u8]) -> Result<Option<Shdr>, Error> {
        let shoff = self.field(32, 40);
        if shoff == 0 {
            return Ok(None);
        }
        if usize::from(self.half(46, 58)) != self.shdr_size() {
            return Err(Error("Invalid ELF section header entry size"));
        }
        bytes_at(data, shoff, self.shdr_size() as u64)
            .map(|raw| Some(Shdr::decode(raw, self.e, self.is64)))
            .ok_or(Error("Invalid ELF section header offset or size"))
    }

    fn check_program_headers(&self, data: &[u8]) -> Result<(), Error> {
        let phoff = self.field(28, 32);
        if phoff == 0 {
            return Ok(());
        }
        let e_phnum = self.half(44, 56);
        let phnum = if e_phnum < 0xffff {
            usize::from(e_phnum)
        } else if let Some(section_0) = self.section_0(data)? {
            section_0.info as usize
        } else {
            return Err(Error("Missing ELF section headers for e_phnum overflow"));
        };
        if phnum == 0 {
            return Ok(());
        }
        let phentsize = if self.is64 { 56 } else { 32 };
        if usize::from(self.half(42, 54)) != phentsize {
            return Err(Error("Invalid ELF program header entry size"));
        }
        slice_at(data, phoff, phnum, phentsize)
            .map(|_| ())
            .ok_or(Error("Invalid ELF program header size or alignment"))
    }

    fn section_headers<'a>(&self, data: &'a [u8]) -> Result<&'a [u8], Error> {
        let shoff = self.field(32, 40);
        if shoff == 0 {
            return Ok(&[]);
        }
        let e_shnum = self.half(48, 60);
        let shnum = if e_shnum > 0 {
            usize::from(e_shnum)
        } else if let Some(section_0) = self.section_0(data)? {
            usize::try_from(section_0.size).map_err(|_| Error("Invalid ELF extended e_shnum"))?
        } else {
            0
        };
        if shnum == 0 {
            return Ok(&[]);
        }
        if usize::from(self.half(46, 58)) != self.shdr_size() {
            return Err(Error("Invalid ELF section header entry size"));
        }
        slice_at(data, shoff, shnum, self.shdr_size())
            .ok_or(Error("Invalid ELF section header offset/size/alignment"))
    }

    fn shstrndx(&self, data: &[u8]) -> Result<u32, Error> {
        let e_shstrndx = self.half(50, 62);
        let index = if e_shstrndx != 0xffff {
            u32::from(e_shstrndx)
        } else if let Some(section_0) = self.section_0(data)? {
            section_0.link
        } else {
            return Err(Error("Missing ELF section headers for e_shstrndx overflow"));
        };
        if index == 0 {
            return Err(Error("Missing ELF e_shstrndx"));
        }
        Ok(index)
    }
}

/// A symbol table section with its string table and extended indices.
#[derive(Default)]
struct SymTab<'a> {
    section: usize,
    symbols: &'a [u8],
    strings: StrTab<'a>,
    shndx: &'a [u8],
}

pub(crate) struct ElfFile<'a> {
    data: &'a [u8],
    e: Endian,
    is64: bool,
    machine: u16,
    flags: u32,
    mips64el: bool,
    sections: &'a [u8],
    shnum: usize,
    shstrtab: StrTab<'a>,
    symtab: SymTab<'a>,
    relocs: Vec<usize>,
}

impl<'a> ElfFile<'a> {
    pub(super) fn parse(data: &'a [u8], is64: bool) -> Result<Self, Error> {
        let size = if is64 { 64 } else { 52 };
        let raw = bytes_at(data, 0, size).ok_or(Error("Invalid ELF header size or alignment"))?;
        let class = if is64 { 2 } else { 1 };
        let encoding = byte(raw, 5);
        if raw.get(..4) != Some(b"\x7fELF".as_slice())
            || byte(raw, 4) != class
            || !matches!(encoding, 1 | 2)
            || byte(raw, 6) != 1
        {
            return Err(Error("Unsupported ELF header"));
        }
        let e = if encoding == 2 {
            Endian::Big
        } else {
            Endian::Little
        };
        let header = Header { raw, e, is64 };
        header.check_program_headers(data)?;
        let sections = header.section_headers(data)?;
        let shnum = sections.len() / header.shdr_size();
        let mut file = ElfFile {
            data,
            e,
            is64,
            machine: e.u16(raw, 18),
            flags: e.u32(raw, if is64 { 48 } else { 36 }),
            mips64el: is64 && e == Endian::Little && e.u16(raw, 18) == EM_MIPS,
            sections,
            shnum,
            shstrtab: StrTab::default(),
            symtab: SymTab::default(),
            relocs: Vec::new(),
        };
        if shnum != 0 {
            let index = header.shstrndx(data)?;
            let shstrtab = file
                .shdr(index as usize)
                .ok_or(Error("Invalid ELF e_shstrndx"))?;
            if shstrtab.kind != SHT_NOBITS {
                let end = shstrtab
                    .offset
                    .checked_add(shstrtab.size)
                    .ok_or(Error("Invalid ELF shstrtab size"))?;
                file.shstrtab = StrTab::new(data, shstrtab.offset, end);
            }
        }
        file.symtab = file.symbol_table(SHT_SYMTAB)?;
        file.symbol_table(SHT_DYNSYM)?;
        file.relocs = file.relocation_chains()?;
        Ok(file)
    }

    fn shdr(&self, index: usize) -> Option<Shdr> {
        let raw = record(self.sections, index, self.shdr_size())?;
        Some(Shdr::decode(raw, self.e, self.is64))
    }

    fn headers(&self) -> std::slice::ChunksExact<'a, u8> {
        self.sections.chunks_exact(self.shdr_size())
    }

    fn is_relocation(&self, raw: &[u8]) -> bool {
        matches!(self.e.u32(raw, 4), SHT_REL | SHT_RELA | SHT_CREL)
    }

    fn shdr_size(&self) -> usize {
        if self.is64 {
            64
        } else {
            40
        }
    }

    fn sym_size(&self) -> usize {
        if self.is64 {
            24
        } else {
            16
        }
    }

    /// Locates the first section of `sh_type` and validates its linked tables.
    fn symbol_table(&self, sh_type: u32) -> Result<SymTab<'a>, Error> {
        let Some((section, raw)) = self
            .headers()
            .enumerate()
            .find(|(_, raw)| self.e.u32(raw, 4) == sh_type)
        else {
            return Ok(SymTab::default());
        };
        let shdr = Shdr::decode(raw, self.e, self.is64);
        let symbols = shdr
            .data(self.data)
            .filter(|d| d.len() % self.sym_size() == 0)
            .ok_or(Error("Invalid ELF symbol table data"))?;
        let link = shdr.link as usize;
        let strings = if link == 0 {
            StrTab::default()
        } else {
            let strtab = self
                .shdr(link)
                .ok_or(Error("Invalid ELF section index"))?;
            if strtab.kind != SHT_STRTAB {
                return Err(Error("Invalid ELF string section type"));
            }
            let end = strtab
                .offset
                .checked_add(strtab.size)
                .ok_or(Error("Invalid ELF string section offset or size"))?;
            StrTab::new(self.data, strtab.offset, end)
        };
        let mut shndx: &[u8] = &[];
        for raw in self.headers() {
            if self.e.u32(raw, 4) != SHT_SYMTAB_SHNDX {
                continue;
            }
            let s = Shdr::decode(raw, self.e, self.is64);
            if s.link as usize == section {
                shndx = s
                    .data(self.data)
                    .filter(|d| d.len() % 4 == 0)
                    .ok_or(Error("Invalid ELF symtab_shndx data"))?;
            }
        }
        Ok(SymTab {
            section,
            symbols,
            strings,
            shndx,
        })
    }

    /// Links each section to its relocation sections as a chain of indices.
    fn relocation_chains(&self) -> Result<Vec<usize>, Error> {
        let mut chains = vec![0; self.shnum];
        for (index, raw) in self.headers().enumerate().rev() {
            if !self.is_relocation(raw) {
                continue;
            }
            let shdr = Shdr::decode(raw, self.e, self.is64);
            if shdr.link as usize != self.symtab.section {
                continue;
            }
            let info = shdr.info as usize;
            if info == 0 {
                continue;
            }
            if info >= chains.len() {
                return Err(Error("Invalid ELF sh_info for relocation section"));
            }
            if record(self.sections, info, self.shdr_size()).is_some_and(|raw| self.is_relocation(raw)) {
                return Err(Error("Unsupported ELF sh_info for relocation section"));
            }
            let next = chains.get(info).copied().unwrap_or(0);
            if let Some(slot) = chains.get_mut(info) {
                *slot = index;
            }
            if let Some(slot) = chains.get_mut(index) {
                *slot = next;
            }
        }
        Ok(chains)
    }

    pub(super) fn architecture(&self) -> Architecture {
        use Architecture as A;
        match (self.machine, self.is64) {
            (183, true) => A::Aarch64,
            (183, false) => A::Aarch64_Ilp32,
            (0x9026, true) => A::Alpha,
            (40, _) => A::Arm,
            (83, _) => A::Avr,
            (247, _) => A::Bpf,
            (252, _) => A::Csky,
            (175, false) => A::E2K32,
            (175, true) => A::E2K64,
            (3, _) => A::I386,
            (62, false) => A::X86_64_X32,
            (62, true) => A::X86_64,
            (164, _) => A::Hexagon,
            (258, false) => A::LoongArch32,
            (258, true) => A::LoongArch64,
            (4, false) => A::M68k,
            (EM_MIPS, false) if self.flags & 0x20 != 0 => A::Mips64_N32,
            (EM_MIPS, false) => A::Mips,
            (EM_MIPS, true) => A::Mips64,
            (105, _) => A::Msp430,
            (15, _) => A::Hppa,
            (20, _) => A::PowerPc,
            (21, _) => A::PowerPc64,
            (243, false) => A::Riscv32,
            (243, true) => A::Riscv64,
            (22, true) => A::S390x,
            (263, _) => A::Sbf,
            (133, false) => A::Sharc,
            (2, false) => A::Sparc,
            (18, false) => A::Sparc32Plus,
            (43, true) => A::Sparc64,
            (94, false) => A::Xtensa,
            (42, false) => A::SuperH,
            _ => A::Unknown,
        }
    }

    pub(super) fn section_count(&self) -> usize {
        self.shnum
    }

    pub(super) fn section(&self, index: usize) -> Option<Section<'_, 'a>> {
        if index == 0 {
            return None;
        }
        let shdr = self.shdr(index)?;
        Some(Section {
            index: SectionIndex(index),
            kind: section_kind(&shdr),
            name: self.shstrtab.get(shdr.name).and_then(utf8),
            address: shdr.addr,
            data: shdr.data(self.data),
            relocations: Relocations::Elf(Relocs {
                file: self,
                chain: index,
                entries: Entries::Done,
            }),
        })
    }

    pub(super) fn section_name(&self, index: usize) -> Option<&'a str> {
        if index == 0 {
            return None;
        }
        let raw = record(self.sections, index, self.shdr_size())?;
        self.shstrtab.get(self.e.u32(raw, 0)).and_then(utf8)
    }

    pub(super) fn symbol_by_index(&self, index: usize) -> Option<Symbol<'a>> {
        if index == 0 {
            return None;
        }
        self.symbol(index)
    }

    pub(super) fn next_symbol(&self, next: &mut usize) -> Option<Symbol<'a>> {
        let symbol = self.symbol(*next)?;
        *next += 1;
        Some(symbol)
    }

    fn symbol(&self, index: usize) -> Option<Symbol<'a>> {
        let e = self.e;
        let raw = record(self.symtab.symbols, index, self.sym_size())?;
        let (name, value, size, info, shndx) = if self.is64 {
            let info = byte(raw, 4);
            (e.u32(raw, 0), e.u64(raw, 8), e.u64(raw, 16), info, e.u16(raw, 6))
        } else {
            let info = byte(raw, 12);
            let value = u64::from(e.u32(raw, 4));
            (e.u32(raw, 0), value, u64::from(e.u32(raw, 8)), info, e.u16(raw, 14))
        };
        let section = match shndx {
            0 => None,
            0xffff => match record(self.symtab.shndx, index, 4).map(|x| e.u32(x, 0)) {
                Some(0) | None => None,
                Some(extended) => Some(SectionIndex(extended as usize)),
            },
            index if index < 0xff00 => Some(SectionIndex(usize::from(index))),
            _ => None,
        };
        Some(Symbol {
            name: self.symtab.strings.get(name).and_then(utf8),
            section,
            address: value,
            size,
            kind: if matches!(info & 0xf, 2 | 10) {
                SymbolKind::Text
            } else {
                SymbolKind::Other
            },
            global: info >> 4 != 0,
        })
    }
}

fn section_kind(shdr: &Shdr) -> SectionKind {
    let flags = shdr.flags;
    match shdr.kind {
        SHT_PROGBITS if flags & SHF_ALLOC != 0 => {
            if flags & SHF_EXECINSTR != 0 {
                SectionKind::Text
            } else if flags & SHF_TLS != 0 {
                SectionKind::Other
            } else if flags & SHF_WRITE != 0 {
                SectionKind::Data
            } else if flags & SHF_STRINGS != 0 {
                SectionKind::ReadOnlyString
            } else {
                SectionKind::ReadOnlyData
            }
        }
        SHT_NOBITS if flags & SHF_TLS == 0 => SectionKind::UninitializedData,
        _ => SectionKind::Other,
    }
}

/// Walks the chain of relocation sections that apply to one section.
#[derive(Clone)]
pub(crate) struct Relocs<'f, 'a> {
    file: &'f ElfFile<'a>,
    chain: usize,
    entries: Entries<'a>,
}

#[derive(Clone)]
enum Entries<'a> {
    Done,
    Table {
        table: &'a [u8],
        next: usize,
        rela: bool,
    },
    Crel(Crel<'a>),
}

impl Iterator for Relocs<'_, '_> {
    type Item = (u64, Relocation);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let entry = match &mut self.entries {
                Entries::Done => None,
                Entries::Table { table, next, rela } => {
                    let entry = self.file.table_entry(table, *next, *rela);
                    *next += 1;
                    entry
                }
                Entries::Crel(crel) => crel.next(),
            };
            if let Some((offset, sym, r_type, addend)) = entry {
                let target = if sym == 0 {
                    RelocationTarget::Absolute
                } else {
                    RelocationTarget::Symbol(SymbolIndex(sym as usize))
                };
                let flags = RelocationFlags::Elf { r_type };
                let reloc = Relocation {
                    target,
                    addend,
                    flags,
                };
                return Some((offset, reloc));
            }
            self.entries = Entries::Done;
            let next = self.file.relocs.get(self.chain).copied().filter(|&x| x != 0)?;
            self.chain = next;
            let shdr = self.file.shdr(next)?;
            let width = if self.file.is64 { 8 } else { 4 };
            match shdr.kind {
                SHT_REL | SHT_RELA => {
                    let rela = shdr.kind == SHT_RELA;
                    let size = width * if rela { 3 } else { 2 };
                    if let Some(table) = shdr.data(self.file.data).filter(|d| d.len() % size == 0) {
                        self.entries = Entries::Table {
                            table,
                            next: 0,
                            rela,
                        };
                    }
                }
                SHT_CREL => {
                    if let Some(crel) = shdr.data(self.file.data).and_then(Crel::new) {
                        self.entries = Entries::Crel(crel);
                    }
                }
                _ => {}
            }
        }
    }
}

impl ElfFile<'_> {
    /// Decodes one REL or RELA entry into offset, symbol, type, and addend.
    fn table_entry(&self, table: &[u8], index: usize, rela: bool) -> Option<(u64, u32, u32, i64)> {
        let e = self.e;
        if self.is64 {
            let raw = record(table, index, if rela { 24 } else { 16 })?;
            let mut info = e.u64(raw, 8);
            let addend = if rela { e.i64(raw, 16) } else { 0 };
            if rela && self.mips64el {
                info = (info << 32)
                    | ((info >> 8) & 0xff00_0000)
                    | ((info >> 24) & 0x00ff_0000)
                    | ((info >> 40) & 0x0000_ff00)
                    | ((info >> 56) & 0x0000_00ff);
            }
            Some((e.u64(raw, 0), (info >> 32) as u32, info as u32, addend))
        } else {
            let raw = record(table, index, if rela { 12 } else { 8 })?;
            let info = e.u32(raw, 4);
            let addend = if rela { i64::from(e.i32(raw, 8)) } else { 0 };
            Some((u64::from(e.u32(raw, 0)), info >> 8, info & 0xff, addend))
        }
    }
}

/// Decoder state for a compact (CREL) relocation section.
#[derive(Clone)]
struct Crel<'a> {
    data: Cursor<'a>,
    count: usize,
    flag_bits: u64,
    shift: u64,
    rela: bool,
    index: usize,
    offset: u64,
    symidx: u32,
    typ: u32,
    addend: i64,
}

impl<'a> Crel<'a> {
    fn new(data: &'a [u8]) -> Option<Self> {
        let mut data = Cursor(data);
        let header = data.uleb128()?;
        let rela = header & 4 != 0;
        Some(Crel {
            data,
            count: (header >> 3) as usize,
            flag_bits: if rela { 3 } else { 2 },
            shift: header & 3,
            rela,
            index: 0,
            offset: 0,
            symidx: 0,
            typ: 0,
            addend: 0,
        })
    }

    fn next(&mut self) -> Option<(u64, u32, u32, i64)> {
        if self.index >= self.count {
            return None;
        }
        let parsed = self.parse();
        if parsed.is_none() {
            self.index = self.count;
        }
        parsed
    }

    fn parse(&mut self) -> Option<(u64, u32, u32, i64)> {
        let byte = self.data.byte()?;
        let flags = byte & ((1 << self.flag_bits) - 1);
        let mut delta_offset = u64::from(byte & 0x7f) >> self.flag_bits;
        if byte & 0x80 != 0 {
            delta_offset |= self.data.uleb128()? << (7 - self.flag_bits);
        }
        self.offset = self.offset.wrapping_add(delta_offset);
        if flags & 1 != 0 {
            self.symidx = self.symidx.wrapping_add(self.data.sleb128()? as u32);
        }
        if flags & 2 != 0 {
            self.typ = self.typ.wrapping_add(self.data.sleb128()? as u32);
        }
        if self.rela && flags & 4 != 0 {
            self.addend = self.addend.wrapping_add(self.data.sleb128()?);
        }
        self.index += 1;
        Some((self.offset << self.shift, self.symidx, self.typ, self.addend))
    }
}

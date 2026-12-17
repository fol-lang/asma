//! Relocatable object writer for ELF64, Mach-O 64 and COFF.

mod coff;
mod elf;
mod macho;
mod strtab;

use crate::target::Arch;

/// Container format of the written object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    Elf,
    MachO,
    Coff,
}

/// Sections that are created on first use and shared by kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StandardSection {
    Text,
    Data,
    ReadOnlyData,
    UninitializedData,
}

impl StandardSection {
    const ALL: [StandardSection; 4] = [
        StandardSection::Text,
        StandardSection::Data,
        StandardSection::ReadOnlyData,
        StandardSection::UninitializedData,
    ];
}

/// Content kind of a section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SectionKind {
    Text,
    Data,
    ReadOnlyData,
    UninitializedData,
    Linker,
    Elf(u32),
}

impl SectionKind {
    fn is_bss(self) -> bool {
        self == SectionKind::UninitializedData
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SymbolKind {
    Unknown,
    Text,
    Data,
    Section,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SymbolScope {
    Unknown,
    Compilation,
    Linkage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SymbolSection {
    Undefined,
    Section(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SymbolId(pub usize);

#[derive(Debug)]
pub(crate) struct Symbol {
    pub name: Vec<u8>,
    pub value: u64,
    pub size: u64,
    pub kind: SymbolKind,
    pub scope: SymbolScope,
    pub section: SymbolSection,
}

impl Symbol {
    fn name_str(&self) -> &str {
        std::str::from_utf8(&self.name).unwrap_or("")
    }

    fn is_undefined(&self) -> bool {
        self.section == SymbolSection::Undefined
    }

    fn is_local(&self) -> bool {
        self.scope == SymbolScope::Compilation
    }

    fn section_id(&self) -> Option<usize> {
        match self.section {
            SymbolSection::Section(id) => Some(id),
            SymbolSection::Undefined => None,
        }
    }
}

/// Format-specific relocation encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RelocationFlags {
    Elf { r_type: u32 },
    MachO { r_type: u8, r_pcrel: bool, r_length: u8 },
    Coff { typ: u16 },
}

#[derive(Debug)]
pub(crate) struct Relocation {
    pub offset: u64,
    pub symbol: SymbolId,
    pub addend: i64,
    pub flags: RelocationFlags,
}

pub(crate) struct Section {
    segment: &'static [u8],
    name: &'static [u8],
    kind: SectionKind,
    size: u64,
    align: u64,
    data: Vec<u8>,
    relocations: Vec<Relocation>,
    symbol: Option<usize>,
    elf_sh_flags: Option<u64>,
}

impl Section {
    fn name_str(&self) -> &str {
        std::str::from_utf8(self.name).unwrap_or("")
    }

    fn is_bss(&self) -> bool {
        self.kind.is_bss()
    }

    fn append_data(&mut self, append_data: &[u8], align: u64) -> u64 {
        debug_assert!(!self.is_bss());
        debug_assert_eq!(align & (align - 1), 0);
        if self.align < align {
            self.align = align;
        }
        let align = align as usize;
        let mut offset = self.data.len();
        if offset & (align - 1) != 0 {
            offset += align - (offset & (align - 1));
            self.data.resize(offset, 0);
        }
        self.data.extend_from_slice(append_data);
        self.size = self.data.len() as u64;
        offset as u64
    }

    fn append_bss(&mut self, size: u64, align: u64) -> u64 {
        debug_assert!(self.is_bss());
        debug_assert_eq!(align & (align - 1), 0);
        if self.align < align {
            self.align = align;
        }
        let mut offset = self.size;
        if offset & (align - 1) != 0 {
            offset += align - (offset & (align - 1));
            self.size = offset;
        }
        self.size += size;
        offset
    }

    fn data_mut(&mut self) -> &mut [u8] {
        debug_assert!(!self.is_bss());
        &mut self.data
    }
}

/// In-memory relocatable object that serializes to the selected format.
pub(crate) struct Object {
    format: Format,
    arch: Arch,
    sections: Vec<Section>,
    standard_sections: Vec<(StandardSection, usize)>,
    symbols: Vec<Symbol>,
}

impl Object {
    pub fn new(format: Format, arch: Arch) -> Self {
        Self {
            format,
            arch,
            sections: Vec::new(),
            standard_sections: Vec::new(),
            symbols: Vec::new(),
        }
    }

    pub fn add_section(&mut self, name: &'static [u8], kind: SectionKind) -> usize {
        self.push_section(&[], name, kind)
    }

    fn push_section(&mut self, segment: &'static [u8], name: &'static [u8], kind: SectionKind) -> usize {
        let id = self.sections.len();
        self.sections.push(Section {
            segment,
            name,
            kind,
            size: 0,
            align: 1,
            data: Vec::new(),
            relocations: Vec::new(),
            symbol: None,
            elf_sh_flags: None,
        });
        for standard in StandardSection::ALL {
            if !self.standard_sections.iter().any(|(s, _)| *s == standard) {
                let (seg, sec_name, sec_kind) = self.section_info(standard);
                if seg == segment && sec_name == name && sec_kind == kind {
                    self.standard_sections.push((standard, id));
                }
            }
        }
        id
    }

    fn section_info(&self, section: StandardSection) -> (&'static [u8], &'static [u8], SectionKind) {
        match (self.format, section) {
            (Format::Elf, StandardSection::Text) => (b"", b".text", SectionKind::Text),
            (Format::Elf, StandardSection::Data) => (b"", b".data", SectionKind::Data),
            (Format::Elf, StandardSection::ReadOnlyData) => (b"", b".rodata", SectionKind::ReadOnlyData),
            (Format::Elf, StandardSection::UninitializedData) => {
                (b"", b".bss", SectionKind::UninitializedData)
            }
            (Format::MachO, StandardSection::Text) => (b"__TEXT", b"__text", SectionKind::Text),
            (Format::MachO, StandardSection::Data) => (b"__DATA", b"__data", SectionKind::Data),
            (Format::MachO, StandardSection::ReadOnlyData) => {
                (b"__TEXT", b"__const", SectionKind::ReadOnlyData)
            }
            (Format::MachO, StandardSection::UninitializedData) => {
                (b"__DATA", b"__bss", SectionKind::UninitializedData)
            }
            (Format::Coff, StandardSection::Text) => (b"", b".text", SectionKind::Text),
            (Format::Coff, StandardSection::Data) => (b"", b".data", SectionKind::Data),
            (Format::Coff, StandardSection::ReadOnlyData) => (b"", b".rdata", SectionKind::ReadOnlyData),
            (Format::Coff, StandardSection::UninitializedData) => {
                (b"", b".bss", SectionKind::UninitializedData)
            }
        }
    }

    pub fn section_id(&mut self, section: StandardSection) -> usize {
        if let Some(&(_, id)) = self.standard_sections.iter().find(|(s, _)| *s == section) {
            return id;
        }
        let (segment, name, kind) = self.section_info(section);
        self.push_section(segment, name, kind)
    }

    pub fn set_elf_sh_flags(&mut self, section: usize, sh_flags: u64) {
        self.sections[section].elf_sh_flags = Some(sh_flags);
    }

    pub fn append_section_data(&mut self, section: usize, append_data: &[u8], align: u64) -> u64 {
        self.sections[section].append_data(append_data, align)
    }

    pub fn append_section_bss(&mut self, section: usize, size: u64, align: u64) -> u64 {
        self.sections[section].append_bss(size, align)
    }

    pub fn add_symbol(&mut self, mut symbol: Symbol) -> SymbolId {
        debug_assert!(symbol.is_undefined() || symbol.scope != SymbolScope::Unknown);
        if self.format == Format::MachO
            && !symbol.name.is_empty()
            && matches!(symbol.kind, SymbolKind::Text | SymbolKind::Data)
        {
            symbol.name.insert(0, b'_');
        }
        let id = SymbolId(self.symbols.len());
        self.symbols.push(symbol);
        id
    }

    pub fn section_symbol(&mut self, section: usize) -> SymbolId {
        if let Some(symbol) = self.sections[section].symbol {
            return SymbolId(symbol);
        }
        let name = if self.format == Format::Coff {
            self.sections[section].name.to_vec()
        } else {
            Vec::new()
        };
        let id = self.symbols.len();
        self.symbols.push(Symbol {
            name,
            value: 0,
            size: 0,
            kind: SymbolKind::Section,
            scope: SymbolScope::Compilation,
            section: SymbolSection::Section(section),
        });
        self.sections[section].symbol = Some(id);
        SymbolId(id)
    }

    pub fn add_relocation(&mut self, section: usize, mut relocation: Relocation) -> Result<(), String> {
        let implicit = match self.format {
            Format::Elf => false,
            Format::MachO => self.macho_adjust_addend(&mut relocation)?,
            Format::Coff => self.coff_adjust_addend(&mut relocation)?,
        };
        if implicit && relocation.addend != 0 {
            self.write_relocation_addend(section, &relocation)?;
            relocation.addend = 0;
        }
        self.sections[section].relocations.push(relocation);
        Ok(())
    }

    fn macho_adjust_addend(&self, relocation: &mut Relocation) -> Result<bool, String> {
        let RelocationFlags::MachO { r_type, r_pcrel, .. } = relocation.flags else {
            return Err(format!("invalid relocation flags {relocation:?}"));
        };
        if r_pcrel {
            let pcrel_offset = match self.arch {
                Arch::X86_64 => match r_type {
                    macho::X86_64_RELOC_SIGNED_1 => 5,
                    macho::X86_64_RELOC_SIGNED_2 => 6,
                    macho::X86_64_RELOC_SIGNED_4 => 8,
                    _ => 4,
                },
                Arch::Aarch64 | Arch::Riscv64 => 0,
            };
            relocation.addend += pcrel_offset;
        }
        let implicit = if self.arch == Arch::Aarch64 {
            !matches!(
                r_type,
                macho::ARM64_RELOC_BRANCH26 | macho::ARM64_RELOC_PAGE21 | macho::ARM64_RELOC_PAGEOFF12
            )
        } else {
            true
        };
        Ok(implicit)
    }

    fn coff_adjust_addend(&self, relocation: &mut Relocation) -> Result<bool, String> {
        let RelocationFlags::Coff { typ } = relocation.flags else {
            return Err(format!("invalid relocation flags {relocation:?}"));
        };
        let offset = match self.arch {
            Arch::Aarch64 => {
                if typ == coff::IMAGE_REL_ARM64_REL32 {
                    4
                } else {
                    0
                }
            }
            Arch::X86_64 => match typ {
                coff::IMAGE_REL_AMD64_REL32 => 4,
                coff::IMAGE_REL_AMD64_REL32_1 => 5,
                coff::IMAGE_REL_AMD64_REL32_2 => 6,
                coff::IMAGE_REL_AMD64_REL32_3 => 7,
                coff::IMAGE_REL_AMD64_REL32_4 => 8,
                coff::IMAGE_REL_AMD64_REL32_5 => 9,
                _ => 0,
            },
            Arch::Riscv64 => return Err(format!("unimplemented relocation {relocation:?}")),
        };
        relocation.addend += offset;
        Ok(true)
    }

    fn relocation_size(&self, relocation: &Relocation) -> Result<u8, String> {
        match (self.format, relocation.flags) {
            (Format::MachO, RelocationFlags::MachO { r_length, .. }) => Ok(8 << r_length),
            (Format::Coff, RelocationFlags::Coff { typ }) => coff::relocation_size(self.arch, typ)
                .ok_or_else(|| format!("unsupported relocation for size {relocation:?}")),
            (Format::Elf, _) => Err(format!("unimplemented architecture {:?}", self.arch)),
            _ => Err("invalid relocation flags".into()),
        }
    }

    fn write_relocation_addend(&mut self, section: usize, relocation: &Relocation) -> Result<(), String> {
        let size = self.relocation_size(relocation)?;
        let data = self.sections[section].data_mut();
        let offset = relocation.offset as usize;
        let written = match size {
            32 => write_at(data, offset, &(relocation.addend as u32).to_le_bytes()),
            64 => write_at(data, offset, &(relocation.addend as u64).to_le_bytes()),
            _ => return Err(format!("unimplemented relocation addend {relocation:?}")),
        };
        written.map_err(|_| {
            format!(
                "invalid relocation offset {}+{} (max {})",
                relocation.offset,
                size,
                data.len()
            )
        })
    }

    pub fn write(&self) -> Result<Vec<u8>, String> {
        match self.format {
            Format::Elf => elf::write(self),
            Format::MachO => macho::write(self),
            Format::Coff => coff::write(self),
        }
    }
}

fn write_at(data: &mut [u8], offset: usize, bytes: &[u8]) -> Result<(), ()> {
    let dest = data.get_mut(offset..).ok_or(())?;
    let dest = dest.get_mut(..bytes.len()).ok_or(())?;
    dest.copy_from_slice(bytes);
    Ok(())
}

fn align(offset: usize, size: usize) -> usize {
    (offset + (size - 1)) & !(size - 1)
}

fn align_u64(offset: u64, size: u64) -> u64 {
    (offset + (size - 1)) & !(size - 1)
}

fn write_align(buffer: &mut Vec<u8>, size: usize) {
    let new_len = align(buffer.len(), size);
    buffer.resize(new_len, 0);
}

fn put_u16(buffer: &mut Vec<u8>, value: u16) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

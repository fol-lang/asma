//! Pure-std reader for ELF, Mach-O, COFF/PE, and XCOFF object files.

mod bytes;
mod coff;
mod elf;
mod macho;
mod xcoff;

use bytes::{array, bytes_at};
use std::fmt;

/// A malformed or unsupported input, described by a fixed message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Error(pub(crate) &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// The machine architecture named by an object file header.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Architecture {
    Unknown,
    Aarch64,
    Aarch64_Ilp32,
    Alpha,
    Arm,
    Avr,
    Bpf,
    Csky,
    E2K32,
    E2K64,
    I386,
    X86_64,
    X86_64_X32,
    Hexagon,
    Hppa,
    LoongArch32,
    LoongArch64,
    M68k,
    Mips,
    Mips64,
    Mips64_N32,
    Msp430,
    PowerPc,
    PowerPc64,
    Riscv32,
    Riscv64,
    S390x,
    Sbf,
    Sharc,
    Sparc,
    Sparc32Plus,
    Sparc64,
    SuperH,
    Xtensa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinaryFormat {
    Coff,
    Elf,
    MachO,
    Pe,
    Xcoff,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SectionKind {
    Text,
    Data,
    ReadOnlyData,
    ReadOnlyString,
    UninitializedData,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SymbolKind {
    Text,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SectionIndex(pub(crate) usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SymbolIndex(pub(crate) usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RelocationTarget {
    Symbol(SymbolIndex),
    Section(SectionIndex),
    Absolute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RelocationFlags {
    Elf { r_type: u32 },
    Other,
}

pub(crate) const R_RISCV_RELAX: u32 = 51;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Relocation {
    target: RelocationTarget,
    addend: i64,
    flags: RelocationFlags,
}

impl Relocation {
    pub(crate) fn target(&self) -> RelocationTarget {
        self.target
    }

    pub(crate) fn addend(&self) -> i64 {
        self.addend
    }

    pub(crate) fn flags(&self) -> RelocationFlags {
        self.flags
    }
}

/// Relocations applied to one section, in file order.
#[derive(Clone)]
pub(crate) enum Relocations<'f, 'a> {
    Elf(elf::Relocs<'f, 'a>),
    MachO(macho::Relocs<'a>),
    Coff(coff::Relocs<'a>),
}

impl Iterator for Relocations<'_, '_> {
    type Item = (u64, Relocation);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Relocations::Elf(relocs) => relocs.next(),
            Relocations::MachO(relocs) => relocs.next(),
            Relocations::Coff(relocs) => relocs.next(),
        }
    }
}

/// A section header decoded into the fields the object reader consumes.
pub(crate) struct Section<'f, 'a> {
    index: SectionIndex,
    kind: SectionKind,
    name: Option<&'a str>,
    address: u64,
    data: Option<&'a [u8]>,
    relocations: Relocations<'f, 'a>,
}

impl<'f, 'a> Section<'f, 'a> {
    pub(crate) fn index(&self) -> SectionIndex {
        self.index
    }

    pub(crate) fn kind(&self) -> SectionKind {
        self.kind
    }

    pub(crate) fn name(&self) -> Option<&'a str> {
        self.name
    }

    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    pub(crate) fn data(&self) -> Option<&'a [u8]> {
        self.data
    }

    pub(crate) fn relocations(&self) -> Relocations<'f, 'a> {
        self.relocations.clone()
    }
}

/// A symbol table entry decoded into the fields the object reader consumes.
pub(crate) struct Symbol<'a> {
    name: Option<&'a str>,
    section: Option<SectionIndex>,
    address: u64,
    size: u64,
    kind: SymbolKind,
    global: bool,
}

impl<'a> Symbol<'a> {
    pub(crate) fn name(&self) -> Option<&'a str> {
        self.name
    }

    pub(crate) fn section_index(&self) -> Option<SectionIndex> {
        self.section
    }

    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn kind(&self) -> SymbolKind {
        self.kind
    }

    pub(crate) fn is_global(&self) -> bool {
        self.global
    }
}

/// A parsed object file of any supported format.
pub(crate) enum File<'a> {
    Elf(elf::ElfFile<'a>),
    MachO(macho::MachOFile<'a>),
    Coff(coff::CoffFile<'a>),
    Xcoff(xcoff::XcoffFile),
}

impl<'a> File<'a> {
    /// Detects the format from the leading magic bytes and parses the headers.
    pub(crate) fn parse(data: &'a [u8]) -> Result<Self, Error> {
        let magic: [u8; 16] = bytes_at(data, 0, 16)
            .map(|head| array(head, 0))
            .ok_or(Error("Could not read file magic"))?;
        let unsupported = Err(Error("Unsupported file format"));
        match magic {
            [b'!', b'<', b'a', b'r', b'c', b'h', b'>', b'\n', ..]
            | [b'!', b'<', b't', b'h', b'i', b'n', b'>', b'\n', ..] => unsupported,
            [b'd', b'y', b'l', b'd', b'_', b'v', b'1', b' ', ..] => unsupported,
            [0x7f, b'E', b'L', b'F', 1, ..] => elf::ElfFile::parse(data, false).map(File::Elf),
            [0x7f, b'E', b'L', b'F', 2, ..] => elf::ElfFile::parse(data, true).map(File::Elf),
            [0xfe, 0xed, 0xfa, 0xce, ..] | [0xce, 0xfa, 0xed, 0xfe, ..] => {
                macho::MachOFile::parse(data, false).map(File::MachO)
            }
            [0xfe, 0xed, 0xfa, 0xcf, ..] | [0xcf, 0xfa, 0xed, 0xfe, ..] => {
                macho::MachOFile::parse(data, true).map(File::MachO)
            }
            [0xca, 0xfe, 0xba, 0xbe, ..] | [0xca, 0xfe, 0xba, 0xbf, ..] => unsupported,
            [b'M', b'Z', ..] => match coff::optional_header_magic(data) {
                Some(coff::PE32_MAGIC) => coff::CoffFile::parse_pe(data, false).map(File::Coff),
                Some(coff::PE64_MAGIC) => coff::CoffFile::parse_pe(data, true).map(File::Coff),
                _ => Err(Error("Unknown MS-DOS file")),
            },
            [0xc4, 0x01, ..]
            | [0x64, 0xaa, ..]
            | [0x41, 0xa6, ..]
            | [0xf0, 0x01, ..]
            | [0xf1, 0x01, ..]
            | [0xf2, 0x01, ..]
            | [0x4c, 0x01, ..]
            | [0x64, 0x86, ..] => coff::CoffFile::parse_coff(data).map(File::Coff),
            [0x00, 0x00, 0xff, 0xff, 0x00, 0x00, ..] => unsupported,
            [0x00, 0x00, 0xff, 0xff, 0x02, 0x00, ..] => {
                if coff::is_bigobj(data) {
                    coff::CoffFile::parse_bigobj(data).map(File::Coff)
                } else {
                    Err(Error("Unknown anon object file"))
                }
            }
            [0x01, 0xdf, ..] => xcoff::XcoffFile::parse(data, false).map(File::Xcoff),
            [0x01, 0xf7, ..] => xcoff::XcoffFile::parse(data, true).map(File::Xcoff),
            _ => Err(Error("Unknown file magic")),
        }
    }

    pub(crate) fn architecture(&self) -> Architecture {
        match self {
            File::Elf(file) => file.architecture(),
            File::MachO(file) => file.architecture(),
            File::Coff(file) => file.architecture(),
            File::Xcoff(file) => file.architecture(),
        }
    }

    pub(crate) fn format(&self) -> BinaryFormat {
        match self {
            File::Elf(_) => BinaryFormat::Elf,
            File::MachO(_) => BinaryFormat::MachO,
            File::Coff(file) if file.is_pe() => BinaryFormat::Pe,
            File::Coff(_) => BinaryFormat::Coff,
            File::Xcoff(_) => BinaryFormat::Xcoff,
        }
    }

    /// Iterates the sections in header order, skipping the ELF null section.
    pub(crate) fn sections(&self) -> impl Iterator<Item = Section<'_, 'a>> {
        let end = match self {
            File::Elf(file) => file.section_count(),
            File::MachO(file) => file.section_count().saturating_add(1),
            File::Coff(file) => file.section_count().saturating_add(1),
            File::Xcoff(_) => 0,
        };
        (1..end).filter_map(move |index| self.section_by_index(SectionIndex(index)))
    }

    pub(crate) fn section_by_index(&self, index: SectionIndex) -> Option<Section<'_, 'a>> {
        match self {
            File::Elf(file) => file.section(index.0),
            File::MachO(file) => file.section(index.0),
            File::Coff(file) => file.section(index.0),
            File::Xcoff(_) => None,
        }
    }

    /// Returns the name of section `index` without decoding the rest of its header.
    pub(crate) fn section_name(&self, index: SectionIndex) -> Option<&'a str> {
        match self {
            File::Elf(file) => file.section_name(index.0),
            File::MachO(file) => file.section_name(index.0),
            File::Coff(file) => file.section_name_by_index(index.0),
            File::Xcoff(_) => None,
        }
    }

    /// Iterates the symbol table entries that the format exposes as symbols.
    pub(crate) fn symbols(&self) -> Symbols<'_, 'a> {
        let next = match self {
            File::Elf(_) => 1,
            _ => 0,
        };
        Symbols { file: self, next }
    }

    pub(crate) fn symbol_by_index(&self, index: SymbolIndex) -> Option<Symbol<'a>> {
        match self {
            File::Elf(file) => file.symbol_by_index(index.0),
            File::MachO(file) => file.symbol(index.0),
            File::Coff(file) => file.symbol(index.0),
            File::Xcoff(_) => None,
        }
    }
}

pub(crate) struct Symbols<'f, 'a> {
    file: &'f File<'a>,
    next: usize,
}

impl<'a> Iterator for Symbols<'_, 'a> {
    type Item = Symbol<'a>;

    fn next(&mut self) -> Option<Symbol<'a>> {
        match self.file {
            File::Elf(file) => file.next_symbol(&mut self.next),
            File::MachO(file) => file.next_symbol(&mut self.next),
            File::Coff(file) => file.next_symbol(&mut self.next),
            File::Xcoff(_) => None,
        }
    }
}

//! XCOFF32 and XCOFF64 header validation.

use super::bytes::{bytes_at, slice_at, Endian};
use super::{Architecture, Error};

const BE: Endian = Endian::Big;

/// A validated XCOFF file; only its architecture is consumed.
pub(crate) struct XcoffFile {
    is64: bool,
}

impl XcoffFile {
    pub(super) fn parse(data: &[u8], is64: bool) -> Result<Self, Error> {
        let (size, magic, aux_size, section_size) = if is64 {
            (24, 0x01f7, 120, 72)
        } else {
            (20, 0x01df, 72, 40)
        };
        let header = bytes_at(data, 0, size).ok_or(Error("Invalid XCOFF header size or alignment"))?;
        if BE.u16(header, 0) != magic {
            return Err(Error("Unsupported XCOFF header"));
        }
        let mut offset = size;
        let opthdr = BE.u16(header, 16);
        if BE.u16(header, 18) & 0x2 == 0 || opthdr != aux_size {
            offset += u64::from(opthdr);
        } else {
            bytes_at(data, offset, u64::from(aux_size))
                .ok_or(Error("Invalid XCOFF auxiliary header size"))?;
            offset += u64::from(aux_size);
        }
        let nscns = usize::from(BE.u16(header, 2));
        if nscns != 0 {
            slice_at(data, offset, nscns, section_size)
                .ok_or(Error("Invalid XCOFF section headers"))?;
        }
        let (symptr, nsyms) = if is64 {
            (BE.u64(header, 8), BE.u32(header, 20))
        } else {
            (u64::from(BE.u32(header, 8)), BE.u32(header, 12))
        };
        if symptr != 0 {
            let symbols = slice_at(data, symptr, nsyms as usize, 18)
                .ok_or(Error("Invalid XCOFF symbol table offset or size"))?;
            let offset = symptr.wrapping_add(symbols.len() as u64);
            let length = bytes_at(data, offset, 4)
                .map(|raw| BE.u32(raw, 0))
                .ok_or(Error("Missing XCOFF string table"))?;
            offset
                .checked_add(u64::from(length))
                .ok_or(Error("Invalid XCOFF string table length"))?;
        }
        Ok(XcoffFile { is64 })
    }

    pub(super) fn architecture(&self) -> Architecture {
        if self.is64 {
            Architecture::PowerPc64
        } else {
            Architecture::PowerPc
        }
    }
}

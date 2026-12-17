#![deny(unsafe_code)]

pub mod analyze;
pub mod arch;
#[allow(unsafe_code)]
mod blake3;
pub mod contract;
pub mod diag;
pub mod ir;
#[allow(unsafe_code, clippy::should_implement_trait)]
pub mod json;
pub mod object;
pub mod syntax;
pub mod target;

use crate::diag::AsmaError;
use crate::ir::{
    AssembledModule, AssembledSection, DataItem, DefinedSymbol, FunctionUnwind, Module,
    SectionKind,
};
use crate::target::TargetSpec;

/// Computes the BLAKE3 hex digest of any byte slice for build caching.
pub fn content_digest_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// Assembles a validated IR module into machine code sections and relocations.
pub fn assemble_module(module: &Module) -> Result<AssembledModule, AsmaError> {
    let mut assembled_sections = Vec::with_capacity(module.sections.len());
    for sec in &module.sections {
        let mut bytes = Vec::new();
        let mut symbols = Vec::new();
        let mut relocations = Vec::new();
        let mut unwinds = Vec::new();

        for item in &sec.data {
            emit_data_item(item, &mut bytes, &mut symbols, sec.kind == SectionKind::Text);
        }

        for func in &sec.functions {
            let align = func.arch.code_alignment() as usize;
            let pad = (align - (bytes.len() % align)) % align;
            let fill = match func.arch {
                target::Arch::X86_64 => 0x90,
                _ => 0x00,
            };
            bytes.resize(bytes.len() + pad, fill);
            let func_offset = bytes.len() as u64;
            let asm_fn = arch::assemble_function(func)?;
            let func_size = asm_fn.bytes.len() as u64;
            bytes.extend_from_slice(&asm_fn.bytes);
            symbols.push(DefinedSymbol {
                name: asm_fn.name,
                offset: func_offset,
                size: func_size,
                export: asm_fn.export,
                is_function: true,
            });
            if func_size > 0 {
                unwinds.push(FunctionUnwind {
                    func_offset,
                    func_size,
                    ops: asm_fn.cfi_ops,
                });
            }
            for mut rel in asm_fn.relocations {
                rel.offset += func_offset;
                relocations.push(rel);
            }
        }

        assembled_sections.push(AssembledSection {
            name: sec.name.clone(),
            kind: sec.kind,
            align: sec.align,
            bytes,
            symbols,
            relocations,
            unwinds,
        });
    }

    Ok(AssembledModule {
        arch: module.arch,
        sections: assembled_sections,
    })
}

/// Parses, statically checks, assembles, and emits an object file from `.asm` text.
pub fn assemble_source_to_object(source: &str, target: TargetSpec) -> Result<Vec<u8>, AsmaError> {
    let module = syntax::parse_module(source)?;
    let report = analyze::analyze_module(&module);
    if report.has_errors() {
        return Err(AsmaError::Diagnostics(report.diagnostics));
    }
    let assembled = assemble_module(&module)?;
    object::emit_object(&assembled, target)
}

fn emit_data_item(
    item: &DataItem,
    bytes: &mut Vec<u8>,
    symbols: &mut Vec<DefinedSymbol>,
    is_text: bool,
) {
    match item {
        DataItem::Label { name, export } => {
            symbols.push(DefinedSymbol {
                name: name.clone(),
                offset: bytes.len() as u64,
                size: 0,
                export: *export,
                is_function: is_text,
            });
        }
        DataItem::Align(align) => {
            let a = (*align).max(1) as usize;
            let pad = (a - (bytes.len() % a)) % a;
            bytes.resize(bytes.len() + pad, 0);
        }
        DataItem::Bytes(raw) => bytes.extend_from_slice(raw),
        DataItem::U8(v) => bytes.push(*v),
        DataItem::U16(v) => bytes.extend_from_slice(&v.to_le_bytes()),
        DataItem::U32(v) => bytes.extend_from_slice(&v.to_le_bytes()),
        DataItem::U64(v) => bytes.extend_from_slice(&v.to_le_bytes()),
        DataItem::Zero(n) => bytes.resize(bytes.len() + *n, 0),
        DataItem::Ascii(s) => bytes.extend_from_slice(s.as_bytes()),
    }
}

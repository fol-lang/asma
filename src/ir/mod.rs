pub mod inst;
pub mod sig;

pub use inst::{CondCode, Instruction, MemAddr, MemIndexMode, Operand, Reg, RegClass, RelocModifier, ShiftKind, SymbolRef};
pub use sig::{AbiLocation, AbiParam, AbiSignature, AbiType};

use crate::diag::Span;
use crate::target::{Arch, CallingConv};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionKind {
    Text,
    Rodata,
    Data,
    Bss,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DataItem {
    Label { name: String, export: bool },
    Align(u64),
    Bytes(Vec<u8>),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    Zero(usize),
    Ascii(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FunctionItem {
    Label { name: String, span: Option<Span> },
    Align { bytes: u64, span: Option<Span> },
    Inst(Instruction),
    Data(DataItem),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Function {
    pub name: String,
    pub export: bool,
    pub arch: Arch,
    pub sig: AbiSignature,
    pub allow_unsaved: bool,
    pub clobbers: Vec<String>,
    pub items: Vec<FunctionItem>,
    pub span: Option<Span>,
}

impl Function {
    pub fn new(name: impl Into<String>, arch: Arch, sig: AbiSignature) -> Self {
        Self {
            name: name.into(),
            export: true,
            arch,
            sig,
            allow_unsaved: false,
            clobbers: Vec::new(),
            items: Vec::new(),
            span: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelocKind {
    X86Pc32,
    X86Plt32,
    Abs64,
    Aarch64Call26,
    Aarch64Jump26,
    Aarch64AdrpHi21,
    Aarch64AddLo12,
    RiscvCallPlt,
    RiscvPcrelHi20,
    RiscvPcrelLo12I,
    RiscvBranch,
    RiscvJal,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Relocation {
    pub offset: u64,
    pub symbol: String,
    pub kind: RelocKind,
    pub addend: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Section {
    pub name: String,
    pub kind: SectionKind,
    pub align: u64,
    pub data: Vec<DataItem>,
    pub functions: Vec<Function>,
}

impl Section {
    pub fn text(arch: Arch) -> Self {
        Self {
            name: ".text".to_string(),
            kind: SectionKind::Text,
            align: arch.code_alignment(),
            data: Vec::new(),
            functions: Vec::new(),
        }
    }

    pub fn rodata() -> Self {
        Self {
            name: ".rodata".to_string(),
            kind: SectionKind::Rodata,
            align: 8,
            data: Vec::new(),
            functions: Vec::new(),
        }
    }

    pub fn data() -> Self {
        Self {
            name: ".data".to_string(),
            kind: SectionKind::Data,
            align: 8,
            data: Vec::new(),
            functions: Vec::new(),
        }
    }

    pub fn bss() -> Self {
        Self {
            name: ".bss".to_string(),
            kind: SectionKind::Bss,
            align: 8,
            data: Vec::new(),
            functions: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Module {
    pub arch: Arch,
    pub calling_conv: CallingConv,
    pub sections: Vec<Section>,
}

impl Module {
    pub fn new(arch: Arch, calling_conv: CallingConv) -> Self {
        Self {
            arch,
            calling_conv,
            sections: Vec::new(),
        }
    }

    pub fn functions(&self) -> impl Iterator<Item = &Function> {
        self.sections.iter().flat_map(|s| s.functions.iter())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CfiOp {
    DefCfaOffset { offset: u32, cfa_offset: u64 },
    DefCfa { offset: u32, reg: u8, cfa_offset: u64 },
    RegOffset { offset: u32, reg: u8, cfa_rel: i64 },
    Restore { offset: u32, reg: u8 },
    RememberState { offset: u32 },
    RestoreState { offset: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionUnwind {
    pub func_offset: u64,
    pub func_size: u64,
    pub ops: Vec<CfiOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledFunction {
    pub name: String,
    pub export: bool,
    pub arch: Arch,
    pub bytes: Vec<u8>,
    pub relocations: Vec<Relocation>,
    #[serde(default)]
    pub cfi_ops: Vec<CfiOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledSection {
    pub name: String,
    pub kind: SectionKind,
    pub align: u64,
    pub bytes: Vec<u8>,
    pub symbols: Vec<DefinedSymbol>,
    pub relocations: Vec<Relocation>,
    #[serde(default)]
    pub unwinds: Vec<FunctionUnwind>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefinedSymbol {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub export: bool,
    pub is_function: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledModule {
    pub arch: Arch,
    pub sections: Vec<AssembledSection>,
}

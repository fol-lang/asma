pub mod inst;
pub mod sig;

pub use inst::{CondCode, Instruction, MemAddr, MemIndexMode, Operand, Reg, RegClass, RelocModifier, ShiftKind, SymbolRef};
pub use sig::{AbiLocation, AbiParam, AbiSignature, AbiType};

use crate::diag::Span;
use crate::target::{Arch, CallingConv};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionKind {
    Text,
    Rodata,
    Data,
    Bss,
}
crate::json_enum! {
    SectionKind {
        Text: "text",
        Rodata: "rodata",
        Data: "data",
        Bss: "bss",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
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
crate::json_enum! {
    DataItem {
        Label: "Label" { name: "name", export: "export" },
        Align: "Align" (_),
        Bytes: "Bytes" (_),
        U8: "U8" (_),
        U16: "U16" (_),
        U32: "U32" (_),
        U64: "U64" (_),
        Zero: "Zero" (_),
        Ascii: "Ascii" (_),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FunctionItem {
    Label { name: String, span: Option<Span> },
    Align { bytes: u64, span: Option<Span> },
    Inst(Instruction),
    Data(DataItem),
}
crate::json_enum! {
    FunctionItem {
        Label: "Label" { name: "name", span: "span" },
        Align: "Align" { bytes: "bytes", span: "span" },
        Inst: "Inst" (_),
        Data: "Data" (_),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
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
crate::json_struct! {
    Function {
        name: "name",
        export: "export",
        arch: "arch",
        sig: "sig",
        allow_unsaved: "allow_unsaved",
        clobbers: "clobbers",
        items: "items",
        span: "span",
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
crate::json_enum! {
    RelocKind {
        X86Pc32: "x86_pc32",
        X86Plt32: "x86_plt32",
        Abs64: "abs64",
        Aarch64Call26: "aarch64_call26",
        Aarch64Jump26: "aarch64_jump26",
        Aarch64AdrpHi21: "aarch64_adrp_hi21",
        Aarch64AddLo12: "aarch64_add_lo12",
        RiscvCallPlt: "riscv_call_plt",
        RiscvPcrelHi20: "riscv_pcrel_hi20",
        RiscvPcrelLo12I: "riscv_pcrel_lo12_i",
        RiscvBranch: "riscv_branch",
        RiscvJal: "riscv_jal",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relocation {
    pub offset: u64,
    pub symbol: String,
    pub kind: RelocKind,
    pub addend: i64,
}
crate::json_struct! {
    Relocation {
        offset: "offset",
        symbol: "symbol",
        kind: "kind",
        addend: "addend",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub kind: SectionKind,
    pub align: u64,
    pub data: Vec<DataItem>,
    pub functions: Vec<Function>,
}
crate::json_struct! {
    Section {
        name: "name",
        kind: "kind",
        align: "align",
        data: "data",
        functions: "functions",
    }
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Module {
    pub arch: Arch,
    pub calling_conv: CallingConv,
    pub sections: Vec<Section>,
}
crate::json_struct! {
    Module {
        arch: "arch",
        calling_conv: "calling_conv",
        sections: "sections",
    }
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CfiOp {
    DefCfaOffset { offset: u32, cfa_offset: u64 },
    DefCfa { offset: u32, reg: u8, cfa_offset: u64 },
    RegOffset { offset: u32, reg: u8, cfa_rel: i64 },
    Restore { offset: u32, reg: u8 },
    RememberState { offset: u32 },
    RestoreState { offset: u32 },
}
crate::json_enum! {
    CfiOp {
        DefCfaOffset: "DefCfaOffset" { offset: "offset", cfa_offset: "cfa_offset" },
        DefCfa: "DefCfa" { offset: "offset", reg: "reg", cfa_offset: "cfa_offset" },
        RegOffset: "RegOffset" { offset: "offset", reg: "reg", cfa_rel: "cfa_rel" },
        Restore: "Restore" { offset: "offset", reg: "reg" },
        RememberState: "RememberState" { offset: "offset" },
        RestoreState: "RestoreState" { offset: "offset" },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionUnwind {
    pub func_offset: u64,
    pub func_size: u64,
    pub ops: Vec<CfiOp>,
}
crate::json_struct! {
    FunctionUnwind {
        func_offset: "func_offset",
        func_size: "func_size",
        ops: "ops",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledFunction {
    pub name: String,
    pub export: bool,
    pub arch: Arch,
    pub bytes: Vec<u8>,
    pub relocations: Vec<Relocation>,
    pub cfi_ops: Vec<CfiOp>,
}
crate::json_struct! {
    AssembledFunction {
        name: "name",
        export: "export",
        arch: "arch",
        bytes: "bytes",
        relocations: "relocations",
        cfi_ops: "cfi_ops" [default],
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledSection {
    pub name: String,
    pub kind: SectionKind,
    pub align: u64,
    pub bytes: Vec<u8>,
    pub symbols: Vec<DefinedSymbol>,
    pub relocations: Vec<Relocation>,
    pub unwinds: Vec<FunctionUnwind>,
}
crate::json_struct! {
    AssembledSection {
        name: "name",
        kind: "kind",
        align: "align",
        bytes: "bytes",
        symbols: "symbols",
        relocations: "relocations",
        unwinds: "unwinds" [default],
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinedSymbol {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub export: bool,
    pub is_function: bool,
}
crate::json_struct! {
    DefinedSymbol {
        name: "name",
        offset: "offset",
        size: "size",
        export: "export",
        is_function: "is_function",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledModule {
    pub arch: Arch,
    pub sections: Vec<AssembledSection>,
}
crate::json_struct! {
    AssembledModule {
        arch: "arch",
        sections: "sections",
    }
}

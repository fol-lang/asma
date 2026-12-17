use crate::diag::Span;
use crate::target::Arch;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RegClass {
    Gpr,
    Fp,
    Vec,
    Special,
}
crate::json_enum! {
    RegClass {
        Gpr: "gpr",
        Fp: "fp",
        Vec: "vec",
        Special: "special",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Reg {
    pub arch: Arch,
    pub class: RegClass,
    pub id: u8,
    pub width: u16,
    pub high_byte: bool,
    pub is_sp: bool,
    pub is_zero: bool,
    pub arrangement: Option<String>,
    pub name: String,
}
crate::json_struct! {
    Reg {
        arch: "arch",
        class: "class",
        id: "id",
        width: "width",
        high_byte: "high_byte",
        is_sp: "is_sp",
        is_zero: "is_zero",
        arrangement: "arrangement",
        name: "name",
    }
}

impl Reg {
    pub fn gpr(arch: Arch, id: u8, width: u16, name: impl Into<String>) -> Self {
        Self {
            arch,
            class: RegClass::Gpr,
            id,
            width,
            high_byte: false,
            is_sp: false,
            is_zero: false,
            arrangement: None,
            name: name.into(),
        }
    }

    pub fn fp(arch: Arch, id: u8, width: u16, name: impl Into<String>) -> Self {
        Self {
            arch,
            class: RegClass::Fp,
            id,
            width,
            high_byte: false,
            is_sp: false,
            is_zero: false,
            arrangement: None,
            name: name.into(),
        }
    }

    pub fn vec(
        arch: Arch,
        id: u8,
        width: u16,
        arrangement: Option<String>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            arch,
            class: RegClass::Vec,
            id,
            width,
            high_byte: false,
            is_sp: false,
            is_zero: false,
            arrangement,
            name: name.into(),
        }
    }

    pub fn special(arch: Arch, id: u8, width: u16, name: impl Into<String>) -> Self {
        Self {
            arch,
            class: RegClass::Special,
            id,
            width,
            high_byte: false,
            is_sp: false,
            is_zero: false,
            arrangement: None,
            name: name.into(),
        }
    }

    pub fn canonical_id(&self) -> (RegClass, u8, bool) {
        (self.class, self.id, self.is_sp)
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelocModifier {
    None,
    Lo12,
    Hi20,
    PcrelHi,
    PcrelLo,
}
crate::json_enum! {
    RelocModifier {
        None: "none",
        Lo12: "lo12",
        Hi20: "hi20",
        PcrelHi: "pcrel_hi",
        PcrelLo: "pcrel_lo",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SymbolRef {
    pub name: String,
    pub addend: i64,
    pub modifier: RelocModifier,
}
crate::json_struct! {
    SymbolRef {
        name: "name",
        addend: "addend",
        modifier: "modifier",
    }
}

impl SymbolRef {
    pub fn plain(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            addend: 0,
            modifier: RelocModifier::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemIndexMode {
    Offset,
    PreIndex,
    PostIndex,
}
crate::json_enum! {
    MemIndexMode {
        Offset: "offset",
        PreIndex: "pre_index",
        PostIndex: "post_index",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
    Uxtw,
    Sxtw,
    Sxtx,
}
crate::json_enum! {
    ShiftKind {
        Lsl: "lsl",
        Lsr: "lsr",
        Asr: "asr",
        Ror: "ror",
        Uxtw: "uxtw",
        Sxtw: "sxtw",
        Sxtx: "sxtx",
    }
}

impl ShiftKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "lsl" => Some(Self::Lsl),
            "lsr" => Some(Self::Lsr),
            "asr" => Some(Self::Asr),
            "ror" => Some(Self::Ror),
            "uxtw" => Some(Self::Uxtw),
            "sxtw" => Some(Self::Sxtw),
            "sxtx" => Some(Self::Sxtx),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lsl => "lsl",
            Self::Lsr => "lsr",
            Self::Asr => "asr",
            Self::Ror => "ror",
            Self::Uxtw => "uxtw",
            Self::Sxtw => "sxtw",
            Self::Sxtx => "sxtx",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CondCode {
    Eq,
    Ne,
    Cs,
    Cc,
    Mi,
    Pl,
    Vs,
    Vc,
    Hi,
    Ls,
    Ge,
    Lt,
    Gt,
    Le,
    Al,
}
crate::json_enum! {
    CondCode {
        Eq: "eq",
        Ne: "ne",
        Cs: "cs",
        Cc: "cc",
        Mi: "mi",
        Pl: "pl",
        Vs: "vs",
        Vc: "vc",
        Hi: "hi",
        Ls: "ls",
        Ge: "ge",
        Lt: "lt",
        Gt: "gt",
        Le: "le",
        Al: "al",
    }
}

impl CondCode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            "cs" | "hs" => Some(Self::Cs),
            "cc" | "lo" => Some(Self::Cc),
            "mi" => Some(Self::Mi),
            "pl" => Some(Self::Pl),
            "vs" => Some(Self::Vs),
            "vc" => Some(Self::Vc),
            "hi" => Some(Self::Hi),
            "ls" => Some(Self::Ls),
            "ge" => Some(Self::Ge),
            "lt" => Some(Self::Lt),
            "gt" => Some(Self::Gt),
            "le" => Some(Self::Le),
            "al" => Some(Self::Al),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Cs => "cs",
            Self::Cc => "cc",
            Self::Mi => "mi",
            Self::Pl => "pl",
            Self::Vs => "vs",
            Self::Vc => "vc",
            Self::Hi => "hi",
            Self::Ls => "ls",
            Self::Ge => "ge",
            Self::Lt => "lt",
            Self::Gt => "gt",
            Self::Le => "le",
            Self::Al => "al",
        }
    }

    pub const fn aarch64_bits(self) -> u32 {
        match self {
            Self::Eq => 0x0,
            Self::Ne => 0x1,
            Self::Cs => 0x2,
            Self::Cc => 0x3,
            Self::Mi => 0x4,
            Self::Pl => 0x5,
            Self::Vs => 0x6,
            Self::Vc => 0x7,
            Self::Hi => 0x8,
            Self::Ls => 0x9,
            Self::Ge => 0xa,
            Self::Lt => 0xb,
            Self::Gt => 0xc,
            Self::Le => 0xd,
            Self::Al => 0xe,
        }
    }

    pub const fn from_aarch64_bits(bits: u32) -> Option<Self> {
        match bits & 0xf {
            0x0 => Some(Self::Eq),
            0x1 => Some(Self::Ne),
            0x2 => Some(Self::Cs),
            0x3 => Some(Self::Cc),
            0x4 => Some(Self::Mi),
            0x5 => Some(Self::Pl),
            0x6 => Some(Self::Vs),
            0x7 => Some(Self::Vc),
            0x8 => Some(Self::Hi),
            0x9 => Some(Self::Ls),
            0xa => Some(Self::Ge),
            0xb => Some(Self::Lt),
            0xc => Some(Self::Gt),
            0xd => Some(Self::Le),
            0xe => Some(Self::Al),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MemAddr {
    pub size_hint: Option<u16>,
    pub base: Option<Reg>,
    pub index: Option<Reg>,
    pub scale: u8,
    pub disp: i64,
    pub symbol: Option<SymbolRef>,
    pub rip_relative: bool,
    pub index_mode: MemIndexMode,
    pub shift: Option<(ShiftKind, u8)>,
}
crate::json_struct! {
    MemAddr {
        size_hint: "size_hint",
        base: "base",
        index: "index",
        scale: "scale",
        disp: "disp",
        symbol: "symbol",
        rip_relative: "rip_relative",
        index_mode: "index_mode",
        shift: "shift",
    }
}

impl Default for MemAddr {
    fn default() -> Self {
        Self {
            size_hint: None,
            base: None,
            index: None,
            scale: 1,
            disp: 0,
            symbol: None,
            rip_relative: false,
            index_mode: MemIndexMode::Offset,
            shift: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Operand {
    Reg(Reg),
    Imm(i64),
    Mem(MemAddr),
    Label(String),
    Symbol(SymbolRef),
    ParamAlias(String),
    RetAlias,
    Cond(CondCode),
    Shift { kind: ShiftKind, amount: u8 },
    Barrier(String),
    SysReg(String),
}
crate::json_enum! {
    Operand {
        Reg: "Reg" (_),
        Imm: "Imm" (_),
        Mem: "Mem" (_),
        Label: "Label" (_),
        Symbol: "Symbol" (_),
        ParamAlias: "ParamAlias" (_),
        RetAlias: "RetAlias",
        Cond: "Cond" (_),
        Shift: "Shift" { kind: "kind", amount: "amount" },
        Barrier: "Barrier" (_),
        SysReg: "SysReg" (_),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    pub arch: Arch,
    pub mnemonic: String,
    pub operands: Vec<Operand>,
    pub lock: bool,
    pub span: Option<Span>,
    pub raw_bytes: Vec<u8>,
}
crate::json_struct! {
    Instruction {
        arch: "arch",
        mnemonic: "mnemonic",
        operands: "operands",
        lock: "lock",
        span: "span",
        raw_bytes: "raw_bytes" [default, skip_if = Vec::is_empty],
    }
}

impl Instruction {
    pub fn new(arch: Arch, mnemonic: impl Into<String>, operands: Vec<Operand>) -> Self {
        Self {
            arch,
            mnemonic: mnemonic.into(),
            operands,
            lock: false,
            span: None,
            raw_bytes: Vec::new(),
        }
    }

    pub fn with_span(mut self, span: Option<Span>) -> Self {
        self.span = span;
        self
    }

    pub fn with_lock(mut self, lock: bool) -> Self {
        self.lock = lock;
        self
    }
}

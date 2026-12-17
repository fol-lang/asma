use crate::target::{Arch, CallingConv};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiType {
    Void,
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Ptr,
}
crate::json_enum! {
    AbiType {
        Void: "void",
        Bool: "bool",
        I8: "i8",
        I16: "i16",
        I32: "i32",
        I64: "i64",
        U8: "u8",
        U16: "u16",
        U32: "u32",
        U64: "u64",
        F32: "f32",
        F64: "f64",
        Ptr: "ptr",
    }
}

impl AbiType {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "void" | "non" | "()" => Some(Self::Void),
            "bool" | "bol" => Some(Self::Bool),
            "i8" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "i64" | "int" => Some(Self::I64),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" => Some(Self::U32),
            "u64" => Some(Self::U64),
            "f32" => Some(Self::F32),
            "f64" | "flt" => Some(Self::F64),
            "ptr" | "usize" | "isize" => Some(Self::Ptr),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Bool => "bool",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Ptr => "ptr",
        }
    }

    pub const fn bit_width(self) -> u16 {
        match self {
            Self::Void => 0,
            Self::Bool | Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 | Self::Ptr => 64,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub const fn is_void(self) -> bool {
        matches!(self, Self::Void)
    }
}

impl fmt::Display for AbiType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbiParam {
    pub name: String,
    pub ty: AbiType,
}
crate::json_struct! {
    AbiParam {
        name: "name",
        ty: "ty",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbiSignature {
    pub params: Vec<AbiParam>,
    pub ret: AbiType,
    pub calling_conv: CallingConv,
}
crate::json_struct! {
    AbiSignature {
        params: "params",
        ret: "ret",
        calling_conv: "calling_conv",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbiLocation {
    Reg {
        arch: Arch,
        name: String,
        width: u16,
        is_fp: bool,
    },
    Stack {
        offset: i32,
        width: u16,
    },
}
crate::json_enum! {
    AbiLocation {
        Reg: "Reg" { arch: "arch", name: "name", width: "width", is_fp: "is_fp" },
        Stack: "Stack" { offset: "offset", width: "width" },
    }
}

impl AbiSignature {
    pub fn new(params: Vec<AbiParam>, ret: AbiType, calling_conv: CallingConv) -> Self {
        Self {
            params,
            ret,
            calling_conv,
        }
    }

    /// Assigns ABI register or stack slots for every parameter.
    pub fn param_locations(&self, arch: Arch) -> Vec<(String, AbiType, AbiLocation)> {
        let mut out = Vec::with_capacity(self.params.len());
        match self.calling_conv {
            CallingConv::SysV64 => {
                let gpr = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
                let gpr32 = ["edi", "esi", "edx", "ecx", "r8d", "r9d"];
                let gpr16 = ["di", "si", "dx", "cx", "r8w", "r9w"];
                let gpr8 = ["dil", "sil", "dl", "cl", "r8b", "r9b"];
                let mut gp_idx = 0usize;
                let mut fp_idx = 0usize;
                let mut stack_off = 8i32;
                for p in &self.params {
                    let loc = if p.ty.is_float() {
                        if fp_idx < 8 {
                            let name = format!("xmm{fp_idx}");
                            fp_idx += 1;
                            AbiLocation::Reg {
                                arch: Arch::X86_64,
                                name,
                                width: p.ty.bit_width(),
                                is_fp: true,
                            }
                        } else {
                            let off = stack_off;
                            stack_off += 8;
                            AbiLocation::Stack {
                                offset: off,
                                width: p.ty.bit_width(),
                            }
                        }
                    } else if gp_idx < gpr.len() {
                        let name = match p.ty.bit_width() {
                            8 => gpr8[gp_idx],
                            16 => gpr16[gp_idx],
                            32 => gpr32[gp_idx],
                            _ => gpr[gp_idx],
                        };
                        gp_idx += 1;
                        AbiLocation::Reg {
                            arch: Arch::X86_64,
                            name: name.to_string(),
                            width: p.ty.bit_width(),
                            is_fp: false,
                        }
                    } else {
                        let off = stack_off;
                        stack_off += 8;
                        AbiLocation::Stack {
                            offset: off,
                            width: p.ty.bit_width(),
                        }
                    };
                    out.push((p.name.clone(), p.ty, loc));
                }
            }
            CallingConv::Win64 => {
                let gpr = ["rcx", "rdx", "r8", "r9"];
                let gpr32 = ["ecx", "edx", "r8d", "r9d"];
                let gpr16 = ["cx", "dx", "r8w", "r9w"];
                let gpr8 = ["cl", "dl", "r8b", "r9b"];
                for (i, p) in self.params.iter().enumerate() {
                    let loc = if i < 4 {
                        if p.ty.is_float() {
                            AbiLocation::Reg {
                                arch: Arch::X86_64,
                                name: format!("xmm{i}"),
                                width: p.ty.bit_width(),
                                is_fp: true,
                            }
                        } else {
                            let name = match p.ty.bit_width() {
                                8 => gpr8[i],
                                16 => gpr16[i],
                                32 => gpr32[i],
                                _ => gpr[i],
                            };
                            AbiLocation::Reg {
                                arch: Arch::X86_64,
                                name: name.to_string(),
                                width: p.ty.bit_width(),
                                is_fp: false,
                            }
                        }
                    } else {
                        AbiLocation::Stack {
                            offset: 40 + ((i - 4) as i32) * 8,
                            width: p.ty.bit_width(),
                        }
                    };
                    out.push((p.name.clone(), p.ty, loc));
                }
            }
            CallingConv::Aapcs64 => {
                let mut gp_idx = 0usize;
                let mut fp_idx = 0usize;
                let mut stack_off = 0i32;
                for p in &self.params {
                    let loc = if p.ty.is_float() {
                        if fp_idx < 8 {
                            let prefix = if p.ty == AbiType::F32 { "s" } else { "d" };
                            let name = format!("{prefix}{fp_idx}");
                            fp_idx += 1;
                            AbiLocation::Reg {
                                arch: Arch::Aarch64,
                                name,
                                width: p.ty.bit_width(),
                                is_fp: true,
                            }
                        } else {
                            let off = stack_off;
                            stack_off += 8;
                            AbiLocation::Stack {
                                offset: off,
                                width: p.ty.bit_width(),
                            }
                        }
                    } else if gp_idx < 8 {
                        let prefix = if p.ty.bit_width() <= 32 { "w" } else { "x" };
                        let name = format!("{prefix}{gp_idx}");
                        gp_idx += 1;
                        AbiLocation::Reg {
                            arch: Arch::Aarch64,
                            name,
                            width: if p.ty.bit_width() <= 32 { 32 } else { 64 },
                            is_fp: false,
                        }
                    } else {
                        let off = stack_off;
                        stack_off += 8;
                        AbiLocation::Stack {
                            offset: off,
                            width: p.ty.bit_width(),
                        }
                    };
                    out.push((p.name.clone(), p.ty, loc));
                }
            }
            CallingConv::Lp64d => {
                let mut gp_idx = 0usize;
                let mut fp_idx = 0usize;
                let mut stack_off = 0i32;
                for p in &self.params {
                    let loc = if p.ty.is_float() {
                        if fp_idx < 8 {
                            let name = format!("fa{fp_idx}");
                            fp_idx += 1;
                            AbiLocation::Reg {
                                arch: Arch::Riscv64,
                                name,
                                width: p.ty.bit_width(),
                                is_fp: true,
                            }
                        } else {
                            let off = stack_off;
                            stack_off += 8;
                            AbiLocation::Stack {
                                offset: off,
                                width: p.ty.bit_width(),
                            }
                        }
                    } else if gp_idx < 8 {
                        let name = format!("a{gp_idx}");
                        gp_idx += 1;
                        AbiLocation::Reg {
                            arch: Arch::Riscv64,
                            name,
                            width: 64,
                            is_fp: false,
                        }
                    } else {
                        let off = stack_off;
                        stack_off += 8;
                        AbiLocation::Stack {
                            offset: off,
                            width: p.ty.bit_width(),
                        }
                    };
                    out.push((p.name.clone(), p.ty, loc));
                }
            }
            CallingConv::Naked => {
                let _ = arch;
            }
        }
        out
    }

    /// Returns the ABI return register location when the return type is non-void.
    pub fn return_location(&self, arch: Arch) -> Option<AbiLocation> {
        if self.ret.is_void() || self.calling_conv == CallingConv::Naked {
            return None;
        }
        match arch {
            Arch::X86_64 => {
                if self.ret.is_float() {
                    Some(AbiLocation::Reg {
                        arch,
                        name: "xmm0".to_string(),
                        width: self.ret.bit_width(),
                        is_fp: true,
                    })
                } else {
                    let name = match self.ret.bit_width() {
                        8 => "al",
                        16 => "ax",
                        32 => "eax",
                        _ => "rax",
                    };
                    Some(AbiLocation::Reg {
                        arch,
                        name: name.to_string(),
                        width: self.ret.bit_width(),
                        is_fp: false,
                    })
                }
            }
            Arch::Aarch64 => {
                if self.ret.is_float() {
                    let name = if self.ret == AbiType::F32 { "s0" } else { "d0" };
                    Some(AbiLocation::Reg {
                        arch,
                        name: name.to_string(),
                        width: self.ret.bit_width(),
                        is_fp: true,
                    })
                } else {
                    let name = if self.ret.bit_width() <= 32 { "w0" } else { "x0" };
                    Some(AbiLocation::Reg {
                        arch,
                        name: name.to_string(),
                        width: if self.ret.bit_width() <= 32 { 32 } else { 64 },
                        is_fp: false,
                    })
                }
            }
            Arch::Riscv64 => {
                if self.ret.is_float() {
                    Some(AbiLocation::Reg {
                        arch,
                        name: "fa0".to_string(),
                        width: self.ret.bit_width(),
                        is_fp: true,
                    })
                } else {
                    Some(AbiLocation::Reg {
                        arch,
                        name: "a0".to_string(),
                        width: 64,
                        is_fp: false,
                    })
                }
            }
        }
    }
}

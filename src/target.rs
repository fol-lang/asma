use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Arch {
    X86_64,
    Aarch64,
    Riscv64,
}
crate::json_enum! {
    Arch {
        X86_64: "x86_64",
        Aarch64: "aarch64",
        Riscv64: "riscv64",
    }
}

impl Arch {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "x86_64" | "x64" | "amd64" => Some(Self::X86_64),
            "aarch64" | "arm64" => Some(Self::Aarch64),
            "riscv64" | "riscv64gc" | "rv64" | "rv64gc" => Some(Self::Riscv64),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Riscv64 => "riscv64",
        }
    }

    pub const fn default_calling_conv(self) -> CallingConv {
        match self {
            Self::X86_64 => CallingConv::SysV64,
            Self::Aarch64 => CallingConv::Aapcs64,
            Self::Riscv64 => CallingConv::Lp64d,
        }
    }

    pub const fn code_alignment(self) -> u64 {
        match self {
            Self::X86_64 => 16,
            Self::Aarch64 => 4,
            Self::Riscv64 => 4,
        }
    }
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ObjectFormat {
    Elf,
    MachO,
    Coff,
}
crate::json_enum! {
    ObjectFormat {
        Elf: "elf",
        MachO: "mach_o",
        Coff: "coff",
    }
}

impl ObjectFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Elf => "elf",
            Self::MachO => "macho",
            Self::Coff => "coff",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CallingConv {
    SysV64,
    Win64,
    Aapcs64,
    Lp64d,
    Naked,
}
crate::json_enum! {
    CallingConv {
        SysV64: "sys_v64",
        Win64: "win64",
        Aapcs64: "aapcs64",
        Lp64d: "lp64d",
        Naked: "naked",
    }
}

impl CallingConv {
    pub fn parse_for_arch(raw: &str, arch: Arch) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "c" | "default" => Some(arch.default_calling_conv()),
            "sysv64" | "sysv" => Some(Self::SysV64),
            "win64" | "ms64" => Some(Self::Win64),
            "aapcs64" | "arm64" => Some(Self::Aapcs64),
            "lp64d" | "lp64" | "riscv64" => Some(Self::Lp64d),
            "naked" | "raw" => Some(Self::Naked),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SysV64 => "sysv64",
            Self::Win64 => "win64",
            Self::Aapcs64 => "aapcs64",
            Self::Lp64d => "lp64d",
            Self::Naked => "naked",
        }
    }

    pub const fn is_compatible_with(self, arch: Arch) -> bool {
        match (self, arch) {
            (Self::Naked, _) => true,
            (Self::SysV64 | Self::Win64, Arch::X86_64) => true,
            (Self::Aapcs64, Arch::Aarch64) => true,
            (Self::Lp64d, Arch::Riscv64) => true,
            _ => false,
        }
    }
}

impl fmt::Display for CallingConv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetSpec {
    pub arch: Arch,
    pub format: ObjectFormat,
    pub calling_conv: CallingConv,
}
crate::json_struct! {
    TargetSpec {
        arch: "arch",
        format: "format",
        calling_conv: "calling_conv",
    }
}

impl TargetSpec {
    pub const X86_64_LINUX_ELF: Self = Self {
        arch: Arch::X86_64,
        format: ObjectFormat::Elf,
        calling_conv: CallingConv::SysV64,
    };

    pub const AARCH64_LINUX_ELF: Self = Self {
        arch: Arch::Aarch64,
        format: ObjectFormat::Elf,
        calling_conv: CallingConv::Aapcs64,
    };

    pub const RISCV64_ELF: Self = Self {
        arch: Arch::Riscv64,
        format: ObjectFormat::Elf,
        calling_conv: CallingConv::Lp64d,
    };

    pub const X86_64_DARWIN_MACHO: Self = Self {
        arch: Arch::X86_64,
        format: ObjectFormat::MachO,
        calling_conv: CallingConv::SysV64,
    };

    pub const AARCH64_DARWIN_MACHO: Self = Self {
        arch: Arch::Aarch64,
        format: ObjectFormat::MachO,
        calling_conv: CallingConv::Aapcs64,
    };

    pub const X86_64_WINDOWS_COFF: Self = Self {
        arch: Arch::X86_64,
        format: ObjectFormat::Coff,
        calling_conv: CallingConv::Win64,
    };

    pub fn host() -> Option<Self> {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            Some(Self::X86_64_LINUX_ELF)
        }
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            Some(Self::AARCH64_LINUX_ELF)
        }
        #[cfg(all(target_arch = "riscv64", target_os = "linux"))]
        {
            Some(Self::RISCV64_ELF)
        }
        #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
        {
            Some(Self::X86_64_DARWIN_MACHO)
        }
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            Some(Self::AARCH64_DARWIN_MACHO)
        }
        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        {
            Some(Self::X86_64_WINDOWS_COFF)
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_os = "linux"),
            all(target_arch = "aarch64", target_os = "linux"),
            all(target_arch = "riscv64", target_os = "linux"),
            all(target_arch = "x86_64", target_os = "macos"),
            all(target_arch = "aarch64", target_os = "macos"),
            all(target_arch = "x86_64", target_os = "windows"),
        )))]
        {
            None
        }
    }

    pub fn from_triple(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "host" | "native") {
            return Self::host();
        }
        if let Some(arch) = Arch::parse(&lower) {
            return Some(Self {
                arch,
                format: ObjectFormat::Elf,
                calling_conv: arch.default_calling_conv(),
            });
        }
        let arch = if lower.starts_with("x86_64") || lower.starts_with("amd64") {
            Arch::X86_64
        } else if lower.starts_with("aarch64") || lower.starts_with("arm64") {
            Arch::Aarch64
        } else if lower.starts_with("riscv64") || lower.starts_with("rv64") {
            Arch::Riscv64
        } else {
            return None;
        };
        let (format, calling_conv) = if lower.contains("darwin") || lower.contains("macos") {
            (ObjectFormat::MachO, arch.default_calling_conv())
        } else if lower.contains("windows") || lower.contains("msvc") || lower.contains("mingw") {
            let cc = match arch {
                Arch::X86_64 => CallingConv::Win64,
                _ => arch.default_calling_conv(),
            };
            (ObjectFormat::Coff, cc)
        } else {
            (ObjectFormat::Elf, arch.default_calling_conv())
        };
        Some(Self {
            arch,
            format,
            calling_conv,
        })
    }

    pub const fn leading_underscore_symbols(self) -> bool {
        matches!(self.format, ObjectFormat::MachO)
    }
}

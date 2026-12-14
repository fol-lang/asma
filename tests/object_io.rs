use asma::ir::{
    AssembledModule, AssembledSection, DefinedSymbol, RelocKind, Relocation, SectionKind,
};
use asma::object::{emit_object, read_object};
use asma::target::{Arch, ObjectFormat, TargetSpec};

#[test]
fn emits_and_reads_elf_objects_for_all_three_arches() {
    let cases = [
        (TargetSpec::X86_64_LINUX_ELF, vec![0xc3u8], RelocKind::X86Plt32),
        (
            TargetSpec::AARCH64_LINUX_ELF,
            0xd65f_03c0u32.to_le_bytes().to_vec(),
            RelocKind::Aarch64Call26,
        ),
        (
            TargetSpec::RISCV64_ELF,
            0x0000_8067u32.to_le_bytes().to_vec(),
            RelocKind::RiscvCallPlt,
        ),
    ];

    for (target, code, reloc_kind) in cases {
        let assembled = AssembledModule {
            arch: target.arch,
            sections: vec![AssembledSection {
                name: ".text".to_string(),
                kind: SectionKind::Text,
                align: target.arch.code_alignment(),
                bytes: code.clone(),
                symbols: vec![DefinedSymbol {
                    name: "demo_fn".to_string(),
                    offset: 0,
                    size: code.len() as u64,
                    export: true,
                    is_function: true,
                }],
                relocations: vec![Relocation {
                    offset: 0,
                    symbol: "ext_helper".to_string(),
                    kind: reloc_kind,
                    addend: 0,
                }],
            }],
        };
        let bytes = emit_object(&assembled, target).expect("emit elf");
        let decoded = read_object(&bytes).expect("read elf");
        assert_eq!(decoded.arch, target.arch);
        assert_eq!(decoded.format, ObjectFormat::Elf);
        assert!(decoded
            .symbols
            .iter()
            .any(|s| s.name == "demo_fn" && s.is_function && s.is_global));
        let text = decoded
            .sections
            .iter()
            .find(|s| s.is_text)
            .expect("text section");
        assert_eq!(text.data, code);
        assert_eq!(text.relocations.len(), 1);
        assert_eq!(text.relocations[0].symbol, "ext_helper");
    }
}

#[test]
fn emits_and_reads_macho_and_coff_objects() {
    for target in [
        TargetSpec::X86_64_DARWIN_MACHO,
        TargetSpec::AARCH64_DARWIN_MACHO,
        TargetSpec::X86_64_WINDOWS_COFF,
    ] {
        let code = match target.arch {
            Arch::X86_64 => vec![0x90, 0xc3],
            Arch::Aarch64 => 0xd65f_03c0u32.to_le_bytes().to_vec(),
            Arch::Riscv64 => 0x0000_8067u32.to_le_bytes().to_vec(),
        };
        let assembled = AssembledModule {
            arch: target.arch,
            sections: vec![AssembledSection {
                name: ".text".to_string(),
                kind: SectionKind::Text,
                align: target.arch.code_alignment(),
                bytes: code.clone(),
                symbols: vec![DefinedSymbol {
                    name: "smoke".to_string(),
                    offset: 0,
                    size: code.len() as u64,
                    export: true,
                    is_function: true,
                }],
                relocations: Vec::new(),
            }],
        };
        let bytes = emit_object(&assembled, target).expect("emit obj");
        let decoded = read_object(&bytes).expect("read obj");
        assert_eq!(decoded.arch, target.arch);
        assert_eq!(decoded.format, target.format);
        let expected_sym = if target.leading_underscore_symbols() {
            "_smoke"
        } else {
            "smoke"
        };
        assert!(decoded.symbols.iter().any(|s| s.name == expected_sym));
    }
}

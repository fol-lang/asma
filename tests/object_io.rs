mod common;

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
                unwinds: Vec::new(),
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
                unwinds: Vec::new(),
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

#[test]
fn emits_valid_dwarf_eh_frame_verified_by_readelf_for_all_three_arches() {
    use std::process::Command;

    let cases = [
        (
            TargetSpec::X86_64_LINUX_ELF,
            r#"
.arch x86_64
.abi sysv64
.export fn leaf(x: i64) -> i64 {
    lea rax, [rdi + 1]
    ret
}
.export fn framed(x: i64) -> i64 {
    push rbp
    mov rbp, rsp
    push rbx
    sub rsp, 8
    mov rbx, rdi
    add rbx, 42
    mov rax, rbx
    add rsp, 8
    pop rbx
    pop rbp
    ret
}
"#,
        ),
        (
            TargetSpec::AARCH64_LINUX_ELF,
            r#"
.arch aarch64
.abi aapcs64
.export fn leaf(x: i64) -> i64 {
    add x0, x0, #1
    ret
}
.export fn framed(x: i64) -> i64 {
    stp x29, x30, [sp, #-32]!
    stp x19, x20, [sp, #16]
    mov x19, x0
    add x0, x19, #42
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret
}
"#,
        ),
        (
            TargetSpec::RISCV64_ELF,
            r#"
.arch riscv64
.abi lp64d
.export fn leaf(x: i64) -> i64 {
    addi a0, a0, 1
    ret
}
.export fn framed(x: i64) -> i64 {
    addi sp, sp, -32
    sd ra, 24(sp)
    sd s0, 16(sp)
    mv s0, a0
    addi a0, s0, 42
    ld s0, 16(sp)
    ld ra, 24(sp)
    addi sp, sp, 32
    ret
}
"#,
        ),
    ];

    let has_readelf = Command::new("readelf").arg("--version").output().is_ok();
    let dir = common::tempdir().unwrap();

    for (target, src) in cases {
        let obj_bytes = asma::assemble_source_to_object(src, target).expect("assemble with eh_frame");
        let decoded = read_object(&obj_bytes).expect("read object with eh_frame");
        assert!(
            decoded.sections.iter().any(|s| s.name == ".eh_frame" && !s.data.is_empty()),
            "missing .eh_frame section for {}",
            target.arch
        );

        if has_readelf {
            let path = dir.path().join(format!("eh_{}.o", target.arch));
            std::fs::write(&path, &obj_bytes).unwrap();
            let out = Command::new("readelf")
                .args(["--debug-dump=frames", path.to_str().unwrap()])
                .output()
                .expect("run readelf");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "readelf failed for {}:\nstderr: {stderr}\nstdout: {stdout}",
                target.arch
            );
            assert!(
                !stderr.to_lowercase().contains("warning")
                    && !stderr.to_lowercase().contains("error")
                    && !stdout.to_lowercase().contains("corrupt"),
                "readelf reported DWARF warning/error for {}:\nstderr: {stderr}\nstdout: {stdout}",
                target.arch
            );
            assert!(stdout.contains("CIE"), "missing CIE for {}:\n{stdout}", target.arch);
            assert_eq!(
                stdout.matches(" FDE ").count(),
                2,
                "expected 2 FDE entries for {}:\n{stdout}",
                target.arch
            );
            assert!(
                stdout.contains("DW_CFA_def_cfa_offset") && stdout.contains("DW_CFA_offset"),
                "expected CFI offset directives for {}:\n{stdout}",
                target.arch
            );
        }
    }
}

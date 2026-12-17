mod common;

use asma::analyze::analyze_module;
use asma::object::disassemble_object;
use asma::syntax::{format_module, parse_module};
use asma::target::TargetSpec;
use asma::{assemble_module, assemble_source_to_object};
use std::process::Command;

#[test]
fn catches_callee_saved_clobber_across_all_three_arches() {
    let x86 = r#"
.arch x86_64
.abi sysv64
.export fn bad(a: i64) -> i64 {
    mov rbx, $a
    mov $ret, rbx
    ret
}
"#;
    let rep = analyze_module(&parse_module(x86).unwrap());
    assert!(rep.has_errors());
    assert!(rep.diagnostics.iter().any(|d| d.code == "M2005" && d.message.contains("rbx")));

    let arm = r#"
.arch aarch64
.abi aapcs64
.export fn bad(a: i64) -> i64 {
    mov x19, $a
    mov $ret, x19
    ret
}
"#;
    let rep = analyze_module(&parse_module(arm).unwrap());
    assert!(rep.has_errors());
    assert!(rep.diagnostics.iter().any(|d| d.code == "M2005" && d.message.contains("x19")));

    let rv = r#"
.arch riscv64
.abi lp64d
.export fn bad(a: i64) -> i64 {
    mv s0, $a
    mv $ret, s0
    ret
}
"#;
    let rep = analyze_module(&parse_module(rv).unwrap());
    assert!(rep.has_errors());
    assert!(rep.diagnostics.iter().any(|d| d.code == "M2005" && d.message.contains("s0")));
}

#[test]
fn accepts_properly_saved_and_restored_callee_saved_registers() {
    let x86 = r#"
.arch x86_64
.abi sysv64
.export fn good(a: i64) -> i64 {
    push rbx
    mov rbx, $a
    add rbx, 1
    mov $ret, rbx
    pop rbx
    ret
}
"#;
    let rep = analyze_module(&parse_module(x86).unwrap());
    assert!(!rep.has_errors(), "unexpected diags: {:?}", rep.diagnostics);

    let arm = r#"
.arch aarch64
.abi aapcs64
.export fn good(a: i64) -> i64 {
    stp x19, x20, [sp, #-16]!
    mov x19, $a
    add $ret, x19, #1
    ldp x19, x20, [sp], #16
    ret
}
"#;
    let rep = analyze_module(&parse_module(arm).unwrap());
    assert!(!rep.has_errors(), "unexpected diags: {:?}", rep.diagnostics);

    let rv = r#"
.arch riscv64
.abi lp64d
.export fn good(a: i64) -> i64 {
    addi sp, sp, -16
    sd s0, 0(sp)
    mv s0, $a
    addi $ret, s0, 1
    ld s0, 0(sp)
    addi sp, sp, 16
    ret
}
"#;
    let rep = analyze_module(&parse_module(rv).unwrap());
    assert!(!rep.has_errors(), "unexpected diags: {:?}", rep.diagnostics);
}

#[test]
fn catches_stack_misalignment_unbalanced_ret_missing_ret_and_uninit_return() {
    let unaligned_call = r#"
.arch x86_64
.abi sysv64
.export fn bad_call() {
    call @helper
    ret
}
"#;
    let rep = analyze_module(&parse_module(unaligned_call).unwrap());
    assert!(rep.diagnostics.iter().any(|d| d.code == "M2006"));

    let unbalanced_ret = r#"
.arch x86_64
.abi sysv64
.export fn leak_stack() {
    sub rsp, 16
    ret
}
"#;
    let rep = analyze_module(&parse_module(unbalanced_ret).unwrap());
    assert!(rep.diagnostics.iter().any(|d| d.code == "M2007"));

    let missing_ret = r#"
.arch x86_64
.abi sysv64
.export fn no_ret(a: i64) -> i64 {
    mov rax, $a
}
"#;
    let rep = analyze_module(&parse_module(missing_ret).unwrap());
    assert!(rep.diagnostics.iter().any(|d| d.code == "M2010"));

    let uninit_ret = r#"
.arch x86_64
.abi sysv64
.export fn forget_rax(a: i64) -> i64 {
    mov rcx, $a
    ret
}
"#;
    let rep = analyze_module(&parse_module(uninit_ret).unwrap());
    assert!(rep.diagnostics.iter().any(|d| d.code == "M2008"));
}

#[test]
fn disassembles_object_file_back_to_canonical_asma_and_roundtrips() {
    let src = r#"
.arch x86_64
.abi sysv64
.export fn sum_up(n: i64) -> i64 {
    xor eax, eax
    cmp $n, 0
    jle .done
.loop:
    add rax, $n
    dec $n
    jnz .loop
.done:
    ret
}
"#;
    let obj = assemble_source_to_object(src, TargetSpec::X86_64_LINUX_ELF).expect("assemble");
    let dis_mod = disassemble_object(&obj, Some("sum_up")).expect("disassemble obj");
    let formatted = format_module(&dis_mod);
    assert!(formatted.contains("fn sum_up"), "formatted:\n{formatted}");
    assert!(formatted.contains(".L_"), "expected reconstructed label:\n{formatted}");

    let reparsed = parse_module(&formatted).expect("reparse disasm");
    let reasm = assemble_module(&reparsed).expect("reassemble");
    let orig = assemble_module(&parse_module(src).unwrap()).unwrap();
    assert_eq!(reasm.sections[0].bytes, orig.sections[0].bytes);
}

#[test]
fn cli_end_to_end_asm_check_disasm_inspect_roundtrip() {
    let dir = common::tempdir().expect("tempdir");
    let src_path = dir.path().join("demo.asm");
    let obj_path = dir.path().join("demo.o");
    std::fs::write(
        &src_path,
        ".arch x86_64\n.abi sysv64\n.export fn double(x: i64) -> i64 {\n    lea $ret, [$x + $x]\n    ret\n}\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_asma");
    assert!(Command::new(bin)
        .args(["check", src_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args([
            "asm",
            src_path.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    let dis = Command::new(bin)
        .args(["disasm", obj_path.to_str().unwrap(), "--annotated"])
        .output()
        .unwrap();
    assert!(dis.status.success());
    let dis_str = String::from_utf8_lossy(&dis.stdout);
    assert!(dis_str.contains("lea rax, [rdi + rdi]"), "got:\n{dis_str}");

    let insp = Command::new(bin)
        .args(["inspect", obj_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(insp.status.success());
    let insp_str = String::from_utf8_lossy(&insp.stdout);
    assert!(insp_str.contains("\"abi_compliant\": true"), "got:\n{insp_str}");

    assert!(Command::new(bin)
        .args(["roundtrip", src_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
}

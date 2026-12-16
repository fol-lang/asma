use asma::analyze::analyze_module;
use asma::arch::{aarch64, riscv64, x86_64};
use asma::assemble_module;
use asma::object::read_object;
use asma::syntax::{format_instruction, parse_module};
use std::process::Command;

fn clang_assemble_x86(body: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let s = dir.path().join("t.s");
    let o = dir.path().join("t.o");
    std::fs::write(&s, format!(".intel_syntax noprefix\n.text\n.globl f\nf:\n{body}\n")).unwrap();
    let out = Command::new("clang")
        .args(["-target", "x86_64-unknown-linux-gnu", "-c", s.to_str().unwrap(), "-o", o.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "clang failed: {}", String::from_utf8_lossy(&out.stderr));
    let parsed = read_object(&std::fs::read(&o).unwrap()).unwrap();
    parsed.sections.into_iter().find(|s| s.is_text).unwrap().data
}

#[test]
fn x86_64_tricky_addressing_high_regs_and_imm_boundaries_vs_clang() {
    let cases: &[&str] = &[
        // ModRM/SIB edge cases: [rbp], [r13], [rsp], [r12] with 0/neg/pos/32-bit displacements
        "mov rax, [rbp]",
        "mov rax, [r13]",
        "mov rax, [rbp - 8]",
        "mov rax, [r13 - 256]",
        "mov rax, [rsp]",
        "mov rax, [r12]",
        "mov rax, [r12 + 8]",
        "mov rax, [r12 + r13 * 8]",
        "mov rax, [r12 + r13 * 8 + 16]",
        "mov rax, [r12 + r13 * 8 - 128]",
        "mov rax, [r13 + r12 * 4]",
        "mov rax, [r13 + r12 * 4 + 256]",
        "mov rax, [rax * 4 + 16]",
        // High 8/16/32/64-bit regs + REX low-byte (spl/bpl/sil/dil)
        "mov r8b, dil",
        "mov sil, r15b",
        "mov r12b, spl",
        "mov bpl, r9b",
        "movzx r15, r8b",
        "movzx r14, byte ptr [r12 + r13]",
        "movzx r13, word ptr [r13]",
        "movsx r14, r12w",
        "movsx r15, dil",
        "movsxd r15, r14d",
        "cmovl r12, r13",
        "cmova r14, r15",
        "setne r15b",
        "setl sil",
        "bswap r15",
        "bswap r12d",
        "popcnt r14, r15",
        "tzcnt r12, r13",
        "lzcnt r10, r11",
        // Immediate width boundaries: i8::MIN, i8::MAX, -129, 128, i32::MIN, i32::MAX, i64::MIN, i64::MAX
        "add rax, -128",
        "add rax, 127",
        "add rax, -129",
        "add rax, 128",
        "sub r12, -128",
        "sub r12, 128",
        "mov rax, -1",
        "mov rax, -2147483648",
        "mov rax, 2147483647",
        "mov rax, 2147483648",
        "mov rax, -2147483649",
        "mov rax, 9223372036854775807",
        "mov rax, -9223372036854775808",
        "mov r15, -9223372036854775808",
        // VEX + SIB edge cases with high base/index registers
        "vmovupd ymm12, [r12 + r13 * 8]",
        "vmovupd ymm13, [r13]",
        "vfmadd231pd ymm14, ymm15, [r12 + r13 * 8 + 32]",
        "shrx r15, r14, r13",
        "mulx r14, r15, [r12 + r13 * 8 + 128]",
        "rorx r15, r14, 63",
        "ret",
    ];

    let mut body = String::from(".arch x86_64\n.abi naked\n.export fn f() {\n");
    for c in cases {
        body.push_str("    ");
        body.push_str(c);
        body.push('\n');
    }
    body.push_str("}\n");

    let module = parse_module(&body).expect("parse edge cases");
    let assembled = assemble_module(&module).expect("assemble edge cases");
    let got = &assembled.sections[0].bytes;
    let exp = clang_assemble_x86(&cases.join("\n"));

    if got != &exp {
        // Isolate exact failing instruction(s)
        for c in cases {
            let single = format!(".arch x86_64\n.abi naked\n.export fn f() {{\n    {c}\n}}\n");
            let g = assemble_module(&parse_module(&single).unwrap()).unwrap().sections[0].bytes.clone();
            let e = clang_assemble_x86(c);
            assert_eq!(g, e, "mismatch on `{c}`:\n  got: {:02x?}\n  exp: {:02x?}", g, e);
        }
    }

    // Round-trip every single instruction
    let decoded = x86_64::disassemble_bytes(got).expect("disassemble edge cases");
    assert_eq!(decoded.len(), cases.len());
    let mut rt = String::from(".arch x86_64\n.abi naked\n.export fn f() {\n");
    for inst in &decoded {
        rt.push_str("    ");
        rt.push_str(&format_instruction(inst));
        rt.push('\n');
    }
    rt.push_str("}\n");
    let rt_bytes = assemble_module(&parse_module(&rt).expect("reparse")).expect("reassemble").sections[0].bytes.clone();
    assert_eq!(&rt_bytes, got, "round-trip drifted on tricky addressing/high regs!");
}

#[test]
fn fuzz_disassemblers_and_parser_never_panic() {
    // Deterministic xorshift64* PRNG so fuzz failures are 100% reproducible
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || -> u64 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };

    // 1. Fuzz all 3 disassemblers with 3,000 random byte buffers (lengths 0..=24)
    for _ in 0..3000 {
        let len = (next() % 25) as usize;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push((next() & 0xff) as u8);
        }
        let _ = x86_64::disassemble_bytes(&buf);
        let _ = aarch64::disassemble_bytes(&buf);
        let _ = riscv64::disassemble_bytes(&buf);
    }

    // 2. Fuzz parser + analyzer with malformed / hostile .asm inputs
    let hostile: &[&str] = &[
        "",
        "   \n\t;  ",
        ".arch",
        ".arch unknown_cpu",
        ".abi",
        ".export",
        ".export fn",
        ".export fn f(",
        ".export fn f(x: ) -> i64 { ret }",
        ".export fn f(x: i64) -> i64 {",
        ".export fn f(x: i64) -> i64 { mov [rax + rbx * 9999999999999999999999999], rcx }",
        ".export fn f(x: i64) -> i64 { mov rax, 999999999999999999999999999999999999999 }",
        ".export fn f(x: i64) -> i64 { mov rax, -999999999999999999999999999999999999999 }",
        ".export fn f(x: i64) -> i64 { mov rax, 0xzzzz }",
        ".export fn f(x: i64) -> i64 { mov [",
        ".export fn f(x: i64) -> i64 { mov [] }",
        ".export fn f(x: i64) -> i64 { add $nonexistent, $ret }",
        ".export fn f(x: i64) -> i64 { jmp .undefined_label; ret }",
        ".export fn f(x: i64) -> i64 { mov ah, r8b; ret }",
        ".export fn f(x: i64) -> i64 { mov rax, [rax + rsp * 2]; ret }",
        ".section .rodata\n.ascii \"unterminated string",
        ".section .rodata\n.byte 1, 2, , 4",
        "\0\0\0\0",
        "{{{{{{{{}}}}}}}}",
    ];
    for src in hostile {
        if let Ok(m) = parse_module(src) {
            let _ = analyze_module(&m);
            let _ = assemble_module(&m);
        }
    }
}

#[test]
fn x86_64_crc32_and_aes_memory_forms_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let cases: &[(&str, &str)] = &[
        ("crc32 eax, bl", "crc32 eax, bl"),
        ("crc32 eax, bx", "crc32 eax, bx"),
        ("crc32 eax, ebx", "crc32 eax, ebx"),
        ("crc32 rax, bl", "crc32 rax, bl"),
        ("crc32 rax, rbx", "crc32 rax, rbx"),
        ("crc32 r11d, r12b", "crc32 r11d, r12b"),
        ("crc32 r11, r12", "crc32 r11, r12"),
        ("crc32 eax, byte ptr [rdi + rcx]", "crc32 eax, byte ptr [rdi + rcx]"),
        ("crc32 eax, word ptr [rdi + rcx*2 + 4]", "crc32 eax, word ptr [rdi + rcx*2 + 4]"),
        ("crc32 eax, dword ptr [rdi + rcx*4]", "crc32 eax, dword ptr [rdi + rcx*4]"),
        ("crc32 rax, byte ptr [rdi + rcx]", "crc32 rax, byte ptr [rdi + rcx]"),
        ("crc32 rax, qword ptr [rdi + rcx*8 + 16]", "crc32 rax, qword ptr [rdi + rcx*8 + 16]"),
        ("aesenc xmm0, [rdi + 16]", "aesenc xmm0, xmmword ptr [rdi + 16]"),
        ("aesenclast xmm15, [r12 + r13*8]", "aesenclast xmm15, xmmword ptr [r12 + r13*8]"),
        ("cvtss2sd xmm0, xmm0", "cvtss2sd xmm0, xmm0"),
        ("cvtss2sd xmm12, xmm3", "cvtss2sd xmm12, xmm3"),
        ("cvtss2sd xmm0, [rdi + 4]", "cvtss2sd xmm0, dword ptr [rdi + 4]"),
        ("cvtsd2ss xmm0, xmm1", "cvtsd2ss xmm0, xmm1"),
        ("cvtsi2sd xmm0, eax", "cvtsi2sd xmm0, eax"),
        ("cvtsi2sd xmm12, r13", "cvtsi2sd xmm12, r13"),
        ("cvtsi2ss xmm1, rcx", "cvtsi2ss xmm1, rcx"),
        ("cvttsd2si eax, xmm0", "cvttsd2si eax, xmm0"),
        ("cvttsd2si r11, xmm12", "cvttsd2si r11, xmm12"),
        ("cvttss2si rdx, xmm2", "cvttss2si rdx, xmm2"),
    ];
    for (asma_line, clang_line) in cases {
        let src = format!(".arch x86_64\n.abi naked\nfn t() {{\n    {asma_line}\n}}\n");
        let module = parse_module(&src).unwrap_or_else(|e| panic!("parse '{asma_line}': {e}"));
        let assembled = assemble_module(&module).unwrap_or_else(|e| panic!("asm '{asma_line}': {e}"));
        let got = &assembled.sections[0].bytes;
        let expected = clang_assemble_x86(clang_line);
        assert_eq!(
            got, &expected,
            "byte mismatch on '{asma_line}': asma={got:02x?}, clang={expected:02x?}"
        );
        // Round-trip through disassembler
        let decoded = x86_64::disassemble_bytes(got)
            .unwrap_or_else(|e| panic!("decode '{asma_line}' ({got:02x?}): {e}"));
        assert_eq!(decoded.len(), 1, "decoded count for '{asma_line}'");
        let re_text = asma::syntax::format_instruction(&decoded[0]);
        let re_src = format!(".arch x86_64\n.abi naked\nfn t() {{\n    {re_text}\n}}\n");
        let re_mod = parse_module(&re_src).unwrap_or_else(|e| panic!("reparse '{re_text}': {e}"));
        let re_asm = assemble_module(&re_mod).unwrap_or_else(|e| panic!("reasm '{re_text}': {e}"));
        assert_eq!(&re_asm.sections[0].bytes, got, "roundtrip mismatch for '{asma_line}' -> '{re_text}'");
    }
}

#[test]
fn cfg_stack_balance_handles_multi_exit_and_catches_join_mismatch() {
    // Valid multi-exit function with callee-saved register saved once and restored on both exits
    let valid_src = r#"
.arch x86_64
.abi sysv64
.export fn multi_exit(x: i64) -> i64 {
    push rbx
    mov rbx, $x
    test rbx, rbx
    jz .early
    lea $ret, [rbx + 10]
    pop rbx
    ret
.early:
    mov $ret, 42
    pop rbx
    ret
}
"#;
    let m = parse_module(valid_src).expect("parse valid multi_exit");
    let report = analyze_module(&m);
    assert!(
        report.diagnostics.iter().all(|d| d.code != "M2007" && d.code != "M2005"),
        "expected valid multi_exit to pass ABI analysis, got: {:?}",
        report.diagnostics
    );

    // Invalid: early exit forgets to pop rbx -> must fail M2007
    let bad_early = r#"
.arch x86_64
.abi sysv64
.export fn bad_early(x: i64) -> i64 {
    push rbx
    test $x, $x
    jz .early
    mov $ret, $x
    pop rbx
    ret
.early:
    mov $ret, 0
    ret
}
"#;
    let m2 = parse_module(bad_early).expect("parse bad_early");
    let r2 = analyze_module(&m2);
    assert!(
        r2.diagnostics.iter().any(|d| d.code == "M2007"),
        "expected M2007 on unbalanced early exit, got: {:?}",
        r2.diagnostics
    );

    // Invalid: conflicting stack deltas merging at .join -> must fail M2007
    let bad_join = r#"
.arch x86_64
.abi sysv64
.export fn bad_join(x: i64) -> i64 {
    test $x, $x
    jz .join
    push rbx
.join:
    mov $ret, $x
    ret
}
"#;
    let m3 = parse_module(bad_join).expect("parse bad_join");
    let r3 = analyze_module(&m3);
    assert!(
        r3.diagnostics.iter().any(|d| d.code == "M2007"),
        "expected M2007 on mismatched join delta, got: {:?}",
        r3.diagnostics
    );
}

#[test]
fn native_stack_args_and_mutable_data_bss_execution() {
    if Command::new("cc").arg("--version").output().is_err() {
        return;
    }
    let asm_src = r#"
.arch x86_64
.abi sysv64

.section .data
.align 8
g_counter:
    .quad 100

.section .bss
.align 8
g_scratch:
    .zero 16

.section .text

.export fn sum8_leaf(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64) -> i64 {
    mov $ret, $a
    add $ret, $b
    add $ret, $c
    add $ret, $d
    add $ret, $e
    add $ret, $f
    add $ret, $g
    add $ret, $h
    ret
}

.export fn sum8_with_push(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64) -> i64 {
    push rbx
    push r12
    mov rbx, $g
    mov r12, $h
    mov $ret, $a
    add $ret, $b
    add $ret, $c
    add $ret, $d
    add $ret, $e
    add $ret, $f
    add $ret, rbx
    add $ret, r12
    pop r12
    pop rbx
    ret
}

.export fn sum10_f64(
    a: f64, b: f64, c: f64, d: f64, e: f64, f: f64, g: f64, h: f64, i: f64, j: f64
) -> f64 {
    addsd $a, $b
    addsd $a, $c
    addsd $a, $d
    addsd $a, $e
    addsd $a, $f
    addsd $a, $g
    addsd $a, $h
    addsd $a, $i
    addsd $a, $j
    ret
}

.export fn bump_globals(delta: i64) -> i64 {
    mov rax, [rip + @g_counter]
    add rax, $delta
    mov [rip + @g_counter], rax
    mov rcx, [rip + @g_scratch]
    add rcx, 1
    mov [rip + @g_scratch], rcx
    add rax, rcx
    ret
}
"#;
    let target = asma::target::TargetSpec::from_triple("x86_64-unknown-linux-gnu").unwrap();
    let obj_bytes = asma::assemble_source_to_object(asm_src, target).expect("assemble");
    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("stack_and_data.o");
    let c_path = dir.path().join("driver.c");
    let bin_path = dir.path().join("driver");
    std::fs::write(&obj_path, obj_bytes).unwrap();
    std::fs::write(
        &c_path,
        r#"
#include <stdint.h>
#include <stdio.h>
#include <math.h>
extern int64_t sum8_leaf(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
extern int64_t sum8_with_push(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
extern double sum10_f64(double,double,double,double,double,double,double,double,double,double);
extern int64_t bump_globals(int64_t);

int main(void) {
    int64_t s1 = sum8_leaf(1, 2, 3, 4, 5, 6, 70, 80);
    int64_t s2 = sum8_with_push(1, 2, 3, 4, 5, 6, 700, 800);
    double sf = sum10_f64(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 90.5, 100.25);
    int64_t g1 = bump_globals(5);
    int64_t g2 = bump_globals(10);
    if (s1 != 171) { fprintf(stderr, "s1=%ld\n", s1); return 1; }
    if (s2 != 1521) { fprintf(stderr, "s2=%ld\n", s2); return 2; }
    if (fabs(sf - 226.75) > 1e-9) { fprintf(stderr, "sf=%f\n", sf); return 3; }
    if (g1 != 106 || g2 != 117) { fprintf(stderr, "g1=%ld g2=%ld\n", g1, g2); return 4; }
    return 0;
}
"#,
    )
    .unwrap();
    let link = Command::new("cc")
        .args([c_path.to_str().unwrap(), obj_path.to_str().unwrap(), "-lm", "-o", bin_path.to_str().unwrap()])
        .output()
        .expect("cc link");
    assert!(link.status.success(), "cc failed: {}", String::from_utf8_lossy(&link.stderr));
    let run = Command::new(&bin_path).output().expect("run");
    assert!(run.status.success(), "driver failed ({:?}): {}", run.status.code(), String::from_utf8_lossy(&run.stderr));
}

#[test]
fn aarch64_range_checks_and_shifted_mov_match_clang() {
    // tbz bit index > 63 must fail M1012
    let bad_tbz = ".arch aarch64\n.abi naked\nfn f() {\n.l:\n  tbz x0, #64, .l\n}\n";
    let m = parse_module(bad_tbz).expect("parse bad_tbz");
    assert!(assemble_module(&m).is_err(), "tbz with bit #64 must error");

    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let obj_c = dir.path().join("a64.o");
    let out = Command::new("clang")
        .args(["-target", "aarch64-unknown-linux-gnu", "-c", "-x", "assembler", "-", "-o", obj_c.to_str().unwrap()])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(b".text\n  mov x0, #0x12340000\n  mov w1, #-1\n  mov x2, #-65536\n").unwrap();
            c.wait_with_output()
        })
        .unwrap();
    if !out.status.success() {
        return;
    }
    let raw = std::fs::read(&obj_c).unwrap();
    let parsed = asma::object::read_object(&raw).unwrap();
    let expected = parsed.sections.into_iter().find(|s| s.is_text).unwrap().data;

    let src = ".arch aarch64\n.abi naked\nfn f() {\n  mov x0, #0x12340000\n  mov w1, #-1\n  mov x2, #-65536\n}\n";
    let got = assemble_module(&parse_module(src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "aarch64 shifted/neg mov mismatch");
}

#[test]
fn x86_64_round2_mem_ops_lock_atomics_and_range_rejections() {
    // Out-of-i32-range 64-bit immediates must fail M1012 instead of silently truncating
    for bad in [
        "mov qword ptr [rdi], 0x100000000",
        "add qword ptr [rdi], 0x100000000",
        "test rax, 0x100000000",
        "test qword ptr [rdi], 0x100000000",
        "imul rax, rbx, 0x100000000",
        "imul rax, [rdi], 0x100000000",
    ] {
        let src = format!(".arch x86_64\n.abi naked\nfn t() {{\n    {bad}\n}}\n");
        let m = parse_module(&src).unwrap_or_else(|e| panic!("parse '{bad}': {e}"));
        assert!(assemble_module(&m).is_err(), "expected M1012 range error for '{bad}'");
    }

    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let cases: &[(&str, &str)] = &[
        ("xchg rax, r8", "xchg rax, r8"),
        ("xchg eax, r8d", "xchg eax, r8d"),
        ("pause", "pause"),
        ("test byte ptr [rdi + 4], 0x80", "test byte ptr [rdi + 4], 0x80"),
        ("test word ptr [r12], 0x1234", "test word ptr [r12], 0x1234"),
        ("test dword ptr [r13 + 8], 0x12345678", "test dword ptr [r13 + 8], 0x12345678"),
        ("test qword ptr [rdi + rcx*8], 0x7fff", "test qword ptr [rdi + rcx*8], 0x7fff"),
        ("imul r12, [r13 + r14*8 + 16], 7", "imul r12, qword ptr [r13 + r14*8 + 16], 7"),
        ("imul rax, [rdi], 1000", "imul rax, qword ptr [rdi], 1000"),
        ("shl qword ptr [rdi], 1", "shl qword ptr [rdi], 1"),
        ("shr dword ptr [rdi + 8], 5", "shr dword ptr [rdi + 8], 5"),
        ("sar byte ptr [r12], 2", "sar byte ptr [r12], 2"),
        ("rol qword ptr [r13], cl", "rol qword ptr [r13], cl"),
        ("lock xadd [rdi], rax", "lock xadd qword ptr [rdi], rax"),
        ("lock cmpxchg [rdi + 8], rcx", "lock cmpxchg qword ptr [rdi + 8], rcx"),
        ("lock add qword ptr [rdi], 1", "lock add qword ptr [rdi], 1"),
    ];
    for (asma_line, clang_line) in cases {
        let src = format!(".arch x86_64\n.abi naked\nfn t() {{\n    {asma_line}\n}}\n");
        let module = parse_module(&src).unwrap_or_else(|e| panic!("parse '{asma_line}': {e}"));
        let assembled = assemble_module(&module).unwrap_or_else(|e| panic!("asm '{asma_line}': {e}"));
        let got = &assembled.sections[0].bytes;
        let expected = clang_assemble_x86(clang_line);
        assert_eq!(got, &expected, "byte mismatch on '{asma_line}': asma={got:02x?}, clang={expected:02x?}");
    }
}

#[test]
fn disassembles_and_reassembles_real_clang_o2_x86_64_object() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let c_path = dir.path().join("real.c");
    let obj_path = dir.path().join("real.o");
    std::fs::write(
        &c_path,
        r#"
typedef long i64;
typedef unsigned long u64;
i64 fib(i64 n) { i64 a = 0, b = 1; for (i64 i = 0; i < n; i++) { i64 t = a + b; a = b; b = t; } return a; }
u64 gcd(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }
i64 sum_arr(const i64 *p, i64 n) { i64 s = 0; for (i64 i = 0; i < n; i++) s += p[i]; return s; }
u64 bitmix(u64 x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; return x; }
"#,
    )
    .unwrap();
    let st = Command::new("clang")
        .args([
            "-O2",
            "-fno-vectorize",
            "-fno-slp-vectorize",
            "-c",
            c_path.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .output()
        .expect("clang");
    assert!(st.status.success(), "clang failed: {}", String::from_utf8_lossy(&st.stderr));

    let raw = std::fs::read(&obj_path).unwrap();
    let module = asma::object::disassemble_object(&raw, None)
        .expect("disassemble real clang -O2 x86_64 object");
    assert!(module.functions().count() >= 4, "expected 4 functions");
    let text = asma::syntax::format_module(&module);
    let reparsed = parse_module(&text).expect("reparse formatted clang disassembly");
    let reassembled = assemble_module(&reparsed).expect("reassemble formatted clang disassembly");
    assert!(!reassembled.sections[0].bytes.is_empty());
}

#[test]
fn aarch64_round2_movi_fmadd_shifted_logical_and_fp_postindex_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let obj_c = dir.path().join("a64_r2.o");
    let out = Command::new("clang")
        .args(["-target", "aarch64-unknown-linux-gnu", "-c", "-x", "assembler", "-", "-o", obj_c.to_str().unwrap()])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin
                .take()
                .unwrap()
                .write_all(
                    b".text\n  movi d0, #0\n  ldr d1, [x0], #8\n  str d2, [x1, #-8]!\n  fmadd d0, d1, d2, d0\n  fmsub s3, s4, s5, s6\n  eor x8, x0, x0, lsr #33\n  and x9, x1, x2, lsl #4\n",
                )
                .unwrap();
            c.wait_with_output()
        })
        .unwrap();
    if !out.status.success() {
        return;
    }
    let raw = std::fs::read(&obj_c).unwrap();
    let expected = asma::object::read_object(&raw)
        .unwrap()
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .unwrap()
        .data;

    let src = r#"
.arch aarch64
.abi naked
fn t() {
    movi d0, #0
    ldr d1, [x0], #8
    str d2, [x1, #-8]!
    fmadd d0, d1, d2, d0
    fmsub s3, s4, s5, s6
    eor x8, x0, x0, lsr #33
    and x9, x1, x2, lsl #4
}
"#;
    let got = assemble_module(&parse_module(src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "aarch64 round2 instruction mismatch vs clang");
    let decoded = aarch64::disassemble_bytes(&got).expect("decode aarch64 round2");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch aarch64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "aarch64 round2 roundtrip mismatch:\n{re_src}");
}

#[test]
fn win64_xmm_save_restore_and_x86_leave_frame_pointer_abi() {
    let win_ok = r#"
.arch x86_64
.abi win64
fn save_xmm(a: f64) -> f64 {
    sub rsp, 40
    movaps [rsp], xmm6
    movdqu [rsp+16], xmm7
    movsd xmm6, xmm0
    addsd xmm6, xmm0
    movsd xmm7, xmm6
    movsd xmm0, xmm7
    movaps xmm6, [rsp]
    movdqu xmm7, [rsp+16]
    add rsp, 40
    ret
}
"#;
    let rep = analyze_module(&parse_module(win_ok).unwrap());
    assert!(
        rep.functions[0].abi_compliant,
        "valid Win64 XMM save/restore rejected: {:?}",
        rep.diagnostics
    );

    let win_bad = r#"
.arch x86_64
.abi win64
fn clobber_xmm(a: f64) -> f64 {
    movsd xmm6, xmm0
    movsd xmm0, xmm6
    ret
}
"#;
    let rep = analyze_module(&parse_module(win_bad).unwrap());
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "M2005"),
        "expected M2005 for unsaved Win64 xmm6: {:?}",
        rep.diagnostics
    );

    let leave_ok = r#"
.arch x86_64
.abi sysv64
fn frame_leave(x: i64) -> i64 {
    push rbx
    push rbp
    mov rbp, rsp
    sub rsp, 32
    mov rbx, rdi
    add rbx, 10
    mov rax, rbx
    leave
    pop rbx
    ret
}
"#;
    let rep = analyze_module(&parse_module(leave_ok).unwrap());
    assert!(
        rep.functions[0].abi_compliant,
        "valid frame-pointer leave rejected: {:?}",
        rep.diagnostics
    );

    let leave_bad = r#"
.arch x86_64
.abi sysv64
fn bad_leave(x: i64) -> i64 {
    sub rsp, 16
    mov rax, rdi
    leave
    ret
}
"#;
    let rep = analyze_module(&parse_module(leave_bad).unwrap());
    assert!(
        rep.diagnostics.iter().any(|d| d.code == "M2007"),
        "expected M2007 for leave without frame pointer setup: {:?}",
        rep.diagnostics
    );
}

#[test]
fn x86_64_round3_sse_cmpsd_andnpd_pshufd_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let intel = "\
cmpsd xmm0, xmm1, 1\n\
cmpss xmm2, xmm3, 2\n\
andnpd xmm0, xmm1\n\
andnps xmm4, xmm5\n\
pshufd xmm0, xmm1, 0xee\n\
shufpd xmm2, xmm3, 1\n";
    let expected = clang_assemble_x86(intel);
    let src = format!(".arch x86_64\n.abi naked\nfn t() {{\n{intel}}}\n");
    let got = assemble_module(&parse_module(&src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "x86_64 round3 SSE mismatch vs clang");

    // Also verify 0xa8 / 0xa9 short accumulator test decode + roundtrip
    let mut with_acc_test = got.clone();
    with_acc_test.extend_from_slice(&[0xa8, 0x0f, 0xa9, 0xff, 0x01, 0x00, 0x00]);
    let decoded = x86_64::disassemble_bytes(&with_acc_test).expect("decode round3 x86_64");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch x86_64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(&re_got[..got.len()], &got[..], "x86_64 round3 roundtrip mismatch:\n{re_src}");
}

#[test]
fn aarch64_round3_fp_compare_select_cvt_ubfx_and_fp_pair_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let obj_c = dir.path().join("a64_r3.o");
    let gas_src = concat!(
        ".text\n",
        "  fcmp d0, d2\n",
        "  fcmp d0, #0.0\n",
        "  fcsel d0, d1, d2, gt\n",
        "  fcvt s0, d0\n",
        "  fcvt d1, s0\n",
        "  fneg d2, d1\n",
        "  fabs d3, d2\n",
        "  ubfx w0, w1, #5, #9\n",
        "  sbfx x2, x3, #4, #12\n",
        "  stp d8, d9, [sp, #-16]!\n",
        "  ldp d8, d9, [sp], #16\n",
        "  movi v0.2d, #0\n",
        "  add v0.2d, v1.2d, v2.2d\n",
        "  addp d0, v0.2d\n",
    );
    let out = Command::new("clang")
        .args(["-target", "aarch64-unknown-linux-gnu", "-c", "-x", "assembler", "-", "-o", obj_c.to_str().unwrap()])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(gas_src.as_bytes()).unwrap();
            c.wait_with_output()
        })
        .unwrap();
    if !out.status.success() {
        return;
    }
    let raw = std::fs::read(&obj_c).unwrap();
    let expected = asma::object::read_object(&raw)
        .unwrap()
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .unwrap()
        .data;

    let src = r#"
.arch aarch64
.abi naked
fn t() {
    fcmp d0, d2
    fcmp d0, #0
    fcsel d0, d1, d2, gt
    fcvt s0, d0
    fcvt d1, s0
    fneg d2, d1
    fabs d3, d2
    ubfx w0, w1, #5, #9
    sbfx x2, x3, #4, #12
    stp d8, d9, [sp, #-16]!
    ldp d8, d9, [sp], #16
    movi v0.2d, #0
    add v0.2d, v1.2d, v2.2d
    addp d0, v0.2d
}
"#;
    let got = assemble_module(&parse_module(src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "aarch64 round3 mismatch vs clang");
    let decoded = aarch64::disassemble_bytes(&got).expect("decode aarch64 round3");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch aarch64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "aarch64 round3 roundtrip mismatch:\n{re_src}");
}

#[test]
fn riscv64_round3_rvc_quadrants_and_fp_sign_cvt_roundtrip() {
    // Exercise RV64C 16-bit instructions across quadrants 00, 01, 10:
    // c.addi16sp sp, -16 (0x1141), c.sdsp ra, 8(sp) (0xe406), c.bnez a0, +4 (0xe111),
    // c.srli a0, 1 (0x8105), c.sub a0, a1 (0x8d0d), c.ldsp ra, 8(sp) (0x60a2), c.ret (0x8082)
    let rvc_bytes: Vec<u8> = [0x1141u16, 0xe406, 0xe111, 0x8105, 0x8d0d, 0x60a2, 0x8082]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let decoded = asma::arch::riscv64::disassemble_bytes(&rvc_bytes).expect("decode RV64C sequence");
    let mnems: Vec<&str> = decoded.iter().map(|i| i.mnemonic.as_str()).collect();
    assert_eq!(mnems, vec!["addi", "sd", "bne", "srli", "sub", "ld", "ret"]);

    let fp_src = r#"
.arch riscv64
.abi naked
fn fp_ops() {
    fcvt.s.d fa0, fa0
    fcvt.d.s fa0, fa0
    fneg.d fa1, fa0
    fabs.d fa2, fa1
    fmin.d fa0, fa0, fa2
    fmax.d fa0, fa0, fa1
    fnmsub.d fa0, fa1, fa2, fa0
    ret
}
"#;
    let assembled = assemble_module(&parse_module(fp_src).unwrap()).unwrap();
    let bytes = &assembled.sections[0].bytes;
    let dec = asma::arch::riscv64::disassemble_bytes(bytes).expect("decode RV64 FP round3");
    let re_lines: Vec<String> = dec.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch riscv64\n.abi naked\nfn fp_ops() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_bytes = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(&re_bytes, bytes, "RV64 FP round3 roundtrip mismatch:\n{re_src}");
}

#[test]
fn x86_64_byte_word_sse2_ssse3_avx2_and_xgetbv_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let intel = "\
xgetbv\n\
pcmpeqb xmm0, xmm1\n\
pcmpeqb xmm8, [rdi + 16]\n\
pcmpgtb xmm2, xmm3\n\
pcmpeqw xmm4, xmm5\n\
pcmpeqd xmm6, xmm7\n\
pmovmskb eax, xmm0\n\
pmovmskb r10d, xmm12\n\
pshufb xmm0, xmm1\n\
pshufb xmm9, [rsi]\n\
punpcklbw xmm0, xmm1\n\
punpckhbw xmm2, xmm3\n\
punpcklwd xmm4, xmm5\n\
punpckhwd xmm6, xmm7\n\
pmullw xmm0, xmm1\n\
packuswb xmm2, xmm3\n\
paddb xmm0, xmm1\n\
psubb xmm2, xmm3\n\
paddw xmm4, xmm5\n\
psubw xmm6, xmm7\n\
pandn xmm0, xmm1\n\
pminub xmm2, xmm3\n\
pmaxub xmm4, xmm5\n\
psrlw xmm0, 8\n\
psraw xmm9, 4\n\
psllw xmm1, 3\n\
psrld xmm2, 16\n\
psrad xmm3, 7\n\
pslld xmm4, 5\n\
psrlq xmm5, 32\n\
psllq xmm10, 1\n\
movd xmm0, [rdi]\n\
movd [rsi], xmm0\n\
movq xmm1, [rdi + 8]\n\
movq [rsi + 8], xmm1\n\
vpbroadcastb ymm0, xmm1\n\
vpbroadcastb ymm8, [rdi]\n\
vpbroadcastb xmm2, xmm3\n\
vpbroadcastw ymm4, xmm5\n\
vpbroadcastd ymm6, [rsi + 4]\n\
vpbroadcastq ymm7, xmm0\n\
vpcmpeqb ymm0, ymm1, ymm2\n\
vpcmpeqb ymm8, ymm9, [rdi + 32]\n\
vpcmpgtb ymm3, ymm4, ymm5\n\
vpcmpeqw ymm6, ymm7, ymm0\n\
vpcmpeqd ymm1, ymm2, ymm3\n\
vpmovmskb eax, ymm0\n\
vpmovmskb r11d, ymm12\n\
vpmovmskb ecx, xmm5\n\
vpshufb ymm0, ymm1, ymm2\n\
vpshufb ymm9, ymm10, [rsi]\n\
vpunpcklbw ymm0, ymm1, ymm2\n\
vpunpckhbw ymm3, ymm4, ymm5\n\
vpunpcklwd ymm6, ymm7, ymm8\n\
vpunpckhwd ymm9, ymm10, ymm11\n\
vpmullw ymm0, ymm1, ymm2\n\
vpackuswb ymm3, ymm4, ymm5\n\
vpaddb ymm0, ymm1, ymm2\n\
vpsubb ymm3, ymm4, ymm5\n\
vpaddw ymm6, ymm7, ymm8\n\
vpsubw ymm9, ymm10, ymm11\n\
vpandn ymm0, ymm1, ymm2\n\
vpminub ymm3, ymm4, ymm5\n\
vpmaxub ymm6, ymm7, ymm8\n\
vpsrlw ymm0, ymm1, 8\n\
vpsraw ymm8, ymm9, 4\n\
vpsllw ymm2, ymm3, 3\n\
vpsrld ymm4, ymm5, 16\n\
vpsrad ymm6, ymm7, 7\n\
vpslld ymm10, ymm11, 5\n\
vpsrlq ymm0, ymm1, 32\n\
vpsllq ymm12, ymm13, 1\n\
vpshufd ymm0, ymm1, 0xee\n";
    let expected = clang_assemble_x86(intel);
    let src = format!(".arch x86_64\n.abi naked\nfn t() {{\n{intel}}}\n");
    let got = assemble_module(&parse_module(&src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "x86_64 byte/word SIMD mismatch vs clang");

    let decoded = x86_64::disassemble_bytes(&got).expect("decode byte/word SIMD");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch x86_64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "x86_64 byte/word SIMD roundtrip mismatch:\n{re_src}");
}

#[test]
fn aarch64_neon_byte_word_simd_matches_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let obj_c = dir.path().join("a64_neon_bytes.o");
    let gas_src = concat!(
        ".text\n",
        "  movi v0.16b, #0x1f\n",
        "  movi v1.8b, #0x7f\n",
        "  dup v2.16b, w0\n",
        "  dup v3.8h, w1\n",
        "  dup v4.2d, x2\n",
        "  cmeq v5.16b, v0.16b, v1.16b\n",
        "  cmgt v6.16b, v0.16b, v2.16b\n",
        "  cmhi v7.16b, v0.16b, v2.16b\n",
        "  cmhs v8.8h, v3.8h, v4.8h\n",
        "  and v0.16b, v5.16b, v6.16b\n",
        "  bic v1.16b, v6.16b, v5.16b\n",
        "  orr v2.16b, v0.16b, v1.16b\n",
        "  umin v3.16b, v0.16b, v1.16b\n",
        "  umax v4.16b, v0.16b, v1.16b\n",
        "  uqadd v5.16b, v0.16b, v1.16b\n",
        "  mul v6.8h, v3.8h, v4.8h\n",
        "  zip1 v7.16b, v0.16b, v1.16b\n",
        "  zip2 v8.16b, v0.16b, v1.16b\n",
        "  uzp1 v9.16b, v0.16b, v1.16b\n",
        "  uzp2 v10.16b, v0.16b, v1.16b\n",
        "  tbl v11.16b, {v0.16b}, v1.16b\n",
        "  umull v12.8h, v0.8b, v1.8b\n",
        "  umull2 v13.8h, v0.16b, v1.16b\n",
        "  uxtl v14.8h, v0.8b\n",
        "  uxtl2 v15.8h, v0.16b\n",
        "  uqxtn v0.8b, v14.8h\n",
        "  uqxtn2 v0.16b, v15.8h\n",
        "  ushr v1.8h, v14.8h, #8\n",
        "  shl v2.8h, v15.8h, #3\n",
        "  shrn v3.8b, v14.8h, #4\n",
        "  shrn2 v3.16b, v15.8h, #8\n",
        "  umaxv b4, v0.16b\n",
    );
    let out = Command::new("clang")
        .args(["-target", "aarch64-unknown-linux-gnu", "-c", "-x", "assembler", "-", "-o", obj_c.to_str().unwrap()])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(gas_src.as_bytes()).unwrap();
            c.wait_with_output()
        })
        .unwrap();
    if !out.status.success() {
        return;
    }
    let raw = std::fs::read(&obj_c).unwrap();
    let expected = asma::object::read_object(&raw)
        .unwrap()
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .unwrap()
        .data;

    let src = r#"
.arch aarch64
.abi naked
fn t() {
    movi v0.16b, #0x1f
    movi v1.8b, #0x7f
    dup v2.16b, w0
    dup v3.8h, w1
    dup v4.2d, x2
    cmeq v5.16b, v0.16b, v1.16b
    cmgt v6.16b, v0.16b, v2.16b
    cmhi v7.16b, v0.16b, v2.16b
    cmhs v8.8h, v3.8h, v4.8h
    and v0.16b, v5.16b, v6.16b
    bic v1.16b, v6.16b, v5.16b
    orr v2.16b, v0.16b, v1.16b
    umin v3.16b, v0.16b, v1.16b
    umax v4.16b, v0.16b, v1.16b
    uqadd v5.16b, v0.16b, v1.16b
    mul v6.8h, v3.8h, v4.8h
    zip1 v7.16b, v0.16b, v1.16b
    zip2 v8.16b, v0.16b, v1.16b
    uzp1 v9.16b, v0.16b, v1.16b
    uzp2 v10.16b, v0.16b, v1.16b
    tbl v11.16b, v0.16b, v1.16b
    umull v12.8h, v0.8b, v1.8b
    umull2 v13.8h, v0.16b, v1.16b
    uxtl v14.8h, v0.8b
    uxtl2 v15.8h, v0.16b
    uqxtn v0.8b, v14.8h
    uqxtn2 v0.16b, v15.8h
    ushr v1.8h, v14.8h, #8
    shl v2.8h, v15.8h, #3
    shrn v3.8b, v14.8h, #4
    shrn2 v3.16b, v15.8h, #8
    umaxv b4, v0.16b
}
"#;
    let got = assemble_module(&parse_module(src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "aarch64 NEON byte/word SIMD mismatch vs clang");
    let decoded = aarch64::disassemble_bytes(&got).expect("decode aarch64 NEON byte/word SIMD");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch aarch64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "aarch64 NEON byte/word SIMD roundtrip mismatch:\n{re_src}");
}

#[test]
fn riscv64_rvv_byte_word_simd_matches_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let obj_c = dir.path().join("rv64_rvv_bytes.o");
    let gas_src = concat!(
        ".text\n",
        "  vsetvli t0, a1, e8, m1, ta, ma\n",
        "  vsetvli t1, a1, e8, mf2, ta, ma\n",
        "  vle8.v v1, (a0)\n",
        "  vse8.v v1, (a0)\n",
        "  vle16.v v2, (a0)\n",
        "  vse16.v v2, (a0)\n",
        "  vle32.v v3, (a0)\n",
        "  vse32.v v3, (a0)\n",
        "  vmv.v.x v4, t2\n",
        "  vmv.v.i v5, 7\n",
        "  vadd.vv v6, v1, v4\n",
        "  vsub.vv v6, v1, v4\n",
        "  vrsub.vx v6, v1, t2\n",
        "  vand.vv v6, v1, v4\n",
        "  vor.vv v6, v1, v4\n",
        "  vxor.vv v6, v1, v4\n",
        "  vminu.vv v6, v1, v4\n",
        "  vmaxu.vv v6, v1, v4\n",
        "  vsaddu.vv v6, v1, v4\n",
        "  vrgather.vv v7, v1, v5\n",
        "  vmseq.vv v0, v1, v4\n",
        "  vmseq.vx v0, v1, t2\n",
        "  vmsgt.vx v2, v1, t2\n",
        "  vmsltu.vx v3, v1, t2\n",
        "  vmsgtu.vx v4, v1, t2\n",
        "  vmand.mm v0, v2, v3\n",
        "  vmandn.mm v0, v2, v3\n",
        "  vmor.mm v0, v2, v3\n",
        "  vmnand.mm v0, v2, v3\n",
        "  vcpop.m t3, v0\n",
        "  vfirst.m t4, v0\n",
        "  vzext.vf2 v8, v1\n",
        "  vmul.vv v8, v8, v10\n",
        "  vwmulu.vv v12, v1, v4\n",
        "  vadd.vx v12, v12, t2\n",
        "  vsrl.vi v12, v12, 8\n",
        "  vsll.vi v12, v12, 3\n",
        "  vnclipu.wi v14, v12, 8\n",
    );
    let out = Command::new("clang")
        .args([
            "-target",
            "riscv64-unknown-linux-gnu",
            "-march=rv64gcv",
            "-c",
            "-x",
            "assembler",
            "-",
            "-o",
            obj_c.to_str().unwrap(),
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(gas_src.as_bytes()).unwrap();
            c.wait_with_output()
        })
        .unwrap();
    if !out.status.success() {
        return;
    }
    let raw = std::fs::read(&obj_c).unwrap();
    let expected = asma::object::read_object(&raw)
        .unwrap()
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .unwrap()
        .data;

    let src = format!(".arch riscv64\n.abi naked\nfn t() {{\n{}}}\n", &gas_src[6..]);
    let got = assemble_module(&parse_module(&src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "riscv64 RVV byte/word SIMD mismatch vs clang");
    let decoded = asma::arch::riscv64::disassemble_bytes(&got).expect("decode riscv64 RVV byte/word SIMD");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch riscv64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "riscv64 RVV byte/word SIMD roundtrip mismatch:\n{re_src}");
}

#[test]
fn x86_64_crypto_ml_shuffle_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let intel = "\
pmaddubsw xmm0, xmm1\n\
pmaddubsw xmm8, [rdi + 16]\n\
pmaddwd xmm2, xmm3\n\
pmaddwd xmm9, [rsi]\n\
pclmulqdq xmm0, xmm1, 0x00\n\
pclmulqdq xmm10, [rdi + 32], 0x11\n\
vpmaddubsw ymm0, ymm1, ymm2\n\
vpmaddubsw ymm8, ymm9, [rdi + 32]\n\
vpmaddubsw xmm3, xmm4, xmm5\n\
vpmaddwd ymm0, ymm1, ymm2\n\
vpmaddwd ymm10, ymm11, [rsi]\n\
vpmaddwd xmm6, xmm7, xmm0\n\
vpermq ymm0, ymm1, 0x4e\n\
vpermq ymm9, [rdi + 32], 0xb1\n\
vperm2i128 ymm0, ymm1, ymm2, 0x20\n\
vperm2i128 ymm8, ymm9, [rsi], 0x31\n\
vpclmulqdq xmm0, xmm1, xmm2, 0x01\n\
vpclmulqdq xmm10, xmm11, [rdi], 0x10\n";
    let expected = clang_assemble_x86(intel);
    let src = format!(".arch x86_64\n.abi naked\nfn t() {{\n{intel}}}\n");
    let got = assemble_module(&parse_module(&src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "x86_64 crypto/ML/shuffle mismatch vs clang");

    let decoded = x86_64::disassemble_bytes(&got).expect("decode x86_64 crypto/ML/shuffle");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch x86_64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "x86_64 crypto/ML/shuffle roundtrip mismatch:\n{re_src}");
}

#[test]
fn aarch64_crc_aes_dotprod_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let obj_c = dir.path().join("a64_crypto_dp.o");
    let gas_src = concat!(
        ".text\n",
        "  crc32b w0, w1, w2\n",
        "  crc32h w3, w4, w5\n",
        "  crc32w w6, w7, w8\n",
        "  crc32x w9, w10, x11\n",
        "  crc32cb w0, w1, w2\n",
        "  crc32ch w3, w4, w5\n",
        "  crc32cw w6, w7, w8\n",
        "  crc32cx w9, w10, x11\n",
        "  aese v0.16b, v1.16b\n",
        "  aesd v2.16b, v3.16b\n",
        "  aesmc v4.16b, v5.16b\n",
        "  aesimc v6.16b, v7.16b\n",
        "  sdot v0.4s, v1.16b, v2.16b\n",
        "  sdot v3.2s, v4.8b, v5.8b\n",
        "  udot v6.4s, v7.16b, v8.16b\n",
        "  udot v9.2s, v10.8b, v11.8b\n",
    );
    let out = Command::new("clang")
        .args([
            "-target",
            "aarch64-unknown-linux-gnu",
            "-march=armv8.2-a+crc+crypto+dotprod",
            "-c",
            "-x",
            "assembler",
            "-",
            "-o",
            obj_c.to_str().unwrap(),
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(gas_src.as_bytes()).unwrap();
            c.wait_with_output()
        })
        .unwrap();
    if !out.status.success() {
        return;
    }
    let raw = std::fs::read(&obj_c).unwrap();
    let expected = asma::object::read_object(&raw)
        .unwrap()
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .unwrap()
        .data;

    let src = format!(".arch aarch64\n.abi naked\nfn t() {{\n{}}}\n", &gas_src[6..]);
    let got = assemble_module(&parse_module(&src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "aarch64 crc/aes/dotprod mismatch vs clang");
    let decoded = aarch64::disassemble_bytes(&got).expect("decode aarch64 crc/aes/dotprod");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch aarch64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "aarch64 crc/aes/dotprod roundtrip mismatch:\n{re_src}");
}

#[test]
fn riscv64_zbc_clmul_and_rvv_vwmacc_match_clang() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let obj_c = dir.path().join("rv64_zbc_vwmacc.o");
    let gas_src = concat!(
        ".text\n",
        "  clmul a0, a1, a2\n",
        "  clmulr a3, a4, a5\n",
        "  clmulh a6, a7, t0\n",
        "  vwmaccu.vv v8, v1, v2\n",
        "  vwmacc.vv v10, v3, v4\n",
    );
    let out = Command::new("clang")
        .args([
            "-target",
            "riscv64-unknown-linux-gnu",
            "-march=rv64gcv_zbc",
            "-c",
            "-x",
            "assembler",
            "-",
            "-o",
            obj_c.to_str().unwrap(),
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(gas_src.as_bytes()).unwrap();
            c.wait_with_output()
        })
        .unwrap();
    if !out.status.success() {
        return;
    }
    let raw = std::fs::read(&obj_c).unwrap();
    let expected = asma::object::read_object(&raw)
        .unwrap()
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .unwrap()
        .data;

    let src = format!(".arch riscv64\n.abi naked\nfn t() {{\n{}}}\n", &gas_src[6..]);
    let got = assemble_module(&parse_module(&src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(got, expected, "riscv64 Zbc/vwmacc mismatch vs clang");
    let decoded = asma::arch::riscv64::disassemble_bytes(&got).expect("decode riscv64 Zbc/vwmacc");
    let re_lines: Vec<String> = decoded.iter().map(asma::syntax::format_instruction).collect();
    let re_src = format!(".arch riscv64\n.abi naked\nfn t() {{\n{}\n}}\n", re_lines.join("\n"));
    let re_got = assemble_module(&parse_module(&re_src).unwrap()).unwrap().sections[0].bytes.clone();
    assert_eq!(re_got, got, "riscv64 Zbc/vwmacc roundtrip mismatch:\n{re_src}");
}

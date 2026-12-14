use asma::arch::x86_64::{assemble_function, disassemble_bytes};
use asma::object::{emit_object, read_object};
use asma::syntax::{format_function, format_module, parse_module};
use asma::target::TargetSpec;
use asma::{assemble_module, assemble_source_to_object};
use std::process::Command;

fn clang_assemble_x86_text(intel_asm: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("oracle.s");
    let obj_path = dir.path().join("oracle.o");
    let full = format!(".intel_syntax noprefix\n.text\n.globl oracle\noracle:\n{intel_asm}\n");
    std::fs::write(&src_path, full).expect("write asm");
    let out = Command::new("clang")
        .args([
            "-target",
            "x86_64-unknown-linux-gnu",
            "-c",
            src_path.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .output()
        .expect("run clang");
    assert!(
        out.status.success(),
        "clang failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let obj_bytes = std::fs::read(&obj_path).expect("read obj");
    let parsed = read_object(&obj_bytes).expect("parse oracle obj");
    parsed
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .expect("text section")
        .data
}

#[test]
fn differential_oracle_x86_64_core_and_sse() {
    let instructions = [
        "mov rax, rdi",
        "mov r8, r15",
        "mov eax, edi",
        "mov ax, si",
        "mov al, dil",
        "mov sil, r8b",
        "mov rax, 42",
        "mov rax, -1",
        "mov rax, 0x1122334455667788",
        "lea rax, [rdi + rsi*4 + 16]",
        "lea r9, [rbp]",
        "lea r10, [r13]",
        "lea r11, [rsp + 24]",
        "lea r12, [r12 + rcx*8 - 8]",
        "add rax, rbx",
        "add rax, 1",
        "add rax, 0x123456",
        "sub rsp, 32",
        "and rcx, 0xff",
        "or rdx, r9",
        "xor eax, eax",
        "cmp rdi, rsi",
        "test rax, rax",
        "imul rax, rdi",
        "imul rcx, rdx, 10",
        "imul r8, r9, 1000",
        "neg rax",
        "not rcx",
        "inc rdx",
        "dec r8",
        "shl rax, 1",
        "shl rax, 5",
        "shr rcx, cl",
        "sar rdx, 3",
        "rol r8, 7",
        "ror r9, 11",
        "movzx eax, dil",
        "movzx rax, word ptr [rsi + 2]",
        "movsx rax, sil",
        "movsxd rax, edi",
        "cmove rax, rcx",
        "cmovg r8, r9",
        "sete al",
        "setl r10b",
        "bswap rax",
        "bswap r11d",
        "bsf rax, rdi",
        "bsr rcx, rsi",
        "popcnt rax, rdi",
        "lzcnt rcx, rdi",
        "tzcnt rdx, rdi",
        "push rbp",
        "push r12",
        "pop r12",
        "pop rbp",
        "cqo",
        "cdq",
        "xchg rax, rcx",
        "lock xadd qword ptr [rdi], rsi",
        "lock cmpxchg qword ptr [rdi + 8], rdx",
        "lfence",
        "mfence",
        "sfence",
        "rdtsc",
        "cpuid",
        "syscall",
        "nop",
        "pause",
        "movsd xmm0, xmm1",
        "addsd xmm0, xmm1",
        "subsd xmm0, xmm2",
        "mulsd xmm0, xmm3",
        "divsd xmm0, xmm4",
        "sqrtsd xmm0, xmm8",
        "xorpd xmm0, xmm0",
        "pxor xmm1, xmm9",
        "movq xmm0, rax",
        "movq rax, xmm0",
        "crc32 eax, dil",
        "crc32 rax, rdi",
        "aesenc xmm0, xmm1",
        "unpckhpd xmm0, xmm1",
        "unpcklpd xmm2, xmm3",
        "haddpd xmm0, xmm1",
        "movhlps xmm0, xmm1",
        "ret",
    ];

    let body = instructions.join("\n    ");
    let asma_src = format!(".arch x86_64\n.abi naked\n.export fn oracle() {{\n    {body}\n}}\n");
    let module = parse_module(&asma_src).expect("parse asma");
    let func = module.functions().next().expect("fn");
    let asma_fn = assemble_function(func).expect("assemble asma");

    let clang_bytes = clang_assemble_x86_text(&instructions.join("\n"));
    assert_eq!(
        asma_fn.bytes, clang_bytes,
        "byte mismatch vs clang!\nasma:  {:02x?}\nclang: {:02x?}",
        asma_fn.bytes, clang_bytes
    );

    // Round-trip: decode -> format -> parse -> re-assemble == identical bytes
    let decoded = disassemble_bytes(&asma_fn.bytes).expect("disassemble");
    assert_eq!(decoded.len(), instructions.len());
    let mut rt_fn = func.clone();
    rt_fn.items = decoded
        .into_iter()
        .map(asma::ir::FunctionItem::Inst)
        .collect();
    let mut formatted = String::new();
    format_function(&mut formatted, &rt_fn, false);
    let rt_src = format!(".arch x86_64\n.abi naked\n{formatted}");
    let rt_mod = parse_module(&rt_src).expect("re-parse formatted asma");
    let rt_asm = assemble_function(rt_mod.functions().next().unwrap()).expect("re-assemble");
    assert_eq!(rt_asm.bytes, asma_fn.bytes, "round-trip bytes drifted!");
}

#[test]
fn x86_64_branch_relaxation_short_and_near() {
    let mut nops = String::new();
    for _ in 0..140 {
        nops.push_str("    nop\n");
    }
    let src = format!(
        ".arch x86_64\n.abi sysv64\n.export fn far_branch(x: i64) -> i64 {{\n\
         cmp $x, 0\n\
         je .far\n\
         {nops}\
         mov $ret, 1\n\
         ret\n\
         .far:\n\
         mov $ret, 99\n\
         ret\n\
         }}\n"
    );
    let module = parse_module(&src).expect("parse");
    let assembled = assemble_module(&module).expect("assemble");
    let code = &assembled.sections[0].bytes;
    // Near JE starts with 0F 84
    assert!(code.windows(2).any(|w| w == [0x0f, 0x84]));
    let formatted = format_module(&module);
    assert!(formatted.contains("far_branch"));
}

#[test]
fn native_x86_64_execution_via_cc_linker() {
    let src = r#"
.arch x86_64
.abi sysv64

.section .rodata, align=8
.sym const_bias:
    .u64 7

.section .text, align=16

.export fn add_bias(a: i64, b: i64) -> i64 {
    lea $ret, [$a + $b]
    add $ret, [rip + @const_bias]
    ret
}

.export fn fib_iter(n: i64) -> i64 {
    mov rax, 0
    mov rcx, 1
    cmp $n, 0
    jle .done
.loop:
    mov rdx, rax
    add rdx, rcx
    mov rax, rcx
    mov rcx, rdx
    dec $n
    jnz .loop
.done:
    ret
}

.export fn add_f64(x: f64, y: f64) -> f64 {
    addsd $x, $y
    ret
}
"#;
    let obj_bytes =
        assemble_source_to_object(src, TargetSpec::X86_64_LINUX_ELF).expect("assemble object");

    let dir = tempfile::tempdir().expect("tempdir");
    let obj_path = dir.path().join("kernels.o");
    let c_path = dir.path().join("harness.c");
    let bin_path = dir.path().join("harness");
    std::fs::write(&obj_path, obj_bytes).expect("write .o");
    std::fs::write(
        &c_path,
        r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int64_t add_bias(int64_t a, int64_t b);
extern int64_t fib_iter(int64_t n);
extern double add_f64(double x, double y);

int main(void) {
    if (add_bias(10, 25) != 42) { fprintf(stderr, "add_bias failed\n"); return 1; }
    if (fib_iter(10) != 55) { fprintf(stderr, "fib_iter failed\n"); return 2; }
    double d = add_f64(1.5, 2.75);
    if (d < 4.249 || d > 4.251) { fprintf(stderr, "add_f64 failed: %f\n", d); return 3; }
    return 0;
}
"#,
    )
    .expect("write C harness");

    let cc = Command::new("cc")
        .args([
            c_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("link with cc");
    assert!(
        cc.status.success(),
        "cc link failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let run = Command::new(&bin_path).output().expect("execute harness");
    assert!(
        run.status.success(),
        "execution failed (code {:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );

    let _ = emit_object;
}

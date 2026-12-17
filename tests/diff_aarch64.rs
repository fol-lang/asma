mod common;

use asma::arch::aarch64::{assemble_function, disassemble_bytes};
use asma::object::read_object;
use asma::syntax::{format_function, parse_module};
use std::process::Command;

fn clang_assemble_aarch64(asm_body: &str) -> Vec<u8> {
    let dir = common::tempdir().expect("tempdir");
    let src_path = dir.path().join("oracle.s");
    let obj_path = dir.path().join("oracle.o");
    let full = format!(".text\n.globl oracle\noracle:\n{asm_body}\n");
    std::fs::write(&src_path, full).expect("write asm");
    let out = Command::new("clang")
        .args([
            "-target",
            "aarch64-unknown-linux-gnu",
            "-c",
            src_path.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .output()
        .expect("run clang");
    assert!(
        out.status.success(),
        "clang aarch64 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let obj_bytes = std::fs::read(&obj_path).expect("read obj");
    let parsed = read_object(&obj_bytes).expect("parse obj");
    parsed
        .sections
        .into_iter()
        .find(|s| s.is_text)
        .expect("text")
        .data
}

#[test]
fn differential_oracle_aarch64_core_and_fp() {
    let instructions = [
        "mov x0, x1",
        "mov x2, sp",
        "movz x3, #0x1234",
        "movk x3, #0x5678, lsl #16",
        "movn x4, #7",
        "add x0, x1, x2",
        "add x0, x1, x2, lsl #3",
        "add x5, x6, #42",
        "adds x7, x8, #1, lsl #12",
        "sub sp, sp, #32",
        "subs x9, x10, x11",
        "cmp x0, #0",
        "neg x12, x13",
        "and x0, x1, x2",
        "and x0, x1, #0xff",
        "orr x3, x4, #0x00ff00ff00ff00ff",
        "eor x5, x6, x7",
        "bic x8, x9, x10",
        "tst x0, #1",
        "lsl x0, x1, #4",
        "lsr x2, x3, #5",
        "asr x4, x5, #6",
        "ror x6, x7, #7",
        "lsl x0, x1, x2",
        "lsr x3, x4, x5",
        "asr x6, x7, x8",
        "ror x9, x10, x11",
        "mul x0, x1, x2",
        "madd x0, x1, x2, x3",
        "msub x4, x5, x6, x7",
        "umulh x8, x9, x10",
        "smulh x11, x12, x13",
        "udiv x0, x1, x2",
        "sdiv x3, x4, x5",
        "clz x0, x1",
        "rbit x2, x3",
        "rev x4, x5",
        "csel x0, x1, x2, eq",
        "csinc x3, x4, x5, lt",
        "cset x0, ge",
        "cneg x1, x2, mi",
        "ldr x0, [x1, #16]",
        "str x2, [x3, #24]",
        "ldrb w4, [x5, #1]",
        "strh w6, [x7, #4]",
        "ldrsw x8, [x9, #8]",
        "ldr x0, [x1, #-16]!",
        "str x2, [x3], #16",
        "stp x29, x30, [sp, #-16]!",
        "ldp x29, x30, [sp], #16",
        "ldaxr x0, [x1]",
        "stlxr w2, x3, [x1]",
        "dmb ish",
        "dsb sy",
        "isb",
        "fadd d0, d1, d2",
        "fsub d3, d4, d5",
        "fmul s0, s1, s2",
        "fdiv d6, d7, d8",
        "fsqrt d0, d1",
        "fmov d0, x0",
        "cnt v0.8b, v0.8b",
        "addv b0, v0.8b",
        "ldr q0, [x0, #16]",
        "str q1, [x1, #32]",
        "eor v0.16b, v0.16b, v0.16b",
        "fadd v0.2d, v1.2d, v2.2d",
        "fsub v3.4s, v4.4s, v5.4s",
        "fmul v6.2d, v7.2d, v8.2d",
        "fmla v0.2d, v1.2d, v2.2d",
        "fmls v3.4s, v4.4s, v5.4s",
        "faddp d0, v0.2d",
        "fmov x1, d1",
        "svc #0",
        "nop",
        "ret",
    ];

    let body = instructions.join("\n    ");
    let asma_src = format!(".arch aarch64\n.abi naked\n.export fn oracle() {{\n    {body}\n}}\n");
    let module = parse_module(&asma_src).expect("parse aarch64");
    let func = module.functions().next().expect("fn");
    let asma_fn = assemble_function(func).expect("assemble aarch64");

    let clang_bytes = clang_assemble_aarch64(&instructions.join("\n"));
    assert_eq!(
        asma_fn.bytes, clang_bytes,
        "AArch64 byte mismatch vs clang!\nasma:  {:02x?}\nclang: {:02x?}",
        asma_fn.bytes, clang_bytes
    );

    // Round-trip: decode -> format -> parse -> re-assemble == identical bytes
    let decoded = disassemble_bytes(&asma_fn.bytes).expect("disassemble aarch64");
    assert_eq!(decoded.len(), instructions.len());
    let mut rt_fn = func.clone();
    rt_fn.items = decoded
        .into_iter()
        .map(asma::ir::FunctionItem::Inst)
        .collect();
    let mut formatted = String::new();
    format_function(&mut formatted, &rt_fn, false);
    let rt_src = format!(".arch aarch64\n.abi naked\n{formatted}");
    let rt_mod = parse_module(&rt_src).expect("re-parse aarch64");
    let rt_asm = assemble_function(rt_mod.functions().next().unwrap()).expect("re-assemble aarch64");
    assert_eq!(rt_asm.bytes, asma_fn.bytes, "AArch64 round-trip bytes drifted!");
}

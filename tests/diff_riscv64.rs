mod common;

use asma::arch::riscv64::{assemble_function, disassemble_bytes};
use asma::object::read_object;
use asma::syntax::{format_function, parse_module};
use std::process::Command;

fn clang_assemble_riscv64(asm_body: &str) -> Vec<u8> {
    let dir = common::tempdir().expect("tempdir");
    let src_path = dir.path().join("oracle.s");
    let obj_path = dir.path().join("oracle.o");
    let full = format!(".option norvc\n.text\n.globl oracle\noracle:\n{asm_body}\n");
    std::fs::write(&src_path, full).expect("write asm");
    let out = Command::new("clang")
        .args([
            "-target",
            "riscv64-unknown-linux-gnu",
            "-march=rv64imafdv_zbb",
            "-c",
            src_path.to_str().unwrap(),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .output()
        .expect("run clang");
    assert!(
        out.status.success(),
        "clang riscv64 failed: {}",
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
fn differential_oracle_riscv64_imafd_zbb() {
    let instructions = [
        "lui t0, 0x12345",
        "auipc t1, 0",
        "addi a0, a1, 42",
        "addiw a2, a3, -7",
        "slti t0, a0, 10",
        "sltiu t1, a0, 10",
        "xori t2, a0, 0xff",
        "ori t3, a0, 0x55",
        "andi t4, a0, 0x3f",
        "slli a0, a1, 5",
        "srli a2, a3, 3",
        "srai a4, a5, 2",
        "slliw t0, t1, 4",
        "srliw t2, t3, 2",
        "sraiw t4, t5, 1",
        "add a0, a1, a2",
        "sub a3, a4, a5",
        "sll t0, t1, t2",
        "slt t3, t4, t5",
        "sltu s0, s1, s2",
        "xor a0, a1, a2",
        "srl a3, a4, a5",
        "sra a6, a7, t0",
        "or t1, t2, t3",
        "and t4, t5, t6",
        "addw a0, a1, a2",
        "subw a3, a4, a5",
        "mul a0, a1, a2",
        "mulh t0, t1, t2",
        "mulhu t3, t4, t5",
        "div a0, a1, a2",
        "divu a3, a4, a5",
        "rem a6, a7, t0",
        "remu t1, t2, t3",
        "mulw a0, a1, a2",
        "divw a3, a4, a5",
        "ld t0, 16(sp)",
        "lw t1, 8(a0)",
        "lwu t2, 4(a0)",
        "lh t3, 2(a0)",
        "lb t4, 0(a0)",
        "sd t0, -16(sp)",
        "sw t1, 12(a0)",
        "sh t2, 2(a0)",
        "sb t3, 1(a0)",
        "lr.d.aq a0, 0(a1)",
        "sc.d.rl t0, a2, 0(a1)",
        "amoadd.d.aqrl a0, a2, 0(a1)",
        "amoswap.w a0, a2, 0(a1)",
        "clz a0, a1",
        "ctz a2, a3",
        "cpop a4, a5",
        "rev8 a6, a7",
        "rol t0, t1, t2",
        "ror t3, t4, t5",
        "fld fa0, 0(a0)",
        "fsd fa1, 8(a0)",
        "fadd.d fa0, fa1, fa2",
        "fsub.d fa3, fa4, fa5",
        "fmul.d fa0, fa1, fa2",
        "fdiv.d fa3, fa4, fa5",
        "fsqrt.d fa0, fa1",
        "feq.d a0, fa0, fa1",
        "fmv.x.d a0, fa0",
        "fmv.d.x fa0, a0",
        "fmadd.d fa0, fa1, fa2, fa3",
        "fmsub.d fa4, fa5, fa6, fa7",
        "fnmadd.d fa0, fa1, fa2, fa3",
        "vsetvli t0, a0, e64, m1, ta, ma",
        "vle64.v v0, (a0)",
        "vse64.v v1, (a1)",
        "vfmv.v.f v2, fa0",
        "vfadd.vv v3, v4, v5",
        "vfmul.vv v6, v7, v8",
        "vfmacc.vv v0, v1, v2",
        "vfredusum.vs v3, v4, v5",
        "vfmv.f.s fa0, v3",
        "mv a0, a1",
        "neg a2, a3",
        "not a4, a5",
        "seqz a6, a7",
        "snez t0, t1",
        "fence",
        "ecall",
        "nop",
        "ret",
    ];

    let body = instructions.join("\n    ");
    let asma_src = format!(".arch riscv64\n.abi naked\n.export fn oracle() {{\n    {body}\n}}\n");
    let module = parse_module(&asma_src).expect("parse riscv64");
    let func = module.functions().next().expect("fn");
    let asma_fn = assemble_function(func).expect("assemble riscv64");

    // Clang syntax uses `(a1)` instead of `0(a1)` for lr/sc/amo
    let clang_lines: Vec<String> = instructions
        .iter()
        .map(|line| {
            if line.starts_with("lr.") || line.starts_with("sc.") || line.starts_with("amo") {
                line.replace("0(", "(")
            } else {
                (*line).to_string()
            }
        })
        .collect();
    let clang_bytes = clang_assemble_riscv64(&clang_lines.join("\n"));
    assert_eq!(
        asma_fn.bytes, clang_bytes,
        "RISC-V 64 byte mismatch vs clang!\nasma:  {:02x?}\nclang: {:02x?}",
        asma_fn.bytes, clang_bytes
    );

    // Round-trip: decode -> format -> parse -> re-assemble == identical bytes
    let decoded = disassemble_bytes(&asma_fn.bytes).expect("disassemble riscv64");
    assert_eq!(decoded.len(), instructions.len());
    let mut rt_fn = func.clone();
    rt_fn.items = decoded
        .into_iter()
        .map(asma::ir::FunctionItem::Inst)
        .collect();
    let mut formatted = String::new();
    format_function(&mut formatted, &rt_fn, false);
    let rt_src = format!(".arch riscv64\n.abi naked\n{formatted}");
    let rt_mod = parse_module(&rt_src).expect("re-parse riscv64");
    let rt_asm = assemble_function(rt_mod.functions().next().unwrap()).expect("re-assemble riscv64");
    assert_eq!(rt_asm.bytes, asma_fn.bytes, "RISC-V 64 round-trip bytes drifted!");
}

#[test]
fn decodes_16bit_rvc_compressed_instructions() {
    // c.nop (0x0001), c.addi a0, 5 (0x0515), c.ret (0x8082)
    let bytes = [0x01, 0x00, 0x15, 0x05, 0x82, 0x80];
    let insts = disassemble_bytes(&bytes).expect("decode rvc");
    assert_eq!(insts.len(), 3);
    assert_eq!(insts[0].mnemonic, "nop");
    assert_eq!(insts[1].mnemonic, "addi");
    assert_eq!(insts[2].mnemonic, "ret");
}

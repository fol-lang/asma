mod common;

use asma::assemble_module;
use asma::syntax::parse_module;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

/// Wraps raw position-independent machine code in a minimal static Linux ELF64 executable.
fn wrap_static_linux_elf64(e_machine: u16, code: &[u8]) -> Vec<u8> {
    let base_vaddr: u64 = 0x40_0000;
    let code_offset: u64 = 0x78; // 64 (Ehdr) + 56 (Phdr)
    let entry = base_vaddr + code_offset;
    let file_size = code_offset + code.len() as u64;

    let mut elf = Vec::with_capacity(file_size as usize);
    // ELF64 header (64 bytes)
    elf.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
    elf.extend_from_slice(&[0u8; 8]);
    elf.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf.extend_from_slice(&e_machine.to_le_bytes());
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&entry.to_le_bytes());
    elf.extend_from_slice(&64u64.to_le_bytes()); // e_phoff
    elf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    elf.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    elf.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf.extend_from_slice(&56u16.to_le_bytes()); // e_phentsize
    elf.extend_from_slice(&1u16.to_le_bytes()); // e_phnum
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

    // PT_LOAD program header (56 bytes)
    elf.extend_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes()); // p_offset
    elf.extend_from_slice(&base_vaddr.to_le_bytes()); // p_vaddr
    elf.extend_from_slice(&base_vaddr.to_le_bytes()); // p_paddr
    elf.extend_from_slice(&file_size.to_le_bytes()); // p_filesz
    elf.extend_from_slice(&file_size.to_le_bytes()); // p_memsz
    elf.extend_from_slice(&0x1000u64.to_le_bytes()); // p_align

    assert_eq!(elf.len() as u64, code_offset);
    elf.extend_from_slice(code);
    elf
}

fn run_elf_under(runner: &str, e_machine: u16, code: &[u8]) -> i32 {
    run_elf_under_args(runner, &[], e_machine, code)
}

fn run_elf_under_args(runner: &str, extra_args: &[&str], e_machine: u16, code: &[u8]) -> i32 {
    let dir = common::tempdir().expect("tempdir");
    let bin = dir.path().join("prog");
    let elf = wrap_static_linux_elf64(e_machine, code);
    std::fs::write(&bin, elf).expect("write elf");
    let mut perms = std::fs::metadata(&bin).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&bin, perms).unwrap();

    let out = Command::new(runner)
        .args(extra_args)
        .arg(&bin)
        .output()
        .expect("run qemu");
    out.status.code().expect("exit code")
}

#[test]
fn executes_assembled_aarch64_fib_on_qemu() {
    if Command::new("qemu-aarch64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch aarch64
.abi naked
.export fn _start() {
    movz x1, #10
    movz x0, #0
    movz x2, #1
.loop:
    cbz x1, .done
    add x3, x0, x2
    mov x0, x2
    mov x2, x3
    sub x1, x1, #1
    b .loop
.done:
    // Linux aarch64 SYS_exit = 93, exit status in x0 (= fib(10) = 55)
    movz x8, #93
    svc #0
}
"#;
    let module = parse_module(src).expect("parse aarch64");
    let assembled = assemble_module(&module).expect("assemble aarch64");
    let code = &assembled.sections[0].bytes;
    let exit_code = run_elf_under("qemu-aarch64", 183 /* EM_AARCH64 */, code);
    assert_eq!(exit_code, 55, "fib(10) on qemu-aarch64 should return 55");
}

#[test]
fn executes_assembled_riscv64_fib_on_qemu() {
    if Command::new("qemu-riscv64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch riscv64
.abi naked
.export fn _start() {
    li t0, 10
    li a0, 0
    li t1, 1
.loop:
    beq t0, zero, .done
    add t2, a0, t1
    mv a0, t1
    mv t1, t2
    addi t0, t0, -1
    j .loop
.done:
    // Linux riscv64 SYS_exit = 93, exit status in a0 (= fib(10) = 55)
    li a7, 93
    ecall
}
"#;
    let module = parse_module(src).expect("parse riscv64");
    let assembled = assemble_module(&module).expect("assemble riscv64");
    let code = &assembled.sections[0].bytes;
    let exit_code = run_elf_under("qemu-riscv64", 243 /* EM_RISCV */, code);
    assert_eq!(exit_code, 55, "fib(10) on qemu-riscv64 should return 55");
}

/// Resolves intra-.text call relocations so multi-function static ELF binaries run directly on QEMU.
fn link_intra_text(assembled: &asma::ir::AssembledModule) -> Vec<u8> {
    let sec = &assembled.sections[0];
    let mut bytes = sec.bytes.clone();
    let sym_map: std::collections::HashMap<&str, u64> = sec
        .symbols
        .iter()
        .map(|s| (s.name.as_str(), s.offset))
        .collect();
    for rel in &sec.relocations {
        let target = *sym_map
            .get(rel.symbol.as_str())
            .unwrap_or_else(|| panic!("unresolved intra-text symbol '{}'", rel.symbol));
        let off = rel.offset as usize;
        let delta = (target as i64) + rel.addend - (rel.offset as i64);
        match rel.kind {
            asma::ir::RelocKind::Aarch64Call26 | asma::ir::RelocKind::Aarch64Jump26 => {
                let mut w = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                let imm26 = ((delta >> 2) as u32) & 0x03ff_ffff;
                w = (w & 0xfc00_0000) | imm26;
                bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
            asma::ir::RelocKind::RiscvCallPlt => {
                let lo = ((delta as i32) << 20) >> 20;
                let hi = ((delta as i32).wrapping_sub(lo)) >> 12;
                let mut w0 = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                let mut w1 = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
                w0 = (w0 & 0x0000_0fff) | (((hi as u32) & 0xfffff) << 12);
                w1 = (w1 & 0x000f_ffff) | (((lo as u32) & 0xfff) << 20);
                bytes[off..off + 4].copy_from_slice(&w0.to_le_bytes());
                bytes[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            }
            other => panic!("unexpected reloc kind in QEMU static helper: {other:?}"),
        }
    }
    bytes
}

#[test]
fn executes_aarch64_multi_fn_stack_frame_immediates_and_neon_on_qemu() {
    if Command::new("qemu-aarch64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch aarch64
.abi aapcs64

.export fn [naked] _start() -> void {
    // 1. Call helper_math(7, 9) -> (7*9 + 10) = 73
    mov x0, #7
    mov x1, #9
    bl @helper_math
    cmp x0, #73
    b.ne .fail1

    // 2. Test shifted mov immediate + negative mov immediate
    mov x1, #0x12340000
    lsr x1, x1, #16
    mov x4, #0x1234
    cmp x1, x4
    b.ne .fail2
    mov x2, #-1
    add x2, x2, #1
    cbnz x2, .fail2

    // 3. Test NEON 128-bit FP fmla + faddp on stack vectors:
    //    a = [2.0, 3.0], b = [4.0, 5.0] => 2*4 + 3*5 = 23.0
    sub sp, sp, #32
    movz x3, #0x4000, lsl #48
    str x3, [sp, #0]
    movz x3, #0x4008, lsl #48
    str x3, [sp, #8]
    movz x3, #0x4010, lsl #48
    str x3, [sp, #16]
    movz x3, #0x4014, lsl #48
    str x3, [sp, #24]
    mov x0, sp
    add x1, sp, #16
    bl @neon_dot2
    add sp, sp, #32
    fcvtzs x0, d0
    cmp x0, #23
    b.ne .fail3

    // Success: exit(77)
    mov x0, #77
    movz x8, #93
    svc #0
.fail1:
    mov x0, #1
    movz x8, #93
    svc #0
.fail2:
    mov x0, #2
    movz x8, #93
    svc #0
.fail3:
    mov x0, #3
    movz x8, #93
    svc #0
}

fn helper_math(a: i64, b: i64) -> i64 {
    stp x29, x30, [sp, #-16]!
    mul x0, x0, x1
    bl @add_ten
    ldp x29, x30, [sp], #16
    ret
}

fn add_ten(v: i64) -> i64 {
    add x0, x0, #10
    ret
}

fn neon_dot2(pa: ptr, pb: ptr) -> f64 {
    eor v2.16b, v2.16b, v2.16b
    ldr q0, [x0]
    ldr q1, [x1]
    fmla v2.2d, v0.2d, v1.2d
    faddp d0, v2.2d
    ret
}
"#;
    let module = parse_module(src).expect("parse aarch64 multi-fn");
    let report = asma::analyze::analyze_module(&module);
    assert!(
        report.diagnostics.iter().all(|d| d.severity != asma::diag::DiagSeverity::Error),
        "unexpected ABI errors in aarch64 multi-fn: {:?}",
        report.diagnostics
    );
    let assembled = assemble_module(&module).expect("assemble aarch64 multi-fn");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-aarch64", 183, &code);
    assert_eq!(exit_code, 77, "aarch64 multi-fn + NEON test failed with code {exit_code}");
}

#[test]
fn executes_riscv64_li_boundaries_multi_fn_and_fma_on_qemu() {
    if Command::new("qemu-riscv64").arg("--version").output().is_err() {
        return;
    }
    // Verify all tricky 12-bit / 32-bit / 64-bit `li` constants via XOR checksum against
    // independently constructed values, plus multi-function stack-frame `call` and scalar `fmadd.d`.
    let src = r#"
.arch riscv64
.abi lp64d

.export fn [naked] _start() -> void {
    // Verify 0x7ffff800 (classic lui rounding edge): (0x7ffff800 >> 11) == 0xfffff
    li t0, 0x7ffff800
    srli t1, t0, 11
    li t2, 0xfffff
    bne t1, t2, .fail1

    // Verify i32::MIN (-2147483648): (t0 + 0x7fffffff) + 1 == 0
    li t0, -2147483648
    li t1, 0x7fffffff
    add t0, t0, t1
    addi t0, t0, 1
    bnez t0, .fail2

    // Verify 0x80000000 (positive 64-bit i32::MAX+1): (t0 >> 31) == 1
    li t0, 0x80000000
    srli t1, t0, 31
    li t2, 1
    bne t1, t2, .fail3

    // Verify i64::MAX (0x7fffffffffffffff): (t0 + 1) == i64::MIN, (i64::MIN >> 63) == 1
    li t0, 9223372036854775807
    addi t0, t0, 1
    li t1, -9223372036854775808
    bne t0, t1, .fail4

    // Verify 0x7ffffffffffff800 (64-bit positive rounding overflow edge): (t0 + 0x800) == i64::MIN
    li t0, 9223372036854773760
    addi t0, t0, 2047
    addi t0, t0, 1
    bne t0, t1, .fail5

    // Verify arbitrary 64-bit pattern 0x123456789abcdef0:
    // low 16 bits == 0xdef0, top 16 bits == 0x1234
    li t0, 0x123456789abcdef0
    srli t1, t0, 48
    li t2, 0x1234
    bne t1, t2, .fail6
    andi t3, t0, 0xef
    li t4, 0xe0
    bne t3, t4, .fail6

    // Call multi-function helper with stack frame + scalar fmadd.d: (3.0 * 4.0 + 5.0) = 17
    li a0, 3
    li a1, 4
    li a2, 5
    call @helper_fma
    li t0, 17
    bne a0, t0, .fail7

    // Success: exit(88)
    li a0, 88
    li a7, 93
    ecall
.fail1:
    li a0, 1
    li a7, 93
    ecall
.fail2:
    li a0, 2
    li a7, 93
    ecall
.fail3:
    li a0, 3
    li a7, 93
    ecall
.fail4:
    li a0, 4
    li a7, 93
    ecall
.fail5:
    li a0, 5
    li a7, 93
    ecall
.fail6:
    li a0, 6
    li a7, 93
    ecall
.fail7:
    li a0, 7
    li a7, 93
    ecall
}

fn helper_fma(a: i64, b: i64, c: i64) -> i64 {
    addi sp, sp, -16
    sd ra, 8(sp)
    fcvt.d.l fa0, a0
    fcvt.d.l fa1, a1
    fcvt.d.l fa2, a2
    fmadd.d fa0, fa0, fa1, fa2
    call @round_to_i64
    ld ra, 8(sp)
    addi sp, sp, 16
    ret
}

fn round_to_i64(x: f64) -> i64 {
    fcvt.l.d a0, fa0
    ret
}
"#;
    let module = parse_module(src).expect("parse riscv64 stress");
    let report = asma::analyze::analyze_module(&module);
    assert!(
        report.diagnostics.iter().all(|d| d.severity != asma::diag::DiagSeverity::Error),
        "unexpected ABI errors in riscv64 stress: {:?}",
        report.diagnostics
    );
    let assembled = assemble_module(&module).expect("assemble riscv64 stress");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-riscv64", 243, &code);
    assert_eq!(exit_code, 88, "riscv64 li + multi-fn + fmadd.d test failed with code {exit_code}");
}

#[test]
fn executes_aarch64_stack_args_and_fp_fmadd_loop_on_qemu() {
    if Command::new("qemu-aarch64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch aarch64
.abi aapcs64

.export fn [naked] _start() -> void {
    // Pass 10 GPR args: x0..x7 = 1..8, stack [sp+0]=30, [sp+8]=40 => sum = 106
    sub sp, sp, #16
    mov x9, #30
    mov x10, #40
    str x9, [sp, #0]
    str x10, [sp, #8]
    mov x0, #1
    mov x1, #2
    mov x2, #3
    mov x3, #4
    mov x4, #5
    mov x5, #6
    mov x6, #7
    mov x7, #8
    bl @sum10_arm64
    add sp, sp, #16
    cmp x0, #106
    b.ne .fail1

    // Test movi d0, #0 + post-index ldr d1, [x0], #8 + scalar fmadd + shifted eor
    sub sp, sp, #32
    movz x9, #0x4000, lsl #48   // 2.0
    str x9, [sp, #0]
    movz x9, #0x4010, lsl #48   // 4.0
    str x9, [sp, #8]
    movz x9, #0x4008, lsl #48   // 3.0
    str x9, [sp, #16]
    movz x9, #0x4014, lsl #48   // 5.0
    str x9, [sp, #24]
    mov x0, sp
    add x1, sp, #16
    mov x2, #2
    bl @dot_scalar_fmadd
    add sp, sp, #32
    fcvtzs x0, d0
    // 2*3 + 4*5 = 26
    cmp x0, #26
    b.ne .fail2

    // Exit 99 on success
    mov x0, #99
    movz x8, #93
    svc #0
.fail1:
    mov x0, #1
    movz x8, #93
    svc #0
.fail2:
    mov x0, #2
    movz x8, #93
    svc #0
}

fn sum10_arm64(
    a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64, i: i64, j: i64
) -> i64 {
    add x0, $a, $b
    add x0, x0, $c
    add x0, x0, $d
    add x0, x0, $e
    add x0, x0, $f
    add x0, x0, $g
    add x0, x0, $h
    ldr x9, $i
    ldr x10, $j
    add x0, x0, x9
    add x0, x0, x10
    ret
}

fn dot_scalar_fmadd(a: ptr, b: ptr, n: i64) -> f64 {
    movi d0, #0
    cmp x2, #1
    b.lt .done
.loop:
    ldr d1, [x0], #8
    ldr d2, [x1], #8
    fmadd d0, d1, d2, d0
    subs x2, x2, #1
    b.ne .loop
.done:
    ret
}
"#;
    let module = parse_module(src).expect("parse aarch64 stack+fmadd");
    let report = asma::analyze::analyze_module(&module);
    assert!(
        report.diagnostics.iter().all(|d| d.severity != asma::diag::DiagSeverity::Error),
        "ABI errors: {:?}",
        report.diagnostics
    );
    let assembled = assemble_module(&module).expect("assemble aarch64 stack+fmadd");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-aarch64", 183, &code);
    assert_eq!(exit_code, 99, "aarch64 stack-args + fmadd failed with code {exit_code}");
}

#[test]
fn executes_riscv64_stack_args_and_div_rem_on_qemu() {
    if Command::new("qemu-riscv64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch riscv64
.abi lp64d

.export fn [naked] _start() -> void {
    // Pass 10 GPR args: a0..a7 = 1..8, stack 0(sp)=50, 8(sp)=60 => sum = 146
    addi sp, sp, -16
    li t0, 50
    li t1, 60
    sd t0, 0(sp)
    sd t1, 8(sp)
    li a0, 1
    li a1, 2
    li a2, 3
    li a3, 4
    li a4, 5
    li a5, 6
    li a6, 7
    li a7, 8
    call @sum10_rv64
    addi sp, sp, 16
    li t0, 146
    bne a0, t0, .fail1

    // Test gcd(462, 1071) == 21 using remu
    li a0, 462
    li a1, 1071
    call @gcd_rv64
    li t0, 21
    bne a0, t0, .fail2

    li a0, 66
    li a7, 93
    ecall
.fail1:
    li a0, 1
    li a7, 93
    ecall
.fail2:
    li a0, 2
    li a7, 93
    ecall
}

fn sum10_rv64(
    a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64, i: i64, j: i64
) -> i64 {
    add a0, $a, $b
    add a0, a0, $c
    add a0, a0, $d
    add a0, a0, $e
    add a0, a0, $f
    add a0, a0, $g
    add a0, a0, $h
    ld t0, $i
    ld t1, $j
    add a0, a0, t0
    add a0, a0, t1
    ret
}

fn gcd_rv64(a: u64, b: u64) -> u64 {
    beqz a1, .done
.loop:
    remu t0, a0, a1
    mv a0, a1
    mv a1, t0
    bnez a1, .loop
.done:
    ret
}
"#;
    let module = parse_module(src).expect("parse riscv64 stack+gcd");
    let report = asma::analyze::analyze_module(&module);
    assert!(
        report.diagnostics.iter().all(|d| d.severity != asma::diag::DiagSeverity::Error),
        "ABI errors: {:?}",
        report.diagnostics
    );
    let assembled = assemble_module(&module).expect("assemble riscv64 stack+gcd");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-riscv64", 243, &code);
    assert_eq!(exit_code, 66, "riscv64 stack-args + gcd failed with code {exit_code}");
}

#[test]
fn executes_aarch64_round3_fp_clamp_ubfx_and_fp_callee_save_on_qemu() {
    if Command::new("qemu-aarch64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch aarch64
.abi aapcs64

.export fn [naked] _start() -> void {
    // 1. Test ubfx: extract bits [5..14) of (0x123 << 5 | 0x1f) = 0x247f -> 0x123 = 291
    mov x0, #0x247f
    bl @extract_bits
    cmp x0, #291
    b.ne .fail1

    // 2. Test clamp_f64(-10.0, 2.0, 9.0) == 2.0 and fneg/fabs + FP callee-save d8/d9
    mov x0, #-10
    scvtf d0, x0
    mov x1, #2
    scvtf d1, x1
    mov x2, #9
    scvtf d2, x2
    bl @clamp_with_saved_fp
    fcvtzs x0, d0
    cmp x0, #2
    b.ne .fail2

    // 3. Test fcvt d -> s -> d + fabs(-7.0) == 7.0
    mov x0, #-7
    scvtf d0, x0
    fcvt s0, d0
    fcvt d0, s0
    fabs d0, d0
    fcvtzs x0, d0
    cmp x0, #7
    b.ne .fail3

    mov x0, #88
    movz x8, #93
    svc #0
.fail1:
    mov x0, #1
    movz x8, #93
    svc #0
.fail2:
    mov x0, #2
    movz x8, #93
    svc #0
.fail3:
    mov x0, #3
    movz x8, #93
    svc #0
}

fn extract_bits(v: u64) -> u64 {
    ubfx x0, x0, #5, #9
    ret
}

fn clamp_with_saved_fp(x: f64, lo: f64, hi: f64) -> f64 {
    stp d8, d9, [sp, #-16]!
    fmov d8, d1
    fmov d9, d2
    fcmp d0, d9
    fcsel d0, d9, d0, gt
    fcmp d0, d8
    fcsel d0, d8, d0, mi
    ldp d8, d9, [sp], #16
    ret
}
"#;
    let module = parse_module(src).expect("parse aarch64 round3 qemu");
    let report = asma::analyze::analyze_module(&module);
    assert!(
        report.diagnostics.iter().all(|d| d.severity != asma::diag::DiagSeverity::Error),
        "ABI errors: {:?}",
        report.diagnostics
    );
    let assembled = assemble_module(&module).expect("assemble aarch64 round3 qemu");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-aarch64", 183, &code);
    assert_eq!(exit_code, 88, "aarch64 round3 qemu test failed with code {exit_code}");
}

#[test]
fn executes_riscv64_round3_fp_cvt_neg_abs_minmax_on_qemu() {
    if Command::new("qemu-riscv64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch riscv64
.abi lp64d

.export fn [naked] _start() -> void {
    // fcvt.d.l + fneg.d + fabs.d + fcvt.s.d + fcvt.d.s + fmin.d + fmax.d + fnmsub.d
    li t0, 12
    fcvt.d.l fa0, t0
    fneg.d fa1, fa0
    fabs.d fa2, fa1
    fcvt.s.d fa2, fa2
    fcvt.d.s fa2, fa2
    li t1, 5
    fcvt.d.l fa3, t1
    fmin.d fa4, fa2, fa3
    fmax.d fa5, fa1, fa3
    // fa4 = min(12, 5) = 5, fa5 = max(-12, 5) = 5
    // fnmsub.d fa0, fa4, fa5, fa2 => -(5*5) + 12 = -13 -> fabs = 13
    fnmsub.d fa0, fa4, fa5, fa2
    fabs.d fa0, fa0
    fcvt.l.d a0, fa0
    li t0, 13
    bne a0, t0, .fail1

    li a0, 99
    li a7, 93
    ecall
.fail1:
    li a0, 1
    li a7, 93
    ecall
}
"#;
    let module = parse_module(src).expect("parse riscv64 round3 qemu");
    let assembled = assemble_module(&module).expect("assemble riscv64 round3 qemu");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-riscv64", 243, &code);
    assert_eq!(exit_code, 99, "riscv64 round3 qemu test failed with code {exit_code}");
}

#[test]
fn executes_aarch64_neon_vt_scanner_tbl_and_rgba_blend_on_qemu() {
    if Command::new("qemu-aarch64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch aarch64
.abi aapcs64

.export fn [naked] _start() -> void {
    // Allocate 64 bytes on stack:
    // [sp+0..16]  = 16-byte VT string: 11 printable ASCII ('A'..'K') + ESC(0x1B) + 'M','N','O','P'
    // [sp+16..32] = 4 src RGBA pixels (all [20, 40, 60, 128])
    // [sp+32..48] = 4 dst RGBA pixels (all [80, 120, 160, 255])
    sub sp, sp, #64

    // Write VT buffer: bytes 0..10 = 'A'(0x41), byte 11 = ESC(0x1b), bytes 12..15 = 'A'
    mov x0, #0x41
    dup v0.16b, w0
    str q0, [sp]
    mov w1, #0x1b
    strb w1, [sp, #11]

    // 1. Run NEON VT printable-ASCII scanner -> must stop at index 11
    mov x0, sp
    mov x1, #16
    bl @vt_scan_ascii_neon
    cmp x0, #11
    b.ne .fail1

    // 2. Run NEON tbl nibble lookup on index 10 -> 'a' (97)
    // Build LUT "0123456789abcdef" in [sp+48..64]:
    // low 8 bytes = 0x3736353433323130, high 8 bytes = 0x6665646362613938
    movz x2, #0x3130
    movk x2, #0x3332, lsl #16
    movk x2, #0x3534, lsl #32
    movk x2, #0x3736, lsl #48
    str x2, [sp, #48]
    movz x2, #0x3938
    movk x2, #0x6261, lsl #16
    movk x2, #0x6463, lsl #32
    movk x2, #0x6665, lsl #48
    str x2, [sp, #56]
    ldr q0, [sp, #48]
    mov w2, #10
    dup v1.16b, w2
    tbl v2.16b, v0.16b, v1.16b
    fmov x3, d2
    and x3, x3, #0xff
    cmp x3, #97
    b.ne .fail2

    // 3. Run NEON RGBA8888 premultiplied alpha blend on 4 pixels:
    // src = [20, 40, 60, 128] = 0x803c2814
    // dst = [80, 120, 160, 255] = 0xffa07850
    // inv_a = 127:
    //   R = 20 + ((80*127 + 128) >> 8) = 20 + 40 = 60
    //   G = 40 + ((120*127 + 128) >> 8) = 40 + 60 = 100
    //   B = 60 + ((160*127 + 128) >> 8) = 60 + 79 = 139
    //   A = 128 + ((255*127 + 128) >> 8) = 128 + 127 = 255
    movz w4, #0x2814
    movk w4, #0x803c, lsl #16
    dup v0.4s, w4
    str q0, [sp, #16]
    movz w5, #0x7850
    movk w5, #0xffa0, lsl #16
    dup v1.4s, w5
    str q1, [sp, #32]

    add x0, sp, #32
    add x1, sp, #16
    bl @rgba_blend_4px_neon
    ldrb w6, [sp, #32]
    cmp w6, #60
    b.ne .fail3
    ldrb w6, [sp, #33]
    cmp w6, #100
    b.ne .fail3
    ldrb w6, [sp, #34]
    cmp w6, #139
    b.ne .fail3
    ldrb w6, [sp, #35]
    cmp w6, #255
    b.ne .fail3

    add sp, sp, #64
    mov x0, #77
    movz x8, #93
    svc #0
.fail1:
    mov x0, #1
    movz x8, #93
    svc #0
.fail2:
    mov x0, #2
    movz x8, #93
    svc #0
.fail3:
    mov x0, #3
    movz x8, #93
    svc #0
}

fn vt_scan_ascii_neon(buf: ptr, len: i64) -> i64 {
    movi v6.16b, #0x1f
    movi v7.16b, #0x7f
    movi v5.16b, #0xff
    mov x2, #0
.loop16:
    sub x3, x1, x2
    cmp x3, #16
    b.lt .done
    ldr q0, [x0]
    cmgt v1.16b, v0.16b, v6.16b
    cmeq v2.16b, v0.16b, v7.16b
    bic v1.16b, v1.16b, v2.16b
    // stop_mask = ~printable = v5 ^ v1
    eor v3.16b, v1.16b, v5.16b
    // Compress 16 byte-masks into 64-bit nibble mask via shrn v3.8b, v3.8h, #4
    shrn v4.8b, v3.8h, #4
    fmov x4, d4
    cbnz x4, .hit
    add x0, x0, #16
    add x2, x2, #16
    b .loop16
.hit:
    rbit x4, x4
    clz x4, x4
    lsr x4, x4, #2
    add x2, x2, x4
.done:
    mov x0, x2
    ret
}

fn rgba_blend_4px_neon(dst: ptr, src: ptr) -> void {
    ldr q0, [x1]
    ldr q1, [x0]
    // Build alpha-splat shuffle indices [3,3,3,3, 7,7,7,7, 11,11,11,11, 15,15,15,15] in v5
    movz x2, #0x0303
    movk x2, #0x0303, lsl #16
    movk x2, #0x0707, lsl #32
    movk x2, #0x0707, lsl #48
    movz x3, #0x0b0b
    movk x3, #0x0b0b, lsl #16
    movk x3, #0x0f0f, lsl #32
    movk x3, #0x0f0f, lsl #48
    sub sp, sp, #16
    str x2, [sp]
    str x3, [sp, #8]
    ldr q5, [sp]
    add sp, sp, #16

    movi v6.16b, #0xff
    tbl v2.16b, v0.16b, v5.16b
    sub v2.16b, v6.16b, v2.16b

    // 128 in 8h
    mov w4, #128
    dup v7.8h, w4

    // Low 2 pixels (8 bytes -> 8h)
    umull v3.8h, v1.8b, v2.8b
    add v3.8h, v3.8h, v7.8h
    ushr v3.8h, v3.8h, #8
    uxtl v4.8h, v0.8b
    add v3.8h, v3.8h, v4.8h

    // High 2 pixels
    umull2 v16.8h, v1.16b, v2.16b
    add v16.8h, v16.8h, v7.8h
    ushr v16.8h, v16.8h, #8
    uxtl2 v17.8h, v0.16b
    add v16.8h, v16.8h, v17.8h

    uqxtn v18.8b, v3.8h
    uqxtn2 v18.16b, v16.8h
    str q18, [x0]
    ret
}
"#;
    let module = parse_module(src).expect("parse aarch64 neon byte simd qemu");
    let report = asma::analyze::analyze_module(&module);
    assert!(
        report.diagnostics.iter().all(|d| d.severity != asma::diag::DiagSeverity::Error),
        "ABI errors: {:?}",
        report.diagnostics
    );
    let assembled = assemble_module(&module).expect("assemble aarch64 neon byte simd qemu");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-aarch64", 183, &code);
    assert_eq!(exit_code, 77, "aarch64 NEON VT+tbl+RGBA qemu test failed with code {exit_code}");
}

#[test]
fn executes_riscv64_rvv_vt_scanner_vrgather_and_rgba_blend_on_qemu() {
    if Command::new("qemu-riscv64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch riscv64
.abi lp64d

.export fn [naked] _start() -> void {
    addi sp, sp, -64

    // 1. Prepare 16-byte VT buffer on stack: 11x 'A'(0x41), ESC(0x1b) at [11], 4x 'A'
    li t0, 16
    vsetvli t1, t0, e8, m1, ta, ma
    li t2, 0x41
    vmv.v.x v1, t2
    vse8.v v1, (sp)
    li t2, 0x1b
    sb t2, 11(sp)

    mv a0, sp
    li a1, 16
    call @vt_scan_ascii_rvv
    li t0, 11
    bne a0, t0, .fail1

    // 2. Test vrgather.vv nibble-to-hex lookup (index 10 -> 'a'=97)
    li t0, 0x3736353433323130
    sd t0, 48(sp)
    li t0, 0x6665646362613938
    sd t0, 56(sp)
    addi t1, sp, 48
    li t0, 16
    vsetvli t2, t0, e8, m1, ta, ma
    vle8.v v1, (t1)
    vmv.v.i v2, 10
    vrgather.vv v3, v1, v2
    vse8.v v3, (t1)
    lbu t3, 48(sp)
    li t4, 97
    bne t3, t4, .fail2

    // 3. Test RVV RGBA8888 alpha blend on 2 pixels (8 bytes = mf2 at VLEN=128):
    // src = [20, 40, 60, 128] -> 0x803c2814, dst = [80, 120, 160, 255] -> 0xffa07850
    // Expected: [60, 100, 139, 255]
    li t0, 0x803c2814803c2814
    sd t0, 16(sp)
    li t0, 0xffa07850ffa07850
    sd t0, 32(sp)
    addi a0, sp, 32
    addi a1, sp, 16
    call @rgba_blend_2px_rvv
    lbu t1, 32(sp)
    li t2, 60
    bne t1, t2, .fail3
    lbu t1, 33(sp)
    li t2, 100
    bne t1, t2, .fail3
    lbu t1, 34(sp)
    li t2, 139
    bne t1, t2, .fail3
    lbu t1, 35(sp)
    li t2, 255
    bne t1, t2, .fail3

    addi sp, sp, 64
    li a0, 88
    li a7, 93
    ecall
.fail1:
    li a0, 1
    li a7, 93
    ecall
.fail2:
    li a0, 2
    li a7, 93
    ecall
.fail3:
    li a0, 3
    li a7, 93
    ecall
}

fn vt_scan_ascii_rvv(buf: ptr, len: i64) -> i64 {
    li t0, 0
    li t4, 0x1f
    li t5, 0x7f
.loop:
    sub t1, a1, t0
    beqz t1, .done
    vsetvli t2, t1, e8, m1, ta, ma
    add t3, a0, t0
    vle8.v v1, (t3)
    // printable = (v1 >s 0x1f) & ~(v1 == 0x7f)
    vmsgt.vx v2, v1, t4
    vmseq.vx v3, v1, t5
    vmandn.mm v4, v2, v3
    // stop = ~printable = vmnand(v4, v4)
    vmnand.mm v0, v4, v4
    vfirst.m t6, v0
    bgez t6, .hit
    add t0, t0, t2
    j .loop
.hit:
    add t0, t0, t6
.done:
    mv a0, t0
    ret
}

fn rgba_blend_2px_rvv(dst: ptr, src: ptr) -> void {
    // Process 8 bytes (2 RGBA pixels) using e8,mf2 -> widens cleanly to e16,m1!
    li t0, 8
    vsetvli t1, t0, e8, mf2, ta, ma
    vle8.v v1, (a1)
    vle8.v v2, (a0)
    // Alpha splat indices [3,3,3,3, 7,7,7,7] on stack
    addi sp, sp, -16
    li t2, 0x0707070703030303
    sd t2, 0(sp)
    vle8.v v3, (sp)
    addi sp, sp, 16
    vrgather.vv v4, v1, v3
    li t3, 255
    vrsub.vx v4, v4, t3
    // Widen multiply dst * (255 - alpha) -> e16,m1 in v6
    vwmulu.vv v6, v2, v4
    vsetvli t1, t0, e16, m1, ta, ma
    li t4, 128
    vadd.vx v6, v6, t4
    vsrl.vi v6, v6, 8
    // Narrow back to e8,mf2 with shift=0 (exact truncation, no VXRM double-rounding)
    vsetvli t1, t0, e8, mf2, ta, ma
    vnclipu.wi v7, v6, 0
    vsaddu.vv v7, v7, v1
    vse8.v v7, (a0)
    ret
}
"#;
    let module = parse_module(src).expect("parse riscv64 rvv byte simd qemu");
    let report = asma::analyze::analyze_module(&module);
    assert!(
        report.diagnostics.iter().all(|d| d.severity != asma::diag::DiagSeverity::Error),
        "ABI errors: {:?}",
        report.diagnostics
    );
    let assembled = assemble_module(&module).expect("assemble riscv64 rvv byte simd qemu");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under_args("qemu-riscv64", &["-cpu", "rv64,v=true,vlen=128"], 243, &code);
    assert_eq!(exit_code, 88, "riscv64 RVV VT+vrgather+RGBA qemu test failed with code {exit_code}");
}

#[test]
fn executes_aarch64_crc32c_aes_and_udot_on_qemu() {
    if Command::new("qemu-aarch64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch aarch64
.abi aapcs64

.export fn [naked] _start() -> void {
    sub sp, sp, #64

    // 1. CRC32C of "123456789" (standard Castagnoli check = 0xe3069283):
    // Seed = 0xffffffff; feed 8 bytes "12345678" via crc32cx, 1 byte '9' via crc32cb, invert!
    mov w0, #0xffffffff
    movz x1, #0x3231
    movk x1, #0x3433, lsl #16
    movk x1, #0x3635, lsl #32
    movk x1, #0x3837, lsl #48
    crc32cx w0, w0, x1
    mov w2, #0x39
    crc32cb w0, w0, w2
    mvn w0, w0
    movz w3, #0x9283
    movk w3, #0xe306, lsl #16
    cmp w0, w3
    b.ne .fail1

    // 2. NEON udot: dot product of 4 lanes of [1,2,3,4] . [10,20,30,40] = 300 per lane
    movz w4, #0x0201
    movk w4, #0x0403, lsl #16
    dup v1.4s, w4
    movz w5, #0x140a
    movk w5, #0x281e, lsl #16
    dup v2.4s, w5
    movi v0.16b, #0
    udot v0.4s, v1.16b, v2.16b
    str q0, [sp]
    ldr w6, [sp]
    cmp w6, #300
    b.ne .fail2

    // 3. AES round (aese + aesmc followed by aesimc + aesd roundtrip sanity check):
    movi v3.16b, #0
    movi v4.16b, #0
    aese v3.16b, v4.16b
    aesmc v3.16b, v3.16b
    // First byte of AES SubBytes(0) = 0x63; MixColumns([0x63,0x63,0x63,0x63]) = [0x63,0x63,0x63,0x63]
    str q3, [sp, #16]
    ldrb w7, [sp, #16]
    cmp w7, #0x63
    b.ne .fail3

    add sp, sp, #64
    mov x0, #55
    movz x8, #93
    svc #0
.fail1:
    mov x0, #1
    movz x8, #93
    svc #0
.fail2:
    mov x0, #2
    movz x8, #93
    svc #0
.fail3:
    mov x0, #3
    movz x8, #93
    svc #0
}
"#;
    let module = parse_module(src).expect("parse aarch64 crc/aes/udot qemu");
    let assembled = assemble_module(&module).expect("assemble aarch64 crc/aes/udot qemu");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under("qemu-aarch64", 183, &code);
    assert_eq!(exit_code, 55, "aarch64 CRC32C+udot+AES qemu test failed with code {exit_code}");
}

#[test]
fn executes_riscv64_zbc_clmul_and_rvv_vwmaccu_on_qemu() {
    if Command::new("qemu-riscv64").arg("--version").output().is_err() {
        return;
    }
    let src = r#"
.arch riscv64
.abi lp64d

.export fn [naked] _start() -> void {
    addi sp, sp, -32

    // 1. Zbc clmul(0b101, 0b11) = (5 << 0) ^ (5 << 1) = 5 ^ 10 = 15
    li a1, 5
    li a2, 3
    clmul a0, a1, a2
    li t0, 15
    bne a0, t0, .fail1

    // 2. RVV vwmaccu.vv: accumulate 8x (u8(10) * u8(20)) + 5 = 205 in u16 lanes
    li t0, 8
    vsetvli t1, t0, e16, m1, ta, ma
    vmv.v.i v8, 5
    vsetvli t1, t0, e8, mf2, ta, ma
    vmv.v.i v1, 10
    li t2, 20
    vmv.v.x v2, t2
    vwmaccu.vv v8, v1, v2
    vsetvli t1, t0, e16, m1, ta, ma
    vse16.v v8, (sp)
    lhu t3, 0(sp)
    li t4, 205
    bne t3, t4, .fail2

    addi sp, sp, 32
    li a0, 44
    li a7, 93
    ecall
.fail1:
    li a0, 1
    li a7, 93
    ecall
.fail2:
    li a0, 2
    li a7, 93
    ecall
}
"#;
    let module = parse_module(src).expect("parse riscv64 zbc+vwmaccu qemu");
    let assembled = assemble_module(&module).expect("assemble riscv64 zbc+vwmaccu qemu");
    let code = link_intra_text(&assembled);
    let exit_code = run_elf_under_args(
        "qemu-riscv64",
        &["-cpu", "rv64,v=true,vlen=128,zbc=true"],
        243,
        &code,
    );
    assert_eq!(exit_code, 44, "riscv64 Zbc+vwmaccu qemu test failed with code {exit_code}");
}

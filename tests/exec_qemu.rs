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
    let dir = tempfile::tempdir().expect("tempdir");
    let bin = dir.path().join("prog");
    let elf = wrap_static_linux_elf64(e_machine, code);
    std::fs::write(&bin, elf).expect("write elf");
    let mut perms = std::fs::metadata(&bin).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&bin, perms).unwrap();

    let out = Command::new(runner).arg(&bin).output().expect("run qemu");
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

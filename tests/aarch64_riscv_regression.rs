use asma::arch::{assemble_function, disassemble_bytes, inst_effects};
use asma::ir::{AbiSignature, AbiType, FunctionItem};
use asma::syntax::{parse_function_body, BodyParseContext};
use asma::target::Arch;

fn assemble_one_aarch64(body: &str) -> u32 {
    let sig = AbiSignature::new(vec![], AbiType::Void, Arch::Aarch64.default_calling_conv());
    let func = parse_function_body("t", Arch::Aarch64, sig, body, &BodyParseContext::default())
        .expect("parse aarch64");
    let assembled = assemble_function(&func).expect("assemble aarch64");
    u32::from_le_bytes(assembled.bytes[0..4].try_into().unwrap())
}

#[test]
fn aarch64_neon_width_encodings_and_roundtrip() {
    let cases = [
        ("umull v0.8h, v1.8b, v2.8b\nret", 0x2e22_c020u32),
        ("umull v0.4s, v1.4h, v2.4h\nret", 0x2e62_c020u32),
        ("umull2 v0.2d, v1.4s, v2.4s\nret", 0x6ea2_c020u32),
        ("uxtl v0.8h, v1.8b\nret", 0x2f08_a420u32),
        ("uxtl v0.4s, v1.4h\nret", 0x2f10_a420u32),
        ("uxtl2 v0.2d, v1.4s\nret", 0x6f20_a420u32),
        ("uqxtn v0.8b, v1.8h\nret", 0x2e21_4820u32),
        ("uqxtn v0.4h, v1.4s\nret", 0x2e61_4820u32),
        ("uqxtn2 v0.4s, v1.2d\nret", 0x6ea1_4820u32),
        ("addv b0, v1.8b\nret", 0x0e31_b820u32),
        ("addv b0, v1.16b\nret", 0x4e31_b820u32),
        ("addv h0, v1.4h\nret", 0x0e71_b820u32),
        ("addv h0, v1.8h\nret", 0x4e71_b820u32),
        ("addv s0, v1.4s\nret", 0x4eb1_b820u32),
        ("fadd v0.2s, v1.2s, v2.2s\nret", 0x0e22_d420u32),
        ("fadd v0.4s, v1.4s, v2.4s\nret", 0x4e22_d420u32),
        ("fadd v0.2d, v1.2d, v2.2d\nret", 0x4e62_d420u32),
        ("fmul v0.2s, v1.2s, v2.2s\nret", 0x2e22_dc20u32),
        ("fdiv v0.2s, v1.2s, v2.2s\nret", 0x2e22_fc20u32),
        ("fmla v0.2s, v1.2s, v2.2s\nret", 0x0e22_cc20u32),
        ("fmls v0.2s, v1.2s, v2.2s\nret", 0x0ea2_cc20u32),
    ];
    for (body, expected) in cases {
        let word = assemble_one_aarch64(body);
        assert_eq!(word, expected, "encoding mismatch for `{body}`");
        let decoded =
            disassemble_bytes(Arch::Aarch64, &word.to_le_bytes()).expect("decode aarch64");
        assert_eq!(decoded.len(), 1, "expected 1 inst for `{body}`");
        let expected_mnem = body.split_whitespace().next().unwrap();
        assert_eq!(decoded[0].mnemonic, expected_mnem, "mnemonic for `{body}`");
    }
}

#[test]
fn riscv64_vector_stores_do_not_write_source_register() {
    let sig = AbiSignature::new(vec![], AbiType::Void, Arch::Riscv64.default_calling_conv());
    for mnem in ["vse8.v", "vse16.v", "vse32.v", "vse64.v"] {
        let body = format!("{mnem} v1, [a0]\nret");
        let func = parse_function_body(
            "t",
            Arch::Riscv64,
            sig.clone(),
            &body,
            &BodyParseContext::default(),
        )
        .expect("parse riscv64");
        let FunctionItem::Inst(inst) = &func.items[0] else {
            panic!("expected inst");
        };
        let fx = inst_effects(inst);
        assert!(
            fx.writes.is_empty(),
            "{mnem} must not report writes: {:?}",
            fx.writes
        );
        assert!(
            fx.reads.iter().any(|r| r.name == "v1"),
            "{mnem} must read v1"
        );
        assert!(
            fx.reads.iter().any(|r| r.name == "a0"),
            "{mnem} must read a0"
        );
    }
}

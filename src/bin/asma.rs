use asma::analyze::{analyze_module, AnalysisReport};
use asma::arch::disassemble_bytes;
use asma::ir::{AbiSignature, AbiType, Function, FunctionItem, Module, Section};
use asma::object::{disassemble_object, emit_object};
use asma::syntax::{format_function, format_module, parse_module};
use asma::target::{Arch, CallingConv, TargetSpec};
use asma::{assemble_module, assemble_source_to_object};
use std::env;
use std::fs;
use std::process;

fn main() {
    if let Err(msg) = run() {
        eprintln!("asma error: {msg}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "version" | "--version" => {
            let info = asma::contract::contract_info();
            println!(
                "asma {} (schema v{}, arches: {})",
                info.crate_version,
                info.schema_version,
                info.supported_arches.join(", ")
            );
            Ok(())
        }
        "asm" => cmd_asm(&args[1..]),
        "disasm" => cmd_disasm(&args[1..]),
        "check" => cmd_check(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "roundtrip" => cmd_roundtrip(&args[1..]),
        other => Err(format!("unknown subcommand '{other}' (try 'asma --help')")),
    }
}

fn print_usage() {
    println!(
        "asma — read/write multi-ISA assembler, disassembler & ABI verifier (x86_64, aarch64, riscv64)\n\n\
         USAGE:\n\
           asma asm <input.asm> -o <out.o> [--target <triple>]\n\
           asma disasm <input.o|elf|bin> [--symbol <name>] [--arch <arch>] [--annotated] [--json]\n\
           asma check <input.asm> [--json]\n\
           asma inspect <input.o|elf> [--symbol <name>] [--json]\n\
           asma roundtrip <input.asm> [--target <triple>]\n\
           asma version"
    );
}

fn cmd_asm(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut target_arg: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = args.get(i).cloned();
            }
            "--target" => {
                i += 1;
                target_arg = args.get(i).cloned();
            }
            p if !p.starts_with('-') && input.is_none() => input = Some(p.to_string()),
            other => return Err(format!("unexpected argument '{other}'")),
        }
        i += 1;
    }

    let in_path = input.ok_or("missing input .asm file")?;
    let out_path = output.ok_or("missing -o <output.o> path")?;
    let src = fs::read_to_string(&in_path).map_err(|e| format!("failed to read {in_path}: {e}"))?;
    let module = parse_module(&src).map_err(|e| e.to_string())?;
    let target = match target_arg {
        Some(t) => TargetSpec::from_triple(&t).ok_or_else(|| format!("unknown target '{t}'"))?,
        None => TargetSpec {
            arch: module.arch,
            format: asma::target::ObjectFormat::Elf,
            calling_conv: module.calling_conv,
        },
    };
    let obj = assemble_source_to_object(&src, target).map_err(|e| e.to_string())?;
    fs::write(&out_path, obj).map_err(|e| format!("failed to write {out_path}: {e}"))?;
    Ok(())
}

fn cmd_disasm(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut symbol: Option<String> = None;
    let mut raw_arch: Option<Arch> = None;
    let mut annotated = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--symbol" | "-s" => {
                i += 1;
                symbol = args.get(i).cloned();
            }
            "--arch" | "-a" => {
                i += 1;
                let a = args.get(i).ok_or("missing --arch value")?;
                raw_arch = Some(Arch::parse(a).ok_or_else(|| format!("unknown arch '{a}'"))?);
            }
            "--annotated" => annotated = true,
            "--json" => json = true,
            p if !p.starts_with('-') && input.is_none() => input = Some(p.to_string()),
            other => return Err(format!("unexpected argument '{other}'")),
        }
        i += 1;
    }

    let in_path = input.ok_or("missing input binary or object file")?;
    let bytes = fs::read(&in_path).map_err(|e| format!("failed to read {in_path}: {e}"))?;

    let module = if let Some(arch) = raw_arch {
        let insts = disassemble_bytes(arch, &bytes).map_err(|e| e.to_string())?;
        let mut func = Function::new(
            "raw",
            arch,
            AbiSignature::new(Vec::new(), AbiType::Void, CallingConv::Naked),
        );
        func.items = insts.into_iter().map(FunctionItem::Inst).collect();
        let mut sec = Section::text(arch);
        sec.functions.push(func);
        let mut m = Module::new(arch, CallingConv::Naked);
        m.sections.push(sec);
        m
    } else {
        disassemble_object(&bytes, symbol.as_deref()).map_err(|e| e.to_string())?
    };

    if json {
        println!(
            "{}",
            asma::json::to_string_pretty(&module).map_err(|e| e.to_string())?
        );
    } else if annotated {
        let mut out = format!(".arch {}\n.abi {}\n\n", module.arch, module.calling_conv);
        for func in module.functions() {
            format_function(&mut out, func, true);
            out.push('\n');
        }
        print!("{out}");
    } else {
        print!("{}", format_module(&module));
    }
    Ok(())
}

fn cmd_check(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            p if !p.starts_with('-') && input.is_none() => input = Some(p.to_string()),
            other => return Err(format!("unexpected argument '{other}'")),
        }
    }
    let in_path = input.ok_or("missing input .asm file")?;
    let src = fs::read_to_string(&in_path).map_err(|e| format!("failed to read {in_path}: {e}"))?;
    let module = parse_module(&src).map_err(|e| e.to_string())?;
    let report = analyze_module(&module);
    emit_report(&report, json)?;
    if report.has_errors() {
        return Err("static ABI/CFG check failed".to_string());
    }
    // Also verify encoding succeeds cleanly
    assemble_module(&module).map_err(|e| e.to_string())?;
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut symbol: Option<String> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--symbol" | "-s" => {
                i += 1;
                symbol = args.get(i).cloned();
            }
            "--json" => json = true,
            p if !p.starts_with('-') && input.is_none() => input = Some(p.to_string()),
            other => return Err(format!("unexpected argument '{other}'")),
        }
        i += 1;
    }

    let in_path = input.ok_or("missing input object or executable")?;
    let bytes = fs::read(&in_path).map_err(|e| format!("failed to read {in_path}: {e}"))?;
    let module = disassemble_object(&bytes, symbol.as_deref()).map_err(|e| e.to_string())?;
    let report = analyze_module(&module);
    emit_report(&report, json)
}

fn cmd_roundtrip(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut target_arg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => {
                i += 1;
                target_arg = args.get(i).cloned();
            }
            p if !p.starts_with('-') && input.is_none() => input = Some(p.to_string()),
            other => return Err(format!("unexpected argument '{other}'")),
        }
        i += 1;
    }
    let in_path = input.ok_or("missing input .asm file")?;
    let src = fs::read_to_string(&in_path).map_err(|e| format!("failed to read {in_path}: {e}"))?;
    let module = parse_module(&src).map_err(|e| e.to_string())?;
    let target = match target_arg {
        Some(t) => TargetSpec::from_triple(&t).ok_or_else(|| format!("unknown target '{t}'"))?,
        None => TargetSpec {
            arch: module.arch,
            format: asma::target::ObjectFormat::Elf,
            calling_conv: module.calling_conv,
        },
    };
    let asm1 = assemble_module(&module).map_err(|e| e.to_string())?;
    let obj1 = emit_object(&asm1, target).map_err(|e| e.to_string())?;
    let dis = disassemble_object(&obj1, None).map_err(|e| e.to_string())?;
    let text = format_module(&dis);
    let reparsed = parse_module(&text).map_err(|e| e.to_string())?;
    let asm2 = assemble_module(&reparsed).map_err(|e| e.to_string())?;

    let b1: Vec<u8> = asm1
        .sections
        .iter()
        .filter(|s| s.kind == asma::ir::SectionKind::Text)
        .flat_map(|s| s.bytes.iter().copied())
        .collect();
    let b2: Vec<u8> = asm2
        .sections
        .iter()
        .filter(|s| s.kind == asma::ir::SectionKind::Text)
        .flat_map(|s| s.bytes.iter().copied())
        .collect();
    if b1 != b2 {
        return Err(format!(
            "roundtrip mismatch: original {} bytes vs reassembled {} bytes",
            b1.len(),
            b2.len()
        ));
    }
    println!("roundtrip ok ({} bytes identical)", b1.len());
    Ok(())
}

fn emit_report(report: &AnalysisReport, json: bool) -> Result<(), String> {
    if json {
        println!(
            "{}",
            asma::json::to_string_pretty(report).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    for f in &report.functions {
        println!(
            "fn {} [{} / {}]: {} insts, {} blocks, calls={}, stack_delta={}, abi_ok={}",
            f.name,
            f.arch,
            f.calling_conv,
            f.instruction_count,
            f.basic_block_count,
            f.has_calls,
            f.net_stack_delta,
            f.abi_compliant
        );
        if !f.registers_read.is_empty() {
            println!("  reads:   {}", f.registers_read.join(", "));
        }
        if !f.registers_written.is_empty() {
            println!("  writes:  {}", f.registers_written.join(", "));
        }
        if !f.callee_saved_clobbered.is_empty() {
            println!("  clobber: {}", f.callee_saved_clobbered.join(", "));
        }
    }
    for d in &report.diagnostics {
        println!("  {d}");
    }
    Ok(())
}

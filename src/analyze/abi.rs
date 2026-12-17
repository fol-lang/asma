use crate::analyze::cfg::{build_cfg, Cfg};
use crate::arch::inst_effects;
use crate::diag::{AsmaDiag, DiagSeverity};
use crate::ir::{AbiLocation, Function, FunctionItem, Operand, Reg, RegClass};
use crate::target::{Arch, CallingConv};
use std::collections::{BTreeSet, HashSet};

#[derive(Debug, Clone)]
pub struct FunctionAnalysis {
    pub name: String,
    pub arch: Arch,
    pub calling_conv: CallingConv,
    pub instruction_count: usize,
    pub basic_block_count: usize,
    pub has_calls: bool,
    pub registers_read: Vec<String>,
    pub registers_written: Vec<String>,
    pub callee_saved_clobbered: Vec<String>,
    pub net_stack_delta: i64,
    pub abi_compliant: bool,
    pub cfg: Cfg,
    pub diagnostics: Vec<AsmaDiag>,
}
crate::json_struct! {
    FunctionAnalysis {
        name: "name",
        arch: "arch",
        calling_conv: "calling_conv",
        instruction_count: "instruction_count",
        basic_block_count: "basic_block_count",
        has_calls: "has_calls",
        registers_read: "registers_read",
        registers_written: "registers_written",
        callee_saved_clobbered: "callee_saved_clobbered",
        net_stack_delta: "net_stack_delta",
        abi_compliant: "abi_compliant",
        cfg: "cfg",
        diagnostics: "diagnostics",
    }
}

/// Statically verifies CFG, callee-saved registers, stack balance/alignment, and return init.
pub fn analyze_function(func: &Function) -> FunctionAnalysis {
    let cfg = build_cfg(func);
    let mut diags = Vec::new();

    for (lbl, item_idx) in &cfg.undefined_labels {
        let span = match &func.items[*item_idx] {
            FunctionItem::Inst(inst) => inst.span,
            _ => func.span,
        };
        diags.push(AsmaDiag::error(
            "M1015",
            format!("undefined local branch label '{lbl}' in '{}'", func.name),
            span,
        ));
    }

    let cc = func.sig.calling_conv;
    let check_abi = cc != CallingConv::Naked;

    if !cc.is_compatible_with(func.arch) {
        diags.push(AsmaDiag::error(
            "M2001",
            format!(
                "calling convention '{}' is incompatible with arch '{}'",
                cc, func.arch
            ),
            func.span,
        ));
    }

    let mut reads = BTreeSet::new();
    let mut writes = BTreeSet::new();
    let mut saved_regs: HashSet<(RegClass, u8)> = HashSet::new();
    let mut restored_regs: HashSet<(RegClass, u8)> = HashSet::new();
    let mut written_regs: HashSet<(RegClass, u8, String)> = HashSet::new();
    let mut inst_count = 0usize;
    let mut has_calls = false;
    let mut stack_delta = 0i64;
    for item in &func.items {
        let FunctionItem::Inst(inst) = item else {
            continue;
        };
        inst_count += 1;
        let fx = inst_effects(inst);
        if fx.is_call {
            has_calls = true;
        }
        record_save_restore(inst, &mut saved_regs, &mut restored_regs);
        for r in &fx.reads {
            if !r.is_zero {
                reads.insert(canonical_reg_label(r));
            }
        }
        for r in &fx.writes {
            if !r.is_zero {
                writes.insert(canonical_reg_label(r));
                written_regs.insert((r.class, r.id, canonical_reg_label(r)));
            }
        }
    }

    // Path-sensitive CFG stack-delta verification for call alignment (M2006) and ret balance (M2007).
    if !cfg.blocks.is_empty() {
        let mut block_entry_state: Vec<Option<(i64, Option<i64>)>> = vec![None; cfg.blocks.len()];
        let mut queue = std::collections::VecDeque::new();
        let mut observed_ret_delta: Option<i64> = None;
        let mut reported_join_mismatch: HashSet<usize> = HashSet::new();
        block_entry_state[0] = Some((0, None));
        queue.push_back(0usize);

        while let Some(bid) = queue.pop_front() {
            let (mut delta, mut fp_delta) = block_entry_state[bid].unwrap_or((0, None));
            for &item_idx in &cfg.blocks[bid].item_indices {
                let FunctionItem::Inst(inst) = &func.items[item_idx] else {
                    continue;
                };
                let fx = inst_effects(inst);
                if func.arch == Arch::X86_64 {
                    match (inst.mnemonic.as_str(), inst.operands.as_slice()) {
                        ("mov", [Operand::Reg(d), Operand::Reg(s)])
                            if d.class == RegClass::Gpr && d.id == 5 && s.is_sp =>
                        {
                            fp_delta = Some(delta);
                        }
                        ("mov", [Operand::Reg(d), Operand::Reg(s)])
                            if d.is_sp && s.class == RegClass::Gpr && s.id == 5 =>
                        {
                            if let Some(fd) = fp_delta {
                                delta = fd;
                            }
                        }
                        ("leave", []) => {
                            if let Some(fd) = fp_delta {
                                delta = fd + 8;
                                fp_delta = None;
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(d) = fx.stack_delta {
                    delta += d;
                }
                if fx.is_call && check_abi {
                    let misaligned = match func.arch {
                        Arch::X86_64 => ((delta - 8).rem_euclid(16)) != 0,
                        Arch::Aarch64 | Arch::Riscv64 => (delta.rem_euclid(16)) != 0,
                    };
                    if misaligned {
                        diags.push(
                            AsmaDiag::error(
                                "M2006",
                                format!(
                                    "stack pointer is not 16-byte aligned at call site in '{}' (delta = {delta})",
                                    func.name
                                ),
                                inst.span,
                            )
                            .with_hint(match func.arch {
                                Arch::X86_64 => "on x86_64 entry rsp is 16n+8; push an odd number of registers or subtract 8 mod 16 before call",
                                _ => "adjust sp by a multiple of 16 bytes before call",
                            }),
                        );
                    }
                }
                if fx.is_ret {
                    if observed_ret_delta.is_none() || delta != 0 {
                        observed_ret_delta = Some(delta);
                    }
                    if check_abi && delta != 0 {
                        diags.push(AsmaDiag::error(
                            "M2007",
                            format!(
                                "unbalanced stack at 'ret' in '{}' (net stack delta = {delta}, expected 0)",
                                func.name
                            ),
                            inst.span,
                        ));
                    }
                }
            }
            for &succ in &cfg.blocks[bid].successors {
                match block_entry_state[succ] {
                    None => {
                        block_entry_state[succ] = Some((delta, fp_delta));
                        queue.push_back(succ);
                    }
                    Some((prev, _)) if prev != delta && check_abi && reported_join_mismatch.insert(succ) => {
                        let span = cfg.blocks[succ].item_indices.first().and_then(|&i| match &func.items[i] {
                            FunctionItem::Inst(inst) => inst.span,
                            _ => None,
                        });
                        diags.push(AsmaDiag::error(
                            "M2007",
                            format!(
                                "inconsistent stack pointer delta entering block {} in '{}' ({prev} vs {delta})",
                                cfg.blocks[succ].label.as_deref().unwrap_or("<anon>"),
                                func.name
                            ),
                            span,
                        ));
                    }
                    _ => {}
                }
            }
            if cfg.blocks[bid].successors.is_empty() && observed_ret_delta.is_none() {
                stack_delta = delta;
            }
        }
        if let Some(rd) = observed_ret_delta {
            stack_delta = rd;
        }
    }

    // Check missing return path
    if check_abi {
        for block in &cfg.blocks {
            if block.reachable && block.falls_off_end && inst_count > 0 {
                diags.push(AsmaDiag::error(
                    "M2010",
                    format!(
                        "control flow can fall off the end of '{}' without executing 'ret'",
                        func.name
                    ),
                    func.span,
                ));
                break;
            }
        }
    }

    // Check unreachable blocks (warning)
    for block in &cfg.blocks {
        if !block.reachable && !block.item_indices.is_empty() {
            let span = block.item_indices.first().and_then(|&i| match &func.items[i] {
                FunctionItem::Inst(inst) => inst.span,
                _ => None,
            });
            diags.push(AsmaDiag::warning(
                "M2011",
                format!(
                    "unreachable basic block {} in '{}'",
                    block.label.as_deref().unwrap_or("<anon>"),
                    func.name
                ),
                span,
            ));
        }
    }

    // Check callee-saved register clobbers
    let mut clobbered = Vec::new();
    if check_abi && !func.allow_unsaved {
        for (class, id, label) in &written_regs {
            if is_callee_saved(func.arch, cc, *class, *id, has_calls) {
                let preserved = saved_regs.contains(&(*class, *id))
                    && restored_regs.contains(&(*class, *id));
                if !preserved {
                    clobbered.push(label.clone());
                }
            }
        }
        clobbered.sort();
        clobbered.dedup();
        for reg_name in &clobbered {
            diags.push(
                AsmaDiag::error(
                    "M2005",
                    format!(
                        "callee-saved register '{reg_name}' is clobbered in '{}' without being saved and restored",
                        func.name
                    ),
                    func.span,
                )
                .with_hint(format!(
                    "save and restore '{reg_name}' on the stack or use a caller-saved scratch register"
                )),
            );
        }
    }

    // Check return register initialization for non-void functions
    if check_abi && inst_count > 0 {
        if let Some(AbiLocation::Reg {
            name: ret_name,
            is_fp,
            ..
        }) = func.sig.return_location(func.arch)
        {
            let ret_reg = crate::arch::parse_register(func.arch, &ret_name);
            if let Some(ret_r) = ret_reg {
                let param_already_in_ret = func
                    .sig
                    .param_locations(func.arch)
                    .iter()
                    .any(|(_, _, loc)| match loc {
                        AbiLocation::Reg { name, .. } => crate::arch::parse_register(func.arch, name)
                            .is_some_and(|pr| pr.class == ret_r.class && pr.id == ret_r.id),
                        _ => false,
                    });
                let ret_written = written_regs
                    .iter()
                    .any(|(c, id, _)| *c == ret_r.class && *id == ret_r.id);
                if !ret_written && !param_already_in_ret && !has_calls {
                    let kind = if is_fp { "floating-point" } else { "integer" };
                    diags.push(AsmaDiag::error(
                        "M2008",
                        format!(
                            "function '{}' returns '{}' but never writes {kind} return register '{}'",
                            func.name, func.sig.ret, ret_name
                        ),
                        func.span,
                    ));
                }
            }
        }
    }

    let abi_compliant = !diags.iter().any(|d| d.severity == DiagSeverity::Error);

    FunctionAnalysis {
        name: func.name.clone(),
        arch: func.arch,
        calling_conv: cc,
        instruction_count: inst_count,
        basic_block_count: cfg.blocks.len(),
        has_calls,
        registers_read: reads.into_iter().collect(),
        registers_written: writes.into_iter().collect(),
        callee_saved_clobbered: clobbered,
        net_stack_delta: stack_delta,
        abi_compliant,
        cfg,
        diagnostics: diags,
    }
}

fn record_save_restore(
    inst: &crate::ir::Instruction,
    saved: &mut HashSet<(RegClass, u8)>,
    restored: &mut HashSet<(RegClass, u8)>,
) {
    let m = inst.mnemonic.as_str();
    match inst.arch {
        Arch::X86_64 => {
            if m == "push" {
                if let Some(Operand::Reg(r)) = inst.operands.first() {
                    saved.insert((r.class, r.id));
                }
            } else if m == "pop" {
                if let Some(Operand::Reg(r)) = inst.operands.first() {
                    restored.insert((r.class, r.id));
                }
            } else if m == "leave" {
                restored.insert((RegClass::Gpr, 5));
            } else if matches!(
                m,
                "mov" | "movaps" | "movups" | "movapd" | "movupd" | "movdqa" | "movdqu"
                    | "vmovaps" | "vmovups" | "vmovapd" | "vmovupd" | "vmovdqa" | "vmovdqu"
            ) {
                if let [Operand::Mem(mem), Operand::Reg(r)] = inst.operands.as_slice() {
                    if mem.base.as_ref().is_some_and(|b| b.is_sp || b.id == 5) {
                        saved.insert((r.class, r.id));
                    }
                } else if let [Operand::Reg(r), Operand::Mem(mem)] = inst.operands.as_slice() {
                    if mem.base.as_ref().is_some_and(|b| b.is_sp || b.id == 5) {
                        restored.insert((r.class, r.id));
                    }
                }
            }
        }
        Arch::Aarch64 => {
            if matches!(m, "str" | "stp") {
                let on_sp = inst.operands.last().is_some_and(|op| {
                    matches!(op, Operand::Mem(mem) if mem.base.as_ref().is_some_and(|b| b.is_sp || b.id == 29))
                });
                if on_sp {
                    for op in &inst.operands {
                        if let Operand::Reg(r) = op {
                            saved.insert((r.class, r.id));
                        }
                    }
                }
            } else if matches!(m, "ldr" | "ldp") {
                let on_sp = inst.operands.last().is_some_and(|op| {
                    matches!(op, Operand::Mem(mem) if mem.base.as_ref().is_some_and(|b| b.is_sp || b.id == 29))
                });
                if on_sp {
                    for op in &inst.operands {
                        if let Operand::Reg(r) = op {
                            restored.insert((r.class, r.id));
                        }
                    }
                }
            }
        }
        Arch::Riscv64 => {
            if matches!(m, "sd" | "fsd") {
                if let [Operand::Reg(r), Operand::Mem(mem)] = inst.operands.as_slice() {
                    if mem.base.as_ref().is_some_and(|b| b.is_sp || b.id == 8) {
                        saved.insert((r.class, r.id));
                    }
                }
            } else if matches!(m, "ld" | "fld") {
                if let [Operand::Reg(r), Operand::Mem(mem)] = inst.operands.as_slice() {
                    if mem.base.as_ref().is_some_and(|b| b.is_sp || b.id == 8) {
                        restored.insert((r.class, r.id));
                    }
                }
            }
        }
    }
}

fn is_callee_saved(
    arch: Arch,
    cc: CallingConv,
    class: RegClass,
    id: u8,
    has_calls: bool,
) -> bool {
    match (arch, cc, class) {
        (Arch::X86_64, CallingConv::SysV64, RegClass::Gpr) => {
            matches!(id, 3 | 5 | 12 | 13 | 14 | 15)
        }
        (Arch::X86_64, CallingConv::Win64, RegClass::Gpr) => {
            matches!(id, 3 | 5 | 6 | 7 | 12 | 13 | 14 | 15)
        }
        (Arch::X86_64, CallingConv::Win64, RegClass::Vec) => (6..=15).contains(&id),
        (Arch::Aarch64, CallingConv::Aapcs64, RegClass::Gpr) => {
            (19..=29).contains(&id) || (has_calls && id == 30)
        }
        (Arch::Aarch64, CallingConv::Aapcs64, RegClass::Fp | RegClass::Vec) => {
            (8..=15).contains(&id)
        }
        (Arch::Riscv64, CallingConv::Lp64d, RegClass::Gpr) => {
            id == 8 || id == 9 || (18..=27).contains(&id) || (has_calls && id == 1)
        }
        (Arch::Riscv64, CallingConv::Lp64d, RegClass::Fp) => {
            id == 8 || id == 9 || (18..=27).contains(&id)
        }
        _ => false,
    }
}

fn canonical_reg_label(r: &Reg) -> String {
    match (r.arch, r.class) {
        (Arch::X86_64, RegClass::Gpr) => {
            crate::arch::x86_64::regs::GPR64
                .get(r.id as usize)
                .copied()
                .unwrap_or(&r.name)
                .to_string()
        }
        (Arch::Aarch64, RegClass::Gpr) if !r.is_sp && !r.is_zero => format!("x{}", r.id),
        _ => r.name.clone(),
    }
}

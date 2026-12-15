use crate::arch::parse_register;
use crate::diag::{AsmaDiag, AsmaError, Span};
use crate::ir::{
    AbiLocation, AbiParam, AbiSignature, AbiType, CondCode, DataItem, Function, FunctionItem,
    Instruction, MemAddr, MemIndexMode, Module, Operand, RelocModifier, Section, SectionKind,
    ShiftKind, SymbolRef,
};
use crate::syntax::lexer::{lex, Token, TokenKind};
use crate::target::{Arch, CallingConv};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default)]
pub struct BodyParseContext {
    pub consts: BTreeMap<String, i64>,
}

/// Parses a full `.asm` module.
pub fn parse_module(source: &str) -> Result<Module, AsmaError> {
    let tokens = lex(source)?;
    let mut p = Parser::new(tokens);
    p.parse_module()
}

/// Parses only the exported function signatures from a `.asm` file.
pub fn parse_signatures(source: &str) -> Result<(Arch, Vec<(String, AbiSignature, bool)>), AsmaError> {
    let module = parse_module(source)?;
    let mut out = Vec::new();
    for func in module.functions() {
        out.push((func.name.clone(), func.sig.clone(), func.export));
    }
    Ok((module.arch, out))
}

/// Parses an inline function body (used by FOL `asm` arms) with a known signature.
pub fn parse_function_body(
    name: impl Into<String>,
    arch: Arch,
    sig: AbiSignature,
    body_source: &str,
    ctx: &BodyParseContext,
) -> Result<Function, AsmaError> {
    let tokens = lex(body_source)?;
    let mut p = Parser::new(tokens);
    p.consts = ctx.consts.clone();
    let mut func = Function::new(name, arch, sig);
    p.parse_body_items(&mut func, false)?;
    resolve_param_aliases(&mut func)?;
    Ok(func)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    consts: BTreeMap<String, i64>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            consts: BTreeMap::new(),
        }
    }

    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_at(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn skip_seps(&mut self) {
        while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Semi) {
            self.bump();
        }
    }

    fn expect_ident(&mut self, msg: &str) -> Result<(String, Span), AsmaError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Ident(s) => Ok((s, tok.span)),
            _ => Err(AsmaError::single(AsmaDiag::error(
                "M1003",
                format!("expected {msg}, found {:?}", tok.kind),
                Some(tok.span),
            ))),
        }
    }

    fn expect_kind(&mut self, expected: TokenKind, label: &str) -> Result<Span, AsmaError> {
        let tok = self.bump();
        if tok.kind == expected {
            Ok(tok.span)
        } else {
            Err(AsmaError::single(AsmaDiag::error(
                "M1003",
                format!("expected {label}, found {:?}", tok.kind),
                Some(tok.span),
            )))
        }
    }

    fn parse_module(&mut self) -> Result<Module, AsmaError> {
        let mut arch: Option<Arch> = None;
        let mut cc: Option<CallingConv> = None;
        let mut sections: Vec<Section> = Vec::new();
        let mut cur_sec: Option<usize> = None;

        self.skip_seps();
        while self.peek().kind != TokenKind::Eof {
            match &self.peek().kind {
                TokenKind::DotIdent(dir) if dir == ".arch" => {
                    self.bump();
                    let (name, span) = self.expect_ident("architecture name")?;
                    let parsed = Arch::parse(&name).ok_or_else(|| {
                        AsmaError::single(AsmaDiag::error(
                            "M1004",
                            format!("unknown architecture '{name}'"),
                            Some(span),
                        ))
                    })?;
                    arch = Some(parsed);
                    if cc.is_none() {
                        cc = Some(parsed.default_calling_conv());
                    }
                }
                TokenKind::DotIdent(dir) if dir == ".abi" => {
                    self.bump();
                    let (name, span) = self.expect_ident("calling convention")?;
                    let cur_arch = arch.unwrap_or(Arch::X86_64);
                    let parsed = CallingConv::parse_for_arch(&name, cur_arch).ok_or_else(|| {
                        AsmaError::single(AsmaDiag::error(
                            "M2001",
                            format!("unknown calling convention '{name}'"),
                            Some(span),
                        ))
                    })?;
                    cc = Some(parsed);
                }
                TokenKind::DotIdent(dir) if dir == ".section" => {
                    self.bump();
                    let sec_name = match self.bump().kind {
                        TokenKind::DotIdent(s) | TokenKind::Ident(s) => s,
                        other => {
                            return Err(AsmaError::single(AsmaDiag::error(
                                "M1003",
                                format!("expected section name, found {other:?}"),
                                Some(self.peek().span),
                            )));
                        }
                    };
                    let mut align = None;
                    if self.peek().kind == TokenKind::Comma {
                        self.bump();
                        let (k, _) = self.expect_ident("section option")?;
                        if k == "align" {
                            self.expect_kind(TokenKind::Equals, "'='")?;
                            align = Some(self.parse_signed_int()? as u64);
                        }
                    }
                    let cur_arch = arch.unwrap_or(Arch::X86_64);
                    let kind = match sec_name.as_str() {
                        ".text" | "text" => SectionKind::Text,
                        ".rodata" | "rodata" => SectionKind::Rodata,
                        ".data" | "data" => SectionKind::Data,
                        ".bss" | "bss" => SectionKind::Bss,
                        _ => SectionKind::Data,
                    };
                    let sec = Section {
                        name: sec_name,
                        kind,
                        align: align.unwrap_or(match kind {
                            SectionKind::Text => cur_arch.code_alignment(),
                            _ => 8,
                        }),
                        data: Vec::new(),
                        functions: Vec::new(),
                    };
                    sections.push(sec);
                    cur_sec = Some(sections.len() - 1);
                }
                TokenKind::DotIdent(dir) if dir == ".export" => {
                    self.bump();
                    if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "fn") {
                        let cur_arch = arch.unwrap_or(Arch::X86_64);
                        let cur_cc = cc.unwrap_or_else(|| cur_arch.default_calling_conv());
                        let func = self.parse_fn(cur_arch, cur_cc, true)?;
                        let idx = ensure_section(&mut sections, cur_sec, SectionKind::Text, cur_arch);
                        cur_sec = Some(idx);
                        sections[idx].functions.push(func);
                    } else if matches!(&self.peek().kind, TokenKind::DotIdent(s) if s == ".sym") {
                        self.bump();
                        let (name, _) = self.expect_ident("symbol name")?;
                        if self.peek().kind == TokenKind::Colon {
                            self.bump();
                        }
                        let cur_arch = arch.unwrap_or(Arch::X86_64);
                        let idx = ensure_section(&mut sections, cur_sec, SectionKind::Rodata, cur_arch);
                        cur_sec = Some(idx);
                        sections[idx].data.push(DataItem::Label { name, export: true });
                    } else {
                        return Err(AsmaError::single(AsmaDiag::error(
                            "M1003",
                            "expected 'fn' or '.sym' after '.export'",
                            Some(self.peek().span),
                        )));
                    }
                }
                TokenKind::DotIdent(dir) if dir == ".sym" => {
                    self.bump();
                    let (name, _) = self.expect_ident("symbol name")?;
                    if self.peek().kind == TokenKind::Colon {
                        self.bump();
                    }
                    let cur_arch = arch.unwrap_or(Arch::X86_64);
                    let idx = ensure_section(&mut sections, cur_sec, SectionKind::Rodata, cur_arch);
                    cur_sec = Some(idx);
                    sections[idx].data.push(DataItem::Label {
                        name,
                        export: false,
                    });
                }
                TokenKind::DotIdent(dir) if is_data_directive(dir) => {
                    let items = self.parse_data_directive()?;
                    let cur_arch = arch.unwrap_or(Arch::X86_64);
                    let idx = ensure_section(&mut sections, cur_sec, SectionKind::Rodata, cur_arch);
                    cur_sec = Some(idx);
                    sections[idx].data.extend(items);
                }
                TokenKind::Ident(s) if s == "fn" => {
                    let cur_arch = arch.unwrap_or(Arch::X86_64);
                    let cur_cc = cc.unwrap_or_else(|| cur_arch.default_calling_conv());
                    let func = self.parse_fn(cur_arch, cur_cc, false)?;
                    let idx = ensure_section(&mut sections, cur_sec, SectionKind::Text, cur_arch);
                    cur_sec = Some(idx);
                    sections[idx].functions.push(func);
                }
                TokenKind::Ident(label_name) if self.peek_at(1).kind == TokenKind::Colon => {
                    let name = label_name.clone();
                    self.bump();
                    self.bump();
                    let cur_arch = arch.unwrap_or(Arch::X86_64);
                    let idx = ensure_section(&mut sections, cur_sec, SectionKind::Rodata, cur_arch);
                    cur_sec = Some(idx);
                    sections[idx].data.push(DataItem::Label {
                        name,
                        export: false,
                    });
                }
                other => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1003",
                        format!("unexpected top-level token {other:?}"),
                        Some(self.peek().span),
                    )));
                }
            }
            self.skip_seps();
        }

        let final_arch = arch.unwrap_or(Arch::X86_64);
        let final_cc = cc.unwrap_or_else(|| final_arch.default_calling_conv());
        Ok(Module {
            arch: final_arch,
            calling_conv: final_cc,
            sections,
        })
    }

    fn parse_fn(&mut self, arch: Arch, default_cc: CallingConv, export: bool) -> Result<Function, AsmaError> {
        let fn_span = self.bump().span;
        let mut cc = default_cc;
        let mut allow_unsaved = false;

        if self.peek().kind == TokenKind::LBracket {
            self.bump();
            while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
                let (opt, span) = self.expect_ident("function option")?;
                match opt.as_str() {
                    "abi" => {
                        self.expect_kind(TokenKind::Equals, "'='")?;
                        let val = match self.bump().kind {
                            TokenKind::Ident(s) | TokenKind::Str(s) => s,
                            other => {
                                return Err(AsmaError::single(AsmaDiag::error(
                                    "M1003",
                                    format!("expected abi name, found {other:?}"),
                                    Some(span),
                                )));
                            }
                        };
                        cc = CallingConv::parse_for_arch(&val, arch).ok_or_else(|| {
                            AsmaError::single(AsmaDiag::error(
                                "M2001",
                                format!("invalid abi '{val}' for arch '{arch}'"),
                                Some(span),
                            ))
                        })?;
                    }
                    "naked" => cc = CallingConv::Naked,
                    "allow_unsaved" => allow_unsaved = true,
                    _ => {
                        return Err(AsmaError::single(AsmaDiag::error(
                            "M1003",
                            format!("unknown function option '{opt}'"),
                            Some(span),
                        )));
                    }
                }
                if self.peek().kind == TokenKind::Comma {
                    self.bump();
                }
            }
            self.expect_kind(TokenKind::RBracket, "']'")?;
        }

        let (name, _) = self.expect_ident("function name")?;
        self.expect_kind(TokenKind::LParen, "'('")?;
        let mut params = Vec::new();
        self.skip_seps();
        while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
            let (pname, _) = self.expect_ident("parameter name")?;
            self.expect_kind(TokenKind::Colon, "':'")?;
            let (pty_str, pspan) = self.expect_ident("parameter type")?;
            let ty = AbiType::parse(&pty_str).ok_or_else(|| {
                AsmaError::single(AsmaDiag::error(
                    "M2002",
                    format!("unknown ABI type '{pty_str}'"),
                    Some(pspan),
                ))
            })?;
            params.push(AbiParam { name: pname, ty });
            self.skip_seps();
            if self.peek().kind == TokenKind::Comma {
                self.bump();
                self.skip_seps();
            }
        }
        self.expect_kind(TokenKind::RParen, "')'")?;

        let ret = if self.peek().kind == TokenKind::Arrow {
            self.bump();
            let (rty_str, rspan) = self.expect_ident("return type")?;
            AbiType::parse(&rty_str).ok_or_else(|| {
                AsmaError::single(AsmaDiag::error(
                    "M2002",
                    format!("unknown ABI return type '{rty_str}'"),
                    Some(rspan),
                ))
            })?
        } else {
            AbiType::Void
        };

        self.skip_seps();
        self.expect_kind(TokenKind::LBrace, "'{'")?;
        let mut func = Function {
            name,
            export,
            arch,
            sig: AbiSignature::new(params, ret, cc),
            allow_unsaved,
            clobbers: Vec::new(),
            items: Vec::new(),
            span: Some(fn_span),
        };
        self.parse_body_items(&mut func, true)?;
        resolve_param_aliases(&mut func)?;
        Ok(func)
    }

    fn parse_body_items(&mut self, func: &mut Function, expect_rbrace: bool) -> Result<(), AsmaError> {
        self.skip_seps();
        while self.peek().kind != TokenKind::Eof {
            if expect_rbrace && self.peek().kind == TokenKind::RBrace {
                self.bump();
                return Ok(());
            }
            match &self.peek().kind {
                TokenKind::DotIdent(name) if self.peek_at(1).kind == TokenKind::Colon => {
                    let label = name.clone();
                    let span = self.bump().span;
                    self.bump();
                    func.items.push(FunctionItem::Label {
                        name: label,
                        span: Some(span),
                    });
                }
                TokenKind::Ident(name) if self.peek_at(1).kind == TokenKind::Colon => {
                    let label = name.clone();
                    let span = self.bump().span;
                    self.bump();
                    func.items.push(FunctionItem::Label {
                        name: label,
                        span: Some(span),
                    });
                }
                TokenKind::DotIdent(dir) if dir == ".align" => {
                    let span = self.bump().span;
                    let bytes = self.parse_signed_int()? as u64;
                    func.items.push(FunctionItem::Align {
                        bytes,
                        span: Some(span),
                    });
                }
                TokenKind::DotIdent(dir) if is_data_directive(dir) => {
                    for item in self.parse_data_directive()? {
                        func.items.push(FunctionItem::Data(item));
                    }
                }
                TokenKind::Ident(_) => {
                    let inst = self.parse_instruction(func.arch)?;
                    func.items.push(FunctionItem::Inst(inst));
                }
                other => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1003",
                        format!("unexpected token in assembly body: {other:?}"),
                        Some(self.peek().span),
                    )));
                }
            }
            self.skip_seps();
        }
        if expect_rbrace {
            return Err(AsmaError::single(AsmaDiag::error(
                "M1003",
                "unclosed function body: expected '}'",
                Some(self.peek().span),
            )));
        }
        Ok(())
    }

    fn parse_instruction(&mut self, arch: Arch) -> Result<Instruction, AsmaError> {
        let (mut mnemonic, span) = self.expect_ident("instruction mnemonic")?;
        mnemonic.make_ascii_lowercase();
        let mut lock = false;
        if mnemonic == "lock" {
            lock = true;
            let (next_m, _) = self.expect_ident("instruction mnemonic after 'lock'")?;
            mnemonic = next_m.to_ascii_lowercase();
        }

        let mut operands = Vec::new();
        while !matches!(
            self.peek().kind,
            TokenKind::Newline | TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
        ) {
            let op = self.parse_operand(arch, &mnemonic, operands.len())?;
            operands.push(op);
            if self.peek().kind == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }

        Ok(Instruction::new(arch, mnemonic, operands)
            .with_span(Some(span))
            .with_lock(lock))
    }

    fn parse_operand(&mut self, arch: Arch, mnemonic: &str, op_idx: usize) -> Result<Operand, AsmaError> {
        match self.peek().kind.clone() {
            TokenKind::DollarIdent(name) => {
                self.bump();
                if name == "ret" {
                    Ok(Operand::RetAlias)
                } else {
                    Ok(Operand::ParamAlias(name))
                }
            }
            TokenKind::AtIdent(name) => {
                self.bump();
                Ok(Operand::Symbol(SymbolRef::plain(name)))
            }
            TokenKind::DotIdent(name) => {
                if let Some(val) = self.try_eval_const_expr()? {
                    if self.peek().kind == TokenKind::LParen {
                        return self.parse_riscv_mem(arch, val);
                    }
                    return Ok(Operand::Imm(val));
                }
                self.bump();
                Ok(Operand::Label(name))
            }
            TokenKind::Hash => {
                self.bump();
                let val = self.parse_const_or_int()?;
                Ok(Operand::Imm(val))
            }
            TokenKind::Int(_) | TokenKind::Minus => {
                let val = self.parse_signed_int()?;
                if self.peek().kind == TokenKind::LParen {
                    return self.parse_riscv_mem(arch, val);
                }
                Ok(Operand::Imm(val))
            }
            TokenKind::LParen if arch == Arch::Riscv64 => self.parse_riscv_mem(arch, 0),
            TokenKind::LBracket => self.parse_bracket_mem(arch, None),
            TokenKind::Ident(ref s) => {
                let lower = s.to_ascii_lowercase();
                if let Some(size_bits) = x86_size_prefix(&lower) {
                    if arch == Arch::X86_64 {
                        self.bump();
                        if matches!(&self.peek().kind, TokenKind::Ident(w) if w.eq_ignore_ascii_case("ptr")) {
                            self.bump();
                        }
                        return self.parse_bracket_mem(arch, Some(size_bits));
                    }
                }
                if matches!(lower.as_str(), "lo12" | "hi20" | "pcrel_hi" | "pcrel_lo")
                    && self.peek_at(1).kind == TokenKind::LParen
                {
                    let modifier = match lower.as_str() {
                        "lo12" => RelocModifier::Lo12,
                        "hi20" => RelocModifier::Hi20,
                        "pcrel_hi" => RelocModifier::PcrelHi,
                        _ => RelocModifier::PcrelLo,
                    };
                    self.bump();
                    self.bump();
                    let sym_name = match self.bump().kind {
                        TokenKind::AtIdent(n) | TokenKind::Ident(n) | TokenKind::DotIdent(n) => n,
                        other => {
                            return Err(AsmaError::single(AsmaDiag::error(
                                "M1003",
                                format!("expected symbol in relocation modifier, found {other:?}"),
                                Some(self.peek().span),
                            )));
                        }
                    };
                    self.expect_kind(TokenKind::RParen, "')'")?;
                    return Ok(Operand::Symbol(SymbolRef {
                        name: sym_name,
                        addend: 0,
                        modifier,
                    }));
                }
                if arch == Arch::Aarch64 {
                    if let Some(shift) = ShiftKind::parse(&lower) {
                        if matches!(
                            self.peek_at(1).kind,
                            TokenKind::Hash | TokenKind::Int(_)
                        ) {
                            self.bump();
                            if self.peek().kind == TokenKind::Hash {
                                self.bump();
                            }
                            let amt = self.parse_signed_int()? as u8;
                            return Ok(Operand::Shift {
                                kind: shift,
                                amount: amt,
                            });
                        }
                    }
                    if matches!(
                        mnemonic,
                        "csel" | "csinc" | "csinv" | "csneg" | "cset" | "csetm" | "cinc" | "cinv" | "cneg" | "fcsel"
                    ) && op_idx >= 1
                    {
                        if let Some(cc) = CondCode::parse(&lower) {
                            self.bump();
                            return Ok(Operand::Cond(cc));
                        }
                    }
                    if matches!(mnemonic, "dmb" | "dsb" | "isb") {
                        self.bump();
                        return Ok(Operand::Barrier(lower));
                    }
                    if matches!(mnemonic, "mrs" | "msr") && parse_register(arch, &lower).is_none() {
                        self.bump();
                        return Ok(Operand::SysReg(lower));
                    }
                }
                if arch == Arch::Riscv64 && mnemonic.starts_with("csr") && parse_register(arch, &lower).is_none() {
                    self.bump();
                    return Ok(Operand::SysReg(lower));
                }
                if arch == Arch::Riscv64 && mnemonic == "fence" {
                    self.bump();
                    return Ok(Operand::Barrier(lower));
                }
                if let Some(reg) = parse_register(arch, &lower) {
                    self.bump();
                    return Ok(Operand::Reg(reg));
                }
                let tok = self.bump();
                if let Some(&cval) = self.consts.get(&lower) {
                    return Ok(Operand::Imm(cval));
                }
                if matches!(
                    mnemonic,
                    "call" | "jmp" | "b" | "bl" | "j" | "tail" | "jal"
                ) {
                    return Ok(Operand::Label(match tok.kind {
                        TokenKind::Ident(id) => id,
                        _ => unreachable!(),
                    }));
                }
                Ok(Operand::Label(match tok.kind {
                    TokenKind::Ident(id) => id,
                    _ => unreachable!(),
                }))
            }
            other => Err(AsmaError::single(AsmaDiag::error(
                "M1003",
                format!("unexpected operand token {other:?}"),
                Some(self.peek().span),
            ))),
        }
    }

    fn parse_riscv_mem(&mut self, arch: Arch, disp: i64) -> Result<Operand, AsmaError> {
        self.expect_kind(TokenKind::LParen, "'('")?;
        let base = match self.peek().kind.clone() {
            TokenKind::DollarIdent(name) => {
                self.bump();
                let placeholder = crate::ir::Reg::special(arch, 255, 64, format!("${name}"));
                placeholder
            }
            TokenKind::Ident(name) => {
                let span = self.bump().span;
                parse_register(arch, &name).ok_or_else(|| {
                    AsmaError::single(AsmaDiag::error(
                        "M1005",
                        format!("unknown base register '{name}'"),
                        Some(span),
                    ))
                })?
            }
            other => {
                return Err(AsmaError::single(AsmaDiag::error(
                    "M1003",
                    format!("expected register in memory operand, found {other:?}"),
                    Some(self.peek().span),
                )));
            }
        };
        self.expect_kind(TokenKind::RParen, "')'")?;
        Ok(Operand::Mem(MemAddr {
            base: Some(base),
            disp,
            ..MemAddr::default()
        }))
    }

    fn parse_bracket_mem(&mut self, arch: Arch, size_hint: Option<u16>) -> Result<Operand, AsmaError> {
        self.expect_kind(TokenKind::LBracket, "'['")?;
        let mut mem = MemAddr {
            size_hint,
            ..MemAddr::default()
        };

        if arch == Arch::Aarch64 {
            let base = self.parse_mem_reg(arch)?;
            mem.base = Some(base);
            if self.peek().kind == TokenKind::Comma {
                self.bump();
                match self.peek().kind.clone() {
                    TokenKind::Hash => {
                        self.bump();
                        mem.disp = self.parse_const_or_int()?;
                    }
                    TokenKind::Int(_) | TokenKind::Minus => {
                        mem.disp = self.parse_signed_int()?;
                    }
                    TokenKind::DotIdent(_) => {
                        mem.disp = self.parse_const_or_int()?;
                    }
                    TokenKind::Ident(s) => {
                        let span = self.bump().span;
                        let reg = parse_register(arch, &s).ok_or_else(|| {
                            AsmaError::single(AsmaDiag::error(
                                "M1005",
                                format!("unknown index register '{s}'"),
                                Some(span),
                            ))
                        })?;
                        mem.index = Some(reg);
                        if self.peek().kind == TokenKind::Comma {
                            self.bump();
                            let (sk, sk_span) = self.expect_ident("shift/extend kind")?;
                            let kind = ShiftKind::parse(&sk).ok_or_else(|| {
                                AsmaError::single(AsmaDiag::error(
                                    "M1003",
                                    format!("unknown shift/extend '{sk}'"),
                                    Some(sk_span),
                                ))
                            })?;
                            let mut amt = 0u8;
                            if matches!(self.peek().kind, TokenKind::Hash | TokenKind::Int(_)) {
                                if self.peek().kind == TokenKind::Hash {
                                    self.bump();
                                }
                                amt = self.parse_signed_int()? as u8;
                            }
                            mem.shift = Some((kind, amt));
                        }
                    }
                    other => {
                        return Err(AsmaError::single(AsmaDiag::error(
                            "M1003",
                            format!("unexpected memory offset token {other:?}"),
                            Some(self.peek().span),
                        )));
                    }
                }
            }
            self.expect_kind(TokenKind::RBracket, "']'")?;
            if self.peek().kind == TokenKind::Bang {
                self.bump();
                mem.index_mode = MemIndexMode::PreIndex;
            } else if self.peek().kind == TokenKind::Comma
                && matches!(
                    self.peek_at(1).kind,
                    TokenKind::Hash | TokenKind::Int(_) | TokenKind::Minus
                )
            {
                self.bump();
                if self.peek().kind == TokenKind::Hash {
                    self.bump();
                }
                mem.disp = self.parse_const_or_int()?;
                mem.index_mode = MemIndexMode::PostIndex;
            }
            return Ok(Operand::Mem(mem));
        }

        // x86_64 memory expression: [base + index*scale + disp + @sym]
        let mut sign = 1i64;
        let mut first = true;
        while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
            if !first {
                match self.peek().kind {
                    TokenKind::Plus => {
                        self.bump();
                        sign = 1;
                    }
                    TokenKind::Minus => {
                        self.bump();
                        sign = -1;
                    }
                    _ => break,
                }
            } else if self.peek().kind == TokenKind::Minus {
                self.bump();
                sign = -1;
            }
            first = false;

            match self.peek().kind.clone() {
                TokenKind::DollarIdent(name) => {
                    self.bump();
                    let reg = crate::ir::Reg::special(arch, 255, 64, format!("${name}"));
                    if self.peek().kind == TokenKind::Star {
                        self.bump();
                        mem.scale = self.parse_signed_int()? as u8;
                        mem.index = Some(reg);
                    } else if mem.base.is_none() {
                        mem.base = Some(reg);
                    } else {
                        mem.index = Some(reg);
                    }
                }
                TokenKind::AtIdent(sym) => {
                    self.bump();
                    mem.symbol = Some(SymbolRef::plain(sym));
                }
                TokenKind::DotIdent(_) => {
                    let val = self.parse_const_or_int()?;
                    mem.disp += sign * val;
                }
                TokenKind::Int(_) => {
                    let val = self.parse_signed_int()?;
                    if self.peek().kind == TokenKind::Star {
                        self.bump();
                        let reg = self.parse_mem_reg(arch)?;
                        mem.scale = val as u8;
                        mem.index = Some(reg);
                    } else {
                        mem.disp += sign * val;
                    }
                }
                TokenKind::Ident(name) => {
                    let span = self.bump().span;
                    if name.eq_ignore_ascii_case("rip") {
                        mem.rip_relative = true;
                    } else if let Some(reg) = parse_register(arch, &name) {
                        if self.peek().kind == TokenKind::Star {
                            self.bump();
                            let scale = self.parse_signed_int()? as u8;
                            if !matches!(scale, 1 | 2 | 4 | 8) {
                                return Err(AsmaError::single(AsmaDiag::error(
                                    "M1006",
                                    format!("invalid x86_64 SIB scale '{scale}', expected 1, 2, 4, or 8"),
                                    Some(span),
                                )));
                            }
                            mem.scale = scale;
                            mem.index = Some(reg);
                        } else if mem.base.is_none() {
                            mem.base = Some(reg);
                        } else if mem.index.is_none() {
                            mem.index = Some(reg);
                        } else {
                            return Err(AsmaError::single(AsmaDiag::error(
                                "M1006",
                                "too many registers in memory address",
                                Some(span),
                            )));
                        }
                    } else if let Some(&cval) = self.consts.get(&name) {
                        mem.disp += sign * cval;
                    } else {
                        mem.symbol = Some(SymbolRef::plain(name));
                    }
                }
                other => {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1003",
                        format!("unexpected token in memory operand: {other:?}"),
                        Some(self.peek().span),
                    )));
                }
            }
        }
        self.expect_kind(TokenKind::RBracket, "']'")?;
        Ok(Operand::Mem(mem))
    }

    fn parse_mem_reg(&mut self, arch: Arch) -> Result<crate::ir::Reg, AsmaError> {
        match self.peek().kind.clone() {
            TokenKind::DollarIdent(name) => {
                self.bump();
                Ok(crate::ir::Reg::special(arch, 255, 64, format!("${name}")))
            }
            TokenKind::Ident(name) => {
                let span = self.bump().span;
                parse_register(arch, &name).ok_or_else(|| {
                    AsmaError::single(AsmaDiag::error(
                        "M1005",
                        format!("unknown register '{name}'"),
                        Some(span),
                    ))
                })
            }
            other => Err(AsmaError::single(AsmaDiag::error(
                "M1003",
                format!("expected register, found {other:?}"),
                Some(self.peek().span),
            ))),
        }
    }

    fn try_eval_const_expr(&mut self) -> Result<Option<i64>, AsmaError> {
        let TokenKind::DotIdent(ref name) = self.peek().kind else {
            return Ok(None);
        };
        if !matches!(name.as_str(), ".sizeof" | ".alignof" | ".offsetof") {
            return Ok(None);
        }
        let op = name.clone();
        let span = self.bump().span;
        self.expect_kind(TokenKind::LParen, "'('")?;
        let mut parts = Vec::new();
        while self.peek().kind != TokenKind::RParen && self.peek().kind != TokenKind::Eof {
            let (id, _) = self.expect_ident("type or field name")?;
            parts.push(id);
            if self.peek().kind == TokenKind::Comma {
                self.bump();
            }
        }
        self.expect_kind(TokenKind::RParen, "')'")?;
        let key = format!("{op}({})", parts.join(","));
        let val = self.consts.get(&key).copied().ok_or_else(|| {
            AsmaError::single(AsmaDiag::error(
                "M1007",
                format!("unresolved layout query '{key}'"),
                Some(span),
            ))
        })?;
        Ok(Some(val))
    }

    fn parse_const_or_int(&mut self) -> Result<i64, AsmaError> {
        if let Some(v) = self.try_eval_const_expr()? {
            return Ok(v);
        }
        self.parse_signed_int()
    }

    fn parse_signed_int(&mut self) -> Result<i64, AsmaError> {
        let neg = if self.peek().kind == TokenKind::Minus {
            self.bump();
            true
        } else {
            false
        };
        let tok = self.bump();
        match tok.kind {
            TokenKind::Int(v) => Ok(if neg { v.wrapping_neg() } else { v }),
            other => Err(AsmaError::single(AsmaDiag::error(
                "M1002",
                format!("expected integer literal, found {other:?}"),
                Some(tok.span),
            ))),
        }
    }

    fn parse_data_directive(&mut self) -> Result<Vec<DataItem>, AsmaError> {
        let tok = self.bump();
        let TokenKind::DotIdent(dir) = tok.kind else {
            unreachable!();
        };
        match dir.as_str() {
            ".align" => Ok(vec![DataItem::Align(self.parse_signed_int()? as u64)]),
            ".u8" | ".byte" => {
                let mut out = vec![DataItem::U8(self.parse_signed_int()? as u8)];
                while self.peek().kind == TokenKind::Comma {
                    self.bump();
                    out.push(DataItem::U8(self.parse_signed_int()? as u8));
                }
                Ok(out)
            }
            ".u16" | ".word" => {
                let mut out = vec![DataItem::U16(self.parse_signed_int()? as u16)];
                while self.peek().kind == TokenKind::Comma {
                    self.bump();
                    out.push(DataItem::U16(self.parse_signed_int()? as u16));
                }
                Ok(out)
            }
            ".u32" | ".long" => {
                let mut out = vec![DataItem::U32(self.parse_signed_int()? as u32)];
                while self.peek().kind == TokenKind::Comma {
                    self.bump();
                    out.push(DataItem::U32(self.parse_signed_int()? as u32));
                }
                Ok(out)
            }
            ".u64" | ".quad" => {
                let mut out = vec![DataItem::U64(self.parse_signed_int()? as u64)];
                while self.peek().kind == TokenKind::Comma {
                    self.bump();
                    out.push(DataItem::U64(self.parse_signed_int()? as u64));
                }
                Ok(out)
            }
            ".zero" => Ok(vec![DataItem::Zero(self.parse_signed_int()? as usize)]),
            ".ascii" => match self.bump().kind {
                TokenKind::Str(s) => Ok(vec![DataItem::Ascii(s)]),
                other => Err(AsmaError::single(AsmaDiag::error(
                    "M1003",
                    format!("expected string literal after '.ascii', found {other:?}"),
                    Some(tok.span),
                ))),
            },
            _ => Err(AsmaError::single(AsmaDiag::error(
                "M1003",
                format!("unknown data directive '{dir}'"),
                Some(tok.span),
            ))),
        }
    }
}

fn is_data_directive(s: &str) -> bool {
    matches!(
        s,
        ".align"
            | ".u8"
            | ".byte"
            | ".u16"
            | ".word"
            | ".u32"
            | ".long"
            | ".u64"
            | ".quad"
            | ".zero"
            | ".ascii"
    )
}

fn x86_size_prefix(s: &str) -> Option<u16> {
    match s {
        "byte" => Some(8),
        "word" => Some(16),
        "dword" => Some(32),
        "qword" => Some(64),
        "xmmword" => Some(128),
        "ymmword" => Some(256),
        _ => None,
    }
}

fn ensure_section(
    sections: &mut Vec<Section>,
    cur: Option<usize>,
    default_kind: SectionKind,
    arch: Arch,
) -> usize {
    if let Some(idx) = cur {
        return idx;
    }
    let sec = match default_kind {
        SectionKind::Text => Section::text(arch),
        SectionKind::Rodata => Section::rodata(),
        SectionKind::Data => Section::data(),
        SectionKind::Bss => Section::bss(),
    };
    sections.push(sec);
    sections.len() - 1
}

/// Resolves `$param` and `$ret` operand aliases to concrete physical ABI registers.
pub fn resolve_param_aliases(func: &mut Function) -> Result<(), AsmaError> {
    let slots = func.sig.param_locations(func.arch);
    let ret_loc = func.sig.return_location(func.arch);

    let resolve_reg = |alias: &str, span: Option<Span>| -> Result<crate::ir::Reg, AsmaError> {
        if alias == "ret" {
            let Some(AbiLocation::Reg { name, .. }) = &ret_loc else {
                return Err(AsmaError::single(AsmaDiag::error(
                    "M2003",
                    "cannot use '$ret' in a void or naked function",
                    span,
                )));
            };
            return parse_register(func.arch, name).ok_or_else(|| {
                AsmaError::single(AsmaDiag::error(
                    "M2003",
                    format!("failed to map '$ret' to register '{name}'"),
                    span,
                ))
            });
        }
        let Some((_, _, loc)) = slots.iter().find(|(n, _, _)| n == alias) else {
            return Err(AsmaError::single(AsmaDiag::error(
                "M1008",
                format!("unknown parameter alias '${alias}'"),
                span,
            )));
        };
        match loc {
            AbiLocation::Reg { name, .. } => parse_register(func.arch, name).ok_or_else(|| {
                AsmaError::single(AsmaDiag::error(
                    "M2003",
                    format!("failed to map '${alias}' to register '{name}'"),
                    span,
                ))
            }),
            AbiLocation::Stack { offset, .. } => Err(AsmaError::single(AsmaDiag::error(
                "M2004",
                format!(
                    "parameter '${alias}' is passed on the stack (entry offset {offset}) and cannot be used inside a memory address; load it into a register first"
                ),
                span,
            ))),
        }
    };

    // Track per-instruction stack delta across the CFG so stack-passed aliases stay accurate after prologue pushes.
    let cfg = crate::analyze::cfg::build_cfg(func);
    let mut item_sp_delta: std::collections::HashMap<usize, i64> = std::collections::HashMap::new();
    let mut block_entry_delta: Vec<Option<i64>> = vec![None; cfg.blocks.len()];
    if !cfg.blocks.is_empty() {
        let mut queue = std::collections::VecDeque::new();
        block_entry_delta[0] = Some(0);
        queue.push_back(0usize);
        while let Some(bid) = queue.pop_front() {
            let mut delta = block_entry_delta[bid].unwrap_or(0);
            for &idx in &cfg.blocks[bid].item_indices {
                item_sp_delta.entry(idx).or_insert(delta);
                if let FunctionItem::Inst(inst) = &func.items[idx] {
                    if let Some(d) = crate::arch::inst_effects(inst).stack_delta {
                        delta += d;
                    }
                }
            }
            for &succ in &cfg.blocks[bid].successors {
                if block_entry_delta[succ].is_none() {
                    block_entry_delta[succ] = Some(delta);
                    queue.push_back(succ);
                }
            }
        }
    }

    let sp_name = match func.arch {
        Arch::X86_64 => "rsp",
        Arch::Aarch64 | Arch::Riscv64 => "sp",
    };
    let sp_reg = parse_register(func.arch, sp_name);

    for (idx, item) in func.items.iter_mut().enumerate() {
        let FunctionItem::Inst(inst) = item else {
            continue;
        };
        let span = inst.span;
        let cur_delta = item_sp_delta.get(&idx).copied().unwrap_or(0);
        for op in &mut inst.operands {
            match op {
                Operand::ParamAlias(name) => {
                    let Some((_, _, loc)) = slots.iter().find(|(n, _, _)| n == name.as_str()) else {
                        return Err(AsmaError::single(AsmaDiag::error(
                            "M1008",
                            format!("unknown parameter alias '${name}'"),
                            span,
                        )));
                    };
                    match loc {
                        AbiLocation::Reg { name: rname, .. } => {
                            let reg = parse_register(func.arch, rname).ok_or_else(|| {
                                AsmaError::single(AsmaDiag::error(
                                    "M2003",
                                    format!("failed to map '${name}' to register '{rname}'"),
                                    span,
                                ))
                            })?;
                            *op = Operand::Reg(reg);
                        }
                        AbiLocation::Stack { offset, width } => {
                            let base = sp_reg.clone().ok_or_else(|| {
                                AsmaError::single(AsmaDiag::error(
                                    "M2004",
                                    format!("failed to map stack pointer '{sp_name}' for '${name}'"),
                                    span,
                                ))
                            })?;
                            *op = Operand::Mem(MemAddr {
                                base: Some(base),
                                disp: (*offset as i64) - cur_delta,
                                size_hint: Some(*width),
                                ..MemAddr::default()
                            });
                        }
                    }
                }
                Operand::RetAlias => {
                    let reg = resolve_reg("ret", span)?;
                    *op = Operand::Reg(reg);
                }
                Operand::Mem(mem) => {
                    if let Some(base) = &mem.base {
                        if let Some(alias) = base.name.strip_prefix('$') {
                            mem.base = Some(resolve_reg(alias, span)?);
                        }
                    }
                    if let Some(idx_reg) = &mem.index {
                        if let Some(alias) = idx_reg.name.strip_prefix('$') {
                            mem.index = Some(resolve_reg(alias, span)?);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

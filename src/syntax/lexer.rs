use crate::diag::{AsmaDiag, AsmaError, Span};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Ident(String),
    DotIdent(String),
    DollarIdent(String),
    AtIdent(String),
    Int(i64),
    Str(String),
    Colon,
    Comma,
    Semi,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Plus,
    Minus,
    Star,
    Hash,
    Bang,
    Equals,
    Arrow,
    Newline,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn lex(src: &str) -> Result<Vec<Token>, AsmaError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut col = 1u32;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
                col += 1;
            }
            b'\n' => {
                tokens.push(Token {
                    kind: TokenKind::Newline,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                line += 1;
                col = 1;
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                    col += 1;
                }
            }
            b'#' if i + 1 < bytes.len() && bytes[i + 1] == b' ' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                    col += 1;
                }
            }
            b':' => {
                tokens.push(Token {
                    kind: TokenKind::Colon,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b';' => {
                tokens.push(Token {
                    kind: TokenKind::Semi,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'{' => {
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'}' => {
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'-' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
                tokens.push(Token {
                    kind: TokenKind::Arrow,
                    span: Span::new(line, col, i, 2),
                });
                i += 2;
                col += 2;
            }
            b'-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'#' => {
                tokens.push(Token {
                    kind: TokenKind::Hash,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'!' => {
                tokens.push(Token {
                    kind: TokenKind::Bang,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Equals,
                    span: Span::new(line, col, i, 1),
                });
                i += 1;
                col += 1;
            }
            b'"' => {
                let start = i;
                let start_col = col;
                i += 1;
                col += 1;
                let mut val = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c == b'"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if c == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        col += 1;
                        match bytes[i] {
                            b'n' => val.push('\n'),
                            b'r' => val.push('\r'),
                            b't' => val.push('\t'),
                            b'0' => val.push('\0'),
                            b'\\' => val.push('\\'),
                            b'"' => val.push('"'),
                            other => val.push(other as char),
                        }
                        i += 1;
                        col += 1;
                    } else {
                        val.push(c as char);
                        i += 1;
                        col += 1;
                    }
                }
                if !closed {
                    return Err(AsmaError::single(AsmaDiag::error(
                        "M1001",
                        "unterminated string literal",
                        Some(Span::new(line, start_col, start, i - start)),
                    )));
                }
                tokens.push(Token {
                    kind: TokenKind::Str(val),
                    span: Span::new(line, start_col, start, i - start),
                });
            }
            b'.' => {
                let start = i;
                let start_col = col;
                i += 1;
                col += 1;
                while i < bytes.len() && is_ident_cont(bytes[i]) {
                    i += 1;
                    col += 1;
                }
                let text = src[start..i].to_string();
                tokens.push(Token {
                    kind: TokenKind::DotIdent(text),
                    span: Span::new(line, start_col, start, i - start),
                });
            }
            b'$' => {
                let start = i;
                let start_col = col;
                i += 1;
                col += 1;
                while i < bytes.len() && is_ident_cont(bytes[i]) {
                    i += 1;
                    col += 1;
                }
                let name = src[start + 1..i].to_string();
                tokens.push(Token {
                    kind: TokenKind::DollarIdent(name),
                    span: Span::new(line, start_col, start, i - start),
                });
            }
            b'@' => {
                let start = i;
                let start_col = col;
                i += 1;
                col += 1;
                while i < bytes.len() && (is_ident_cont(bytes[i]) || bytes[i] == b'.') {
                    i += 1;
                    col += 1;
                }
                let name = src[start + 1..i].to_string();
                tokens.push(Token {
                    kind: TokenKind::AtIdent(name),
                    span: Span::new(line, start_col, start, i - start),
                });
            }
            b'0'..=b'9' => {
                let start = i;
                let start_col = col;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let raw = src[start..i].replace('_', "");
                let val = parse_int(&raw).ok_or_else(|| {
                    AsmaError::single(AsmaDiag::error(
                        "M1002",
                        format!("invalid integer literal '{raw}'"),
                        Some(Span::new(line, start_col, start, i - start)),
                    ))
                })?;
                tokens.push(Token {
                    kind: TokenKind::Int(val),
                    span: Span::new(line, start_col, start, i - start),
                });
            }
            c if is_ident_start(c) => {
                let start = i;
                let start_col = col;
                while i < bytes.len() && (is_ident_cont(bytes[i]) || bytes[i] == b'.') {
                    i += 1;
                    col += 1;
                }
                let text = src[start..i].to_string();
                tokens.push(Token {
                    kind: TokenKind::Ident(text),
                    span: Span::new(line, start_col, start, i - start),
                });
            }
            other => {
                return Err(AsmaError::single(AsmaDiag::error(
                    "M1001",
                    format!("unexpected character '{}'", other as char),
                    Some(Span::new(line, col, i, 1)),
                )));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(line, col, i, 0),
    });
    Ok(tokens)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn parse_int(raw: &str) -> Option<i64> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok().map(|v| v as i64)
    } else if let Some(bin) = raw.strip_prefix("0b").or_else(|| raw.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2).ok().map(|v| v as i64)
    } else if let Some(oct) = raw.strip_prefix("0o").or_else(|| raw.strip_prefix("0O")) {
        u64::from_str_radix(oct, 8).ok().map(|v| v as i64)
    } else {
        raw.parse::<u64>().ok().map(|v| v as i64)
    }
}

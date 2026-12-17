use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: u32,
    pub column: u32,
    pub offset: usize,
    pub len: usize,
}
crate::json_struct! {
    Span {
        line: "line",
        column: "column",
        offset: "offset",
        len: "len",
    }
}

impl Span {
    pub const fn new(line: u32, column: u32, offset: usize, len: usize) -> Self {
        Self {
            line,
            column,
            offset,
            len,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagSeverity {
    Error,
    Warning,
}
crate::json_enum! {
    DiagSeverity {
        Error: "error",
        Warning: "warning",
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmaDiag {
    pub code: String,
    pub severity: DiagSeverity,
    pub message: String,
    pub span: Option<Span>,
    pub hint: Option<String>,
}
crate::json_struct! {
    AsmaDiag {
        code: "code",
        severity: "severity",
        message: "message",
        span: "span",
        hint: "hint",
    }
}

impl AsmaDiag {
    pub fn error(code: impl Into<String>, message: impl Into<String>, span: Option<Span>) -> Self {
        Self {
            code: code.into(),
            severity: DiagSeverity::Error,
            message: message.into(),
            span,
            hint: None,
        }
    }

    pub fn warning(code: impl Into<String>, message: impl Into<String>, span: Option<Span>) -> Self {
        Self {
            code: code.into(),
            severity: DiagSeverity::Warning,
            message: message.into(),
            span,
            hint: None,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

impl fmt::Display for AsmaDiag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(span) = self.span {
            write!(
                f,
                "[{}] line {}:{}: {}",
                self.code, span.line, span.column, self.message
            )?;
        } else {
            write!(f, "[{}] {}", self.code, self.message)?;
        }
        if let Some(hint) = &self.hint {
            write!(f, " (hint: {hint})")?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum AsmaError {
    Diagnostics(Vec<AsmaDiag>),
    Object(String),
    Io(std::io::Error),
}

impl fmt::Display for AsmaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Diagnostics(diags) => write!(f, "{}", format_diags(diags)),
            Self::Object(message) => write!(f, "object error: {message}"),
            Self::Io(err) => write!(f, "io error: {err}"),
        }
    }
}

impl std::error::Error for AsmaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for AsmaError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl AsmaError {
    pub fn single(diag: AsmaDiag) -> Self {
        Self::Diagnostics(vec![diag])
    }

    pub fn diagnostics(&self) -> &[AsmaDiag] {
        match self {
            Self::Diagnostics(diags) => diags,
            _ => &[],
        }
    }
}

fn format_diags(diags: &[AsmaDiag]) -> String {
    diags
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

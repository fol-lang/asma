pub mod abi;
pub mod cfg;

pub use abi::{analyze_function, FunctionAnalysis};
pub use cfg::{build_cfg, BasicBlock, Cfg};

use crate::diag::{AsmaDiag, DiagSeverity};
use crate::ir::Module;

#[derive(Debug, Clone, Default)]
pub struct AnalysisReport {
    pub functions: Vec<FunctionAnalysis>,
    pub diagnostics: Vec<AsmaDiag>,
}
crate::json_struct! {
    AnalysisReport {
        functions: "functions",
        diagnostics: "diagnostics",
    }
}

impl AnalysisReport {
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == DiagSeverity::Error)
    }
}

/// Runs static CFG, ABI, stack-alignment, and clobber checks across all functions in a module.
pub fn analyze_module(module: &Module) -> AnalysisReport {
    let mut functions = Vec::new();
    let mut diagnostics = Vec::new();
    for func in module.functions() {
        let analysis = analyze_function(func);
        diagnostics.extend(analysis.diagnostics.iter().cloned());
        functions.push(analysis);
    }
    AnalysisReport {
        functions,
        diagnostics,
    }
}

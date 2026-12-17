pub const ASMA_SCHEMA_VERSION: u32 = 1;
pub const ASMA_CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmaContractInfo {
    pub schema_version: u32,
    pub crate_version: String,
    pub supported_arches: Vec<String>,
}
crate::json_struct! {
    AsmaContractInfo {
        schema_version: "schema_version",
        crate_version: "crate_version",
        supported_arches: "supported_arches",
    }
}

pub fn contract_info() -> AsmaContractInfo {
    AsmaContractInfo {
        schema_version: ASMA_SCHEMA_VERSION,
        crate_version: ASMA_CRATE_VERSION.to_string(),
        supported_arches: vec![
            "x86_64".to_string(),
            "aarch64".to_string(),
            "riscv64".to_string(),
        ],
    }
}

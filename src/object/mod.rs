pub mod eh_frame;
pub mod emit;
pub(crate) mod parse;
pub mod read;
mod write;

pub use emit::emit_object;
pub use read::{disassemble_object, read_object, DecodedObject, ObjectRelocation, ObjectSymbol, RawSection};

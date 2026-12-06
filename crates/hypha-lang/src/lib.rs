//! Hypha v0.2 front end: source -> AST -> bytecode.

pub mod ast;
pub mod codegen;

pub use ast::{parse, Kernel, Program, Ty, TypeDecl};
pub use codegen::{compile, Compiled, KernelMeta};

/// Parse and compile in one step.
pub fn build(src: &str) -> Result<Compiled, String> {
    let prog = parse(src)?;
    compile(&prog)
}
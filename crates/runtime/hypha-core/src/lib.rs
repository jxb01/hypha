//! Hypha core: bytecode format, verifier, reference interpreter.

pub mod backend;
pub mod ir;
pub mod quick;
pub mod slot;
pub mod vm_simt;
pub mod verify;
pub mod vm;

pub use ir::{Func, Module};
pub use backend::{Backend, Caps, Cpu, Prepared, RunSpec, Support};
pub use slot::{Slot, Snapshot};
pub use verify::{parse, verify, verify_module, verify_module_flags, Verified, FLAG_CROSS_LANE};
pub use vm::{run, Config, LaneOutcome, LogEntry, RunResult};

pub const TRAP_DIV0: u32 = 1;
pub const TRAP_OOB: u32 = 2;
pub const TRAP_PC: u32 = 3;
pub const TRAP_STEP: u32 = 4;
pub const TRAP_STACK: u32 = 5;
pub const TRAP_DIVERGE: u32 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadMagic,
    BadVersion(u16),
    BadHash,
    Truncated,
    CodeTooLarge { words: usize },
    BadOpcode { at: usize, op: u8 },
    BadRegister { at: usize, reg: u8 },
    BadScope { at: usize },
    BadConst { at: usize },
    UnbalancedControl { at: usize },
    BadFuncEntry { func: usize },
    RecursiveCall { from: usize, to: usize },
    MissingEffect { at: usize, need: u16 },
    LayoutMismatch { func: usize },
    Unsupported { at: usize, what: &'static str },
    Trap(u32),
    StepLimit,
}

impl Error {
    /// Stable numeric code for the C ABI. Never renumber.
    pub fn code(&self) -> i32 {
        match self {
            Error::BadMagic => 1,
            Error::BadVersion(_) => 2,
            Error::BadHash => 3,
            Error::Truncated => 4,
            Error::CodeTooLarge { .. } => 5,
            Error::BadOpcode { .. } => 6,
            Error::BadRegister { .. } => 7,
            Error::BadScope { .. } => 8,
            Error::BadConst { .. } => 9,
            Error::UnbalancedControl { .. } => 10,
            Error::BadFuncEntry { .. } => 11,
            Error::RecursiveCall { .. } => 12,
            Error::MissingEffect { .. } => 13,
            Error::LayoutMismatch { .. } => 14,
            Error::Unsupported { .. } => 15,
            Error::Trap(_) => 16,
            Error::StepLimit => 17,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadMagic => write!(f, "bad magic"),
            Error::BadVersion(v) => write!(f, "unsupported version {v}"),
            Error::BadHash => write!(f, "content hash mismatch"),
            Error::Truncated => write!(f, "truncated or malformed module"),
            Error::CodeTooLarge { words } => write!(f, "code too large: {words} words"),
            Error::BadOpcode { at, op } => write!(f, "bad opcode {op:#04x} at {at}"),
            Error::BadRegister { at, reg } => write!(f, "register r{reg} out of range at {at}"),
            Error::BadScope { at } => write!(f, "bad memory scope at {at}"),
            Error::BadConst { at } => write!(f, "const index out of range at {at}"),
            Error::UnbalancedControl { at } => write!(f, "unbalanced control flow at {at}"),
            Error::BadFuncEntry { func } => write!(f, "bad entry point for function {func}"),
            Error::RecursiveCall { from, to } => write!(f, "recursive call {from} -> {to}"),
            Error::MissingEffect { at, need } => write!(f, "missing effect {need} at {at}"),
            Error::LayoutMismatch { func } => write!(f, "layout hash mismatch in function {func}"),
            Error::Unsupported { at, what } => write!(f, "unsupported at {at}: {what}"),
            Error::Trap(c) => write!(f, "trap {c}"),
            Error::StepLimit => write!(f, "step limit"),
        }
    }
}

impl std::error::Error for Error {}

/// Tier-up bookkeeping. The decision is made on cumulative interpreted cost,
/// not on launch count (see docs/OPTIMIZER.md).
#[derive(Debug, Default, Clone, Copy)]
pub struct TierCounter {
    pub launches: u64,
    pub instrs: u64,
}

impl TierCounter {
    pub fn observe(&mut self, r: &RunResult) {
        self.launches += 1;
        self.instrs += r.total_instrs;
    }

    /// True when interpreting has already cost more than compiling would:
    /// instrs * 4 > compile_cost_instrs * 5  (i.e. 1.25x the compile cost).
    pub fn should_compile(&self, compile_cost_instrs: u64) -> bool {
        self.instrs.saturating_mul(4) > compile_cost_instrs.saturating_mul(5)
    }
}
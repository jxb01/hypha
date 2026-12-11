//! Hypha bytecode: module format + instruction encoding.
//!
//! 32-bit fixed-width instructions. See docs/IR.md.

pub const MAGIC: [u8; 4] = *b"HYPH";
pub const VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 24;
pub const FUNC_REC: usize = 16;
pub const CONST_REC: usize = 8;
pub const MAX_REGS: usize = 32;
pub const SLOT_SIZE: usize = 64 * 1024;
pub const MAX_CODE_WORDS: usize = (SLOT_SIZE - HEADER_SIZE) / 4;

/// Opcodes (6 bits). Exactly 64 slots; do not renumber without bumping VERSION.
pub mod op {
    pub const MOVC: u8 = 0x00;
    pub const MOVI: u8 = 0x01;
    pub const MOV: u8 = 0x02;
    pub const ADDI: u8 = 0x03;
    pub const ADD: u8 = 0x04;
    pub const SUB: u8 = 0x05;
    pub const MUL: u8 = 0x06;
    pub const DIV: u8 = 0x07;
    pub const MOD: u8 = 0x08;
    pub const NEG: u8 = 0x09;
    pub const AND: u8 = 0x0A;
    pub const OR: u8 = 0x0B;
    pub const XOR: u8 = 0x0C;
    pub const SHL: u8 = 0x0D;
    pub const SHR: u8 = 0x0E;
    pub const SAR: u8 = 0x0F;
    pub const NOT: u8 = 0x10;
    pub const FADD: u8 = 0x11;
    pub const FSUB: u8 = 0x12;
    pub const FMUL: u8 = 0x13;
    pub const FDIV: u8 = 0x14;
    pub const FSQRT: u8 = 0x15;
    pub const FABS: u8 = 0x16;
    pub const FNEG: u8 = 0x17;
    pub const FMIN: u8 = 0x18;
    pub const FMAX: u8 = 0x19;
    pub const IEQ: u8 = 0x1A;
    pub const INE: u8 = 0x1B;
    pub const ILT: u8 = 0x1C;
    pub const ILE: u8 = 0x1D;
    pub const IGT: u8 = 0x1E;
    pub const IGE: u8 = 0x1F;
    pub const FEQ: u8 = 0x20;
    pub const FNE: u8 = 0x21;
    pub const FLT: u8 = 0x22;
    pub const FLE: u8 = 0x23;
    pub const FGT: u8 = 0x24;
    pub const FGE: u8 = 0x25;
    pub const IF: u8 = 0x26;
    pub const ELSE: u8 = 0x27;
    pub const ENDIF: u8 = 0x28;
    pub const LOOP: u8 = 0x29;
    pub const ENDLOOP: u8 = 0x2A;
    pub const BREAK: u8 = 0x2B;
    pub const CONTINUE: u8 = 0x2C;
    pub const RET: u8 = 0x2D;
    pub const FUN: u8 = 0x2E;
    pub const LOAD: u8 = 0x2F;
    pub const STORE: u8 = 0x30;
    pub const LOADC: u8 = 0x31;
    pub const STOREC: u8 = 0x32;
    pub const I2F: u8 = 0x33;
    pub const F2I: u8 = 0x34;
    pub const EXP: u8 = 0x35;
    pub const COMPACT: u8 = 0x36;
    pub const SCAN: u8 = 0x37;
    pub const BALLOT: u8 = 0x38;
    pub const LANEID: u8 = 0x39;
    pub const GROUPID: u8 = 0x3A;
    pub const LANECOUNT: u8 = 0x3B;
    pub const GROUPCOUNT: u8 = 0x3C;
    pub const CLOCK: u8 = 0x3D;
    pub const TRAP: u8 = 0x3E;
    pub const LOG: u8 = 0x3F;

    pub fn name(o: u8) -> &'static str {
        match o {
            0x00 => "MOVC", 0x01 => "MOVI", 0x02 => "MOV", 0x03 => "ADDI",
            0x04 => "ADD", 0x05 => "SUB", 0x06 => "MUL", 0x07 => "DIV",
            0x08 => "MOD", 0x09 => "NEG", 0x0A => "AND", 0x0B => "OR",
            0x0C => "XOR", 0x0D => "SHL", 0x0E => "SHR", 0x0F => "SAR",
            0x10 => "NOT", 0x11 => "FADD", 0x12 => "FSUB", 0x13 => "FMUL",
            0x14 => "FDIV", 0x15 => "FSQRT", 0x16 => "FABS", 0x17 => "FNEG",
            0x18 => "FMIN", 0x19 => "FMAX", 0x1A => "IEQ", 0x1B => "INE",
            0x1C => "ILT", 0x1D => "ILE", 0x1E => "IGT", 0x1F => "IGE",
            0x20 => "FEQ", 0x21 => "FNE", 0x22 => "FLT", 0x23 => "FLE",
            0x24 => "FGT", 0x25 => "FGE", 0x26 => "IF", 0x27 => "ELSE",
            0x28 => "ENDIF", 0x29 => "LOOP", 0x2A => "ENDLOOP", 0x2B => "BREAK",
            0x2C => "CONTINUE", 0x2D => "RET", 0x2E => "FUN", 0x2F => "LOAD",
            0x30 => "STORE", 0x31 => "LOADC", 0x32 => "STOREC", 0x33 => "I2F",
            0x34 => "F2I", 0x35 => "EXP", 0x36 => "COMPACT", 0x37 => "SCAN",
            0x38 => "BALLOT", 0x39 => "LANEID", 0x3A => "GROUPID", 0x3B => "LANECOUNT",
            0x3C => "GROUPCOUNT", 0x3D => "CLOCK", 0x3E => "TRAP", 0x3F => "LOG",
            _ => "?",
        }
    }
}

pub mod scope {
    pub const LANE: u8 = 0;
    pub const GROUP: u8 = 1;
    pub const GLOBAL: u8 = 2;
}

pub mod effects {
    pub const IO: u16 = 1 << 0;
    pub const WRITE: u16 = 1 << 1;
    pub const ATOMIC: u16 = 1 << 2;
    pub const INPUT: u16 = 1 << 3;
}

// ---- encoders -------------------------------------------------------------

pub fn a(op: u8, dst: u8, x: u8, y: u8) -> u32 {
    ((op as u32) << 26) | ((dst as u32 & 31) << 21) | ((x as u32 & 31) << 16) | ((y as u32 & 31) << 11)
}
pub fn b(op: u8, dst: u8, x: u8, imm: i16) -> u32 {
    ((op as u32) << 26) | ((dst as u32 & 31) << 21) | ((x as u32 & 31) << 16) | (imm as u16 as u32)
}
pub fn c(op: u8, target: u32) -> u32 {
    ((op as u32) << 26) | (target & 0x03FF_FFFF)
}
pub fn d(op: u8, dst: u8, base: u8, sc: u8, off: i16) -> u32 {
    ((op as u32) << 26)
        | ((dst as u32 & 31) << 21)
        | ((base as u32 & 31) << 16)
        | ((sc as u32 & 15) << 12)
        | (off as u16 as u32 & 0x0FFF)
}
pub fn e(op: u8, dst: u8, idx: u32) -> u32 {
    ((op as u32) << 26) | ((dst as u32 & 31) << 21) | (idx & 0x001F_FFFF)
}

// ---- decoders -------------------------------------------------------------

pub fn op_of(w: u32) -> u8 { (w >> 26) as u8 }
pub fn dst_of(w: u32) -> u8 { ((w >> 21) & 31) as u8 }
pub fn a_of(w: u32) -> u8 { ((w >> 16) & 31) as u8 }
pub fn b_of(w: u32) -> u8 { ((w >> 11) & 31) as u8 }
pub fn imm_of(w: u32) -> i16 { w as u16 as i16 }
pub fn target_of(w: u32) -> u32 { w & 0x03FF_FFFF }
pub fn scope_of(w: u32) -> u8 { ((w >> 12) & 15) as u8 }
pub fn off_of(w: u32) -> i16 { ((w & 0x0FFF) as u16 as i16) << 4 >> 4 }
pub fn idx_of(w: u32) -> u32 { w & 0x001F_FFFF }

/// Transcendental selector for `FUN` (stored in the spare low bits).
pub fn fun_of(w: u32) -> usize { (w & 0x7FF) as usize }

/// Which operand shape an opcode uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fmt { A, B, C, D, E, None }

pub fn fmt(op: u8) -> Fmt {
    use op::*;
    match op {
        MOVI | ADDI | TRAP => Fmt::B,
        MOVC => Fmt::E,
        IF | ELSE | ENDIF | LOOP | ENDLOOP | BREAK | CONTINUE => Fmt::C,
        LOAD | STORE | LOADC | STOREC => Fmt::D,
        RET | LANEID | GROUPID | LANECOUNT | GROUPCOUNT | CLOCK => Fmt::None,
        _ => Fmt::A,
    }
}

// ---- module ---------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct Func {
    pub name_hash: u32,
    pub entry: u32,
    pub n_regs: u8,
    pub n_params: u8,
    pub effects: u16,
    pub layout_hash: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Module {
    pub entry: u32,
    pub funcs: Vec<Func>,
    pub consts: Vec<u32>,
    pub code: Vec<u32>,
}

#[allow(dead_code)]
fn fnv(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &x in bytes {
        h ^= x as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// FNV-1a over the whole file, with the stored hash field (20..24) skipped.
pub fn content_hash(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for (i, &x) in bytes.iter().enumerate() {
        if (20..24).contains(&i) { continue; }
        h ^= x as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

impl Module {
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            HEADER_SIZE + self.funcs.len() * FUNC_REC + self.consts.len() * CONST_REC + self.code.len() * 4,
        );
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.entry.to_le_bytes());
        out.extend_from_slice(&(self.funcs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.consts.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for f in &self.funcs {
            out.extend_from_slice(&f.name_hash.to_le_bytes());
            out.extend_from_slice(&f.entry.to_le_bytes());
            out.push(f.n_regs);
            out.push(f.n_params);
            out.extend_from_slice(&f.effects.to_le_bytes());
            out.extend_from_slice(&f.layout_hash.to_le_bytes());
        }
        for c in &self.consts {
            out.push(0u8);
            out.extend_from_slice(&[0u8; 3]);
            out.extend_from_slice(&c.to_le_bytes());
        }
        for w in &self.code {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let h = content_hash(&out);
        out[20..24].copy_from_slice(&h.to_le_bytes());
        out
    }
}
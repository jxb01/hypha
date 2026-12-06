//! T0.5: quickening (decode once) + superinstruction fusion (bytecode -> bytecode).
//!
//! Two conversions happen at load time:
//!   1. bitfield decode -> Decoded structs (no shifts in the hot loop)
//!   2. adjacent patterns -> fused pseudo-ops (one dispatch instead of 2-3)
//!
//! The wire format never changes; fusion lives entirely in this layer, so the
//! verifier, the hashes and the C ABI are untouched.

use crate::ir::{self, op};
use crate::verify::Verified;
use crate::{Config, Error, LaneOutcome, LogEntry, RunResult, TRAP_DIV0, TRAP_OOB, TRAP_PC, TRAP_STACK};

/// Fused pseudo-opcodes (only exist in the decoded stream, never on the wire).
pub const F_LOADALU: u8 = 0x80;
pub const F_RMW: u8 = 0x81;

#[derive(Clone, Copy, Debug, Default)]
pub struct Decoded {
    pub op: u8,
    pub dst: u8,
    pub a: u8,
    pub b: u8,
    pub imm: i32,
    pub scope: u8,
    pub off: i32,
    pub target: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub instrs: Vec<Decoded>,
    pub jump: Vec<u32>,
    /// wire index -> decoded index (for function entries)
    pub map: Vec<u32>,
    pub fused: usize,
}

fn decode(w: u32) -> Decoded {
    Decoded {
        op: ir::op_of(w),
        dst: ir::dst_of(w),
        a: ir::a_of(w),
        b: ir::b_of(w),
        imm: ir::imm_of(w) as i32,
        scope: ir::scope_of(w),
        off: ir::off_of(w) as i32,
        target: ir::target_of(w),
    }
}

fn alu(opc: u8, x: u32, y: u32) -> Option<u32> {
    Some(match opc {
        op::ADD => x.wrapping_add(y),
        op::SUB => x.wrapping_sub(y),
        op::MUL => x.wrapping_mul(y),
        op::AND => x & y,
        op::OR => x | y,
        op::XOR => x ^ y,
        op::SHL => x << (y & 31),
        op::SHR => x >> (y & 31),
        op::SAR => ((x as i32) >> (y & 31)) as u32,
        op::FADD => (f32::from_bits(x) + f32::from_bits(y)).to_bits(),
        op::FSUB => (f32::from_bits(x) - f32::from_bits(y)).to_bits(),
        op::FMUL => (f32::from_bits(x) * f32::from_bits(y)).to_bits(),
        op::FMIN => {
            let (p, q) = (f32::from_bits(x), f32::from_bits(y));
            (if p.is_nan() { q } else if q.is_nan() { p } else if p < q { p } else { q }).to_bits()
        }
        op::FMAX => {
            let (p, q) = (f32::from_bits(x), f32::from_bits(y));
            (if p.is_nan() { q } else if q.is_nan() { p } else if p > q { p } else { q }).to_bits()
        }
        _ => return None,
    })
}

/// Build a decoded (and optionally fused) program from a verified module.
pub fn build(v: &Verified, fuse: bool) -> Program {
    let code = &v.module.code;
    let mut out: Vec<Decoded> = Vec::with_capacity(code.len());
    let mut map: Vec<u32> = vec![0; code.len()];

    // Never fuse into an instruction that is a branch target: a jump must be
    // able to land on the original instruction boundary.
    let mut is_target = vec![false; code.len()];
    if fuse {
        for (_i, w) in code.iter().enumerate() {
            let o = ir::op_of(*w);
            if matches!(o, op::IF | op::ELSE | op::ENDIF | op::LOOP | op::ENDLOOP | op::BREAK | op::CONTINUE) {
                let t = ir::target_of(*w) as usize;
                if t < code.len() { is_target[t] = true; }
            }
        }
        for f in &v.module.funcs {
            if (f.entry as usize) < code.len() { is_target[f.entry as usize] = true; }
        }
    }

    let mut i = 0usize;
    while i < code.len() {
        let mut d = decode(code[i]);
        // The encoded target is advisory; the verifier's structural partner is authoritative.
        if matches!(d.op, op::IF | op::ELSE | op::ENDIF | op::LOOP | op::ENDLOOP | op::BREAK | op::CONTINUE) {
            d.target = v.jump[i];
        }
        if fuse && i + 1 < code.len() && !is_target[i + 1] {
            let n1 = decode(code[i + 1]);
            // LOAD x,[base+off] ; ALU op dst, x, z   ->  F_LOADALU dst,[base+off] alu z
            if d.op == op::LOAD && n1.op != op::CALL {
                if let Some(_) = alu(n1.op, 0, 0) {
                    if n1.a == d.dst && d.dst != 0 {
                        // optional 3 -> 1: ... then STORE [base+off], dst
                        if i + 2 < code.len() && !is_target[i + 2] {
                            let n2 = decode(code[i + 2]);
                            if n2.op == op::STORE
                                && n2.a == d.a
                                && n2.off == d.off
                                && n2.dst == n1.dst
                                && n1.dst != 0
                            {
                                map[i] = out.len() as u32;
                                map[i + 1] = out.len() as u32;
                                map[i + 2] = out.len() as u32;
                                out.push(Decoded {
                                    op: F_RMW,
                                    dst: 0,
                                    a: d.a,
                                    b: n1.b,
                                    imm: n1.op as i32,
                                    scope: d.scope,
                                    off: d.off,
                                    target: 0,
                                });
                                i += 3;
                                continue;
                            }
                        }
                        map[i] = out.len() as u32;
                        map[i + 1] = out.len() as u32;
                        out.push(Decoded {
                            op: F_LOADALU,
                            dst: n1.dst,
                            a: d.a,
                            b: n1.b,
                            imm: n1.op as i32,
                            scope: d.scope,
                            off: d.off,
                            target: 0,
                        });
                        i += 2;
                        continue;
                    }
                }
            }
        }
        map[i] = out.len() as u32;
        out.push(d);
        i += 1;
    }
    let fused = code.len() - out.len();

    // remap control-flow targets from wire indices to decoded indices
    for d in out.iter_mut() {
        if matches!(
            d.op,
            op::IF | op::ELSE | op::ENDIF | op::LOOP | op::ENDLOOP | op::BREAK | op::CONTINUE
        ) {
            let t = d.target as usize;
            if t < map.len() {
                d.target = map[t];
            }
        }
    }
    let jump = out
        .iter()
        .map(|d| {
            if matches!(
                d.op,
                op::IF | op::ELSE | op::ENDIF | op::LOOP | op::ENDLOOP | op::BREAK | op::CONTINUE
            ) {
                d.target
            } else {
                0
            }
        })
        .collect();

    Program { instrs: out, jump, map, fused }
}

pub fn run(v: &Verified, p: &Program, func: usize, cfg: &Config, arena: &mut [u8]) -> RunResult {
    let mut out = RunResult::default();
    if func >= v.module.funcs.len() {
        return out;
    }
    let entry = *(p.map.get(v.module.funcs[func].entry as usize).unwrap_or(&0)) as usize;
    for lane in 0..cfg.lanes {
        let group = lane / cfg.group_size.max(1);
        let (o, mut l) = run_lane(v, p, entry, cfg, arena, lane, group);
        out.total_instrs += o.instrs;
        out.log.append(&mut l);
        out.lanes.push(o);
    }
    out
}

fn run_lane(
    v: &Verified,
    p: &Program,
    entry: usize,
    cfg: &Config,
    arena: &mut [u8],
    lane: u32,
    group: u32,
) -> (LaneOutcome, Vec<LogEntry>) {
    let ins = &p.instrs;
    let funcs = &v.module.funcs;
    let mut regs = [0u32; 32];
    let mut aux = false;
    let mut pc = entry;
    let mut instrs: u64 = 0;
    let mut stack: Vec<(usize, [u32; 31])> = Vec::new();
    let mut log: Vec<LogEntry> = Vec::new();
    let mut trap: Option<Error> = None;
    let mut ret: u32 = 0;

    macro_rules! set {
        ($r:expr, $val:expr) => {{
            let r = $r as usize;
            if r != 0 { regs[r] = $val; }
        }};
    }
    macro_rules! adr {
        ($base:expr, $off:expr) => {{
            let b = regs[$base as usize] as i64;
            let a = b + ($off as i64) * 4;
            if a < 0 || (a as usize).saturating_add(4) > arena.len() { None } else { Some(a as usize) }
        }};
    }

    loop {
        if pc >= ins.len() { trap = Some(Error::Trap(TRAP_PC)); break; }
        let d = ins[pc];
        instrs += 1;
        if instrs > cfg.step_limit { trap = Some(Error::StepLimit); break; }
        match d.op {
            F_LOADALU => {
                let a = match adr!(d.a, d.off) { Some(x) => x, None => { trap = Some(Error::Trap(TRAP_OOB)); break; } };
                let x = u32::from_le_bytes([arena[a], arena[a + 1], arena[a + 2], arena[a + 3]]);
                let r = alu(d.imm as u8, x, regs[d.b as usize]).unwrap();
                set!(d.dst, r);
                pc += 1;
            }
            F_RMW => {
                let a = match adr!(d.a, d.off) { Some(x) => x, None => { trap = Some(Error::Trap(TRAP_OOB)); break; } };
                let x = u32::from_le_bytes([arena[a], arena[a + 1], arena[a + 2], arena[a + 3]]);
                let r = alu(d.imm as u8, x, regs[d.b as usize]).unwrap();
                arena[a..a + 4].copy_from_slice(&r.to_le_bytes());
                pc += 1;
            }
            op::MOVC => { let c = v.module.consts[d.imm as usize]; set!(d.dst, c); pc += 1; }
            op::MOVI => { set!(d.dst, d.imm as u32); pc += 1; }
            op::MOV => { let x = regs[d.a as usize]; set!(d.dst, x); pc += 1; }
            op::ADDI => { let x = regs[d.a as usize].wrapping_add(d.imm as u32); set!(d.dst, x); pc += 1; }
            op::ADD | op::SUB | op::MUL | op::AND | op::OR | op::XOR | op::SHL | op::SHR | op::SAR
            | op::FADD | op::FSUB | op::FMUL | op::FMIN | op::FMAX => {
                let r = alu(d.op, regs[d.a as usize], regs[d.b as usize]).unwrap();
                set!(d.dst, r);
                pc += 1;
            }
            op::DIV | op::MOD => {
                let y = regs[d.b as usize] as i32;
                if y == 0 { trap = Some(Error::Trap(TRAP_DIV0)); break; }
                let x = regs[d.a as usize] as i32;
                set!(d.dst, if d.op == op::DIV { x.wrapping_div(y) } else { x.wrapping_rem(y) } as u32);
                pc += 1;
            }
            op::NEG => { set!(d.dst, (regs[d.a as usize] as i32).wrapping_neg() as u32); pc += 1; }
            op::NOT => { set!(d.dst, !regs[d.a as usize]); pc += 1; }
            op::FSQRT => { set!(d.dst, f32::from_bits(regs[d.a as usize]).sqrt().to_bits()); pc += 1; }
            op::FABS => { set!(d.dst, f32::from_bits(regs[d.a as usize]).abs().to_bits()); pc += 1; }
            op::FNEG => { set!(d.dst, (-f32::from_bits(regs[d.a as usize])).to_bits()); pc += 1; }
            op::FDIV => { set!(d.dst, (f32::from_bits(regs[d.a as usize]) / f32::from_bits(regs[d.b as usize])).to_bits()); pc += 1; }
            op::IEQ => { aux = regs[d.a as usize] == regs[d.b as usize]; pc += 1; }
            op::INE => { aux = regs[d.a as usize] != regs[d.b as usize]; pc += 1; }
            op::ILT => { aux = (regs[d.a as usize] as i32) < (regs[d.b as usize] as i32); pc += 1; }
            op::ILE => { aux = (regs[d.a as usize] as i32) <= (regs[d.b as usize] as i32); pc += 1; }
            op::IGT => { aux = (regs[d.a as usize] as i32) > (regs[d.b as usize] as i32); pc += 1; }
            op::IGE => { aux = (regs[d.a as usize] as i32) >= (regs[d.b as usize] as i32); pc += 1; }
            op::FEQ => { aux = f32::from_bits(regs[d.a as usize]) == f32::from_bits(regs[d.b as usize]); pc += 1; }
            op::FNE => { aux = f32::from_bits(regs[d.a as usize]) != f32::from_bits(regs[d.b as usize]); pc += 1; }
            op::FLT => { aux = f32::from_bits(regs[d.a as usize]) < f32::from_bits(regs[d.b as usize]); pc += 1; }
            op::FLE => { aux = f32::from_bits(regs[d.a as usize]) <= f32::from_bits(regs[d.b as usize]); pc += 1; }
            op::FGT => { aux = f32::from_bits(regs[d.a as usize]) > f32::from_bits(regs[d.b as usize]); pc += 1; }
            op::FGE => { aux = f32::from_bits(regs[d.a as usize]) >= f32::from_bits(regs[d.b as usize]); pc += 1; }
            op::IF => { pc = if aux { pc + 1 } else { p.jump[pc] as usize + 1 }; }
            op::ELSE => { pc = p.jump[pc] as usize + 1; }
            op::ENDIF | op::LOOP => { pc += 1; }
            op::ENDLOOP | op::BREAK | op::CONTINUE => { pc = p.jump[pc] as usize + 1; }
            op::RET => {
                if let Some((rpc, saved)) = stack.pop() {
                    let rv = regs[1];
                    regs[1..32].copy_from_slice(&saved);
                    regs[1] = rv;
                    pc = rpc;
                } else { ret = regs[1]; break; }
            }
            op::CALL => {
                let t = d.target as usize;
                if t >= funcs.len() { trap = Some(Error::Trap(TRAP_PC)); break; }
                if stack.len() >= 64 { trap = Some(Error::Trap(TRAP_STACK)); break; }
                let n = funcs[t].n_params as usize;
                let mut saved = [0u32; 31];
                saved.copy_from_slice(&regs[1..32]);
                stack.push((pc + 1, saved));
                for r in regs.iter_mut().skip(1) { *r = 0; }
                for i in 0..n { regs[1 + i] = saved[i]; }
                pc = *(p.map.get(funcs[t].entry as usize).unwrap_or(&0)) as usize;
            }
            op::LOAD | op::LOADC => {
                match adr!(d.a, d.off) {
                    Some(a) => {
                        let x = u32::from_le_bytes([arena[a], arena[a + 1], arena[a + 2], arena[a + 3]]);
                        set!(d.dst, x);
                        pc += 1;
                    }
                    None => { trap = Some(Error::Trap(TRAP_OOB)); break; }
                }
            }
            op::STORE | op::STOREC => {
                let src = regs[d.dst as usize];
                match adr!(d.a, d.off) {
                    Some(a) => { arena[a..a + 4].copy_from_slice(&src.to_le_bytes()); pc += 1; }
                    None => { trap = Some(Error::Trap(TRAP_OOB)); break; }
                }
            }
            op::ATOMADD | op::ATOMCAS | op::ATOMEXCH => {
                let a0 = regs[d.a as usize] as i64;
                if a0 < 0 || (a0 as usize).saturating_add(4) > arena.len() { trap = Some(Error::Trap(TRAP_OOB)); break; }
                let a = a0 as usize;
                let old = u32::from_le_bytes([arena[a], arena[a + 1], arena[a + 2], arena[a + 3]]);
                match d.op {
                    op::ATOMADD => {
                        let nv = old.wrapping_add(regs[d.b as usize]);
                        arena[a..a + 4].copy_from_slice(&nv.to_le_bytes());
                    }
                    op::ATOMEXCH => { arena[a..a + 4].copy_from_slice(&regs[d.b as usize].to_le_bytes()); }
                    _ => { if old == regs[d.dst as usize] { arena[a..a + 4].copy_from_slice(&regs[d.b as usize].to_le_bytes()); } }
                }
                set!(d.dst, old);
                pc += 1;
            }
            op::LANEID => { set!(d.dst, lane); pc += 1; }
            op::GROUPID => { set!(d.dst, group); pc += 1; }
            op::LANECOUNT => { set!(d.dst, cfg.lanes); pc += 1; }
            op::GROUPCOUNT => { set!(d.dst, cfg.groups); pc += 1; }
            op::CLOCK => { set!(d.dst, instrs as u32); pc += 1; }
            op::TRAP => { trap = Some(Error::Trap(d.imm as u32)); break; }
            op::LOG => { log.push(LogEntry { lane, evt: regs[d.a as usize], val: regs[d.b as usize] }); pc += 1; }
            _ => { trap = Some(Error::Trap(TRAP_PC)); break; }
        }
    }
    (LaneOutcome { lane, trap, instrs, ret }, log)
}

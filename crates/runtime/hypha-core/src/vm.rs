//! Reference interpreter (Tier-0). Deterministic: no wall clock, lanes run in
//! index order, so the log order is reproducible.

use crate::ir::{self, op};
use crate::verify::Verified;
use crate::{Error, TRAP_DIV0, TRAP_OOB, TRAP_PC, TRAP_STACK};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub lanes: u32,
    pub groups: u32,
    pub group_size: u32,
    pub step_limit: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config { lanes: 1, groups: 1, group_size: 256, step_limit: 10_000_000 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogEntry {
    pub lane: u32,
    pub evt: u32,
    pub val: u32,
}

#[derive(Clone, Debug)]
pub struct LaneOutcome {
    pub lane: u32,
    pub trap: Option<Error>,
    pub instrs: u64,
    pub ret: u32,
}

#[derive(Clone, Debug, Default)]
pub struct RunResult {
    pub lanes: Vec<LaneOutcome>,
    pub log: Vec<LogEntry>,
    pub total_instrs: u64,
}

fn fmin(a: f32, b: f32) -> f32 {
    if a.is_nan() { b } else if b.is_nan() { a } else if a < b { a } else { b }
}
fn fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() { b } else if b.is_nan() { a } else if a > b { a } else { b }
}

pub fn run(v: &Verified, func: usize, cfg: &Config, arena: &mut [u8]) -> RunResult {
    let mut out = RunResult::default();
    if func >= v.module.funcs.len() {
        return out;
    }
    for lane in 0..cfg.lanes {
        let group = lane / cfg.group_size.max(1);
        let (o, mut l) = run_lane(v, func, cfg, arena, lane, group);
        out.total_instrs += o.instrs;
        out.log.append(&mut l);
        out.lanes.push(o);
    }
    out
}

fn run_lane(
    v: &Verified,
    func: usize,
    cfg: &Config,
    arena: &mut [u8],
    lane: u32,
    group: u32,
) -> (LaneOutcome, Vec<LogEntry>) {
    let code = &v.module.code;
    let funcs = &v.module.funcs;
    let mut regs = [0u32; 32];
    let mut aux = false;
    let mut pc = funcs[func].entry as usize;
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
    // byte address = base + off*4, bounds-checked
    macro_rules! addr {
        ($base:expr, $off:expr) => {{
            let b = regs[$base as usize] as i64;
            let a = b + ($off as i64) * 4;
            if a < 0 || (a as usize).saturating_add(4) > arena.len() { None } else { Some(a as usize) }
        }};
    }

    loop {
        if pc >= code.len() {
            trap = Some(Error::Trap(TRAP_PC));
            break;
        }
        let w = code[pc];
        let o = ir::op_of(w);
        let dst = ir::dst_of(w);
        let ra = ir::a_of(w);
        let rb = ir::b_of(w);
        instrs += 1;
        if instrs > cfg.step_limit {
            trap = Some(Error::StepLimit);
            break;
        }
        match o {
            op::MOVC => { let c = v.module.consts[ir::idx_of(w) as usize]; set!(dst, c); pc += 1; }
            op::MOVI => { set!(dst, ir::imm_of(w) as i32 as u32); pc += 1; }
            op::MOV => { let x = regs[ra as usize]; set!(dst, x); pc += 1; }
            op::ADDI => { let x = regs[ra as usize].wrapping_add(ir::imm_of(w) as i32 as u32); set!(dst, x); pc += 1; }
            op::ADD => { let x = regs[ra as usize].wrapping_add(regs[rb as usize]); set!(dst, x); pc += 1; }
            op::SUB => { let x = regs[ra as usize].wrapping_sub(regs[rb as usize]); set!(dst, x); pc += 1; }
            op::MUL => { let x = regs[ra as usize].wrapping_mul(regs[rb as usize]); set!(dst, x); pc += 1; }
            op::DIV => {
                let d = regs[rb as usize] as i32;
                if d == 0 { trap = Some(Error::Trap(TRAP_DIV0)); break; }
                let x = (regs[ra as usize] as i32).wrapping_div(d) as u32;
                set!(dst, x); pc += 1;
            }
            op::MOD => {
                let d = regs[rb as usize] as i32;
                if d == 0 { trap = Some(Error::Trap(TRAP_DIV0)); break; }
                let x = (regs[ra as usize] as i32).wrapping_rem(d) as u32;
                set!(dst, x); pc += 1;
            }
            op::NEG => { let x = (regs[ra as usize] as i32).wrapping_neg() as u32; set!(dst, x); pc += 1; }
            op::AND => { let x = regs[ra as usize] & regs[rb as usize]; set!(dst, x); pc += 1; }
            op::OR => { let x = regs[ra as usize] | regs[rb as usize]; set!(dst, x); pc += 1; }
            op::XOR => { let x = regs[ra as usize] ^ regs[rb as usize]; set!(dst, x); pc += 1; }
            op::SHL => { let s = regs[rb as usize] & 31; let x = regs[ra as usize] << s; set!(dst, x); pc += 1; }
            op::SHR => { let s = regs[rb as usize] & 31; let x = regs[ra as usize] >> s; set!(dst, x); pc += 1; }
            op::SAR => { let s = regs[rb as usize] & 31; let x = ((regs[ra as usize] as i32) >> s) as u32; set!(dst, x); pc += 1; }
            op::NOT => { let x = !regs[ra as usize]; set!(dst, x); pc += 1; }
            op::FADD => { let x = (f32::from_bits(regs[ra as usize]) + f32::from_bits(regs[rb as usize])).to_bits(); set!(dst, x); pc += 1; }
            op::FSUB => { let x = (f32::from_bits(regs[ra as usize]) - f32::from_bits(regs[rb as usize])).to_bits(); set!(dst, x); pc += 1; }
            op::FMUL => { let x = (f32::from_bits(regs[ra as usize]) * f32::from_bits(regs[rb as usize])).to_bits(); set!(dst, x); pc += 1; }
            op::FDIV => { let x = (f32::from_bits(regs[ra as usize]) / f32::from_bits(regs[rb as usize])).to_bits(); set!(dst, x); pc += 1; }
            op::FSQRT => { let x = f32::from_bits(regs[ra as usize]).sqrt().to_bits(); set!(dst, x); pc += 1; }
            op::FABS => { let x = f32::from_bits(regs[ra as usize]).abs().to_bits(); set!(dst, x); pc += 1; }
            op::FNEG => { let x = (-f32::from_bits(regs[ra as usize])).to_bits(); set!(dst, x); pc += 1; }
            op::FMIN => { let x = fmin(f32::from_bits(regs[ra as usize]), f32::from_bits(regs[rb as usize])).to_bits(); set!(dst, x); pc += 1; }
            op::FMAX => { let x = fmax(f32::from_bits(regs[ra as usize]), f32::from_bits(regs[rb as usize])).to_bits(); set!(dst, x); pc += 1; }
            op::IEQ => { aux = regs[ra as usize] == regs[rb as usize]; pc += 1; }
            op::INE => { aux = regs[ra as usize] != regs[rb as usize]; pc += 1; }
            op::ILT => { aux = (regs[ra as usize] as i32) < (regs[rb as usize] as i32); pc += 1; }
            op::ILE => { aux = (regs[ra as usize] as i32) <= (regs[rb as usize] as i32); pc += 1; }
            op::IGT => { aux = (regs[ra as usize] as i32) > (regs[rb as usize] as i32); pc += 1; }
            op::IGE => { aux = (regs[ra as usize] as i32) >= (regs[rb as usize] as i32); pc += 1; }
            op::FEQ => { aux = f32::from_bits(regs[ra as usize]) == f32::from_bits(regs[rb as usize]); pc += 1; }
            op::FNE => { aux = f32::from_bits(regs[ra as usize]) != f32::from_bits(regs[rb as usize]); pc += 1; }
            op::FLT => { aux = f32::from_bits(regs[ra as usize]) < f32::from_bits(regs[rb as usize]); pc += 1; }
            op::FLE => { aux = f32::from_bits(regs[ra as usize]) <= f32::from_bits(regs[rb as usize]); pc += 1; }
            op::FGT => { aux = f32::from_bits(regs[ra as usize]) > f32::from_bits(regs[rb as usize]); pc += 1; }
            op::FGE => { aux = f32::from_bits(regs[ra as usize]) >= f32::from_bits(regs[rb as usize]); pc += 1; }
            op::IF => { pc = if aux { pc + 1 } else { v.jump[pc] as usize + 1 }; }
            op::ELSE => { pc = v.jump[pc] as usize + 1; }
            op::ENDIF => { pc += 1; }
            op::LOOP => { pc += 1; }
            op::ENDLOOP => { pc = v.jump[pc] as usize + 1; }
            op::BREAK => { pc = v.jump[pc] as usize + 1; }
            op::CONTINUE => { pc = v.jump[pc] as usize + 1; }
            op::RET => {
                if let Some((rpc, saved)) = stack.pop() {
                    let rv = regs[1];
                    regs[1..32].copy_from_slice(&saved);
                    regs[1] = rv;
                    pc = rpc;
                } else {
                    ret = regs[1];
                    break;
                }
            }
            op::CALL => {
                let t = ir::target_of(w) as usize;
                if t >= funcs.len() { trap = Some(Error::Trap(TRAP_PC)); break; }
                if stack.len() >= 64 { trap = Some(Error::Trap(TRAP_STACK)); break; }
                let n = funcs[t].n_params as usize;
                let mut saved = [0u32; 31];
                saved.copy_from_slice(&regs[1..32]);
                stack.push((pc + 1, saved));
                for r in regs.iter_mut().skip(1) { *r = 0; }
                for i in 0..n { regs[1 + i] = saved[i]; }
                pc = funcs[t].entry as usize;
            }
            op::LOAD | op::LOADC => {
                match addr!(ra, ir::off_of(w)) {
                    Some(a) => {
                        let x = u32::from_le_bytes([arena[a], arena[a + 1], arena[a + 2], arena[a + 3]]);
                        set!(dst, x);
                        pc += 1;
                    }
                    None => { trap = Some(Error::Trap(TRAP_OOB)); break; }
                }
            }
            op::STORE | op::STOREC => {
                let src = regs[dst as usize];
                match addr!(ra, ir::off_of(w)) {
                    Some(a) => {
                        arena[a..a + 4].copy_from_slice(&src.to_le_bytes());
                        pc += 1;
                    }
                    None => { trap = Some(Error::Trap(TRAP_OOB)); break; }
                }
            }
            op::ATOMADD | op::ATOMCAS | op::ATOMEXCH => {
                let a = regs[ra as usize] as i64;
                if a < 0 || (a as usize).saturating_add(4) > arena.len() {
                    trap = Some(Error::Trap(TRAP_OOB));
                    break;
                }
                let a = a as usize;
                let old = u32::from_le_bytes([arena[a], arena[a + 1], arena[a + 2], arena[a + 3]]);
                match o {
                    op::ATOMADD => {
                        let nv = old.wrapping_add(regs[rb as usize]);
                        arena[a..a + 4].copy_from_slice(&nv.to_le_bytes());
                    }
                    op::ATOMEXCH => {
                        arena[a..a + 4].copy_from_slice(&regs[rb as usize].to_le_bytes());
                    }
                    _ => {
                        if old == regs[dst as usize] {
                            arena[a..a + 4].copy_from_slice(&regs[rb as usize].to_le_bytes());
                        }
                    }
                }
                set!(dst, old);
                pc += 1;
            }
            op::LANEID => { set!(dst, lane); pc += 1; }
            op::GROUPID => { set!(dst, group); pc += 1; }
            op::LANECOUNT => { set!(dst, cfg.lanes); pc += 1; }
            op::GROUPCOUNT => { set!(dst, cfg.groups); pc += 1; }
            op::CLOCK => { set!(dst, instrs as u32); pc += 1; }
            op::TRAP => { trap = Some(Error::Trap(ir::imm_of(w) as u32)); break; }
            op::LOG => { log.push(LogEntry { lane, evt: regs[ra as usize], val: regs[rb as usize] }); pc += 1; }
            _ => { trap = Some(Error::Trap(TRAP_PC)); break; }
        }
    }

    (LaneOutcome { lane, trap, instrs, ret }, log)
}

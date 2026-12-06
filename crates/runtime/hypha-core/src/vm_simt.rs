//! Lockstep (SIMT) reference interpreter.
//!
//! The plain interpreter runs one lane to completion. That cannot express
//! cross-lane ops, so this module runs all lanes instruction by instruction and
//! defines the three ops from docs/CROSSLANE.md. It is the semantic oracle: the
//! GPU backends must match it exactly.

use crate::ir::{self, op};
use crate::verify::Verified;
use crate::vm::{Config, LaneOutcome, RunResult};
use crate::{Error, TRAP_DIV0, TRAP_DIVERGE, TRAP_OOB, TRAP_PC, TRAP_STEP, TRAP_STACK};

pub const UNIT: u32 = 32;

struct Lane {
    regs: [u32; 32],
    pc: usize,
    aux: bool,
    done: bool,
    trap: Option<u32>,
    instrs: u64,
    ret: u32,
}

fn rd(arena: &[u8], at: usize) -> Option<u32> {
    if at + 4 > arena.len() {
        return None;
    }
    Some(u32::from_le_bytes([arena[at], arena[at + 1], arena[at + 2], arena[at + 3]]))
}

fn wr(arena: &mut [u8], at: usize, v: u32) -> bool {
    if at + 4 > arena.len() {
        return false;
    }
    arena[at..at + 4].copy_from_slice(&v.to_le_bytes());
    true
}

fn sext16(x: u32) -> u32 {
    let v = x & 0xFFFF;
    if v & 0x8000 != 0 { v | 0xFFFF_0000 } else { v }
}

fn sext12(x: u32) -> i64 {
    let v = (x & 0xFFF) as i64;
    if v & 0x800 != 0 { v - 4096 } else { v }
}

/// Execute one non-cross-lane instruction for a single lane.
fn step(l: &mut Lane, v: &Verified, cfg: &Config, lane: u32, group: u32, arena: &mut [u8]) -> Result<(), u32> {
    let code = &v.module.code;
    let w = match code.get(l.pc) {
        Some(w) => *w,
        None => return Err(TRAP_PC),
    };
    let o = ir::op_of(w);
    let d = ir::dst_of(w);
    let a = ir::a_of(w);
    let b = ir::b_of(w);
    let imm = sext16(w);
    let set = |l: &mut Lane, val: u32| {
        if d != 0 {
            l.regs[d as usize] = val;
        }
    };
    match o {
        op::MOVC => { set(l, v.module.consts[ir::idx_of(w) as usize]); l.pc += 1; }
        op::MOVI => { set(l, imm); l.pc += 1; }
        op::MOV => { set(l, l.regs[a as usize]); l.pc += 1; }
        op::ADDI => { set(l, l.regs[a as usize].wrapping_add(imm)); l.pc += 1; }
        op::ADD => { set(l, l.regs[a as usize].wrapping_add(l.regs[b as usize])); l.pc += 1; }
        op::SUB => { set(l, l.regs[a as usize].wrapping_sub(l.regs[b as usize])); l.pc += 1; }
        op::MUL => { set(l, l.regs[a as usize].wrapping_mul(l.regs[b as usize])); l.pc += 1; }
        op::DIV => {
            let y = l.regs[b as usize] as i32;
            if y == 0 { return Err(TRAP_DIV0); }
            set(l, ((l.regs[a as usize] as i32) / y) as u32);
            l.pc += 1;
        }
        op::MOD => {
            let y = l.regs[b as usize] as i32;
            if y == 0 { return Err(TRAP_DIV0); }
            set(l, ((l.regs[a as usize] as i32) % y) as u32);
            l.pc += 1;
        }
        op::NEG => { set(l, (l.regs[a as usize] as i32).wrapping_neg() as u32); l.pc += 1; }
        op::AND => { set(l, l.regs[a as usize] & l.regs[b as usize]); l.pc += 1; }
        op::OR => { set(l, l.regs[a as usize] | l.regs[b as usize]); l.pc += 1; }
        op::XOR => { set(l, l.regs[a as usize] ^ l.regs[b as usize]); l.pc += 1; }
        op::SHL => { set(l, l.regs[a as usize] << (l.regs[b as usize] & 31)); l.pc += 1; }
        op::SHR => { set(l, l.regs[a as usize] >> (l.regs[b as usize] & 31)); l.pc += 1; }
        op::SAR => { set(l, ((l.regs[a as usize] as i32) >> (l.regs[b as usize] & 31)) as u32); l.pc += 1; }
        op::NOT => { set(l, !l.regs[a as usize]); l.pc += 1; }
        op::FADD => { set(l, (f32::from_bits(l.regs[a as usize]) + f32::from_bits(l.regs[b as usize])).to_bits()); l.pc += 1; }
        op::FSUB => { set(l, (f32::from_bits(l.regs[a as usize]) - f32::from_bits(l.regs[b as usize])).to_bits()); l.pc += 1; }
        op::FMUL => { set(l, (f32::from_bits(l.regs[a as usize]) * f32::from_bits(l.regs[b as usize])).to_bits()); l.pc += 1; }
        op::FDIV => { set(l, (f32::from_bits(l.regs[a as usize]) / f32::from_bits(l.regs[b as usize])).to_bits()); l.pc += 1; }
        op::FSQRT => { set(l, f32::from_bits(l.regs[a as usize]).sqrt().to_bits()); l.pc += 1; }
        op::FABS => { set(l, l.regs[a as usize] & 0x7FFF_FFFF); l.pc += 1; }
        op::FNEG => { set(l, l.regs[a as usize] ^ 0x8000_0000); l.pc += 1; }
        op::FMIN => { set(l, f32::from_bits(l.regs[a as usize]).min(f32::from_bits(l.regs[b as usize])).to_bits()); l.pc += 1; }
        op::FMAX => { set(l, f32::from_bits(l.regs[a as usize]).max(f32::from_bits(l.regs[b as usize])).to_bits()); l.pc += 1; }
        op::IEQ => { l.aux = l.regs[a as usize] == l.regs[b as usize]; l.pc += 1; }
        op::INE => { l.aux = l.regs[a as usize] != l.regs[b as usize]; l.pc += 1; }
        op::ILT => { l.aux = (l.regs[a as usize] as i32) < (l.regs[b as usize] as i32); l.pc += 1; }
        op::ILE => { l.aux = (l.regs[a as usize] as i32) <= (l.regs[b as usize] as i32); l.pc += 1; }
        op::IGT => { l.aux = (l.regs[a as usize] as i32) > (l.regs[b as usize] as i32); l.pc += 1; }
        op::IGE => { l.aux = (l.regs[a as usize] as i32) >= (l.regs[b as usize] as i32); l.pc += 1; }
        op::FEQ => { l.aux = f32::from_bits(l.regs[a as usize]) == f32::from_bits(l.regs[b as usize]); l.pc += 1; }
        op::FNE => { l.aux = f32::from_bits(l.regs[a as usize]) != f32::from_bits(l.regs[b as usize]); l.pc += 1; }
        op::FLT => { l.aux = f32::from_bits(l.regs[a as usize]) < f32::from_bits(l.regs[b as usize]); l.pc += 1; }
        op::FLE => { l.aux = f32::from_bits(l.regs[a as usize]) <= f32::from_bits(l.regs[b as usize]); l.pc += 1; }
        op::FGT => { l.aux = f32::from_bits(l.regs[a as usize]) > f32::from_bits(l.regs[b as usize]); l.pc += 1; }
        op::FGE => { l.aux = f32::from_bits(l.regs[a as usize]) >= f32::from_bits(l.regs[b as usize]); l.pc += 1; }
        op::IF => { l.pc = if l.aux { l.pc + 1 } else { v.jump[l.pc] as usize + 1 }; }
        op::ELSE => { l.pc = v.jump[l.pc] as usize + 1; }
        op::ENDIF | op::LOOP => { l.pc += 1; }
        op::ENDLOOP | op::BREAK | op::CONTINUE => { l.pc = v.jump[l.pc] as usize + 1; }
        op::RET => { l.ret = l.regs[1]; l.done = true; return Ok(()); }
        op::LOAD | op::LOADC => {
            let addr = l.regs[a as usize] as i64 + sext12(w) * 4;
            if addr < 0 { return Err(TRAP_OOB); }
            match rd(arena, addr as usize) {
                Some(x) => { set(l, x); l.pc += 1; }
                None => return Err(TRAP_OOB),
            }
        }
        op::STORE | op::STOREC => {
            let addr = l.regs[a as usize] as i64 + sext12(w) * 4;
            if addr < 0 { return Err(TRAP_OOB); }
            if !wr(arena, addr as usize, l.regs[d as usize]) { return Err(TRAP_OOB); }
            l.pc += 1;
        }
        op::ATOMADD | op::ATOMCAS | op::ATOMEXCH => {
            let addr = l.regs[a as usize] as i64;
            if addr < 0 { return Err(TRAP_OOB); }
            let old = match rd(arena, addr as usize) { Some(x) => x, None => return Err(TRAP_OOB) };
            match o {
                op::ATOMADD => { if !wr(arena, addr as usize, old.wrapping_add(l.regs[b as usize])) { return Err(TRAP_OOB); } }
                op::ATOMEXCH => { if !wr(arena, addr as usize, l.regs[b as usize]) { return Err(TRAP_OOB); } }
                _ => {
                    if old == l.regs[d as usize] {
                        if !wr(arena, addr as usize, l.regs[b as usize]) { return Err(TRAP_OOB); }
                    }
                }
            }
            set(l, old);
            l.pc += 1;
        }
        op::LANEID => { set(l, lane); l.pc += 1; }
        op::GROUPID => { set(l, group); l.pc += 1; }
        op::LANECOUNT => { set(l, cfg.lanes); l.pc += 1; }
        op::GROUPCOUNT => { set(l, cfg.groups); l.pc += 1; }
        op::CLOCK => { set(l, l.instrs as u32); l.pc += 1; }
        op::TRAP => { return Err(imm); }
        op::CALL => { return Err(TRAP_STACK); }
        _ => return Err(TRAP_PC),
    }
    Ok(())
}

pub fn run_simt(v: &Verified, func: usize, cfg: &Config, arena: &mut [u8]) -> RunResult {
    let n = cfg.lanes.max(1);
    let entry = v.module.funcs[func].entry as usize;
    let mut lanes: Vec<Lane> = (0..n)
        .map(|_| Lane { regs: [0u32; 32], pc: entry, aux: false, done: false, trap: None, instrs: 0, ret: 0 })
        .collect();
    let unit = UNIT.min(n);
    let mut budget = cfg.step_limit;

    loop {
        let mut busy = false;
        let mut u = 0u32;
        while u * unit < n {
            let start = (u * unit) as usize;
            let end = ((u * unit + unit).min(n)) as usize;
            let live: Vec<usize> = (start..end)
                .filter(|&i| !lanes[i].done && lanes[i].trap.is_none())
                .collect();
            if live.is_empty() {
                u += 1;
                continue;
            }
            busy = true;

            // Advance the slowest lanes first. Retiring lanes leave the unit, so
            // a return that only some lanes take is fine as long as the rest
            // reach the cross-lane op together.
            let minpc = live.iter().map(|&i| lanes[i].pc).min().unwrap();
            let at: Vec<usize> = live.iter().cloned().filter(|&i| lanes[i].pc == minpc).collect();
            let is_cross = v
                .module
                .code
                .get(minpc)
                .map(|w| matches!(ir::op_of(*w), op::COMPACT | op::SCAN | op::BALLOT))
                .unwrap_or(false);

            if is_cross {
                if at.len() != live.len() {
                    for &i in &live {
                        lanes[i].trap = Some(TRAP_DIVERGE);
                        lanes[i].done = true;
                    }
                    u += 1;
                    continue;
                }
                let w = v.module.code[minpc];
                let o = ir::op_of(w);
                let d = ir::dst_of(w);
                let a = ir::a_of(w);
                match o {
                    op::BALLOT => {
                        // bit index = position inside the unit, so retired
                        // lanes keep their slot at zero instead of shifting
                        let mut mask: u32 = 0;
                        for &i in at.iter() {
                            if lanes[i].aux {
                                mask |= 1 << (i - start);
                            }
                        }
                        for &i in &at {
                            if d != 0 {
                                lanes[i].regs[d as usize] = mask;
                            }
                            lanes[i].pc += 1;
                            lanes[i].instrs += 1;
                        }
                    }
                    op::COMPACT => {
                        let flags: Vec<bool> = at.iter().map(|&i| lanes[i].aux).collect();
                        for (k, &i) in at.iter().enumerate() {
                            let cnt = flags[..k].iter().filter(|f| **f).count() as u32;
                            if d != 0 {
                                lanes[i].regs[d as usize] = cnt;
                            }
                            lanes[i].pc += 1;
                            lanes[i].instrs += 1;
                        }
                    }
                    op::SCAN => {
                        let mut run: u32 = 0;
                        for &i in &at {
                            run = run.wrapping_add(lanes[i].regs[a as usize]);
                            if d != 0 {
                                lanes[i].regs[d as usize] = run;
                            }
                            lanes[i].pc += 1;
                            lanes[i].instrs += 1;
                        }
                    }
                    _ => unreachable!(),
                }
            } else {
                for &i in &at {
                    if budget == 0 {
                        lanes[i].trap = Some(TRAP_STEP);
                        lanes[i].done = true;
                        continue;
                    }
                    budget -= 1;
                    lanes[i].instrs += 1;
                    let g = (i as u32) / cfg.group_size.max(1);
                    if let Err(t) = step(&mut lanes[i], v, cfg, i as u32, g, arena) {
                        lanes[i].trap = Some(t);
                        lanes[i].done = true;
                    }
                }
            }
            u += 1;
        }
        if !busy {
            break;
        }
        if lanes.iter().all(|l| l.done || l.trap.is_some()) {
            break;
        }
    }

    let mut out = RunResult::default();
    for (i, l) in lanes.iter().enumerate() {
        out.total_instrs += l.instrs;
        out.lanes.push(LaneOutcome {
            lane: i as u32,
            trap: l.trap.map(|t| Error::Trap(t)),
            instrs: l.instrs,
            ret: l.ret,
        });
    }
    out
}
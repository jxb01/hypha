//! Cross-lane on the GPU: the CUDA interpreter must match the lockstep oracle.

use hypha_core::ir::{a, b, c, d, op, scope, Func, Module};
use hypha_core::vm_simt::run_simt;
use hypha_core::{verify_module_flags, Config, FLAG_CROSS_LANE};

const EF_ATOMIC: u16 = 4;

fn module(code: Vec<u32>, effects: u16) -> Module {
    Module {
        entry: 0,
        funcs: vec![Func { n_regs: 32, n_params: 0, effects, ..Default::default() }],
        consts: vec![],
        code,
    }
}

fn cfg(lanes: u32) -> Config {
    Config { lanes, groups: 1, group_size: 32, step_limit: 10_000_000 }
}

fn word(arena: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([arena[at], arena[at + 1], arena[at + 2], arena[at + 3]])
}

fn store_lane4(code: &mut Vec<u32>, src: u8, lane_reg: u8) {
    code.push(b(op::MOVI, 6, 0, 4));
    code.push(a(op::MUL, 7, lane_reg, 6));
    code.push(d(op::STORE, src, 7, scope::LANE, 0));
}

fn check_t0_only(code: Vec<u32>, lanes: u32) {
    check_inner(code, lanes, false);
}

fn check(code: Vec<u32>, lanes: u32) {
    check_inner(code.clone(), lanes, false);
    check_inner(code, lanes, true);
}

fn check_inner_t0_only(code: Vec<u32>, lanes: u32) {
    check_inner(code, lanes, false);
}

fn check_inner(code: Vec<u32>, lanes: u32, t1: bool) {
    let v = verify_module_flags(module(code, EF_ATOMIC), 0, FLAG_CROSS_LANE).expect("verify");
    let gpu = match hypha_cuda::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: {e}");
            return;
        }
    };
    let cf = cfg(lanes);
    let mut a_ref = vec![0u8; 1024];
    let mut a_gpu = vec![0u8; 1024];
    let r_ref = run_simt(&v, 0, &cf, &mut a_ref);
    let r_gpu = if t1 { gpu.run_jit(&v, 0, &cf, &mut a_gpu).expect("gpu jit") } else { gpu.run(&v, 0, &cf, &mut a_gpu).expect("gpu run") };

    let traps_ref: Vec<_> = r_ref.lanes.iter().map(|l| l.trap.clone()).collect();
    let traps_gpu: Vec<_> = r_gpu.lanes.iter().map(|l| l.trap.clone()).collect();
    assert_eq!(traps_ref, traps_gpu, "trap mismatch (t1={t1})");
    let bad: Vec<usize> = (0..a_ref.len() / 4).filter(|i| word(&a_ref, i * 4) != word(&a_gpu, i * 4)).collect();
    if !bad.is_empty() {
        let sample: Vec<String> = bad.iter().take(8).map(|i| format!("lane {i}: oracle {} gpu {}", word(&a_ref, i * 4), word(&a_gpu, i * 4))).collect();
        panic!("arena mismatch on {} lanes: {}", bad.len(), sample.join("; "));
    }
}

#[test]
fn gpu_ballot_matches_oracle() {
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 3),
        a(op::MOD, 3, 1, 2),
        a(op::IEQ, 0, 3, 0),
        a(op::BALLOT, 4, 0, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));
    check(code, 64);
}

#[test]
fn gpu_compact_matches_oracle() {
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 2),
        a(op::MOD, 3, 1, 2),
        a(op::IEQ, 0, 3, 0),
        a(op::COMPACT, 4, 1, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));
    check(code, 64);
}

#[test]
fn gpu_scan_matches_oracle() {
    let mut code = vec![a(op::LANEID, 1, 0, 0), a(op::SCAN, 2, 1, 0)];
    store_lane4(&mut code, 2, 1);
    code.push(c(op::RET, 0));
    check(code, 64);
}

#[test]
fn gpu_retired_lanes_exempt() {
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 10),
        a(op::ILT, 0, 1, 2),
        c(op::IF, 6),
        c(op::RET, 0),
        c(op::ENDIF, 0),
        b(op::MOVI, 8, 0, 2),
        a(op::MOD, 9, 1, 8),
        a(op::IEQ, 0, 9, 0),
        a(op::BALLOT, 4, 0, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));
    check_inner_t0_only(code, 32);
}

#[test]
fn gpu_divergence_traps() {
    // T1 has no divergence detection (see docs/CROSSLANE.md); only T0 is checked here.
    let code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 10),
        a(op::ILT, 0, 1, 2),
        c(op::IF, 5),
        a(op::BALLOT, 4, 0, 0),
        c(op::ELSE, 0),
        a(op::BALLOT, 4, 0, 0),
        c(op::ENDIF, 0),
        c(op::RET, 0),
    ];
    check_t0_only(code, 32);
}
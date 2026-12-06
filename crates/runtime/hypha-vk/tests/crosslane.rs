//! Cross-lane on Vulkan: the WGSL interpreter must match the lockstep oracle.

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

fn store_lane4(code: &mut Vec<u32>, src: u8, lane_reg: u8) {
    code.push(b(op::MOVI, 6, 0, 4));
    code.push(a(op::MUL, 7, lane_reg, 6));
    code.push(d(op::STORE, src, 7, scope::LANE, 0));
}

fn check(code: Vec<u32>, lanes: u32) {
    let v = verify_module_flags(module(code, EF_ATOMIC), 0, FLAG_CROSS_LANE).expect("verify");
    let gpus = match hypha_vk::enumerate() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: {e}");
            return;
        }
    };
    let cf = cfg(lanes);
    let mut a_ref = vec![0u8; 1024];
    let r_ref = run_simt(&v, 0, &cf, &mut a_ref);

    for g in gpus.iter().filter(|g| g.compute_queue) {
        let vk = hypha_vk::Vk::new(g.index).expect("device");
        let mut a_vk = vec![0u8; 1024];
        let r_vk = vk.run_module(&v, 0, &cf, &mut a_vk).expect("vk run");
        let t_ref: Vec<_> = r_ref.lanes.iter().map(|l| l.trap.clone()).collect();
        let t_vk: Vec<_> = r_vk.lanes.iter().map(|l| l.trap.clone()).collect();
        assert_eq!(t_ref, t_vk, "trap mismatch on {}", g.name);
        assert_eq!(a_ref, a_vk, "arena mismatch on {}", g.name);
        println!("PASS {}", g.name);
    }
}

#[test]
fn vk_ballot() {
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
fn vk_compact() {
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
fn vk_scan() {
    let mut code = vec![a(op::LANEID, 1, 0, 0), a(op::SCAN, 2, 1, 0)];
    store_lane4(&mut code, 2, 1);
    code.push(c(op::RET, 0));
    check(code, 64);
}

#[test]
fn vk_retired_lanes_exempt() {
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
    check(code, 32);
}

#[test]
fn vk_divergence_traps() {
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
    check(code, 32);
}

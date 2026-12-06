//! Differential: the plugin/quick path must agree with the reference interpreter
//! byte for byte. This is the same discipline as the GPU tier: tier affects speed,
//! never results.

use hypha_core::ir::{a, b, c, d, op, scope, Func, Module};
use hypha_core::{quick, run, verify_module, Config};

fn f(entry: u32, n_regs: u8, n_params: u8, effects: u16) -> Func {
    Func { name_hash: 0, entry, n_regs, n_params, effects, layout_hash: 0 }
}
fn m(code: Vec<u32>, funcs: Vec<Func>, consts: Vec<u32>) -> Module {
    Module { entry: 0, funcs, consts, code }
}

fn diff(module: Module, lanes: u32) {
    let v = verify_module(module, 0).expect("verify");
    let cfg = Config { lanes, ..Default::default() };
    let mut arena0 = vec![0u8; 4096];
    let r0 = run(&v, 0, &cfg, &mut arena0);

    let p_plain = quick::build(&v, false);
    let mut arena1 = vec![0u8; 4096];
    let r1 = quick::run(&v, &p_plain, 0, &cfg, &mut arena1);

    let p_fused = quick::build(&v, true);
    let mut arena2 = vec![0u8; 4096];
    let r2 = quick::run(&v, &p_fused, 0, &cfg, &mut arena2);

    let rets = |r: &hypha_core::RunResult| r.lanes.iter().map(|l| l.ret).collect::<Vec<_>>();
    let traps = |r: &hypha_core::RunResult| r.lanes.iter().map(|l| l.trap.clone()).collect::<Vec<_>>();

    assert_eq!(arena0, arena1, "plain arena");
    assert_eq!(arena0, arena2, "fused arena");
    assert_eq!(rets(&r0), rets(&r1), "plain rets");
    assert_eq!(rets(&r0), rets(&r2), "fused rets");
    assert_eq!(traps(&r0), traps(&r1), "plain traps");
    assert_eq!(traps(&r0), traps(&r2), "fused traps");
    assert_eq!(r0.log, r1.log);
    assert_eq!(r0.log, r2.log);
}

#[test]
fn rmw_fusion_matches() {
    // LOAD r4,[r1+0]; ADD r4,r4,r5; STORE [r1+0],r4  -> F_RMW
    let code = vec![
        b(op::MOVI, 1, 0, 0),   // base
        b(op::MOVI, 2, 0, 0),   // i
        b(op::MOVI, 3, 0, 10),  // limit
        b(op::MOVI, 5, 0, 3),   // delta
        c(op::LOOP, 10),        // 4
        a(op::IGE, 0, 2, 3),    // 5
        c(op::IF, 8),           // 6
        c(op::BREAK, 10),       // 7
        c(op::ENDIF, 0),        // 8
        d(op::LOAD, 4, 1, scope::LANE, 0),   // 9  -> fused with ADD/STORE? no: order
        a(op::ADD, 4, 4, 5),                 // 10
        d(op::STORE, 4, 1, scope::LANE, 0),  // 11
        b(op::ADDI, 2, 2, 1),                // 12
        c(op::ENDLOOP, 4),                   // 13
        a(op::LOAD, 1, 1, 0),                // 14 (plain ret: r1 = r1, keeps 0; use LOAD for ret below)
        c(op::RET, 0),                       // 15
    ];
    // fix: return the accumulated cell
    let mut code = code;
    code[14] = d(op::LOAD, 1, 1, scope::LANE, 0);
    diff(m(code, vec![f(0, 32, 0, 0)], vec![]), 1);
}

#[test]
fn loop_and_branch_targets_survive_fusion() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 1),
        b(op::MOVI, 3, 0, 11),
        c(op::LOOP, 10),
        a(op::IGE, 0, 2, 3),
        c(op::IF, 8),
        c(op::BREAK, 10),
        c(op::ENDIF, 0),
        a(op::ADD, 1, 1, 2),
        b(op::ADDI, 2, 2, 1),
        c(op::ENDLOOP, 3),
        c(op::RET, 0),
    ];
    diff(m(code, vec![f(0, 32, 0, 0)], vec![]), 1);
}

#[test]
fn call_graph_matches() {
    let code = vec![
        b(op::MOVI, 1, 0, 7),
        c(op::CALL, 1),
        c(op::RET, 0),
        d(op::LOAD, 4, 1, scope::LANE, 0),
        b(op::ADDI, 4, 4, 35),
        a(op::MOV, 1, 4, 0),
        c(op::RET, 0),
    ];
    diff(m(code, vec![f(0, 32, 0, 0), f(3, 32, 1, 0)], vec![]), 1);
}

#[test]
fn lanes_and_log_match() {
    let code = vec![
        a(op::LANEID, 1, 0, 0),
        a(op::LOG, 0, 1, 1),
        c(op::RET, 0),
    ];
    diff(m(code, vec![f(0, 32, 0, hypha_core::ir::effects::IO)], vec![]), 8);
}

#[test]
fn traps_match() {
    let oob = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 7),
        d(op::STORE, 2, 1, scope::LANE, 2000),
        c(op::RET, 0),
    ];
    diff(m(oob, vec![f(0, 32, 0, 0)], vec![]), 1);

    let div0 = vec![
        b(op::MOVI, 1, 0, 10),
        b(op::MOVI, 2, 0, 0),
        a(op::DIV, 3, 1, 2),
        c(op::RET, 0),
    ];
    diff(m(div0, vec![f(0, 32, 0, 0)], vec![]), 1);
}

#[test]
fn fusion_actually_fires() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 5, 0, 1),
        d(op::LOAD, 4, 1, scope::LANE, 0),
        a(op::ADD, 4, 4, 5),
        d(op::STORE, 4, 1, scope::LANE, 0),
        c(op::RET, 0),
    ];
    let v = verify_module(m(code, vec![f(0, 32, 0, 0)], vec![]), 0).unwrap();
    let p = quick::build(&v, true);
    assert_eq!(p.fused, 2, "LOAD+ADD+STORE should collapse 3 -> 1");
    assert_eq!(p.instrs.len(), 4);
}

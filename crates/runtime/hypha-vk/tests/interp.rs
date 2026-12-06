//! M2 differential: the WGSL interpreter must agree with the CPU reference on
//! every Vulkan device, exactly like the CUDA backend does.

use hypha_core::ir::{a, b, c, d, op, scope, Func, Module};
use hypha_core::{run, verify_module, Config};

fn f(entry: u32, n_regs: u8, n_params: u8, effects: u16) -> Func {
    Func { name_hash: 0, entry, n_regs, n_params, effects, layout_hash: 0 }
}
fn m(code: Vec<u32>, funcs: Vec<Func>, consts: Vec<u32>) -> Module {
    Module { entry: 0, funcs, consts, code }
}

fn diff_all(module: Module, lanes: u32) {
    let gpus = match hypha_vk::enumerate() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: {e}"); return; }
    };
    let v = verify_module(module, 0).expect("verify");
    let cfg = Config { lanes, ..Default::default() };
    let mut a_cpu = vec![0u8; 4096];
    let r_cpu = run(&v, 0, &cfg, &mut a_cpu);

    for g in gpus.iter().filter(|g| g.compute_queue) {
        let vk = hypha_vk::Vk::new(g.index).expect("device");
        let mut a_vk = vec![0u8; 4096];
        let r_vk = vk.run_module(&v, 0, &cfg, &mut a_vk).expect("vk run");
        let rets = |r: &hypha_core::RunResult| r.lanes.iter().map(|l| l.ret).collect::<Vec<_>>();
        let traps = |r: &hypha_core::RunResult| r.lanes.iter().map(|l| l.trap.clone()).collect::<Vec<_>>();
        assert_eq!(rets(&r_cpu), rets(&r_vk), "ret on {}", g.name);
        assert_eq!(traps(&r_cpu), traps(&r_vk), "trap on {}", g.name);
        assert_eq!(a_cpu, a_vk, "arena on {}", g.name);
        println!("PASS {} ({})", g.name, g.api);
    }
}

#[test]
fn vk_arith() {
    diff_all(m(vec![b(op::MOVI, 1, 0, 40), b(op::ADDI, 1, 1, 2), c(op::RET, 0)], vec![f(0, 32, 0, 0)], vec![]), 1);
}

#[test]
fn vk_loop_sum() {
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
    diff_all(m(code, vec![f(0, 32, 0, 0)], vec![]), 1);
}

#[test]
fn vk_many_lanes() {
    let code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 10),
        a(op::MUL, 1, 1, 2),
        c(op::RET, 0),
    ];
    diff_all(m(code, vec![f(0, 32, 0, 0)], vec![]), 256);
}

#[test]
fn vk_float_memory() {
    let consts = vec![1.5f32.to_bits(), 2.25f32.to_bits()];
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        hypha_core::ir::e(op::MOVC, 2, 0),
        hypha_core::ir::e(op::MOVC, 3, 1),
        a(op::FMUL, 4, 2, 3),
        d(op::STORE, 4, 1, scope::LANE, 0),
        d(op::LOAD, 1, 1, scope::LANE, 0),
        c(op::RET, 0),
    ];
    diff_all(m(code, vec![f(0, 32, 0, 0)], consts), 64);
}

#[test]
fn vk_traps() {
    let oob = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 7),
        d(op::STORE, 2, 1, scope::LANE, 2000),
        c(op::RET, 0),
    ];
    diff_all(m(oob, vec![f(0, 32, 0, 0)], vec![]), 8);

    let div0 = vec![
        b(op::MOVI, 1, 0, 10),
        b(op::MOVI, 2, 0, 0),
        a(op::DIV, 3, 1, 2),
        c(op::RET, 0),
    ];
    diff_all(m(div0, vec![f(0, 32, 0, 0)], vec![]), 4);
}

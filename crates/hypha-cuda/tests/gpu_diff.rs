//! GPU vs CPU: the same bytecode must produce identical results.
//! This is the differential oracle in its simplest form.

use hypha_core::ir::{a, b, c, d, op, scope, Func, Module};
use hypha_core::{run, verify_module, Config};
use hypha_cuda::Gpu;

fn f(entry: u32, n_regs: u8, n_params: u8, effects: u16) -> Func {
    Func { name_hash: 0, entry, n_regs, n_params, effects, layout_hash: 0 }
}
fn m(code: Vec<u32>, funcs: Vec<Func>, consts: Vec<u32>) -> Module {
    Module { entry: 0, funcs, consts, code }
}

fn diff(module: Module, lanes: u32) {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: no CUDA device ({e})");
            return;
        }
    };
    let v = verify_module(module, 0).expect("verify");
    let cfg = Config { lanes, ..Default::default() };

    let mut a_cpu = vec![0u8; 4096];
    let r_cpu = run(&v, 0, &cfg, &mut a_cpu);

    let mut a_gpu = vec![0u8; 4096];
    let r_gpu = gpu.run(&v, 0, &cfg, &mut a_gpu).expect("gpu run");

    let rets = |r: &hypha_core::RunResult| r.lanes.iter().map(|l| l.ret).collect::<Vec<_>>();
    let traps = |r: &hypha_core::RunResult| r.lanes.iter().map(|l| l.trap.clone()).collect::<Vec<_>>();

    assert_eq!(rets(&r_cpu), rets(&r_gpu), "return values");
    assert_eq!(traps(&r_cpu), traps(&r_gpu), "traps");
    assert_eq!(a_cpu, a_gpu, "arena");
}

#[test]
fn gpu_arith() {
    let code = vec![
        b(op::MOVI, 1, 0, 40),
        b(op::ADDI, 1, 1, 2),
        c(op::RET, 0),
    ];
    diff(m(code, vec![f(0, 32, 0, 0)], vec![]), 1);
}

#[test]
fn gpu_loop_sum() {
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
fn gpu_many_lanes() {
    let code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 10),
        a(op::MUL, 1, 1, 2),
        c(op::RET, 0),
    ];
    diff(m(code, vec![f(0, 32, 0, 0)], vec![]), 128);
}

#[test]
fn gpu_float_and_memory() {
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
    diff(m(code, vec![f(0, 32, 0, 0)], consts), 32);
}

#[test]
fn gpu_oob_trap() {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 7),
        d(op::STORE, 2, 1, scope::LANE, 2000),
        c(op::RET, 0),
    ];
    diff(m(code, vec![f(0, 32, 0, 0)], vec![]), 4);
}

#[test]
fn gpu_div0_trap() {
    let code = vec![
        b(op::MOVI, 1, 0, 10),
        b(op::MOVI, 2, 0, 0),
        a(op::DIV, 3, 1, 2),
        c(op::RET, 0),
    ];
    diff(m(code, vec![f(0, 32, 0, 0)], vec![]), 1);
}

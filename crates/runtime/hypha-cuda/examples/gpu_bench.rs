// GPU Tier-0 baseline.
use hypha_core::ir::{a, b, c, op, Func, Module};
use hypha_core::{verify_module, Config};
use hypha_cuda::Gpu;
use std::time::Instant;

fn program(iters: i16) -> Module {
    let code = vec![
        b(op::MOVI, 1, 0, 0),
        b(op::MOVI, 2, 0, 0),
        b(op::MOVI, 3, 0, iters),
        c(op::LOOP, 9),
        a(op::IGE, 0, 2, 3),
        c(op::IF, 7),
        c(op::BREAK, 9),
        c(op::ENDIF, 0),
        a(op::ADD, 1, 1, 2),
        b(op::ADDI, 2, 2, 1),
        c(op::ENDLOOP, 3),
        c(op::RET, 0),
    ];
    Module { entry: 0, funcs: vec![Func { n_regs: 32, ..Default::default() }], consts: vec![], code }
}

fn main() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => { println!("no GPU: {e}"); return; }
    };

    println!("== lane scaling (5000 iterations per lane) ==");
    println!("lanes      instrs      wall_ms      M instr/s     ns/instr");
    for &lanes in &[1u32, 32, 256, 1024] {
        let v = verify_module(program(5_000), 0).expect("verify");
        let cfg = Config { lanes, ..Default::default() };
        let mut arena = vec![0u8; 1024];
        let _ = gpu.run(&v, 0, &cfg, &mut arena);
        let t0 = Instant::now();
        let r = gpu.run(&v, 0, &cfg, &mut arena).expect("run");
        let dt = t0.elapsed().as_secs_f64();
        println!("{:<8} {:<12} {:<12.3} {:<13.1} {:<10.1}",
            lanes, r.total_instrs, dt * 1e3, r.total_instrs as f64 / dt / 1e6, dt / r.total_instrs as f64 * 1e9);
    }

    println!();
    println!("== linearity (256 lanes): does wall time track per-lane work? ==");
    println!("iters      per-lane      wall_ms      ns/instr");
    for &iters in &[1000i16, 2000, 4000] {
        let v = verify_module(program(iters), 0).expect("verify");
        let cfg = Config { lanes: 256, ..Default::default() };
        let mut arena = vec![0u8; 1024];
        let _ = gpu.run(&v, 0, &cfg, &mut arena);
        let t0 = Instant::now();
        let r = gpu.run(&v, 0, &cfg, &mut arena).expect("run");
        let dt = t0.elapsed().as_secs_f64();
        let per_lane = r.total_instrs / 256;
        println!("{:<10} {:<12} {:<12.3} {:<10.1}",
            iters, per_lane, dt * 1e3, dt / r.total_instrs as f64 * 1e9);
    }
}

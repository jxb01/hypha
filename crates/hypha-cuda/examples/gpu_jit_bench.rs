// T0 (interpreted) vs T1 (compiled CUDA C, NVRTC). Same bytecode, same lanes.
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
    let v = verify_module(program(20_000), 0).expect("verify");

    println!("lanes   T0 ns/instr   T1 ns/instr   speedup   T1 compile");
    for &lanes in &[1u32, 256, 1024] {
        let cfg = Config { lanes, ..Default::default() };
        let mut arena = vec![0u8; 1024];

        let _ = gpu.run(&v, 0, &cfg, &mut arena);
        let t0 = Instant::now();
        let r_i = gpu.run(&v, 0, &cfg, &mut arena).expect("interp");
        let dt_i = t0.elapsed().as_secs_f64();
        let instrs = r_i.total_instrs as f64;

        let _ = gpu.run_jit(&v, 0, &cfg, &mut arena);
        let compile_ms = gpu.last_compile_ms();
        let t1 = Instant::now();
        let r_j = gpu.run_jit(&v, 0, &cfg, &mut arena).expect("jit");
        let dt_j = t1.elapsed().as_secs_f64();

        assert_eq!(r_i.lanes[0].ret, r_j.lanes[0].ret, "results must agree");

        println!("{:<7} {:<13.2} {:<13.3} {:<9.1}x {:.1} ms",
            lanes,
            dt_i / instrs * 1e9,
            dt_j / instrs * 1e9,
            dt_i / dt_j,
            compile_ms);
    }
}

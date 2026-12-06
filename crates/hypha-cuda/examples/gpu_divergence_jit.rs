// Divergence after T1, measured properly: median of 5, longer runs.
use hypha_core::ir::{a, b, c, op, Func, Module};
use hypha_core::{verify_module, Config};
use hypha_cuda::Gpu;
use std::time::Instant;

fn program(iters: i16, cmp: u8, body: u32) -> Module {
    let mut code: Vec<u32> = Vec::new();
    code.push(b(op::MOVI, 1, 0, 0));
    code.push(b(op::MOVI, 2, 0, iters));
    code.push(b(op::MOVI, 10, 0, 1));
    let loop_at = code.len();
    code.push(c(op::LOOP, 0));
    code.push(a(op::IGE, 0, 1, 2));
    let ifbrk = code.len();
    code.push(c(op::IF, 0));
    let brk_at = code.len();
    code.push(c(op::BREAK, 0));
    let endif1 = code.len();
    code.push(c(op::ENDIF, 0));
    code.push(a(op::LANEID, 9, 0, 0));
    code.push(a(op::AND, 9, 9, 10));
    code.push(a(cmp, 0, 9, 0));
    let if_at = code.len();
    code.push(c(op::IF, 0));
    for _ in 0..body { code.push(b(op::ADDI, 3, 3, 1)); }
    let else_at = code.len();
    code.push(c(op::ELSE, 0));
    for _ in 0..body { code.push(b(op::ADDI, 4, 4, 1)); }
    let endif2 = code.len();
    code.push(c(op::ENDIF, 0));
    code.push(b(op::ADDI, 1, 1, 1));
    let endloop = code.len();
    code.push(c(op::ENDLOOP, 0));
    code.push(c(op::RET, 0));
    code[ifbrk] = c(op::IF, endif1 as u32);
    code[brk_at] = c(op::BREAK, endloop as u32);
    code[if_at] = c(op::IF, else_at as u32);
    code[else_at] = c(op::ELSE, endif2 as u32);
    code[loop_at] = c(op::LOOP, endloop as u32);
    code[endloop] = c(op::ENDLOOP, loop_at as u32);
    Module { entry: 0, funcs: vec![Func { n_regs: 32, ..Default::default() }], consts: vec![], code }
}

fn median(gpu: &Gpu, m: Module, lanes: u32) -> f64 {
    let v = verify_module(m, 0).expect("verify");
    let cfg = Config { lanes, ..Default::default() };
    let mut arena = vec![0u8; 1024];
    let _ = gpu.run_jit(&v, 0, &cfg, &mut arena);
    let mut xs: Vec<f64> = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        let _ = gpu.run_jit(&v, 0, &cfg, &mut arena).expect("jit");
        xs.push(t.elapsed().as_secs_f64());
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[2]
}

fn main() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => { println!("no GPU: {e}"); return; }
    };
    const ITERS: i16 = 30_000;
    println!("lanes  body  uniform_ms  diverge_ms  ratio");
    for &lanes in &[256u32, 1024] {
        for &body in &[4u32, 16] {
            let tu = median(&gpu, program(ITERS, op::IGE, body), lanes);
            let td = median(&gpu, program(ITERS, op::IEQ, body), lanes);
            println!("{:<6} {:<5} {:<11.3} {:<11.3} {:.2}x", lanes, body, tu * 1e3, td * 1e3, td / tu);
        }
    }
}

// Warp divergence, taken seriously: widen the divergent window and see if the
// cost appears. Same dynamic instruction count per lane in both variants.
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

fn measure(gpu: &Gpu, m: Module, lanes: u32) -> (u64, f64) {
    let v = verify_module(m, 0).expect("verify");
    let cfg = Config { lanes, ..Default::default() };
    let mut arena = vec![0u8; 1024];
    let _ = gpu.run(&v, 0, &cfg, &mut arena);
    let t0 = Instant::now();
    let r = gpu.run(&v, 0, &cfg, &mut arena).expect("run");
    let dt = t0.elapsed().as_secs_f64();
    (r.total_instrs, dt)
}

fn main() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => { println!("no GPU: {e}"); return; }
    };
    const ITERS: i16 = 2_000;
    println!("lanes  body  variant   instrs       ns/instr   ratio");
    for &lanes in &[256u32, 1024] {
        for &body in &[2u32, 8, 16] {
            let (nu, tu) = measure(&gpu, program(ITERS, op::IGE, body), lanes);
            let (nd, td) = measure(&gpu, program(ITERS, op::IEQ, body), lanes);
            let su = tu / nu as f64 * 1e9;
            let sd = td / nd as f64 * 1e9;
            println!("{:<6} {:<5} {:<9} {:<12} {:<10.2} {:.2}x", lanes, body, "uniform", nu, su, 1.0);
            println!("{:<6} {:<5} {:<9} {:<12} {:<10.2} {:.2}x", lanes, body, "diverge", nd, sd, sd / su);
        }
    }
}

// T0 / T0.5 comparison: reference interpreter vs quickened vs fused.
use hypha_core::ir::{a, b, c, d, op, scope, Func, Module};
use hypha_core::{quick, run, verify_module, Config};
use std::time::Instant;

fn build_program() -> Module {
    const ITERS: i16 = 20_000;
    // per iteration: IGE, IF, LOAD, ADD, STORE, ADDI, ENDLOOP = 7 dispatches
    let code = vec![
        b(op::MOVI, 1, 0, 0),           // 0 base
        b(op::MOVI, 2, 0, 0),           // 1 i
        b(op::MOVI, 3, 0, ITERS),       // 2 limit
        b(op::MOVI, 5, 0, 3),           // 3 delta
        c(op::LOOP, 13),                // 4
        a(op::IGE, 0, 2, 3),            // 5
        c(op::IF, 8),                   // 6
        c(op::BREAK, 13),               // 7
        c(op::ENDIF, 0),                // 8
        d(op::LOAD, 4, 1, scope::LANE, 0),   // 9
        a(op::ADD, 4, 4, 5),                 // 10
        d(op::STORE, 4, 1, scope::LANE, 0),  // 11
        b(op::ADDI, 2, 2, 1),                // 12
        c(op::ENDLOOP, 4),                   // 13
        d(op::LOAD, 1, 1, scope::LANE, 0),   // 14
        c(op::RET, 0),                       // 15
    ];
    Module { entry: 0, funcs: vec![Func { n_regs: 32, ..Default::default() }], consts: vec![], code }
}

fn bench(label: &str, mut f: impl FnMut() -> u64) {
    let _ = f(); // warmup
    let t0 = Instant::now();
    let n = f();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{:<18} {:>10.1} M instr/s   {:>6.2} ns/instr   {:>8.1} us/run",
        label,
        n as f64 / dt / 1e6,
        dt / n as f64 * 1e9,
        dt * 1e6
    );
}

fn main() {
    let m = build_program();
    let v = verify_module(m, 0).expect("verify");
    let cfg = Config::default();
    let mut arena = vec![0u8; 4096];

    let p_plain = quick::build(&v, false);
    let p_fused = quick::build(&v, true);
    println!("wire words: {}   decoded: {}   fused: {} (saved {} words)",
        v.module.code.len(), p_plain.instrs.len(), p_fused.instrs.len(), p_fused.fused);
    println!();

    bench("reference (bit)", || run(&v, 0, &cfg, &mut arena).total_instrs);
    bench("quickened", || quick::run(&v, &p_plain, 0, &cfg, &mut arena).total_instrs);
    bench("quickened+fused", || quick::run(&v, &p_fused, 0, &cfg, &mut arena).total_instrs);

    // The benchmark reuses one arena across runs, so reset it before the check.
    for b in arena.iter_mut() { *b = 0; }
    let r_ref = run(&v, 0, &cfg, &mut arena);
    let ref_ret = r_ref.lanes[0].ret;
    for b in arena.iter_mut() { *b = 0; }
    let r = quick::run(&v, &p_fused, 0, &cfg, &mut arena);
    println!("\nret: reference = {}  fused = {}  (expected {})", ref_ret, r.lanes[0].ret, 20_000u32 * 3);
    println!("instrs/launch: reference = {}  fused = {}", r_ref.total_instrs, r.total_instrs);
}

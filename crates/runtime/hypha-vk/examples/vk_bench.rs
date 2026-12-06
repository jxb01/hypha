// Vulkan T0 (interpreted) vs T1 (compiled to WGSL). Same bytecode, same lanes.
use hypha_core::ir::{a, b, c, op, Func, Module};
use hypha_core::{verify_module, Config};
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
    let gpus = match hypha_vk::enumerate() {
        Ok(v) => v,
        Err(e) => { println!("no vulkan: {e}"); return; }
    };
    let v = verify_module(program(20_000), 0).expect("verify");

    println!("{:34} {:>10} {:>10} {:>10}", "device", "T0 ms", "T1 ms", "speedup");
    for g in gpus.iter().filter(|g| g.compute_queue) {
        let vk = hypha_vk::Vk::new(g.index).expect("device");
        let cfg = Config { lanes: 256, ..Default::default() };
        let mut arena = vec![0u8; 1024];

        let _ = vk.run_module(&v, 0, &cfg, &mut arena).expect("warm t0");
        let t0 = Instant::now();
        let r0 = vk.run_module(&v, 0, &cfg, &mut arena).expect("t0");
        let d0 = t0.elapsed().as_secs_f64() * 1e3;

        let _ = vk.run_jit(&v, 0, &cfg, &mut arena).expect("warm t1");
        let t1 = Instant::now();
        let r1 = vk.run_jit(&v, 0, &cfg, &mut arena).expect("t1");
        let d1 = t1.elapsed().as_secs_f64() * 1e3;

        assert_eq!(r0.lanes[0].ret, r1.lanes[0].ret, "results must agree");
        println!("{:34} {:>10.3} {:>10.3} {:>9.1}x", g.name, d0, d1, d0 / d1);

        // L1 batching: 60 launches, one upload, one fence, one readback.
        let _ = vk.run_batch(&v, 0, &cfg, &mut arena, 2).expect("warm batch");
        let tb = Instant::now();
        let rb = vk.run_batch(&v, 0, &cfg, &mut arena, 60).expect("batch");
        let db = tb.elapsed().as_secs_f64() * 1e3;
        assert_eq!(rb.lanes[0].ret, r1.lanes[0].ret);
        println!("{:34} {:>10.3} {:>10.3}   60 batching: {:.3} ms ({:.0} us/launch)",
            "  ^ batch(60)", 0.0, 0.0, db, db * 1000.0 / 60.0);
    }
}
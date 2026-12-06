// End to end: a real kernel written in the v0 language, compiled to bytecode,
// run on the GPU through T1, and checked against the CPU reference.
use hypha_core::{run, verify_module, Config};
use hypha_cuda::Gpu;
use hypha_lang::build;
use std::time::Instant;

const SRC: &str = "
// one frame of a particle system
kernel step(pos: buf<f32>, vel: buf<f32>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var p = pos[i];
  var v = vel[i];
  p = p + v * dt;
  pos[i] = p;
}
";

fn put(ar: &mut [u8], at: usize, v: u32) {
    ar[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn get_f32(ar: &[u8], at: usize) -> f32 {
    f32::from_bits(u32::from_le_bytes([ar[at], ar[at + 1], ar[at + 2], ar[at + 3]]))
}

fn main() {
    let n: u32 = 10_000;
    let c = build(SRC).expect("compile");
    let v = verify_module(c.module.clone(), 0).expect("verify");

    let pos_off: u32 = 16;
    let vel_off: u32 = pos_off + n * 4;
    let bytes = (vel_off + n * 4) as usize;

    let mut init = vec![0u8; bytes];
    put(&mut init, 0, pos_off);
    put(&mut init, 4, vel_off);
    put(&mut init, 8, n);
    put(&mut init, 12, (1.0f32 / 60.0).to_bits());
    for i in 0..n as usize {
        put(&mut init, pos_off as usize + i * 4, (i as f32).to_bits());
        put(&mut init, vel_off as usize + i * 4, (1.0f32).to_bits());
    }

    let cfg = Config { lanes: n, ..Default::default() };

    // CPU reference: one frame
    let mut a_cpu = init.clone();
    let t_cpu = Instant::now();
    let r_cpu = run(&v, 0, &cfg, &mut a_cpu);
    let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
    assert!(r_cpu.lanes.iter().all(|l| l.trap.is_none()));

    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => { println!("no GPU: {e}"); return; }
    };

    // JIT compile (first call) then one frame to compare
    let mut a_gpu = init.clone();
    let t0 = Instant::now();
    let r_gpu = gpu.run_jit(&v, 0, &cfg, &mut a_gpu).expect("jit");
    let first_ms = t0.elapsed().as_secs_f64() * 1e3;
    let compile_ms = gpu.last_compile_ms();
    assert!(r_gpu.lanes.iter().all(|l| l.trap.is_none()));

    for i in 0..n as usize {
        let at = pos_off as usize + i * 4;
        let a = get_f32(&a_cpu, at);
        let b = get_f32(&a_gpu, at);
        assert!((a - b).abs() < 1e-6, "lane {i}: cpu {a} vs gpu {b}");
    }

    // 60 frames on the warm cache
    let mut a = init.clone();
    let t = Instant::now();
    for _ in 0..60 {
        let _ = gpu.run_jit(&v, 0, &cfg, &mut a).expect("jit");
    }
    let frame_ms = t.elapsed().as_secs_f64() * 1e3 / 60.0;

    println!("particles      : {}", n);
    println!("bytecode       : {} words, {} consts", c.module.code.len(), c.module.consts.len());
    println!("cpu frame      : {:.3} ms", cpu_ms);
    println!("gpu first call : {:.1} ms (nvrtc {:.1} ms + launch)", first_ms, compile_ms);
    println!("gpu frame      : {:.4} ms  -> {:.0} fps", frame_ms, 1000.0 / frame_ms);
    println!("speedup vs cpu : {:.0}x", cpu_ms / frame_ms);

    // Launch overhead probe: same kernel, one lane. If this is close to the
    // 10k-lane number, the per-launch driver path dominates, not the kernel.
    let cfg1 = Config { lanes: 1, ..Default::default() };
    let mut a1 = init.clone();
    let _ = gpu.run_jit(&v, 0, &cfg1, &mut a1).expect("jit");
    let t = Instant::now();
    for _ in 0..60 {
        let _ = gpu.run_jit(&v, 0, &cfg1, &mut a1).expect("jit");
    }
    let one_ms = t.elapsed().as_secs_f64() * 1e3 / 60.0;
    println!("1-lane launch  : {:.4} ms  (per-launch overhead floor)", one_ms);
}

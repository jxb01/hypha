// L1 batching: 60 launches, one arena upload, one sync, one readback.
use hypha_core::{verify_module, Config};
use hypha_cuda::Gpu;
use hypha_lang::build;
use std::time::Instant;

const SRC: &str = "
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

    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => { println!("no GPU: {e}"); return; }
    };

    // ---- correctness: batch(8) must equal 8 sequential launches -----------
    let mut warm = init.clone();
    let _ = gpu.run_jit(&v, 0, &cfg, &mut warm).expect("warm");
    let _ = gpu.run_batch(&v, 0, &cfg, &mut warm, 2).expect("warm batch");
    let mut a_seq = init.clone();
    for _ in 0..8 {
        let _ = gpu.run_jit(&v, 0, &cfg, &mut a_seq).expect("seq");
    }
    let mut a_bat = init.clone();
    let _ = gpu.run_batch(&v, 0, &cfg, &mut a_bat, 8).expect("batch");
    assert_eq!(a_seq, a_bat, "batch result must match 8 sequential launches");
    println!("correctness: batch(8) == 8 sequential launches  OK");

    // ---- timing ----------------------------------------------------------
    let frames = 60u32;
    let mut a1 = init.clone();
    let t0 = Instant::now();
    for _ in 0..frames {
        let _ = gpu.run_jit(&v, 0, &cfg, &mut a1).expect("seq");
    }
    let seq_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut a2 = init.clone();
    let _ = gpu.run_batch(&v, 0, &cfg, &mut a2, 2).expect("warm batch");
    let t1 = Instant::now();
    let _ = gpu.run_batch(&v, 0, &cfg, &mut a2, frames).expect("batch");
    let bat_ms = t1.elapsed().as_secs_f64() * 1e3;

    println!();
    println!("frames                 : {}", frames);
    println!("sequential  total      : {:.3} ms   ({:.4} ms/launch)", seq_ms, seq_ms / frames as f64);
    println!("batched     total      : {:.3} ms   ({:.4} ms/launch)", bat_ms, bat_ms / frames as f64);
    println!("speedup                : {:.1}x", seq_ms / bat_ms);
    println!("batched fps equivalent : {:.0}", frames as f64 / bat_ms * 1e3);

}

// Hot swap on a running GPU loop: publish a new kernel version mid-flight.
use hypha_core::{verify_module, Config, Slot};
use hypha_cuda::Gpu;
use hypha_lang::build;
use std::time::Instant;

fn v1() -> &'static str {
    "
kernel step(pos: buf<f32>, vel: buf<f32>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var p = pos[i];
  var v = vel[i];
  p = p + v * dt;
  pos[i] = p;
}
"
}

fn v2() -> &'static str {
    // 3x the speed: a visible, checkable behaviour change
    "
kernel step(pos: buf<f32>, vel: buf<f32>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var p = pos[i];
  var v = vel[i];
  p = p + v * dt * 3.0;
  pos[i] = p;
}
"
}

fn setup(n: u32) -> (Vec<u8>, u32, u32) {
    let pos_off: u32 = 16;
    let vel_off: u32 = pos_off + n * 4;
    let mut a = vec![0u8; (vel_off + n * 4) as usize];
    let put = |ar: &mut Vec<u8>, at: usize, v: u32| ar[at..at + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut a, 0, pos_off);
    put(&mut a, 4, vel_off);
    put(&mut a, 8, n);
    put(&mut a, 12, (1.0f32).to_bits()); // dt = 1.0 keeps the maths obvious
    for i in 0..n as usize {
        put(&mut a, pos_off as usize + i * 4, 0.0f32.to_bits());
        put(&mut a, vel_off as usize + i * 4, (1.0f32).to_bits());
    }
    (a, pos_off, vel_off)
}

fn pos0(arena: &[u8], pos_off: u32) -> f32 {
    let at = pos_off as usize;
    f32::from_bits(u32::from_le_bytes([arena[at], arena[at + 1], arena[at + 2], arena[at + 3]]))
}

fn main() {
    let n: u32 = 10_000;
    let cfg = Config { lanes: n, ..Default::default() };
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => { println!("no GPU: {e}"); return; }
    };

    // ---------- A: naive swap (no prewarm) --------------------------------
    let slot = Slot::new();
    let c1 = build(v1()).expect("v1");
    let m1 = verify_module(c1.module.clone(), 0).expect("verify v1");
    let (mut arena, pos_off, _) = setup(n);
    let init = arena.clone();
    slot.publish(m1);
    let _ = gpu.run_jit(slot.snapshot().unwrap().verified(), 0, &cfg, &mut arena);
    arena.copy_from_slice(&init); // reset after warmup so the position check is clean

    let mut times = Vec::new();
    for f in 0..40 {
        if f == 20 {
            let c2 = build(v2()).expect("v2");
            let m2 = verify_module(c2.module.clone(), 0).expect("verify v2");
            slot.publish(m2);
        }
        let snap = slot.snapshot().unwrap();
        let t = Instant::now();
        let _ = gpu.run_jit(snap.verified(), 0, &cfg, &mut arena).expect("run");
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let max_a = times.iter().cloned().fold(0.0f64, f64::max);
    let steady: f64 = times[0..20].iter().sum::<f64>() / 20.0;
    println!("A) naive swap, no prewarm");
    println!("   steady frame      : {:.4} ms", steady);
    println!("   worst frame       : {:.3} ms  (at swap)", max_a);
    println!("   hitch             : {:.0}x steady", max_a / steady);
    println!("   pos after 40 fr   : {:.1}  (v1 20 frames + v2 20 frames = {:.1})", pos0(&arena, pos_off), 20.0 * 1.0 + 20.0 * 3.0);

    // ---------- B: prewarm before publish ---------------------------------
    let slot2 = Slot::new();
    let c1b = build(v1()).expect("v1");
    slot2.publish(verify_module(c1b.module.clone(), 0).expect("verify"));
    let (mut arena2, _, _) = setup(n);
    let _ = gpu.run_jit(slot2.snapshot().unwrap().verified(), 0, &cfg, &mut arena2);

    // compile v2 into the cache while v1 is still live, then commit
    let c2b = build(v2()).expect("v2");
    let m2b = verify_module(c2b.module.clone(), 0).expect("verify v2");
    let mut scratch = arena2.clone();
    let _ = gpu.run_jit(&m2b, 0, &cfg, &mut scratch);
    slot2.publish(m2b);

    let mut times2 = Vec::new();
    for _ in 0..20 {
        let snap = slot2.snapshot().unwrap();
        let t = Instant::now();
        let _ = gpu.run_jit(snap.verified(), 0, &cfg, &mut arena2).expect("run");
        times2.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let max_b = times2.iter().cloned().fold(0.0f64, f64::max);
    println!();
    println!("B) prewarmed swap");
    println!("   worst frame       : {:.4} ms", max_b);
    println!("   hitch             : {:.1}x steady", max_b / steady);
    println!();
    println!("slot stats: publishes={} retired_alive={}", slot.stats().0, slot.stats().2);
}

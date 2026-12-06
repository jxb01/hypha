// End-to-end demo: 10k particles drifting and bouncing, 600 frames, hot reload
// at frame 300 (v2 adds a central pull, so the cloud collapses into a core).
use hypha_core::{verify_module, Config, Slot};
use hypha_cuda::Gpu;
use hypha_lang::build;
use std::fs;
use std::io::Write;
use std::time::Instant;

const W: usize = 960;
const H: usize = 540;
const N: u32 = 10_000;
const FRAMES: u32 = 600;
const SWAP_AT: u32 = 300;
const STRIDE: usize = 16;

const SRC_V1: &str = "
type P = { px: f32, py: f32, vx: f32, vy: f32 }

kernel forces(p: buf<P>, n: i32, dt: f32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  p[i].vx = p[i].vx;
}

kernel integrate(p: buf<P>, n: i32, dt: f32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  var px = p[i].px;
  var py = p[i].py;
  var vx = p[i].vx;
  var vy = p[i].vy;
  px = px + vx * dt;
  py = py + vy * dt;
  if px < 0.0 { px = 0.0 - px; vx = 0.0 - vx; }
  if px > 1.0 { px = 2.0 - px; vx = 0.0 - vx; }
  if py < 0.0 { py = 0.0 - py; vy = 0.0 - vy; }
  if py > 1.0 { py = 2.0 - py; vy = 0.0 - vy; }
  p[i].px = px;
  p[i].py = py;
  p[i].vx = vx;
  p[i].vy = vy;
}
";

// v2: a central pull plus drag. Published mid-run, so the second half of the
// clip shows the cloud collapsing into a core.
const SRC_V2: &str = "
type P = { px: f32, py: f32, vx: f32, vy: f32 }

kernel forces(p: buf<P>, n: i32, dt: f32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  var dx = 0.5 - p[i].px;
  var dy = 0.5 - p[i].py;
  var r2 = dx * dx + dy * dy + 0.0006;
  var inv = 1.0 / r2;
  var vx = p[i].vx + dx * inv * k;
  var vy = p[i].vy + dy * inv * k;
  p[i].vx = vx * 0.995;
  p[i].vy = vy * 0.995;
}

kernel integrate(p: buf<P>, n: i32, dt: f32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  var px = p[i].px + p[i].vx * dt;
  var py = p[i].py + p[i].vy * dt;
  if px < 0.0 { px = 0.0 - px; }
  if px > 1.0 { px = 2.0 - px; }
  if py < 0.0 { py = 0.0 - py; }
  if py > 1.0 { py = 2.0 - py; }
  p[i].px = px;
  p[i].py = py;
}
";

fn getf(a: &[u8], at: usize) -> f32 {
    f32::from_bits(u32::from_le_bytes([a[at], a[at + 1], a[at + 2], a[at + 3]]))
}
/// Trail renderer: the accumulation buffer decays each frame and particles
/// splat energy into it, so motion leaves a glow.
fn render(arena: &[u8], p_off: usize, accum: &mut [f32], base: &[f32], frame: u32) {
    let fade = if frame == 0 { 0.0 } else { 0.90 };
    for i in 0..accum.len() {
        let v = accum[i] * fade;
        accum[i] = if v > base[i] { v } else { base[i] };
    }

    let warm = frame >= SWAP_AT;
    for k in 0..N as usize {
        let at = p_off + k * STRIDE;
        let px = getf(arena, at);
        let py = getf(arena, at + 4);
        let vx = getf(arena, at + 8);
        let vy = getf(arena, at + 12);
        // colour by distance from the core: warm centre, cold rim
        let dx0 = px - 0.5;
        let dy0 = py - 0.5;
        let rad = (dx0 * dx0 + dy0 * dy0).sqrt();
        let speed = (vx * vx + vy * vy).sqrt();
        let t = (rad * 2.6).min(1.0);
        let (cr, cg, cb) = if t < 0.5 {
            let u = t * 2.0;
            (1.00 - 0.35 * u, 0.86 - 0.10 * u, 0.55 + 0.30 * u)
        } else {
            let u = (t - 0.5) * 2.0;
            (0.65 - 0.35 * u, 0.76 - 0.10 * u, 0.85 + 0.15 * u)
        };
        let jitter = 0.35 + 0.9 * (((k as u32).wrapping_mul(2654435761) % 1000) as f32 / 1000.0);
        let speed_boost = (1.0 + speed * 3.0) * jitter;
        let boost = if warm { 0.75 } else { 1.0 };

        let cx = (px * (W - 1) as f32).clamp(0.0, (W - 1) as f32) as isize;
        let cy = (py * (H - 1) as f32).clamp(0.0, (H - 1) as f32) as isize;
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let x = cx + dx;
                let y = cy + dy;
                if x < 0 || y < 0 || x >= W as isize || y >= H as isize {
                    continue;
                }
                let r2 = (dx * dx + dy * dy) as f32;
                let w = (-r2 * 0.85).exp() * 0.055 * boost * speed_boost;
                let i = ((y as usize) * W + x as usize) * 3;
                accum[i] += cr * w;
                accum[i + 1] += cg * w;
                accum[i + 2] += cb * w;
            }
        }
    }
}

fn tonemap(accum: &[f32], fb: &mut [u8]) {
    for i in 0..accum.len() {
        let v = 1.0 - (-accum[i] * 2.0).exp();
        fb[i] = (v * 255.0).clamp(0.0, 255.0) as u8;
    }
}

fn make_base() -> Vec<f32> {
    let mut b = vec![0.0f32; W * H * 3];
    for y in 0..H {
        let t = y as f32 / (H - 1) as f32;
        let r = (4.0 + 5.0 * t) / 255.0;
        let g = (6.0 + 9.0 * t) / 255.0;
        let bl = (14.0 + 16.0 * t) / 255.0;
        for x in 0..W {
            let i = (y * W + x) * 3;
            b[i] = r;
            b[i + 1] = g;
            b[i + 2] = bl;
        }
    }
    b
}

fn write_ppm(path: &str, fb: &[u8]) -> std::io::Result<()> {
    let f = fs::File::create(path)?;
    let mut w = std::io::BufWriter::new(f);
    write!(w, "P6\n{} {}\n255\n", W, H)?;
    w.write_all(fb)?;
    Ok(())
}

fn main() {
    let out_dir = "demo/frames";
    fs::create_dir_all(out_dir).expect("create demo/frames");

    let c1 = build(SRC_V1).expect("compile v1");
    let v1 = verify_module(c1.module.clone(), 0).expect("verify v1");
    let c2 = build(SRC_V2).expect("compile v2");
    let v2 = verify_module(c2.module.clone(), 0).expect("verify v2");
    assert_eq!(c1.kernel("forces"), Some(0));
    assert_eq!(c1.kernel("integrate"), Some(1));

    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("no GPU: {e}");
            return;
        }
    };

    let p_off: u32 = 16;
    let mut arena = vec![0u8; p_off as usize + N as usize * STRIDE];
    let put = |a: &mut Vec<u8>, at: usize, v: u32| {
        a[at..at + 4].copy_from_slice(&v.to_le_bytes());
    };
    put(&mut arena, 0, p_off);
    put(&mut arena, 4, N);
    put(&mut arena, 8, (1.0f32 / 60.0).to_bits());
    put(&mut arena, 12, 0.00035f32.to_bits());

    let mut seed: u32 = 0x1234_5678;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0
    };
    for k in 0..N as usize {
        let at = p_off as usize + k * STRIDE;
        let ang = rnd() * 6.283_185;
        let px = 0.05 + 0.9 * rnd();
        let py = 0.05 + 0.9 * rnd();
        let sp = 0.10 + 0.12 * rnd();
        let vx = ang.cos() * sp;
        let vy = ang.sin() * sp;
        put(&mut arena, at, px.to_bits());
        put(&mut arena, at + 4, py.to_bits());
        put(&mut arena, at + 8, vx.to_bits());
        put(&mut arena, at + 12, vy.to_bits());
    }

    let cfg = Config { lanes: N, ..Default::default() };
    let slot = Slot::new();
    slot.publish(v1.clone());

    let mut fb = vec![0u8; W * H * 3];
    let mut accum = vec![0.0f32; W * H * 3];
    let base = make_base();
    let mut gpu_ms = 0.0f64;
    let mut render_ms = 0.0f64;
    let t_all = Instant::now();

    for f in 0..FRAMES {
        if f == SWAP_AT {
            let mut scratch = arena.clone();
            let t = Instant::now();
            let _ = gpu.run_jit(&v2, 0, &cfg, &mut scratch);
            let _ = gpu.run_jit(&v2, 1, &cfg, &mut scratch);
            let compile_ms = t.elapsed().as_secs_f64() * 1e3;
            slot.publish(v2.clone());
            println!("hot reload at frame {f}: v2 compiled in {compile_ms:.0} ms -> version {}", slot.version());
        }

        let snap = slot.snapshot().expect("snapshot");
        let t_gpu = Instant::now();
        let _ = gpu.run_jit(snap.verified(), 0, &cfg, &mut arena).expect("forces");
        let _ = gpu.run_jit(snap.verified(), 1, &cfg, &mut arena).expect("integrate");
        gpu_ms += t_gpu.elapsed().as_secs_f64() * 1e3;

        let t_r = Instant::now();
        render(&arena, p_off as usize, &mut accum, &base, f);
        tonemap(&accum, &mut fb);
        render_ms += t_r.elapsed().as_secs_f64() * 1e3;

        if f == 10 || f == 200 || f == 400 {
            let at = p_off as usize;
            println!("  f{f}: px={:.4} py={:.4} vx={:.4} vy={:.4}", getf(&arena, at), getf(&arena, at + 4), getf(&arena, at + 8), getf(&arena, at + 12));
        }
        write_ppm(&format!("{out_dir}/frame_{f:04}.ppm"), &fb).expect("write frame");
        if f % 150 == 0 {
            println!("frame {f:4}/{FRAMES}  gpu {:.3} ms  render {:.2} ms",
                gpu_ms / (f + 1) as f64, render_ms / (f + 1) as f64);
        }
    }

    let total = t_all.elapsed().as_secs_f64();
    println!();
    println!("frames        : {FRAMES} @ {W}x{H}");
    println!("particles     : {N}");
    println!("gpu / frame   : {:.3} ms", gpu_ms / FRAMES as f64);
    println!("render / frame: {:.2} ms", render_ms / FRAMES as f64);
    println!("total wall    : {:.1} s ({:.0} fps)", total, FRAMES as f64 / total);
    println!("slot          : {} publishes, live {:?}", slot.stats().0, slot.live());
}
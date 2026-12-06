// Hot reload without dropping frames: the compile runs on a background thread
// while the frame loop keeps going. Only the cheap install touches the frame.
use hypha_core::{verify_module, Config, Slot};
use hypha_cuda::Gpu;
use hypha_lang::build;
use std::sync::mpsc;
use std::time::Instant;

const V1: &str = "
type S = { v: f32 }

kernel tick(s: buf<S>, n: i32, dt: f32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  s[i].v = s[i].v + dt;
}
";

const V2: &str = "
type S = { v: f32 }

kernel tick(s: buf<S>, n: i32, dt: f32, k: f32) {
  var i = lane_id();
  if i >= n { return; }
  s[i].v = s[i].v + dt * 3.0;
}
";

fn getf(a: &[u8], at: usize) -> f32 {
    f32::from_bits(u32::from_le_bytes([a[at], a[at + 1], a[at + 2], a[at + 3]]))
}

fn main() {
    let n = 256u32;
    let c1 = build(V1).expect("compile v1");
    let v1 = verify_module(c1.module.clone(), 0).expect("verify v1");
    let c2 = build(V2).expect("compile v2");
    let v2 = verify_module(c2.module.clone(), 0).expect("verify v2");

    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            println!("no GPU: {e}");
            return;
        }
    };

    let s_off = 16u32;
    let mut arena = vec![0u8; s_off as usize + n as usize * 4];
    let put = |a: &mut Vec<u8>, at: usize, v: u32| a[at..at + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut arena, 0, s_off);
    put(&mut arena, 4, n);
    put(&mut arena, 8, 1.0f32.to_bits());
    put(&mut arena, 12, 0.0f32.to_bits());

    let cfg = Config { lanes: n, ..Default::default() };
    let slot = Slot::new();
    slot.publish(v1.clone());
    let _ = gpu.run_jit(slot.snapshot().unwrap().verified(), 0, &cfg, &mut arena);

    let (tx, rx) = mpsc::channel::<(String, f64)>();
    let mut compile_started = false;
    let mut compile_ms = 0.0f64;
    let mut install_ms = 0.0f64;
    let mut max_frame = 0.0f64;
    let mut max_frame_after = 0.0f64;
    let mut version = 1u32;
    let mut frames = 0u32;

    for f in 0..400 {
        if f == 50 && !compile_started {
            compile_started = true;
            let v2c = v2.clone();
            let txc = tx.clone();
            std::thread::spawn(move || {
                let t = Instant::now();
                let ptx = Gpu::compile_ptx(&v2c, 0).expect("compile v2");
                txc.send((ptx, t.elapsed().as_secs_f64() * 1e3)).ok();
            });
        }

        // the frame itself
        let snap = slot.snapshot().expect("snapshot");
        let t = Instant::now();
        let _ = gpu.run_jit(snap.verified(), 0, &cfg, &mut arena).expect("run");
        let dt = t.elapsed().as_secs_f64() * 1e3;
        if dt > max_frame {
            max_frame = dt;
        }
        if compile_started && version == 1 && dt > max_frame_after {
            max_frame_after = dt;
        }
        frames += 1;

        // cheap commit: install the PTX that the background thread produced
        if let Ok((ptx, ms)) = rx.try_recv() {
            compile_ms = ms;
            let t = Instant::now();
            gpu.install_ptx_for(&v2, 0, &ptx).expect("install");
            install_ms = t.elapsed().as_secs_f64() * 1e3;
            slot.publish(v2.clone());
            version = 2;
            println!("reload at frame {f}: compiled {compile_ms:.1} ms off-thread, installed {install_ms:.2} ms on-thread");
        }
        let _ = frames;
    }

    println!();
    println!("frames run          : 400");
    println!("compile (bg thread) : {:.1} ms", compile_ms);
    println!("install  (frame)    : {:.2} ms", install_ms);
    println!("worst frame overall : {:.3} ms", max_frame);
    println!("worst during compile: {:.3} ms", max_frame_after);
    println!("slot                : version {} , publishes {}", slot.version(), slot.stats().0);
    let grown = getf(&arena, s_off as usize);
    println!("s[0] after run      : {:.0}  (>400 means v2 took over)", grown);
}

// Vulkan hot reload without dropping frames. The expensive part is the driver
// compiling SPIR-V to machine code inside vkCreateComputePipelines (~23 ms), so
// a worker thread builds the pipeline against a shared VkPipelineCache; the
// frame thread later only pays a cache hit.
use hypha_core::{verify_module, Config, Slot};
use hypha_lang::build;
use hypha_vk::codegen_wgsl;
use std::sync::{mpsc, Arc};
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
    let v1 = verify_module(build(V1).expect("v1").module, 0).expect("verify v1");
    let v2 = verify_module(build(V2).expect("v2").module, 0).expect("verify v2");

    let gpus = match hypha_vk::enumerate() {
        Ok(g) => g,
        Err(e) => {
            println!("no vulkan: {e}");
            return;
        }
    };
    let g = match gpus.iter().find(|g| g.compute_queue) {
        Some(g) => g,
        None => {
            println!("no compute device");
            return;
        }
    };
    let vk = Arc::new(hypha_vk::Vk::new(g.index).expect("device"));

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
    let _ = vk.run_jit(slot.snapshot().unwrap().verified(), 0, &cfg, &mut arena).expect("warm");

    let (tx, rx) = mpsc::channel::<f64>();
    let mut started = false;
    let mut warm_ms = 0.0f64;
    let mut max_frame = 0.0f64;
    let mut max_during = 0.0f64;
    let mut max_after = 0.0f64;
    let mut version = 1u32;
    let mut reload_frame = 0usize;

    for f in 0..300usize {
        if f == 40 && !started {
            started = true;
            let v2c = v2.clone();
            let vkc = vk.clone();
            let txc = tx.clone();
            std::thread::spawn(move || {
                let src = codegen_wgsl::emit(&v2c, 0).expect("emit");
                match vkc.warm(&src) {
                    Ok(ms) => {
                        txc.send(ms).ok();
                    }
                    Err(e) => println!("warm failed: {e}"),
                }
            });
        }

        let snap = slot.snapshot().expect("snapshot");
        let t = Instant::now();
        let _ = vk.run_jit(snap.verified(), 0, &cfg, &mut arena).expect("run");
        let dt = t.elapsed().as_secs_f64() * 1e3;
        if dt > max_frame {
            max_frame = dt;
        }
        if started && version == 1 && dt > max_during {
            max_during = dt;
        }
        if version == 2 && f > reload_frame && dt > max_after {
            max_after = dt;
        }

        if let Ok(ms) = rx.try_recv() {
            warm_ms = ms;
            slot.publish(v2.clone());
            version = 2;
            reload_frame = f;
            println!("reload at frame {f}: pipeline built off-thread in {warm_ms:.1} ms");
        }
    }

    println!();
    println!("device              : {}", g.name);
    println!("warm (bg thread)    : {:.1} ms", warm_ms);
    println!("worst frame overall : {:.2} ms", max_frame);
    println!("worst during warm   : {:.2} ms", max_during);
    println!("worst after reload  : {:.2} ms  (was ~23 ms before the cache)", max_after);
    println!("s[0] after run      : {:.0} (>300 means v2 took over)", getf(&arena, s_off as usize));
}

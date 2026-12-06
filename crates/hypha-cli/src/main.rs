//! hypha: the command line front door.
//!
//!   hypha check  <file.hy>            compile + verify, show what is inside
//!   hypha build  <file.hy> -o out.hyb write the bytecode module
//!   hypha run    <file.hy> [--kernel k] [--lanes n] [--backend auto|cpu|cuda|vulkan]
//!   hypha watch  <file.hy> [--lanes n] [--backend ...]   save -> hot reload, live
//!
//! No argument-parsing dependency: the surface is small and stable.

#[cfg(windows)]
mod window;

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use hypha_core::backend::{Backend, Cpu, RunSpec};
use hypha_core::{verify_module, Config, Verified};
use hypha_lang::{build, Compiled};

fn usage() -> &'static str {
    "hypha 0.1

  hypha check <file.hy>
  hypha build <file.hy> -o <out.hyb>
  hypha run   <file.hy> [--kernel NAME] [--lanes N] [--backend auto|cpu|cuda|vulkan] [--arena BYTES]
              [--in FILE] [--save FILE] [--dump N] [--arg name=value ...]
  hypha watch <file.hy> [--kernel NAME] [--lanes N] [--backend ...] [--seconds N]
  hypha window <file.hy> [--lanes N] [--width W] [--height H] [--frames N]

The arena is [16 bytes of parameters][buffers]. Buffers can be fed from a file
with --in and written back with --save; --dump prints the first N floats."
}

struct Args {
    file: PathBuf,
    kernel: Option<String>,
    lanes: u32,
    backend: String,
    arena: usize,
    out: PathBuf,
    seconds: u64,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    dump: usize,
    args: Vec<String>,
    width: usize,
    height: usize,
    frames: u64,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            file: PathBuf::new(),
            kernel: None,
            lanes: 256,
            backend: "auto".to_string(),
            arena: 4096,
            out: PathBuf::from("out.hyb"),
            seconds: 5,
            input: None,
            output: None,
            dump: 0,
            args: Vec::new(),
            width: 960,
            height: 540,
            frames: 0,
        }
    }
}

fn parse_args(raw: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut i = 0;
    let mut seen_file = false;
    while i < raw.len() {
        let s = &raw[i];
        let next = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            raw.get(*i).cloned().ok_or_else(|| format!("{s} needs a value"))
        };
        match s.as_str() {
            "--kernel" => a.kernel = Some(next(&mut i)?),
            "--lanes" => a.lanes = next(&mut i)?.parse().map_err(|_| "bad --lanes")?,
            "--backend" => a.backend = next(&mut i)?,
            "--arena" => a.arena = next(&mut i)?.parse().map_err(|_| "bad --arena")?,
            "--seconds" => a.seconds = next(&mut i)?.parse().map_err(|_| "bad --seconds")?,
            "-o" | "--out" => a.out = PathBuf::from(next(&mut i)?),
            "--in" => a.input = Some(PathBuf::from(next(&mut i)?)),
            "--save" => a.output = Some(PathBuf::from(next(&mut i)?)),
            "--dump" => a.dump = next(&mut i)?.parse().map_err(|_| "bad --dump")?,
            "--arg" => a.args.push(next(&mut i)?),
            "--width" => a.width = next(&mut i)?.parse().map_err(|_| "bad --width")?,
            "--height" => a.height = next(&mut i)?.parse().map_err(|_| "bad --height")?,
            "--frames" => a.frames = next(&mut i)?.parse().map_err(|_| "bad --frames")?,
            other if other.starts_with('-') => return Err(format!("unknown flag {other}")),
            other => {
                if seen_file {
                    return Err(format!("unexpected argument {other}"));
                }
                a.file = PathBuf::from(other);
                seen_file = true;
            }
        }
        i += 1;
    }
    if !seen_file {
        return Err("no source file".to_string());
    }
    if a.arena < 256 || a.arena % 4 != 0 {
        return Err("--arena must be a multiple of 4 and at least 256".to_string());
    }
    Ok(a)
}

fn compile_file(path: &Path) -> Result<Compiled, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    build(&src)
}

fn verify(c: &Compiled) -> Result<Verified, String> {
    verify_module(c.module.clone(), 0).map_err(|e| format!("verify: {e}"))
}

/// What the CLI needs to keep around for background compilation.
#[derive(Clone)]
enum Engine {
    Cpu,
    Cuda(Arc<hypha_cuda::Gpu>),
    Vulkan(Arc<hypha_vk::Vk>),
}

enum Job {
    Cpu,
    Cuda(String),
    Vulkan(f64),
}

fn open_backend(name: &str) -> Result<(Box<dyn Backend>, Engine), String> {
    let vk_engine = || -> Result<Engine, String> {
        let gpus = hypha_vk::enumerate()?;
        let g = gpus.iter().find(|g| g.compute_queue).ok_or("no vulkan compute device")?;
        let vk = hypha_vk::Vulkan::open(g.index)?;
        Ok(Engine::Vulkan(vk.0.clone()))
    };
    match name {
        "cpu" => Ok((Box::new(Cpu::new()), Engine::Cpu)),
        "cuda" => hypha_cuda::Cuda::open().map(|c| {
            let g = c.0.clone();
            (Box::new(c) as Box<dyn Backend>, Engine::Cuda(g))
        }),
        "vulkan" => {
            let e = vk_engine()?;
            let gpus = hypha_vk::enumerate()?;
            let g = gpus.iter().find(|g| g.compute_queue).ok_or("no vulkan compute device")?;
            let vk = hypha_vk::Vulkan::open(g.index)?;
            Ok((Box::new(vk) as Box<dyn Backend>, e))
        }
        _ => {
            if let Ok(c) = hypha_cuda::Cuda::open() {
                let g = c.0.clone();
                return Ok((Box::new(c) as Box<dyn Backend>, Engine::Cuda(g)));
            }
            if let Ok(e) = vk_engine() {
                if let Ok(gpus) = hypha_vk::enumerate() {
                    if let Some(g) = gpus.iter().find(|g| g.compute_queue) {
                        if let Ok(vk) = hypha_vk::Vulkan::open(g.index) {
                            return Ok((Box::new(vk) as Box<dyn Backend>, e));
                        }
                    }
                }
            }
            Ok((Box::new(Cpu::new()), Engine::Cpu))
        }
    }
}

fn cmd_check(a: &Args) -> Result<(), String> {
    let c = compile_file(&a.file)?;
    let v = verify(&c)?;
    println!("file      : {}", a.file.display());
    println!("kernels   : {}", c.kernels.len());
    for (i, k) in c.kernels.iter().enumerate() {
        let params: Vec<String> = k
            .params
            .iter()
            .map(|(n, t)| format!("{n}: {t:?}"))
            .collect();
        println!("  [{i}] {:<12} entry {:>4}  ({})", k.name, k.entry, params.join(", "));
    }
    println!("code      : {} words", c.module.code.len());
    println!("constants : {}", c.module.consts.len());
    println!("safepoints: {}", v.safepoints.len());
    println!("ok");
    Ok(())
}

fn cmd_build(a: &Args) -> Result<(), String> {
    let c = compile_file(&a.file)?;
    verify(&c)?;
    let bytes = c.module.serialize();
    std::fs::write(&a.out, &bytes).map_err(|e| format!("write {}: {e}", a.out.display()))?;
    println!("wrote {} ({} bytes, {} kernels)", a.out.display(), bytes.len(), c.kernels.len());
    Ok(())
}
fn pick_kernel(c: &Compiled, a: &Args) -> Result<usize, String> {
    match &a.kernel {
        Some(n) => c.kernel(n).ok_or_else(|| format!("no kernel named {n}")),
        None => Ok(0),
    }
}


/// Lay out the arena the way the CLI promises: parameters at the head, buffers
/// carved out from offset 16. Returns (name, byte offset, byte len) per buffer.
fn seed_arena(arena: &mut [u8], c: &Compiled, idx: usize, lanes: u32, overrides: &[String]) -> Vec<(String, usize, usize)> {
    let params = &c.kernels[idx].params;
    let n_bufs = params.iter().filter(|(_, t)| matches!(t, hypha_lang::Ty::Buf(_))).count();
    let mut out = Vec::new();
    let payload = arena.len().saturating_sub(16);
    let chunk = if n_bufs == 0 { 0 } else { (payload / n_bufs) & !3 };
    let mut next = 16usize;
    for (slot, (name, ty)) in params.iter().enumerate() {
        let ov = overrides.iter().find_map(|s| {
            let (k, v) = s.split_once('=')?;
            if k == name { Some(v.to_string()) } else { None }
        });
        match ty {
            hypha_lang::Ty::Buf(_) => {
                let len = chunk;
                arena[slot * 4..slot * 4 + 4].copy_from_slice(&(next as u32).to_le_bytes());
                out.push((name.clone(), next, len));
                next += chunk;
            }
            hypha_lang::Ty::I32 => {
                let v: i64 = match &ov {
                    Some(s) => s.parse().map_err(|_| format!("--arg {name}: not an integer")).unwrap_or(lanes as i64),
                    None => lanes as i64,
                };
                arena[slot * 4..slot * 4 + 4].copy_from_slice(&(v as i32 as u32).to_le_bytes());
            }
            hypha_lang::Ty::F32 => {
                let v: f32 = match &ov {
                    Some(s) => s.parse().map_err(|_| format!("--arg {name}: not a number")).unwrap_or(1.0),
                    None => 1.0,
                };
                arena[slot * 4..slot * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
    out
}

fn f32_at(arena: &[u8], at: usize) -> f32 {
    if at + 4 > arena.len() {
        return 0.0;
    }
    f32::from_bits(u32::from_le_bytes([arena[at], arena[at + 1], arena[at + 2], arena[at + 3]]))
}

fn buf_preview(arena: &[u8], bufs: &[(String, usize, usize)]) -> String {
    bufs.iter()
        .map(|(n, off, _)| format!("{n}[0]={:.2}", f32_at(arena, *off)))
        .collect::<Vec<_>>()
        .join("  ")
}

fn load_arena(a: &Args, arena: &mut [u8]) -> Result<(), String> {
    if let Some(p) = &a.input {
        let data = std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let dst = &mut arena[16..];
        let n = data.len().min(dst.len());
        dst[..n].copy_from_slice(&data[..n]);
        println!("input    : {} ({} bytes)", p.display(), n);
    }
    Ok(())
}

fn save_arena(a: &Args, arena: &[u8]) -> Result<(), String> {
    if let Some(p) = &a.output {
        std::fs::write(p, &arena[16..]).map_err(|e| format!("write {}: {e}", p.display()))?;
        println!("saved    : {} ({} bytes)", p.display(), arena.len() - 16);
    }
    Ok(())
}

fn dump_arena(a: &Args, arena: &[u8]) {
    if a.dump > 0 {
        let n = a.dump.min((arena.len() - 16) / 4);
        let vals: Vec<String> = (0..n)
            .map(|i| format!("{:.4}", f32_at(arena, 16 + i * 4)))
            .collect();
        println!("dump     : [{}]", vals.join(", "));
    }
}

fn cmd_run(a: &Args) -> Result<(), String> {
    let c = compile_file(&a.file)?;
    let v = verify(&c)?;
    let idx = pick_kernel(&c, a)?;
    let (backend, _engine) = open_backend(&a.backend)?;
    let caps = backend.caps();
    let cfg = Config { lanes: a.lanes, ..Default::default() };
    let mut arena = vec![0u8; a.arena];
    let bufs = seed_arena(&mut arena, &c, idx, a.lanes, &a.args);
    load_arena(a, &mut arena)?;
    let mut prepared = backend.prepare(&RunSpec { module: &v, func: idx, cfg })?;
    let t = Instant::now();
    let r = prepared.run(&mut arena)?;
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let traps = r.lanes.iter().filter(|l| l.trap.is_some()).count();

    println!("backend  : {} ({})", caps.name, caps.api);
    println!("kernel   : {} (func {idx})", c.kernels[idx].name);
    println!("lanes    : {}", a.lanes);
    println!("time     : {:.3} ms", ms);
    println!("instrs   : {}", r.total_instrs);
    println!("traps    : {traps}");
    if traps > 0 {
        if let Some(t) = r.lanes.iter().find(|l| l.trap.is_some()) {
            println!("first    : lane {} -> {:?}", t.lane, t.trap);
        }
    }
    if !r.log.is_empty() {
        println!("log      : {} entries", r.log.len());
        for e in r.log.iter().take(16) {
            println!("  lane {:>3}  evt {}  val {}", e.lane, e.evt, e.val);
        }
        if r.log.len() > 16 {
            println!("  ... {} more", r.log.len() - 16);
        }
    }
    let head: Vec<String> = arena.iter().take(32).map(|b| format!("{b:02x}")).collect();
    println!("arena[32] : {}", head.join(" "));
    println!("buffers   : {}", buf_preview(&arena, &bufs));
    dump_arena(a, &arena);
    save_arena(a, &arena)?;
    Ok(())
}

fn mtime_of(p: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).ok().and_then(|m| m.modified().ok())
}

fn cmd_watch(a: &Args) -> Result<(), String> {
    let mut c = compile_file(&a.file)?;
    let mut v = verify(&c)?;
    let idx = pick_kernel(&c, a)?;
    let (backend, engine) = open_backend(&a.backend)?;
    let caps = backend.caps();
    let cfg = Config { lanes: a.lanes, ..Default::default() };
    let mut arena = vec![0u8; a.arena];
    let mut bufs = seed_arena(&mut arena, &c, idx, a.lanes, &a.args);
    load_arena(a, &mut arena)?;

    println!("watching {} on {} ({}), {} lanes, {} s",
        a.file.display(), caps.name, caps.api, a.lanes, a.seconds);
    println!("kernel {} (func {idx}); edit and save to hot reload", c.kernels[idx].name);

    let mut prepared = backend.prepare(&RunSpec { module: &v, func: idx, cfg })?;
    let mut mtime = mtime_of(&a.file);
    let mut version = 1u32;
    let mut frames = 0u64;
    let mut total_ms = 0.0f64;
    let mut since = Instant::now();
    let mut since_frames = 0u64;
    let deadline = Instant::now() + Duration::from_secs(a.seconds);

    // One in-flight compile at a time: the frame loop keeps running the old
    // module while this is outstanding.
    let (tx, rx) = mpsc::channel::<(Compiled, Verified, usize, Result<Job, String>)>();
    let mut busy = false;

    while Instant::now() < deadline {
        let t = Instant::now();
        prepared.run(&mut arena)?;
        total_ms += t.elapsed().as_secs_f64() * 1e3;
        frames += 1;
        since_frames += 1;

        if since.elapsed() >= Duration::from_secs(1) {
            println!("  v{version}  {:>5.1} fps  {:.3} ms/frame  | {}",
                since_frames as f64 / since.elapsed().as_secs_f64(),
                total_ms / frames as f64,
                buf_preview(&arena, &bufs));
            since = Instant::now();
            since_frames = 0;
        }

        // ---- commit a finished background compile -----------------------
        if let Ok((c2, v2, idx2, job)) = rx.try_recv() {
            busy = false;
            match job {
                Ok(j) => {
                    let t = Instant::now();
                    if let (Job::Cuda(ptx), Engine::Cuda(g)) = (&j, &engine) {
                        if let Err(e) = g.install_ptx_for(&v2, idx2, ptx) {
                            println!("  reload failed: install: {e}");
                            continue;
                        }
                    }
                    match backend.prepare(&RunSpec { module: &v2, func: idx2, cfg }) {
                        Ok(p2) => {
                            let ms = t.elapsed().as_secs_f64() * 1e3;
                            c = c2;
                            v = v2;
                            prepared = p2;
                            bufs = seed_arena(&mut arena, &c, pick_kernel(&c, a).unwrap_or(0), a.lanes, &a.args);
                            version += 1;
                            let what = match &j {
                                Job::Cpu => "cpu".to_string(),
                                Job::Cuda(_) => "ptx installed".to_string(),
                                Job::Vulkan(ms) => format!("pipeline warmed {ms:.1} ms ago"),
                            };
                            println!("  reload -> v{version}: committed in {ms:.2} ms ({what})");
                        }
                        Err(e) => println!("  reload failed: prepare: {e}"),
                    }
                }
                Err(e) => println!("  reload failed: {e}"),
            }
        }

        // ---- start a new compile when the file changes ------------------
        if !busy {
            if let Some(m) = mtime_of(&a.file) {
                if Some(m) != mtime {
                    mtime = Some(m);
                    match compile_file(&a.file).and_then(|c2| {
                        let v2 = verify(&c2)?;
                        let idx2 = pick_kernel(&c2, a)?;
                        Ok((c2, v2, idx2))
                    }) {
                        Ok((c2, v2, idx2)) => {
                            busy = true;
                            let txc = tx.clone();
                            match &engine {
                                Engine::Cuda(_) => {
                                    let v2c = v2.clone();
                                    std::thread::spawn(move || {
                                        let r = hypha_cuda::Gpu::compile_ptx(&v2c, idx2).map(Job::Cuda);
                                        txc.send((c2, v2c, idx2, r)).ok();
                                    });
                                }
                                Engine::Vulkan(vk) => {
                                    let v2c = v2.clone();
                                    let arc = vk.clone();
                                    std::thread::spawn(move || {
                                        let r = (|| {
                                            let src = hypha_vk::codegen_wgsl::emit(&v2c, idx2)?;
                                            let ms = arc.warm(&src)?;
                                            Ok::<Job, String>(Job::Vulkan(ms))
                                        })();
                                        txc.send((c2, v2c, idx2, r)).ok();
                                    });
                                }
                                Engine::Cpu => {
                                    txc.send((c2, v2, idx2, Ok(Job::Cpu))).ok();
                                }
                            }
                            println!("  changed: compiling in the background (frames keep running)");
                        }
                        Err(e) => println!("  reload failed: {e}"),
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    let _ = (&v, &arena);
    println!("done: {frames} frames, {:.3} ms/frame average", total_ms / frames.max(1) as f64);
    dump_arena(a, &arena);
    save_arena(a, &arena)?;
    Ok(())
}


// ---- window mode: GPU computes, host rasterises, GDI shows -----------------

fn make_base(w: usize, h: usize) -> Vec<f32> {
    let mut b = vec![0.0f32; w * h * 3];
    for y in 0..h {
        let t = y as f32 / (h - 1).max(1) as f32;
        let r = (4.0 + 5.0 * t) / 255.0;
        let g = (6.0 + 10.0 * t) / 255.0;
        let bl = (16.0 + 18.0 * t) / 255.0;
        for x in 0..w {
            let i = (y * w + x) * 3;
            b[i] = r;
            b[i + 1] = g;
            b[i + 2] = bl;
        }
    }
    b
}

fn render_particles(arena: &[u8], off: usize, n: usize, w: usize, h: usize, accum: &mut [f32], base: &[f32], frame: u32) {
    let fade = if frame == 0 { 0.0 } else { 0.90 };
    for i in 0..accum.len() {
        let v = accum[i] * fade;
        accum[i] = if v > base[i] { v } else { base[i] };
    }
    for k in 0..n {
        let at = off + k * 16;
        if at + 16 > arena.len() {
            break;
        }
        let px = f32_at(arena, at);
        let py = f32_at(arena, at + 4);
        let vx = f32_at(arena, at + 8);
        let vy = f32_at(arena, at + 12);
        let speed = (vx * vx + vy * vy).sqrt();
        let t = (speed * 12.0).min(1.0);
        let (cr, cg, cb) = if t < 0.5 {
            let u = t * 2.0;
            (0.10 + 0.25 * u, 0.45 + 0.45 * u, 1.0)
        } else {
            let u = (t - 0.5) * 2.0;
            (0.35 + 0.65 * u, 0.90, 1.0 - 0.30 * u)
        };
        let cx = (px * (w - 1) as f32).clamp(0.0, (w - 1) as f32) as isize;
        let cy = (py * (h - 1) as f32).clamp(0.0, (h - 1) as f32) as isize;
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let x = cx + dx;
                let y = cy + dy;
                if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
                    continue;
                }
                let r2 = (dx * dx + dy * dy) as f32;
                let wgt = (-r2 * 0.85).exp() * 0.09;
                let i = ((y as usize) * w + x as usize) * 3;
                accum[i] += cr * wgt;
                accum[i + 1] += cg * wgt;
                accum[i + 2] += cb * wgt;
            }
        }
    }
}

fn tonemap(accum: &[f32], fb: &mut [u8]) {
    for i in 0..accum.len() {
        let v = 1.0 - (-accum[i] * 1.6).exp();
        fb[i] = (v * 255.0).clamp(0.0, 255.0) as u8;
    }
}

#[cfg(windows)]
fn cmd_window(a: &Args) -> Result<(), String> {
    let c = compile_file(&a.file)?;
    let v = verify(&c)?;
    let idx = pick_kernel(&c, a)?;
    let (backend, engine) = open_backend(&a.backend)?;
    let caps = backend.caps();
    let cfg = Config { lanes: a.lanes, ..Default::default() };

    let off = 16usize;
    let mut arena = vec![0u8; off + a.lanes as usize * 16];
    let _bufs = seed_arena(&mut arena, &c, idx, a.lanes, &a.args);
    if a.input.is_some() {
        load_arena(a, &mut arena)?;
    } else {
        let mut seed: u32 = 0x1234_5678;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        for k in 0..a.lanes as usize {
            let at = off + k * 16;
            let ang = rnd() * 6.283_185;
            let sp = 0.10 + 0.12 * rnd();
            arena[at..at + 4].copy_from_slice(&(0.05 + 0.9 * rnd()).to_bits().to_le_bytes());
            arena[at + 4..at + 8].copy_from_slice(&(0.05 + 0.9 * rnd()).to_bits().to_le_bytes());
            arena[at + 8..at + 12].copy_from_slice(&(ang.cos() * sp).to_bits().to_le_bytes());
            arena[at + 12..at + 16].copy_from_slice(&(ang.sin() * sp).to_bits().to_le_bytes());
        }
    }

    let mut prepared = backend.prepare(&RunSpec { module: &v, func: idx, cfg })?;
    let mut c = c;
    let mut v = v;
    let mut idx = idx;
    let mut mtime = mtime_of(&a.file);
    let mut version = 1u32;
    let (tx, rx) = mpsc::channel::<(Compiled, Verified, usize, Result<Job, String>)>();
    let mut busy = false;
    let mut win = window::Window::new(&format!("hypha - {}", a.file.display()), a.width, a.height)?;

    let (w, h) = (a.width, a.height);
    let mut accum = vec![0.0f32; w * h * 3];
    let mut fb = vec![0u8; w * h * 3];
    let base = make_base(w, h);
    let mut frames = 0u64;
    let mut total_ms = 0.0f64;
    let mut since = Instant::now();
    let mut since_frames = 0u64;

    println!("window: {}x{} on {} ({}), {} particles, kernel {}",
        w, h, caps.name, caps.api, a.lanes, c.kernels[idx].name);
    println!("close the window or press ESC to stop");

    loop {
        if !win.pump() {
            break;
        }
        if a.frames > 0 && frames >= a.frames {
            break;
        }
        // ---- commit a finished background compile -----------------------
        if let Ok((c2, v2, idx2, job)) = rx.try_recv() {
            busy = false;
            match job {
                Ok(j) => {
                    let t = Instant::now();
                    if let (Job::Cuda(ptx), Engine::Cuda(g)) = (&j, &engine) {
                        if let Err(e) = g.install_ptx_for(&v2, idx2, ptx) {
                            println!("  reload failed: install: {e}");
                            continue;
                        }
                    }
                    match backend.prepare(&RunSpec { module: &v2, func: idx2, cfg }) {
                        Ok(p2) => {
                            let ms = t.elapsed().as_secs_f64() * 1e3;
                            c = c2;
                            v = v2;
                            idx = idx2;
                            prepared = p2;
                            version += 1;
                            println!("  reload -> v{version}: committed in {ms:.2} ms (particles keep flying)");
                        }
                        Err(e) => println!("  reload failed: prepare: {e}"),
                    }
                }
                Err(e) => println!("  reload failed: {e}"),
            }
        }

        // ---- start a compile when the file changes ----------------------
        if !busy {
            if let Some(m) = mtime_of(&a.file) {
                if Some(m) != mtime {
                    mtime = Some(m);
                    match compile_file(&a.file).and_then(|c2| {
                        let v2 = verify(&c2)?;
                        let idx2 = pick_kernel(&c2, a)?;
                        Ok((c2, v2, idx2))
                    }) {
                        Ok((c2, v2, idx2)) => {
                            busy = true;
                            let txc = tx.clone();
                            match &engine {
                                Engine::Cuda(_) => {
                                    let v2c = v2.clone();
                                    std::thread::spawn(move || {
                                        let r = hypha_cuda::Gpu::compile_ptx(&v2c, idx2).map(Job::Cuda);
                                        txc.send((c2, v2c, idx2, r)).ok();
                                    });
                                }
                                Engine::Vulkan(vk) => {
                                    let v2c = v2.clone();
                                    let arc = vk.clone();
                                    std::thread::spawn(move || {
                                        let r = (|| {
                                            let src = hypha_vk::codegen_wgsl::emit(&v2c, idx2)?;
                                            let ms = arc.warm(&src)?;
                                            Ok::<Job, String>(Job::Vulkan(ms))
                                        })();
                                        txc.send((c2, v2c, idx2, r)).ok();
                                    });
                                }
                                Engine::Cpu => {
                                    txc.send((c2, v2, idx2, Ok(Job::Cpu))).ok();
                                }
                            }
                            println!("  changed: compiling in the background");
                        }
                        Err(e) => println!("  reload failed: {e}"),
                    }
                }
            }
        }

        let t = Instant::now();
        prepared.run(&mut arena)?;
        render_particles(&arena, off, a.lanes as usize, w, h, &mut accum, &base, frames as u32);
        tonemap(&accum, &mut fb);
        win.blit(&fb);
        total_ms += t.elapsed().as_secs_f64() * 1e3;
        frames += 1;
        since_frames += 1;
        if since.elapsed() >= Duration::from_secs(1) {
            println!("  {} frames, {:.1} fps, {:.2} ms/frame",
                frames, since_frames as f64 / since.elapsed().as_secs_f64(), total_ms / frames as f64);
            since = Instant::now();
            since_frames = 0;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    println!("closed after {frames} frames, {:.2} ms/frame average", total_ms / frames.max(1) as f64);
    Ok(())
}

#[cfg(not(windows))]
fn cmd_window(_a: &Args) -> Result<(), String> {
    Err("window mode needs Windows (GDI); use `hypha watch` here".to_string())
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() || raw[0] == "-h" || raw[0] == "--help" {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let cmd = raw[0].clone();
    let args = match parse_args(&raw[1..]) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("hypha: {e}\n\n{}", usage());
            return ExitCode::FAILURE;
        }
    };
    let res = match cmd.as_str() {
        "check" => cmd_check(&args),
        "build" => cmd_build(&args),
        "run" => cmd_run(&args),
        "watch" => cmd_watch(&args),
        #[cfg(windows)]
        "window" => cmd_window(&args),
        other => Err(format!("unknown command {other}\n\n{}", usage())),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hypha: {e}");
            ExitCode::FAILURE
        }
    }
}
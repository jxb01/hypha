//! v0.2 front end: struct fields in buffers, several kernels per module.

use hypha_core::{run, verify_module, Config};
use hypha_lang::build;

fn put(ar: &mut [u8], at: usize, v: u32) {
    ar[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn getf(ar: &[u8], at: usize) -> f32 {
    f32::from_bits(u32::from_le_bytes([ar[at], ar[at + 1], ar[at + 2], ar[at + 3]]))
}

const ADD: &str = "
kernel add(a: buf<f32>, b: buf<f32>, n: i32) {
  var i = lane_id();
  if i >= n { return; }
  a[i] = a[i] + b[i];
}
";

#[test]
fn scalar_buffers() {
    let c = build(ADD).expect("compile");
    let v = verify_module(c.module.clone(), 0).expect("verify");
    let n = 8u32;
    let (a_off, b_off) = (16u32, 16 + n * 4);
    let mut arena = vec![0u8; 256];
    put(&mut arena, 0, a_off);
    put(&mut arena, 4, b_off);
    put(&mut arena, 8, n);
    for i in 0..n as usize {
        put(&mut arena, a_off as usize + i * 4, (10.0 + i as f32).to_bits());
        put(&mut arena, b_off as usize + i * 4, (100.0 + i as f32).to_bits());
    }
    let cfg = Config { lanes: n, ..Default::default() };
    let r = run(&v, 0, &cfg, &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));
    for i in 0..n as usize {
        assert_eq!(getf(&arena, a_off as usize + i * 4), (10.0 + i as f32) + (100.0 + i as f32));
    }
}

const PARTICLE: &str = "
type Particle = { pos: f32, vel: f32 }

kernel step(p: buf<Particle>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var pos = p[i].pos;
  var vel = p[i].vel;
  p[i].pos = pos + vel * dt;
  p[i].vel = vel * 0.5;
}
";

#[test]
fn struct_fields_in_buffer() {
    let c = build(PARTICLE).expect("compile");
    let v = verify_module(c.module.clone(), 0).expect("verify");
    let n = 16u32;
    let p_off = 16u32;
    let stride = 8; // two f32 fields
    let mut arena = vec![0u8; 512];
    put(&mut arena, 0, p_off);
    put(&mut arena, 4, n);
    put(&mut arena, 8, 0.5f32.to_bits());
    for i in 0..n as usize {
        let at = p_off as usize + i * stride;
        put(&mut arena, at, (i as f32).to_bits()); // pos
        put(&mut arena, at + 4, 2.0f32.to_bits()); // vel
    }
    let cfg = Config { lanes: n, ..Default::default() };
    let r = run(&v, 0, &cfg, &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));
    for i in 0..n as usize {
        let at = p_off as usize + i * stride;
        assert!((getf(&arena, at) - (i as f32 + 1.0)).abs() < 1e-6, "pos lane {i}");
        assert!((getf(&arena, at + 4) - 1.0).abs() < 1e-6, "vel lane {i}");
    }
}

const TWO_KERNELS: &str = "
kernel inc(a: buf<f32>, n: i32) {
  var i = lane_id();
  if i >= n { return; }
  a[i] = a[i] + 1.0;
}

kernel triple(a: buf<f32>, n: i32) {
  var i = lane_id();
  if i >= n { return; }
  a[i] = a[i] * 3.0;
}
";

#[test]
fn several_kernels_in_one_module() {
    let c = build(TWO_KERNELS).expect("compile");
    assert_eq!(c.kernels.len(), 2);
    assert_eq!(c.kernels[0].name, "inc");
    assert_eq!(c.kernels[1].name, "triple");
    assert_eq!(c.kernel("triple"), Some(1));

    let v = verify_module(c.module.clone(), 0).expect("verify");
    let n = 8u32;
    let a_off = 16u32;
    let mut arena = vec![0u8; 256];
    put(&mut arena, 0, a_off);
    put(&mut arena, 4, n);
    for i in 0..n as usize {
        put(&mut arena, a_off as usize + i * 4, (i as f32).to_bits());
    }
    let cfg = Config { lanes: n, ..Default::default() };
    // inc, then triple: x -> (x+1)*3
    run(&v, 0, &cfg, &mut arena);
    run(&v, 1, &cfg, &mut arena);
    for i in 0..n as usize {
        assert_eq!(getf(&arena, a_off as usize + i * 4), ((i as f32) + 1.0) * 3.0, "lane {i}");
    }
}

#[test]
fn rejects_bad_programs() {
    assert!(build("kernel k(x: nope) { }").is_err());
    assert!(build("kernel k(x: i32) { y = 1; }").is_err());
    assert!(build("type T = { a: f32 } kernel k(p: buf<T>, n: i32) { p[0].b = 1.0; }").is_err());
    assert!(build("").is_err());
}
#[test]
fn struct_kernel_matches_gpu() {
    let c = build(PARTICLE).expect("compile");
    let v = verify_module(c.module.clone(), 0).expect("verify");
    let gpu = match hypha_cuda::Gpu::new() {
        Ok(g) => g,
        Err(_) => return,
    };
    let n = 128u32;
    let p_off = 16u32;
    let stride = 8usize;
    let mut init = vec![0u8; p_off as usize + n as usize * stride];
    put(&mut init, 0, p_off);
    put(&mut init, 4, n);
    put(&mut init, 8, (1.0f32 / 60.0).to_bits());
    for i in 0..n as usize {
        let at = p_off as usize + i * stride;
        put(&mut init, at, (i as f32).to_bits());
        put(&mut init, at + 4, 2.0f32.to_bits());
    }
    let cfg = Config { lanes: n, ..Default::default() };
    let mut a_cpu = init.clone();
    let mut a_gpu = init.clone();
    run(&v, 0, &cfg, &mut a_cpu);
    gpu.run_jit(&v, 0, &cfg, &mut a_gpu).expect("gpu run");
    assert_eq!(a_cpu, a_gpu, "struct kernel must match between CPU and CUDA");
}
// ---- cross-lane builtins -------------------------------------------------

const COMPACT_SRC: &str = "
type S = { v: f32 }

kernel compact_even(src: buf<S>, dst: buf<S>, n: i32) {
  var i = lane_id();
  var idx = compact(i % 2 == 0);
  if i % 2 == 0 {
    dst[idx].v = src[i].v;
  }
}
";

#[test]
fn language_can_express_stream_compaction() {
    use hypha_core::vm_simt::run_simt;
    use hypha_core::{verify_module_flags, FLAG_CROSS_LANE};

    let c = build(COMPACT_SRC).expect("compile");
    let v = verify_module_flags(c.module.clone(), 0, FLAG_CROSS_LANE).expect("verify");

    let n = 32u32;
    let src_off = 16u32;
    let dst_off = src_off + n * 4;
    let mut arena = vec![0u8; 512];
    put(&mut arena, 0, src_off);
    put(&mut arena, 4, dst_off);
    put(&mut arena, 8, n);
    for i in 0..n as usize {
        put(&mut arena, src_off as usize + i * 4, ((i * 10) as f32).to_bits());
    }

    let cfg = hypha_core::Config { lanes: n, groups: 1, group_size: 32, step_limit: 1_000_000 };
    let r = run_simt(&v, 0, &cfg, &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()), "no traps: {:?}", r.lanes[0].trap);

    // lanes 0,2,4,..30 wrote to dst[0..16] with their even index
    for k in 0..(n as usize / 2) {
        let want = ((2 * k) * 10) as f32;
        let got = getf(&arena, dst_off as usize + k * 4);
        assert_eq!(got, want, "compacted slot {k}");
    }
    // the tail is untouched
    for k in (n as usize / 2)..(n as usize) {
        assert_eq!(getf(&arena, dst_off as usize + k * 4), 0.0, "tail slot {k}");
    }
}
// ---- user functions ------------------------------------------------------

const WITH_FUNCTIONS: &str = "
fn square(x: f32) -> f32 {
  return x * x;
}

fn dist2(a: f32, b: f32) -> f32 {
  var d = a - b;
  return square(d);
}

kernel step(p: buf<f32>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var d = dist2(p[i], 10.0);
  p[i] = d + dt;
}
";

#[test]
fn functions_are_inlined() {
    let c = build(WITH_FUNCTIONS).expect("compile with functions");
    assert_eq!(c.kernels.len(), 1);
    let v = verify_module(c.module.clone(), 0).expect("verify");

    let n = 8u32;
    let p_off = 16u32;
    let mut arena = vec![0u8; 256];
    put(&mut arena, 0, p_off);
    put(&mut arena, 4, n);
    put(&mut arena, 8, 0.5f32.to_bits());
    for i in 0..n as usize {
        put(&mut arena, p_off as usize + i * 4, (i as f32).to_bits());
    }
    let cfg = Config { lanes: n, ..Default::default() };
    let r = run(&v, 0, &cfg, &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));

    for i in 0..n as usize {
        let d = i as f32 - 10.0;
        let want = d * d + 0.5;
        let got = getf(&arena, p_off as usize + i * 4);
        assert!((got - want).abs() < 1e-4, "lane {i}: {got} vs {want}");
    }
}

#[test]
fn recursion_and_early_return_are_rejected() {
    let rec = "fn f(x: f32) -> f32 { return f(x); } kernel k(p: buf<f32>, n: i32) { var y = f(1.0); }";
    assert!(build(rec).is_err());

    let early = "fn g(x: f32) -> f32 { if x < 0.0 { return 0.0; } return x; } kernel k(p: buf<f32>, n: i32) { var y = g(1.0); }";
    assert!(build(early).is_err());
}
// ---- assert --------------------------------------------------------------

const WITH_ASSERT: &str = "
kernel k(a: buf<f32>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  assert(a[i] < 100.0);
  a[i] = a[i] + 1.0;
}
";

#[test]
fn assert_traps_when_false() {
    let c = build(WITH_ASSERT).expect("compile");
    let v = verify_module(c.module.clone(), 0).expect("verify");
    let n = 8u32;
    let off = 16u32;
    let mut arena = vec![0u8; 256];
    put(&mut arena, 0, off);
    put(&mut arena, 4, n);
    put(&mut arena, 8, 0.0f32.to_bits());
    for i in 0..n as usize {
        let val = if i == 3 { 500.0f32 } else { i as f32 };
        put(&mut arena, off as usize + i * 4, val.to_bits());
    }
    let cfg = Config { lanes: n, ..Default::default() };
    let r = run(&v, 0, &cfg, &mut arena);
    for (i, l) in r.lanes.iter().enumerate() {
        if i == 3 {
            assert_eq!(l.trap, Some(hypha_core::Error::Trap(7)), "lane 3 should trap");
        } else {
            assert!(l.trap.is_none(), "lane {i} should pass");
            assert_eq!(getf(&arena, off as usize + i * 4), i as f32 + 1.0);
        }
    }
}
// ---- local struct variables ---------------------------------------------

const STRUCT_LOCAL: &str = "
type P = { pos: f32, vel: f32 }

kernel step(src: buf<P>, dst: buf<P>, n: i32, dt: f32) {
  var i = lane_id();
  if i >= n { return; }
  var p = src[i];
  p.pos = p.pos + p.vel * dt;
  dst[i] = p;
}
";

#[test]
fn local_struct_variables() {
    let c = build(STRUCT_LOCAL).expect("compile");
    let v = verify_module(c.module.clone(), 0).expect("verify");
    let n = 8u32;
    let src_off = 16u32;
    let dst_off = src_off + n * 8;
    let mut arena = vec![0u8; 512];
    put(&mut arena, 0, src_off);
    put(&mut arena, 4, dst_off);
    put(&mut arena, 8, n);
    put(&mut arena, 12, 0.5f32.to_bits());
    for i in 0..n as usize {
        let at = src_off as usize + i * 8;
        put(&mut arena, at, (i as f32).to_bits());
        put(&mut arena, at + 4, 2.0f32.to_bits());
    }
    let cfg = Config { lanes: n, ..Default::default() };
    let r = run(&v, 0, &cfg, &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));
    for i in 0..n as usize {
        let at = dst_off as usize + i * 8;
        assert!((getf(&arena, at) - (i as f32 + 1.0)).abs() < 1e-6, "pos lane {i}");
        assert!((getf(&arena, at + 4) - 2.0).abs() < 1e-6, "vel lane {i}");
    }
}
const STRUCT_COPY: &str = "
type P = { pos: f32, vel: f32 }

kernel k(src: buf<P>, dst: buf<P>, n: i32, dt: f32) {
  var i = lane_id();
  var p = src[i];
  var q = p;
  q.pos = q.pos + 10.0;
  dst[i] = q;
}
";

#[test]
fn struct_variables_can_be_copied_and_assigned() {
    let c = build(STRUCT_COPY).expect("compile");
    let v = verify_module(c.module.clone(), 0).expect("verify");
    let n = 4u32;
    let src_off = 16u32;
    let dst_off = src_off + n * 8;
    let mut arena = vec![0u8; 256];
    put(&mut arena, 0, src_off);
    put(&mut arena, 4, dst_off);
    put(&mut arena, 8, n);
    put(&mut arena, 12, 0.0f32.to_bits());
    for i in 0..n as usize {
        let at = src_off as usize + i * 8;
        put(&mut arena, at, (i as f32).to_bits());
        put(&mut arena, at + 4, 5.0f32.to_bits());
    }
    let cfg = Config { lanes: n, ..Default::default() };
    let r = run(&v, 0, &cfg, &mut arena);
    assert!(r.lanes.iter().all(|l| l.trap.is_none()));
    for i in 0..n as usize {
        let at = dst_off as usize + i * 8;
        assert!((getf(&arena, at) - (i as f32 + 10.0)).abs() < 1e-6, "pos lane {i}");
        assert!((getf(&arena, at + 4) - 5.0).abs() < 1e-6, "vel lane {i}");
    }
}

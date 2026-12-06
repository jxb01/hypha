//! C ABI. The only surface any host language is allowed to see.
//! Rules: every struct starts with a size field, every function returns an int
//! code, no Rust types cross the boundary.

use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use hypha_core::backend::{Backend, Prepared, RunSpec};
use hypha_core::{verify, Config, Verified};

pub const HY_OK: i32 = 0;
pub const HY_E_ARG: i32 = -1;
pub const HY_E_VERIFY: i32 = -2;
pub const HY_E_TRAP: i32 = -3;
pub const HY_E_PANIC: i32 = -4;

#[repr(C)]
pub struct HyConfig {
    pub size: u32,
    pub arena_bytes: u32,
    pub lanes: u32,
    pub groups: u32,
    pub group_size: u32,
    pub step_limit: u64,
}

#[repr(C)]
pub struct HyRuntime {
    cfg: Config,
    backend: Box<dyn Backend>,
    error: Option<CString>,
}

#[repr(C)]
pub struct HyModule {
    verified: Verified,
    // one prepared object per function, so any kernel index can be launched
    prepared: Vec<Box<dyn Prepared>>,
}

#[repr(C)]
pub struct HyResult {
    pub size: u32,
    pub total_instrs: u64,
    pub traps: u32,
    pub ret0: u32,
    pub log_len: u32,
}

fn set_err(rt: &mut HyRuntime, code: i32, msg: &str) -> i32 {
    rt.error = CString::new(msg).ok();
    code
}

#[no_mangle]
pub extern "C" fn hy_version() -> u32 {
    1 << 16
}

#[no_mangle]
pub extern "C" fn hy_create(cfg: *const HyConfig) -> *mut HyRuntime {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut c = Config::default();
        if !cfg.is_null() {
            let c0 = unsafe { &*cfg };
            if c0.size as usize >= std::mem::size_of::<HyConfig>() {
                c.lanes = c0.lanes.max(1);
                c.groups = c0.groups.max(1);
                c.group_size = if c0.group_size == 0 { 256 } else { c0.group_size };
                c.step_limit = if c0.step_limit == 0 { 10_000_000 } else { c0.step_limit };
            }
        }
        Box::into_raw(Box::new(HyRuntime { cfg: c, backend: Box::new(hypha_core::Cpu::new()), error: None }))
    }));
    r.unwrap_or(ptr::null_mut())
}

/// kind: 0 = cpu, 1 = cuda, 2 = vulkan. Falls back to cpu if the backend is
/// unavailable, so a Python host can ask for "cuda" and still run anywhere.
fn make_backend(kind: u32) -> Box<dyn Backend> {
    match kind {
        1 => match hypha_cuda::Cuda::open() {
            Ok(c) => Box::new(c),
            Err(_) => Box::new(hypha_core::Cpu::new()),
        },
        // 3 = CUDA on the device primary context: required for zero-copy with
        // tensors allocated by another library (see hy_launch_resident).
        3 => match hypha_cuda::Cuda::open_shared() {
            Ok(c) => Box::new(c),
            Err(_) => Box::new(hypha_core::Cpu::new()),
        },
        2 => {
            let dev = hypha_vk::enumerate().ok().and_then(|g| g.into_iter().find(|d| d.compute_queue));
            match dev.and_then(|d| hypha_vk::Vulkan::open(d.index).ok()) {
                Some(v) => Box::new(v),
                None => Box::new(hypha_core::Cpu::new()),
            }
        }
        _ => Box::new(hypha_core::Cpu::new()),
    }
}

#[no_mangle]
pub extern "C" fn hy_create_backend(cfg: *const HyConfig, kind: u32) -> *mut HyRuntime {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut c = Config::default();
        if !cfg.is_null() {
            let c0 = unsafe { &*cfg };
            if c0.size as usize >= std::mem::size_of::<HyConfig>() {
                c.lanes = c0.lanes.max(1);
                c.groups = c0.groups.max(1);
                c.group_size = if c0.group_size == 0 { 256 } else { c0.group_size };
                c.step_limit = if c0.step_limit == 0 { 10_000_000 } else { c0.step_limit };
            }
        }
        let backend = make_backend(kind);
        Box::into_raw(Box::new(HyRuntime { cfg: c, backend, error: None }))
    }));
    r.unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn hy_destroy(rt: *mut HyRuntime) {
    if rt.is_null() { return; }
    unsafe { drop(Box::from_raw(rt)); }
}

#[no_mangle]
pub extern "C" fn hy_load(rt: *mut HyRuntime, bytes: *const u8, len: usize) -> *mut HyModule {
    if rt.is_null() || (bytes.is_null() && len != 0) { return ptr::null_mut(); }
    let rt = unsafe { &mut *rt };
    let data = unsafe { slice::from_raw_parts(bytes, len) };
    let res = catch_unwind(AssertUnwindSafe(|| verify(data, 0)));
    match res {
        Ok(Ok(v)) => {
            let cfg = rt.cfg;
            let mut prepared = Vec::new();
            let mut fail: Option<String> = None;
            for f in 0..v.module.funcs.len() {
                match rt.backend.prepare(&RunSpec { module: &v, func: f, cfg }) {
                    Ok(p) => prepared.push(p),
                    Err(e) => {
                        fail = Some(e);
                        break;
                    }
                }
            }
            match fail {
                Some(e) => {
                    set_err(rt, HY_E_ARG, &format!("prepare: {e}"));
                    ptr::null_mut()
                }
                None => Box::into_raw(Box::new(HyModule { verified: v, prepared })),
            }
        }
        Ok(Err(e)) => { set_err(rt, HY_E_VERIFY, &format!("{e} (code {})", e.code())); ptr::null_mut() }
        Err(_) => { set_err(rt, HY_E_PANIC, "panic inside verifier"); ptr::null_mut() }
    }
}

#[no_mangle]
pub extern "C" fn hy_unload(m: *mut HyModule) {
    if m.is_null() { return; }
    unsafe { drop(Box::from_raw(m)); }
}

#[no_mangle]
pub extern "C" fn hy_launch(
    rt: *mut HyRuntime,
    m: *mut HyModule,
    func: u32,
    arena: *mut u8,
    arena_len: usize,
) -> *mut HyResult {
    if rt.is_null() || m.is_null() || (arena.is_null() && arena_len != 0) { return ptr::null_mut(); }
    let rt = unsafe { &mut *rt };
    let m = unsafe { &mut *m };
    let buf = unsafe { slice::from_raw_parts_mut(arena, arena_len) };
    let idx = func as usize;
    if idx >= m.prepared.len() {
        set_err(rt, HY_E_ARG, "no such function in this module");
        return ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| m.prepared[idx].run(buf)));
    match res {
        Ok(Ok(r)) => {
            let traps = r.lanes.iter().filter(|l| l.trap.is_some()).count() as u32;
            let ret0 = r.lanes.first().map(|l| l.ret).unwrap_or(0);
            Box::into_raw(Box::new(HyResult {
                size: std::mem::size_of::<HyResult>() as u32,
                total_instrs: r.total_instrs,
                traps,
                ret0,
                log_len: r.log.len() as u32,
            }))
        }
        Err(_) => { set_err(rt, HY_E_PANIC, "panic inside backend"); ptr::null_mut() }
        Ok(Err(e)) => { set_err(rt, HY_E_ARG, &format!("run: {e}")); ptr::null_mut() }
    }
}

/// Like hy_launch, but runs the kernel reps times in one submit. One arena
/// upload and one readback for the whole batch: this is what makes stepping a
/// simulation from a host language cheap.
#[no_mangle]
pub extern "C" fn hy_launch_batch(
    rt: *mut HyRuntime,
    m: *mut HyModule,
    func: u32,
    arena: *mut u8,
    arena_len: usize,
    reps: u32,
) -> *mut HyResult {
    if rt.is_null() || m.is_null() || (arena.is_null() && arena_len != 0) { return ptr::null_mut(); }
    let rt = unsafe { &mut *rt };
    let m = unsafe { &mut *m };
    let buf = unsafe { slice::from_raw_parts_mut(arena, arena_len) };
    let idx = func as usize;
    if idx >= m.prepared.len() {
        set_err(rt, HY_E_ARG, "no such function in this module");
        return ptr::null_mut();
    }
    let reps = reps.max(1);
    let res = catch_unwind(AssertUnwindSafe(|| m.prepared[idx].run_batch(buf, reps)));
    match res {
        Ok(Ok(r)) => {
            let traps = r.lanes.iter().filter(|l| l.trap.is_some()).count() as u32;
            let ret0 = r.lanes.first().map(|l| l.ret).unwrap_or(0);
            Box::into_raw(Box::new(HyResult {
                size: std::mem::size_of::<HyResult>() as u32,
                total_instrs: r.total_instrs,
                traps,
                ret0,
                log_len: r.log.len() as u32,
            }))
        }
        Err(_) => { set_err(rt, HY_E_PANIC, "panic inside backend"); ptr::null_mut() }
        Ok(Err(e)) => { set_err(rt, HY_E_ARG, &format!("run_batch: {e}")); ptr::null_mut() }
    }
}

/// Run a plan of kernels: plan is pairs of (function index, repeats), executed
/// in order, for the given number of steps, with one arena upload and one
/// readback for the whole thing.
#[no_mangle]
pub extern "C" fn hy_launch_pipeline(
    rt: *mut HyRuntime,
    m: *mut HyModule,
    plan: *const u32,
    plan_len: u32,
    arena: *mut u8,
    arena_len: usize,
    steps: u32,
) -> *mut HyResult {
    if rt.is_null() || m.is_null() || (arena.is_null() && arena_len != 0) || plan.is_null() {
        return ptr::null_mut();
    }
    let rt = unsafe { &mut *rt };
    let m = unsafe { &mut *m };
    let pairs = unsafe { slice::from_raw_parts(plan, plan_len as usize * 2) };
    let mut parsed: Vec<(usize, u32)> = Vec::with_capacity(plan_len as usize);
    for c in pairs.chunks(2) {
        parsed.push((c[0] as usize, c[1].max(1)));
    }
    let buf = unsafe { slice::from_raw_parts_mut(arena, arena_len) };
    let res = catch_unwind(AssertUnwindSafe(|| {
        rt.backend.run_pipeline(&m.verified, rt.cfg, buf, steps, &parsed)
    }));
    match res {
        Ok(Ok(r)) => {
            let traps = r.lanes.iter().filter(|l| l.trap.is_some()).count() as u32;
            let ret0 = r.lanes.first().map(|l| l.ret).unwrap_or(0);
            Box::into_raw(Box::new(HyResult {
                size: std::mem::size_of::<HyResult>() as u32,
                total_instrs: r.total_instrs,
                traps,
                ret0,
                log_len: r.log.len() as u32,
            }))
        }
        Err(_) => { set_err(rt, HY_E_PANIC, "panic inside backend"); ptr::null_mut() }
        Ok(Err(e)) => { set_err(rt, HY_E_ARG, &format!("run_pipeline: {e}")); ptr::null_mut() }
    }
}

/// Run a plan against an arena that already lives in device memory.
/// No arena copy happens: only the small per-lane result arrays come back.
#[no_mangle]
pub extern "C" fn hy_launch_resident(
    rt: *mut HyRuntime,
    m: *mut HyModule,
    plan: *const u32,
    plan_len: u32,
    dev_ptr: u64,
    arena_len: usize,
    steps: u32,
) -> *mut HyResult {
    if rt.is_null() || m.is_null() || plan.is_null() || dev_ptr == 0 {
        return ptr::null_mut();
    }
    let rt = unsafe { &mut *rt };
    let m = unsafe { &mut *m };
    let pairs = unsafe { slice::from_raw_parts(plan, plan_len as usize * 2) };
    let mut parsed: Vec<(usize, u32)> = Vec::with_capacity(plan_len as usize);
    for c in pairs.chunks(2) {
        parsed.push((c[0] as usize, c[1].max(1)));
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        rt.backend.run_resident(&m.verified, rt.cfg, dev_ptr, arena_len, steps, &parsed)
    }));
    match res {
        Ok(Ok(r)) => {
            let traps = r.lanes.iter().filter(|l| l.trap.is_some()).count() as u32;
            let ret0 = r.lanes.first().map(|l| l.ret).unwrap_or(0);
            Box::into_raw(Box::new(HyResult {
                size: std::mem::size_of::<HyResult>() as u32,
                total_instrs: r.total_instrs,
                traps,
                ret0,
                log_len: r.log.len() as u32,
            }))
        }
        Err(_) => { set_err(rt, HY_E_PANIC, "panic inside backend"); ptr::null_mut() }
        Ok(Err(e)) => { set_err(rt, HY_E_ARG, &format!("run_resident: {e}")); ptr::null_mut() }
    }
}

#[no_mangle]
pub extern "C" fn hy_result_free(r: *mut HyResult) {
    if r.is_null() { return; }
    unsafe { drop(Box::from_raw(r)); }
}

#[no_mangle]
pub extern "C" fn hy_last_error(rt: *const HyRuntime) -> *const c_char {
    if rt.is_null() { return ptr::null(); }
    match unsafe { &*rt }.error {
        Some(ref c) => c.as_ptr(),
        None => ptr::null(),
    }
}

#[no_mangle]
pub extern "C" fn hy_run_once(
    bytes: *const u8,
    len: usize,
    func: u32,
    lanes: u32,
    arena: *mut u8,
    arena_len: usize,
    out_instrs: *mut u64,
) -> i32 {
    let cfg = HyConfig {
        size: std::mem::size_of::<HyConfig>() as u32,
        arena_bytes: arena_len as u32,
        lanes,
        groups: 1,
        group_size: 256,
        step_limit: 10_000_000,
    };
    let rt = hy_create(&cfg);
    if rt.is_null() { return HY_E_PANIC; }
    let m = hy_load(rt, bytes, len);
    if m.is_null() { hy_destroy(rt); return HY_E_VERIFY; }
    let r = hy_launch(rt, m, func, arena, arena_len);
    let code = if r.is_null() {
        HY_E_TRAP
    } else {
        unsafe { *out_instrs = (*r).total_instrs; }
        hy_result_free(r);
        HY_OK
    };
    hy_unload(m);
    hy_destroy(rt);
    code
}
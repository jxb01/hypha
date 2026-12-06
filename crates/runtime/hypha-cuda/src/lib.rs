//! CUDA backend: loads the cubin built from src/vm.cu and launches it.
//!
//! The driver API is resolved at runtime from nvcuda.dll with GetProcAddress.
//! CUDA 13 no longer ships nvcuda.lib, and runtime binding also means a missing
//! driver is a clean error instead of a link failure.

pub mod codegen;
pub mod dylib;
pub mod nvrtc;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::OnceLock;

use hypha_core::{Config, Error, RunResult, Verified};

/// Where the CUDA driver library lives on each platform.
const NCUDA_NAMES: &[&str] = &["nvcuda.dll", "libcuda.so.1", "libcuda.so"];

const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vm.cubin"));
/// Portable fallback: PTX compiled once and checked in, so a machine without
/// nvcc (Linux, a stock driver-only box) can still load the interpreter.
const VM_PTX: &[u8] = include_bytes!("vm.ptx");

type CuInit = unsafe extern "system" fn(u32) -> i32;
type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type CuCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type CuModuleLoadData = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFunction = unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
type CuMemFree = unsafe extern "system" fn(u64) -> i32;
type CuMemcpyHtoD = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
type CuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
type CuLaunchKernel = unsafe extern "system" fn(
    *mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut c_void,
) -> i32;
type CuCtxSynchronize = unsafe extern "system" fn() -> i32;
type CuDevicePrimaryCtxRetain = unsafe extern "system" fn(*mut *mut c_void, i32) -> i32;
type CuDeviceGetAttribute = unsafe extern "system" fn(*mut i32, u32, i32) -> i32;
type CuCtxSetCurrent = unsafe extern "system" fn(*mut c_void) -> i32;
type CuGetErrorName = unsafe extern "system" fn(i32, *mut *const c_char) -> i32;

#[allow(dead_code)]
struct Api {
    _lib: dylib::Lib,
    init: CuInit,
    device_get: CuDeviceGet,
    device_get_attribute: CuDeviceGetAttribute,
    ctx_create: CuCtxCreate,
    ctx_destroy: CuCtxDestroy,
    ctx_primary_retain: CuDevicePrimaryCtxRetain,
    ctx_set_current: CuCtxSetCurrent,
    module_load: CuModuleLoadData,
    module_get_function: CuModuleGetFunction,
    mem_alloc: CuMemAlloc,
    mem_free: CuMemFree,
    htod: CuMemcpyHtoD,
    dtoh: CuMemcpyDtoH,
    launch: CuLaunchKernel,
    sync: CuCtxSynchronize,
    error_name: CuGetErrorName,
}

unsafe fn sym<T: Copy>(lib: &dylib::Lib, name: &str) -> Result<T, String> {
    match lib.sym(name) {
        Some(p) => Ok(std::mem::transmute_copy(&p)),
        None => Err(format!("the CUDA driver is missing symbol {name}")),
    }
}

impl Api {
    fn load() -> Result<Api, String> {
        unsafe {
            let lib = dylib::Lib::open(NCUDA_NAMES)
                .ok_or("no CUDA driver (nvcuda.dll / libcuda.so.1)")?;
            Ok(Api {
                init: sym(&lib, "cuInit")?,
                device_get: sym(&lib, "cuDeviceGet")?,
                device_get_attribute: sym(&lib, "cuDeviceGetAttribute")?,
                ctx_create: sym(&lib, "cuCtxCreate_v2")?,
                ctx_destroy: sym(&lib, "cuCtxDestroy_v2")?,
                ctx_primary_retain: sym(&lib, "cuDevicePrimaryCtxRetain")?,
                ctx_set_current: sym(&lib, "cuCtxSetCurrent")?,
                module_load: sym(&lib, "cuModuleLoadData")?,
                module_get_function: sym(&lib, "cuModuleGetFunction")?,
                mem_alloc: sym(&lib, "cuMemAlloc_v2")?,
                mem_free: sym(&lib, "cuMemFree_v2")?,
                htod: sym(&lib, "cuMemcpyHtoD_v2")?,
                dtoh: sym(&lib, "cuMemcpyDtoH_v2")?,
                launch: sym(&lib, "cuLaunchKernel")?,
                sync: sym(&lib, "cuCtxSynchronize")?,
                error_name: sym(&lib, "cuGetErrorName")?,
                _lib: lib,
            })
        }
    }
}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(Api::load).as_ref().map_err(|e| e.clone())
}

fn ck(a: &Api, rc: i32, what: &str) -> Result<(), String> {
    if rc == 0 {
        return Ok(());
    }
    let mut name: *const c_char = ptr::null();
    unsafe { (a.error_name)(rc, &mut name) };
    let s = if name.is_null() {
        format!("rc={rc}")
    } else {
        unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned()
    };
    Err(format!("{what}: {s} ({rc})"))
}

/// "compute_86" for a 8.6 device, "compute_120" for Blackwell.
unsafe fn device_arch(a: &Api, dev: i32) -> Result<String, String> {
    let mut major: i32 = 0;
    let mut minor: i32 = 0;
    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, _MINOR = 76
    ck(a, (a.device_get_attribute)(&mut major, 75, dev), "cuDeviceGetAttribute(major)")?;
    ck(a, (a.device_get_attribute)(&mut minor, 76, dev), "cuDeviceGetAttribute(minor)")?;
    Ok(format!("compute_{major}{minor}"))
}

/// Cross-lane ops need the lockstep kernel (warp-wide syncs). Everything else
/// takes the barrier-free variant, which is 44% faster at low occupancy.
pub fn needs_lockstep(v: &Verified) -> bool {
    v.module.code.iter().any(|w| {
        let o = (w >> 26) as u8;
        o == hypha_core::ir::op::BALLOT || o == hypha_core::ir::op::SCAN || o == hypha_core::ir::op::COMPACT
    })
}

pub struct Gpu {
    ctx: *mut c_void,
    shared_ctx: bool,
    arch: String,
    func: *mut c_void,
    func_fast: *mut c_void,
    jit: RefCell<HashMap<u64, *mut c_void>>,
    res: RefCell<HashMap<u64, Res>>,
    compile_ms: Cell<f64>,
}

unsafe impl Send for Gpu {}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        let a = api()?;
        unsafe {
            ck(a, (a.init)(0), "cuInit")?;
            let mut dev: i32 = 0;
            ck(a, (a.device_get)(&mut dev, 0), "cuDeviceGet")?;
            let mut ctx: *mut c_void = ptr::null_mut();
            ck(a, (a.ctx_create)(&mut ctx, 0, dev), "cuCtxCreate")?;
            Gpu::load_into(ctx, false)
        }
    }

    /// Use the device's PRIMARY context instead of a private one.
    ///
    /// This is what makes zero-copy possible: PyTorch (and every other CUDA
    /// consumer) keeps its memory in the primary context, and a pointer is only
    /// valid inside the context that allocated it. Sharing the context means a
    /// torch tensor's data_ptr() can be handed straight to a kernel.
    ///
    /// The cost is that we now share the device with the host application: its
    /// streams, its allocation failures and ours are the same context.
    pub fn new_shared() -> Result<Gpu, String> {
        let a = api()?;
        unsafe {
            ck(a, (a.init)(0), "cuInit")?;
            let mut dev: i32 = 0;
            ck(a, (a.device_get)(&mut dev, 0), "cuDeviceGet")?;
            let mut ctx: *mut c_void = ptr::null_mut();
            ck(a, (a.ctx_primary_retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            ck(a, (a.ctx_set_current)(ctx), "cuCtxSetCurrent")?;
            Gpu::load_into(ctx, true)
        }
    }

    unsafe fn load_into(ctx: *mut c_void, shared: bool) -> Result<Gpu, String> {
        let a = api()?;
        let mut dev: i32 = 0;
        ck(a, (a.device_get)(&mut dev, 0), "cuDeviceGet")?;
        let arch = device_arch(a, dev)?;
        let mut module: *mut c_void = ptr::null_mut();
        if CUBIN.is_empty() {
            // Built without nvcc: prefer the checked-in portable PTX, fall back
            // to compiling vm.cu at startup with NVRTC.
            // PTX is text: the driver reads it until a NUL, so the image has to be
            // zero-terminated. A cubin is binary and does not need this.
            let mut image: Vec<u8> = if !VM_PTX.is_empty() {
                VM_PTX.to_vec()
            } else {
                crate::nvrtc::compile(include_str!("vm.cu"), &arch)?.into_bytes()
            };
            image.push(0);
            ck(
                a,
                (a.module_load)(&mut module, image.as_ptr() as *const c_void),
                "cuModuleLoadData(vm.ptx)",
            )?;
        } else {
            ck(a, (a.module_load)(&mut module, CUBIN.as_ptr() as *const c_void), "cuModuleLoadData")?;
        }
        let mut func: *mut c_void = ptr::null_mut();
        ck(
            a,
            (a.module_get_function)(&mut func, module, b"hy_vm_run\0".as_ptr() as *const c_char),
            "cuModuleGetFunction",
        )?;
        let mut func_fast: *mut c_void = ptr::null_mut();
        ck(
            a,
            (a.module_get_function)(&mut func_fast, module, b"hy_vm_run_fast\0".as_ptr() as *const c_char),
            "cuModuleGetFunction(fast)",
        )?;
        Ok(Gpu {
            ctx,
            shared_ctx: shared,
            arch,
            func,
            func_fast,
            jit: RefCell::new(HashMap::new()),
            res: RefCell::new(HashMap::new()),
            compile_ms: Cell::new(0.0),
        })
    }

    /// Make this backend's context current on the calling thread.
    ///
    /// CUDA handles are only valid while their context is current. With both a
    /// private context and the primary context alive in one process (the copy
    /// path and the zero-copy path), the current context can change under us,
    /// so every entry point re-asserts it.
    fn make_current(&self) {
        if let Ok(a) = api() {
            unsafe { (a.ctx_set_current)(self.ctx); }
        }
    }

    pub fn run(&self, v: &Verified, func: usize, cfg: &Config, arena: &mut [u8]) -> Result<RunResult, String> {
        self.make_current();
        let h = if needs_lockstep(v) { self.func } else { self.func_fast };
        self.launch(h, v, func, cfg, arena)
    }

    /// T1: compile the bytecode to CUDA C, JIT it with NVRTC, launch that.
    pub fn run_jit(&self, v: &Verified, func: usize, cfg: &Config, arena: &mut [u8]) -> Result<RunResult, String> {
        self.make_current();
        let f = self.jit_func(v, func)?;
        self.launch(f, v, func, cfg, arena)
    }

    pub fn last_compile_ms(&self) -> f64 {
        self.compile_ms.get()
    }

    /// Compile a kernel to PTX. Pure CPU: NVRTC needs no CUDA context, so this
    /// can run on a background thread while the current frame keeps going.
    pub fn compile_ptx(v: &Verified, func: usize) -> Result<String, String> {
        let src = codegen::emit(v, func)?;
        nvrtc::compile(&src, "compute_120")
    }

    /// Load PTX into this context. Cheap (a module load plus a symbol lookup),
    /// so it belongs on the frame thread, not the compile thread.
    pub fn install_ptx(&self, ptx: &str) -> Result<*mut c_void, String> {
        self.make_current();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in ptx.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        if let Some(f) = self.jit.borrow().get(&h) {
            return Ok(*f);
        }
        let a = api()?;
        unsafe {
            let mut module: *mut c_void = ptr::null_mut();
            let c = CString::new(ptx).map_err(|_| "ptx has NUL".to_string())?;
            ck(a, (a.module_load)(&mut module, c.as_ptr() as *const c_void), "cuModuleLoadData(PTX)")?;
            let mut f: *mut c_void = ptr::null_mut();
            ck(
                a,
                (a.module_get_function)(&mut f, module, b"hy_vm_run\0".as_ptr() as *const c_char),
                "cuModuleGetFunction(jit)",
            )?;
            self.jit.borrow_mut().insert(h, f);
            Ok(f)
        }
    }

    fn module_key(v: &Verified, func: usize) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h ^= func as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        for w in v.module.code.iter().chain(v.module.consts.iter()) {
            h ^= *w as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// Install PTX that was compiled elsewhere and bind it to this module, so
    /// the next run_jit is a cache hit.
    pub fn install_ptx_for(&self, v: &Verified, func: usize, ptx: &str) -> Result<*mut c_void, String> {
        let f = self.install_ptx(ptx)?;
        self.jit.borrow_mut().insert(Self::module_key(v, func), f);
        Ok(f)
    }

    /// Two-phase JIT: compile off-thread, install on the frame thread.
    pub fn jit_func(&self, v: &Verified, func: usize) -> Result<*mut c_void, String> {
        let key = Self::module_key(v, func);
        if let Some(f) = self.jit.borrow().get(&key) {
            return Ok(*f);
        }
        let t0 = std::time::Instant::now();
        let ptx = Self::compile_ptx(v, func)?;
        self.compile_ms.set(t0.elapsed().as_secs_f64() * 1e3);
        let f = self.install_ptx(&ptx)?;
        self.jit.borrow_mut().insert(key, f);
        Ok(f)
    }

    /// L1: one arena upload, N queued launches (no sync between them), one
    /// readback. This is the batching lever: the driver path is paid once,
    /// not once per launch.
    /// Run a pipeline of kernels in one submit: a plan is a list of
    /// (function, repeats), executed in order, for the given number of steps.
    /// One arena upload and one readback cover the whole thing.
    pub fn run_pipeline(
        &self,
        v: &Verified,
        cfg: &Config,
        arena: &mut [u8],
        steps: u32,
        plan: &[(usize, u32)],
    ) -> Result<RunResult, String> {
        self.make_current();
        let a = api()?;
        let lanes = cfg.lanes.max(1);
        let key = res_key(v, lanes, arena.len());
        let r = {
            let mut cache = self.res.borrow_mut();
            if let Some(x) = cache.get(&key) {
                *x
            } else {
                let x = unsafe { alloc_res(a, v, lanes, arena.len())? };
                cache.insert(key, x);
                x
            }
        };
        let mut handles: Vec<(*mut c_void, usize, u32)> = Vec::new();
        for (func, reps) in plan {
            if *func >= v.module.funcs.len() {
                return Err(format!("pipeline: no function {func}"));
            }
            handles.push((self.jit_func(v, *func)?, *func, (*reps).max(1)));
        }

        unsafe {
            let zero: u32 = 0;
            ck(a, (a.htod)(r.loglen, &zero as *const u32 as *const c_void, 4), "reset loglen")?;
            ck(a, (a.htod)(r.arena, arena.as_ptr() as *const c_void, arena.len()), "copy arena")?;

            let block = 64u32;
            let grid = (lanes + block - 1) / block;
            for _ in 0..steps.max(1) {
                for (fh, func, reps) in handles.iter() {
                    for _ in 0..*reps {
                        let mut h_code = r.code;
                        let mut h_const = r.cst;
                        let mut h_jump = r.jmp;
                        let mut h_arena = r.arena;
                        let mut h_traps = r.traps;
                        let mut h_rets = r.rets;
                        let mut h_instrs = r.instrs;
                        let mut h_log = r.log;
                        let mut h_loglen = r.loglen;
                        let mut code_len = v.module.code.len() as u32;
                        let mut entry = v.module.funcs[*func].entry;
                        let mut arena_len = arena.len() as u32;
                        let mut lanes_u = lanes;
                        let mut step_limit = cfg.step_limit;
                        let mut deadline: u64 = 2_000_000_000;
                        let mut log_cap = LOG_CAP as u32;
                        let mut params: Vec<*mut c_void> = vec![
                            &mut h_code as *mut u64 as *mut c_void,
                            &mut code_len as *mut u32 as *mut c_void,
                            &mut h_const as *mut u64 as *mut c_void,
                            &mut h_jump as *mut u64 as *mut c_void,
                            &mut entry as *mut u32 as *mut c_void,
                            &mut h_arena as *mut u64 as *mut c_void,
                            &mut arena_len as *mut u32 as *mut c_void,
                            &mut lanes_u as *mut u32 as *mut c_void,
                            &mut step_limit as *mut u64 as *mut c_void,
                            &mut deadline as *mut u64 as *mut c_void,
                            &mut h_traps as *mut u64 as *mut c_void,
                            &mut h_rets as *mut u64 as *mut c_void,
                            &mut h_instrs as *mut u64 as *mut c_void,
                            &mut h_log as *mut u64 as *mut c_void,
                            &mut log_cap as *mut u32 as *mut c_void,
                            &mut h_loglen as *mut u64 as *mut c_void,
                        ];
                        ck(
                            a,
                            (a.launch)(*fh, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()),
                            "cuLaunchKernel(pipeline)",
                        )?;
                    }
                }
            }
            ck(a, (a.sync)(), "cuCtxSynchronize(pipeline)")?;

            ck(a, (a.dtoh)(arena.as_mut_ptr() as *mut c_void, r.arena, arena.len()), "read arena")?;
            let mut traps = vec![0u32; lanes as usize];
            let mut rets = vec![0u32; lanes as usize];
            let mut instrs = vec![0u64; lanes as usize];
            ck(a, (a.dtoh)(traps.as_mut_ptr() as *mut c_void, r.traps, lanes as usize * 4), "read traps")?;
            ck(a, (a.dtoh)(rets.as_mut_ptr() as *mut c_void, r.rets, lanes as usize * 4), "read rets")?;
            ck(a, (a.dtoh)(instrs.as_mut_ptr() as *mut c_void, r.instrs, lanes as usize * 8), "read instrs")?;

            let mut out = RunResult::default();
            for i in 0..lanes as usize {
                out.total_instrs += instrs[i];
                out.lanes.push(hypha_core::LaneOutcome {
                    lane: i as u32,
                    trap: match traps[i] {
                        0 => None,
                        c => Some(Error::Trap(c)),
                    },
                    instrs: instrs[i],
                    ret: rets[i],
                });
            }
            Ok(out)
        }
    }

    /// Run a plan against an arena that already lives in device memory.
    ///
    /// Nothing crosses the bus for the arena: the kernel writes into the caller's
    /// buffer (a torch tensor, typically) and the host only reads back the small
    /// per-lane trap/return arrays. This is the zero-copy path.
    pub fn run_resident(
        &self,
        v: &Verified,
        cfg: &Config,
        arena_ptr: u64,
        arena_len: usize,
        steps: u32,
        plan: &[(usize, u32)],
    ) -> Result<RunResult, String> {
        self.make_current();
        let a = api()?;
        let lanes = cfg.lanes.max(1);
        let key = res_key(v, lanes, arena_len) ^ arena_ptr.rotate_left(17).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let r = {
            let mut cache = self.res.borrow_mut();
            if let Some(x) = cache.get(&key) {
                *x
            } else {
                let x = unsafe { alloc_res_ext(a, v, lanes, arena_ptr, arena_len)? };
                cache.insert(key, x);
                x
            }
        };
        let mut handles: Vec<(*mut c_void, usize, u32)> = Vec::new();
        for (func, reps) in plan {
            if *func >= v.module.funcs.len() {
                return Err(format!("resident: no function {func}"));
            }
            handles.push((self.jit_func(v, *func)?, *func, (*reps).max(1)));
        }
        unsafe {
            let zero: u32 = 0;
            ck(a, (a.htod)(r.loglen, &zero as *const u32 as *const c_void, 4), "reset loglen")?;
            let block = 64u32;
            let grid = (lanes + block - 1) / block;
            for _ in 0..steps.max(1) {
                for (fh, func, reps) in handles.iter() {
                    for _ in 0..*reps {
                        let mut h_code = r.code;
                        let mut h_const = r.cst;
                        let mut h_jump = r.jmp;
                        let mut h_arena = r.arena;
                        let mut h_traps = r.traps;
                        let mut h_rets = r.rets;
                        let mut h_instrs = r.instrs;
                        let mut h_log = r.log;
                        let mut h_loglen = r.loglen;
                        let mut code_len = v.module.code.len() as u32;
                        let mut entry = v.module.funcs[*func].entry;
                        let mut arena_len_u = arena_len as u32;
                        let mut lanes_u = lanes;
                        let mut step_limit = cfg.step_limit;
                        let mut deadline: u64 = 2_000_000_000;
                        let mut log_cap = LOG_CAP as u32;
                        let mut params: Vec<*mut c_void> = vec![
                            &mut h_code as *mut u64 as *mut c_void,
                            &mut code_len as *mut u32 as *mut c_void,
                            &mut h_const as *mut u64 as *mut c_void,
                            &mut h_jump as *mut u64 as *mut c_void,
                            &mut entry as *mut u32 as *mut c_void,
                            &mut h_arena as *mut u64 as *mut c_void,
                            &mut arena_len_u as *mut u32 as *mut c_void,
                            &mut lanes_u as *mut u32 as *mut c_void,
                            &mut step_limit as *mut u64 as *mut c_void,
                            &mut deadline as *mut u64 as *mut c_void,
                            &mut h_traps as *mut u64 as *mut c_void,
                            &mut h_rets as *mut u64 as *mut c_void,
                            &mut h_instrs as *mut u64 as *mut c_void,
                            &mut h_log as *mut u64 as *mut c_void,
                            &mut log_cap as *mut u32 as *mut c_void,
                            &mut h_loglen as *mut u64 as *mut c_void,
                        ];
                        ck(
                            a,
                            (a.launch)(*fh, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()),
                            "cuLaunchKernel(resident)",
                        )?;
                    }
                }
            }
            ck(a, (a.sync)(), "cuCtxSynchronize(resident)")?;
            let mut traps = vec![0u32; lanes as usize];
            let mut rets = vec![0u32; lanes as usize];
            let mut instrs = vec![0u64; lanes as usize];
            ck(a, (a.dtoh)(traps.as_mut_ptr() as *mut c_void, r.traps, lanes as usize * 4), "read traps")?;
            ck(a, (a.dtoh)(rets.as_mut_ptr() as *mut c_void, r.rets, lanes as usize * 4), "read rets")?;
            ck(a, (a.dtoh)(instrs.as_mut_ptr() as *mut c_void, r.instrs, lanes as usize * 8), "read instrs")?;
            let mut out = RunResult::default();
            for i in 0..lanes as usize {
                out.total_instrs += instrs[i];
                out.lanes.push(hypha_core::LaneOutcome {
                    lane: i as u32,
                    trap: match traps[i] {
                        0 => None,
                        c => Some(Error::Trap(c)),
                    },
                    instrs: instrs[i],
                    ret: rets[i],
                });
            }
            Ok(out)
        }
    }

    /// N repeats of one kernel: a one-entry pipeline.
    pub fn run_batch(
        &self,
        v: &Verified,
        func: usize,
        cfg: &Config,
        arena: &mut [u8],
        reps: u32,
    ) -> Result<RunResult, String> {
        self.run_pipeline(v, cfg, arena, 1, &[(func, reps)])
    }

    fn launch(&self, func_handle: *mut c_void, v: &Verified, func: usize, cfg: &Config, arena: &mut [u8]) -> Result<RunResult, String> {
        let a = api()?;
        let lanes = cfg.lanes.max(1);
        let key = res_key(v, lanes, arena.len());
        let r = {
            let mut cache = self.res.borrow_mut();
            if let Some(x) = cache.get(&key) {
                *x
            } else {
                let x = unsafe { alloc_res(a, v, lanes, arena.len())? };
                cache.insert(key, x);
                x
            }
        };

        unsafe {
            let zero: u32 = 0;
            ck(a, (a.htod)(r.loglen, &zero as *const u32 as *const c_void, 4), "reset loglen")?;
            ck(a, (a.htod)(r.arena, arena.as_ptr() as *const c_void, arena.len()), "copy arena")?;

            let mut h_code = r.code;
            let mut h_const = r.cst;
            let mut h_jump = r.jmp;
            let mut h_arena = r.arena;
            let mut h_traps = r.traps;
            let mut h_rets = r.rets;
            let mut h_instrs = r.instrs;
            let mut h_log = r.log;
            let mut h_loglen = r.loglen;
            let mut code_len = v.module.code.len() as u32;
            let mut entry = v.module.funcs[func].entry;
            let mut arena_len = arena.len() as u32;
            let mut lanes_u = lanes;
            let mut step_limit = cfg.step_limit;
            let mut deadline: u64 = 2_000_000_000;
            let mut log_cap = LOG_CAP as u32;

            let mut params: Vec<*mut c_void> = vec![
                &mut h_code as *mut u64 as *mut c_void,
                &mut code_len as *mut u32 as *mut c_void,
                &mut h_const as *mut u64 as *mut c_void,
                &mut h_jump as *mut u64 as *mut c_void,
                &mut entry as *mut u32 as *mut c_void,
                &mut h_arena as *mut u64 as *mut c_void,
                &mut arena_len as *mut u32 as *mut c_void,
                &mut lanes_u as *mut u32 as *mut c_void,
                &mut step_limit as *mut u64 as *mut c_void,
                &mut deadline as *mut u64 as *mut c_void,
                &mut h_traps as *mut u64 as *mut c_void,
                &mut h_rets as *mut u64 as *mut c_void,
                &mut h_instrs as *mut u64 as *mut c_void,
                &mut h_log as *mut u64 as *mut c_void,
                &mut log_cap as *mut u32 as *mut c_void,
                &mut h_loglen as *mut u64 as *mut c_void,
            ];

            let block = 64u32;
            let grid = (lanes + block - 1) / block;
            ck(a, (a.launch)(func_handle, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()), "cuLaunchKernel")?;
            ck(a, (a.sync)(), "cuCtxSynchronize")?;

            let mut traps = vec![0u32; lanes as usize];
            let mut rets = vec![0u32; lanes as usize];
            let mut instrs = vec![0u64; lanes as usize];
            let mut loglen: u32 = 0;
            ck(a, (a.dtoh)(traps.as_mut_ptr() as *mut c_void, r.traps, lanes as usize * 4), "read traps")?;
            ck(a, (a.dtoh)(rets.as_mut_ptr() as *mut c_void, r.rets, lanes as usize * 4), "read rets")?;
            ck(a, (a.dtoh)(instrs.as_mut_ptr() as *mut c_void, r.instrs, lanes as usize * 8), "read instrs")?;
            ck(a, (a.dtoh)(&mut loglen as *mut u32 as *mut c_void, r.loglen, 4), "read loglen")?;
            ck(a, (a.dtoh)(arena.as_mut_ptr() as *mut c_void, r.arena, arena.len()), "read arena")?;

            let mut out = RunResult::default();
            for i in 0..lanes as usize {
                out.total_instrs += instrs[i];
                out.lanes.push(hypha_core::LaneOutcome {
                    lane: i as u32,
                    trap: match traps[i] {
                        0 => None,
                        c => Some(Error::Trap(c)),
                    },
                    instrs: instrs[i],
                    ret: rets[i],
                });
            }
            let n_log = (loglen as usize).min(LOG_CAP);
            if n_log > 0 {
                let mut logbuf = vec![0u32; n_log * 3];
                ck(a, (a.dtoh)(logbuf.as_mut_ptr() as *mut c_void, r.log, n_log * 3 * 4), "read log")?;
                for i in 0..n_log {
                    out.log.push(hypha_core::LogEntry {
                        lane: logbuf[i * 3 + 2],
                        evt: logbuf[i * 3],
                        val: logbuf[i * 3 + 1],
                    });
                }
            }
            Ok(out)
        }
    }
}

const LOG_CAP: usize = 1024;

#[derive(Clone, Copy)]
struct Res {
    code: u64,
    cst: u64,
    jmp: u64,
    arena: u64,
    traps: u64,
    rets: u64,
    instrs: u64,
    log: u64,
    loglen: u64,
}

fn res_key(v: &Verified, lanes: u32, arena_len: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in v.module.code.iter().chain(v.module.consts.iter()) {
        h ^= *w as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^= lanes as u64;
    h = h.wrapping_mul(0x1000_0000_01b3);
    h ^= arena_len as u64;
    h
}

unsafe fn alloc_res(a: &Api, v: &Verified, lanes: u32, arena_len: usize) -> Result<Res, String> {
    let n_code = v.module.code.len();
    let consts: Vec<u32> = if v.module.consts.is_empty() { vec![0] } else { v.module.consts.clone() };
    let mut r = Res { code: 0, cst: 0, jmp: 0, arena: 0, traps: 0, rets: 0, instrs: 0, log: 0, loglen: 0 };
    ck(a, (a.mem_alloc)(&mut r.code, n_code * 4), "alloc code")?;
    ck(a, (a.htod)(r.code, v.module.code.as_ptr() as *const c_void, n_code * 4), "copy code")?;
    ck(a, (a.mem_alloc)(&mut r.cst, consts.len() * 4), "alloc consts")?;
    ck(a, (a.htod)(r.cst, consts.as_ptr() as *const c_void, consts.len() * 4), "copy consts")?;
    ck(a, (a.mem_alloc)(&mut r.jmp, n_code * 4), "alloc jump")?;
    ck(a, (a.htod)(r.jmp, v.jump.as_ptr() as *const c_void, n_code * 4), "copy jump")?;
    ck(a, (a.mem_alloc)(&mut r.arena, arena_len), "alloc arena")?;
    ck(a, (a.mem_alloc)(&mut r.traps, lanes as usize * 4), "alloc traps")?;
    ck(a, (a.mem_alloc)(&mut r.rets, lanes as usize * 4), "alloc rets")?;
    ck(a, (a.mem_alloc)(&mut r.instrs, lanes as usize * 8), "alloc instrs")?;
    ck(a, (a.mem_alloc)(&mut r.log, LOG_CAP * 3 * 4), "alloc log")?;
    ck(a, (a.mem_alloc)(&mut r.loglen, 4), "alloc loglen")?;
    Ok(r)
}
/// Allocate everything a dispatch needs EXCEPT the arena, which is an external
/// device pointer (a torch tensor, a Vulkan-imported allocation, ...).
unsafe fn alloc_res_ext(
    a: &Api,
    v: &Verified,
    lanes: u32,
    arena_ptr: u64,
    _arena_len: usize,
) -> Result<Res, String> {
    let n_code = v.module.code.len();
    let consts: Vec<u32> = if v.module.consts.is_empty() { vec![0] } else { v.module.consts.clone() };
    let mut r = Res { code: 0, cst: 0, jmp: 0, arena: arena_ptr, traps: 0, rets: 0, instrs: 0, log: 0, loglen: 0 };
    ck(a, (a.mem_alloc)(&mut r.code, n_code * 4), "alloc code")?;
    ck(a, (a.htod)(r.code, v.module.code.as_ptr() as *const c_void, n_code * 4), "copy code")?;
    ck(a, (a.mem_alloc)(&mut r.cst, consts.len() * 4), "alloc consts")?;
    ck(a, (a.htod)(r.cst, consts.as_ptr() as *const c_void, consts.len() * 4), "copy consts")?;
    ck(a, (a.mem_alloc)(&mut r.jmp, n_code * 4), "alloc jump")?;
    ck(a, (a.htod)(r.jmp, v.jump.as_ptr() as *const c_void, n_code * 4), "copy jump")?;
    ck(a, (a.mem_alloc)(&mut r.traps, lanes as usize * 4), "alloc traps")?;
    ck(a, (a.mem_alloc)(&mut r.rets, lanes as usize * 4), "alloc rets")?;
    ck(a, (a.mem_alloc)(&mut r.instrs, lanes as usize * 8), "alloc instrs")?;
    ck(a, (a.mem_alloc)(&mut r.log, LOG_CAP * 3 * 4), "alloc log")?;
    ck(a, (a.mem_alloc)(&mut r.loglen, 4), "alloc loglen")?;
    Ok(r)
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if self.shared_ctx {
            return; // the primary context belongs to the process, not to us
        }
        if let Ok(a) = api() {
            unsafe { (a.ctx_destroy)(self.ctx) };
        }
    }
}
// ---------------------------------------------------------------------------
// Backend interface
// ---------------------------------------------------------------------------

use hypha_core::backend::{Backend, Caps, Prepared, RunSpec, Support};
use std::sync::Arc;

pub struct Cuda(pub Arc<Gpu>);

impl Cuda {
    pub fn open_shared() -> Result<Cuda, String> {
        Ok(Cuda(Arc::new(Gpu::new_shared()?)))
    }

    pub fn open() -> Result<Cuda, String> {
        Ok(Cuda(Arc::new(Gpu::new()?)))
    }
}

impl Backend for Cuda {
    fn caps(&self) -> Caps {
        Caps {
            name: "cuda",
            api: "driver API".to_string(),
            oob_trap: Support::No,
            device_dispatch: Support::Yes,
            subgroup_fixed32: true,
            float_strict: true,
            max_workgroup: 1024,
            zero_copy: Support::Partial,
            cross_lane: Support::Yes,
            lockstep: Support::Yes,
        }
    }

    fn run_pipeline(
        &self,
        module: &hypha_core::verify::Verified,
        cfg: hypha_core::Config,
        arena: &mut [u8],
        steps: u32,
        plan: &[(usize, u32)],
    ) -> Result<hypha_core::RunResult, String> {
        self.0.run_pipeline(module, &cfg, arena, steps, plan)
    }

    fn run_resident(
        &self,
        module: &hypha_core::verify::Verified,
        cfg: hypha_core::Config,
        arena_ptr: u64,
        arena_len: usize,
        steps: u32,
        plan: &[(usize, u32)],
    ) -> Result<hypha_core::RunResult, String> {
        self.0.run_resident(module, &cfg, arena_ptr, arena_len, steps, plan)
    }

    fn prepare(&self, spec: &RunSpec) -> Result<Box<dyn Prepared>, String> {
        // Pay the NVRTC compile here, not on the first frame. If the toolkit is
        // missing (a driver-only Linux box, for instance) fall back to the
        // interpreter: same semantics, lower tier. The capability is decided
        // once, here, not on every launch.
        let jit = self.0.run_jit(spec.module, spec.func, &spec.cfg, &mut vec![0u8; 64]).is_ok();
        Ok(Box::new(CudaPrepared {
            gpu: self.0.clone(),
            module: spec.module.clone(),
            func: spec.func,
            cfg: spec.cfg,
            jit,
        }))
    }
}

struct CudaPrepared {
    gpu: Arc<Gpu>,
    module: hypha_core::Verified,
    func: usize,
    cfg: hypha_core::Config,
    /// True when NVRTC compiled the kernel; false means we run the interpreter.
    jit: bool,
}

impl Prepared for CudaPrepared {
    fn run(&mut self, arena: &mut [u8]) -> Result<hypha_core::RunResult, String> {
        if self.jit {
            self.gpu.run_jit(&self.module, self.func, &self.cfg, arena)
        } else {
            self.gpu.run(&self.module, self.func, &self.cfg, arena)
        }
    }

    fn run_batch(&mut self, arena: &mut [u8], reps: u32) -> Result<hypha_core::RunResult, String> {
        if self.jit {
            self.gpu.run_batch(&self.module, self.func, &self.cfg, arena, reps)
        } else {
            let mut out = hypha_core::RunResult::default();
            for _ in 0..reps.max(1) {
                out = self.gpu.run(&self.module, self.func, &self.cfg, arena)?;
            }
            Ok(out)
        }
    }
}
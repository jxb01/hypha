//! Minimal NVRTC binding (runtime compile to PTX). Resolved at runtime, like the
//! driver API, so a missing toolkit is a clean error instead of a link failure.

use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::OnceLock;

use crate::dylib::Lib;

/// Windows keeps the toolkit path (the DLL is not on PATH); Unix uses sonames.
#[cfg(windows)]
const NVRTC_NAMES: &[&str] = &[
    "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2\\bin\\x64\\nvrtc64_130_0.dll",
    "nvrtc64_130_0.dll",
    "nvrtc64_120_0.dll",
];
#[cfg(not(windows))]
const NVRTC_NAMES: &[&str] = &[
    "libnvrtc.so",
    "libnvrtc.so.13",
    "libnvrtc.so.12",
    "libnvrtc.so.11",
];

type CreateProgram = unsafe extern "system" fn(
    *mut *mut c_void, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char,
) -> i32;
type CompileProgram = unsafe extern "system" fn(*mut c_void, i32, *const *const c_char) -> i32;
type GetSize = unsafe extern "system" fn(*mut c_void, *mut usize) -> i32;
type GetBuf = unsafe extern "system" fn(*mut c_void, *mut c_char) -> i32;
type Destroy = unsafe extern "system" fn(*mut *mut c_void) -> i32;

struct Api {
    create: CreateProgram,
    compile: CompileProgram,
    ptx_size: GetSize,
    ptx: GetBuf,
    log_size: GetSize,
    log: GetBuf,
    destroy: Destroy,
}

unsafe fn sym_impl<T: Copy>(lib: &Lib, name: &str) -> Result<T, String> {
    match lib.sym(name) {
        Some(p) => Ok(std::mem::transmute_copy(&p)),
        None => Err(format!("NVRTC is missing symbol {name}")),
    }
}

/// NVRTC loads its builtins from the same directory by name. Loading it by
/// absolute path first means Windows resolves the dependency from the module
/// list instead of failing to find nvrtc-builtins*.dll.
#[cfg(windows)]
unsafe fn preload_builtins() {
    if let Some(dir) = std::path::Path::new(NVRTC_NAMES[0]).parent() {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let n = e.file_name();
                let n = n.to_string_lossy();
                if n.starts_with("nvrtc-builtins64") && n.ends_with(".dll") {
                    let p = e.path();
                    if let Ok(c) = CString::new(p.to_string_lossy().as_bytes()) {
                        crate::dylib::load_raw(c.as_ptr() as *const u8);
                    }
                }
            }
        }
    }
}

fn api() -> Result<&'static Api, String> {
    static A: OnceLock<Result<Api, String>> = OnceLock::new();
    A.get_or_init(|| unsafe {
        #[cfg(windows)]
        preload_builtins();
        let lib = Lib::open(NVRTC_NAMES).ok_or("NVRTC not found (install the CUDA toolkit)")?;
        Ok(Api {
            create: sym_impl(&lib, "nvrtcCreateProgram")?,
            compile: sym_impl(&lib, "nvrtcCompileProgram")?,
            ptx_size: sym_impl(&lib, "nvrtcGetPTXSize")?,
            ptx: sym_impl(&lib, "nvrtcGetPTX")?,
            log_size: sym_impl(&lib, "nvrtcGetProgramLogSize")?,
            log: sym_impl(&lib, "nvrtcGetProgramLog")?,
            destroy: sym_impl(&lib, "nvrtcDestroyProgram")?,
        })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// Compile CUDA C to PTX for the given compute capability.
pub fn compile(src: &str, arch: &str) -> Result<String, String> {
    let a = api()?;
    unsafe {
        let mut prog: *mut c_void = ptr::null_mut();
        let cs = CString::new(src).map_err(|_| "source contains NUL".to_string())?;
        let name = CString::new("hypha.cu").unwrap();
        let rc = (a.create)(&mut prog, cs.as_ptr(), name.as_ptr(), 0, ptr::null(), ptr::null());
        if rc != 0 {
            return Err(format!("nvrtcCreateProgram rc={rc}"));
        }
        let opts = [
            format!("--gpu-architecture={arch}"),
            "--std=c++14".to_string(),
        ];
        let cops: Vec<CString> = opts.iter().map(|o| CString::new(o.as_str()).unwrap()).collect();
        let ptrs: Vec<*const c_char> = cops.iter().map(|c| c.as_ptr()).collect();
        let rc = (a.compile)(prog, ptrs.len() as i32, ptrs.as_ptr());
        if rc != 0 {
            let mut n: usize = 0;
            let msg = if (a.log_size)(prog, &mut n) == 0 && n > 1 {
                let mut buf = vec![0u8; n];
                let _ = (a.log)(prog, buf.as_mut_ptr() as *mut c_char);
                CStr::from_bytes_until_nul(&buf).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default()
            } else {
                format!("nvrtcCompileProgram rc={rc}")
            };
            (a.destroy)(&mut prog);
            return Err(msg);
        }
        let mut sz: usize = 0;
        (a.ptx_size)(prog, &mut sz);
        let mut buf = vec![0u8; sz];
        (a.ptx)(prog, buf.as_mut_ptr() as *mut c_char);
        (a.destroy)(&mut prog);
        Ok(String::from_utf8_lossy(&buf).trim_end_matches('\0').to_string())
    }
}

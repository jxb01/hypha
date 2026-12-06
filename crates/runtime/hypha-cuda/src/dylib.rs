//! Minimal portable dynamic loader.
//!
//! CUDA is resolved at runtime, never linked. Windows uses LoadLibraryA, Unix uses
//! libloading; everything else in the backend goes through this one type.

use std::ffi::{c_char, c_void, CString};

#[cfg(windows)]
const LOADER: () = ();

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Load a library by absolute path and return its handle (Windows only helper,
/// used to pre-pull NVRTC's companion DLLs into the module list).
#[cfg(windows)]
pub unsafe fn load_raw(name: *const u8) -> *mut c_void {
    LoadLibraryA(name)
}

pub struct Lib {
    #[cfg(unix)]
    inner: libloading::Library,
    #[cfg(windows)]
    h: *mut c_void,
}

impl Lib {
    /// Try each candidate name in order (soname first, then versioned names).
    pub unsafe fn open(names: &[&str]) -> Option<Lib> {
        #[cfg(windows)]
        {
            for n in names {
                let c = CString::new(*n).ok()?;
                let h = LoadLibraryA(c.as_ptr() as *const u8);
                if !h.is_null() {
                    return Some(Lib { h });
                }
            }
            None
        }
        #[cfg(unix)]
        {
            for n in names {
                if let Ok(l) = libloading::Library::new(n) {
                    return Some(Lib { inner: l });
                }
            }
            None
        }
    }

    pub unsafe fn sym(&self, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        #[cfg(windows)]
        {
            let p = GetProcAddress(self.h, c.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(p)
            }
        }
        #[cfg(unix)]
        {
            match self.inner.get::<*const c_void>(c.as_bytes()) {
                Ok(p) => Some(*p as *mut c_void),
                Err(_) => None,
            }
        }
    }
}

unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}
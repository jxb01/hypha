//! A real window, on Windows, with no graphics API: GDI blit of a DIB.
//!
//! The GPU writes the arena, the host rasterises it, and this module puts the
//! pixels on screen. That keeps every backend working (CPU, CUDA, Vulkan) and
//! costs one memcpy per frame.

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::*;

    pub struct Window {
        hwnd: HWND,
        w: i32,
        h: i32,
        bmi: BITMAPINFO,
        bgr: Vec<u8>,
        quit: bool,
    }

    unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        match msg {
            WM_DESTROY | WM_CLOSE => {
                PostQuitMessage(0);
                0
            }
            WM_KEYDOWN if wp == 0x1B => {
                let _ = hwnd;
                let _ = lp;
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wp, lp),
        }
    }

    impl Window {
        pub fn new(title: &str, w: usize, h: usize) -> Result<Window, String> {
            let w32 = w as i32;
            let h32 = h as i32;
            unsafe {
                let hinst = GetModuleHandleW(std::ptr::null());
                if hinst.is_null() {
                    return Err("GetModuleHandle failed".to_string());
                }
                let class_name: Vec<u16> = "hypha_window\0".encode_utf16().collect();
                let wc = WNDCLASSW {
                    style: CS_HREDRAW | CS_VREDRAW,
                    lpfnWndProc: Some(wndproc),
                    cbClsExtra: 0,
                    cbWndExtra: 0,
                    hInstance: hinst,
                    hIcon: std::ptr::null_mut(),
                    hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                    hbrBackground: std::ptr::null_mut(),
                    lpszMenuName: std::ptr::null(),
                    lpszClassName: class_name.as_ptr(),
                };
                RegisterClassW(&wc);
                let t: Vec<u16> = format!("{title}\0").encode_utf16().collect();
                let hwnd = CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    t.as_ptr(),
                    WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                    CW_USEDEFAULT,
                    CW_USEDEFAULT,
                    w32 + 16,
                    h32 + 39,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    hinst,
                    std::ptr::null_mut(),
                );
                if hwnd.is_null() {
                    return Err("CreateWindowEx failed".to_string());
                }
                ShowWindow(hwnd, SW_SHOW);
                UpdateWindow(hwnd);
                SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE);
                SetForegroundWindow(hwnd);

                let mut bmi: BITMAPINFO = std::mem::zeroed();
                bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
                bmi.bmiHeader.biWidth = w32;
                bmi.bmiHeader.biHeight = -h32; // top-down: no row flipping
                bmi.bmiHeader.biPlanes = 1;
                bmi.bmiHeader.biBitCount = 24;
                bmi.bmiHeader.biCompression = BI_RGB;

                Ok(Window {
                    hwnd,
                    w: w32,
                    h: h32,
                    bmi,
                    bgr: vec![0u8; (w * h * 3) as usize],
                    quit: false,
                })
            }
        }

        /// Returns false once the user closed the window.
        pub fn pump(&mut self) -> bool {
            if self.quit {
                return false;
            }
            unsafe {
                let mut msg: MSG = std::mem::zeroed();
                while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                    if msg.message == WM_QUIT {
                        self.quit = true;
                        return false;
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            true
        }

        pub fn blit(&mut self, rgb: &[u8]) {
            let n = (self.w * self.h) as usize;
            for i in 0..n {
                let s = i * 3;
                let d = i * 3;
                self.bgr[d] = rgb[s + 2];
                self.bgr[d + 1] = rgb[s + 1];
                self.bgr[d + 2] = rgb[s];
            }
            unsafe {
                let hdc = GetDC(self.hwnd);
                SetDIBitsToDevice(
                    hdc,
                    0,
                    0,
                    self.w as u32,
                    self.h as u32,
                    0,
                    0,
                    0,
                    self.h as u32,
                    self.bgr.as_ptr() as *const c_void,
                    &self.bmi,
                    DIB_RGB_COLORS,
                );
                ReleaseDC(self.hwnd, hdc);
            }
        }
    }
}

#[cfg(windows)]
pub use imp::Window;

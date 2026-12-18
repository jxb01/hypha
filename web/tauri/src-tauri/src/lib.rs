use serde::Serialize;

#[derive(Serialize)]
struct HostInfo {
    name: &'static str,
    version: &'static str,
    os: &'static str,
}

/// Small IPC ping so the JS side can tell it is running inside Tauri and not a plain browser.
#[tauri::command]
fn host_info() -> HostInfo {
    HostInfo {
        name: "hypha-webgpu",
        version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![host_info])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
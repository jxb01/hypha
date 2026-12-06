use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// Compile src/vm.cu to a cubin with nvcc. If nvcc is not available (CI, a
// machine without CUDA, a Linux runner) we write an empty artifact instead of
// failing: the rest of the crate still compiles and the CUDA backend simply
// reports "no GPU" at runtime. That keeps the workspace testable on machines
// that cannot run CUDA at all.
fn main() {
    println!("cargo:rerun-if-changed=src/vm.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=HYPHA_CUDA_ARCH");

    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let dest = Path::new(&out).join("vm.cubin");

    let cuda = std::env::var("CUDA_PATH").unwrap_or_else(|_| {
        "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2".to_string()
    });
    let arch = std::env::var("HYPHA_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let nvcc = format!("{}\\bin\\nvcc.exe", cuda);

    if !Path::new(&nvcc).exists() {
        println!("cargo:warning=CUDA not found ({nvcc}); building without the GPU interpreter");
        fs::write(&dest, b"").expect("write empty cubin");
        return;
    }

    // The workspace path may contain non-ASCII characters. cmd.exe reads .bat
    // files in the OEM code page, so a batch file holding that path gets
    // mangled. Compile in an ASCII temp directory and copy the artifact back.
    let tmp: PathBuf = std::env::temp_dir().join("hypha_nvcc");
    fs::create_dir_all(&tmp).expect("temp dir");
    let src_in = fs::canonicalize("src/vm.cu").expect("src/vm.cu missing");
    let src: PathBuf = tmp.join("vm.cu");
    fs::copy(&src_in, &src).expect("copy vm.cu");
    let cubin_tmp: PathBuf = tmp.join("vm.cubin");

    let vcvars_candidates = [
        "C:\\Program Files\\Microsoft Visual Studio\\18\\Insiders\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Professional\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Enterprise\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat",
    ];
    let vcvars = vcvars_candidates.iter().find(|p| Path::new(p).exists());

    let mut bat = String::from("@echo off\r\n");
    if let Some(v) = vcvars {
        bat.push_str(&format!("call \"{}\" >nul 2>&1\r\n", v));
    }
    bat.push_str(&format!(
        "\"{}\" -arch={} -cubin -O3 -o \"{}\" \"{}\"\r\n",
        nvcc,
        arch,
        cubin_tmp.display(),
        src.display()
    ));
    let bat_path = tmp.join("build.bat");
    fs::write(&bat_path, bat).expect("write bat");

    let out_lines = Command::new("cmd")
        .arg("/c")
        .arg(&bat_path)
        .output()
        .expect("failed to spawn cmd");

    if !out_lines.status.success() || !cubin_tmp.exists() {
        eprintln!("--- nvcc stdout ---\n{}", String::from_utf8_lossy(&out_lines.stdout));
        eprintln!("--- nvcc stderr ---\n{}", String::from_utf8_lossy(&out_lines.stderr));
        eprintln!("--- bat ---\n{}", fs::read_to_string(&bat_path).unwrap_or_default());
        panic!("nvcc failed for arch {arch} (set HYPHA_CUDA_ARCH to match your GPU)");
    }

    fs::copy(&cubin_tmp, &dest).expect("copy cubin");
    println!("cargo:rustc-link-search=native={}\\lib\\x64", cuda);
}

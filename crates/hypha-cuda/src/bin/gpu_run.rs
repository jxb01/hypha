// Load a .hyb module written by any language and run it on the GPU.
use std::env;
use std::fs;
use hypha_core::{verify, Config};

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3); // FNV-1a 64 prime
    }
    h
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let blob = fs::read(&args[1]).expect("module file");
    let mut arena = fs::read(&args[2]).expect("arena file");
    let lanes: u32 = args[3].parse().expect("lanes");

    let v = verify(&blob, 0).expect("verifier rejected the module");
    let gpu = hypha_cuda::Gpu::new().expect("no GPU");
    let cfg = Config { lanes, ..Default::default() };
    let r = gpu.run_jit(&v, 0, &cfg, &mut arena).expect("run");
    let traps = r.lanes.iter().filter(|l| l.trap.is_some()).count();

    fs::write(format!("{}.out", &args[2]), &arena).expect("write result");
    let pos_off = u32::from_le_bytes(arena[0..4].try_into().unwrap()) as usize;
    let pos0 = f32::from_bits(u32::from_le_bytes(arena[pos_off..pos_off + 4].try_into().unwrap()));
    println!("checksum {}", fnv(&arena));
    println!("traps {}", traps);
    println!("pos0 {}", pos0);
    println!("len {}", arena.len());
}

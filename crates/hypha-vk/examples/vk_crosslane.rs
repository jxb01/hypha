// Cross-lane on a real device: does the fixed 32-lane unit still work when the
// hardware subgroup is 64 wide? Compares the Vulkan interpreter against the
// lockstep oracle for ballot / scan / compact / divergence.
use hypha_core::ir::{a, b, c, d, op, scope, Func, Module};
use hypha_core::vm_simt::run_simt;
use hypha_core::{verify_module_flags, Config, FLAG_CROSS_LANE};

const EF_ATOMIC: u16 = 4;

fn module(code: Vec<u32>, effects: u16) -> Module {
    Module {
        entry: 0,
        funcs: vec![Func { n_regs: 32, n_params: 0, effects, ..Default::default() }],
        consts: vec![],
        code,
    }
}

fn cfg(lanes: u32) -> Config {
    Config { lanes, groups: 1, group_size: 32, step_limit: 10_000_000 }
}

fn store_lane4(code: &mut Vec<u32>, src: u8, lane_reg: u8) {
    code.push(b(op::MOVI, 6, 0, 4));
    code.push(a(op::MUL, 7, lane_reg, 6));
    code.push(d(op::STORE, src, 7, scope::LANE, 0));
}

fn check(name: &str, code: Vec<u32>, lanes: u32) -> bool {
    let v = match verify_module_flags(module(code, EF_ATOMIC), 0, FLAG_CROSS_LANE) {
        Ok(v) => v,
        Err(e) => {
            println!("{name}: verify failed {e:?}");
            return false;
        }
    };
    let gpus = match hypha_vk::enumerate() {
        Ok(g) => g,
        Err(e) => {
            println!("{name}: no vulkan {e}");
            return false;
        }
    };
    let g = match gpus.iter().find(|g| g.compute_queue) {
        Some(g) => g,
        None => {
            println!("{name}: no compute device");
            return false;
        }
    };
    let vk = match hypha_vk::Vk::new(g.index) {
        Ok(v) => v,
        Err(e) => {
            println!("{name}: device {e}");
            return false;
        }
    };
    let cf = cfg(lanes);
    let mut a_ref = vec![0u8; 1024];
    let mut a_vk = vec![0u8; 1024];
    let r_ref = run_simt(&v, 0, &cf, &mut a_ref);
    let r_vk = match vk.run_module(&v, 0, &cf, &mut a_vk) {
        Ok(r) => r,
        Err(e) => {
            println!("{name}: run failed {e}");
            return false;
        }
    };
    let t_ref: Vec<_> = r_ref.lanes.iter().map(|l| l.trap.clone()).collect();
    let t_vk: Vec<_> = r_vk.lanes.iter().map(|l| l.trap.clone()).collect();
    if t_ref != t_vk {
        println!("{name}: TRAP MISMATCH oracle={t_ref:?} device={t_vk:?}");
        return false;
    }
    if a_ref != a_vk {
        println!("{name}: ARENA MISMATCH");
        return false;
    }
    println!("{name}: PASS ({} lanes)", lanes);
    true
}

fn ballot_code() -> Vec<u32> {
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 3),
        a(op::MOD, 3, 1, 2),
        a(op::IEQ, 0, 3, 0),
        a(op::BALLOT, 4, 0, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));
    code
}

fn compact_code() -> Vec<u32> {
    let mut code = vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 2),
        a(op::MOD, 3, 1, 2),
        a(op::IEQ, 0, 3, 0),
        a(op::COMPACT, 4, 1, 0),
    ];
    store_lane4(&mut code, 4, 1);
    code.push(c(op::RET, 0));
    code
}

fn scan_code() -> Vec<u32> {
    let mut code = vec![a(op::LANEID, 1, 0, 0), a(op::SCAN, 2, 1, 0)];
    store_lane4(&mut code, 2, 1);
    code.push(c(op::RET, 0));
    code
}

fn diverge_code() -> Vec<u32> {
    vec![
        a(op::LANEID, 1, 0, 0),
        b(op::MOVI, 2, 0, 10),
        a(op::ILT, 0, 1, 2),
        c(op::IF, 5),
        a(op::BALLOT, 4, 0, 0),
        c(op::ELSE, 0),
        a(op::BALLOT, 4, 0, 0),
        c(op::ENDIF, 0),
        c(op::RET, 0),
    ]
}

fn main() {
    if let Ok(gpus) = hypha_vk::enumerate() {
        for g in &gpus {
            println!("device: {} ({})", g.name, g.api);
        }
    }
    let mut ok = true;
    ok &= check("ballot  64 lanes", ballot_code(), 64);
    ok &= check("compact 64 lanes", compact_code(), 64);
    ok &= check("scan    64 lanes", scan_code(), 64);
    ok &= check("ballot  32 lanes", ballot_code(), 32);
    ok &= check("divergence traps", diverge_code(), 32);
    println!("{}", if ok { "ALL PASS" } else { "FAILURES" });
}

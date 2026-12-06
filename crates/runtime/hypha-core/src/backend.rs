//! Backend interface: the seam that lets another GPU API plug in later.
//!
//! Every backend implements the same three steps: describe its capabilities,
//! prepare a module (compile / upload / build pipeline), then run it. The
//! capability table is part of the interface, not documentation: callers are
//! expected to check it before promising a language feature.

use crate::{verify::Verified, Config, RunResult};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Support {
    Yes,
    No,
    Partial,
}

impl Support {
    pub fn as_str(&self) -> &'static str {
        match self {
            Support::Yes => "yes",
            Support::No => "no",
            Support::Partial => "partial",
        }
    }
}

/// What a backend can actually guarantee. Mirrors docs/PORTABILITY.md 2.
#[derive(Clone, Debug)]
pub struct Caps {
    pub name: &'static str,
    pub api: String,
    /// Out-of-bounds access is trapped instead of undefined.
    pub oob_trap: Support,
    /// The GPU can launch further work without the host.
    pub device_dispatch: Support,
    /// Subgroup/warp width is always 32 (never assume it; this is informational).
    pub subgroup_fixed32: bool,
    /// Float ops follow strict IEEE (no fast-math, no FMA contraction).
    pub float_strict: bool,
    pub max_workgroup: u32,
    /// GPU can read host memory directly (no staging copy).
    pub zero_copy: Support,
    /// Cross-lane ops (ballot/scan/compact) run on this backend.
    pub cross_lane: Support,
    /// The backend has a lockstep path that detects divergent cross-lane use.
    pub lockstep: Support,
}

/// One module, ready to run on a backend.
pub struct RunSpec<'a> {
    pub module: &'a Verified,
    pub func: usize,
    pub cfg: Config,
}

/// A module that has been prepared for a specific backend.
pub trait Prepared {
    fn run(&mut self, arena: &mut [u8]) -> Result<RunResult, String>;
    /// N launches with one upload and one readback (protocol 2, level L1).
    fn run_batch(&mut self, arena: &mut [u8], reps: u32) -> Result<RunResult, String>;
}

pub trait Backend {
    fn caps(&self) -> Caps;
    fn prepare(&self, spec: &RunSpec) -> Result<Box<dyn Prepared>, String>;

    /// Run a plan (function, repeats) in order, `steps` times over one arena.
    /// The default is sequential; backends that can submit the whole plan in
    /// one go override it and pay the round trip once.
    /// Run against an arena that already lives in device memory. Nothing is
    /// copied for the arena; only the small per-lane result arrays come back.
    /// Backends without external-memory support return an error.
    fn run_resident(
        &self,
        _module: &Verified,
        _cfg: Config,
        _arena_ptr: u64,
        _arena_len: usize,
        _steps: u32,
        _plan: &[(usize, u32)],
    ) -> Result<RunResult, String> {
        Err("this backend cannot use an external device arena".to_string())
    }

    fn run_pipeline(
        &self,
        module: &Verified,
        cfg: Config,
        arena: &mut [u8],
        steps: u32,
        plan: &[(usize, u32)],
    ) -> Result<RunResult, String> {
        let mut out = RunResult::default();
        for _ in 0..steps.max(1) {
            for (func, reps) in plan {
                let mut p = self.prepare(&RunSpec { module, func: *func, cfg })?;
                out = p.run_batch(arena, (*reps).max(1))?;
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// CPU reference backend: always available, always the semantic baseline.
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct Cpu;

impl Cpu {
    pub fn new() -> Cpu {
        Cpu
    }
}

impl Backend for Cpu {
    fn caps(&self) -> Caps {
        Caps {
            name: "cpu",
            api: "reference".to_string(),
            oob_trap: Support::Yes,
            device_dispatch: Support::No,
            subgroup_fixed32: false,
            float_strict: true,
            max_workgroup: 1,
            zero_copy: Support::Yes,
            cross_lane: Support::Yes,
            lockstep: Support::Yes,
        }
    }

    fn prepare(&self, spec: &RunSpec) -> Result<Box<dyn Prepared>, String> {
        Ok(Box::new(CpuPrepared {
            module: spec.module.clone(),
            func: spec.func,
            cfg: spec.cfg,
        }))
    }
}

struct CpuPrepared {
    module: Verified,
    func: usize,
    cfg: Config,
}

impl Prepared for CpuPrepared {
    fn run(&mut self, arena: &mut [u8]) -> Result<RunResult, String> {
        Ok(crate::run(&self.module, self.func, &self.cfg, arena))
    }

    fn run_batch(&mut self, arena: &mut [u8], reps: u32) -> Result<RunResult, String> {
        let mut last = RunResult::default();
        for _ in 0..reps {
            last = crate::run(&self.module, self.func, &self.cfg, arena);
        }
        Ok(last)
    }
}
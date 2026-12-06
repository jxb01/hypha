//! Code slots and epochs: the hot-swap primitive.
//!
//! Rules (see docs/PROTOCOL.md 1):
//!   - publishing never mutates a live module; it replaces the pointer
//!   - a launch takes a snapshot and finishes on that version
//!   - a retired version is dropped only when the last snapshot is gone
//!
//! The version number is the epoch. "Stale" means the epoch changed while a
//! launch was in flight; the result is still valid (it ran a coherent version),
//! it is simply not the newest.

use std::sync::{Arc, Mutex};

use crate::verify::Verified;

#[derive(Clone)]
pub struct Snapshot {
    pub version: u32,
    pub module: Arc<Verified>,
}

struct Inner {
    current: Option<(u32, Arc<Verified>)>,
    retired: Vec<(u32, Arc<Verified>)>,
    next_version: u32,
    publishes: u64,
    gc_runs: u64,
}

impl Inner {
    /// Drop retired versions nobody references any more. Our own Arc counts as
    /// one reference, so <= 1 means "only the slot holds it".
    fn gc(&mut self) -> usize {
        self.gc_runs += 1;
        let before = self.retired.len();
        self.retired.retain(|(_, m)| Arc::strong_count(m) > 1);
        before - self.retired.len()
    }
}

pub struct Slot {
    inner: Mutex<Inner>,
}

impl Default for Slot {
    fn default() -> Self {
        Slot::new()
    }
}

impl Slot {
    pub fn new() -> Slot {
        Slot {
            inner: Mutex::new(Inner {
                current: None,
                retired: Vec::new(),
                next_version: 1,
                publishes: 0,
                gc_runs: 0,
            }),
        }
    }

    /// Commit a new version. The old one keeps living until its last snapshot
    /// is dropped. Returns the new version number.
    pub fn publish(&self, module: Verified) -> u32 {
        let mut g = self.inner.lock().unwrap();
        let v = g.next_version;
        g.next_version += 1;
        g.publishes += 1;
        if let Some(old) = g.current.take() {
            g.retired.push(old);
        }
        g.current = Some((v, Arc::new(module)));
        g.gc();
        v
    }

    /// Take a snapshot for one launch. The caller must keep it alive for the
    /// duration of that launch; dropping it is what releases the version.
    pub fn snapshot(&self) -> Option<Snapshot> {
        let g = self.inner.lock().unwrap();
        g.current.as_ref().map(|(v, m)| Snapshot { version: *v, module: m.clone() })
    }

    pub fn version(&self) -> u32 {
        self.inner.lock().unwrap().current.as_ref().map(|(v, _)| *v).unwrap_or(0)
    }

    /// (version, strong_count) for every version still alive, current first.
    pub fn live(&self) -> Vec<(u32, usize)> {
        let g = self.inner.lock().unwrap();
        let mut out = Vec::new();
        if let Some((v, m)) = g.current.as_ref() {
            out.push((*v, Arc::strong_count(m)));
        }
        for (v, m) in g.retired.iter() {
            out.push((*v, Arc::strong_count(m)));
        }
        out
    }

    pub fn gc(&self) -> usize {
        self.inner.lock().unwrap().gc()
    }

    /// (publishes, gc_runs, retired_still_alive)
    pub fn stats(&self) -> (u64, u64, usize) {
        let g = self.inner.lock().unwrap();
        (g.publishes, g.gc_runs, g.retired.len())
    }
}

impl Snapshot {
    pub fn verified(&self) -> &Verified {
        &self.module
    }
}

//! What a model costs to swap, and the times the rules derive from it ([`crate::priority`]).
//! Tuned in the simulator (`tests/sim.rs`): fake time, these rules.
//!
//! - G: its unload + its load (measured; until measured, 10 s per GB) — what one swap costs.
//! - turn: [`TURN_K`] × G from its load: a loaded model serves the requests for it until a request
//!   for another has waited that long. Shorter turns swap more than they save; longer gain nothing.
//! - idle: an idle model is kept G after another app last used it, unless the asking request has
//!   waited G itself: waiting as long as a reload costs is never more than twice the perfect
//!   choice. The asking app's own use does not count — it has moved on.
//!
//! Derived times are `f64` ms: a guessed load is fractional (bytes / 1e5), as in TS.

use aipro_contract::{Lease, Req};
use std::collections::BTreeMap;

/// What the rules need to know about each model (model id → value; absent = unknown).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    /// Model ids in memory now.
    pub loaded: Vec<String>,
    /// Weights on disk, bytes.
    pub size_b: BTreeMap<String, u64>,
    /// Its load, measured (ms).
    pub load_ms: BTreeMap<String, u64>,
    /// When it came in: its turn began (ms).
    pub loaded_at: BTreeMap<String, u64>,
}

/// A load's guess until one is measured: 10 s per GB.
pub fn guess_load_ms(size_b: u64) -> f64 {
    size_b as f64 / 1e5
}

/// Freeing a model: its process ends, the driver lets the memory go.
pub const UNLOAD_MS: u64 = 2_000;

/// G: what swapping `m` out and back in costs.
pub fn grace_ms(f: &Facts, m: &str) -> f64 {
    let load = f.load_ms.get(m).map(|&x| x as f64);
    load.unwrap_or_else(|| guess_load_ms(f.size_b.get(m).copied().unwrap_or(0))) + UNLOAD_MS as f64
}

/// A turn lasts TURN_K × G (3–8 tie in the simulator; the shortest keeps waits lowest).
pub const TURN_K: f64 = 3.0;

pub fn turn_ms(f: &Facts, m: &str) -> f64 {
    TURN_K * grace_ms(f, m)
}

/// When an app other than `app` last used `m`: a request on it ended, a lease on it beat. 0: never.
pub fn last_use_by(m: &str, app: &str, reqs: &[Req], leases: &[Lease]) -> u64 {
    let ended = reqs.iter().filter(|r| r.model == m && r.end != 0 && r.app != app).map(|r| r.end);
    let beat = leases.iter().filter(|l| l.model == m && l.app != app).map(|l| l.beat);
    ended.chain(beat).max().unwrap_or(0)
}

/// "62 s" — a grace as the user reads it.
pub fn secs(ms: f64) -> String {
    format!("{} s", (ms / 1_000.0).round() as i64)
}

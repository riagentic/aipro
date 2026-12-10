//! Who runs next when not everything fits — five rules, no scores, so every wait has one reason
//! that can be read back.
//!
//! - R1 run: started work is never stopped: whatever runs, runs.
//! - R2 group: the queue is grouped by model: a loaded model serves every request waiting for it,
//!   whatever its place in the queue (an app that needs an order sends one request at a time; one
//!   that sends several made them parallel). Within one model: the user's move-up, then turns —
//!   apps waiting take turns 2:1 down the user's order (stride scheduling: a flooding app slows
//!   the others, never starves them) — then arrival. Among models to load, the head of that order
//!   first.
//! - R3 turns: a loaded model serves its requests for a turn: 3 × its swap cost G from its load
//!   ([`crate::schedule`]). Then, once a request for another model has waited that long, it takes
//!   no new ones, finishes what runs and goes. Idle, it is kept G after another app's last use —
//!   the next request may well be for it.
//! - R4 memory: fit the GPUs, else hybrid (one at a time), else wait (room).
//! - R5 unload: a loaded model STAYS loaded: it goes only when a request for another model needs
//!   its room (R3's turn, or the room referee), or when the user unloads it. Nothing else frees a
//!   model — a load costs seconds to minutes and the next request pays it.
//!
//! Pause and solo (the user's) hold an app's new work; nothing else does.

use crate::schedule::{Facts, grace_ms, last_use_by, secs, turn_ms};
use aipro_contract::{Lease, Req, Status};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use crate::rank::{NO_POLICY, Policy, rank_of};

/// Why `app` gets no new work now, or `None`.
pub fn paused_why(p: &Policy, app: &str) -> Option<String> {
    match p.solo.as_deref() {
        Some(s) if !s.is_empty() && s != app => Some(format!("aipro serves only {s} right now")),
        Some(s) if s == app => None,
        _ => p.paused.iter().any(|x| x == app).then(|| "paused in aipro".into()),
    }
}

/// The order with `app` moved one place up (`dir` -1) or down (+1); clamped at the ends.
pub fn moved(order: &[String], app: &str, dir: isize) -> Vec<String> {
    let mut out = order.to_vec();
    if let Some(i) = order.iter().position(|x| x == app) {
        let j = i as isize + dir;
        if (0..order.len() as isize).contains(&j) {
            out.swap(i, j as usize);
        }
    }
    out
}

/// Turns (stride scheduling): every app has a pass; the lowest pass goes next and then moves on by
/// 1, 2, 4 … — its place among the apps waiting. `vt` is the pass of the last start: an app back
/// from idle starts there, with no burst of credit. Exact 2:1, 4:2:1 … while apps compete.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Share {
    pub vt: u64,
    pub pass: BTreeMap<String, u64>,
}

pub const NO_SHARE: Share = Share { vt: 0, pass: BTreeMap::new() };

pub fn pass_of(sh: &Share, app: &str) -> u64 {
    sh.pass.get(app).copied().unwrap_or(0).max(sh.vt)
}

/// The share after `app` starts a request while `waiting` apps compete.
pub fn charged(sh: &Share, p: &Policy, app: &str, waiting: &[&str]) -> Share {
    // its place among the distinct apps competing, by rank (ties: `app` first)
    let me = rank_of(p, app);
    let mut above: Vec<&str> = waiting.iter().copied().filter(|&w| w != app && rank_of(p, w) < me).collect();
    above.sort_unstable();
    above.dedup();
    let at = pass_of(sh, app);
    let mut pass = sh.pass.clone();
    pass.insert(app.into(), at.saturating_add(2u64.saturating_pow(above.len() as u32)));
    Share { vt: at, pass }
}

/// The part of a request the queue order reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waiting<'a> {
    pub id: &'a str,
    pub app: &'a str,
    pub model: &'a str,
    pub at: u64,
    pub boost: Option<i64>,
}

impl<'a> From<&'a Req> for Waiting<'a> {
    fn from(r: &'a Req) -> Self {
        Waiting { id: &r.id, app: &r.app, model: &r.model, at: r.at, boost: r.boost }
    }
}

/// A request's place in the queue (R2): move-up, turn, rank, arrival — lower goes first.
fn key_of(p: &Policy, sh: &Share, r: Waiting) -> (i64, u64, i64, u64) {
    (r.boost.unwrap_or(0).saturating_neg(), pass_of(sh, r.app), rank_of(p, r.app), r.at)
}

/// A request as the order reads it: one whose engine answered "no room" has had its turn at being
/// first, so when it last tried counts, not when it arrived — else a model that cannot load holds
/// the queue, and ends a loaded model's turn for room it can never use.
fn as_waiting(r: &Req) -> Waiting<'_> {
    Waiting { at: r.at.max(r.ran.unwrap_or(0)), ..Waiting::from(r) }
}

/// Models request `me` may not take: any running work (R1), and an idle model within its grace
/// (R3) — another app used it less than G ago and `me` has waited less than G.
pub fn protected_models(me: Waiting, reqs: &[Req], leases: &[Lease], now: u64, f: &Facts) -> Vec<String> {
    let running = reqs.iter().filter(|r| r.id != me.id && r.status == Status::Active).map(|r| &r.model);
    let kept = f.loaded.iter().filter(|&m| {
        let g = grace_ms(f, m);
        m != me.model
            && (now.saturating_sub(last_use_by(m, me.app, reqs, leases)) as f64) < g
            && (now.saturating_sub(me.at) as f64) < g
    });
    let mut out: Vec<String> = Vec::new();
    for m in running.chain(kept) {
        if !m.is_empty() && !out.contains(m) {
            out.push(m.clone());
        }
    }
    out
}

/// Why queued request `me` may not start yet, or `None` (go). `loaded`: its model is in memory.
#[allow(clippy::too_many_arguments)] // the TS signature: every input of the rule, by value
pub fn start_gate(
    p: &Policy,
    sh: &Share,
    me: Waiting,
    reqs: &[Req],
    loaded: bool,
    max_parallel: usize,
    now: u64,
    f: &Facts,
) -> Option<String> {
    let active = reqs.iter().filter(|r| r.model == me.model && r.status == Status::Active).count();
    let Some(free) = max_parallel.checked_sub(active).filter(|&x| x > 0) else {
        return Some(format!("{} is serving {max_parallel} requests", me.model));
    };
    // a paused app's work holds no one up
    let queued: Vec<&Req> = reqs
        .iter()
        .filter(|r| r.status == Status::Queued && r.id != me.id && paused_why(p, &r.app).is_none())
        .collect();
    let mk = key_of(p, sh, me);
    let ahead = |r: &Req| key_of(p, sh, as_waiting(r)) < mk;
    // the model's free slots go to the next turns first
    let same: Vec<&&Req> = queued.iter().filter(|r| r.model == me.model && ahead(r)).collect();
    if same.len() >= free {
        return Some(format!("waiting for {} (its turn)", same[0].app));
    }
    let mut cold = queued.iter().filter(|r| !r.model.is_empty() && !f.loaded.contains(&r.model));
    if loaded {
        // R3: its turn is over once another model has waited a turn — counted from this one's
        // load, so the turn before does not shorten it
        let t = turn_ms(f, me.model);
        let began = f.loaded_at.get(me.model).copied().unwrap_or(0);
        let due = cold.find(|r| now.saturating_sub(as_waiting(r).at.max(began)) as f64 >= t)?;
        return Some(format!("{} finishes its turn: {} has waited {}", me.model, due.model, secs(t)));
    }
    // R2: among models to load, the one asked for first in queue order
    let head = cold.find(|r| r.model != me.model && ahead(r))?;
    Some(format!("waiting: {} loads first (asked first)", head.model))
}

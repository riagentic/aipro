//! Cross-cell views the pages share (aio's `src/ui/live.ts`): pure functions
//! of the cells' fields, which the views call in memos and holes over `part`s,
//! and the panel's clock.
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use aio::ui::prelude::*;
use aipro_contract::{LIVE, Lease, Req, Session, Status};
use aipro_pick::events::mode_label;
use aipro_pick::models::{Model, Phase, RuntimeId};
use aipro_runners::hw::{Holder, Hw, holders_of};

use super::fmt::dur;
use crate::broker::AppStat;

/// The panel's clock, epoch ms: ticked once a second by the root while the
/// window shows (the cells' state never changes just to move it).
pub static NOW: Global<u64> = Global::new(epoch_ms);

pub fn epoch_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// An app seen this recently counts as connected.
pub const LIVE_MS: u64 = 60_000;

pub fn is_live(r: &Req) -> bool {
    LIVE.contains(&r.status)
}

/// Waiting for GPU room counts as queued: it goes back if there is none.
fn making(r: &Req) -> bool {
    r.status == Status::Active && r.note == "making room"
}

pub fn is_running(r: &Req) -> bool {
    r.status == Status::Active && !making(r)
}

pub fn is_queued(r: &Req) -> bool {
    r.status == Status::Queued || making(r)
}

/// The last `n` requests `pred` keeps, newest first.
pub fn recent(reqs: &[Req], n: usize, pred: impl Fn(&Req) -> bool) -> Vec<Req> {
    let kept: Vec<&Req> = reqs.iter().filter(|r| pred(r)).collect();
    kept[kept.len().saturating_sub(n)..].iter().rev().map(|r| (*r).clone()).collect()
}

/// Apps holding a lease or heard from in the last [`LIVE_MS`].
pub fn apps_live(apps: &BTreeMap<String, AppStat>, leases: &[Lease], now: u64) -> usize {
    apps.values().filter(|a| leases.iter().any(|l| l.app == a.id) || now.saturating_sub(a.last) < LIVE_MS).count()
}

/// Models in memory, or getting there.
pub fn in_memory(models: &[Model]) -> impl Iterator<Item = &Model> {
    models.iter().filter(|m| m.loaded || m.phase.is_some())
}

/// The apps whose pipeline holds this model.
pub fn held_by(sessions: &[Session], model: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for s in sessions.iter().filter(|s| s.leases.iter().any(|l| l.model == model)) {
        if !out.contains(&s.app) {
            out.push(s.app.clone());
        }
    }
    out
}

/// Every GPU memory holder, measured per process.
pub fn holders(hw: &Hw, models: &[Model]) -> Vec<Holder> {
    let ollama: Vec<&str> =
        models.iter().filter(|m| m.loaded && m.runtime == RuntimeId::Ollama).map(|m| m.name.as_str()).collect();
    holders_of(hw, &ollama)
}

pub fn refused_since(reqs: &[Req], ms: u64, now: u64) -> usize {
    reqs.iter().filter(|r| r.status == Status::Refused && now.saturating_sub(r.at) < ms).count()
}

/// How long a request has run (live) or took (finished).
pub fn took(r: &Req, now: u64) -> u64 {
    (if r.end != 0 { r.end } else { now }).saturating_sub(r.at)
}

/// When `model` last served a request (0: not since the list began).
pub fn last_used(reqs: &[Req], model: &str, now: u64) -> u64 {
    reqs.iter().filter(|r| r.model == model).map(|r| if r.end != 0 { r.end } else { now }).max().unwrap_or(0)
}

/// What aipro is doing, in one line, and its tone: the sidebar and Overview say it.
/// The task a model stands for in words: the one its newest request asked, else its first
/// task's; None for a model nothing names.
pub fn model_task(id: &str, models: &[Model], reqs: &[Req]) -> Option<aipro_contract::TaskId> {
    let asked = reqs.iter().rev().find(|r| r.model == id).and_then(|r| r.task).map(aipro_pick::taskdef::task_id);
    asked.or_else(|| models.iter().find(|m| m.id == id)?.tasks.first().map(|&c| aipro_pick::taskdef::task_of(c)))
}

/// What runs now, in one line: models named by their task ("text.code"), never by their long
/// names; those go in the third part, the line's tooltip.
pub fn now_text(
    models: &[Model],
    reqs: &[Req],
    load_ms: &BTreeMap<String, u64>,
    now: u64,
) -> (String, &'static str, String) {
    let task =
        |id: &str| model_task(id, models, reqs).map_or_else(|| "a model".to_string(), |t| t.as_str().to_string());
    let run: Vec<&Req> = reqs.iter().filter(|r| is_running(r)).collect();
    let q: Vec<&Req> = reqs.iter().filter(|r| is_queued(r)).collect();
    let queued = if q.is_empty() { String::new() } else { format!(" · {} queued", q.len()) };
    if let Some(m) = in_memory(models).find(|m| m.phase == Some(Phase::Loading)) {
        let mode = m.mode.map_or(String::new(), |md| format!(" ({})", mode_label(md)));
        let eta = load_ms.get(&m.id).filter(|&&e| e > 0).map_or(String::new(), |&e| format!(" of ~{}", dur(e)));
        let since = dur(now.saturating_sub(m.since.unwrap_or(now)));
        return (format!("Loading {}{mode} · {since}{eta}{queued}", task(&m.id)), "orange", m.id.clone());
    }
    if !run.is_empty() {
        let mut ids: Vec<&str> = vec![];
        for r in &run {
            if !ids.contains(&r.model.as_str()) {
                ids.push(&r.model);
            }
        }
        let on: Vec<String> = ids.iter().map(|id| task(id)).collect();
        return (format!("{} running on {}{queued}", run.len(), on.join(", ")), "blue", ids.join("\n"));
    }
    if let Some(first) = q.first() {
        let why = if first.note.is_empty() { "waiting" } else { &first.note };
        return (format!("{} queued — {why}", q.len()), "orange", String::new());
    }
    match in_memory(models).count() {
        0 => ("Idle".into(), "grey", String::new()),
        n => (
            format!("Idle · {n} model{} in memory", if n > 1 { "s" } else { "" }),
            "grey",
            in_memory(models).map(|m| m.id.as_str()).collect::<Vec<_>>().join("\n"),
        ),
    }
}

/// A keyed list's ids. Its `for` iterates them, so a row stays the same
/// element while its data moves (a row whose item changed would be made
/// anew: a select closed, a click lost); each row's props look it up ([`by_id`]).
pub fn ids<T>(rows: &[T], id: impl Fn(&T) -> &str) -> Vec<String> {
    rows.iter().map(|r| id(r).to_string()).collect()
}

/// The row with this id (None while its row goes).
pub fn by_id<T: Clone>(rows: &[T], id: &str, of: impl Fn(&T) -> &str) -> Option<T> {
    rows.iter().find(|r| of(r) == id).cloned()
}

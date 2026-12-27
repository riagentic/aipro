//! broker: the door aio apps call (capabilities · connect → lease · run ·
//! cancel · release). Every request is one live record (queued → active →
//! done | failed | cancelled, or refused) with progress. Monitoring keeps
//! metadata only, never prompt or response content.
//!
//! The pool's facts reach it as calls (`see_pool`, `see_hw`: cells never read
//! each other); engines run in the awaited futures (`crate::runs`), and an
//! app is never thrown at: every refusal or failure of the work is the
//! contract's `{ ok: false, kind, reason }`, worded as aio's aipro words it.
// Callers call `beatSession`, `dropApp`, `dropQueued`, `addLora`, `removeLora`: aio's names, kept on the wire.
#![allow(non_snake_case)]
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use aio::prelude::*;
use aio::serde_json::{Value, from_value, json};
use aipro_contract::{
    CAPS, Cap, Capability, Chunk, DeclineKind, Declined, Done, Grant, Granted, Input, LEASE_TTL_MS, LIVE, Lease,
    LoraFile, Mode, ModelInfo, Need, Opened, Output, Pipeline, Priority, Progress, Quality, Reply, Req, Request,
    Response, Served, Session, SessionGrant, Status, TASKS, Task, TaskId, TokenCount, Transcript, V, Why, declined,
    is_task, need_ok,
};
use aipro_pick::acquire::parse_spec;
use aipro_pick::ctx::{ctx_of, defaults_for};
use aipro_pick::defaults::fallback;
use aipro_pick::events::{EvKind, mode_alert};
use aipro_pick::listing::listing;
use aipro_pick::models::{Model, vram_need};
use aipro_pick::pick::{Ctx, Picked, max_tier, pick, rank, served};
use aipro_pick::pipeline::{Stage, cant_fit, pinned_of, pipeline_needs, pipeline_ok, session_need_b, sessions_after};
use aipro_pick::taskdef::{cap_label, def_of, task_def, task_id, task_io};
use aipro_runners::hw::{Hw, NO_HW, Reserves, usable_of};
use aipro_sched::load::{Load, add_busy, trim_load};
use aipro_sched::plain::plain;
use aipro_sched::priority::{NO_SHARE, Share, Waiting, charged, moved, paused_why, protected_models, start_gate};
use aipro_sched::rank::{NO_POLICY, Policy};
use aipro_sched::remote::{User, caller_may, is_remote, may_touch};
use aipro_sched::schedule::Facts;

use crate::runs::{self, Batch, Held, Said, Spec};

/// One day, ms: the longest a request may queue by default.
pub const DAY_MS: u64 = 86_400_000;

/// What aipro counted of one caller app.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppStat {
    pub id: String,
    pub first: u64,
    pub last: u64,
    pub done: u64,
    pub refused: u64,
    pub failed: u64,
}

/// What the broker knows of the pool, as the pool last said it.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub struct PoolFacts {
    /// The pool's last change (0: models not scanned yet).
    pub at: u64,
    pub models: Arc<Vec<Model>>,
    pub hw: Hw,
    pub reserves: Reserves,
    pub preferred: BTreeMap<TaskId, String>,
    pub loaded_at: BTreeMap<String, u64>,
    /// Runtime id → its address.
    pub endpoints: BTreeMap<String, String>,
}

impl Default for PoolFacts {
    fn default() -> Self {
        Self {
            at: 0,
            models: Arc::default(),
            hw: NO_HW,
            reserves: Reserves::new(),
            preferred: BTreeMap::new(),
            loaded_at: BTreeMap::new(),
            endpoints: BTreeMap::new(),
        }
    }
}

#[aio::cell(persist, shared, log_changes, custom_default, id = "broker", version = 8, restore = restored, visible = broker_for)]
#[serde(rename_all = "camelCase")]
pub struct Broker {
    pub apps: BTreeMap<String, AppStat>,
    /// Saved, unlike the pool's facts and the pipelines: a `#[redact]` request (`ask`, `run`)
    /// may change only what is saved, and it holds and beats leases. Cleared on restart, with
    /// the other fields a request changes (`share`, `cancelling`, `told`, `waited`).
    pub leases: Vec<Lease>,
    /// Pipelines: models held together while they live.
    #[transient]
    pub sessions: Vec<Session>,
    /// Newest last; finished ones trimmed to [`KEEP`].
    pub reqs: Vec<Req>,
    /// Run time of trimmed requests per minute, the last hour (Overview).
    pub load: Load,
    pub max_parallel: u32,
    /// Longest a request may queue (Settings); then it is dropped.
    pub max_wait_ms: u64,
    /// The user's app order, pauses, solo.
    pub policy: Policy,
    /// Whose turn it is among waiting apps (not kept on restart).
    pub share: Share,
    /// Model id → how long its load takes here (measured).
    pub load_ms: BTreeMap<String, u64>,
    /// The pool's facts (`see_pool`, `see_hw`).
    #[transient]
    pub pool: PoolFacts,
    /// Requests their caller cancelled: a queued one leaves at its next look.
    pub cancelling: BTreeSet<String>,
    /// Models the user was alerted about (hybrid or RAM), until they unload.
    pub told: BTreeSet<String>,
    /// The memory reason each model last waited for: logged once per episode.
    pub waited: BTreeMap<String, String>,
}

/// Finished requests listed (the Requests tab): every change resends the
/// panel's view, and 300 pushed ~1.2 MB/s to each window under bursts.
pub const KEEP: usize = 100;

impl Default for Broker {
    fn default() -> Self {
        Self {
            apps: BTreeMap::new(),
            leases: vec![],
            sessions: vec![],
            reqs: vec![],
            load: Load::new(),
            max_parallel: 4,
            max_wait_ms: DAY_MS,
            policy: NO_POLICY,
            share: NO_SHARE,
            load_ms: BTreeMap::new(),
            pool: PoolFacts::default(),
            cancelling: BTreeSet::new(),
            told: BTreeSet::new(),
            waited: BTreeMap::new(),
        }
    }
}

pub(crate) fn live(r: &Req) -> bool {
    LIVE.contains(&r.status)
}

/// Request `id`, running on the media engine: the engine holds whichever job it runs, so a queued
/// one would hold another app's.
fn live_media(r: &Req, id: &str) -> bool {
    r.id == id && r.status == Status::Active && r.model.starts_with("media/")
}

/// A request still live in the store died with the last process, and its leases, turns and
/// cancels with it. An id reused before ids were kept apart (aio's aipro too) keeps its last row.
fn restored(mut b: Broker) -> Broker {
    for r in b.reqs.iter_mut().filter(|r| live(r)) {
        r.status = Status::Failed;
        r.note = "aipro restarted".into();
        r.end = r.at;
    }
    let mut seen = BTreeSet::new();
    b.reqs.reverse();
    b.reqs.retain(|r| seen.insert(r.id.clone()));
    b.reqs.reverse();
    let d = Broker::default();
    Broker { leases: d.leases, share: d.share, cancelling: d.cancelling, told: d.told, waited: d.waited, ..b }
}

/// What a caller sees: an app its own requests and leases; the door those of remote apps; the
/// panel and unproven local callers everything (but the pool's facts); any other role nothing.
pub fn broker_for(s: &Broker, who: &Caller) -> Broker {
    let id = match &who.by {
        By::User(u) => u.as_str(),
        _ => "",
    };
    let mine = |app: &str| match who.role.as_deref() {
        Some("app") => app == id,
        _ => is_remote(app),
    };
    match who.role.as_deref() {
        None => Broker { pool: PoolFacts::default(), ..s.clone() },
        Some("app" | "door") => Broker {
            reqs: s.reqs.iter().filter(|r| mine(&r.app)).cloned().collect(),
            leases: s.leases.iter().filter(|l| mine(&l.app)).cloned().collect(),
            sessions: s.sessions.iter().filter(|x| mine(&x.app)).cloned().collect(),
            ..Broker::default()
        },
        Some(_) => Broker::default(),
    }
}

fn user(c: &Caller) -> Option<User<'_>> {
    match &c.by {
        By::User(u) => Some(User { id: u, role: c.role.as_deref() }),
        _ => c.role.as_deref().map(|r| User { id: "", role: Some(r) }),
    }
}

/// `aipro_sched::remote::caller_may` for the methods whose first argument is the caller itself:
/// an app as itself, the door for remote apps only. Checked in the method, not in a `#[client]`
/// rule, so `describe()` lists the method as aio's did (its rule ran with no arguments); refused
/// as a rule refuses (access denied).
fn as_itself(cx: &Cx, name: &str, who: &str) -> aio::Result {
    let caller = Caller { by: cx.by().clone(), role: cx.role().map(String::from) };
    match caller_may(user(&caller), name, &[Value::from(who)]) {
        true => Ok(()),
        false => Err(Rejected::denied(name, "is refused by caller_may")),
    }
}

/// `cancel` / `pause` of request `id`: an app its own, the door remote apps', the panel any
/// (`aipro_sched::remote::may_touch`); refused as `as_itself` refuses. Ok(false): no live one.
fn owns(cx: &Cx, name: &str, reqs: &[Req], id: &str) -> aio::Result<bool> {
    let Some(r) = reqs.iter().find(|r| r.id == id && live(r)) else { return Ok(false) };
    let caller = Caller { by: cx.by().clone(), role: cx.role().map(String::from) };
    match may_touch(user(&caller), &r.app) {
        true => Ok(true),
        false => Err(Rejected::denied(name, "is refused: another app's request")),
    }
}

/// An app id: 1–64 of [a-zA-Z0-9_.@-].
fn app_ok(v: &str) -> aio::Result {
    let ok = (1..=64).contains(&v.len()) && v.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.@-".contains(&b));
    ensure!(ok, "app id: 1–64 of [a-zA-Z0-9_.@-]");
    Ok(())
}

/// A need as the caller sent it, checked as aio's aipro checks it.
fn need_of(v: &Value) -> aio::Result<Need> {
    need_ok(v)?;
    from_value(v.clone()).map_err(|e| Rejected::new(format!("need: {e}")))
}

/// `interactive` (absent) or `background`; None: neither.
fn priority_of(p: Option<&Value>) -> Option<Priority> {
    match p.and_then(Value::as_str) {
        None if p.is_none_or(Value::is_null) => Some(Priority::Interactive),
        Some("interactive") => Some(Priority::Interactive),
        Some("background") => Some(Priority::Background),
        _ => None,
    }
}

fn checked_priority(p: Option<&Value>) -> aio::Result<Priority> {
    priority_of(p).ok_or_else(|| Rejected::new("interactive | background"))
}

fn failed(why: impl Into<String>) -> Declined {
    declined(DeclineKind::Failed, why)
}

fn starting() -> Declined {
    Declined {
        retry_after_ms: Some(2_000),
        ..declined(DeclineKind::Busy, "aipro is starting — models are being scanned")
    }
}

/// The last capabilities answered, by what they depend on: apps poll them every few seconds.
static CAPS_SAID: Mutex<Option<(CapsKey, Vec<Capability>)>> = Mutex::new(None);

/// What capabilities depend on: the pool's last change, the user's defaults.
type CapsKey = (u64, BTreeMap<TaskId, String>);

/// What a need naming a Hugging Face model turned into: named by its model id once in the
/// catalog; or, when this machine can't have it, the need without it (its task serves) and why.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Resolved {
    pub need: Need,
    pub why: Option<String>,
}

/// Add `hf:…` to the catalog when this machine can run and store it; the pool lists it on its
/// next probe (every 2 s), so wait for the broker to see it.
async fn resolve(who: String, need: Need, fit_b: u64) -> Resolved {
    let spec = need.model.clone().unwrap_or_default();
    match aipro_engines::acquire::acquire(&spec, &who, fit_b).await {
        Ok(e) => {
            let id = crate::pool::entry_id(&e);
            let seen = || crate::links::broker().is_some_and(|b| b.state().pool.models.iter().any(|m| m.id == id));
            for _ in 0..40 {
                if seen() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
            Resolved { need: Need { model: Some(id), ..need }, why: None }
        }
        Err(err) => {
            let why = Some(format!("{spec}: {err}"));
            match need.strict == Some(true) || need.task.is_none() {
                true => Resolved { need, why },
                false => Resolved { need: Need { model: None, ..need }, why },
            }
        }
    }
}

/// A request's progress fields, each set or as it was.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prog {
    pub pct: Option<f64>,
    pub phase: Option<String>,
    pub note: Option<String>,
    pub rate: Option<f64>,
    pub avg: Option<f64>,
    pub unit: Option<String>,
    pub prefill: Option<f64>,
}

impl Prog {
    fn of(p: &Progress) -> Self {
        Prog {
            pct: p.pct,
            phase: p.phase.clone(),
            note: p.note.clone(),
            rate: p.rate,
            avg: p.avg,
            unit: p.unit.clone(),
            prefill: p.prefill,
        }
    }
    fn onto(self, r: &mut Req) {
        r.pct = self.pct.unwrap_or(r.pct);
        r.phase = self.phase.unwrap_or_else(|| r.phase.clone());
        r.note = self.note.unwrap_or_else(|| r.note.clone());
        r.rate = self.rate.unwrap_or(r.rate);
        r.avg = self.avg.unwrap_or(r.avg);
        r.unit = self.unit.unwrap_or_else(|| r.unit.clone());
        r.prefill = self.prefill.or(r.prefill);
    }
}

/// One request being served, between its parts.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub struct Serving {
    pub id: String,
    pub app: String,
    pub model: String,
    pub task: Task,
    pub served: Served,
    pub start: u64,
    pub deadline: u64,
    /// Its engine runs.
    pub running: bool,
    /// When its model's load began (0: not loading): what the scheduler weighs swaps by.
    pub load_at: u64,
    /// The last phase its engine said.
    pub phase: Option<String>,
    /// Its answer, once it ended.
    pub done: Option<Response>,
}

/// What the request does next.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub enum Todo {
    /// Wait in the queue (or until something frees).
    Nap(u64),
    /// Start its engine, then take its first news.
    Run(Start),
    /// Take its run's news (its request id).
    Read(String),
}

/// An engine run to start: the model by its id (its facts are the broker's), what it may not
/// take.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub struct Start {
    pub id: String,
    pub model: String,
    pub endpoint: String,
    pub task: Cap,
    pub in_use: Vec<String>,
    pub remote: bool,
}

/// What came back.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub enum Got {
    Begin,
    Woke,
    News(Batch),
}

/// Do `todo` (its input held first, on the first one); a run's pieces go to `caller` as they come.
async fn act(todo: Option<Todo>, held: Option<Held>, caller: aio::Parts) -> Got {
    if let Some(h) = held {
        runs::hold(h);
    }
    match todo {
        None => Got::Woke,
        Some(Todo::Nap(ms)) => {
            runs::nap(ms).await;
            Got::Woke
        }
        Some(Todo::Run(s)) => {
            let model =
                crate::links::broker().and_then(|b| b.state().pool.models.iter().find(|m| m.id == s.model).cloned());
            let spec = model.map(|model| Spec {
                model,
                endpoint: s.endpoint,
                task: s.task,
                in_use: s.in_use,
                remote: s.remote,
            });
            match spec
                .ok_or_else(|| format!("{} is gone (its runtime stopped?)", s.model))
                .and_then(|x| runs::start(&s.id, x, caller))
            {
                Ok(()) => {
                    // cancelled after it was let start and before it did: there was no run to stop
                    if crate::links::broker().is_some_and(|b| b.state().cancelling.contains(&s.id)) {
                        runs::cancel(&s.id);
                    }
                    Got::News(runs::next(s.id).await)
                }
                Err(e) => Got::News(Batch { end: Some(Err(e)), ..Batch::default() }),
            }
        }
        Some(Todo::Read(id)) => Got::News(runs::next(id).await),
    }
}

/// A transcript its model could not translate (whisper turbo), put into English one segment at
/// a time, as the caller's own requests on a `text.translate` lease.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub struct English {
    pub lease: Lease,
    pub said: Transcript,
    pub out: Vec<aipro_contract::Segment>,
}

/// `n` of `total` bytes as a download's progress piece.
fn downloaded(n: u64, total: u64, note: String) -> Chunk {
    Chunk::Progress(Progress {
        phase: Some("download".into()),
        pct: Some(if total > 0 { n as f64 / total as f64 } else { -1.0 }),
        note: Some(note),
        ..Progress::default()
    })
}

/// A download's progress to its caller at most every 250 ms (a download says every packet).
fn throttled(caller: aio::Parts, note: fn(u64, u64) -> String) -> impl Fn(u64, u64) + Send + Sync {
    let last = Mutex::new(std::time::Instant::now() - std::time::Duration::from_secs(1));
    move |n, total| {
        let mut l = last.lock().unwrap_or_else(|e| e.into_inner());
        if l.elapsed().as_millis() >= 250 || (total > 0 && n >= total) {
            *l = std::time::Instant::now();
            caller.send(downloaded(n, total, note(n, total)));
        }
    }
}

/// Fetch catalog model `model` and what it needs; false: already here.
async fn fetch_model(model: String, caller: aio::Parts) -> Result<bool, String> {
    use aipro_engines::{acquire, download, weights};
    let mut all = acquire::entries().await;
    all.extend(weights::checkpoint_entries().await);
    let e =
        all.iter().find(|x| crate::pool::entry_id(x) == model).ok_or(format!("{model} is not in aipro's catalog"))?;
    let mut done = true;
    for x in download::with_needs(e, &all) {
        done &= download::is_complete(&x).await;
    }
    if done {
        return Ok(false);
    }
    let got = throttled(caller, |n, t| format!("{:.1} of {:.1} GB", n as f64 / 1e9, t as f64 / 1e9));
    download::fetch_model(e, &all, &got).await?;
    Ok(true)
}

impl Broker {
    fn ctx<'a>(&self, models: &'a [Model]) -> Ctx<'a> {
        let p = &self.pool;
        ctx_of(models, &p.hw, &p.reserves, &p.preferred, &self.reqs, self.max_parallel as usize)
    }

    /// What the scheduling rules know about the models.
    fn facts(&self) -> Facts {
        let m = &self.pool.models;
        Facts {
            loaded: m.iter().filter(|m| m.loaded).map(|m| m.id.clone()).collect(),
            size_b: m.iter().map(|m| (m.id.clone(), m.size_b)).collect(),
            load_ms: self.load_ms.clone(),
            loaded_at: self.pool.loaded_at.clone(),
        }
    }

    fn model(&self, id: &str) -> Option<&Model> {
        self.pool.models.iter().find(|m| m.id == id)
    }

    /// The order with every known app in it: unordered ones (from before priorities, or
    /// forgotten) go last, oldest first; then `also`.
    fn full_order(&self, also: Option<&str>) -> Vec<String> {
        let mut rest: Vec<&AppStat> = self.apps.values().filter(|a| !self.policy.order.contains(&a.id)).collect();
        rest.sort_by_key(|a| a.first);
        let mut out: Vec<String> = vec![];
        let all = self.policy.order.iter().map(String::as_str).chain(rest.iter().map(|a| a.id.as_str())).chain(also);
        for id in all {
            if !out.iter().any(|x| x == id) {
                out.push(id.into());
            }
        }
        out
    }

    fn app(&mut self, id: &str, at: u64) -> &mut AppStat {
        if !self.policy.order.iter().any(|x| x == id) {
            self.policy.order = self.full_order(Some(id));
        }
        let a = self.apps.entry(id.into()).or_insert_with(|| AppStat {
            id: id.into(),
            first: at,
            last: at,
            ..AppStat::default()
        });
        a.last = at;
        a
    }

    /// A request on the list ([`Broker::trim`] keeps it short).
    /// One id, one request: a finished one under the new one's id makes way for it (`begin`
    /// refuses an id still live).
    fn add(&mut self, r: Req, now: u64) {
        let reused: Vec<Req> = self.reqs.extract_if(.., |x| x.id == r.id && !live(x)).collect();
        self.reqs.push(r);
        self.charted(&reused, now);
    }

    /// Past [`KEEP`] the oldest finished requests go. Its own commit, never the one that adds: the
    /// log compares lists of one length by index, so one in and one out logged all of them anew.
    fn trim(&mut self, now: u64) {
        let mut over = self.reqs.len().saturating_sub(KEEP);
        if over == 0 {
            return;
        }
        let old: Vec<Req> = self
            .reqs
            .extract_if(.., |x| {
                let go = over > 0 && !live(x);
                over -= usize::from(go);
                go
            })
            .collect();
        self.charted(&old, now);
    }

    /// Requests off the list: their run time stays on the load chart.
    fn charted(&mut self, gone: &[Req], now: u64) {
        if !gone.is_empty() {
            let load = gone.iter().fold(self.load.clone(), |l, x| add_busy(l, x, now));
            self.load = trim_load(load, now);
        }
    }

    /// A refusal is a request too: it shows in the list with its reason.
    fn refuse(&mut self, cx: &Cx, who: &str, task: Option<Task>, model: &str, d: Declined, at: u64) -> Declined {
        let r = Req {
            id: cx.id().to_string(),
            app: who.into(),
            task,
            model: model.into(),
            status: Status::Refused,
            pct: 0.0,
            phase: d.kind.as_str().into(),
            note: d.reason.clone(),
            rate: 0.0,
            avg: 0.0,
            unit: String::new(),
            at,
            end: at,
            boost: None,
            ran: None,
            priority: None,
            step: None,
            steps: None,
            mode: None,
            mode_detail: None,
            prefill: None,
        };
        self.add(r, at);
        self.app(who, at).refused += 1;
        d
    }

    /// A lease over a chosen model: what both `connect` and `open` hold.
    fn leased(cx: &Cx, who: &str, need: Need, p: &Picked, priority: Priority, now: u64) -> Lease {
        Lease {
            id: cx.id().to_string(),
            app: who.into(),
            need,
            task: p.task,
            model: p.model.id.clone(),
            served: served(p.model, p.task, p.why, &p.note),
            priority,
            at: now,
            beat: now,
        }
    }

    /// Pick for a need → a lease (not stored), or a recorded refusal. "Busy right now" is decided
    /// when it runs, where the queue and the GPU referee can act on it.
    fn grant(&mut self, cx: &Cx, who: &str, need: Need, priority: Priority) -> Grant {
        let now = cx.now() as u64;
        let model = need.model.clone().unwrap_or_default();
        if self.pool.at == 0 {
            return Reply::Declined(self.refuse(cx, who, need.task, &model, starting(), now));
        }
        let models = self.pool.models.clone();
        let picked =
            pick(&need, &self.ctx(&models).calm()).map(|p| Self::leased(cx, who, need.clone(), &p, priority, now));
        match picked {
            Err(d) => Reply::Declined(self.refuse(cx, who, need.task, &model, d, now)),
            Ok(lease) => {
                self.app(who, now);
                Reply::Ok(Granted { lease })
            }
        }
    }

    /// `grant` after a named Hugging Face model resolved.
    fn grant_after(&mut self, cx: &Cx, who: &str, need: Need, priority: Priority, r: Resolved) -> Grant {
        if let (Some(why), Some(_)) = (&r.why, &r.need.model) {
            let model = need.model.unwrap_or_default();
            let d = declined(DeclineKind::Unsupported, why.clone());
            return Reply::Declined(self.refuse(cx, who, need.task, &model, d, cx.now() as u64));
        }
        let mut g = self.grant(cx, who, r.need, priority);
        if let (Reply::Ok(g), Some(why)) = (&mut g, r.why) {
            g.lease.served.why = Why::Fallback;
            g.lease.served.note = why;
        }
        g
    }

    /// The fit a Hugging Face need is checked against, when it names one.
    fn hf_fit(&self, need: &Need) -> Option<u64> {
        need.model.as_deref().and_then(parse_spec)?;
        let models = self.pool.models.clone();
        Some(self.ctx(&models).fit_b())
    }

    fn mine(&mut self, id: &str) -> Option<&mut Req> {
        self.reqs.iter_mut().find(|r| r.id == id)
    }

    /// Progress onto a live request; never once it ended.
    fn set(&mut self, id: &str, p: Prog) {
        if let Some(r) = self.mine(id).filter(|r| live(r)) {
            p.onto(r);
        }
    }

    /// Begin serving `req` on lease `l`: checked, then queued. Err: its answer now.
    fn begin(&mut self, cx: &Cx, l: &Lease, req: &Value) -> Result<(Serving, Held), Declined> {
        let start = cx.now() as u64;
        let v = req.get("v");
        if v != Some(&json!(V)) {
            let v = v.map_or("undefined".into(), |v| v.to_string());
            return Err(failed(format!("envelope v{v} ≠ v{V}")));
        }
        let wait = req.get("wait").filter(|w| !w.is_null()).map(|w| w.as_f64().unwrap_or(0.0).max(0.0) as u64);
        let mut req = req.clone();
        if let Some(o) = req.as_object_mut() {
            o.remove("wait");
        }
        let req: Request = match from_value(req) {
            Ok(r) => r,
            Err(e) => return Err(failed(format!("request: {e}"))),
        };
        let id = req.id.clone().unwrap_or_else(|| cx.id().to_string());
        if runs::cancelled_before_begin(&id) {
            // Its caller hung up while its model was being looked up: nothing left to run for.
            return Err(failed("cancelled"));
        }
        if self.reqs.iter().any(|r| r.id == id && live(r)) {
            return Err(failed(format!("request {id} is already queued or running: give each request its own id")));
        }
        let (who, task, model) = (l.app.as_str(), l.task, l.model.as_str());
        let Some(m) = self.model(model).filter(|m| m.ready) else {
            let d = failed(format!("{model} is gone (its runtime stopped?)"));
            return Err(self.refuse(cx, who, Some(task), model, d, start));
        };
        let served = served(m, task, l.served.why, &l.served.note);
        if let Some(lacks) = def_of(task).input.and_then(|f| f(&req.input)) {
            return Err(self.refuse(cx, who, Some(task), model, declined(DeclineKind::Unsupported, lacks), start));
        }
        let limit = self.max_wait_ms;
        let deadline = start + wait.map_or(limit, |w| w.min(limit));
        let row = Req {
            id: id.clone(),
            app: who.into(),
            task: Some(task),
            model: model.into(),
            status: Status::Queued,
            pct: -1.0,
            phase: "queue".into(),
            note: String::new(),
            rate: 0.0,
            avg: 0.0,
            unit: String::new(),
            at: start,
            end: 0,
            boost: Some(0),
            ran: None,
            priority: Some(l.priority),
            step: None,
            steps: None,
            mode: None,
            mode_detail: None,
            prefill: None,
        };
        self.add(row, start);
        if let Some(x) = self.leases.iter_mut().find(|x| x.id == l.id) {
            x.beat = start;
        }
        let s = Serving {
            id: id.clone(),
            app: who.into(),
            model: model.into(),
            task,
            served,
            start,
            deadline,
            running: false,
            load_at: 0,
            phase: None,
            done: None,
        };
        Ok((s, Held { id, input: req.input, params: req.params.unwrap_or_default() }))
    }

    /// One part of serving: what came back is taken in, and what it does next is decided. None:
    /// it ended (its answer in `s.done`). Started, it is never stopped for another (R1).
    fn serve(&mut self, cx: &Cx, s: &mut Serving, got: Got) -> Option<Todo> {
        let now = cx.now() as u64;
        if let Got::News(b) = got {
            for said in b.said {
                self.progress(cx, s, said);
            }
            let id = s.id.clone();
            match b.end {
                None => return Some(Todo::Read(id)),
                Some(Ok(v)) => {
                    self.load_ended(s, now);
                    self.waited.remove(&s.model);
                    self.finish(s, Status::Done, "", now);
                    let output: Output = from_value(v).unwrap_or(Output::Value { value: Value::Null });
                    let done = Done { id, served: s.served.clone(), output, ms: now.saturating_sub(s.start) };
                    return self.ended(cx, s, Reply::Ok(done));
                }
                Some(Err(msg)) => {
                    s.running = false;
                    let cancelled = self.cancelling.contains(&id);
                    match msg.strip_prefix("busy: ").filter(|_| !cancelled) {
                        // The referee found no room: "not now", back in the queue, or busy.
                        Some(why) => {
                            s.load_at = 0; // its wait is not its load
                            if self.waited.get(&s.model).is_none_or(|w| w != why) {
                                self.waited.insert(s.model.clone(), why.into());
                                let (m, w) = (s.model.clone(), why.to_string());
                                cx.run(Effect::new("event", move |_: Handle<Broker>| async move {
                                    aipro_engines::events::event(&m, EvKind::Waiting, &w);
                                }));
                            }
                            if self.stand_in(s, why) {
                                return self.serve(cx, s, Got::Woke);
                            }
                            return self.no_room(cx, s, why.to_string(), now);
                        }
                        None => {
                            let why = if cancelled { "cancelled".into() } else { plain(&msg) };
                            self.finish(s, if cancelled { Status::Cancelled } else { Status::Failed }, &why, now);
                            return self.ended(cx, s, Reply::Declined(failed(why)));
                        }
                    }
                }
            }
        }
        if self.cancelling.contains(&s.id) {
            self.finish(s, Status::Cancelled, "cancelled", now);
            return self.ended(cx, s, Reply::Declined(failed("cancelled")));
        }
        // Refused before, its stand-in already in memory: no second try that would unload it.
        let warm = fallback(&s.model).and_then(|f| self.model(f)).is_some_and(|m| m.loaded);
        if let Some(why) = self.waited.get(&s.model).filter(|_| warm).cloned() {
            self.stand_in(s, &why);
        }
        let loaded = self.model(&s.model).is_some_and(|m| m.loaded);
        let boost = self.reqs.iter().find(|r| r.id == s.id).and_then(|r| r.boost);
        let me = Waiting { id: &s.id, app: &s.app, model: &s.model, at: s.start, boost };
        let gate = paused_why(&self.policy, &s.app).or_else(|| {
            let facts = self.facts();
            start_gate(&self.policy, &self.share, me, &self.reqs, loaded, self.max_parallel as usize, now, &facts)
        });
        if let Some(why) = gate {
            return self.no_room(cx, s, why, now);
        }
        let row = Prog { phase: Some("run".into()), note: Some(String::new()), ..Prog::default() };
        self.set(&s.id, row);
        if let Some(r) = self.mine(&s.id) {
            r.status = Status::Active;
            r.ran = Some(now);
        }
        let waiting: Vec<&str> =
            self.reqs.iter().filter(|r| r.status == Status::Queued).map(|r| r.app.as_str()).collect();
        self.share = charged(&self.share, &self.policy, &s.app, &waiting);
        let me = Waiting { id: &s.id, app: &s.app, model: &s.model, at: s.start, boost: None };
        let mut in_use = protected_models(me, &self.reqs, &self.leases, now, &self.facts());
        // A pipeline's models are never the price of another load.
        in_use.extend(pinned_of(&self.sessions, None));
        let Some(model) = self.model(&s.model).cloned() else {
            let why = format!("{} is gone (its runtime stopped?)", s.model);
            self.finish(s, Status::Failed, &why, now);
            return self.ended(cx, s, Reply::Declined(failed(why)));
        };
        s.running = true;
        Some(Todo::Run(Start {
            id: s.id.clone(),
            endpoint: self.pool.endpoints.get(model.runtime.as_str()).cloned().unwrap_or_default(),
            model: model.id,
            task: def_of(s.task).cap,
            in_use,
            remote: is_remote(&s.app),
        }))
    }

    /// A model with no room gives way to its stand-in (Basalt's pack → the GGUF on llama.cpp,
    /// which keeps what does not fit in RAM); the answer names what ran and why. false: none here.
    fn stand_in(&mut self, s: &mut Serving, why: &str) -> bool {
        let Some(m) = fallback(&s.model).and_then(|f| self.model(f)).filter(|m| m.ready).cloned() else {
            return false;
        };
        s.served = served(&m, s.task, Why::Fallback, &format!("{} has no room: {why}", s.model));
        s.model = m.id.clone();
        if let Some(r) = self.mine(&s.id) {
            r.model = m.id;
        }
        true
    }

    /// No room now: wait in the queue while the deadline allows, else busy.
    fn no_room(&mut self, cx: &Cx, s: &mut Serving, reason: String, now: u64) -> Option<Todo> {
        if self.cancelling.contains(&s.id) {
            self.finish(s, Status::Cancelled, "cancelled", now);
            return self.ended(cx, s, Reply::Declined(failed("cancelled")));
        }
        if now >= s.deadline {
            self.finish(s, Status::Refused, &reason, now);
            let d =
                Declined { retry_after_ms: Some(5_000), can_queue: Some(true), ..declined(DeclineKind::Busy, reason) };
            return self.ended(cx, s, Reply::Declined(d));
        }
        let q = Prog {
            phase: Some("queue".into()),
            note: Some(reason.clone()),
            pct: Some(-1.0),
            rate: Some(0.0),
            ..Prog::default()
        };
        self.set(&s.id, q);
        if let Some(r) = self.mine(&s.id).filter(|r| live(r)) {
            r.status = Status::Queued;
        }
        // A streaming caller sees why it waits (every round: also a keep-alive).
        let piece = Chunk::Progress(Progress {
            phase: Some("queue".into()),
            note: Some(reason),
            pct: Some(-1.0),
            ..Progress::default()
        });
        _ = cx.part(&piece);
        let id = s.id.clone();
        cx.run(Effect::new("runs", move |_: Handle<Broker>| async move { runs::tell(&id, piece) }));
        Some(Todo::Nap(2_000.min(s.deadline - now)))
    }

    /// It ended: its answer kept, its input and run let go, and the queue looks again.
    fn ended(&mut self, cx: &Cx, s: &mut Serving, r: Response) -> Option<Todo> {
        self.cancelling.remove(&s.id);
        s.done = Some(r);
        let id = s.id.clone();
        cx.run(Effect::new("runs", move |_: Handle<Broker>| async move { runs::forget(&id) }));
        None
    }

    fn load_ended(&mut self, s: &mut Serving, at: u64) {
        if s.load_at == 0 {
            return;
        }
        let ms = at.saturating_sub(s.load_at);
        let was = self.load_ms.get(&s.model).copied().unwrap_or(0);
        self.load_ms.insert(s.model.clone(), if was > 0 { ((was + ms) as f64 / 2.0).round() as u64 } else { ms });
        s.load_at = 0;
    }

    /// An engine's progress: its load timed, an alert for a model placed worse than it fits, and
    /// the row (it comes at most every 2 s: `runs::next`).
    fn progress(&mut self, cx: &Cx, s: &mut Serving, said: Said) {
        let Said { at, p, fits_gpu } = said;
        if mode_alert(p.mode, fits_gpu) && self.told.insert(s.model.clone()) {
            let how = if p.mode == Some(Mode::Ram) { "RAM" } else { "Hybrid" };
            let body = format!(
                "{how} mode used for model {} — it fits the GPUs whole, but they were busy. Take a look.",
                s.served.name
            );
            let tag = Some(format!("mode:{}", s.model));
            _ = cx.tell(aio::tell::Tell::Notify { title: "aipro".into(), body, tag, silent: false, route: None });
        }
        let mut p = Prog::of(&p);
        match p.phase.as_deref() {
            Some("load") if p.note.as_deref() != Some("making room") => {
                if s.load_at == 0 {
                    s.load_at = at;
                }
            }
            Some("load") | None => {}
            Some(_) => self.load_ended(s, at),
        }
        // A new phase starts its own count: the load's 95% is not the run's.
        if p.phase.is_some() && p.phase != s.phase && p.pct.is_none() {
            p.pct = Some(-1.0);
        }
        if p.phase.is_some() {
            s.phase = p.phase.clone();
        }
        self.set(&s.id, p);
    }

    fn finish(&mut self, s: &mut Serving, status: Status, note: &str, now: u64) {
        if let Some(r) = self.mine(&s.id) {
            r.status = status;
            r.note = note.into();
            r.end = now;
            if status == Status::Done {
                r.pct = 1.0;
            }
            r.rate = 0.0;
        }
        let a = self.app(&s.app, now);
        match status {
            Status::Done => a.done += 1,
            Status::Refused => a.refused += 1,
            _ => a.failed += 1,
        }
    }

    /// The transcript to put into English, its lease held; or None (and `r` the refusal when
    /// no model can translate).
    fn english(&mut self, cx: &Cx, who: &str, priority: Priority, r: &mut Response) -> Option<English> {
        let Reply::Ok(Done { output: Output::Value { value }, .. }) = &*r else { return None };
        if value.get("toEnglish") != Some(&Value::Bool(true)) {
            return None;
        }
        let said: Transcript = from_value(value.clone()).ok()?;
        let need = Need { task: Some(Task::Id(TaskId::TextTranslate)), ..Need::default() };
        match self.grant(cx, who, need, priority) {
            Reply::Declined(d) => {
                *r = Reply::Declined(d);
                None
            }
            Reply::Ok(g) => {
                self.leases.push(g.lease.clone());
                Some(English { lease: g.lease, said, out: vec![] })
            }
        }
    }

    /// The next segment to translate, begun into `s` and `held`; false when none is left (then
    /// `r` is the whole transcript in English) or one failed (then `r` is its failure).
    fn segment(
        &mut self,
        cx: &Cx,
        job: &mut Option<English>,
        r: &mut Response,
        s: &mut Serving,
        held: &mut Option<Held>,
    ) -> bool {
        let Some(e) = job.as_mut() else { return false };
        while let Some(seg) = e.said.segments.get(e.out.len()).cloned() {
            if seg.text.trim().is_empty() {
                e.out.push(seg);
                continue;
            }
            let from = (!e.said.lang.is_empty()).then(|| e.said.lang.clone());
            let req = json!({ "v": V, "input": Input { text: Some(seg.text), to: Some("English".into()), from, ..Input::default() } });
            let lease = e.lease.clone();
            match self.begin(cx, &lease, &req) {
                Ok((s1, h1)) => {
                    (*s, *held) = (s1, Some(h1));
                    return true;
                }
                Err(no) => {
                    *r = Reply::Declined(no);
                    self.english_done(job);
                    return false;
                }
            }
        }
        let text = e.out.iter().map(|x| x.text.as_str()).collect::<Vec<_>>().join(" ").trim().to_string();
        let value = json!(Transcript { text, lang: e.said.lang.clone(), segments: e.out.clone() });
        if let Reply::Ok(d) = r {
            d.output = Output::Value { value };
        }
        self.english_done(job);
        false
    }

    /// A segment's translation, kept; a failure ends the job as `r`.
    fn segment_done(&mut self, job: &mut Option<English>, s: &mut Serving, r: &mut Response) {
        let Some(e) = job.as_mut() else { return };
        match s.done.take() {
            Some(Reply::Ok(Done { output: Output::Value { value }, .. })) => {
                let mut seg = e.said.segments[e.out.len()].clone();
                seg.text = value.as_str().map_or_else(|| value.to_string(), String::from).trim().to_string();
                e.out.push(seg);
            }
            Some(Reply::Ok(_)) => {
                let seg = e.said.segments[e.out.len()].clone();
                e.out.push(seg);
            }
            Some(no) => {
                *r = no;
                self.english_done(job);
            }
            None => self.english_done(job),
        }
    }

    fn english_done(&mut self, job: &mut Option<English>) {
        if let Some(e) = job.take() {
            self.leases.retain(|x| x.id != e.lease.id);
        }
    }
}

#[aio::methods]
impl Broker {
    /// What this machine can serve — ask before showing an AI feature.
    #[client]
    pub fn capabilities(&mut self) -> aio::Result<Vec<Capability>> {
        // The same answer until the models or the user's defaults change (the pool's `at`).
        let key = (self.pool.at, self.pool.preferred.clone());
        let mut said = CAPS_SAID.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, list)) = said.as_ref()
            && *k == key
        {
            return Ok(list.clone());
        }
        let models = self.pool.models.clone();
        let ctx = self.ctx(&models);
        let fit = ctx.fit_b() as f64;
        // The older names too: apps written before the task ids look for them.
        let tasks = TASKS.iter().map(|&t| Task::Id(t)).chain(CAPS.iter().map(|&c| Task::Cap(c)));
        let list: Vec<Capability> = tasks
            .map(|task| {
                let all: Vec<&Model> =
                    rank(task, &ctx, true).into_iter().filter(|m| m.paid || vram_need(m) <= fit).collect();
                let local: Vec<&Model> = all.iter().copied().filter(|m| !m.paid).collect();
                // paid only counts when nothing local can
                let top = max_tier(if local.is_empty() { &all } else { &local }, task);
                let (label, about, io) = match task {
                    Task::Id(id) => (task_def(id).label.to_string(), task_def(id).out.to_string(), Some(task_io(id))),
                    Task::Cap(c) => (cap_label(c).into(), format!("older name of {}", task_id(task).as_str()), None),
                };
                Capability {
                    task,
                    label,
                    about,
                    takes: io.map(|x| x.takes.into()),
                    gives: io.map(|x| x.gives.into()),
                    qualities: Quality::ALL.iter().copied().filter(|q| top.is_some_and(|t| *q <= t)).collect(),
                    now: !all.is_empty(),
                    paid_only: !all.is_empty() && all.iter().all(|m| m.paid),
                    defaults: defaults_for(&ctx, task),
                }
            })
            .collect();
        *said = Some((key, list.clone()));
        Ok(list)
    }

    /// The models this machine can run: defaults, on disk, to download.
    #[client]
    pub fn models(&mut self, task: Option<Value>) -> aio::Result<Vec<ModelInfo>> {
        let task: Option<Task> = match task {
            None | Some(Value::Null) => None,
            Some(t) => {
                let all: Vec<&str> = TASKS.iter().map(|t| t.as_str()).collect();
                ensure!(t.as_str().is_some_and(is_task), "a task: {}", all.join(" | "));
                from_value(t).ok()
            }
        };
        let models = self.pool.models.clone();
        Ok(listing(&self.ctx(&models), task))
    }

    /// Hold a model for many runs: a lease, beaten every 10 s.
    #[client]
    #[mode(parallel)]
    #[long]
    pub async fn connect(&mut self, cx: &Cx, app: String, need: Value, priority: Option<Value>) -> aio::Result<Grant> {
        as_itself(cx, "connect", &app)?;
        app_ok(&app)?;
        let asked: Need = need_of(&need)?;
        let prio: Priority = checked_priority(priority.as_ref())?;
        let found: Resolved = match self.hf_fit(&asked) {
            None => Resolved { need: asked.clone(), why: None },
            Some(fit) => {
                let x: Resolved = resolve(app.clone(), asked.clone(), fit).await;
                x
            }
        };
        let g = self.grant_after(cx, &app, asked, prio, found);
        if let Reply::Ok(g) = &g {
            self.leases.push(g.lease.clone());
        }
        Ok(g)
    }

    /// Hold a pipeline: every stage's model at once, all or nothing, and pinned while the
    /// session lives. This is what keeps a voice-to-voice loop from swapping its ear out to run
    /// its mouth.
    #[client]
    pub fn open(
        &mut self,
        cx: &Cx,
        app: String,
        pipeline: Value,
        priority: Option<Value>,
    ) -> aio::Result<SessionGrant> {
        as_itself(cx, "open", &app)?;
        app_ok(&app)?;
        pipeline_ok(&pipeline)?;
        let priority = checked_priority(priority.as_ref())?;
        let now = cx.now() as u64;
        let p: Pipeline = from_value(pipeline).map_err(|e| Rejected::new(format!("pipeline: {e}")))?;
        let needs = match pipeline_needs(&p) {
            Ok(n) => n,
            Err(why) => return Ok(Reply::Declined(self.refuse(cx, &app, None, "", failed(why), now))),
        };
        if self.pool.at == 0 {
            return Ok(Reply::Declined(self.refuse(cx, &app, None, "", starting(), now)));
        }
        let models = self.pool.models.clone();
        let ctx = self.ctx(&models);
        let calm = ctx.calm();
        let mut stages: Vec<Stage> = vec![];
        for need in needs {
            match pick(&need, &calm) {
                Ok(pick) => stages.push(Stage { need, pick }),
                Err(d) => return Ok(Reply::Declined(self.refuse(cx, &app, None, "", d, now))),
            }
        }
        // All of them together, or none: the reason names the whole set.
        let roomiest = self.pool.hw.gpus.iter().map(|g| usable_of(g, &self.pool.reserves)).max().unwrap_or(0);
        if let Some(why) = cant_fit(&stages, ctx.fit_b(), &[roomiest]) {
            let d = declined(DeclineKind::Unsupported, why);
            return Ok(Reply::Declined(self.refuse(cx, &app, None, "", d, now)));
        }
        let leases: Vec<Lease> =
            stages.iter().map(|st| Self::leased(cx, &app, st.need.clone(), &st.pick, priority, now)).collect();
        let session = Session {
            id: cx.id().to_string(),
            app: app.clone(),
            preset: match p {
                Pipeline::Preset { preset, .. } => Some(preset),
                Pipeline::Needs { .. } => None,
            },
            leases,
            at: now,
            need_b: session_need_b(&stages).round() as u64,
        };
        self.app(&app, now);
        self.leases.extend(session.leases.iter().cloned());
        self.sessions.push(session.clone());
        Ok(Reply::Ok(Opened { session }))
    }

    /// Beat every stage of a pipeline at once.
    #[client]
    #[allow(non_snake_case)]
    pub fn beatSession(&mut self, cx: &Cx, id: String) -> aio::Result<bool> {
        let Some(se) = self.sessions.iter().find(|x| x.id == id) else { return Ok(false) };
        let ids: BTreeSet<String> = se.leases.iter().map(|l| l.id.clone()).collect();
        let now = cx.now() as u64;
        self.leases.iter_mut().filter(|l| ids.contains(&l.id)).for_each(|l| l.beat = now);
        Ok(true)
    }

    /// Let a pipeline go: its leases go with it.
    #[client]
    pub fn close(&mut self, id: String) -> aio::Result<bool> {
        let Some(se) = self.sessions.iter().find(|x| x.id == id) else { return Ok(false) };
        let gone: BTreeSet<String> = se.leases.iter().map(|l| l.id.clone()).collect();
        self.leases.retain(|l| !gone.contains(&l.id));
        self.sessions.retain(|x| x.id != id);
        Ok(true)
    }

    /// One call, whole job: connect → run → release. What a `peer("aipro")` caller uses;
    /// `connect` + `run` keep a model warm across many calls.
    #[client]
    #[redact]
    #[mode(parallel)]
    #[long]
    pub async fn ask(
        &mut self,
        cx: &Cx,
        app: String,
        need: Value,
        req: Value,
        priority: Option<Value>,
    ) -> aio::Result<Response> {
        as_itself(cx, "ask", &app)?;
        app_ok(&app)?;
        let mut asked: Need = need_of(&need)?;
        let Some(prio) = priority_of(priority.as_ref()) else {
            return Ok(Reply::Declined(failed(r#"priority: "interactive" or "background""#)));
        };
        let prio: Priority = prio;
        // The input narrows the model: a voice must speak the text's language; a picture to
        // change needs a model that edits.
        let input = req.get("input");
        let truthy = |k: &str| input.and_then(|i| i.get(k)).and_then(Value::as_str).filter(|s| !s.is_empty());
        if asked.lang.as_deref().is_none_or(str::is_empty)
            && let Some(l) = truthy("lang")
        {
            asked.lang = Some(l.into());
        }
        if asked.task == Some(Task::Cap(Cap::Image)) && truthy("image").is_some() {
            asked.edit = Some(true);
        }
        let found: Resolved = match self.hf_fit(&asked) {
            None => Resolved { need: asked.clone(), why: None },
            Some(fit) => {
                let x: Resolved = resolve(app.clone(), asked.clone(), fit).await;
                x
            }
        };
        let lease = match self.grant_after(cx, &app, asked, prio, found) {
            Reply::Ok(g) => g.lease,
            Reply::Declined(d) => return Ok(Reply::Declined(d)),
        };
        self.leases.push(lease.clone());
        let lease_id: String = lease.id.clone();
        let (s0, h0) = match self.begin(cx, &lease, &req) {
            Ok(x) => x,
            Err(no) => {
                self.leases.retain(|x| x.id != lease.id);
                return Ok(Reply::Declined(no));
            }
        };
        let mut s: Serving = s0;
        let mut held: Option<Held> = Some(h0);
        let mut got: Got = Got::Begin;
        loop {
            let todo: Option<Todo> = self.serve(cx, &mut s, got.clone());
            if todo.is_none() {
                break;
            }
            got = act(todo.clone(), held.take(), cx.parts()).await;
        }
        self.leases.retain(|x| x.id != lease_id);
        let mut r: Response = s.done.take().unwrap_or_else(|| Reply::Declined(failed("the request was lost")));
        let mut job: Option<English> = self.english(cx, &app, prio, &mut r);
        loop {
            if !self.segment(cx, &mut job, &mut r, &mut s, &mut held) {
                break;
            }
            let mut seg: Got = Got::Begin;
            loop {
                let todo: Option<Todo> = self.serve(cx, &mut s, seg.clone());
                if todo.is_none() {
                    break;
                }
                seg = act(todo.clone(), held.take(), cx.parts()).await;
            }
            self.segment_done(&mut job, &mut s, &mut r);
        }
        Ok(r)
    }

    /// A caller app went away: its leases and pipelines go with it (no wait for the TTL).
    #[client(role = "door")]
    #[allow(non_snake_case)]
    pub fn dropApp(&mut self, cx: &Cx, app: String) -> aio::Result {
        as_itself(cx, "dropApp", &app)?;
        app_ok(&app)?;
        self.leases.retain(|x| x.app != app);
        self.sessions.retain(|x| x.app != app);
        Ok(())
    }

    /// A caller app stayed away: nobody reads what its queued requests would make, so they are
    /// cancelled. A running one ends by itself, and one asked over the OpenAI address under the
    /// same name has its own connection.
    #[client(role = "door")]
    #[allow(non_snake_case)]
    pub fn dropQueued(&mut self, cx: &Cx, app: String) -> aio::Result {
        as_itself(cx, "dropQueued", &app)?;
        app_ok(&app)?;
        let queued = self.reqs.iter().filter(|r| r.app == app && r.status == Status::Queued);
        let ids: Vec<String> = queued.map(|r| r.id.clone()).collect();
        if !ids.is_empty() {
            cx.run(Effect::new("runs", move |b: Handle<Broker>| async move {
                ids.into_iter().filter(|id| !runs::heard(id)).for_each(|id| _ = b.cancel(id));
            }));
        }
        Ok(())
    }

    #[client]
    pub fn beat(&mut self, cx: &Cx, lease_id: String) -> aio::Result<bool> {
        let now = cx.now() as u64;
        let l = self.leases.iter_mut().find(|x| x.id == lease_id);
        Ok(l.map(|l| l.beat = now).is_some())
    }

    #[client]
    pub fn release(&mut self, lease_id: String) {
        self.leases.retain(|x| x.id != lease_id);
        // A pipeline is the stages it still holds.
        let ids: BTreeSet<String> = self.leases.iter().map(|l| l.id.clone()).collect();
        self.sessions = sessions_after(&self.sessions, &ids);
    }

    /// Expire leases whose app stopped beating (crash, sleep, network).
    #[every("5s")]
    pub fn sweep(&mut self, cx: &Cx) {
        let busy: BTreeSet<&str> = self.reqs.iter().filter(|r| live(r)).map(|r| r.model.as_str()).collect();
        let loaded: BTreeSet<&str> = self.pool.models.iter().filter(|m| m.loaded).map(|m| m.id.as_str()).collect();
        let told: BTreeSet<String> =
            self.told.iter().filter(|id| busy.contains(id.as_str()) || loaded.contains(id.as_str())).cloned().collect();
        self.told = told;
        let now = cx.now() as u64;
        self.trim(now);
        if self.leases.iter().any(|x| now.saturating_sub(x.beat) > LEASE_TTL_MS) {
            self.leases.retain(|x| now.saturating_sub(x.beat) <= LEASE_TTL_MS);
        }
        let ids: BTreeSet<String> = self.leases.iter().map(|l| l.id.clone()).collect();
        self.sessions = sessions_after(&self.sessions, &ids);
        // What a cut-off call left in memory goes with it.
        cx.run(Effect::new("runs", |b: Handle<Broker>| async move {
            runs::keep_only(|| b.state().reqs.iter().filter(|r| live(r)).map(|r| r.id.clone()).collect());
        }));
    }

    #[client]
    #[redact]
    #[mode(parallel)]
    #[long]
    pub async fn run(&mut self, cx: &Cx, lease_id: String, req: Value) -> aio::Result<Response> {
        let Some(lease) = self.leases.iter().find(|x| x.id == lease_id).cloned() else {
            return Ok(Reply::Declined(failed("lease expired — connect again")));
        };
        let (s0, h0) = match self.begin(cx, &lease, &req) {
            Ok(x) => x,
            Err(no) => return Ok(Reply::Declined(no)),
        };
        let mut s: Serving = s0;
        let mut held: Option<Held> = Some(h0);
        let mut got: Got = Got::Begin;
        loop {
            let todo: Option<Todo> = self.serve(cx, &mut s, got.clone());
            if todo.is_none() {
                break;
            }
            got = act(todo.clone(), held.take(), cx.parts()).await;
        }
        Ok(s.done.take().unwrap_or_else(|| Reply::Declined(failed("the request was lost"))))
    }

    /// Hold a running media request between sampler steps (its weights stay loaded), or resume
    /// it. false: no live media request `id`, or nothing held. `pause` on the wire, as aio's;
    /// `pause_request` in Rust, where `Handle::pause` has the name.
    #[client]
    #[name("pause")]
    pub async fn pause_request(&mut self, cx: &Cx, id: String, on: bool) -> aio::Result<bool> {
        if !owns(cx, "pause", &self.reqs, &id)? || !self.reqs.iter().any(|r| live_media(r, &id)) {
            return Ok(false);
        }
        let held: bool = aipro_engines::media::pause(on).await;
        if held && let Some(r) = self.reqs.iter_mut().find(|r| live_media(r, &id)) {
            r.note = if on { "paused".into() } else { String::new() };
        }
        Ok(held)
    }

    /// How much of a prompt a media model reads, by its own tokenizer.
    #[client]
    #[redact]
    #[mode(parallel)]
    pub async fn tokens(&mut self, model: String, prompt: String) -> aio::Result<TokenCount> {
        let n: Result<(u64, u64), String> = async move {
            let name = model.strip_prefix("media/").unwrap_or(&model);
            aipro_engines::media::tokens(name, &prompt).await
        }
        .await;
        let (count, limit) = n.map_err(Rejected::new)?;
        Ok(TokenCount { count, limit })
    }

    /// Fetch a model and what it needs ahead of first use; progress as stream pieces. false:
    /// already here.
    #[client]
    #[mode(parallel)]
    #[long]
    pub async fn download(&mut self, cx: &Cx, model: String) -> aio::Result<bool> {
        let got: Result<bool, String> = fetch_model(model, cx.parts()).await;
        got.map_err(Rejected::new)
    }

    /// The LoRAs aipro holds.
    #[client]
    #[mode(parallel)]
    pub async fn loras(&mut self) -> aio::Result<Vec<LoraFile>> {
        let l: Vec<LoraFile> = aipro_engines::weights::loras().await;
        Ok(l)
    }

    /// Fetch a LoRA by URL or owner/repo:file; progress as stream pieces.
    #[client]
    #[mode(parallel)]
    #[long]
    #[allow(non_snake_case)]
    pub async fn addLora(&mut self, cx: &Cx, source: String) -> aio::Result<LoraFile> {
        let tx = cx.parts();
        let got: Result<LoraFile, String> = async move {
            let got = throttled(tx, |n, _| format!("{:.0} MB", n as f64 / 1e6));
            aipro_engines::weights::add_lora(&source, &got).await
        }
        .await;
        got.map_err(Rejected::new)
    }

    #[client]
    #[mode(parallel)]
    #[allow(non_snake_case)]
    pub async fn removeLora(&mut self, name: String) -> aio::Result<bool> {
        let r: Result<bool, String> = async move { aipro_engines::weights::remove_lora(&name).await }.await;
        r.map_err(Rejected::new)
    }

    /// Stop a running request: the engine stops computing, not just waiting. false: none such.
    #[client]
    pub fn cancel(&mut self, cx: &Cx, id: String) -> aio::Result<bool> {
        if !owns(cx, "cancel", &self.reqs, &id)? {
            // Aipro's own address (the OpenAI handler, on a client's hang-up) cancels an id no
            // request has yet: its model was still being looked up (an `hf:` fetch). `begin`
            // refuses it then; it never runs for nobody. An app or the door (a caller with a
            // role) naming an id that is not its own has nothing to remember: its next request
            // may use that id.
            if cx.role().is_none() && !self.reqs.iter().any(|r| r.id == id) {
                runs::cancel_before_begin(&id);
            }
            return Ok(false);
        }
        self.cancelling.insert(id.clone()); // a queued one leaves at its next look
        cx.run(Effect::new("runs", move |_: Handle<Broker>| async move { runs::cancel(&id) }));
        Ok(true)
    }

    /// What the pool says of its models, defaults and runtimes.
    pub fn see_pool(&mut self, facts: PoolFacts) {
        self.pool = facts;
    }

    /// What the pool says of the hardware.
    pub fn see_hw(&mut self, at: u64, hw: Hw, reserves: Reserves) {
        self.pool.at = at;
        self.pool.hw = hw;
        self.pool.reserves = reserves;
    }

    /// Move an app up (-1) or down (+1) the user's order.
    pub fn move_app(&mut self, id: String, dir: isize) -> aio::Result {
        app_ok(&id)?;
        ensure!(dir == -1 || dir == 1, "-1 (up) or 1 (down)");
        self.policy.order = moved(&self.full_order(None), &id, dir);
        Ok(())
    }

    /// Pause / resume an app: paused, it gets no new work.
    pub fn pause_app(&mut self, id: String, on: bool) -> aio::Result {
        app_ok(&id)?;
        self.policy.paused.retain(|x| *x != id);
        if on {
            self.policy.paused.push(id);
        }
        Ok(())
    }

    /// Serve only this app (None: everyone again).
    pub fn solo_app(&mut self, id: Option<String>) -> aio::Result {
        if let Some(id) = &id {
            app_ok(id)?;
        }
        self.policy.solo = id;
        Ok(())
    }

    /// Drop an app from the list (it comes back, last, when it calls again).
    pub fn forget_app(&mut self, id: String) -> aio::Result {
        app_ok(&id)?;
        self.apps.remove(&id);
        self.policy.order.retain(|x| *x != id);
        self.policy.paused.retain(|x| *x != id);
        if self.policy.solo.as_deref() == Some(id.as_str()) {
            self.policy.solo = None;
        }
        self.reqs.retain(|r| r.app != id || live(r)); // running ones finish
        self.share.pass.remove(&id);
        Ok(())
    }

    pub fn set_max_parallel(&mut self, n: u32) -> aio::Result {
        ensure!(n >= 1, "≥ 1");
        self.max_parallel = n;
        Ok(())
    }

    /// Longest a request may queue before it is dropped (at most a day).
    pub fn set_max_wait(&mut self, ms: u64) -> aio::Result {
        ensure!((60_000..=DAY_MS).contains(&ms), "1 min … 1 day, in ms");
        self.max_wait_ms = ms;
        Ok(())
    }

    /// Move a queued request to the front (+1) or behind the others (-1).
    pub fn reorder(&mut self, id: String, dir: isize) -> aio::Result {
        ensure!(dir == 1 || dir == -1, "1 (to the front) or -1 (to the back)");
        let queued = |r: &Req| r.status == Status::Queued;
        let boosts: Vec<i64> =
            self.reqs.iter().filter(|x| queued(x) && x.id != id).map(|x| x.boost.unwrap_or(0)).collect();
        let Some(r) = self.reqs.iter_mut().find(|x| x.id == id && queued(x)) else { reject!("no queued request {id}") };
        r.boost = Some(match dir {
            1 => boosts.iter().copied().max().unwrap_or(0).max(0) + 1,
            _ => boosts.iter().copied().min().unwrap_or(0).min(0) - 1,
        });
        Ok(())
    }

    /// Drop every finished request from the list.
    pub fn clear_done(&mut self) {
        self.reqs.retain(live);
    }
}

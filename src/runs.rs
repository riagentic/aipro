//! Requests in flight, beside the broker's state: what each was asked (its input enters the log
//! once, with the call), its engine run, what it says while it runs, and the queue's wake-up. The
//! broker's awaited futures use these; its methods never do.
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::Duration;

use aio::serde_json::Value;
use aipro_contract::{Cap, Chunk, Input};
use aipro_engines::run::{Progress, RunCtx};
use aipro_pick::models::Model;
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;

/// A request's input, held from its first await until it ends.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub struct Held {
    pub id: String,
    pub input: Input,
    pub params: BTreeMap<String, Value>,
}

/// What its engine run needs besides the input.
#[derive(Clone, Debug)]
pub struct Spec {
    pub model: Model,
    pub endpoint: String,
    pub task: Cap,
    pub in_use: Vec<String>,
    pub remote: bool,
}

/// A progress step, as the engine said it, and when.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub struct Said {
    pub at: u64,
    pub p: aipro_contract::Progress,
    pub fits_gpu: Option<bool>,
}

/// What a run said since the last batch: its caller's pieces and its progress, in order, and its
/// end once it came (`Err`: why it failed, "cancelled" when it was stopped).
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    pub chunks: Vec<Chunk>,
    pub said: Vec<Said>,
    pub end: Option<Result<Value, String>>,
}

enum Ev {
    Chunk(Chunk),
    Said(Said),
    End(Result<Value, String>),
}

#[derive(Default)]
struct Run {
    held: Option<Held>,
    rx: Option<mpsc::UnboundedReceiver<Ev>>,
    task: Option<tokio::task::AbortHandle>,
    last: Option<Instant>,
    /// In-process listeners (the OpenAI address): every piece, as it comes.
    subs: Vec<mpsc::UnboundedSender<Chunk>>,
}

static RUNS: LazyLock<Mutex<HashMap<String, Run>>> = LazyLock::new(Mutex::default);
static WAKE: LazyLock<watch::Sender<u64>> = LazyLock::new(|| watch::Sender::new(0));

fn runs() -> MutexGuard<'static, HashMap<String, Run>> {
    RUNS.lock().unwrap_or_else(|e| e.into_inner())
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

pub fn hold(h: Held) {
    let id = h.id.clone();
    runs().entry(id).or_default().held = Some(h);
}

/// Every piece request `id` streams from now on (subscribe before asking).
pub fn subscribe(id: &str) -> mpsc::UnboundedReceiver<Chunk> {
    let (tx, rx) = mpsc::unbounded_channel();
    runs().entry(id.into()).or_default().subs.push(tx);
    rx
}

/// Room or a slot may have freed: every waiting request looks again.
pub fn kick() {
    WAKE.send_modify(|n| *n = n.wrapping_add(1));
}

/// Wait `ms`, or less when [`kick`]ed.
pub async fn nap(ms: u64) {
    let mut woke = WAKE.subscribe();
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_millis(ms)) => {}
        _ = woke.changed() => {}
    }
}

pub type Emit = Arc<dyn Fn(Chunk) + Send + Sync>;

/// Run `work` as request (or job) `id`: what it emits and says is read with [`next`].
fn spawn<F>(id: &str, work: impl FnOnce(Emit, Arc<dyn Fn(Said) + Send + Sync>) -> F)
where
    F: Future<Output = Result<Value, String>> + Send + 'static,
{
    let (tx, rx) = mpsc::unbounded_channel();
    let mut all = runs();
    let run = all.entry(id.into()).or_default();
    let subs = run.subs.clone();
    let (said, piece) = (tx.clone(), tx.clone());
    let emit: Emit = Arc::new(move |c: Chunk| {
        subs.iter().for_each(|s| _ = s.send(c.clone()));
        _ = piece.send(Ev::Chunk(c));
    });
    let work = work(emit, Arc::new(move |s| _ = said.send(Ev::Said(s))));
    let task = tokio::spawn(async move { _ = tx.send(Ev::End(work.await)) });
    run.task = Some(task.abort_handle());
    run.rx = Some(rx);
}

/// Start request `id`'s engine run on its held input.
pub fn start(id: &str, spec: Spec) -> Result<(), String> {
    let held = runs().get(id).and_then(|r| r.held.clone()).ok_or("the request was lost (aipro restarted?)")?;
    spawn(id, move |emit, say| {
        let ctx = RunCtx {
            model: spec.model,
            endpoint: spec.endpoint,
            task: spec.task,
            input: held.input,
            params: held.params,
            progress: Arc::new(move |p: Progress| say(Said { at: now_ms(), p: p.p, fits_gpu: p.fits_gpu })),
            chunk: emit,
            in_use: spec.in_use,
            remote: spec.remote,
        };
        async move {
            let out = crate::world::run(ctx).await?;
            aio::serde_json::to_value(out).map_err(|e| e.to_string())
        }
    });
    Ok(())
}

/// Start job `id` (a download): its pieces are read with [`next`], its end is its value.
pub fn job<F>(id: &str, work: impl FnOnce(Emit) -> F)
where
    F: Future<Output = Result<Value, String>> + Send + 'static,
{
    spawn(id, |emit, _| work(emit));
}

/// What request `id`'s run said since the last batch: at once for the first piece, then at most
/// one batch per `window_ms`, so a fast stream commits a few times a second, not per token.
pub async fn next(id: String, window_ms: u64) -> Batch {
    let (rx, last) = match runs().get_mut(&id) {
        Some(r) => (r.rx.take(), r.last),
        None => (None, None),
    };
    let Some(mut rx) = rx else { return Batch { end: Some(Err("the request was lost".into())), ..Batch::default() } };
    let mut b = Batch::default();
    let take = |ev: Option<Ev>, b: &mut Batch| match ev {
        Some(Ev::Chunk(c)) => b.chunks.push(c),
        Some(Ev::Said(s)) => b.said.push(s),
        Some(Ev::End(r)) => b.end = Some(r),
        // the run was dropped: stopped by a cancel
        None => b.end = Some(Err("cancelled".into())),
    };
    take(rx.recv().await, &mut b);
    let until = last.map(|l| l + Duration::from_millis(window_ms));
    while b.end.is_none() {
        match until {
            Some(u) if u > Instant::now() => match tokio::time::timeout_at(u, rx.recv()).await {
                Ok(ev) => take(ev, &mut b),
                Err(_) => break,
            },
            _ => match rx.try_recv() {
                Ok(ev) => take(Some(ev), &mut b),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => take(None, &mut b),
            },
        }
    }
    if let Some(r) = runs().get_mut(&id) {
        r.rx = (b.end.is_none()).then_some(rx);
        r.last = Some(Instant::now());
    }
    b
}

/// Stop request `id`'s engine run (dropping it stops the engine's work).
pub fn cancel(id: &str) {
    if let Some(t) = runs().get_mut(id).and_then(|r| r.task.take()) {
        t.abort();
    }
    kick();
}

/// Request `id` ended: its input, run and listeners go.
pub fn forget(id: &str) {
    if let Some(t) = runs().remove(id).and_then(|r| r.task) {
        t.abort();
    }
    kick();
}

/// Every request but `live` ended: what a cut-off call left behind goes.
pub fn keep_only(live: &[String]) {
    runs().retain(|id, r| {
        let keep = live.contains(id) || r.held.is_none();
        if !keep && let Some(t) = &r.task {
            t.abort();
        }
        keep
    });
}

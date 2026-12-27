//! Requests in flight, beside the broker's state: what each was asked, its engine run, what it
//! says while it runs, and the queue's wake-up. The broker's awaited futures use these; its methods
//! only to remember a cancel that came before the request began. A run's pieces go straight to its
//! caller ([`aio::Parts`]) and to in-process listeners
//! (the OpenAI address); only its progress comes back to the broker, for the panel's row.
use std::collections::{BTreeMap, HashMap, VecDeque};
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

/// What a run said since the last batch (its progress steps that changed something), and its
/// end once it came (`Err`: why it failed, "cancelled" when it was stopped).
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    pub said: Vec<Said>,
    pub end: Option<Result<Value, String>>,
}

enum Ev {
    Said(Said),
    End(Result<Value, String>),
}

/// The panel's row of a request takes its progress at most this often.
pub const ROW_MS: u64 = 2_000;

#[derive(Default)]
struct Run {
    held: Option<Held>,
    rx: Option<mpsc::UnboundedReceiver<Ev>>,
    task: Option<tokio::task::AbortHandle>,
    /// When its last batch went back, and the progress step it ended on.
    last: Option<(Instant, aipro_contract::Progress)>,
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

/// Whether an in-process listener (an OpenAI caller, on its own connection) still waits for `id`.
pub fn heard(id: &str) -> bool {
    runs().get(id).is_some_and(|r| r.subs.iter().any(|s| !s.is_closed()))
}

/// A piece of request `id` from before its run (why it waits), to its in-process listeners.
pub fn tell(id: &str, c: Chunk) {
    if let Some(r) = runs().get(id) {
        r.subs.iter().for_each(|s| _ = s.send(c.clone()));
    }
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

/// A run's pieces, as they come: to whoever listens in-process (the OpenAI address: every kind),
/// then to its caller (an aio app: the kinds it has always known).
pub fn emit_to(caller: aio::Parts, subs: Vec<mpsc::UnboundedSender<Chunk>>) -> Emit {
    Arc::new(move |c: Chunk| {
        subs.iter().for_each(|s| _ = s.send(c.clone()));
        if c.classic() {
            caller.send(c);
        }
    })
}

/// Start request `id`'s engine run on its held input: its pieces to `caller`, its progress and
/// end read with [`next`].
pub fn start(id: &str, spec: Spec, caller: aio::Parts) -> Result<(), String> {
    let (tx, rx) = mpsc::unbounded_channel();
    let mut all = runs();
    let run = all.get_mut(id).filter(|r| r.held.is_some()).ok_or("the request was lost (aipro restarted?)")?;
    let held = run.held.clone().expect("held");
    let emit = emit_to(caller, run.subs.clone());
    let say = tx.clone();
    let work = {
        let ctx = RunCtx {
            model: spec.model,
            endpoint: spec.endpoint,
            task: spec.task,
            input: held.input,
            params: held.params,
            progress: Arc::new(move |p: Progress| {
                _ = say.send(Ev::Said(Said { at: now_ms(), p: p.p, fits_gpu: p.fits_gpu }))
            }),
            chunk: emit,
            in_use: spec.in_use,
            remote: spec.remote,
        };
        async move {
            let out =
                crate::world::run(ctx).await.and_then(|o| aio::serde_json::to_value(o).map_err(|e| e.to_string()));
            _ = tx.send(Ev::End(out));
        }
    };
    run.task = Some(tokio::spawn(work).abort_handle());
    run.rx = Some(rx);
    Ok(())
}

/// What request `id`'s run said that changes its row, for the panel: at once the first time,
/// then at most every [`ROW_MS`]; at once its end. A step that changes nothing is not news.
pub async fn next(id: String) -> Batch {
    let (rx, mut last) = match runs().get_mut(&id) {
        Some(r) => (r.rx.take(), r.last.clone()),
        None => (None, None),
    };
    let Some(mut rx) = rx else { return Batch { end: Some(Err("the request was lost".into())), ..Batch::default() } };
    let due = last.as_ref().map_or_else(Instant::now, |(at, _)| *at + Duration::from_millis(ROW_MS));
    let mut b = Batch::default();
    while b.end.is_none() {
        let ev = match b.said.is_empty() {
            true => rx.recv().await,
            false => match tokio::time::timeout_at(due, rx.recv()).await {
                Ok(ev) => ev,
                Err(_) => break,
            },
        };
        match ev {
            Some(Ev::Said(s)) if last.as_ref().is_none_or(|(_, p)| *p != s.p) => {
                last = Some((Instant::now(), s.p.clone()));
                b.said.push(s);
            }
            Some(Ev::Said(_)) => {}
            Some(Ev::End(r)) => b.end = Some(r),
            // the run was dropped: stopped by a cancel
            None => b.end = Some(Err("cancelled".into())),
        }
    }
    if let Some(r) = runs().get_mut(&id) {
        r.rx = b.end.is_none().then_some(rx);
        r.last = last.map(|(_, p)| (Instant::now(), p));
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

/// Requests cancelled before they began: their caller hung up while its model was looked up (an
/// `hf:` fetch may take minutes), so no request had begun and nothing could be stopped then.
/// Bounded, and only until the request begins or that long: a stale one never outlives it.
static PRE: LazyLock<Mutex<VecDeque<(String, Instant)>>> = LazyLock::new(Mutex::default);
const PRE_MS: u128 = 30 * 60_000;
const PRE_KEEP: usize = 256;

/// `id` was cancelled before it began: `begin` refuses it when it comes.
pub fn cancel_before_begin(id: &str) {
    let mut pre = PRE.lock().unwrap_or_else(|e| e.into_inner());
    pre.retain(|(x, at)| x != id && at.elapsed().as_millis() < PRE_MS);
    if pre.len() >= PRE_KEEP {
        pre.pop_front();
    }
    pre.push_back((id.into(), Instant::now()));
}

/// Whether `id` was cancelled before it began; forgotten as it is asked (one request, a cancel
/// is used once), so an id its caller reuses later is a new request.
pub fn cancelled_before_begin(id: &str) -> bool {
    let mut pre = PRE.lock().unwrap_or_else(|e| e.into_inner());
    let at = pre.iter().position(|(x, _)| x == id);
    at.is_some_and(|i| pre.remove(i).is_some())
}

/// Request `id` ended: its input, run and listeners go.
pub fn forget(id: &str) {
    if let Some(t) = runs().remove(id).and_then(|r| r.task) {
        t.abort();
    }
    kick();
}

/// Listeners of request `id` gone before it was begun (refused, hung up): its entry goes. One
/// begun ends by itself.
pub fn unheard(id: &str) {
    let mut all = runs();
    if all.get(id).is_some_and(|r| r.held.is_none()) {
        all.remove(id);
    }
}

/// Every request but the `live` ones ended: what a cut-off call left behind goes. Asked with the
/// runs held: a request is live in the broker before its input is held, so one that begins
/// meanwhile is kept.
pub fn keep_only(live: impl FnOnce() -> Vec<String>) {
    let mut all = runs();
    let live = live();
    all.retain(|id, r| {
        let keep = live.contains(id) || r.held.is_none();
        if !keep && let Some(t) = &r.task {
            t.abort();
        }
        keep
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn held(id: &str) -> Held {
        Held { id: id.into(), input: Input::default(), params: BTreeMap::new() }
    }

    /// The sweep reads `live` while it holds the runs, so a request the broker began afterwards is
    /// not in `live`: it is recognized by its input not being held yet. One that is held and not
    /// live is a cut-off call's leftover, and its work stops.
    #[tokio::test]
    async fn the_sweep_stops_a_leftover_and_spares_a_request_that_began_meanwhile() {
        let _ = subscribe("new"); // an OpenAI caller's subscription, before its `begin`
        hold(held("live"));
        hold(held("gone"));
        let went = Arc::new(AtomicBool::new(false));
        let w = went.clone();
        let t = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            w.store(true, Ordering::SeqCst);
        });
        runs().get_mut("gone").unwrap().task = Some(t.abort_handle());
        keep_only(|| vec!["live".into()]);
        let left: BTreeSet<String> = runs().keys().cloned().collect();
        let want: BTreeSet<String> = ["live", "new"].map(String::from).into();
        assert_eq!(left, want, "a request that began meanwhile was cut off");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!went.load(Ordering::SeqCst), "a leftover run's work went on");
        forget("live");
        runs().remove("new");
    }
}

//! The door's side of each call (aio's `src/server/door-io.server.ts`): the local aipro reached as
//! a peer on this machine (`aipro-remote`, its door role), its pieces handed on, and the keys
//! aipro issued.
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use aio::Rejected;
use aio::peer::Peer;
use aio::serde_json::{Value, json};
use aio::sync::Remote;
use aipro_sched::remote::{DOOR, Key, app_of};
use tokio::sync::mpsc;

use super::lock;
use crate::broker::Broker;

pub const OFF: &str = "aipro is not running on that machine";

/// The remote app a key belongs to, or `None`. Keys are re-read at most every 2 s: a revoke
/// takes hold within that.
pub fn app_of_key(key: &str) -> Option<String> {
    static KEYS: Mutex<Option<(Instant, Vec<Key>)>> = Mutex::new(None);
    let mut keys = lock(&KEYS);
    if keys.as_ref().is_none_or(|(at, _)| at.elapsed() > Duration::from_secs(2)) {
        let text = std::fs::read_to_string(aipro_io::paths::remote_keys()).unwrap_or_default();
        *keys = Some((Instant::now(), aio::serde_json::from_str(&text).unwrap_or_default()));
    }
    app_of(&keys.as_ref()?.1, key)
}

/// The local aipro (`None`: not running), at the data aipro started the door with.
pub fn aipro() -> Option<Peer> {
    Peer::at("aipro", std::env::var_os("AIPRO_DATA")?, DOOR).ok().flatten()
}

/// A broker call with a plain answer (`fallback` when aipro is not there).
pub async fn call(fallback: Value, method: &str, args: Value) -> aio::Result<Value> {
    match aipro() {
        Some(p) => p.call("broker", method, args).await,
        None => Ok(fallback),
    }
}

/// A relayed call as the door's method takes it, one step at a time.
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// A piece (progress, text), handed on as it came.
    Piece(Value),
    /// Its answer, or why it was refused.
    End(Result<Value, String>),
    /// aipro is not running.
    Off,
}

impl Step {
    /// A piece goes to the caller (true); an end stays (false).
    pub fn sent(&self, cx: &aio::Cx) -> bool {
        match self {
            Step::Piece(p) => {
                _ = cx.part(p);
                true
            }
            _ => false,
        }
    }

    /// The end of a call whose Response carries "aipro is off".
    pub fn answer(self) -> aio::Result<Value> {
        match self {
            Step::End(r) => r.map_err(Rejected::new),
            Step::Off => Ok(json!({ "v": 1, "ok": false, "kind": "unsupported", "reason": OFF })),
            Step::Piece(_) => Err(Rejected::new("the call ended early")),
        }
    }

    /// The end of a long call with no Response to carry "aipro is off": it refuses.
    pub fn work(self) -> aio::Result<Value> {
        match self {
            Step::Off => Err(Rejected::new(OFF)),
            s => s.answer(),
        }
    }
}

/// The steps of the relayed calls under way, by the door call's id.
static FLOWS: LazyLock<Mutex<HashMap<String, mpsc::UnboundedReceiver<Step>>>> = LazyLock::new(Default::default);

/// aipro's broker as the door's copy of it: the one link that streams a call's pieces.
async fn broker() -> Option<Remote<Broker>> {
    static UP: LazyLock<tokio::sync::Mutex<Option<Remote<Broker>>>> = LazyLock::new(Default::default);
    let mut up = UP.lock().await;
    if let Some(b) = up.as_ref().filter(|b| b.online()) {
        return Some(b.clone());
    }
    *up = None;
    let b = aipro()?.cell::<Broker>().await.ok()?;
    *up = Some(b.clone());
    Some(b)
}

/// Whose live request `id` is, as the door's copy of the broker shows it (remote apps' work
/// only); `None`: no live request of that id is in sight.
pub async fn owner(id: String) -> Option<String> {
    let b = broker().await?;
    let s = b.state();
    s.reqs.iter().find(|r| r.id == id && aipro_contract::LIVE.contains(&r.status)).map(|r| r.app.clone())
}

/// Broker call `method`(`args`) handed on as door call `id`: its first step. Its pieces stream back
/// as steps ([`next`]), its answer last.
pub async fn relay(id: String, method: &'static str, args: Value) -> Step {
    let Some(b) = broker().await else { return Step::Off };
    let (tx, rx) = mpsc::unbounded_channel();
    let pieces = tx.clone();
    match b.stream(method, args, move |p: Value| _ = pieces.send(Step::Piece(p))) {
        Ok(end) => _ = tokio::spawn(async move { _ = tx.send(Step::End(end.await.map_err(|e| e.why))) }),
        Err(e) => return Step::End(Err(e.why)),
    }
    lock(&FLOWS).insert(id.clone(), rx);
    next(id).await
}

/// Door call `id`'s next step; its end lets it go.
pub async fn next(id: String) -> Step {
    let lost = || Step::End(Err("the call was lost".into()));
    let Some(mut rx) = lock(&FLOWS).remove(&id) else { return lost() };
    let step = rx.recv().await.unwrap_or_else(lost);
    if matches!(step, Step::Piece(_)) {
        lock(&FLOWS).insert(id, rx);
    }
    step
}

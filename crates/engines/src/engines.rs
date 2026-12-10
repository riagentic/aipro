//! Own engines — model hosts aipro supervises. Each: info (+ its models), run, start, stop, unload.

use aipro_contract::Output;
use aipro_io::paths;
use aipro_pick::models::Model;
use aipro_sched::engine::{EngineInfo, EngineState};
use tokio::task::JoinSet;

use crate::BoxFut;
use crate::run::RunCtx;

/// An engine. Its state lives with it (a `static`); every method may run concurrently with any
/// other, and a dropped future must leave nothing half done.
pub trait Engine: Send + Sync {
    /// Its runtime id (`aipro_pick::models::RuntimeId`), also its processes' name prefix.
    fn id(&self) -> &'static str;
    /// Its state and models now — quick: the pool asks every refresh, the referee every placement.
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>>;
    /// One request. Output files carry `blob: ""` (`run::run` publishes them for a remote caller).
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>>;
    fn start(&self) -> BoxFut<'_, Result<(), String>>;
    fn stop(&self) -> BoxFut<'_, ()>;
    /// Free one model; engines holding one model at a time just stop.
    fn unload<'a>(&'a self, id: &'a str) -> BoxFut<'a, ()> {
        let _ = id;
        self.stop()
    }
}

static ENGINES: &[&dyn Engine] = &[
    &crate::llama::LLAMA,
    &crate::whisper::WHISPER,
    &crate::speech::SPEECH,
    &crate::music::MUSIC,
    &crate::colorize::COLORIZE,
    &crate::forecast::FORECAST,
    &crate::media::MEDIA,
];

pub fn engines() -> &'static [&'static dyn Engine] {
    ENGINES
}

pub fn engine_for(id: &str) -> Option<&'static dyn Engine> {
    engines().iter().find(|e| e.id() == id).copied()
}

/// Every engine's snapshot, in order; one failing engine never hides the others.
pub async fn scan_engines() -> (Vec<EngineInfo>, Vec<Model>) {
    let mut set = JoinSet::new();
    for (i, e) in engines().iter().enumerate() {
        set.spawn(async move { (i, e.info().await) });
    }
    let mut all: Vec<_> = engines().iter().map(|e| broken(e.id(), "stopped unexpectedly".into())).collect();
    while let Some(r) = set.join_next().await {
        if let Ok((i, r)) = r {
            all[i] = r.unwrap_or_else(|err| broken(engines()[i].id(), err));
        }
    }
    let models = all.iter_mut().flat_map(|x| std::mem::take(&mut x.1)).collect();
    (all.into_iter().map(|x| x.0).collect(), models)
}

fn broken(id: &str, note: String) -> (EngineInfo, Vec<Model>) {
    let info = EngineInfo {
        id: id.into(),
        name: id.into(),
        tasks: vec![],
        state: EngineState::Error,
        note,
        home: String::new(),
        adopted: false,
        startable: false,
        loaded: vec![],
        log: vec![],
    };
    (info, vec![])
}

/// End engines a previous aipro left running (crash, kill -9): the `stale` pid files, a
/// `proc::stale_pid_files` taken before any of them could be this aipro's own.
pub async fn reap_all(stale: &[(String, String)]) {
    for e in engines() {
        aipro_io::proc::reap_stale(&paths::run(), stale, e.id()).await;
    }
}

/// Stop every engine (aipro shutting down).
pub async fn stop_all() {
    let mut set = JoinSet::new();
    for e in engines() {
        set.spawn(e.stop());
    }
    set.join_all().await;
}

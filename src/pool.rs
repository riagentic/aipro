//! pool: what this machine has (hardware, runtimes, own engines, models) and
//! the user's default model per task. Live data is re-probed every 2 s; only
//! `preferred`, `reserves`, `fits` and `events` are saved. The panel's alone:
//! a caller (an app, or the door) sees nothing of it and calls nothing.
use std::collections::{BTreeMap, HashMap};
use std::sync::{LazyLock, Mutex};

use aio::prelude::*;
use aipro_contract::{Task, TaskId};
use aipro_io::probe::Runtime;
use aipro_pick::defaults::recommended;
use aipro_pick::events::{Ev, logged, model_events};
use aipro_pick::models::{Model, RuntimeId, parse_lm_studio, parse_ollama, parse_open_ai};
use aipro_pick::taskdef::serves;
use aipro_runners::hw::{CTX_CHOICES, CTX_DEFAULT, GB, Hw, NO_HW, measured, steady_hw};
use aipro_runners::llama_plan::Fit;
use aipro_sched::engine::EngineInfo;

/// A download under way.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Download {
    #[serde(serialize_with = "aipro_contract::js::num")]
    pub pct: f64,
    pub note: String,
}

#[aio::cell(persist, shared, log_changes, custom_default, id = "pool", version = 7, visible = pool_for, diagnostics = false)]
#[serde(rename_all = "camelCase")]
pub struct Pool {
    #[transient]
    pub hw: Hw,
    #[transient]
    pub runtimes: Vec<Runtime>,
    #[transient]
    pub engines: Vec<EngineInfo>,
    #[transient]
    pub models: Vec<Model>,
    /// Task → the user's default model (over the recommended one).
    pub preferred: BTreeMap<TaskId, String>,
    /// GPU id → VRAM aipro never touches (unset: the display's 4 GB, else 0).
    pub reserves: BTreeMap<String, u64>,
    /// The most context (tokens) a model is loaded with.
    pub context: u64,
    #[transient]
    pub at: u64,
    /// Model / engine ids being loaded, unloaded, started, stopped.
    #[transient]
    pub busy: Vec<String>,
    /// Model id → a download under way.
    #[transient]
    pub downloads: BTreeMap<String, Download>,
    /// Loaded model id → when aipro first saw it loaded.
    #[transient]
    pub loaded_at: BTreeMap<String, u64>,
    /// Model id → what its loads needed beyond the plan.
    pub fits: BTreeMap<String, Fit>,
    /// What aipro did with its models, newest last.
    pub events: Vec<Ev>,
    /// When Activity was last cleared, epoch ms: requests that ended before it are not in it.
    pub cleared: u64,
    #[transient]
    pub error: Option<String>,
}

impl Default for Pool {
    fn default() -> Self {
        Self {
            hw: NO_HW,
            runtimes: vec![],
            engines: vec![],
            models: vec![],
            preferred: BTreeMap::new(),
            reserves: BTreeMap::new(),
            context: CTX_DEFAULT,
            at: 0,
            busy: vec![],
            downloads: BTreeMap::new(),
            loaded_at: BTreeMap::new(),
            fits: BTreeMap::new(),
            events: vec![],
            cleared: 0,
            error: None,
        }
    }
}

/// The panel's, never a caller's: a viewer with a role sees nothing; media models' catalog facts
/// stay here (the panel reads none of them, and every write would resend them).
fn pool_for(p: &Pool, who: &Caller) -> Pool {
    if who.role.is_some() {
        return Pool::default();
    }
    let models = p.models.iter().map(|m| Model { spec: None, ..m.clone() }).collect();
    Pool { models, ..p.clone() }
}

/// When each loaded model came in: kept while it stays loaded, `now` for a newcomer. Pure.
pub fn load_times(prev: &BTreeMap<String, u64>, models: &[Model], now: u64) -> BTreeMap<String, u64> {
    models.iter().filter(|m| m.loaded).map(|m| (m.id.clone(), prev.get(&m.id).copied().unwrap_or(now))).collect()
}

/// One entry per set of weights: while a twin's other runtime serves it (Ollama up), aipro's own
/// copy of the entry steps aside. Pure.
pub fn twins_once(models: &[Model]) -> Vec<Model> {
    let up = |id: &str| models.iter().any(|o| o.id == id && o.ready);
    models.iter().filter(|m| m.same.as_deref().is_none_or(|s| !up(s))).cloned().collect()
}

/// A snapshot taken as is (tests; a remote probe later).
#[aio::data]
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub hw: Hw,
    pub runtimes: Vec<Runtime>,
    pub models: Vec<Model>,
    pub at: u64,
    pub engines: Option<Vec<EngineInfo>>,
}

/// What a probe found that differs from the state it was compared with, and what to log.
#[aio::data]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Probed {
    pub hw: Option<Hw>,
    pub runtimes: Option<Vec<Runtime>>,
    pub engines: Option<Vec<EngineInfo>>,
    pub models: Option<Vec<Model>>,
    pub events: Vec<Ev>,
}

/// What the last probe saw.
struct Seen {
    hw: Hw,
    runtimes: Vec<Runtime>,
    engines: Vec<EngineInfo>,
    models: Vec<Model>,
}

/// Links to LM Studio's, Ollama's and t2v's models (one per aipro).
static ADOPT: LazyLock<aipro_io::adopt::Adopt> =
    LazyLock::new(|| aipro_io::adopt::Adopt::new(aio::paths::user_home(), aipro_io::paths::models()));

/// Each NVIDIA card's `(index, compute_cap)`, as last probed.
pub static CAPS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// Ollama's weights files (sha256) → their model names: a runner process names only the file.
fn ollama_blobs() -> HashMap<String, String> {
    let files = ADOPT.ollama_files();
    let sha = |f: &String| f.rsplit_once("sha256-").map(|(_, h)| h.to_string());
    files.iter().filter_map(|(name, f)| Some((sha(f)?, name.clone()))).collect()
}

/// The machine now (`aipro_io::probe::hardware`, with Ollama's blob names).
pub async fn hardware() -> aipro_io::probe::Probed {
    aipro_io::probe::hardware(&aipro_io::paths::run(), &ollama_blobs()).await
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// Probe the machine, its runtimes and engines; what differs from `seen`, and the model log.
async fn probe(seen: Seen, reserves: BTreeMap<String, u64>, ctx: u64) -> Probed {
    let blobs = crate::world::Blobs::app();
    let now = now_ms();
    if let Ok(b) = blobs {
        let home = aipro_io::paths::home().to_path_buf();
        _ = tokio::task::spawn_blocking(move || aipro_io::blobs::sweep_blobs(&b, &home, now)).await;
    }
    _ = tokio::task::spawn_blocking(move || ADOPT.adopt(now)).await;
    let probed = hardware().await;
    *CAPS.lock().unwrap_or_else(|e| e.into_inner()) = probed.caps;
    let hw = probed.hw;
    *aipro_io::proc::POLICY.write().unwrap_or_else(|e| e.into_inner()) =
        aipro_io::proc::Policy { hw: hw.clone(), reserves: reserves.clone(), ctx };
    let (ext, (mut engines, mut own)) = tokio::join!(aipro_io::probe::scan(), aipro_engines::engines::scan_engines());
    for e in crate::world::extra() {
        if let Ok((info, models)) = e.info().await {
            engines.push(info);
            own.extend(models);
        }
    }
    let mut found = own;
    if let Some(t) = &ext.ollama_tags {
        found.extend(parse_ollama(t, ext.ollama_ps.as_ref().unwrap_or(&aio::serde_json::Value::Null)));
    }
    if let Some(b) = &ext.lmstudio {
        found.extend(parse_lm_studio(b));
    }
    if let Some(b) = &ext.llamacpp {
        found.extend(parse_open_ai(b, RuntimeId::Llamacpp));
    }
    let files = ADOPT.ollama_files();
    let models: Vec<Model> = twins_once(&measured(&found, &hw))
        .into_iter()
        .map(|m| match files.get(&m.name).filter(|_| m.runtime == RuntimeId::Ollama) {
            Some(f) => Model { path: Some(f.clone()), real: Some(f.clone()), ..m },
            None => m,
        })
        .collect();
    let mut events = aipro_engines::events::drain();
    events.extend(model_events(&seen.models, &models, aipro_engines::events::why_of, now));
    let hw = steady_hw(&hw);
    Probed {
        hw: (hw != seen.hw).then_some(hw),
        runtimes: (ext.runtimes != seen.runtimes).then_some(ext.runtimes),
        engines: (engines != seen.engines).then_some(engines),
        models: (models != seen.models).then_some(models),
        events,
    }
}

/// Fetch catalog model `id`; progress into the pool as it comes, at most once a second.
async fn fetch(id: String) -> Result<(), String> {
    use aipro_engines::{acquire, download};
    let all = acquire::entries().await;
    let e = all.iter().find(|x| entry_id(x) == id).ok_or_else(|| format!("{id} is not in aipro's catalog"))?.clone();
    let said = Mutex::new(0u64);
    let (said, who) = (said, id.clone());
    let got = move |n: u64, total: u64| {
        let now = now_ms();
        let mut last = said.lock().unwrap_or_else(|e| e.into_inner());
        if now - *last < 1_000 {
            return;
        }
        *last = now;
        let pct = if total > 0 { n as f64 / total as f64 } else { 0.0 };
        let note = format!("{} of {}", crate::ui::fmt::gb(n), crate::ui::fmt::gb(total));
        if let Some(p) = crate::links::pool() {
            _ = p.downloading(who.clone(), Download { pct, note });
        }
    };
    let task = tokio::spawn(async move { download::fetch_model(&e, &all, &got).await.map_err(|err| (err, e)) });
    lock(&FETCHING).insert(id.clone(), task.abort_handle());
    let r = task.await;
    lock(&FETCHING).remove(&id);
    match r {
        Ok(r) => r.map_err(|(err, _)| err),
        // cancelled: drop the partial files (a network drop keeps them, to resume)
        Err(_) => {
            let all = acquire::entries().await;
            if let Some(e) = all.iter().find(|x| entry_id(x) == id) {
                download::drop_partial(e, &all).await;
            }
            Err(String::new())
        }
    }
}

/// Downloads under way, to cancel.
static FETCHING: LazyLock<Mutex<HashMap<String, tokio::task::AbortHandle>>> = LazyLock::new(Mutex::default);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A catalog entry's model id: `<engine>/<id>`.
pub fn entry_id(e: &aipro_media::catalog::Entry) -> String {
    let engine = aio::serde_json::to_value(e.engine).ok();
    format!("{}/{}", engine.as_ref().and_then(|v| v.as_str()).unwrap_or(""), e.id)
}

/// Load or unload `name` (an Ollama model, or an own engine's: it stops whole).
async fn load(
    engine: Option<String>,
    endpoint: String,
    name: String,
    on: bool,
    unloading: Vec<String>,
) -> Option<String> {
    unloading.iter().for_each(|id| aipro_engines::events::unload_why(id, "unloaded by you"));
    let r = match engine.as_deref().and_then(crate::world::engine_for) {
        Some(e) => {
            e.stop().await;
            Ok(())
        }
        None => aipro_io::probe::set_loaded(&endpoint, &name, on).await,
    };
    r.err()
}

#[aio::methods]
impl Pool {
    /// Re-probe the machine: write only what changed (each write resends the panel's view).
    #[every("2s")]
    #[mode(first)]
    pub async fn refresh(&mut self, cx: &Cx) -> aio::Result {
        let seen = Seen {
            hw: self.hw.clone(),
            runtimes: self.runtimes.clone(),
            engines: self.engines.clone(),
            models: self.models.clone(),
        };
        let p: Probed = probe(seen, self.reserves.clone(), self.context).await;
        if !p.events.is_empty() {
            self.events = logged(&self.events, &p.events);
        }
        let changed = p.hw.is_some() || p.runtimes.is_some() || p.engines.is_some() || p.models.is_some();
        if let Some(x) = p.hw {
            self.hw = x;
        }
        if let Some(x) = p.runtimes {
            self.runtimes = x;
        }
        if let Some(x) = p.engines {
            self.engines = x;
        }
        if let Some(x) = p.models {
            self.models = x;
        }
        if changed {
            self.at = cx.now() as u64;
        }
        let loaded_at = load_times(&self.loaded_at, &self.models, cx.now() as u64);
        if loaded_at != self.loaded_at {
            self.loaded_at = loaded_at;
        }
        Ok(())
    }

    /// Take a snapshot as is (tests; a remote probe later).
    pub fn apply(&mut self, snap: Snapshot) {
        self.hw = snap.hw;
        self.runtimes = snap.runtimes;
        self.models = snap.models;
        self.at = snap.at;
        self.engines = snap.engines.unwrap_or_default();
        self.loaded_at = load_times(&self.loaded_at, &self.models, snap.at);
    }

    /// What a model's load needed beyond its plan; None: the plan was right.
    pub fn remember_fit(&mut self, model_id: String, fit: Option<Fit>) {
        match fit {
            Some(f) => _ = self.fits.insert(model_id, f),
            None => _ = self.fits.remove(&model_id),
        }
    }

    /// Clear Activity: the model events go, and requests that ended by now no longer show in it
    /// (they stay in Requests).
    pub fn clear_activity(&mut self, cx: &Cx) {
        self.events.clear();
        self.cleared = cx.now().max(0) as u64;
    }

    /// VRAM this GPU keeps free for the OS, monitors and other programs.
    pub fn set_reserve(&mut self, gpu_id: String, bytes: u64) -> aio::Result {
        ensure!(bytes <= 256 * GB, "0–256 GB in bytes");
        self.reserves.insert(gpu_id, bytes);
        Ok(())
    }

    /// The context models are loaded with from now on; one in memory keeps its own.
    pub fn set_context(&mut self, tokens: u64) -> aio::Result {
        ensure!(CTX_CHOICES.contains(&tokens), "one of {CTX_CHOICES:?}");
        self.context = tokens;
        self.fits.clear(); // measured at the old size
        aipro_io::proc::POLICY.write().unwrap_or_else(|e| e.into_inner()).ctx = tokens;
        Ok(())
    }

    /// The task's default model; None (or the recommended one) = back to the recommended
    /// default, which then follows aipro's reviews.
    pub fn prefer(&mut self, task: TaskId, model_id: Option<String>) -> aio::Result {
        match model_id {
            Some(id) if recommended(task) != Some(id.as_str()) => {
                let able = self.models.iter().any(|m| m.id == id && serves(m, Task::Id(task)));
                ensure!(able, "{id} cannot do \"{}\"", task.as_str());
                self.preferred.insert(task, id);
            }
            _ => _ = self.preferred.remove(&task),
        }
        Ok(())
    }

    /// Load or unload one model (Ollama and own engines). Own engines unload by stopping.
    pub async fn set_loaded(&mut self, model_id: String, on: bool) -> aio::Result {
        let Some(m) = self.models.iter().find(|x| x.id == model_id).cloned() else {
            reject!("unknown model {model_id}")
        };
        let runtime = m.runtime.as_str();
        let own = self.engines.iter().any(|e| e.id == runtime);
        ensure!(own || m.runtime == RuntimeId::Ollama, "load/unload: Ollama and own engines only");
        ensure!(!(own && on), "{runtime} loads a model on its first request");
        let endpoint = self.runtimes.iter().find(|r| r.id == runtime).map(|r| r.endpoint.clone()).unwrap_or_default();
        // Own engines stop whole: every model they hold goes.
        let unloading: Vec<String> = match on {
            true => vec![],
            false => {
                let gone = |x: &&Model| x.loaded && (x.id == model_id || own && x.runtime == m.runtime);
                self.models.iter().filter(gone).map(|x| x.id.clone()).collect()
            }
        };
        self.busy.push(model_id.clone());
        self.error = None;
        let engine = own.then(|| runtime.to_string());
        let failed: Option<String> = load(engine, endpoint, m.name.clone(), on, unloading).await;
        if let Some(e) = failed {
            self.error = Some(format!("{} {model_id}: {e}", if on { "load" } else { "unload" }));
        }
        self.busy.retain(|x| *x != model_id);
        Ok(())
    }

    /// Download a catalog model into aipro's store, with progress.
    #[long]
    pub async fn download(&mut self, model_id: String) -> aio::Result {
        let m = self.models.iter().find(|x| x.id == model_id);
        ensure!(m.is_some_and(|m| m.download_b.is_some_and(|b| b > 0)), "{model_id} is not a download");
        if self.downloads.contains_key(&model_id) {
            return Ok(());
        }
        self.downloads.insert(model_id.clone(), Download { pct: 0.0, note: "starting".into() });
        self.error = None;
        let r: Result<(), String> = fetch(model_id.clone()).await;
        // a cancel says nothing; the files it left are gone
        if let Err(e) = r
            && !e.is_empty()
        {
            self.error = Some(format!("download {model_id}: {e}"));
        }
        self.downloads.remove(&model_id);
        Ok(())
    }

    /// A download's progress (its own fetch calls it).
    pub fn downloading(&mut self, model_id: String, d: Download) {
        if let Some(x) = self.downloads.get_mut(&model_id) {
            *x = d;
        }
    }

    pub fn cancel_download(&mut self, cx: &Cx, model_id: String) {
        cx.run(Effect::new("cancel_download", move |_: Handle<Pool>| async move {
            if let Some(t) = lock(&FETCHING).remove(&model_id) {
                t.abort();
            }
        }));
    }

    /// Delete a model aipro downloaded (never a linked one).
    pub async fn remove(&mut self, model_id: String) -> aio::Result {
        let m = self.models.iter().find(|x| x.id == model_id);
        let path = m.filter(|m| m.store == Some(aipro_pick::models::Store::Own)).and_then(|m| m.path.clone());
        let Some(path) = path else { reject!("{model_id} is not aipro's own — delete it where it came from") };
        ensure!(!m.is_some_and(|m| m.loaded), "{model_id} is in memory — unload it first");
        self.busy.push(model_id.clone());
        self.error = None;
        let r: Result<(), String> = async move { aipro_io::paths::remove_own(path.as_ref()).await.map(drop) }.await;
        if let Err(e) = r {
            self.error = Some(format!("delete {model_id}: {e}"));
        }
        self.busy.retain(|x| *x != model_id);
        Ok(())
    }

    /// Start or stop an own engine.
    pub async fn set_engine(&mut self, id: String, on: bool) -> aio::Result {
        let Some(e) = crate::world::engine_for(&id) else { reject!("unknown engine {id}") };
        self.busy.push(id.clone());
        self.error = None;
        let r: Result<(), String> = async move {
            match on {
                true => e.start().await,
                false => {
                    e.stop().await;
                    Ok(())
                }
            }
        }
        .await;
        if let Err(err) = r {
            self.error = Some(format!("{} {id}: {err}", if on { "start" } else { "stop" }));
        }
        self.busy.retain(|x| *x != id);
        Ok(())
    }
}

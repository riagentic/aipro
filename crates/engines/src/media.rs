//! media — images, video (long clips in passes, lip-sync), soundtracks and the best voices: one
//! Python worker (`py/media/engine.py`, in aipro's own uv venv; diffusers, a private ComfyUI,
//! EchoMimic, MMAudio) on the NVIDIA GPUs. The worker fits each model itself — resident on one card
//! or two, or streamed from RAM, float8 by default — and retries smaller when a card runs out;
//! aipro gives it each card's budget and one card's room from the referee. Models: folders in
//! aipro's store (t2v's copies linked in), else downloaded on first use. One job at a time;
//! cancelling stops the worker (the GPU really stops); pausing holds it between sampler steps.
//!
//! The worker's protocol, one JSON object per line: in `{id, op, …}` on stdin; out
//! `{id, ev: "ready" | "progress" | "log" | "error" | "done", …}` on stdout. Anything else it
//! prints is log.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Backend, Cap, CheckpointFamily, File, Input, Mode, Output};
use aipro_io::engine_src::materialise;
use aipro_io::paths;
use aipro_io::proc::{GRACE, POLICY, Proc, Spawn, failure_from_log};
use aipro_media::catalog::{Engine as CatalogEngine, Entry, MediaSpec};
use aipro_media::imagemeta::image_meta;
use aipro_media::media::{given, media_input, media_params};
use aipro_media::media_env::{COMFY, COMFY_TARBALL, NO_DEPS, PACKAGES, TORCH_INDEX, marker};
use aipro_media::media_job::{
    ComfyDirs, Params, RenderSize, Where, audio_job, convert_job, image_job, seed_of, speech_job, tool_job, video_job,
};
use aipro_media::media_plan::Size;
use aipro_pick::models::{Model, RuntimeId, speaks};
use aipro_runners::hw::{GB, usable_of};
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::params::check_params;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt as _;
use tokio::sync::{OwnedMutexGuard, mpsc};

use crate::acquire::entries;
use crate::download::{download, downloading, entry_dir, fetch_entry, is_complete, with_needs};
use crate::engines::Engine;
use crate::flight::{Flights, Say};
use crate::py::files;
use crate::room::ensure_room_spill;
use crate::run::{Progress, RunCtx};
use crate::weights::{checkpoint_entries, gemma_gguf, loras_dir, loras_steps};
use crate::worker::store_of;
use crate::{BoxFut, exists, lock, now_ms, tool};

fn engine_dir() -> PathBuf {
    paths::home().join("engines").join("media")
}
fn venv() -> PathBuf {
    engine_dir().join(".venv")
}
fn python() -> PathBuf {
    venv().join("bin").join("python")
}
fn mark() -> PathBuf {
    venv().join(".aipro-packages")
}
fn comfy_dir() -> PathBuf {
    engine_dir().join(format!("ComfyUI-{COMFY}"))
}
fn comfy_work() -> PathBuf {
    engine_dir().join("comfy-work")
}
/// The worker waits between sampler steps while it exists.
fn paused() -> PathBuf {
    engine_dir().join("paused")
}
fn s(p: PathBuf) -> String {
    p.to_string_lossy().into_owned()
}

async fn installed() -> bool {
    tokio::fs::read_to_string(mark()).await.is_ok_and(|t| t == marker())
}

// ── environment ───────────────────────────────────────────────────────

/// One uv command to its end; killed when its caller is gone.
async fn uv(args: &[&str]) -> Result<(), String> {
    let no_uv = || "the media engine needs uv to set up its Python (https://docs.astral.sh/uv)".to_string();
    let p = Proc::new("media-uv", paths::run(), None);
    let env = vec![("UV_HTTP_TIMEOUT".into(), "600".into())]; // CUDA wheels are large; mirrors are slow
    p.start("uv", args, Spawn { env, ..Spawn::default() }).await.map_err(|_| no_uv())?;
    match p.wait().await {
        Some(0) => Ok(()),
        Some(127) => Err(no_uv()), // nice could not run it: not on PATH
        _ => {
            let log = p.log();
            let said: Vec<&str> = log.iter().map(String::as_str).filter(|l| !l.starts_with("[aipro]")).collect();
            Err(format!("uv {}: {}", args[0], said[said.len().saturating_sub(3)..].join(" ")))
        }
    }
}

/// Installs, each shared by every request that needs it.
static SETUP: Flights<(), Progress> = Flights::new();

/// The venv. Resumable: a venv cut short (no python yet) is made again, uv skips the packages
/// already there, and the marker is written last, whole.
async fn set_up(say: Say<Progress>) -> Result<(), String> {
    say(Progress::new("install", Some(-1.0), Some("setting up the media engine (once, ~10 GB)".into())));
    let (venv, py) = (s(venv()), s(python()));
    if !exists(&py).await {
        let _ = tokio::fs::remove_dir_all(&venv).await;
        uv(&["venv", "--python", "3.12", &venv]).await?;
    }
    let pip = ["pip", "install", "--python", &py];
    let index = ["--extra-index-url", TORCH_INDEX, "--index-strategy", "unsafe-best-match"];
    uv(&[&pip[..], &index[..], PACKAGES].concat()).await?;
    uv(&[&pip[..], &["--no-deps"][..], NO_DEPS].concat()).await?;
    let part = mark().with_extension("part");
    let e = |e: std::io::Error| format!("{}: {e}", mark().display());
    tokio::fs::write(&part, marker()).await.map_err(e)?;
    tokio::fs::rename(&part, mark()).await.map_err(e)
}

/// ComfyUI's source, fetched once (its packages are in the venv): the archive resumes, the folder
/// appears whole or not at all.
async fn get_comfy(say: Say<Progress>) -> Result<(), String> {
    let dir = comfy_dir();
    if exists(dir.join("main.py")).await {
        return Ok(());
    }
    say(Progress::new("install", Some(-1.0), Some(format!("fetching ComfyUI {COMFY} (once)"))));
    let tgz = PathBuf::from(format!("{}.tar.gz", dir.display()));
    if !exists(&tgz).await {
        let failed = |e| format!("ComfyUI {COMFY}: download failed ({e})");
        download(COMFY_TARBALL, &tgz, &|_, _| {}).await.map_err(failed)?;
    }
    let part = PathBuf::from(format!("{}.part", dir.display()));
    let _ = tokio::fs::remove_dir_all(&part).await;
    tokio::fs::create_dir_all(&part).await.map_err(|e| format!("{}: {e}", part.display()))?;
    let (a, d) = (tgz.to_string_lossy(), part.to_string_lossy());
    let tar = tool("tar", &["-xzf", &a, "-C", &d, "--strip-components=1"], Duration::from_secs(600)).await;
    let tar = tar.ok_or("ComfyUI unpack: tar did not run")?;
    if !tar.status.success() {
        let _ = tokio::fs::remove_file(&tgz).await; // a broken archive is fetched again
        return Err(format!("ComfyUI unpack: {}", String::from_utf8_lossy(&tar.stderr).trim()));
    }
    tokio::fs::rename(&part, &dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
    let _ = tokio::fs::remove_file(&tgz).await;
    Ok(())
}

// ── models ────────────────────────────────────────────────────────────

/// The catalog's media models and the user's checkpoints, by id.
async fn by_id() -> Vec<Entry> {
    let own = entries().await.into_iter().filter(|e| e.engine == CatalogEngine::Media);
    let mut out: Vec<Entry> = vec![];
    for e in own.chain(checkpoint_entries().await).filter(|e| e.media.is_some()) {
        match out.iter_mut().find(|x| x.id == e.id) {
            Some(x) => *x = e,
            None => out.push(e),
        }
    }
    out
}

fn comfy(e: &Entry) -> bool {
    e.media.as_ref().is_some_and(|m| m.spec.spec.backend == Some(Backend::Comfy))
}

/// Where a model is, when complete on disk — aipro's download, t2v's finished copy linked in, or
/// the user's checkpoint file — and whose.
async fn found(e: &Entry) -> Option<(PathBuf, paths::Place)> {
    let file = e.media.as_ref().and_then(|m| m.spec.spec.single_file.clone()).filter(|f| !f.is_empty());
    let path = match file.filter(|_| e.snaps.is_none()) {
        Some(f) => PathBuf::from(f),
        None if is_complete(e).await => entry_dir(e),
        None => return None,
    };
    if !exists(&path).await {
        return None;
    }
    let at = paths::place(&path).await;
    Some((path, at))
}

/// Each NVIDIA card's CUDA index and its memory after its reserve, as last probed.
fn cards() -> Vec<(String, u64)> {
    let p = POLICY.read().unwrap_or_else(|e| e.into_inner());
    p.hw.gpus.iter().filter_map(|g| Some((g.id.strip_prefix("nvidia:")?.into(), usable_of(g, &p.reserves)))).collect()
}

/// The roomiest card: what one model gets.
fn card() -> u64 {
    cards().iter().map(|c| c.1).max().unwrap_or(0)
}

/// aipro's per-GPU reserves as the engine's own budget (GiB per CUDA index, to a tenth — an exact
/// half up, as the TS's toFixed): one setting, honoured by both. Pure.
fn budget(cards: &[(String, u64)]) -> String {
    let tenths = |b: u64| (b * 10 + GB / 2) / GB;
    cards.iter().map(|(n, b)| format!("{n}:{}.{}", tenths(*b) / 10, tenths(*b) % 10)).collect::<Vec<_>>().join(",")
}

/// The model the worker holds, and where it placed it, as it said.
#[derive(Clone, Default)]
struct Holds {
    current: Option<String>,
    mode: Option<Mode>,
}

static NOW: Mutex<Holds> = Mutex::new(Holds { current: None, mode: None });

fn model_of(e: &Entry, m: &MediaSpec, now: &Holds) -> Model {
    let gpu = !cards().is_empty();
    let loaded = now.current.as_deref() == Some(&format!("media/{}", e.id));
    let yes = |b: Option<bool>| b.filter(|&b| b);
    Model {
        tasks: e.tasks.clone(),
        size_b: e.size_b,
        need_b: Some(m.need_b),
        params: e.params.clone(),
        quant: e.quant.clone(),
        family: e.family.clone(),
        not_ready: (!gpu).then(|| "needs an NVIDIA GPU (CUDA) — none here".into()),
        loaded,
        mode: now.mode.filter(|_| loaded),
        tier: Some(m.tier),
        spec: Some(m.spec.clone()),
        edits: yes(m.edits),
        audio_driven: yes(m.spec.spec.audio_driven),
        by_name: yes(m.by_name),
        license: m.license.clone().filter(|l| !l.is_empty()),
        langs: e.langs.clone(),
        by: e.by.clone(),
        ..Model::new(&e.id, RuntimeId::Media, gpu)
    }
}

// ── worker ────────────────────────────────────────────────────────────

static WORKER: LazyLock<Proc> = LazyLock::new(|| {
    let p = Proc::new("media", paths::run(), None);
    p.on_line(|line, p| {
        let Ok(e) = serde_json::from_str::<Value>(line) else { return p.say(line) }; // a library printing
        if e["ev"] == "log" {
            p.say(&format!("[engine] {}", e["message"].as_str().unwrap_or_default()));
        } else if let Some(to) = lock(&WAITING).get(e["id"].as_str().unwrap_or_default()) {
            let _ = to.send(e);
        }
    });
    p
});

/// Request id → where its events go.
static WAITING: LazyLock<Mutex<HashMap<String, mpsc::UnboundedSender<Value>>>> = LazyLock::new(Mutex::default);
static NEXT: AtomicU64 = AtomicU64::new(0);

/// The worker's life: a start never runs beside a stop.
static LIFE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The worker gone — to the end, even when the caller is cancelled meanwhile.
async fn stop() {
    let _ = tokio::spawn(async {
        let _life = LIFE.lock().await;
        *lock(&NOW) = Holds::default();
        let _ = tokio::fs::remove_file(paused()).await;
        WORKER.stop(GRACE).await;
    })
    .await;
}

async fn start() -> Result<(), String> {
    let _life = LIFE.lock().await;
    if WORKER.running() {
        return Ok(());
    }
    // what a killed render left (staged frames, partial outputs)
    let _ = tokio::fs::remove_dir_all(comfy_work()).await;
    let _ = tokio::fs::remove_file(paused()).await;
    let src = engine_dir().join("src");
    let at = src.display().to_string();
    let entry = tokio::task::spawn_blocking(move || materialise(&files("media"), &src, "engine.py"))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{at}: {e}"))?;
    let env = [
        ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".into()), // the GPU numbers aipro measures
        ("PYTORCH_ALLOC_CONF", "expandable_segments:True".into()),
        ("HF_HUB_OFFLINE", "1".into()), // every file is in the model's folder
        ("HF_HOME", s(engine_dir().join("hf"))),
        ("TOKENIZERS_PARALLELISM", "false".into()),
        ("PYTHONUNBUFFERED", "1".into()),
        ("AIPRO_MEDIA_HOME", s(engine_dir())),
        ("AIPRO_LORAS", s(loras_dir())),
        ("AIPRO_MEDIA_VRAM_BUDGET", budget(&cards())),
    ];
    let env = env.map(|(k, v)| (k.to_string(), v)).into();
    WORKER.start(&s(python()), &["-u", &s(entry)], Spawn { env, ..Spawn::default() }).await
}

/// A request's turn at the worker — one job at a time: it holds one model. Dropped while the
/// worker is on its job (cancelled), the worker goes first — the GPU really stops — then the files
/// the job left, and only then does the next request get its turn. A turn dropped while waiting
/// leaves the queue at once.
struct Turn {
    queue: Option<OwnedMutexGuard<()>>,
    busy: bool,
    /// Removed with the turn: a first frame, an unfinished render.
    scrap: Vec<PathBuf>,
}

static QUEUE: LazyLock<Arc<tokio::sync::Mutex<()>>> = LazyLock::new(Arc::default);

async fn turn() -> Turn {
    Turn { queue: Some(QUEUE.clone().lock_owned().await), busy: false, scrap: vec![] }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let (queue, scrap) = (self.queue.take(), std::mem::take(&mut self.scrap));
        let clean = move || {
            for p in scrap {
                let _ = std::fs::remove_file(p);
            }
            drop(queue);
        };
        match tokio::runtime::Handle::try_current() {
            Ok(rt) if self.busy => {
                rt.spawn(async move {
                    stop().await;
                    clean();
                });
            }
            _ => clean(),
        }
    }
}

/// Removes its request's entry when the request ends.
struct Waiter(String);
impl Drop for Waiter {
    fn drop(&mut self) {
        lock(&WAITING).remove(&self.0);
    }
}

/// One request to the worker (started when not running), in `turn`; progress events go to `on`.
/// Ends when the worker answers or exits.
async fn send(mut body: Value, turn: &mut Turn, mut on: impl FnMut(&Value)) -> Result<Value, String> {
    start().await?;
    let id = NEXT.fetch_add(1, Ordering::Relaxed).to_string();
    let (to, mut events) = mpsc::unbounded_channel();
    lock(&WAITING).insert(id.clone(), to);
    let _waiter = Waiter(id.clone());
    body["id"] = json!(id);
    turn.busy = true; // from the first byte: a line cut short would garble the next one
    let r = async {
        WORKER.send(&body.to_string()).await?;
        loop {
            tokio::select! {
                biased; // its last events are in before `wait` ends
                Some(e) = events.recv() => match e["ev"].as_str() {
                    Some("progress") => on(&e),
                    Some("error") => return Err(e["message"].as_str().unwrap_or("media job failed").to_string()),
                    _ => return Ok(e),
                },
                _ = WORKER.wait() => {
                    lock(&NOW).current = None;
                    let why = failure_from_log(&WORKER.log());
                    return Err(if why.is_empty() { "the media worker exited".into() } else { why });
                },
            }
        }
    }
    .await;
    turn.busy = false;
    r
}

/// Hold the running job between sampler steps (weights stay loaded), or let it go on. Nothing
/// running: nothing to hold.
pub async fn pause(on: bool) -> bool {
    if !on {
        let _ = tokio::fs::remove_file(paused()).await;
        return true;
    }
    if !WORKER.running() || lock(&NOW).current.is_none() {
        return false;
    }
    tokio::fs::write(paused(), now_ms().to_string()).await.is_ok()
}

/// How much of a prompt a model reads — its own tokenizer counts (no pipeline loads): `(count,
/// limit)`, limit 0: no limit. Within a minute, or the count is cancelled — and the worker stopped
/// when it was on it.
pub async fn tokens(name: &str, prompt: &str) -> Result<(u64, u64), String> {
    let all = by_id().await;
    let e = all.iter().find(|x| x.id == name);
    let (e, m) =
        e.and_then(|e| Some((e, e.media.as_ref()?))).ok_or_else(|| format!("media/{name} is not a media model"))?;
    if !installed().await {
        return Err("the media engine is not set up yet (it sets up on first use)".into());
    }
    let ltx2 = e.needs.iter().flatten().any(|n| n == "ltx2-support");
    let support = all.iter().find(|x| ltx2 && x.id == "ltx2-support").map(|x| s(entry_dir(x))).unwrap_or_default();
    let mut model = serde_json::to_value(&m.spec).map_err(|e| e.to_string())?;
    model["supportPath"] = json!(support);
    let body = json!({ "op": "tokens", "model": model, "path": s(entry_dir(e)), "prompt": prompt });
    let ask = async { send(body, &mut turn().await, |_| {}).await };
    let r = tokio::time::timeout(Duration::from_secs(60), ask).await.map_err(|_| "cancelled".to_string())??;
    let n = |k: &str| r[k].as_f64().unwrap_or(0.0) as u64;
    Ok((n("count"), n("limit")))
}

// ── jobs ──────────────────────────────────────────────────────────────

/// JavaScript's `Math.round(n * 10) / 10`.
fn r1(n: f64) -> f64 {
    (n * 10.0 + 0.5).floor() / 10.0
}

/// JavaScript truthiness.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

/// What a worker's progress event shows: the step and its speed while sampling, and where it runs
/// as the engine placed it (`fits_gpu`: one card holds the model — larger, offload is normal).
/// `began`: when and at which step sampling began — speed counts steps, not loading, and a warm
/// second pass begins later. Pure.
fn shown(ev: &Value, pre: &str, fits_gpu: bool, began: &mut Option<(Instant, u64)>, now: Instant) -> Progress {
    let message = ev["message"].as_str();
    let mut p = match (ev["phase"].as_str(), ev["steps"].as_u64().filter(|&n| n > 0)) {
        (Some("run"), Some(steps)) => {
            let step = ev["step"].as_u64().unwrap_or(0);
            if began.is_none_or(|b| step < b.1) {
                *began = Some((now, step));
            }
            let (t0, from) = began.unwrap_or((now, step));
            let secs = (now - t0).as_secs_f64();
            let note = message.map_or_else(|| format!("step {step} of {steps}"), String::from);
            aipro_contract::Progress {
                phase: Some("run".into()),
                pct: Some(step as f64 / steps as f64),
                step: Some(step),
                steps: Some(steps),
                note: Some(format!("{pre}{note}")),
                rate: Some(if step > from + 1 { r1(secs / (step - from - 1) as f64) } else { 0.0 }),
                unit: Some("s/step".into()),
                ..Default::default()
            }
        }
        (phase, _) => aipro_contract::Progress {
            phase: phase.map(String::from),
            pct: Some(-1.0),
            note: Some(format!("{pre}{}", message.unwrap_or_default())),
            ..Default::default()
        },
    };
    let mode = ev["mode"].as_str().and_then(|m| Mode::ALL.iter().find(|x| x.as_str() == m).copied());
    if mode.is_some() {
        p.mode = mode;
        p.mode_detail = Some(ev["modeDetail"].as_str().unwrap_or_default().into());
    }
    Progress { p, fits_gpu: mode.map(|_| fits_gpu) }
}

/// GPU memory the engine needs to stream a model layer by layer from RAM: its working memory.
const STREAM_FLOOR_B: u64 = 6 * GB;

/// One job on the worker, in the request's turn: room on a GPU (at most one whole card — the
/// engine spreads or streams a bigger model itself), then the run, its progress relayed.
async fn job(ctx: &RunCtx, turn: &mut Turn, e: &Entry, body: Value, note: &str) -> Result<Value, String> {
    let need_b = e.media.as_ref().map_or(0, |m| m.need_b);
    let id = format!("media/{}", e.id);
    let warm = WORKER.running() && lock(&NOW).current.as_deref() == Some(&id);
    let mut _room = None;
    if !warm {
        let making = if note.is_empty() { "making room" } else { note };
        (ctx.progress)(Progress::new("load", Some(-1.0), Some(making.into())));
        // The worker holds one model and is this job's now (the turn): the last one goes first —
        // the referee protects an app's recent model, which would leave this engine waiting on
        // itself.
        if lock(&NOW).current.is_some() && WORKER.running() {
            send(json!({ "op": "unload" }), turn, |_| {}).await?;
            lock(&NOW).current = None;
        }
        _room = Some(ensure_room_spill(need_b.min(card()), STREAM_FLOOR_B, &ctx.in_use, Some(&WORKER)).await?.1);
    }
    // Said before it loads, so another engine's referee sees what it takes (and frees it through
    // `unload`, which stops the worker) — once the worker runs: `info` forgets what a stopped one held.
    start().await?;
    {
        let mut now = lock(&NOW);
        if now.current.as_deref() != Some(&id) {
            now.mode = None;
        }
        now.current = Some(id);
    }
    let (fits_gpu, pre) = (need_b <= card(), if note.is_empty() { String::new() } else { format!("{note} · ") });
    let mut began = None;
    let r = send(body, turn, |ev| {
        let p = shown(ev, &pre, fits_gpu, &mut began, Instant::now());
        if p.p.mode.is_some() {
            lock(&NOW).mode = p.p.mode;
        }
        (ctx.progress)(p);
    })
    .await;
    // what the worker still holds after a failure is unknown: it said what it freed; a worker
    // that died holds nothing
    if r.is_err() && !WORKER.running() {
        lock(&NOW).current = None;
    }
    r
}

/// An image's size, from its first bytes (JPEG's can sit after metadata).
async fn image_size(path: &str) -> Result<Option<Size>, String> {
    let e = |e: std::io::Error| format!("{path}: {e}");
    let mut buf = Vec::with_capacity(256 * 1024);
    tokio::fs::File::open(path).await.map_err(e)?.take(256 * 1024).read_to_end(&mut buf).await.map_err(e)?;
    Ok(image_meta(&buf).map(|m| Size { width: m.width.into(), height: m.height.into() }))
}

/// The model that makes a first frame for a video model that needs one: the first image model on
/// disk, in catalog order (fast ones first).
async fn still_maker(all: &[Entry]) -> Option<Entry> {
    for e in all.iter().filter(|e| e.tasks.contains(&Cap::Image) && !comfy(e)) {
        if found(e).await.is_some() {
            return Some(e.clone());
        }
    }
    None
}

/// A hf: pipeline names its class only in its model_index.json.
async fn with_pipeline(mut e: Entry) -> Result<Entry, String> {
    let index = entry_dir(&e).join("model_index.json");
    let (id, m) = (e.id.clone(), e.media.as_mut());
    let Some(m) = m.filter(|m| m.spec.spec.pipeline.is_empty()) else { return Ok(e) };
    let bad = |err: String| format!("{}: {err}", index.display());
    let text = tokio::fs::read_to_string(&index).await.map_err(|err| bad(err.to_string()))?;
    let idx: Value = serde_json::from_str(&text).map_err(|err| bad(err.to_string()))?;
    let class =
        idx["_class_name"].as_str().filter(|c| !c.is_empty()).ok_or_else(|| format!("{id}: no pipeline class"))?;
    m.spec.spec.pipeline = class.into();
    Ok(e)
}

/// A task's output file: its extension and type (`video`: a video given to an upscale or an
/// interpolation). Pure.
fn file_kind(task: Cap, video: bool) -> (&'static str, &'static str) {
    match task {
        Cap::Image => (".png", "image/png"),
        Cap::Video => (".mp4", "video/mp4"),
        Cap::Upscale | Cap::Interpolate if video => (".mp4", "video/mp4"),
        Cap::Upscale | Cap::Interpolate => (".png", "image/png"),
        Cap::Mesh => (".glb", "model/gltf-binary"),
        _ => (".wav", "audio/wav"),
    }
}

/// A job's speed over `secs`, for a result `len` seconds long: (avg, unit). Pure.
fn speed_of(task: Cap, video: bool, secs: f64, len: f64) -> (f64, &'static str) {
    let per = |a: f64, b: f64| if len != 0.0 { r1(a / b) } else { 0.0 };
    match task {
        Cap::Video => (per(secs, len), "s/video-s"),
        Cap::Upscale | Cap::Interpolate if video => (per(secs, len), "s/video-s"),
        Cap::Image | Cap::Upscale | Cap::Interpolate => (r1(secs), "s/image"),
        Cap::Mesh => (r1(secs), "s/model"),
        _ => (per(len, secs), "×realtime"),
    }
}

/// What a result says about itself: the worker's answer `r`, the size it rendered at. Pure.
fn meta_of(task: Cap, video: bool, seed: i64, size: Option<RenderSize>, r: &Value) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    // as the worker said it — absent stays absent
    let mut put = |k: &str, from: &str| {
        if let Some(v) = r.get(from) {
            m.insert(k.to_string(), v.clone());
        }
    };
    match task {
        Cap::Convert => put("secs", "seconds"),
        Cap::Mesh => ["faces", "texture"].iter().for_each(|k| put(k, k)),
        Cap::Upscale | Cap::Interpolate => {
            if task == Cap::Upscale {
                ["width", "height", "scale"].iter().for_each(|k| put(k, k));
            }
            if video {
                [("frames", "frames"), ("fps", "fps"), ("secs", "seconds")].iter().for_each(|(k, f)| put(k, f));
            }
        }
        Cap::Video => {
            [("frames", "frames"), ("fps", "fps"), ("secs", "seconds")].iter().for_each(|(k, f)| put(k, f));
        }
        Cap::Image if truthy(r.get("notice")) => put("notice", "notice"),
        Cap::Audio | Cap::Speech => put("secs", "seconds"),
        _ => {}
    }
    if matches!(task, Cap::Image | Cap::Video | Cap::Mesh) {
        m.insert("seed".into(), json!(seed));
    }
    if task == Cap::Video {
        m.insert("sound".into(), json!(truthy(r.get("hasAudio"))));
    }
    if let Some(z) = size {
        m.insert("width".into(), json!(z.width));
        m.insert("height".into(), json!(z.height));
        if z.upscale {
            m.insert("asked".into(), json!(z.asked));
        }
    }
    m
}

/// A random number in 0..1 (std's per-process random hash keys, stepped per call): `seed_of`'s `rnd`.
fn random() -> f64 {
    use std::hash::{BuildHasher as _, Hasher as _};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(now_ms());
    (h.finish() >> 11) as f64 / (1u64 << 53) as f64
}

fn val(x: impl serde::Serialize) -> Result<Value, String> {
    serde_json::to_value(x).map_err(|e| e.to_string())
}

async fn out_file(ext: &str) -> Result<String, String> {
    paths::out_file("media", &format!("0{ext}")).await.map(s).map_err(|e| e.to_string())
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    let task = ctx.task;
    let all = by_id().await;
    let own = all.iter().find(|x| x.id == ctx.model.name).and_then(|e| Some((e.clone(), e.media.clone()?)));
    let (Some((e0, m)), Some(allowed)) = (own, media_params(task)) else {
        return Err(format!("{} cannot do \"{}\"", ctx.model.id, task.as_str()));
    };
    let talks = m.spec.spec.audio_driven == Some(true);
    let bad =
        check_params(allowed, &ctx.params).or_else(|| media_input(task, &ctx.input, m.edits == Some(true), talks));
    if let Some(bad) = bad {
        return Err(bad);
    }
    let lang = ctx.input.lang.as_deref();
    if task == Cap::Speech && !speaks(&ctx.model, lang) {
        return Err(format!(
            "{} does not speak \"{}\" — ask with lang so aipro picks a voice that does",
            ctx.model.id,
            lang.unwrap_or_default()
        ));
    }
    let mut gone = vec![];
    for x in with_needs(&e0, &all) {
        if found(&x).await.is_none() {
            gone.push(x);
        }
    }
    if let Some(x) = gone.iter().find(|x| x.snaps.is_none()) {
        return Err(format!("{} is no longer on this machine", x.id));
    }
    let first_frame = task == Cap::Video && !talks && !given(&ctx.input.image);
    let still = if first_frame { still_maker(&all).await } else { None };
    if first_frame && still.is_none() {
        return Err(format!(
            "{} animates a picture: pass input.image, or put an image model on this machine",
            ctx.model.id
        ));
    }
    if !installed().await {
        SETUP.join("venv", set_up, |p| (ctx.progress)(p)).await?;
    }
    if comfy(&e0) || still.as_ref().is_some_and(comfy) {
        SETUP.join("comfy", get_comfy, |p| (ctx.progress)(p)).await?;
    }
    for x in &gone {
        fetch_entry(x, &downloading(ctx.progress.clone(), x.id.clone())).await?;
        if found(x).await.is_none() {
            return Err(format!("downloaded {}, but it is not complete", x.id));
        }
    }
    let e = with_pipeline(e0).await?;
    (ctx.progress)(Progress::new("queued", Some(-1.0), Some("waiting for the media engine".into())));
    let dir_of = |id: &str| s(entry_dir(all.iter().find(|x| x.id == id).unwrap_or(&e)));
    let lora_path = |name: &str| s(loras_dir().join(name));
    let at = |out: String| Where {
        dir_of: &dir_of,
        out,
        comfy: Some(ComfyDirs { dir: s(comfy_dir()), work: s(comfy_work()) }),
        lora_path: &lora_path,
        lora_steps: &loras_steps,
    };
    // LTX-2 checkpoints read their prompt with a Gemma 3 GGUF aipro keeps
    let mut params = ctx.params.clone();
    if m.spec.base_family == Some(CheckpointFamily::Ltx2) {
        if !truthy(params.get("gemma")) {
            params.insert("gemma".into(), json!(gemma_gguf().await));
        }
        if !truthy(params.get("gemma")) {
            return Err(format!(
                "{} reads its prompt with Gemma 3 12B: put a gemma-3-12b-it Q8_0 GGUF among aipro's models (acquire \"hf:unsloth/gemma-3-12b-it-GGUF:Q8_0\")",
                ctx.model.id
            ));
        }
    }
    let seed = seed_of(&ctx.params, random);
    let mut turn = turn().await;
    let t0 = Instant::now();
    let mut input = ctx.input.clone();
    if let Some(still) = &still {
        let first = Input { prompt: input.prompt.clone(), negative: input.negative.clone(), ..Input::default() };
        let seeded = Params::from([("seed".into(), json!(seed))]);
        let (body, _) = image_job(still, &first, &seeded, seed, &at(out_file(".png").await?), None)?;
        turn.scrap.push(body.out.clone().into());
        input.image = Some(body.out.clone());
        job(&ctx, &mut turn, still, val(body)?, &format!("first frame ({})", still.id)).await?;
    }
    let video = given(&input.video);
    let (ext, mime) = file_kind(task, video);
    let out = out_file(ext).await?;
    let image = match &input.image {
        Some(i) if given(&input.image) && matches!(task, Cap::Image | Cap::Video) => image_size(i).await?,
        _ => None,
    };
    if given(&input.image) && matches!(task, Cap::Image | Cap::Video) && image.is_none() {
        return Err("input.image is not a PNG, JPEG, WebP or GIF".into());
    }
    let voice = input.voice.as_deref().filter(|v| task == Cap::Speech && !v.is_empty());
    let voice_file = match voice {
        Some(v) => tokio::fs::metadata(v).await.is_ok_and(|m| m.is_file()),
        None => false,
    };
    // the job's files by path (not held across a wait: its lookups are not Send)
    let (body, size) = {
        let w = at(out.clone());
        match task {
            Cap::Image => {
                let (j, size) = image_job(&e, &input, &params, seed, &w, image)?;
                (val(j)?, Some(size))
            }
            Cap::Video => {
                let image = image.ok_or("input.image is not a PNG, JPEG, WebP or GIF")?;
                let (j, size, _) = video_job(&e, &input, &params, seed, &w, image)?;
                (val(j)?, Some(size))
            }
            Cap::Audio => (val(audio_job(&e, &input, &params, &w))?, None),
            Cap::Speech => (val(speech_job(&e, &input, &params, &w, voice_file))?, None),
            Cap::Convert => (val(convert_job(&e, &input, &w))?, None),
            _ => (val(tool_job(&e, &input, &params, seed, &w)?)?, None),
        }
    };
    turn.scrap.push(out.into());
    let r = job(&ctx, &mut turn, &e, body, "").await?;
    turn.scrap.pop(); // the caller's now
    let (avg, unit) = speed_of(task, video, t0.elapsed().as_secs_f64(), r["seconds"].as_f64().unwrap_or(0.0));
    let p = aipro_contract::Progress { rate: Some(0.0), avg: Some(avg), unit: Some(unit.into()), ..Default::default() };
    (ctx.progress)(Progress { p, fits_gpu: None });
    let path = r["path"].as_str().map_or_else(|| r["path"].to_string(), String::from);
    let meta = Some(meta_of(task, video, seed, size, &r));
    Ok(Output::Files { files: vec![File { path, mime: mime.into(), blob: String::new(), meta }] })
}

async fn info() -> Result<(EngineInfo, Vec<Model>), String> {
    let running = WORKER.running();
    if !running {
        lock(&NOW).current = None; // it died: it holds nothing
    }
    let now = lock(&NOW).clone();
    let all = by_id().await;
    let mut models = vec![];
    for e in all.iter().filter(|e| !e.tasks.is_empty()) {
        let Some(m) = &e.media else { continue };
        let (mut at, mut missing) = (None, vec![]);
        for (i, x) in with_needs(e, &all).into_iter().enumerate() {
            match found(&x).await {
                Some(f) if i == 0 => at = Some(f),
                Some(_) => {}
                None => missing.push(x),
            }
        }
        let mut model = model_of(e, m, &now);
        match at {
            Some((path, place)) if missing.is_empty() => {
                model.path = Some(s(path));
                model.store = Some(store_of(&place));
                model.real = Some(s(place.real));
            }
            _ if missing.iter().all(|x| x.snaps.is_some()) => {
                model.download_b = Some(missing.iter().map(|x| x.size_b).sum());
            }
            _ => continue, // only where another app keeps it
        }
        models.push(model);
    }
    let (gpu, ready) = (!cards().is_empty(), installed().await);
    let note = match &now.current {
        _ if !gpu => "needs an NVIDIA GPU".into(),
        _ if !ready => "sets up on first use (~10 GB of Python packages)".into(),
        Some(c) => format!("{} in memory", c.strip_prefix("media/").unwrap_or(c)),
        None => "starts on first request".into(),
    };
    let log = WORKER.log();
    let info = EngineInfo {
        id: "media".into(),
        name: "Media (image · video · sound · voices)".into(),
        tasks: vec![Cap::Image, Cap::Video, Cap::Audio, Cap::Speech],
        state: if !gpu {
            EngineState::Missing
        } else if running {
            EngineState::Ready
        } else {
            EngineState::Stopped
        },
        note,
        home: s(engine_dir()),
        adopted: false,
        startable: false,
        loaded: now.current.into_iter().collect(),
        log: log[log.len().saturating_sub(40)..].to_vec(),
    };
    Ok((info, models))
}

pub struct Media;

pub static MEDIA: Media = Media;

impl Engine for Media {
    fn id(&self) -> &'static str {
        "media"
    }
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>> {
        Box::pin(info())
    }
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>> {
        Box::pin(run(ctx))
    }
    /// On first request.
    fn start(&self) -> BoxFut<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn stop(&self) -> BoxFut<'_, ()> {
        Box::pin(stop())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_per_card_in_tenths_half_up() {
        let cards = [("0".to_string(), 24 * GB), ("1".to_string(), 19 * GB + GB / 4), ("2".into(), GB / 20)];
        // 19.25 rounds up as the TS's toFixed did (Rust's {:.1} rounds it to even: 19.2)
        assert_eq!(budget(&cards), "0:24.0,1:19.3,2:0.0"); // 0.0499…: under the half
        assert_eq!(budget(&[]), "");
    }

    #[test]
    fn progress_steps_speed_and_placement() {
        let t = Instant::now();
        let at = |s: u64| t + Duration::from_secs(s);
        let mut began = None;
        let load = shown(&json!({ "phase": "load", "message": "loading" }), "", true, &mut began, at(0));
        assert_eq!(
            (load.p.phase.as_deref(), load.p.pct, load.p.note.as_deref()),
            (Some("load"), Some(-1.0), Some("loading"))
        );
        assert_eq!((load.p.mode, load.fits_gpu), (None, None));
        let step = |n: u64, s: u64, began: &mut Option<(Instant, u64)>| {
            let ev = json!({ "phase": "run", "step": n, "steps": 10, "mode": "hybrid", "modeDetail": "2 cards" });
            shown(&ev, "first frame (x) · ", false, began, at(s))
        };
        // a warm pass: sampling begins at step 3
        let a = step(3, 10, &mut began);
        assert_eq!((a.p.step, a.p.steps, a.p.pct, a.p.rate), (Some(3), Some(10), Some(0.3), Some(0.0)));
        assert_eq!(a.p.note.as_deref(), Some("first frame (x) · step 3 of 10"));
        assert_eq!(
            (a.p.mode, a.p.mode_detail.as_deref(), a.fits_gpu),
            (Some(Mode::Hybrid), Some("2 cards"), Some(false))
        );
        // speed from the first step seen: loading before it does not count
        assert_eq!(step(6, 16, &mut began).p.rate, Some(3.0));
        // a step below where it began: a new pass, timed afresh
        assert_eq!(step(1, 30, &mut began).p.rate, Some(0.0));
        assert_eq!(step(4, 37, &mut began).p.rate, Some(3.5));
        let odd = shown(&json!({ "phase": "run", "steps": 0, "mode": "elsewhere" }), "", true, &mut began, at(40));
        assert_eq!((odd.p.pct, odd.p.note.as_deref(), odd.p.mode), (Some(-1.0), Some(""), None));
    }

    #[test]
    fn output_kinds_speeds_and_meta() {
        assert_eq!(file_kind(Cap::Upscale, true), (".mp4", "video/mp4"));
        assert_eq!(file_kind(Cap::Upscale, false), (".png", "image/png"));
        assert_eq!(file_kind(Cap::Mesh, false), (".glb", "model/gltf-binary"));
        assert_eq!(file_kind(Cap::Convert, false), (".wav", "audio/wav"));
        assert_eq!(file_kind(Cap::Speech, false), (".wav", "audio/wav"));
        assert_eq!(speed_of(Cap::Image, false, 12.34, 0.0), (12.3, "s/image"));
        assert_eq!(speed_of(Cap::Video, false, 60.0, 4.0), (15.0, "s/video-s"));
        assert_eq!(speed_of(Cap::Video, false, 60.0, 0.0), (0.0, "s/video-s"));
        assert_eq!(speed_of(Cap::Interpolate, true, 10.0, 5.0), (2.0, "s/video-s"));
        assert_eq!(speed_of(Cap::Mesh, false, 90.0, 0.0), (90.0, "s/model"));
        assert_eq!(speed_of(Cap::Speech, false, 2.0, 5.0), (2.5, "×realtime"));
        let r = json!({ "path": "/o", "seconds": 5.0, "frames": 121, "fps": 24, "hasAudio": true, "notice": "" });
        let size = RenderSize { width: 1024, height: 576, asked: Size { width: 2048, height: 1152 }, upscale: true };
        let v = meta_of(Cap::Video, false, 7, Some(size), &r);
        let keys: Vec<&str> = v.keys().map(String::as_str).collect();
        assert_eq!(keys, ["asked", "fps", "frames", "height", "secs", "seed", "sound", "width"]);
        assert_eq!(
            (&v["asked"], &v["sound"], &v["secs"]),
            (&json!({ "width": 2048, "height": 1152 }), &json!(true), &json!(5.0))
        );
        let i = meta_of(Cap::Image, false, 7, Some(RenderSize { upscale: false, ..size }), &r);
        assert_eq!(
            i.keys().map(String::as_str).collect::<Vec<_>>(),
            ["height", "seed", "width"],
            "an empty notice is none"
        );
        let s = meta_of(Cap::Speech, false, 7, None, &json!({ "path": "/o" }));
        assert!(s.is_empty(), "no seed for a voice; absent stays absent");
        let up = meta_of(Cap::Upscale, false, 7, None, &json!({ "width": 4, "height": 3, "scale": 2, "frames": 9 }));
        assert_eq!(up.keys().map(String::as_str).collect::<Vec<_>>(), ["height", "scale", "width"]);
        let mesh = meta_of(Cap::Mesh, false, 7, None, &json!({ "path": "/o", "faces": 9, "texture": 2048 }));
        assert_eq!(mesh.keys().collect::<Vec<_>>(), ["faces", "seed", "texture"]);
        assert_eq!(meta_of(Cap::Convert, false, 7, None, &r).keys().collect::<Vec<_>>(), ["secs"]);
    }

    #[test]
    fn javascript_rules() {
        for v in [json!(null), json!(false), json!(0), json!(""), json!(0.0)] {
            assert!(!truthy(Some(&v)), "{v}");
        }
        for v in [json!("x"), json!(1), json!([]), json!({})] {
            assert!(truthy(Some(&v)), "{v}");
        }
        assert!(!truthy(None));
        assert_eq!((r1(0.25), r1(1.05), r1(2.0)), (0.3, 1.1, 2.0));
        assert!((0..100).map(|_| random()).all(|x| (0.0..1.0).contains(&x)));
    }
}

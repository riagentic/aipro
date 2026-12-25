//! whisper — aipro's transcription engine: whisper.cpp's whisper-server, one process per loaded
//! model, placed by the GPU referee and kept loaded while the machine has room (it goes only when
//! another model needs its memory, or when you unload it). Models: ggml files in aipro's store (a
//! default downloads on first use). Binary: aipro's own build, else one on PATH, else aipro builds
//! it (CUDA when the toolkit is here, else CPU).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Cap, Output};
use aipro_io::paths::{self, StoreScan, files_in};
use aipro_io::proc::{GRACE, POLICY, Proc, Spawn, failure_from_log, free_port};
use aipro_media::catalog::{Engine as CatalogEngine, total_b};
use aipro_pick::models::{Model, RuntimeId, vram_need};
use aipro_runners::hw::GB;
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::params::{TRANSCRIBE_PARAMS, check_params};
use aipro_sched::transcript::{RawSegment, segments_of};
use regex::Regex;
use serde_json::{Value, json};

use crate::acquire::entries;
use crate::download::{downloading, fetch_entry};
use crate::engines::Engine;
use crate::flight::{Flights, Say};
use crate::room::ensure_room;
use crate::run::{Progress, RunCtx};
use crate::tool;
use crate::worker::{Undo, once, store_of};
use crate::{BoxFut, LOOPBACK, exists, lock, now_ms, on_path};

fn engine_dir() -> PathBuf {
    paths::home().join("engines/whisper")
}

fn own_bin() -> PathBuf {
    engine_dir().join("bin/whisper-server")
}

// ── binary ────────────────────────────────────────────────────────────

/// None: not looked for yet; Some(None): none found.
static BIN: Mutex<Option<Option<String>>> = Mutex::new(None);

async fn find_bin() -> Option<String> {
    if exists(own_bin()).await {
        return Some(own_bin().to_string_lossy().into_owned());
    }
    on_path("whisper-server").await
}

/// Build whisper.cpp's server into aipro's home (a few minutes, once).
async fn install(say: Say<Progress>) -> Result<String, String> {
    let src = engine_dir().join("src");
    let s = src.to_string_lossy().into_owned();
    say(Progress::new("install", Some(-1.0), Some("downloading whisper.cpp".into())));
    if !exists(src.join("CMakeLists.txt")).await {
        let _ = tokio::fs::remove_dir_all(&src).await; // a clone cut short: git refuses a non-empty folder
        tokio::fs::create_dir_all(engine_dir()).await.map_err(|e| e.to_string())?;
        let clone = ["clone", "--depth", "1", "https://github.com/ggml-org/whisper.cpp", &s];
        once("whisper-build", "git", &clone, None, 3).await?;
    }
    // NVIDIA's own toolkit folder, else a distribution's on PATH
    let own = "/usr/local/cuda/bin/nvcc";
    let compiler = if exists(own).await {
        Some(own)
    } else {
        let on_path = tool("nvcc", &["--version"], std::time::Duration::from_secs(10)).await;
        on_path.is_some_and(|o| o.status.success()).then_some("nvcc")
    };
    let compiler = compiler.filter(|_| Path::new("/proc/driver/nvidia").exists());
    let nvcc = compiler.is_some();
    let note = format!("building whisper.cpp ({}) — a few minutes, once", if nvcc { "CUDA" } else { "CPU" });
    say(Progress::new("install", None, Some(note)));
    let mut cfg = vec!["-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DWHISPER_BUILD_TESTS=OFF"];
    cfg.push("-DBUILD_SHARED_LIBS=OFF"); // one self-contained program: the sources can go
    let pick = compiler.map(|c| format!("-DCMAKE_CUDA_COMPILER={c}"));
    if let Some(pick) = &pick {
        cfg.extend(["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native", pick]);
    }
    once("whisper-build", "cmake", &cfg, Some(src.clone()), 3).await?;
    let build = ["--build", "build", "-j", "--config", "Release", "--target", "whisper-server"];
    once("whisper-build", "cmake", &build, Some(src.clone()), 3).await?;
    let e = |e: std::io::Error| e.to_string();
    tokio::fs::create_dir_all(engine_dir().join("bin")).await.map_err(e)?;
    tokio::fs::rename(src.join("build/bin/whisper-server"), own_bin()).await.map_err(e)?;
    tokio::fs::remove_dir_all(&src).await.map_err(e)?; // ~400 MB of sources and objects
    Ok(own_bin().to_string_lossy().into_owned())
}

static INSTALL: Flights<String, Progress> = Flights::new();

/// The binary a request runs: the one found, else found now, else built (one build for all).
async fn bin_for_run(ctx: &RunCtx) -> Result<String, String> {
    if let Some(Some(b)) = lock(&BIN).clone() {
        return Ok(b);
    }
    let job = |say| async move {
        let b = match find_bin().await {
            Some(b) => b,
            None => install(say).await?,
        };
        *lock(&BIN) = Some(Some(b.clone()));
        Ok(b)
    };
    INSTALL.join("whisper", job, |p| (ctx.progress)(p)).await
}

// ── models ────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Ggml {
    name: String,
    path: String,
    size_b: u64,
    place: paths::Place,
}

type Scan = fn() -> BoxFut<'static, Result<Vec<Ggml>, String>>;

/// ggml whisper models in aipro's store (VAD models are not transcribers).
static MODELS: LazyLock<StoreScan<Vec<Ggml>, Scan>> = LazyLock::new(|| {
    StoreScan::new(|| {
        Box::pin(async {
            let mut out = vec![];
            for f in files_in(paths::models(), 2, is_model).await {
                let name = f.path.file_name().unwrap_or_default().to_string_lossy();
                let name = name.strip_suffix(".bin").unwrap_or(&name).to_string();
                let place = paths::place(&f.path).await;
                out.push(Ggml { name, path: f.path.to_string_lossy().into_owned(), size_b: f.size_b, place });
            }
            Ok(out)
        })
    })
});

fn is_model(n: &str) -> bool {
    static VAD: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)silero|vad").unwrap());
    n.starts_with("ggml-") && n.ends_with(".bin") && !VAD.is_match(n)
}

/// GPU memory while serving: weights + encoder/decoder buffers.
fn need(size_b: u64) -> u64 {
    (size_b as f64 * 1.3 + 0.5 * GB as f64) as u64
}

// ── servers ───────────────────────────────────────────────────────────

struct Srv {
    proc: Proc,
    port: u16,
    ready: AtomicBool,
}

/// model id → server (loading or loaded).
static SERVERS: LazyLock<Mutex<HashMap<String, Arc<Srv>>>> = LazyLock::new(Mutex::default);
/// One load per model, shared by every request for it.
static STARTS: Flights<Arc<Srv>, Progress> = Flights::new();

async fn healthy(port: u16) -> bool {
    let res = LOOPBACK.get(format!("http://127.0.0.1:{port}/")).timeout(Duration::from_secs(2)).send().await;
    res.is_ok_and(|r| r.status().is_success())
}

/// `id`'s entry, when it is still `s`.
fn unregister(id: &str, s: &Arc<Srv>) {
    let mut m = lock(&SERVERS);
    if m.get(id).is_some_and(|x| Arc::ptr_eq(x, s)) {
        m.remove(id);
    }
}

async fn start_server(
    model: Model,
    in_use: Vec<String>,
    bin: String,
    g: Ggml,
    say: Say<Progress>,
) -> Result<Arc<Srv>, String> {
    let id = model.id.clone();
    say(Progress::new("load", Some(-1.0), Some("making room".into())));
    let nvidia = POLICY.read().unwrap_or_else(|e| e.into_inner()).hw.gpus.iter().any(|x| x.id.starts_with("nvidia:"));
    let (gpu, turn) = match nvidia {
        // whisper.cpp cannot split a model: no room on a GPU, it runs whole on the CPU
        true => match ensure_room(vram_need(&model) as u64, &in_use, None).await {
            Ok((g, t)) => (g, Some(t)),
            Err(why) if why.starts_with("busy: ") => (String::new(), None),
            Err(why) => return Err(why),
        },
        false => (String::new(), None),
    };
    let port = free_port(0);
    static NOISE: LazyLock<Regex> = LazyLock::new(|| Regex::new("GET / ").unwrap());
    static NOT_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^A-Za-z0-9_.-]").unwrap());
    let name = format!("whisper-{}", NOT_WORD.replace_all(&g.name, "_"));
    let proc = Proc::new(name, paths::run(), Some(NOISE.clone()));
    // A cancelled load's turn ends when its process is gone (see `Turn::holds`).
    let turn = turn.map(|t| t.holds(proc.clone()));
    let srv = Arc::new(Srv { proc: proc.clone(), port, ready: AtomicBool::new(false) });
    lock(&SERVERS).insert(id.clone(), srv.clone());
    // a failed or cancelled load leaves no entry (its process goes with the last handle)
    let (i, s) = (id.clone(), srv.clone());
    let undo = Undo::new(move || unregister(&i, &s));
    let mut args = ["-m", &g.path, "--host", "127.0.0.1", "--port", &port.to_string()].map(String::from).to_vec();
    args.push("--convert".into()); // any audio ffmpeg reads, not only 16 kHz WAV
    let mut env = vec![];
    if gpu.is_empty() {
        args.push("-ng".into());
    } else {
        args.extend(["-dev".into(), "0".into()]);
        env = vec![("CUDA_VISIBLE_DEVICES".into(), gpu.clone()), ("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into())];
    }
    proc.start(&bin, &args, Spawn { env, ..Spawn::default() }).await?;
    let on = if gpu.is_empty() { String::new() } else { format!(" on GPU {gpu}") };
    say(Progress::new("load", None, Some(format!("loading {}{on}", g.name))));
    for _ in 0..240 {
        if healthy(port).await {
            srv.ready.store(true, Ordering::SeqCst);
            undo.disarm();
            if let Some(t) = turn {
                t.done();
            }
            return Ok(srv);
        }
        if !proc.running() {
            let why = failure_from_log(&proc.log());
            return Err(if why.is_empty() { format!("whisper-server exited loading {}", g.name) } else { why });
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    proc.stop(GRACE).await;
    Err(format!("{} did not finish loading in 2 min", g.name))
}

async fn stop_server(id: String) {
    let s = lock(&SERVERS).remove(&id);
    if let Some(s) = s {
        s.proc.stop(GRACE).await;
    }
}

// ── engine ────────────────────────────────────────────────────────────

async fn info() -> Result<(EngineInfo, Vec<Model>), String> {
    if lock(&BIN).is_none() {
        let b = find_bin().await;
        lock(&BIN).get_or_insert(b);
    }
    let bin = lock(&BIN).clone().flatten();
    let on_disk = MODELS.get().await?;
    let servers = lock(&SERVERS).clone();
    // Loaded means the server still runs: one that died after loading is dropped here, and the
    // next request for it starts a new one.
    let up = |s: &Arc<Srv>| s.ready.load(Ordering::SeqCst) && s.proc.running();
    for (id, s) in &servers {
        if s.ready.load(Ordering::SeqCst) && !s.proc.running() {
            unregister(id, s);
        }
    }
    let model = |name: &str, size_b: u64| Model {
        tasks: vec![Cap::Transcribe],
        size_b,
        need_b: Some(need(size_b)),
        family: "whisper".into(),
        loaded: servers.get(&format!("whisper/{name}")).is_some_and(up),
        ..Model::new(name, RuntimeId::Whisper, true)
    };
    let mut models: Vec<Model> = on_disk
        .iter()
        .map(|g| Model {
            store: Some(store_of(&g.place)),
            path: Some(g.path.clone()),
            real: Some(g.place.real.to_string_lossy().into_owned()),
            ..model(&g.name, g.size_b)
        })
        .collect();
    for e in entries().await {
        if e.engine == CatalogEngine::Whisper && !on_disk.iter().any(|g| g.name == e.id) {
            let (params, quant, download_b, by) = (e.params.clone(), e.quant.clone(), Some(total_b(&e)), e.by.clone());
            models.push(Model { params, quant, download_b, by, ..model(&e.id, e.size_b) });
        }
    }
    let mut live: Vec<&String> = servers.iter().filter(|s| up(s.1)).map(|s| s.0).collect();
    live.sort();
    let mut log: Vec<String> = servers.values().flat_map(|s| s.proc.log().into_iter().rev().take(15).rev()).collect();
    let log = log.split_off(log.len().saturating_sub(40));
    let info = EngineInfo {
        id: "whisper".into(),
        name: "whisper.cpp transcription".into(),
        tasks: vec![Cap::Transcribe],
        state: if servers.values().any(|s| !s.ready.load(Ordering::SeqCst)) {
            EngineState::Starting
        } else if !live.is_empty() {
            EngineState::Ready
        } else {
            EngineState::Stopped
        },
        note: match &bin {
            None => "whisper.cpp builds on first use".into(),
            Some(_) if !live.is_empty() => {
                format!("{} in memory", live.iter().map(|id| &id["whisper/".len()..]).collect::<Vec<_>>().join(", "))
            }
            Some(_) => "loads a model on first request".into(),
        },
        home: bin.clone().unwrap_or_else(|| engine_dir().to_string_lossy().into_owned()),
        adopted: bin.as_ref().is_some_and(|b| Path::new(b) != own_bin()),
        startable: false,
        loaded: live.into_iter().cloned().collect(),
        log,
    };
    Ok((info, models))
}

/// whisper's turbo models never learned to translate: asked into English, aipro does it after, with
/// text.translate (the broker's `toEnglish`).
fn translate_later(params: &BTreeMap<String, Value>, model: &str) -> bool {
    let english =
        matches!(params.get("translate"), Some(Value::Bool(true))) || params.get("translate") == Some(&json!("true"));
    english && model.to_lowercase().contains("turbo")
}

/// JavaScript's `String(v)` for a form field.
fn field(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), String::from)
}

/// A multipart/form-data body: `fields`, then `file` as (name, bytes). Pure.
fn form(boundary: &str, fields: &[(String, String)], file: (&str, &[u8])) -> Vec<u8> {
    let mut b = vec![];
    let name = file.0.replace(['"', '\r', '\n'], "_");
    b.extend(format!("--{boundary}\r\ncontent-disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n").bytes());
    b.extend(b"content-type: application/octet-stream\r\n\r\n");
    b.extend(file.1);
    for (k, v) in fields {
        b.extend(format!("\r\n--{boundary}\r\ncontent-disposition: form-data; name=\"{k}\"\r\n\r\n{v}").bytes());
    }
    b.extend(format!("\r\n--{boundary}--\r\n").bytes());
    b
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    if let Some(bad) = check_params(TRANSCRIBE_PARAMS, &ctx.params) {
        return Err(bad);
    }
    let audio = ctx.input.audio.clone().ok_or(r#""transcribe" takes { audio: <path or blob:id>, lang? }"#)?;
    let bin = bin_for_run(&ctx).await?;
    let name = ctx.model.name.clone();
    let find = async || MODELS.get().await.map(|all| all.into_iter().find(|x| x.name == name));
    let g = match find().await? {
        Some(g) => g,
        None => {
            let all = entries().await;
            let e = all
                .iter()
                .find(|x| x.engine == CatalogEngine::Whisper && x.id == name)
                .ok_or_else(|| format!("{} is no longer on disk", ctx.model.id))?;
            fetch_entry(e, &downloading(ctx.progress.clone(), e.file.clone())).await?;
            find().await?.ok_or_else(|| format!("downloaded {}, but it is not where aipro looks", e.file))?
        }
    };
    let id = ctx.model.id.clone();
    let s = lock(&SERVERS).get(&id).cloned().filter(|s| s.ready.load(Ordering::SeqCst));
    let s = match s {
        Some(s) if s.proc.running() => s,
        dead => {
            if let Some(d) = dead {
                unregister(&id, &d); // it died after loading
            }
            let (model, in_use) = (ctx.model.clone(), ctx.in_use.clone());
            STARTS.join(&id, move |say| start_server(model, in_use, bin, g, say), |p| (ctx.progress)(p)).await?
        }
    };
    (ctx.progress)(Progress::new("run", Some(-1.0), Some("transcribing".into())));
    let bytes = tokio::fs::read(&audio).await.map_err(|e| format!("{audio}: {e}"))?;
    let later = translate_later(&ctx.params, &name);
    let mut fields = vec![
        ("response_format".to_string(), "verbose_json".to_string()),
        ("language".into(), ctx.input.lang.clone().unwrap_or_else(|| "auto".into())),
    ];
    fields.extend(ctx.params.iter().filter(|(k, _)| !(later && *k == "translate")).map(|(k, v)| (k.clone(), field(v))));
    static N: AtomicU64 = AtomicU64::new(0);
    let boundary = format!("aipro-{:x}-{}", now_ms(), N.fetch_add(1, Ordering::Relaxed));
    let file = audio.rsplit('/').next().filter(|f| !f.is_empty()).unwrap_or("audio");
    let t0 = Instant::now();
    // no deadline: a long recording takes as long as it takes (the caller cancels by dropping)
    let res = LOOPBACK
        .post(format!("http://127.0.0.1:{}/inference", s.port))
        .header("content-type", format!("multipart/form-data; boundary={boundary}"))
        .body(form(&boundary, &fields, (file, &bytes)))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !res.status().is_success() {
        let status = res.status().as_u16();
        let text = res.text().await.unwrap_or_default();
        return Err(format!("whisper {status}: {}", text.chars().take(200).collect::<String>()));
    }
    let v: Value = res.json().await.map_err(|e| format!("whisper: {e}"))?;
    let raw: Vec<RawSegment> = match &v["segments"] {
        Value::Null => vec![],
        s => serde_json::from_value(s.clone()).map_err(|e| format!("whisper: {e}"))?,
    };
    let segments = segments_of(&raw);
    let secs = segments.last().map_or(0.0, |s| s.end);
    let took = t0.elapsed().as_secs_f64().max(0.001);
    let p = aipro_contract::Progress {
        avg: Some(if secs > 0.0 { (secs / took * 10.0).round() / 10.0 } else { 0.0 }),
        unit: Some("×realtime".into()),
        ..Default::default()
    };
    (ctx.progress)(Progress { p, fits_gpu: None });
    let lang = v["language"].as_str().map(String::from);
    let mut value = json!({
        "text": v["text"].as_str().unwrap_or("").trim(),
        "lang": lang.clone().or(ctx.input.lang.clone()).unwrap_or_default(),
        "segments": segments,
    });
    if later && !lang.unwrap_or_default().to_lowercase().starts_with("en") {
        value["toEnglish"] = json!(true);
    }
    Ok(Output::Value { value })
}

pub struct Whisper;

pub static WHISPER: Whisper = Whisper;

impl Engine for Whisper {
    fn id(&self) -> &'static str {
        "whisper"
    }
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>> {
        Box::pin(info())
    }
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>> {
        Box::pin(run(ctx))
    }
    /// Per model, on first request.
    fn start(&self) -> BoxFut<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn stop(&self) -> BoxFut<'_, ()> {
        Box::pin(async {
            let ids: Vec<String> = lock(&SERVERS).keys().cloned().collect();
            let mut set = tokio::task::JoinSet::new();
            for id in ids {
                set.spawn(stop_server(id));
            }
            set.join_all().await;
        })
    }
    fn unload<'a>(&'a self, id: &'a str) -> BoxFut<'a, ()> {
        Box::pin(stop_server(id.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_ggml_transcribers() {
        assert!(is_model("ggml-large-v3-turbo.bin"));
        for n in ["ggml-silero-v5.1.2.bin", "ggml-VAD.bin", "model.bin", "ggml-base.gguf"] {
            assert!(!is_model(n), "{n}");
        }
        assert_eq!(need(GB), 1_932_735_283); // 1.3 GB + 0.5 GB
    }

    #[test]
    fn turbo_translates_later() {
        let p = |v: Value| BTreeMap::from([("translate".to_string(), v)]);
        assert!(translate_later(&p(json!(true)), "ggml-large-v3-Turbo"));
        assert!(translate_later(&p(json!("true")), "ggml-large-v3-turbo"));
        assert!(!translate_later(&p(json!(true)), "ggml-large-v3"), "it translates itself");
        assert!(!translate_later(&p(json!(1)), "ggml-large-v3-turbo"));
        assert!(!translate_later(&BTreeMap::new(), "ggml-large-v3-turbo"));
    }

    #[test]
    fn a_form_whisper_reads() {
        let f = [("language".to_string(), "cs".to_string()), ("temperature".into(), field(&json!(0.2)))];
        let body = String::from_utf8(form("B", &f, ("a\"b.wav", b"RIFF"))).unwrap();
        assert_eq!(
            body,
            "--B\r\ncontent-disposition: form-data; name=\"file\"; filename=\"a_b.wav\"\r\n\
             content-type: application/octet-stream\r\n\r\nRIFF\
             \r\n--B\r\ncontent-disposition: form-data; name=\"language\"\r\n\r\ncs\
             \r\n--B\r\ncontent-disposition: form-data; name=\"temperature\"\r\n\r\n0.2\
             \r\n--B--\r\n"
        );
        assert_eq!((field(&json!("x")), field(&json!(true))), ("x".into(), "true".into()));
    }
}

//! music — ACE-Step 1.5 (text → music, instrumental or sung). A sidecar that serves HTTP on
//! loopback, started on first use. Adopts an existing install (composer's /opt/models/composer) in
//! place; else ~/.aipro/engines/music. ACE-Step has no job cancel: cancelling stops the sidecar, so
//! the GPU really stops (the next request starts it again).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Cap, File, Output};
use aipro_io::paths::{self, out_file};
use aipro_io::proc::{GRACE, Proc, Spawn, clean, dir_size, failure_from_log, free_port, place_gpu};
use aipro_pick::models::{Model, RuntimeId, vram_need};
use aipro_runners::hw::GB;
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::params::{MUSIC_PARAMS, check_params};
use regex::Regex;
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;

use crate::engines::Engine;
use crate::flight::{Flights, Say};
use crate::room::ensure_room_spill;
use crate::run::{Progress, RunCtx};
use crate::worker::Undo;
use crate::{BoxFut, LOOPBACK, exists, lock};

const ADOPT: &str = "/opt/models/composer";
const LM: &str = "acestep-5Hz-lm-1.7B";
/// GPU memory ACE-Step needs with its models kept in RAM between their steps.
const OFFLOAD_FLOOR_B: u64 = 6 * aipro_runners::hw::GB;

/// Its folder, and whether it is another app's install.
async fn root() -> (PathBuf, bool) {
    if let Some(d) = std::env::var_os("AIPRO_MUSIC_ROOT") {
        return (d.into(), false);
    }
    if exists(Path::new(ADOPT).join("engine/acestep")).await {
        return (ADOPT.into(), true);
    }
    (paths::home().join("engines/music"), false)
}

/// A checkpoint whose weights would actually load: every shard its index names is here. Pure.
fn complete(names: &[String], index: Option<&Value>) -> bool {
    let Some(index) = index else {
        return names.iter().any(|n| n.ends_with(".safetensors") || n.ends_with(".bin"));
    };
    let shards: Vec<&str> =
        index["weight_map"].as_object().into_iter().flatten().filter_map(|x| x.1.as_str()).collect();
    !shards.is_empty() && shards.iter().all(|s| names.iter().any(|n| n == s))
}

async fn has_weights(dir: &Path) -> bool {
    let Ok(mut rd) = tokio::fs::read_dir(dir).await else { return false };
    let mut names = vec![];
    while let Ok(Some(e)) = rd.next_entry().await {
        if e.file_type().await.is_ok_and(|t| t.is_file()) {
            names.push(e.file_name().to_string_lossy().into_owned());
        }
    }
    let Some(index) = names.iter().find(|n| n.ends_with(".safetensors.index.json")) else {
        return complete(&names, None);
    };
    let read = tokio::fs::read_to_string(dir.join(index)).await.ok();
    match read.and_then(|s| serde_json::from_str::<Value>(&s).ok()) {
        Some(v) => complete(&names, Some(&v)),
        None => false,
    }
}

static PROC: LazyLock<Proc> = LazyLock::new(|| {
    let noise = Regex::new(r#""(GET|POST) /(health|v1/model_inventory|query_result)[^"]*" 200"#).unwrap();
    Proc::new("music", paths::run(), Some(noise))
});
static PORT: AtomicU16 = AtomicU16::new(0);
/// The checkpoint ACE-Step has loaded, as it last said.
static LOADED: Mutex<Option<String>> = Mutex::new(None);
static STARTING: AtomicBool = AtomicBool::new(false);
static STARTS: Flights<(), ()> = Flights::new();
/// One load per checkpoint, shared by every request for it.
static LOADS: Flights<(), Progress> = Flights::new();
/// One job at a time: ACE-Step's sidecar runs one.
static ONE: LazyLock<Semaphore> = LazyLock::new(|| Semaphore::new(1));

fn base() -> String {
    format!("http://127.0.0.1:{}", PORT.load(Ordering::SeqCst))
}

/// One call: its `{ data, error }` answer's data.
async fn api(path: &str, body: Option<Value>, limit: Duration) -> Result<Value, String> {
    let url = format!("{}{path}", base());
    let req = match body {
        None => LOOPBACK.get(url),
        Some(b) => LOOPBACK.post(url).json(&b),
    };
    let res = req.timeout(limit).send().await.map_err(|e| format!("music {path}: {e}"))?;
    if !res.status().is_success() {
        let status = res.status().as_u16();
        let text = res.text().await.unwrap_or_default();
        return Err(format!("music {path}: HTTP {status} {}", text.chars().take(200).collect::<String>()));
    }
    let mut env: Value = res.json().await.map_err(|e| format!("music {path}: {e}"))?;
    match env["error"].as_str().filter(|e| !e.is_empty()) {
        Some(e) => Err(format!("music {path}: {e}")),
        None => Ok(env["data"].take()),
    }
}

async fn healthy() -> bool {
    if !PROC.running() {
        return false;
    }
    let Ok(inv) = api("/v1/model_inventory", None, Duration::from_secs(4)).await else { return false };
    let models = inv["models"].as_array().cloned().unwrap_or_default();
    *lock(&LOADED) = models.iter().find(|m| m["is_loaded"] == true).and_then(|m| m["name"].as_str().map(String::from));
    true
}

/// Start the sidecar on `gpu` (the referee's pick; "" = best by reserve) — one start for all.
/// `offload`: the card lacks the room, models wait in RAM.
async fn start(gpu: String, offload: bool) -> Result<(), String> {
    if healthy().await {
        return Ok(());
    }
    STARTS.join("music", move |_| boot(gpu, offload), |_| {}).await
}

async fn boot(gpu: String, offload: bool) -> Result<(), String> {
    STARTING.store(true, Ordering::SeqCst);
    // a cancelled or failed start leaves no sidecar half up
    let undo = Undo::new(|| {
        STARTING.store(false, Ordering::SeqCst);
        drop(tokio::spawn(stop()));
    });
    PROC.stop(GRACE).await; // one that runs but does not answer starts over
    let (dir, _) = root().await;
    PORT.store(free_port(8011), Ordering::SeqCst);
    let gpu = if gpu.is_empty() { place_gpu() } else { gpu };
    let ds = |p: &Path| p.to_string_lossy().into_owned();
    let mut env = vec![
        ("ACESTEP_PROJECT_ROOT".to_string(), ds(&dir)),
        ("ACESTEP_CHECKPOINTS_DIR".into(), ds(&dir.join("checkpoints"))),
        ("HF_HOME".into(), ds(&dir.join("hf"))),
        ("ACESTEP_INIT_LLM".into(), "true".into()),
        ("ACESTEP_LM_MODEL_PATH".into(), LM.into()),
        ("PYTHONUNBUFFERED".into(), "1".into()),
    ];
    if !gpu.is_empty() {
        env.extend([("CUDA_VISIBLE_DEVICES".into(), gpu), ("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into())]);
    }
    // The venv's own entry point, not `uv run`: a launcher in between survives as the parent while
    // its Python child keeps the GPU.
    let api_bin = ds(&dir.join("engine/.venv/bin/acestep-api"));
    let args = ["--host".to_string(), "127.0.0.1".into(), "--port".into(), PORT.load(Ordering::SeqCst).to_string()];
    if offload {
        env.extend(["ACESTEP_OFFLOAD_TO_CPU", "ACESTEP_OFFLOAD_DIT_TO_CPU"].map(|k| (k.to_string(), "true".into())));
    }
    PROC.start(&api_bin, &args, Spawn { cwd: Some(dir.join("engine")), env, ..Spawn::default() }).await?;
    for _ in 0..240 {
        if healthy().await {
            undo.disarm();
            STARTING.store(false, Ordering::SeqCst);
            return Ok(());
        }
        if !PROC.running() {
            let why = failure_from_log(&PROC.log());
            return Err(if why.is_empty() { "music engine exited during start".into() } else { why });
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    Err("music engine did not answer within 4 min".into())
}

async fn stop() {
    PROC.stop(GRACE).await;
    *lock(&LOADED) = None;
}

/// `model` up in a fresh sidecar placed by the referee. A model switch inside ACE-Step keeps the
/// old weights resident: restart instead, so the old model really leaves the GPU. Its caller holds
/// the one job's turn, so a failed load is stopped there (the sidecar is already down by then).
async fn load(model: String, need_b: u64, in_use: Vec<String>, say: Say<Progress>) -> Result<(), String> {
    say(Progress::new("start", Some(-1.0), Some("making room".into())));
    stop().await;
    let (gpu, turn, spilled) = ensure_room_spill(need_b, OFFLOAD_FLOOR_B, &in_use, Some(&PROC)).await?;
    // A cancelled load's turn ends when the sidecar is gone (see `Turn::holds`).
    let turn = turn.holds(PROC.clone());
    say(Progress::new("start", None, Some(format!("starting on GPU {gpu}"))));
    start(gpu, spilled).await?;
    say(Progress::new("load", None, Some(format!("loading {model}"))));
    let init = json!({ "model": model, "init_llm": true, "lm_model_path": LM });
    api("/v1/init", Some(init), Duration::from_secs(30 * 60)).await?;
    *lock(&LOADED) = Some(model);
    turn.done();
    Ok(())
}

/// "10:33:00 | INFO | [generate_music] Preparing inputs..." → "Preparing inputs" · tqdm bars → their
/// label. Pure.
fn stage(t: &str) -> String {
    static RES: LazyLock<[Regex; 4]> = LazyLock::new(|| {
        [r"^\d\d:\d\d:\d\d \| \w+ \| ", r"^\[\w+\] ", r":?\s*\d+%\|.*$", r"\.{3}$"].map(|r| Regex::new(r).unwrap())
    });
    let s = RES.iter().fold(t.to_string(), |s, r| r.replace(&s, "").into_owned());
    s.chars().take(80).collect()
}

/// A finite number, else `d`.
fn n(v: Option<&Value>, d: f64) -> f64 {
    v.and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(d)
}

/// The job: aipro's defaults, the request's params over them, then what aipro fixes. Pure.
fn task_body(p: &BTreeMap<String, Value>, prompt: &str, lyrics: Option<&str>, model: &str) -> Value {
    let turbo = model.contains("turbo");
    let mut b: Map<String, Value> = json!({
        "audio_duration": 30,
        "inference_steps": if turbo { 8 } else { 64 },
        "vocal_language": "en",
        "thinking": false,
        "use_random_seed": !p.contains_key("seed"),
        "use_adg": !turbo,
        "batch_size": 1,
        "shift": 3.0,
    })
    .as_object()
    .cloned()
    .unwrap_or_default();
    b.extend(p.iter().map(|(k, v)| (k.clone(), v.clone())));
    let fixed = json!({
        "guidance_scale": if turbo { 1.0 } else { n(p.get("guidance_scale"), 8.0) },
        "prompt": prompt,
        "lyrics": lyrics.filter(|l| !l.is_empty()).unwrap_or("[inst]"),
        "model": model,
        "audio_format": "wav",
        "task_type": "text2music",
        "use_format": false,
        "lm_model_path": LM,
    });
    b.extend(fixed.as_object().cloned().unwrap_or_default());
    Value::Object(b)
}

/// ACE-Step's progress: a fraction, or a percentage; -1 unknown. Pure.
fn pct_of(pr: &Value) -> f64 {
    pr.as_f64().map_or(-1.0, |p| if p > 1.0 { p / 100.0 } else { p })
}

/// A render: where ACE-Step wrote it (its URL's `path`), else its URL.
fn render_path(file: &str) -> String {
    let url = reqwest::Url::parse(&format!("http://x{file}")).ok();
    let path = url.and_then(|u| u.query_pairs().find(|(k, _)| k == "path").map(|(_, v)| v.into_owned()));
    path.unwrap_or_else(|| file.into())
}

/// Poll the job to its end; its renders copied out.
async fn job(ctx: &RunCtx, body: Value) -> Result<Output, String> {
    let task = api("/release_task", Some(body), Duration::from_secs(60)).await?;
    let task_id = task["task_id"].as_str().unwrap_or_default().to_string();
    (ctx.progress)(Progress::new("run", None, Some("queued".into())));
    let t0 = Instant::now();
    let ids = json!({ "task_id_list": json!([task_id]).to_string() });
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let rows = api("/query_result", Some(ids.clone()), Duration::from_secs(20)).await?;
        let Some(row) = rows.as_array().into_iter().flatten().find(|r| r["task_id"] == task_id.as_str()) else {
            continue;
        };
        // "[]" before the job starts
        let items: Vec<Value> = row["result"].as_str().and_then(|r| serde_json::from_str(r).ok()).unwrap_or_default();
        let first = items.first().cloned().unwrap_or(Value::Null);
        if row["status"] == 2 {
            let why = clean(first["error"].as_str().unwrap_or(""));
            let why = if why.is_empty() { failure_from_log(&PROC.log()) } else { why };
            return Err(if why.is_empty() { "music job failed".into() } else { why });
        }
        let text = clean(row["progress_text"].as_str().unwrap_or(""));
        static WORDY: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)[a-z]{3}").unwrap());
        let note = if WORDY.is_match(&text) { stage(&text) } else { String::new() };
        let p =
            aipro_contract::Progress { pct: Some(pct_of(&first["progress"])), note: Some(note), ..Default::default() };
        (ctx.progress)(Progress { p, fits_gpu: None });
        if row["status"] != 1 {
            continue;
        }
        let secs = n(ctx.params.get("audio_duration"), 30.0) * items.len() as f64;
        let took = t0.elapsed().as_secs_f64().max(1.0);
        let p = aipro_contract::Progress {
            phase: Some("save".into()),
            pct: Some(1.0),
            rate: Some(0.0),
            avg: Some((secs / took * 10.0).round() / 10.0),
            unit: Some("×realtime".into()),
            ..Default::default()
        };
        (ctx.progress)(Progress { p, fits_gpu: None });
        let mut files = vec![];
        for (i, it) in items.iter().enumerate() {
            let path = out_file(ctx.model.runtime.as_str(), &format!("{i}.wav")).await.map_err(|e| e.to_string())?;
            let file = it["file"].as_str().unwrap_or_default();
            if tokio::fs::copy(render_path(file), &path).await.is_err() {
                let res = LOOPBACK.get(format!("{}{file}", base())).timeout(Duration::from_secs(120)).send().await;
                let res = res.map_err(|e| format!("music: could not fetch the render ({e})"))?;
                if !res.status().is_success() {
                    return Err(format!("music: could not fetch the render (HTTP {})", res.status().as_u16()));
                }
                let bytes = res.bytes().await.map_err(|e| format!("music: could not fetch the render ({e})"))?;
                tokio::fs::write(&path, bytes).await.map_err(|e| format!("{}: {e}", path.display()))?;
            }
            let meta: BTreeMap<String, Value> =
                it["metas"].as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())).collect();
            files.push(File {
                path: path.to_string_lossy().into_owned(),
                mime: "audio/wav".into(),
                blob: String::new(),
                meta: Some(meta),
            });
        }
        return Ok(Output::Files { files });
    }
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    let prompt = ctx.input.prompt.clone().filter(|p| !p.is_empty()).ok_or(r#""music" takes { prompt, lyrics? }"#)?;
    if let Some(bad) = check_params(MUSIC_PARAMS, &ctx.params) {
        return Err(bad);
    }
    let model = ctx.model.name.clone();
    // One job at a time: the sidecar runs one, and another request's load (a model switch stops
    // it) or cancel would stop it under the job that is running.
    let one = ONE.acquire().await.map_err(|e| e.to_string())?;
    // No engine-side cancel: a dropped request stops the sidecar, the turn going with the stop so
    // the next request starts one of its own instead of being stopped by this one.
    let undo = Undo::new(move || {
        drop(tokio::spawn(async move {
            let _one = one;
            stop().await
        }))
    });
    if !PROC.running() || lock(&LOADED).as_deref() != Some(&model) {
        let (m, need_b, in_use) = (model.clone(), vram_need(&ctx.model) as u64, ctx.in_use.clone());
        LOADS.join(&model, move |say| load(m, need_b, in_use, say), |p| (ctx.progress)(p)).await?;
    }
    let r = job(&ctx, task_body(&ctx.params, &prompt, ctx.input.lyrics.as_deref(), &model)).await;
    undo.disarm();
    r
}

async fn info() -> Result<(EngineInfo, Vec<Model>), String> {
    let (dir, adopted) = root().await;
    let ck = dir.join("checkpoints");
    let installed = exists(dir.join("engine/acestep")).await && exists(dir.join("engine/.venv")).await;
    let mut names = vec![];
    if let Ok(mut rd) = tokio::fs::read_dir(&ck).await {
        while let Ok(Some(e)) = rd.next_entry().await {
            let n = e.file_name().to_string_lossy().into_owned();
            if e.file_type().await.is_ok_and(|t| t.is_dir())
                && n.starts_with("acestep-v")
                && has_weights(&e.path()).await
            {
                names.push(n);
            }
        }
    }
    names.sort();
    let up = healthy().await;
    let loaded = lock(&LOADED).clone().filter(|_| up);
    let mut models = vec![];
    for n in &names {
        let xl = n.contains("xl");
        models.push(Model {
            tasks: vec![Cap::Music],
            size_b: dir_size(&ck.join(n)).await,
            params: if xl { "4B" } else { "2B" }.into(),
            quant: if n.contains("turbo") { "turbo" } else { "sft" }.into(),
            family: "ace-step-1.5".into(),
            // bf16 weights (the files are fp32) + the 1.7B planner LM + VAE/encoder + work
            need_b: Some(if xl { 15 } else { 11 } * GB),
            loaded: loaded.as_ref() == Some(n),
            ..Model::new(n, RuntimeId::Music, installed)
        });
    }
    let code = PROC.exit_code();
    let state = if !installed || names.is_empty() {
        EngineState::Missing
    } else if STARTING.load(Ordering::SeqCst) {
        EngineState::Starting
    } else if up {
        EngineState::Ready
    } else if code.is_some_and(|c| c != 0 && c != 143) {
        EngineState::Error
    } else {
        EngineState::Stopped
    };
    let log = PROC.log();
    let note = if !installed {
        format!("not installed in {}", dir.display())
    } else if names.is_empty() {
        format!("no complete checkpoint in {}", ck.display())
    } else if state == EngineState::Error {
        failure_from_log(&log)
    } else if up {
        loaded.as_ref().map_or("idle — loads on first request".into(), |l| format!("{l} in memory"))
    } else {
        "starts on first request".into()
    };
    let info = EngineInfo {
        id: "music".into(),
        name: "ACE-Step music".into(),
        tasks: vec![Cap::Music],
        state,
        note,
        home: dir.to_string_lossy().into_owned(),
        adopted,
        startable: true,
        loaded: loaded.map(|l| format!("music/{l}")).into_iter().collect(),
        log: log[log.len().saturating_sub(40)..].to_vec(),
    };
    Ok((info, models))
}

pub struct Music;

pub static MUSIC: Music = Music;

impl Engine for Music {
    fn id(&self) -> &'static str {
        "music"
    }
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>> {
        Box::pin(info())
    }
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>> {
        Box::pin(run(ctx))
    }
    fn start(&self) -> BoxFut<'_, Result<(), String>> {
        Box::pin(start(String::new(), false))
    }
    fn stop(&self) -> BoxFut<'_, ()> {
        Box::pin(stop())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_checkpoints() {
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(complete(&names(&["config.json", "model.safetensors"]), None));
        assert!(complete(&names(&["pytorch_model.bin"]), None));
        assert!(!complete(&names(&["config.json"]), None));
        let index = json!({ "weight_map": { "a": "m-1.safetensors", "b": "m-2.safetensors", "c": "m-1.safetensors" } });
        assert!(complete(&names(&["m-1.safetensors", "m-2.safetensors"]), Some(&index)));
        assert!(!complete(&names(&["m-1.safetensors"]), Some(&index)), "a shard missing");
        assert!(!complete(&names(&["m-1.safetensors"]), Some(&json!({}))), "an index of nothing");
    }

    #[test]
    fn stages_read() {
        assert_eq!(stage("10:33:00 | INFO | [generate_music] Preparing inputs..."), "Preparing inputs");
        assert_eq!(stage("Decoding audio: 45%|████▌     | 9/20 [00:03<00:04]"), "Decoding audio");
        assert_eq!(stage("x".repeat(100).as_str()).len(), 80);
    }

    #[test]
    fn the_job_asked() {
        let p = BTreeMap::from([("seed".to_string(), json!(7)), ("audio_duration".into(), json!(60))]);
        let b = task_body(&p, "lofi", None, "acestep-v15-turbo");
        assert_eq!((b["inference_steps"].clone(), b["use_random_seed"].clone()), (json!(8), json!(false)));
        assert_eq!((b["audio_duration"].clone(), b["guidance_scale"].clone()), (json!(60), json!(1.0)));
        assert_eq!(
            (b["lyrics"].as_str(), b["use_adg"].clone(), b["seed"].clone()),
            (Some("[inst]"), json!(false), json!(7))
        );
        let p = BTreeMap::from([("guidance_scale".to_string(), json!(5)), ("model".into(), json!("evil"))]);
        let b = task_body(&p, "jazz", Some("la la"), "acestep-v15-sft");
        assert_eq!((b["inference_steps"].clone(), b["guidance_scale"].clone()), (json!(64), json!(5.0)));
        assert_eq!(
            (b["model"].as_str(), b["lyrics"].as_str()),
            (Some("acestep-v15-sft"), Some("la la")),
            "aipro's own"
        );
        assert_eq!((b["use_random_seed"].clone(), b["use_adg"].clone()), (json!(true), json!(true)));
        assert_eq!(task_body(&BTreeMap::new(), "x", None, "sft")["guidance_scale"], json!(8.0));
    }

    #[test]
    fn progress_and_renders() {
        assert_eq!((pct_of(&json!(0.5)), pct_of(&json!(50)), pct_of(&Value::Null)), (0.5, 0.5, -1.0));
        assert_eq!(render_path("/v1/audio?path=%2Ftmp%2Fa%20b.wav&x=1"), "/tmp/a b.wav");
        assert_eq!(render_path("/files/a.wav"), "/files/a.wav");
    }
}

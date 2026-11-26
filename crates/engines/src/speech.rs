//! speech — aipro's text-to-speech engine: Kokoro (8 languages, natural) and Piper (a voice per
//! language, light) in one Python worker on the CPU — no GPU memory taken. Models: in aipro's store
//! (files or symlinks); a default per language downloads on first use. The worker's Python
//! environment is aipro's own, made with uv on first use.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use aipro_contract::{Cap, File, Output};
use aipro_io::paths::{self, Place, StoreScan, files_in, out_file};
use aipro_io::proc::{GRACE, Spawn};
use aipro_media::catalog::{CATALOG, Engine as CatalogEngine, total_b};
use aipro_pick::models::{Model, RuntimeId, base_lang, speaks};
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::params::{SPEECH_PARAMS, check_params};
use serde_json::{Value, json};

use crate::acquire::entries;
use crate::download::{downloading, fetch_entry};
use crate::engines::Engine;
use crate::flight::Flights;
use crate::run::{Progress, RunCtx};
use crate::worker::{Worker, store_of, uv_install};
use crate::{BoxFut, exists, lock, py};

fn engine_dir() -> PathBuf {
    paths::home().join("engines/speech")
}

fn python() -> PathBuf {
    engine_dir().join(".venv/bin/python")
}

const PACKAGES: [&str; 3] = ["kokoro-onnx", "soundfile", "piper-tts"];

static INSTALL: Flights<(), Progress> = Flights::new();

/// The worker's Python, set up once — concurrent requests share the one install.
async fn install(ctx: &RunCtx) -> Result<(), String> {
    let job = |say: crate::flight::Say<Progress>| async move {
        say(Progress::new("install", Some(-1.0), Some("setting up the speech engine (once)".into())));
        let no_uv = "speech needs uv to set up its Python (https://docs.astral.sh/uv)";
        uv_install("speech", &engine_dir().join(".venv"), &PACKAGES, no_uv).await
    };
    INSTALL.join("speech", job, |p| (ctx.progress)(p)).await
}

// ── models ────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    Kokoro,
    Piper,
}

#[derive(Clone)]
struct Voice {
    name: String,
    kind: Kind,
    path: String,
    /// Kokoro's voice bank.
    voices: Option<String>,
    size_b: u64,
    langs: Vec<String>,
    place: Place,
}

/// A Piper voice's language, from its `.onnx.json`.
fn piper_lang(meta: &Value) -> Option<String> {
    let l = meta["language"]["code"].as_str().or(meta["espeak"]["voice"].as_str())?;
    Some(base_lang(l))
}

type Scan = fn() -> BoxFut<'static, Result<Vec<Voice>, String>>;

/// Kokoro (an .onnx with a voices*.bin beside it) and Piper voices (an .onnx with its .onnx.json)
/// in aipro's store.
static VOICES: LazyLock<StoreScan<Vec<Voice>, Scan>> = LazyLock::new(|| {
    StoreScan::new(|| {
        Box::pin(async {
            let is_bank = |n: &str| n.starts_with("voices") && n.ends_with(".bin");
            let files = files_in(paths::models(), 3, move |n| n.ends_with(".onnx") || is_bank(n)).await;
            let kokoro = CATALOG.iter().find(|e| e.id == "kokoro-v1.0").and_then(|e| e.langs.clone());
            let mut out = vec![];
            for f in files.iter().filter(|x| x.path.extension().is_some_and(|e| e == "onnx")) {
                let path = f.path.to_string_lossy().into_owned();
                let stem = f.path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                let dir = f.path.parent().unwrap_or(&f.path).to_string_lossy().into_owned();
                let bank = files.iter().find(|x| x.path.to_string_lossy().starts_with(&format!("{dir}/voices")));
                let (kind, name, voices, langs) = match bank {
                    Some(b) if stem.to_lowercase().contains("kokoro") => {
                        let bank = Some(b.path.to_string_lossy().into_owned());
                        (Kind::Kokoro, stem, bank, kokoro.clone().unwrap_or_default())
                    }
                    _ => {
                        let meta = tokio::fs::read_to_string(format!("{path}.json")).await.ok();
                        let meta = meta.and_then(|m| serde_json::from_str(&m).ok()).unwrap_or(Value::Null);
                        let Some(lang) = piper_lang(&meta) else { continue };
                        (Kind::Piper, format!("piper-{stem}"), None, vec![lang])
                    }
                };
                let place = paths::place(&f.path).await;
                out.push(Voice { name, kind, path, voices, size_b: f.size_b, langs, place });
            }
            Ok(out)
        })
    })
});

// ── worker ────────────────────────────────────────────────────────────

static WORKER: LazyLock<Worker> = LazyLock::new(|| Worker::new("speech"));
/// Model ids the worker has loaded.
static WARM: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

async fn ask(job: Value) -> Result<Value, String> {
    let w = &*WORKER;
    if !w.proc.running() {
        lock(&WARM).clear();
        let (files, dest) = (py::files("speech.py"), engine_dir().join("src"));
        let src = tokio::task::spawn_blocking(move || aipro_io::engine_src::materialise(&files, &dest, "speech.py"))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("speech.py: {e}"))?;
        let env = vec![("PYTHONUNBUFFERED".into(), "1".into())];
        let args = ["-u".to_string(), src.to_string_lossy().into_owned()];
        w.proc.start(&python().to_string_lossy(), &args, Spawn { env, ..Spawn::default() }).await?;
    }
    w.ask(job).await
}

// ── engine ────────────────────────────────────────────────────────────

/// The models it has loaded, while it runs.
fn warm() -> BTreeSet<String> {
    if WORKER.proc.running() { lock(&WARM).clone() } else { BTreeSet::new() }
}

async fn info() -> Result<(EngineInfo, Vec<Model>), String> {
    let on_disk = VOICES.get().await?;
    let warm = warm();
    let model = |name: &str, size_b: u64, langs: Vec<String>| Model {
        tasks: vec![Cap::Speech],
        size_b,
        need_b: Some(0), // CPU: no GPU memory
        family: if name.contains("kokoro") { "kokoro" } else { "piper" }.into(),
        loaded: warm.contains(&format!("speech/{name}")),
        langs: Some(langs),
        ..Model::new(name, RuntimeId::Speech, true)
    };
    let mut models: Vec<Model> = on_disk
        .iter()
        .map(|v| Model {
            store: Some(store_of(&v.place)),
            path: Some(v.path.clone()),
            real: Some(v.place.real.to_string_lossy().into_owned()),
            ..model(&v.name, v.size_b, v.langs.clone())
        })
        .collect();
    for e in entries().await {
        if e.engine == CatalogEngine::Speech && !on_disk.iter().any(|v| v.name == e.id) {
            let (params, download_b, by) = (e.params.clone(), Some(total_b(&e)), e.by.clone());
            models.push(Model {
                params,
                download_b,
                by,
                ..model(&e.id, e.size_b, e.langs.clone().unwrap_or_default())
            });
        }
    }
    let running = WORKER.proc.running();
    let log = WORKER.proc.log();
    let note = if !exists(python()).await {
        "sets up on first use (CPU only — no GPU memory)".into()
    } else if !warm.is_empty() {
        format!("{} in memory", warm.iter().map(|x| &x["speech/".len()..]).collect::<Vec<_>>().join(", "))
    } else {
        "CPU only — starts on first request".into()
    };
    let info = EngineInfo {
        id: "speech".into(),
        name: "Speech (Kokoro · Piper)".into(),
        tasks: vec![Cap::Speech],
        state: if running { EngineState::Ready } else { EngineState::Stopped },
        note,
        home: engine_dir().to_string_lossy().into_owned(),
        adopted: false,
        startable: false,
        loaded: warm.into_iter().collect(),
        log: log[log.len().saturating_sub(40)..].to_vec(),
    };
    Ok((info, models))
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    if let Some(bad) = check_params(SPEECH_PARAMS, &ctx.params) {
        return Err(bad);
    }
    let text = ctx.input.text.clone().filter(|t| !t.is_empty()).ok_or(r#""speech" takes { text, lang?, voice? }"#)?;
    let lang = ctx.input.lang.as_deref();
    if !speaks(&ctx.model, lang) {
        let (id, l) = (&ctx.model.id, lang.unwrap_or_default());
        return Err(format!(r#"{id} does not speak "{l}" — ask with lang so aipro picks a voice that does"#));
    }
    if !exists(python()).await {
        install(&ctx).await?;
    }
    let name = ctx.model.name.clone();
    let find = async || VOICES.get().await.map(|all| all.into_iter().find(|x| x.name == name));
    let v = match find().await? {
        Some(v) => v,
        None => {
            let all = entries().await;
            let e = all
                .iter()
                .find(|x| x.engine == CatalogEngine::Speech && x.id == name)
                .ok_or_else(|| format!("{} is no longer on disk", ctx.model.id))?;
            fetch_entry(e, &downloading(ctx.progress.clone(), e.id.clone())).await?;
            find().await?.ok_or_else(|| format!("downloaded {}, but it is not where aipro looks", e.id))?
        }
    };
    let phase = if warm().contains(&ctx.model.id) { "run" } else { "load" };
    (ctx.progress)(Progress::new(phase, Some(-1.0), Some("speaking".into())));
    let out = out_file("speech", "0.wav").await.map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let r = ask(json!({
        "kind": if v.kind == Kind::Kokoro { "kokoro" } else { "piper" },
        "model": v.path,
        "voices": v.voices,
        "text": text,
        "voice": ctx.input.voice,
        "lang": lang,
        "speed": ctx.params.get("speed"),
        "out": out,
    }))
    .await?;
    if r["ok"] != true {
        return Err(r["error"].as_str().unwrap_or("speech failed").into());
    }
    lock(&WARM).insert(ctx.model.id.clone());
    let secs = r["secs"].as_f64().unwrap_or(0.0);
    let took = t0.elapsed().as_secs_f64().max(0.001);
    let p = aipro_contract::Progress {
        avg: Some(if secs > 0.0 { (secs / took * 10.0).round() / 10.0 } else { 0.0 }),
        unit: Some("×realtime".into()),
        ..Default::default()
    };
    (ctx.progress)(Progress { p, fits_gpu: None });
    let mut meta = BTreeMap::from([("secs".to_string(), json!(secs)), ("lang".into(), json!(lang.unwrap_or("")))]);
    if let Some(voice) = r.get("voice").filter(|v| !v.is_null()) {
        meta.insert("voice".into(), voice.clone());
    }
    let path = out.to_string_lossy().into_owned();
    Ok(Output::Files { files: vec![File { path, mime: "audio/wav".into(), blob: String::new(), meta: Some(meta) }] })
}

pub struct Speech;

pub static SPEECH: Speech = Speech;

impl Engine for Speech {
    fn id(&self) -> &'static str {
        "speech"
    }
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>> {
        Box::pin(info())
    }
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>> {
        Box::pin(run(ctx))
    }
    fn start(&self) -> BoxFut<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn stop(&self) -> BoxFut<'_, ()> {
        Box::pin(async {
            lock(&WARM).clear();
            WORKER.proc.stop(GRACE).await;
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piper_language_from_its_json() {
        assert_eq!(piper_lang(&json!({ "language": { "code": "cs_CZ" } })).as_deref(), Some("cs"));
        assert_eq!(piper_lang(&json!({ "espeak": { "voice": "de" } })).as_deref(), Some("de"));
        assert_eq!(piper_lang(&json!({ "language": {} })), None);
        assert_eq!(piper_lang(&Value::Null), None);
    }
}

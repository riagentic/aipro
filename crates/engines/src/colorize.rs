//! colorize — black-and-white images and videos in colour, with bw2col's pipeline (DDColor ·
//! ColorMNet · ColorSurge). Adopts a bw2col checkout in place: AIPRO_COLORIZE_ROOT, else
//! ~/.aipro/engines/colorize (a link to it). A video runs bw2col's own CLI, so both give the same
//! frames; an image goes to its DDColor worker, kept warm between pictures — it is a model, and a
//! model stays loaded until something else needs the memory.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Cap, File, Output, Quality};
use aipro_io::paths::{self, out_file};
use aipro_io::proc::{GRACE, Proc, Spawn, clean, failure_from_log};
use aipro_media::colorize::{ColorizeStage, ColorizeStep, bad_colorize, colorize_step, probe_secs};
use aipro_pick::models::{Colorizes, Model, RuntimeId, vram_need};
use aipro_runners::hw::GB;
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::params::{COLORIZE_PARAMS, check_params};
use regex::Regex;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, oneshot};

use crate::engines::Engine;
use crate::room::ensure_room;
use crate::run::{Progress, RunCtx};
use crate::worker::Undo;
use crate::{BoxFut, exists, lock, now_ms, on_path};

fn root() -> PathBuf {
    std::env::var_os("AIPRO_COLORIZE_ROOT").map_or_else(|| paths::home().join("engines/colorize"), PathBuf::from)
}

fn scripts(r: &Path) -> PathBuf {
    r.join("cli/scripts")
}

/// The interpreter a venv points at: a broken link means it is gone.
fn python(r: &Path, venv: &str) -> PathBuf {
    scripts(r).join(venv).join("bin/python")
}

/// A video runs bw2col's CLI on deno.
const NO_DENO: &str = "no deno on PATH";

struct Parts {
    cli: bool,
    deno: bool,
    ddcolor: bool,
    colormnet: bool,
    colorsurge: Option<&'static str>,
}

async fn parts(r: &Path) -> Parts {
    let s = scripts(r);
    let sp = s.join("colorsurge/pretrain_models");
    let surge = exists(python(r, ".venv-colorsurge")).await && exists(sp.join("convnextv2_large_22k_384_ema.pt")).await;
    let colorsurge = match surge {
        false => None,
        true if exists(sp.join("colorsurge_large.pth")).await => Some("large"),
        true if exists(sp.join("colorsurge_tiny.pth")).await => Some("tiny"),
        true => None,
    };
    Parts {
        cli: exists(r.join("cli/main.ts")).await,
        deno: on_path("deno").await.is_some(),
        ddcolor: exists(python(r, ".venv")).await,
        colormnet: exists(s.join("colormnet/saves/DINOv2FeatureV6_LocalAtten_s2_154000.pth")).await,
        colorsurge,
    }
}

fn model(name: &str, colorizes: Colorizes, size_gb: f64, need_gb: u64) -> Model {
    Model {
        tasks: vec![Cap::Colorize],
        colorizes: Some(colorizes),
        size_b: (size_gb * GB as f64) as u64,
        need_b: Some(need_gb * GB),
        quant: "fp16".into(),
        family: "bw2col".into(),
        ..Model::new(name, RuntimeId::Colorize, true)
    }
}

// ── the image worker ──────────────────────────────────────────────────

/// Where the worker's next JSON answer goes.
static REPLY: Mutex<Option<oneshot::Sender<Value>>> = Mutex::new(None);
static WORKER: LazyLock<Proc> = LazyLock::new(|| {
    let p = Proc::new("colorize-image", paths::run(), None);
    p.on_line(|line, p| {
        let msg: Option<Value> = line.starts_with('{').then(|| serde_json::from_str(line).ok()).flatten();
        let Some(msg) = msg.filter(|_| lock(&REPLY).is_some()) else { return p.say(line) };
        if msg["status"] == "loading" || msg["status"] == "ready" {
            return; // not the answer
        }
        if let Some(tx) = lock(&REPLY).take() {
            let _ = tx.send(msg);
        }
    });
    p
});
/// The variant the worker runs.
static WORKER_MODEL: Mutex<String> = Mutex::new(String::new());
/// One picture at a time: the worker answers in order, one reply slot.
static ONE: Semaphore = Semaphore::const_new(1);

/// One JSON line to the worker → its next JSON answer. No answer (the caller gone, the time up,
/// the worker dead) stops the worker: its late answer would go to the next picture.
async fn ask(cmd: Value, limit: Duration) -> Result<Value, String> {
    let (tx, rx) = oneshot::channel();
    *lock(&REPLY) = Some(tx);
    let stop = Undo::new(|| {
        lock(&REPLY).take();
        drop(tokio::spawn(WORKER.stop(GRACE)));
    });
    let p = WORKER.clone();
    tokio::spawn(async move { p.send(&cmd.to_string()).await }).await.map_err(|e| e.to_string())??;
    let r = tokio::select! {
        biased; // its last answer is in before `wait` ends
        r = rx => r.map_err(|_| "the colour model did not answer".to_string()),
        _ = tokio::time::sleep(limit) => Err("the colour model did not answer in time".into()),
        _ = WORKER.wait() => {
            let why = failure_from_log(&WORKER.log());
            Err(if why.is_empty() { "the colour model exited".into() } else { why })
        }
    };
    if r.is_ok() {
        stop.disarm();
    }
    r
}

async fn image_run(ctx: &RunCtx, variant: String) -> Result<Output, String> {
    let _one = ONE.acquire().await.map_err(|e| e.to_string())?;
    let r = root();
    let mut _turn = None;
    if !WORKER.running() || *lock(&WORKER_MODEL) != variant {
        WORKER.stop(GRACE).await;
        (ctx.progress)(Progress::new("load", Some(-1.0), Some("making room".into())));
        let (gpu, turn) = ensure_room(vram_need(&ctx.model) as u64, &ctx.in_use, Some(&WORKER)).await?;
        _turn = Some(turn); // until the first answer: the model loads with it
        let env = [("CUDA_DEVICE_ID", gpu.as_str()), ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"), ("DDCOLOR_MODEL", &variant)];
        let mut env: Vec<(String, String)> = env.map(|(k, v)| (k.into(), v.into())).to_vec();
        env.push(("PYTHONUNBUFFERED".into(), "1".into()));
        let script = scripts(&r).join("colorize.py").to_string_lossy().into_owned();
        let spawn = Spawn { cwd: Some(scripts(&r)), env, ..Spawn::default() };
        WORKER.start(&python(&r, ".venv").to_string_lossy(), &[script], spawn).await?;
        *lock(&WORKER_MODEL) = variant.clone();
    }
    (ctx.progress)(Progress::new("run", Some(-1.0), Some(format!("DDColor {variant}"))));
    let out = out_file("colorize", "0.png").await.map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let cmd = json!({ "cmd": "colorize", "input": ctx.input.image, "output": out });
    let res = match ask(cmd, Duration::from_secs(10 * 60)).await {
        Ok(v) => v,
        Err(e) => {
            // Nothing answered, so the worker is being stopped: its memory is the room the next
            // request is given, and this one holds it until the process is gone.
            WORKER.wait().await;
            return Err(e);
        }
    };
    if res["ok"] != true {
        let why = clean(res["error"].as_str().unwrap_or(""));
        return Err(if why.is_empty() { "colorize failed".into() } else { why });
    }
    let p = aipro_contract::Progress {
        phase: Some("save".into()),
        pct: Some(1.0),
        avg: Some(t0.elapsed().as_secs_f64()),
        unit: Some("s/image".into()),
        ..Default::default()
    };
    (ctx.progress)(Progress { p, fits_gpu: None });
    let meta = BTreeMap::from([("model".to_string(), json!(variant))]);
    let path = out.to_string_lossy().into_owned();
    Ok(Output::Files { files: vec![File { path, mime: "image/png".into(), blob: String::new(), meta: Some(meta) }] })
}

// ── the video CLI ─────────────────────────────────────────────────────

/// bw2col's CLI arguments after `deno`. Pure.
fn video_args(
    r: &Path,
    video: &str,
    out: &str,
    work: &str,
    gpu: &str,
    m: &Model,
    p: &BTreeMap<String, Value>,
) -> Vec<String> {
    let s = |v: &Value| v.as_str().map_or_else(|| v.to_string(), String::from);
    let size = p.get("input_size").map_or(512.0, |v| v.as_f64().or_else(|| s(v).parse().ok()).unwrap_or(f64::NAN));
    let mut a: Vec<String> = ["run", "--allow-read", "--allow-write", "--allow-run", "--allow-env", "--allow-ffi"]
        .map(String::from)
        .to_vec();
    a.push(r.join("cli/main.ts").to_string_lossy().into_owned());
    a.extend([video, out, "--workdir", work].map(String::from));
    // aipro placed it; aipro's reserves already keep a display GPU usable.
    a.extend(["--gpu-ids", gpu, "--include-display-gpu"].map(String::from));
    if m.name == "colorsurge" {
        let size = if m.quant == "large" { "large" } else { "tiny" };
        a.extend(["--pipeline", "colorsurge", "--colorsurge-model", size].map(String::from));
    } else {
        a.extend(["--ddcolor-model".into(), p.get("ddcolor_model").map_or("large".into(), s)]);
    }
    if let Some(q) = p.get("quality").filter(|q| !matches!(q, Value::Null | Value::Bool(false)) && *q != "") {
        a.extend(["--quality".into(), s(q)]);
    }
    if size != 512.0 {
        a.extend(["--input-size".into(), size.to_string()]);
    }
    // 1024 does not fit two DDColor workers on a 24 GB card (bw2col, measured).
    if size >= 1024.0 {
        a.extend(["--workers-per-gpu".into(), "1".into()]);
    }
    a
}

/// What the CLI said so far.
struct Said {
    stage: ColorizeStage,
    secs: f64,
    tail: Vec<String>,
}

impl Said {
    /// One CLI line → its step, to report. stdout and stderr are read apart, so a line from an
    /// earlier stage may come late (after "Done!"): the stage never goes back. For the same
    /// reason the clip's length is its first probe line, whatever stage stderr reached.
    fn hear(&mut self, line: &str) -> Option<ColorizeStep> {
        if self.secs == 0.0 {
            self.secs = probe_secs(line).filter(|x| x.is_finite()).unwrap_or(0.0);
        }
        match colorize_step(line) {
            Some(step) => {
                self.stage = self.stage.max(step.stage);
                Some(step)
            }
            None => {
                if !line.trim().is_empty() {
                    self.tail.push(clean(line));
                    if self.tail.len() > 30 {
                        self.tail.remove(0);
                    }
                }
                None
            }
        }
    }
}

async fn video_run(ctx: &RunCtx) -> Result<Output, String> {
    let r = root();
    let deno = on_path("deno").await.ok_or(NO_DENO)?;
    (ctx.progress)(Progress::new("load", Some(-1.0), Some("making room".into())));
    let (gpu, _turn) = ensure_room(vram_need(&ctx.model) as u64, &ctx.in_use, None).await?;
    let out = out_file("colorize", "0.mp4").await.map_err(|e| e.to_string())?;
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let work = paths::home().join("work").join(format!("colorize-{:x}-{n}", now_ms()));
    tokio::fs::create_dir_all(&work).await.map_err(|e| format!("{}: {e}", work.display()))?;
    let (os, ws) = (out.to_string_lossy().into_owned(), work.to_string_lossy().into_owned());
    let video = ctx.input.video.clone().unwrap_or_default();
    let args = video_args(&r, &video, &os, &ws, &gpu, &ctx.model, &ctx.params);
    let said = Arc::new(Mutex::new(Said { stage: ColorizeStage::Probe, secs: 0.0, tail: vec![] }));
    let t0 = Instant::now();
    (ctx.progress)(Progress::new("run", Some(0.0), Some("starting".into())));
    // its own name: videos may run side by side
    let proc = Proc::new(format!("colorize-video-{n}"), paths::run(), None);
    let (s, progress) = (said.clone(), ctx.progress.clone());
    proc.on_line(move |line, _| {
        if let Some(step) = lock(&s).hear(line) {
            progress(Progress::new("run", Some(step.pct), Some(step.note)));
        }
    });
    // A failed or cancelled run leaves no frames, no half video, no process.
    let (p, w, o) = (proc.clone(), work.clone(), out.clone());
    let undo = Undo::new(move || {
        drop(tokio::spawn(async move {
            p.stop(GRACE).await;
            let _ = tokio::fs::remove_file(o).await;
            let _ = tokio::fs::remove_dir_all(w).await;
        }))
    });
    let main = r.join("cli/main.ts").to_string_lossy().into_owned();
    let env = vec![("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into()), ("NO_COLOR".into(), "1".into())];
    // stderr too: the CLI's stages and bars come on both
    let spawn = Spawn { cwd: Some(r.clone()), env, runs: Some(main), stderr_lines: true, ..Spawn::default() };
    proc.start(&deno, &args, spawn).await?;
    let code = proc.wait().await.unwrap_or(-1);
    let (stage, secs, why) = {
        let s = lock(&said);
        static BAD: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?i)fatal|error").unwrap());
        let why = s.tail.iter().rev().find(|l| BAD.is_match(l)).or(s.tail.last()).cloned().unwrap_or_default();
        (s.stage, s.secs, why)
    };
    undo.disarm();
    let _ = tokio::fs::remove_dir_all(&work).await;
    if code != 0 || stage != ColorizeStage::Done {
        let _ = tokio::fs::remove_file(&out).await;
        return Err(if why.is_empty() { format!("colorize exited (code {code})") } else { why });
    }
    let took = t0.elapsed().as_secs_f64().max(0.001);
    let p = aipro_contract::Progress {
        phase: Some("save".into()),
        pct: Some(1.0),
        avg: Some(if secs > 0.0 { (secs / took * 100.0).round() / 100.0 } else { 0.0 }),
        unit: Some("×realtime".into()),
        ..Default::default()
    };
    (ctx.progress)(Progress { p, fits_gpu: None });
    let meta = BTreeMap::from([("pipeline".to_string(), json!(ctx.model.name)), ("secs".into(), json!(secs))]);
    Ok(Output::Files {
        files: vec![File { path: os, mime: "video/mp4".into(), blob: String::new(), meta: Some(meta) }],
    })
}

// ── engine ────────────────────────────────────────────────────────────

async fn info() -> Result<(EngineInfo, Vec<Model>), String> {
    let r = root();
    let p = parts(&r).await;
    let link = tokio::fs::symlink_metadata(&r).await.is_ok_and(|m| m.file_type().is_symlink());
    let adopted = link || std::env::var_os("AIPRO_COLORIZE_ROOT").is_some();
    let running = WORKER.running();
    let mut models = vec![];
    if p.ddcolor {
        models.push(Model { loaded: running, ..model("ddcolor", Colorizes::Image, 0.87, 4) });
    }
    if p.cli && p.ddcolor && p.colormnet {
        models.push(Model { tier: Some(Quality::Best), ..model("propagation", Colorizes::Video, 1.7, 9) });
    }
    if let Some(q) = p.colorsurge.filter(|_| p.cli) {
        models.push(Model {
            quant: q.into(),
            tier: Some(Quality::Normal),
            ..model("colorsurge", Colorizes::Video, 1.6, 10)
        });
    }
    let missing = if !p.cli {
        format!("no bw2col checkout at {}", r.display())
    } else if !p.ddcolor {
        "bw2col's Python environment is broken (cli/scripts/.venv)".into()
    } else if !p.deno {
        NO_DENO.into()
    } else {
        String::new()
    };
    let log = WORKER.log();
    let info = EngineInfo {
        id: "colorize".into(),
        name: "bw2col colorize".into(),
        tasks: vec![Cap::Colorize],
        state: if !missing.is_empty() {
            EngineState::Missing
        } else if running {
            EngineState::Ready
        } else {
            EngineState::Stopped
        },
        note: if !missing.is_empty() {
            missing
        } else if running {
            format!("DDColor {} in memory", lock(&WORKER_MODEL))
        } else {
            "starts on the first request".into()
        },
        home: r.to_string_lossy().into_owned(),
        adopted,
        startable: false,
        loaded: if running { vec!["colorize/ddcolor".into()] } else { vec![] },
        log: log[log.len().saturating_sub(40)..].to_vec(),
    };
    Ok((info, models))
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    if let Some(bad) = check_params(COLORIZE_PARAMS, &ctx.params).or_else(|| bad_colorize(&ctx.params)) {
        return Err(bad);
    }
    if ctx.model.colorizes == Some(Colorizes::Image) {
        if ctx.input.image.is_none() {
            return Err(r#""image.colorize" takes { image }"#.into());
        }
        let v = ctx
            .params
            .get("ddcolor_model")
            .map_or("artistic".into(), |v| v.as_str().map_or_else(|| v.to_string(), String::from));
        return image_run(&ctx, v).await;
    }
    if ctx.input.video.is_none() {
        return Err(r#""video.colorize" takes { video }"#.into());
    }
    video_run(&ctx).await
}

pub struct Colorize;

pub static COLORIZE: Colorize = Colorize;

impl Engine for Colorize {
    fn id(&self) -> &'static str {
        "colorize"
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
        Box::pin(WORKER.stop(GRACE))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_late_earlier_stage_never_undoes_done() {
        let mut s = Said { stage: ColorizeStage::Probe, secs: 0.0, tail: vec![] };
        // stderr's first stage, read before stdout's probe line
        assert!(s.hear("Extracting frames...").is_some());
        assert!(s.hear("Probing video...").is_some(), "still reported");
        assert_eq!(s.stage, ColorizeStage::Extract);
        assert_eq!(s.hear("  640x480 @ 25.00fps, 4.0s, ~100 frames"), None);
        assert_eq!(s.secs, 4.0);
        assert!(s.hear("Assembling output...").is_some());
        assert_eq!(s.hear("Done!").map(|x| x.pct), Some(1.0));
        // stderr's last bar, read after stdout's "Done!"
        assert!(s.hear("Stabilize [=====] 100% | 100/100").is_some());
        assert_eq!(s.stage, ColorizeStage::Done);
        assert!(!s.tail.iter().any(|l| l.contains("Stabilize")), "a stage line is no failure reason");
    }

    #[test]
    fn video_cli_args() {
        let r = Path::new("/bw");
        let m = |name: &str, quant: &str| Model { quant: quant.into(), ..Model::new(name, RuntimeId::Colorize, true) };
        let p = |kv: &[(&str, Value)]| kv.iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<BTreeMap<_, _>>();
        let a = video_args(r, "in.mp4", "out.mp4", "/w", "1", &m("propagation", "fp16"), &p(&[]));
        assert_eq!(
            a[..7],
            ["run", "--allow-read", "--allow-write", "--allow-run", "--allow-env", "--allow-ffi", "/bw/cli/main.ts"]
        );
        assert_eq!(
            a[7..],
            [
                "in.mp4",
                "out.mp4",
                "--workdir",
                "/w",
                "--gpu-ids",
                "1",
                "--include-display-gpu",
                "--ddcolor-model",
                "large"
            ]
        );
        let a = video_args(
            r,
            "i",
            "o",
            "/w",
            "0",
            &m("colorsurge", "large"),
            &p(&[("quality", json!("best")), ("input_size", json!("1024"))]),
        );
        assert_eq!(
            a[14..],
            [
                "--pipeline",
                "colorsurge",
                "--colorsurge-model",
                "large",
                "--quality",
                "best",
                "--input-size",
                "1024",
                "--workers-per-gpu",
                "1"
            ]
        );
        let a = video_args(r, "i", "o", "/w", "0", &m("colorsurge", "fp16"), &p(&[("ddcolor_model", json!("tiny"))]));
        assert_eq!(
            a[14..],
            ["--pipeline", "colorsurge", "--colorsurge-model", "tiny"],
            "ColorSurge takes no DDColor model"
        );
        let a = video_args(
            r,
            "i",
            "o",
            "/w",
            "0",
            &m("propagation", ""),
            &p(&[("ddcolor_model", json!("tiny")), ("input_size", json!(512))]),
        );
        assert_eq!(a[14..], ["--ddcolor-model", "tiny"]);
    }
}

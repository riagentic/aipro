//! forecast — numbers over time → the next ones: Chronos-2 (Amazon, 120M, zero-shot) in one Python
//! worker on the CPU — no GPU memory taken. The worker's Python environment is aipro's own, made
//! with uv on first use; the weights download on first use too. The worker stays loaded between
//! forecasts (a model stays until something else needs the memory).

use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::Instant;

use aipro_contract::{Cap, Output, Quality};
use aipro_io::paths;
use aipro_io::proc::{Spawn, clean};
use aipro_media::catalog::{CATALOG, Entry, total_b};
use aipro_pick::models::{Model, RuntimeId, Store};
use aipro_sched::engine::{EngineInfo, EngineState};
use serde_json::{Value, json};

use crate::download::{downloading, entry_dir, fetch_entry, is_complete};
use crate::engines::Engine;
use crate::flight::{Flights, Say};
use crate::run::{Progress, RunCtx};
use crate::worker::{Worker, uv_install};
use crate::{BoxFut, exists, halt, py};

fn engine_dir() -> PathBuf {
    paths::home().join("engines/forecast")
}

fn python() -> PathBuf {
    engine_dir().join(".venv/bin/python")
}

const TORCH_CPU: &str = "https://download.pytorch.org/whl/cpu";
const HORIZON: u64 = 12;
const MAX_HORIZON: u64 = 1024;

static ENTRY: LazyLock<Entry> =
    LazyLock::new(|| CATALOG.iter().find(|e| e.id == "chronos-2").cloned().expect("chronos-2 in the catalog"));

static INSTALL: Flights<(), Progress> = Flights::new();

/// The venv, set up once — concurrent requests share the one install.
async fn install(ctx: &RunCtx) -> Result<(), String> {
    let job = |say: Say<Progress>| async move {
        let note = "setting up the forecast engine (once, ~1 GB, CPU only)";
        say(Progress::new("install", Some(-1.0), Some(note.into())));
        let pip = ["--extra-index-url", TORCH_CPU, "--index-strategy", "unsafe-best-match"];
        let pip = [&pip[..], &["chronos-forecasting==2.3.2", "torch"]].concat();
        let no_uv = "forecasts need uv to set up their Python (https://docs.astral.sh/uv)";
        uv_install("forecast", &engine_dir().join(".venv"), &pip, no_uv).await
    };
    INSTALL.join("forecast", job, |p| (ctx.progress)(p)).await
}

static WORKER: LazyLock<Worker> = LazyLock::new(|| Worker::new("forecast"));

async fn ask(job: Value) -> Result<Value, String> {
    let w = &*WORKER;
    if !w.proc.running() {
        let (files, dest) = (py::files("forecast.py"), engine_dir().join("src"));
        let src = tokio::task::spawn_blocking(move || aipro_io::engine_src::materialise(&files, &dest, "forecast.py"))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("forecast.py: {e}"))?;
        let env = [("PYTHONUNBUFFERED", "1"), ("CUDA_VISIBLE_DEVICES", "")];
        let env = env.map(|(k, v)| (k.to_string(), v.to_string())).to_vec();
        let args = ["-u".to_string(), src.to_string_lossy().into_owned()];
        w.proc.start(&python().to_string_lossy(), &args, Spawn { env, ..Spawn::default() }).await?;
    }
    w.ask(job).await
}

/// What is wrong with a forecast request, or None. Pure.
fn bad_request(params: &[&String], series: Option<&[f64]>, horizon: u64) -> Option<String> {
    let unknown: Vec<&str> = params.iter().map(|k| k.as_str()).filter(|k| *k != "seed").collect();
    if !unknown.is_empty() {
        return Some(format!(r#""forecast" takes no params ({})"#, unknown.join(", ")));
    }
    if !series.is_some_and(|s| s.len() >= 3 && s.iter().all(|x| x.is_finite())) {
        return Some(r#""forecast" takes { series: [numbers, at least 3] }"#.into());
    }
    if !(1..=MAX_HORIZON).contains(&horizon) {
        return Some(format!("horizon is a whole number, 1–{MAX_HORIZON}"));
    }
    None
}

async fn info() -> Result<(EngineInfo, Vec<Model>), String> {
    let e = &*ENTRY;
    let running = WORKER.proc.running();
    let mut m = Model {
        tasks: vec![Cap::Forecast],
        size_b: e.size_b,
        need_b: Some(0), // CPU: no GPU memory
        params: e.params.clone(),
        quant: e.quant.clone(),
        family: e.family.clone(),
        loaded: running,
        license: Some("Apache-2.0".into()),
        tier: Some(Quality::Best), // small, yet the best forecaster aipro knows
        ..Model::new(&e.id, RuntimeId::Forecast, true)
    };
    if is_complete(e).await {
        (m.store, m.path) = (Some(Store::Own), Some(entry_dir(e).to_string_lossy().into_owned()));
    } else {
        m.download_b = Some(total_b(e));
    }
    let log = WORKER.proc.log();
    let info = EngineInfo {
        id: "forecast".into(),
        name: "Forecast (Chronos-2)".into(),
        tasks: vec![Cap::Forecast],
        state: if running { EngineState::Ready } else { EngineState::Stopped },
        note: if !exists(python()).await {
            "sets up on first use (CPU only — no GPU memory)".into()
        } else if running {
            "Chronos-2 in memory".into()
        } else {
            "CPU only — starts on first request".into()
        },
        home: engine_dir().to_string_lossy().into_owned(),
        adopted: false,
        startable: false,
        loaded: if running { vec![format!("forecast/{}", e.id)] } else { vec![] },
        log: log[log.len().saturating_sub(40)..].to_vec(),
    };
    Ok((info, vec![m]))
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    let series = ctx.input.series.clone();
    let horizon = ctx.input.horizon.unwrap_or(HORIZON);
    if let Some(bad) = bad_request(&ctx.params.keys().collect::<Vec<_>>(), series.as_deref(), horizon) {
        return Err(bad);
    }
    let series = series.unwrap_or_default();
    if !exists(python()).await {
        install(&ctx).await?;
    }
    if !is_complete(&ENTRY).await {
        fetch_entry(&ENTRY, &downloading(ctx.progress.clone(), ENTRY.id.clone())).await?;
    }
    let phase = if WORKER.proc.running() { "run" } else { "load" };
    let note = format!("forecasting {horizon} from {}", series.len());
    (ctx.progress)(Progress::new(phase, Some(-1.0), Some(note)));
    let t0 = Instant::now();
    let r = ask(json!({ "model": entry_dir(&ENTRY), "series": series, "horizon": horizon })).await?;
    if r["ok"] != true {
        let why = clean(r["error"].as_str().unwrap_or(""));
        return Err(if why.is_empty() { "forecast failed".into() } else { why });
    }
    let p = aipro_contract::Progress {
        avg: Some(t0.elapsed().as_secs_f64()),
        unit: Some("s/series".into()),
        ..Default::default()
    };
    (ctx.progress)(Progress { p, fits_gpu: None });
    Ok(Output::Value { value: json!({ "forecast": r["forecast"], "low": r["low"], "high": r["high"] }) })
}

pub struct Forecast;

pub static FORECAST: Forecast = Forecast;

impl Engine for Forecast {
    fn id(&self) -> &'static str {
        "forecast"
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
        Box::pin(halt(WORKER.proc.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_checked() {
        let ok = [1.0, 2.0, 3.0];
        assert_eq!(bad_request(&[&"seed".to_string()], Some(&ok), 12), None);
        let p = ["temperature".to_string(), "seed".into(), "top_k".into()];
        assert_eq!(
            bad_request(&p.iter().collect::<Vec<_>>(), Some(&ok), 12).as_deref(),
            Some(r#""forecast" takes no params (temperature, top_k)"#)
        );
        let short = Some(r#""forecast" takes { series: [numbers, at least 3] }"#.to_string());
        assert_eq!(bad_request(&[], Some(&[1.0, 2.0]), 12), short);
        assert_eq!(bad_request(&[], Some(&[1.0, f64::NAN, 3.0]), 12), short);
        assert_eq!(bad_request(&[], None, 12), short);
        for h in [0, 1025] {
            assert_eq!(bad_request(&[], Some(&ok), h).as_deref(), Some("horizon is a whole number, 1–1024"));
        }
        assert_eq!(bad_request(&[], Some(&ok), 1024), None);
    }
}

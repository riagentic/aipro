//! aipro's engine core: the engines it supervises (each owns its models' processes), one request
//! routed to its engine, the GPU referee, model downloads and the user's own weights — and the llama
//! engine (llama.cpp, Strata, Basalt). No aio: what the TS read from the `pool` cell comes in through
//! [`Pool`], set once by the cell layer ([`set_pool`]).
//!
//! Cancelling is dropping: a request's future dropped mid-load leaves nothing behind — the load
//! stops when no request waits for it any more, its process goes, its room turn ends.

pub mod acquire;
pub mod colorize;
mod cublas;
pub mod download;
pub mod engines;
pub mod events;
mod fitq_engine;
mod flight;
pub mod forecast;
pub mod llama;
pub mod media;
pub mod music;
mod py;
pub mod room;
pub mod run;
pub mod speech;
pub mod update;
pub mod weights;
pub mod whisper;
mod worker;

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aipro_io::probe::Probed;
use aipro_runners::llama_plan::Fit;

pub type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What the engines read from and tell the `pool` cell.
pub trait Pool: Send + Sync {
    /// What `model`'s loads needed beyond its plan (`pool.fits`).
    fn fit(&self, model: &str) -> Option<Fit>;
    /// `None`: the plan was right — forget what was kept.
    fn remember_fit(&self, model: &str, fit: Option<Fit>);
    /// The machine now (`aipro_io::probe::hardware`, with Ollama's blob names).
    fn probe(&self) -> BoxFut<'_, Probed>;
    /// Each NVIDIA card's `(index, compute_cap)`, as last probed.
    fn caps(&self) -> Vec<(String, String)>;
    /// Model ids live requests hold right now (the broker's). The referee reads them beside the
    /// request's own `in_use`: one that waited a long time carries a snapshot from before another
    /// app loaded and began using a model, and that model is never this load's price.
    fn in_use(&self) -> Vec<String> {
        vec![]
    }
    /// Ollama's loaded models, `(name, bytes)`: the referee frees them too.
    fn ollama_loaded(&self) -> BoxFut<'_, Vec<(String, u64)>> {
        Box::pin(room::ollama_loaded())
    }
    fn ollama_unload<'a>(&'a self, name: &'a str) -> BoxFut<'a, Result<(), String>> {
        Box::pin(room::ollama_unload(name))
    }
}

static POOL: RwLock<Option<Arc<dyn Pool>>> = RwLock::new(None);

/// The cell layer's pool; engines run only once it is set.
pub fn set_pool(p: Arc<dyn Pool>) {
    *POOL.write().unwrap_or_else(|e| e.into_inner()) = Some(p);
}

pub(crate) fn pool() -> Result<Arc<dyn Pool>, String> {
    POOL.read().unwrap_or_else(|e| e.into_inner()).clone().ok_or_else(|| "aipro's pool is not up yet".into())
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) async fn exists(p: impl AsRef<Path>) -> bool {
    tokio::fs::metadata(p).await.is_ok()
}

/// `name`'s first file on PATH.
pub(crate) async fn on_path(name: &str) -> Option<String> {
    let path = std::env::var("PATH").unwrap_or_default();
    for d in path.split(':').filter(|d| !d.is_empty()) {
        let p = Path::new(d).join(name);
        if exists(&p).await {
            return Some(p.to_string_lossy().into_owned());
        }
    }
    None
}

/// Engines on loopback: never through a proxy from the environment.
pub(crate) static LOOPBACK: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(10)).build().unwrap_or_default()
});

/// The internet (Hugging Face, GitHub): the environment's proxy, a stall ends the read.
pub(crate) static NET: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::Client::builder()
        .user_agent("aipro") // GitHub's API refuses a request without one
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .build()
        .unwrap_or_default()
});

/// A short tool (tar, nvidia-smi) run to its end, bounded; killed when it outruns `limit` or its
/// caller is gone. None: it did not start or did not end in time.
pub(crate) async fn tool(cmd: &str, args: &[&str], limit: Duration) -> Option<std::process::Output> {
    let out =
        tokio::process::Command::new(cmd).args(args).stdin(std::process::Stdio::null()).kill_on_drop(true).output();
    tokio::time::timeout(limit, out).await.ok()?.ok()
}

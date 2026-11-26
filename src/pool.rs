//! pool: what this machine has (hardware, runtimes, own engines, models) and
//! the user's default model per task. Live data is re-probed every 2 s; only
//! `preferred`, `reserves`, `fits` and `events` are saved. The panel's alone:
//! a caller (an app, or the door) sees nothing of it.
use std::collections::BTreeMap;

use aipro_contract::TaskId;
use aipro_io::probe::Runtime;
use aipro_pick::events::Ev;
use aipro_pick::models::Model;
use aipro_runners::hw::{Hw, NO_HW};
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

#[aio::cell(persist, shared, custom_default, id = "pool", version = 7)]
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
            at: 0,
            busy: vec![],
            downloads: BTreeMap::new(),
            loaded_at: BTreeMap::new(),
            fits: BTreeMap::new(),
            events: vec![],
            error: None,
        }
    }
}

#[aio::methods]
#[allow(unused_variables, reason = "stubs: the cell port fills them")]
impl Pool {
    // stubs: panel calls
    /// VRAM this GPU keeps free for the OS, monitors and other programs.
    pub fn set_reserve(&mut self, gpu_id: String, bytes: u64) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// The task's default model; None (or the recommended one) = back to the recommended default.
    pub fn prefer(&mut self, task: TaskId, model_id: Option<String>) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Load or unload a model (Ollama and own engines). Async in aio.
    pub fn set_loaded(&mut self, model_id: String, on: bool) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Fetch a catalog model. Async (long) in aio.
    pub fn download(&mut self, model_id: String) -> aio::Result {
        aio::reject!("not ported yet")
    }

    pub fn cancel_download(&mut self, model_id: String) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Delete a model aipro downloaded (never a linked one). Async in aio.
    pub fn remove(&mut self, model_id: String) -> aio::Result {
        aio::reject!("not ported yet")
    }

    /// Start or stop an own engine. Async in aio.
    pub fn set_engine(&mut self, id: String, on: bool) -> aio::Result {
        aio::reject!("not ported yet")
    }
}

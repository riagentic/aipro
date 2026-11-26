//! Own engines (model hosts aipro installs and supervises) — the shape the UI shows.

use aipro_contract::Cap;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum EngineState {
    Missing,
    Stopped,
    Starting,
    Ready,
    Error,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct EngineInfo {
    pub id: String,
    pub name: String,
    pub tasks: Vec<Cap>,
    pub state: EngineState,
    /// What's missing / why it failed / what's loaded.
    pub note: String,
    /// Where it lives (adopted or own).
    pub home: String,
    /// Reused another app's install in place.
    pub adopted: bool,
    /// false: loads per model, on request only.
    pub startable: bool,
    /// Model ids resident now.
    pub loaded: Vec<String>,
    /// Last lines.
    pub log: Vec<String>,
}

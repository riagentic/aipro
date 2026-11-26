//! What aipro did with its models, as one short log the panel shows (pool.events): loads and unloads
//! (and why), hybrid placements, retries, waits. Loads and unloads come from comparing the model list
//! between two probes, so every engine and runtime is covered; the reasons come from where each
//! decision is made.

use std::collections::BTreeMap;

use aipro_contract::Mode;
use aipro_runners::hw::GB;
use serde::{Deserialize, Serialize};

use crate::models::{Model, Phase};
use crate::{js_round, to_fixed};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum EvKind {
    Loading,
    Loaded,
    Unloaded,
    Retry,
    Waiting,
    Failed,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Ev {
    /// Epoch ms.
    pub at: u64,
    pub model: String,
    pub kind: EvKind,
    pub text: String,
}

pub const KEEP_EVENTS: usize = 40;

/// `evs` with `add` after it, the oldest dropped past [`KEEP_EVENTS`].
pub fn logged(evs: &[Ev], add: &[Ev]) -> Vec<Ev> {
    let mut add = add.to_vec();
    add.sort_by_key(|e| e.at);
    let mut out = evs.to_vec();
    out.extend(add);
    out.split_off(out.len().saturating_sub(KEEP_EVENTS))
}

/// The words for where a model runs, everywhere the panel shows it.
pub fn mode_label(m: Mode) -> &'static str {
    match m {
        Mode::Vram => "GPU",
        Mode::Hybrid => "HYBRID",
        Mode::Ram => "RAM",
    }
}

/// Whether a placement needs the user's look. Hybrid or RAM is the normal mode of a model larger than
/// the GPUs, and of every model on a machine without a usable GPU — the log says so, no alert. For a
/// model that fits the GPUs whole it means something holds the room: alert. Unknown fit: alert.
pub fn mode_alert(mode: Option<Mode>, fits_gpu: Option<bool>) -> bool {
    matches!(mode, Some(Mode::Hybrid | Mode::Ram)) && fits_gpu != Some(false)
}

/// "GPU 0 + 1 · 12 GB in RAM · HYBRID" — where a model runs, in words.
pub fn place_text(m: &Model) -> String {
    let gpus = match m.gpus.as_deref() {
        Some(gs) if !gs.is_empty() => {
            format!("GPU {}", gs.iter().map(|g| g.split(':').nth(1).unwrap_or("")).collect::<Vec<_>>().join(" + "))
        }
        _ => String::new(),
    };
    let ram = match m.ram_b {
        Some(b) if b > 0 => format!("{} GB in RAM", to_fixed(b as f64 / GB as f64, 0)),
        _ => String::new(),
    };
    let mode = m.mode.map_or("", mode_label);
    [gpus.as_str(), ram.as_str(), mode].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · ")
}

fn secs(ms: i64) -> String {
    let s = ms as f64 / 1000.0;
    if ms < 10_000 { format!("{} s", to_fixed(s, 1)) } else { format!("{} s", js_round(s)) }
}

/// Loads and unloads between two model lists. `why`: the reason a model was unloaded, when aipro
/// decided it (else it went on its own).
pub fn model_events(prev: &[Model], next: &[Model], why: impl Fn(&str) -> Option<String>, now: u64) -> Vec<Ev> {
    let was: BTreeMap<&str, &Model> = prev.iter().map(|m| (m.id.as_str(), m)).collect();
    let mut out = vec![];
    let mut ev = |model: &str, kind, text: String| out.push(Ev { at: now, model: model.into(), kind, text });
    let or = |s: String, d: &str| if s.is_empty() { d.to_string() } else { s };
    for m in next {
        let w = was.get(m.id.as_str());
        let w_loading = w.is_some_and(|w| w.phase == Some(Phase::Loading));
        let w_loaded = w.is_some_and(|w| w.loaded);
        if m.phase == Some(Phase::Loading) && !w_loading && !w_loaded {
            ev(&m.id, EvKind::Loading, or(place_text(m), "loading"));
        }
        if m.loaded && !w_loaded {
            let since = w.and_then(|w| w.since).filter(|&s| w_loading && s > 0);
            let took = since.map_or(0, |s| now as i64 - s as i64);
            let took = if took != 0 { format!("in {}", secs(took)) } else { String::new() };
            let text = [place_text(m), took].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · ");
            ev(&m.id, EvKind::Loaded, or(text, "loaded"));
        }
    }
    let on: BTreeMap<&str, &Model> = next.iter().map(|m| (m.id.as_str(), m)).collect();
    for w in prev {
        if !w.loaded || on.get(w.id.as_str()).is_some_and(|m| m.loaded) {
            continue;
        }
        ev(&w.id, EvKind::Unloaded, why(&w.id).unwrap_or_else(|| "freed by its runtime".into()));
    }
    out
}

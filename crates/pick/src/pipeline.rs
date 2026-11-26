//! A pipeline: models that have to be resident at the same time (voice: transcribe → chat → say).
//! Picking a model is the broker's; this decides what a pipeline stands for, whether the machine can
//! hold the set together, how much room it keeps, and which models a live session pins.

use std::collections::BTreeSet;

use aipro_contract::{Need, Pipeline, Quality, Session, Task, TaskId, need_ok};
use serde_json::Value;

use crate::gb;
use crate::models::vram_need;
use crate::pick::Picked;

/// A stage: the need, and the model that will serve it.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage<'a> {
    pub need: Need,
    pub pick: Picked<'a>,
}

fn checked(n: &Need) -> Result<(), String> {
    need_ok(&serde_json::to_value(n).expect("a Need serializes"))
}

/// The stages a pipeline stands for, in order — or why it names none. `voice` is the voice-to-voice
/// loop: what is said → the reply → a voice.
pub fn pipeline_needs(p: &Pipeline) -> Result<Vec<Need>, String> {
    match p {
        Pipeline::Needs { needs } => {
            if needs.is_empty() {
                return Err("needs: at least one need".into());
            }
            needs.iter().try_for_each(checked).map_err(|e| format!("needs: {e}"))?;
            Ok(needs.clone())
        }
        // `lang` only means something to the stages that speak; the chat model is not chosen by
        // language.
        Pipeline::Preset { lang, quality, .. } => {
            let need = |t, lang: &Option<String>| Need {
                task: Some(Task::Id(t)),
                lang: lang.clone(),
                quality: *quality,
                ..Need::default()
            };
            Ok(vec![need(TaskId::SpeechTranscribe, lang), need(TaskId::TextChat, &None), need(TaskId::SpeechSay, lang)])
        }
    }
}

/// Validator for `open(who, pipeline)` (the method's raw argument): the shape, before any model is
/// picked.
pub fn pipeline_ok(v: &Value) -> Result<(), String> {
    if !v.is_object() && !v.is_array() {
        return Err(r#"pipeline: { preset: "voice", lang?, quality? } or { needs: [...] }"#.into());
    }
    if let Some(needs) = v.get("needs") {
        let needs = needs.as_array().filter(|n| !n.is_empty()).ok_or("needs: at least one need")?;
        return needs.iter().try_for_each(need_ok).map_err(|e| format!("needs: {e}"));
    }
    if v.get("preset").and_then(Value::as_str) != Some("voice") {
        return Err(r#"preset: "voice""#.into());
    }
    if v.get("lang").is_some_and(|l| !l.is_string()) {
        return Err(r#"lang: a language code ("cs", "en" …)"#.into());
    }
    let quality = |q: &Value| Quality::ALL.iter().any(|x| q.as_str() == Some(x.as_str()));
    if v.get("quality").is_some_and(|q| !quality(q)) {
        return Err(r#"quality: "low" | "normal" | "best""#.into());
    }
    Ok(())
}

/// GPU memory the set keeps while resident (CPU engines and paid models take none).
pub fn session_need_b(stages: &[Stage]) -> f64 {
    stages.iter().map(|s| if s.pick.model.paid { 0.0 } else { vram_need(s.pick.model) }).sum()
}

/// Why the stages can never be resident together here, or None.
///
/// `fit_b`: what one model may use (usable GPU memory + free RAM). `rooms_b`: the usable memory of
/// each GPU. Two models that each exceed one GPU would both want the hybrid slot, and aipro runs one
/// hybrid model at a time — a set like that is refused up front instead of half-loading and failing
/// mid-turn.
pub fn cant_fit(stages: &[Stage], fit_b: u64, rooms_b: &[u64]) -> Option<String> {
    let roomiest = rooms_b.iter().copied().max().unwrap_or(0) as f64;
    let hybrid: Vec<&str> = stages
        .iter()
        .map(|s| s.pick.model)
        .filter(|m| !m.paid && !m.loaded && vram_need(m) > roomiest)
        .map(|m| m.id.as_str())
        .collect();
    if hybrid.len() > 1 {
        return Some(format!(
            "{} each need more than the biggest GPU's memory — aipro holds one hybrid (GPU + RAM) model at a time, so these cannot be resident together",
            hybrid.join(" and ")
        ));
    }
    let need_b = session_need_b(stages);
    if need_b <= fit_b as f64 {
        return None;
    }
    let list: Vec<String> = stages
        .iter()
        .map(|s| s.pick.model)
        .filter(|m| !m.paid)
        .map(|m| format!("{} {}", m.id, gb(vram_need(m))))
        .collect();
    Some(format!(
        "these models need {} together ({}); this machine can hold {}",
        gb(need_b),
        list.join(" + "),
        gb(fit_b as f64)
    ))
}

/// Model ids live sessions pin: never freed for another load.
pub fn pinned_of(sessions: &[Session], except: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for l in sessions.iter().filter(|s| Some(s.id.as_str()) != except).flat_map(|s| &s.leases) {
        if !out.contains(&l.model) {
            out.push(l.model.clone());
        }
    }
    out
}

/// The sessions after their leases changed: stages that went are dropped, a session with no stage
/// left goes with them. Order is kept.
pub fn sessions_after(sessions: &[Session], live_leases: &BTreeSet<String>) -> Vec<Session> {
    sessions
        .iter()
        .filter_map(|s| {
            let leases: Vec<_> = s.leases.iter().filter(|l| live_leases.contains(&l.id)).cloned().collect();
            (!leases.is_empty()).then(|| Session { leases, ..s.clone() })
        })
        .collect()
}

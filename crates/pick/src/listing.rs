//! The models an app may choose from — what `models()` answers.

use std::collections::BTreeMap;

use aipro_contract::{ModelFacts, ModelInfo, ModelState, Need, TASKS, Task, TaskId};

use crate::js_round;
use crate::models::{Model, vram_need};
use crate::pick::{Ctx, pick, tier_of};
use crate::taskdef::{serves, task_id};

fn state_of(m: &Model) -> ModelState {
    if m.loaded {
        ModelState::Loaded
    } else if m.download_b.is_some_and(|b| b > 0) {
        ModelState::Download
    } else {
        ModelState::OnDisk
    }
}

/// Local models this machine can hold, for `task` or all: defaults first, then loaded, on disk, to
/// download; smaller first. A media model's facts go without aipro's download rules and ComfyUI wiring.
pub fn listing(ctx: &Ctx, task: Option<Task>) -> Vec<ModelInfo> {
    let fit = ctx.fit_b() as f64;
    let calm = ctx.calm();
    let mut dflt: BTreeMap<&str, Vec<TaskId>> = BTreeMap::new();
    let asked = task.map_or(TASKS.to_vec(), |t| vec![task_id(t)]);
    for t in asked {
        if let Ok(p) = pick(&Need { task: Some(Task::Id(t)), ..Need::default() }, &calm) {
            dflt.entry(p.model.id.as_str()).or_default().push(t);
        }
    }
    let mut out: Vec<ModelInfo> = ctx
        .models
        .iter()
        .filter(|m| !m.paid && m.ready && task.map_or(!m.tasks.is_empty(), |t| serves(m, t)) && vram_need(m) <= fit)
        .map(|m| {
            let tasks: Vec<TaskId> = TASKS.iter().copied().filter(|&t| serves(m, Task::Id(t))).collect();
            ModelInfo {
                id: m.id.clone(),
                name: m.name.clone(),
                engine: m.runtime.as_str().into(),
                tiers: tasks.iter().map(|&t| (t, tier_of(m, Task::Id(t)))).collect(),
                tasks,
                default_for: dflt.get(m.id.as_str()).cloned().unwrap_or_default(),
                state: state_of(m),
                size_b: m.download_b.unwrap_or(m.size_b),
                need_b: js_round(vram_need(m)) as u64,
                params: m.params.clone(),
                quant: m.quant.clone(),
                langs: m.langs.clone(),
                edits: m.edits.filter(|&e| e),
                license: m.license.clone().filter(|l| !l.is_empty()),
                spec: m.spec.as_ref().map(|e| ModelFacts {
                    spec: e.spec.clone(),
                    unsupported: e.unsupported.clone(),
                    base_family: e.base_family,
                    tier: e.tier,
                }),
                by_name: m.by_name.filter(|&b| b),
                ctx: m.ctx,
            }
        })
        .collect();
    // ModelState's order: loaded, on disk, download.
    out.sort_by_key(|i| (i.default_for.is_empty(), i.state, i.size_b));
    out
}

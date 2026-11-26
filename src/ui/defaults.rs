//! Default Models: the model each task uses unless an app names one. Each
//! starts at aipro's recommended default; a choice here replaces it, and
//! "Recommended" goes back (it then follows aipro's reviews).
use std::collections::BTreeMap;

use aio::ui::prelude::*;
use aipro_contract::{Quality, TASKS, Task, TaskId};
use aipro_pick::ctx::{MAX_PARALLEL, ctx_of, default_for};
use aipro_pick::defaults::{defaults, recommended, tiered};
use aipro_pick::models::Model;
use aipro_pick::taskdef::{GROUPS, group_of, serves, task_def};
use aipro_runners::hw::{Hw, Reserves};

use super::cells::pool::{self, Ui};
use super::fmt::gb;
use super::parts::{Dot, Group, Page, Tag};

/// One task's row (`TASKS` order), as it shows.
#[derive(Clone, PartialEq)]
struct Row {
    /// The user's choice.
    chosen: Option<String>,
    /// What serves a plain `{ task }` request now: (id, loaded).
    used: Option<(String, bool)>,
    /// What the user wants and why it isn't used, when it isn't.
    note: Option<String>,
    /// Every model here that can do the task, ready or not, smallest first: (id, label).
    opts: Vec<(String, String)>,
    /// Nothing can do it here.
    none: bool,
}

fn rows(models: &[Model], hw: &Hw, reserves: &Reserves, preferred: &BTreeMap<TaskId, String>) -> Vec<Row> {
    let ctx = ctx_of(models, hw, reserves, preferred, &[], MAX_PARALLEL);
    let wants = defaults(preferred);
    TASKS
        .iter()
        .map(|&task| {
            let t = Task::Id(task);
            let rec = recommended(task);
            let used = default_for(&ctx, t).map(|m| (m.id.clone(), m.loaded));
            let mut opts: Vec<&Model> = models.iter().filter(|m| serves(m, t)).collect();
            opts.sort_by_key(|m| m.size_b);
            let note = match (wants.get(&task), &used) {
                (Some(want), Some((id, _))) if id != want => Some(if opts.iter().any(|m| &m.id == want) {
                    format!("{want} cannot run now — using {id}")
                } else {
                    format!("{want} is not on this machine — using {id}")
                }),
                _ => None,
            };
            let none = used.is_none() && opts.is_empty();
            let opts = opts
                .iter()
                .filter(|m| Some(m.id.as_str()) != rec)
                .map(|m| {
                    let size = if m.paid { "cloud".to_string() } else { gb(m.size_b) };
                    (m.id.clone(), format!("{} · {size}{}", m.id, if m.ready { "" } else { " · off" }))
                })
                .collect();
            Row { chosen: preferred.get(&task).cloned(), used, note, opts, none }
        })
        .collect()
}

/// "low → a · normal → b · best → c": the profiles a task has, when aipro measured them.
fn profiles(task: TaskId) -> Option<String> {
    let parts: Vec<String> = [Quality::Low, Quality::Normal, Quality::Best]
        .iter()
        .filter_map(|&q| tiered(task, q).map(|id| format!("{} → {}", q.as_str(), id.rsplit('/').next().unwrap_or(id))))
        .collect();
    (!parts.is_empty()).then(|| parts.join(" · "))
}

/// A task and its default. `r` follows the probes; the select stays the same element.
#[component]
fn TaskRow(task: TaskId, r: Prop<Row>) -> View {
    let (t, info, rec) = (task.as_str(), task_def(task), recommended(task));
    let chosen = memo(move || r.with(|r| r.chosen.clone().unwrap_or_default()));
    let auto = memo(move || match rec {
        Some(rec) => format!("Recommended — {rec}"),
        None => format!("Automatic — today: {}", r.with(|r| r.used.as_ref().map_or("none".into(), |u| u.0.clone()))),
    });
    let mine = memo(move || r.with(|r| r.chosen.is_some()));
    rsx! {
        div { class: "row",
            div { class: "w-name",
                b { {info.label} }
                div { class: "mono small", "data-t": "task-id:{t}", "{t}" }
                div { class: "dim small", {info.out} }
            }
            div { class: "grow ell",
                select {
                    "data-t": "default:{t}",
                    "aria-label": "Default model for {info.label}",
                    value: "{chosen}",
                    onchange: move |e| {
                        let v = e.value();
                        _ = act!(prefer(task, (!v.is_empty()).then_some(v)));
                    },
                    option { value: "", selected: chosen.with(String::is_empty), "{auto}" }
                    for (id, label) in r.with(|r| r.opts.clone()) {
                        option { key: "{id}", value: "{id}", selected: chosen.with(|c| *c == id), "{label}" }
                    }
                }
                if let Some(n) = r.with(|r| r.note.clone()) {
                    div { class: "small dim", "{n}" }
                }
                if let Some(p) = profiles(task) {
                    div { class: "small dim", "data-t": "profiles:{t}", "profiles: {p}" }
                }
                if r.with(|r| r.none) {
                    div { class: "small dim", "no model can do this here" }
                }
            }
            if mine.get() {
                Tag { tone: "blue", "your choice" }
            } else if rec.is_some() {
                Tag { "recommended" }
            } else {
                Tag { "automatic" }
            }
            if r.with(|r| r.used.as_ref().is_some_and(|u| u.1)) {
                Dot { tone: "green", "loaded" }
            }
            span { class: "w-act",
                if mine.get() {
                    button {
                        r#type: "button",
                        class: "link",
                        "data-t": "reset:{t}",
                        "aria-label": "Reset default for {info.label}",
                        onclick: move |_| _ = act!(prefer(task, None)),
                        if rec.is_some() { "↺ Recommended" } else { "↺ Clear" }
                    }
                }
            }
        }
    }
}

#[component]
pub fn Defaults() -> View {
    let (models, hw, reserves) = (pool::part(|p| &p.models), pool::part(|p| &p.hw), pool::part(|p| &p.reserves));
    let preferred = pool::part(|p| &p.preferred);
    let all = memo(move || models.with(|m| hw.with(|h| reserves.with(|r| preferred.with(|p| rows(m, h, r, p))))));
    rsx! {
        Page {
            title: "Default Models",
            sub: "The model each task uses unless an app names one. Fewer, shared models mean fewer loads.",
            for (g, label) in GROUPS.iter().copied() {
                Group { key: "{g}", title: label, flush: true,
                    for (i, task) in TASKS.iter().copied().enumerate().filter(|&(_, t)| group_of(t) == g) {
                        TaskRow { key: "{task.as_str()}", task, r: all.with(|rs| rs[i].clone()) }
                    }
                }
            }
        }
    }
}

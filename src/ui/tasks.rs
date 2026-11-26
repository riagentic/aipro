//! Tasks: one list, each task then the models that can do it. ★ = the one that
//! serves it. One model per task is enough; extras are listed, not needed.
//! Cloud and on-disk models fold behind one "more" row.
use std::collections::BTreeMap;

use aio::ui::prelude::*;
use aipro_contract::{TASKS, Task, TaskId};
use aipro_pick::ctx::{MAX_PARALLEL, ctx_of, default_for};
use aipro_pick::defaults::defaults;
use aipro_pick::models::Model;
use aipro_pick::pick::{Ctx, max_tier, rank, tier_of};
use aipro_pick::taskdef::{GROUPS, group_of, serves, task_def};

use super::cells::pool::{self, Ui};
use super::fmt::gb;
use super::parts::{Dot, Group, Page, Tag, Tier};

/// One task's block (`TASKS` order): its candidates, split as the list shows them.
#[derive(Clone, PartialEq)]
struct Block {
    local: Vec<Model>,
    cloud: Vec<Model>,
    offline: Vec<Model>,
    /// ★: exactly what a plain `{ task }` request gets here (the same `pick`).
    serving: Option<Model>,
    preferred: Option<String>,
}

fn blocks(
    models: &[Model],
    hw: &aipro_runners::hw::Hw,
    reserves: &aipro_runners::hw::Reserves,
    preferred: &BTreeMap<TaskId, String>,
) -> Vec<Block> {
    let ranked = Ctx {
        models,
        vram_total_b: 0,
        vram_free_b: 0,
        ram_free_b: 0,
        busy: BTreeMap::new(),
        preferred: defaults(preferred),
        max_parallel: 1,
    };
    let live = ctx_of(models, hw, reserves, preferred, &[], MAX_PARALLEL);
    TASKS
        .iter()
        .map(|&task| {
            let t = Task::Id(task);
            let (cloud, local): (Vec<Model>, Vec<Model>) =
                rank(t, &ranked, true).into_iter().cloned().partition(|m| m.paid);
            let serving = default_for(&live, t).cloned().or_else(|| cloud.first().cloned());
            let offline = models.iter().filter(|m| !m.ready && serves(m, t)).cloned().collect();
            Block { local, cloud, offline, serving, preferred: preferred.get(&task).cloned() }
        })
        .collect()
}

#[component]
fn ModelRow(task: TaskId, m: Model, star: bool, preferred: bool) -> View {
    let (t, id) = (task.as_str(), m.id.clone());
    rsx! {
        div { class: if m.ready { "row sub" } else { "row sub off" },
            span { class: if star { "star on" } else { "star" }, if star { "★" } }
            span { class: if star { "mono ell grow strong" } else { "mono ell grow" }, title: "{m.id}", "{m.id}" }
            if m.loaded {
                Dot { tone: "green", "loaded" }
            }
            if m.paid {
                Tag { tone: "orange", "cloud" }
            }
            if !m.ready {
                Tag { "{m.runtime.as_str()} off" }
            }
            span { class: "w-tier", Tier { q: tier_of(&m, Task::Id(task)) } }
            span { class: "num dim small w-size", if m.paid { "—" } else { {gb(m.size_b)} } }
            span { class: "w-act",
                if m.ready && !star {
                    button { r#type: "button", class: "link", "data-t": "use:{t}:{m.id}", "aria-label": "Use {m.id} for {t}",
                        onclick: move |_| _ = act!(prefer(task, Some(id.clone()))),
                        "Use"
                    }
                }
                if preferred {
                    button { r#type: "button", class: "link", "data-t": "auto:{t}", "aria-label": "Default pick for {t}",
                        onclick: move |_| _ = act!(prefer(task, None)),
                        "Reset"
                    }
                }
            }
        }
    }
}

/// A task, then its models. `b` follows the probes; the fold stays as left.
#[component]
fn TaskBlock(task: TaskId, b: Prop<Block>) -> View {
    let open = signal(|| false);
    let info = task_def(task);
    let serving_paid = move || b.with(|b| b.serving.as_ref().is_some_and(|m| m.paid));
    let shown = memo(move || {
        b.with(|b| {
            let mut v = b.local.clone();
            if open.get() {
                v.extend(b.cloud.iter().cloned());
                v.extend(b.offline.iter().cloned());
            } else if serving_paid() {
                v.extend(b.serving.clone());
            }
            v
        })
    });
    let more = memo(move || b.with(|b| b.cloud.len() + b.offline.len()) - usize::from(serving_paid() && !open.get()));
    let fold = memo(move || {
        b.with(|b| {
            let (c, o) = (b.cloud.len(), b.offline.len());
            [(c > 0).then(|| format!("{c} cloud")), (o > 0).then(|| format!("{o} on disk"))]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" · ")
        })
    });
    let max = memo(move || b.with(|b| max_tier(&b.local.iter().collect::<Vec<_>>(), Task::Id(task))));
    let n_local = memo(move || b.with(|b| b.local.len()));
    rsx! {
        div { class: "row head",
            div { class: "grow",
                b { {info.label} }
                " "
                span { class: "dim small", {info.out} }
                div { class: "mono small", {task.as_str()} }
            }
            if b.with(|b| b.serving.is_some()) {
                if n_local.get() > 0 {
                    Dot { tone: "green", "ready" }
                } else {
                    Dot { tone: "orange", "cloud only" }
                }
            } else if b.with(|b| !b.offline.is_empty()) {
                Dot { tone: "orange", "on disk" }
            } else {
                Dot { tone: "grey", "no model" }
            }
            if n_local.get() > 1 {
                span { class: "dim small", "{n_local} local · 1 is enough" }
            }
            span { class: "w-tier",
                if let Some(q) = max.get() {
                    Tier { q, max: true }
                }
            }
            span { class: "w-size" }
            span { class: "w-act" }
        }
        for m in shown.get() {
            ModelRow {
                key: "{m.id}",
                star: b.with(|b| b.serving.as_ref().is_some_and(|s| s.id == m.id)),
                preferred: b.with(|b| b.preferred.as_deref() == Some(m.id.as_str())),
                task,
                m,
            }
        }
        if more.get() > 0 {
            div { class: "row sub more",
                button { r#type: "button", class: "link", "data-t": "more:{task.as_str()}", onclick: move |_| open.toggle(),
                    if open.get() { "Show less" } else { "{fold}" }
                }
            }
        }
    }
}

#[component]
pub fn Tasks() -> View {
    let (models, hw, reserves) = (pool::part(|p| &p.models), pool::part(|p| &p.hw), pool::part(|p| &p.reserves));
    let preferred = pool::part(|p| &p.preferred);
    let all = memo(move || models.with(|m| hw.with(|h| reserves.with(|r| preferred.with(|p| blocks(m, h, r, p))))));
    let sub = memo(move || {
        let ready = all.with(|bs| bs.iter().filter(|b| !b.local.is_empty()).count());
        format!("{ready} of {} tasks can run on this machine. Apps ask for a task or a model.", TASKS.len())
    });
    rsx! {
        Page { title: "Tasks", sub: sub.get(),
            for (g, label) in GROUPS.iter().copied() {
                Group { key: "{g}", title: label, flush: true,
                    for (i, task) in TASKS.iter().copied().enumerate().filter(|&(_, t)| group_of(t) == g) {
                        TaskBlock { key: "{task.as_str()}", task, b: all.with(|bs| bs[i].clone()) }
                    }
                }
            }
        }
    }
}

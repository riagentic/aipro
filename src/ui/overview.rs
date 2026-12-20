//! Overview: the machine at a glance. What runs, memory, what is loaded.
use aio::ui::prelude::*;
use aipro_pick::events::{Ev, EvKind};
use aipro_sched::load::{LOAD_MINUTES, load_per_minute};

use super::cells::{broker, pool};
use super::fmt::{ago, fixed, gb};
use super::live::{NOW, apps_live, is_live, is_queued, model_task, refused_since};
use super::parts::{Dot, Empty, Group, Page, Seg};
use super::requests::{ReqRow, TaskTag};
use aipro_pick::models::label_of;

#[component]
fn Stat(label: &'static str, value: String, hint: Option<String>) -> View {
    rsx! {
        div { class: "stat",
            div { class: "stat-v num", "{value}" }
            div { class: "stat-l", "{label}" }
            if let Some(h) = hint.clone() {
                div { class: "stat-h dim", "{h}" }
            }
        }
    }
}

/// Load per minute, last hour: an area scaled to the busiest minute (at
/// least one request at a time).
#[component]
fn LoadChart(load: Vec<f64>, peak: f64) -> View {
    let pts: Vec<String> = load.iter().enumerate().map(|(i, v)| format!("{i},{}", (1.0 - v / peak) * 100.0)).collect();
    let w = load.len().saturating_sub(1);
    let (area, line) = (format!("M0,100L{}L{w},100Z", pts.join("L")), format!("M{}", pts.join("L")));
    rsx! {
        div { class: "load-box",
            svg {
                class: "load",
                "data-t": "load",
                "viewBox": "0 0 {w} 100",
                "preserveAspectRatio": "none",
                role: "img",
                "aria-label": "Load per minute, last hour",
                for y in [0, 50] {
                    path { key: "{y}", class: "load-g", d: "M0,{y}H{w}", "vector-effect": "non-scaling-stroke" }
                }
                path { class: "load-a", d: area }
                path { class: "load-l", d: line, "vector-effect": "non-scaling-stroke" }
            }
            span { class: "load-y dim", style: "top: 0", "100%" }
            span { class: "load-y dim", style: "top: 50%", "50%" }
        }
    }
}

/// One line of Activity: a model event, or a finished request.
#[derive(Clone, PartialEq)]
pub enum Item {
    Ev(Ev),
    Req(Box<aipro_contract::Req>),
}

/// Which part of Activity shows.
pub const SHOW: &[(&str, &str)] = &[("all", "All"), ("active", "Active"), ("closed", "Closed")];

/// Activity: the active requests first (running, then queued, oldest first: they keep their
/// place), then what closed after `cleared`, newest first (finished requests and model events),
/// the `n` newest of those. `show`: "all", "active" or "closed". A request keeps its key from
/// active to closed, so its row stays the same element.
pub fn activity_of(
    evs: &[Ev],
    reqs: &[aipro_contract::Req],
    cleared: u64,
    n: usize,
    show: &str,
) -> Vec<(String, Item)> {
    let req = |r: &aipro_contract::Req| (format!("r{}", r.id), Item::Req(Box::new(r.clone())));
    let mut active: Vec<&aipro_contract::Req> = reqs.iter().filter(|r| is_live(r) || is_queued(r)).collect();
    active.sort_by_key(|r| (is_queued(r), r.at));
    let mut closed: Vec<(u64, String, Item)> = evs
        .iter()
        .enumerate()
        .map(|(i, e)| (e.at, format!("e{}:{i}", e.at), Item::Ev(e.clone())))
        .chain(reqs.iter().filter(|r| r.end > cleared && !is_live(r) && !is_queued(r)).map(|r| {
            let (k, i) = req(r);
            (r.end, k, i)
        }))
        .collect();
    closed.sort_by_key(|x| std::cmp::Reverse(x.0));
    let closed = closed.into_iter().take(n).map(|(_, k, i)| (k, i));
    let active = active.into_iter().map(req);
    match show {
        "active" => active.collect(),
        "closed" => closed.collect(),
        _ => active.chain(closed).collect(),
    }
}

/// A model event's status, in the request rows' words and colours.
fn kind(k: EvKind) -> (&'static str, &'static str) {
    match k {
        EvKind::Loading => ("Loading", "orange"),
        EvKind::Loaded => ("Loaded", "green"),
        EvKind::Unloaded => ("Unloaded", "grey"),
        EvKind::Retry => ("Retry", "orange"),
        EvKind::Waiting => ("Waiting", "orange"),
        EvKind::Failed => ("Failed", "red"),
    }
}

/// A model event, in a request row's columns: status · model · what happened · age.
#[component]
fn EvRow(e: Ev) -> View {
    let (label, tone) = kind(e.kind);
    let (models, reqs) = (pool::part(|p| &p.models), broker::part(|b| &b.reqs));
    let task = models.with(|m| reqs.with(|r| model_task(&e.model, m, r))).map(aipro_contract::Task::Id);
    let at = e.at;
    rsx! {
        div { class: "row req ev",
            Dot { tone, "{label}" }
            div { class: "req-main",
                div { class: "req-top",
                    TaskTag { task, model: models.with(|m| label_of(&e.model, m)) }
                    span { class: "dim wrap grow", "{e.text}" }
                }
            }
            span { class: "w-perf" }
            span { class: "w-dur" }
            span { class: "dim small w-ago", {ago(at, NOW.get())} }
            span { class: "w-btn" }
        }
    }
}

#[component]
pub fn Overview() -> View {
    let models = pool::part(|p| &p.models);
    let (runtimes, engines, events) =
        (pool::part(|p| &p.runtimes), pool::part(|p| &p.engines), pool::part(|p| &p.events));
    let (reqs, apps, leases) = (broker::part(|b| &b.reqs), broker::part(|b| &b.apps), broker::part(|b| &b.leases));
    let load_kept = broker::part(|b| &b.load);

    let up = memo(move || {
        runtimes.with(|r| r.iter().filter(|r| r.up).count())
            + engines.with(|e| e.iter().filter(|e| e.state == aipro_sched::engine::EngineState::Ready).count())
    });
    let loaded = memo(move || {
        models.with(|m| {
            (m.iter().filter(|m| m.loaded).count(), m.iter().filter(|m| m.loaded).map(|m| m.vram_b).sum::<u64>())
        })
    });
    let load = memo(move || reqs.with(|r| load_kept.with(|k| load_per_minute(r, NOW.get(), k.clone(), LOAD_MINUTES))));
    let peak = memo(move || load.with(|l| l.iter().copied().fold(1.0, f64::max)));
    let cleared = pool::part(|p| &p.cleared);
    let show = signal(|| "all");
    let activity = memo(move || events.with(|e| reqs.with(|r| activity_of(e, r, cleared.get(), 15, show.get()))));
    let active_n = memo(move || reqs.with(|r| r.iter().filter(|r| is_live(r) || is_queued(r)).count()));

    rsx! {
        Page { title: "Overview", sub: "Every AI model on this machine, shared by every aio app.",
            div { class: "stats",
                Stat { label: "Active", value: reqs.with(|r| r.iter().filter(|r| is_live(r)).count()).to_string(), hint: "requests now" }
                Stat {
                    label: "Apps",
                    value: apps.with(|a| leases.with(|l| apps_live(a, l, NOW.get()))).to_string(),
                    hint: leases.with(|l| format!("{} leases", l.len())),
                }
                Stat { label: "Loaded", value: loaded.get().0.to_string(), hint: gb(loaded.get().1) }
                Stat {
                    label: "Models",
                    value: models.with(|m| m.len()).to_string(),
                    hint: format!("{} engine{} up", up.get(), if up.get() == 1 { "" } else { "s" }),
                }
                Stat { label: "Refused", value: reqs.with(|r| refused_since(r, 600_000, NOW.get())).to_string(), hint: "last 10 min" }
                div { class: "stat stat-load",
                    LoadChart { load: load.get(), peak: peak.get() }
                    div { class: "stat-l", "Load · 1 h" }
                    div { class: "stat-h dim num",
                        {format!("now {} · peak {}", fixed(load.with(|l| l.last().copied().unwrap_or(0.0)), 1), fixed(peak.get(), 1))}
                    }
                }
            }

            // One list: what runs, what waits and what closed, always in the same place.
            Group { title: "Activity",
                aside: Some({
                    rsx! {
                        span { class: "dim small", "data-t": "active-n", {format!("{} active", active_n.get())} }
                        Seg { label: "show", value: show, options: SHOW }
                        button { r#type: "button", class: "btn", "data-t": "clear-activity", disabled: activity.with(Vec::is_empty), onclick: |_| {
                                use pool::Ui;
                                _ = act!(clear_activity());
                            },
                            "Clear"
                        }
                    }
                }),
                div { class: "activity",
                    if activity.with(Vec::is_empty) {
                        Empty {
                            {match show.get() {
                                "active" => "Idle — nothing is running.",
                                "closed" => "Nothing closed yet — finished requests and model loads show here.",
                                _ => "Nothing yet — requests and model loads show here.",
                            }}
                        }
                    } else {
                        for (k, item) in activity.get() {
                            match item {
                                Item::Ev(e) => { EvRow { key: "{k}", e } }
                                Item::Req(r) => { ReqRow { key: "{k}", r: Some(*r), compact: true } }
                            }
                        }
                    }
                }
            }
        }
    }
}

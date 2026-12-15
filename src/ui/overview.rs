//! Overview: the machine at a glance. What runs, memory, what is loaded.
use aio::ui::prelude::*;
use aipro_pick::events::{Ev, EvKind};
use aipro_pick::glow::short_name;
use aipro_sched::linger::lingering;
use aipro_sched::load::{LOAD_MINUTES, load_per_minute};

use super::cells::{broker, pool};
use super::fmt::{ago, fixed, gb};
use super::live::{NOW, apps_live, by_id, ids, is_live, is_queued, now_text, refused_since};
use super::parts::{Dot, Empty, Group, Page, Tag};
use super::requests::ReqRow;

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

/// Activity, newest first: model events and requests that ended after `cleared`, the `n` newest,
/// each with a key of its own.
pub fn activity_of(evs: &[Ev], reqs: &[aipro_contract::Req], cleared: u64, n: usize) -> Vec<(String, Item)> {
    let mut v: Vec<(u64, String, Item)> = evs
        .iter()
        .enumerate()
        .map(|(i, e)| (e.at, format!("e{}:{i}", e.at), Item::Ev(e.clone())))
        .chain(
            reqs.iter()
                .filter(|r| r.end > cleared)
                .map(|r| (r.end, format!("r{}", r.id), Item::Req(Box::new(r.clone())))),
        )
        .collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.0));
    v.into_iter().take(n).map(|(_, k, i)| (k, i)).collect()
}

fn kind(k: EvKind) -> (&'static str, &'static str) {
    match k {
        EvKind::Loading => ("loading", ""),
        EvKind::Loaded => ("loaded", ""),
        EvKind::Unloaded => ("unloaded", ""),
        EvKind::Retry => ("retry", "orange"),
        EvKind::Waiting => ("waiting", "orange"),
        EvKind::Failed => ("failed", "orange"),
    }
}

#[component]
fn EvRow(e: Ev) -> View {
    let (label, tone) = kind(e.kind);
    let model = short_name(e.model.rsplit('/').next().unwrap_or(&e.model));
    let at = e.at;
    rsx! {
        div { class: "row",
            span { class: "dim small w-ago", {ago(at, NOW.get())} }
            Tag { tone, "{label}" }
            span { class: "mono small ell", "{model}" }
            span { class: "small ell grow dim", "{e.text}" }
        }
    }
}

#[component]
pub fn Overview() -> View {
    let models = pool::part(|p| &p.models);
    let (runtimes, engines, events) =
        (pool::part(|p| &p.runtimes), pool::part(|p| &p.engines), pool::part(|p| &p.events));
    let (reqs, apps, leases) = (broker::part(|b| &b.reqs), broker::part(|b| &b.apps), broker::part(|b| &b.leases));
    let (load_kept, load_ms) = (broker::part(|b| &b.load), broker::part(|b| &b.load_ms));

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
    let now = memo(move || models.with(|m| reqs.with(|r| load_ms.with(|l| now_text(m, r, l, NOW.get())))));
    let queue = memo(move || reqs.with(|r| r.iter().filter(|r| is_queued(r)).cloned().collect::<Vec<_>>()));
    let shown = memo(move || {
        reqs.with(|r| lingering(r, NOW.get()).into_iter().map(|s| (s.r.clone(), s.fading)).collect::<Vec<_>>())
    });
    let cleared = pool::part(|p| &p.cleared);
    let activity = memo(move || events.with(|e| reqs.with(|r| activity_of(e, r, cleared.get(), 15))));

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

            Group {
                div { class: "row now", "data-t": "now",
                    Dot { tone: now.with(|n| n.1), {now.with(|n| n.0.clone())} }
                }
            }

            // One place for what runs and what waits, always there: the page never shifts as a
            // queue comes and goes.
            Group { title: "Requests now",
                aside: rsx! {
                    span { class: "dim small", "data-t": "queued",
                        {queue.with(|q| if q.is_empty() { "nothing queued".to_string() } else { format!("{} queued · all in Requests", q.len()) })}
                    }
                },
                div { class: "reqs-now",
                    if shown.with(Vec::is_empty) && queue.with(Vec::is_empty) {
                        Empty { "Idle — nothing is running." }
                    }
                    for id in shown.with(|s| ids(s, |s| &s.0.id)) {
                        div { key: "{id}", class: if shown.with(|s| s.iter().any(|s| s.0.id == id && s.1)) { "fade-out" } else { "fade-in" },
                            ReqRow { r: shown.with(|s| by_id(s, &id, |s| &s.0.id)).map(|s| s.0) }
                        }
                    }
                    for id in queue.with(|q| ids(&q[..q.len().min(5)], |r| &r.id)) {
                        ReqRow {
                            key: "q-{id}",
                            r: queue.with(|q| by_id(q, &id, |r| &r.id)),
                            pos: queue.with(|q| q.iter().position(|r| r.id == id).map(|i| i + 1)),
                        }
                    }
                }
            }

            Group { title: "Activity",
                aside: Some({
                    rsx! {
                        button { r#type: "button", class: "btn", "data-t": "clear-activity", disabled: activity.with(Vec::is_empty), onclick: |_| {
                                use pool::Ui;
                                _ = act!(clear_activity());
                            },
                            "Clear"
                        }
                    }
                }),
                if activity.with(Vec::is_empty) {
                    Empty { "Nothing yet — finished requests and model loads show here." }
                } else {
                    for (k, item) in activity.get() {
                        match item {
                            Item::Ev(e) => { EvRow { key: "{k}", e } }
                            Item::Req(r) => { ReqRow { key: "{k}", r: Some(*r) } }
                        }
                    }
                }
            }
        }
    }
}

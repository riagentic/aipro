//! Overview: the machine at a glance. What runs, memory, what is loaded.
use aio::ui::prelude::*;
use aipro_pick::events::{Ev, EvKind, place_text};
use aipro_pick::glow::short_name;
use aipro_pick::models::{Model, Phase};
use aipro_runners::hw::{Gpu, Holder, Who, vram_total, vram_used};
use aipro_sched::linger::lingering;
use aipro_sched::load::{LOAD_MINUTES, load_per_minute};

use super::cells::{broker, pool};
use super::fmt::{ago, dur, fixed, gb};
use super::live::{
    NOW, apps_live, by_id, holders, ids, in_memory, is_live, is_queued, is_running, last_used, now_text, recent,
    refused_since,
};
use super::parts::{Dot, Empty, GpuMeter, Group, Meter, ModeTag, Page, Tag};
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

/// "GPU 0 🖥️" · "GPU 0 🖥️ + 1": a model split across GPUs is one row.
fn gpus_label(ids: &[String], gpus: &[Gpu]) -> String {
    let one = |id: &String| {
        let n = id.split(':').nth(1).unwrap_or("");
        let screen = gpus.iter().find(|g| &g.id == id).is_some_and(|g| g.display);
        if screen { format!("{n} 🖥️") } else { n.to_string() }
    };
    format!("GPU {}", ids.iter().map(one).collect::<Vec<_>>().join(" + "))
}

/// What a model in memory does, and whether it does anything.
fn doing(
    m: &Model,
    reqs: &[aipro_contract::Req],
    load_ms: &std::collections::BTreeMap<String, u64>,
    now: u64,
) -> (String, bool) {
    let serving = reqs.iter().filter(|r| is_running(r) && r.model == m.id).count();
    let text = match m.phase {
        Some(Phase::Loading) => {
            let eta =
                load_ms.get(&m.id).copied().filter(|&e| e > 0).map_or(String::new(), |e| format!(" of ~{}", dur(e)));
            format!("loading · {}{eta}", dur(now.saturating_sub(m.since.unwrap_or(now))))
        }
        Some(Phase::Unloading) => "unloading".into(),
        None if serving > 0 => format!("{serving} running"),
        None => match last_used(reqs, &m.id, now) {
            0 => "idle".into(),
            at => format!("idle · used {}", ago(at, now)),
        },
    };
    (text, m.phase.is_some() || serving > 0)
}

/// One model in memory: where it runs, and what it is doing.
#[component]
fn ModelRow(m: Option<Model>) -> View {
    let Some(m) = m else { return rsx! {} };
    let (reqs, load_ms) = (broker::part(|b| &b.reqs), broker::part(|b| &b.load_ms));
    let place = place_text(&Model { mode: None, ..m.clone() });
    let m2 = m.clone();
    rsx! {
        div { class: "row",
            span { class: "mono ell grow", title: "{m.id}", {short_name(&m.name)} }
            ModeTag { mode: m.mode, ram_b: m.ram_b }
            span { class: "dim small", "{place}" }
            {
                let (text, on) = reqs.with(|r| load_ms.with(|l| doing(&m2, r, l, NOW.get())));
                rsx! { span { class: if on { "small" } else { "small dim" }, "{text}" } }
            }
        }
    }
}

fn who(w: Who) -> &'static str {
    match w {
        Who::Aipro => "aipro",
        Who::Ollama => "Ollama",
        Who::App => "other app",
        Who::Desktop => "system",
    }
}

#[component]
fn HolderRow(h: Option<Holder>, gpus: String) -> View {
    let Some(h) = h else { return rsx! {} };
    rsx! {
        div { class: "row",
            span { class: if h.who == Who::Desktop { "ell grow" } else { "ell grow mono" }, "{h.label}" }
            Tag { {who(h.who)} }
            span { class: "dim small", "{gpus}" }
            span { class: "num dim small", {gb(h.used_b)} }
        }
    }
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
    let (hw, models, reserves) = (pool::part(|p| &p.hw), pool::part(|p| &p.models), pool::part(|p| &p.reserves));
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
    let mem = memo(move || models.with(|m| in_memory(m).cloned().collect::<Vec<_>>()));
    let queue = memo(move || reqs.with(|r| r.iter().filter(|r| is_queued(r)).cloned().collect::<Vec<_>>()));
    let shown = memo(move || {
        reqs.with(|r| lingering(r, NOW.get()).into_iter().map(|s| (s.r.clone(), s.fading)).collect::<Vec<_>>())
    });
    let held = memo(move || {
        let hs = hw.with(|h| models.with(|m| holders(h, m)));
        hs.into_iter()
            .map(|h| (format!("{}:{}", h.gpus.first().map_or("", String::as_str), h.pid), h))
            .collect::<Vec<_>>()
    });
    let latest = memo(move || reqs.with(|r| recent(r, 6, |r| r.end > 0)));
    let activity = memo(move || events.with(|e| e.iter().rev().take(12).cloned().enumerate().collect::<Vec<_>>()));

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

            Group { title: "Models in memory",
                if mem.with(Vec::is_empty) {
                    Empty { "None — models load on the first request." }
                } else {
                    for id in mem.with(|m| ids(m, |m| &m.id)) {
                        ModelRow { key: "{id}", m: mem.with(|m| by_id(m, &id, |m| &m.id)) }
                    }
                }
            }

            if queue.with(|q| !q.is_empty()) {
                Group {
                    title: queue.with(|q| format!("Queue · {}", q.len())),
                    aside: rsx! { span { class: "dim small", "all of it in Requests" } },
                    for id in queue.with(|q| ids(&q[..q.len().min(5)], |r| &r.id)) {
                        ReqRow {
                            key: "{id}",
                            r: queue.with(|q| by_id(q, &id, |r| &r.id)),
                            pos: queue.with(|q| q.iter().position(|r| r.id == id).map(|i| i + 1)),
                        }
                    }
                }
            }

            Group { title: "Active requests",
                if shown.with(Vec::is_empty) {
                    Empty { "Idle — nothing is running." }
                } else {
                    for id in shown.with(|s| ids(s, |s| &s.0.id)) {
                        div { key: "{id}", class: if shown.with(|s| s.iter().any(|s| s.0.id == id && s.1)) { "fade-out" } else { "fade-in" },
                            ReqRow { r: shown.with(|s| by_id(s, &id, |s| &s.0.id)).map(|s| s.0) }
                        }
                    }
                }
            }

            div { class: "two",
                Group { title: "Memory",
                    div { class: "pad meters",
                        Meter {
                            label: "VRAM · all GPUs",
                            value: hw.with(vram_used) as f64,
                            max: hw.with(vram_total) as f64,
                            note: hw.with(|h| format!("{} of {}", gb(vram_used(h)), gb(vram_total(h)))),
                        }
                        for id in hw.with(|h| ids(&h.gpus, |g| &g.id)) {
                            GpuMeter { key: "{id}", g: hw.with(|h| by_id(&h.gpus, &id, |g| &g.id)), reserves: reserves.get() }
                        }
                        Meter {
                            label: "RAM",
                            value: hw.with(|h| h.ram_used_b) as f64,
                            max: hw.with(|h| h.ram_total_b) as f64,
                            note: hw.with(|h| format!("{} of {}", gb(h.ram_used_b), gb(h.ram_total_b))),
                        }
                    }
                }
                Group { title: "In GPU memory",
                    if held.with(Vec::is_empty) {
                        Empty { "Nothing loaded — models load on the first request." }
                    } else {
                        for k in held.with(|h| ids(h, |h| &h.0)) {
                            HolderRow {
                                key: "{k}",
                                gpus: held.with(|h| hw.with(|hw| by_id(h, &k, |h| &h.0).map(|h| gpus_label(&h.1.gpus, &hw.gpus)))).unwrap_or_default(),
                                h: held.with(|h| by_id(h, &k, |h| &h.0)).map(|h| h.1),
                            }
                        }
                    }
                }
            }

            Group { title: "Activity",
                if events.with(Vec::is_empty) {
                    Empty { "Nothing yet — loads and unloads show here." }
                } else {
                    for (i, e) in activity.get() {
                        EvRow { key: "{e.at}:{i}", e }
                    }
                }
            }

            Group { title: "Latest",
                if latest.with(Vec::is_empty) {
                    Empty { "No requests yet." }
                } else {
                    for id in latest.with(|l| ids(l, |r| &r.id)) {
                        ReqRow { key: "{id}", r: latest.with(|l| by_id(l, &id, |r| &r.id)) }
                    }
                }
            }
        }
    }
}

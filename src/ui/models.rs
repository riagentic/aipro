//! Models: everything aipro can serve, where it lives, what is in memory.
use aio::ui::prelude::*;
use aipro_pick::models::{Model, RuntimeId, Store};
use aipro_pick::taskdef::cap_label;

use super::cells::broker;
use super::cells::pool::{self, Ui};
use super::fmt::{gb, round};
use super::live::{by_id, held_by, ids};
use super::parts::{Dot, Empty, Group, ModeTag, Page, Progress, Seg, Tag};
use crate::pool::Download;

const FILTERS: &[(&str, &str)] =
    &[("local", "Local"), ("loaded", "Loaded"), ("get", "Download"), ("cloud", "Cloud"), ("all", "All")];

/// To fetch before first use.
fn to_get(m: &Model) -> bool {
    m.download_b.is_some_and(|b| b > 0)
}

fn local(m: &Model) -> bool {
    !m.paid && !to_get(m)
}

fn kept(f: &str, m: &Model) -> bool {
    match f {
        "local" => local(m),
        "get" => to_get(m),
        "loaded" => m.loaded,
        "cloud" => m.paid,
        _ => true,
    }
}

/// Where a model lives: the row's tooltip.
pub fn where_is(m: &Model) -> String {
    if m.paid {
        "a paid cloud service".into()
    } else if to_get(m) {
        format!("downloads into ~/.aipro/models/{}/{}", m.runtime.as_str(), m.name)
    } else if let Some(path) = m.path.as_ref().filter(|p| !p.is_empty()) {
        let at = match &m.real {
            Some(real) if real != path => format!("{path}\n→ {real}"),
            _ => path.clone(),
        };
        match (&m.runs, &m.engine) {
            (Some(runs), Some(e)) => format!("{at}\n{e} runs {runs}"),
            _ => at,
        }
    } else if m.runtime == RuntimeId::Lmstudio {
        "in LM Studio's models folder".into()
    } else {
        format!("kept by {}", m.runtime.as_str())
    }
}

/// "qwen3 · 8B · Q4_K_M · linked · …", or "—".
fn facts(m: &Model) -> String {
    let linked = if m.store == Some(Store::Linked) && m.path.is_some() { "linked" } else { "" };
    let by = m.by.as_ref().map_or(String::new(), |b| format!("added by {b}"));
    let edits = if m.edits == Some(true) { "edits images" } else { "" };
    let langs = m.langs.as_ref().map_or(String::new(), |l| l.join(" "));
    let license = m.license.clone().unwrap_or_default();
    let all = [m.family.as_str(), &m.params, &m.quant, linked, &by, edits, &license, &langs];
    let s = all.iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(" · ");
    if s.is_empty() { "—".into() } else { s }
}

/// One model's row, as it shows.
#[derive(Clone, PartialEq)]
struct Line {
    m: Model,
    download: Option<Download>,
    /// Leases on it.
    leases: usize,
    /// Apps whose pipeline holds it.
    held: Vec<String>,
    /// Being loaded, unloaded or deleted.
    busy: bool,
    /// Its runtime is an own engine.
    own: bool,
}

#[component]
fn State(l: Line) -> View {
    let m = &l.m;
    if let Some(d) = l.download.clone() {
        return rsx! {
            div { title: "{d.note}",
                Progress { pct: d.pct }
                div { class: "num dim small", "{round(d.pct * 100.0)}%" }
            }
        };
    }
    if to_get(m) {
        return rsx! { Dot { tone: "grey", "download" } };
    }
    if let Some(p) = m.phase {
        let phase = if p == aipro_pick::models::Phase::Loading { "loading" } else { "unloading" };
        return rsx! { Dot { tone: "orange", "{phase}" } };
    }
    if m.loaded {
        let held = (!l.held.is_empty()).then(|| l.held.join(", "));
        let (mode, ram_b) = (m.mode, m.ram_b);
        return rsx! {
            span { class: "tags",
                Dot { tone: "green", "loaded" }
                if let Some(h) = held.clone() {
                    Tag { tone: "blue", "held · {h}" }
                }
                ModeTag { mode, ram_b }
            }
        };
    }
    if m.paid {
        return rsx! { Dot { tone: "orange", "cloud" } };
    }
    if m.ready {
        rsx! { Dot { tone: "blue", "ready" } }
    } else {
        rsx! { Dot { tone: "grey", "on disk" } }
    }
}

/// A link button for one model: `{verb}:{id}`, the label's first word shown, "…" while busy.
#[component]
fn Act(verb: &'static str, label: &'static str, id: String, #[props(default)] busy: bool) -> View {
    let call = id.clone();
    rsx! {
        button {
            r#type: "button",
            class: "link",
            "data-t": "{verb}:{id}",
            disabled: busy,
            "aria-label": "{label} {id}",
            onclick: move |_| {
                let id = call.clone();
                _ = match verb {
                    // The async ones answer later (an error shows on the pool): fire and forget.
                    "cancel" => act!(cancel_download(id)),
                    "download" => act!(download(id)).map(drop),
                    "delete" => act!(remove(id)).map(drop),
                    "load" => act!(set_loaded(id, true)).map(drop),
                    _ => act!(set_loaded(id, false)).map(drop),
                };
            },
            if busy { "…" } else { "{label}" }
        }
    }
}

#[component]
fn Action(l: Line) -> View {
    let m = &l.m;
    let id = m.id.clone();
    if l.download.is_some() {
        return rsx! { Act { verb: "cancel", label: "Cancel", id } };
    }
    if to_get(m) {
        return rsx! { Act { verb: "download", label: "Download", id } };
    }
    if m.store == Some(Store::Own) && !m.loaded {
        return rsx! { Act { verb: "delete", label: "Delete", id, busy: l.busy } };
    }
    if m.paid || !m.ready || !(m.runtime == RuntimeId::Ollama || (l.own && m.loaded)) {
        return rsx! {};
    }
    if m.loaded {
        rsx! { Act { verb: "unload", label: "Unload", id, busy: l.busy } }
    } else {
        rsx! { Act { verb: "load", label: "Load", id, busy: l.busy } }
    }
}

#[component]
fn ModelLine(l: Option<Line>) -> View {
    let Some(l) = l else { return rsx! {} };
    let m = l.m.clone();
    let size = if m.paid { "—".to_string() } else { gb(m.download_b.unwrap_or(m.size_b)) };
    let leases = if l.leases > 0 { l.leases.to_string() } else { String::new() };
    rsx! {
        div { class: "row",
            div { class: "grow ell", title: where_is(&m),
                div { class: "mono ell", "{m.id}" }
                div { class: "dim small ell", {facts(&m)} }
            }
            span { class: "tags",
                for t in m.tasks.clone() {
                    Tag { key: "{t.as_str()}", {cap_label(t)} }
                }
            }
            span { class: "num dim small w-size", "{size}" }
            span { class: "num dim small w-n", "{leases}" }
            span { class: "w-state", State { l: l.clone() } }
            span { class: "w-act", Action { l: l.clone() } }
        }
    }
}

#[component]
pub fn Models() -> View {
    let f = signal(|| "local");
    let (models, downloads) = (pool::part(|p| &p.models), pool::part(|p| &p.downloads));
    let (busy, engines, error) = (pool::part(|p| &p.busy), pool::part(|p| &p.engines), pool::part(|p| &p.error));
    let (leases, sessions) = (broker::part(|b| &b.leases), broker::part(|b| &b.sessions));
    let lines = memo(move || {
        let mut ms: Vec<Model> = models.with(|ms| ms.iter().filter(|m| kept(f.get(), m)).cloned().collect());
        ms.sort_by(|a, b| b.loaded.cmp(&a.loaded).then(b.ready.cmp(&a.ready)).then(a.id.cmp(&b.id)));
        ms.into_iter()
            .map(|m| Line {
                download: downloads.with(|d| d.get(&m.id).cloned()),
                leases: leases.with(|l| l.iter().filter(|l| l.model == m.id).count()),
                held: sessions.with(|s| held_by(s, &m.id)),
                busy: busy.with(|b| b.contains(&m.id)),
                own: engines.with(|e| e.iter().any(|e| e.id == m.runtime.as_str())),
                m,
            })
            .collect::<Vec<_>>()
    });
    let sub = memo(move || {
        models.with(|ms| {
            let here: Vec<&Model> = ms.iter().filter(|m| local(m)).collect();
            format!("{} models · {} on disk", here.len(), gb(here.iter().map(|m| m.size_b).sum()))
        })
    });
    rsx! {
        Page { title: "Models", sub: sub.get(),
            actions: rsx! { Seg { label: "models", value: f, options: FILTERS } },
            if let Some(e) = error.get() {
                div { class: "banner red", "{e}" }
            }
            Group {
                if lines.with(Vec::is_empty) {
                    Empty { "No models here." }
                } else {
                    for id in lines.with(|ls| ids(ls, |l| &l.m.id)) {
                        ModelLine { key: "{id}", l: lines.with(|ls| by_id(ls, &id, |l| &l.m.id)) }
                    }
                }
            }
        }
    }
}

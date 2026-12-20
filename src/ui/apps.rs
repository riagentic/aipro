//! Apps: every aio app that asked aipro for AI. What it holds, what it got.
use std::collections::BTreeMap;

use aio::ui::prelude::*;
use aipro_contract::{Lease, Session, Why};
use aipro_sched::rank::Policy;

use super::cells::broker::{self, Ui};
use super::cells::pool;
use super::fmt::{ago, gb, task_label};
use super::live::{LIVE_MS, NOW, by_id, ids, is_live};
use super::parts::{Dot, Empty, Group, Page, Tag};
use crate::broker::AppStat;
use aipro_pick::models::label_of;

fn why(w: Why) -> &'static str {
    match w {
        Why::Asked => "asked for it",
        Why::Pinned => "pinned",
        Why::Shared => "already loaded",
        Why::Quality => "best fit",
        Why::Fallback => "fallback",
    }
}

/// Apps in the user's priority order; any not ordered yet go last, first seen first (the broker's).
fn ordered(apps: &BTreeMap<String, AppStat>, order: &[String]) -> Vec<AppStat> {
    let mut rest: Vec<AppStat> = apps.values().filter(|a| !order.contains(&a.id)).cloned().collect();
    rest.sort_by_key(|a| a.first);
    order.iter().filter_map(|id| apps.get(id).cloned()).chain(rest).collect()
}

/// One app's rows, as they show.
#[derive(Clone, PartialEq)]
struct Block {
    a: AppStat,
    /// Its place, from 0, and how many there are.
    i: usize,
    n: usize,
    /// Its pipelines, then the leases held on their own.
    pipelines: Vec<Session>,
    alone: Vec<Lease>,
    running: usize,
    /// Holds a lease, runs, or was heard from in the last minute.
    leased: bool,
    paused: bool,
    solo: bool,
    /// Waits: paused, or another app is solo.
    held: bool,
}

#[component]
fn LeaseRow(l: Lease) -> View {
    let model = pool::part(|p| &p.models).with(|m| label_of(&l.model, m));
    rsx! {
        div { class: "row sub",
            span { class: "grow", {task_label(Some(l.task))} }
            span { class: "mono dim ell", "{model}" }
            Tag { {why(l.served.why)} }
            Tag { {l.priority.as_str()} }
        }
    }
}

/// A pipeline: its stages together, in the order they run. What aipro holds
/// as one set, and the reason none of it is swapped out mid-conversation.
#[component]
fn Pipeline(se: Session) -> View {
    let models = pool::part(|p| &p.models)
        .with(|m| se.leases.iter().map(|l| label_of(&l.model, m)).collect::<Vec<_>>().join(" · "));
    rsx! {
        div { class: "row sub",
            span { class: "grow",
                Tag { tone: "blue", {se.preset.map_or("pipeline", |p| p.as_str())} }
                " {se.leases.len()} models held together"
            }
            span { class: "mono dim ell", "{models}" }
            Tag { {gb(se.need_b)} }
        }
        for l in se.leases.clone() {
            LeaseRow { key: "{l.id}", l }
        }
    }
}

#[component]
fn AppBlock(b: Option<Block>) -> View {
    let Some(b) = b else { return rsx! {} };
    let a = b.a.clone();
    let id = a.id.clone();
    let (up, down, pause, solo, forget) = (id.clone(), id.clone(), id.clone(), id.clone(), id.clone());
    let (paused, is_solo) = (b.paused, b.solo);
    let (leased, last) = (b.leased, b.a.last);
    let live = move || leased || NOW.get().saturating_sub(last) < LIVE_MS;
    rsx! {
        div { class: if b.held { "row held" } else { "row" },
            span { class: "rank num", "{b.i + 1}" }
            span { class: "arrows",
                button {
                    r#type: "button",
                    class: "arrow-btn",
                    title: "More important",
                    "aria-label": "Move {id} up",
                    disabled: b.i == 0,
                    "data-t": "up:{id}",
                    onclick: move |_| _ = act!(move_app(up.clone(), -1)),
                    "▲"
                }
                button {
                    r#type: "button",
                    class: "arrow-btn",
                    title: "Less important",
                    "aria-label": "Move {id} down",
                    disabled: b.i + 1 == b.n,
                    "data-t": "down:{id}",
                    onclick: move |_| _ = act!(move_app(down.clone(), 1)),
                    "▼"
                }
            }
            div { class: "grow",
                b { "{id}" }
                div { class: "dim small", "seen {ago(last, NOW.get())}" }
            }
            span { class: "kv", span { class: "num", "{b.running}" } " active" }
            span { class: "kv", span { class: "num", "{b.a.done}" } " closed" }
            span { class: "kv", span { class: "num", "{b.a.refused}" } " refused" }
            span { class: "kv", span { class: "num", "{b.a.failed}" } " failed" }
            span { class: "w-state",
                if is_solo {
                    Dot { tone: "blue", "solo" }
                } else if b.held {
                    Dot { tone: "orange", "paused" }
                } else if live() {
                    Dot { tone: "green", "connected" }
                } else {
                    Dot { tone: "grey", "idle" }
                }
            }
            span { class: "app-acts",
                button { r#type: "button", class: "link", "data-t": "pause:{id}",
                    onclick: move |_| _ = act!(pause_app(pause.clone(), !paused)),
                    if paused { "Resume" } else { "Pause" }
                }
                button { r#type: "button", class: "link", title: "Serve only this app", "data-t": "solo:{id}",
                    onclick: move |_| _ = act!(solo_app((!is_solo).then(|| solo.clone()))),
                    if is_solo { "End solo" } else { "Solo" }
                }
                if !live() {
                    button {
                        r#type: "button",
                        class: "link dim",
                        title: "Remove from the list (it comes back, last, when it calls again)",
                        "data-t": "forget:{id}",
                        onclick: move |_| _ = act!(forget_app(forget.clone())),
                        "Remove"
                    }
                }
            }
        }
        // A pipeline: its stages together, in the order they run. What aipro
        // holds as one set, and the reason none of it is swapped out mid-conversation.
        for se in b.pipelines.clone() {
            Pipeline { key: "{se.id}", se }
        }
        for l in b.alone.clone() {
            LeaseRow { key: "{l.id}", l }
        }
    }
}

fn blocks(
    apps: &BTreeMap<String, AppStat>,
    p: &Policy,
    leases: &[Lease],
    sessions: &[Session],
    reqs: &[aipro_contract::Req],
) -> Vec<Block> {
    let all = ordered(apps, &p.order);
    let n = all.len();
    all.into_iter()
        .enumerate()
        .map(|(i, a)| {
            let mine: Vec<Lease> = leases.iter().filter(|l| l.app == a.id).cloned().collect();
            let pipelines: Vec<Session> = sessions.iter().filter(|s| s.app == a.id).cloned().collect();
            let grouped = |l: &Lease| pipelines.iter().any(|s| s.leases.iter().any(|x| x.id == l.id));
            let alone = mine.iter().filter(|l| !grouped(l)).cloned().collect();
            let running = reqs.iter().filter(|r| r.app == a.id && is_live(r)).count();
            let solo = p.solo.as_deref() == Some(a.id.as_str());
            let paused = p.paused.contains(&a.id);
            Block {
                leased: !mine.is_empty() || running > 0,
                held: !solo && (p.solo.is_some() || paused),
                i,
                n,
                pipelines,
                alone,
                running,
                paused,
                solo,
                a,
            }
        })
        .collect()
}

#[component]
pub fn Apps() -> View {
    let (apps, policy, reqs) = (broker::part(|b| &b.apps), broker::part(|b| &b.policy), broker::part(|b| &b.reqs));
    let (leases, sessions) = (broker::part(|b| &b.leases), broker::part(|b| &b.sessions));
    let all = memo(move || {
        apps.with(|a| policy.with(|p| leases.with(|l| sessions.with(|s| reqs.with(|r| blocks(a, p, l, s, r))))))
    });
    rsx! {
        Page {
            title: "Apps",
            sub: "Every app that used aipro, most important first. Waiting apps take turns 2:1 down this list, so a busy app never shuts out the rest. When the GPU cannot hold every app's model, the higher app keeps its model and may stop a lower one to make room.",
            if let Some(solo) = policy.with(|p| p.solo.clone()) {
                div { class: "banner",
                    "👑 Only "
                    b { "{solo}" }
                    " is served — every other app waits."
                    button { r#type: "button", class: "link", "data-t": "solo-off", onclick: |_| _ = act!(solo_app(None)), "Serve everyone" }
                }
            }
            Group {
                if all.with(Vec::is_empty) {
                    Empty { "No app has asked for AI yet." }
                } else {
                    for id in all.with(|bs| ids(bs, |b| &b.a.id)) {
                        AppBlock { key: "{id}", b: all.with(|bs| by_id(bs, &id, |b| &b.a.id)) }
                    }
                }
            }
        }
    }
}

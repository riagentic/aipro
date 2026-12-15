//! Engines: model hosts. External runtimes aipro reuses and own engines it
//! supervises (state, where they live, what's loaded, start/stop, log).
use aio::ui::prelude::*;
use aipro_contract::Task;
use aipro_sched::engine::{EngineInfo, EngineState};

use super::cells::pool::{self, Ui};
use super::fmt::task_label;
use super::live::{by_id, ids};
use super::parts::{Dot, Group, Icon, Page, Tag};

fn tone(s: EngineState) -> &'static str {
    match s {
        EngineState::Missing | EngineState::Stopped => "grey",
        EngineState::Starting => "blue",
        EngineState::Ready => "green",
        EngineState::Error => "red",
    }
}

fn state(s: EngineState) -> &'static str {
    match s {
        EngineState::Missing => "missing",
        EngineState::Stopped => "stopped",
        EngineState::Starting => "starting",
        EngineState::Ready => "ready",
        EngineState::Error => "error",
    }
}

/// An own engine, its log folded under it. `unfolded` (the page's) keeps the
/// fold while a probe redraws the row.
#[component]
fn EngineRow(id: String, e: Option<EngineInfo>, busy: bool, models: usize, unfolded: Signal<Vec<String>>) -> View {
    let fold = id.clone();
    let open = memo(move || unfolded.with(|u| u.contains(&fold)));
    let Some(e) = e else { return rsx! {} };
    let (start, stop, flip) = (id.clone(), id.clone(), id.clone());
    rsx! {
        div { class: "row",
            button {
                r#type: "button",
                class: if open.get() { "disc open" } else { "disc" },
                "aria-label": "Log {id}",
                onclick: move |_| unfolded.update(|u| if let Some(i) = u.iter().position(|x| *x == flip) { u.remove(i); } else { u.push(flip.clone()) }),
                Icon { name: "chevron", size: 12 }
            }
            div { class: "grow ell",
                div {
                    b { "{e.name}" }
                    " "
                    if e.adopted {
                        Tag { "adopted" }
                    }
                }
                div { class: "dim small wrap", "{e.note}" }
            }
            span { class: "tags",
                for t in e.tasks.clone() {
                    Tag { key: "{t.as_str()}", {task_label(Some(Task::Cap(t)))} }
                }
            }
            span { class: "num dim small w-n", "{models} models" }
            span { class: "w-state",
                Dot { tone: tone(e.state), {state(e.state)} }
            }
            span { class: "w-act",
                if e.startable && matches!(e.state, EngineState::Stopped | EngineState::Error) {
                    button { r#type: "button", class: "link", disabled: busy, "data-t": "start:{id}",
                        onclick: move |_| _ = act!(set_engine(start.clone(), true)),
                        if busy { "…" } else { "Start" }
                    }
                }
                if matches!(e.state, EngineState::Ready | EngineState::Starting) {
                    button { r#type: "button", class: "link", disabled: busy, "data-t": "stop:{id}",
                        onclick: move |_| _ = act!(set_engine(stop.clone(), false)),
                        if busy { "…" } else { "Stop" }
                    }
                }
            }
        }
        if open.get() {
            div { class: "row sub logbox",
                div { class: "dim small mono", "{e.home}" }
                pre { class: "log", {if e.log.is_empty() { "no output yet".to_string() } else { e.log.join("\n") }} }
            }
        }
    }
}

#[component]
pub fn Engines() -> View {
    let (engines, runtimes) = (pool::part(|p| &p.engines), pool::part(|p| &p.runtimes));
    let (models, busy) = (pool::part(|p| &p.models), pool::part(|p| &p.busy));
    let unfolded = signal(Vec::<String>::new);
    let count = move |id: &str| models.with(|ms| ms.iter().filter(|m| m.runtime.as_str() == id).count());
    rsx! {
        Page { title: "Engines", sub: "Where models run. Own engines start on first use and stop on demand.",
            Group { title: "Own engines",
                for id in engines.with(|es| ids(es, |e| &e.id)) {
                    EngineRow {
                        key: "{id}",
                        e: engines.with(|es| by_id(es, &id, |e| &e.id)),
                        busy: busy.with(|b| b.contains(&id)),
                        models: count(&id),
                        unfolded,
                        id,
                    }
                }
            }
            Group {
                title: "Reused runtimes",
                aside: rsx! { span { class: "dim small", "used when running · never required" } },
                for r in runtimes.get() {
                    div { key: "{r.id}", class: "row",
                        div { class: "grow ell",
                            b { "{r.name}" }
                            div { class: "dim small mono ell", "{r.endpoint}" }
                        }
                        span { class: "num dim small w-n", "{count(&r.id)} models" }
                        span { class: "w-state",
                            Dot { tone: if r.up { "green" } else { "grey" }, if r.up { "running" } else { "off" } }
                        }
                        span { class: "w-act" }
                    }
                }
            }
        }
    }
}

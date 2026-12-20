//! Requests: every unit of work. Running ones with progress, the queue (move a
//! request to the front or back, or drop it), then history (closed · refused ·
//! failed · cancelled).
use aio::ui::prelude::*;
use aipro_contract::{Req, Status, Task};
use aipro_pick::taskdef::{group_of, task_id};

use super::cells::broker::{self, Ui};
use super::cells::pool;
use super::fmt::{ago, dur, round, span, task_label};
use super::live::{NOW, by_id, ids, is_live, recent, took};
use super::parts::{Dot, Empty, Group, Icon, Page, Progress, Seg, StatusPill};
use aipro_pick::models::label_of;

const FILTERS: &[(&str, &str)] =
    &[("all", "All"), ("live", "Active"), ("closed", "Closed"), ("refused", "Refused"), ("failed", "Failed")];

fn kept(f: &str, r: &Req) -> bool {
    match f {
        "live" => is_live(r),
        "closed" => r.status == Status::Done,
        "refused" => r.status == Status::Refused,
        "failed" => matches!(r.status, Status::Failed | Status::Cancelled),
        _ => true,
    }
}

/// A request's task as its id in a tag coloured by its group ("text.code", blue); its model and the
/// task's name on hover.
#[component]
pub fn TaskTag(task: Option<Task>, model: String) -> View {
    let (id, group) = task.map(task_id).map_or(("—", ""), |t| (t.as_str(), group_of(t)));
    let tip = format!("{} · {model}", task_label(task));
    rsx! { span { class: "tag task task-{group}", "data-t": "req-task", title: "{tip}", "{id}" } }
}

/// Speed: live → current + average · finished → average.
#[component]
fn Perf(rate: f64, avg: f64, unit: String, live: bool) -> View {
    if unit.is_empty() || (rate == 0.0 && avg == 0.0) {
        return rsx! { span { class: "w-perf" } };
    }
    let now = live && rate > 0.0;
    rsx! {
        span { class: "w-perf num",
            b { {if now { rate } else { avg }.to_string()} }
            span { class: "dim small", "{unit}" }
            if now && avg > 0.0 {
                div { class: "dim small", "avg {avg}" }
            }
        }
    }
}

#[component]
fn Btn(t: String, label: &'static str, icon: &'static str, onclick: EventHandler<MouseEvent>) -> View {
    rsx! {
        button { r#type: "button", class: "icon-btn", "data-t": "{t}", "aria-label": label, title: label,
            onclick: move |e| onclick.call(e),
            Icon { name: icon, size: 14 }
        }
    }
}

/// One request: its app, task and model, how far it is, how long it took.
/// Never its prompt or its answer.
#[component]
/// `compact` (Activity): no progress bar, and the model only on hovering its task; Requests shows
/// both.
pub fn ReqRow(r: Option<Req>, pos: Option<usize>, #[props(default)] compact: bool) -> View {
    let Some(r) = r else { return rsx! {} };
    let live = is_live(&r);
    let queued = r.status == Status::Queued;
    let (id, at) = (r.id.clone(), r.at);
    let step = [r.phase.as_str(), r.note.as_str()].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>();
    let done_pct = if r.pct >= 0.0 { format!(" · {}%", round(r.pct * 100.0)) } else { String::new() };
    let progress = format!("{}{done_pct}", step.join(" · "));
    // a note (why it failed, was refused…) shows whole, wrapped
    let note_class = if r.status == Status::Done { "small wrap dim" } else { "small wrap warn-t" };
    let models = pool::part(|p| &p.models);
    let model = if r.model.is_empty() { "—".to_string() } else { models.with(|m| label_of(&r.model, m)) };
    let r2 = r.clone();
    rsx! {
        div { class: if live { "row req is-live" } else { "row req" },
            if let Some(p) = pos {
                span { class: "num dim w-pos", "#{p}" }
            }
            // its model still loading: said so, in orange, until the run starts
            if r.status == Status::Active && r.phase == "load" {
                Dot { tone: "orange", "Loading" }
            } else {
                StatusPill { s: r.status }
            }
            div { class: "req-main",
                div { class: "req-top",
                    b { "{r.app}" }
                    TaskTag { task: r.task, model: model.clone() }
                    if !compact {
                        span { class: "mono dim ell", "{model}" }
                    }
                }
                if live {
                    div { class: "req-prog",
                        if !compact {
                            Progress { pct: r.pct }
                        }
                        span { class: "dim small ell", "{progress}" }
                    }
                } else if !r.note.is_empty() {
                    div { class: note_class, "{r.note}" }
                }
            }
            Perf { rate: r.rate, avg: r.avg, unit: r.unit.clone(), live }
            span { class: "num dim small w-dur", {dur(took(&r2, NOW.get()))} }
            span { class: "dim small w-ago", {ago(at, NOW.get())} }
            if queued {
                Btn { t: format!("next:{id}"), label: "Run next", icon: "up",
                    onclick: { let id = id.clone(); move |_| _ = act!(reorder(id.clone(), 1)) } }
                Btn { t: format!("later:{id}"), label: "Later", icon: "down",
                    onclick: { let id = id.clone(); move |_| _ = act!(reorder(id.clone(), -1)) } }
            }
            if live {
                Btn { t: format!("cancel:{id}"), label: if queued { "Drop" } else { "Cancel" }, icon: "x",
                    onclick: { let id = id.clone(); move |_| _ = act!(cancel(id.clone())) } }
            } else {
                span { class: "w-btn" }
            }
        }
    }
}

/// The queue in the order it starts: moved-up first, then oldest. Apps' turns
/// and order decide among the rest: this is the likely order.
fn by_turn(a: &Req, b: &Req) -> std::cmp::Ordering {
    b.boost.unwrap_or(0).cmp(&a.boost.unwrap_or(0)).then(a.at.cmp(&b.at))
}

#[component]
pub fn Requests() -> View {
    let f = signal(|| "all");
    let (reqs, max_wait) = (broker::part(|b| &b.reqs), broker::part(|b| &b.max_wait_ms));
    // (running, queue, past): the last 300 the filter keeps, newest first.
    let lists = memo(move || {
        let rows = reqs.with(|rs| recent(rs, 300, |r| kept(f.get(), r)));
        let (live, past): (Vec<Req>, Vec<Req>) = rows.into_iter().partition(is_live);
        let (mut queue, running): (Vec<Req>, Vec<Req>) = live.into_iter().partition(|r| r.status == Status::Queued);
        queue.sort_by(by_turn);
        (running, queue, past)
    });
    let sub = memo(move || {
        reqs.with(|rs| format!("{} active · {} kept", rs.iter().filter(|r| is_live(r)).count(), rs.len()))
    });
    rsx! {
        Page { title: "Requests", sub: sub.get(),
            actions: rsx! {
                Seg { label: "filter", value: f, options: FILTERS }
                button { r#type: "button", class: "btn", "data-t": "clear-done", onclick: |_| _ = act!(clear_done()), "Clear" }
            },
            if lists.with(|l| !l.0.is_empty()) {
                Group { title: "Running",
                    for id in lists.with(|l| ids(&l.0, |r| &r.id)) {
                        ReqRow { key: "{id}", r: lists.with(|l| by_id(&l.0, &id, |r| &r.id)) }
                    }
                }
            }
            if lists.with(|l| !l.1.is_empty()) {
                Group { title: "Queue",
                    aside: rsx! { span { class: "dim small", "dropped after {span(max_wait.get())} · limit in Settings" } },
                    for id in lists.with(|l| ids(&l.1, |r| &r.id)) {
                        ReqRow {
                            key: "{id}",
                            r: lists.with(|l| by_id(&l.1, &id, |r| &r.id)),
                            pos: lists.with(|l| l.1.iter().position(|r| r.id == id).map(|i| i + 1)),
                        }
                    }
                }
            }
            Group { title: lists.with(|l| (!l.0.is_empty() || !l.1.is_empty()).then(|| "History".to_string())),
                if lists.with(|l| l.2.is_empty()) {
                    Empty { "No requests here yet." }
                } else {
                    for id in lists.with(|l| ids(&l.2, |r| &r.id)) {
                        ReqRow { key: "{id}", r: lists.with(|l| by_id(&l.2, &id, |r| &r.id)) }
                    }
                }
            }
        }
    }
}

//! Settings: VRAM each GPU keeps free for the OS, monitors and other programs;
//! how long a request may queue; apps on other machines. Default models have
//! their own tab.
use aio::ui::prelude::*;
use aipro_runners::hw::{CTX_CHOICES, GB, Gpu, reserve_of};
use aipro_sched::remote::{bad_name, hash_key, hex};

use super::cells::{broker, pool, remote};
use super::fmt::{day, gb, gpu_name, round, span};
use super::live::{by_id, ids};
use super::parts::{Dot, Group, Page};
use super::rail::ctx_text;

const STEPS: [u64; 8] = [0, 1, 2, 4, 6, 8, 12, 16];
const WAITS: [u64; 4] = [3_600_000, 6 * 3_600_000, 12 * 3_600_000, 24 * 3_600_000];

/// A GPU's reserve, in whole GB as its select says it.
#[component]
fn Reserve(g: Option<Gpu>, gb_now: u64) -> View {
    use pool::Ui;
    let Some(g) = g else { return rsx! {} };
    let id = g.id.clone();
    rsx! {
        div { class: "row",
            div { class: "grow ell",
                b { {gpu_name(&g)} }
                div { class: "dim small mono", "{g.id} · {gb(g.total_b)}" }
            }
            if g.display {
                Dot { tone: "blue", "display" }
            } else {
                span { class: "dim small", "no display" }
            }
            select {
                "data-t": "reserve:{g.id}",
                "aria-label": "Keep free on {g.id}",
                value: "{gb_now}",
                onchange: move |e| {
                    if let Ok(n) = e.value().parse::<u64>() {
                        _ = act!(set_reserve(id.clone(), n * GB));
                    }
                },
                for n in STEPS.into_iter().filter(|n| n * GB < g.total_b) {
                    option { key: "{n}", value: "{n}", selected: n == gb_now, "{n} GB" }
                }
            }
        }
    }
}

/// How much a model remembers of one chat, in tokens.
#[component]
fn Context() -> View {
    use pool::Ui;
    let now = pool::part(|p| &p.context);
    rsx! {
        div { class: "row",
            span { class: "grow", "Longest context (tokens)" }
            select {
                "data-t": "context",
                "aria-label": "Longest context",
                value: "{now}",
                onchange: |e| {
                    if let Ok(v) = e.value().parse::<u64>() {
                        _ = act!(set_context(v));
                    }
                },
                for c in CTX_CHOICES {
                    option { key: "{c}", value: "{c}", selected: now.get() == c, {ctx_text(c)} }
                }
            }
        }
    }
}

#[component]
fn MaxWait() -> View {
    use broker::Ui;
    let ms = broker::part(|b| &b.max_wait_ms);
    rsx! {
        div { class: "row",
            span { class: "grow", "Longest wait in the queue" }
            select {
                "data-t": "max-wait",
                "aria-label": "Longest wait in the queue",
                value: "{ms}",
                onchange: |e| {
                    if let Ok(v) = e.value().parse::<u64>() {
                        _ = act!(set_max_wait(v));
                    }
                },
                for w in WAITS {
                    option { key: "{w}", value: "{w}", selected: ms.get() == w, {span(w)} }
                }
            }
        }
    }
}

#[component]
pub fn Settings() -> View {
    let (hw, reserves) = (pool::part(|p| &p.hw), pool::part(|p| &p.reserves));
    rsx! {
        Page { title: "Settings", sub: "aipro works out of the box. This is all there is to set.",
            Group { title: "GPU memory kept free", aside: rsx! { span { class: "dim small", "aipro never uses it" } },
                if hw.with(|h| h.gpus.is_empty()) {
                    div { class: "row dim", "No GPU found." }
                } else {
                    for id in hw.with(|h| ids(&h.gpus, |g| &g.id)) {
                        Reserve {
                            key: "{id}",
                            gb_now: hw.with(|h| reserves.with(|r| h.gpus.iter().find(|g| g.id == id).map_or(0, |g| round(reserve_of(g, r) as f64 / GB as f64) as u64))),
                            g: hw.with(|h| by_id(&h.gpus, &id, |g| &g.id)),
                        }
                    }
                }
            }
            Group { title: "Context size", aside: rsx! { span { class: "dim small", "larger needs more GPU memory; applies when a model next loads" } },
                Context {}
            }
            Group { title: "Queue", aside: rsx! { span { class: "dim small", "older requests are dropped" } },
                MaxWait {}
            }
            Remote {}
        }
    }
}

/// Apps on other machines: the door, and one key per app.
#[component]
fn Remote() -> View {
    use remote::Ui;
    let (allowed, running, note) =
        (remote::part(|r| &r.allowed), remote::part(|r| &r.running), remote::part(|r| &r.note));
    let (port, apps) = (remote::part(|r| &r.port), remote::part(|r| &r.apps));
    let (addresses, cert_dir) = (remote::part(|r| &r.addresses), remote::part(|r| &r.cert_dir));
    let name = signal(String::new);
    // The key made here, shown once: aipro keeps its hash only.
    let shown = signal(|| None::<(String, String)>);
    let url = memo(move || {
        let at = addresses.with(|a| a.first().cloned()).unwrap_or_else(|| "<this machine>".into());
        format!("https://{at}:{}", port.get())
    });
    let bad = memo(move || name.with(|n| if n.is_empty() { None } else { bad_name(n) }));
    let add = move |_| {
        let app = name.get();
        let key = hex(&aio::random_bytes::<32>());
        if act!(add_app(app.clone(), hash_key(&key))).is_some() {
            shown.set(Some((app, key)));
            name.set(String::new());
        }
    };
    rsx! {
        Group {
            title: "Apps on other machines",
            aside: rsx! {
                label { class: "small",
                    input { r#type: "checkbox", "data-t": "remote-allow", checked: allowed.get(),
                        onchange: move |e| _ = act!(allow(e.checked())) }
                    " Allow"
                }
            },
            div { class: "row",
                div { class: "grow ell",
                    if !allowed.get() {
                        span { class: "dim", "Off — only apps on this machine can use aipro." }
                    } else if running.get() {
                        Dot { tone: "green", "open" }
                        " "
                        span { class: "mono", "{url}" }
                    } else {
                        Dot { tone: "red", {note.with(|n| if n.is_empty() { "starting…".to_string() } else { n.clone() })} }
                    }
                }
                span { class: "dim small", "port" }
                input {
                    r#type: "number",
                    "data-t": "remote-port",
                    "aria-label": "Port for other machines",
                    class: "w-port",
                    value: "{port}",
                    onchange: move |e| {
                        if let Ok(p) = e.value().parse::<u16>() {
                            _ = act!(set_port(p));
                        }
                    },
                }
            }
            for a in apps.get() {
                div { key: "{a.app}", class: "row",
                    span { class: "mono grow ell", "{a.app}" }
                    span { class: "dim small", "key since {day(a.at)}" }
                    button { r#type: "button", class: "link", "data-t": "revoke:{a.app}", "aria-label": "Revoke {a.app}",
                        onclick: { let app = a.app.clone(); move |_| _ = act!(remove_app(app.clone())) },
                        "Revoke"
                    }
                }
            }
            div { class: "row",
                input {
                    r#type: "text",
                    "data-t": "remote-name",
                    "aria-label": "New remote app",
                    class: "grow",
                    placeholder: "app@machine — e.g. isay@laptop",
                    value: "{name}",
                    oninput: move |e| name.set(e.value()),
                }
                button {
                    r#type: "button",
                    class: "btn",
                    "data-t": "remote-add",
                    disabled: name.with(String::is_empty) || bad.with(Option::is_some),
                    title: bad.get().unwrap_or_default(),
                    onclick: add,
                    "New key"
                }
            }
            if let Some((app, key)) = shown.get() {
                div { class: "row secret",
                    div { class: "grow",
                        div { class: "small",
                            "Key for "
                            b { "{app}" }
                            " — copy it now; aipro will not show it again:"
                        }
                        div { class: "mono sel", "{key}" }
                        div { class: "dim small",
                            "In that app: "
                            span { class: "mono", "peer(\"{url}\", {{ token }}).cell(\"door\")" }
                            " · its certificate to trust: "
                            span { class: "mono", "{cert_dir}" }
                        }
                    }
                    button { r#type: "button", class: "link", "data-t": "remote-hide-key", onclick: move |_| shown.set(None), "Done" }
                }
            }
        }
    }
}

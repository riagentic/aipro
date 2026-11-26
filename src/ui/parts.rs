//! Shared UI pieces (aio's `src/ui/parts.tsx`): grouped lists, hairlines, quiet chrome.
use aio::ui::prelude::*;
use aipro_contract::{Mode, Quality, Status};
use aipro_pick::events::mode_label;

use aipro_runners::hw::{Gpu, Reserves, reserve_of};

use super::fmt::{gb, gpu_name, pct, pct_f, round};

fn icon_path(name: &str) -> &'static str {
    match name {
        "overview" => "M12 14l4-4M3.3 19a9 9 0 1 1 17.4 0",
        "requests" => "M22 12h-4l-3 9L9 3l-3 9H2",
        "tasks" => "M12 2 2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5",
        "defaults" => "M12 2l3 7h7l-5.5 4.5 2 7.5-6.5-4.5-6.5 4.5 2-7.5L2 9h7z",
        "models" => "M21 8l-9-5-9 5v8l9 5 9-5zM3 8l9 5 9-5M12 13v8",
        "engines" => {
            "M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2M6 5h12a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM9 9h6v6H9z"
        }
        "apps" => "M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z",
        "hardware" => "M2 13h20M5 5h14l3 8v5a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-5zM6 17h.01M10 17h.01",
        "settings" => "M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6",
        "x" => "M18 6 6 18M6 6l12 12",
        "up" => "m6 15 6-6 6 6",
        "down" => "m6 9 6 6 6-6",
        "chevron" => "m9 6 6 6-6 6",
        _ => "",
    }
}

#[component]
pub fn Icon(name: &'static str, #[props(default = 16)] size: u32) -> View {
    rsx! {
        svg {
            class: "icon",
            width: "{size}",
            height: "{size}",
            "viewBox": "0 0 24 24",
            fill: "none",
            stroke: "currentColor",
            "stroke-width": "1.75",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
            "aria-hidden": "true",
            path { d: icon_path(name) }
        }
    }
}

/// A page: its title, a line under it, actions on the right.
#[component]
pub fn Page(title: &'static str, #[props(default)] sub: Prop<String>, actions: Option<View>, children: View) -> View {
    rsx! {
        div { class: "pg",
            header { class: "pg-h",
                div {
                    h1 { "{title}" }
                    if !sub.get().is_empty() {
                        p { class: "pg-sub", "{sub}" }
                    }
                }
                {actions.map(|a| rsx! { div { class: "pg-act", {a} } })}
            }
            {children}
        }
    }
}

/// Inset grouped list with an optional header line.
#[component]
pub fn Group(title: Prop<Option<String>>, aside: Option<View>, #[props(default)] flush: bool, children: View) -> View {
    let has_aside = aside.is_some();
    rsx! {
        section { class: "grp",
            if title.get().is_some() || has_aside {
                header { class: "grp-h",
                    h2 { {title.get().unwrap_or_default()} }
                    {aside.clone()}
                }
            }
            div { class: if flush { "grp-b flush" } else { "grp-b" }, {children} }
        }
    }
}

#[component]
pub fn Empty(children: View) -> View {
    rsx! { div { class: "empty", {children} } }
}

fn status_look(s: Status) -> (&'static str, &'static str) {
    match s {
        Status::Queued => ("Queued", "grey"),
        Status::Active => ("Active", "blue"),
        Status::Done => ("Closed", "green"),
        Status::Failed => ("Failed", "red"),
        Status::Cancelled => ("Cancelled", "grey"),
        Status::Refused => ("Refused", "orange"),
    }
}

#[component]
pub fn StatusPill(s: Status) -> View {
    let (label, tone) = status_look(s);
    rsx! { span { class: "pill {tone}", i {} "{label}" } }
}

/// A coloured dot and its words.
#[component]
pub fn Dot(tone: Prop<&'static str>, children: View) -> View {
    rsx! { span { class: format!("pill {}", tone.get()), i {} {children} } }
}

/// Where a model runs: GPU (all in VRAM) · HYBRID (GPUs + RAM) · RAM.
#[component]
pub fn ModeTag(mode: Option<Mode>, ram_b: Option<u64>) -> View {
    let Some(mode) = mode else { return rsx! {} };
    let tip = match mode {
        Mode::Vram => "every layer on the GPUs — full speed".to_string(),
        Mode::Hybrid => format!("GPUs + {} in RAM — slower", gb(ram_b.unwrap_or(0))),
        Mode::Ram => "no GPU — slowest".to_string(),
    };
    rsx! { span { class: "tag mode-{mode.as_str()}", title: tip, {mode_label(mode)} } }
}

#[component]
pub fn Tag(#[props(default)] tone: &'static str, children: View) -> View {
    rsx! { span { class: "tag {tone}", {children} } }
}

/// Thin progress bar; pct < 0 = indeterminate.
#[component]
pub fn Progress(pct: Prop<f64>) -> View {
    rsx! {
        div {
            class: if pct.get() < 0.0 { "prog ind" } else { "prog" },
            role: "progressbar",
            "aria-valuenow": (pct.get() >= 0.0).then(|| round(pct.get() * 100.0).to_string()),
            div {
                style: if pct.get() < 0.0 {
                    "width: 30%".to_string()
                } else {
                    format!("width: {}%", round(pct.get().min(1.0) * 100.0))
                },
            }
        }
    }
}

/// Usage meter: label left, value right, bar below; warms at 70%, hot at 90%.
/// `reserve`: the slice aipro keeps free for the OS (hatched, at the end).
#[component]
pub fn Meter(label: String, value: f64, max: f64, note: Option<String>, #[props(default)] reserve: u64) -> View {
    let v = pct_f(value, max);
    let r = if reserve > 0 && max > 0.0 { pct(reserve, max as u64) } else { 0 };
    let note = note.unwrap_or_else(|| format!("{v}%"));
    rsx! {
        div { class: "meter",
            div { class: "meter-h",
                span { "{label}" }
                span { class: "num dim", "{note}" }
            }
            div { class: "meter-t",
                div { class: heat(v), style: "width: {v}%" }
                if r > 0 {
                    div { class: "rsv", style: "width: {r}%", title: "kept free for the OS and monitors" }
                }
            }
        }
    }
}

/// A GPU's memory, the slice kept free hatched.
#[component]
pub fn GpuMeter(g: Option<Gpu>, reserves: Reserves, #[props(default = "")] label: &'static str) -> View {
    let Some(g) = g else { return rsx! {} };
    let label = if label.is_empty() { gpu_name(&g) } else { label.to_string() };
    rsx! {
        Meter {
            label,
            value: g.used_b as f64,
            max: g.total_b as f64,
            reserve: reserve_of(&g, &reserves),
            note: format!("{} of {}", gb(g.used_b), gb(g.total_b)),
        }
    }
}

/// A meter bar's class at `v` percent.
pub fn heat(v: u64) -> &'static str {
    if v >= 90 {
        "hot"
    } else if v >= 70 {
        "warm"
    } else {
        ""
    }
}

/// A segmented control: one button per option, `{label}-{value}` its handle.
#[component]
pub fn Seg(label: &'static str, value: Signal<&'static str>, options: &'static [(&'static str, &'static str)]) -> View {
    rsx! {
        div { class: "seg", role: "group", "aria-label": label,
            for (v, text) in options.iter().copied() {
                button {
                    key: "{v}",
                    r#type: "button",
                    "data-t": "{label}-{v}",
                    class: if value.get() == v { "on" } else { "" },
                    onclick: move |_| value.set(v),
                    "{text}"
                }
            }
        }
    }
}

/// Quality tier: three bars, filled up to the tier.
#[component]
pub fn Tier(q: Quality, #[props(default)] max: bool) -> View {
    let q = q.as_str();
    rsx! {
        span {
            class: "tier t-{q}",
            title: if max { format!("best quality reachable here: {q}") } else { format!("quality: {q}") },
            i {}
            i {}
            i {}
            span { class: "small", if max { "max {q}" } else { "{q}" } }
        }
    }
}

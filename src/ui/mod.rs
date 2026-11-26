//! The panel (aio's `src/App.tsx`): a sidebar of tabs, one page each, and the
//! busy icon. It shows metadata only, never a prompt or a response.
pub mod cells;
pub mod fmt;
pub mod live;
pub mod parts;

mod apps;
mod defaults;
mod engines;
mod hardware;
mod models;
mod overview;
mod requests;
mod settings;
mod tasks;

use std::time::Duration;

use aio::ui::prelude::*;
use aio_shell::desktop::{self, Icon};
use aipro_pick::glow::{Glow, IconChange, glow_change, glow_of};

use cells::{broker, pool};
use fmt::pct;
use live::{NOW, apps_live, epoch_ms, is_live, now_text};
use parts::{Dot, heat};

aio::router!();

aio::routes! {
    pub enum Tab {
        Overview = "/",
        Requests = "/requests",
        Tasks = "/tasks",
        Defaults = "/defaults",
        Models = "/models",
        Engines = "/engines",
        Apps = "/apps",
        Hardware = "/hardware",
        Settings = "/settings",
    }
}

/// What a tab's badge counts.
#[derive(Clone, Copy, PartialEq)]
enum Badge {
    None,
    Live,
    Loaded,
    Apps,
}

/// (path, label, icon, badge), in the sidebar's order.
const TABS: [(&str, &str, &str, Badge); 9] = [
    ("/", "Overview", "overview", Badge::None),
    ("/requests", "Requests", "requests", Badge::Live),
    ("/tasks", "Tasks", "tasks", Badge::None),
    ("/defaults", "Default Models", "defaults", Badge::None),
    ("/models", "Models", "models", Badge::Loaded),
    ("/engines", "Engines", "engines", Badge::None),
    ("/apps", "Apps", "apps", Badge::Apps),
    ("/hardware", "Hardware", "hardware", Badge::None),
    ("/settings", "Settings", "settings", Badge::None),
];

/// The busy icon's frames (assets/busy): a light running round the icon's edge.
const BUSY: [&[u8]; 16] = [
    include_bytes!("../../assets/busy/00.png"),
    include_bytes!("../../assets/busy/01.png"),
    include_bytes!("../../assets/busy/02.png"),
    include_bytes!("../../assets/busy/03.png"),
    include_bytes!("../../assets/busy/04.png"),
    include_bytes!("../../assets/busy/05.png"),
    include_bytes!("../../assets/busy/06.png"),
    include_bytes!("../../assets/busy/07.png"),
    include_bytes!("../../assets/busy/08.png"),
    include_bytes!("../../assets/busy/09.png"),
    include_bytes!("../../assets/busy/10.png"),
    include_bytes!("../../assets/busy/11.png"),
    include_bytes!("../../assets/busy/12.png"),
    include_bytes!("../../assets/busy/13.png"),
    include_bytes!("../../assets/busy/14.png"),
    include_bytes!("../../assets/busy/15.png"),
];

/// Show an icon change: the frames on or off (`Some(vec![])`: the app's own
/// icon), the tooltip.
fn show(c: &IconChange) {
    let frames: &[&[u8]] = if c.window.as_ref().is_some_and(|f| !f.is_empty()) { &BUSY } else { &[] };
    for (which, asked) in [(Icon::Window, &c.window), (Icon::Tray, &c.tray)] {
        if asked.is_some()
            && let Err(e) = desktop::icon(which, frames, c.fps)
        {
            aio::warn!("busy icon: {e}");
        }
    }
    if let Some(tip) = &c.tooltip {
        desktop::tooltip(tip);
    }
}

#[component]
pub fn App() -> View {
    pool::use_live();
    broker::use_live();
    cells::remote::use_live();
    desktop::use_asks(go); // the tray's items: their routes
    // The clock, once a second while the window shows.
    task(|| async {
        loop {
            aio::ui::clock::sleep(Duration::from_secs(1)).await;
            NOW.set(epoch_ms());
        }
    });
    // The busy icon and the tray's tooltip follow what runs and what is in memory
    // (aio's broker sent them with appIcon on each write; the window shows them, so
    // the panel follows the same fields: one place, whichever cell changes them).
    let (reqs, models) = (broker::part(|b| &b.reqs), pool::part(|p| &p.models));
    let glow = signal(|| None::<Glow>);
    effect(move || {
        let next = reqs.with(|r| models.with(|m| glow_of(r, m)));
        if let Some(c) = glow_change(glow.get_untracked().as_ref(), &next) {
            show(&c);
            glow.set(Some(next));
        }
    });
    let tab = memo(|| Tab::parse(&here().path));
    let tokens = aio::kit::theme::tokens_css(aio::hue!(), false);
    rsx! {
        style { {aio::use_css!(aio::ui::scheme(), &tokens; "assets/style.css")} }
        div { class: "shell",
            Sidebar {}
            main { class: "main",
                match tab.get() {
                    Some(Tab::Overview) => overview::Overview {},
                    Some(Tab::Requests) => requests::Requests {},
                    Some(Tab::Tasks) => tasks::Tasks {},
                    Some(Tab::Defaults) => defaults::Defaults {},
                    Some(Tab::Models) => models::Models {},
                    Some(Tab::Engines) => engines::Engines {},
                    Some(Tab::Apps) => apps::Apps {},
                    Some(Tab::Hardware) => hardware::Hardware {},
                    Some(Tab::Settings) => settings::Settings {},
                    None => {}
                }
            }
        }
    }
}

#[component]
fn TabLink(path: &'static str, label: &'static str, icon: &'static str, badge: Badge) -> View {
    let (reqs, models) = (broker::part(|b| &b.reqs), pool::part(|p| &p.models));
    let (apps, leases) = (broker::part(|b| &b.apps), broker::part(|b| &b.leases));
    let n = memo(move || match badge {
        Badge::None => 0,
        Badge::Live => reqs.with(|r| r.iter().filter(|r| is_live(r)).count()),
        Badge::Loaded => models.with(|m| m.iter().filter(|m| m.loaded).count()),
        Badge::Apps => apps.with(|a| leases.with(|l| apps_live(a, l, NOW.get()))),
    });
    rsx! {
        Link { to: path, exact: true, class: "tab", "data-t": "tab-{label.to_lowercase()}",
            parts::Icon { name: icon }
            span { class: "grow", "{label}" }
            if n.get() > 0 {
                span { class: "badge num", "{n}" }
            }
        }
    }
}

#[component]
fn Sidebar() -> View {
    let (hw, reqs) = (pool::part(|p| &p.hw), broker::part(|b| &b.reqs));
    let (models, load_ms) = (pool::part(|p| &p.models), broker::part(|b| &b.load_ms));
    let p = memo(move || hw.with(|h| pct(aipro_runners::hw::vram_used(h), aipro_runners::hw::vram_total(h))));
    let active = memo(move || reqs.with(|r| r.iter().filter(|r| is_live(r)).count()));
    let now = memo(move || models.with(|m| reqs.with(|r| load_ms.with(|l| now_text(m, r, l, NOW.get())))));
    rsx! {
        nav { class: "side", "aria-label": "Tabs",
            div { class: "brand",
                svg { class: "logo", "viewBox": "0 0 512 512", "aria-hidden": "true",
                    defs {
                        linearGradient { id: "logo-bg", x1: "0", y1: "0", x2: "1", y2: "1",
                            stop { offset: "0", "stop-color": "#3b82ff" }
                            stop { offset: "1", "stop-color": "#5b3df5" }
                        }
                    }
                    rect { x: "16", y: "16", width: "480", height: "480", rx: "112", fill: "url(#logo-bg)" }
                    g {
                        transform: "translate(20 0)",
                        fill: "#fff",
                        stroke: "#fff",
                        "stroke-width": "8",
                        "stroke-linejoin": "round",
                        "fill-rule": "evenodd",
                        path { d: "M96 376 164 136H216L284 376H232L220.1 334H159.9L148 376ZM172.4 290H207.6L190 228Z" }
                        rect { x: "324", y: "136", width: "52", height: "240" }
                    }
                }
                "aipro"
            }
            for (path, label, icon, badge) in TABS {
                TabLink { key: "{path}", path, label, icon, badge }
            }
            div { class: "side-foot",
                div { class: "meter-t mini",
                    div { class: heat(p.get()), style: "width: {p}%" }
                }
                div { class: "dim small", "VRAM {p}% · {active} active" }
                div { class: "side-now small", "data-t": "side-now", title: now.with(|n| n.0.clone()),
                    Dot { tone: now.with(|n| n.1), {now.with(|n| n.0.clone())} }
                }
            }
        }
    }
}

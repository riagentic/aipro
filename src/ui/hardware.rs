//! Hardware: what aipro runs on.
use aio::ui::prelude::*;
use aipro_runners::hw::{Gpu, Reserves};

use super::cells::pool;
use super::fmt::{gb, gpu_name};
use super::live::{by_id, ids};
use super::parts::{GpuMeter, Group, Meter, Page};

#[component]
fn GpuRow(g: Option<Gpu>, reserves: Reserves) -> View {
    let Some(g) = g else { return rsx! {} };
    let util = g.util;
    rsx! {
        div { class: "row",
            div { class: "w-name",
                b { {gpu_name(&g)} }
                div { class: "dim small mono", "{g.id}" }
            }
            div { class: "grow meters-row",
                GpuMeter { label: "Memory", g, reserves }
                Meter { label: "Load", value: util, max: 100.0 }
            }
        }
    }
}

#[component]
pub fn Hardware() -> View {
    let (hw, reserves) = (pool::part(|p| &p.hw), pool::part(|p| &p.reserves));
    rsx! {
        Page { title: "Hardware", sub: hw.with(|h| format!("{} · {} threads", h.cpu, h.cores)),
            Group { title: "GPUs",
                aside: hw.with(|h| {
                    // a choice, and the monitor's card is not the only one
                    (h.gpus.len() > 1 && h.gpus.iter().any(|g| g.display) && h.gpus.iter().any(|g| !g.display))
                        .then(|| {
                        rsx! { span { class: "dim small", "models load on a card without a monitor first" } }
                    })
                }),
                if hw.with(|h| h.gpus.is_empty()) {
                    div { class: "row dim", "No GPU found — models run on the CPU." }
                } else {
                    for id in hw.with(|h| ids(&h.gpus, |g| &g.id)) {
                        GpuRow { key: "{id}", g: hw.with(|h| by_id(&h.gpus, &id, |g| &g.id)), reserves: reserves.get() }
                    }
                }
            }
            Group { title: "System",
                div { class: "row",
                    div { class: "w-name", b { "Memory" } }
                    div { class: "grow",
                        Meter {
                            label: "RAM",
                            value: hw.with(|h| h.ram_used_b) as f64,
                            max: hw.with(|h| h.ram_total_b) as f64,
                            note: hw.with(|h| format!("{} of {}", gb(h.ram_used_b), gb(h.ram_total_b))),
                        }
                    }
                }
                div { class: "row",
                    div { class: "w-name", b { "CPU" } }
                    div { class: "grow",
                        Meter { label: "Load", value: hw.with(|h| h.cpu_load), max: 100.0 }
                    }
                }
            }
        }
    }
}

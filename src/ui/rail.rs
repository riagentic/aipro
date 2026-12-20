//! The right bar: the machine live, on every tab. Generation and prefill speed, CPU, RAM, and per
//! GPU its load and a map of its memory by holder: numbers, sparklines and bars.
use aio::ui::prelude::*;
use aipro_contract::Req;
use aipro_runners::hw::{Gpu, Holder, Hw, Reserves, Who, reserve_of, vram_total, vram_used};

use super::cells::{broker, pool};
use super::fmt::{fixed, gb, pct};
use std::collections::BTreeMap;

use aipro_pick::events::place_text;
use aipro_pick::glow::short_name;
use aipro_pick::models::{Model, Phase, RuntimeId};

use super::fmt::{ago, dur};
use super::live::{NOW, by_id, holders, ids, in_memory, is_running, last_used};
use super::parts::{ModeTag, heat};

/// Samples kept: 4 minutes at the pool's 2 s probe.
pub const KEEP: usize = 120;

/// One moment: CPU %, each GPU's load %, and the tok/s being generated (`tok`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Sample {
    pub cpu: f64,
    pub gpus: Vec<f64>,
    pub tok: f64,
}

/// The bar's history, oldest first.
pub static HIST: Global<Vec<Sample>> = Global::new(Vec::new);

/// `hist` with `s` added, the oldest gone past [`KEEP`].
pub fn pushed(mut hist: Vec<Sample>, s: Sample) -> Vec<Sample> {
    hist.push(s);
    let over = hist.len().saturating_sub(KEEP);
    hist.drain(..over);
    hist
}

/// The tokens per second being written now: every running text request's speed.
pub fn gen_rate(reqs: &[Req]) -> f64 {
    reqs.iter().filter(|r| is_running(r) && r.unit == "tok/s").map(|r| r.rate).sum()
}

/// The mean writing speed of the last `n` finished text requests (each its own average).
pub fn gen_avg(reqs: &[Req], n: usize) -> Option<f64> {
    let v: Vec<f64> =
        reqs.iter().rev().filter(|r| r.end > 0 && r.unit == "tok/s" && r.avg > 0.0).map(|r| r.avg).take(n).collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// The newest request's prompt reading speed, and the mean of the last `n` that have one.
pub fn prefill(reqs: &[Req], n: usize) -> Option<(f64, f64)> {
    let v: Vec<f64> = reqs.iter().rev().filter_map(|r| r.prefill).take(n).collect();
    Some((*v.first()?, v.iter().sum::<f64>() / v.len() as f64))
}

/// One model's numbers from its requests: mean writing speed and prompt reading speed of its
/// last `n` that have one, and how many it has finished.
pub fn model_stats(reqs: &[Req], id: &str, n: usize) -> (Option<f64>, Option<f64>, usize) {
    let mine = || reqs.iter().rev().filter(move |r| r.model == id);
    let mean = |v: Vec<f64>| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let speed = mean(mine().filter(|r| r.end > 0 && r.unit == "tok/s" && r.avg > 0.0).map(|r| r.avg).take(n).collect());
    let pre = mean(mine().filter_map(|r| r.prefill).take(n).collect());
    (speed, pre, mine().filter(|r| r.end > 0).count())
}

/// A running text request still reading its prompt: no token yet.
pub fn reading(reqs: &[Req]) -> bool {
    reqs.iter().any(|r| is_running(r) && r.unit.is_empty() && r.phase == "run")
}

/// A sparkline's path over a 100×30 box, scaled to `max` (at least the largest value).
pub fn spark(vals: &[f64], max: f64) -> String {
    let top = vals.iter().copied().fold(max, f64::max).max(f64::EPSILON);
    let w = (KEEP - 1) as f64;
    let x0 = w - vals.len().saturating_sub(1) as f64; // the newest at the right edge
    let pts: Vec<String> =
        vals.iter().enumerate().map(|(i, v)| format!("{:.1},{:.1}", x0 + i as f64, 30.0 - v / top * 30.0)).collect();
    if pts.is_empty() { String::new() } else { format!("M{}", pts.join("L")) }
}

/// One slice of a GPU's memory: who, how much, its tone.
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    /// Its name, and whose it is (aipro, Ollama, another app, the system).
    pub label: String,
    pub b: u64,
    pub tone: &'static str,
}

fn who(w: Who) -> &'static str {
    match w {
        Who::Aipro => "aipro",
        Who::Ollama => "Ollama",
        Who::App => "other app",
        Who::Desktop => "system",
    }
}

fn tone(w: Who) -> &'static str {
    match w {
        Who::Aipro => "aipro",
        Who::Ollama => "ollama",
        Who::App => "app",
        Who::Desktop => "desk",
    }
}

/// A GPU's memory, largest holder first: each process, the rest the desktop's, then the slice kept
/// free for the OS (`reserve`), then what is free.
pub fn slices(g: &Gpu, hs: &[Holder], reserves: &Reserves) -> Vec<Slice> {
    let mut v: Vec<Slice> = g
        .procs
        .iter()
        .flatten()
        .map(|p| {
            let h = hs.iter().find(|h| h.pid == p.pid);
            let label = h.map_or_else(
                || format!("{} · other app", p.cmd.rsplit('/').next().unwrap_or("")),
                |h| format!("{} · {}", h.label, who(h.who)),
            );
            Slice { label, b: p.used_b, tone: h.map_or("app", |h| tone(h.who)) }
        })
        .collect();
    let rest = g.used_b.saturating_sub(v.iter().map(|s| s.b).sum());
    if rest > 64 << 20 {
        v.push(Slice { label: "Desktop & display".into(), b: rest, tone: "desk" });
    }
    v.sort_by_key(|s| std::cmp::Reverse(s.b));
    let free = g.total_b.saturating_sub(g.used_b);
    let rsv = reserve_of(g, reserves).min(free);
    if rsv > 0 {
        v.push(Slice { label: "Kept free".into(), b: rsv, tone: "rsv" });
    }
    v.push(Slice { label: "Free".into(), b: free - rsv, tone: "free" });
    v
}

/// A model in memory's state, as a word and its tone.
pub fn state(m: &Model, reqs: &[Req]) -> (&'static str, &'static str) {
    match m.phase {
        Some(Phase::Loading) => ("LOADING", "orange"),
        Some(Phase::Unloading) => ("UNLOADING", "grey"),
        None if reqs.iter().any(|r| is_running(r) && r.model == m.id) => ("PROCESSING", "blue"),
        None => ("IDLE", "green"),
    }
}

/// What a model in memory does, in words: how long it has loaded (of its usual), how many it
/// serves, when it was last used.
fn doing(m: &Model, reqs: &[Req], load_ms: &BTreeMap<String, u64>, now: u64) -> String {
    let serving = reqs.iter().filter(|r| is_running(r) && r.model == m.id).count();
    match m.phase {
        Some(Phase::Loading) => {
            let eta =
                load_ms.get(&m.id).copied().filter(|&e| e > 0).map_or(String::new(), |e| format!(" of ~{}", dur(e)));
            format!("{}{eta}", dur(now.saturating_sub(m.since.unwrap_or(now))))
        }
        Some(Phase::Unloading) => String::new(),
        None if serving > 0 => format!("{serving} running"),
        None => match last_used(reqs, &m.id, now) {
            0 => String::new(),
            at => format!("used {}", ago(at, now)),
        },
    }
}

/// A context size as people say it: 262144 → "256K", 1048576 → "1M".
pub fn ctx_text(tokens: u64) -> String {
    match tokens {
        t if t >= 1 << 20 && t % (1 << 20) == 0 => format!("{}M", t >> 20),
        t if t >= 1024 => format!("{}K", t / 1024),
        t => t.to_string(),
    }
}

/// One label and its value on a line.
#[component]
fn Line(k: &'static str, v: String, #[props(default = "")] tip: &'static str) -> View {
    rsx! { div { class: "rail-h small", title: tip, span { class: "dim", "{k}" } span { class: "num ell", "{v}" } } }
}

/// The engine that runs `m`: its own word for it, else its runtime's name.
pub fn runtime_of(m: &Model) -> String {
    m.engine.clone().unwrap_or_else(|| {
        match m.runtime {
            RuntimeId::Ollama => "Ollama",
            RuntimeId::Lmstudio => "LM Studio",
            RuntimeId::Llamacpp | RuntimeId::Llama => "llama.cpp",
            RuntimeId::Whisper => "whisper.cpp",
            r => r.as_str(),
        }
        .to_owned()
    })
}

/// The card name's tooltip: the file that runs, when not the one its id names, then the id.
pub fn name_tip(m: &Model) -> String {
    match &m.runs {
        Some(r) => format!("{}\nasked for as {}", r.rsplit('/').next().unwrap_or(r), m.id),
        None => m.id.clone(),
    }
}

/// One model in memory, its own card: state, then a metric a line.
#[component]
fn ModelCard(m: Option<Model>) -> View {
    let (reqs, load_ms) = (broker::part(|b| &b.reqs), broker::part(|b| &b.load_ms));
    let id = m.as_ref().map_or(String::new(), |m| m.id.clone()); // a keyed row: its id never changes
    let id2 = id.clone();
    let stats = memo(move || reqs.with(|r| model_stats(r, &id, 10)));
    let running = memo(move || reqs.with(|r| r.iter().filter(|r| is_running(r) && r.model == id2).count()));
    let Some(m) = m else { return rsx! {} };
    let rate = |v: Option<f64>| v.map_or("—".into(), |v| format!("{} tok/s", fixed(v, 0)));
    let on = place_text(&Model { mode: None, ram_b: None, ..m.clone() });
    let (m2, m3) = (m.clone(), m.clone());
    rsx! {
        section { class: "rail-card", "data-t": "rail-model",
            div { class: "rail-h",
                span { class: "mono ell", title: name_tip(&m), {short_name(&m.name)} }
                {
                    let (word, tone) = reqs.with(|r| state(&m2, r));
                    rsx! { span { class: "pill {tone}", i {} "{word}" } }
                }
            }
            div { class: "rail-h small",
                span { class: "dim", "Runs on" }
                span { class: "ell", ModeTag { mode: m.mode, ram_b: m.ram_b } " {on}" }
            }
            Line { k: "Runtime", v: runtime_of(&m), tip: "The engine that runs it" }
            div { "data-t": "rail-ctx",
                Line { k: "Context", v: m.ctx.map_or("—".into(), ctx_text), tip: "The most tokens one request may hold" }
            }
            Line { k: "VRAM", v: gb(m.vram_b) }
            Line { k: "RAM", v: gb(m.ram_b.unwrap_or(0)) }
            Line { k: "Speed", v: rate(stats.get().0), tip: "Mean writing speed of its last 10 replies" }
            Line { k: "Prefill", v: rate(stats.get().1), tip: "Mean prompt reading speed of its last 10 requests" }
            Line { k: "Requests", v: format!("{} running · {} done", running.get(), stats.get().2) }
            Line { k: "Activity", v: reqs.with(|r| load_ms.with(|l| doing(&m3, r, l, NOW.get()))) }
        }
    }
}

#[component]
fn Spark(path: Prop<String>, #[props(default = "")] tone: &'static str) -> View {
    rsx! {
        svg { class: "spark {tone}", "viewBox": "0 0 {KEEP - 1} 30", "preserveAspectRatio": "none", "aria-hidden": "true",
            path { d: path.get(), "vector-effect": "non-scaling-stroke" }
        }
    }
}

/// A card's title and name: ("GPU 0 🖥️", "RTX PRO 4000"): nvidia-smi's number and the monitor's
/// mark, then the name without the vendor. Another vendor's numbers are not nvidia-smi's: its name
/// is the title.
pub fn card_label(g: &Gpu) -> (String, String) {
    let screen = if g.display { " 🖥️" } else { "" };
    match g.id.strip_prefix("nvidia:") {
        Some(n) => (format!("GPU {n}{screen}"), g.name.trim_start_matches("NVIDIA ").to_string()),
        None => (format!("{}{screen}", g.name), String::new()),
    }
}

/// One GPU, live: its load, a sparkline of it, and its memory by holder.
#[component]
fn GpuCard(id: String, i: usize) -> View {
    let (hw, models, reserves) = (pool::part(|p| &p.hw), pool::part(|p| &p.models), pool::part(|p| &p.reserves));
    let line = memo(move || {
        HIST.with(|h| spark(&h.iter().map(|s| s.gpus.get(i).copied().unwrap_or(0.0)).collect::<Vec<_>>(), 100.0))
    });
    let g = memo(move || hw.with(|h| h.gpus.iter().find(|x| x.id == id).cloned()));
    let map = memo(move || {
        let hs = hw.with(|h| models.with(|m| holders(h, m)));
        g.with(|g| g.as_ref().map(|g| reserves.with(|r| slices(g, &hs, r)))).unwrap_or_default()
    });
    let name = memo(move || g.with(|g| g.as_ref().map(card_label).unwrap_or_default()));
    let total = memo(move || g.with(|g| g.as_ref().map_or(0, |g| g.total_b)));
    rsx! {
        section { class: "rail-card", "data-t": "rail-gpu-{i}",
            div { class: "rail-h", span { class: "ell", {name.get().0} } }
            if !name.with(|n| n.1.is_empty()) {
                div { class: "rail-h small", span { class: "ell", title: name.get().1, {name.get().1} } }
            }
            Line { k: "Utilization", v: g.with(|g| format!("{:.0}%", g.as_ref().map_or(0.0, |g| g.util))) }
            Spark { path: line.get(), tone: "gpu" }
            div { class: "vmap", role: "img", "aria-label": "GPU memory by holder",
                for (k, s) in map.get().into_iter().enumerate() {
                    div { key: "{k}", class: "vs {s.tone}", style: "width: {pct(s.b, total.get())}%", title: "{s.label} · {gb(s.b)}" }
                }
            }
            div { class: "vlegend",
                for (k, s) in map.get().into_iter().filter(|s| s.tone != "free" && s.tone != "rsv").enumerate() {
                    div { key: "{k}", class: "vl",
                        i { class: "vs {s.tone}" }
                        span { class: "ell grow", title: "{s.label}", "{s.label}" }
                        span { class: "num dim", {gb(s.b)} }
                    }
                }
                div { class: "vl dim",
                    span { class: "grow", "Used" }
                    span { class: "num", {g.with(|g| g.as_ref().map_or(String::new(), |g| format!("{} of {}", if g.used_b == 0 { "0 GB".into() } else { gb(g.used_b) }, gb(g.total_b))))} }
                }
            }
        }
    }
}

#[component]
pub fn Rail() -> View {
    let (hw, reqs, models) = (pool::part(|p| &p.hw), broker::part(|b| &b.reqs), pool::part(|p| &p.models));
    let mem = memo(move || models.with(|m| in_memory(m).cloned().collect::<Vec<_>>()));
    // One sample per probe (the hardware changes every 2 s); the requests read as they are then.
    effect(move || {
        let h: Hw = hw.get();
        let tok = reqs.with_untracked(|r| gen_rate(r));
        let s = Sample { cpu: h.cpu_load, gpus: h.gpus.iter().map(|g| g.util).collect(), tok };
        let next = pushed(HIST.get_untracked(), s);
        HIST.set(next);
    });
    let tok = memo(move || reqs.with(|r| gen_rate(r)));
    let pre = memo(move || reqs.with(|r| prefill(r, 10)));
    let busy = memo(move || reqs.with(|r| reading(r)));
    let gen_line = memo(move || HIST.with(|h| spark(&h.iter().map(|s| s.tok).collect::<Vec<_>>(), 50.0)));
    let cpu_line = memo(move || HIST.with(|h| spark(&h.iter().map(|s| s.cpu).collect::<Vec<_>>(), 100.0)));
    let ram = memo(move || hw.with(|h| pct(h.ram_used_b, h.ram_total_b)));
    let vram = memo(move || hw.with(|h| pct(vram_used(h), vram_total(h))));
    rsx! {
        aside { class: "rail", "aria-label": "Live metrics",
            section { class: "rail-card", "data-t": "rail-gen",
                div { class: "rail-h",
                    span { title: "Mean writing speed of the last 20 finished replies", "Average" }
                    span { class: "num big", "data-t": "rail-gen-avg",
                        {reqs.with(|r| gen_avg(r, 20)).map_or("—".into(), |a| format!("{} tok/s", fixed(a, 0)))}
                    }
                }
                div { class: "rail-h small",
                    span { class: "dim", "Now" }
                    span { class: "num", "data-t": "rail-gen-rate", {format!("{} tok/s", fixed(tok.get(), 0))} }
                }
                Spark { path: gen_line.get(), tone: "gen" }
                div { class: "rail-h small",
                    span { class: "dim", if busy.get() { "Prefill · reading the prompt…" } else { "Prefill" } }
                    span { class: "num", "data-t": "rail-prefill",
                        {pre.get().map_or("—".into(), |(last, avg)| format!("{} tok/s · avg {}", fixed(last, 0), fixed(avg, 0)))}
                    }
                }
            }
            section { class: "rail-card", "data-t": "rail-cpu",
                div { class: "rail-h",
                    span { "CPU" }
                    span { class: "num", {hw.with(|h| format!("{:.0}%", h.cpu_load))} }
                }
                Spark { path: cpu_line.get(), tone: "cpu" }
                div { class: "rail-h small",
                    span { class: "dim", "RAM" }
                    span { class: "num", {hw.with(|h| format!("{} of {}", gb(h.ram_used_b), gb(h.ram_total_b)))} }
                }
                div { class: "meter-t mini", div { class: heat(ram.get()), style: "width: {ram}%" } }
                div { class: "rail-h small",
                    span { class: "dim", "VRAM · all GPUs" }
                    span { class: "num", {hw.with(|h| format!("{} of {}", gb(vram_used(h)), gb(vram_total(h))))} }
                }
                div { class: "meter-t mini", div { class: heat(vram.get()), style: "width: {vram}%" } }
            }
            if mem.with(Vec::is_empty) {
                section { class: "rail-card", "data-t": "rail-models",
                    div { class: "rail-h", span { "Models" } }
                    div { class: "dim small", "None loaded — they load on the first request." }
                }
            } else {
                for id in mem.with(|m| ids(m, |m| &m.id)) {
                    ModelCard { key: "{id}", m: mem.with(|m| by_id(m, &id, |m| &m.id)) }
                }
            }
            for (i, id) in hw.with(|h| h.gpus.iter().map(|g| g.id.clone()).collect::<Vec<_>>()).into_iter().enumerate() {
                GpuCard { key: "{id}", id: id.clone(), i }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_card_names_the_engine_and_the_file_that_runs() {
        use super::{Model, RuntimeId, name_tip, runtime_of};
        let id = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL";
        let mut m = Model::new(id, RuntimeId::Llama, true);
        assert_eq!((runtime_of(&m), name_tip(&m)), ("llama.cpp".into(), format!("llama/{id}")));
        m.engine = Some("Basalt".into());
        m.runs = Some("/b/packs/Muse-Glimmer-1.5-30B-NVFP4.basalt".into());
        assert_eq!(runtime_of(&m), "Basalt");
        assert_eq!(name_tip(&m), format!("Muse-Glimmer-1.5-30B-NVFP4.basalt\nasked for as llama/{id}"));
        assert_eq!(runtime_of(&Model::new("gemma4:12b", RuntimeId::Ollama, true)), "Ollama");
    }

    #[test]
    fn context_reads_as_people_say_it() {
        assert_eq!(ctx_text(262_144), "256K");
        assert_eq!(ctx_text(32_768), "32K");
        assert_eq!(ctx_text(1 << 20), "1M");
        assert_eq!(ctx_text(500), "500");
    }

    use super::*;
    use aipro_runners::hw::GpuProc;

    #[test]
    fn a_card_says_its_number_and_monitor_first() {
        let g = |id: &str, name: &str, display| Gpu {
            id: id.into(),
            name: name.into(),
            total_b: 0,
            used_b: 0,
            util: 0.0,
            display,
            procs: None,
        };
        let l = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(card_label(&g("nvidia:0", "NVIDIA RTX PRO 4000", true)), l("GPU 0 🖥️", "RTX PRO 4000"));
        assert_eq!(card_label(&g("nvidia:1", "NVIDIA RTX PRO 4000", false)), l("GPU 1", "RTX PRO 4000"));
        assert!(!card_label(&g("amd:card1", "GPU", false)).0.contains("card1"));
    }

    fn req() -> Req {
        use aipro_contract::{Status, Task, TaskId};
        Req {
            id: "r".into(),
            app: "a".into(),
            task: Some(Task::Id(TaskId::TextCode)),
            model: String::new(),
            status: Status::Active,
            pct: -1.0,
            phase: "generate".into(),
            note: String::new(),
            rate: 1.0,
            avg: 1.0,
            unit: "tok/s".into(),
            at: 1,
            end: 0,
            boost: None,
            ran: None,
            priority: None,
            step: None,
            steps: None,
            mode: None,
            mode_detail: None,
            prefill: None,
        }
    }

    #[test]
    fn a_models_state() {
        let mut m = Model::new("m", aipro_pick::models::RuntimeId::Ollama, true);
        assert_eq!(state(&m, &[]).0, "IDLE");
        let r = Req { model: m.id.clone(), ..req() };
        assert_eq!(state(&m, std::slice::from_ref(&r)).0, "PROCESSING");
        m.phase = Some(Phase::Loading);
        assert_eq!(state(&m, &[r]).0, "LOADING");
        m.phase = Some(Phase::Unloading);
        assert_eq!(state(&m, &[]).0, "UNLOADING");
    }

    #[test]
    fn a_models_numbers_are_its_own() {
        let r = |model: &str, avg, prefill, end| Req { model: model.into(), avg, prefill, end, ..req() };
        let reqs =
            [r("a", 100.0, Some(1000.0), 1), r("a", 50.0, None, 1), r("b", 9.0, Some(9.0), 1), r("a", 0.0, None, 0)];
        assert_eq!(model_stats(&reqs, "a", 10), (Some(75.0), Some(1000.0), 2));
        assert_eq!(model_stats(&reqs, "c", 10), (None, None, 0));
    }

    #[test]
    fn history_keeps_the_newest() {
        let h = (0..KEEP + 5).fold(vec![], |h, i| pushed(h, Sample { cpu: i as f64, ..Sample::default() }));
        assert_eq!((h.len(), h[0].cpu, h[KEEP - 1].cpu), (KEEP, 5.0, (KEEP + 4) as f64));
    }

    #[test]
    fn sparkline_ends_at_the_right_edge_scaled_to_its_max() {
        assert_eq!(spark(&[], 1.0), "");
        assert_eq!(spark(&[0.0, 50.0, 100.0], 100.0), "M117.0,30.0L118.0,15.0L119.0,0.0");
        assert_eq!(spark(&[200.0], 100.0), "M119.0,0.0", "a value past max raises the scale");
    }

    #[test]
    fn memory_by_holder_then_kept_free_then_free() {
        let p =
            |pid, b| GpuProc { pid, used_b: b, cmd: "/x/llama-server".into(), own: true, model: None, engine: None };
        let g = Gpu {
            id: "nvidia:0".into(),
            name: "G".into(),
            total_b: 24 << 30,
            used_b: 14 << 30,
            util: 0.0,
            display: true,
            procs: Some(vec![p(1, 3 << 30), p(2, 10 << 30)]),
        };
        let hs = vec![Holder { gpus: vec![], who: Who::Aipro, label: "Qwen".into(), used_b: 10 << 30, pid: 2 }];
        let s = slices(&g, &hs, &Reserves::new());
        let got: Vec<(&str, u64, &str)> = s.iter().map(|s| (s.label.as_str(), s.b >> 30, s.tone)).collect();
        assert_eq!(
            got,
            [
                ("Qwen · aipro", 10, "aipro"),
                ("llama-server · other app", 3, "app"),
                ("Desktop & display", 1, "desk"),
                ("Kept free", 4, "rsv"),
                ("Free", 6, "free")
            ]
        );
    }
}

//! Hardware snapshot + the VRAM reserve policy.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::js_round;

/// One process's memory on a GPU (NVIDIA reports compute processes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuProc {
    pub pid: u32,
    pub used_b: u64,
    /// Full command line.
    pub cmd: String,
    /// An engine aipro started.
    pub own: bool,
    /// The runtime's model name, when the probe could tell (Ollama).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// aipro's engine it belongs to (its pid file's name, `engine_proc`): the engine itself or a
    /// child it started (Basalt's server starts `bin/basalt`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
}

/// The name of the engine process aipro runs for llama model `id` (its pid file's name).
pub fn engine_proc(id: &str) -> String {
    static NOT_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^A-Za-z0-9_.-]").unwrap());
    format!("llama-{}", NOT_WORD.replace_all(id, "_"))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Gpu {
    pub id: String,
    pub name: String,
    pub total_b: u64,
    pub used_b: u64,
    pub util: f64,
    /// Drives a monitor.
    pub display: bool,
    /// None: this GPU cannot say who uses it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub procs: Option<Vec<GpuProc>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hw {
    pub gpus: Vec<Gpu>,
    pub ram_total_b: u64,
    pub ram_used_b: u64,
    pub cpu: String,
    pub cores: u32,
    /// % of all cores.
    pub cpu_load: f64,
}

pub const NO_HW: Hw =
    Hw { gpus: Vec::new(), ram_total_b: 0, ram_used_b: 0, cpu: String::new(), cores: 0, cpu_load: 0.0 };

pub const GB: u64 = 1 << 30;
/// VRAM aipro never uses: the OS and monitors need it to stay responsive.
pub const DISPLAY_RESERVE_B: u64 = 4 * GB;

/// GPU id → reserved bytes.
pub type Reserves = BTreeMap<String, u64>;

pub fn reserve_of(g: &Gpu, r: &Reserves) -> u64 {
    r.get(&g.id).copied().unwrap_or(if g.display { DISPLAY_RESERVE_B } else { 0 })
}
/// What aipro may use on this GPU right now.
pub fn free_of(g: &Gpu, r: &Reserves) -> u64 {
    g.total_b.saturating_sub(g.used_b).saturating_sub(reserve_of(g, r))
}
/// Context sizes the panel offers (tokens): the most a model is loaded with.
pub const CTX_CHOICES: [u64; 4] = [65_536, 131_072, 262_144, 524_288];
/// 256K: enough for chat, and leaves a 24 GB card room for other programs (the user's pick).
pub const CTX_DEFAULT: u64 = 262_144;

/// What aipro may ever use on this GPU.
pub fn usable_of(g: &Gpu, r: &Reserves) -> u64 {
    g.total_b.saturating_sub(reserve_of(g, r))
}

pub fn vram_total(hw: &Hw) -> u64 {
    hw.gpus.iter().map(|g| g.total_b).sum()
}
pub fn vram_used(hw: &Hw) -> u64 {
    hw.gpus.iter().map(|g| g.used_b).sum()
}
pub fn vram_usable(hw: &Hw, r: &Reserves) -> u64 {
    hw.gpus.iter().map(|g| usable_of(g, r)).sum()
}
pub fn vram_free(hw: &Hw, r: &Reserves) -> u64 {
    hw.gpus.iter().map(|g| free_of(g, r)).sum()
}
/// The GPU with the most room for aipro (None: no GPU has any); the first on a tie.
pub fn roomiest<'a>(hw: &'a Hw, r: &Reserves) -> Option<&'a Gpu> {
    hw.gpus.iter().filter(|g| free_of(g, r) > 0).min_by_key(|g| Reverse(free_of(g, r)))
}

/// What each extra GPU of a split holds besides its share of the weights.
pub const SPLIT_B: u64 = GB / 2;

/// The GPUs a model of `need_b` goes on: one alone when it fits — a GPU
/// without a monitor first (heavy compute on the display GPU makes the
/// desktop and games stutter), else the roomiest; else, when it may
/// `spread`, the fewest that hold it together, a monitor's GPU last. None:
/// no room.
pub fn place_on<'a>(hw: &'a Hw, r: &Reserves, need_b: u64, spread: bool) -> Option<Vec<&'a Gpu>> {
    // A monitor's GPU goes last: heavy compute on it makes the desktop stutter. The roomiest
    // first within each kind.
    let mut by: Vec<&Gpu> = hw.gpus.iter().filter(|g| free_of(g, r) > 0).collect();
    by.sort_by_key(|g| (g.display, Reverse(free_of(g, r))));
    if let Some(one) = by.iter().filter(|g| free_of(g, r) >= need_b).min_by_key(|g| g.display) {
        return Some(vec![one]);
    }
    if !spread {
        return None;
    }
    let mut sum = 0;
    for (i, g) in by.iter().enumerate() {
        sum += free_of(g, r);
        if i > 0 && sum >= need_b + i as u64 * SPLIT_B {
            return Some(by[..=i].to_vec());
        }
    }
    None
}

/// RAM left free beside a hybrid model's share (the OS, the page cache).
pub const RAM_HEAD_B: u64 = 8 * GB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Who {
    Aipro,
    Ollama,
    App,
    Desktop,
}

/// Who holds GPU memory — every byte accounted for, aipro's or not. One
/// row per process: a model split across GPUs is one holder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Holder {
    /// GPU ids, in order.
    pub gpus: Vec<String>,
    pub who: Who,
    pub label: String,
    /// On all its GPUs.
    pub used_b: u64,
    /// 0 = the desktop rest.
    pub pid: u32,
}

fn base(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

static MODEL_FLAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:^|\s)(?:-m|--model)\s+(\S+)").unwrap());

/// The model file a server process runs (`-m` / `--model`), as a name.
pub fn model_of(cmd: &str) -> String {
    let m = MODEL_FLAG.captures(cmd).map_or("", |c| c.get(1).unwrap().as_str());
    let m = base(m);
    m.strip_suffix(".gguf").or_else(|| m.strip_suffix(".basalt")).unwrap_or_default().to_owned()
}

/// What a process is, from its command line.
fn name_of(p: &GpuProc, ollama_loaded: &[&str]) -> (Who, String) {
    let model = model_of(&p.cmd);
    let exe = base(p.cmd.split(char::is_whitespace).next().unwrap_or(""));
    if p.own {
        return (Who::Aipro, if model.is_empty() { exe.to_owned() } else { model });
    }
    if p.cmd.to_ascii_lowercase().contains("ollama") {
        let loaded = ollama_loaded.join(", ");
        let label = p.model.clone().unwrap_or(if loaded.is_empty() { "model".into() } else { loaded });
        return (Who::Ollama, label);
    }
    let label = if model.is_empty() { exe.to_owned() } else { format!("{exe} · {model}") };
    (Who::App, label)
}

/// Name every GPU process: aipro's engines, Ollama (its loaded models —
/// its own runner names only a blob), other apps by program + model file;
/// what the processes don't explain on a GPU is the desktop (monitors,
/// browsers).
pub fn holders_of(hw: &Hw, ollama_loaded: &[&str]) -> Vec<Holder> {
    let mut by_pid: Vec<Holder> = Vec::new();
    let mut rest: Vec<Holder> = Vec::new();
    for g in &hw.gpus {
        let Some(procs) = &g.procs else { continue };
        for p in procs {
            if let Some(h) = by_pid.iter_mut().find(|h| h.pid == p.pid) {
                h.gpus.push(g.id.clone());
                h.used_b += p.used_b;
            } else {
                let (who, label) = name_of(p, ollama_loaded);
                by_pid.push(Holder { gpus: vec![g.id.clone()], who, label, used_b: p.used_b, pid: p.pid });
            }
        }
        let left = g.used_b.saturating_sub(procs.iter().map(|p| p.used_b).sum());
        if left > 64 << 20 {
            rest.push(Holder {
                gpus: vec![g.id.clone()],
                who: Who::Desktop,
                label: "Desktop & display".into(),
                used_b: left,
                pid: 0,
            });
        }
    }
    by_pid.extend(rest);
    by_pid.sort_by_key(|h| Reverse(h.used_b));
    by_pid
}

/// A loaded model `measured` may correct.
pub trait Measured {
    fn id(&self) -> &str;
    fn name(&self) -> &str;
    fn runtime(&self) -> &str;
    fn loaded(&self) -> bool;
    fn set_vram_b(&mut self, b: u64);
}

/// Loaded models' GPU memory as measured per process — a runtime's own
/// report can be far off (Ollama said 1.4 GB for a 9.7 GB runner), and aipro's
/// own llama engines report none. Models the processes do not name keep their
/// reported size.
pub fn measured<M: Measured + Clone>(models: &[M], hw: &Hw) -> Vec<M> {
    let mut ollama: BTreeMap<&str, u64> = BTreeMap::new();
    let mut own: BTreeMap<&str, u64> = BTreeMap::new();
    for p in hw.gpus.iter().flat_map(|g| g.procs.iter().flatten()) {
        if let Some(m) = &p.model {
            *ollama.entry(m).or_default() += p.used_b;
        }
        if let Some(e) = &p.engine {
            *own.entry(e).or_default() += p.used_b;
        }
    }
    models
        .iter()
        .map(|m| {
            let mut m = m.clone();
            let b = match m.runtime() {
                "ollama" => ollama.get(m.name()).copied(),
                "llama" => own.get(engine_proc(m.id()).as_str()).copied(),
                _ => None,
            };
            if let Some(b) = b.filter(|_| m.loaded()) {
                m.set_vram_b(b);
            }
            m
        })
        .collect()
}

const MB64: u64 = 64 << 20;
fn step_b(n: u64) -> u64 {
    (n + MB64 / 2) / MB64 * MB64
}
fn step_pct(n: f64) -> f64 {
    js_round(n / 5.0) * 5.0
}

/// The hardware as the panel shows it: memory to 64 MB, loads to 5 % — so a
/// jitter nobody could see writes nothing (each write resends the panel's
/// whole view). Placement keeps the exact numbers.
pub fn steady_hw(hw: &Hw) -> Hw {
    Hw {
        ram_used_b: step_b(hw.ram_used_b),
        cpu_load: step_pct(hw.cpu_load),
        gpus: hw
            .gpus
            .iter()
            .map(|g| Gpu {
                used_b: step_b(g.used_b),
                util: step_pct(g.util),
                procs: g
                    .procs
                    .as_ref()
                    .map(|ps| ps.iter().map(|p| GpuProc { used_b: step_b(p.used_b), ..p.clone() }).collect()),
                ..g.clone()
            })
            .collect(),
        ..hw.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(n: u32, free_gb: f64, display: bool) -> Gpu {
        Gpu {
            id: format!("nvidia:{n}"),
            name: "GPU".into(),
            total_b: 24 * GB,
            used_b: ((24.0 - free_gb) * GB as f64) as u64,
            util: 0.0,
            display,
            procs: None,
        }
    }
    fn on(gpus: Vec<Gpu>, need_gb: f64, spread: bool) -> Option<Vec<String>> {
        let hw = Hw {
            gpus,
            ram_total_b: 64_000_000_000,
            ram_used_b: 16_000_000_000,
            cpu: "cpu".into(),
            cores: 16,
            cpu_load: 5.0,
        };
        place_on(&hw, &Reserves::new(), (need_gb * GB as f64) as u64, spread)
            .map(|v| v.into_iter().map(|g| g.id.clone()).collect())
    }
    fn ids(v: &[&str]) -> Option<Vec<String>> {
        Some(v.iter().map(|s| s.to_string()).collect())
    }

    // lib.test.ts
    #[test]
    fn place_on_one_gpu_when_it_fits_spread_over_the_fewest_when_allowed() {
        let two = || vec![gpu(0, 22.0, true), gpu(1, 20.0, false)]; // display keeps 4 GB: 18 + 20
        assert_eq!(on(two(), 19.0, false), ids(&["nvidia:1"]));
        assert_eq!(on(two(), 31.0, false), None);
        assert_eq!(on(two(), 31.0, true), ids(&["nvidia:1", "nvidia:0"]));
        // A split costs each extra GPU a little: 38 GB of room holds 37.5, not 38.
        assert_eq!(on(two(), 37.5, true), ids(&["nvidia:1", "nvidia:0"]));
        assert_eq!(on(two(), 38.0, true), None);
        let three = vec![gpu(0, 10.0, false), gpu(1, 20.0, false), gpu(2, 20.0, false)];
        assert_eq!(on(three, 30.0, true), ids(&["nvidia:1", "nvidia:2"]));
    }

    // lib.test.ts
    #[test]
    fn place_on_a_gpu_without_a_monitor_first_when_it_fits() {
        // the display GPU has more room, but the other one holds the model
        assert_eq!(on(vec![gpu(0, 24.0, true), gpu(1, 12.0, false)], 10.0, false), ids(&["nvidia:1"]));
        // the roomiest of the cards without a monitor
        assert_eq!(
            on(vec![gpu(0, 24.0, true), gpu(1, 12.0, false), gpu(2, 20.0, false)], 10.0, false),
            ids(&["nvidia:2"])
        );
        // only the display GPU fits: it is used
        assert_eq!(on(vec![gpu(0, 24.0, true), gpu(1, 8.0, false)], 10.0, false), ids(&["nvidia:0"]));
        // two cards are needed: the display one only adds what the other cannot hold
        assert_eq!(on(vec![gpu(0, 24.0, true), gpu(1, 12.0, false)], 30.0, true), ids(&["nvidia:1", "nvidia:0"]));
        // the display GPU alone holds it: one card beats a split, even for the display GPU
        assert_eq!(on(vec![gpu(0, 24.0, true), gpu(1, 8.0, false)], 18.0, true), ids(&["nvidia:0"]));
    }

    const MB: u64 = 1 << 20;
    fn proc_(pid: u32, used_b: u64, cmd: &str, own: bool, model: Option<&str>) -> GpuProc {
        GpuProc { pid, used_b, cmd: cmd.into(), own, model: model.map(Into::into), engine: None }
    }
    fn hw_of(gpus: Vec<Gpu>) -> Hw {
        Hw { gpus, ..NO_HW }
    }
    fn card(id: &str, total_b: u64, used_b: u64, display: bool, procs: Option<Vec<GpuProc>>) -> Gpu {
        Gpu { id: id.into(), name: "g".into(), total_b, used_b, util: 0.0, display, procs }
    }

    // engine.test.ts
    #[test]
    fn holders_of_every_gpu_byte_named() {
        let bonsai = "/b/llama-server -m /m/Bonsai-27B.gguf --port 1";
        let hw = hw_of(vec![
            card(
                "nvidia:0",
                24_000 * MB,
                15_000 * MB,
                true,
                Some(vec![
                    proc_(1, 9_000 * MB, "/usr/local/lib/ollama/llama-server --model /x/blobs/sha256-ab", false, None),
                    proc_(2, 4_000 * MB, bonsai, false, None),
                    proc_(3, 500 * MB, "/b/llama-server -m /m/Qwen3-4B-Q4_K_M.gguf", true, None),
                ]),
            ),
            card("nvidia:1", 24_000 * MB, 4_500 * MB, false, Some(vec![proc_(2, 4_500 * MB, bonsai, false, None)])),
            card("amd:card1", 1, 1, false, None),
        ]);
        let got: Vec<_> = holders_of(&hw, &["gemma4:12b"])
            .into_iter()
            .map(|h| (h.who, h.label, h.gpus.join("+"), h.used_b / MB))
            .collect();
        let want = |w, l: &str, g: &str, b| (w, l.to_owned(), g.to_owned(), b);
        assert_eq!(
            got,
            [
                want(Who::Ollama, "gemma4:12b", "nvidia:0", 9_000),
                want(Who::App, "llama-server · Bonsai-27B", "nvidia:0+nvidia:1", 8_500), // one process, two GPUs
                want(Who::Desktop, "Desktop & display", "nvidia:0", 1_500),
                want(Who::Aipro, "Qwen3-4B-Q4_K_M", "nvidia:0", 500),
            ]
        );
    }

    #[derive(Clone)]
    struct M {
        name: &'static str,
        runtime: &'static str,
        loaded: bool,
        vram_b: u64,
    }
    impl Measured for M {
        fn id(&self) -> &str {
            self.name
        }
        fn name(&self) -> &str {
            self.name
        }
        fn runtime(&self) -> &str {
            self.runtime
        }
        fn loaded(&self) -> bool {
            self.loaded
        }
        fn set_vram_b(&mut self, b: u64) {
            self.vram_b = b;
        }
    }

    // engine.test.ts
    #[test]
    fn measured_an_ollama_models_gpu_memory_is_what_its_runner_holds() {
        let g = |id: &str, used_b| {
            card(
                id,
                24_000 * MB,
                used_b,
                false,
                Some(vec![proc_(7, used_b, "ollama runner", false, Some("gemma4:12b"))]),
            )
        };
        let hw = hw_of(vec![g("nvidia:0", 9_000 * MB), g("nvidia:1", 1_000 * MB)]);
        let m = |name, loaded| M { name, runtime: "ollama", loaded, vram_b: 1_400 * MB };
        let out = measured(&[m("gemma4:12b", true), m("qwen3:1.7b", true), m("gemma4:12b", false)], &hw);
        // split across GPUs: summed
        assert_eq!(out.iter().map(|x| x.vram_b / MB).collect::<Vec<_>>(), [10_000, 1_400, 1_400]);
        // named exactly, not guessed
        assert_eq!(holders_of(&hw, &["x"])[0].label, "gemma4:12b");
    }

    #[test]
    fn measured_an_own_engines_gpu_memory_is_what_its_processes_hold() {
        let id = "llama/Muse-Glimmer-1.5-30B-UD-Q4_K_XL";
        assert_eq!(engine_proc(id), "llama-llama_Muse-Glimmer-1.5-30B-UD-Q4_K_XL");
        let pack = "/b/bin/basalt --serve --model /b/packs/Muse-Glimmer-1.5-30B-NVFP4.basalt --kv int8";
        let p = GpuProc { engine: Some(engine_proc(id)), ..proc_(8, 18_000 * MB, pack, true, None) };
        let hw = hw_of(vec![card("nvidia:1", 24_000 * MB, 18_000 * MB, false, Some(vec![p]))]);
        let m = |name, loaded| M { name, runtime: "llama", loaded, vram_b: 0 };
        let out = measured(&[m(id, true), m("llama/other", true), m(id, false)], &hw);
        assert_eq!(out.iter().map(|x| x.vram_b / MB).collect::<Vec<_>>(), [18_000, 0, 0]);
        // the pack it runs names it: aipro's, by its real weights
        let h = &holders_of(&hw, &[])[0];
        assert_eq!((h.who, h.label.as_str()), (Who::Aipro, "Muse-Glimmer-1.5-30B-NVFP4"));
    }

    #[test]
    fn steady_hw_rounds_memory_to_64_mb_and_loads_to_5_pct() {
        let hw = Hw {
            cpu_load: 12.5,
            ram_used_b: 96 * MB,
            ..hw_of(vec![card("nvidia:0", GB, 95 * MB, false, Some(vec![proc_(1, 31 * MB, "x", false, None)]))])
        };
        let s = steady_hw(&hw);
        assert_eq!((s.cpu_load, s.ram_used_b, s.gpus[0].used_b), (15.0, 128 * MB, 64 * MB));
        assert_eq!(s.gpus[0].procs.as_ref().unwrap()[0].used_b, 0);
    }

    #[test]
    fn serde_names_match_the_ts_fields() {
        let g = card("nvidia:0", 1, 0, true, None);
        let j = serde_json::to_value(&g).unwrap();
        assert_eq!(j["totalB"], 1);
        assert!(j.get("procs").is_none());
        let h = &holders_of(&hw_of(vec![card("nvidia:0", GB, GB, false, Some(vec![]))]), &[])[0];
        assert_eq!(serde_json::to_value(h).unwrap()["who"], "desktop");
    }
}

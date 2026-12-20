//! Hardware probe, runtime scan, model calls. Every request and tool run is
//! time-bounded; one dead runtime never hides the others.

use std::collections::HashMap;
use std::error::Error as _;
use std::future::Future;
use std::path::Path;
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::Duration;

use aipro_runners::hw::{Gpu, GpuProc, Hw};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::proc::{cmdline, parse_pid_file};

const MIB: u64 = 1024 * 1024;

/// How a tool run went.
#[derive(Debug, Clone, PartialEq)]
enum Ran {
    Out(String),
    /// It ran and exited non-zero.
    Failed,
    /// Not installed, or hung (a GPU off the bus hangs nvidia-smi).
    Absent,
}

async fn text(cmd: &str, args: &[&str]) -> Ran {
    let out = tokio::process::Command::new(cmd)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(Duration::from_secs(10), out).await {
        Ok(Ok(o)) if o.status.success() => Ran::Out(String::from_utf8_lossy(&o.stdout).into_owned()),
        Ok(Ok(_)) => Ran::Failed,
        _ => Ran::Absent,
    }
}

impl Ran {
    fn text(self) -> String {
        if let Ran::Out(t) = self { t } else { String::new() }
    }
}

fn read(p: impl AsRef<Path>) -> String {
    std::fs::read_to_string(p).unwrap_or_default()
}

/// Pids of the engines aipro started (its pid files in `run`) → each engine's name.
fn own_pids(run: &Path) -> HashMap<u32, String> {
    let Ok(rd) = std::fs::read_dir(run) else { return HashMap::new() };
    rd.flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().strip_suffix(".pid")?.to_owned();
            Some((parse_pid_file(&read(e.path())).0, name))
        })
        .filter(|(p, _)| *p != 0)
        .collect()
}

/// A process's parent, from `/proc/<pid>/stat` (the field after the `)` that ends its name); 0
/// when gone.
fn parent(pid: u32) -> u32 {
    let stat = read(format!("/proc/{pid}/stat"));
    stat.rsplit_once(')').and_then(|(_, r)| r.split_whitespace().nth(1)?.parse().ok()).unwrap_or(0)
}

/// The aipro engine `pid` is, or descends from (an engine's server may start the process that
/// holds the GPU: Basalt's Python server starts `bin/basalt`).
fn owner(pid: u32, own: &HashMap<u32, String>, parent: impl Fn(u32) -> u32) -> Option<&String> {
    std::iter::successors(Some(pid), |&p| Some(parent(p)).filter(|&q| q > 1)).take(8).find_map(|p| own.get(&p))
}

/// A probe: the hardware, and each NVIDIA GPU's `(nvidia-smi index,
/// compute_cap)` in order — `aipro_runners::basalt::basalt_cards`' input.
#[derive(Debug, Clone, PartialEq)]
pub struct Probed {
    pub hw: Hw,
    pub caps: Vec<(String, String)>,
}

/// nvidia-smi's GPU query; `compute_cap` last (drivers before 510 refuse it).
fn gpu_query(cap: bool) -> String {
    let q = "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,display_attached,uuid";
    if cap { format!("{q},compute_cap") } else { q.into() }
}

/// The GPU rows: with `compute_cap` when nvidia-smi takes it; when it ran
/// and refused, once more without — every cap then unknown (""), so
/// Basalt runs nowhere and llama.cpp serves.
async fn gpu_csv<F: Future<Output = Ran>>(smi: impl Fn(String) -> F) -> String {
    match smi(gpu_query(true)).await {
        Ran::Failed => smi(gpu_query(false)).await.text(),
        r => r.text(),
    }
}

/// `--query-compute-apps=gpu_uuid,pid,used_memory` rows → (uuid, pid, bytes).
pub fn parse_apps(csv: &str) -> Vec<(String, u32, u64)> {
    csv.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let at = |i: usize| f.get(i).copied().unwrap_or("");
            (at(0).to_string(), at(1).parse().unwrap_or(0), num(at(2)) as u64 * MIB)
        })
        .collect()
}

/// `gpu_query` rows + their processes (by uuid) → GPUs and their
/// (index, compute_cap). `[N/A]` numbers are 0.
pub fn parse_gpus(csv: &str, procs: &[(String, GpuProc)]) -> (Vec<Gpu>, Vec<(String, String)>) {
    csv.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let at = |i: usize| f.get(i).copied().unwrap_or("");
            let gpu = Gpu {
                id: format!("nvidia:{}", at(0)),
                name: at(1).to_string(),
                total_b: num(at(2)) as u64 * MIB,
                used_b: num(at(3)) as u64 * MIB,
                util: num(at(4)),
                display: at(5) == "Yes",
                procs: Some(procs.iter().filter(|(u, _)| u == at(6)).map(|(_, p)| p.clone()).collect()),
            };
            (gpu, (at(0).to_string(), at(7).to_string()))
        })
        .unzip()
}

/// A number nvidia-smi printed; `[N/A]` and the like: 0.
fn num(s: &str) -> f64 {
    s.parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or(0.0)
}

static BLOB: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"sha256-([0-9a-f]{64})").unwrap());
static OLLAMA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)ollama").unwrap());

/// `ollama_blobs`: Ollama's weights file (sha256) → its model name
/// ("gemma4:12b"): a runner process names only the file.
async fn nvidia(run: &Path, ollama_blobs: &HashMap<String, String>) -> (Vec<Gpu>, Vec<(String, String)>) {
    let fmt = "--format=csv,noheader,nounits";
    let apps_q = ["--query-compute-apps=gpu_uuid,pid,used_memory", fmt];
    let (csv, apps) =
        tokio::join!(gpu_csv(|q| async move { text("nvidia-smi", &[&q, fmt]).await }), text("nvidia-smi", &apps_q),);
    let apps = apps.text();
    let own = own_pids(run);
    let procs: Vec<(String, GpuProc)> = parse_apps(&apps)
        .into_iter()
        .map(|(uuid, pid, used_b)| {
            let cmd = cmdline(pid).trim().to_string();
            let model =
                BLOB.captures(&cmd).filter(|_| OLLAMA.is_match(&cmd)).and_then(|c| ollama_blobs.get(&c[1]).cloned());
            let engine = owner(pid, &own, parent).cloned();
            (uuid, GpuProc { pid, used_b, own: engine.is_some(), cmd, model, engine })
        })
        .collect();
    parse_gpus(&csv, &procs)
}

fn amd() -> Vec<Gpu> {
    let Ok(rd) = std::fs::read_dir("/sys/class/drm") else { return Vec::new() };
    let mut cards: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    cards.sort();
    let n = |p: String| read(p).trim().parse::<u64>().unwrap_or(0);
    cards
        .iter()
        .filter(|c| c.strip_prefix("card").is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())))
        .filter_map(|c| {
            let d = format!("/sys/class/drm/{c}/device");
            let total = n(format!("{d}/mem_info_vram_total"));
            if total == 0 || !read(format!("{d}/vendor")).contains("0x1002") {
                return None;
            }
            let display = cards
                .iter()
                .filter(|o| o.starts_with(&format!("{c}-")))
                .any(|o| read(format!("/sys/class/drm/{o}/status")).trim() == "connected");
            Some(Gpu {
                id: format!("amd:{c}"),
                name: "AMD GPU".into(),
                total_b: total,
                used_b: n(format!("{d}/mem_info_vram_used")),
                util: n(format!("{d}/gpu_busy_percent")) as f64,
                display,
                procs: None,
            })
        })
        .collect()
}

/// `/proc/meminfo`'s `key`, in bytes (0 when absent).
pub fn meminfo_b(mem: &str, key: &str) -> u64 {
    mem.lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(':')?.split_whitespace().next()?.parse::<u64>().ok())
        .unwrap_or(0)
        * 1024
}

/// `/proc/cpuinfo`'s first `model name`.
pub fn cpu_model(cpuinfo: &str) -> Option<String> {
    cpuinfo.lines().find_map(|l| {
        let v = l.strip_prefix("model name")?.trim_start().strip_prefix(':')?.trim();
        (!v.is_empty()).then(|| v.to_string())
    })
}

/// The machine now. `run`: aipro's pid files (marks its own GPU processes);
/// `ollama_blobs`: see `nvidia`.
pub async fn hardware(run: &Path, ollama_blobs: &HashMap<String, String>) -> Probed {
    // sysfs reads can wake a sleeping GPU: off the async threads
    let sys =
        tokio::task::spawn_blocking(|| (amd(), read("/proc/meminfo"), read("/proc/loadavg"), read("/proc/cpuinfo")));
    let (mut gpus, caps) = nvidia(run, ollama_blobs).await;
    let (amds, mem, load, cpuinfo) = sys.await.unwrap_or_default();
    gpus.extend(amds);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as u32;
    let load1: f64 = load.split(' ').next().and_then(|x| x.parse().ok()).unwrap_or(0.0);
    let total = meminfo_b(&mem, "MemTotal");
    Probed {
        hw: Hw {
            gpus,
            ram_total_b: total,
            ram_used_b: total.saturating_sub(meminfo_b(&mem, "MemAvailable")),
            cpu: cpu_model(&cpuinfo).unwrap_or_else(|| std::env::consts::ARCH.into()),
            cores,
            cpu_load: (load1 / cores as f64 * 100.0).round().min(100.0),
        },
        caps,
    }
}

/// A runtime aipro can find on this machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Runtime {
    pub id: String,
    pub name: String,
    /// Base URL, no trailing slash.
    pub endpoint: String,
    pub up: bool,
    pub error: Option<String>,
}

/// (id, name, endpoint).
pub const RUNTIMES: [(&str, &str, &str); 3] = [
    ("ollama", "Ollama", "http://127.0.0.1:11434"),
    ("lmstudio", "LM Studio", "http://127.0.0.1:1234"),
    ("llamacpp", "llama.cpp", "http://127.0.0.1:8080"),
];

/// What the runtimes answered (None: not reachable); the model parsers read the bodies.
#[derive(Debug, Clone, PartialEq)]
pub struct Scan {
    pub runtimes: Vec<Runtime>,
    /// Ollama `/api/tags`, `/api/ps`.
    pub ollama_tags: Option<Value>,
    pub ollama_ps: Option<Value>,
    /// LM Studio `/api/v0/models` (its files on disk: the llama engine serves them).
    pub lmstudio: Option<Value>,
    /// llama.cpp's OpenAI-compatible `/v1/models`.
    pub llamacpp: Option<Value>,
}

/// Loopback only: a proxy from the environment must never stand between aipro and its engines.
static HTTP: LazyLock<reqwest::Client> =
    LazyLock::new(|| reqwest::Client::builder().no_proxy().build().unwrap_or_default());

/// A reqwest error with its causes ("… : tcp connect error: Connection refused").
fn why(e: reqwest::Error, ms: u64) -> String {
    if e.is_timeout() {
        return format!("timed out after {ms} ms");
    }
    let mut s = e.to_string();
    let mut src = e.source();
    while let Some(c) = src {
        s += &format!(": {c}");
        src = c.source();
    }
    s
}

/// One JSON request bounded by `ms`; a non-2xx is `"<status> <body…clip>"`.
async fn json_of(req: reqwest::RequestBuilder, ms: u64, clip: usize) -> Result<Value, String> {
    let res = req.timeout(Duration::from_millis(ms)).send().await.map_err(|e| why(e, ms))?;
    let status = res.status();
    if !status.is_success() {
        let body = res.text().await.unwrap_or_default();
        return Err(format!("{} {}", status.as_u16(), body.chars().take(clip).collect::<String>()));
    }
    res.json().await.map_err(|e| why(e, ms))
}

async fn try_json(url: String) -> Option<Value> {
    json_of(HTTP.get(url), 1500, 200).await.ok()
}

pub async fn scan() -> Scan {
    let [(_, _, ollama), (_, _, lms), (_, _, lcpp)] = RUNTIMES;
    let (ollama_tags, ollama_ps, lmstudio, llamacpp) = tokio::join!(
        try_json(format!("{ollama}/api/tags")),
        try_json(format!("{ollama}/api/ps")),
        try_json(format!("{lms}/api/v0/models")),
        try_json(format!("{lcpp}/v1/models")),
    );
    let up = [ollama_tags.is_some(), lmstudio.is_some(), llamacpp.is_some()];
    let runtimes = RUNTIMES
        .iter()
        .zip(up)
        .map(|(&(id, name, endpoint), up)| Runtime {
            id: id.into(),
            name: name.into(),
            endpoint: endpoint.into(),
            up,
            error: (!up).then(|| format!("not reachable on {endpoint}")),
        })
        .collect();
    Scan { runtimes, ollama_tags, ollama_ps, lmstudio, llamacpp }
}

/// One OpenAI-compatible call, bounded by `ms` (the caller cancels by dropping it).
pub async fn call(endpoint: &str, path: &str, body: &Value, ms: u64) -> Result<Value, String> {
    json_of(HTTP.post(format!("{endpoint}{path}")).json(body), ms, 300).await
}

/// Load (keep warm) or unload a model. Ollama only.
pub async fn set_loaded(endpoint: &str, name: &str, on: bool) -> Result<(), String> {
    let keep_alive = if on { json!("30m") } else { json!(0) };
    let req = HTTP.post(format!("{endpoint}/api/generate")).json(&json!({ "model": name, "keep_alive": keep_alive }));
    json_of(req, 300_000, 200).await.map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMI: &str = "\
0, NVIDIA GeForce RTX 5090, 32607, 1234, 7, Yes, GPU-aaa, 12.0
1, NVIDIA RTX PRO 4000 Blackwell, 24467, [N/A], [N/A], No, GPU-bbb, 12.0
2, NVIDIA GB10, [N/A], [N/A], 0, No, GPU-ccc, [N/A]
";

    #[test]
    fn parses_nvidia_smi() {
        let apps = parse_apps("GPU-aaa, 4242, 900\nGPU-bbb, 77, [N/A]\n\n");
        assert_eq!(apps, [("GPU-aaa".into(), 4242, 900 * MIB), ("GPU-bbb".into(), 77, 0)]);
        let p = |pid| GpuProc { pid, used_b: 1, cmd: "x".into(), own: false, model: None, engine: None };
        let (gpus, caps) = parse_gpus(SMI, &[("GPU-aaa".into(), p(1)), ("GPU-bbb".into(), p(2))]);
        assert_eq!(caps, [("0".into(), "12.0".into()), ("1".into(), "12.0".into()), ("2".into(), "[N/A]".into())]);
        assert_eq!(gpus[0].id, "nvidia:0");
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 5090");
        assert_eq!(
            (gpus[0].total_b, gpus[0].used_b, gpus[0].util, gpus[0].display),
            (32607 * MIB, 1234 * MIB, 7.0, true)
        );
        assert_eq!(gpus[0].procs, Some(vec![p(1)]));
        assert_eq!((gpus[1].used_b, gpus[1].util, gpus[1].display), (0, 0.0, false));
        assert_eq!(gpus[2].total_b, 0);
        assert_eq!(gpus[2].procs, Some(vec![]));
        let c: Vec<(&str, &str)> = caps.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        assert_eq!(aipro_runners::basalt::basalt_cards(&c), ["0", "1"]);
        assert_eq!(parse_gpus("", &[]), (vec![], vec![]));
    }

    #[test]
    fn parses_meminfo_and_cpuinfo() {
        let mem = "MemTotal:       65536000 kB\nMemFree:  100 kB\nMemAvailable:   32768000 kB\n";
        assert_eq!(meminfo_b(mem, "MemTotal"), 65_536_000 * 1024);
        assert_eq!(meminfo_b(mem, "MemAvailable"), 32_768_000 * 1024);
        assert_eq!(meminfo_b(mem, "Mem"), 0);
        assert_eq!(meminfo_b("", "MemTotal"), 0);
        let cpu = "processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X 16-Core Processor  \nmodel name\t: other\n";
        assert_eq!(cpu_model(cpu).as_deref(), Some("AMD Ryzen 9 9950X 16-Core Processor"));
        assert_eq!(cpu_model("Hardware : x"), None);
    }

    #[test]
    fn own_pids_from_pid_files() {
        let d = crate::testing::TempDir::new();
        std::fs::write(d.path().join("a.pid"), "12 /x").unwrap();
        std::fs::write(d.path().join("b.pid"), "junk").unwrap();
        std::fs::write(d.path().join("c.json"), "13 /x").unwrap();
        assert_eq!(own_pids(d.path()), HashMap::from([(12, "a".to_owned())]));
    }

    #[test]
    fn a_child_of_an_engine_is_that_engines() {
        let own = HashMap::from([(10, "llama-x".to_owned())]);
        let tree = |p| match p {
            30 => 20,
            20 => 10,
            10 => 1,
            _ => 0,
        };
        assert_eq!(owner(30, &own, tree).map(String::as_str), Some("llama-x")); // grandchild
        assert_eq!(owner(10, &own, tree).map(String::as_str), Some("llama-x"));
        assert_eq!(owner(40, &own, tree), None);
        assert_eq!(parent(std::process::id()), std::os::unix::process::parent_id());
    }

    #[tokio::test]
    async fn http_errors_name_the_cause() {
        let port = crate::proc::free_port(0);
        let e = call(&format!("http://127.0.0.1:{port}"), "/v1/x", &json!({}), 1500).await.unwrap_err();
        assert!(e.contains("onnect"), "{e}");
    }

    #[tokio::test]
    async fn old_driver_falls_back_without_compute_cap() {
        assert!(gpu_query(true).ends_with(",uuid,compute_cap"));
        assert!(!gpu_query(false).contains("compute_cap"));
        let asked = std::sync::Mutex::new(Vec::new());
        let old_smi = |q: String| {
            asked.lock().unwrap().push(q.clone());
            async move {
                if q.contains("compute_cap") {
                    Ran::Failed
                } else {
                    Ran::Out("0, Tesla T4, 15360, 0, 0, No, GPU-x\n".into())
                }
            }
        };
        let csv = gpu_csv(old_smi).await;
        assert_eq!(*asked.lock().unwrap(), [gpu_query(true), gpu_query(false)]);
        let (gpus, caps) = parse_gpus(&csv, &[]);
        assert_eq!((gpus[0].name.as_str(), gpus[0].total_b), ("Tesla T4", 15360 * MIB));
        assert_eq!(caps, [("0".into(), String::new())]);
        assert!(aipro_runners::basalt::basalt_cards(&[("0", "")]).is_empty());
        // Not installed or hung: no retry.
        let n = std::sync::atomic::AtomicU32::new(0);
        let none = |_| {
            n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            async { Ran::Absent }
        };
        assert_eq!(gpu_csv(none).await, "");
        assert_eq!(n.into_inner(), 1);
    }
}

//! llama — aipro's own text engine: one server process per loaded model, placed by the GPU referee
//! and KEPT loaded: a model only goes when a request for another model needs its room, or when
//! you unload it (a load takes seconds to minutes; freeing it "because it was idle" is a reload the
//! next request pays for). Serves every GGUF on disk (aipro's own, LM Studio's) and downloads a
//! default per task when none can. Binary: adopts a working local build, else downloads the
//! official release (CUDA on NVIDIA, Vulkan on other GPUs, else CPU).
//!
//! The runner per model: Basalt on a Blackwell card (built) for an official Inkling 2 Mini or Muse
//! Glimmer 1.5 file (its pack verified) and for Basalt's own Qwen4-35B-A3B packs (listed as models of their own); TensorFold
//! on a Blackwell card for Qwen4-35B-A3B FITQ packs (listed by their folder, the engine and the
//! drafter here); Strata for the Qwen3.8-Flash-Next files it has kernels for (built); else
//! llama.cpp, its layers placed from the GGUF header, and a load that still runs out of memory
//! retried smaller (the fit ladder, what worked remembered).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Cap, Mode, Output};
use aipro_io::paths::{self, Place, StoreScan, files_in};
use aipro_io::proc::{GRACE, POLICY, Proc, Spawn, engine_cpus, failure_from_log, free_port};
use aipro_media::catalog::{Engine as CatalogEngine, Gpus, llama_assets, total_b};
use aipro_pick::defaults::keeps_small;
use aipro_pick::events::EvKind;
use aipro_pick::models::{FileSize, Gguf, Model, Phase, RuntimeId, SHARD, Store, group_gguf, tasks_of, vram_need};
use aipro_runners::basalt::{
    BasaltModel, basalt_args, basalt_cards, basalt_model, basalt_need_b, basalt_plan, is_basalt_pack,
};
use aipro_runners::fitq::{
    DRAFTER, MAX_CONTEXT as FITQ_MAX_CONTEXT, PLE_ANON_RAM_B, fitq_args, fitq_cache_gib, fitq_env, fitq_healthy,
    fitq_need_b, fitq_pack, fitq_parallel, fitq_parallel_suggestion, fitq_plan, fitq_run, fitq_sees,
};
use aipro_runners::gguf::{GgufError, GgufHead, Layout, layout_of, parse_gguf};
use aipro_runners::hw::{GB, reserve_of, usable_of};
use aipro_runners::llama_plan::{
    Fault, Fit, MAX_TRIES, PARALLEL, Plan, fault_of, fits_gpus, full_b, load_pct, next_fit, plan, plan_args,
};
use aipro_runners::strata::{
    StrataModel, strata_args, strata_context_for, strata_model, strata_need_b_for, strata_pack_gb, strata_plan_for,
    strata_reserve_mib,
};
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::plain::plain;
use regex::Regex;
use serde_json::Value;

use crate::acquire::entries;
use crate::cublas::{cublas13, cublas13_lib_path, lib_path};
use crate::download::{download, downloading, fetch_entry, sha256_file, untar};
use crate::engines::Engine;
use crate::events::event;
use crate::fitq_engine::{disk_ok, fitq_full, full_bin, remember_disk_bad};
use crate::flight::{Flights, Say};
use crate::room::{Planner, Room, Turn, ensure_room_on, hybrid_ended};
use crate::run::{Progress, RunCtx, open_ai};
use crate::update;
use crate::{BoxFut, LOOPBACK, NET, exists, lock, now_ms, pool, tool};

const SERVED: [Cap; 4] = [Cap::Text, Cap::Translate, Cap::Classify, Cap::Vision];
/// What a GPU in a split keeps for its own buffers.
const SPLIT_HEAD_B: u64 = 2 * GB;

fn engine_dir() -> PathBuf {
    paths::home().join("engines").join("llama")
}

/// llama.master's builds: aipro adopts its llama.cpp, runs its Strata and Basalt in place.
static BUILDS: LazyLock<PathBuf> =
    LazyLock::new(|| std::env::home_dir().unwrap_or_else(|| ".".into()).join(".llama-master/data/files/builds"));

/// A model that may drive an agent asks for 512K tokens (agents send whole repos and work for
/// hours): each engine takes the most it can (TensorFold 256K, Strata up to 512K with rope
/// scaling, a GGUF its trained window, llama.cpp's ladder halves it when it runs out of memory). It is loaded at that once and
/// serves shorter asks as they come, never restarted for them. A default for a fixed-shape job
/// (`keeps_small`: Hy-MT2, gemma-3) gets 16K: Hy-MT2 at 64K no longer fits one GPU, gemma-3 12B
/// outgrows its estimate. A Basalt pack takes its own (`BasaltModel::ctx`, measured).
const AGENT_CTX: u64 = 524_288;
fn ctx_for(id: &str, path: &str, cap: u64) -> u64 {
    let most = if let Some(m) = basalt_model(path) {
        m.ctx
    } else if keeps_small(id) {
        16_384
    } else if fitq_pack(path).is_some() {
        FITQ_MAX_CONTEXT
    } else {
        AGENT_CTX
    };
    most.min(cap)
}

/// The panel's context size.
fn ctx_cap() -> u64 {
    POLICY.read().unwrap_or_else(|e| e.into_inner()).ctx
}

// ── runners ───────────────────────────────────────────────────────────

/// llama.master's Strata build, run in place (AIPRO_STRATA_ROOT, else its default build folder):
/// its launcher sets up the model once, then becomes Strata's server.
static STRATA: LazyLock<PathBuf> = LazyLock::new(|| match std::env::var_os("AIPRO_STRATA_ROOT") {
    Some(p) => p.into(),
    None => update::current("strata").unwrap_or_else(|| BUILDS.join("source-fork-Niko1221_Strata-cuda")),
});

/// Strata 0.2.16 moved setup, its venv and the server into `terminal/`.
async fn strata_work() -> PathBuf {
    if exists(STRATA.join("terminal/setup.py")).await { STRATA.join("terminal") } else { STRATA.clone() }
}

async fn strata_built() -> bool {
    exists(STRATA.join("llama-master-strata")).await && exists(strata_work().await.join(".venv/bin/python")).await
}

/// llama.master's folder for its Basalt build.
const BASALT_BUILT: &str = "source-fork-jesdga95_basalt-cuda";

/// Basalt: AIPRO_BASALT_ROOT, else what `--update-runtimes` installed, else
/// llama.master's build in its default folder: `bin/basalt
/// serve` becomes its Python server, which starts the engine. Runs the pack that build verified
/// (`<pack>.ok`).
static BASALT: LazyLock<PathBuf> = LazyLock::new(|| match std::env::var_os("AIPRO_BASALT_ROOT") {
    Some(p) => p.into(),
    None => update::current("basalt").unwrap_or_else(|| BUILDS.join(BASALT_BUILT)),
});

/// A pack's quantisation, from its name (`…-NVFP4.basalt` → `NVFP4`).
fn pack_quant(pack: &Path) -> String {
    let stem = pack.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    stem.rsplit('-').next().unwrap_or("").to_owned()
}

/// Basalt is here and built.
async fn basalt_built() -> bool {
    exists(BASALT.join("bin/basalt")).await && exists(BASALT.join(".venv/bin/python")).await
}

/// Where Basalt packs are looked for, besides aipro's own store: the Basalt build's packs, and
/// the folders models are commonly kept in (llama.master's own model folders).
fn pack_dirs() -> Vec<(PathBuf, u32)> {
    let home = std::env::home_dir().unwrap_or_else(|| ".".into());
    vec![
        (paths::models(), 5),
        (BASALT.join("packs"), 0),
        // the packs llama.master built stay usable beside a newer Basalt
        (BUILDS.join(BASALT_BUILT).join("packs"), 0),
        (PathBuf::from("/opt/models"), 2),
        (home.join("models"), 2),
        (home.join(".local/share/models"), 2),
    ]
}

/// The Basalt packs on disk, once each (by their real path); one in the build's own `packs`
/// folder only once the build verified it (`<pack>.ok`).
async fn basalt_packs() -> Vec<Gguf> {
    let mut seen = BTreeSet::new();
    let mut out = vec![];
    let builds = [BASALT.join("packs"), BUILDS.join(BASALT_BUILT).join("packs")];
    for (dir, depth) in pack_dirs() {
        let verify = builds.contains(&dir);
        for f in files_in(dir, depth, |n| n.ends_with(".basalt")).await {
            let path = f.path.to_string_lossy().into_owned();
            if verify && !exists(format!("{path}.ok")).await {
                continue;
            }
            let real = tokio::fs::canonicalize(&f.path).await.unwrap_or_else(|_| f.path.clone());
            if !is_basalt_pack(&path) || !seen.insert(real) {
                continue;
            }
            let name = f.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let quant = pack_quant(&f.path);
            out.push(Gguf { name, path, size_b: f.size_b, mmproj: None, draft: None, quant, sees: true });
        }
    }
    out
}

/// A model's id: its runner's name when only that runner reads the file (`basalt/<pack>`,
/// `tensorfold/<pack>`), else `llama/<name>` (llama.cpp or Strata, whichever this machine has:
/// the id stays the same).
fn model_id(g: &Gguf) -> String {
    let runner = match () {
        _ if is_basalt_pack(&g.path) => "basalt",
        _ if fitq_pack(&g.path).is_some() => "tensorfold",
        _ => "llama",
    };
    format!("{runner}/{}", g.name)
}

/// A file only its own engine reads (no llama.cpp header): a Basalt or a FITQ pack.
fn is_pack(path: &str) -> bool {
    is_basalt_pack(path) || fitq_pack(path).is_some()
}

/// TensorFold's commit the FITQ recipe was measured with.
const FITQ_ENGINE_ID: &str = "1b61bf0da";

/// The XDG data home (`~/.local/share`), where FITQ engines and packs are commonly kept.
fn data_home() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap_or_else(|| ".".into()).join(".local/share"))
}

/// `$AIPRO_FITQ_BIN`, if set.
fn fitq_named() -> Option<PathBuf> {
    std::env::var_os("AIPRO_FITQ_BIN").filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Remember that the resolved FITQ engine binary's disk prompt tier failed its probe with a
/// DFlash2 stream, so the next load skips it; a new binary size or mtime clears the marker.
fn remember_fitq_disk_bad() {
    let legacy = |root: PathBuf| root.join("fitq/engine").join(FITQ_ENGINE_ID).join("tensorfold-native");
    let mut bins = vec![full_bin(), legacy(paths::home().join("engines")), legacy(data_home())];
    bins.extend(fitq_named());
    for b in bins {
        if b.is_file() {
            remember_disk_bad(&b);
        }
    }
}

/// `tensorfold-native`: AIPRO_FITQ_BIN, else aipro's full release, else aipro's own, else where a
/// FITQ app put it (those two without `lib/`: no structured output, tool calls or JPEG/WebP).
async fn fitq_bin() -> Option<PathBuf> {
    let at = |root: PathBuf| root.join("fitq/engine").join(FITQ_ENGINE_ID).join("tensorfold-native");
    let found = [full_bin(), at(paths::home().join("engines")), at(data_home())];
    for b in fitq_named().into_iter().chain(found) {
        if exists(&b).await {
            return Some(b);
        }
    }
    None
}

/// The drafter a FITQ pack runs with: beside the pack's folder, else in the data home.
async fn fitq_drafter(path: &str) -> Option<PathBuf> {
    let beside = Path::new(path).parent()?.parent().map(|d| d.join(DRAFTER));
    for d in beside.into_iter().chain([data_home().join("fitq").join(DRAFTER)]) {
        if exists(d.join("drafter.fitq")).await {
            return Some(d);
        }
    }
    None
}

/// Where FITQ packs are looked for: aipro's store, then the folders they are commonly kept in.
fn fitq_dirs() -> Vec<(PathBuf, u32)> {
    let home = std::env::home_dir().unwrap_or_else(|| ".".into());
    vec![
        (paths::models(), 5),
        (PathBuf::from("/opt/models"), 2),
        (home.join("models"), 2),
        (data_home().join("fitq"), 1),
    ]
}

/// The FITQ packs on disk, once each (by their real path): listed by their folder's name.
async fn fitq_packs() -> Vec<Gguf> {
    let mut seen = BTreeSet::new();
    let mut out = vec![];
    for (dir, depth) in fitq_dirs() {
        for f in files_in(dir, depth, |n| n.ends_with(".fitq")).await {
            let path = f.path.to_string_lossy().into_owned();
            let Some(name) = fitq_pack(&path).map(String::from) else { continue };
            let real = tokio::fs::canonicalize(&f.path).await.unwrap_or_else(|_| f.path.clone());
            if seen.insert(real) {
                let config = f.path.with_file_name("config.json");
                let sees = tokio::fs::read_to_string(config).await.is_ok_and(|c| fitq_sees(&c));
                out.push(Gguf { name, path, size_b: f.size_b, mmproj: None, draft: None, quant: "FITQ".into(), sees });
            }
        }
    }
    out
}

/// Who serves a model file.
#[derive(Debug, Clone, PartialEq)]
enum Runner {
    Llama,
    Strata(StrataModel),
    Basalt(&'static BasaltModel),
    Fitq,
}

impl Runner {
    /// An engine of its own (it places and sizes itself: no plan, no ladder).
    fn own(&self) -> Option<&'static str> {
        match self {
            Runner::Llama => None,
            Runner::Strata(_) => Some("Strata"),
            Runner::Basalt(_) => Some("Basalt"),
            Runner::Fitq => Some("TensorFold"),
        }
    }
}

/// The runner for `path` on a `kind` build: Strata for a file it has kernels for, Basalt for its
/// models when a card it is built for (Blackwell) is here — each only when built — else
/// llama.cpp. A Basalt pack is Basalt's whatever llama.cpp build is here (llama.cpp can't read
/// it: without Basalt it is not listed); a FITQ pack is TensorFold's, on a Blackwell card, with its
/// engine and drafter here (`fitq_built`). `caps`: each NVIDIA card's (index, compute_cap). Pure.
fn runner(
    kind: Kind,
    path: &str,
    caps: &[(String, String)],
    strata_built: bool,
    basalt_built: bool,
    fitq_built: bool,
) -> Runner {
    if fitq_pack(path).is_some() {
        return if fitq_built && !blackwell(caps).is_empty() { Runner::Fitq } else { Runner::Llama };
    }
    let basalt = basalt_model(path).filter(|_| basalt_built && !blackwell(caps).is_empty());
    if kind != Kind::Cuda && !is_basalt_pack(path) {
        return Runner::Llama;
    }
    // A file that only names a Strata pack (an unofficial quantisation of
    // Inkling, or a fine-tune's stand-in) stays llama.cpp's: only a pack that
    // is itself on disk is listed and run.
    let strata = strata_model(path).filter(|m| strata_pack_gb(m).is_none() || path.ends_with(".strata"));
    match (strata, basalt) {
        (Some(m), _) if strata_built => Runner::Strata(m),
        (_, Some(m)) => Runner::Basalt(m),
        _ => Runner::Llama,
    }
}

/// The GPU ids Basalt runs on.
fn blackwell(caps: &[(String, String)]) -> Vec<String> {
    let c: Vec<(&str, &str)> = caps.iter().map(|(n, c)| (n.as_str(), c.as_str())).collect();
    basalt_cards(&c).into_iter().map(|n| format!("nvidia:{n}")).collect()
}

/// [`runner`], its builds looked at only for the files they run.
async fn runner_of(kind: Kind, path: &str, caps: &[(String, String)]) -> Runner {
    let cuda = kind == Kind::Cuda;
    let strata_model_here = strata_model(path).filter(|m| strata_pack_gb(m).is_none() || path.ends_with(".strata"));
    let strata = cuda && strata_model_here.is_some() && strata_built().await;
    let basalt = basalt_model(path).is_some() && basalt_built().await;
    let fitq = fitq_pack(path).is_some() && fitq_bin().await.is_some() && fitq_drafter(path).await.is_some();
    runner(kind, path, caps, strata, basalt, fitq)
}

// ── binary ────────────────────────────────────────────────────────────

/// Build kinds, best first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Cuda,
    Vulkan,
    Cpu,
}

#[derive(Debug, Clone, PartialEq)]
struct Bin {
    path: String,
    kind: Kind,
    adopted: bool,
}

/// None: not looked for yet; Some(None): none found.
static BIN: Mutex<Option<Option<Chosen>>> = Mutex::new(None);

/// The binary and when it was chosen. A check fails on a busy disk or a wedged driver, not only
/// on a broken build: a choice is made again after `RECHECK`, so a CUDA build that lost one
/// check is not lost for the life of aipro.
#[derive(Clone)]
struct Chosen {
    bin: Bin,
    at: Instant,
}

const RECHECK: Duration = Duration::from_secs(600);

impl Chosen {
    fn current(&self, now: Instant) -> bool {
        now.duration_since(self.at) < RECHECK
    }
}

/// The choice as it stands: None when it is to be made (again).
fn chosen() -> Option<Option<Bin>> {
    let now = Instant::now();
    match lock(&BIN).clone() {
        Some(Some(c)) if c.current(now) => Some(Some(c.bin)),
        Some(None) => Some(None),
        _ => None,
    }
}

/// Keep `b` as the choice from now on.
fn choose(b: Option<Bin>) {
    *lock(&BIN) = Some(b.map(|bin| Chosen { bin, at: Instant::now() }));
}

fn kind_of(p: &str) -> Kind {
    let p = p.to_lowercase();
    if p.contains("cuda") {
        Kind::Cuda
    } else if p.contains("vulkan") {
        Kind::Vulkan
    } else {
        Kind::Cpu
    }
}

/// Own install first, then a working build another app made (adopted in place); CUDA builds only
/// with an NVIDIA driver; a mainline build over a PR's. Pure.
fn ranked(own: Vec<String>, adopt: Vec<String>, nvidia: bool) -> Vec<Bin> {
    let all = own.into_iter().map(|p| (p, false)).chain(adopt.into_iter().map(|p| (p, true)));
    let mut bins: Vec<Bin> = all
        .map(|(path, adopted)| Bin { kind: kind_of(&path), path, adopted })
        .filter(|b| nvidia || b.kind != Kind::Cuda)
        .collect();
    bins.sort_by_key(|b| {
        let name = build_name(&b.path);
        (b.adopted, b.kind, std::cmp::Reverse(release_of(name)), !name.contains("master"))
    });
    bins
}

/// A downloaded release's number (`b13710-cuda` → 13710), 0 for any other build. Pure.
fn release_of(name: &str) -> u64 {
    name.strip_prefix('b').and_then(|n| n.split('-').next()?.parse().ok()).unwrap_or(0)
}

/// The build's own folder name (`<…>/builds/<name>/…`, else the binary's folder): never the whole
/// path, whose `.llama-master` made every build look like master. Pure.
fn build_name(path: &str) -> &str {
    let mut parts = path.split('/');
    let under_builds = parts.by_ref().skip_while(|c| *c != "builds").nth(1);
    under_builds.unwrap_or_else(|| path.rsplit('/').nth(1).unwrap_or(""))
}

/// Every `llama-server` file under `dir`, `depth` folders down (links not followed).
fn find_servers(dir: &Path, depth: u32) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut out = vec![];
    for e in rd.flatten() {
        let Ok(t) = e.file_type() else { continue };
        if t.is_file() && e.file_name() == "llama-server" {
            out.push(e.path().to_string_lossy().into_owned());
        } else if t.is_dir() && depth > 0 {
            out.extend(find_servers(&e.path(), depth - 1));
        }
    }
    out
}

/// Whether an engine binary runs here (`--version` exits 0) — through Proc like every engine
/// process, and bounded: a wedged GPU driver can hang it.
async fn works(path: &str) -> bool {
    static N: AtomicU64 = AtomicU64::new(0);
    let p = Proc::new(format!("llama-check-{}", N.fetch_add(1, Ordering::Relaxed)), paths::run(), None);
    let ok = p.start(path, &["--version"], Spawn::default()).await.is_ok()
        && tokio::time::timeout(Duration::from_secs(60), p.wait()).await == Ok(Some(0)); // a busy disk is slow, not broken
    p.stop(GRACE).await;
    ok
}

async fn nvidia() -> bool {
    let smi = tool("nvidia-smi", &["--version"], Duration::from_secs(10)).await;
    smi.is_some_and(|o| o.status.success()) || exists("/proc/driver/nvidia").await
}

async fn find_bin() -> Option<Bin> {
    let (own, adopt) =
        tokio::task::spawn_blocking(|| (find_servers(&engine_dir().join("bin"), 3), find_servers(&BUILDS, 3)))
            .await
            .ok()?;
    for b in ranked(own, adopt, nvidia().await) {
        if works(&b.path).await {
            return Some(b);
        }
    }
    None
}

async fn cuda_level() -> f64 {
    static VERSION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"CUDA Version: ([0-9]+\.[0-9]+)").unwrap());
    let Some(out) = tool("nvidia-smi", &[], Duration::from_secs(10)).await else { return 0.0 };
    let text = String::from_utf8_lossy(&out.stdout);
    VERSION.captures(&text).and_then(|c| c[1].parse().ok()).unwrap_or(0.0)
}

async fn install(say: Say<Progress>) -> Result<Bin, String> {
    say(Progress::new("install", Some(-1.0), Some("finding llama.cpp release".into())));
    let rels: Vec<Value> = NET
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^b[0-9]+$").unwrap());
    let assets = |r: &Value| r["assets"].as_array().cloned().unwrap_or_default();
    let rel = rels
        .iter()
        .find(|r| TAG.is_match(r["tag_name"].as_str().unwrap_or("")) && !assets(r).is_empty())
        .ok_or("no llama.cpp release with binaries found on GitHub")?;
    let (tag, all) = (rel["tag_name"].as_str().unwrap_or(""), assets(rel));
    let names: Vec<String> = all.iter().filter_map(|a| a["name"].as_str().map(String::from)).collect();
    let gpus = Gpus { cuda: cuda_level().await, other: exists("/sys/module/amdgpu").await };
    let names = llama_assets(&names, gpus);
    if names.is_empty() {
        return Err(format!("llama.cpp {tag} has no build for this machine"));
    }
    // the folder names the build's kind (`kind_of`): the archive's own folders do not
    let kind = format!("{:?}", kind_of(&names[0])).to_lowercase();
    let dir = engine_dir().join("bin").join(format!("{tag}-{kind}"));
    if let Some(b) = working_in(&dir).await {
        choose(Some(b.clone()));
        return Ok(b);
    }
    // unpacked aside, put in place whole: an install cut short is never taken for one
    let new = engine_dir().join("dl").join(format!("{tag}-{kind}"));
    let _ = tokio::fs::remove_dir_all(&new).await;
    let picked: Vec<&Value> = names.iter().filter_map(|n| all.iter().find(|a| a["name"] == n.as_str())).collect();
    let total: u64 = picked.iter().map(|a| a["size"].as_u64().unwrap_or(0)).sum();
    let mut done = 0;
    for a in picked {
        let name = a["name"].as_str().unwrap_or("");
        let tgz = engine_dir().join("dl").join(name);
        let note = format!("llama.cpp {tag} · {name}");
        let got = |n: u64, _| {
            let pct = if total > 0 { (done + n) as f64 / total as f64 } else { -1.0 };
            say(Progress::new("install", Some(pct), Some(note.clone())));
        };
        download(a["browser_download_url"].as_str().unwrap_or(""), &tgz, &got).await?;
        done += a["size"].as_u64().unwrap_or(0);
        if let Some(want) = a["digest"].as_str().and_then(|d| d.strip_prefix("sha256:")) {
            let file = tgz.clone();
            let sum = tokio::task::spawn_blocking(move || sha256_file(&file)).await.map_err(|e| e.to_string())?;
            if sum.map_err(|e| format!("{}: {e}", tgz.display()))? != want {
                let _ = tokio::fs::remove_file(&tgz).await;
                return Err(format!("{name}: not the file GitHub lists (SHA-256 differs)"));
            }
        }
        untar(&tgz, &new).await?;
        tokio::fs::remove_file(&tgz).await.map_err(|e| format!("{}: {e}", tgz.display()))?;
    }
    // GitHub's CUDA archives unpack under their own top-level folders
    // (`llama-bNNNN/`, `cudart-llama-bNNNN-.../`): put their files together
    // so the binary's `$ORIGIN` RUNPATH finds the runtime beside its libraries.
    flatten_roots(&new);
    let e = |e: std::io::Error| format!("{}: {e}", dir.display());
    let _ = tokio::fs::remove_dir_all(&dir).await; // one that does not run, else it was used
    tokio::fs::create_dir_all(engine_dir().join("bin")).await.map_err(e)?;
    tokio::fs::rename(&new, &dir).await.map_err(e)?;
    let Some(b) = working_in(&dir).await else {
        let _ = tokio::fs::remove_dir_all(&dir).await;
        return Err(format!("llama.cpp {tag}: its llama-server does not run here"));
    };
    choose(Some(b.clone()));
    Ok(b)
}

/// Move the contents of the release archives' top-level `llama-*` and
/// `cudart-*` folders into `dir`, merging them (the GPU runtime goes beside
/// `libggml-cuda.so` so its `$ORIGIN` RUNPATH finds it). Best effort.
fn flatten_roots(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let roots: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with("llama-") || n.starts_with("cudart-")
        })
        .map(|e| e.path())
        .collect();
    for root in roots {
        let Ok(inner) = std::fs::read_dir(&root) else { continue };
        for e in inner.flatten() {
            let to = dir.join(e.file_name());
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                let _ = std::fs::create_dir_all(&to);
                if let Ok(sub) = std::fs::read_dir(e.path()) {
                    for f in sub.flatten() {
                        let _ = std::fs::rename(f.path(), to.join(f.file_name()));
                    }
                }
            } else {
                let _ = std::fs::remove_file(&to);
                let _ = std::fs::rename(e.path(), &to);
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// The release unpacked in `dir`, when its server runs.
async fn working_in(dir: &Path) -> Option<Bin> {
    let path = find_servers(dir, 3).into_iter().next()?;
    works(&path).await.then(|| Bin { kind: kind_of(&path), path, adopted: false })
}

/// `--update-runtimes`: the newest release, beside the ones here.
pub(crate) async fn update(say: &(dyn Fn(&str) + Send + Sync)) -> Result<String, String> {
    say("llama.cpp: looking for the newest release…");
    let b = install(std::sync::Arc::new(|_| {})).await?;
    Ok(format!("{} ready", build_name(&b.path)))
}

static INSTALL: Flights<Bin, Progress> = Flights::new();

/// The binary a request runs: the one found, else found now, else installed (one install for all).
async fn bin_for_run(ctx: &RunCtx) -> Result<Bin, String> {
    if let Some(Some(b)) = chosen() {
        return Ok(b);
    }
    let job = |say| async move {
        match find_bin().await {
            Some(b) => {
                choose(Some(b.clone()));
                Ok(b)
            }
            None => install(say).await,
        }
    };
    INSTALL.join("llama", job, |p| (ctx.progress)(p)).await
}

// ── models ────────────────────────────────────────────────────────────

/// path → whose file.
static STORES: LazyLock<Mutex<HashMap<String, Place>>> = LazyLock::new(Mutex::default);

type Scan = fn() -> BoxFut<'static, Result<Vec<Gguf>, String>>;

/// The GGUFs in aipro's store: its own downloads + links to LM Studio's and Ollama's.
static GGUFS: LazyLock<StoreScan<Vec<Gguf>, Scan>> = LazyLock::new(|| {
    StoreScan::new(|| {
        Box::pin(async {
            let files = files_in(paths::models(), 5, |n| n.ends_with(".gguf")).await;
            let files: Vec<FileSize> = files
                .into_iter()
                .map(|f| FileSize { path: f.path.to_string_lossy().into_owned(), size_b: f.size_b })
                .collect();
            let mut found = group_gguf(&files);
            found.extend(basalt_packs().await);
            found.extend(fitq_packs().await);
            for g in &found {
                let p = paths::place(Path::new(&g.path)).await;
                lock(&STORES).insert(g.path.clone(), p);
            }
            Ok(found)
        })
    })
});

fn tasks_for(g: &Gguf) -> Vec<Cap> {
    let caps: &[&str] = if g.mmproj.is_some() || g.sees { &["vision"] } else { &[] };
    tasks_of(&g.name, caps).into_iter().filter(|t| SERVED.contains(t)).collect()
}

/// GPU memory while serving: weights + KV cache for its context + buffers.
fn need(size_b: u64) -> u64 {
    (size_b as f64 * 1.1 + 2.5 * GB as f64) as u64
}

// ── layout: what the planner reads from the file ──────────────────────

/// More than any header: a broken file asks for all of itself, 100 GB into RAM.
const HEAD_MAX_B: u64 = 512 << 20;

/// A GGUF header, read in growing chunks (a big vocabulary is MBs).
fn head_of(path: &Path) -> Result<GgufHead, String> {
    use std::io::Read as _;
    let e = |e: std::io::Error| format!("{}: {e}", path.display());
    let size = std::fs::metadata(path).map_err(e)?.len();
    let mut n: u64 = 8 << 20;
    loop {
        let mut buf = vec![];
        std::fs::File::open(path).map_err(e)?.take(n.min(size)).read_to_end(&mut buf).map_err(e)?;
        match parse_gguf(&buf, size) {
            Err(GgufError::Short) if n < size && n < HEAD_MAX_B => n *= 4,
            r => return r.map_err(|e| e.to_string()),
        }
    }
}

/// The model's layout, every shard read; None when a header cannot be.
fn read_layout(g: &Gguf) -> Option<Layout> {
    let dir = Path::new(&g.path).parent()?;
    let own = |n: &str| n.strip_suffix(".gguf").is_some_and(|s| SHARD.replace(s, "") == g.name);
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| own(&e.file_name().to_string_lossy()))
        .map(|e| e.path())
        .collect();
    files.sort();
    let heads: Result<Vec<GgufHead>, String> = files.iter().map(|f| head_of(f)).collect();
    heads.ok().map(|h| layout_of(&h))
}

/// First shard and the size of all → layout (None: unreadable); read once per size: shards still
/// arriving, or a replaced file, are read again.
type Known = HashMap<(String, u64), Option<Arc<Layout>>>;
static KNOWN: LazyLock<Mutex<Known>> = LazyLock::new(Mutex::default);
static LAYOUTS: Flights<Option<Arc<Layout>>, ()> = Flights::new();

async fn layout_for(g: &Gguf) -> Option<Arc<Layout>> {
    if let Some(l) = lock(&KNOWN).get(&(g.path.clone(), g.size_b)) {
        return l.clone();
    }
    let g = g.clone();
    let key = format!("{} {}", g.path, g.size_b);
    let job = move |_| async move {
        let path = (g.path.clone(), g.size_b);
        let l = tokio::task::spawn_blocking(move || read_layout(&g)).await.ok().flatten().map(Arc::new);
        lock(&KNOWN).insert(path, l.clone());
        Ok(l)
    };
    LAYOUTS.join(&key, job, |_| {}).await.ok().flatten()
}

async fn size_of(p: Option<&str>) -> u64 {
    match p {
        Some(p) => tokio::fs::metadata(p).await.map_or(0, |m| m.len()),
        None => 0,
    }
}

// ── servers ───────────────────────────────────────────────────────────

struct Srv {
    proc: Proc,
    port: u16,
    ready: AtomicBool,
    /// When its load began.
    since: u64,
    plan: Option<Plan>,
    /// GPU ids it is on.
    gpus: Vec<String>,
    /// The model name it answers to (its `/v1/models`): Strata and Basalt refuse any other.
    served: std::sync::OnceLock<String>,
    /// The context it was started with, in tokens (0 until then).
    ctx: AtomicU64,
}

/// model id → server (loading or loaded).
static SERVERS: LazyLock<Mutex<HashMap<String, Arc<Srv>>>> = LazyLock::new(Mutex::default);
/// How long each model's last load took here: its next load's progress.
static LAST_LOAD: LazyLock<Mutex<HashMap<String, u64>>> = LazyLock::new(Mutex::default);
/// One load per model, shared by every request for it.
static STARTS: Flights<Arc<Srv>, Progress> = Flights::new();

/// llama-server answers /health once loaded (it refuses before). Strata and Basalt answer 200 as
/// soon as they listen, `loaded: false` until the weights and the cache are up: only `loaded:
/// true` is ready to serve. TensorFold says `status: "ok"` (`fitq_healthy`).
async fn healthy(port: u16, r: &Runner) -> bool {
    let res = LOOPBACK.get(format!("http://127.0.0.1:{port}/health")).timeout(Duration::from_secs(2)).send().await;
    match res {
        Ok(res) if res.status().is_success() => match r {
            Runner::Llama => true,
            Runner::Fitq => res.json::<Value>().await.is_ok_and(|h| fitq_healthy(&h)),
            _ => res.json::<Value>().await.is_ok_and(|h| h["loaded"] == Value::Bool(true)),
        },
        _ => false,
    }
}

/// The model name a server answers to: the first of its `/v1/models`.
async fn served(port: u16) -> Option<String> {
    let r = LOOPBACK.get(format!("http://127.0.0.1:{port}/v1/models")).timeout(Duration::from_secs(5)).send().await;
    let v: Value = r.ok()?.json().await.ok()?;
    v["data"][0]["id"].as_str().map(String::from)
}

/// What a request's load needs to know, owned: the load outlives any one request.
#[derive(Clone)]
struct Load {
    model: Model,
    in_use: Vec<String>,
    b: Bin,
    g: Gguf,
}

/// A load's leftovers, cleared when it fails or is cancelled: its registration, its hybrid slot.
struct Loading {
    id: String,
    srv: Option<Arc<Srv>>,
    armed: bool,
}

impl Drop for Loading {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(s) = &self.srv {
            let mut m = lock(&SERVERS);
            if m.get(&self.id).is_some_and(|x| Arc::ptr_eq(x, s)) {
                m.remove(&self.id);
            }
        }
        hybrid_ended(&self.id);
    }
}

/// A failed load: what ran out (for the ladder), and why.
type Failed = (Option<Fault>, String);

/// Start a model's server; on CUDA its layers placed by the planner, and a load that runs out of
/// memory retried with what the ladder changes — what worked is remembered for its next load.
async fn start_server(load: Load, say: Say<Progress>) -> Result<Arc<Srv>, String> {
    let id = load.model.id.clone();
    if let Some(s) = lock(&SERVERS).get(&id).filter(|s| s.ready.load(Ordering::SeqCst) && s.proc.running()) {
        return Ok(s.clone()); // the load before this one's finished it
    }
    let pool = pool()?;
    let l = if is_pack(&load.g.path) { None } else { layout_for(&load.g).await };
    let r = runner_of(load.b.kind, &load.g.path, &pool.caps()).await;
    // llama.cpp is bounded by the GGUF's trained window; Strata and Basalt
    // place and size themselves (Strata extends Flash-Next past 262,144 with
    // rope scaling), so their own context rules have the last word.
    let base = ctx_for(&id, &load.g.path, ctx_cap());
    let base = if r == Runner::Llama {
        base.min(l.as_ref().map(|l| l.ctx_train).filter(|&t| t > 0).unwrap_or(u64::MAX))
    } else {
        base
    };
    // The ladder's memory is llama.cpp's: Strata and Basalt place and size themselves, so a context
    // a past llama.cpp load had to shrink to does not apply to them.
    let was = if r == Runner::Llama { pool.fit(&id) } else { None };
    let mut fit = was.map_or(Fit { ctx: base, extra_b: 0 }, |w| Fit { ctx: w.ctx.min(base), ..w });
    let mut fitq_disk = r == Runner::Fitq;
    let mut parallel_cap: Option<u32> = None;
    for tries in 0.. {
        let (fault, err) = match try_start(&load, &r, l.as_deref(), fit, &say, fitq_disk, parallel_cap).await? {
            Ok(srv) => {
                let plain = fit.ctx == base && fit.extra_b == 0;
                let changed = if plain { was.is_some() } else { was != Some(fit) };
                if changed {
                    pool.remember_fit(&id, (!plain).then_some(fit));
                }
                return Ok(srv);
            }
            Err(f) => f,
        };
        // Too many streams for the room this card leaves: the engine names the count that fits.
        if r == Runner::Fitq
            && let Some(n) = fitq_parallel_suggestion(&err)
            && parallel_cap.is_none_or(|old| n < old)
        {
            parallel_cap = Some(n);
            let note = format!("too many streams for this card — trying --parallel {n}");
            event(&id, EvKind::Retry, &note);
            say(Progress::new("load", Some(-1.0), Some(note)));
            continue;
        }
        // TensorFold 1b61bf0da's disk-tier probe hashes a DFlash2 stream wrongly (ProbeUnmarked):
        // remember it for this binary and retry the same plan with RAM prompt states and Recall.
        if r == Runner::Fitq && fitq_disk && err.contains("ProbeUnmarked") {
            remember_fitq_disk_bad();
            fitq_disk = false;
            let note = "disk prompt cache probe failed — retrying with RAM cache";
            event(&id, EvKind::Retry, note);
            say(Progress::new("load", Some(-1.0), Some(note.into())));
            continue;
        }
        let next = fault
            // only the planner (CUDA) can move weights off the cards
            .filter(|f| l.is_some() && tries < MAX_TRIES && (load.b.kind == Kind::Cuda || *f == Fault::Context))
            .and_then(|f| next_fit(f, fit));
        let Some(next) = next else {
            event(&id, EvKind::Failed, &plain(&err));
            return Err(err);
        };
        let note = match fault {
            Some(Fault::Context) => format!("out of memory at {} tokens of context — trying {}", fit.ctx, next.ctx),
            _ => "out of GPU memory — moving more of the model to RAM".into(),
        };
        event(&id, EvKind::Retry, &note);
        say(Progress::new("load", Some(-1.0), Some(note)));
        fit = next;
    }
    unreachable!()
}

/// One load: room, process, health. Err: it could not start (no room, no process); Ok(Err): it
/// started and failed.
async fn try_start(
    load: &Load,
    r: &Runner,
    l: Option<&Layout>,
    fit: Fit,
    say: &Say<Progress>,
    fitq_disk: bool,
    parallel_cap: Option<u32>,
) -> Result<Result<Arc<Srv>, Failed>, String> {
    let (id, g, b) = (&load.model.id, &load.g, &load.b);
    say(Progress::new("load", Some(-1.0), Some("making room".into())));
    let mut loading = Loading { id: id.clone(), srv: None, armed: true };
    // the vision adapter and the drafter: on the first GPU
    let adapter_b = size_of(g.mmproj.as_deref()).await + size_of(g.draft.as_deref()).await;
    // Basalt and TensorFold bring their own CUDA, whatever llama.cpp was built for.
    let placed = b.kind == Kind::Cuda || matches!(r, Runner::Basalt(_) | Runner::Fitq);
    let room = if placed { Some(make_room(load, r, l, fit, adapter_b).await?) } else { None };
    let (room, turn): (Option<Room>, Option<Turn>) = room.map_or((None, None), |(r, t)| (Some(r), Some(t)));
    let p = room.as_ref().and_then(|r| r.plan.clone());
    let cuda: Vec<&str> = room.iter().flat_map(|r| r.cuda.iter().map(String::as_str)).collect();
    let on: Vec<&str> = match &p {
        Some(p) => cuda.iter().zip(&p.vram_b).filter(|x| *x.1 > 0).map(|x| *x.0).collect(),
        None => cuda.clone(),
    };
    let port = free_port(0);
    let t0 = Instant::now(); // its load began
    static NOISE: LazyLock<Regex> = LazyLock::new(|| Regex::new("GET /health").unwrap());
    let proc = Proc::new(aipro_runners::hw::engine_proc(id), paths::run(), Some(NOISE.clone()));
    // A cancelled load's turn ends when its process is gone (see `Turn::holds`).
    let turn = turn.map(|t| t.holds(proc.clone()));
    let srv = Arc::new(Srv {
        proc: proc.clone(),
        port,
        ready: AtomicBool::new(false),
        since: now_ms(),
        plan: p.clone(),
        gpus: on.iter().map(|n| format!("nvidia:{n}")).collect(),
        served: std::sync::OnceLock::new(),
        ctx: AtomicU64::new(0),
    });
    lock(&SERVERS).insert(id.clone(), srv.clone());
    loading.srv = Some(srv.clone());
    match spawn(&proc, r, b, g, room.as_ref(), &on, fit, port, fitq_disk, parallel_cap).await {
        Ok(ctx) => srv.ctx.store(ctx, Ordering::SeqCst),
        Err(e) => {
            proc.stop(GRACE).await; // it could not start
            return Err(e);
        }
    }
    let own = r.own();
    let (n, s) = (on.len(), if on.len() > 1 { "s" } else { "" });
    let mut note = format!("loading {}{}", g.name, own.map(|o| format!(" with {o}")).unwrap_or_default());
    if n > 0 {
        note += &format!(" on GPU{s} {}", on.join(","));
    }
    let hybrid = p.as_ref().is_some_and(|p| p.hybrid);
    if let Some(p) = p.as_ref().filter(|p| p.hybrid) {
        note += &format!(" + {:.0} GB in RAM (hybrid)", p.ram_b as f64 / GB as f64);
    }
    let mut shown = Progress::new("load", None, Some(note));
    shown.p.mode = Some(if hybrid {
        Mode::Hybrid
    } else if b.kind == Kind::Cpu {
        Mode::Ram
    } else {
        Mode::Vram
    });
    shown.p.mode_detail = hybrid.then(|| own.map_or_else(|| "GPU + RAM".into(), |o| format!("{o}: GPU + RAM")));
    shown.fits_gpu = Some(fits_empty(&load.model, l, fit, adapter_b));
    say(shown);
    let used_at = gpu_used(&srv.gpus);
    for i in 0..1_200 {
        if let Some(p) = p.as_ref().filter(|_| i % 2 == 1) {
            let known = lock(&LAST_LOAD).get(id).copied();
            let gpu = gpu_used(&srv.gpus).saturating_sub(used_at);
            let pct = load_pct(t0.elapsed().as_millis() as u64, known, gpu, rss(proc.pid()).await, p);
            say(Progress::new("load", Some(pct), None));
        }
        if healthy(port, r).await {
            if let Some(name) = served(port).await {
                _ = srv.served.set(name);
            }
            srv.ready.store(true, Ordering::SeqCst);
            lock(&LAST_LOAD).insert(id.clone(), t0.elapsed().as_millis() as u64);
            loading.armed = false;
            if let Some(t) = turn {
                t.done();
            }
            return Ok(Ok(srv));
        }
        if !proc.running() {
            let log = proc.log();
            let probe = log.iter().any(|l| l.contains("ProbeUnmarked"));
            let why = failure_from_log(&log);
            let why = if why.is_empty() {
                format!("{} exited loading {}", own.unwrap_or("llama-server"), g.name)
            } else {
                why
            };
            let why = if probe && !why.contains("ProbeUnmarked") { format!("ProbeUnmarked: {why}") } else { why };
            let hint = log.iter().rev().map(String::as_str).find(|l| fitq_parallel_suggestion(l).is_some());
            let why = match hint {
                Some(l) if !why.contains("serve --parallel") && why.is_empty() => l.to_string(),
                Some(l) if !why.contains("serve --parallel") => format!("{why}: {l}"),
                _ => why,
            };
            // Its own check found less room than planned (another process grew meanwhile): "not
            // now", as the referee says it, so it waits or its stand-in serves.
            if own.is_some() && ["MiB available", "out of device memory"].iter().any(|m| why.contains(m)) {
                return Err(format!("busy: {why}"));
            }
            let lines: Vec<&str> = log.iter().map(String::as_str).collect();
            return Ok(Err((if own.is_some() { None } else { fault_of(&lines) }, why))); // places itself: no ladder
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    proc.stop(GRACE).await;
    Ok(Err((None, format!("{} did not finish loading in 10 min", g.name))))
}

/// The referee's room for this load. Strata wants every GPU (it fills each to the reserve): idle
/// models go. Basalt wants one Blackwell card: every expert on it, else (Qwen4) GPU + RAM there
/// (`basalt_plan`, the one decision). The referee knows NVIDIA
/// memory only: a Vulkan build (AMD, Intel) runs on its GPU unrefereed, a CPU build on none.
async fn make_room(
    load: &Load,
    r: &Runner,
    l: Option<&Layout>,
    fit: Fit,
    adapter_b: u64,
) -> Result<(Room, Turn), String> {
    let (id, in_use) = (load.model.id.as_str(), &load.in_use);
    match r {
        Runner::Basalt(m) => {
            let cards = blackwell(&pool()?.caps());
            let m = &m.at_most(fit.ctx);
            let plan = |free: &[u64], ram_b: u64| basalt_plan(m, free, ram_b);
            let planner = Planner { id, plan: &plan };
            ensure_room_on(basalt_need_b(m), in_use, None, false, Some(&planner), Some(&cards)).await
        }
        Runner::Fitq => {
            let cards = blackwell(&pool()?.caps());
            let sees = load.g.sees;
            let plan = move |free: &[u64], ram_b: u64| fitq_plan(free, ram_b, fit.ctx, sees);
            let planner = Planner { id, plan: &plan };
            ensure_room_on(fitq_need_b(sees), in_use, None, false, Some(&planner), Some(&cards)).await
        }
        Runner::Strata(m) => {
            let size_b = load.model.size_b;
            let need_b = strata_need_b_for(m, size_b);
            let m = (*m).clone();
            let plan = move |free: &[u64], ram_b: u64| strata_plan_for(&m, free, ram_b, size_b);
            ensure_room_on(need_b, in_use, None, true, Some(&Planner { id, plan: &plan }), None).await
        }
        Runner::Llama => {
            let need_b = l.map_or(vram_need(&load.model) as u64, |l| full_b(l, fit.ctx).saturating_add(adapter_b));
            // what the ladder asks back, and the vision adapter on the first GPU
            let planned = |free: &[u64], ram_b: u64| {
                let room: Vec<u64> = free
                    .iter()
                    .enumerate()
                    .map(|(i, f)| f.saturating_sub(fit.extra_b).saturating_sub(if i == 0 { adapter_b } else { 0 }))
                    .collect();
                plan(l?, fit.ctx, &room, ram_b)
            };
            let planner = l.map(|_| Planner { id, plan: &planned });
            ensure_room_on(need_b, in_use, None, true, planner.as_ref(), None).await
        }
    }
}

/// The runner's process, its arguments for this room.
#[allow(clippy::too_many_arguments)]
async fn spawn(
    proc: &Proc,
    r: &Runner,
    b: &Bin,
    g: &Gguf,
    room: Option<&Room>,
    on: &[&str],
    fit: Fit,
    port: u16,
    fitq_disk: bool,
    parallel_cap: Option<u32>,
) -> Result<u64, String> {
    let (hw, reserves) = {
        let p = POLICY.read().unwrap_or_else(|e| e.into_inner());
        (p.hw.clone(), p.reserves.clone())
    };
    let nvidia = || hw.gpus.iter().filter(|x| x.id.starts_with("nvidia:"));
    match r {
        Runner::Strata(m) => {
            // the real folder: Strata's setup indexed that one, not a link
            let real = tokio::fs::canonicalize(&g.path).await.map_err(|e| format!("{}: {e}", g.path))?;
            let reserve = strata_reserve_mib(&nvidia().map(|x| reserve_of(x, &reserves)).collect::<Vec<_>>());
            let ctx = strata_context_for(m, fit.ctx);
            let args = strata_args(&real.to_string_lossy(), m, fit.ctx, reserve, on, port);
            let runs = strata_work().await.join("serve/server.py").to_string_lossy().into_owned();
            let launcher = STRATA.join("llama-master-strata").to_string_lossy().into_owned();
            proc.start(&launcher, &args, Spawn { cwd: Some(STRATA.clone()), runs: Some(runs), ..Spawn::default() })
                .await?;
            Ok(ctx)
        }
        Runner::Basalt(m) => {
            let gpu = *on.first().ok_or("Basalt: no Blackwell card placed")?;
            let reserve = nvidia().find(|x| x.id == format!("nvidia:{gpu}")).map_or(0, |x| reserve_of(x, &reserves));
            let hybrid = room.and_then(|r| r.plan.as_ref()).is_some_and(|p| p.hybrid);
            let m = &m.at_most(fit.ctx);
            let args = basalt_args(m, &g.path, gpu, reserve, hybrid, port);
            let runs = BASALT.join(".venv/bin/python").to_string_lossy().into_owned();
            let cmd = BASALT.join("bin/basalt").to_string_lossy().into_owned();
            // Basalt's prebuilt binary loads cuBLAS 13 dynamically (no CUDA toolkit in its
            // RUNPATH): point the loader at the machine's cuBLAS 13 folder when it has one.
            let env = cublas13_lib_path().map(|p| vec![("LD_LIBRARY_PATH".to_string(), p)]).unwrap_or_default();
            proc.start(&cmd, &args, Spawn { cwd: Some(BASALT.clone()), runs: Some(runs), env, ..Spawn::default() })
                .await?;
            Ok(m.ctx)
        }
        Runner::Fitq => {
            let gpu = *on.first().ok_or("TensorFold: no Blackwell card placed")?;
            let plan = room.and_then(|r| r.plan.as_ref()).ok_or("TensorFold: no plan")?;
            // the full release (its lib/: structured output, tool calls, JPEG/WebP), fetched once
            let bin = match fitq_named() {
                Some(b) => b,
                None => match fitq_full().await {
                    Ok(b) => b,
                    Err(e) => {
                        event(&model_id(g), EvKind::Failed, &format!("engine without its lib/: {e}"));
                        fitq_bin().await.ok_or("TensorFold: tensorfold-native is gone")?
                    }
                },
            };
            let drafter = fitq_drafter(&g.path).await.ok_or("TensorFold: the drafter is gone")?;
            let pack = Path::new(&g.path).parent().ok_or("TensorFold: a pack without its folder")?;
            let profile = paths::home().join("engines/fitq/qwen4exp-40x256.prof");
            if plan.hybrid {
                let dir = profile.parent().unwrap_or(Path::new("."));
                tokio::fs::create_dir_all(dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
                tokio::fs::write(&profile, EXPERT_PROFILE).await.map_err(|e| format!("{}: {e}", profile.display()))?;
            }
            let (ctx, lines) = fitq_run(plan, fit.ctx, g.sees);
            // its image tower needs cuBLASLt 13: without it, text only (the room stays kept)
            let libs = match if g.sees { Some(cublas13().await) } else { None } {
                Some(Ok(dir)) => Some(lib_path(&dir, std::env::var("LD_LIBRARY_PATH").ok().as_deref())),
                Some(Err(e)) => {
                    event(&model_id(g), EvKind::Failed, &format!("images off: {e}"));
                    None
                }
                None => None,
            };
            let free_b = room.and_then(|r| r.free_b.first().copied()).unwrap_or(0);
            let ram_b = room.map_or(0, |r| r.ram_b);
            let parallel = fitq_parallel(plan, ctx, free_b, g.sees);
            let parallel = parallel_cap.map_or(parallel, |cap| parallel.min(cap));
            let cache_gib = fitq_cache_gib(ram_b);
            let cache_dir = paths::home().join("engines").join("fitq").join("prompt-cache");
            let cache_dir = cache_dir.to_string_lossy().into_owned();
            let disk = fitq_disk && disk_ok(&bin);
            let args = fitq_args(
                &pack.to_string_lossy(),
                &drafter.to_string_lossy(),
                ctx,
                parallel,
                cache_gib,
                &cache_dir,
                disk,
                port,
                libs.is_some(),
            );
            let ple_ram = ram_b >= PLE_ANON_RAM_B;
            let env = fitq_env(gpu, plan, lines, &profile.to_string_lossy(), libs.as_deref(), ple_ram);
            proc.start(&bin.to_string_lossy(), &args, Spawn { env, ..Spawn::default() }).await?;
            Ok(ctx)
        }
        Runner::Llama => {
            let mut a: Vec<String> =
                ["-m", &g.path, "--host", "127.0.0.1", "--port", &port.to_string()].map(String::from).into();
            let cuda: Vec<&str> = room.iter().flat_map(|r| r.cuda.iter().map(String::as_str)).collect();
            match room.and_then(|r| r.plan.as_ref()) {
                Some(p) => a.extend(plan_args(p, &cuda)),
                None => a.extend(unplanned(b, room)),
            }
            a.extend(["-fa", "auto", "-np", &PARALLEL.to_string()].map(String::from));
            a.push("-kvu".into()); // one pool for all slots: a request may use the whole context
            // one thread per core it may use (proc: the reserved cores stay free)
            let cores = engine_cpus().cores;
            if cores > 0 {
                a.extend(["-t".into(), cores.to_string(), "-tb".into(), cores.to_string()]);
            }
            a.extend(["-c".into(), fit.ctx.to_string()]);
            if let Some(m) = &g.mmproj {
                a.extend(["--mmproj".into(), m.clone()]);
            }
            if let Some(d) = &g.draft {
                a.extend(draft_args(d));
            }
            // CUDA<n> = nvidia-smi's n
            let env = vec![("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into())];
            proc.start(&b.path, &a, Spawn { env, ..Spawn::default() }).await?;
            Ok(fit.ctx)
        }
    }
}

/// A DFlash 2 drafter: lossless (the model checks every drafted token), 15 tokens a step (Meta:
/// shorter drafts were slower on Muse Glimmer 1.5).
fn draft_args(path: &str) -> [String; 6] {
    ["-md", path, "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15"].map(String::from)
}

/// The recipe's ranking of Qwen4-35B-A3B's experts, most used first: hybrid keeps the top of it on
/// the card. Apache-2.0, from aktor-lab/Qwen4-TensorFold-FITQ (its license beside it).
const EXPERT_PROFILE: &[u8] = include_bytes!("../assets/qwen4exp-40x256.prof");

/// Without a plan (a header aipro cannot read, a Vulkan build): every layer on the GPUs, split by
/// what each has left after its buffers.
fn unplanned(b: &Bin, room: Option<&Room>) -> Vec<String> {
    let mut a = vec!["-ngl".to_string(), "999".into()];
    let Some(room) = room else { return a };
    if b.kind == Kind::Cuda {
        a.extend(["-dev".into(), room.cuda.iter().map(|n| format!("CUDA{n}")).collect::<Vec<_>>().join(",")]);
    }
    if room.cuda.len() > 1 {
        // by raw free memory, a GPU with 5 GB free ran out (measured — Qwen3.8 27B beside Hy-MT2)
        let ts =
            room.free_b.iter().map(|f| ((f.saturating_sub(SPLIT_HEAD_B) as f64 / GB as f64).round() as u64).max(1));
        a.extend(["-ts".into(), ts.map(|x| x.to_string()).collect::<Vec<_>>().join(",")]);
    }
    a
}

async fn stop_server(id: String) {
    let s = lock(&SERVERS).remove(&id);
    if let Some(s) = s {
        s.proc.stop(GRACE).await;
    }
    hybrid_ended(&id);
}

// ── engine ────────────────────────────────────────────────────────────

/// Would the model fit this machine's GPUs whole, were they empty (after their reserves)? No:
/// hybrid or RAM is its normal mode here.
fn fits_empty(m: &Model, l: Option<&Layout>, fit: Fit, adapter_b: u64) -> bool {
    let p = POLICY.read().unwrap_or_else(|e| e.into_inner());
    let mut room: Vec<u64> =
        p.hw.gpus.iter().filter(|g| g.id.starts_with("nvidia:")).map(|g| usable_of(g, &p.reserves)).collect();
    room.sort_by(|a, b| b.cmp(a));
    match l {
        Some(l) => {
            let room: Vec<u64> = room
                .iter()
                .enumerate()
                .map(|(i, f)| f.saturating_sub(fit.extra_b).saturating_sub(if i == 0 { adapter_b } else { 0 }))
                .collect();
            fits_gpus(l, fit.ctx, &room)
        }
        None => vram_need(m) <= room.iter().sum::<u64>() as f64,
    }
}

/// GPU memory in use on `gpus` (as last probed).
fn gpu_used(gpus: &[String]) -> u64 {
    let p = POLICY.read().unwrap_or_else(|e| e.into_inner());
    p.hw.gpus.iter().filter(|g| gpus.contains(&g.id)).map(|g| g.used_b).sum()
}

/// A process's resident memory (Linux), 0 when it cannot be read.
async fn rss(pid: u32) -> u64 {
    let s = tokio::fs::read_to_string(format!("/proc/{pid}/status")).await.unwrap_or_default();
    let kb = s.lines().find_map(|l| l.strip_prefix("VmRSS:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
    kb.unwrap_or(0) * 1024
}

/// What the model list says about a server: loaded or loading, and where.
fn state(m: &mut Model, s: &Srv, vulkan: bool) {
    let ready = s.ready.load(Ordering::SeqCst);
    let hybrid = s.plan.as_ref().filter(|p| p.hybrid);
    m.loaded = ready;
    if !ready {
        (m.phase, m.since) = (Some(Phase::Loading), Some(s.since));
    }
    m.mode = Some(if hybrid.is_some() {
        Mode::Hybrid
    } else if !s.gpus.is_empty() || vulkan {
        Mode::Vram
    } else {
        Mode::Ram
    });
    m.gpus = Some(s.gpus.clone());
    m.ram_b = hybrid.map(|p| p.ram_b);
    m.ctx = Some(s.ctx.load(Ordering::SeqCst)).filter(|&c| c > 0);
}

async fn info() -> Result<(EngineInfo, Vec<Model>), String> {
    if chosen().is_none() {
        choose(find_bin().await);
    }
    let bin = lock(&BIN).clone().flatten().map(|c| c.bin);
    let pool = pool()?;
    let caps = pool.caps();
    let on_disk = GGUFS.get().await?;
    let names: BTreeSet<&str> = on_disk.iter().map(|g| g.name.as_str()).collect();
    // one that died after loading holds nothing: not loaded, nothing to free
    let dead: Vec<String> = lock(&SERVERS)
        .extract_if(|_, s| s.ready.load(Ordering::SeqCst) && !s.proc.running())
        .map(|(id, _)| id)
        .collect();
    dead.iter().for_each(|id| hybrid_ended(id));
    let servers = lock(&SERVERS).clone();
    let kind = bin.as_ref().map_or(Kind::Cpu, |b| b.kind);
    let vulkan = kind == Kind::Vulkan;
    let model = |id: String, name: &str, size_b: u64, tasks: Vec<Cap>| {
        let mut m = Model { id, tasks, size_b, need_b: Some(need(size_b)), ..Model::new(name, RuntimeId::Llama, true) };
        if let Some(s) = servers.get(&m.id) {
            state(&mut m, s, vulkan);
        }
        m.vram_b = 0; // the pool measures it
        m
    };
    let mut models = vec![];
    for g in &on_disk {
        if !is_pack(&g.path) && !lock(&KNOWN).contains_key(&(g.path.clone(), g.size_b)) {
            let g = g.clone();
            tokio::spawn(async move { layout_for(&g).await }); // read in the background
        }
        let id = model_id(g);
        let r = runner_of(kind, &g.path, &caps).await;
        if is_pack(&g.path) && matches!(r, Runner::Llama) {
            continue; // only its own engine reads it: not here, or no Blackwell card
        }
        // the context it starts with, as `start_server` works it out
        let known =
            if is_pack(&g.path) { None } else { lock(&KNOWN).get(&(g.path.clone(), g.size_b)).cloned().flatten() };
        let base = ctx_for(&id, &g.path, ctx_cap());
        let base = if r == Runner::Llama {
            base.min(known.as_ref().map(|l| l.ctx_train).filter(|&t| t > 0).unwrap_or(u64::MAX))
        } else {
            base
        };
        let past = if r == Runner::Llama { pool.fit(&id) } else { None };
        let would = past.map_or(base, |f| f.ctx.min(base));
        let need_b = match &r {
            Runner::Basalt(m) => basalt_need_b(&m.at_most(base)),
            Runner::Fitq => fitq_need_b(g.sees),
            // Strata streams the file: RAM holds its share of the weights, the GPUs its expert
            // cache — not the whole model on the cards.
            Runner::Strata(m) => strata_need_b_for(m, g.size_b),
            Runner::Llama => match known {
                Some(l) => full_b(&l, would).saturating_add(past.map_or(0, |f| f.extra_b)),
                None => need(g.size_b),
            },
        };
        let mut m = model(id.clone(), &g.name, g.size_b, tasks_for(g));
        m.ctx = m.ctx.or(Some(would)); // loaded: what it was started with
        m.need_b = Some(need_b);
        m.quant = g.quant.clone();
        m.engine = Some(r.own().unwrap_or("llama.cpp").to_owned());
        m.store = Some(Store::Linked);
        if let Some(p) = lock(&STORES).get(&g.path) {
            m.store = Some(match p.store {
                paths::Store::Own => Store::Own,
                paths::Store::Linked => Store::Linked,
            });
            m.real = Some(p.real.to_string_lossy().into_owned());
        }
        m.path = Some(g.path.clone());
        // linked from Ollama: the same weights Ollama serves as ollama/<name>
        if Path::new(&g.path).starts_with(paths::models().join("ollama")) {
            m.same = Some(format!("ollama/{}", g.name));
        }
        models.push(m);
    }
    for e in entries().await.into_iter().filter(|e| e.engine == CatalogEngine::Llama && !names.contains(e.id.as_str()))
    {
        let mut m = model(format!("llama/{}", e.id), &e.id, e.size_b, e.tasks.clone());
        (m.params, m.quant, m.family) = (e.params.clone(), e.quant.clone(), e.family.clone());
        (m.download_b, m.by) = (Some(total_b(&e)), e.by.clone());
        models.push(m);
    }
    models.retain(|m| !m.tasks.is_empty());
    let mut live: Vec<&String> = servers.iter().filter(|s| s.1.ready.load(Ordering::SeqCst)).map(|s| s.0).collect();
    live.sort();
    let mut logs: Vec<String> = servers.values().flat_map(|s| s.proc.log().into_iter().rev().take(15).rev()).collect();
    let logs = logs.split_off(logs.len().saturating_sub(40));
    let state = if servers.values().any(|s| !s.ready.load(Ordering::SeqCst)) {
        EngineState::Starting
    } else if !live.is_empty() {
        EngineState::Ready
    } else {
        EngineState::Stopped
    };
    let note = match &bin {
        None => "llama.cpp installs on first use".into(),
        Some(_) if !live.is_empty() => {
            format!(
                "{} in memory",
                live.iter().map(|id| id.split_once('/').map_or(id.as_str(), |x| x.1)).collect::<Vec<_>>().join(", ")
            )
        }
        Some(b) => {
            let kind = format!("{:?}", b.kind).to_uppercase();
            format!("{kind} build{} — loads a model on first request", if b.adopted { " (adopted)" } else { "" })
        }
    };
    let info = EngineInfo {
        id: "llama".into(),
        name: "llama.cpp text".into(),
        tasks: SERVED.to_vec(),
        state,
        note,
        home: bin.as_ref().map_or_else(|| engine_dir().to_string_lossy().into_owned(), |b| b.path.clone()),
        adopted: bin.as_ref().is_some_and(|b| b.adopted),
        startable: false,
        loaded: live.into_iter().cloned().collect(),
        log: logs,
    };
    Ok((info, models))
}

async fn run(ctx: RunCtx) -> Result<Output, String> {
    let b = bin_for_run(&ctx).await?;
    let name = ctx.model.name.clone();
    let find = async || GGUFS.get().await.map(|all| all.into_iter().find(|x| x.name == name));
    let g = match find().await? {
        Some(g) => g,
        None => {
            let all = entries().await;
            let e = all
                .iter()
                .find(|x| x.engine == CatalogEngine::Llama && x.id == name)
                .ok_or_else(|| format!("{} is no longer on disk", ctx.model.id))?;
            fetch_entry(e, &downloading(ctx.progress.clone(), e.file.clone())).await?;
            find().await?.ok_or_else(|| format!("downloaded {}, but it is not where aipro looks", e.file))?
        }
    };
    let id = ctx.model.id.clone();
    let s = lock(&SERVERS).get(&id).cloned();
    let s = match s {
        // it died after loading; one still loading is its load's (joined below)
        Some(s) if s.ready.load(Ordering::SeqCst) && !s.proc.running() => {
            let mut m = lock(&SERVERS);
            if m.get(&id).is_some_and(|x| Arc::ptr_eq(x, &s)) {
                m.remove(&id);
            }
            drop(m);
            hybrid_ended(&id);
            None
        }
        s => s.filter(|s| s.ready.load(Ordering::SeqCst)),
    };
    let s = match s {
        Some(s) => s,
        None => {
            let load = Load { model: ctx.model.clone(), in_use: ctx.in_use.clone(), b, g };
            STARTS.join(&id, move |say| start_server(load, say), |p| (ctx.progress)(p)).await?
        }
    };
    let name = s.served.get().cloned().unwrap_or_else(|| ctx.model.name.clone());
    let ctx = RunCtx {
        endpoint: format!("http://127.0.0.1:{}", s.port),
        model: Model { loaded: true, name, ..ctx.model.clone() },
        ..ctx
    };
    open_ai(&ctx).await
}

pub struct Llama;

pub static LLAMA: Llama = Llama;

impl Engine for Llama {
    fn id(&self) -> &'static str {
        "llama"
    }
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>> {
        Box::pin(info())
    }
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>> {
        Box::pin(run(ctx))
    }
    /// Per model, on first request.
    fn start(&self) -> BoxFut<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn stop(&self) -> BoxFut<'_, ()> {
        Box::pin(async {
            let ids: Vec<String> = lock(&SERVERS).keys().cloned().collect();
            let mut set = tokio::task::JoinSet::new();
            for id in ids {
                set.spawn(stop_server(id));
            }
            set.join_all().await;
        })
    }
    fn unload<'a>(&'a self, id: &'a str) -> BoxFut<'a, ()> {
        Box::pin(stop_server(id.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INKLING: &str = "/b/packs/Inkling-2-Mini-NVFP4-MX8.basalt";
    const FLASH: &str = "/m/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf";
    const QWEN4: &str = "/opt/models/qwen4-35b-a3b/Qwen4-35B-A3B-NVFP4.basalt";

    fn caps(c: &[(&str, &str)]) -> Vec<(String, String)> {
        c.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    #[test]
    fn a_chosen_binary_is_looked_for_again_after_ten_minutes() {
        let at = Instant::now();
        let c = Chosen { bin: Bin { path: "/b/cpu/llama-server".into(), kind: Kind::Cpu, adopted: false }, at };
        assert!(c.current(at + Duration::from_secs(599)), "a stand-in stands for a while");
        assert!(!c.current(at + RECHECK), "and is replaced by the best build once the check is redone");
    }

    #[test]
    fn basalt_only_on_blackwell_built_and_official() {
        let bw = caps(&[("0", "8.9"), ("1", "12.0")]);
        let ink = basalt_model(INKLING).unwrap();
        assert_eq!(runner(Kind::Cuda, INKLING, &bw, false, true, false), Runner::Basalt(ink));
        assert_eq!(blackwell(&bw), ["nvidia:1"], "placed on the Blackwell card only");
        // no Blackwell card (Ada, Hopper, GB10, an old driver's unknown cap): llama.cpp
        for c in [&[("0", "8.9")][..], &[("0", "9.0"), ("1", "12.1")], &[("0", "")], &[]] {
            assert_eq!(runner(Kind::Cuda, INKLING, &caps(c), true, true, false), Runner::Llama, "{c:?}");
        }
        assert_eq!(runner(Kind::Cuda, INKLING, &bw, false, false, false), Runner::Llama, "not built");
        assert_eq!(runner(Kind::Vulkan, INKLING, &bw, true, true, false), Runner::Basalt(ink), "a pack: any build");
        let tune = "/m/Inkling-2-Mini-Heretic-Q4_K_M.gguf";
        assert_eq!(runner(Kind::Cuda, tune, &bw, true, true, false), Runner::Llama, "a fine-tune is other weights");
    }

    #[test]
    fn strata_for_its_files_when_built() {
        let any = caps(&[("0", "8.9")]);
        assert!(
            matches!(runner(Kind::Cuda, FLASH, &any, true, false, false), Runner::Strata(m) if m.tag == "unsloth-ud-q4_k_xl")
        );
        assert_eq!(runner(Kind::Cuda, FLASH, &any, false, true, false), Runner::Llama);
        assert_eq!(runner(Kind::Cpu, FLASH, &any, true, true, false), Runner::Llama);
        let q4km = "/m/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00004.gguf";
        assert_eq!(runner(Kind::Cuda, q4km, &any, true, true, false), Runner::Llama, "no kernels for it");
        assert_eq!(runner(Kind::Cuda, "/m/gemma-3-12b-it-Q8_0.gguf", &any, true, true, false), Runner::Llama);
        assert_eq!((Runner::Basalt(basalt_model(INKLING).unwrap()).own(), Runner::Llama.own()), (Some("Basalt"), None));
    }

    #[test]
    fn contexts() {
        let agent = ["llama/Qwen3.8-27B-UD-Q4_K_XL", aipro_pick::defaults::MUSE_GLIMMER_GGUF];
        assert!(
            agent.iter().all(|id| ctx_for(id, "/m/x.gguf", u64::MAX) == 524_288),
            "any agent model: its window clamps"
        );
        assert_eq!(ctx_for("llama/x", FLASH, u64::MAX), 524_288, "Strata reaches 512K with rope scaling");
        assert_eq!(
            ctx_for("llama/gemma-3-12b-it-Q8_0", "/m/gemma-3-12b-it-Q8_0.gguf", u64::MAX),
            16_384,
            "a fixed-shape job"
        );
        assert_eq!(
            ctx_for("llama/Hy-MT2-30B-A3B-Q4_K_M", "/m/x.gguf", u64::MAX),
            16_384,
            "translation, beside the others"
        );
        assert_eq!(ctx_for("llama/x", INKLING, u64::MAX), 65_536);
        assert_eq!(ctx_for("llama/x", QWEN4, u64::MAX), 131_072, "VRAM only on one card, int8");
    }

    #[test]
    fn qwen4_pack_is_basalts_on_any_llama_build_and_only_on_blackwell() {
        let bw = caps(&[("0", "12.0"), ("1", "12.0")]);
        let q = basalt_model(QWEN4).unwrap();
        for k in [Kind::Cuda, Kind::Vulkan, Kind::Cpu] {
            assert_eq!(runner(k, QWEN4, &bw, true, true, false), Runner::Basalt(q), "{k:?}");
        }
        assert_eq!(runner(Kind::Cuda, QWEN4, &bw, false, false, false), Runner::Llama, "not built: not listed");
        assert_eq!(runner(Kind::Cuda, QWEN4, &caps(&[("0", "8.9")]), false, true, false), Runner::Llama);
    }

    #[test]
    fn fitq_pack_is_tensorfolds_on_blackwell_with_engine_and_drafter() {
        let pack = "/opt/models/fitq/Swift-Qwen4-35B-A3B-Uncensored-Heretic-FITQ-4.00bpw/model.fitq";
        let bw = caps(&[("0", "8.9"), ("1", "12.0")]);
        for k in [Kind::Cuda, Kind::Vulkan, Kind::Cpu] {
            assert_eq!(runner(k, pack, &bw, true, true, true), Runner::Fitq, "{k:?}: llama.cpp can't read it");
        }
        assert_eq!(runner(Kind::Cuda, pack, &bw, true, true, false), Runner::Llama, "no engine: not listed");
        assert_eq!(runner(Kind::Cuda, pack, &caps(&[("0", "8.9")]), true, true, true), Runner::Llama, "no Blackwell");
        assert!(is_pack(pack) && !is_pack("/m/x.gguf"));
        assert_eq!(
            (Runner::Fitq.own(), ctx_for("tensorfold/x", pack, u64::MAX)),
            (Some("TensorFold"), 262_144),
            "its most"
        );
    }

    #[test]
    fn binaries_ranked() {
        let own = vec!["/a/bin/b1-cpu/llama-server".into(), "/a/bin/b1-cuda/llama-server".into()];
        let adopt = vec![
            "/h/.llama-master/data/files/builds/source-pr27754-cuda/bin/llama-server".into(),
            "/h/.llama-master/data/files/builds/source-master-cuda/bin/llama-server".into(),
        ];
        let r = ranked(own.clone(), adopt.clone(), true);
        let paths: Vec<&str> = r.iter().map(|b| b.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "/a/bin/b1-cuda/llama-server",
                "/a/bin/b1-cpu/llama-server",
                "/h/.llama-master/data/files/builds/source-master-cuda/bin/llama-server",
                "/h/.llama-master/data/files/builds/source-pr27754-cuda/bin/llama-server"
            ]
        );
        assert!(r[2].adopted && !r[0].adopted);
        // no NVIDIA driver: no CUDA build
        let r = ranked(own, adopt, false);
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].kind, kind_of("/x/Vulkan/llama-server")), (Kind::Cpu, Kind::Vulkan));
    }

    #[test]
    fn unplanned_splits_by_room() {
        let b = Bin { path: String::new(), kind: Kind::Cuda, adopted: false };
        let room = Room { cuda: vec!["0".into(), "1".into()], free_b: vec![20 * GB, GB], plan: None, ram_b: 0 };
        assert_eq!(unplanned(&b, Some(&room)), ["-ngl", "999", "-dev", "CUDA0,CUDA1", "-ts", "18,1"]);
        assert_eq!(unplanned(&b, None), ["-ngl", "999"]);
        let vk = Bin { kind: Kind::Vulkan, ..b };
        let one = Room { cuda: vec!["0".into()], free_b: vec![GB], plan: None, ram_b: 0 };
        assert_eq!(unplanned(&vk, Some(&one)), ["-ngl", "999"]);
    }

    // The fit ladder as start_server walks it: context halves to its floor on a context fault,
    // more goes to RAM on a weights fault, never past MAX_TRIES.
    #[test]
    fn the_fit_ladder() {
        let walk = |fault: Fault, f: Fit| {
            let mut f = f;
            let mut seen = vec![];
            for tries in 0.. {
                match (tries < MAX_TRIES).then_some(fault).and_then(|x| next_fit(x, f)) {
                    Some(n) => {
                        seen.push(n);
                        f = n;
                    }
                    None => break,
                }
            }
            seen
        };
        let ctx: Vec<u64> = walk(Fault::Context, Fit { ctx: 65_536, extra_b: 0 }).iter().map(|f| f.ctx).collect();
        assert_eq!(ctx, [32_768, 16_384, 8_192, 4_096]);
        let w = walk(Fault::Weights, Fit { ctx: 16_384, extra_b: 0 });
        assert_eq!(w.len(), MAX_TRIES as usize);
        assert_eq!(w.last().unwrap().extra_b, MAX_TRIES as u64 * 2 * GB);
    }

    /// A model still downloading has a half-written shard: no layout yet. The cache is keyed by the
    /// size, so the finished file is read — and what one size gave is kept, not read again.
    #[test]
    fn a_layout_is_read_once_per_size() {
        struct Dir(std::path::PathBuf);
        impl Drop for Dir {
            fn drop(&mut self) {
                _ = std::fs::remove_dir_all(&self.0);
            }
        }
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = Dir(std::env::temp_dir().join(format!(
            "aipro-layout-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        )));
        std::fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("half.gguf");
        std::fs::write(&path, b"GGUF").unwrap(); // the header, cut short by the write so far
        let g = |size_b: u64| Gguf {
            name: "half".into(),
            path: path.to_string_lossy().into_owned(),
            size_b,
            mmproj: None,
            draft: None,
            quant: String::new(),
            sees: false,
        };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        assert_eq!(rt.block_on(layout_for(&g(4))), None, "a shard that ends mid-header has no layout");
        // the download finished: a whole GGUF (version 3, no metadata, no tensors)
        let mut ok = b"GGUF\x03\x00\x00\x00".to_vec();
        ok.extend([0; 16]);
        std::fs::write(&path, &ok).unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        assert_eq!(size as usize, ok.len());
        assert!(rt.block_on(layout_for(&g(size))).is_some(), "the finished shard is read, not the cached failure");
        // ...and kept: the same path and size answers again, though the file is gone
        std::fs::remove_file(&path).unwrap();
        assert!(rt.block_on(layout_for(&g(size))).is_some(), "a kept layout is read again from a file that has gone");
    }

    #[test]
    fn release_archive_roots_are_flattened_together() {
        let dir = std::env::temp_dir().join(format!("aipro-flatten-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("llama-b1/bin")).unwrap();
        std::fs::write(dir.join("llama-b1/bin/llama-server"), b"server").unwrap();
        std::fs::write(dir.join("llama-b1/libggml-cuda.so"), b"cuda").unwrap();
        std::fs::create_dir_all(dir.join("cudart-llama-b1")).unwrap();
        std::fs::write(dir.join("cudart-llama-b1/libcudart.so.12"), b"rt").unwrap();
        flatten_roots(&dir);
        assert!(dir.join("bin/llama-server").is_file());
        assert!(dir.join("libggml-cuda.so").is_file());
        assert!(dir.join("libcudart.so.12").is_file());
        assert!(!dir.join("llama-b1").exists() && !dir.join("cudart-llama-b1").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rss_of_this_process() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        assert!(rt.block_on(rss(std::process::id())) > 0);
        assert_eq!(rt.block_on(rss(u32::MAX)), 0);
    }
}

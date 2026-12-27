//! The llama engine, the referee and `run` against fake engines (tests/fake/server.py standing in
//! for llama-server, Strata's launcher and `basalt serve`) on a fake machine: a throwaway home,
//! fake GPUs from the injected pool, no real model, GPU or running process touched. One test: the
//! engine's state is the process's, and the environment is set before anything reads it.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Cap, Chunk, Input, Mode, Output};
use aipro_engines::engines::{Engine, scan_engines};
use aipro_engines::llama::LLAMA;
use aipro_engines::run::{Progress, RunCtx};
use aipro_engines::{BoxFut, Pool, events, set_pool};
use aipro_io::probe::Probed;
use aipro_pick::events::EvKind;
use aipro_pick::models::{Model, RuntimeId};
use aipro_runners::hw::{GB, Gpu, Hw, NO_HW};
use aipro_runners::llama_plan::Fit;
use aipro_runners::strata::strata_need_b;
use serde_json::{Value, json};

const MIB: u64 = 1 << 20;

/// The throwaway machine; removed when dropped (a failing test too).
struct Machine {
    root: PathBuf,
}

impl Drop for Machine {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

impl Machine {
    fn home(&self) -> PathBuf {
        self.root.join("home")
    }
    fn models(&self) -> PathBuf {
        self.home().join("models")
    }
    /// Every start of a fake engine, oldest first.
    fn calls(&self) -> Vec<Value> {
        let log = std::fs::read_to_string(self.root.join("calls.jsonl")).unwrap_or_default();
        log.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }
    fn calls_of(&self, model: &str) -> Vec<Value> {
        self.calls().into_iter().filter(|c| c["model"] == model).collect()
    }
}

fn script(path: &Path, body: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    let mut p = std::fs::metadata(path).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut p, 0o755);
    std::fs::set_permissions(path, p).unwrap();
}

/// A GGUF of `layer_b`-byte layers (4 of them, 64K context trained) — a header the planner reads,
/// the rest of the file sparse.
fn gguf(path: &Path, layer_b: u64) -> u64 {
    let mut out = vec![];
    let s = |o: &mut Vec<u8>, s: &str| {
        o.extend((s.len() as u64).to_le_bytes());
        o.extend(s.as_bytes());
    };
    let kv = [
        ("llama.block_count", 4u32),
        ("llama.context_length", 65_536),
        ("llama.embedding_length", 4096),
        ("llama.attention.head_count", 32),
        ("llama.attention.head_count_kv", 8),
    ];
    let mut tensors: Vec<(String, u64)> = (0..4).map(|i| (format!("blk.{i}.attn_q.weight"), layer_b)).collect();
    tensors.extend([("output.weight".into(), 64 * MIB), ("token_embd.weight".into(), 64 * MIB)]);
    out.extend(0x4655_4747u32.to_le_bytes());
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kv.len() as u64 + 1).to_le_bytes());
    s(&mut out, "general.architecture");
    out.extend(8u32.to_le_bytes());
    s(&mut out, "llama");
    for (k, v) in kv {
        s(&mut out, k);
        out.extend(4u32.to_le_bytes());
        out.extend(v.to_le_bytes());
    }
    let mut off = 0u64;
    for (name, size) in &tensors {
        s(&mut out, name);
        out.extend(1u32.to_le_bytes());
        out.extend(size.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(off.to_le_bytes());
        off += size;
    }
    let size = (out.len() as u64).div_ceil(32) * 32 + off;
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&out).unwrap();
    f.set_len(size).unwrap();
    aipro_io::paths::store_changed(); // as a download or an adoption says
    size
}

fn gpu(n: u32) -> Gpu {
    Gpu {
        id: format!("nvidia:{n}"),
        name: "Fake".into(),
        total_b: 24 * GB,
        used_b: 0,
        util: 0.0,
        display: false,
        procs: None,
    }
}

/// The machine as probed: each running fake engine of a `big-` model holds 20 GB of its GPU,
/// any other 1 GB (as its pid file says it runs).
struct FakePool {
    run: PathBuf,
    gpus: Mutex<Vec<Gpu>>,
    caps: Mutex<Vec<(String, String)>>,
    fits: Mutex<BTreeMap<String, Fit>>,
    /// What live requests hold, as the broker says it.
    in_use: Mutex<Vec<String>>,
}

impl Pool for FakePool {
    fn fit(&self, model: &str) -> Option<Fit> {
        self.fits.lock().unwrap().get(model).copied()
    }
    fn remember_fit(&self, model: &str, fit: Option<Fit>) {
        let mut f = self.fits.lock().unwrap();
        match fit {
            Some(x) => f.insert(model.into(), x),
            None => f.remove(model),
        };
    }
    fn probe(&self) -> BoxFut<'_, Probed> {
        let mut used = 0;
        for e in std::fs::read_dir(&self.run).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let pid = std::fs::read_to_string(e.path()).unwrap_or_default();
            let alive = Path::new(&format!("/proc/{}", pid.split(' ').next().unwrap_or("0"))).exists();
            if name.starts_with("llama-llama_") && alive {
                used += if name.starts_with("llama-llama_big-") { 20 * GB } else { GB };
            }
        }
        let mut gpus = self.gpus.lock().unwrap().clone();
        gpus[0].used_b = used;
        let hw = Hw { gpus, ram_total_b: 64 * GB, ram_used_b: 8 * GB, ..NO_HW };
        let caps = self.caps.lock().unwrap().clone();
        Box::pin(async move { Probed { hw, caps } })
    }
    fn caps(&self) -> Vec<(String, String)> {
        self.caps.lock().unwrap().clone()
    }
    fn in_use(&self) -> Vec<String> {
        self.in_use.lock().unwrap().clone()
    }
    fn ollama_loaded(&self) -> BoxFut<'_, Vec<(String, u64)>> {
        Box::pin(async { vec![] })
    }
    fn ollama_unload<'a>(&'a self, _: &'a str) -> BoxFut<'a, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
}

/// What a request saw.
#[derive(Default)]
struct Seen {
    progress: Mutex<Vec<Progress>>,
    text: Mutex<String>,
}

fn ctx(m: &Machine, name: &str, in_use: &[&str], seen: &Arc<Seen>) -> RunCtx {
    let file = std::fs::metadata(m.models().join(format!("{name}.gguf"))).map_or(0, |f| f.len());
    let (p, t) = (seen.clone(), seen.clone());
    RunCtx {
        model: Model { tasks: vec![Cap::Text], size_b: file, ..Model::new(name, RuntimeId::Llama, true) },
        endpoint: String::new(),
        task: Cap::Text,
        input: Input { text: Some("hi".into()), ..Input::default() },
        params: BTreeMap::new(),
        progress: Arc::new(move |x| p.progress.lock().unwrap().push(x)),
        chunk: Arc::new(move |c| {
            if let Chunk::Delta { text } = c {
                t.text.lock().unwrap().push_str(&text);
            }
        }),
        in_use: in_use.iter().map(|s| s.to_string()).collect(),
        remote: false,
    }
}

async fn ask(m: &Machine, name: &str, in_use: &[&str]) -> (Result<Output, String>, Arc<Seen>) {
    let seen = Arc::new(Seen::default());
    (LLAMA.run(ctx(m, name, in_use, &seen)).await, seen)
}

async fn loaded() -> Vec<String> {
    LLAMA.info().await.unwrap().0.loaded
}

fn arg<'a>(call: &'a Value, flag: &str) -> &'a str {
    let a = call["args"].as_array().unwrap();
    a.iter().position(|x| x == flag).and_then(|i| a[i + 1].as_str()).unwrap_or("")
}

fn alive(pid: &Value) -> bool {
    Path::new(&format!("/proc/{}", pid.as_u64().unwrap())).exists()
}

async fn wait_dead(pid: &Value) {
    let t = Instant::now();
    while alive(pid) {
        assert!(t.elapsed() < Duration::from_secs(15), "{pid} never went");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[test]
fn fake_engines() {
    let root = std::env::temp_dir().join(format!("aipro-engines-test-{}", std::process::id()));
    let m = Machine { root: root.clone() };
    let fake = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake/server.py");
    let run_fake = format!("exec python3 {} \"$@\"", fake.display());
    script(&m.home().join("engines/llama/bin/b1-cuda/llama-server"), &run_fake);
    script(&root.join("bin/nvidia-smi"), "echo 'CUDA Version: 12.8'");
    script(&root.join("strata/llama-master-strata"), &run_fake);
    script(&root.join("strata/.venv/bin/python"), "");
    script(&root.join("basalt/bin/basalt"), &run_fake);
    script(&root.join("basalt/.venv/bin/python"), "");
    std::fs::create_dir_all(root.join("basalt/packs")).unwrap();
    std::fs::write(root.join("basalt/packs/Inkling-2-Mini-NVFP4-MX8.basalt"), vec![0u8; 1024]).unwrap();
    std::fs::write(root.join("basalt/packs/Inkling-2-Mini-NVFP4-MX8.basalt.ok"), "").unwrap();
    std::fs::create_dir_all(root.join("user")).unwrap();
    let path = format!("{}:{}", root.join("bin").display(), std::env::var("PATH").unwrap_or_default());
    // SAFETY: the only test of this binary, before its runtime starts: no other thread reads the
    // environment meanwhile.
    unsafe {
        std::env::set_var("AIPRO_HOME", m.home());
        std::env::set_var("HOME", root.join("user")); // no adopted builds, Strata or Basalt of the user's
        std::env::set_var("AIPRO_STRATA_ROOT", root.join("strata"));
        std::env::set_var("AIPRO_BASALT_ROOT", root.join("basalt"));
        std::env::set_var("FAKE_LOG", root.join("calls.jsonl"));
        std::env::set_var("PATH", path);
    }
    let pool = Arc::new(FakePool {
        run: m.home().join("run"),
        gpus: Mutex::new(vec![gpu(0)]),
        caps: Mutex::new(vec![("0".into(), "8.9".into())]),
        fits: Mutex::default(),
        in_use: Mutex::default(),
    });
    set_pool(pool.clone());
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async {
        streams_and_shares_one_load(&m).await;
        a_cut_stream_is_an_error(&m).await;
        context_ladder(&m, &pool).await;
        weights_ladder(&m, &pool).await;
        hung_health_exits(&m).await;
        cancelled_load_leaves_nothing(&m).await;
        a_dead_server_leaves_nothing(&m).await;
        makes_room(&m, &pool).await;
        runners(&m, &pool).await;
        a_gpu_without_a_monitor_goes_first(&m, &pool).await;
        LLAMA.stop().await;
        assert!(loaded().await.is_empty());
        for c in m.calls() {
            assert!(!alive(&c["pid"]), "{c} outlived the engine's stop");
        }
    });
    drop(rt);
}

async fn a_cut_stream_is_an_error(m: &Machine) {
    gguf(&m.models().join("cut-a.gguf"), 256 * MIB);
    let (out, seen) = ask(m, "cut-a", &[]).await;
    let err = out.expect_err("an engine that stopped mid-answer answered");
    assert!(err.contains("cut short"), "{err}");
    // the deltas did reach the caller: the fault is telling it that was the whole answer
    assert_eq!(*seen.text.lock().unwrap(), "Hel");
    LLAMA.stop().await;
}

async fn streams_and_shares_one_load(m: &Machine) {
    gguf(&m.models().join("ok-a.gguf"), 256 * MIB);
    let (out, seen) = ask(m, "ok-a", &[]).await;
    assert_eq!(out, Ok(Output::Value { value: json!("Hello") }));
    assert_eq!(*seen.text.lock().unwrap(), "Hello", "deltas as they come");
    let progress = seen.progress.lock().unwrap().clone();
    let load = progress.iter().find(|p| p.p.note.as_deref().is_some_and(|n| n.starts_with("loading"))).unwrap();
    assert_eq!(load.p.note.as_deref(), Some("loading ok-a on GPU 0"));
    assert_eq!((load.p.mode, load.fits_gpu), (Some(Mode::Vram), Some(true)));
    assert!(progress.iter().any(|p| p.p.unit.as_deref() == Some("tok/s") && p.p.note.as_deref() == Some("2 tokens")));
    let call = &m.calls_of("ok-a.gguf")[0];
    assert_eq!(
        (arg(call, "-c"), arg(call, "-dev"), arg(call, "-fit")),
        ("65536", "CUDA0", "off"),
        "planned at its trained window"
    );
    assert_eq!(loaded().await, ["llama/ok-a"]);
    // loaded: served as is
    assert!(ask(m, "ok-a", &[]).await.0.is_ok());
    // two cold requests at once: one process (TS started two and orphaned one)
    gguf(&m.models().join("ok-b.gguf"), 256 * MIB);
    let (a, b) = tokio::join!(ask(m, "ok-b", &[]), ask(m, "ok-b", &[]));
    assert!(a.0.is_ok() && b.0.is_ok(), "{:?} {:?}", a.0, b.0);
    assert_eq!((m.calls_of("ok-a.gguf").len(), m.calls_of("ok-b.gguf").len()), (1, 1));
    let (engines, models) = scan_engines().await;
    assert_eq!(engines[0].loaded, ["llama/ok-a", "llama/ok-b"]);
    let a = models.iter().find(|x| x.id == "llama/ok-a").unwrap();
    assert_eq!((a.loaded, a.mode, a.gpus.as_deref()), (true, Some(Mode::Vram), Some(&["nvidia:0".to_string()][..])));
    LLAMA.stop().await;
}

async fn context_ladder(m: &Machine, pool: &FakePool) {
    gguf(&m.models().join("oomctx.gguf"), 256 * MIB);
    events::drain();
    let (out, _) = ask(m, "oomctx", &[]).await;
    assert!(out.is_ok(), "{out:?}");
    let ctx: Vec<String> = m.calls_of("oomctx.gguf").iter().map(|c| arg(c, "-c").to_string()).collect();
    assert_eq!(ctx, ["65536", "32768", "16384", "8192"], "its trained window, halved");
    assert_eq!(pool.fit("llama/oomctx"), Some(Fit { ctx: 8192, extra_b: 0 }));
    let said = events::drain();
    let retry = said.iter().find(|e| e.kind == EvKind::Retry).unwrap();
    assert_eq!(retry.text, "out of memory at 65536 tokens of context — trying 32768");
    // the next load starts where the last one ended
    LLAMA.unload("llama/oomctx").await;
    assert!(ask(m, "oomctx", &[]).await.0.is_ok());
    assert_eq!(arg(m.calls_of("oomctx.gguf").last().unwrap(), "-c"), "8192");
    assert_eq!(m.calls_of("oomctx.gguf").len(), 5);
    assert_eq!(pool.fit("llama/oomctx"), Some(Fit { ctx: 8192, extra_b: 0 }));
    LLAMA.stop().await;
}

async fn weights_ladder(m: &Machine, pool: &FakePool) {
    gguf(&m.models().join("oomw.gguf"), 256 * MIB);
    assert!(ask(m, "oomw", &[]).await.0.is_ok());
    assert_eq!(m.calls_of("oomw.gguf").len(), 2);
    assert_eq!(pool.fit("llama/oomw"), Some(Fit { ctx: 65_536, extra_b: 2 * GB }));
    assert!(events::drain().iter().any(|e| e.text == "out of GPU memory — moving more of the model to RAM"));
    LLAMA.stop().await;
}

async fn hung_health_exits(m: &Machine) {
    gguf(&m.models().join("hang.gguf"), 256 * MIB);
    let t = Instant::now();
    let (out, _) = ask(m, "hang", &[]).await;
    assert_eq!(out, Err("llama-server exited loading hang".into()));
    assert!(t.elapsed() < Duration::from_secs(8), "a hung /health never holds the load: {:?}", t.elapsed());
    assert!(events::drain().iter().any(|e| e.kind == EvKind::Failed && e.model == "llama/hang"));
    let info = LLAMA.info().await.unwrap().0;
    assert!(info.loaded.is_empty() && info.state != aipro_sched::engine::EngineState::Starting);
}

async fn cancelled_load_leaves_nothing(m: &Machine) {
    gguf(&m.models().join("never.gguf"), 256 * MIB);
    let seen = Arc::new(Seen::default());
    let req = tokio::spawn(LLAMA.run(ctx(m, "never", &[], &seen)));
    let t = Instant::now();
    while m.calls_of("never.gguf").is_empty() {
        assert!(t.elapsed() < Duration::from_secs(10), "never started");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let info = LLAMA.info().await.unwrap().0;
    assert_eq!(info.state, aipro_sched::engine::EngineState::Starting);
    req.abort(); // the caller is gone
    let _ = req.await;
    let pid = m.calls_of("never.gguf")[0]["pid"].clone();
    let t = Instant::now();
    while alive(&pid) {
        assert!(t.elapsed() < Duration::from_secs(5), "the cancelled load's process lives on");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let info = LLAMA.info().await.unwrap().0;
    assert_eq!(info.state, aipro_sched::engine::EngineState::Stopped, "no half-registered server");
    assert!(!m.home().join("run/llama-llama_never.pid").exists());
    // its turn ended with it: the next load measures at once (not after the 3-minute hold)
    gguf(&m.models().join("ok-c.gguf"), 256 * MIB);
    let t = Instant::now();
    assert!(ask(m, "ok-c", &[]).await.0.is_ok());
    assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
    LLAMA.stop().await;
}

/// A server that died after loading (a crash, the OOM killer): it holds nothing, so it is not
/// loaded, and an ask starts it again instead of talking to its port — through `info` and straight
/// at the engine's own ask, the two places that keep the map.
async fn a_dead_server_leaves_nothing(m: &Machine) {
    gguf(&m.models().join("die-a.gguf"), 256 * MIB);
    assert!(ask(m, "die-a", &[]).await.0.is_ok());
    assert_eq!(loaded().await, ["llama/die-a"]);
    let pid = m.calls_of("die-a.gguf")[0]["pid"].clone();
    wait_dead(&pid).await;
    // no info first: the ask itself must not talk to a dead port
    let (out, _) = ask(m, "die-a", &[]).await;
    assert!(out.is_ok(), "{out:?}");
    assert_eq!(m.calls_of("die-a.gguf").len(), 2, "a dead server served the ask");
    assert_eq!(loaded().await, ["llama/die-a"]);

    gguf(&m.models().join("die-b.gguf"), 256 * MIB);
    assert!(ask(m, "die-b", &[]).await.0.is_ok());
    let pid = m.calls_of("die-b.gguf")[0]["pid"].clone();
    wait_dead(&pid).await;
    // its /proc entry goes a moment before aipro hears of its end
    let t = Instant::now();
    while loaded().await.contains(&"llama/die-b".into()) {
        assert!(t.elapsed() < Duration::from_secs(5), "a dead server is loaded");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    LLAMA.stop().await;
    assert!(loaded().await.is_empty());
    assert!(m.calls_of("die-b.gguf").iter().all(|c| !alive(&c["pid"])));
}

async fn makes_room(m: &Machine, pool: &FakePool) {
    for n in ["big-a", "big-b", "big-c", "big-d"] {
        gguf(&m.models().join(format!("{n}.gguf")), 1536 * MIB);
    }
    assert!(ask(m, "big-a", &[]).await.0.is_ok());
    events::why_of("llama/big-a");
    // 20 GB taken: big-a, idle, goes for big-b
    let (out, seen) = ask(m, "big-b", &[]).await;
    assert!(out.is_ok(), "{out:?}");
    assert_eq!(loaded().await, ["llama/big-b"]);
    let why = events::why_of("llama/big-a").unwrap();
    assert!(why.starts_with("to make room: ") && why.ends_with(" GB needed"), "{why}");
    assert!(seen.progress.lock().unwrap().iter().all(|p| p.p.mode != Some(Mode::Hybrid)));
    // big-b in use: big-c goes hybrid beside it — GPU room and RAM
    let (out, seen) = ask(m, "big-c", &["llama/big-b"]).await;
    assert!(out.is_ok(), "{out:?}");
    let progress = seen.progress.lock().unwrap().clone();
    let load = progress.iter().find(|p| p.p.mode.is_some()).unwrap();
    assert_eq!(
        (load.p.mode, load.p.mode_detail.as_deref(), load.fits_gpu),
        (Some(Mode::Hybrid), Some("GPU + RAM"), Some(true))
    );
    assert!(load.p.note.as_deref().unwrap().ends_with("GB in RAM (hybrid)"), "{load:?}");
    assert!(arg(m.calls_of("big-c.gguf").last().unwrap(), "-ngl") != "5", "some layers in RAM");
    // one hybrid model at a time, and both in use: refused, saying why
    let (out, _) = ask(m, "big-d", &["llama/big-b", "llama/big-c"]).await;
    let err = out.unwrap_err();
    assert!(err.starts_with("busy: needs ") && err.ends_with("— llama/big-c already runs hybrid and is busy"), "{err}");
    assert!(m.calls_of("big-d.gguf").is_empty());
    assert_eq!(loaded().await, ["llama/big-b", "llama/big-c"]);
    LLAMA.stop().await;

    // A request that waited minutes carries its `in_use` from before another app's load began: the
    // model that app runs now is in use, so nothing frees it for this load — which goes hybrid
    // instead. (The request's own snapshot names no one; the pool's word is the live one.)
    assert!(ask(m, "big-a", &[]).await.0.is_ok());
    *pool.in_use.lock().unwrap() = vec!["llama/big-a".into()];
    let (out, seen) = ask(m, "big-b", &[]).await;
    assert!(out.is_ok(), "{out:?}");
    assert_eq!(loaded().await, ["llama/big-a", "llama/big-b"], "a model a live request uses was freed");
    assert_eq!(events::why_of("llama/big-a"), None, "big-a was freed for a load that could go hybrid");
    assert!(seen.progress.lock().unwrap().iter().any(|p| p.p.mode == Some(Mode::Hybrid)), "hybrid, not a free");
    *pool.in_use.lock().unwrap() = vec![];
    LLAMA.stop().await;
}

async fn runners(m: &Machine, pool: &FakePool) {
    let inkling = m.models().join("lmstudio/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf");
    gguf(&inkling, 256 * MIB);
    let pack = m.root.join("basalt/packs/Inkling-2-Mini-NVFP4-MX8.basalt");
    let ask = async |name: &str, file: &Path| {
        let seen = Arc::new(Seen::default());
        let mut c = ctx(m, name, &[], &seen);
        c.model.size_b = std::fs::metadata(file).unwrap().len();
        LLAMA.run(c).await
    };
    let listed = async |name: &str| LLAMA.info().await.unwrap().1.into_iter().find(|x| x.name == name);
    // no Blackwell card: the pack is not listed; the GGUF is a model of its own, on llama.cpp
    assert!(listed("Inkling-2-Mini-NVFP4-MX8").await.is_none());
    assert!(ask("Inkling-2-Mini-Q4_K_M", &inkling).await.is_ok());
    let call = m.calls().pop().unwrap();
    assert_eq!(
        (call["model"].as_str(), arg(&call, "-c")),
        (Some("Inkling-2-Mini-Q4_K_M.gguf"), "65536"),
        "its trained window"
    );
    LLAMA.stop().await;
    // a Blackwell card beside it: the pack, by its own name, on Basalt, on that card only — though
    // card 0 has as much room; the GGUF stays llama.cpp's
    *pool.gpus.lock().unwrap() = vec![gpu(0), gpu(1)];
    *pool.caps.lock().unwrap() = vec![("0".into(), "8.9".into()), ("1".into(), "12.0".into())];
    let p = listed("Inkling-2-Mini-NVFP4-MX8").await.unwrap();
    let ink = aipro_runners::basalt::basalt_model("Inkling-2-Mini-NVFP4-MX8.basalt").unwrap();
    assert_eq!((p.need_b, p.engine.as_deref()), (Some(aipro_runners::basalt::basalt_need_b(ink)), Some("Basalt")));
    assert_eq!(listed("Inkling-2-Mini-Q4_K_M").await.unwrap().engine.as_deref(), Some("llama.cpp"));
    assert!(ask("Inkling-2-Mini-NVFP4-MX8", &pack).await.is_ok());
    let call = m.calls().pop().unwrap();
    assert_eq!(
        (call["model"].as_str(), call["args"][0].as_str(), arg(&call, "--gpu")),
        (Some("basalt"), Some("serve"), "1")
    );
    assert!(call["args"][1].as_str().unwrap().ends_with("basalt/packs/Inkling-2-Mini-NVFP4-MX8.basalt"));
    assert_eq!(Path::new(call["cwd"].as_str().unwrap()), m.root.join("basalt"));
    LLAMA.stop().await;
    *pool.gpus.lock().unwrap() = vec![gpu(0)];
    *pool.caps.lock().unwrap() = vec![("0".into(), "8.9".into())];
    // Strata: its file, its build; every GPU, hybrid
    let flash = m.models().join("Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf");
    let mut size = gguf(&flash, 256 * MIB);
    // listed only once every shard is there
    for n in 2..=4 {
        let shard = flash.with_file_name(format!("Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{n}-of-00004.gguf"));
        std::fs::write(&shard, vec![0u8; 1024]).unwrap();
        size += 1024;
    }
    let name = "Qwen3.8-Flash-Next-UD-Q4_K_XL";
    let models = LLAMA.info().await.unwrap().1;
    assert_eq!(models.iter().find(|x| x.name == name).unwrap().need_b, Some(strata_need_b(size)));
    let seen = Arc::new(Seen::default());
    let mut c = ctx(m, name, &[], &seen);
    c.model.size_b = size;
    assert_eq!(LLAMA.run(c).await, Ok(Output::Value { value: json!("Hello") }));
    let call = m.calls().pop().unwrap();
    assert_eq!((call["model"].as_str(), call["args"][0].as_str()), (Some("strata"), Some("unsloth-ud-q4_k_xl")));
    assert_eq!((arg(&call, "--gpu"), arg(&call, "--context")), ("0", "262144"), "the context size set");
    assert_eq!(Path::new(arg(&call, "--gguf-dir")), flash.parent().unwrap());
    let progress = seen.progress.lock().unwrap().clone();
    assert!(progress.iter().any(|p| p.p.mode_detail.as_deref() == Some("Strata: GPU + RAM")));
    LLAMA.stop().await;
}

/// Two cards, the first driving a monitor: a model that one card holds goes on the other one,
/// and only a full headless card sends it to the monitor's.
async fn a_gpu_without_a_monitor_goes_first(m: &Machine, pool: &FakePool) {
    gguf(&m.models().join("headless.gguf"), 256 * MIB);
    *pool.gpus.lock().unwrap() = vec![Gpu { display: true, ..gpu(0) }, gpu(1)];
    let (out, seen) = ask(m, "headless", &[]).await;
    assert!(out.is_ok(), "{out:?}");
    let progress = seen.progress.lock().unwrap().clone();
    assert!(progress.iter().any(|p| p.p.note.as_deref() == Some("loading headless on GPU 1")), "{progress:?}");
    let call = m.calls_of("headless.gguf")[0].clone();
    assert_eq!((arg(&call, "-dev"), arg(&call, "-fit")), ("CUDA1", "off"), "the card without a monitor");
    let models = LLAMA.info().await.unwrap().1;
    let loaded = models.iter().find(|x| x.id == "llama/headless").unwrap();
    assert_eq!(loaded.gpus.as_deref(), Some(&["nvidia:1".to_string()][..]));
    LLAMA.stop().await;
    // the headless card is taken: the display card serves, alone
    pool.gpus.lock().unwrap()[1].used_b = 23 * GB;
    let (out, _) = ask(m, "headless", &[]).await;
    assert!(out.is_ok(), "{out:?}");
    assert_eq!(arg(m.calls_of("headless.gguf").last().unwrap(), "-dev"), "CUDA0");
    LLAMA.stop().await;
    *pool.gpus.lock().unwrap() = vec![gpu(0)];
}

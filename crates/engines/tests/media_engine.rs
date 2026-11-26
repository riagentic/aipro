//! The media engine against a fake worker (tests/fake/media_worker.py: engine.py's line protocol)
//! and a fake uv, on a fake machine: a throwaway home, one fake GPU from the injected pool, no real
//! model, GPU, network or anyone else's process touched. One test: the engine's state is the
//! process's, and the environment is set before anything reads it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Cap, Input, Mode, Output};
use aipro_engines::engines::Engine;
use aipro_engines::media::{MEDIA, pause, tokens};
use aipro_engines::run::{Progress, RunCtx};
use aipro_engines::{BoxFut, Pool, set_pool};
use aipro_io::probe::Probed;
use aipro_io::proc::POLICY;
use aipro_pick::models::{Model, RuntimeId, Store};
use aipro_runners::hw::{GB, Gpu, Hw, NO_HW};
use aipro_runners::llama_plan::Fit;
use aipro_sched::engine::EngineState;
use serde_json::{Value, json};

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
    fn engine(&self) -> PathBuf {
        self.home().join("engines/media")
    }
    /// Every request the fake worker got, oldest first.
    fn calls(&self) -> Vec<Value> {
        let log = std::fs::read_to_string(self.root.join("calls.jsonl")).unwrap_or_default();
        log.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }
    fn call_of(&self, prompt: &str) -> Option<Value> {
        self.calls().into_iter().find(|c| c["req"]["prompt"] == prompt)
    }
    fn uv_calls(&self) -> Vec<String> {
        let log = std::fs::read_to_string(self.root.join("uv.log")).unwrap_or_default();
        log.lines().map(String::from).collect()
    }
}

fn script(path: &Path, body: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    let mut p = std::fs::metadata(path).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut p, 0o755);
    std::fs::set_permissions(path, p).unwrap();
}

fn hw() -> Hw {
    let gpu = Gpu {
        id: "nvidia:0".into(),
        name: "Fake".into(),
        total_b: 24 * GB,
        used_b: 0,
        util: 0.0,
        display: false,
        procs: None,
    };
    Hw { gpus: vec![gpu], ram_total_b: 64 * GB, ram_used_b: 8 * GB, ..NO_HW }
}

struct FakePool;

impl Pool for FakePool {
    fn fit(&self, _: &str) -> Option<Fit> {
        None
    }
    fn remember_fit(&self, _: &str, _: Option<Fit>) {}
    fn probe(&self) -> BoxFut<'_, Probed> {
        Box::pin(async { Probed { hw: hw(), caps: vec![] } })
    }
    fn caps(&self) -> Vec<(String, String)> {
        vec![]
    }
    fn ollama_loaded(&self) -> BoxFut<'_, Vec<(String, u64)>> {
        Box::pin(async { vec![] })
    }
    fn ollama_unload<'a>(&'a self, _: &'a str) -> BoxFut<'a, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
}

type Seen = Arc<Mutex<Vec<Progress>>>;

fn ctx(name: &str, task: Cap, input: Input, params: Value, seen: &Seen) -> RunCtx {
    let s = seen.clone();
    RunCtx {
        model: Model { tasks: vec![task], ..Model::new(name, RuntimeId::Media, true) },
        endpoint: String::new(),
        task,
        input,
        params: serde_json::from_value(params).unwrap(),
        progress: Arc::new(move |p| s.lock().unwrap().push(p)),
        chunk: Arc::new(|_| {}),
        in_use: vec![],
        remote: false,
    }
}

fn prompt(p: &str) -> Input {
    Input { prompt: Some(p.into()), ..Input::default() }
}

async fn image(p: &str) -> (Result<Output, String>, Seen) {
    let seen = Seen::default();
    (MEDIA.run(ctx("z-image-turbo", Cap::Image, prompt(p), json!({}), &seen)).await, seen)
}

fn file(out: &Output) -> (String, String, BTreeMap<String, Value>) {
    let Output::Files { files } = out else { panic!("{out:?}") };
    (files[0].path.clone(), files[0].mime.clone(), files[0].meta.clone().unwrap())
}

fn alive(pid: &Value) -> bool {
    Path::new(&format!("/proc/{}", pid.as_u64().unwrap())).exists()
}

async fn until(what: &str, f: impl Fn() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(10), "{what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn steps(seen: &Seen) -> usize {
    seen.lock().unwrap().iter().filter(|p| p.p.phase.as_deref() == Some("run") && p.p.step.is_some()).count()
}

#[test]
fn media_engine() {
    let root = std::env::temp_dir().join(format!("aipro-media-test-{}", std::process::id()));
    let m = Machine { root: root.clone() };
    let fake = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake/media_worker.py");
    let (r, f) = (root.display(), fake.display());
    script(
        &root.join("bin/uv"),
        &format!(
            r#"case "$1" in venv|pip) echo "$*" >> {r}/uv.log ;; esac
if [ "$1" = pip ] && [ -e {r}/uv-fails ]; then echo "error: no matching distribution" >&2; exit 1; fi
if [ "$1" = venv ]; then mkdir -p "$4/bin"; printf '#!/bin/sh\nexec python3 {f} "$@"\n' > "$4/bin/python"; chmod +x "$4/bin/python"; fi"#
        ),
    );
    script(&root.join("bin/nvidia-smi"), "exit 1");
    // models on disk: an image model, a ComfyUI video model; ComfyUI's archive already fetched
    for id in ["z-image-turbo", "ltx25-distilled"] {
        let dir = m.home().join("models/media").join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(".aipro-complete"), "").unwrap();
    }
    let src = root.join("src/ComfyUI-0.37.0");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("main.py"), "").unwrap();
    std::fs::create_dir_all(m.engine()).unwrap();
    let tgz = m.engine().join("ComfyUI-0.37.0.tar.gz");
    let tar = std::process::Command::new("tar")
        .args(["-czf", &tgz.to_string_lossy(), "-C", &root.join("src").to_string_lossy(), "ComfyUI-0.37.0"])
        .status()
        .unwrap();
    assert!(tar.success());
    let path = format!("{}:{}", root.join("bin").display(), std::env::var("PATH").unwrap_or_default());
    // SAFETY: the only test of this binary, before its runtime starts: no other thread reads the
    // environment meanwhile.
    unsafe {
        std::env::set_var("AIPRO_HOME", m.home());
        std::env::set_var("HOME", root.join("user"));
        std::env::set_var("FAKE_MEDIA_LOG", root.join("calls.jsonl"));
        std::env::set_var("PATH", path);
    }
    POLICY.write().unwrap().hw = hw();
    set_pool(Arc::new(FakePool));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async {
        sets_up_resumably(&m).await;
        renders(&m).await;
        first_frame(&m).await;
        failures(&m).await;
        cancelled(&m).await;
        pauses().await;
        counts_tokens().await;
        MEDIA.stop().await;
        for c in m.calls() {
            assert!(!alive(&c["pid"]), "{c} outlived the engine's stop");
        }
        assert!(!m.home().join("run/media.pid").exists() && !m.home().join("run/media-uv.pid").exists());
    });
    drop(rt);
}

async fn sets_up_resumably(m: &Machine) {
    let (info, models) = MEDIA.info().await.unwrap();
    assert_eq!(
        (info.state, info.note.as_str()),
        (EngineState::Stopped, "sets up on first use (~10 GB of Python packages)")
    );
    let z = models.iter().find(|x| x.id == "media/z-image-turbo").unwrap();
    assert_eq!((z.store, z.download_b, z.ready), (Some(Store::Own), None, true));
    assert!(z.path.as_deref().unwrap().ends_with("models/media/z-image-turbo"));
    let chroma = models.iter().find(|x| x.id == "media/chroma1-hd").unwrap();
    assert!(chroma.download_b.is_some() && chroma.path.is_none(), "not here: downloaded on first use");
    // the packages fail: no marker, nothing claims to be installed
    std::fs::write(m.root.join("uv-fails"), "").unwrap();
    let (out, seen) = image("a cat").await;
    let err = out.unwrap_err();
    assert!(err.starts_with("uv pip: ") && err.contains("error: no matching distribution"), "{err}");
    assert!(
        seen.lock().unwrap().iter().any(|p| p.p.note.as_deref() == Some("setting up the media engine (once, ~10 GB)"))
    );
    assert!(!m.engine().join(".venv/.aipro-packages").exists());
    // again: the venv made before stays, the packages go in, the marker last
    std::fs::remove_file(m.root.join("uv-fails")).unwrap();
    let (out, _) = image("a cat").await;
    assert!(out.is_ok(), "{out:?}");
    let uv = m.uv_calls();
    assert_eq!(uv.iter().filter(|l| l.starts_with("venv --python 3.12 ")).count(), 1, "{uv:?}");
    assert_eq!(uv.iter().filter(|l| l.starts_with("pip install --python ")).count(), 3, "{uv:?}");
    assert!(uv.last().unwrap().contains("--no-deps"));
    let mark = std::fs::read_to_string(m.engine().join(".venv/.aipro-packages")).unwrap();
    assert_eq!(mark, aipro_media::media_env::marker());
}

async fn renders(m: &Machine) {
    let call = m.call_of("a cat").unwrap();
    assert_eq!((call["req"]["op"].as_str(), call["budget"].as_str()), (Some("image"), Some("0:24.0")));
    assert_eq!(call["argv"][0], "-u");
    let entry = call["argv"][1].as_str().unwrap();
    assert!(entry.ends_with("engines/media/src/engine.py") && Path::new(entry).exists(), "materialised: {entry}");
    let (out, seen) = image("a red cat").await;
    let (path, mime, meta) = file(&out.unwrap());
    assert!(std::fs::read(&path).unwrap().starts_with(b"\x89PNG") && mime == "image/png");
    assert!(path.starts_with(&m.home().join("outputs/media-").to_string_lossy().into_owned()));
    assert!(meta["seed"].is_i64() && meta["width"].is_u64() && meta["height"].is_u64(), "{meta:?}");
    let seen = seen.lock().unwrap().clone();
    assert!(seen.iter().all(|p| p.p.note.as_deref() != Some("making room")), "warm: no room to make");
    assert!(seen.iter().any(|p| p.p.note.as_deref() == Some("waiting for the media engine")));
    let run = seen.iter().find(|p| p.p.step == Some(1)).unwrap();
    assert_eq!(
        (run.p.note.as_deref(), run.p.unit.as_deref(), run.p.mode, run.p.mode_detail.as_deref(), run.fits_gpu),
        (Some("step 1 of 3"), Some("s/step"), Some(Mode::Vram), Some("1 card"), Some(true))
    );
    assert_eq!(seen.last().unwrap().p.unit.as_deref(), Some("s/image"));
    assert_eq!(m.call_of("a red cat").unwrap()["pid"], m.call_of("a cat").unwrap()["pid"], "one worker");
    let seed = MEDIA.run(ctx("z-image-turbo", Cap::Image, prompt("seeded"), json!({ "seed": 42 }), &Seen::default()));
    assert_eq!(file(&seed.await.unwrap()).2["seed"], 42);
    let (info, models) = MEDIA.info().await.unwrap();
    assert_eq!((info.state, info.loaded.clone()), (EngineState::Ready, vec!["media/z-image-turbo".to_string()]));
    assert_eq!(info.note, "z-image-turbo in memory");
    assert!(info.log.iter().any(|l| l == "[engine] image job") && info.log.iter().any(|l| l == "a library printing"));
    let z = models.iter().find(|x| x.id == "media/z-image-turbo").unwrap();
    assert_eq!((z.loaded, z.mode), (true, Some(Mode::Vram)));
}

async fn first_frame(m: &Machine) {
    let before = m.calls().len();
    let seen = Seen::default();
    let out = MEDIA.run(ctx("ltx25-distilled", Cap::Video, prompt("a dog runs"), json!({}), &seen)).await;
    let (path, mime, meta) = file(&out.unwrap());
    assert_eq!((std::fs::read_to_string(&path).unwrap().as_str(), mime.as_str()), ("video", "video/mp4"));
    assert_eq!(
        (&meta["frames"], &meta["fps"], &meta["secs"], &meta["sound"]),
        (&json!(48), &json!(24), &json!(2.0), &json!(true))
    );
    let calls: Vec<Value> = m.calls().split_off(before);
    let ops: Vec<&str> = calls.iter().map(|c| c["req"]["op"].as_str().unwrap()).collect();
    assert_eq!(ops, ["image", "unload", "video"], "the image model warm; then it goes for the video model");
    let frame = calls[0]["req"]["out"].as_str().unwrap();
    assert_eq!(calls[2]["req"]["image"], frame);
    assert!(!Path::new(frame).exists(), "the first frame is gone with the request");
    assert!(
        seen.lock().unwrap().iter().any(|p| p.p.note.as_deref() == Some("first frame (z-image-turbo) · step 1 of 3"))
    );
    // ComfyUI: unpacked whole from its archive, which then goes
    assert!(m.engine().join("ComfyUI-0.37.0/main.py").exists());
    assert!(!m.engine().join("ComfyUI-0.37.0.tar.gz").exists() && !m.engine().join("ComfyUI-0.37.0.part").exists());
    assert_eq!(calls[2]["req"]["comfy"]["dir"], m.engine().join("ComfyUI-0.37.0").to_string_lossy().as_ref());
    assert_eq!(MEDIA.info().await.unwrap().0.loaded, ["media/ltx25-distilled"]);
}

async fn failures(m: &Machine) {
    let bad = MEDIA.run(ctx("z-image-turbo", Cap::Image, prompt("x"), json!({ "bogus": 1 }), &Seen::default()));
    assert!(bad.await.unwrap_err().starts_with("params bogus not accepted"));
    let no = MEDIA.run(ctx("z-image-turbo", Cap::Image, Input::default(), json!({}), &Seen::default()));
    assert!(no.await.unwrap_err().starts_with(r#""image" takes { prompt"#));
    // an error answered: the worker lives on, the half-written file goes
    assert_eq!(image("fail").await.0, Err("RuntimeError: boom".into()));
    assert!(!Path::new(m.call_of("fail").unwrap()["req"]["out"].as_str().unwrap()).exists());
    assert_eq!(MEDIA.info().await.unwrap().0.state, EngineState::Ready);
    // the worker dies: what its log said, and it holds nothing
    let err = image("crash").await.0.unwrap_err();
    assert!(err.contains("CUDA out of memory"), "{err}");
    let info = MEDIA.info().await.unwrap().0;
    assert!(info.loaded.is_empty() && info.state == EngineState::Stopped, "{info:?}");
}

async fn cancelled(m: &Machine) {
    let seen = Seen::default();
    let first = tokio::spawn(MEDIA.run(ctx("z-image-turbo", Cap::Image, prompt("slow cat"), json!({}), &seen)));
    until("the slow render never ran", || steps(&seen) > 0).await;
    let next = tokio::spawn(image("next"));
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(m.call_of("next").is_none(), "one job at a time");
    first.abort(); // the caller is gone
    let _ = first.await;
    let (out, _) = next.await.unwrap();
    assert!(out.is_ok(), "{out:?}");
    let slow = m.call_of("slow cat").unwrap();
    assert!(!alive(&slow["pid"]), "the cancelled render's worker is gone");
    assert_ne!(m.call_of("next").unwrap()["pid"], slow["pid"], "the next job runs on a fresh worker");
    assert!(!Path::new(slow["req"]["out"].as_str().unwrap()).exists(), "no half render left");
    // a request cancelled while it waits for its turn leaves the queue: nothing reaches the worker
    let busy = tokio::spawn(image("slow two"));
    until("the second slow render never ran", || m.call_of("slow two").is_some()).await;
    let waiting = tokio::spawn(image("never sent"));
    tokio::time::sleep(Duration::from_millis(100)).await;
    waiting.abort();
    assert!(busy.await.unwrap().0.is_ok());
    assert!(m.call_of("never sent").is_none());
}

async fn pauses() {
    MEDIA.stop().await;
    assert!(!pause(true).await, "nothing running: nothing to hold");
    let paused = aipro_io::paths::home().join("engines/media/paused");
    let seen = Seen::default();
    let job = tokio::spawn(MEDIA.run(ctx("z-image-turbo", Cap::Image, prompt("slow pause"), json!({}), &seen)));
    until("the render never ran", || steps(&seen) > 0).await;
    assert!(pause(true).await && paused.exists());
    tokio::time::sleep(Duration::from_millis(400)).await; // a step in flight lands
    let held = steps(&seen);
    tokio::time::sleep(Duration::from_millis(800)).await;
    assert_eq!(steps(&seen), held, "held between steps");
    assert!(held < 3);
    assert!(pause(false).await && !paused.exists());
    assert!(job.await.unwrap().is_ok());
}

async fn counts_tokens() {
    assert_eq!(tokens("z-image-turbo", "a b c").await, Ok((3, 77)));
    assert_eq!(tokens("nope", "x").await, Err("media/nope is not a media model".into()));
}

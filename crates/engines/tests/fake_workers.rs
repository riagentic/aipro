//! The whisper, speech, forecast, music and colorize engines against fakes (tests/fake/: whisper.py
//! for whisper-server, worker.py for the Python workers, uv.py, acestep.py for ACE-Step, bw2col.py
//! for bw2col's CLI; git and cmake as scripts) on a fake machine: a throwaway home, one fake GPU from
//! the injected pool, no real model, GPU or running process touched. One test: the engines' state
//! is the process's, and the environment is set before anything reads it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aipro_contract::{Input, Output};
use aipro_engines::colorize::COLORIZE;
use aipro_engines::engines::Engine;
use aipro_engines::forecast::FORECAST;
use aipro_engines::music::MUSIC;
use aipro_engines::run::{Progress, RunCtx};
use aipro_engines::speech::SPEECH;
use aipro_engines::whisper::WHISPER;
use aipro_engines::{BoxFut, Pool, set_pool};
use aipro_io::probe::Probed;
use aipro_pick::models::Model;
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
    /// Every record a fake wrote, oldest first.
    fn calls(&self) -> Vec<Value> {
        let log = std::fs::read_to_string(self.root.join("calls.jsonl")).unwrap_or_default();
        log.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }
    fn calls_with(&self, key: &str) -> Vec<Value> {
        self.calls().into_iter().filter(|c| !c[key].is_null()).collect()
    }
    fn file(&self, path: &str, body: &str) -> PathBuf {
        let p = self.root.join(path);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, body).unwrap();
        aipro_io::paths::store_changed(); // as a download or an adoption says
        p
    }
}

fn script(path: &Path, body: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    let mut p = std::fs::metadata(path).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut p, 0o755);
    std::fs::set_permissions(path, p).unwrap();
}

fn gpu() -> Gpu {
    Gpu {
        id: "nvidia:0".into(),
        name: "Fake".into(),
        total_b: 24 * GB,
        used_b: 0,
        util: 0.0,
        display: false,
        procs: None,
    }
}

/// One empty 24 GB card.
struct FakePool;

impl Pool for FakePool {
    fn fit(&self, _: &str) -> Option<Fit> {
        None
    }
    fn remember_fit(&self, _: &str, _: Option<Fit>) {}
    fn probe(&self) -> BoxFut<'_, Probed> {
        let hw = Hw { gpus: vec![gpu()], ram_total_b: 64 * GB, ram_used_b: 8 * GB, ..NO_HW };
        Box::pin(async move { Probed { hw, caps: vec![] } })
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

fn notes(seen: &Seen) -> Vec<String> {
    seen.lock().unwrap().iter().filter_map(|p| p.p.note.clone()).collect()
}

async fn model_of(e: &dyn Engine, name: &str) -> Model {
    let models = e.info().await.unwrap().1;
    models.into_iter().find(|m| m.name == name).unwrap_or_else(|| panic!("{name} not listed"))
}

async fn ask(e: &dyn Engine, name: &str, input: Input, params: Value) -> (Result<Output, String>, Seen) {
    let seen: Seen = Arc::default();
    (e.run(ctx(model_of(e, name).await, input, params, &seen)).await, seen)
}

fn ctx(model: Model, input: Input, params: Value, seen: &Seen) -> RunCtx {
    let s = seen.clone();
    let params: BTreeMap<String, Value> = serde_json::from_value(params).unwrap();
    RunCtx {
        task: model.tasks[0],
        model,
        endpoint: String::new(),
        input,
        params,
        progress: Arc::new(move |p| s.lock().unwrap().push(p)),
        chunk: Arc::new(|_| {}),
        in_use: vec![],
        remote: false,
    }
}

fn files(out: Result<Output, String>) -> Vec<aipro_contract::File> {
    match out {
        Ok(Output::Files { files }) => files,
        x => panic!("{x:?}"),
    }
}

fn value(out: Result<Output, String>) -> Value {
    match out {
        Ok(Output::Value { value }) => value,
        x => panic!("{x:?}"),
    }
}

fn alive(pid: &Value) -> bool {
    Path::new(&format!("/proc/{}", pid.as_u64().unwrap())).exists()
}

async fn until(what: &str, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(10), "{what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// A request started, then dropped once `started` holds: the caller is gone.
async fn cancel(run: BoxFut<'static, Result<Output, String>>, started: impl FnMut() -> bool) {
    let req = tokio::spawn(run);
    until("never started", started).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    req.abort();
    assert!(req.await.unwrap_err().is_cancelled());
}

#[test]
fn fake_workers() {
    let root = std::env::temp_dir().join(format!("aipro-workers-test-{}", std::process::id()));
    let m = Machine { root: root.clone() };
    let fake = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake");
    let py = |f: &str| format!("exec python3 {} \"$@\"", fake.join(f).display());
    let bin = root.join("bin");
    script(&bin.join("nvidia-smi"), "echo 'CUDA Version: 12.8'");
    script(&bin.join("uv"), &py("uv.py"));
    script(&bin.join("deno"), &py("bw2col.py"));
    // whisper.cpp's build: a clone, a configure, a build that leaves the fake server
    script(&bin.join("git"), "mkdir -p \"$5\" && touch \"$5/CMakeLists.txt\"");
    script(&root.join("whisper-server"), &py("whisper.py"));
    let built = format!(
        "case \"$*\" in *--build*) mkdir -p build/bin && cp {} build/bin/;; esac",
        root.join("whisper-server").display()
    );
    script(&bin.join("cmake"), &built);
    std::fs::create_dir_all(root.join("user")).unwrap();
    // SAFETY: the only test of this binary, before its runtime starts: no other thread reads the
    // environment meanwhile.
    unsafe {
        std::env::set_var("AIPRO_HOME", m.home());
        std::env::set_var("HOME", root.join("user")); // no adopted builds of the user's
        std::env::set_var("AIPRO_MUSIC_ROOT", root.join("music"));
        std::env::set_var("AIPRO_COLORIZE_ROOT", root.join("bw2col"));
        std::env::set_var("FAKE_LOG", root.join("calls.jsonl"));
        // no real whisper-server, uv or deno from the machine
        std::env::set_var("PATH", format!("{}:/usr/bin:/bin", bin.display()));
    }
    set_pool(Arc::new(FakePool));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async {
        whisper(&m).await;
        speech(&m).await;
        forecast(&m).await;
        music(&m).await;
        colorize(&m).await;
        for e in [&WHISPER as &dyn Engine, &SPEECH, &FORECAST, &MUSIC, &COLORIZE] {
            e.stop().await;
        }
        for c in m.calls().iter().filter(|c| !c["pid"].is_null()) {
            assert!(!alive(&c["pid"]), "{c} outlived its engine's stop");
        }
        for e in std::fs::read_dir(m.home().join("run")).unwrap().flatten() {
            let pid = std::fs::read_to_string(e.path()).unwrap();
            assert!(!alive(&json!(pid.split(' ').next().unwrap().parse::<u64>().unwrap())), "{e:?} still runs");
        }
    });
    drop(rt);
}

fn audio(m: &Machine, lang: Option<&str>) -> Input {
    let a = m.file("in/talk.wav", "RIFF talk");
    Input { audio: Some(a.to_string_lossy().into()), lang: lang.map(String::from), ..Input::default() }
}

async fn whisper(m: &Machine) {
    m.file("home/models/whisper/ggml-base.bin", "ggml");
    let info = WHISPER.info().await.unwrap().0;
    assert_eq!((info.state, info.note.as_str()), (EngineState::Stopped, "whisper.cpp builds on first use"));
    // built on first use, then served on the CPU (no GPU measured yet)
    let (out, seen) = ask(&WHISPER, "ggml-base", audio(m, None), json!({})).await;
    let v = value(out);
    assert_eq!((v["text"].as_str(), v["lang"].as_str()), (Some("Ahoj světe"), Some("cs")));
    let words = &v["segments"][0]["words"];
    assert_eq!((words[1]["word"].as_str(), words[1]["p"].as_f64()), (Some("světe"), Some(0.6)), "pieces joined");
    assert!(v.get("toEnglish").is_none());
    assert!(notes(&seen).iter().any(|n| n.starts_with("building whisper.cpp (")), "{:?}", notes(&seen));
    assert!(
        m.home().join("engines/whisper/bin/whisper-server").exists() && !m.home().join("engines/whisper/src").exists()
    );
    let start = &m.calls_with("args")[0];
    assert!(start["args"].as_array().unwrap().contains(&json!("-ng")), "{start}");
    let form = &m.calls_with("form")[0]["form"];
    assert_eq!(form, &json!({ "file": "RIFF talk@talk.wav", "response_format": "verbose_json", "language": "auto" }));
    let info = WHISPER.info().await.unwrap().0;
    assert_eq!(
        (info.state, info.loaded.clone(), info.adopted),
        (EngineState::Ready, vec!["whisper/ggml-base".to_string()], false)
    );
    // a GPU measured: placed by the referee; a turbo model translates later (aipro's toEnglish)
    aipro_io::proc::POLICY.write().unwrap().hw = Hw { gpus: vec![gpu()], ..NO_HW };
    m.file("home/models/whisper/ggml-large-v3-turbo.bin", "ggml");
    let v = value(
        ask(&WHISPER, "ggml-large-v3-turbo", audio(m, None), json!({ "translate": true, "temperature": 0.2 })).await.0,
    );
    assert_eq!(v["toEnglish"], json!(true));
    let form = &m.calls_with("form").pop().unwrap()["form"];
    assert_eq!((form.get("translate"), form["temperature"].as_str()), (None, Some("0.2")));
    let start = m.calls_with("args").pop().unwrap();
    assert_eq!(
        (start["gpu"].as_str(), start["args"][7].as_str(), start["args"][8].as_str()),
        (Some("0"), Some("-dev"), Some("0"))
    );
    // asked in English: nothing to translate after
    let v = value(ask(&WHISPER, "ggml-large-v3-turbo", audio(m, Some("en")), json!({ "translate": "true" })).await.0);
    assert!(v.get("toEnglish").is_none(), "{v}");
    // two cold requests at once: one process
    m.file("home/models/whisper/ggml-small.bin", "ggml");
    let (a, b) = tokio::join!(
        ask(&WHISPER, "ggml-small", audio(m, None), json!({})),
        ask(&WHISPER, "ggml-small", audio(m, None), json!({}))
    );
    assert!(a.0.is_ok() && b.0.is_ok(), "{:?} {:?}", a.0, b.0);
    assert_eq!(m.calls_with("args").iter().filter(|c| c["model"] == "ggml-small.bin").count(), 1);
    // a load that fails says why and leaves nothing
    m.file("home/models/whisper/ggml-die.bin", "ggml");
    assert_eq!(ask(&WHISPER, "ggml-die", audio(m, None), json!({})).await.0, Err("error: failed to load model".into()));
    // a cancelled load leaves no process, no entry
    m.file("home/models/whisper/ggml-never.bin", "ggml");
    let seen = Seen::default();
    let c = ctx(model_of(&WHISPER, "ggml-never").await, audio(m, None), json!({}), &seen);
    cancel(WHISPER.run(c), || m.calls_with("args").iter().any(|c| c["model"] == "ggml-never.bin")).await;
    let never = m.calls_with("args").into_iter().find(|c| c["model"] == "ggml-never.bin").unwrap();
    until("the cancelled load's process lives on", || !alive(&never["pid"])).await;
    let info = WHISPER.info().await.unwrap().0;
    assert_eq!(info.state, EngineState::Ready, "no half-registered server");
    assert!(
        !info.loaded.contains(&"whisper/ggml-never".to_string())
            && !info.loaded.contains(&"whisper/ggml-die".to_string())
    );
    // what it takes
    let no_audio = ask(&WHISPER, "ggml-base", Input::default(), json!({})).await.0;
    assert_eq!(no_audio, Err(r#""transcribe" takes { audio: <path or blob:id>, lang? }"#.into()));
    let bad = ask(&WHISPER, "ggml-base", audio(m, None), json!({ "beam": 5 })).await.0.unwrap_err();
    assert!(bad.starts_with("params beam not accepted"), "{bad}");
    WHISPER.unload("whisper/ggml-small").await;
    assert_eq!(WHISPER.info().await.unwrap().0.loaded, ["whisper/ggml-base", "whisper/ggml-large-v3-turbo"]);
    // a server that died after loading is not loaded, and its next request starts a new one
    let base = m.calls_with("args").into_iter().find(|c| c["model"] == "ggml-base.bin").unwrap();
    unsafe { libc::kill(base["pid"].as_u64().unwrap() as i32, libc::SIGKILL) };
    let t = Instant::now();
    while WHISPER.info().await.unwrap().0.loaded.contains(&"whisper/ggml-base".to_string()) {
        assert!(t.elapsed() < Duration::from_secs(10), "a dead server still counts as loaded");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let starts = |m: &Machine| m.calls_with("args").iter().filter(|c| c["model"] == "ggml-base.bin").count();
    let before = starts(m);
    assert_eq!(
        value(ask(&WHISPER, "ggml-base", audio(m, None), json!({})).await.0)["text"].as_str(),
        Some("Ahoj světe")
    );
    assert_eq!(starts(m), before + 1, "the dead server was replaced");
    WHISPER.stop().await;
    assert_eq!(WHISPER.info().await.unwrap().0.state, EngineState::Stopped);
}

fn say(text: &str, lang: Option<&str>) -> Input {
    Input { text: Some(text.into()), lang: lang.map(String::from), ..Input::default() }
}

fn speech_workers(m: &Machine) -> Vec<Value> {
    m.calls().into_iter().filter(|c| c["worker"] == "speech.py").collect()
}

async fn speech(m: &Machine) {
    m.file("home/models/speech/kokoro-v1.0/kokoro-v1.0.onnx", "onnx");
    m.file("home/models/speech/kokoro-v1.0/voices-v1.0.bin", "voices");
    m.file("home/models/speech/cs_CZ-jirka-medium/cs_CZ-jirka-medium.onnx", "onnx");
    m.file("home/models/speech/cs_CZ-jirka-medium/cs_CZ-jirka-medium.onnx.json", r#"{"language":{"code":"cs_CZ"}}"#);
    let piper = model_of(&SPEECH, "piper-cs_CZ-jirka-medium").await;
    assert_eq!((piper.langs, piper.family.as_str(), piper.need_b), (Some(vec!["cs".to_string()]), "piper", Some(0)));
    // a failed install says uv's last lines and leaves no half venv
    m.file("uv-fail", "");
    let (out, seen) = ask(&SPEECH, "kokoro-v1.0", say("Hello", Some("en")), json!({})).await;
    assert_eq!(out, Err("uv pip: Resolving dependencies error: no matching distribution".into()));
    assert_eq!(notes(&seen), ["setting up the speech engine (once)"]);
    assert!(!m.home().join("engines/speech/.venv").exists());
    std::fs::remove_file(m.root.join("uv-fail")).unwrap();
    // installed, then spoken: the worker loads the model the first time
    let (out, seen) = ask(&SPEECH, "kokoro-v1.0", say("Hello", Some("en")), json!({ "speed": 1.2 })).await;
    let f = files(out).remove(0);
    assert_eq!((std::fs::read_to_string(&f.path).unwrap().as_str(), f.mime.as_str()), ("RIFF Hello", "audio/wav"));
    let meta = f.meta.unwrap();
    assert_eq!(
        (meta["voice"].as_str(), meta["secs"].as_f64(), meta["lang"].as_str()),
        (Some("af_heart"), Some(2.0), Some("en"))
    );
    assert_eq!(
        seen.lock().unwrap().iter().find(|p| p.p.note.as_deref() == Some("speaking")).unwrap().p.phase.as_deref(),
        Some("load")
    );
    assert_eq!(seen.lock().unwrap().last().unwrap().p.unit.as_deref(), Some("×realtime"));
    let (_, seen) = ask(&SPEECH, "kokoro-v1.0", say("Again", None), json!({})).await;
    assert_eq!(seen.lock().unwrap()[0].p.phase.as_deref(), Some("run"), "warm");
    let info = SPEECH.info().await.unwrap().0;
    assert_eq!(
        (info.loaded.clone(), info.note.as_str(), info.state),
        (vec!["speech/kokoro-v1.0".to_string()], "kokoro-v1.0 in memory", EngineState::Ready)
    );
    assert!(info.log.iter().any(|l| l == "a library says hello"), "{:?}", info.log);
    // refusals in aipro's words
    let out = ask(&SPEECH, "kokoro-v1.0", say("Ahoj", Some("cs")), json!({})).await.0;
    assert_eq!(
        out,
        Err(r#"speech/kokoro-v1.0 does not speak "cs" — ask with lang so aipro picks a voice that does"#.into())
    );
    assert_eq!(
        ask(&SPEECH, "kokoro-v1.0", Input::default(), json!({})).await.0,
        Err(r#""speech" takes { text, lang?, voice? }"#.into())
    );
    assert_eq!(
        ask(&SPEECH, "kokoro-v1.0", say("bad", None), json!({})).await.0,
        Err("ValueError: no such voice".into())
    );
    // a cancelled job: the next one gets its own answer from the same worker
    let seen = Seen::default();
    let c = ctx(model_of(&SPEECH, "kokoro-v1.0").await, say("slow", None), json!({}), &seen);
    cancel(SPEECH.run(c), || notes(&seen).iter().any(|n| n == "speaking")).await;
    let f = files(ask(&SPEECH, "piper-cs_CZ-jirka-medium", say("Ahoj", Some("cs")), json!({})).await.0).remove(0);
    assert_eq!(std::fs::read_to_string(&f.path).unwrap(), "RIFF Ahoj");
    assert_eq!(speech_workers(m).len(), 1);
    // a worker that dies fails its job at once (never a wait forever), and the next starts afresh
    let t = Instant::now();
    assert_eq!(
        ask(&SPEECH, "kokoro-v1.0", say("die", None), json!({})).await.0,
        Err("RuntimeError: voice crashed".into())
    );
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    assert!(SPEECH.info().await.unwrap().0.loaded.is_empty(), "nothing warm in a dead worker");
    let (a, b) = tokio::join!(
        ask(&SPEECH, "kokoro-v1.0", say("a", None), json!({})),
        ask(&SPEECH, "kokoro-v1.0", say("b", None), json!({}))
    );
    assert!(a.0.is_ok() && b.0.is_ok());
    assert_eq!(speech_workers(m).len(), 2, "one worker for both");
    SPEECH.stop().await;
    assert_eq!(SPEECH.info().await.unwrap().0.state, EngineState::Stopped);
}

async fn forecast(m: &Machine) {
    m.file("home/models/forecast/chronos-2/.aipro-complete", "");
    let model = model_of(&FORECAST, "chronos-2").await;
    assert_eq!((model.store, model.download_b), (Some(aipro_pick::models::Store::Own), None));
    let series = |s: &[f64], h: Option<u64>| Input { series: Some(s.to_vec()), horizon: h, ..Input::default() };
    let (out, seen) = ask(&FORECAST, "chronos-2", series(&[1.0, 2.0, 3.0], Some(2)), json!({ "seed": 1 })).await;
    assert_eq!(value(out), json!({ "forecast": [3.0, 3.0], "low": [2.0, 2.0], "high": [4.0, 4.0] }));
    assert!(notes(&seen).contains(&"forecasting 2 from 3".to_string()));
    let w = m.calls().into_iter().find(|c| c["worker"] == "forecast.py").unwrap();
    assert_eq!(w["env"]["CUDA_VISIBLE_DEVICES"], "", "CPU only");
    let info = FORECAST.info().await.unwrap().0;
    assert_eq!((info.loaded, info.note.as_str()), (vec!["forecast/chronos-2".to_string()], "Chronos-2 in memory"));
    let bad = ask(&FORECAST, "chronos-2", series(&[1.0], None), json!({ "temperature": 1 })).await.0;
    assert_eq!(bad, Err(r#""forecast" takes no params (temperature)"#.into()));
    let bad = ask(&FORECAST, "chronos-2", series(&[1.0, 2.0, 3.0], Some(0)), json!({})).await.0;
    assert_eq!(bad, Err("horizon is a whole number, 1–1024".into()));
    FORECAST.stop().await;
    assert_eq!(FORECAST.info().await.unwrap().0.state, EngineState::Stopped);
}

fn tune(prompt: &str) -> Input {
    Input { prompt: Some(prompt.into()), ..Input::default() }
}

async fn music(m: &Machine) {
    std::fs::create_dir_all(m.root.join("music/engine/acestep")).unwrap();
    let api = m.root.join("music/engine/.venv/bin/acestep-api");
    script(
        &api,
        &format!(
            "exec python3 {} \"$@\"",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake/acestep.py").display()
        ),
    );
    m.file("music/checkpoints/acestep-v15-turbo/model.safetensors", "w");
    m.file(
        "music/checkpoints/acestep-v15-sft/model.safetensors.index.json",
        r#"{"weight_map":{"a":"model-1.safetensors"}}"#,
    );
    let (info, models) = MUSIC.info().await.unwrap();
    assert_eq!((info.state, info.note.as_str()), (EngineState::Stopped, "starts on first request"));
    let names: Vec<&str> = models.iter().map(|x| x.name.as_str()).collect();
    assert_eq!(names, ["acestep-v15-turbo"], "an incomplete checkpoint is no model");
    assert_eq!((models[0].quant.as_str(), models[0].need_b), ("turbo", Some(11 * GB)));
    let (out, seen) = ask(&MUSIC, "acestep-v15-turbo", tune("lofi"), json!({ "seed": 3 })).await;
    let f = files(out).remove(0);
    assert_eq!(
        (std::fs::read_to_string(&f.path).unwrap().as_str(), f.meta.unwrap()["bpm"].clone()),
        ("RIFF lofi", json!(90))
    );
    let n = notes(&seen);
    for want in ["making room", "starting on GPU 0", "loading acestep-v15-turbo", "queued", "Preparing inputs"] {
        assert!(n.iter().any(|x| x == want), "{want} in {n:?}");
    }
    let job = &m.calls_with("job")[0]["job"];
    assert_eq!(
        (job["inference_steps"].clone(), job["lyrics"].clone(), job["use_random_seed"].clone()),
        (json!(8), json!("[inst]"), json!(false))
    );
    assert_eq!(m.calls_with("acestep")[0]["gpu"], "0");
    let info = MUSIC.info().await.unwrap().0;
    assert_eq!((info.state, info.loaded), (EngineState::Ready, vec!["music/acestep-v15-turbo".to_string()]));
    // loaded: no new start; a render only served over HTTP is fetched
    let f = files(ask(&MUSIC, "acestep-v15-turbo", tune("remote"), json!({})).await.0).remove(0);
    assert_eq!(std::fs::read_to_string(&f.path).unwrap(), "RIFF served");
    assert_eq!(m.calls_with("acestep").len(), 1);
    assert_eq!(ask(&MUSIC, "acestep-v15-turbo", tune("fail"), json!({})).await.0, Err("CUDA out of memory".into()));
    assert_eq!(
        ask(&MUSIC, "acestep-v15-turbo", Input::default(), json!({})).await.0,
        Err(r#""music" takes { prompt, lyrics? }"#.into())
    );
    // cancelled: ACE-Step has no job cancel — the sidecar stops
    let seen = Seen::default();
    let c = ctx(model_of(&MUSIC, "acestep-v15-turbo").await, tune("slow"), json!({}), &seen);
    cancel(MUSIC.run(c), || notes(&seen).iter().any(|n| n == "Preparing inputs")).await;
    let sidecar = m.calls_with("acestep")[0]["pid"].clone();
    until("the sidecar outlived a cancelled job", || !alive(&sidecar)).await;
    until("still listed as running", || !m.home().join("run/music.pid").exists()).await;
    let info = MUSIC.info().await.unwrap().0;
    assert_eq!((info.state, info.loaded), (EngineState::Stopped, vec![]));

    // Two requests at once: the second waits for the first. Its model's load stops the sidecar
    // (another model's weights), so without the turn it stopped the job that was running.
    m.file("music/checkpoints/acestep-v15-sft/model-1.safetensors", "w");
    let (a, b) = (Seen::default(), Seen::default());
    let first = tokio::spawn(MUSIC.run(ctx(model_of(&MUSIC, "acestep-v15-turbo").await, tune("slow"), json!({}), &a)));
    until("the first job runs", || notes(&a).iter().any(|n| n == "Preparing inputs")).await;
    let starts = m.calls_with("acestep").len();
    let second = tokio::spawn(MUSIC.run(ctx(model_of(&MUSIC, "acestep-v15-sft").await, tune("second"), json!({}), &b)));
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(!first.is_finished(), "the other request's load stopped the job that was running");
    assert_eq!(m.calls_with("acestep").len(), starts, "a second sidecar beside a running job");
    first.abort();
    let _ = first.await;
    let f = files(second.await.unwrap()).remove(0);
    assert_eq!(std::fs::read_to_string(&f.path).unwrap(), "RIFF second");
    assert_eq!(m.calls_with("acestep").len(), starts + 1, "the second model's sidecar");
    MUSIC.stop().await;

    // started from the panel, it comes up idle
    MUSIC.start().await.unwrap();
    let info = MUSIC.info().await.unwrap().0;
    assert_eq!((info.state, info.note.as_str()), (EngineState::Ready, "idle — loads on first request"));
    MUSIC.stop().await;
}

fn picture(m: &Machine, name: &str) -> Input {
    Input { image: Some(m.file(&format!("in/{name}.png"), "bw").to_string_lossy().into()), ..Input::default() }
}

fn film(m: &Machine, name: &str) -> Input {
    Input { video: Some(m.file(&format!("in/{name}.mp4"), "bw").to_string_lossy().into()), ..Input::default() }
}

fn image_workers(m: &Machine) -> Vec<Value> {
    m.calls().into_iter().filter(|c| c["worker"] == "colorize.py").collect()
}

async fn colorize(m: &Machine) {
    let r = m.root.join("bw2col");
    m.file("bw2col/cli/main.ts", "");
    m.file("bw2col/cli/scripts/colorize.py", "");
    m.file("bw2col/cli/scripts/colormnet/saves/DINOv2FeatureV6_LocalAtten_s2_154000.pth", "");
    let worker = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake/worker.py");
    script(&r.join("cli/scripts/.venv/bin/python"), &format!("exec python3 {} \"$@\"", worker.display()));
    let (info, models) = COLORIZE.info().await.unwrap();
    assert_eq!((info.state, info.adopted), (EngineState::Stopped, true));
    assert_eq!(models.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), ["ddcolor", "propagation"]);
    // images: one warm worker per variant
    let f = files(ask(&COLORIZE, "ddcolor", picture(m, "a"), json!({})).await.0).remove(0);
    assert!(std::fs::read_to_string(&f.path).unwrap().starts_with("PNG "));
    assert_eq!(f.meta.unwrap()["model"], "artistic");
    assert!(files(ask(&COLORIZE, "ddcolor", picture(m, "b"), json!({})).await.0)[0].path.ends_with(".png"));
    let w = image_workers(m);
    assert_eq!(
        (w.len(), w[0]["env"]["DDCOLOR_MODEL"].as_str(), w[0]["env"]["CUDA_DEVICE_ID"].as_str()),
        (1, Some("artistic"), Some("0"))
    );
    assert!(ask(&COLORIZE, "ddcolor", picture(m, "c"), json!({ "ddcolor_model": "tiny" })).await.0.is_ok());
    assert_eq!(image_workers(m).len(), 2, "another variant: another worker");
    assert_eq!(COLORIZE.info().await.unwrap().0.note, "DDColor tiny in memory");
    assert_eq!(
        ask(&COLORIZE, "ddcolor", picture(m, "bad"), json!({ "ddcolor_model": "tiny" })).await.0,
        Err("cannot read image".into())
    );
    let bad = ask(&COLORIZE, "ddcolor", picture(m, "x"), json!({ "quality": "ultra" })).await.0;
    assert_eq!(bad, Err("quality: one of draft, normal, best".into()));
    // a cancelled picture stops the worker: its late answer would go to the next one
    let seen = Seen::default();
    let c = ctx(model_of(&COLORIZE, "ddcolor").await, picture(m, "slow"), json!({ "ddcolor_model": "tiny" }), &seen);
    cancel(COLORIZE.run(c), || notes(&seen).iter().any(|n| n == "DDColor tiny")).await;
    let slow = image_workers(m).pop().unwrap();
    until("the worker outlived a cancelled picture", || !alive(&slow["pid"])).await;
    let f = files(ask(&COLORIZE, "ddcolor", picture(m, "d"), json!({ "ddcolor_model": "tiny" })).await.0).remove(0);
    assert!(std::fs::read_to_string(&f.path).unwrap().ends_with("d.png"), "its own answer");
    let t = Instant::now();
    let died = ask(&COLORIZE, "ddcolor", picture(m, "die"), json!({ "ddcolor_model": "tiny" })).await.0;
    assert_eq!(died, Err("RuntimeError: CUDA error: an illegal memory access".into()));
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    // a video: bw2col's CLI, its stages read from stdout and stderr
    let work = m.home().join("work");
    let (out, seen) = ask(&COLORIZE, "propagation", film(m, "in"), json!({})).await;
    let f = files(out).remove(0);
    assert!(std::fs::read_to_string(&f.path).unwrap().starts_with("MP4 "));
    assert_eq!(f.meta.unwrap()["secs"], json!(4.0));
    let n = notes(&seen);
    for want in ["reading the video", "extracting frames", "colouring 1/2", "done"] {
        assert!(n.iter().any(|x| x == want), "{want} in {n:?}");
    }
    let call = m.calls_with("bw2col").pop().unwrap();
    assert_eq!(Path::new(call["cwd"].as_str().unwrap()), r);
    assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0, "its frames gone");
    let failed = ask(&COLORIZE, "propagation", film(m, "fail"), json!({})).await.0.unwrap_err();
    assert_eq!(failed, "Fatal: ffmpeg failed");
    assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0);
    // a cancelled video leaves no process, no frames, no half video
    let seen = Seen::default();
    let c = ctx(model_of(&COLORIZE, "propagation").await, film(m, "slow"), json!({}), &seen);
    cancel(COLORIZE.run(c), || notes(&seen).iter().any(|n| n == "colouring 1/2")).await;
    let slow = m.calls_with("bw2col").pop().unwrap();
    until("the CLI outlived its cancelled video", || !alive(&slow["pid"])).await;
    until("its frames are left", || std::fs::read_dir(&work).unwrap().count() == 0).await;
    let outs = std::fs::read_dir(m.home().join("outputs")).unwrap().flatten();
    let videos: Vec<String> =
        outs.map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".mp4")).collect();
    assert_eq!(videos.len(), 1, "only the finished one: {videos:?}");
    let missing = ask(&COLORIZE, "propagation", Input::default(), json!({})).await.0;
    assert_eq!(missing, Err(r#""video.colorize" takes { video }"#.into()));
    // no deno: a video is refused, saying why, and the engine shows it
    std::fs::rename(m.root.join("bin/deno"), m.root.join("deno")).unwrap();
    let (info, _) = COLORIZE.info().await.unwrap();
    assert_eq!((info.state, info.note.as_str()), (EngineState::Missing, "no deno on PATH"));
    assert_eq!(ask(&COLORIZE, "propagation", film(m, "in"), json!({})).await.0, Err("no deno on PATH".into()));
    COLORIZE.stop().await;
}

//! aio apps calling aipro with aio's own `peer("aipro")`, with no change to them: aipro booted as
//! the app boots it (its three cells on aio's local socket, callers proven as themselves) in a
//! child process (this binary's `aipro_app`) on a world of its own, a stand-in engine behind it;
//! the aio app is `tests/aio_client/caller.ts`, a JSON line in a file for each step it saw. Run
//! when `AIO_DENO_SRC` names a copy of aio's `src` and `deno` is on PATH, else it says it skipped.
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use aio::serde_json::{Value, json};
use aipro::broker::Broker;
use aipro_contract::{Cap, Chunk, Output};
use aipro_engines::BoxFut;
use aipro_engines::engines::Engine;
use aipro_engines::run::{Progress, RunCtx};
use aipro_pick::models::{Model, RuntimeId};
use aipro_sched::engine::{EngineInfo, EngineState};

/// The stand-in engine: one model, always in memory; it says its words one by one.
struct Echo;

static ECHO: Echo = Echo;

impl Engine for Echo {
    fn id(&self) -> &'static str {
        "music"
    }
    fn info(&self) -> BoxFut<'_, Result<(EngineInfo, Vec<Model>), String>> {
        Box::pin(async {
            let mut m = Model::new("echo", RuntimeId::Music, true);
            (m.id, m.tasks, m.size_b, m.loaded) = ("music/echo".into(), vec![Cap::Text], 100_000, true);
            let info = EngineInfo {
                id: "music".into(),
                name: "Echo".into(),
                tasks: vec![Cap::Text],
                state: EngineState::Ready,
                note: String::new(),
                home: String::new(),
                adopted: false,
                startable: false,
                loaded: vec![m.id.clone()],
                log: vec![],
            };
            Ok((info, vec![m]))
        })
    }
    fn run(&self, ctx: RunCtx) -> BoxFut<'_, Result<Output, String>> {
        Box::pin(async move {
            (ctx.progress)(Progress::new("generate", None, None));
            let text = ctx.input.text.clone().unwrap_or_default();
            for w in text.split_whitespace() {
                (ctx.chunk)(Chunk::Delta { text: format!("{w} ") });
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Ok(Output::Value { value: json!(text.to_uppercase()) })
        })
    }
    fn start(&self) -> BoxFut<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn stop(&self) -> BoxFut<'_, ()> {
        Box::pin(async {})
    }
}

/// aipro, booted as `app/src/main.rs` boots it (no window), until its stdin closes, then its
/// clean stop. The apps holding leases are a line of `leases.jsonl` at each change.
#[test]
fn aipro_app() {
    let Some(root) = std::env::var_os("AIPRO_TEST_SERVE").map(PathBuf::from) else { return };
    aipro::world::register(&ECHO);
    let cfg = aio::config!();
    let dirs = aio::paths::AppDirs::at(&root.join("apps/aipro"), "aipro").unwrap();
    let cells = aipro::boot::boot(&cfg, &dirs).unwrap();
    let aio::Source::Local(b) = &cells.broker else { unreachable!() };
    let file = root.join("leases.jsonl");
    b.watch(
        |s: &Broker| s.leases.iter().map(|l| l.app.clone()).collect::<Vec<_>>(),
        move |apps| {
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&file).unwrap();
            writeln!(f, "{}", json!(apps)).unwrap();
        },
    );
    println!("ready");
    _ = std::io::stdin().read_to_end(&mut Vec::new());
    aio::shutdown(Duration::from_secs(5));
}

#[test]
fn aio_apps_call_aipro_unchanged() {
    let Some(src) = std::env::var_os("AIO_DENO_SRC").map(PathBuf::from) else {
        eprintln!("skipped: set AIO_DENO_SRC to a copy of aio's src (and have deno) to call aipro from a real aio app");
        return;
    };
    // Short: aio's socket path is under 108 bytes.
    let root = Gone(aio::paths::short_temp().join(format!("aipro-cells-test-{}", std::process::id())));
    let root = root.0.as_path();
    aio::paths::private_dir(&root.join("run")).unwrap();
    std::fs::create_dir_all(root.join("home")).unwrap();
    let aipro = App::start(root);
    let caller = format!("e2e-caller-{}", std::process::id());
    let out = root.join("steps.jsonl");
    std::fs::write(root.join("caller.ts"), include_str!("aio_client/caller.ts")).unwrap();
    std::fs::write(root.join("App.tsx"), "export default function App() { return null; }\n").unwrap();
    let _aio_app = Stop(
        world(Command::new("deno").args(["run", "--quiet", "--no-lock", "-A"]), root)
            .arg(format!("--config={}", src.join("../deno.json").display()))
            .arg(root.join("caller.ts"))
            .args([src.as_os_str(), caller.as_ref(), out.as_os_str()])
            .envs([("DISPLAY", ""), ("WAYLAND_DISPLAY", ""), ("AIO_NO_OPEN", "1")])
            .current_dir(root)
            .stdout(Stdio::null())
            .spawn()
            .expect("deno runs"),
    );
    let step =
        |name: &str| wait(&format!("step {name}"), || steps(&out).into_iter().find(|s| s["step"] == name))["v"].clone();
    assert_eq!(step("capabilities"), true, "text.chat: the stand-in serves it now");
    assert_eq!(step("models"), json!(["music/echo"]));
    let ask = step("ask");
    let chunks = ask["chunks"].as_array().unwrap();
    let words: String = chunks.iter().filter(|c| c["type"] == "delta").map(|c| c["text"].as_str().unwrap()).collect();
    assert_eq!(words, "one two three ", "its words as they came: {ask}");
    assert!(chunks.iter().any(|c| c["type"] == "progress" && c["phase"] == "generate"), "{ask}");
    assert_eq!((&ask["ok"], &ask["model"]), (&json!(true), &json!("music/echo")), "{ask}");
    assert_eq!(ask["output"], json!({ "kind": "value", "value": "ONE TWO THREE" }));
    assert_eq!(step("connect"), json!({ "ok": true, "model": "music/echo" }));
    assert_eq!(step("run"), json!({ "ok": true, "output": { "kind": "value", "value": "HI" } }));
    step("release");
    let other = step("as another");
    assert!(other.as_str().is_some_and(|s| s != "admitted"), "an app asks as itself only: {other}");
    let panel = step("panel");
    assert!(panel.as_str().is_some_and(|s| s != "admitted"), "the panel's methods are the panel's: {panel}");
    // What it may call, as aio's aipro listed it (wire-name: `pause` once aio-rs lets a method take it).
    let mut client: Vec<String> = aipro_sched::remote::CLIENT
        .iter()
        .map(|m| if *m == "pause" { "pause_request".into() } else { m.to_string() })
        .collect();
    client.sort();
    assert_eq!(step("describe"), json!(client));
    // aio-rs gap: a trailing optional argument left out (aio's documented `ask(who, need, req)`,
    // `models()`) is refused as "bad arguments" until aio-rs takes a missing one as null.
    let short = step("short form");
    let short = short.as_str().unwrap_or_default();
    assert!(short == "served" || short.contains("bad arguments"), "{short}");
    if short != "served" {
        eprintln!("aio-rs gap: a call that leaves a trailing optional argument out is refused: {short}");
    }
    assert_eq!(step("held"), true);
    step("closed");
    // The app went: its lease ends with its link (dropApp), long before its 30 s TTL.
    let leases = root.join("leases.jsonl");
    let start = Instant::now();
    wait("its lease dropped", || {
        let l = read_lines(&leases);
        let held = l.iter().any(|x| x == &json!([caller]));
        (held && l.last() == Some(&json!([]))).then_some(())
    });
    assert!(start.elapsed() < Duration::from_secs(20), "dropped as it went, not at the TTL");
    drop(aipro);
}

/// A directory removed with everything in it when the test ends or fails.
struct Gone(PathBuf);

impl Drop for Gone {
    fn drop(&mut self) {
        _ = std::fs::remove_dir_all(&self.0);
    }
}

/// aipro's world in `root`, never the user's: aio's lock folder and apps, aio-rs's data, aipro's
/// home, a home of its own and an OpenAI address on a free port.
fn world<'a>(c: &'a mut Command, root: &Path) -> &'a mut Command {
    c.env("XDG_RUNTIME_DIR", root.join("run"))
        .env("AIO_APPS_DIR", root.join("apps"))
        .env("AIORT_DATA", root.join("data"))
        .env("AIPRO_HOME", root.join("aipro"))
        .env("AIPRO_OPENAI_PORT", "0")
        .env("HOME", root.join("home"))
}

fn read_lines(f: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(f).unwrap_or_default();
    text.lines().filter_map(|l| aio::serde_json::from_str(l).ok()).collect()
}

/// The steps the aio app said so far; one that failed fails the test.
fn steps(out: &Path) -> Vec<Value> {
    let s = read_lines(out);
    if let Some(e) = s.iter().find(|s| s["step"] == "error") {
        panic!("the aio app failed: {}", e["v"].as_str().unwrap_or_default());
    }
    s
}

fn wait<T>(what: &str, f: impl Fn() -> Option<T>) -> T {
    let end = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(Instant::now() < end, "no {what} in 60 s");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// aipro running ([`aipro_app`]); dropped, its clean stop.
struct App(Child);

impl App {
    fn start(root: &Path) -> Self {
        let mut c = world(&mut Command::new(std::env::current_exe().unwrap()), root)
            .args(["--exact", "aipro_app", "--nocapture", "--test-threads=1"])
            .env("AIPRO_TEST_SERVE", root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = std::io::BufReader::new(c.stdout.take().unwrap());
        let mut line = String::new();
        while !line.contains("ready") {
            line.clear();
            assert!(out.read_line(&mut line).unwrap() > 0, "aipro ended early");
        }
        std::thread::spawn(move || std::io::copy(&mut out, &mut std::io::sink()));
        Self(c)
    }
}

impl Drop for App {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let ended = (0..100).any(|_| {
            std::thread::sleep(Duration::from_millis(100));
            self.0.try_wait().is_ok_and(|s| s.is_some())
        });
        if !ended {
            _ = self.0.kill();
            _ = self.0.wait();
        }
    }
}

/// The aio app, stopped as `am stop` stops it (SIGTERM), when the test ends or fails.
struct Stop(Child);

impl Drop for Stop {
    fn drop(&mut self) {
        if cfg!(unix) {
            _ = Command::new("kill").arg("-TERM").arg(self.0.id().to_string()).status();
        }
        let ended = (0..100).any(|_| {
            std::thread::sleep(Duration::from_millis(100));
            self.0.try_wait().is_ok_and(|s| s.is_some())
        });
        if !ended {
            _ = self.0.kill();
            _ = self.0.wait();
        }
    }
}

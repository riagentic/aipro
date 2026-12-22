//! Apps on other machines using aipro through its door: aipro booted as the app boots it (this
//! binary's `door_aipro`, a stand-in engine behind it), its door opened from the remote cell as
//! the panel opens it (this binary's `door_app`, run as `aipro --door` is), and a real aio app
//! (`tests/suite/aio_client/door_caller.ts`) calling `https://127.0.0.1:<port>` with its key. Run when
//! `AIO_DENO_SRC` names a copy of aio's `src` and `deno` is on PATH, else it says it skipped.
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::{Duration, Instant};

use aio::serde_json::{Value, json};
use aipro::broker::Broker;
use aipro::remote::RemoteCalls;
use aipro_contract::{Cap, Chunk, Output};
use aipro_engines::BoxFut;
use aipro_engines::engines::Engine;
use aipro_engines::run::{Progress, RunCtx};
use aipro_pick::models::{Model, RuntimeId};
use aipro_sched::engine::{EngineInfo, EngineState};
use aipro_sched::remote::{Key, hash_key, hex};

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

/// aipro, booted as `app/src/main.rs` boots it (no window), its door allowed on
/// `AIPRO_TEST_DOOR_PORT`, until its stdin closes, then its clean stop. `revoke <app>` on stdin
/// revokes that app's key as the panel does. The apps holding leases are a line of `leases.jsonl`
/// at each change.
#[test]
fn door_aipro() {
    let Some(root) = std::env::var_os("AIPRO_TEST_DOOR_SERVE").map(PathBuf::from) else { return };
    aipro::world::register(&ECHO);
    let cfg = aio::config!();
    let dirs = aio::paths::AppDirs::at(&root.join("apps/aipro"), "aipro").unwrap();
    aio::boot::begin(&cfg, "0.0.0-test", &dirs).unwrap();
    let exe = std::env::current_exe().unwrap().display().to_string();
    aipro::door::set_command(
        [exe.as_str(), "--exact", "door::door_app", "--nocapture", "--test-threads=1"].map(String::from).into(),
    );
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
    let port: u16 = std::env::var("AIPRO_TEST_DOOR_PORT").unwrap().parse().unwrap();
    let r = cells.remote;
    aio::rt().block_on(async {
        r.set_port(port).unwrap().await.unwrap();
        r.allow(true).unwrap().await.unwrap();
    });
    assert!(r.state().running, "the door is up: {}", r.state().note);
    println!("ready");
    for line in std::io::stdin().lines() {
        if let Some(app) = line.unwrap().strip_prefix("revoke ") {
            aio::rt().block_on(async { r.remove_app(app.into()).unwrap().await.unwrap() });
        }
    }
    aio::shutdown(Duration::from_secs(10));
    // The stop hook waits for the door it started: it must be gone when the stop returns, not
    // when aipro's own process ends (the next start would find the port taken).
    let port: u16 = std::env::var("AIPRO_TEST_DOOR_PORT").unwrap().parse().unwrap();
    assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_err(), "the door outlived the stop");
}

/// A stopped aipro is not still serving: its door goes with it, so the next start finds the port
/// free. No deno needed (nothing calls the door).
#[test]
fn a_stopped_aipro_is_not_still_serving_its_door() {
    let base = std::env::var_os("XDG_RUNTIME_DIR").map_or_else(aio::paths::short_temp, PathBuf::from);
    let root = Gone(base.join(format!("aipro-door-stop-{}", std::process::id())));
    aio::paths::private_dir(&root.0.join("run")).unwrap();
    std::fs::create_dir_all(root.0.join("home")).unwrap();
    std::fs::create_dir_all(root.0.join("aipro")).unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let aipro = App::start(&root.0, port);
    wait("the door", || std::net::TcpStream::connect(("127.0.0.1", port)).is_ok().then_some(()));
    drop(aipro); // its clean stop: the child says why if its own stop left the door up
    assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_err(), "the door outlived aipro");
}

/// The door, as `aipro --door` runs it: started by `door_aipro`'s aipro (which passes it its port).
#[test]
fn door_app() {
    if std::env::var_os("AIPRO_TEST_DOOR_SERVE").is_none() || std::env::var_os("AIPRO_DOOR_PORT").is_none() {
        return;
    }
    aipro::door::serve("0.0.0-test").unwrap();
}

#[test]
fn remote_apps_use_aipro_through_its_door() {
    let Some(src) = std::env::var_os("AIO_DENO_SRC").map(PathBuf::from) else {
        eprintln!(
            "skipped: set AIO_DENO_SRC to a copy of aio's src (and have deno) to call the door from a real aio app"
        );
        return;
    };
    // Short: aio's socket paths are under 108 bytes.
    let base = std::env::var_os("XDG_RUNTIME_DIR").map_or_else(aio::paths::short_temp, PathBuf::from);
    let root = Gone(base.join(format!("aipro-door-test-{}", std::process::id())));
    let root = root.0.as_path();
    aio::paths::private_dir(&root.join("run")).unwrap();
    std::fs::create_dir_all(root.join("home")).unwrap();
    // Two remote apps' keys, as the panel keeps them: hashes only.
    let key = |n: u8| hex(&[n; 32]);
    let (a, b) = (key(0xa1), key(0xb2));
    let keys = [("a@test", &a), ("b@test", &b)].map(|(app, k)| Key { app: app.into(), hash: hash_key(k), at: 1 });
    std::fs::create_dir_all(root.join("aipro")).unwrap();
    std::fs::write(root.join("aipro/remote-keys.json"), aio::serde_json::to_string(&keys).unwrap()).unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut aipro = App::start(root, port);
    let cert = root.join("home/.local/share/aio-rt/tls/root.pem");
    wait("the door", || (std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() && cert.exists()).then_some(()));
    // The key aio-rs makes for every served app: it opens nothing at the door.
    let shared = std::fs::read_to_string(root.join("aipro/door/data/sync.token")).unwrap().trim().to_string();
    let out = root.join("steps.jsonl");
    std::fs::write(root.join("door_caller.ts"), include_str!("aio_client/door_caller.ts")).unwrap();
    let url = format!("https://127.0.0.1:{port}");
    let _remote = Stop(
        world(Command::new("deno").args(["run", "--quiet", "--no-lock", "-A"]), root)
            .arg(format!("--config={}", src.join("../deno.json").display()))
            .arg(root.join("door_caller.ts"))
            .args([src.as_os_str(), url.as_ref(), a.as_ref(), b.as_ref(), shared.as_ref(), out.as_os_str()])
            .arg(&cert)
            .env("DENO_CERT", &cert)
            .env("DENO_DIR", deno_dir())
            .current_dir(root)
            .stdout(Stdio::null())
            .spawn()
            .expect("deno runs"),
    );
    let step =
        |name: &str| wait(&format!("step {name}"), || steps(&out).into_iter().find(|s| s["step"] == name))["v"].clone();
    let ask = step("ask");
    let chunks = ask["chunks"].as_array().unwrap();
    let words: String = chunks.iter().filter(|c| c["type"] == "delta").map(|c| c["text"].as_str().unwrap()).collect();
    assert_eq!(words, "one two three ", "its words as they came, through the door: {ask}");
    assert!(chunks.iter().any(|c| c["type"] == "progress" && c["phase"] == "generate"), "{ask}");
    assert_eq!((&ask["ok"], &ask["model"]), (&json!(true), &json!("music/echo")), "{ask}");
    assert_eq!(ask["output"], json!({ "kind": "value", "value": "ONE TWO THREE" }));
    let other = step("as another");
    assert!(other.as_str().is_some_and(|s| s.contains("access denied")), "a remote app asks as itself only: {other}");
    let cross = step("cross");
    assert!(
        cross["theirs"].as_str().is_some_and(|s| s.contains("access denied")),
        "B can't cancel A's request: {cross}"
    );
    assert_eq!(
        (&cross["paused"], &cross["ok"]),
        (&json!(false), &json!(true)),
        "pause answers; A's request ran to its end: {cross}"
    );
    let blob = step("blob");
    assert_eq!(blob["sent"], 200, "raw bytes with the bearer key, no content type: {blob}");
    assert_eq!((&blob["status"], &blob["text"]), (&json!(200), &json!("bytes over the door")), "{blob}");
    assert_eq!(blob["up"]["size"], 19, "{blob}");
    assert_eq!(step("no blob"), json!({ "status": 404, "body": { "error": "no such file" } }));
    assert_eq!(step("no key"), 401, "no key, no upload");
    assert_eq!(step("over the cap"), 413, "a body said to be past 4 GiB: refused before it is read");
    assert_eq!(step("under the cap"), 400, "over aio's 2 MiB default, under the door's 4 GiB: read");
    assert_eq!(step("held"), true);
    let leases = root.join("leases.jsonl");
    wait("its lease", || (read_lines(&leases).last() == Some(&json!(["a@test"]))).then_some(()));
    std::fs::write(root.join("steps.jsonl.go"), "").unwrap();
    step("closed");
    let start = Instant::now();
    wait("its lease dropped", || (read_lines(&leases).last() == Some(&json!([]))).then_some(()));
    assert!(start.elapsed() < Duration::from_secs(20), "dropped as it went, not at the TTL");
    let wrong = step("wrong key");
    assert!(wrong.as_str().is_some_and(|s| s != "admitted"), "a key aipro never issued: {wrong}");
    let shared = step("shared key");
    assert!(shared.as_str().is_some_and(|s| s != "admitted"), "the door's own key opens nothing: {shared}");
    step("linked");
    aipro.revoke("b@test");
    step("ended");
    let after = step("after revoke");
    assert!(after.as_str().is_some_and(|s| s != "admitted"), "a revoked key is out: {after}");
    drop(aipro);
}

/// A directory removed with everything in it when the test ends or fails.
struct Gone(PathBuf);

impl Drop for Gone {
    fn drop(&mut self) {
        _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The world in `root`, never the user's: aio's lock folder and apps, aio-rs's data and tool home
/// (the door's TLS root), aipro's home, a home of its own and an OpenAI address on a free port; the
/// door on loopback only.
fn world<'a>(c: &'a mut Command, root: &Path) -> &'a mut Command {
    let home = root.join("home");
    c.env("XDG_RUNTIME_DIR", root.join("run"))
        .env("AIO_APPS_DIR", root.join("apps"))
        .env("AIORT_DATA", root.join("data"))
        .env("AIPRO_HOME", root.join("aipro"))
        .env("AIPRO_OPENAI_PORT", "0")
        .env("AIPRO_DOOR_HOST", "127.0.0.1")
        .env("HOME", &home)
        .env("XDG_DATA_HOME", home.join(".local/share"))
        .env("XDG_CONFIG_HOME", home.join(".config"))
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env("XDG_STATE_HOME", home.join(".local/state"))
        .envs([("DISPLAY", ""), ("WAYLAND_DISPLAY", ""), ("AIO_NO_OPEN", "1")])
}

/// Deno's own cache, as this user has it (aio's imports, never fetched again).
fn deno_dir() -> PathBuf {
    std::env::var_os("DENO_DIR").map(PathBuf::from).unwrap_or_else(|| {
        let cache = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from);
        cache.unwrap_or_else(|| aio::paths::user_home().join(".cache")).join("deno")
    })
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

/// aipro running ([`door_aipro`]); dropped, its clean stop (the door with it).
struct App(Child, Option<ChildStdin>);

impl App {
    fn start(root: &Path, port: u16) -> Self {
        let mut c = world(&mut Command::new(std::env::current_exe().unwrap()), root)
            .args(["--exact", "door::door_aipro", "--nocapture", "--test-threads=1"])
            .env("AIPRO_TEST_DOOR_SERVE", root)
            .env("AIPRO_TEST_DOOR_PORT", port.to_string())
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
        let stdin = c.stdin.take();
        Self(c, stdin)
    }

    fn revoke(&mut self, app: &str) {
        writeln!(self.1.as_mut().unwrap(), "revoke {app}").unwrap();
    }
}

impl Drop for App {
    fn drop(&mut self) {
        drop(self.1.take());
        let mut ended = None;
        for _ in 0..200 {
            std::thread::sleep(Duration::from_millis(100));
            if let Some(s) = self.0.try_wait().ok().flatten() {
                ended = Some(s);
                break;
            }
        }
        match ended {
            Some(s) => assert!(s.success(), "aipro ended with {s}"),
            None => {
                _ = self.0.kill();
                _ = self.0.wait();
            }
        }
    }
}

/// The aio app, stopped as `am stop` stops it (SIGTERM), when the test ends or fails.
struct Stop(Child);

impl Drop for Stop {
    fn drop(&mut self) {
        _ = Command::new("kill").arg("-TERM").arg(self.0.id().to_string()).status();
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
